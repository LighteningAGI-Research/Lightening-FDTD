"""SQLite job state machine + content-addressed asset library + artifact storage.

Persists each running job's ``(pgid, process_start_time)`` so a crash restart can
verify process identity (defeating PID reuse) before reaping orphans. Explicit
delete removes terminal job records and their artifact directories (T3=A: no TTL).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time

from .. import errors
from ..i18n import t

_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
    sha256 TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    kind TEXT NOT NULL,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    created REAL NOT NULL,
    started REAL,
    finished REAL,
    title TEXT,
    backend TEXT,
    res REAL,
    spec_json TEXT NOT NULL,
    exec_json TEXT NOT NULL,
    kernel_json TEXT,
    idempotency_key TEXT UNIQUE,
    pgid INTEGER,
    start_time INTEGER,
    port_ids TEXT,
    inject_ids TEXT,
    error_json TEXT
);
"""

ACTIVE_STATES = ("queued", "running", "canceling")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _asset_kind(name: str, data: bytes) -> str:
    low = name.lower()
    if low.endswith(".gds"):
        return "gds"
    if low.endswith(".json"):
        try:
            d = json.loads(data.decode("utf-8-sig"))
        except (ValueError, UnicodeDecodeError):
            return "file"
        if isinstance(d, dict) and "fits" in d:
            return "materials"
        if isinstance(d, dict) and ("lines" in d or "x" in d):
            return "mesh"
        return "json"
    return "file"


class Store:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(os.path.join(self.root, "assets"), exist_ok=True)
        os.makedirs(os.path.join(self.root, "jobs"), exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(os.path.join(self.root, "state.db"), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self._lock:
            self.db.executescript(_SCHEMA)
            self.db.commit()

    def close(self) -> None:
        with self._lock:
            if self.db is not None:
                self.db.close()
                self.db = None

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------------------------------------------------------- paths
    def asset_path(self, asset_id: str) -> str:
        return os.path.join(self.root, "assets", asset_id)

    def job_dir(self, jid: str, *parts) -> str:
        return os.path.join(self.root, "jobs", jid, *parts)

    # ---------------------------------------------------------------- assets
    def add_asset(self, data: bytes, name: str) -> dict:
        from ..model import scaffold as S

        sha = _sha256(data)
        kind = _asset_kind(name, data)
        path = self.asset_path(sha)
        inspect = None
        if not os.path.isfile(path):
            tmp = path + f".{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            try:
                if kind == "gds":
                    inspect = S.layers(tmp)
            except Exception as exc:  # noqa: BLE001 - bad GDS -> structured error
                # Validate before committing so a rejected upload leaves no orphan blob.
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                raise errors.LfdtdError(
                    "E1006",
                    f"GDS parse failed ({name}): {exc}",
                    hint="Confirm the file is binary GDSII, not OASIS/text or truncated.",
                    msg_key="err.E1006",
                    params={"name": name, "error": str(exc)},
                ) from exc
            os.replace(tmp, path)
        elif kind == "gds":
            inspect = S.layers(path)
        with self._lock:
            self.db.execute(
                "INSERT OR IGNORE INTO assets (sha256, name, size, kind, created) VALUES (?,?,?,?,?)",
                (sha, os.path.basename(name), len(data), kind, time.time()),
            )
            self.db.commit()
        return {
            "asset_id": sha,
            "name": os.path.basename(name),
            "size": len(data),
            "sha256": sha,
            "kind": kind,
            "inspect": inspect,
        }

    def get_asset(self, asset_id: str) -> dict | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM assets WHERE sha256=?", (asset_id,)).fetchone()
        if row is None:
            return None
        return {
            "asset_id": row["sha256"],
            "name": row["name"],
            "size": row["size"],
            "sha256": row["sha256"],
            "kind": row["kind"],
        }

    def delete_asset(self, asset_id: str) -> None:
        if self.get_asset(asset_id) is None:
            raise errors.not_found(t("noun.asset_id", id=asset_id))
        with self._lock:
            ref = self.db.execute(
                "SELECT id FROM jobs WHERE spec_json LIKE ?", (f"%asset:{asset_id}%",)
            ).fetchone()
        if ref is not None:
            raise errors.conflict(
                f"asset {asset_id} is referenced by job {ref['id']}",
                hint="Delete the referencing job first (DELETE /v1/jobs/{id}).",
                msg_key="err.E9003.asset_referenced",
                params={"asset": asset_id, "job": ref["id"]},
            )
        with self._lock:
            self.db.execute("DELETE FROM assets WHERE sha256=?", (asset_id,))
            self.db.commit()
        with contextlib.suppress(OSError):
            os.remove(self.asset_path(asset_id))

    # ---------------------------------------------------------------- jobs
    def create_job(
        self,
        jid: str,
        spec: dict,
        exec_req: dict,
        kernel: dict | None,
        idempotency_key: str | None,
        backend: str,
        res: float | None,
        port_ids: list[str],
        inject_ids: list[str],
        title: str,
    ) -> dict:
        with self._lock:
            if idempotency_key:
                row = self.db.execute(
                    "SELECT * FROM jobs WHERE idempotency_key=?", (idempotency_key,)
                ).fetchone()
                if row is not None:
                    return self._row_to_job(row)
            self.db.execute(
                "INSERT INTO jobs (id, state, created, title, backend, res, spec_json, exec_json,"
                " kernel_json, idempotency_key, port_ids, inject_ids) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    jid,
                    "queued",
                    time.time(),
                    title,
                    backend,
                    res,
                    json.dumps(spec),
                    json.dumps(exec_req),
                    json.dumps(kernel) if kernel else None,
                    idempotency_key,
                    json.dumps(port_ids),
                    json.dumps(inject_ids),
                ),
            )
            self.db.commit()
        os.makedirs(self.job_dir(jid), exist_ok=True)
        return self.get_job(jid)

    def get_job(self, jid: str) -> dict | None:
        with self._lock:
            row = self.db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def active_jobs(self) -> list[dict]:
        with self._lock:
            rows = self.db.execute(
                "SELECT * FROM jobs WHERE state IN (?,?,?)", ACTIVE_STATES
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def set_state(self, jid: str, state: str, **fields) -> None:
        cols = ["state=?"]
        vals: list = [state]
        for k, v in fields.items():
            cols.append(f"{k}=?")
            vals.append(json.dumps(v) if isinstance(v, (dict, list)) else v)
        vals.append(jid)
        with self._lock:
            self.db.execute(f"UPDATE jobs SET {', '.join(cols)} WHERE id=?", vals)
            self.db.commit()

    def set_proc(self, jid: str, pgid: int, start_time: int | None) -> None:
        with self._lock:
            self.db.execute(
                "UPDATE jobs SET pgid=?, start_time=? WHERE id=?", (pgid, start_time, jid)
            )
            self.db.commit()

    def delete_job(self, jid: str) -> None:
        if self.get_job(jid) is None:
            raise errors.not_found(t("noun.job_id", id=jid))
        with self._lock:
            self.db.execute("DELETE FROM jobs WHERE id=?", (jid,))
            self.db.commit()
        shutil.rmtree(self.job_dir(jid), ignore_errors=True)

    def _row_to_job(self, row) -> dict:
        return {
            "id": row["id"],
            "state": row["state"],
            "created": row["created"],
            "started": row["started"],
            "finished": row["finished"],
            "title": row["title"],
            "backend": row["backend"],
            "res": row["res"],
            "spec": json.loads(row["spec_json"]),
            "exec": json.loads(row["exec_json"]),
            "kernel": json.loads(row["kernel_json"]) if row["kernel_json"] else None,
            "idempotency_key": row["idempotency_key"],
            "pgid": row["pgid"],
            "start_time": row["start_time"],
            "port_ids": json.loads(row["port_ids"]) if row["port_ids"] else [],
            "inject_ids": json.loads(row["inject_ids"]) if row["inject_ids"] else [],
            "error": json.loads(row["error_json"]) if row["error_json"] else None,
        }
