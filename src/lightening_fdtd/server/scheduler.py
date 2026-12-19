"""Scheduler protocol + LocalPoolScheduler (single-worker, in-process slot table).

Each job runs as a child process in its own session (``start_new_session=True``)
so the whole tree shares one process group; cancel issues ``killpg(SIGTERM)`` and
escalates to ``SIGKILL`` after a grace period (no GPU orphans). GPU slot / VRAM
metadata gates admission. On startup, ``(pgid, process_start_time)`` reconciles
crash survivors: identity-verified orphans are reaped and unfinished jobs failed.
M2 extends this with a SlurmScheduler.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque

from .. import errors
from ..i18n import t

CANCEL_GRACE_S = 5.0


def process_start_time(pid: int) -> int | None:
    """Linux /proc starttime (field 22, clock ticks since boot); None if gone."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            data = f.read()
    except OSError:
        return None
    try:
        rest = data.rsplit(")", 1)[1].split()
        return int(rest[19])  # field 22 (1-indexed) -> rest[19]
    except (IndexError, ValueError):
        return None


def _killpg(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _worker_env(threads: int | None) -> dict:
    """Child env: pin numba threads, writable JIT cache, single-thread BLAS."""
    import tempfile

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if threads:
        env["NUMBA_NUM_THREADS"] = str(int(threads))
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(v, "1")
    cache = os.path.join(tempfile.gettempdir(), "lfdtd_numba_cache")
    os.makedirs(cache, exist_ok=True)
    env["NUMBA_CACHE_DIR"] = cache
    return env


def aggregate_progress(store, job: dict) -> tuple[list[dict], float, bool]:
    """Per-port progress from the runner's atomic progress.json files."""
    res = job.get("res")
    inject = job.get("inject_ids") or job.get("port_ids") or []
    ports, fracs, ready = [], [], False
    for pid in inject:
        d = store.job_dir(job["id"], "runs", f"r{res:g}_{pid}") if res is not None else None
        row = {
            "id": pid,
            "state": "pending",
            "step": 0,
            "total": 0,
            "elapsed": None,
            "eta_s": None,
            "error": None,
        }
        pr = _read_json(os.path.join(d, "progress.json")) if d else None
        if pr:
            row.update(
                {
                    "state": pr.get("state", "running"),
                    "step": int(pr.get("step") or 0),
                    "total": int(pr.get("total_steps") or 0),
                    "eta_s": pr.get("eta_s"),
                    "elapsed": pr.get("elapsed"),
                }
            )
            if pr.get("state") == "failed":
                row["error"] = pr.get("message")
        if d and os.path.isfile(os.path.join(d, "result.json")):
            ready = True
            if row["state"] == "pending":
                row["state"] = "done"
        fracs.append(
            1.0 if row["state"] == "done" else (row["step"] / row["total"] if row["total"] else 0.0)
        )
        ports.append(row)
    progress = sum(fracs) / len(fracs) if fracs else 0.0
    if job.get("state") == "succeeded":
        progress = 1.0
    return ports, progress, ready


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_exports(store, jid: str, res, done: list[str]) -> None:
    """Generate Touchstone / CSV artifacts from completed ports (best-effort)."""
    if not done or res is None:
        return
    with contextlib.suppress(Exception):
        from ..analysis import export as E
        from ..analysis import results as R

        outs = [
            R.load(store.job_dir(jid, "runs", f"r{res:g}_{pid}", "result.json")) for pid in done
        ]
        mat = R.matrix(outs)
        n = len(mat["rows"])
        runs = store.job_dir(jid, "runs")
        E.write_touchstone(mat, os.path.join(runs, f"S_parameters.s{n}p"))
        E.write_summary_csv(mat, os.path.join(runs, "S_parameters.csv"))


class LocalPoolScheduler:
    def __init__(self, store, cpu_slots: int = 1, gpu_slots: int = 0):
        self.store = store
        self.cpu_slots = max(1, int(cpu_slots))
        self.gpu_slots = max(0, int(gpu_slots))
        self._lock = threading.RLock()
        self._queue: deque = deque()
        self._running: dict[str, dict] = {}
        self._used = {"cpu": 0, "gpu": 0}
        self._closing = False

    # ---------------------------------------------------------------- slots
    def free_slots(self) -> tuple[int, int]:
        with self._lock:
            return (self.cpu_slots - self._used["cpu"], self.gpu_slots - self._used["gpu"])

    def _slot_key(self, backend: str) -> str:
        return "gpu" if backend == "gpu" else "cpu"

    # ---------------------------------------------------------------- reconcile
    def reconcile(self) -> None:
        """Startup: reap identity-verified orphan process groups, fail unfinished jobs."""
        for job in self.store.active_jobs():
            pgid, st = job.get("pgid"), job.get("start_time")
            if pgid:
                cur = process_start_time(pgid)
                if cur is not None and st is not None and cur == st:
                    _killpg(pgid, signal.SIGKILL)
            self.store.set_state(
                job["id"],
                "failed",
                finished=time.time(),
                error_json=errors.LfdtdError(
                    "E6006",
                    "interrupted by server restart",
                    hint="Completed ports remain downloadable; resubmit to continue.",
                    msg_key="err.E6006",
                ).to_dict(),
            )

    # ---------------------------------------------------------------- submit
    def submit(self, jid: str) -> None:
        job = self.store.get_job(jid)
        if job is None:
            raise errors.not_found(t("noun.job_id", id=jid))
        backend = job.get("backend") or "cpu"
        if backend == "gpu" and self.gpu_slots == 0:
            raise errors.backend_unavailable("gpu", "no GPU slot on this server")
        with self._lock:
            self._queue.append(jid)
        self._pump()

    def _pump(self) -> None:
        with self._lock:
            if self._closing:
                return  # never launch queued jobs mid-shutdown
            while self._queue:
                jid = self._queue[0]
                job = self.store.get_job(jid)
                if job is None:
                    self._queue.popleft()
                    continue
                key = self._slot_key(job.get("backend") or "cpu")
                if self._used[key] >= getattr(self, f"{key}_slots"):
                    break
                self._queue.popleft()
                self._used[key] += 1
                self._launch(job)

    def _launch(self, job: dict) -> None:
        jid = job["id"]
        spec_path = self.store.job_dir(jid, "spec.json")
        out_dir = self.store.job_dir(jid, "runs")
        os.makedirs(out_dir, exist_ok=True)
        ex = job.get("exec") or {}
        backend = job.get("backend") or "cpu"
        precision = (job.get("spec") or {}).get("numerics", {}).get("precision", "float32")
        cmd = [
            sys.executable,
            "-m",
            "lightening_fdtd.engine.executor",
            "--spec",
            spec_path,
            "--out",
            out_dir,
            "--backend",
            backend,
            "--parallel",
            str(int(ex.get("port_parallel", 1) or 1)),
            "--precision",
            precision,
        ]
        if ex.get("threads"):
            cmd += ["--threads", str(int(ex["threads"]))]
        if ex.get("ports"):
            cmd += ["--ports", ",".join(ex["ports"])]
        if ex.get("allow_unconverged"):
            cmd.append("--allow-unconverged")
        if ex.get("strict"):
            cmd.append("--strict")
        from ..engine.executor import compute_cmd_args

        cmd += compute_cmd_args(ex.get("plots"), ex.get("mode_procs"), job.get("kernel"))
        log_path = self.store.job_dir(jid, "log.txt")
        log = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=_worker_env(ex.get("threads")),
        )
        pgid = os.getpgid(proc.pid)
        self.store.set_proc(jid, pgid, process_start_time(proc.pid))
        self.store.set_state(jid, "running", started=time.time())
        rec = {"proc": proc, "pgid": pgid, "backend": backend, "cancel": False, "log": log}
        with self._lock:
            self._running[jid] = rec
        threading.Thread(target=self._watch, args=(jid, rec), daemon=True).start()

    def _watch(self, jid: str, rec: dict) -> None:
        proc = rec["proc"]
        rc = proc.wait()
        rec["log"].close()
        job = self.store.get_job(jid)
        res = job.get("res") if job else None
        inject = (job.get("inject_ids") or job.get("port_ids") or []) if job else []
        done = [
            pid
            for pid in inject
            if res is not None
            and os.path.isfile(self.store.job_dir(jid, "runs", f"r{res:g}_{pid}", "result.json"))
        ]
        if rec["cancel"]:
            state = "canceled"
            err = None
        elif rc == 0:
            state = "succeeded"
            err = None
        elif done:
            state = "partial_failed"
            err = errors.LfdtdError(
                "E6007",
                f"job finished with {len(done)} port(s) succeeded; exit code {rc}",
                hint="See log.txt; completed ports are downloadable.",
                msg_key="err.E6007.partial",
                params={"count": str(len(done)), "code": str(rc)},
            ).to_dict()
        else:
            state = "failed"
            err = errors.LfdtdError(
                "E6007",
                f"job failed (exit code {rc})",
                hint="See log.txt for the structured error and traceback.",
                msg_key="err.E6007.failed",
                params={"code": str(rc)},
            ).to_dict()
        if state in ("succeeded", "partial_failed"):
            _write_exports(self.store, jid, res, done)
        self.store.set_state(jid, state, finished=time.time(), error_json=err)
        with self._lock:
            self._running.pop(jid, None)
            self._used[self._slot_key(rec["backend"])] -= 1
        self._pump()

    # ---------------------------------------------------------------- cancel
    def cancel(self, jid: str) -> dict:
        job = self.store.get_job(jid)
        if job is None:
            raise errors.not_found(t("noun.job_id", id=jid))
        state = job["state"]
        if state in ("succeeded", "partial_failed", "failed", "canceled"):
            return job
        with self._lock:
            rec = self._running.get(jid)
            if rec is None and jid in self._queue:
                self._queue.remove(jid)
        if rec is None:
            self.store.set_state(jid, "canceled", finished=time.time())
            return self.store.get_job(jid)
        rec["cancel"] = True
        self.store.set_state(jid, "canceling")
        _killpg(rec["pgid"], signal.SIGTERM)
        threading.Thread(target=self._escalate, args=(jid, rec), daemon=True).start()
        return self.store.get_job(jid)

    def _escalate(self, jid: str, rec: dict) -> None:
        deadline = time.monotonic() + CANCEL_GRACE_S
        while time.monotonic() < deadline:
            if rec["proc"].poll() is not None:
                return
            time.sleep(0.2)
        if rec["proc"].poll() is None:
            _killpg(rec["pgid"], signal.SIGKILL)

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True  # stop admitting queued jobs
            jids = list(self._running)
        for jid in jids:
            with contextlib.suppress(Exception):
                self.cancel(jid)
        deadline = time.monotonic() + CANCEL_GRACE_S + 2
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running:
                    break
            time.sleep(0.2)
        with self._lock:
            for rec in self._running.values():
                _killpg(rec["pgid"], signal.SIGKILL)
