"""Server lifecycle domain tests: single-root lock, schema-only side-effect-free
construction, SIGTERM process-group teardown, SQLite (pgid, start_time) restart
reconciliation and killpg cancel."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time

import pytest

pytest.importorskip("fastapi")

from lightening_fdtd import errors  # noqa: E402
from lightening_fdtd.server.app import create_app  # noqa: E402
from lightening_fdtd.server.scheduler import LocalPoolScheduler, process_start_time  # noqa: E402
from lightening_fdtd.server.store import Store  # noqa: E402
from tests._server_utils import make_spec, start_server, stop_server  # noqa: E402

TOKEN = "test-token-123"


def test_second_live_server_root_conflict(tmp_path):
    root = str(tmp_path / "srv")
    app = create_app(root=root, token=TOKEN)
    try:
        with pytest.raises(errors.LfdtdError) as ei:
            create_app(root=root, token=TOKEN)
        assert ei.value.code == "E9003"
    finally:
        app.state.store.close()
        app.state._root_lock_fd.close()


def test_schema_only_does_not_kill_running_job(tmp_path):
    proc, url, token, rc = start_server(tmp_path / "srv")
    try:
        gds, spec_path = make_spec(tmp_path)
        job = rc.submit(
            spec_path,
            execution_request={
                "backend": "cpu",
                "threads": 1,
                "ports": ["p1"],
                "allow_unconverged": True,
            },
        )
        jid = job["id"]
        time.sleep(1.0)
        # schema-only construction on the LIVE root must not reconcile/kill
        create_app(schema_only=True, root=str(tmp_path / "srv"))
        st = rc.job(jid)
        assert st["state"] in ("queued", "running")
        rc.cancel(jid)
    finally:
        stop_server(proc)


def test_sigterm_kills_worker_group(tmp_path):
    proc, url, token, rc = start_server(tmp_path / "srv")
    try:
        gds, spec_path = make_spec(tmp_path)
        job = rc.submit(
            spec_path,
            execution_request={
                "backend": "cpu",
                "threads": 1,
                "ports": ["p1"],
                "allow_unconverged": True,
            },
        )
        jid = job["id"]
        pgid = None
        for _ in range(50):
            db = sqlite3.connect(str(tmp_path / "srv" / "state.db"))
            row = db.execute("SELECT pgid FROM jobs WHERE id=?", (jid,)).fetchone()
            db.close()
            if row and row[0]:
                pgid = row[0]
                break
            time.sleep(0.2)
        assert pgid, "worker pgid not recorded"
        assert os.path.exists(f"/proc/{pgid}")
        proc.send_signal(15)  # graceful SIGTERM
        proc.wait(timeout=30)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and os.path.exists(f"/proc/{pgid}"):
            time.sleep(0.3)
        assert not os.path.exists(f"/proc/{pgid}"), "worker group survived SIGTERM"
    finally:
        stop_server(proc)


def test_shutdown_does_not_launch_queued(tmp_path):
    with Store(str(tmp_path / "srv")) as store:
        sched = LocalPoolScheduler(store, cpu_slots=1, gpu_slots=0)
        for jid in ("a", "b", "c"):
            store.create_job(jid, {"ports": []}, {}, None, None, "cpu", 10.0, ["p1"], ["p1"], "t")
        sched._queue.extend(["a", "b", "c"])
        sched.shutdown()  # sets closing
        sched._pump()  # watcher-style pump after shutdown
        assert sched._used["cpu"] == 0
        assert store.get_job("b")["state"] == "queued"
        assert store.get_job("c")["state"] == "queued"
        assert store.get_job("b")["pgid"] is None


def test_process_start_time_identity():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        st = process_start_time(p.pid)
        assert st is not None and st > 0
        assert process_start_time(p.pid) == st  # stable identity
        assert process_start_time(999999) is None  # gone
    finally:
        p.kill()
        p.wait()


def test_restart_reconciliation_reaps_orphan(tmp_path):
    with Store(str(tmp_path / "srv")) as store:
        # a fake orphan process group with a recorded identity
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True
        )
        pgid = os.getpgid(p.pid)
        st = process_start_time(p.pid)
        store.create_job("orphan", {"ports": []}, {}, None, None, "cpu", 10.0, [], [], "t")
        store.set_state("orphan", "running")
        store.set_proc("orphan", pgid, st)
        sched = LocalPoolScheduler(store, cpu_slots=1, gpu_slots=0)
        sched.reconcile()
        job = store.get_job("orphan")
        assert job["state"] == "failed"
        assert job["error"]["code"] == "E6006"
        time.sleep(0.3)
        assert p.poll() is not None  # orphan was killed
        # PID-reuse safety: wrong start_time must NOT kill an unrelated process
        p2 = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True
        )
        store.create_job("other", {"ports": []}, {}, None, None, "cpu", 10.0, [], [], "t")
        store.set_state("other", "running")
        store.set_proc("other", os.getpgid(p2.pid), process_start_time(p2.pid) + 1)
        sched.reconcile()
        time.sleep(0.2)
        assert p2.poll() is None  # not killed (identity mismatch)
        p2.kill()
        p2.wait()


def test_killpg_cancel_running(tmp_path):
    with Store(str(tmp_path / "srv")) as store:
        sched = LocalPoolScheduler(store, cpu_slots=1, gpu_slots=0)
        store.create_job("j", {"ports": []}, {}, None, None, "cpu", 10.0, ["p1"], ["p1"], "t")
        # launch a long sleep as the job worker (own session)
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
        )
        pgid = os.getpgid(proc.pid)
        store.set_proc("j", pgid, process_start_time(proc.pid))
        store.set_state("j", "running", started=time.time())
        rec = {
            "proc": proc,
            "pgid": pgid,
            "backend": "cpu",
            "cancel": False,
            "log": open(store.job_dir("j", "log.txt"), "w"),
        }
        sched._running["j"] = rec
        sched._used["cpu"] = 1
        import threading

        watcher = threading.Thread(target=sched._watch, args=("j", rec), daemon=True)
        watcher.start()
        sched.cancel("j")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.1)
        watcher.join(timeout=5)
        assert proc.poll() is not None  # process group killed
        assert store.get_job("j")["state"] == "canceled"
