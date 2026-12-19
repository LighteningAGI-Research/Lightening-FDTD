"""R3 worker hygiene: spawned mode workers pin BLAS/numba threads to 1 with the
live pool actually at 1 (not just the env var), and never import pydantic or
engine.runner. Also guards that importing the engine/kernels does not eagerly
pull numba."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent

_CHILD = r"""
import os, sys
os.environ['NUMBA_NUM_THREADS'] = '16'   # adverse: would launch 16 threads if imported now
os.environ['OMP_NUM_THREADS'] = '16'
sys.path.insert(0, os.path.join(sys.argv[1], 'src'))
from lightening_fdtd.engine import _worker_bootstrap
from lightening_fdtd.engine._kernels import modes3d
assert 'numba' not in sys.modules, 'engine/kernel import eagerly pulled numba'
# the worker initializer runs the bootstrap BEFORE any numba-using work
modes3d._w_init({}, bootstrap=_worker_bootstrap.pin_child_threads)
assert os.environ['NUMBA_NUM_THREADS'] == '1'
assert os.environ['OMP_NUM_THREADS'] == '1'
assert os.environ['MKL_NUM_THREADS'] == '1'
assert os.environ['OPENBLAS_NUM_THREADS'] == '1'
import numba
assert numba.config.NUMBA_NUM_THREADS == 1, numba.config.NUMBA_NUM_THREADS
assert numba.get_num_threads() == 1, numba.get_num_threads()
print('BOOTSTRAP_OK')
"""


def test_worker_bootstrap_pins_numba_threads_before_import():
    env = {**os.environ, "NUMBA_NUM_THREADS": "16", "OMP_NUM_THREADS": "16"}
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(_REPO)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, f"child failed:\n{proc.stdout}\n{proc.stderr}"
    assert "BOOTSTRAP_OK" in proc.stdout


def _probe_bootstrap():
    """Runs inside each spawned mode worker (pickled by reference): record the
    live import graph and BLAS thread count, then pin threads."""
    import json
    import os
    import sys

    from lightening_fdtd.engine._kernels import modes3d
    from lightening_fdtd.engine._worker_bootstrap import pin_child_threads

    rec = {
        "pydantic": "pydantic" in sys.modules,
        "runner": "lightening_fdtd.engine.runner" in sys.modules,
        "blas": modes3d.blas_threads(),
        "env_openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    with open(os.environ["WORKER_PROBE_PATH"], "w", encoding="utf-8") as f:
        json.dump(rec, f)
    pin_child_threads()


def test_spawned_workers_live_blas_one_and_no_pydantic_runner(tmp_path, monkeypatch):
    # Adverse parent env: without the parent-side _blas_env_ctx pinning during
    # spawn, the child's libopenblas would initialize at 16 threads.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "16")
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    probe = tmp_path / "probe.json"
    monkeypatch.setenv("WORKER_PROBE_PATH", str(probe))
    monkeypatch.setattr(os, "cpu_count", lambda: 16)

    from lightening_fdtd.config import ExecutionConfig, kernel_config_from_spec, load_spec
    from lightening_fdtd.engine import doctor, runner
    from lightening_fdtd.model import assembler

    monkeypatch.setattr(runner, "_pin_child_threads", _probe_bootstrap)
    spec = load_spec(doctor._selftest_spec(str(tmp_path / "model")))
    b = assembler.prepare(
        spec,
        cfg=kernel_config_from_spec(spec),
        exec=ExecutionConfig(mode_procs=None),
        warn=lambda s: None,
    )
    runner._port_modes(b, str(tmp_path / "cache"), lambda *a: None)
    assert probe.is_file(), "no spawned worker ran the probe bootstrap"
    rec = json.loads(probe.read_text(encoding="utf-8"))
    assert rec["pydantic"] is False, f"worker imported pydantic: {rec}"
    assert rec["runner"] is False, f"worker imported engine.runner: {rec}"
    assert rec["blas"] == 1, f"live worker BLAS threads != 1: {rec}"
    assert rec["env_openblas"] == "1"
