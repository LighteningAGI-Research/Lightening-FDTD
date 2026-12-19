"""R9 negative controls: GPU copy failures propagate as structured E6003 (never
stale host data / fabricated 0.0); the persistent-kernel occupancy guard raises
an actionable tpersist=false hint; explicit MKL pinning fails fast on PARDISO
factorization error."""

from __future__ import annotations

import numpy as np
import pytest

from lightening_fdtd import errors
from lightening_fdtd.engine import runner


class _BadDev:
    def copy_to_host(self):
        raise RuntimeError("CUDA_ERROR_ILLEGAL_ADDRESS (simulated)")


def test_to_host_copy_failure_raises_e6003():
    with pytest.raises(errors.LfdtdError) as ei:
        runner._to_host(_BadDev())
    assert ei.value.code == "E6003"
    assert isinstance(ei.value.__cause__, RuntimeError)


def test_peak_copy_failure_raises_e6003_not_zero():
    with pytest.raises(errors.LfdtdError) as ei:
        runner._peak(_BadDev(), gpu=True)
    assert ei.value.code == "E6003"


def test_peak_live_copy_failure_raises_e6003():
    class _G:
        E = [_BadDev()]

    class _S:
        pass

    s = _S()
    s.__dict__["_gpu"] = _G()
    s.E = {"Ex": np.zeros((4, 4, 4))}
    with pytest.raises(errors.LfdtdError) as ei:
        runner._peak_live(s, gpu=True)
    assert ei.value.code == "E6003"


def test_snap_E_copy_failure_raises_e6003():
    class _G:
        cx = False
        E = [_BadDev(), _BadDev(), _BadDev()]

    class _S:
        pass

    s = _S()
    s.__dict__["_gpu"] = _G()
    s.E = {f"E{c}": np.zeros((4, 4, 4)) for c in "xyz"}
    with pytest.raises(errors.LfdtdError) as ei:
        runner._snap_E(s)
    assert ei.value.code == "E6003"


def test_persist_occupancy_guard_actionable():
    from lightening_fdtd.engine._kernels.cuda_graph import _check_persist_occupancy

    _check_persist_occupancy(2, 64)  # healthy: no raise
    with pytest.raises(RuntimeError, match="tpersist=false"):
        _check_persist_occupancy(0, 0)
    with pytest.raises(RuntimeError, match="tpersist=false"):
        _check_persist_occupancy(1, 0)


def test_pardiso_explicit_mkl_dir_fails_fast(monkeypatch):
    from lightening_fdtd.engine._kernels import sparse_lu

    class _Cfg:
        pardiso = True
        mkl_dir = "/nonexistent/pinned"
        pardiso_threads = None
        pardiso_cnr = False

    class _Lib:
        def MKL_Get_Max_Threads(self):
            return 8

    monkeypatch.setattr(sparse_lu, "_load", lambda cfg=None: _Lib())

    def _boom(*a, **k):
        raise RuntimeError("PARDISO phase 12 error -1 (simulated)")

    monkeypatch.setattr(sparse_lu, "_Pardiso", _boom)
    import scipy.sparse as sp

    A = sp.eye(3, format="csc", dtype=np.complex128)
    with pytest.raises(RuntimeError, match="PARDISO"):
        sparse_lu.factor(A, _Cfg())
