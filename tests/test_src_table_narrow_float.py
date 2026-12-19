"""Regression: _src_table narrow-float amplitude guard.

The vectorized TabPulse source-value table must match the scalar fallback (_srcval)
bit-for-bit even when a source amplitude is a narrow float (np.float32). Before the
fix the scalar path rounded the amp*pulse product to float32 while the vectorized path
computed in float64, so a np.float32 amplitude diverged. Both now widen the amplitude
to float64 (the field-dtype cast happens on upload), restoring bitwise parity.

CPU-runnable: _src_table is pure NumPy and is exercised unbound on a lightweight host
object (no CUDA context needed).
"""

from __future__ import annotations

import numpy as np
import pytest

from lightening_fdtd.engine._kernels.fdtd3d_gpu import _CHUNK, GPUState
from lightening_fdtd.engine._kernels.fdtd3d_gpu_cpp import CppState
from lightening_fdtd.engine._kernels.modes3d import TabPulse


class _Sim:
    dt = 0.1


def _fake_cpp(srcs):
    class _Fake:
        sim = _Sim()
        src = srcs
        _srcval = GPUState._srcval

    return _Fake()


@pytest.mark.parametrize("amp", [np.float32(0.1), np.float32(0.3), 0.1, np.float64(0.2)])
@pytest.mark.parametrize("kind", ["H", "E"])
def test_src_table_narrow_float_amp_bitwise_matches_scalar(amp, kind):
    pulse = TabPulse(0.05, np.linspace(0.0, 1.0, 40))
    s = {"amp": amp, "pulse": pulse}
    cpp = _fake_cpp([s])
    M = {"idx": [0], "ns": 1}
    vt = CppState._src_table(cpp, M, 0, kind)  # vectorized TabPulse path
    ref = np.empty((_CHUNK, 1))
    for r in range(_CHUNK):
        tt = r * _Sim.dt if kind == "H" else (r + 0.5) * _Sim.dt
        ref[r, 0] = GPUState._srcval(cpp, s, tt)
    np.testing.assert_allclose(vt, ref, rtol=0.0, atol=0.0, err_msg=f"amp={amp!r} kind={kind}")


def test_src_table_float32_amp_nonzero_diff_would_fail():
    # Sanity: a np.float32 amplitude genuinely exercises narrow-float widening
    # (0.1 is not exactly representable in float32, so f32 vs f64 products differ).
    amp = np.float32(0.1)
    pulse_val = 0.3
    assert float(amp) * pulse_val != float(amp * pulse_val)
