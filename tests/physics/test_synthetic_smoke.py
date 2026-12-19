"""L2 CPU physics smoke: synthetic straight waveguide end-to-end.

Marked ``slow`` — dispatched to a CPU compute cluster, not run in the lightweight
local L1 pass. Runs the bundled straight-waveguide fixture through the full engine
and gates physical sanity: near-unity transmission, energy conservation (flux-box
net balance) and a complete fields.npz snapshot.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from lightening_fdtd.config import ExecutionConfig, KernelConfig, load_spec
from lightening_fdtd.engine import comm, runner
from lightening_fdtd.model import assembler


@pytest.mark.slow
def test_synthetic_straight_end_to_end(straight_waveguide_dir, tmp_path):
    spec = load_spec(str(straight_waveguide_dir / "spec.json"))
    execution = ExecutionConfig(
        backend="cpu", threads=1, mode_procs=1, modes_threads=1, modes_dist="0", nproc=1
    )
    kernel = KernelConfig(fast_mode=True, precision="float64", pardiso=False)
    comm.configure(execution.distributed)
    b = assembler.prepare(spec, cfg=kernel, exec=execution, warn=lambda *a: None)
    inject = [spec.source.port] if spec.source.kind == "mode" else None
    out_dir = str(tmp_path / "run")
    result = runner.run_all(b, out_dir, inject, allow_unconverged=True, verbose=lambda *a: None)[0]

    # physical sanity: a straight lossless waveguide transmits ~all power
    s21 = np.array(result["S"]["S21"][0]) + 1j * np.array(result["S"]["S21"][1])
    assert float(np.mean(np.abs(s21))) > 0.99
    assert max(abs(x) for x in result["box_net_rel"]) < 1e-4

    new_npz = None
    for root, _d, files in os.walk(out_dir):
        if "fields.npz" in files:
            new_npz = os.path.join(root, "fields.npz")
            break
    assert new_npz is not None, "fields.npz not produced"
    with np.load(new_npz, allow_pickle=False) as z:
        assert z.files, "fields.npz is empty"
        for k in z.files:
            assert np.all(np.isfinite(z[k])), f"fields.npz {k} has non-finite values"
