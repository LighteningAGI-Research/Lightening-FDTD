"""Real-hardware PPU tests, marked ``gpu``.

These run on BOTH Alibaba PPU (PPU-ZW810E) and NVIDIA hardware and branch their
assertions on the detected hardware profile — they never ``pytest.skip`` a PPU-only
assertion on NVIDIA (forbidden by the GPU gate). Coverage:

  * out-of-the-box auto-detection: on PPU a default KernelConfig (no CLI flags) resolves
    ``tpersist=False`` + ``cfssp_arith/i32=True`` + the auto transform set; on NVIDIA the
    defaults are untouched (``tpersist=True``, no transforms);
  * ``ppu_xforms='auto'`` vs ``'off'`` bitwise-exact (max|ΔE| = 0.0) on constant and
    dispersive single-card runs (both ``tpersist=False``);
  * 2-card multi-rank parity: ``auto`` vs ``off`` S-parameters bitwise-exact.

GPU selection respects the inherited CUDA_VISIBLE_DEVICES (NVIDIA isolation uses
2,3; PPU uses 0,1), so the multi-rank ranks never escape to an unauthorized device.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lightening_fdtd.config import KernelConfig
from lightening_fdtd.engine._kernels.cuda_driver import active_device_name, hardware_profile
from lightening_fdtd.engine.doctor import backend_probe
from tests.physics.test_gpu_backend import (
    _cfs_sim,
    _free_port,
    _run_fields,
    _s_complex,
    _synthetic_spec_json,
    _tiny_sim,
)

_GPU_OK, _GPU_WHY = backend_probe("gpu")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _GPU_OK, reason=f"CUDA unavailable: {_GPU_WHY}"),
]


def _profile() -> str:
    return hardware_profile(active_device_name())


def _allowed_gpus() -> list[str]:
    """Physical GPU indices this process is authorized to use (inherited CVD)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd.strip():
        return [g.strip() for g in cvd.split(",") if g.strip()]
    from lightening_fdtd.engine.doctor import gpu_devices

    return [str(d["index"]) for d in gpu_devices()]


def test_auto_detection_out_of_the_box():
    """A default KernelConfig with NO explicit flags resolves per active hardware."""
    from lightening_fdtd.engine._kernels.fdtd3d_gpu_cpp import CppState

    prof = _profile()
    sim = _tiny_sim("gpu", KernelConfig(precision="float32"))
    _run_fields(sim, 40)
    st = sim.__dict__["_gpu"]
    assert isinstance(st, CppState)
    if prof == "ppu":
        # PPU single-card out of the box: persistent kernel off, arithmetic/i32 psi on,
        # auto transform set engaged.
        assert st._tpersist is False, "PPU must auto-disable tpersist out of the box"
        assert st._sw.cfssp_arith is True
        assert st._sw.cfssp_i32 is True
        assert st._ppu is not None
        assert {"ctfold", "zpack", "tmfix", "pqpack"} <= st._ppu.xforms
        print(f"[ppu-hw] auto-detect PPU: tpersist={st._tpersist} xforms={sorted(st._ppu.xforms)}")
    else:
        # NVIDIA / other: ZERO change to the frozen defaults.
        assert st._tpersist is True, "NVIDIA fast_mode default keeps tpersist on"
        assert st._ppu is None, "ppu_xforms='auto' must resolve to off on non-PPU"
        assert st._sw.cfssp_arith is False
        assert st._sw.cfssp_i32 is False
        print(f"[ppu-hw] auto-detect {prof}: NVIDIA defaults untouched (tpersist={st._tpersist})")


@pytest.mark.parametrize("dispersive", [False, True], ids=["constant", "dispersive"])
def test_auto_vs_off_bitwise_single_card(dispersive):
    """ppu_xforms='auto' vs 'off' (both tpersist=False) is bitwise-exact on real hardware."""
    from lightening_fdtd.engine._kernels.dispersion import Lorentz

    prof = _profile()
    poles = (Lorentz(f0=0.65, gamma=0.01, sigma=2.0),) if dispersive else ()
    off = KernelConfig(precision="float32", ppu_xforms="off", tpersist=False)
    auto = KernelConfig(precision="float32", ppu_xforms="auto", tpersist=False)
    ref_sim = _cfs_sim("gpu", off, poles)
    got_sim = _cfs_sim("gpu", auto, poles)
    ref = _run_fields(ref_sim, 80)
    got = _run_fields(got_sim, 80)
    worst = 0.0
    for k in ref:
        d = float(np.max(np.abs(got[k] - ref[k])))
        worst = max(worst, d)
        np.testing.assert_allclose(got[k], ref[k], rtol=0.0, atol=0.0, err_msg=f"auto vs off {k}")
    assert worst == 0.0
    st = got_sim.__dict__["_gpu"]
    if prof == "ppu":
        assert st._ppu is not None and "ctfold" in st._ppu.xforms
        assert set(st._ppu._zpack) == {"H", "D"}, "zpack did not engage on PPU f32 CFS psi"
    else:
        assert st._ppu is None  # auto == off on NVIDIA
    print(f"[ppu-hw] {prof} {'disp' if dispersive else 'const'} auto-vs-off max|ΔE|={worst:.3e}")


def _two_rank(tmp_path, gpus: list[str], ppu_xforms: str, label: str) -> str:
    """Run the synthetic straight waveguide on 2 ranks (own GPU first), float32, with the
    given ppu_xforms and tpersist=False. Returns the output dir."""
    work = tmp_path / label
    work.mkdir(parents=True, exist_ok=True)
    spec_path = _synthetic_spec_json(work, precision="float32")
    out = str(work / "out")
    token_file = work / "comm.token"
    token_file.write_bytes(os.urandom(32))
    token_file.chmod(0o600)
    master = f"127.0.0.1:{_free_port()}"
    procs, logs = [], []
    for rank in range(2):
        log = open(work / f"rank{rank}.log", "w+", encoding="utf-8")
        logs.append(log)
        env = dict(
            os.environ,
            LFDTD_DISTRIBUTED__RANK=str(rank),
            LFDTD_DISTRIBUTED__WORLD="2",
            LFDTD_DISTRIBUTED__MASTER=master,
            LFDTD_DISTRIBUTED__HOST="127.0.0.1",
            LFDTD_DISTRIBUTED__BIND_HOST="127.0.0.1",
            LFDTD_DISTRIBUTED__COMM_TOKEN_FILE=str(token_file),
            CUDA_VISIBLE_DEVICES=f"{gpus[rank]},{gpus[1 - rank]}",
        )
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lightening_fdtd",
                    "run",
                    str(spec_path),
                    "--backend",
                    "gpu",
                    "--out",
                    out,
                    "--allow-unconverged",
                    "--kernel",
                    f"ppu_xforms={ppu_xforms}",
                    "--kernel",
                    "tpersist=false",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    try:
        for p in procs:
            p.communicate(timeout=1200)
        for rank, (p, log) in enumerate(zip(procs, logs)):
            log.flush()
            log.seek(0)
            text = log.read()
            assert p.returncode == 0, f"rank {rank} failed (rc={p.returncode}):\n{text[-3000:]}"
    finally:
        for log in logs:
            log.close()
    return out


def test_two_card_auto_vs_off_bitwise(tmp_path):
    """2-card multi-rank parity: ppu_xforms='auto' vs 'off' S bitwise-exact (max|ΔS|=0.0).

    Runs on real 2-PPU and on 2 NVIDIA GPUs alike; the authorized GPU pair comes from the
    inherited CUDA_VISIBLE_DEVICES so ranks never touch an unauthorized device.
    """
    gpus = _allowed_gpus()
    assert len(gpus) >= 2, f"2-card parity needs >= 2 authorized GPUs, got {gpus}"
    gpus = gpus[:2]
    prof = _profile()
    off_out = _two_rank(tmp_path, gpus, "off", "off")
    auto_out = _two_rank(tmp_path, gpus, "auto", "auto")
    worst = 0.0
    for port in ("p1", "p2"):
        ref = json.loads(
            (Path(off_out) / f"r10_{port}" / "result.json").read_text(encoding="utf-8")
        )
        got = json.loads(
            (Path(auto_out) / f"r10_{port}" / "result.json").read_text(encoding="utf-8")
        )
        ref_s, got_s = _s_complex(ref), _s_complex(got)
        assert set(ref_s) == set(got_s)
        for k in ref_s:
            d = float(np.max(np.abs(got_s[k] - ref_s[k])))
            worst = max(worst, d)
            np.testing.assert_allclose(
                got_s[k], ref_s[k], rtol=0.0, atol=0.0, err_msg=f"{port}/{k}"
            )
    assert worst == 0.0
    if prof == "ppu":
        log = (tmp_path / "auto" / "rank0.log").read_text(encoding="utf-8")
        assert "[lfdtd] ppu:" in log, "PPU auto run did not engage transforms"
    print(f"[ppu-hw] {prof} 2-card auto-vs-off max|ΔS|={worst:.3e} on GPUs {gpus}")
