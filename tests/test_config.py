"""L1 config contracts + L3 no-GPU KernelConfig probe (vs reference snapshot)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from lightening_fdtd.config import (
    Band,
    ExecutionConfig,
    KernelConfig,
    SimulationSpec,
    kernel_config_from_spec,
)
from tests._kernel_probe import effective_snapshot, profile_config

_ORACLE = Path(__file__).resolve().parent / "fixtures" / "oracle_kernel_defaults.json"


def _minimal_spec_dict() -> dict:
    return {
        "geometry": {
            "layout": {"gds": "x.gds"},
            "stack": {
                "background": {"model": "const_n", "value": 1.44},
                "layers": [
                    {
                        "id": "core",
                        "layer": 1,
                        "z": [-0.1, 0.1],
                        "material": {"model": "const_n", "value": 3.48},
                    }
                ],
            },
        },
        "grid": {
            "domain": {
                "x": [-2, 2],
                "y": [-1, 1],
                "z": [-1, 1],
                "pml": {"x": 0.5, "y": 0.5, "z": 0.5},
            },
            "mesh": {"kind": "uniform", "res": 10.0},
        },
        "excitation": {"band": {"f": [0.625, 0.6667], "nf": 5}, "source": {"port": "p1"}},
        "ports": [{"id": "p1", "axis": "x", "pos": -1.0, "sign": -1}],
    }


def test_spec_extra_forbid():
    d = _minimal_spec_dict()
    SimulationSpec.model_validate(d)
    d["bogus_field"] = 1
    with pytest.raises(ValidationError):
        SimulationSpec.model_validate(d)


def test_kernel_extra_forbid():
    KernelConfig()
    with pytest.raises(ValidationError):
        KernelConfig(not_a_real_switch=1)


def test_execution_extra_forbid():
    ExecutionConfig()
    with pytest.raises(ValidationError):
        ExecutionConfig(not_a_real_field=1)


def test_band_wavelength_um_sugar():
    b = Band(wavelength_um=(1.5, 1.6), nf=5)
    # equal-frequency sampling: f = [1/lambda_max, 1/lambda_min] ascending
    assert b.f == (1.0 / 1.6, 1.0 / 1.5)
    assert b.f[0] < b.f[1]
    with pytest.raises(ValidationError):
        Band(f=(0.6, 0.7), wavelength_um=(1.5, 1.6))
    with pytest.raises(ValidationError):
        Band(nf=5)


def test_band_ascending_required():
    with pytest.raises(ValidationError):
        Band(f=(0.7, 0.6))


# ---- L3 no-GPU KernelConfig probe -----------------------------------------
@pytest.mark.parametrize(
    "profile",
    [
        "pure_kernel_default_fast1",
        "fe_default_fast1",
        "fe_fast0_f32",
        "fe_fast0_f64",
    ],
)
def test_kernel_defaults_match_oracle(profile):
    oracle = json.loads(_ORACLE.read_text(encoding="utf-8"))
    expected = oracle["profiles"][profile]
    cfg = profile_config(profile)
    snap = effective_snapshot(cfg)
    for section in ("fdtd3d", "fdtd3d_gpu", "fdtd3d_gpu_cpp", "aux_kernels"):
        assert snap[section] == expected[section], f"{profile}/{section} mismatch"


def test_fast_switches_and_flat_b():
    fast = KernelConfig(fast_mode=True, precision="float32")
    assert fast.f32 is True
    assert fast.gpu_block == 64
    # the 11 FAST switches effective under fast_mode
    for name in ("cfs_sparse", "invpal", "korows", "o2", "psi16", "spack", "taildag", "tpersist"):
        assert getattr(fast, name) is True, name
    assert fast.seg == 1
    assert fast.ilp == "auto"
    assert fast.nvrtc_cache is True
    slow = KernelConfig(fast_mode=False, precision="float64")
    assert slow.gpu_block == 256
    assert slow.o2 is False and slow.seg == 0 and slow.ilp == 1
    assert slow.f32 is False


def test_explicit_override_wins_over_fast_default():
    cfg = KernelConfig(fast_mode=True, gpu_block=128, o2=False)
    assert cfg.gpu_block == 128
    assert cfg.o2 is False
    # other FAST switches still resolve to fast defaults
    assert cfg.tpersist is True


def test_dual_config_no_cross_pollution():
    a = KernelConfig(fast_mode=True, precision="float32")
    b = KernelConfig(fast_mode=False, precision="float64")
    assert a.f32 is True and b.f32 is False
    assert a.gpu_block == 64 and b.gpu_block == 256
    # constructing b must not mutate a (no shared global state)
    assert a.o2 is True and b.o2 is False
    assert a.gpu_block == 64


def test_kernel_digest_stable_and_sensitive():
    a = KernelConfig(fast_mode=True, precision="float32")
    b = KernelConfig(fast_mode=True, precision="float32")
    c = KernelConfig(fast_mode=False, precision="float32")
    assert a.digest() == b.digest()
    assert a.digest() != c.digest()


# ---- defaults & env parity --------------------------------------------------
def test_mode_procs_default_none_auto():
    # S2: None (auto) restores the nf>=8 multiprocessing branch; explicit 1 wins.
    assert ExecutionConfig().mode_procs is None
    assert ExecutionConfig(mode_procs=1).mode_procs == 1


def test_pulse_mode_default_lumerical():
    from lightening_fdtd.config import Source

    assert Source().pulse_mode == "lumerical"


def test_numerics_precision_default_float32():
    from lightening_fdtd.config import Numerics

    assert Numerics().precision == "float32"


def test_kernel_env_overrides(monkeypatch):
    monkeypatch.setenv("LFDTD_KERNEL__TPERSIST", "false")
    monkeypatch.setenv("LFDTD_KERNEL__GPU_BLOCK", "128")
    monkeypatch.setenv("LFDTD_KERNEL__GPU_BACKEND", "numba")
    ex = ExecutionConfig()
    assert ex.kernel == {"tpersist": "false", "gpu_block": "128", "gpu_backend": "numba"}
    spec = SimulationSpec.model_validate(_minimal_spec_dict())
    cfg = kernel_config_from_spec(spec, **ex.kernel)
    assert cfg.tpersist is False
    assert cfg.gpu_block == 128
    assert cfg.gpu_backend == "numba"


def test_kernel_env_invalid_key_fails_closed(monkeypatch):
    from lightening_fdtd import errors

    monkeypatch.setenv("LFDTD_KERNEL__NOT_A_SWITCH", "1")
    # R2: fail fast at ExecutionConfig construction with a structured E1007
    with pytest.raises(errors.LfdtdError) as ei:
        ExecutionConfig()
    assert ei.value.code == "E1007"


def test_execution_env_fallback(monkeypatch):
    monkeypatch.setenv("LFDTD_BACKEND", "gpu")
    monkeypatch.setenv("LFDTD_THREADS", "3")
    monkeypatch.setenv("LFDTD_MODE_PROCS", "2")
    monkeypatch.setenv("LFDTD_PORT_PARALLEL", "4")
    monkeypatch.setenv("LFDTD_OUTPUT_DIR", "env_runs")
    ex = ExecutionConfig()
    assert ex.backend == "gpu"
    assert ex.threads == 3
    assert ex.mode_procs == 2
    assert ex.port_parallel == 4
    assert ex.output_dir == "env_runs"
    # explicit init values win over env
    assert ExecutionConfig(threads=1).threads == 1


def test_builtin_default_is_palik_v1():
    spec = SimulationSpec.model_validate(_minimal_spec_dict())
    assert spec.fit_source == "builtin:palik_v1"
    assert spec.geometry.materials["fit_file"] == "builtin:palik_v1"


def test_mode_procs_zero_normalizes_to_auto_and_negative_rejected(monkeypatch):
    assert ExecutionConfig(mode_procs=0).mode_procs is None
    monkeypatch.setenv("LFDTD_MODE_PROCS", "0")
    assert ExecutionConfig().mode_procs is None
    with pytest.raises(ValidationError):
        ExecutionConfig(mode_procs=-1)
    monkeypatch.setenv("LFDTD_MODE_PROCS", "-1")
    with pytest.raises(ValidationError):
        ExecutionConfig()


# ---- R2: unknown LFDTD_* env fail-fast --------------------------------------
def test_unknown_flat_env_fails_fast_with_suggestion(monkeypatch):
    from lightening_fdtd import errors

    monkeypatch.setenv("LFDTD_TPERSIST", "0")
    with pytest.raises(errors.LfdtdError) as ei:
        ExecutionConfig()
    assert ei.value.code == "E1007"
    assert "LFDTD_KERNEL__TPERSIST" in ei.value.hint

    monkeypatch.delenv("LFDTD_TPERSIST")
    monkeypatch.setenv("LFDTD_PRECISION", "float64")
    with pytest.raises(errors.LfdtdError) as ei:
        ExecutionConfig()
    assert "--precision" in ei.value.hint

    monkeypatch.delenv("LFDTD_PRECISION")
    monkeypatch.setenv("LFDTD_TYPO_FOO", "1")
    with pytest.raises(errors.LfdtdError) as ei:
        ExecutionConfig()
    assert ei.value.code == "E1007"


def test_unknown_nested_env_fails_fast(monkeypatch):
    from lightening_fdtd import errors

    monkeypatch.setenv("LFDTD_KERNEL__BOGUS", "1")
    with pytest.raises(errors.LfdtdError) as ei:
        ExecutionConfig()
    assert ei.value.code == "E1007"
    monkeypatch.delenv("LFDTD_KERNEL__BOGUS")
    monkeypatch.setenv("LFDTD_DISTRIBUTED__BOGUS", "1")
    with pytest.raises(errors.LfdtdError) as ei:
        ExecutionConfig()
    assert ei.value.code == "E1007"


def test_documented_env_vars_accepted(monkeypatch):
    monkeypatch.setenv("LFDTD_LANG", "zh-CN")
    monkeypatch.setenv("LFDTD_KERNEL__TPERSIST", "false")
    monkeypatch.setenv("LFDTD_DISTRIBUTED__RANK", "0")
    monkeypatch.setenv("LFDTD_REMOTE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LFDTD_HALO_P2P", "0")
    monkeypatch.setenv("LFDTD_LAUNCH_WAIT", "1")
    ex = ExecutionConfig()
    assert ex.kernel == {"tpersist": "false"}
    assert ex.distributed.rank == 0
