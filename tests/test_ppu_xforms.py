"""CPU-runnable unit tests for native Alibaba PPU support.

Covers the ppu_xforms whitelist / validation (rejecting unknown and wrong-physics
diag_* names with E2001), PPU vs NVIDIA auto-profile resolution, the bitwise-exact
ctfold float32 / float64 hex-literal rendering, runs_of / qtarith, select_mode_row
exactness, and the CUDA 13 / PPU_SDK NVRTC discovery order. No GPU hardware required:
device detection and the shared-library filesystem are mocked where needed.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest

from lightening_fdtd import errors
from lightening_fdtd.config import PPU_AUTO_XFORMS, PPU_XFORM_NAMES, KernelConfig
from lightening_fdtd.engine._kernels import cuda_driver as D
from lightening_fdtd.engine._kernels import cuda_ppu as P


# --------------------------------------------------------------------------- whitelist / validation
@pytest.mark.parametrize(
    "raw,canonical",
    [
        ("auto", "auto"),
        ("off", "off"),
        ("", "off"),
        ("ctfold", "ctfold"),
        ("ctfold,zpack,tmfix,pqpack", "ctfold,zpack,tmfix,pqpack"),
        ("ctdedup,qtarith,i32idx,foldpre", "ctdedup,qtarith,i32idx,foldpre"),
        (" ctfold , zpack ", "ctfold,zpack"),
        (",".join(PPU_XFORM_NAMES), ",".join(PPU_XFORM_NAMES)),
    ],
)
def test_ppu_xforms_accepts_whitelist(raw, canonical):
    assert KernelConfig(ppu_xforms=raw).ppu_xforms == canonical


@pytest.mark.parametrize(
    "raw",
    [
        "diag_nopsi",
        "diag_nozpsi",
        "diag_nopal",
        "diag_allint",
        "diag_nouf",
        "diag_nosample",
        "ctfold,diag_nopsi",
        "bogus",
        "ctfold,bogus",
        "kdft16",
        "CTFOLD",
    ],
)
def test_ppu_xforms_rejects_unknown_and_diag(raw):
    with pytest.raises(errors.LfdtdError) as ei:
        KernelConfig(ppu_xforms=raw)
    exc = ei.value
    assert exc.code == "E2001"
    assert exc.field == "kernel.ppu_xforms"
    assert exc.actual == raw.strip()


def test_ppu_xforms_diag_message_names_wrong_physics():
    with pytest.raises(errors.LfdtdError) as ei:
        KernelConfig(ppu_xforms="diag_allint")
    assert "diag_allint" in ei.value.message
    assert "diag_" in (ei.value.hint or "")


def test_ppu_xforms_default_is_auto():
    assert KernelConfig().ppu_xforms == "auto"


def test_ppu_xforms_validation_via_env_override(monkeypatch):
    # LFDTD_KERNEL__PPU_XFORMS flows through ExecutionConfig.kernel -> KernelConfig.
    from lightening_fdtd.config import ExecutionConfig, kernel_config_from_spec

    monkeypatch.setenv("LFDTD_KERNEL__PPU_XFORMS", "diag_nopsi")
    ex = ExecutionConfig()
    assert ex.kernel.get("ppu_xforms") == "diag_nopsi"
    spec = _minimal_spec()
    with pytest.raises(errors.LfdtdError) as ei:
        kernel_config_from_spec(spec, **ex.kernel)
    assert ei.value.code == "E2001"


def _minimal_spec():
    from lightening_fdtd.config import SimulationSpec

    return SimulationSpec.model_validate(
        {
            "schema": "lightening_fdtd.spec/1",
            "geometry": {
                "layout": {
                    "polygons": [{"layer": 1, "datatype": 0, "points": [[0, 0], [1, 0], [1, 1]]}]
                },
                "stack": {
                    "background": {"model": "const_n", "value": 1.4},
                    "layers": [
                        {
                            "id": "c",
                            "layer": 1,
                            "datatype": 0,
                            "z": [-0.1, 0.1],
                            "material": {"model": "const_n", "value": 3.4},
                        }
                    ],
                },
            },
            "grid": {
                "domain": {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]},
                "mesh": {"kind": "uniform", "res": 10.0},
            },
            "excitation": {"band": {"f": [0.6, 0.7], "nf": 3}},
            "ports": [{"id": "p1", "axis": "x", "pos": -0.5, "sign": -1}],
        }
    )


# --------------------------------------------------------------------------- hardware profile
@pytest.mark.parametrize(
    "name,profile",
    [
        ("PPU-ZW810E", "ppu"),
        ("ppu-zw810e", "ppu"),
        ("PPU", "ppu"),
        ("NVIDIA GeForce RTX 5080", "nvidia"),
        ("NVIDIA A100-SXM4-80GB", "nvidia"),
        ("GeForce RTX 4090", "nvidia"),
        ("", "other"),
        ("Some Other Accelerator", "other"),
    ],
)
def test_hardware_profile(name, profile):
    assert D.hardware_profile(name) == profile


def test_resolve_ppu_defaults_on_ppu(monkeypatch):
    monkeypatch.setattr(P, "active_device_name", lambda: "PPU-ZW810E")
    cfg, name, prof = P.resolve_ppu_config(KernelConfig())
    assert prof == "ppu" and name == "PPU-ZW810E"
    assert cfg.ppu_xforms == ",".join(PPU_AUTO_XFORMS)
    assert cfg.tpersist is False
    assert cfg.cfssp_arith is True
    assert cfg.cfssp_i32 is True


@pytest.mark.parametrize("dev", ["NVIDIA GeForce RTX 5080", "", "Other"])
def test_resolve_keeps_nvidia_defaults(monkeypatch, dev):
    monkeypatch.setattr(P, "active_device_name", lambda: dev)
    base = KernelConfig()
    cfg, _, prof = P.resolve_ppu_config(base)
    assert prof != "ppu"
    assert cfg.ppu_xforms == "off"
    # ZERO change to the NVIDIA defaults.
    assert cfg.tpersist == base.tpersist
    assert cfg.cfssp_arith == base.cfssp_arith
    assert cfg.cfssp_i32 == base.cfssp_i32


def test_resolve_explicit_overrides_win_on_ppu(monkeypatch):
    monkeypatch.setattr(P, "active_device_name", lambda: "PPU-ZW810E")
    cfg = KernelConfig(tpersist=True, cfssp_arith=False, cfssp_i32=False, ppu_xforms="off")
    r, _, _ = P.resolve_ppu_config(cfg)
    assert r.tpersist is True
    assert r.cfssp_arith is False
    assert r.cfssp_i32 is False
    assert r.ppu_xforms == "off"


def test_resolve_explicit_auto_still_resolves_on_ppu(monkeypatch):
    monkeypatch.setattr(P, "active_device_name", lambda: "PPU-ZW810E")
    r, _, _ = P.resolve_ppu_config(KernelConfig(ppu_xforms="auto"))
    assert r.ppu_xforms == ",".join(PPU_AUTO_XFORMS)


def test_resolve_forced_xforms_work_on_nvidia(monkeypatch):
    # Explicit --kernel ppu_xforms=... still applies on NVIDIA for cross-hardware testing.
    monkeypatch.setattr(P, "active_device_name", lambda: "NVIDIA GeForce RTX 5080")
    r, _, _ = P.resolve_ppu_config(KernelConfig(ppu_xforms="ctfold,zpack,tmfix,pqpack"))
    assert r.ppu_xforms == "ctfold,zpack,tmfix,pqpack"


def test_resolve_idempotent(monkeypatch):
    monkeypatch.setattr(P, "active_device_name", lambda: "PPU-ZW810E")
    r1, _, _ = P.resolve_ppu_config(KernelConfig())
    r2, _, _ = P.resolve_ppu_config(r1)
    assert r2.ppu_xforms == r1.ppu_xforms
    assert r2.tpersist == r1.tpersist
    assert r2.cfssp_arith == r1.cfssp_arith


def test_parse_xforms():
    assert P.parse_xforms("off") == ()
    assert P.parse_xforms("") == ()
    assert P.parse_xforms("auto") == ()
    assert P.parse_xforms("ctfold,zpack") == ("ctfold", "zpack")


# --------------------------------------------------------------------------- ctfold f32 / f64 exactness
class _FakeTab:
    def __init__(self, arr):
        self._arr = arr

    def array(self):
        return self._arr


class _FakeState:
    def __init__(self, ct):
        self.ct = _FakeTab(ct)


def _hex_literal(token):
    import re

    m = re.fullmatch(r"\((0x[0-9a-fA-F.]+p[+-]?\d+)(f?)\)", token)
    assert m, token
    return float.fromhex(m.group(1)), m.group(2)


@pytest.mark.parametrize("f32", [True, False])
def test_ctfold_exact_hex_literal(f32):
    dtype = np.float32 if f32 else np.float64
    ct = np.array([0.1, 0.1, 0.1, 0.2, 0.2], dtype)
    t = P.PpuTransforms("ctfold", f32=f32)
    src = "a = CT[0 + m1]; b = CT[3 + i]; c = CT[0 + k];"
    out = t.ctfold(src, _FakeState(ct))
    # constant slices folded; both references to offset 0 folded
    assert "CT[0 + m1]" not in out and "CT[0 + k]" not in out
    assert "CT[3 + i]" not in out
    # metadata stored on the instance, not module globals
    assert set(t._folded) == {0, 3}
    end0, v0 = t._folded[0]
    assert end0 == 3
    lit, suffix = _hex_literal(out.split("a = ")[1].split(";")[0])
    assert suffix == ("f" if f32 else "")
    # the literal round-trips to the exact table value at the working precision
    assert dtype(lit) == ct[0]
    assert dtype(v0) == ct[0]


def test_ctfold_f64_never_truncates_to_f32():
    # a float64 constant not representable in float32 must keep full precision
    val = 0.1234567890123456789
    ct = np.array([val, val], np.float64)
    t = P.PpuTransforms("ctfold", f32=False)
    out = t.ctfold("x = CT[0 + m1];", _FakeState(ct))
    lit, suffix = _hex_literal(out.split("= ")[1].rstrip(";"))
    assert suffix == ""
    assert lit == val  # exact float64, not the float32 rounding
    assert float(np.float32(lit)) != val


def test_ctfold_nonconstant_slice_left_untouched():
    ct = np.array([0.1, 0.2, 0.3], np.float32)
    t = P.PpuTransforms("ctfold", f32=True)
    src = "x = CT[0 + m1];"
    assert t.ctfold(src, _FakeState(ct)) == src
    assert not t._folded


def test_ctfold_instances_do_not_share_state():
    ct = np.array([0.5, 0.5], np.float32)
    a = P.PpuTransforms("ctfold", f32=True)
    b = P.PpuTransforms("ctfold", f32=True)
    a.ctfold("x = CT[0 + m1];", _FakeState(ct))
    assert a._folded and not b._folded


# --------------------------------------------------------------------------- runs_of / qtarith
def test_runs_of():
    assert P.runs_of(np.array([-1, 0, 1, 2, -1, 5, 6])) == [(1, 4, 0), (5, 7, 5)]
    assert P.runs_of(np.array([-1, -1])) == []
    assert P.runs_of(np.array([0, 1, 2])) == [(0, 3, 0)]
    # a descending / non-unit-step segment is still a union of single-element runs
    assert P.runs_of(np.array([0, 2])) == [(0, 1, 0), (1, 2, 2)]
    # negative sentinel other than -1 -> None
    assert P.runs_of(np.array([-2, 0])) is None


def test_qtarith_rewrites_loads_to_arithmetic():
    qt = np.array([-1, 0, 1, 2, -1, -1], np.int64)
    st = _FakeState(None)
    st.qt = _FakeTab(qt)
    t = P.PpuTransforms("qtarith", f32=True)
    src = "q = (i64)QT[0 + m1];"
    out = t.qtarith(src, st)
    assert "(i64)QT[0 + m1]" not in out
    assert out.startswith("q = (i64)(")
    assert 0 in t._qfold
    end, rr = t._qfold[0]
    assert end == 6 and rr == P.runs_of(qt)


def test_qtarith_skips_complex_tables():
    # more than 3 runs -> left as a load
    qt = np.array([0, -1, 2, -1, 4, -1, 6], np.int64)
    st = _FakeState(None)
    st.qt = _FakeTab(qt)
    t = P.PpuTransforms("qtarith", f32=True)
    src = "q = (i64)QT[0 + m1];"
    assert t.qtarith(src, st) == src
    assert not t._qfold


# --------------------------------------------------------------------------- select_mode_row (tmfix)
def test_select_mode_row_picks_most_frequent():
    inv = np.full((6, 4, 5), 7.0, np.float64)
    inv[0, 1, :] = 9.0  # the original (0,1) reference row, on the x-boundary
    tm = P.select_mode_row(inv)
    assert np.array_equal(tm, np.full(5, 7.0))


def test_select_mode_row_keeps_orig_when_most_frequent():
    # row (0,1) is the original reference; make it the most frequent row.
    inv = np.full((6, 4, 5), 9.0, np.float64)
    inv[5, 3, :] = 7.0  # a single minority row
    tm = P.select_mode_row(inv)
    assert np.array_equal(tm, np.full(5, 9.0))


def test_select_mode_row_bitwise_flag_invariance():
    # The kD uniform-row flag is exact equality against tm; whichever row is picked,
    # flagged rows are exactly equal -> iv values unchanged (bitwise).
    rng = np.random.default_rng(0)
    inv = rng.integers(0, 4, size=(8, 6, 7)).astype(np.float64)
    tm = P.select_mode_row(inv)
    flag = np.all(inv == tm[None, None, :], axis=2)
    # every flagged row is exactly the chosen profile
    for i in range(inv.shape[0]):
        for j in range(inv.shape[1]):
            if flag[i, j]:
                assert np.array_equal(inv[i, j, :], tm)


def test_select_mode_row_float32():
    inv = np.full((6, 4, 5), 7.0, np.float32)
    inv[0, 1, :] = 9.0
    tm = P.select_mode_row(inv)
    assert tm.dtype == np.float32
    assert np.array_equal(tm, np.full(5, 7.0, np.float32))


# --------------------------------------------------------------------------- NVRTC discovery order
class _FakeFS:
    """Mock filesystem for _nvrtc_so: a set of existing paths + builtins glob results."""

    def __init__(self, existing, builtins):
        self.existing = set(existing)
        self.builtins = builtins  # dir -> [builtin paths]
        self.loaded = []

    def exists(self, p):
        return p in self.existing

    def glob(self, pat):
        import fnmatch

        d = os.path.dirname(pat)
        base = os.path.basename(pat)
        return [b for b in self.builtins.get(d, []) if fnmatch.fnmatch(os.path.basename(b), base)]

    def cdll(self, path, mode=0):
        self.loaded.append(path)
        return object()


def _setup_nvrtc(monkeypatch, fs, pip_dir, device):
    monkeypatch.setattr(
        D,
        "_site_bin",
        lambda *parts: os.path.join(pip_dir, *parts[1:]) if parts[0] == "cuda_nvrtc" else pip_dir,
    )
    monkeypatch.setattr(D, "active_device_name", lambda: device)
    monkeypatch.setattr(os.path, "exists", fs.exists)
    monkeypatch.setattr("glob.glob", fs.glob)
    monkeypatch.setattr(ctypes, "CDLL", fs.cdll)


def test_nvrtc_prefers_pip_on_nvidia(monkeypatch):
    pip = "/site/nvidia/cuda_nvrtc/lib"
    ppusdk = "/usr/local/PPU_SDK/CUDA_SDK/lib64"
    fs = _FakeFS(
        existing=[f"{pip}/libnvrtc.so.12", f"{ppusdk}/libnvrtc.so.13"],
        builtins={
            pip: [f"{pip}/libnvrtc-builtins.so.12.8"],
            ppusdk: [f"{ppusdk}/libnvrtc-builtins.so.13.0"],
        },
    )
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "NVIDIA GeForce RTX 5080")
    # _site_bin('cuda_nvrtc','lib') must resolve to pip
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    path = D._nvrtc_so()
    assert path == f"{pip}/libnvrtc.so.12"
    assert fs.loaded == [f"{pip}/libnvrtc-builtins.so.12.8"]


def test_nvrtc_prefers_ppu_sdk_on_ppu(monkeypatch):
    pip = "/site/nvidia/cuda_nvrtc/lib"
    ppusdk = "/usr/local/PPU_SDK/CUDA_SDK/lib64"
    fs = _FakeFS(
        existing=[f"{pip}/libnvrtc.so.12", f"{ppusdk}/libnvrtc.so.13"],
        builtins={
            pip: [f"{pip}/libnvrtc-builtins.so.12.8"],
            ppusdk: [f"{ppusdk}/libnvrtc-builtins.so.13.0"],
        },
    )
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "PPU-ZW810E")
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    path = D._nvrtc_so()
    assert path == f"{ppusdk}/libnvrtc.so.13"
    assert fs.loaded == [f"{ppusdk}/libnvrtc-builtins.so.13.0"]


def test_nvrtc_ppu_sdk_when_pip_absent(monkeypatch):
    ppusdk = "/usr/local/PPU_SDK/CUDA_SDK/lib64"
    fs = _FakeFS(
        existing=[f"{ppusdk}/libnvrtc.so.13"],
        builtins={ppusdk: [f"{ppusdk}/libnvrtc-builtins.so.13.0"]},
    )
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    path = D._nvrtc_so()
    assert path == f"{ppusdk}/libnvrtc.so.13"


def test_nvrtc_falls_back_to_system_cuda(monkeypatch):
    cuda = "/usr/local/cuda/lib64"
    fs = _FakeFS(
        existing=[f"{cuda}/libnvrtc.so.12"], builtins={cuda: [f"{cuda}/libnvrtc-builtins.so.12.2"]}
    )
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    path = D._nvrtc_so()
    assert path == f"{cuda}/libnvrtc.so.12"


def test_nvrtc_plain_soname(monkeypatch):
    cuda13 = "/usr/local/cuda-13.0/lib64"
    fs = _FakeFS(
        existing=[f"{cuda13}/libnvrtc.so"],
        builtins={cuda13: [f"{cuda13}/libnvrtc-builtins.so.13.0"]},
    )
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    path = D._nvrtc_so()
    assert path == f"{cuda13}/libnvrtc.so"
    assert fs.loaded == [f"{cuda13}/libnvrtc-builtins.so.13.0"]


def test_nvrtc_not_found_raises(monkeypatch):
    fs = _FakeFS(existing=[], builtins={})
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    with pytest.raises(RuntimeError, match="libnvrtc"):
        D._nvrtc_so()


def test_nvrtc_extra_dirs_searched(monkeypatch):
    extra = "/opt/cuda/lib64"
    fs = _FakeFS(
        existing=[f"{extra}/libnvrtc.so.13"],
        builtins={extra: [f"{extra}/libnvrtc-builtins.so.13.1"]},
    )
    _setup_nvrtc(monkeypatch, fs, "/site/nvidia", "NVIDIA GeForce RTX 5080")
    monkeypatch.setattr(D, "_site_bin", lambda *parts: os.path.join("/site/nvidia", *parts))
    path = D._nvrtc_so(extra_dirs=(extra,))
    assert path == f"{extra}/libnvrtc.so.13"
