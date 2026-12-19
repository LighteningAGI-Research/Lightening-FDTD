"""Kernel decomposition: CUDA template asset loading, render determinism,
NVRTC cache-key separation across switches, and backward-compatible re-exports.

CPU-safe: no CUDA hardware or NVRTC library required (the cache-key hash is a pure
function; GPU-side cache reuse is covered by tests/physics/test_gpu_backend.py).
"""

from __future__ import annotations

import hashlib
from importlib import resources

import pytest

from lightening_fdtd.config import KernelConfig
from lightening_fdtd.engine._kernels import cuda_driver as CD
from lightening_fdtd.engine._kernels import cuda_templates as T
from lightening_fdtd.engine._kernels import fdtd3d, fdtd3d_gpu_cpp

_CUDA_ASSETS = [
    "bump.cu",
    "bump_to.cu",
    "cx.cuh",
    "div.cuh",
    "fold_blk.cu",
    "persist4.cu",
    "persist7.cu",
    "persist_zr.cu",
    "red.cu",
    "sample2_plain.cu",
    "sample2_spack.cu",
    "sampleE.cu",
    "sampleH.cu",
    "sample_s.cu",
    "sample_s_dev.cu",
    "src_device.cu",
    "src_kernel.cu",
]


def test_cuda_assets_packaged_and_loadable():
    pkg = resources.files("lightening_fdtd.engine._kernels").joinpath("cuda")
    for name in _CUDA_ASSETS:
        text = pkg.joinpath(name).read_text(encoding="utf-8")
        assert text.strip(), name
        assert T._text(name) == text


def test_render_deterministic_and_parameter_sensitive():
    kw = dict(hc="1", ec="0", kdftm1=7, nsH=3, nsE=4, ntot=5)
    a = T.render("bump.cu", **kw)
    b = T.render("bump.cu", **kw)
    assert a == b
    assert T.render("bump.cu", **{**kw, "nsH": 9}) != a
    assert "kBump" in a and "C[1] += 3;" in a


def test_render_missing_placeholder_fails_fast():
    with pytest.raises(KeyError):
        T.render("bump.cu", hc="1")


def test_bump_render_matches_legacy_fstring():
    # Byte-exact pin of the pre-decomposition inline f-string (fdtd3d_gpu_cpp._cpp_stepctr).
    hc, ec, nsH, nsE, ntot = "1", "((C[6] % 2) == 0)", 3, 4, 5
    kdft = 8
    legacy = f"""
extern "C" __global__ void kBump(i64* __restrict__ C) {{
  if (blockIdx.x == 0 && threadIdx.x == 0) {{
    if ({hc}) {{ C[7] = C[3]; C[4] = (C[4] + 1) & {kdft - 1}; }}
    if ({ec}) {{ C[8] = C[3]; C[5] = (C[5] + 1) & {kdft - 1}; }}
    C[0] += 1;
    C[1] += {nsH};
    C[2] += {nsE};
    C[3] += {ntot};
    C[6] += 1;
  }}
}}"""
    assert T.render("bump.cu", hc=hc, ec=ec, kdftm1=kdft - 1, nsH=nsH, nsE=nsE, ntot=ntot) == legacy


def test_src_render_matches_legacy_fstring_across_precision():
    for cty, p0, p1, zero in (
        ("double", "double* __restrict__", "const double* __restrict__", "0.0"),
        ("float", "float* __restrict__", "const float* __restrict__", "0.0"),
        ("cx", "cx* __restrict__", "const cx* __restrict__", "cx{0.0, 0.0}"),
    ):
        nm, slot, segp = "kSrcH", 1, ""
        segh = "  const int p = blockIdx.x * blockDim.x + threadIdx.x;\n  if (p >= 7) return;"
        s_sub = "s = s - val;"
        legacy = f"""
extern "C" __global__ void {nm}(
    {p0} S0, {p0} S1, {p0} S2,
    {p0} F0, {p0} F1, {p0} F2,
    const int* __restrict__ TC, const i64* __restrict__ TL, const i64* __restrict__ TS,
    const i64* __restrict__ TP, const int* __restrict__ SID, const {p1} CW,
    const double* __restrict__ VT, const i64* __restrict__ CTR{segp})
{{
{segh}
  const i64 ro = CTR[{slot}];
  const i64 l = TL[p];
  const i64 ls = TS[p];
  const int c = TC[p];
  {cty} s = {zero}, f = {zero};
  if (c == 0) {{ if (ls >= 0) s = S0[ls]; f = F0[l]; }}
  else if (c == 1) {{ if (ls >= 0) s = S1[ls]; f = F1[l]; }}
  else {{ if (ls >= 0) s = S2[ls]; f = F2[l]; }}
  for (i64 q = TP[p]; q < TP[p + 1]; ++q) {{
    const {cty} val = CW[q] * VT[ro + SID[q]];
    {s_sub}
    f = f - val;
  }}
  if (c == 0) {{ if (ls >= 0) S0[ls] = s; F0[l] = f; }}
  else if (c == 1) {{ if (ls >= 0) S1[ls] = s; F1[l] = f; }}
  else {{ if (ls >= 0) S2[ls] = s; F2[l] = f; }}
}}"""
        rendered = T.render(
            "src_kernel.cu",
            nm=nm,
            p0=p0,
            p1=p1,
            segp=segp,
            segh=segh,
            slot=slot,
            cty=cty,
            zero=zero,
            s_sub=s_sub,
        )
        assert rendered == legacy
        # f32 variant goes through f32ify exactly like the host path
        if cty == "float":
            assert T.f32ify(rendered, True) == T.f32ify(legacy, True)


def test_f32ify_double_rounding_and_intrinsics():
    src = "double x = 0.1 + __dmul_rn(a, b); __fma_rn(c, d, e); __dadd_rn(f, g); __ddiv_rn(h, i);"
    out = T.f32ify(src, True)
    assert "float x" in out and "double" not in out
    assert "(float)(0.1)" in out
    assert "__fmul_rn" in out and "__fmaf_rn" in out and "__fadd_rn" in out and "__fdiv_rn" in out
    assert T.f32ify(src, False) == src


def test_cache_key_deterministic_and_source_sensitive():
    src = T.render("bump.cu", hc="1", ec="0", kdftm1=7, nsH=3, nsE=4, ntot=5).encode()
    k1 = CD.cache_key(src, "sm_120", ("-I/x",), "12.9")
    k2 = CD.cache_key(src, "sm_120", ("-I/x",), "12.9")
    assert k1 == k2
    # editing the rendered source (e.g. a template edit or a different switch) invalidates the key
    other = T.render("bump.cu", hc="1", ec="0", kdftm1=7, nsH=3, nsE=4, ntot=6).encode()
    assert CD.cache_key(other, "sm_120", ("-I/x",), "12.9") != k1
    assert CD.cache_key(src, "sm_90", ("-I/x",), "12.9") != k1
    assert CD.cache_key(src, "sm_120", (), "12.9") != k1
    assert CD.cache_key(src, "sm_120", ("-I/x",), "13.0") != k1
    # pin the exact hash construction (format stability of the on-disk cache)
    h = hashlib.sha256()
    for part in (src, b"sm_120", b"-I/x", b"12.9"):
        h.update(part)
        h.update(b"\x00\x01")
    assert k1 == h.hexdigest()


def test_cache_key_separates_precision_and_dispersive_switches():
    # f32 vs f64 field kernels render different sources -> different cache keys
    f64 = T.render(
        "src_kernel.cu",
        nm="kSrcH",
        p0="double* __restrict__",
        p1="const double* __restrict__",
        segp="",
        segh="  //x",
        slot=1,
        cty="double",
        zero="0.0",
        s_sub="s = s - val;",
    )
    f32 = T.f32ify(
        T.render(
            "src_kernel.cu",
            nm="kSrcH",
            p0="double* __restrict__",
            p1="const double* __restrict__",
            segp="",
            segh="  //x",
            slot=1,
            cty="double",
            zero="0.0",
            s_sub="s = s - val;",
        ),
        True,
    )
    assert f64 != f32
    assert CD.cache_key(f64.encode(), "sm_120", (), "12.9") != CD.cache_key(
        f32.encode(), "sm_120", (), "12.9"
    )
    # dispersive CFS path drops the split-field source subtraction
    cfs = T.render(
        "src_kernel.cu",
        nm="kSrcH",
        p0="double* __restrict__",
        p1="const double* __restrict__",
        segp="",
        segh="  //x",
        slot=1,
        cty="double",
        zero="0.0",
        s_sub="",
    )
    assert cfs != f64
    # tpersist segmented vs plain source kernels differ by the p0/p1 range params
    seg = T.render(
        "src_kernel.cu",
        nm="kSrcH",
        p0="double* __restrict__",
        p1="const double* __restrict__",
        segp=", const int p0, const int p1",
        segh="  //seg",
        slot=1,
        cty="double",
        zero="0.0",
        s_sub="s = s - val;",
    )
    assert seg != f64


def test_switches_snapshot_fast_mode_defaults():
    fast = T._switches(KernelConfig(fast_mode=True))
    slow = T._switches(KernelConfig(fast_mode=False))
    assert fast.tpersist and not slow.tpersist
    assert fast.seg == 1 and slow.seg == 0
    for name in ("stream", "seg", "ilp", "tp_bs", "tp_g", "tp_nt", "cfssp", "psi16"):
        assert hasattr(fast, name)


def test_persist_templates_render():
    kw = dict(
        cs="  if (kd == 0) return 4;\n",
        off_lg=80,
        n0=9,
        BP=256,
        minb="",
        tk_off=126,
        per=28,
        cH="dH();",
        cD="dD();",
        NT=4,
        cSH="dSrcH();",
        cSE="dSrcE();",
        rsec="",
        osec="",
        cS="dSamp();",
    )
    s7 = T.render("persist7.cu", **kw)
    assert "kQ" in s7 and "__launch_bounds__(256)" in s7
    s4 = T.render("persist4.cu", **{**kw, "lastlag": 7, "srcH": "", "srcE": "", "kr": ""})
    assert s4 != s7 and "kd / 4" in s4
    assert T.render("persist_zr.cu").startswith('extern "C" __global__ void kZr')


def test_fdtd3d_reexports_identity():
    from lightening_fdtd.engine._kernels import monitors, pml_shell, shapes

    assert fdtd3d.Box is shapes.Box
    assert fdtd3d.Sphere is shapes.Sphere
    assert fdtd3d.Prism is shapes.Prism
    assert fdtd3d.Shape3 is shapes.Shape3
    assert fdtd3d.AX == shapes.AX == "xyz"
    assert fdtd3d.layer_stack is shapes.layer_stack
    assert fdtd3d.cell_average3 is shapes.cell_average3
    assert fdtd3d.point_eps3 is shapes.point_eps3
    assert fdtd3d._area_frac_many is shapes._area_frac_many
    assert fdtd3d._PmlPiece is pml_shell._PmlPiece
    assert fdtd3d._PmlShell is pml_shell._PmlShell
    assert fdtd3d.pml_min_layers is pml_shell.pml_min_layers
    assert fdtd3d.pole_avg_mode is pml_shell.pole_avg_mode
    assert fdtd3d.pml_mat_mode is pml_shell.pml_mat_mode
    assert fdtd3d.pml_mat_fc is pml_shell.pml_mat_fc
    assert fdtd3d._pml_mat_fc_resolve is pml_shell._pml_mat_fc_resolve
    assert fdtd3d.pml_mat_split is pml_shell.pml_mat_split
    assert fdtd3d.PML_MAT_FC_DEFAULT == pml_shell.PML_MAT_FC_DEFAULT
    assert fdtd3d.PML_MAT_EPS_MIN == pml_shell.PML_MAT_EPS_MIN
    assert fdtd3d._PlaneDFT is monitors._PlaneDFT
    assert fdtd3d._plane is monitors._plane
    assert fdtd3d._LazyE is monitors._LazyE
    # stepping mixins are part of Sim3D's MRO
    from lightening_fdtd.engine._kernels.cpp_stepping import CppStepping
    from lightening_fdtd.engine._kernels.stepping import NumbaStepping

    assert issubclass(fdtd3d.Sim3D, NumbaStepping)
    assert issubclass(fdtd3d.Sim3D, CppStepping)


def test_fdtd3d_gpu_cpp_reexports_identity():
    assert fdtd3d_gpu_cpp.nvrtc_compile is CD.nvrtc_compile
    assert fdtd3d_gpu_cpp._nvrtc_compile_raw is CD._nvrtc_compile_raw
    assert fdtd3d_gpu_cpp._Drv is CD._Drv
    assert fdtd3d_gpu_cpp._ptr is CD._ptr
    assert fdtd3d_gpu_cpp._h2d is CD._h2d
    assert fdtd3d_gpu_cpp._Args is CD._Args
    assert fdtd3d_gpu_cpp._chk is CD._chk
    assert fdtd3d_gpu_cpp._site_bin is CD._site_bin
    assert fdtd3d_gpu_cpp._nvrtc_cache_dir is CD._nvrtc_cache_dir
    assert fdtd3d_gpu_cpp._Sw is T._Sw
    assert fdtd3d_gpu_cpp._switches is T._switches
    from lightening_fdtd.engine._kernels.fdtd3d_gpu import GPUState

    assert issubclass(fdtd3d_gpu_cpp.CppState, GPUState)
    for name in ("attach", "step", "sync", "CppState"):
        assert callable(getattr(fdtd3d_gpu_cpp, name))


def test_module_line_budgets():
    import inspect

    host = inspect.getsource(fdtd3d_gpu_cpp)
    assert len(host.splitlines()) < 1500
    core = inspect.getsource(fdtd3d)
    assert len(core.splitlines()) < 1600


def test_src_table_vectorized_bitwise_matches_scalar():
    import numpy as np

    from lightening_fdtd.engine._kernels import fdtd3d_gpu as G
    from lightening_fdtd.engine._kernels.modes3d import TabPulse

    dt = 0.01
    t = np.arange(4000) * dt
    v = np.exp(-(((t - 2.0) / 0.5) ** 2)) * np.cos(2 * np.pi * 0.65 * t)
    srcs = [
        {"amp": 1.3, "pulse": TabPulse(dt, v)},
        {"amp": -0.7, "pulse": TabPulse(dt * 1.0000001, v * 0.5)},
    ]

    class Stub:
        pass

    st = Stub()
    st.src = srcs
    st.sim = Stub()
    st.sim.dt = dt
    st._srcval = G.GPUState._srcval.__get__(st)
    M = {"ns": 2, "idx": [0, 1]}
    for kind in "HE":
        for n0 in (0, 512, 3584):  # includes out-of-range tail (zeros)
            vec = fdtd3d_gpu_cpp.CppState._src_table(st, M, n0, kind)
            sca = np.empty((512, 2))
            for r in range(512):
                nn = n0 + r
                tt = nn * dt if kind == "H" else (nn + 0.5) * dt
                for m, q in enumerate(M["idx"]):
                    sca[r, m] = st._srcval(srcs[q], tt)
            assert np.array_equal(vec, sca), (kind, n0)

    # non-TabPulse pulses fall back to the scalar path (unchanged behavior)
    class Gauss:
        def __call__(self, tt):
            return float(np.exp(-(((tt - 2.0) / 0.5) ** 2)))

    st.src = [{"amp": 1.0, "pulse": Gauss()}]
    M1 = {"ns": 1, "idx": [0]}
    vec = fdtd3d_gpu_cpp.CppState._src_table(st, M1, 0, "H")
    assert vec.shape == (512, 1)
    assert vec[200, 0] == pytest.approx(np.exp(-((((200 * dt) - 2.0) / 0.5) ** 2)))
