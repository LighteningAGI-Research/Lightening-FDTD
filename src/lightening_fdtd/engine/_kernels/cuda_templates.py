"""CUDA kernel template loading + rendering, and the KernelConfig switch snapshot.

Kernel sources live in ``cuda/*.cu`` / ``cuda/*.cuh`` package assets and are loaded
via importlib.resources (never CWD-relative). Templates use string.Template
``${name}`` placeholders so CUDA braces stay untouched; rendering is deterministic
for a given parameter set, and the NVRTC disk-cache key hashes the rendered source,
so editing a template invalidates cached cubins automatically.
"""

from __future__ import annotations

import re
from functools import cache
from importlib import resources
from string import Template


class _Sw:
    """One-shot switch snapshot for CppState (from KernelConfig)."""


def _switches(cfg) -> _Sw:
    sw = _Sw()
    sw.stream = bool(cfg.stream)
    sw.stream_ch = int(cfg.stream_ch)
    sw.invpal = bool(cfg.invpal)
    sw.korows = bool(cfg.korows)
    sw.o2 = bool(cfg.o2)
    sw.seg = int(cfg.seg)
    sw.seg_dag = bool(cfg.seg_dag)
    sw.seg_fuse = bool(cfg.seg_fuse)
    sw.pdl = bool(cfg.pdl)
    sw.pdl_all = bool(cfg.pdl_all)
    sw.ilp_raw = cfg.ilp
    sw.ilp = 1 if cfg.ilp == "auto" else int(cfg.ilp)
    sw.psi16 = bool(cfg.psi16)
    sw.cfs_uni = bool(cfg.cfs_uni)
    sw.zsplit = bool(cfg.zsplit)
    sw.cfssp_arith = bool(cfg.cfssp_arith)
    sw.fold2d = bool(cfg.fold2d)
    sw.fold2d_n = int(cfg.fold2d_n)
    sw.kalign = bool(cfg.kalign)
    sw.spack = bool(cfg.spack)
    sw.taildag = bool(cfg.taildag)
    sw.tskew = bool(cfg.tskew)
    sw.tskew_split = bool(cfg.tskew_split)
    sw.tpersist = bool(cfg.tpersist)
    sw.tp_bs = int(cfg.tp_bs)
    sw.tp_g = int(cfg.tp_g)
    sw.tp_nt = int(cfg.tp_nt)
    sw.tp_minb = int(cfg.tp_minb)
    sw.tp_noinl = bool(cfg.tp_noinl)
    sw.tp_s = int(cfg.tp_s)
    sw.tp_fuse = bool(cfg.tp_fuse)
    sw.cfssp_i32 = bool(cfg.cfssp_i32)
    sw.cfssp = bool(cfg.cfs_sparse)
    return sw


@cache
def _text(name: str) -> str:
    return (
        resources.files("lightening_fdtd.engine._kernels")
        .joinpath("cuda", name)
        .read_text(encoding="utf-8")
    )


def render(name: str, **kw) -> str:
    """Render a cuda/ template; missing placeholders fail fast (KeyError)."""
    return Template(_text(name)).substitute(kw)


def cx_helpers() -> str:
    return _text("cx.cuh")


def div_helpers() -> str:
    return _text("div.cuh")


def cxp(z) -> str:
    """Complex constant -> cx{re, im} (repr round-trip exact)."""
    z = complex(z)
    return f"cx{{{z.real!r}, {z.imag!r}}}"


def cmul_const(x: str, z) -> str:
    """Multiply cx expression x by a compile-time complex constant z, with the shape
    calibrated for bitwise-identical results.

    Unlike two-variable multiplication, with a constant LLVM + ptxas fuse one half
    into fma and keep the other as mul-sub, and the direction flips with the sign of
    Im z (same-shape PTX may contract again in SASS, so the shape is calibrated by
    result):
      Im z > 0:  re = fma(x.r, c, -x.i*d)   im = fma(x.r, d, x.i*c)
      Im z < 0:  re = fma(x.r, c, +x.i*|d|) im = fma(x.i, c, -x.r*|d|)
    Both branches are bitwise-identical to numba on 8192 random inputs (0 diffs)."""
    c = complex(z)
    xr, xi = f"({x}).x", f"({x}).y"
    if c.imag == 0.0:  # kz = 0 phase is 1+0j: numba usually folds it to a copy
        return f"cx{{__dmul_rn({xr}, {c.real!r}), __dmul_rn({xi}, {c.real!r})}}"
    if c.imag > 0:
        re = f"__fma_rn({xr}, {c.real!r}, -__dmul_rn({xi}, {c.imag!r}))"
        im = f"__fma_rn({xr}, {c.imag!r}, __dmul_rn({xi}, {c.real!r}))"
    else:
        D = repr(-c.imag)
        re = f"__fma_rn({xr}, {c.real!r}, __dmul_rn({xi}, {D}))"
        im = f"__fma_rn({xi}, {c.real!r}, -__dmul_rn({xr}, {D}))"
    return f"cx{{{re}, {im}}}"


def divr(x: str, d: str, y: str, ok3: bool = False, *, f32: bool, cx: bool, div: str) -> str:
    """Counterpart of numba _div: 'recip' -> x*RN(1/d); 'ieee' -> x/d; 'mk' ->
    remainder correction. Complex fields and float32 always use 'recip' (same rule
    as numba's `_DIV == 'recip' or _F32 or _CX`)."""
    if f32 or cx or div == "recip":
        return f"(({x}) * {y})"
    if div == "ieee":
        return f"(({x}) / {d})"
    if div == "mk":
        return f"dev_div3({x}, {d}, {y})" if ok3 else f"dev_div({x}, {d}, {y})"
    raise ValueError(f"gpu_div={div!r}")


_LIT = re.compile(r"(?<![\w.])(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])")
# float32 versions of the explicit-rounding intrinsics (double: __dadd_rn etc.)
_F32MAP = (
    ("__dadd_rn", "__fadd_rn"),
    ("__dmul_rn", "__fmul_rn"),
    ("__fma_rn", "__fmaf_rn"),
    ("__ddiv_rn", "__fdiv_rn"),
)


def f32ify(src: str, on: bool) -> str:
    """float32 variant: replace double with float in field kernels and write float
    literals as (float)(x).

    Why a cast instead of `0.5f`: C++ `0.5f` rounds the decimal straight to float,
    while numba does `f32(0.5)` — decimal to float64 first, then round to float32.
    The two double-round differently for a few values; (float)(<float64 repr>)
    matches numba bit-for-bit."""
    if not on:
        return src
    for a, b in _F32MAP:
        src = src.replace(a, b)
    return _LIT.sub(lambda m: f"(float)({m.group(0)})", src.replace("double", "float"))
