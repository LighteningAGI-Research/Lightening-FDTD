"""Sim3D GPU backend (CUDA C++): NVRTC compilation + CUDA Graph launch.

Why not nvcc: target deployment machines have no nvcc, no MSVC and no Windows SDK.
NVRTC compiles device code only and needs no host compiler, so this path runs with
zero installation.

Launch model (measured): numba ~800 us/step; 7x cuLaunchKernel 25.9 us/step;
1x cuGraphLaunch 3.25 us host / 5.92 us wall. Each Python step therefore issues a
single cuGraphLaunch: the whole step's kernel sequence is captured into one graph at
construction time and never changes afterwards.

Relationship to the numba backend: all GPUState table construction is reused
(_pol_prep / _Tab / _SMap / _prep_sources / _prep_planes / _phases are shape/geometry
logic, independent of codegen); only kernel generation and step orchestration are
replaced. Both backends share the same index and table-offset conventions, which is
what makes bitwise comparison meaningful.

Per-step scalars (graph params are frozen after cuGraphInstantiate, but a few values
change every step) use scheme a: a device-side counter. A 1-thread kBump at the graph
tail advances 9 i64 slots on the device; the other kernels read them:

    CTR[0]  n - ph0            step number relative to the current block start
    CTR[1]  (n - ph0)*ns_H     H source value-table row offset
    CTR[2]  (n - ph0)*ns_E     E source value-table row offset
    CTR[3]  (n - ph0)*ntot     phase-table row offset
    CTR[4]  H slot 0..7        flux-plane sample slot (wraps &7 only on H sample steps)
    CTR[5]  E slot 0..7        same for E (sample steps differ when DFT decim > 1)
    CTR[6]  n                  absolute step number for the decimation predicate
    CTR[7]  phase row of the latest H sample (fold: ro = CTR[7] - (cnt-1)*D*ntot)
    CTR[8]  phase row of the latest E sample

kBump sits at the graph tail, so during step n every kernel reads step-n values; the
counter only advances to n+1 after the graph completes. Consecutive graph launches on
the same stream are ordered, so nothing tears. The hot path is 1 driver call, 0 H2D.

Module map:
  cuda_driver.py    CUDA Driver API + NVRTC compiler / disk cache
  cuda_templates.py template loading/rendering + _Sw/_switches + f32/cx/div helpers
  cuda_codegen.py   FieldCodegen mixin: geometry-driven kH/kD/kO/kR/kImg generation
  cuda_graph.py     GraphBuilder mixin: src/sample/fold kernels, segmentation, graphs
  cuda/*.cu/*.cuh   packaged kernel templates (importlib.resources)
This file keeps CppState lifecycle, device buffers, reductions, stepping and the
attach/step/sync entry points. All previously importable names are re-exported.
"""

from __future__ import annotations

import ctypes
import os
import re
from ctypes import byref, c_void_p

import numpy as np

from . import cuda_ppu
from . import cuda_templates as T
from . import fdtd3d_gpu as G
from .cuda_codegen import _M, FieldCodegen
from .cuda_driver import (
    _Args,
    _chk,
    _Drv,
    _h2d,
    _nvrtc_cache_dir,
    _nvrtc_compile_raw,
    _nvrtc_dll,
    _nvrtc_open,
    _nvrtc_so,
    _ptr,
    _site_bin,
    nvrtc_compile,
)
from .cuda_graph import GraphBuilder
from .cuda_templates import _Sw, _switches

AX = G.AX

__all__ = [
    "AX",
    "_M",
    "_Sw",
    "_switches",
    "_site_bin",
    "_nvrtc_dll",
    "_nvrtc_so",
    "_nvrtc_open",
    "_nvrtc_cache_dir",
    "nvrtc_compile",
    "_nvrtc_compile_raw",
    "_chk",
    "_Drv",
    "_ptr",
    "_h2d",
    "_Args",
    "CppState",
    "attach",
    "step",
    "sync",
]


class CppState(FieldCodegen, GraphBuilder, G.GPUState):
    """C++-kernel version of GPUState: reuses all table construction, replaces
    kernel generation and step orchestration."""

    def __init__(self, sim) -> None:
        cfg, _, _ = cuda_ppu.resolve_ppu_config(sim.cfg)
        self._sw = _switches(cfg)
        self._ph0 = None  # current 512-step block start = row 0 of the phase/source tables
        self._slotH = 0  # host mirror of CTR[4] (H sample slot)
        self._slotE = 0  # host mirror of CTR[5] (E sample slot)
        self._f32 = (
            cfg.precision == "float32"
        )  # float32 variant: float fields, (float)(f64 repr) literals
        # Native PPU transforms (None on NVIDIA / off -> zero source or host-buffer changes).
        self._ppu = (
            cuda_ppu.PpuTransforms(cfg.ppu_xforms, f32=self._f32)
            if cuda_ppu.parse_xforms(cfg.ppu_xforms)
            else None
        )
        self._src_lines = []  # kernels appended after the field kernels (compile stage 2)
        self._mods = []  # keep CUmodules alive: CUfunction handles alone may let them unload
        super().__init__(sim)
        self._build_graph()

    # ------------------------------------------------- generation (stage 1: field kernels)
    def _gen_and_compile(self, cuda) -> None:
        sim = self.sim
        # Field type: real double, or cx for Bloch complex fields (= numba complex128, same (re, im) layout).
        self.cty = "cx" if self.cx else "double"
        self.cptr = (
            ("cx* __restrict__", "const cx* __restrict__")
            if self.cx
            else ("double* __restrict__", "const double* __restrict__")
        )
        self.zero = "cx{0.0, 0.0}" if self.cx else "0.0"
        # Real coefficient tables (CT / INV / SQ / RV / VT) stay double: Bloch only turns the fields
        # into cx; numba keeps these tables float64 too, and mixing types degrades to complex
        # multiplies that break bitwise parity.
        self.rptr = "const double* __restrict__"

        self.ut = G._Tab(
            np.float64
        )  # base __init__ reads self.ut.array() (off-diagonal; empty yet)
        self.kimg = []
        self.smap = {}
        self.fn = {}
        self._src_fn = {}
        self._ko = {}

        self._pre = ["typedef long long i64;", ""]
        # CFS stretched-coordinate PML (pml_disp='cfs'): the split branch
        # becomes a psi recursion; S stores psi_b1 and R stores psi_b2 (same compressed layout).
        # When disabled, the generated source is byte-identical to the pre-CFS path.
        self._cfs = getattr(sim, "pml_disp", "off") == "cfs"
        self._cfssp = bool(self._sw.cfssp and self._cfs)
        # sim.psi16 = False (set by psi16_auto from the integration length): no half-precision psi this run.
        # The near-DC part of f16 rounding error does not decay in CFS-PML and accumulates linearly
        # with step count (r80 t400 end-state reached 14-27% of peak).
        self._psi16 = bool(
            self._sw.psi16
            and self._cfssp
            and self._f32
            and not self.cx
            and getattr(sim, "psi16", True) is not False
        )
        self._psp = {}
        self._stream = self._sw.stream
        self._invpal = self._sw.invpal
        self._korows = self._sw.korows
        self._ix_host = [
            None,
            None,
            None,
        ]  # O3: per-component 1-byte palette codes (uploaded in _build_graph)
        self.palinfo = {}
        self.korows_info = {}
        self._o2 = self._sw.o2
        # With O2 + CFS sparse psi, O2 extends into the PML (_o2pml branch in _cpp_D)
        self._o2pml = bool(
            self._sw.o2 and self._sw.cfssp and getattr(sim, "pml_disp", "off") == "cfs"
        )
        self._seg = self._sw.seg
        # Multi-GPU overlap: when Sim3DMPI sets sim.gpu_xsplit, kH gains an x-layer origin i0 and
        # build_split splits kH into inner/boundary graphs after the first step. SEG / STREAM / ZSPLIT
        # change kH's launch structure and are incompatible -> no i0, no split (Sim3DMPI falls back to
        # exchange-after-full-step; numerics unchanged). Single-GPU default kH source is byte-identical.
        self._xsplit = bool(
            getattr(sim, "gpu_xsplit", False)
            and not (self._sw.seg or self._sw.stream or self._sw.zsplit)
        )
        # With SEG, kH/kD already carry i0: overlap uses _build_split_seg (segment bounds aligned to the
        # overlap layers; inner kH+kD both go into graph A). Launch orchestration only, source unchanged;
        # STREAM (in-block x loop, no i0) and SEG_FUSE/SEG_DAG (different node structure) unsupported.
        self._xsplit_seg = bool(
            getattr(sim, "gpu_xsplit", False)
            and self._sw.seg
            and not (self._sw.stream or self._sw.seg_fuse or self._sw.seg_dag)
        )
        self._fold2d = self._sw.fold2d
        self.kalign_info = {}
        # Static prerequisites for cross-step segmentation (DECIM/Bloch re-checked in _build_graph);
        # kO's row-origin parameter r0 must be fixed in stage 1
        self._tskew = bool(
            (self._sw.tskew or self._sw.tpersist)
            and self._seg
            and not (
                self._stream
                or self._sw.seg_fuse
                or self._sw.seg_dag
                or self._sw.zsplit
                or self._sw.pdl
                or self._sw.pdl_all
                or self.cx
            )
        )
        # Persistent-kernel variant: with P ping-pong (f64 dispersive, non-incremental) the two steps'
        # kD params differ -> unsupported, fall back to single-step
        self._tpersist = bool(
            self._sw.tpersist and self._tskew and not (self.pol and not self.pinc)
        )
        self._ko_r0 = bool(self._tskew and self._korows)
        assert not (self._seg and self._stream), "seg and stream cannot both be enabled"
        self.seginfo = {}
        self._o2_mask = [None, None, None]
        self.o2info = {}
        if self.cx:
            self._pre.append(self._cx_helpers())
        if self.div == "mk" and not (self._f32 or self.cx):
            self._pre.append(self._div_helpers())

        # Stage 1: kH / kD. Must run first: the QT/UF tables are registered here and uploaded by the base.
        src = list(self._pre)
        self._gfs = {"H": [], "D": []}
        self._zg = {}
        self._gkind = "H"
        LH = self._cpp_H()
        self._gkind = "D"
        LD = self._cpp_D()
        if self._sw.kalign:
            kdefs = []
            LH = self._kalign(LH, "H", kdefs)
            LD = self._kalign(LD, "D", kdefs)
            src += kdefs
        src += LH + LD
        self._zs = bool(self._sw.zsplit)
        if self._zs:
            for kind, Lk in (("H", LH), ("D", LD)):
                for v in ("zi", "zp"):
                    src += self._zvar(Lk, kind, v)
        if self._seg and self._sw.seg_fuse:
            src += self._fuse_hd(LH, LD)
        self._cpp_offdiag()  # register UT/CT segments + source (stage 2); leaves the 6-entry od box for kD
        if self.kalign_info:
            import sys

            print(
                f"[lfdtd] kalign=1: (j,k) mapping aligned to z-PML {self.kalign_info}",
                file=sys.stderr,
                flush=True,
            )
        if self._korows and self.korows_info:
            import sys

            print(
                f"[lfdtd] korows=1: kO active rows {self.korows_info}", file=sys.stderr, flush=True
            )
        self.cpp_source = self._f32ify("\n".join(src)) + "\n"
        if (
            self._stream or self._invpal
        ):  # leave a trace so gate logs confirm the new path was taken
            import sys

            if self._stream:
                print(
                    f"[lfdtd] stream=1: kH/kD streamed along x, {self._chH}/{self._chD} layers per block, "
                    f"grid H {tuple(self.gH)} D {tuple(self.gD)}",
                    file=sys.stderr,
                    flush=True,
                )
            if self._invpal:
                print(
                    f"[lfdtd] invpal=1: eps^-1 palette {self.palinfo}", file=sys.stderr, flush=True
                )
        if self._o2:
            import sys

            print(
                f"[lfdtd] o2=1: fraction of cells stepping E directly {self.o2info}",
                file=sys.stderr,
                flush=True,
            )
        self._load(
            self.cpp_source,
            ["kH", "kD"]
            + (["kHD"] if (self._seg and self._sw.seg_fuse) else [])
            + (["kHzi", "kHzp", "kDzi", "kDzp"] if self._zs else []),
        )

    # ---------------------------------------------------------------- compile + load module
    def _load(self, src: str, names) -> None:
        d = _Drv.get()
        if self._ppu is not None:
            src = self._ppu.apply(src, self)
        dbg = self.sim.cfg.cpp_dump
        if dbg:
            with open(dbg, "w", encoding="utf-8") as fh:
                fh.write(src)
        # NVRTC has no default header search path (not even <cstdint>), so the sources use no standard
        # headers; only the pip CUDA include dir is mounted, for cases that truly need __ldg/fma decls.
        inc = _site_bin("cuda_nvcc", "include")
        opts = ["-I" + inc] if os.path.isdir(inc) else []
        if self._sw.pdl_all:
            pro = ' asm volatile("griddepcontrol.launch_dependents;"); asm volatile("griddepcontrol.wait;" ::: "memory");'
            src = re.sub(
                r'(extern "C" __global__ void (?:__launch_bounds__\(\d+\) )?\w+\([^{;]*?\))\s*\{(?!\s*asm volatile\("griddepcontrol)',
                lambda m: m.group(1) + "\n{" + pro,
                src,
            )
        cubin = nvrtc_compile(
            src.encode(),
            d.arch,
            opts,
            cfg=self.sim.cfg,
            extra_dirs=tuple(self.sim.cfg.cuda_extra_dirs),
        )
        mod = d.chk(d.drv.cuModuleLoadData(cubin), "cuModuleLoadData")
        self._mods.append(mod)
        for nm in names:
            self.fn[nm] = d.chk(d.drv.cuModuleGetFunction(mod, nm.encode()), f"getFunction {nm}")

    def sync(self) -> None:
        """With O2, device-side D is no longer updated on O2 cells: after copyback, rebuild it on the
        host as D = E / eps^-1 so sim.Dfull stays a meaningful field (diagnostics, restarts).
        With O2 off this is exactly the base class. With pqpack the interleaved P/Pp buffer is
        unpacked for the base copyback and restored afterwards."""
        was = self.dirty
        ppu = self._ppu
        if ppu is not None:
            ppu.pqpack_unpack(self)
        try:
            super().sync()
            if was and self._cfssp:
                self._psp_sync()
            if not (was and self._o2 and any(m is not None for m in self._o2_mask)):
                return
            sim = self.sim
            raw = dict.__getitem__
            for a, c in enumerate(AX):
                m = self._o2_mask[a]
                if m is None:
                    continue
                Dh = raw(sim.Dfull, c)
                Eh = raw(sim.E, "E" + c)
                iv = sim._inv["E" + c]
                m = m & (iv != 0)  # PEC (eps^-1 = 0) cells: E stays 0, keep D as-is
                Dh[m] = Eh[m] / iv[m]
        finally:
            if ppu is not None:
                ppu.pqpack_restore(self)

    # ---------------------------------------------------------------- 512-step block resources
    def _alloc_blocks(self) -> None:
        """Allocate resident device buffers for the source-value and phase tables (512 rows per block)."""
        d = _Drv.get()
        self._vt = {}
        isz = 4 if self._f32 else 8
        for kind in "HE":
            M = self.merged.get(kind)
            self._vt[kind] = (
                0
                if M is None
                else int(d.chk(d.drv.cuMemAlloc(G._CHUNK * M["ns"] * isz), f"vt alloc {kind}"))
            )
        self._phbuf = {}
        if self.ntot:
            need = G._CHUNK * self.ntot * 8
            for kind in "HE":
                self._phbuf[kind] = (
                    int(d.chk(d.drv.cuMemAlloc(need), f"ph r {kind}")),
                    int(d.chk(d.drv.cuMemAlloc(need), f"ph i {kind}")),
                )
        self.ph = dict(self._phbuf)

    def _upload_src(self, n0: int) -> None:
        """Fill the source-value table (steps n0 .. n0+511). Same formula as numba _apply_src:
        H at n*dt, E at (n+1/2)*dt."""
        for kind in "HE":
            M = self.merged.get(kind)
            if M is None:
                continue
            _h2d(self._vt[kind], self._src_table(M, n0, kind).astype(self.fdt))

    def _src_table(self, M, n0: int, kind: str) -> np.ndarray:
        from .modes3d import TabPulse

        sim = self.sim
        srcs = [self.src[q] for q in M["idx"]]
        vt = np.empty((G._CHUNK, M["ns"]))
        if all(isinstance(s["pulse"], TabPulse) and np.isrealobj(s["amp"]) for s in srcs):
            # Bitwise-identical vectorization of the scalar loop below: TabPulse is a pure table
            # lookup at m = round(2*t/dt), so the same IEEE operations run elementwise here.
            nn = n0 + np.arange(G._CHUNK)
            tt = nn * sim.dt if kind == "H" else (nn + 0.5) * sim.dt
            for m, s in enumerate(srcs):
                p = s["pulse"]
                mi = np.round(2 * tt / p.dt).astype(np.int64)
                ok = (mi >= 0) & (mi < p.v.size)
                vals = np.zeros(G._CHUNK)
                if p.v.size:
                    vals[ok] = np.asarray(p.v[mi[ok]], dtype=np.float64)
                vt[:, m] = float(s["amp"]) * vals
            return vt
        for r in range(G._CHUNK):
            nn = n0 + r
            tt = nn * sim.dt if kind == "H" else (nn + 0.5) * sim.dt
            for m, q in enumerate(M["idx"]):
                vt[r, m] = self._srcval(self.src[q], tt)
        return vt

    def _phase_arrays(self, n0: int):
        sim = self.sim
        n = np.arange(n0, n0 + G._CHUNK)
        out = {}
        for kind, t in (("H", (n + 0.5) * sim.dt), ("E", (n + 1) * sim.dt)):
            w = sim.dt * self.decim if self.decim > 1 else sim.dt
            rows = [np.exp(2j * np.pi * f[None, :] * t[:, None]) * w for f in self.fg]
            P = np.concatenate(rows, axis=1).reshape(-1)
            out[kind] = (np.ascontiguousarray(P.real), np.ascontiguousarray(P.imag))
        return out

    def _phases(self, n0: int) -> None:
        """Phases for steps n0 .. n0+CHUNK-1 (same formula as numba _phases), written straight into the
        resident buffers.

        ph_prefetch (default on): the next block's phase table is precomputed in a background thread
        (same numpy code, bitwise-identical values), so entering the next block only uploads. Without
        it the host stalled ~50 ms every 512 steps computing exp while the GPU queue drained idle."""
        nx = getattr(self, "_ph_next", None)
        if nx is not None and nx[0] == n0:
            nx[1].join()
            arrs = nx[2]
        else:
            arrs = self._phase_arrays(n0)
        for kind in "HE":
            _h2d(self._phbuf[kind][0], arrs[kind][0])
            _h2d(self._phbuf[kind][1], arrs[kind][1])
        self.ph0 = n0
        self._ph_next = None
        if self.sim.cfg.ph_prefetch:
            import threading

            box = {}
            n1 = n0 + G._CHUNK

            def work():
                box.update(self._phase_arrays(n1))

            th = threading.Thread(target=work, daemon=True)
            th.start()
            self._ph_next = (n1, th, box)

    # ------------------------------------------- device-side reductions (no full-field copyback)
    def _red_mod(self):
        if getattr(self, "_redfn", None) is None:
            src = T.render("red.cu", T=("float" if self._f32 else "double"))
            d = _Drv.get()
            cubin = nvrtc_compile(
                src.encode(),
                d.arch,
                cfg=self.sim.cfg,
                extra_dirs=tuple(self.sim.cfg.cuda_extra_dirs),
            )
            mod = d.chk(d.drv.cuModuleLoadData(cubin), "red load")
            self._mods.append(mod)
            self._redfn = {
                k: d.chk(d.drv.cuModuleGetFunction(mod, k.encode()), k)
                for k in ("kFin", "kPeakSub")
            }
            self._redbuf = d.chk(d.drv.cuMemAlloc(16), "red buf")
        return self._redfn

    def _launch(self, fn, vals, grid, block=256):
        d = _Drv.get()
        cells = []
        for v in vals:
            cells.append(ctypes.c_int(v[0]) if isinstance(v, tuple) else ctypes.c_uint64(int(v)))
        arr = (c_void_p * len(cells))(*[ctypes.cast(byref(c), c_void_p) for c in cells])
        d.chk(d.drv.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, d.stream, arr, 0), "red launch")
        return cells

    def all_finite(self) -> bool:
        """All of E, H, D and PML auxiliaries finite (device-side check; host reads back one int).
        Same predicate as host np.isfinite."""
        if self.cx:
            return None
        fn = self._red_mod()["kFin"]
        d = _Drv.get()
        z = (ctypes.c_int32 * 4)(0, 0, 0, 0)
        d.chk(d.drv.cuMemcpyHtoD(self._redbuf, z, 16), "zero")
        arrs = list(self.E) + list(self.H) + list(self.D) + list(self.SH) + list(self.SD)
        if (
            self._cfssp and not self._psi16
        ):  # f16 psi not checked here (different type; its NaN enters the fields next step)
            arrs += self.PS["H"] + self.PR["H"] + self.PS["D"] + self.PR["D"]
        elif self._cfs and not self._cfssp:
            arrs += list(self.RH) + list(self.RD)
        keep = []
        for x in arrs:
            n = int(x.size)
            keep.append(
                self._launch(fn, [_ptr(x), n, int(self._redbuf)], min(4096, (n + 255) // 256))
            )
        out = (ctypes.c_int32 * 4)()
        d.chk(d.drv.cuMemcpyDtoH(out, self._redbuf, 16), "flag")
        return out[0] == 0

    def peak_sub(self, a: int, st: int = 4, x0: int = 0, nx: int | None = None) -> float:
        """max|E_a| over a[x0::st, ::st, ::st] within the first nx x-rows (same sample set as
        runner._peak_live; max is exact, so the value is bitwise-identical).
        x0/nx (multi-GPU runner._peak_dist): only x rows [x0, x0+nx); default = whole array."""
        if self.cx:
            return None
        fn = self._red_mod()["kPeakSub"]
        d = _Drv.get()
        z = (ctypes.c_int32 * 4)(0, 0, 0, 0)
        d.chk(d.drv.cuMemcpyHtoD(self._redbuf, z, 16), "zero")
        s = list(self.sim._shape("E" + AX[a]))
        base = _ptr(self.E[a])
        if x0 or nx is not None:
            n = s[0] - x0 if nx is None else int(nx)
            if n <= 0:
                return 0.0
            base += int(x0) * int(s[1]) * int(s[2]) * int(np.dtype(self.fdtF).itemsize)
            s[0] = n
        tot = (-(-s[0] // st)) * (-(-s[1] // st)) * (-(-s[2] // st))
        _keep = self._launch(
            fn,
            [
                base,
                (int(s[0]),),
                (int(s[1]),),
                (int(s[2]),),
                (st,),
                int(self._redbuf),
                int(self._redbuf) + 8,
            ],
            min(2048, (tot + 255) // 256),
        )
        out = (ctypes.c_uint64 * 2)()
        d.chk(d.drv.cuMemcpyDtoH(out, self._redbuf, 16), "peak")
        if out[1] & 0xFFFFFFFF:
            return float("nan")
        return float(np.array([out[0]], np.uint64).view(np.float64)[0])

    def _enter_block(self, n: int) -> None:
        """Enter a new 512-step block: fold any leftover samples from the previous block first, then
        swap tables and reset the counter.

        In normal stepping the block end lands exactly on the 8th sample (512 is a multiple of 8),
        so pend is 0; only a mid-block sync() (early fold) leaves a pend != 0 tail. That tail must
        be folded with the OLD tables, hence fold-first, swap-after."""
        if self._ppu is not None:
            self._ppu.verify_first_step(self)
        if self._ph0 is not None:
            pend = max(self._slotH, self._slotE)
            if pend:
                self._launch_foldn()
        self._ph0 = n
        self._slotH = self._slotE = 0
        if self.merged:
            self._upload_src(n)
        if self.ntot:
            self._phases(n)
        if not self._ctr_ptr:
            return  # vacuum, no sources/planes: no kBump in the graph, no counter
        d = _Drv.get()
        self._ctr_zero[6] = (
            n  # CTR[6] = absolute step number (decimation predicate); other slots zero
        )
        d.chk(
            d.drv.cuMemcpyHtoDAsync(
                int(self._ctr_ptr), int(ctypes.addressof(self._ctr_zero)), 9 * 8, d.stream
            ),
            "ctr reset",
        )

    def _launch_foldn(self) -> None:
        """Accumulate samples short of a full 8-step group (sync / block switch).

        cnt and ro are read by the kernel from CTR: graph kernelParams copy scalar values at
        cuGraphInstantiate time (which is why the main graph's per-step scalars use a device
        counter instead of mutating host cells). Host-side param edits cannot work here; the
        params must live in device memory.
        """
        if (
            max(self._slotH, self._slotE) <= 0
            or not self.ntot
            or getattr(self, "_gflush", None) is None
        ):
            return
        d = _Drv.get()
        d.chk(d.drv.cuGraphLaunch(self._gflush, d.stream), "kFoldN graph")

    # ---------------------------------------------------------------- one step
    def step(self) -> None:
        sim = self.sim
        n = sim.n
        if self._ph0 is None or n >= self._ph0 + G._CHUNK:
            self._enter_block(n)
        d = _Drv.get()
        d.chk(d.drv.cuGraphLaunch(self._pair[self._par], d.stream), "cuGraphLaunch")
        sim.n += 1
        self._par = (self._par + 1) % len(self._pair)
        if self.pol and not self.pinc:  # mirror the P/Pp swap in sync with numba
            self.P, self.Pp = self.Pp, self.P
        # host mirror of device CTR[4]/CTR[5] (predicate identical to kBump's)
        D = self.decim
        if self.pt.get("H") is not None and (D == 1 or n % D == 0):
            self._slotH = (self._slotH + 1) & (G._KDFT - 1)
        if self.pt.get("E") is not None and (D == 1 or (n + 1) % D == 0):
            self._slotE = (self._slotE + 1) & (G._KDFT - 1)
        self.dirty = True

    def step_overlap(self, mid) -> None:
        """Like step(), but launch graph A (inner kH) first, call mid() (host exchanges overlap layers
        while the GPU computes A), then launch graph B."""
        sim = self.sim
        n = sim.n
        if self._ph0 is None or n >= self._ph0 + G._CHUNK:
            self._enter_block(n)
        d = _Drv.get()
        gA = self._splitA[self._par] if isinstance(self._splitA, list) else self._splitA
        d.chk(d.drv.cuGraphLaunch(gA, d.stream), "graph A")
        mid()
        d.chk(d.drv.cuGraphLaunch(self._splitB[self._par], d.stream), "graph B")
        sim.n += 1
        self._par = (self._par + 1) % len(self._pair)
        if self.pol and not self.pinc:
            self.P, self.Pp = self.Pp, self.P
        D = self.decim
        if self.pt.get("H") is not None and (D == 1 or n % D == 0):
            self._slotH = (self._slotH + 1) & (G._KDFT - 1)
        if self.pt.get("E") is not None and (D == 1 or (n + 1) % D == 0):
            self._slotE = (self._slotE + 1) & (G._KDFT - 1)
        self.dirty = True

    def step_pair(self) -> bool:
        """tskew: launch two steps at once (cross-step segmented graph). Returns False when the
        prerequisites fail and the caller falls back to single steps.
        Prerequisites: both steps in the same 512-step block; sample slots even (fold every 8
        samples can only land after the second step)."""
        if not self._pair2:
            return False
        sim = self.sim
        n = sim.n
        if self._ph0 is None or n >= self._ph0 + G._CHUNK:
            self._enter_block(n)
        if n + 1 >= self._ph0 + G._CHUNK:
            return False
        if (self.pt.get("H") is not None and self._slotH % 2) or (
            self.pt.get("E") is not None and self._slotE % 2
        ):
            return False
        d = _Drv.get()
        d.chk(d.drv.cuGraphLaunch(self._pair2[self._par], d.stream), "cuGraphLaunch pair")
        sim.n += 2
        if self.pt.get("H") is not None:
            self._slotH = (self._slotH + 2) & (G._KDFT - 1)
        if self.pt.get("E") is not None:
            self._slotE = (self._slotE + 2) & (G._KDFT - 1)
        self.dirty = True
        return True

    def _fold(self, kind: str) -> None:
        """Base sync() calls _fold('H') then _fold('E'): kFoldN folds both kinds at once (each gated
        on its own cnt); the second call zeroes both sample slots (base call order is fixed)."""
        if not self.ntot or not self._ctr_ptr:
            return
        if kind == "H":
            pend = max(self._slotH, self._slotE)
            if pend:
                self._launch_foldn()
            self._slot_reset = pend > 0
        elif getattr(self, "_slot_reset", False):
            d = _Drv.get()
            z = (ctypes.c_int64 * 2)(0, 0)
            self._keep.append(z)
            d.chk(
                d.drv.cuMemcpyHtoDAsync(
                    int(self._ctr_ptr) + 4 * 8, int(ctypes.addressof(z)), 16, d.stream
                ),
                "slot reset",
            )
            self._slotH = self._slotE = 0
            self._slot_reset = False


# ---------------------------------------------------------------------- entry points
def attach(sim) -> CppState:
    """Switch sim's GPU state to the C++ backend (replaces sim._gpu in place).
    Afterwards sim.step() -> fdtd3d_gpu.step() finds _gpu already present and calls
    CppState.step() directly, so fdtd3d_gpu.py needs no changes."""
    from .fdtd3d import _LazyE

    st = CppState(sim)
    sim._gpu = st
    for nm in ("E", "Hfull", "Dfull", "Hs", "Ds"):
        dd = sim.__dict__[nm]
        raw = (
            dict(dd.items())
            if not isinstance(dd, _LazyE)
            else {k: dict.__getitem__(dd, k) for k in dict.keys(dd)}
        )
        setattr(sim, nm, _LazyE(raw, st.sync))
    return st


def step(sim) -> None:
    st = sim.__dict__.get("_gpu")
    if st is None:
        st = attach(sim)
    st.step()


def sync(sim) -> None:
    st = sim.__dict__.get("_gpu")
    if st is not None:
        st.sync()
