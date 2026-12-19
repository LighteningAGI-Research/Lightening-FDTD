"""CUDA Graph assembly, source/sampling/fold kernels and stepping orchestration.

GraphBuilder is a mixin of CppState: it renders the per-step scalar counter, source,
flux-plane sampling and DFT-fold kernels from cuda/ templates, plans x-segmentation
and cross-step skew, builds the persistent kernel, and instantiates the CUDA Graphs
(one per P/Pp parity, plus the two-step skew graphs and the kFoldN flush graph).
Launch structure only — every per-cell expression is identical to the unsegmented
path, so results stay bitwise-identical.
"""

from __future__ import annotations

import ctypes
import re

import numpy as np

from . import cuda_templates as Tpl
from . import fdtd3d_gpu as G
from .cuda_driver import _Args, _Drv, _ptr, _site_bin, nvrtc_compile

AX = G.AX
_M = ("i", "j", "k")


def _check_persist_occupancy(occ: int, nb: int) -> None:
    """Fail-fast guard: zero persistent-kernel occupancy cannot be graph-launched;
    raise an actionable tpersist=false hint instead of an opaque
    CUDA_ERROR_INVALID_VALUE at cuGraphAddKernelNode time."""
    if occ <= 0 or nb <= 0:
        raise RuntimeError(
            f"persistent kernel occupancy is zero (occ={occ}, blocks={nb}): "
            f"this GPU/driver cannot launch the persistent two-step kernel; "
            f"disable it with --kernel tpersist=false (or LFDTD_KERNEL__TPERSIST=false)"
        )


class GraphBuilder:
    """Mixin: kernel rendering + CUDA Graph construction (see module docstring)."""

    def _cpp_stepctr(self):
        """Device-side step counter (scheme a, see module docstring). Placed at the graph tail."""
        nsH = self.merged.get("H", {}).get("ns", 0)
        nsE = self.merged.get("E", {}).get("ns", 0)
        ntot = self.ntot
        D = self.decim
        hasH = self.pt.get("H") is not None
        hasE = self.pt.get("E") is not None
        # With decimation (D>1) the two flux-plane kinds sample on different steps: H at n%D==0,
        # E at (n+1)%D==0 (same as numba _acc). At D==1 the predicate is constant; skip the modulo.
        if D == 1:
            hc = "1" if hasH else "0"
            ec = "1" if hasE else "0"
        else:
            hc = f"((C[6] % {D}) == 0)" if hasH else "0"
            ec = f"(((C[6] + 1) % {D}) == 0)" if hasE else "0"
        d = _Drv.get()
        self._ctr = d.chk(d.drv.cuMemAlloc(9 * 8), "ctr alloc")
        self._ctr_ptr = int(self._ctr)
        self._ctr_zero = (ctypes.c_int64 * 9)(0, 0, 0, 0, 0, 0, 0, 0, 0)
        d.chk(d.drv.cuMemcpyHtoD(self._ctr, self._ctr_zero, 9 * 8), "ctr init")
        self._src_lines.append(
            Tpl.render("bump.cu", hc=hc, ec=ec, kdftm1=G._KDFT - 1, nsH=nsH, nsE=nsE, ntot=ntot)
        )
        if self._tskew:
            # Cross-step graph: CTR2 = counter view of step n+1 (= CTR after one kBump); the graph tail
            # advances CTR2 once more and writes it back to CTR
            self._ctr2 = d.chk(d.drv.cuMemAlloc(9 * 8), "ctr2 alloc")
            self._ctr2_ptr = int(self._ctr2)
            self._src_lines.append(
                Tpl.render(
                    "bump_to.cu", hc=hc, ec=ec, kdftm1=G._KDFT - 1, nsH=nsH, nsE=nsE, ntot=ntot
                )
            )

    # ------------------------------------------- sources / sampling / fold / local inversion
    def _cpp_src(self, kind: str):
        """C++ version of k_src_m. Row offset ro read from CTR[1|2] (no longer a launch param)."""
        M = self.merged.get(kind)
        if M is None:
            return
        slot = 1 if kind == "H" else 2
        nm = "kSrc" + kind
        n = M["n"]
        self._src_fn[nm] = dict(
            ptrs=[
                _ptr(x)
                for x in (
                    *(self.SH if kind == "H" else self.SD),
                    *(self.H if kind == "H" else self.D),
                    M["tc"],
                    M["tl"],
                    M["ts"],
                    M["tp"],
                    M["sid"],
                    M["cw"],
                    self._vt[kind],
                    self._ctr_ptr,
                )
            ],
            grid=((n + 127) // 128, 1, 1),
            block=(128, 1, 1),
        )
        seg = bool(self._seg and (kind == "H" or self._tskew))
        segp = ", const int p0, const int p1" if seg else ""
        segh = (
            "  const int p = p0 + blockIdx.x * blockDim.x + threadIdx.x;\n  if (p >= p1) return;"
            if seg
            else f"  const int p = blockIdx.x * blockDim.x + threadIdx.x;\n  if (p >= {n}) return;"
        )
        self._src_lines.append(
            self._f32ify(
                Tpl.render(
                    "src_kernel.cu",
                    nm=nm,
                    p0=self.cptr[0],
                    p1=self.cptr[1],
                    segp=segp,
                    segh=segh,
                    slot=slot,
                    cty=self.cty,
                    zero=self.zero,
                    s_sub=("" if self._cfs else "s = s - val;"),
                )
            )
        )
        if self._tpersist:
            # Device-function version for the persistent kernel: same body, target range [p0,p1) walked
            # by the block's threads with a stride loop
            self._src_lines.append(
                self._f32ify(
                    Tpl.render(
                        "src_device.cu",
                        kind=kind,
                        cty=self.cty,
                        slot=slot,
                        zero=self.zero,
                        s_sub=("" if self._cfs else "s = s - val;"),
                    )
                )
            )

    def _cpp_sample2(self):
        """Flux-plane sampling. Three cases:

        - Both H and E present, decim==1: one merged kSample2 (same sample steps), slots CTR[4]/CTR[5];
        - otherwise per-kind kSampleH / kSampleE: with decim>1 H samples only at n%D==0 and E only at
          (n+1)%D==0, each with its own slot (CTR[4]/CTR[5]), advanced by the same predicate in kBump.
        """
        TH, TE = self.pt.get("H"), self.pt.get("E")
        if TH is None and TE is None:
            return
        D = self.decim
        # Field pointers vary with precision, but the interpolation/sample buffer rb is always float64
        # (in numba, HPK*H promotes to float64); with Bloch both fields and rb are complex (complex128 <-> cx).
        if self.cx:
            CF, RB = "const cx", "cx"
        else:
            CF = "const float" if self._f32 else "const double"
            # GPUState always allocates rb as float64 (complex128 for Bloch), even for f32: writing float
            # here would stride 4 bytes over an 8-byte buffer — fields fine, flux planes/DFT garbage.
            RB = "double"

        if self._tskew and TH is not None and TE is not None and not self.cx:
            pkd = self._spack(TH, TE)
            assert pkd is not None, (
                "tskew requires compressible sample tables (index < 2^31, weight groups <= 16384)"
            )
            nH, nE = TH["n"], TE["n"]
            self._samps = [
                _ptr(x)
                for x in (
                    *self.H,
                    *self.E,
                    pkd["hix"],
                    pkd["hcw"],
                    pkd["hwt"],
                    TH["rb"],
                    pkd["eix"],
                    pkd["ecw"],
                    TE["rb"],
                )
            ]
            self._src_lines.append(Tpl.render("sample_s.cu", CF=CF, RB=RB, nH=nH, nE=nE))
            self._src_fn["kSampS"] = dict(
                ptrs=[], grid=(1, 1, 1), block=(128, 1, 1)
            )  # params assembled by _samp_node
            # Device-function version for the merged tail kernel kT (same body, q supplied by the caller)
            self._samp_dev = Tpl.render("sample_s_dev.cu", CF=CF, RB=RB, nH=nH, nE=nE)
            self._samp_dev = self._samp_dev.replace(
                "__restrict__", ""
            )  # persistent kernel: H/E written within this launch
            # H interpolation w1*H[idx-sa] + w2*H[idx]: the compiler may pick different FMA sides in different
            # contexts (same issue as the kO comment); pin the device version to the kernel version's order
            # with intrinsics (tp_sampfma=a|b, a = fma(w1,Hm, w2*Hc))
            fm = self.sim.cfg.tp_sampfma
            if fm in ("a", "b"):
                for c_ in "012":
                    old = f"HWT[w * 3 + 1] * H{c_}[idx - sa] + HWT[w * 3 + 2] * H{c_}[idx]"
                    new = (
                        f"__fma_rn(HWT[w * 3 + 1], (double)H{c_}[idx - sa], __dmul_rn(HWT[w * 3 + 2], (double)H{c_}[idx]))"
                        if fm == "a"
                        else f"__fma_rn(HWT[w * 3 + 2], (double)H{c_}[idx], __dmul_rn(HWT[w * 3 + 1], (double)H{c_}[idx - sa]))"
                    )
                    assert old in self._samp_dev
                    self._samp_dev = self._samp_dev.replace(old, new)
            return

        if TH is not None and TE is not None and D == 1 and self._sw.spack and not self.cx:
            pkd = self._spack(TH, TE)
            if pkd is not None:
                nH, nE = TH["n"], TE["n"]
                self._src_fn["kSample2"] = dict(
                    ptrs=[
                        _ptr(x)
                        for x in (
                            *self.H,
                            *self.E,
                            pkd["hix"],
                            pkd["hcw"],
                            pkd["hwt"],
                            TH["rb"],
                            pkd["eix"],
                            pkd["ecw"],
                            TE["rb"],
                            self._ctr_ptr,
                        )
                    ],
                    grid=((max(nH, nE) + 127) // 128, 1, 1),
                    block=(128, 1, 1),
                )
                self._src_lines.append(Tpl.render("sample2_spack.cu", CF=CF, RB=RB, nH=nH, nE=nE))
                return

        if TH is not None and TE is not None and D == 1:
            nmax = max(TH["n"], TE["n"])
            self._src_fn["kSample2"] = dict(
                ptrs=[
                    _ptr(x)
                    for x in (
                        *self.H,
                        *self.E,
                        TH["pk"],
                        TH["rb"],
                        TE["pk"],
                        TE["rb"],
                        self._ctr_ptr,
                    )
                ],
                grid=((nmax + 127) // 128, 1, 1),
                block=(128, 1, 1),
            )
            self._src_lines.append(
                Tpl.render("sample2_plain.cu", CF=CF, RB=RB, nH=TH["n"], nE=TE["n"])
            )
            return

        for kind, T in (("H", TH), ("E", TE)):
            if T is None:
                continue
            nm = "kSample" + kind
            slot = 4 if kind == "H" else 5
            if D == 1:
                guard = ""
            elif kind == "H":
                guard = f"  if ((CTR[6] % {D}) != 0) return;\n"
            else:
                guard = f"  if (((CTR[6] + 1) % {D}) != 0) return;\n"
            if kind == "H":
                F = self.H
                self._src_fn[nm] = dict(
                    ptrs=[_ptr(x) for x in (*F, T["pk"], T["rb"], self._ctr_ptr)],
                    grid=((T["n"] + 127) // 128, 1, 1),
                    block=(128, 1, 1),
                )
                self._src_lines.append(
                    Tpl.render("sampleH.cu", nm=nm, CF=CF, RB=RB, guard=guard, slot=slot, n=T["n"])
                )
            else:
                F = self.E
                self._src_fn[nm] = dict(
                    ptrs=[_ptr(x) for x in (*F, T["pk"], T["rb"], self._ctr_ptr)],
                    grid=((T["n"] + 127) // 128, 1, 1),
                    block=(128, 1, 1),
                )
                self._src_lines.append(
                    Tpl.render("sampleE.cu", nm=nm, CF=CF, RB=RB, guard=guard, slot=slot, n=T["n"])
                )

    def _spack(self, TH, TE):
        """spack=1: flux-plane sample table compression. Original: 5 float64 per point (component, index,
        stride, w-, w+ = 40 B); new: int32 index + 2-byte code (component << 14 | weight-group id), with
        deduplicated weight groups (stride, w-, w+) in a small table (original float64 values). E needs only
        component + index (int32 + 1 byte). Per-point formula and values unchanged -> bitwise-identical.
        Returns None (original table) when index >= 2^31 or weight groups > 16384."""
        cu = G._cuda()
        ph = np.asarray(TH["pk"].copy_to_host())
        pe = np.asarray(TE["pk"].copy_to_host())
        if max(ph[:, 1].max(initial=0), pe[:, 1].max(initial=0)) >= 2**31 - 1:
            return None
        wt, winv = np.unique(ph[:, 2:5], axis=0, return_inverse=True)
        winv = np.asarray(winv).reshape(-1)
        if wt.shape[0] > 16384:
            return None
        hc = ph[:, 0].astype(np.int64)
        ec = pe[:, 0].astype(np.int64)
        assert np.all((hc >= 0) & (hc < 3)) and np.all((ec >= 0) & (ec < 3))
        assert np.array_equal(ph[:, 1], np.floor(ph[:, 1])) and np.array_equal(
            pe[:, 1], np.floor(pe[:, 1])
        )
        d = dict(
            hix=cu.to_device(ph[:, 1].astype(np.int32)),
            hcw=cu.to_device(((hc << 14) | winv).astype(np.uint16)),
            hwt=cu.to_device(np.ascontiguousarray(wt, dtype=np.float64).reshape(-1)),
            eix=cu.to_device(pe[:, 1].astype(np.int32)),
            ecw=cu.to_device(ec.astype(np.uint8)),
        )
        self._spack_keep = d
        self.spack_info = dict(nH=int(TH["n"]), nE=int(TE["n"]), nw=int(wt.shape[0]))
        import sys

        print(
            f"[lfdtd] spack=1: sample table compression {self.spack_info}",
            file=sys.stderr,
            flush=True,
        )
        return d

    def _cpp_fold(self):
        """C++ version of k_plane_fold: H and E merged into one kernel, each with its own slot counter and
        latest-sample row (with dft decim>1 the kinds sample on different steps and fold at different times).

        In numba the host calls it only at cnt==_KDFT; in the graph it runs every step, so the kernel itself
        skips a kind when CTR[4]/CTR[5] != 7. Sample slots run 0..7 consecutively; row offset = latest sample
        row - 7*D*ntot (D = decim; at D=1 this is CTR[3] - 7*ntot, same formula as numba (n_first-ph0)*ntot).

        Also generates kFoldN with a runtime cnt, used only by sync() (accumulate samples short of 8).
        """
        kinds = [(k, self.pt[k]) for k in "HE" if self.pt.get(k) is not None]
        if not kinds:
            return
        self._src_lines.append(self._fold_src("kFold2", kinds, mode="graph"))
        self._src_lines.append(self._fold_src("kFoldN", kinds, mode="device"))
        nfmax = max(int(f.size) for f in self.fg)
        # fold2d=1: grid.y = all frequencies; =n (n>1): grid.y = n, frequencies strided by gridDim.y
        # (fewer empty blocks on empty steps)
        gy = (
            1
            if not self._fold2d
            else (nfmax if self._sw.fold2d_n <= 1 else min(self._sw.fold2d_n, nfmax))
        )
        self._src_fn["kFold2"] = dict(
            ptrs=self._fold_ptrs(kinds),
            grid=((max(T["n"] for _, T in kinds) + 127) // 128, gy, 1),
            block=(128, 1, 1),
        )
        # kFoldN params assembled at sync time from the current host ro/cnt (_Args rebuilt each time; not hot path)

    def _fold_ptrs(self, kinds):
        out = []
        for _, T in kinds:
            out += [
                _ptr(x) for x in (T["rb"], T["base"], T["np"], T["nf"], T["po"], T["acr"], T["aci"])
            ]
        out += [
            _ptr(self.ph["H"][0]),
            _ptr(self.ph["H"][1]),
            _ptr(self.ph["E"][0]),
            _ptr(self.ph["E"][1]),
        ]
        out.append(self._ctr_ptr)
        return out

    def _fold_src(self, nm, kinds, mode: str) -> str:
        """mode='graph': in-graph version, a kind works only when its slot reaches 8, ro = CTR[3] - 7*D*ntot.
           mode='device': out-of-graph version (sync / block switch), cnt and latest-sample row both read
        from CTR — all params on device, avoiding the scalar-copied-at-instantiation trap."""
        ntot = self.ntot
        stride = ntot * self.decim  # phase-row stride between adjacent samples (D steps with decim)
        K = G._KDFT
        RB = "cx" if self.cx else "double"
        slot = {"H": 4, "E": 5}
        last = {"H": 7, "E": 8}

        def blk(tag, T, cntexpr, roff):
            """Accumulation body for one kind. Complex fields as k_plane_fold_c: ar += pr*v.re - pi*v.im,
            ai += pr*v.im + pi*v.re. Real fields as k_plane_fold: ar += pr*v, ai += pi*v."""
            n = T["n"]
            if self.cx:
                av = (
                    f"          ar = __dadd_rn(ar, __dsub_rn(__dmul_rn({tag}PR[h], v.x),"
                    f" __dmul_rn({tag}PI[h], v.y)));",
                    f"          ai = __dadd_rn(ai, __fma_rn({tag}PI[h], v.x,"
                    f" __dmul_rn({tag}PR[h], v.y)));",
                )
            else:
                av = (
                    f"          ar = ar + {tag}PR[h] * v;",
                    f"          ai = ai + {tag}PI[h] * v;",
                )
            # fold2d (in-graph): frequencies on blockIdx.y, each thread does the 8 samples of one (point, freq).
            # Per-(p,f) accumulation order unchanged -> bitwise-identical; previously each thread ran nf*8
            # serially, so with few points only tens of blocks ran and the card idled (~9% of DC r20 stepping).
            f2d = mode == "graph" and self._fold2d
            floop = (
                f"    for (int f = blockIdx.y; f < {tag}PF[p]; f += gridDim.y) {{"
                if f2d
                else f"    for (int f = 0; f < {tag}PF[p]; ++f) {{"
            )
            fend = "    }\n"
            return Tpl.render(
                "fold_blk.cu",
                roff=roff,
                n=n,
                tag=tag,
                floop=floop,
                cntexpr=cntexpr,
                RB=RB,
                stride=stride,
                av0=av[0],
                av1=av[1],
                fend=fend,
            )

        body = []
        D = self.decim
        for tag, T in kinds:
            if mode == "graph":
                # Fold happens on the step where the 8th sample just landed in slot 7: CTR[3] is exactly this
                # step's phase row, so ro = CTR[3] - 7*D*ntot (verbatim identical to the original at D=1).
                # With D>1 the slot stays at 7 on non-sample steps; gate again with kBump's sample predicate.
                cond = f"CTR[{slot[tag]}] == {K - 1}"
                if D > 1:
                    cond += (
                        f" && (CTR[6] % {D}) == 0"
                        if tag == "H"
                        else f" && ((CTR[6] + 1) % {D}) == 0"
                    )
                roff = f"  if ({cond}) {{\n  const i64 ro_s = CTR[3] - {K - 1} * {stride};\n"
                body.append(blk(tag, T, str(K), roff) + "  }\n")
            else:
                # sync / block switch: samples may stop at any step; kBump records the last sample row in CTR[7|8].
                roff = (
                    f"  {{\n  const i64 cnt = CTR[{slot[tag]}];\n  if (cnt > 0) {{\n"
                    f"  const i64 ro_s = CTR[{last[tag]}] - (cnt - 1) * {stride};\n"
                )
                body.append(blk(tag, T, "cnt", roff) + "  }\n  }\n")

        params = []
        for tag, T in kinds:
            params += [
                f"const {RB}* __restrict__ {tag}RB, const i64* __restrict__ {tag}PB,",
                f"const i64* __restrict__ {tag}PN, const int* __restrict__ {tag}PF,",
                f"const i64* __restrict__ {tag}PO,",
                f"double* __restrict__ {tag}ACR, double* __restrict__ {tag}ACI,",
            ]
        params += [
            "const double* __restrict__ HPR, const double* __restrict__ HPI,",
            "const double* __restrict__ EPR, const double* __restrict__ EPI,",
            "const i64* __restrict__ CTR",
        ]
        return (
            '\nextern "C" __global__ void ' + nm + "(" + "\n    ".join(params) + ")\n"
            "{\n  const int p = blockIdx.x * blockDim.x + threadIdx.x;\n" + "".join(body) + "}\n"
        )

    def _seg_plan(self) -> None:
        """O5' segmentation: pick segment length; stably reorder H-source target cells by x layer and record
        each segment's target range.

        Reordering only changes the order BETWEEN targets; multiple contributions to one target still
        accumulate in original order (TP/SID/CW moved as whole per-target blocks) — bitwise unchanged."""
        sim = self.sim
        d = _Drv.get()
        A = d.drv.CUdevice_attribute
        dev = d.chk(d.drv.cuDeviceGet(0), "dev")
        l2 = d.chk(d.drv.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev), "l2")
        n0 = int(max(self.gH[1], self.gD[1]))
        plane = max(int(np.prod(sim._shape(k + c)[1:])) for k in "HE" for c in AX)
        isz = 16 if self.cx else (4 if self._f32 else 8)
        per_layer = plane * isz * 12  # H/E/D x3 each + rough margin for eps^-1 and PML split
        # Auto segment length: working set ~ 1.3 x L2 (sweep optimum across GPUs: ~96 layers r20, ~32 r40)
        L = self._seg if self._seg > 1 else max(2, int(1.3 * l2 // max(1, per_layer)))
        if self._tskew and not self._tpersist:
            # Cross-step keeps ~3 segments in L2 (step n segments s, s-1 and step n+1 segment s-2): use 1/4 of
            # the single-step length (microbench: 24 layers r20, 8 layers r40 best)
            tl = int(self.sim.cfg.tskew_l or 0)
            L = tl if tl > 0 else max(4, int(1.3 * l2 // max(1, per_layer) // 4))
        L = min(L, n0)
        self._segs = [(i0, min(L, n0 - i0)) for i0 in range(0, n0, L)]
        self._seg_src = [(0, 0)] * len(self._segs)
        self._seg_srcE = [(0, 0)] * len(self._segs)
        for kind in "HE" if self._tskew else "H":
            rng = self._seg_reorder(kind)
            if rng is not None:
                if kind == "H":
                    self._seg_src = rng
                else:
                    self._seg_srcE = rng
        self.seginfo = dict(
            layers=L,
            nseg=len(self._segs),
            l2_mb=l2 / 2**20,
            work_mb=L * per_layer / 2**20,
            src_segs=sum(1 for a, b in self._seg_src if b > a),
            tskew=self._tskew,
        )
        import sys

        print(
            f"[lfdtd] seg: kH/kD in {len(self._segs)} segments of {L} layers (working set ~{L * per_layer / 2**20:.0f} MB, "
            f"L2 {l2 / 2**20:.0f} MB), H sources in {self.seginfo['src_segs']} segments"
            + ("; tskew cross-step segmentation" if self._tskew else ""),
            file=sys.stderr,
            flush=True,
        )

    def _seg_reorder(self, kind):
        """Stably reorder source target cells by x layer (order between targets only; per-target accumulation
        order preserved -> bitwise unchanged). Returns per-segment target ranges [(q0,q1)]; None if this
        kind has no sources."""
        sim = self.sim
        M = self.merged.get(kind)
        if M is None:
            return None
        tc, tl, ts, tp = (M[k].copy_to_host() for k in ("tc", "tl", "ts", "tp"))
        sid, cw = M["sid"].copy_to_host(), M["cw"].copy_to_host()
        lay = np.empty(tl.size, np.int64)
        chk = np.zeros(tl.size, np.int64)
        U = int(getattr(self, "_ilpU", 1))
        n0 = int(max(self.gH[1], self.gD[1]))
        gx = (
            -(-int(self.gH[0]) * int(self.bH) // self._sw.tp_bs)
            if kind == "H"
            else -(-int(self.gD[0]) * int(self.bD) // self._sw.tp_bs)
        )
        for a, c in enumerate(AX):
            m = tc == a
            s = sim._shape(("H" if kind == "H" else "E") + c)
            pl = int(s[1]) * int(s[2])
            lay[m] = tl[m] // pl
            chk[m] = (tl[m] - lay[m] * pl) // (
                self._sw.tp_bs * U
            )  # which persistent-kernel block owns this target (dH/dD bx)
        # Persistent kernel: stable sort by (layer, block) so the block that finishes a chunk applies its
        # sources on the spot; still layer-ordered, segment ranges unchanged
        key = lay * gx + chk if self._tpersist else lay
        o = np.argsort(key, kind="stable")
        cnt = (tp[1:] - tp[:-1])[o]
        ntp = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        sel = (
            np.concatenate([np.arange(tp[q], tp[q + 1]) for q in o])
            if o.size
            else np.zeros(0, np.int64)
        )
        cu = G._cuda()
        M["tc"], M["tl"], M["ts"] = cu.to_device(tc[o]), cu.to_device(tl[o]), cu.to_device(ts[o])
        M["tp"], M["sid"], M["cw"] = (
            cu.to_device(ntp),
            cu.to_device(sid[sel]),
            cu.to_device(cw[sel]),
        )
        ls = lay[o]
        self._lay_off = getattr(self, "_lay_off", {})
        self._lay_off[kind] = np.searchsorted(ls, np.arange(n0 + 1), "left").astype(
            np.int64
        )  # per-layer target ranges (persistent kernel)
        if self._tpersist:
            self._chunk_off = getattr(self, "_chunk_off", {})
            self._chunk_off[kind] = np.searchsorted(key[o], np.arange(n0 * gx + 1), "left").astype(
                np.int64
            )
        return [
            (int(np.searchsorted(ls, i0, "left")), int(np.searchsorted(ls, i0 + nl, "left")))
            for i0, nl in self._segs
        ]

    def _cpp_tail(self) -> None:
        """Merged tail kernel kT for cross-step segmentation: in one launch the first blocks do kO rows of
        each component (segment s_o), later blocks do flux-plane sampling (segment s_s). The two parts'
        read/write sets are disjoint (kO writes E of s_o; sampling reads E/H of s_s < s_o); per-cell/point
        formulas identical to kO / kSampS."""
        T = "float" if self._f32 else "double"
        hasS = "kSampS" in self._src_fn
        cs = [c for c in AX if c in self._ko]
        P = [
            f"{T}* __restrict__ E0",
            f"{T}* __restrict__ E1",
            f"{T}* __restrict__ E2",
            f"const {T}* __restrict__ D0",
            f"const {T}* __restrict__ D1",
            f"const {T}* __restrict__ D2",
            f"const {T}* __restrict__ DM",
            f"const {T}* __restrict__ UT",
            f"const {T}* __restrict__ CT",
            "const i64* __restrict__ QT",
        ]
        if hasS:
            P += [
                f"const {T}* __restrict__ H0",
                f"const {T}* __restrict__ H1",
                f"const {T}* __restrict__ H2",
                "const int* __restrict__ HIX",
                "const unsigned short* __restrict__ HCW",
                "const double* __restrict__ HWT",
                "double* __restrict__ HR",
                "const int* __restrict__ EIX",
                "const unsigned char* __restrict__ ECW",
                "double* __restrict__ ER",
                "const i64* __restrict__ CTR",
            ]
        P += [
            "const int rx0",
            "const int rx1",
            "const int ry0",
            "const int ry1",
            "const int rz0",
            "const int rz1",
            "const int pH0",
            "const int pH1",
            "const int pE0",
            "const int pE1",
        ]
        L = [
            'extern "C" __global__ void kT(',
            "    " + ",\n    ".join(P) + ")",
            "{",
            "  int b = blockIdx.x;",
        ]
        for c in cs:
            f = self._ko[c]
            a, b1, b2 = f["a"], f["b1"], f["b2"]
            L += [
                f"  {{ const int n = r{c}1 - r{c}0;",
                f"    if (b < n) {{ dO{c}(E{a}, D{b1}, D{b2}, DM, UT, CT, QT, r{c}0 + b); return; }}",
                "    b -= n; }",
            ]
        if hasS:
            L += [
                "  dSamp(H0, H1, H2, E0, E1, E2, HIX, HCW, HWT, HR, EIX, ECW, ER, CTR, pH0, pH1, pE0, pE1,",
                "        b * blockDim.x + threadIdx.x);",
            ]
        L += ["}", ""]
        self._src_lines.append((self._samp_dev if hasS else "") + "\n" + "\n".join(L))
        self._src_fn["kT"] = dict(ptrs=[], grid=(1, 1, 1), block=(128, 1, 1))

    def _tail_node(self, mk, t, so, ss):
        """kT node: kO row segment so and sample segment ss of step t (0/1); out of range = empty. None if all empty."""
        S = len(self._segs)
        rr, nb = [], 0
        for c in AX:
            if c in self._ko and 0 <= so < S:
                r0, r1 = self._ko_rng[c][so]
            else:
                r0 = r1 = 0
            rr += [r0, r1]
            nb += r1 - r0
        h0 = h1 = e0 = e1 = 0
        if "kSampS" in self._src_fn and 0 <= ss < S:
            h0, h1 = self._smp_rng["H"][ss]
            e0, e1 = self._smp_rng["E"][ss]
        ns = max(h1 - h0, e1 - e0)
        nb += (ns + 127) // 128
        if nb <= 0:
            return None
        ptrs = [_ptr(x) for x in (*self.E, *self.D, self.DM, self.UT, self.CT, self.QT)]
        if "kSampS" in self._src_fn:
            ctr = self._ctr_ptr if t == 0 else self._ctr2_ptr
            ptrs += [_ptr(x) for x in self.H] + self._samps[6:] + [ctr]
        return ("kT", mk(ptrs + rr + [h0, h1, e0, e1]), (nb, 1, 1), (128, 1, 1))

    @staticmethod
    def _dev_from_kernel(src, name, dname):
        """Turn stage-1 kH/kD into __device__ functions: drop __restrict__ (prevent stale .nc read-only cache
        hits), layer i = i0 (caller-supplied), blockIdx.x -> bxx. Everything else verbatim."""
        k = src.index(f'extern "C" __global__ void {name}(')
        e = src.index("\n}\n", k) + 3
        s = src[k:e].replace(
            f'extern "C" __global__ void {name}(', f"__device__ __forceinline__ void {dname}("
        )
        s = s.replace("__restrict__", "")
        head, body = s.split("{", 1)
        assert head.rstrip().endswith("const int i0)"), head[-80:]
        head = head.rstrip()[:-1] + ", const int bxx)\n"
        assert "const int i = blockIdx.y + i0;" in body
        body = body.replace("const int i = blockIdx.y + i0;", "const int i = i0;").replace(
            "blockIdx.x", "bxx"
        )
        return head + "{" + body

    @staticmethod
    def _dev_params(src, dname):
        """Parameter list [(type, name)] of device function dname."""
        k = src.index(f"void {dname}(")
        sig = src[src.index("(", k) + 1 : src.index(")", k)]
        out = []
        for p in sig.replace("\n", " ").split(","):
            p = p.strip()
            nm = re.findall(r"(\w+)\s*$", p)[0]
            out.append((p[: len(p) - len(nm)].strip(), nm))
        return out

    def _cpp_persist(self, extra: str) -> None:
        """Generate and compile the persistent kernel kQ (two steps). Task classes (7 per step, by x layer i):
          0 H: kH tH block   1 SH: H sources (layer i targets)   2 D: kD tD block
          3 XS: E sources (act on D)   4 XR: kR (E = eps^-1*(D-sum P))   5 YO: kO off-diagonal (rows)   6 YS: sampling
        Dependencies (same step t; out-of-range layers count as done): SH[i]<-H[i]; D[i]<-SH[i],SH[i-1];
        XS[i]<-D[i]; XR[i]<-XS[i]; YO[i]<-XR[i-1..i+1] (kO reads D to i+/-1); YS[i]<-YO[i] (sampling reads
        this layer's final E and H to i-1); step-2 H[i]<-step-1 YS[i],YS[i+1] (reads E to i+1; also ensures
        all step-1 reads of H[i] completed). Other read-after-write conflicts are covered transitively
        (report §9). Tickets issued in waves: in wave w class k works layer w - LG[k]; LG increasing and
        every dependency lands in an earlier wave -> no deadlock."""
        sim = self.sim
        d = _Drv.get()
        drv = d.drv
        BP = self._sw.tp_bs
        n0 = int(max(self.gH[1], self.gD[1]))
        U = getattr(self, "_ilpU", 1)
        gxH = -(-int(self.gH[0]) * int(self.bH) // BP)
        gxD = -(-int(self.gD[0]) * int(self.bD) // BP)
        NT = self._sw.tp_nt
        FUSE = self._sw.tp_fuse
        nk = 4 if FUSE else 7
        cnt = ([gxH, gxD, NT, NT] if FUSE else [gxH, NT, gxD, NT, NT, NT, NT]) * 2
        per = sum(cnt)
        dh = self._dev_from_kernel(self.cpp_source, "kH", "dH")
        dd = self._dev_from_kernel(self.cpp_source, "kD", "dD")
        body_src = self.cpp_source + "\n" + extra + "\n" + dh + "\n" + dd + "\n"
        # ---- pointer table A (kQ's only pointer param); one slot per device-function parameter
        A = []

        def slot(p):
            A.append(int(p))
            return len(A) - 1

        def call(dname, ptrs, ctx, ctr=None):
            ps = self._dev_params(body_src, dname)
            args, it = [], iter(ptrs)
            for ty, nm in ps:
                if nm in ctx:
                    args.append(ctx[nm])
                elif nm == "CTR":
                    s0, s1 = slot(ctr[0]), slot(ctr[1])
                    args.append(f"(step ? ({ty})A[{s1}] : ({ty})A[{s0}])")
                else:
                    args.append(f"({ty})A[{slot(next(it))}]")
            rest = list(it)
            assert not rest, (dname, len(rest))
            return f"{dname}(" + ", ".join(args) + ");"

        ctr = (self._ctr_ptr, self._ctr2_ptr)
        ph = [
            _ptr(x)
            for x in (
                self.H[0],
                self.H[1],
                self.H[2],
                self.SH[0],
                self.SH[1],
                self.SH[2],
                self.E[0],
                self.E[1],
                self.E[2],
                self.CT,
                self.QT,
            )
        ]
        if self._cfssp:
            ph[3:6] = [_ptr(x) for x in self.PS["H"]]
            ph += [_ptr(x) for x in self.PR["H"]]
        elif self._cfs:
            ph += [_ptr(x) for x in self.RH]
        pd = self._kd_ptrs(self.P, self.Pp)
        cH = call("dH", ph, {"i0": "layer", "bxx": "bx"})
        cD = call("dD", pd, {"i0": "layer", "bxx": "bx"})
        cSH = (
            call("dSrcH", self._src_fn["kSrcH"]["ptrs"][:-1], {"p0": "a0", "p1": "a1"}, ctr)
            if "kSrcH" in self._src_fn
            else ""
        )
        cSE = (
            call("dSrcE", self._src_fn["kSrcE"]["ptrs"][:-1], {"p0": "a0", "p1": "a1"}, ctr)
            if "kSrcE" in self._src_fn
            else ""
        )
        cR = []
        for ci, c in enumerate(AX):
            if "kR" + c in self._src_fn:
                pr = list(self._src_fn["kR" + c]["ptrs"])
                pr[4] = _ptr(
                    self.P
                )  # incremental (pinc) or non-dispersive: P in place, read self.P
                n1 = int(sim._shape("E" + c)[1])
                cR.append((ci, n1, call("dR" + c, pr[1:], {"i": "layer", "j0": "j0", "j1": "j1"})))
        cRc = []  # per-cell kR (merged into the kD block tail)
        for ci, c in enumerate(AX):
            if "kR" + c in self._src_fn:
                pr = list(self._src_fn["kR" + c]["ptrs"])
                pr[4] = _ptr(self.P)
                shp = sim._shape("E" + c)
                cRc.append(
                    (
                        ci,
                        int(shp[1]) * int(shp[2]),
                        call("dRc" + c, pr[1:], {"i": "layer", "L0": "L0", "L1": "L1"}),
                    )
                )
        cO = []
        for ci, c in enumerate(AX):
            if c in self._ko:
                f = self._ko[c]
                po = [
                    _ptr(self.E[f["a"]]),
                    _ptr(self.D[f["b1"]]),
                    _ptr(self.D[f["b2"]]),
                    _ptr(self.DM),
                    _ptr(self.UT),
                    _ptr(self.CT),
                    _ptr(self.QT),
                ]
                cO.append((ci, call("dO" + c, po, {"r0": "rr"})))
        cS = (
            call(
                "dSamp",
                self._samps,
                {"pH0": "h0", "pH1": "h1", "pE0": "e0", "pE1": "e1", "q": "qq + threadIdx.x"},
                ctr,
            )
            if "kSampS" in self._src_fn
            else ""
        )
        # ---- per-layer range table LT[(n0+1)x8]: prefix offsets of H sources, E sources, kO(x,y,z) rows,
        # sample H, sample E; column 7 = kR layer mask
        LT = np.zeros((n0 + 1, 8), np.int64)
        lo = getattr(self, "_lay_off", {})
        if "kSrcH" in self._src_fn:
            LT[:, 0] = lo["H"]
        if "kSrcE" in self._src_fn:
            LT[:, 1] = lo["E"]
        for ci, c in enumerate(AX):
            if c in self._ko:
                LT[:, 2 + ci] = np.searchsorted(
                    np.asarray(self._ko_rows[c]), np.arange(n0 + 1), "left"
                )
        if "kSampS" in self._src_fn:
            LT[:, 5] = self._smp_lay["H"]
            LT[:, 6] = self._smp_lay["E"]
        for ci, c in enumerate(AX):
            if c in getattr(self, "reE", {}) and "kR" + c in self._src_fn:
                ly = np.asarray(self.reE[c].copy_to_host(), np.int64)
                LT[ly, 7] |= 1 << ci
        assert LT.max() < 2**31
        # ---- lag waves: in-flight waves ~ resident blocks / tickets per wave; big task classes g waves apart,
        # small classes 2 waves
        names = ["kQ", "kZr"]
        T = "float" if self._f32 else "double"
        kz = Tpl.render("persist_zr.cu")

        def kq_src(LG):
            cs = "".join(f"  if (kd == {k}) return {v};\n" for k, v in enumerate(cnt))
            rsec = "".join(
                f"""      if (m & {1 << ci}) {{ const int cs = ({n1} + {NT} - 1) / {NT}; const int j0 = r * cs;
        const int j1 = min({n1}, j0 + cs); if (j0 < j1) {cc} }}\n"""
                for ci, n1, cc in cR
            )
            osec = "".join(
                f"""      {{ const int o0 = LT[layer * 8 + {2 + ci}], o1 = LT[(layer + 1) * 8 + {2 + ci}];
        const int cs = (o1 - o0 + {NT} - 1) / {NT}; const int a0 = o0 + r * cs, a1 = min(o1, a0 + cs);
        for (int rr = a0; rr < a1; ++rr) {cc} }}\n"""
                for ci, cc in cO
            )
            return Tpl.render(
                "persist7.cu",
                cs=cs,
                off_lg=(n0 + 1) * 8,
                n0=n0,
                BP=BP,
                minb=(", " + str(self._sw.tp_minb) if self._sw.tp_minb else ""),
                tk_off=14 * n0,
                per=per,
                cH=cH,
                cD=cD,
                NT=NT,
                cSH=cSH,
                cSE=cSE,
                rsec=rsec,
                osec=osec,
                cS=cS,
            )

        # Compile once for occupancy (registers independent of lag waves), then fix the lag waves (runtime param)
        LG0 = [0] * 14
        opts = ["-I" + _site_bin("cuda_nvcc", "include")]
        off_lg = (n0 + 1) * 8
        off_soh = off_lg + 2 * nk
        off_soe = off_soh + n0 * gxH + 1

        def kq_src_fuse(LG):
            """4 classes: 0 H (kH block + its H sources), 1 D (kD block + its E sources + per-cell kR), 2 YO, 3 YS.
            Sources and kR only touch their own cell (sources: F[l], S[ls]; kR: same-cell D, P, eps^-1),
            applied on the spot by the block that finished the chunk -> bitwise-identical to whole-layer order."""
            cs = "".join(f"  if (kd == {k}) return {v};\n" for k, v in enumerate(cnt))
            rsec = "".join(
                f"""      if (m & {1 << ci}) {{ const int L1 = min({npl}, L0 + {BP * U}); if (L0 < L1) {cc} }}\n"""
                for ci, npl, cc in cRc
            )
            osec = "".join(
                f"""      {{ const int o0 = LT[layer * 8 + {2 + ci}], o1 = LT[(layer + 1) * 8 + {2 + ci}];
        const int cs = (o1 - o0 + {NT} - 1) / {NT}; const int a0 = o0 + r * cs, a1 = min(o1, a0 + cs);
        for (int rr = a0; rr < a1; ++rr) {cc} }}\n"""
                for ci, cc in cO
            )
            srcH = (
                f"""      __syncthreads();
      {{ const int a0 = LT[{off_soh} + layer * {gxH} + bx], a1 = LT[{off_soh} + layer * {gxH} + bx + 1];
        if (a0 < a1) {{ {cSH} }} }}\n"""
                if cSH
                else ""
            )
            srcE = (
                f"""      __syncthreads();
      {{ const int a0 = LT[{off_soe} + layer * {gxD} + bx], a1 = LT[{off_soe} + layer * {gxD} + bx + 1];
        if (a0 < a1) {{ {cSE} }} }}\n"""
                if cSE
                else ""
            )
            kr = (
                f"""      {{ const int m = LT[layer * 8 + 7];
      if (m) {{ __syncthreads(); const int L0 = bx * {BP * U};
{rsec}      }} }}\n"""
                if cRc
                else ""
            )
            return Tpl.render(
                "persist4.cu",
                cs=cs,
                off_lg=off_lg,
                n0=n0,
                BP=BP,
                minb=(", " + str(self._sw.tp_minb) if self._sw.tp_minb else ""),
                tk_off=2 * nk * n0,
                per=per,
                lastlag=2 * nk - 1,
                cH=cH,
                srcH=srcH,
                cD=cD,
                srcE=srcE,
                kr=kr,
                osec=osec,
                NT=NT,
                cS=cS,
            )

        def build(LG):
            src = body_src + kz + (kq_src_fuse(LG) if FUSE else kq_src(LG))
            if self._sw.tp_noinl:
                for nm_ in (
                    "dSrcH",
                    "dSrcE",
                    "dRx",
                    "dRy",
                    "dRz",
                    "dRcx",
                    "dRcy",
                    "dRcz",
                    "dOx",
                    "dOy",
                    "dOz",
                    "dSamp",
                ):
                    src = src.replace(
                        f"__device__ __forceinline__ void {nm_}(",
                        f"__device__ __noinline__ void {nm_}(",
                    )
            if self.sim.cfg.cpp_dump_tp:
                open(self.sim.cfg.cpp_dump_tp, "w", encoding="utf-8").write(src)
            mod = d.chk(
                drv.cuModuleLoadData(
                    nvrtc_compile(
                        src.encode(),
                        d.arch,
                        opts,
                        cfg=self.sim.cfg,
                        extra_dirs=tuple(self.sim.cfg.cuda_extra_dirs),
                    )
                ),
                "load kQ",
            )
            self._mods.append(mod)
            return {nm: d.chk(drv.cuModuleGetFunction(mod, nm.encode()), nm) for nm in names}

        fn = build(LG0)
        occ = d.chk(drv.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn["kQ"], BP, 0), "occ")
        Ad = drv.CUdevice_attribute
        sms = d.chk(
            drv.cuDeviceGetAttribute(
                Ad.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d.chk(drv.cuDeviceGet(0), "dev")
            ),
            "sm",
        )
        nb = int(occ) * int(sms)
        _check_persist_occupancy(int(occ), nb)
        win = -(-nb // per)
        g = self._sw.tp_g or (
            win + 1 if win > 2 else max(1, win)
        )  # 5090 sweep: Mode r20 win 7 -> g 8 best; r40 win 2 -> g 2
        s = self._sw.tp_s  # gap between small task classes (they only wait on the previous small class; short spins cheap; lag layers must fit L2 at r40)
        if FUSE:
            # H0 0; D0 g (waits H[i], H[i-1]); YO0 2g+1 (waits D[i+1]); YS0 +s more; step 2 lags another g
            LG = [0, g, 2 * g + 1, 2 * g + 1 + s]
        else:
            LG = [0, g, g + s, 2 * g + s, 2 * g + 2 * s, 2 * g + 3 * s + 1, 2 * g + 4 * s + 1]
        LG = LG + [x + LG[-1] + g for x in LG]
        self.fn.update(fn)  # lag-wave table is a runtime param (appended to LT); compile once
        tail = [np.asarray(LG, np.int64)]
        if FUSE:
            co = getattr(self, "_chunk_off", {})
            tail.append(co["H"] if "kSrcH" in self._src_fn else np.zeros(n0 * gxH + 1, np.int64))
            tail.append(co["E"] if "kSrcE" in self._src_fn else np.zeros(n0 * gxD + 1, np.int64))
        LT = np.concatenate([LT.reshape(-1)] + tail)
        assert LT.max() < 2**31
        regs = d.chk(
            drv.cuFuncGetAttribute(drv.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fn["kQ"]),
            "regs",
        )
        self._tp_info = dict(
            bs=BP,
            nb=nb,
            occ=int(occ),
            per=per,
            g=g,
            LG=LG,
            gx=(gxH, gxD),
            NT=NT,
            n0=n0,
            regs=int(regs),
        )
        import sys

        print(
            f"[lfdtd] tpersist: persistent kernel {nb} blocks x {BP} ({regs} regs), {per} tickets/wave, "
            f"dependency gap {g} waves, lag {LG[-1]} layers",
            file=sys.stderr,
            flush=True,
        )
        return A, LT

    def _tskew_prep(self) -> None:
        """Host-side prep for cross-step segmentation: kR layer table, kO row table and flux-plane sample
        points all cut into per-x-segment ranges.
        - kR: layer table ascending (layers independent; order does not affect results);
        - kO: row table already i-ascending (np.nonzero row-major);
        - flux planes: sample points stably reordered by x layer, fold tables (PB/PN/PF/PO) moved along —
          each point's accumulation position and order travel with the point, so DFT results are bitwise unchanged."""
        sim = self.sim
        cu = G._cuda()
        starts = np.array([i0 for i0, _ in self._segs], np.int64)
        S = len(self._segs)

        def rng(lay_sorted):
            return [
                (
                    int(np.searchsorted(lay_sorted, i0, "left")),
                    int(np.searchsorted(lay_sorted, i0 + nl, "left")),
                )
                for i0, nl in self._segs
            ]

        self._reE_rng = {}
        for c in list(getattr(self, "reE", {}) or {}):
            ly = np.sort(np.asarray(self.reE[c].copy_to_host(), np.int64))
            self.reE[c] = cu.to_device(ly)
            self._reE_rng[c] = rng(ly)
        self._ko_rng = {c: rng(np.asarray(self._ko_rows[c])) for c in self._ko} if self._ko else {}
        for c, r in self._ko_rng.items():
            assert np.all(np.diff(self._ko_rows[c]) >= 0), "kO row table not i-ascending"
        self._smp_rng = {}
        for kind in "HE":
            T = self.pt.get(kind)
            if T is None:
                continue
            pk = np.asarray(T["pk"].copy_to_host())
            comp = pk[:, 0].astype(np.int64)
            idx = pk[:, 1].astype(np.int64)
            lay = np.empty(idx.size, np.int64)
            for a, c in enumerate(AX):
                s = sim._shape(kind + c)
                m = comp == a
                lay[m] = idx[m] // (int(s[1]) * int(s[2]))
            seg = np.searchsorted(starts, lay, "right") - 1
            o = np.argsort(
                lay, kind="stable"
            )  # stable by layer (hence by segment); accumulation travels with each point -> bitwise unchanged
            T["pk"] = cu.to_device(np.ascontiguousarray(pk[o]))
            for k in ("base", "np", "nf", "po"):
                T[k] = cu.to_device(np.ascontiguousarray(np.asarray(T[k].copy_to_host())[o]))
            ss = seg[o]
            n0 = int(max(self.gH[1], self.gD[1]))
            self._smp_lay = getattr(self, "_smp_lay", {})
            self._smp_lay[kind] = np.searchsorted(lay[o], np.arange(n0 + 1), "left").astype(
                np.int64
            )
            self._smp_rng[kind] = [
                (int(np.searchsorted(ss, s, "left")), int(np.searchsorted(ss, s, "right")))
                for s in range(S)
            ]

    def _build_graph(self) -> None:
        self._keep = []
        self._deps = {}
        self._ctr_ptr = 0
        self._ctr_zero = (ctypes.c_int64 * 9)(0, 0, 0, 0, 0, 0, 0, 0, 0)
        ppu = getattr(self, "_ppu", None)
        if ppu is not None:
            ppu.pqpack_build(self)
            if ppu._zpack or ppu._pq or {"zpack", "pqpack"} & ppu.xforms:
                # kQ compiles from the pre-transform cpp_source: packed psi / interleaved P/Pp
                # device buffers would be read with the untransformed layout.
                self._tpersist = False
        if self._cfssp:
            self._psp_alloc()
        if self._invpal:
            cu = G._cuda()
            self.IX = [cu.to_device(np.ascontiguousarray(x).reshape(-1)) for x in self._ix_host]
        self._alloc_blocks()
        if self._tskew:
            # Dynamic prerequisites: DECIM=1; off-diagonal requires KOROWS (kO segmented by row); flux planes
            # H/E both present or both absent
            hasH, hasE = self.pt.get("H") is not None, self.pt.get("E") is not None
            if self.decim != 1 or (self.od and not self._korows) or (hasH != hasE):
                self._tskew = False
                self._tpersist = False
        if self.merged or self.ntot:
            self._cpp_stepctr()
        if self._seg:
            self._seg_plan()
        if self._tskew:
            self._tskew_prep()
        self._cpp_src("H")
        self._cpp_src("E")
        self._cpp_sample2()
        self._cpp_fold()
        self._cpp_reE()
        if self._tskew:
            self._cpp_tail()
        self._src_lines += self._cpp_image()
        extra = "\n".join(self._src_lines)
        if extra.strip():
            names = list(self._src_fn) + ["kO" + c for c in self._ko]
            names += [nm for nm, _ in self.kimg]
            if "kFold2" in self._src_fn:
                names.append("kFoldN")  # sync() only, not in the graph
            if self._ctr_ptr:
                names.append("kBump")
            if self._tskew and self._ctr_ptr:
                names.append("kBumpTo")
            self._load("\n".join(self._pre) + "\n" + extra, names)
            if self._tpersist and self._tskew and self._ctr_ptr:
                A, LT = self._cpp_persist(extra)
                cu = G._cuda()
                self._tpA = cu.to_device(np.asarray(A, np.uint64))
                self._tpLT = cu.to_device(np.ascontiguousarray(LT.astype(np.int32).reshape(-1)))
                self._tpN = 14 * int(self._tp_info["n0"]) + 1
                self._tpFL = cu.device_array(self._tpN, np.int32)
            else:
                self._tpersist = False

        d = _Drv.get()
        drv = d.drv
        # ---- graphs. P/Pp ping-pong: numba swaps the two Python array names after kD each step, but a
        # cuGraphLaunch graph is dead — node params frozen at instantiation. So build TWO isomorphic graphs
        # by step parity:
        #   pair[0]: kD(P=self.P, Pp=self.Pp), kR reads self.Pp
        #   pair[1]: kD(P=self.Pp, Pp=self.P), kR reads self.P
        # step() picks by n&1 and mirrors the swap on the host (so sync() copyback is still P^{n+1}).
        # Without dispersion both graphs have identical params; build only one.
        self._pair = []
        for k in range(2 if (self.pol and not self.pinc) else 1):
            p_old, p_new = (self.P, self.Pp) if k == 0 else (self.Pp, self.P)
            nodes = self._nodes_for(p_old, p_new)
            self._pair.append(self._instantiate(nodes))
            if k == 0:
                self._node_names = [x[0] for x in nodes]
        self._par = 0  # host-side P currently matches pair[0]'s p_old (flips each step)
        self._pair2 = []
        if self._tskew and self._ctr_ptr:
            for k in range(len(self._pair)):
                self._pair2.append(
                    self._instantiate(
                        self._tpersist_nodes() if self._tpersist else self._tskew_nodes(k)
                    )
                )
        self._build_flush_graph()

    def _kd_ptrs(self, p_old, p_new):
        pd = [
            _ptr(x)
            for x in (
                self.D[0],
                self.D[1],
                self.D[2],
                self.SD[0],
                self.SD[1],
                self.SD[2],
                self.H[0],
                self.H[1],
                self.H[2],
                self.E[0],
                self.E[1],
                self.E[2],
                self.INV[0],
                self.INV[1],
                self.INV[2],
                self.CT,
                self.UF,
            )
        ]
        pd += [_ptr(p_old), _ptr(p_new)]
        pd += [_ptr(x) for x in (self.SQ, self.RC, self.RV, self.DM, self.DN, self.QT)]
        if self._cfssp:
            pd[3:6] = [_ptr(x) for x in self.PS["D"]]
            pd += [_ptr(x) for x in self.PR["D"]]
        elif self._cfs:
            pd += [_ptr(x) for x in self.RD]
        if self._invpal:
            pd += [_ptr(x) for x in self.IX]
        return pd

    def _seg_nodes(self, mk, ph, p_old, p_new):
        """O5': kH[s] -> kSrcH[s] (this segment's H-source targets) -> kD[s], s increasing along x.

        Correctness: kD[s] reads H(i), H(i-1) for i in segment s — H(i0-1) was computed and source-injected
        in the previous segment; kH[s+1] reads E(i), E(i+1) for i >= segment s+1's start, and kD[s] only
        writes E below that start, so it still reads old values. Same values and order as whole-block
        kH -> kSrcH -> kD."""
        out = []
        pd = self._kd_ptrs(p_old, p_new)
        f = self._src_fn.get("kSrcH")
        if self._sw.seg_fuse:
            segs, srcs = self._segs, self._seg_src
            assert self.bH == self.bD
            gx = max(int(self.gH[0]), int(self.gD[0]))

            def srcnode(s):
                q0, q1 = srcs[s]
                if f is not None and q1 > q0:
                    out.append(
                        (
                            "kSrcH",
                            mk(f["ptrs"] + [q0, q1]),
                            ((q1 - q0 + 127) // 128, 1, 1),
                            (128, 1, 1),
                        )
                    )

            out.append(("kH", mk(ph + [segs[0][0]]), (self.gH[0], segs[0][1], 1), (self.bH, 1, 1)))
            srcnode(0)
            for s in range(len(segs)):
                i0D, nlD = segs[s]
                i0H, nlH = segs[s + 1] if s + 1 < len(segs) else (0, 0)
                out.append(
                    (
                        "kHD",
                        mk(self._hd_args(ph, pd, i0H, i0D, nlH)),
                        (gx, nlH + nlD, 1),
                        (self.bH, 1, 1),
                    )
                )
                if s + 1 < len(segs):
                    srcnode(s + 1)
            return out
        if not self._sw.seg_dag:
            for (i0, nl), (q0, q1) in zip(self._segs, self._seg_src):
                out.append(("kH", mk(ph + [i0]), (self.gH[0], nl, 1), (self.bH, 1, 1)))
                if f is not None and q1 > q0:
                    out.append(
                        (
                            "kSrcH",
                            mk(f["ptrs"] + [q0, q1]),
                            ((q1 - q0 + 127) // 128, 1, 1),
                            (128, 1, 1),
                        )
                    )
                out.append(("kD", mk(pd + [i0]), (self.gD[0], nl, 1), (self.bD, 1, 1)))
            return out
        # DAG (seg_dag=1): kD[s] and kH[s+1] can run concurrently (no cross read/write), hiding inter-node gaps.
        #   kH[s]  <- kH[s-1], kD[s-2] (kH at most two segments ahead, preserving L2 locality)
        #   kSrcH[s] <- kH[s]
        #   kD[s]  <- kH[s], kSrcH[s], kD[s-1]
        # Read/write sets: kH[s] writes H of segment s, reads E of segment s and the first layer of s+1;
        # kD[s] writes E (and D) of segment s, reads H of segment s and the last layer of s-1. The E written
        # by kD[s] is read only by kH[s-1] (last layer) and kH[s] — both its predecessors. All other pairs
        # disjoint, so bitwise-identical to serial.
        H, S, Dn = [], [], []
        for s, ((i0, nl), (q0, q1)) in enumerate(zip(self._segs, self._seg_src)):
            h = ("kH", mk(ph + [i0]), (self.gH[0], nl, 1), (self.bH, 1, 1))
            dep = [] if s == 0 else [H[s - 1][1]]
            if s >= 2:
                dep.append(Dn[s - 2][1])
            self._deps[id(h[1])] = dep if s else None
            H.append(h)
            sr = None
            if f is not None and q1 > q0:
                sr = (
                    "kSrcH",
                    mk(f["ptrs"] + [q0, q1]),
                    ((q1 - q0 + 127) // 128, 1, 1),
                    (128, 1, 1),
                )
                self._deps[id(sr[1])] = [h[1]]
            S.append(sr)
            dn = ("kD", mk(pd + [i0]), (self.gD[0], nl, 1), (self.bD, 1, 1))
            Dn.append(dn)
        for s, dn in enumerate(Dn):
            dep = [H[s][1]] + ([S[s][1]] if S[s] else []) + ([Dn[s - 1][1]] if s else [])
            self._deps[id(dn[1])] = dep
        # Emission order: kH0 (S0) kH1 (S1) kD0 kH2 (S2) kD1 ... kD[n-1] (last node kD[n-1]; later nodes
        # depend on it by default)
        n = len(H)
        out += [H[0]] + ([S[0]] if S[0] else [])
        for s in range(n):
            if s + 1 < n:
                out += [H[s + 1]] + ([S[s + 1]] if S[s + 1] else [])
            out.append(Dn[s])
        return out

    def _nodes_for(self, p_old, p_new):
        """Node list for one full step (order item-for-item identical to GPUState.step())."""
        keep = self._keep

        def mk(ptrs):
            a = _Args(ptrs)
            keep.append(a)
            return a

        nodes = []
        ph = [
            _ptr(x)
            for x in (
                self.H[0],
                self.H[1],
                self.H[2],
                self.SH[0],
                self.SH[1],
                self.SH[2],
                self.E[0],
                self.E[1],
                self.E[2],
                self.CT,
                self.QT,
            )
        ]
        if self._cfssp:  # sparse psi: S/R pointers become direction-compressed psi arrays
            ph[3:6] = [_ptr(x) for x in self.PS["H"]]
            ph += [_ptr(x) for x in self.PR["H"]]
        elif self._cfs:
            ph += [_ptr(x) for x in self.RH]
        self._kh_ph = list(ph)
        if self._seg:
            nodes += self._seg_nodes(mk, ph, p_old, p_new)
        else:
            nodes.append(
                (
                    "kH",
                    mk(ph + [0] if self._xsplit else ph),
                    (self.gH[0], self.gH[1], 1),
                    (self.bH, 1, 1),
                )
            )
        if "kSrcH" in self._src_fn and not self._seg:
            f = self._src_fn["kSrcH"]
            nodes.append(("kSrcH", mk(f["ptrs"]), f["grid"], f["block"]))
        if (
            "kSampleH" in self._src_fn
        ):  # per-kind sampling: H stays at numba's position (before kD; with segments, after each segment — H no longer changes)
            f = self._src_fn["kSampleH"]
            nodes.append(("kSampleH", mk(f["ptrs"]), f["grid"], f["block"]))
        pd = self._kd_ptrs(p_old, p_new)
        if not self._seg:
            nodes.append(("kD", mk(pd), (self.gD[0], self.gD[1], 1), (self.bD, 1, 1)))
        if "kSrcE" in self._src_fn:
            f = self._src_fn["kSrcE"]
            nodes.append(
                (
                    "kSrcE",
                    mk(f["ptrs"] + ([0, self.merged["E"]["n"]] if self._tskew else [])),
                    f["grid"],
                    f["block"],
                )
            )
        for nm, n in self.kimg:  # Bloch: D periodic images (after sources, before kR)
            nodes.append(
                (
                    nm,
                    mk([_ptr(self.D[0]), _ptr(self.D[1]), _ptr(self.D[2])]),
                    ((n + 255) // 256, 1, 1),
                    (256, 1, 1),
                )
            )
        for c in AX:
            if "kR" + c in self._src_fn:
                f = self._src_fn["kR" + c]
                a = list(f["ptrs"])
                # kR reads "the new value of P from the previous step": non-incremental reads what kD just wrote
                # into Pp (becomes P after the swap); incremental (pinc) does not swap, P updates in place,
                # so read p_old (= self.P).
                a[4] = _ptr(p_old if self.pinc else p_new)
                if self._tskew:
                    a.append(0)
                nodes.append(("kR" + c, mk(a), f["grid"], f["block"]))
        for c, f in self._ko.items():  # off-diagonal (numba: after all kR, before kImg)
            a = f["a"]
            nodes.append(
                (
                    "kO" + c,
                    mk(
                        [
                            _ptr(self.E[a]),
                            _ptr(self.D[f["b1"]]),
                            _ptr(self.D[f["b2"]]),
                            _ptr(self.DM),
                            _ptr(self.UT),
                            _ptr(self.CT),
                        ]
                        + ([_ptr(self.QT)] if self._korows else [])
                        + ([0] if self._ko_r0 else [])
                    ),
                    f["grid"],
                    f["block"],
                )
            )
        for nm, n in self.kimg:  # Bloch: E periodic images (after kO, y then z)
            nodes.append(
                (
                    nm,
                    mk([_ptr(self.E[0]), _ptr(self.E[1]), _ptr(self.E[2])]),
                    ((n + 255) // 256, 1, 1),
                    (256, 1, 1),
                )
            )
        if "kSample2" in self._src_fn:
            f = self._src_fn["kSample2"]
            nodes.append(("kSample2", mk(f["ptrs"]), f["grid"], f["block"]))
        if "kSampS" in self._src_fn:
            nodes.append(self._samp_node(mk, self._ctr_ptr, None))
        for nm in ("kSampleE",):  # per-kind sampling: E stays in place (after kO)
            if nm in self._src_fn:
                f = self._src_fn[nm]
                nodes.append((nm, mk(f["ptrs"]), f["grid"], f["block"]))
        if "kFold2" in self._src_fn:
            f = self._src_fn["kFold2"]
            nodes.append(("kFold2", mk(f["ptrs"]), f["grid"], f["block"]))
        if self._ctr_ptr:
            nodes.append(("kBump", mk([self._ctr_ptr]), (1, 1, 1), (1, 1, 1)))
        if self._sw.taildag and not self.kimg:
            self._tail_dag(nodes)
        return nodes

    def _tail_dag(self, nodes):
        """taildag=1: turn the kR{c}/kO{c} chain into per-component parallel branches: kR_c writes only E_c,
        reads D_c; kO_c writes only E_c, reads D (other components). No cross-component read/write overlap;
        same-component kR_c -> kO_c order preserved. Branches join at the next node (sampling). Per-node
        formulas unchanged -> bitwise-identical; only saves serial gaps between small kernels."""
        idx = [q for q, n in enumerate(nodes) if n[0][:2] in ("kR", "kO") and len(n[0]) == 3]
        if (
            len(idx) < 2
            or idx != list(range(idx[0], idx[-1] + 1))
            or idx[0] == 0
            or idx[-1] + 1 >= len(nodes)
        ):
            return
        deps = getattr(self, "_deps", None)
        if deps is None:
            deps = self._deps = {}
        head = nodes[idx[0] - 1][1]
        tails = {}
        for q in idx:
            nm, args = nodes[q][0], nodes[q][1]
            deps[id(args)] = [tails.get(nm[2], head)]
            tails[nm[2]] = args
        deps[id(nodes[idx[-1] + 1][1])] = list(tails.values())

    def _samp_node(self, mk, ctr, s):
        """kSampS node: s=None = all sample points, else segment s's points (range after x-layer reorder)."""
        if s is None:
            h0, h1 = 0, int(self.pt["H"]["n"])
            e0, e1 = 0, int(self.pt["E"]["n"])
        else:
            h0, h1 = self._smp_rng["H"][s]
            e0, e1 = self._smp_rng["E"][s]
        n = max(h1 - h0, e1 - e0)
        if n <= 0:
            return None
        return (
            "kSampS",
            mk(self._samps + [ctr, h0, h1, e0, e1]),
            ((n + 127) // 128, 1, 1),
            (128, 1, 1),
        )

    def _tpersist_nodes(self):
        """Two-step graph for the persistent kernel: CTR->CTR2, zero flags, kQ (all work of both steps),
        fold (step-2 counter), CTR2->CTR."""
        keep = self._keep

        def mk(ptrs):
            a = _Args(ptrs)
            keep.append(a)
            return a

        info = self._tp_info
        nodes = [
            ("kBumpTo", mk([self._ctr_ptr, self._ctr2_ptr]), (1, 1, 1), (1, 1, 1)),
            (
                "kZr",
                mk([_ptr(self._tpFL), self._tpN]),
                ((self._tpN + 255) // 256, 1, 1),
                (256, 1, 1),
            ),
            (
                "kQ",
                mk([_ptr(self._tpA), _ptr(self._tpFL), _ptr(self._tpLT)]),
                (info["nb"], 1, 1),
                (info["bs"], 1, 1),
            ),
        ]
        if "kFold2" in self._src_fn:
            f = self._src_fn["kFold2"]
            p = list(f["ptrs"])
            p[-1] = self._ctr2_ptr
            nodes.append(("kFold2", mk(p), f["grid"], f["block"]))
        nodes.append(("kBumpTo", mk([self._ctr2_ptr, self._ctr_ptr]), (1, 1, 1), (1, 1, 1)))
        return nodes

    def _tskew_nodes(self, k):
        """Node list of the cross-step (two-step) graph. Step n uses (P,Pp) parity k and counter CTR; step n+1
        uses parity k^1 and counter CTR2.
        Iteration s: A = step n segment s kH->kSrcH->kD->kSrcE->kR; B = step n segment s-1 kO->sampling;
                     C = step n+1 segment s-2 kH->...->kR; D = step n+1 segment s-3 kO->sampling.
        Dependencies (segments >= 2 layers): kO reads D to i+/-1, so it lags one segment (B after A);
        kH(n+1)[s-2] reads E^{n+1} to the first layer of segment s-1, whose kO ran in this iteration's B;
        when kD(n+1)[s-2] overwrites segment s-2 D/E, step n's kO[s-1] and sampling[s-1] that read it are done;
        H sampling reads H to i-1 (last layer of segment s-2), and the kH(n+1)[s-2] overwriting it is in C, after B."""
        keep = self._keep

        def mk(ptrs):
            a = _Args(ptrs)
            keep.append(a)
            return a

        pars = [
            ((self.P, self.Pp) if k == 0 else (self.Pp, self.P)),
            ((self.Pp, self.P) if k == 0 else (self.P, self.Pp)),
        ]
        if not (self.pol and not self.pinc):
            pars = [(self.P, self.Pp), (self.P, self.Pp)]
        ctrs = [self._ctr_ptr, self._ctr2_ptr]
        ph = [
            _ptr(x)
            for x in (
                self.H[0],
                self.H[1],
                self.H[2],
                self.SH[0],
                self.SH[1],
                self.SH[2],
                self.E[0],
                self.E[1],
                self.E[2],
                self.CT,
                self.QT,
            )
        ]
        if self._cfssp:
            ph[3:6] = [_ptr(x) for x in self.PS["H"]]
            ph += [_ptr(x) for x in self.PR["H"]]
        elif self._cfs:
            ph += [_ptr(x) for x in self.RH]
        fH, fE = self._src_fn.get("kSrcH"), self._src_fn.get("kSrcE")

        def with_ctr(ptrs, ctr):
            p = list(ptrs)
            p[-1] = ctr
            return p

        def partA(t, s):
            p_old, p_new = pars[t]
            ctr = ctrs[t]
            i0, nl = self._segs[s]
            out = [("kH", mk(ph + [i0]), (self.gH[0], nl, 1), (self.bH, 1, 1))]
            q0, q1 = self._seg_src[s]
            if fH is not None and q1 > q0:
                out.append(
                    (
                        "kSrcH",
                        mk(with_ctr(fH["ptrs"], ctr) + [q0, q1]),
                        ((q1 - q0 + 127) // 128, 1, 1),
                        (128, 1, 1),
                    )
                )
            out.append(
                ("kD", mk(self._kd_ptrs(p_old, p_new) + [i0]), (self.gD[0], nl, 1), (self.bD, 1, 1))
            )
            q0, q1 = self._seg_srcE[s]
            if fE is not None and q1 > q0:
                out.append(
                    (
                        "kSrcE",
                        mk(with_ctr(fE["ptrs"], ctr) + [q0, q1]),
                        ((q1 - q0 + 127) // 128, 1, 1),
                        (128, 1, 1),
                    )
                )
            for c in AX:
                if "kR" + c in self._src_fn:
                    l0, l1 = self._reE_rng[c][s]
                    if l1 > l0:
                        f = self._src_fn["kR" + c]
                        a = list(f["ptrs"])
                        a[4] = _ptr(p_old if self.pinc else p_new)
                        out.append(("kR" + c, mk(a + [l0]), (f["grid"][0], l1 - l0, 1), f["block"]))
            return out

        def partB(t, s):
            ctr = ctrs[t]
            out = []
            for c, f in self._ko.items():
                r0, r1 = self._ko_rng[c][s]
                if r1 > r0:
                    a = f["a"]
                    out.append(
                        (
                            "kO" + c,
                            mk(
                                [
                                    _ptr(self.E[a]),
                                    _ptr(self.D[f["b1"]]),
                                    _ptr(self.D[f["b2"]]),
                                    _ptr(self.DM),
                                    _ptr(self.UT),
                                    _ptr(self.CT),
                                    _ptr(self.QT),
                                    r0,
                                ]
                            ),
                            (r1 - r0, 1, 1),
                            f["block"],
                        )
                    )
            if "kSampS" in self._src_fn:
                nd = self._samp_node(mk, ctr, s)
                if nd is not None:
                    out.append(nd)
            return out

        S = len(self._segs)
        nodes = [("kBumpTo", mk([self._ctr_ptr, self._ctr2_ptr]), (1, 1, 1), (1, 1, 1))]
        if self._sw.tskew_split:
            for s in range(S + 3):
                if s < S:
                    nodes += partA(0, s)
                if 1 <= s <= S:
                    nodes += partB(0, s - 1)
                if 2 <= s <= S + 1:
                    nodes += partA(1, s - 2)
                if 3 <= s <= S + 2:
                    nodes += partB(1, s - 3)
        else:
            # Merged tail: T(t) = {kO segment s-1, sampling segment s-2} (one launch). Sampling lags kO by one more
            # segment; step n+1 lags 3 segments:
            #   A(n)[s] -> T(n){kO s-1, samp s-2} -> A(n+1)[s-3] -> T(n+1){kO s-4, samp s-5}
            # Sampling(n)[s-2] reads H to the last layer of segment s-3; the kH(n+1)[s-3] overwriting it comes
            # later; A(n+1)[s-3] reads E^{n+1} to the first layer of segment s-2, whose kO ran last iteration;
            # when kD(n+1)[s-3] overwrites segment s-3 D, step n's kO[s-2] reading it is already done.
            for s in range(S + 5):
                if s < S:
                    nodes += partA(0, s)
                nd = self._tail_node(mk, 0, s - 1, s - 2)
                if nd is not None:
                    nodes.append(nd)
                if 0 <= s - 3 < S:
                    nodes += partA(1, s - 3)
                nd = self._tail_node(mk, 1, s - 4, s - 5)
                if nd is not None:
                    nodes.append(nd)
        if "kFold2" in self._src_fn:
            f = self._src_fn["kFold2"]
            nodes.append(("kFold2", mk(with_ctr(f["ptrs"], self._ctr2_ptr)), f["grid"], f["block"]))
        nodes.append(("kBumpTo", mk([self._ctr2_ptr, self._ctr_ptr]), (1, 1, 1), (1, 1, 1)))
        return nodes

    def _instantiate(self, nodes):
        d = _Drv.get()
        drv = d.drv
        g = d.chk(drv.cuGraphCreate(0), "cuGraphCreate")
        prev = None
        made = {}
        deps_map = getattr(self, "_deps", {})
        if getattr(
            self, "_zs", False
        ):  # z-split launch: kH/kD each expand to z-inner + z-PML nodes (same params)
            ex = []
            for nm, args, grid, block in nodes:
                if nm in ("kH", "kD"):
                    for v in ("zi", "zp"):
                        ex.append((nm + v, args, (self._zg[(nm[1], v)], grid[1], grid[2]), block))
                else:
                    ex.append((nm, args, grid, block))
            nodes = ex
        for nm, args, grid, block in nodes:
            cfg = drv.CUDA_KERNEL_NODE_PARAMS()
            cfg.func = self.fn[nm]
            cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid
            cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block
            cfg.sharedMemBytes = 0
            cfg.kernelParams = args.arr
            cfg.extra = 0
            if id(args) in deps_map:  # segment DAG: explicit predecessors (None = graph head)
                dl = deps_map[id(args)] or []
                deps = tuple(drv.CUgraphNode(made[id(x)]) for x in dl) or None
                nd = len(dl)
            elif prev and (
                (self._sw.pdl and self._seg and nm[:2] in ("kH", "kD")) or self._sw.pdl_all
            ):
                node = d.chk(drv.cuGraphAddKernelNode(g, None, 0, cfg), f"add {nm}")
                ed = drv.CUgraphEdgeData()
                ed.type = drv.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
                ed.from_port = 1  # CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC
                ed.to_port = 0
                d.chk(
                    drv.cuGraphAddDependencies_v2(g, [drv.CUgraphNode(prev)], [node], [ed], 1),
                    "pdl edge",
                )
                prev = node
                made[id(args)] = prev
                continue
            else:
                deps = (drv.CUgraphNode(prev),) if prev else None
                nd = 1 if prev else 0
            prev = d.chk(drv.cuGraphAddKernelNode(g, deps, nd, cfg), f"add {nm}")
            made[id(args)] = prev
        inst = d.chk(drv.cuGraphInstantiate(g, 0), "cuGraphInstantiate")
        return inst

    def _build_flush_graph(self) -> None:
        """Single-node kFoldN mini-graph; params are mutable c_uint64 cells (see _launch_foldn)."""
        self._gflush = None
        if "kFoldN" not in self.fn:
            return
        d = _Drv.get()
        drv = d.drv
        kinds = [(k, self.pt[k]) for k in "HE" if self.pt.get(k) is not None]
        self._flush_args = _Args(self._fold_ptrs(kinds))
        g = d.chk(drv.cuGraphCreate(0), "flush graph")
        cfg = drv.CUDA_KERNEL_NODE_PARAMS()
        cfg.func = self.fn["kFoldN"]
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (
            (max(T["n"] for _, T in kinds) + 127) // 128,
            1,
            1,
        )
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 128, 1, 1
        cfg.sharedMemBytes = 0
        cfg.kernelParams = self._flush_args.arr
        cfg.extra = 0
        d.chk(drv.cuGraphAddKernelNode(g, None, 0, cfg), "add kFoldN")
        self._gflush = d.chk(drv.cuGraphInstantiate(g, 0), "flush instantiate")

    def build_split(self, lo: int, hi: int) -> bool:
        """Split one step into two graphs: A = kH x layers [lo,hi) (does not read overlap-layer E), B = the
        remaining kH layers + all other nodes of the step. kH reads only E and writes only its own cell's H
        (layer order irrelevant), so A+B is bitwise-identical to the whole graph. Returns False when lo >= hi
        or kH has no i0 (sim.gpu_xsplit unset, or stream/z-split on). SEG uses _build_split_seg."""
        if self._seg:
            return self._build_split_seg(lo, hi)
        if not self._xsplit or self._pair2:
            return False
        n0 = int(self.gH[1])
        lo, hi = max(0, int(lo)), min(n0, int(hi))
        if lo >= hi:
            return False
        keep = self._keep

        def mk(ptrs):
            a = _Args(ptrs)
            keep.append(a)
            return a

        gx, bx = self.gH[0], (self.bH, 1, 1)
        self._splitA = self._instantiate([("kH", mk(self._kh_ph + [lo]), (gx, hi - lo, 1), bx)])
        self._splitB = []
        # pair[k]'s P direction is defined at build time (_par = 0); the host swaps P/Pp and flips _par each
        # step afterwards, so restore the original direction via _par
        P0, Pp0 = (self.P, self.Pp) if self._par == 0 else (self.Pp, self.P)
        for k in range(len(self._pair)):
            p_old, p_new = (P0, Pp0) if k == 0 else (Pp0, P0)
            nodes = self._nodes_for(p_old, p_new)
            assert nodes[0][0] == "kH"
            ph = self._kh_ph
            bnd = []
            if lo > 0:
                bnd.append(("kH", mk(ph + [0]), (gx, lo, 1), bx))
            if hi < n0:
                bnd.append(("kH", mk(ph + [hi]), (gx, n0 - hi, 1), bx))
            self._splitB.append(self._instantiate(bnd + nodes[1:]))
        self._split = (lo, hi)
        return True

    def _build_split_seg(self, lo: int, hi: int) -> bool:
        """Multi-GPU overlap with SEG (segment bounds aligned to the multi-GPU split). kH layer i reads only
        E(i), E(i+1) and writes H(i); kD layer i reads only H(i), H(i-1) and writes D/E/psi/P(i); overlap E
        layers are [0,G) and the right-end G layers, which [lo,hi) does not read (Sim3DMPI._overlap_setup).
          Graph A (computed during the exchange): inner layers segmented at the original length L:
            kH[a,b) -> segment H sources -> kD[max(a,lo+1),b). The H(i-1) read by kD(i) was computed and
            source-injected in this or the previous segment; when kD(i) writes E(i), the kH(i-1), kH(i) that
            read E(i) are done; kD writes only [lo+1,hi), never the overlap layers; kH reads up to E(hi), one
            layer before the right overlap.
          Graph B (after the exchange): left boundary kH[0,lo) -> sources -> kD[0,lo+1); right boundary
            kH[hi,n) -> sources -> kD[hi,n); then all post-kD nodes of the step (E sources, kR, kO, sampling,
            fold, counter). kD(lo) reads H(lo-1) (B) and H(lo) (A); when it writes E(lo), kH(lo-1), kH(lo)
            have finished reading; kD(hi) likewise.
        Per-cell formulas and per-source-target accumulation order match the whole-step graph (per-layer
        source ranges from _seg_reorder's layer-offset table) -> bitwise-identical. With P ping-pong (f64
        dispersive non-incremental) kD's P params vary by parity, so A and B are each built per parity."""
        if not self._xsplit_seg:
            return False
        nH = int(self.gH[1])
        n0 = int(max(self.gH[1], self.gD[1]))
        nD = int(self.gD[1])
        lo, hi = max(0, int(lo)), min(nH, int(hi))
        if hi - lo < 2:
            return False
        L = max(1, int(self.seginfo.get("layers") or (hi - lo)))
        keep = self._keep

        def mk(ptrs):
            a = _Args(ptrs)
            keep.append(a)
            return a

        fH = self._src_fn.get("kSrcH")
        off = getattr(self, "_lay_off", {}).get("H") if fH is not None else None
        assert fH is None or off is not None, (
            "H sources must be layer-reordered under segmentation (_seg_reorder)"
        )
        ph = self._kh_ph
        gxH, gxD, bH, bD = self.gH[0], self.gD[0], (self.bH, 1, 1), (self.bD, 1, 1)

        def kh(a, b):
            b = min(b, nH)
            return [("kH", mk(ph + [a]), (gxH, b - a, 1), bH)] if b > a else []

        def src(a, b):
            if fH is None:
                return []
            q0, q1 = int(off[min(a, n0)]), int(off[min(b, n0)])
            return (
                [("kSrcH", mk(fH["ptrs"] + [q0, q1]), ((q1 - q0 + 127) // 128, 1, 1), (128, 1, 1))]
                if q1 > q0
                else []
            )

        def kd(pd, a, b):
            b = min(b, nD)
            return [("kD", mk(pd + [a]), (gxD, b - a, 1), bD)] if b > a else []

        P0, Pp0 = (self.P, self.Pp) if self._par == 0 else (self.Pp, self.P)
        self._splitA, self._splitB = [], []
        for k in range(len(self._pair)):
            p_old, p_new = (P0, Pp0) if k == 0 else (Pp0, P0)
            pd = self._kd_ptrs(p_old, p_new)
            A = []
            for a in range(lo, hi, L):
                b = min(a + L, hi)
                A += kh(a, b) + src(a, b) + kd(pd, max(a, lo + 1), b)
            nodes = self._nodes_for(p_old, p_new)
            m = 0
            while m < len(nodes) and nodes[m][0] in ("kH", "kSrcH", "kD"):
                m += 1
            bnd = (
                kh(0, lo)
                + src(0, lo)
                + kd(pd, 0, lo + 1)
                + kh(hi, nH)
                + src(hi, n0)
                + kd(pd, hi, nD)
            )
            assert bnd, "multi-GPU needs at least one boundary side"
            Bn = bnd + nodes[m:]
            # If the step-tail parallel (_tail_dag) join point is a removed whole-step segment node,
            # rewire it to the last boundary node
            have = {id(x[1]) for x in Bn}
            last = bnd[-1][1]
            for x in Bn:
                dl = self._deps.get(id(x[1]))
                if dl:
                    self._deps[id(x[1])] = [y if id(y) in have else last for y in dl]
            self._splitA.append(self._instantiate(A))
            self._splitB.append(self._instantiate(Bn))
        self._split = (lo, hi)
        import sys

        print(
            f"[lfdtd] multi-GPU overlap (SEG): inner kH[{lo},{hi}) + kD[{lo + 1},{hi}) in {L}-layer segments first, "
            f"{lo + nH - hi} boundary layers and remaining nodes after the exchange",
            file=sys.stderr,
            flush=True,
        )
        return True
