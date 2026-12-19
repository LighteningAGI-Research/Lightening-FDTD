"""Geometry-driven CUDA kernel code generation for the C++ GPU backend.

FieldCodegen is a mixin of CppState: it builds the kH / kD / kO / kR / kImg kernel
line lists from the simulated geometry (shapes, PML boxes, dispersion poles) and
registers the coefficient-table segments the base class uploads. Static kernel
skeletons come from cuda_templates (cuda/*.cu / *.cuh assets); everything here is
geometry-dependent codegen. Numerical expressions are frozen: never change them
without a parity report.
"""

from __future__ import annotations

import re

import numpy as np

from . import cuda_ppu
from . import cuda_templates as T
from . import fdtd3d_gpu as G
from .cuda_driver import _Drv, _ptr

AX = G.AX
_M = ("i", "j", "k")


class FieldCodegen:
    """Mixin: geometry-dependent kernel generation (see module docstring)."""

    def _sidx_expr(self, kind, a, fs, b1, b2):
        """Compressed S-index expression (counterpart of numba _sidx_code); registers _SMap / Q tables."""
        if not self.spml:
            return "idx"
        box = self.sim._pbox[(kind, AX[a])]
        sm = G._SMap(fs, a, b1, b2, box)
        self.smap[(kind, a)] = sm
        qo = self.qt.add(sm.Q)
        if a == 2:
            return f"QT[{qo} + i * {fs[1]} + j] * {fs[2]} + k"
        ma = "i" if a == 0 else "j"
        m1 = "i" if b1 == 0 else "j"
        return f"{ma} * {sm.Nq} + QT[{qo} + {m1} * {fs[2]} + k]"

    @staticmethod
    def _cx_helpers() -> str:
        """Bloch complex-field arithmetic (cuda/cx.cuh): operator shapes pinned to
        numba complex128 PTX with explicit-rounding intrinsics (see template)."""
        return T.cx_helpers()

    @staticmethod
    def _cxp(z) -> str:
        """Complex constant -> cx{re, im} (repr round-trip exact)."""
        return T.cxp(z)

    @staticmethod
    def _cmul_const(x: str, z) -> str:
        """cx expression x times a compile-time complex constant (bitwise-calibrated
        shape; see cuda_templates.cmul_const)."""
        return T.cmul_const(x, z)

    @staticmethod
    def _div_helpers() -> str:
        """The two gpu_div='mk' division corrections (cuda/div.cuh)."""
        return T.div_helpers()

    def _divr(self, x: str, d: str, y: str, ok3: bool = False) -> str:
        """numba _div counterpart: 'recip' / 'ieee' / 'mk' (see cuda_templates.divr)."""
        return T.divr(x, d, y, ok3, f32=self._f32, cx=self.cx, div=self.div)

    def _f32ify(self, src: str) -> str:
        """float32 variant rendering (see cuda_templates.f32ify)."""
        return T.f32ify(src, self._f32)

    def _guard(self, fs):
        if hasattr(self, "_gfs"):
            self._gfs[self._gkind].append(tuple(int(x) for x in fs))
        return (
            f"  if (i < {fs[0]} && Lq < {fs[1] * fs[2]}) {{",
            f"    const int j = Lq / {fs[2]};",
            f"    const int k = Lq - j * {fs[2]};",
            f"    const int rb = (i * {fs[1]} + j) * {fs[2]};",
        )

    @staticmethod
    def _kparams(L):
        """Generated kernel line list -> (param declarations, param names, body lines)."""
        b = L.index("{")
        sig = " ".join(x.strip() for x in L[:b])
        decl = [p.strip() for p in sig[sig.index("(") + 1 : sig.rindex(")")].split(",")]
        names = [re.findall(r"(\w+)\s*$", p)[0] for p in decl]
        assert L[b + 3] == "  (void)0;" and L[-2:] == ["}", ""], "kernel structure changed"
        return decl, names, L[b + 4 : -2]

    def _fuse_hd(self, LH, LD):
        """kHD = {kH segment, kD segment} (see self._sw.seg_fuse). Rename S/R in the kD body (D-side psi)
        to SD/RD so they do not collide with the H-side names."""
        dH, nH, bodyH = self._kparams(LH)
        dD, nD, bodyD = self._kparams(LD)
        ren = lambda s: re.sub(r"\b([SR])(\d)\b", r"\1D\2", s)  # noqa: E731
        bodyD = [ren(x) for x in bodyD]
        dD = [ren(x) for x in dD]
        nD = [ren(x) for x in nD]
        decl, names = [], []
        for d_, n_ in zip(dH, nH):
            if n_ == "i0":
                continue
            if n_ in nD and n_.startswith("E"):  # kD writes E: use kD's non-const declaration
                d_ = dD[nD.index(n_)]
            decl.append(d_)
            names.append(n_)
        for d_, n_ in zip(dD, nD):
            if n_ == "i0" or n_ in names:
                continue
            decl.append(d_)
            names.append(n_)
        decl += ["const int i0H", "const int i0D", "const int nlH"]
        self._hd_names = (nH, nD, names)
        L = (
            [
                'extern "C" __global__ void kHD(',
                "    " + ",\n    ".join(decl) + ")",
                "{",
                "  const int Lq = blockIdx.x * blockDim.x + threadIdx.x;",
                "  if ((int)blockIdx.y < nlH) {",
                "  const int i = blockIdx.y + i0H;",
            ]
            + bodyH
            + ["  } else {", "  const int i = blockIdx.y - nlH + i0D;"]
            + bodyD
            + ["  }", "}", ""]
        )
        return L

    def _hd_args(self, ph, pd, i0H, i0D, nlH):
        nH, nD, names = self._hd_names
        vH = dict(zip(nH, ph + [0]))
        vD = dict(zip(nD, pd + [0]))
        vals = []
        for n_ in names:
            vals.append(vH[n_] if n_ in vH else vD[n_])
        return vals + [i0H, i0D, nlH]

    # ---------------------------------------------------------------- O1 streaming (stream=1)
    def _stream_ch(self, gx: int, n0: int, B: int) -> int:
        """x-layers advanced consecutively per block. Parallelism only; no per-cell formula changes.

        Target: total blocks ~4x the device-resident block count (tail waste < 25%), while each
        block walks enough layers for register reuse to pay off."""
        if self._sw.stream_ch > 0:
            return min(self._sw.stream_ch, n0)
        d = _Drv.get()
        A = d.drv.CUdevice_attribute
        dev = d.chk(d.drv.cuDeviceGet(0), "dev")
        sms = d.chk(
            d.drv.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "sm"
        )
        tps = d.chk(
            d.drv.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev),
            "tps",
        )
        target = 4 * sms * max(1, tps // B)
        nch = max(1, min(n0, -(-target // max(1, gx))))
        return max(1, -(-n0 // nch))

    def _ilp(self, L, kind):
        """O4: replace 'const int Lq = ...;' with a U-iteration loop (stride blockDim), grid x / U."""
        U = self._sw.ilp
        if self._sw.ilp_raw == "auto":
            plane = max(int(np.prod(self.sim._shape(k_ + c)[1:])) for k_ in "HE" for c in AX)
            U = 3 if plane <= 40000 else 2
        if U <= 1 or self._stream:
            return L
        self._ilpU = U
        k = L.index("  const int Lq = blockIdx.x * blockDim.x + threadIdx.x;")
        assert L[k + 1] == "  (void)0;" and L[-2:] == ["}", ""]
        L = (
            L[:k]
            + [
                "  #pragma unroll",
                f"  for (int uu = 0; uu < {U}; ++uu) {{",
                f"  const int Lq = blockIdx.x * blockDim.x * {U} + uu * blockDim.x + threadIdx.x;",
                "  (void)0;",
            ]
            + L[k + 2 : -2]
            + ["  }", "}", ""]
        )
        if kind == "H":
            self.gH = (-(-int(self.gH[0]) // U), self.gH[1])
        else:
            self.gD = (-(-int(self.gD[0]) // U), self.gD[1])
        return L

    def _seg_i0(self, L, kind="H"):
        """O5': add `const int i0` to the kH/kD signature, layer i = blockIdx.y + i0 (rest verbatim).
        With multi-GPU overlap (_xsplit) only kH gets it."""
        if not (self._seg or (self._xsplit and kind == "H")):
            return L
        b = L.index("{")
        assert L[b - 1].endswith(")") and L[b + 1] == "  const int i = blockIdx.y;"
        L = list(L)
        L[b - 1] = L[b - 1][:-1] + ", const int i0)"
        L[b + 1] = "  const int i = blockIdx.y + i0;"
        if self._sw.pdl and self._seg:
            L[b] = (
                '{ asm volatile("griddepcontrol.launch_dependents;"); asm volatile("griddepcontrol.wait;" ::: "memory");'
            )
        return L

    def _stream_wrap(self, L, decl, n0: int, ch: int):
        """Wrap the one-block-one-x-layer kernel body in an x loop:

            const int i = blockIdx.y;   ->  const int ib = blockIdx.y*CH, ie = min(ib+CH, n0);
            <component bodies>              <register decls>  for (int i = ib; i < ie; ++i) { <bodies> }

        Component bodies stay verbatim (x-neighbor reads already go through registers at gen time)."""
        k = L.index("  const int i = blockIdx.y;")
        rest = L[k + 1 :]
        assert rest[-2:] == ["}", ""] and rest[1] == "  (void)0;", (
            "kH/kD head/tail structure changed"
        )
        return (
            L[:k]
            + rest[:2]
            + [
                f"  const int ib = blockIdx.y * {ch};",
                f"  const int ie = (ib + {ch} < {n0}) ? ib + {ch} : {n0};",
            ]
            + decl
            + ["  for (int i = ib; i < ie; ++i) {"]
            + rest[2:-2]
            + ["  }", "}", ""]
        )

    # ---------------------------------------------------------------- kH
    def _cpp_H(self):
        sim, ct = self.sim, self.ct
        shapes = [sim._shape("H" + c) for c in AX]
        self.gH, self.bH = self._grid(shapes)
        P, PC = self.cptr
        T = self.cty
        L = [
            'extern "C" __global__ void kH(',
            f"    {P} H0, {P} H1, {P} H2, {P} S0, {P} S1, {P} S2,",
            f"    {PC} E0, {PC} E1, {PC} E2, {self.rptr} CT, const i64* __restrict__ QT"
            + (f", {P} R0, {P} R1, {P} R2)" if self._cfs else ")"),
            "{",
            "  const int i = blockIdx.y;",
            "  const int Lq = blockIdx.x * blockDim.x + threadIdx.x;",
            "  (void)0;",
        ]
        sdecl = []
        for a, c in enumerate(AX):
            b1, b2 = [b for b in range(3) if b != a]
            s1, g1 = sim._CURL[(c, b1)]
            s2, g2 = sim._CURL[(c, b2)]
            fs = sim._shape("H" + c)
            e1s, e2s = sim._shape("E" + s1), sim._shape("E" + s2)
            ca1, cb1 = sim._c1H[(c, b1)]
            ca2, cb2 = sim._c1H[(c, b2)]
            oa1, ob1, od1 = ct.add(ca1), ct.add(float(g1) * cb1), ct.add(sim.d[b1])
            oa2, ob2, od2 = ct.add(ca2), ct.add(float(g2) * cb2), ct.add(sim.d[b2])
            oy1, oy2 = ct.add(1.0 / sim.d[b1]), ct.add(1.0 / sim.d[b2])
            lo1, hi1, lo2, hi2 = (int(v) for v in sim._pbox[("H", c)])
            inner = (
                "false"
                if (lo1 >= hi1 or lo2 >= hi2)
                else f"(m1 >= {lo1} && m1 < {hi1} && m2 >= {lo2} && m2 < {hi2})"
            )
            o1, o2 = G._stride(e1s, b1), G._stride(e2s, b2)
            E1, E2 = f"E{AX.index(s1)}", f"E{AX.index(s2)}"
            guard = self._guard(fs)
            # x-direction difference (b = 0) E reads: default path reads memory twice; streaming reuses
            # E(i+1) left over from the previous layer as E(i)
            xs1 = f"{E1}[e1b + k + {o1}] - {E1}[e1b + k]"
            xs2 = f"{E2}[e2b + k + {o2}] - {E2}[e2b + k]"
            carry = []
            if self._stream:
                for b, Ex, eb, o, nm in (
                    (b1, E1, "e1b", o1, f"cE{a}a"),
                    (b2, E2, "e2b", o2, f"cE{a}b"),
                ):
                    if b != 0:
                        continue
                    sdecl.append(f"  {T} {nm} = {self.zero};")
                    carry += [
                        f"    const {T} {nm}n = {Ex}[{eb} + k + {o}];",
                        f"    const {T} {nm}c = (i > ib) ? {nm} : {Ex}[{eb} + k];",
                        f"    {nm} = {nm}n;",
                    ]
                    if b == b1:
                        xs1 = f"{nm}n - {nm}c"
                    else:
                        xs2 = f"{nm}n - {nm}c"
            L += (
                [
                    "",
                    f"  // ---- H{AX[a]} ----",
                    guard[0],
                    guard[1],
                    guard[2],
                    guard[3],
                    f"    const int e1b = (i * {e1s[1]} + j) * {e1s[2]};",
                    f"    const int e2b = (i * {e2s[1]} + j) * {e2s[2]};",
                    f"    const int m1 = {_M[b1]};",
                    f"    const int m2 = {_M[b2]};",
                ]
                + carry
                + [
                    f"    const {T} g1 = "
                    + self._divr(xs1, f"CT[{od1} + m1]", f"CT[{oy1} + m1]", G._div_ok(sim.d[b1]))
                    + ";",
                    f"    const {T} g2 = "
                    + self._divr(xs2, f"CT[{od2} + m2]", f"CT[{oy2} + m2]", G._div_ok(sim.d[b2]))
                    + ";",
                    f"    const double c1 = CT[{ob1} + m1];",
                    f"    const double c2 = CT[{ob2} + m2];",
                    "    const int idx = rb + k;",
                    f"    const {T} f = H{a}[idx];",
                    f"    if ({inner}) {{",
                    f"      H{a}[idx] = f - c1 * g1 - c2 * g2;",
                    "    } else {",
                    f"      const i64 sidx = {self._sidx_expr('H', a, fs, b1, b2)};",
                ]
            )
            if self._cfs:
                if (
                    self._cfssp
                ):  # sparse psi skips the split-region compressed index (_sidx_expr still
                    # called so the base registers the S layout)
                    L[-1] = "      (void)0;"
                L += self._cfs_split("H", a, c, b1, b2, float(g1), float(g2), fs)
                if self._cfssp:
                    # Writeback hoisted out of the branch: with warp divergence at the PML boundary, one write
                    # per branch would split a coalesced store in two. Formula unchanged (hn is exactly the
                    # value previously written to H), bitwise-identical.
                    n_in = L.index(f"      H{a}[idx] = f - c1 * g1 - c2 * g2;")
                    if self._sw.cfs_uni and self._uni_ok("H", c, b1, b2, float(g1), float(g2)):
                        # Branch-free version: psi read/written only where the layer index says so (psi = 0 where
                        # sigma_d = 0); one formula everywhere: f - k1*(g1-psi1) - k2*(g2-psi2). Inner region
                        # psi = +0 and k_d == c_d (verified), bitwise-identical to f - c1*g1 - c2*g2.
                        psi = L[n_in + 3 :]
                        tail = psi[-1].replace(f"      H{a}[idx] = ", "      ")
                        L = L[: n_in - 1] + psi[:-1] + [f"    H{a}[idx] = " + tail.strip(), "  }"]
                        continue
                    L[n_in] = "      hn = f - c1 * g1 - c2 * g2;"
                    L[-1] = L[-1].replace(f"      H{a}[idx] = ", "      hn = ")
                    L.insert(n_in - 1, f"    {T} hn;")
                    L += ["    }", f"    H{a}[idx] = hn;", "  }"]
                    continue
            else:
                L += [
                    f"      {T} h1 = S{a}[sidx];",
                    f"      {T} h2 = f - h1;",
                    f"      h1 = CT[{oa1} + m1] * h1 - c1 * g1;",
                    f"      h2 = CT[{oa2} + m2] * h2 - c2 * g2;",
                    f"      S{a}[sidx] = h1;",
                    f"      H{a}[idx] = h1 + h2;",
                ]
            L += ["    }", "  }"]
        L += ["}", ""]
        if self._stream:
            n0 = int(self.gH[1])
            ch = self._stream_ch(int(self.gH[0]), n0, int(self.bH))
            L = self._stream_wrap(L, sdecl, n0, ch)
            self.gH = (self.gH[0], -(-n0 // ch))
            self._chH = ch
        return self._ilp(self._seg_i0(L, "H"), "H")

    def _cfs_split(self, kind, a, c, b1, b2, sg1, sg2, fs=None):
        """CFS split branch: psi_d' = cpsi_d*psi_d + cg_d*g_d,
        F' = F -/+ (s_d*dt)*(g_d - psi_d') (H takes -, D takes +). S stores psi_b1, R stores psi_b2;
        coefficient tables in Sim3D._setup_cfs. The D branch leaves the result in f (D/E written later)."""
        sim, ct, T = self.sim, self.ct, self.cty
        tab = sim._cfsH if kind == "H" else sim._cfsD
        op1, og1 = (ct.add(x) for x in tab[(c, b1)])
        op2, og2 = (ct.add(x) for x in tab[(c, b2)])
        k1, k2 = (
            float(sg1 * sim.dt),
            float(sg2 * sim.dt),
        )  # float(): numpy 2 repr is 'np.float64(...)'
        if self._cfssp:
            L = self._cfs_sparse_psi(kind, a, c, b1, b2, fs, op1, og1, op2, og2)
        else:
            L = [
                f"      {T} p1 = S{a}[sidx];",
                f"      {T} p2 = R{a}[sidx];",
                f"      p1 = CT[{op1} + m1] * p1 + CT[{og1} + m1] * g1;",
                f"      p2 = CT[{op2} + m2] * p2 + CT[{og2} + m2] * g2;",
                f"      S{a}[sidx] = p1;",
                f"      R{a}[sidx] = p2;",
            ]
        if kind == "H":
            L += [f"      H{a}[idx] = f - {k1!r} * (g1 - p1) - {k2!r} * (g2 - p2);"]
        else:
            L += [f"      f = f + {k1!r} * (g1 - p1) + {k2!r} * (g2 - p2);"]
        return L

    # ---------------------------------------------------------------- kD
    def _cpp_D(self):
        sim, ct, uf = self.sim, self.ct, self.uf
        shapes = [sim._shape("E" + c) for c in AX]
        self.gD, self.bD = self._grid(shapes)
        P, PC = self.cptr
        T = self.cty
        L = [
            'extern "C" __global__ void kD(',
            f"    {P} D0, {P} D1, {P} D2, {P} S0, {P} S1, {P} S2,",
            f"    {PC} H0, {PC} H1, {PC} H2, {P} E0, {P} E1, {P} E2,",
            f"    {self.rptr} I0, {self.rptr} I1, {self.rptr} I2, {self.rptr} CT,"
            " const unsigned char* __restrict__ UF,",
            f"    {P} P, {P} Pp, {self.rptr} SQ, const unsigned char* __restrict__ RC,",
            f"    {self.rptr} RV, {P} DM, const unsigned char* __restrict__ DN,"
            " const i64* __restrict__ QT"
            + (f", {P} R0, {P} R1, {P} R2" if self._cfs else "")
            + (
                ", const unsigned char* __restrict__ X0, const unsigned char* __restrict__ X1,"
                " const unsigned char* __restrict__ X2"
                if self._invpal
                else ""
            )
            + ")",
            "{",
            "  const int i = blockIdx.y;",
            "  const int Lq = blockIdx.x * blockDim.x + threadIdx.x;",
            "  (void)0;",
        ]
        sdecl = []
        for a, c in enumerate(AX):
            b1, b2 = [b for b in range(3) if b != a]
            s1, g1 = sim._CURL[(c, b1)]
            s2, g2 = sim._CURL[(c, b2)]
            fs = sim._shape("E" + c)
            h1s, h2s = sim._shape("H" + s1), sim._shape("H" + s2)
            N1, N2 = fs[b1] - 1, fs[b2] - 1
            ca1, cb1 = sim._c1D[(c, b1)]
            ca2, cb2 = sim._c1D[(c, b2)]
            oa1, ob1, od1 = ct.add(ca1), ct.add(float(g1) * cb1), ct.add(sim.dt_[b1])
            oa2, ob2, od2 = ct.add(ca2), ct.add(float(g2) * cb2), ct.add(sim.dt_[b2])
            oy1, oy2 = ct.add(1.0 / sim.dt_[b1]), ct.add(1.0 / sim.dt_[b2])
            lo1, hi1, lo2, hi2 = (int(v) for v in sim._pbox[("D", c)])
            inner = (
                "false"
                if (lo1 >= hi1 or lo2 >= hi2)
                else f"(m1 >= {lo1} && m1 < {hi1} && m2 >= {lo2} && m2 < {hi2})"
            )
            o1, o2 = G._stride(h1s, b1), G._stride(h2s, b2)
            Hn1, Hn2 = f"H{AX.index(s1)}", f"H{AX.index(s2)}"
            inv = sim._inv["E" + c]
            ppu = getattr(self, "_ppu", None)
            if ppu is not None and "tmfix" in ppu.xforms:
                tm = cuda_ppu.select_mode_row(inv)
            else:
                tm = np.ascontiguousarray(inv[0, min(1, inv.shape[1] - 1), :])
            flag = np.all(inv == tm[None, None, :], axis=2).astype(np.uint8)
            ur, uo = ct.add(tm), uf.add(flag)
            ivx = f"I{a}[idx]"
            if self._invpal:
                ivx = self._invpal_add(a, inv, flag)
            guard = self._guard(fs)
            L += [
                "",
                f"  // ---- E{AX[a]} ----",
                guard[0],
                guard[1],
                guard[2],
                guard[3],
                f"    const bool uf = UF[{uo} + i * {fs[1]} + j] != 0;",
            ]
            L += self._pol_head(c)

            def gper(bq, Hn, hs, Nq, od, gname):
                """Endpoint difference on periodic axis bq (same as numba _gen_D.gper / fdtd3d_kernels.cpp
                grad_bwd): g0 = (H[0] - H[N-1]/ph)/dual[0]; at m = N use g0*ph; non-periodic g = 0."""
                if not sim.per[bq]:
                    return [f"    }} else {{ {gname} = {self.zero}; }}"]
                ph = complex(sim._phs[bq])
                iph = 1.0 / ph
                if bq == 1:
                    h0, hl = (
                        f"(i * {hs[1]} + 0) * {hs[2]} + k",
                        f"(i * {hs[1]} + {Nq - 1}) * {hs[2]} + k",
                    )
                else:
                    h0, hl = (
                        f"(i * {hs[1]} + j) * {hs[2]} + 0",
                        f"(i * {hs[1]} + j) * {hs[2]} + {Nq - 1}",
                    )
                mq = _M[bq]
                if self.cx:
                    return [
                        "    } else {",
                        f"      {gname} = ({Hn}[{h0}] - "
                        + self._cmul_const(f"{Hn}[{hl}]", iph)
                        + f") / CT[{od} + 0];",
                        f"      if ({mq} != 0) {gname} = " + self._cmul_const(gname, ph) + ";",
                        "    }",
                    ]

            L += [
                f"    const int m1 = {_M[b1]};",
                f"    const int m2 = {_M[b2]};",
                f"    {T} g1, g2;",
                f"    if (m1 >= 1 && m1 <= {N1 - 1}) {{",
                f"      const int hb = (i * {h1s[1]} + j) * {h1s[2]} + k;",
            ]
            xs1 = f"{Hn1}[hb] - {Hn1}[hb - {o1}]"
            if self._stream and b1 == 0:
                # x-direction difference (m1 = i): H(i-1) reuses H(i) left from the previous layer. The previous
                # layer entered this branch iff i-1 >= 1 and i-1 >= ib (upper bound i-1 <= N1-1 follows).
                nm = f"cH{a}"
                sdecl.append(f"  {T} {nm} = {self.zero};")
                L += [
                    f"      const {T} {nm}c = {Hn1}[hb];",
                    f"      const {T} {nm}p = (i > ib && i >= 2) ? {nm} : {Hn1}[hb - {o1}];",
                    f"      {nm} = {nm}c;",
                ]
                xs1 = f"{nm}c - {nm}p"
            assert not (self._stream and b2 == 0)
            L += [
                "      g1 = "
                + self._divr(
                    xs1, f"CT[{od1} + m1]", f"CT[{oy1} + m1]", G._div_ok(sim.dt_[b1][1:-1])
                )
                + ";"
            ]
            L += gper(b1, Hn1, h1s, N1, od1, "g1")
            L += [
                f"    if (m2 >= 1 && m2 <= {N2 - 1}) {{",
                f"      const int hb = (i * {h2s[1]} + j) * {h2s[2]} + k;",
                "      g2 = "
                + self._divr(
                    f"{Hn2}[hb] - {Hn2}[hb - {o2}]",
                    f"CT[{od2} + m2]",
                    f"CT[{oy2} + m2]",
                    G._div_ok(sim.dt_[b2][1:-1]),
                )
                + ";",
            ]
            L += gper(b2, Hn2, h2s, N2, od2, "g2")
            L += [
                f"    const double c1 = CT[{ob1} + m1];",
                f"    const double c2 = CT[{ob2} + m2];",
                "    const int idx = rb + k;",
            ]
            k_body = len(L)
            L += [f"    {T} f = D{a}[idx];"]
            pol = self.pol.get(c)
            if pol is not None:
                L += [f"    const {T} f0 = f;"]
            L += [
                f"    if ({inner}) {{",
                "      f = f + c1 * g1 + c2 * g2;",
                "    } else {",
                f"      const i64 sidx = {self._sidx_expr('D', a, fs, b1, b2)};",
            ]
            if self._cfs:
                if (
                    self._cfssp
                ):  # sparse psi skips the split-region compressed index (_sidx_expr still
                    # called so the base registers the S layout)
                    L[-1] = "      (void)0;"
                L += self._cfs_split("D", a, c, b1, b2, float(g1), float(g2), fs)
            else:
                L += [
                    f"      {T} hh1 = S{a}[sidx];",
                    f"      {T} hh2 = f - hh1;",
                    f"      hh1 = CT[{oa1} + m1] * hh1 + c1 * g1;",
                    f"      hh2 = CT[{oa2} + m2] * hh2 + c2 * g2;",
                    f"      S{a}[sidx] = hh1;",
                    "      f = hh1 + hh2;",
                ]
            L += [
                "    }",
                f"    D{a}[idx] = f;",
                f"    const double iv = uf ? CT[{ur} + k] : {ivx};",
            ]
            if pol is None:
                L += [f"    E{a}[idx] = iv * f;"]
            else:
                L += self._pol_tail_D(c, a, pol, "    ", oa1, oa2)
            if self._o2 and inner != "false" and not self._o2pml:
                keep = self._o2_keep(a, c, fs, pol, (lo1, hi1, lo2, hi2), b1, b2)
                body = L[k_body:]
                L = (
                    L[:k_body]
                    + [
                        f"    if ({inner} && !({keep})) {{",
                        f"      const double iv = uf ? CT[{ur} + k] : {ivx};",
                        f"      E{a}[idx] = E{a}[idx] + iv * (c1 * g1 + c2 * g2);",
                        "    } else {",
                    ]
                    + body
                    + ["    }"]
                )
            elif self._o2pml:
                # O2 extended to CFS-PML (sparse psi): CFS is not split-field, so the PML needs no D either;
                # keep D only in pole boxes, off-diagonal regions and E-source layers
                keep = self._o2_keep(a, c, fs, pol, None, b1, b2)
                body = L[k_body:]
                psi = self._cfs_sparse_psi("D", a, c, b1, b2, fs, *self._cfs_ofs("D", c, b1, b2))
                k1, k2 = float(float(g1) * sim.dt), float(float(g2) * sim.dt)
                pml = (
                    ["      } else {"]
                    + ["  " + s for s in psi]
                    + [
                        f"        dE = {k1!r} * (g1 - p1) + {k2!r} * (g2 - p2);",
                        "      }",
                        f"      E{a}[idx] = E{a}[idx] + iv * dE;",
                    ]
                )  # writeback outside the branch (as kH; avoids split stores)
                inner_c = inner if inner != "false" else "false"
                if self._sw.cfs_uni and self._uni_ok("D", c, b1, b2, float(g1), float(g2)):
                    L = (
                        L[:k_body]
                        + [
                            f"    if (!({keep})) {{",
                            f"      const double iv = uf ? CT[{ur} + k] : {ivx};",
                        ]
                        + psi
                        + [
                            f"      E{a}[idx] = E{a}[idx] + iv * ({k1!r} * (g1 - p1) + {k2!r} * (g2 - p2));",
                            "    } else {",
                        ]
                        + body
                        + ["    }"]
                    )
                    L += ["  }"]
                    continue
                L = (
                    L[:k_body]
                    + [
                        f"    if (!({keep})) {{",
                        f"      const double iv = uf ? CT[{ur} + k] : {ivx};",
                        f"      {T} dE;",
                        f"      if ({inner_c}) {{",
                        "        dE = c1 * g1 + c2 * g2;",
                    ]
                    + pml
                    + ["    } else {"]
                    + body
                    + ["    }"]
                )
            L += ["  }"]
        L += ["}", ""]
        if self._stream:
            n0 = int(self.gD[1])
            ch = self._stream_ch(int(self.gD[0]), n0, int(self.bD))
            L = self._stream_wrap(L, sdecl, n0, ch)
            self.gD = (self.gD[0], -(-n0 // ch))
            self._chD = ch
        return self._ilp(self._seg_i0(L, "D"), "D")

    # ---------------------------------------------------------------- O2 direct E stepping (o2=1)
    def _o2_keep(self, a, c, fs, pol, ibox, b1, b2):
        """C-expression predicate for cells on component a that must keep D; also registers the host-side
        O2 mask (sync rebuilds D from it).

        Cells keeping D:
          - PML split region (already excluded by the outer inner predicate);
          - pole boxes (pr && k within db): E = eps^-1*(D - sum P) needs D;
          - union of off-diagonal bounding boxes, padded 1 cell (kO psum reads both D neighbors);
          - x-layers with E sources (kSrcE injects into D; kR recomputes E from D there).
        Other cells use E' = E + eps^-1*(c1*g1 + c2*g2), algebraically equal to D' = D + c1*g1 + c2*g2,
        E' = eps^-1*D' but with different rounding order (O2 is not bitwise-gated; see KERNEL_O2 report)."""
        sim = self.sim
        parts = []
        mask = np.zeros(tuple(int(x) for x in fs), bool)  # True = O2 path (no D stored)
        if ibox is None:  # O2 extended to CFS-PML: PML steps directly too
            mask[...] = True
        else:
            lo1, hi1, lo2, hi2 = ibox
            sl = [slice(None)] * 3
            sl[b1] = slice(lo1, hi1)
            sl[b2] = slice(lo2, hi2)
            mask[tuple(sl)] = True
        if pol is not None:
            db = pol["db"]
            parts.append(f"(pr && k >= {db[4]} && k < {db[5]})")
            mask[db[0] : db[1], db[2] : db[3], db[4] : db[5]] = False
        if self.od:
            bx = np.array(list(self.od.values()), dtype=np.int64)[:, :6]
            u = [
                max(0, int(bx[:, 0].min()) - 1),
                int(bx[:, 1].max()) + 1,
                max(0, int(bx[:, 2].min()) - 1),
                int(bx[:, 3].max()) + 1,
                max(0, int(bx[:, 4].min()) - 1),
                int(bx[:, 5].max()) + 1,
            ]
            parts.append(
                f"(i >= {u[0]} && i < {u[1]} && j >= {u[2]} && j < {u[3]}"
                f" && k >= {u[4]} && k < {u[5]})"
            )
            mask[u[0] : u[1], u[2] : u[3], u[4] : u[5]] = False
        lay = set()
        for s in sim.sources:
            key, ijk, _ = s["_vec"]
            if s["comp"][0] == "E" and key[0] == c:
                lay.update(int(v) for v in np.unique(np.asarray(ijk[0])))
        if lay:
            if len(lay) <= 16:
                parts.append("(" + " || ".join(f"i == {v}" for v in sorted(lay)) + ")")
            else:
                fl = np.zeros(int(fs[0]), np.uint8)
                fl[sorted(lay)] = 1
                parts.append(f"(UF[{self.uf.add(fl)} + i] != 0)")
            mask[sorted(lay), :, :] = False
        self._o2_mask[a] = mask
        self.o2info[c] = float(mask.mean())
        return " || ".join(parts) if parts else "false"

    def _cfs_sparse_psi(self, kind, a, c, b1, b2, fs, op1, og1, op2, og2):
        """psi_d is stored/read only where sigma_d > 0 (cg_d > 0); elsewhere psi_d = +0 (from cpsi = 1,
        cg = 0 in the original formula) and is taken as zero directly.

        One array per (field kind, component a, direction d); along d only PML layers are kept (QT layer
        table Pd[m] = slot or -1), the other two axes full, k fastest:
          d = 2: s = (i*n1 + j)*L + q      d = 1: s = (i*L + q)*n2 + k      d = 0: s = (q*n1 + j)*n2 + k
        S pointers store psi_b1, R pointers psi_b2 (original CFS convention),
        bitwise-identical to the original CFS path."""
        sim, T = self.sim, self.cty
        tab = sim._cfsH if kind == "H" else sim._cfsD
        # f16 psi rounding mode (psi16_rnd, convergence diagnostic; read at codegen time, only when PSI16 on):
        #   rn (default, bitwise-identical to before) = round-nearest: in outer PML layers with small sigma,
        #      cpsi ~ 1 so cpsi*psi rounds back to psi itself; psi stalls and injects the same amount into
        #      D/H every step, leaving a slowly rising 1e-8-1e-7 (energy ratio) field in the PML;
        #   rz = round-toward-zero: once sources are off (g -> 0), |cpsi*psi| < |psi| always rounds to a
        #      smaller f16, so psi reaches zero in finitely many steps.
        rnd = "rz" if str(self.sim.cfg.psi16_rnd).strip().lower() == "rz" else "rn"
        # f16 psi rounding-error feedforward compensation (psi16_comp; when off, generated source is
        # byte-identical to before): the store error e = psi_tilde - psi' would enter (g - psi) multiplied
        # by cpsi each step, accumulating sum_{j>=1} cpsi^j*e = r*e with r = cpsi/(1-cpsi). Compensate it
        # this step: (g - psi') -> (g - psi' + r*e). The DC accumulation in the fields (PML static charge)
        # then matches the unrounded case, removing the non-decaying 1e-8-1e-7 static field PSI16 leaves
        # in the PML (tools/psi16_emul.py: whole-grid sum E^2 4.2e-8 -> 5e-11).
        # Enabled by default whenever PSI16 is active (dedicated-GPU measurement: stepping +0.44%,
        # P diff 9.5e-8). psi16_comp=False or sim.psi16_comp = False disables it (pre-compensation source verbatim).
        env_c = "" if self.sim.cfg.psi16_comp else "0"
        comp = self._psi16 and (
            env_c != "0" if env_c else getattr(sim, "psi16_comp", True) is not False
        )
        L = []
        for d, nm, op, og, arr, mv in (
            (b1, "p1", op1, og1, f"S{a}", "m1"),
            (b2, "p2", op2, og2, f"R{a}", "m2"),
        ):
            cg = np.asarray(tab[(c, d)][1])
            lay = np.nonzero(cg > 0)[0]
            if comp:
                cp_ = np.asarray(tab[(c, d)][0], np.float64)
                orr = self.ct.add(np.where(cg > 0, cp_ / np.where(cg > 0, 1.0 - cp_, 1.0), 0.0))
            pm = np.full(int(fs[d]), -1, np.int64)
            pm[lay] = np.arange(lay.size)
            n = [int(x) for x in fs]
            Ld = int(lay.size)
            # Layer index q: PML layers are usually two contiguous end intervals [0,a) U [b,n); compute
            # directly (no table lookup, saves a dependent memory access)
            a_ = int(np.argmax(cg <= 0)) if (cg <= 0).any() else n[d]
            b_ = n[d] - (int(np.argmax(cg[::-1] <= 0)) if (cg <= 0).any() else n[d])
            ideal = np.full(n[d], -1, np.int64)
            ideal[:a_] = np.arange(a_)
            ideal[b_:] = a_ + np.arange(n[d] - b_)
            I = "int" if (self._sw.cfssp_i32 and n[0] * n[1] * max(n[2], Ld) < 2**31) else "i64"
            if np.array_equal(ideal, pm) and self._sw.cfssp_arith:
                qx = f"(({mv} < {a_}) ? ({I}){mv} : (({mv} >= {b_}) ? ({I})({mv} - {b_ - a_}) : ({I})-1))"
            else:
                qx = f"({I})QT[{self.qt.add(pm)} + {mv}]"
            if d == 2:
                sx = f"(({I})(i * {n[1]} + j) * {Ld} + q)"
            elif d == 1:
                sx = f"(({I})(i * {Ld} + q) * {n[2]} + k)"
            else:
                sx = f"(({I})(q * {n[1]} + j) * {n[2]} + k)"
            self._psp[(kind, a, d)] = dict(lay=lay, n=n, d=d, L=Ld)
            L += [
                f"      {T} {nm} = {self.zero};",
                f"      {{ const {I} q = {qx};",
                f"        if (q >= 0) {{ const {I} s = {sx};",
            ] + (
                [
                    f'          float o_; asm("cvt.f32.f16 %0, %1;" : "=f"(o_) : "h"(((const unsigned short*){arr})[s]));',
                    f"          {nm} = CT[{op} + {mv}] * o_ + CT[{og} + {mv}] * g{nm[1]};",
                    f'          unsigned short h_; asm("cvt.{rnd}.f16.f32 %0, %1;" : "=h"(h_) : "f"({nm}));',
                ]
                + (
                    [
                        '          float b_; asm("cvt.f32.f16 %0, %1;" : "=f"(b_) : "h"(h_));',
                        f"          {nm} = {nm} - CT[{orr} + {mv}] * (b_ - {nm});",
                    ]
                    if comp
                    else []
                )
                + [f"          ((unsigned short*){arr})[s] = h_; }} }}"]
                if self._psi16
                else [
                    f"          {nm} = CT[{op} + {mv}] * {arr}[s] + CT[{og} + {mv}] * g{nm[1]};",
                    f"          {arr}[s] = {nm}; }} }}",
                ]
            )
        return L

    def _uni_ok(self, kind, c, b1, b2, sg1, sg2):
        """Branch-free prerequisite: on every sigma_d = 0 layer, the inner coefficient c_d = g*cb_d equals
        the CFS constant k_d = g*dt bitwise at field precision."""
        sim = self.sim
        c1t = sim._c1H if kind == "H" else sim._c1D
        cft = sim._cfsH if kind == "H" else sim._cfsD
        for b, sg in ((b1, sg1), (b2, sg2)):
            cb = np.asarray(c1t[(c, b)][1], float)
            cg = np.asarray(cft[(c, b)][1], float)
            z = cg <= 0
            lhs = (sg * cb[z]).astype(self.fdt)
            rhs = self.fdt(float(sg * sim.dt))
            if not np.all(lhs == rhs):
                return False
        return True

    def _cfs_ofs(self, kind, c, b1, b2):
        """CT offsets of the CFS coefficient tables (same registration as _cfs_split; _Tab.add appends each
        time, so offsets differ but values are identical)."""
        tab = self.sim._cfsH if kind == "H" else self.sim._cfsD
        op1, og1 = (self.ct.add(x) for x in tab[(c, b1)])
        op2, og2 = (self.ct.add(x) for x in tab[(c, b2)])
        return op1, og1, op2, og2

    def _psp_index(self, key):
        """Sparse psi slot -> full-field linear index (same layout as s inside the kernel)."""
        m = self._psp[key]
        n, d, lay = m["n"], m["d"], m["lay"]
        # Broadcast the three axis indices directly (only PML layers along d); no full-size meshgrids
        # (hundreds of MB and seconds at r40). Values elementwise identical to C order (ii*n1+jj)*n2+kk.
        ax = [
            np.arange(n[0], dtype=np.int64),
            np.arange(n[1], dtype=np.int64),
            np.arange(n[2], dtype=np.int64),
        ]
        ax[d] = ax[d][np.asarray(lay, dtype=np.int64)]
        idx = (ax[0][:, None, None] * n[1] + ax[1][None, :, None]) * n[2] + ax[2][None, None, :]
        return np.ascontiguousarray(idx).reshape(
            -1
        )  # only PML layers along d; C order = kernel layout

    def _psp_alloc(self):
        """Build sparse psi device arrays (current values from host Hs/Hr, Ds/Dr) and replace the S/R
        pointer tables used by the kernels."""
        sim = self.sim
        cu = G._cuda()
        raw = dict.__getitem__
        self.PS = {"H": [None] * 3, "D": [None] * 3}
        self.PR = {"H": [None] * 3, "D": [None] * 3}
        for kind in "HD":
            for a, c in enumerate(AX):
                b1, b2 = [b for b in range(3) if b != a]
                hs = raw(sim.Hs if kind == "H" else sim.Ds, (c, b1)).reshape(-1)
                hr = raw(sim.Hr if kind == "H" else sim.Dr, c).reshape(-1)
                for store, d, host in ((self.PS, b1, hs), (self.PR, b2, hr)):
                    key = (kind, a, d)
                    if (
                        key not in self._psp
                    ):  # component entirely outside PML (inner covers the domain)
                        store[kind][a] = cu.to_device(np.zeros(1, self.fdtF))
                        continue
                    pdt = np.float16 if self._psi16 else self.fdtF
                    # When host psi is all +0 (fresh Sim3D), upload zeros directly (same values);
                    # defer the slot->index table to _psp_sync
                    if not host.view(np.uint8 if host.dtype.itemsize < 8 else np.uint64).any():
                        m = self._psp[key]
                        nsz = int(
                            np.prod([m["n"][q] if q != m["d"] else len(m["lay"]) for q in range(3)])
                        )
                        self._psp[key]["fidx"] = None
                        store[kind][a] = cu.to_device(
                            np.zeros(nsz, pdt) if nsz else np.zeros(1, pdt)
                        )
                        continue
                    idx = self._psp_index(key)
                    self._psp[key]["fidx"] = idx
                    store[kind][a] = cu.to_device(
                        np.ascontiguousarray(host[idx], dtype=pdt) if idx.size else np.zeros(1, pdt)
                    )
        ppu = getattr(self, "_ppu", None)
        if ppu is not None:
            ppu.zpack_alloc(self)

    def _psp_sync(self):
        ppu = getattr(self, "_ppu", None)
        if ppu is not None:
            ppu.zpack_pre_sync(self)
        try:
            self._psp_sync_base()
        finally:
            if ppu is not None:
                ppu.zpack_post_sync(self)

    def _psp_sync_base(self):
        sim = self.sim
        raw = dict.__getitem__
        for kind in "HD":
            for a, c in enumerate(AX):
                b1, b2 = [b for b in range(3) if b != a]
                for store, d, host in (
                    (self.PS, b1, raw(sim.Hs if kind == "H" else sim.Ds, (c, b1))),
                    (self.PR, b2, raw(sim.Hr if kind == "H" else sim.Dr, c)),
                ):
                    m = self._psp.get((kind, a, d))
                    if m is None:
                        continue
                    if m.get("fidx") is None:
                        m["fidx"] = self._psp_index((kind, a, d))
                    if not m["fidx"].size:
                        continue
                    host.reshape(-1)[m["fidx"]] = store[kind][a].copy_to_host().astype(host.dtype)

    # ---------------------------------------------------------------- z-PML split launch (zsplit=1)
    def _zlayers(self) -> int:
        se = np.asarray(self.sim.se[2])
        if not (se[0] > 0):
            return 0
        return int(np.argmax(se <= 0))

    def _zvar(self, L, kind, var):
        """z-inner (zi) or z-PML (zp) variant of kH/kD: only the 4 guard lines per component and the
        function name change."""
        Lz = self._zlayers()
        out = list(L)
        out[0] = out[0].replace(f"void k{kind}(", f"void k{kind}{var}(")
        assert out[0] != L[0]
        pl = 0
        for fs in self._gfs[kind]:
            n0, n1, n2 = fs
            g = self._guard_lines(fs)
            if var == "zi":
                W = max(0, n2 - 2 * Lz)
                new = (
                    f"  if (i < {n0} && Lq < {n1 * W}) {{",
                    f"    const int j = Lq / {max(W, 1)};",
                    f"    const int k = {Lz} + (Lq - j * {max(W, 1)});",
                    g[3],
                )
            else:
                W = min(n2, 2 * Lz)
                new = (
                    f"  if (i < {n0} && Lq < {n1 * W}) {{",
                    f"    const int j = Lq / {max(W, 1)};",
                    f"    const int kk_ = Lq - j * {max(W, 1)}; const int k = (kk_ < {Lz}) ? kk_ : kk_ + {n2 - 2 * Lz};",
                    g[3],
                )
            pl = max(pl, n1 * W)
            hit = 0
            for q in range(len(out) - 3):
                if tuple(out[q : q + 4]) == g:
                    out[q : q + 4] = list(new)
                    hit += 1
            assert hit >= 1, ("guard not found", kind, fs)
        B = self.bH if kind == "H" else self.bD
        U = getattr(self, "_ilpU", 1)
        self._zg[(kind, var)] = max(1, -(-pl // (B * U)))
        return out

    def _kalign(self, L, kind, defs):
        """kalign=1: remap (j,k) to three segments per row, each padded to 32: lower z-PML [0,z0), inner
        [z0,z1), upper z-PML [z1,n2) each occupy whole warps, so inner warps no longer diverge with the
        PML branch. Only the 4 guard lines per component change (padding slots skipped); per-cell formulas
        unchanged -> bitwise-identical. z bounds from the x/y components' pbox z segment (z components have
        no z-PML branch)."""
        assert not (self._stream or self._sw.zsplit or self._sw.seg_fuse), (
            "kalign cannot combine with stream/zsplit/seg_fuse"
        )
        pk = "H" if kind == "H" else "D"
        z0, z1 = (int(v) for v in self.sim._pbox[(pk, "x")][2:4])
        if z0 <= 0 or z1 <= z0:
            return L
        fss = self._gfs[kind]
        n2m = max(fs[2] for fs in fss)
        c32 = lambda v: -(-int(v) // 32) * 32  # noqa: E731
        A0, A1, A2 = c32(z0), c32(z1 - z0), c32(n2m - z1)
        W = A0 + A1 + A2
        fk, fo = f"ka_k{kind}", f"ka_ok{kind}"
        defs += [
            f"__device__ __forceinline__ int {fk}(const int v) {{ return (v < {A0}) ? v : "
            f"((v < {A0 + A1}) ? (v - {A0 - z0}) : (v - {A0 + A1 - z1})); }}",
            f"__device__ __forceinline__ bool {fo}(const int v, const int n2) {{ const int k = {fk}(v); "
            f"return (v < {A0}) ? (k < {z0}) : ((v < {A0 + A1}) ? (k < {z1}) : (k < n2)); }}",
        ]
        out = list(L)
        pl = 0
        for fs in dict.fromkeys(fss):
            n0, n1, n2 = fs
            g = self._guard_lines(fs)
            new = (
                f"  if (i < {n0} && Lq < {n1 * W} && {fo}(Lq - (Lq / {W}) * {W}, {n2})) {{",
                f"    const int j = Lq / {W};",
                f"    const int k = {fk}(Lq - j * {W});",
                g[3],
            )
            pl = max(pl, n1 * W)
            hit = 0
            for q in range(len(out) - 3):
                if tuple(out[q : q + 4]) == g:
                    out[q : q + 4] = list(new)
                    hit += 1
            assert hit >= 1, ("guard not found", kind, fs)
        B = self.bH if kind == "H" else self.bD
        U = getattr(self, "_ilpU", 1)
        gx = max(1, -(-pl // (B * U)))
        if kind == "H":
            self.gH = (gx, self.gH[1])
        else:
            self.gD = (gx, self.gD[1])
        self.kalign_info[kind] = dict(z0=z0, z1=z1, n2=n2m, W=W)
        return out

    def _guard_lines(self, fs):
        return (
            f"  if (i < {fs[0]} && Lq < {fs[1] * fs[2]}) {{",
            f"    const int j = Lq / {fs[2]};",
            f"    const int k = Lq - j * {fs[2]};",
            f"    const int rb = (i * {fs[1]} + j) * {fs[2]};",
        )

    # ---------------------------------------------------------------- O3 palette (invpal=1)
    def _invpal_add(self, a, inv, flag):
        """eps^-1 palette for component a: returns the expression replacing I{a}[idx] in kD and keeps the
        host-side code array.

        Values are taken at field precision first (same float64->fdt conversion as GPUState's INV upload),
        so palette lookups return the original values. Only non-uniform rows are counted (UF = 0; kD reads
        I only on those rows); uniform rows get code 255 and are never read."""
        v = np.ascontiguousarray(inv, dtype=self.fdt)
        rows = flag == 0
        code = np.full(v.shape, 255, np.uint8)
        pal = np.zeros(0, self.fdt)
        if rows.any() and self.sim.cfg.setup_nb:
            # No v[rows] copy; samples taken directly at the same indices as
            # v[rows].ravel()[::st], codes via numba parallel binary search (_setupnb.pal_codes,
            # elementwise identical to searchsorted). Palette, codes and escape bitwise-match the old path.
            from ._setupnb import pal_codes

            bits3 = v.view(np.uint32 if self.fdt == np.float32 else np.uint64)
            n2 = int(v.shape[2])
            rr = np.flatnonzero(rows.ravel())
            nflat = rr.size * n2
            st = max(1, nflat // 2_000_000)
            t = np.arange(0, nflat, st)
            samp = bits3.reshape(-1, n2)[rr[t // n2], t % n2]
            u, cnt = np.unique(samp, return_counts=True)
            top = np.sort(u[np.argsort(-cnt, kind="stable")[:255]])
            hits = int(pal_codes(bits3, np.ascontiguousarray(rows), top, code))
            pal = top.view(self.fdt)
            esc = float(1.0 - hits / nflat)
        elif rows.any():
            sub = v[rows]  # (nrow, n2)
            # Distinguish by bit pattern (+0/-0 and NaN never confuse)
            bits = sub.view(np.uint32 if self.fdt == np.float32 else np.uint64)
            flat = bits.ravel()
            # Palette content/order does not affect numerics (code 255 falls back to the original value, which
            # is what the palette stores); it only affects bytes saved. Candidates come from at most 2M
            # equispaced samples (full np.unique takes seconds at r40); codes mapped exactly via searchsorted.
            st = max(1, flat.size // 2_000_000)
            u, cnt = np.unique(flat[::st], return_counts=True)
            top = np.sort(u[np.argsort(-cnt, kind="stable")[:255]])
            pos = np.minimum(np.searchsorted(top, flat), top.size - 1)
            hit = top[pos] == flat
            code[rows] = np.where(hit, pos, 255).astype(np.uint8).reshape(sub.shape)
            pal = top.view(self.fdt)
            esc = float(1.0 - hit.mean())
        else:
            esc = 0.0
        po = self.ct.add(pal if pal.size else np.zeros(1, self.fdt))
        self._ix_host[a] = code
        self.palinfo[AX[a]] = dict(npal=int(pal.size), escape=esc, rows=float(rows.mean()))
        return f"((X{a}[idx] != 255) ? CT[{po} + X{a}[idx]] : I{a}[idx])"

    # ---------------------------------------------------------------- dispersion poles
    def _pol_head(self, c, ind="    "):
        """Row-level variables for pole rows (counterpart of numba _pol_rowcode)."""
        p = self.pol.get(c)
        if p is None:
            return []
        db = p["db"]
        L = [f"{ind}const bool pr = (i >= {db[0]} && i < {db[1]} && j >= {db[2]} && j < {db[3]});"]
        for q, pl in enumerate(p["poles"]):
            b = pl["box"]
            L += [
                f"{ind}bool in{q} = (i >= {b[0]} && i < {b[1]} && j >= {b[2]} && j < {b[3]});",
                f"{ind}i64 row{q} = 0; int cls{q} = 0; double rv{q} = 0.0;",
                f"{ind}if (in{q}) {{",
                f"{ind}  row{q} = (i64)(i - {b[0]}) * {b[3] - b[2]} + (j - {b[2]});",
                f"{ind}  cls{q} = (int)RC[{pl['rcoff']} + row{q}];",
                f"{ind}  if (cls{q} == 1) rv{q} = RV[{pl['rvoff']} + row{q}];",
                f"{ind}}}",
            ]
        if p["has_dm"]:
            L += [
                f"{ind}bool dmw = false;",
                f"{ind}if (pr) dmw = DN[{p['dnoff']} + (i - {db[0]}) * {db[3] - db[2]} + (j - {db[2]})] != 0;",
            ]
        return L

    def _pol_tail_D(self, c, a, p, guard_ind, oa1, oa2):
        """kD pole branch: E = eps^-1*(D - sum P^{n+1}), advance P, write DM. Same formula/order as
        numba _gen_D."""
        db = p["db"]
        npl = len(p["poles"])
        T, Z = self.cty, self.zero
        L = [f"{guard_ind}if (pr && k >= {db[4]} && k < {db[5]}) {{"]
        ix = "      "
        for q, pl in enumerate(p["poles"]):
            b = pl["box"]
            L += [
                f"{ix}{T} pv{q} = {Z};",
                f"{ix}const i64 xi{q} = {pl['off']} + row{q} * {b[5] - b[4]} - {b[4]} + k;",
                f"{ix}const bool cq{q} = in{q} && cls{q} != 0 && k >= {b[4]} && k < {b[5]};",
                f"{ix}if (cq{q}) pv{q} = P[xi{q}];",
            ]
        ob = self.od.get(c)
        if self.erec and not self.cx:
            inbox = (
                "false"
                if ob is None
                else (
                    f"(i >= {ob[0]} && i < {ob[1]} && j >= {ob[2]} && j < {ob[3]}"
                    f" && k >= {ob[4]} && k < {ob[5]})"
                )
            )
            L += [
                f"{ix}{T} eo;",
                f"{ix}if ({inbox}) {{ eo = E{a}[idx]; }}",
                f"{ix}else {{",
                f"{ix}  {T} dmo = f0;",
            ]
            for q in range(npl):
                L += [f"{ix}  if (cq{q}) dmo = dmo - pv{q};"]
            L += [f"{ix}  eo = iv * dmo;", f"{ix}}}"]
        else:
            L += [f"{ix}const {T} eo = E{a}[idx];"]
        L += [f"{ix}{T} dm = f;"]
        for q, pl in enumerate(p["poles"]):
            ginv, gg1, oden, oo = pl["coef"]
            if self.pinc:
                # float32: incremental form. Pp stores Q = P^n - P^{n-1};
                # Q' = cP*P + cQ*Q + co*(s*E), P' = P + Q', updated in place, no swap.
                cP, cQ, co = -ginv * oden, ginv * gg1, ginv * oo
                L += [
                    f"{ix}if (cq{q}) {{",
                    f"{ix}  const double sv = (cls{q} == 1) ? rv{q} : SQ[xi{q}];",
                    f"{ix}  {T} pdm = {cP!r} * pv{q} + {cQ!r} * Pp[xi{q}] + {co!r} * (sv * eo);",
                    f"{ix}  {T} pn = pv{q} + pdm;",
                ]
                if (
                    self.pdmp
                ):  # same ca1*ca2 decay inside PML (diagnostic; non-PML cells multiply by 1)
                    L += [
                        f"{ix}  const double pd{q} = CT[{oa1} + m1] * CT[{oa2} + m2];",
                        f"{ix}  pdm = pdm * pd{q};",
                        f"{ix}  pn = pn * pd{q};",
                    ]
                L += [
                    f"{ix}  Pp[xi{q}] = pdm;",
                    f"{ix}  P[xi{q}] = pn;",
                    f"{ix}  dm = dm - pn;",
                    f"{ix}}}",
                ]
            else:
                L += [
                    f"{ix}if (cq{q}) {{",
                    f"{ix}  const double sv = (cls{q} == 1) ? rv{q} : SQ[xi{q}];",
                    f"{ix}  {T} pn = {ginv!r} * (pv{q} * {2.0 - oden!r} - {gg1!r} * Pp[xi{q}]"
                    f" + {oo!r} * (sv * eo));",
                ]
                if self.pdmp:
                    L += [f"{ix}  pn = pn * (CT[{oa1} + m1] * CT[{oa2} + m2]);"]
                L += [f"{ix}  Pp[xi{q}] = pn;", f"{ix}  dm = dm - pn;", f"{ix}}}"]
        L += [f"{ix}E{a}[idx] = iv * dm;"]
        L += self._dm_store(c, p, ix)
        L += [f"{guard_ind}}} else {{", f"{guard_ind}  E{a}[idx] = iv * f;", f"{guard_ind}}}"]
        return L

    def _dm_store(self, c, p, ind):
        if not p["has_dm"]:
            return []
        db = p["db"]
        return [
            f"{ind}if (dmw) DM[{p['dmoff']} + ((i - {db[0]}) * {db[3] - db[2]} + (j - {db[2]}))"
            f" * {db[5] - db[4]} + (k - {db[4]})] = dm;"
        ]

    def _cpp_reE(self):
        """kR{c}: recompute E = eps^-1*(D - sum P) on x-layers with E sources; without dispersion just
        E = eps^-1*D.

        The P pointer is swapped by parity at graph build time (the copy kD just wrote), so the P slot
        in ptrs is left as a placeholder and filled by _nodes_for."""
        sim = self.sim
        self.bR = {}
        for a, c in enumerate(AX):
            if c not in self.reE:
                continue
            fs = sim._shape("E" + c)
            self.bR[c] = G._tpb(fs[2])
            LY = self.reE[c]
            self._src_fn["kR" + c] = dict(
                ptrs=[
                    _ptr(x)
                    for x in (
                        LY,
                        self.D[a],
                        self.E[a],
                        self.INV[a],
                        self.P,
                        self.RC,
                        self.RV,
                        self.DM,
                        self.DN,
                    )
                ],
                grid=(fs[1], LY.size, 1),
                block=(self.bR[c], 1, 1),
            )
            L = [
                f'extern "C" __global__ void kR{c}(',
                f"    const i64* __restrict__ LY, const {self.cptr[1]} D, {self.cptr[0]} E,",
                f"    const double* __restrict__ INV, const {self.cptr[1]} P,",
                "    const unsigned char* __restrict__ RC, const double* __restrict__ RV,",
                f"    {self.cptr[0]} DM, const unsigned char* __restrict__ DN"
                + (", const int ly0)" if self._tskew else ")"),
                "{",
                "  const int i = (int)LY[blockIdx.y" + (" + ly0];" if self._tskew else "];"),
                "  const int j = blockIdx.x;",
                f"  if (j >= {fs[1]}) return;",
                f"  const int rb = (i * {fs[1]} + j) * {fs[2]};",
            ]
            p = self.pol.get(c)
            if p is not None:
                L += self._pol_head(c, "  ")
            L += [
                f"  for (int k = threadIdx.x; k < {fs[2]}; k += blockDim.x) {{",
                "    const int idx = rb + k;",
                f"    const {self.cty} f = D[idx];",
                "    const double iv = INV[idx];",
            ]
            if p is None:
                L += ["    E[idx] = iv * f;"]
            else:
                db = p["db"]
                L += [f"    if (pr && k >= {db[4]} && k < {db[5]}) {{", f"      {self.cty} dm = f;"]
                for q, pl in enumerate(p["poles"]):
                    b = pl["box"]
                    L += [
                        f"      if (in{q} && cls{q} != 0 && k >= {b[4]} && k < {b[5]})",
                        f"        dm = dm - P[{pl['off']} + row{q} * {b[5] - b[4]} - {b[4]} + k];",
                    ]
                L += ["      E[idx] = iv * dm;"]
                L += self._dm_store(c, p, "      ")
                L += ["    } else {", "      E[idx] = iv * f;", "    }"]
            L += ["  }", "}", ""]
            self._src_lines.append(self._f32ify("\n".join(L)))
            if self._tpersist:
                # Device-function version: rows j in [j0,j1) of layer i (persistent kernel chunks by row);
                # each row verbatim identical to one kR block
                k_rb = L.index(f"  const int rb = (i * {fs[1]} + j) * {fs[2]};")
                Ld = (
                    [
                        f"__device__ __forceinline__ void dR{c}(",
                        f"    const {self.cty}* D, {self.cty}* E, const double* INV, const {self.cty}* P,",
                        "    const unsigned char* RC, const double* RV,",
                        f"    {self.cty}* DM, const unsigned char* DN, const int i, const int j0, const int j1)",
                        "{",
                        "  for (int j = j0; j < j1; ++j) {",
                    ]
                    + L[k_rb:-2]
                    + ["  }", "}", ""]
                )
                self._src_lines.append(self._f32ify("\n".join(Ld)))
                # Per-cell version: plane indices Lq in [L0,L1) of layer i (= cells covered by one kD block in
                # the persistent kernel). Row-level variables recomputed per cell; per-cell formula
                # verbatim identical to kR -> bitwise-identical.
                k_kl = L.index(f"  for (int k = threadIdx.x; k < {fs[2]}; k += blockDim.x) {{")
                Lc = (
                    [
                        f"__device__ __forceinline__ void dRc{c}(",
                        f"    const {self.cty}* D, {self.cty}* E, const double* INV, const {self.cty}* P,",
                        "    const unsigned char* RC, const double* RV,",
                        f"    {self.cty}* DM, const unsigned char* DN, const int i, const int L0, const int L1)",
                        "{",
                        "  for (int Lq = L0 + threadIdx.x; Lq < L1; Lq += blockDim.x) {",
                        f"  const int j = Lq / {fs[2]};",
                        f"  const int k = Lq - j * {fs[2]};",
                        f"  if (j < {fs[1]}) {{",
                    ]
                    + L[k_rb:k_kl]
                    + L[k_kl + 1 : -3]
                    + ["  }", "  }", "}", ""]
                )
                self._src_lines.append(self._f32ify("\n".join(Lc)))

    # ---------------------------------------------------------------- off-diagonal terms
    def _cpp_offdiag(self):
        """Off-diagonal terms (counterpart of numba _gen_offdiag): kO{c} plus dev_dget{b}/dev_psum{b}.

        E_a(n) += [T(n_a) + T(n_a+1)]/(4 d_a)*mask, T = (u_ab1*P_b1 + u_ab2*P_b2)*dual_a.
        P_b = two-sided sum of D_b; with dispersion read DM (= D - sum P) inside the box. Only the
        bounding-box sub-blocks of U/mask are uploaded.
        """
        sim, ct, ut = self.sim, self.ct, self.ut
        self._ko = {}
        if not self.od:
            return
        L = []
        for b in range(3):
            ds = sim._shape("E" + AX[b])
            p = self.pol.get(AX[b])
            N = ds[b]
            z = ["i", "j", "k"]
            lo = [("0" if q == b else z[q]) for q in range(3)]
            hi = [(str(N - 1) if q == b else z[q]) for q in range(3)]
            mm = [f"{z[q]} - {1 if q == b else 0}" for q in range(3)]
            L += [
                f"__device__ __forceinline__ {self.cty} dev_dget{b}(const {self.cptr[1]} D,"
                f" const {self.cptr[1]} DM, int i, int j, int k) {{"
            ]
            if p is not None and p["has_dm"]:
                db = p["db"]
                L += [
                    f"  if (i >= {db[0]} && i < {db[1]} && j >= {db[2]} && j < {db[3]}"
                    f" && k >= {db[4]} && k < {db[5]})",
                    f"    return DM[{p['dmoff']} + ((i - {db[0]}) * {db[3] - db[2]} + (j - {db[2]}))"
                    f" * {db[5] - db[4]} + (k - {db[4]})];",
                ]
            L += [f"  return D[(i * {ds[1]} + j) * {ds[2]} + k];", "}"]
            L += [
                f"__device__ __forceinline__ {self.cty} dev_psum{b}(const {self.cptr[1]} D,"
                f" const {self.cptr[1]} DM, int i, int j, int k) {{",
                f"  const int m = {_M[b]};",
                f"  if (m >= 1 && m <= {N - 1})",
                f"    return dev_dget{b}(D, DM, i, j, k) + dev_dget{b}(D, DM, {', '.join(mm)});",
            ]
            if sim.per[
                b
            ]:  # Bloch periodic axis: s = D[0] + D[N-1]/ph; at m = N use s*ph (as t_offdiag psum)
                ph = complex(sim._phs[b])
                L += [
                    f"  const {self.cty} s = dev_dget{b}(D, DM, {', '.join(lo)})"
                    f" + "
                    + self._cmul_const(f"dev_dget{b}(D, DM, {', '.join(hi)})", 1.0 / ph)
                    + ";",
                    "  if (m == 0) return s;",
                    "  return " + self._cmul_const("s", ph) + ";",
                ]
            else:
                L += [
                    "  if (m == 0)",
                    f"    return dev_dget{b}(D, DM, {', '.join(lo)});",
                    f"  return dev_dget{b}(D, DM, {', '.join(hi)});",
                ]
            L += ["}"]

        self._ko = {}
        self.gO, self.bO = {}, {}
        self.korows_info = {}
        for c, box in list(self.od.items()):
            a = AX.index(c)
            b1, b2 = [b for b in range(3) if b != a]
            i0, i1, j0, j1, k0, k1 = box
            ext = [i1 - i0 + (a == 0), j1 - j0 + (a == 1), k1 - k0 + (a == 2)]
            u1 = sim._u_full[(min(a, b1), max(a, b1))][
                i0 : i0 + ext[0], j0 : j0 + ext[1], k0 : k0 + ext[2]
            ]
            u2 = sim._u_full[(min(a, b2), max(a, b2))][
                i0 : i0 + ext[0], j0 : j0 + ext[1], k0 : k0 + ext[2]
            ]
            mk = sim._mask["E" + c][i0:i1, j0:j1, k0:k1]
            ou1, ou2, om = ut.add(u1), ut.add(u2), ut.add(mk)
            ou = G._stride(ext, a)
            odu, odd = ct.add(sim.dt_[a]), ct.add(sim.d[a])
            es = sim._shape("E" + c)
            ia, ja, ka = int(a == 0), int(a == 1), int(a == 2)
            self.gO[c] = (j1 - j0, i1 - i0)
            self.bO[c] = G._tpb(k1 - k0)
            if self._korows:
                # Active-row table: (i, j, k start, k end); k span = cells where any of the row's four u values
                # is nonzero
                sh = [slice(0, i1 - i0), slice(0, j1 - j0), slice(0, k1 - k0)]
                sh2 = list(sh)
                sh2[a] = slice(1, ext[a])
                nzc = (
                    (u1[tuple(sh)] != 0)
                    | (u2[tuple(sh)] != 0)
                    | (u1[tuple(sh2)] != 0)
                    | (u2[tuple(sh2)] != 0)
                )
                ii, jj = np.nonzero(nzc.any(axis=2))
                rows = []
                for p_, q_ in zip(ii, jj):
                    ks = np.nonzero(nzc[p_, q_])[0]
                    rows.append((i0 + p_, j0 + q_, k0 + ks[0], k0 + ks[-1] + 1))
                if not rows:
                    rows = [(i0, j0, k0, k0)]
                rt = np.asarray(rows, np.int64).reshape(-1)
                rqo = self.qt.add(rt)
                self._ko_rows = getattr(self, "_ko_rows", {})
                self._ko_rows[c] = np.asarray(rows, np.int64)[
                    :, 0
                ].copy()  # i per row (ascending: np.nonzero row-major)
                self.gO[c] = (len(rows), 1)
                self.bO[c] = G._tpb(max(r[3] - r[2] for r in rows) or 1)
                self.korows_info[c] = dict(
                    rows=len(rows),
                    cells=int(sum(r[3] - r[2] for r in rows)),
                    box=int((i1 - i0) * (j1 - j0) * (k1 - k0)),
                )
                head = [
                    "  const int r = blockIdx.x" + (" + r0;" if self._ko_r0 else ";"),
                    f"  const int i = (int)QT[{rqo} + 4 * r];",
                    f"  const int j = (int)QT[{rqo} + 4 * r + 1];",
                    f"  int k = (int)QT[{rqo} + 4 * r + 2] + threadIdx.x;",
                    f"  const int ke = (int)QT[{rqo} + 4 * r + 3];",
                    "  const int bd = blockDim.x;",
                    "  while (k < ke) {",
                ]
            else:
                head = [
                    f"  const int i = {i0} + blockIdx.y;",
                    f"  const int j = {j0} + blockIdx.x;",
                    f"  int k = {k0} + threadIdx.x;",
                    "  const int bd = blockDim.x;",
                    f"  while (k < {k1}) {{",
                ]
            L += (
                [
                    f'extern "C" __global__ void kO{c}(',
                    f"    {self.cptr[0]} E, const {self.cptr[1]} Db1, const {self.cptr[1]} Db2,",
                    f"    const {self.cptr[1]} DM, const double* __restrict__ UT,"
                    " const double* __restrict__ CT"
                    + (", const i64* __restrict__ QT" if self._korows else "")
                    + (", const int r0)" if self._ko_r0 else ")"),
                    "{",
                ]
                + head
                + [
                    f"    const int na = {_M[a]};",
                    f"    const int iu = ((i - {i0}) * {ext[1]} + (j - {j0})) * {ext[2]} + (k - {k0});",
                    f"    const {self.cty} p0 = dev_psum{b1}(Db1, DM, i, j, k);",
                    f"    const {self.cty} p1 = dev_psum{b2}(Db2, DM, i, j, k);",
                    f"    const {self.cty} q0 = dev_psum{b1}(Db1, DM, i + {ia}, j + {ja}, k + {ka});",
                    f"    const {self.cty} q1 = dev_psum{b2}(Db2, DM, i + {ia}, j + {ja}, k + {ka});",
                    f"    const int ie = (i * {es[1]} + j) * {es[2]} + k;",
                    f"    const int im = ((i - {i0}) * {j1 - j0} + (j - {j0})) * {k1 - k0} + (k - {k0});",
                ]
            )
            if self.cx:
                # Complex fields: same shape as numba's Python expression (no complex fma; contraction cannot
                # cross the sub)
                L += [
                    f"    const cx T0 = (UT[{ou1} + iu] * p0 + UT[{ou2} + iu] * p1)"
                    f" * CT[{odu} + na];",
                    f"    const cx T1 = (UT[{ou1} + iu + {ou}] * q0 + UT[{ou2} + iu + {ou}] * q1)"
                    f" * CT[{odu} + na + 1];",
                    f"    E[ie] = E[ie] + (T0 + T1) / ({4.0!r} * CT[{odd} + na]) * UT[{om} + im];",
                ]
            else:
                L += [
                    # Bitwise alignment with numba: numba's NVVM contracts `CT0*X + CT1*Y` into
                    #   T0 = CT0*X (separately rounded); Z = fma(CT1, Y, T0)
                    # while NVRTC defaults to the other side (T1 = CT1*Y; Z = fma(CT0, X, T1)), a 1 ulp
                    # difference (microdisk stage B measured 1.5 ulp on Ex/Ey at 3 cells on step 28).
                    # Pin every operation with __d*_rn intrinsics instead of relying on compiler contraction.
                    f"    const double T0 = __dmul_rn(CT[{odu} + na],"
                    f" __fma_rn(UT[{ou2} + iu], p1, __dmul_rn(UT[{ou1} + iu], p0)));",
                    f"    const double T1 = __fma_rn(UT[{ou2} + iu + {ou}], q1,"
                    f" __dmul_rn(UT[{ou1} + iu + {ou}], q0));",
                    f"    const double Z = __fma_rn(CT[{odu} + na + 1], T1, T0);",
                    f"    const double t = __ddiv_rn(Z, __dmul_rn({4.0!r}, CT[{odd} + na]));",
                    f"    E[ie] = __fma_rn(UT[{om} + im], t, E[ie]);",
                ]
            L += ["    k += bd;", "  }", "}", ""]
            if self._ko_r0:
                # Needed by the merged tail kernel kT of cross-step segmentation: same body as __device__
                # (row number r supplied by the caller)
                ks = max(q for q in range(len(L)) if L[q] == f'extern "C" __global__ void kO{c}(')
                body = list(L[ks:])
                body[0] = f"__device__ __forceinline__ void dO{c}("
                body = [
                    x.replace("  const int r = blockIdx.x + r0;", "  const int r = r0;")
                    for x in body
                ]
                # Drop __restrict__: in the persistent kernel D/E are written by other blocks within this
                # launch and must not use the read-only (.nc) cache
                body = [x.replace("__restrict__", "") for x in body]
                self._ko_dev = getattr(self, "_ko_dev", [])
                self._ko_dev += body
            self._ko[c] = dict(
                a=a, b1=b1, b2=b2, grid=(self.gO[c][0], self.gO[c][1], 1), block=(self.bO[c], 1, 1)
            )
            self.od[c] = box + [b1, b2]
        if L:
            if getattr(self, "_ko_dev", None):
                L += self._ko_dev
            self._src_lines.append(self._f32ify("\n".join(L)))

    # ---------------------------------------------------------------- Bloch periodic images
    def _cpp_image(self):
        """Periodic images of E (same as numba _gen_image / Sim3D._image): image layer = layer 0 * phase.

        One kernel kImg{b} per periodic axis, one thread per plane point; empty list with no periodic
        axes. D images are applied after sources and before kR, E images after kO — same order as
        numba step()."""
        sim = self.sim
        self.kimg = []
        L = []
        for b in (1, 2):
            if not sim.per[b]:
                continue
            ph = complex(sim._phs[b])
            body, nmax = [], 0
            for a, c in enumerate(AX):
                if a == b:
                    continue  # E_a is half-node along its own axis; no image layer
                fs = sim._shape("E" + c)
                if b == 1:
                    n = fs[0] * fs[2]
                    body += [
                        f"  if (p < {n}) {{",
                        f"    const int i = p / {fs[2]};",
                        f"    const int k = p - i * {fs[2]};",
                        f"    E{a}[(i64)(i * {fs[1]} + {fs[1] - 1}) * {fs[2]} + k]"
                        f" = "
                        + self._cmul_const(f"E{a}[(i64)(i * {fs[1]}) * {fs[2]} + k]", ph)
                        + ";",
                        "  }",
                    ]
                else:
                    n = fs[0] * fs[1]
                    body += [
                        f"  if (p < {n}) {{",
                        f"    E{a}[(i64)p * {fs[2]} + {fs[2] - 1}]"
                        f" = " + self._cmul_const(f"E{a}[(i64)p * {fs[2]}]", ph) + ";",
                        "  }",
                    ]
                nmax = max(nmax, n)
            L += (
                [
                    f'extern "C" __global__ void kImg{b}(cx* E0, cx* E1, cx* E2) {{',
                    "  const int p = blockIdx.x * blockDim.x + threadIdx.x;",
                    "  (void)E0; (void)E1; (void)E2;",
                ]
                + body
                + ["}", ""]
            )
            self.kimg.append((f"kImg{b}", nmax))
        return L
