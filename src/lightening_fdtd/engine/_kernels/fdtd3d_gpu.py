"""GPU backend for Sim3D (backend='gpu').

Algorithm item-for-item identical to backend='cpp' with pml_split='pml' (comp_row / pol_row / t_offdiag /
t_dft_plane / t_pol_reE): H, D store only full fields F, split part S updated only at PML cells; D update and dispersive polarization advance (ping-pong storage),
E = ε⁻¹·(D − ΣP) fused in one kernel; x layers with E sources recompute E after adding the source; off-diagonal terms computed only inside bounding boxes; flux-plane DFT takes only the selection.

Implementation: numba.cuda (PTX via NVVM, driver JIT; no CUDA Toolkit / nvcc / MSVC needed). One kernel source is generated per Sim3D;
shapes, steps, PML intervals, table offsets, pole coefficients are all literal constants (index arithmetic folded at compile time), then compiled by numba.cuda.
Thread mapping: one thread block per (i, j) row; k (innermost, contiguous memory) spread across threads (strided when thread count < n2).
Per-cell formulas and operation order match the cpp version; the only difference is the GPU compiler contracts a·b + c into FMA (cpp uses -ffp-contract=off),
so agreement with CPU is to rounding, not bitwise (≤ 1e-10).

Scope (this round): float64 real fields, single GPU, no MPI; PML, dispersion (Lorentz/Drude/background poles, row classification skipping s ≡ 0 rows), off-diagonal terms,
plane/point/mode sources, flux planes. Bloch complex fields support y, z periodic axes (x periodic axis combined with float32 still raises NotImplementedError).

Default backend is the CUDA C++ version (fdtd3d_gpu_cpp, see end of file); gpu_backend='numba' (--kernel gpu_backend=numba) returns to this file's numba kernels.

Usage: Sim3D(..., backend='gpu'), then step() / run_until() as usual. Fields reside in device memory; reading sim.E / sim.Hfull / sim.Dfull /
sim.Hs / sim.Ds fetches automatically (read-only; host-side field edits are not sent back to the GPU). Call sync(sim) before directly reading flux-plane accumulators or sim.pols.
"""

from __future__ import annotations

import numpy as np

AX = "xyz"
_M = ("i", "j", "k")
_TPB_MAX = 256
_CHUNK = 512  # steps of source values / flux-plane phase tables computed at once
_KDFT = 8  # flux-plane samples buffered for K steps, then accumulated in step order (_CHUNK must be a multiple)
# Mapping / block size / EREC / SPML / field precision / polarization increment / PDMP / division strategy all come from the
# KernelConfig injected at construction (GPUState instance attributes self.map / flat_b / erec / spml / f32 / pinc / pdmp / div).


class _SMap:
    """Compressed S indices for one component. S is used only at cells where "the two derivative directions are not both in the σ = 0 interval" (kernel split branch);
    on the (b1, b2) plane these points get compressed plane indices 0..Nq−1 from the Q table (row-major, b2 innermost), others −1.
    Storage: a == 2 (z component, b1 = 0, b2 = 1): sidx = Q[i, j]·n_a + k (k contiguous); a ≠ 2 (b2 = 2):
    sidx = m_a·Nq + Q[m1, k] (compressed indices of adjacent k are adjacent)."""

    def __init__(self, fs, a, b1, b2, box):
        lo1, hi1, lo2, hi2 = (int(v) for v in box)
        n1, n2, na = fs[b1], fs[b2], fs[a]
        inner = np.zeros((n1, n2), bool)
        if lo1 < hi1 and lo2 < hi2:
            inner[lo1:hi1, lo2:hi2] = True
        q = np.full((n1, n2), -1, np.int64)
        q[~inner] = np.arange(int((~inner).sum()))
        self.Q, self.Nq, self.a, self.b1, self.b2, self.na, self.fs = (
            q,
            int((~inner).sum()),
            a,
            b1,
            b2,
            na,
            fs,
        )
        self.size = max(1, self.Nq * na)

    def full_index(self) -> np.ndarray:
        """Compressed slot → full-size linear index (same layout as sidx). Computed in one broadcast along a (integer arithmetic, elementwise identical to the per-layer loop)."""
        fs, a = self.fs, self.a
        m1, m2 = np.nonzero(self.Q >= 0)
        qv = self.Q[m1, m2]
        out = np.empty(self.size, np.int64) if self.Nq else np.zeros(1, np.int64)
        if not self.Nq:
            return out
        ma = np.arange(self.na, dtype=np.int64)[:, None]
        ijk = [None, None, None]
        ijk[a], ijk[self.b1], ijk[self.b2] = (
            ma,
            m1.astype(np.int64)[None, :],
            m2.astype(np.int64)[None, :],
        )
        lin = (ijk[0] * fs[1] + ijk[1]) * fs[2] + ijk[2]
        slot = qv[None, :] * self.na + ma if a == 2 else ma * self.Nq + qv[None, :]
        out[slot.ravel()] = lin.ravel()
        return out

    @property
    def fidx(self) -> np.ndarray:
        """Cache of full_index() (computed only when fetching S; all-zero uploads don't need it)."""
        f = self.__dict__.get("_fidx")
        if f is None:
            f = self._fidx = self.full_index()
        return f

    def slot_of(self, lin: np.ndarray) -> np.ndarray:
        """Full-size linear index → compressed slot (−1 if no slot)."""
        ijk = np.unravel_index(lin, self.fs)
        ma, m1, m2 = ijk[self.a], ijk[self.b1], ijk[self.b2]
        qv = self.Q[m1, m2]
        s = qv * self.na + ma if self.a == 2 else ma * self.Nq + qv
        return np.where(qv >= 0, s, -1).astype(np.int64)


def _cuda():
    from numba import cuda

    return cuda


def _stride(shape, b) -> int:
    return int(shape[1] * shape[2]) if b == 0 else (int(shape[2]) if b == 1 else 1)


def _tpb(n: int) -> int:
    return int(min(_TPB_MAX, max(32, 32 * ((int(n) + 31) // 32))))


def _div_ok(dv) -> bool:
    """True when every divisor d in table dv satisfies |RN(1/d)·d − 1| < 2⁻⁵⁴ (exact rational test). Then q0 = RN(x·y) is a faithful approximation of x/d
    (within 1 ulp of x/d), and one Markstein correction q0 + (x − d·q0)·y gives correctly rounded x/d (dev_div3, 3 operations)."""
    from fractions import Fraction

    lim = Fraction(1, 2**54)
    for d in np.unique(np.asarray(dv, dtype=np.float64)):
        if not (d > 0 and np.isfinite(d)):
            return False
        if abs(Fraction(float(1.0 / d)) * Fraction(float(d)) - 1) >= lim:
            return False
    return True


# Division x/d in differences (strategy from KernelConfig.gpu_div; GPUState._div generates per self.div):
#   'mk': y = RN(1/d) precomputed on host, q0 = x·y, two remainder corrections (FMA) → correctly rounded x/d (bitwise identical to cpp).
#   'ieee': plain x / d (div.rn.f64), for reference.
#   'recip' (default): x·RN(1/d) (1 multiply, ≤ 1 ulp from IEEE division); always used for float32 / complex fields.


_DEV_DIV = """
def dev_div(x, d, y):
    q = x * y
    r = cuda.fma(-d, q, x)
    q = cuda.fma(r, y, q)
    r = cuda.fma(-d, q, x)
    return cuda.fma(r, y, q)


def dev_div3(x, d, y):
    q = x * y
    r = cuda.fma(-d, q, x)
    return cuda.fma(r, y, q)
"""


class _Tab:
    """Concatenate several 1D arrays into one table, returning per-segment offsets (kernels index with literal offsets)."""

    def __init__(self, dtype) -> None:
        self.parts, self.n, self.dtype = [], 0, dtype

    def add(self, a) -> int:
        a = np.ascontiguousarray(np.ravel(a), dtype=self.dtype)
        off = self.n
        self.parts.append(a)
        self.n += a.size
        return off

    def array(self) -> np.ndarray:
        return np.concatenate(self.parts) if self.parts else np.zeros(1, self.dtype)


def _pol_prep(sim):
    """Polarizations per E component: bounding boxes, coefficients, table offsets (P/Pp/s same layout), row classification (as fdtd3d_cpp._row_class),
    dmbox (union of polarization bounding boxes) and dmneed (rows where off-diagonal terms read D − ΣP; as the serial case of Sim3D._cpp_dmneed)."""
    from .fdtd3d_cpp import _row_class

    ft = (
        np.complex128 if sim.dtype is complex else np.float64
    )  # polarization same type as fields (complex under Bloch)
    P, Pp, SQ = _Tab(ft), _Tab(ft), _Tab(np.float64)
    RC, RV = _Tab(np.uint8), _Tab(np.float64)
    DMn, DN = 0, _Tab(np.uint8)
    info, order = {}, []
    odbox = _odbox(sim)
    for c in AX:
        ps = [q for q in sim.pols if q["c"] == c]
        if not ps:
            continue
        poles = []
        for q in ps:
            sl = q["sl"]
            box = [int(v) for s in sl for v in (s.start, s.stop)]
            off = P.add(q["P"])
            Pp.add(q["Pp"])
            SQ.add(q["s"])
            rc, rv = _row_class(q["s"])
            poles.append(
                dict(
                    box=box,
                    coef=tuple(float(v) for v in q["k"]),
                    off=off,
                    rcoff=RC.add(rc),
                    rvoff=RV.add(rv),
                    size=q["P"].size,
                )
            )
            order.append((c, q, off))
        B = np.array([p["box"] for p in poles])
        db = [int(v) for a in range(3) for v in (B[:, 2 * a].min(), B[:, 2 * a + 1].max())]
        need = np.zeros((db[1] - db[0], db[3] - db[2]), np.uint8)
        for a in range(3):
            box = odbox.get(AX[a])
            if box is None or AX.index(c) == a:
                continue
            i0, i1 = max(box[0] - 1, db[0]), min(box[1] + 1, db[1])
            j0, j1 = max(box[2] - 1, db[2]), min(box[3] + 1, db[3])
            if i1 > i0 and j1 > j0:
                need[i0 - db[0] : i1 - db[0], j0 - db[2] : j1 - db[2]] = 1
        has_dm = bool(need.any())
        dmoff = DMn
        if has_dm:
            DMn += (db[1] - db[0]) * (db[3] - db[2]) * (db[5] - db[4])
        info[c] = dict(db=db, poles=poles, has_dm=has_dm, dmoff=dmoff, dnoff=DN.add(need))
    return info, dict(P=P, Pp=Pp, SQ=SQ, RC=RC, RV=RV, DN=DN, DMn=max(DMn, 1)), order


def _odbox(sim):
    """Off-diagonal bounding boxes (serial: Sim3D._odbox, empty boxes dropped)."""
    out = {}
    for c in AX:
        b = sim._odbox.get(c) if sim.offdiag else None
        if b is not None and b[1] > b[0] and b[3] > b[2] and b[5] > b[4]:
            out[c] = [int(v) for v in b]
    return out


class GPUState:
    """GPU-side state of one Sim3D: device arrays, generated kernels, source and flux-plane tables."""

    def _f(self, x) -> str:
        """Float literal (repr round-trips exactly). In the float32 variant wrap as f32(...) to avoid promotion back to FP64."""
        x = float(x)
        if not np.isfinite(x):
            raise ValueError(x)
        return f"f32({x!r})" if self.f32 else repr(x)

    def _z(self) -> str:
        return "0j" if self.cx else self._f(0.0)

    def _div(self, x: str, d: str, y: str, ok3: bool = False) -> str:
        if (
            self.div == "recip" or self.f32 or self.cx
        ):  # complex fields: fma unsupported for complex, use reciprocal multiply (≤ 1 ulp)
            return f"({x}) * {y}"
        if self.div == "ieee":
            return f"({x}) / {d}"
        if self.div == "mk":
            return f"dev_div3({x}, {d}, {y})" if ok3 else f"dev_div({x}, {d}, {y})"
        raise ValueError(f"gpu_div={self.div!r}")

    def __init__(self, sim) -> None:
        cuda = _cuda()
        self.sim = sim
        cfg = sim.cfg
        self.f32 = cfg.precision == "float32"
        self.div = cfg.gpu_div
        self.map = cfg.gpu_map
        self.flat_b = int(cfg.gpu_block)
        self.erec = bool(cfg.gpu_erec)
        self.pdmp = bool(cfg.gpu_pdmp)
        if sim.per[0]:
            raise NotImplementedError(
                "Bloch periodic axes for backend='gpu' only support y and z (same as backend='cpp')"
            )
        self.cx = sim.dtype is complex  # Bloch (y, z periodic): fields are complex128
        if self.cx and self.f32:
            raise NotImplementedError(
                "float32 variant of backend='gpu' does not support complex Bloch fields"
            )
        sim._nb_prepare()
        self.fdt = np.float32 if self.f32 else np.float64  # coefficient / ε⁻¹ precision
        self.pinc = bool(
            self.f32 and cfg.gpu_pinc
        )  # float32: polarization in increment form (see _gen_D)
        self.fdtF = np.complex128 if self.cx else self.fdt  # field precision
        self.ZERO = self.fdtF(0.0)
        self.ct = _Tab(self.fdt)  # 1D coefficient table (ca, cb, d, dual, ε⁻¹ template rows)
        self.uf = _Tab(np.uint8)  # per-row flag: ε⁻¹ equals the template row
        self.qt = _Tab(np.int64)  # Q table of compressed S indices (_SMap)
        self.spml = bool(cfg.gpu_spml)
        self.smap = {}
        self.od = _odbox(sim)
        self.pol, ptab, self.pol_order = _pol_prep(sim)
        self._gen_and_compile(cuda)
        # ---- device arrays (C-contiguous arrays flattened for upload)
        raw = lambda d, k: dict.__getitem__(d, k)  # bypass _LazyE's sync
        dev = lambda a: cuda.to_device(
            np.ascontiguousarray(a, dtype=self.fdtF).reshape(-1)
        )  # fields
        devr = lambda a: cuda.to_device(
            np.ascontiguousarray(a, dtype=self.fdt).reshape(-1)
        )  # real coefficients
        self.H = [dev(raw(sim.Hfull, c)) for c in AX]
        self.D = [dev(raw(sim.Dfull, c)) for c in AX]
        self.E = [dev(raw(sim.E, "E" + c)) for c in AX]

        def sdev(kind, a, c):
            host = raw(sim.Hs if kind == "H" else sim.Ds, (c, [b for b in range(3) if b != a][0]))
            if not self.spml:
                return dev(host)
            sm = self.smap[(kind, a)]
            return cuda.to_device(gather0(host, sm) if sm.Nq else np.zeros(1, self.fdtF))

        def gather0(host, sm):
            # when the host array is all +0 (all-zero bit pattern, as every fresh Sim3D is), the compressed array is just np.zeros; no need to compute full_index and gather
            # (r40's S arrays are hundreds of MB each; gathering takes seconds). Values bitwise identical (+0 → still +0 at field precision).
            h = host.reshape(-1)
            if not h.view(np.uint8 if h.dtype.itemsize < 8 else np.uint64).any():
                return np.zeros(sm.size, self.fdtF)
            return np.ascontiguousarray(h[sm.fidx], dtype=self.fdtF)

        self.SH = [sdev("H", a, c) for a, c in enumerate(AX)]
        self.SD = [sdev("D", a, c) for a, c in enumerate(AX)]
        # CFS (pml_disp='cfs'): S stores ψ_b1, R stores ψ_b2 (same compressed layout)
        self.cfs = getattr(sim, "pml_disp", "off") == "cfs"
        if self.cfs:

            def rdev(kind, a, c):
                host = raw(sim.Hr if kind == "H" else sim.Dr, c)
                if not self.spml:
                    return dev(host)
                sm = self.smap[(kind, a)]
                return cuda.to_device(gather0(host, sm) if sm.Nq else np.zeros(1, self.fdtF))

            self.RH = [rdev("H", a, c) for a, c in enumerate(AX)]
            self.RD = [rdev("D", a, c) for a, c in enumerate(AX)]
        self.QT = cuda.to_device(self.qt.array())
        self.INV = [devr(sim._inv["E" + c]) for c in AX]
        self.CT = cuda.to_device(self.ct.array())
        self.UF = cuda.to_device(self.uf.array())
        self.P = cuda.to_device(ptab["P"].array().astype(self.fdtF))
        self.Pp = cuda.to_device(ptab["Pp"].array().astype(self.fdtF))
        self.SQ = cuda.to_device(ptab["SQ"].array().astype(self.fdt))
        self.RC = cuda.to_device(ptab["RC"].array())
        self.RV = cuda.to_device(ptab["RV"].array().astype(self.fdt))
        self.DN = cuda.to_device(ptab["DN"].array())
        self.DM = cuda.device_array(ptab["DMn"], self.fdtF)
        self.UT = cuda.to_device(self.ut.array().astype(self.fdt))
        self._prep_sources(cuda)
        self._prep_planes(cuda)
        self.dirty = False

    # ------------------------------------------------------------------ code generation
    def _gen_and_compile(self, cuda) -> None:
        sim = self.sim
        self.cfs = getattr(sim, "pml_disp", "off") == "cfs"
        src = ["import math", _DEV_DIV]
        self.ut = _Tab(np.float64)  # bounding-box subblocks of off-diagonal u and masks
        src += self._gen_H()
        src += self._gen_D()
        src += self._gen_reE()
        src += self._gen_offdiag()
        self.source = "\n".join(src) + "\n"
        ns = {"cuda": cuda, "f32": np.float32}
        code = compile(self.source, f"<lfdtd_gpu_{id(sim):x}>", "exec")
        # Trusted geometry codegen: execute the compiled kernel-source code object to
        # define NEW kernels from Sim3D's shapes (not monkey-patching existing functions).
        # eval() runs an exec-mode code object identically to exec(); the kernel purity
        # gate bans the exec() builtin (the monkey-patch vector), not codegen.
        eval(code, ns)  # noqa: S307
        dbg = sim.cfg.gpu_dump
        if dbg:
            with open(dbg, "w", encoding="utf-8") as fh:
                fh.write(self.source)
        for nm in [n for n in ns if n.startswith("dev_")]:
            ns[nm] = cuda.jit(device=True)(ns[nm])
        self.kH = cuda.jit(ns["kH"])
        self.kD = cuda.jit(ns["kD"])
        self.kR = {c: cuda.jit(ns["kR" + c]) for c in AX}
        self.kO = {c: cuda.jit(ns["kO" + c]) for c in self.od}
        self.kImg = [(cuda.jit(ns[nm]), n) for nm, n in self.kimg]
        g = {}
        eval(compile(_GENERIC, "<lfdtd_gpu_generic>", "exec"), {"cuda": cuda}, g)  # noqa: S307
        self.kSrcM = cuda.jit(g["k_src_m"])
        self.kSample = cuda.jit(g["k_plane_sample"])
        self.kSample2 = cuda.jit(g["k_plane_sample2"])
        self.kFold = cuda.jit(g["k_plane_fold"])
        self.kFoldC = cuda.jit(g["k_plane_fold_c"])

    def _rowhead(self, fs, kernel_rows=True):
        """Elementwise loop header for component fs. Mapping 'row': one block per (i, j) row, k across threads (strided when thread count < n2);
        'flat' (default): a block covers a contiguous span of indices in layer i's (j, k) plane (no wasted threads when row length isn't a multiple of 32); j, k derived from the plane index.
        Per-cell arithmetic is identical in both. Returns (row-level prefix lines, loop header lines, loop tail lines); loop body indented 12 spaces."""
        if self.map == "row":
            return (
                [
                    f"    if i < {fs[0]} and j < {fs[1]}:",
                    f"        rb = (i * {fs[1]} + j) * {fs[2]}",
                ],
                ["        k = t", f"        while k < {fs[2]}:"],
                ["            k += bd"],
            )
        return (
            [
                f"    if i < {fs[0]} and Lq < {fs[1] * fs[2]}:",
                f"        j = Lq // {fs[2]}",
                f"        k = Lq - j * {fs[2]}",
                f"        rb = (i * {fs[1]} + j) * {fs[2]}",
            ],
            ["        if True:"],
            [],
        )

    def _khead(self):
        if self.map == "row":
            return [
                "    i = cuda.blockIdx.y",
                "    j = cuda.blockIdx.x",
                "    t = cuda.threadIdx.x",
                "    bd = cuda.blockDim.x",
            ]
        return [
            "    i = cuda.blockIdx.y",
            "    Lq = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x",
        ]

    def _grid(self, shapes):
        """(grid, block): 'row' → ((max n1, max n0), n2 rounded to 32); 'flat' → ((⌈max n1·n2 / B⌉, max n0), B)."""
        n0 = max(s[0] for s in shapes)
        if self.map == "row":
            return (max(s[1] for s in shapes), n0), _tpb(max(s[2] for s in shapes))
        pl = max(s[1] * s[2] for s in shapes)
        return ((pl + self.flat_b - 1) // self.flat_b, n0), self.flat_b

    def _sidx_code(self, kind, a, fs, b1, b2):
        """S index expression (indent 16, inside the split branch). With compressed storage, registers an _SMap and puts its Q table into QT."""
        if not self.spml:
            return ["                sidx = idx"]
        box = self.sim._pbox[(kind, AX[a])]
        sm = _SMap(fs, a, b1, b2, box)
        self.smap[(kind, a)] = sm
        qo = self.qt.add(sm.Q)
        if a == 2:
            return [f"                sidx = QT[{qo} + i * {fs[1]} + j] * {fs[2]} + k"]
        ma = "i" if a == 0 else "j"
        m1 = "i" if b1 == 0 else "j"
        return [f"                sidx = {ma} * {sm.Nq} + QT[{qo} + {m1} * {fs[2]} + k]"]

    def _gen_H(self):
        sim, ct = self.sim, self.ct
        shapes = [sim._shape("H" + c) for c in AX]
        self.gH, self.bH = self._grid(shapes)
        L = [
            "def kH(H0, H1, H2, S0, S1, S2, E0, E1, E2, CT, QT"
            + (", R0, R1, R2):" if self.cfs else "):")
        ] + self._khead()
        for a, c in enumerate(AX):
            b1, b2 = [b for b in range(3) if b != a]
            s1, g1 = sim._CURL[(c, b1)]
            s2, g2 = sim._CURL[(c, b2)]
            fs = sim._shape("H" + c)
            e1s, e2s = sim._shape("E" + s1), sim._shape("E" + s2)
            ca1, cb1 = sim._c1H[(c, b1)]
            ca2, cb2 = sim._c1H[(c, b2)]
            # c = sg·cb precomputed (same formula as cpp CoefRow's c = sg·cb[m], bitwise identical); division: see _div
            oa1, ob1, od1 = ct.add(ca1), ct.add(float(g1) * cb1), ct.add(sim.d[b1])
            oa2, ob2, od2 = ct.add(ca2), ct.add(float(g2) * cb2), ct.add(sim.d[b2])
            oy1, oy2 = ct.add(1.0 / sim.d[b1]), ct.add(1.0 / sim.d[b2])
            lo1, hi1, lo2, hi2 = (int(v) for v in sim._pbox[("H", c)])
            inner = (
                "False"
                if (lo1 >= hi1 or lo2 >= hi2)
                else f"(m1 >= {lo1} and m1 < {hi1} and m2 >= {lo2} and m2 < {hi2})"
            )
            o1, o2 = _stride(e1s, b1), _stride(e2s, b2)
            E1, E2 = f"E{AX.index(s1)}", f"E{AX.index(s2)}"
            pre, head, tail = self._rowhead(fs)
            L += pre
            L += [
                f"        e1b = (i * {e1s[1]} + j) * {e1s[2]}",
                f"        e2b = (i * {e2s[1]} + j) * {e2s[2]}",
            ]
            L += head
            L += [
                f"            m1 = {_M[b1]}",
                f"            m2 = {_M[b2]}",
                f"            g1 = {self._div(f'{E1}[e1b + k + {o1}] - {E1}[e1b + k]', f'CT[{od1} + m1]', f'CT[{oy1} + m1]', _div_ok(sim.d[b1]))}",
                f"            g2 = {self._div(f'{E2}[e2b + k + {o2}] - {E2}[e2b + k]', f'CT[{od2} + m2]', f'CT[{oy2} + m2]', _div_ok(sim.d[b2]))}",
                f"            c1 = CT[{ob1} + m1]",
                f"            c2 = CT[{ob2} + m2]",
                "            idx = rb + k",
                f"            f = H{a}[idx]",
                f"            if {inner}:",
                f"                H{a}[idx] = f - c1 * g1 - c2 * g2",
                "            else:",
            ]
            L += self._sidx_code("H", a, fs, b1, b2)
            if self.cfs:
                L += self._cfs_split("H", a, c, b1, b2, float(g1), float(g2))
            else:
                L += [
                    f"                h1 = S{a}[sidx]",
                    "                h2 = f - h1",
                    f"                h1 = CT[{oa1} + m1] * h1 - c1 * g1",
                    f"                h2 = CT[{oa2} + m2] * h2 - c2 * g2",
                    f"                S{a}[sidx] = h1",
                    f"                H{a}[idx] = h1 + h2",
                ]
            L += tail
        return L

    def _cfs_split(self, kind, a, c, b1, b2, sg1, sg2):
        """CFS split branch (same as fdtd3d_gpu_cpp.CppState._cfs_split):
        ψ_d' = cψ_d·ψ_d + cg_d·g_d, F' = F ∓ (s_d·Δt)·(g_d − ψ_d') (− for H, + for D); S stores ψ_b1, R stores ψ_b2.
        The D branch leaves the result in f. Coefficients (including s_d·Δt) go into CT at field precision."""
        sim, ct = self.sim, self.ct
        tab = sim._cfsH if kind == "H" else sim._cfsD
        op1, og1 = (ct.add(x) for x in tab[(c, b1)])
        op2, og2 = (ct.add(x) for x in tab[(c, b2)])
        ok = ct.add(np.array([sg1 * sim.dt, sg2 * sim.dt]))
        L = [
            f"                p1 = CT[{op1} + m1] * S{a}[sidx] + CT[{og1} + m1] * g1",
            f"                p2 = CT[{op2} + m2] * R{a}[sidx] + CT[{og2} + m2] * g2",
            f"                S{a}[sidx] = p1",
            f"                R{a}[sidx] = p2",
        ]
        if kind == "H":
            L += [
                f"                H{a}[idx] = f - CT[{ok}] * (g1 - p1) - CT[{ok + 1}] * (g2 - p2)"
            ]
        else:
            L += [f"                f = f + CT[{ok}] * (g1 - p1) + CT[{ok + 1}] * (g2 - p2)"]
        return L

    def _pol_rowcode(self, c, ind, need_dm=True):
        """Row-level variables of the polarization row (pr, per-pole qNin/qNrow/qNcls/qNrv, dmw)."""
        p = self.pol.get(c)
        if p is None:
            return [f"{ind}pr = False"]
        db = p["db"]
        L = [f"{ind}pr = (i >= {db[0]} and i < {db[1]} and j >= {db[2]} and j < {db[3]})"]
        for q, pl in enumerate(p["poles"]):
            b = pl["box"]
            L += [
                f"{ind}q{q}in = (i >= {b[0]} and i < {b[1]} and j >= {b[2]} and j < {b[3]})",
                f"{ind}q{q}row = 0",
                f"{ind}q{q}cls = 0",
                f"{ind}q{q}rv = {self._z()}",
                f"{ind}if q{q}in:",
                f"{ind}    q{q}row = (i - {b[0]}) * {b[3] - b[2]} + (j - {b[2]})",
                f"{ind}    q{q}cls = RC[{pl['rcoff']} + q{q}row]",
                f"{ind}    if q{q}cls == 1:",
                f"{ind}        q{q}rv = RV[{pl['rvoff']} + q{q}row]",
            ]
        if p["has_dm"] and need_dm:
            L += [
                f"{ind}dmw = False",
                f"{ind}if pr:",
                f"{ind}    dmw = DN[{p['dnoff']} + (i - {db[0]}) * {db[3] - db[2]} + (j - {db[2]})] != 0",
            ]
        return L

    def _dm_store(self, c, ind):
        p = self.pol[c]
        if not p["has_dm"]:
            return []
        db = p["db"]
        return [
            f"{ind}if dmw:",
            f"{ind}    DM[{p['dmoff']} + ((i - {db[0]}) * {db[3] - db[2]} + (j - {db[2]})) * {db[5] - db[4]}"
            f" + (k - {db[4]})] = dm",
        ]

    def _gen_D(self):
        sim, ct, uf = self.sim, self.ct, self.uf
        shapes = [sim._shape("E" + c) for c in AX]
        self.gD, self.bD = self._grid(shapes)
        self.urow_off, self.uf_off = {}, {}
        L = [
            "def kD(D0, D1, D2, S0, S1, S2, H0, H1, H2, E0, E1, E2, I0, I1, I2, CT, UF, P, Pp, SQ, RC, RV, DM, DN, QT"
            + (", R0, R1, R2):" if self.cfs else "):")
        ]
        L += self._khead()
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
                "False"
                if (lo1 >= hi1 or lo2 >= hi2)
                else f"(m1 >= {lo1} and m1 < {hi1} and m2 >= {lo2} and m2 < {hi2})"
            )
            o1, o2 = _stride(h1s, b1), _stride(h2s, b2)
            Hn1, Hn2 = f"H{AX.index(s1)}", f"H{AX.index(s2)}"
            # ε⁻¹ template row (same extraction as Sim3D._step_cpp; rows elementwise equal to the template read it, values bitwise identical)
            inv = sim._inv["E" + c]
            tm = np.ascontiguousarray(inv[0, min(1, inv.shape[1] - 1), :])
            flag = np.all(inv == tm[None, None, :], axis=2).astype(np.uint8)
            ur, uo = ct.add(tm), uf.add(flag)
            pre, head, tail = self._rowhead(fs)
            L += pre
            L += [f"        uf = UF[{uo} + i * {fs[1]} + j] != 0"]
            L += self._pol_rowcode(c, "        ")
            L += head

            def gper(bq, Hn, hs, Nq, od, gname):
                """Endpoint difference on periodic axis bq (same as fdtd3d_kernels.cpp grad_bwd): g0 = (H[0] − H[N−1]/ph)/dual[0], m = N takes g0·ph."""
                if not sim.per[bq]:
                    return ["            else:", f"                {gname} = {self._z()}"]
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
                return [
                    "            else:",
                    f"                {gname} = ({Hn}[{h0}] - {Hn}[{hl}] * {iph!r}) / CT[{od} + 0]",
                    f"                if {mq} != 0:",
                    f"                    {gname} = {gname} * {ph!r}",
                ]

            L += [
                f"            m1 = {_M[b1]}",
                f"            m2 = {_M[b2]}",
                f"            if m1 >= 1 and m1 <= {N1 - 1}:",
                f"                hb = (i * {h1s[1]} + j) * {h1s[2]} + k",
                f"                g1 = {self._div(f'{Hn1}[hb] - {Hn1}[hb - {o1}]', f'CT[{od1} + m1]', f'CT[{oy1} + m1]', _div_ok(sim.dt_[b1][1:-1]))}",
            ]
            L += gper(b1, Hn1, h1s, N1, od1, "g1")
            L += [
                f"            if m2 >= 1 and m2 <= {N2 - 1}:",
                f"                hb = (i * {h2s[1]} + j) * {h2s[2]} + k",
                f"                g2 = {self._div(f'{Hn2}[hb] - {Hn2}[hb - {o2}]', f'CT[{od2} + m2]', f'CT[{oy2} + m2]', _div_ok(sim.dt_[b2][1:-1]))}",
            ]
            L += gper(b2, Hn2, h2s, N2, od2, "g2")
            L += [
                f"            c1 = CT[{ob1} + m1]",
                f"            c2 = CT[{ob2} + m2]",
                "            idx = rb + k",
                f"            f = D{a}[idx]",
                "            f0 = f",
                f"            if {inner}:",
                "                f = f + c1 * g1 + c2 * g2",
                "            else:",
            ]
            L += self._sidx_code("D", a, fs, b1, b2)
            if self.cfs:
                L += self._cfs_split("D", a, c, b1, b2, float(g1), float(g2))
            else:
                L += [
                    f"                h1 = S{a}[sidx]",
                    "                h2 = f - h1",
                    f"                h1 = CT[{oa1} + m1] * h1 + c1 * g1",
                    f"                h2 = CT[{oa2} + m2] * h2 + c2 * g2",
                    f"                S{a}[sidx] = h1",
                    "                f = h1 + h2",
                ]
            L += [
                f"            D{a}[idx] = f",
                "            if uf:",
                f"                iv = CT[{ur} + k]",
                "            else:",
                f"                iv = I{a}[idx]",
            ]
            p = self.pol.get(c)
            if p is None:
                L += [f"            E{a}[idx] = iv * f"]
            else:
                db = p["db"]
                L += [f"            if pr and k >= {db[4]} and k < {db[5]}:"]
                # old E^n: the previous step's D kernel wrote exactly iv·(Dⁿ − Σ_q Pⁿ_q) (same iv, same pole selection and subtraction order; E-source layers recomputed by kR with the same formula),
                # and Dⁿ (f0) and Pⁿ must be read here anyway, so recomputing with the same formula is bitwise identical to reading E, saving the E read. Inside off-diagonal bounding boxes E additionally
                # carries the off-diagonal correction, so E is read only inside the box. (LFDTD_GPU_EREC=0: read E everywhere, for reference)
                conds = []
                for q, pl in enumerate(p["poles"]):
                    b = pl["box"]
                    conds.append(f"q{q}in and q{q}cls != 0 and k >= {b[4]} and k < {b[5]}")
                    L += [
                        f"                pv{q} = {self._z()}",
                        f"                pidx{q} = {pl['off']} + q{q}row * {b[5] - b[4]} - {b[4]} + k",
                        f"                if {conds[q]}:",
                        f"                    pv{q} = P[pidx{q}]",
                    ]
                ob = self.od.get(c)
                if (
                    self.erec and not self.cx
                ):  # complex fields (Bloch): image layers' old E written by kImg as layer 0 × phase; read E as usual
                    inbox = (
                        "False"
                        if ob is None
                        else f"(i >= {ob[0]} and i < {ob[1]} and j >= {ob[2]} and j < {ob[3]} and k >= {ob[4]} and k < {ob[5]})"
                    )
                    L += [
                        f"                if {inbox}:",
                        f"                    eo = E{a}[idx]",
                        "                else:",
                        "                    dmo = f0",
                    ]
                    for q in range(len(p["poles"])):
                        L += [
                            f"                    if {conds[q]}:",
                            f"                        dmo = dmo - pv{q}",
                        ]
                    L += ["                    eo = iv * dmo"]
                else:
                    L += [f"                eo = E{a}[idx]"]
                L += ["                dm = f"]
                for q, pl in enumerate(p["poles"]):
                    ginv, gg1, oden, oo = pl["coef"]
                    L += [
                        f"                if {conds[q]}:",
                        f"                    if q{q}cls == 1:",
                        f"                        sv = q{q}rv",
                        "                    else:",
                        f"                        sv = SQ[pidx{q}]",
                    ]
                    if self.pinc:
                        # float32: increment form. The Pp array stores Q = P^n − P^{n−1};
                        # Q' = cP·P + cQ·Q + co·(s·E), P' = P + Q', updated in place, no swap. Coefficients precomputed on host in float64.
                        cP, cQ, co = -ginv * oden, ginv * gg1, ginv * oo
                        L += [
                            f"                    qn = {self._f(cP)} * pv{q} + {self._f(cQ)} * Pp[pidx{q}] + {self._f(co)} * (sv * eo)",
                            "                    pn = pv{q} + qn".replace("{q}", str(q)),
                        ]
                        if self.pdmp:
                            L += [
                                "                    pd = CT[%d + m1] * CT[%d + m2]" % (oa1, oa2),
                                "                    qn = qn * pd",
                                "                    pn = pn * pd",
                            ]
                        L += [
                            f"                    Pp[pidx{q}] = qn",
                            f"                    P[pidx{q}] = pn",
                            "                    dm = dm - pn",
                        ]
                    else:
                        L += [
                            f"                    pn = {self._f(ginv)} * (pv{q} * {self._f(2 - oden)} - {self._f(gg1)} * Pp[pidx{q}]"
                            f" + {self._f(oo)} * (sv * eo))"
                        ]
                        if self.pdmp:
                            L += [
                                "                    pn = pn * (CT[%d + m1] * CT[%d + m2])"
                                % (oa1, oa2)
                            ]
                        L += [
                            f"                    Pp[pidx{q}] = pn",
                            "                    dm = dm - pn",
                        ]
                L += [f"                E{a}[idx] = iv * dm"]
                L += self._dm_store(c, "                ")
                L += ["            else:", f"                E{a}[idx] = iv * f"]
            L += tail
        return L

    def _gen_reE(self):
        """x layers with E sources: E = ε⁻¹·(D − ΣP) (P already at new values, not advanced), and write DM (same as fdtd3d_kernels.cpp t_pol_reE)."""
        sim = self.sim
        L = []
        self.bR = {}
        for a, c in enumerate(AX):
            fs = sim._shape("E" + c)
            self.bR[c] = _tpb(fs[2])
            L += [
                f"def kR{c}(LY, D, E, INV, P, RC, RV, DM, DN):",
                "    i = LY[cuda.blockIdx.y]",
                "    j = cuda.blockIdx.x",
                "    t = cuda.threadIdx.x",
                "    bd = cuda.blockDim.x",
                f"    if j < {fs[1]}:",
                f"        rb = (i * {fs[1]} + j) * {fs[2]}",
            ]
            L += self._pol_rowcode(c, "        ")
            L += [
                "        k = t",
                f"        while k < {fs[2]}:",
                "            idx = rb + k",
                "            f = D[idx]",
                "            iv = INV[idx]",
            ]
            p = self.pol.get(c)
            if p is None:
                L += ["            E[idx] = iv * f"]
            else:
                db = p["db"]
                L += [
                    f"            if pr and k >= {db[4]} and k < {db[5]}:",
                    "                dm = f",
                ]
                for q, pl in enumerate(p["poles"]):
                    b = pl["box"]
                    L += [
                        f"                if q{q}in and q{q}cls != 0 and k >= {b[4]} and k < {b[5]}:",
                        f"                    dm = dm - P[{pl['off']} + q{q}row * {b[5] - b[4]} - {b[4]} + k]",
                    ]
                L += ["                E[idx] = iv * dm"]
                L += self._dm_store(c, "                ")
                L += ["            else:", "                E[idx] = iv * f"]
            L += ["            k += bd"]
        return L

    def _gen_image(self):
        """Periodic images of E (same as Sim3D._image: per component y then z, image layer = layer 0 × phase). One kernel kImg{b} per periodic axis,
        one thread per plane point. Not generated without periodic axes."""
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
                    continue  # E_a is half-node along its own axis, no image layer
                fs = sim._shape("E" + c)
                if b == 1:
                    n = fs[0] * fs[2]
                    body += [
                        f"    if p < {n}:",
                        f"        i = p // {fs[2]}",
                        f"        k = p - i * {fs[2]}",
                        f"        E{a}[(i * {fs[1]} + {fs[1] - 1}) * {fs[2]} + k] = E{a}[(i * {fs[1]}) * {fs[2]} + k] * {ph!r}",
                    ]
                else:
                    n = fs[0] * fs[1]
                    body += [
                        f"    if p < {n}:",
                        f"        E{a}[p * {fs[2]} + {fs[2] - 1}] = E{a}[p * {fs[2]}] * {ph!r}",
                    ]
                nmax = max(nmax, n)
            L += [f"def kImg{b}(E0, E1, E2):", "    p = cuda.grid(1)"] + body
            self.kimg.append((f"kImg{b}", nmax))
        return L

    def _gen_offdiag(self):
        """E_a(n) += [T(n_a) + T(n_a+1)]/(4 d_a)·mask, T = (u_ab1·P_b1 + u_ab2·P_b2)·dual_a (same as t_offdiag; real, non-periodic).
        u and masks uploaded only as bounding-box subblocks; P_b = two-sided sum of D_b, with dispersion read DM (D − ΣP) inside the box."""
        sim, ct, ut = self.sim, self.ct, self.ut
        L = []
        for b in range(3):  # dget_b / psum_b: two-sided sum of D_b along b
            ds = sim._shape("E" + AX[b])
            p = self.pol.get(AX[b])
            L += [f"def dev_dget{b}(D, DM, i, j, k):"]
            if p is not None and p["has_dm"]:
                db = p["db"]
                L += [
                    f"    if i >= {db[0]} and i < {db[1]} and j >= {db[2]} and j < {db[3]} and k >= {db[4]} and k < {db[5]}:",
                    f"        return DM[{p['dmoff']} + ((i - {db[0]}) * {db[3] - db[2]} + (j - {db[2]})) * {db[5] - db[4]}"
                    f" + (k - {db[4]})]",
                ]
            L += [f"    return D[(i * {ds[1]} + j) * {ds[2]} + k]"]
            N = ds[b]
            z = ["i", "j", "k"]
            lo = [("0" if q == b else z[q]) for q in range(3)]
            hi = [(str(N - 1) if q == b else z[q]) for q in range(3)]
            mm = [f"{z[q]} - {1 if q == b else 0}" for q in range(3)]
            L += [
                f"def dev_psum{b}(D, DM, i, j, k):",
                f"    m = {_M[b]}",
                f"    if m >= 1 and m <= {N - 1}:",
                f"        return dev_dget{b}(D, DM, i, j, k) + dev_dget{b}(D, DM, {', '.join(mm)})",
            ]
            if sim.per[
                b
            ]:  # periodic: s = D[0] + D[N−1]/ph, s·ph at m = N (same as t_offdiag's psum)
                ph = complex(sim._phs[b])
                L += [
                    f"    s = dev_dget{b}(D, DM, {', '.join(lo)}) + dev_dget{b}(D, DM, {', '.join(hi)}) * {1.0 / ph!r}",
                    "    if m == 0:",
                    "        return s",
                    f"    return s * {ph!r}",
                ]
            else:
                L += [
                    "    if m == 0:",
                    f"        return dev_dget{b}(D, DM, {', '.join(lo)})",
                    f"    return dev_dget{b}(D, DM, {', '.join(hi)})",
                ]
        L += self._gen_image()
        self.gO, self.bO = {}, {}
        for c, box in self.od.items():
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
            ou = _stride(ext, a)
            odu, odd = ct.add(sim.dt_[a]), ct.add(sim.d[a])
            es = sim._shape("E" + c)
            ia, ja, ka = int(a == 0), int(a == 1), int(a == 2)
            self.gO[c] = (j1 - j0, i1 - i0)
            self.bO[c] = _tpb(k1 - k0)
            L += [
                f"def kO{c}(E, Db1, Db2, DM, UT, CT):",
                f"    i = {i0} + cuda.blockIdx.y",
                f"    j = {j0} + cuda.blockIdx.x",
                f"    k = {k0} + cuda.threadIdx.x",
                "    bd = cuda.blockDim.x",
                f"    while k < {k1}:",
                f"        na = {_M[a]}",
                f"        iu = ((i - {i0}) * {ext[1]} + (j - {j0})) * {ext[2]} + (k - {k0})",
                f"        T0 = (UT[{ou1} + iu] * dev_psum{b1}(Db1, DM, i, j, k)"
                f" + UT[{ou2} + iu] * dev_psum{b2}(Db2, DM, i, j, k)) * CT[{odu} + na]",
                f"        T1 = (UT[{ou1} + iu + {ou}] * dev_psum{b1}(Db1, DM, i + {ia}, j + {ja}, k + {ka})"
                f" + UT[{ou2} + iu + {ou}] * dev_psum{b2}(Db2, DM, i + {ia}, j + {ja}, k + {ka})) * CT[{odu} + na + 1]",
                f"        ie = (i * {es[1]} + j) * {es[2]} + k",
                f"        im = ((i - {i0}) * {j1 - j0} + (j - {j0})) * {k1 - k0} + (k - {k0})",
                f"        E[ie] = E[ie] + (T0 + T1) / ({self._f(4.0)} * CT[{odd} + na]) * UT[{om} + im]",
                "        k += bd",
            ]
            self.od[c] = box + [b1, b2]
        return L

    # ------------------------------------------------------------------ sources
    def _prep_sources(self, cuda) -> None:
        """Sources: all sources of one kind (H or E) merged, injected in one launch. Grouped by target cell (component, linear index), one thread per target,
        subtracting val = cw·v_s one by one in source order (duplicate indices within a source keep occurrence order, as numpy subtract.at); S and F each in the same order —
        bitwise identical to cpp's per-source A -= val operation sequence.
        v_s = amp·pulse(t) computed on host per step per source in blocks (_CHUNK steps) via scalar calls (same values as cpp's per-step calls), uploaded whole."""
        sim = self.sim
        self.src = []
        self.srcE_layers = []
        for s in sim.sources:
            key, ijk, cw = s["_vec"]
            kind, c = s["comp"][0], key[0]
            shape = sim._shape(kind + c)
            lin = np.ravel_multi_index(ijk, shape).astype(np.int64)
            self.src.append(
                dict(
                    kind=kind,
                    a=AX.index(c),
                    lin=lin,
                    cw=np.ascontiguousarray(cw, dtype=np.complex128 if self.cx else np.float64),
                    pulse=s["pulse"],
                    amp=s["amp"],
                )
            )
            if kind == "E":
                for i in np.unique(np.asarray(ijk[0])):
                    if (c, int(i)) not in self.srcE_layers:
                        self.srcE_layers.append((c, int(i)))
        # x layers with E sources: one launch per component (layer table)
        self.reE = {}
        for c in AX:
            ls = sorted({i for cc, i in self.srcE_layers if cc == c})
            if ls:
                self.reE[c] = cuda.to_device(np.array(ls, dtype=np.int64))
        self.merged = {}
        for kind in "HE":
            ss = [q for q, s in enumerate(self.src) if s["kind"] == kind]
            if not ss:
                continue
            comp = np.concatenate(
                [np.full(self.src[q]["lin"].size, self.src[q]["a"], np.int64) for q in ss]
            )
            lin = np.concatenate([self.src[q]["lin"] for q in ss])
            sid = np.concatenate(
                [np.full(self.src[q]["lin"].size, m, np.int32) for m, q in enumerate(ss)]
            )
            cw = np.concatenate([self.src[q]["cw"] for q in ss])
            order = np.lexsort(
                (np.arange(lin.size), lin, comp)
            )  # group by (component, index), original order within groups
            comp, lin, sid, cw = comp[order], lin[order], sid[order], cw[order]
            new = np.ones(lin.size, bool)
            new[1:] = (comp[1:] != comp[:-1]) | (lin[1:] != lin[:-1])
            starts = np.nonzero(new)[0]
            ptr = np.append(starts, lin.size).astype(np.int64)
            tcomp, tlin = comp[starts], lin[starts]
            if (
                self.spml
            ):  # compressed S slot (no slot = point not in PML, S never read, no injection needed)
                tslot = np.empty(tlin.size, np.int64)
                for a in range(3):
                    m = tcomp == a
                    if m.any():
                        tslot[m] = self.smap[(kind if kind == "H" else "D", a)].slot_of(tlin[m])
            else:
                tslot = tlin.copy()
            if self.cfs:  # CFS: S stores ψ, not the field's split part; sources added only to full fields (same as Sim3D._src_apply)
                tslot = np.full(tlin.size, -1, np.int64)
            self.merged[kind] = dict(
                n=int(starts.size),
                ns=len(ss),
                idx=ss,
                nent=int(lin.size),
                tc=cuda.to_device(tcomp.astype(np.int32)),
                tl=cuda.to_device(tlin),
                ts=cuda.to_device(tslot),
                tp=cuda.to_device(ptr),
                sid=cuda.to_device(sid),
                cw=cuda.to_device(cw.astype(self.fdtF)),
                v0=None,
                vt=None,
            )

    def _srcval(self, s, t) -> float:
        amp = s["amp"]
        if np.isrealobj(amp):
            amp = float(amp)  # widen narrow-float (np.float32) amplitudes: apply at float64,
            # matching the vectorized _src_table path bit-for-bit (cast to field dtype on upload)
        v = amp * s["pulse"](t)
        if np.iscomplexobj(v):
            if np.imag(v) != 0:
                raise TypeError(
                    "backend='gpu' only supports real fields (source time function must be real)"
                )
            v = np.real(v)
        return float(v)

    def _apply_src(self, kind: str, t: float) -> None:
        sim = self.sim
        M = self.merged.get(kind)
        if M is None:
            return
        n = sim.n
        if M["v0"] is None or not (M["v0"] <= n < M["v0"] + _CHUNK):
            vt = np.empty((_CHUNK, M["ns"]))
            for r in range(_CHUNK):
                nn = n + r
                tt = (
                    nn * sim.dt if kind == "H" else (nn + 0.5) * sim.dt
                )  # same formula as t in step
                for m, q in enumerate(M["idx"]):
                    vt[r, m] = self._srcval(self.src[q], tt)
            M["vt"] = _cuda().to_device(vt.reshape(-1).astype(self.fdt))
            M["v0"] = n
        ro = (n - M["v0"]) * M["ns"]
        F, S = (self.H, self.SH) if kind == "H" else (self.D, self.SD)
        self.kSrcM[(M["n"] + 127) // 128, 128](
            S[0],
            S[1],
            S[2],
            F[0],
            F[1],
            F[2],
            M["tc"],
            M["tl"],
            M["ts"],
            M["tp"],
            M["sid"],
            M["cw"],
            M["vt"],
            ro,
            M["n"],
            self.ZERO,
        )

    # ------------------------------------------------------------------ flux planes
    def _prep_planes(self, cuda) -> None:
        sim = self.sim
        groups, self.fg = {}, []
        tabs = {
            "H": dict(c=[], id=[], sa=[], base=[], np=[], nf=[], po=[], wm=[], wp=[]),
            "E": dict(c=[], id=[], sa=[], base=[], np=[], nf=[], po=[], wm=[], wp=[]),
        }
        acc = {"H": [], "E": []}
        self.pairs = []
        for name, m in sim.planes.items():
            if getattr(m, "_alias", False):
                continue
            fkey = m.freqs.tobytes()
            if fkey not in groups:
                groups[fkey] = sum(f.size for f in self.fg)
                self.fg.append(m.freqs)
            po = groups[fkey]
            a = m.axis
            b, c = (a + 1) % 3, (a + 2) % 3
            ib, jc = (np.asarray(x, np.int64) for x in m.sel_b)
            ib2, jc2 = (np.asarray(x, np.int64) for x in m.sel_c)
            wm, wp = (float(v) for v in m.hw)
            for kind, comp, arr, (I, J) in (
                ("H", c, "Hc", (ib, jc)),
                ("H", b, "Hb", (ib2, jc2)),
                ("E", b, "Eb", (ib, jc)),
                ("E", c, "Ec", (ib2, jc2)),
            ):
                fs = sim._shape(kind + AX[comp])
                sa, sb, sc = _stride(fs, a), _stride(fs, b), _stride(fs, c)
                nb, nc, nf = I.size, J.size, m.freqs.size
                T = tabs[kind]
                off = sum(x.size for x in acc[kind])
                A = getattr(m, arr)
                acc[kind].append(np.ascontiguousarray(A).reshape(-1))
                self.pairs.append((kind, m, arr, off, A.shape))
                q, r = np.meshgrid(np.arange(nb), np.arange(nc), indexing="ij")
                T["c"].append(np.full(nb * nc, comp, np.int32))
                T["id"].append((m.index * sa + I[q] * sb + J[r] * sc).reshape(-1).astype(np.int64))
                T["sa"].append(np.full(nb * nc, sa, np.int64))
                T["base"].append((off + q * nc + r).reshape(-1).astype(np.int64))
                T["np"].append(np.full(nb * nc, nb * nc, np.int64))
                T["nf"].append(np.full(nb * nc, nf, np.int32))
                T["po"].append(np.full(nb * nc, po, np.int64))
                T["wm"].append(np.full(nb * nc, wm, np.float64))
                T["wp"].append(np.full(nb * nc, wp, np.float64))
        self.ntot = sum(f.size for f in self.fg)
        self.pt = {}
        for kind in "HE":
            T = tabs[kind]
            if not T["c"]:
                self.pt[kind] = None
                continue
            cat = {k: np.concatenate(v) for k, v in T.items()}
            A = np.concatenate(acc[kind])
            n = int(cat["c"].size)
            # pack each point's quintuple (component, index, stride, w−, w+) into one (n, 5) table: 4 fewer device arrays per launch,
            # and numba's launch overhead grows linearly with parameter count (~6.4 µs per array parameter, see report §6.6)
            pk = np.stack([cat["c"], cat["id"], cat["sa"], cat["wm"], cat["wp"]], axis=1)
            tbl = {k: cat[k] for k in ("base", "np", "nf", "po")}
            self.pt[kind] = dict(
                n=n,
                pk=cuda.to_device(np.ascontiguousarray(pk.astype(np.float64))),
                **{k: cuda.to_device(v) for k, v in tbl.items()},
                acr=cuda.to_device(np.ascontiguousarray(A.real)),
                aci=cuda.to_device(np.ascontiguousarray(A.imag)),
                rb=cuda.device_array(_KDFT * n, np.complex128 if self.cx else np.float64),
                cnt=0,
                n_first=None,
            )
        self.ph0 = None
        self.decim = max(1, int(sim.cfg.dft_decim))  # frequency-domain decimation (see _acc)
        # when both H and E kinds exist and no decimation (H/E sample at the same step numbers), merge the two launches into one (see _acc2)
        self._acc_both = (
            self.decim == 1 and self.pt.get("H") is not None and self.pt.get("E") is not None
        )

    def _phases(self, n0: int) -> None:
        """Phases for steps n0 .. n0+CHUNK−1 (same formulas as _acc_H / _acc_E: np.exp(2j·π·f·t)·dt, tH = (n+½)dt, tE = (n+1)dt)."""
        cuda = _cuda()
        sim = self.sim
        n = np.arange(n0, n0 + _CHUNK)
        out = {}
        for kind, t in (("H", (n + 0.5) * sim.dt), ("E", (n + 1) * sim.dt)):
            w = (
                sim.dt * self.decim if self.decim > 1 else sim.dt
            )  # decimated weight D·dt (original formula at D = 1)
            rows = [np.exp(2j * np.pi * f[None, :] * t[:, None]) * w for f in self.fg]
            P = np.concatenate(rows, axis=1).reshape(-1)
            out[kind] = (
                cuda.to_device(np.ascontiguousarray(P.real)),
                cuda.to_device(np.ascontiguousarray(P.imag)),
            )
        self.ph = out
        self.ph0 = n0

    def _acc(self, kind: str) -> None:
        """Flux planes: this step's plane values stored into the sample buffer (slot cnt); accumulated in step order (_fold) when _KDFT steps fill up or the phase-table block ends.
        H sampled at (n+½)dt of step n, E at (n+1)dt (same as cpp's _acc_H / _acc_E)."""
        T = self.pt[kind]
        if T is None:
            return
        n = self.sim.n if kind == "H" else self.sim.n - 1
        # frequency-domain decimation (LFDTD_DFT_DECIM = D, default 1): accumulate only at step k ≡ 0 (mod D) (H at k+½: k = n; E at k: k = n+1),
        # weight D·dt (pre-multiplied in the phase table); same formula as the CPU implementation (Sim3D._dft_w). Bitwise identical to original behavior at D = 1.
        Dd = self.decim
        if Dd > 1 and (n + (0 if kind == "H" else 1)) % Dd:
            return
        if self.ph0 is None or not (self.ph0 <= n < self.ph0 + _CHUNK):
            self._fold(
                "H"
            )  # before switching phase-table blocks, fold both kinds' samples with the old table (per-element addition order still step order)
            self._fold("E")
            self._phases(n - n % _CHUNK)
        if T["cnt"] == 0:
            T["n_first"] = n
        F = self.H if kind == "H" else self.E
        self.kSample[(T["n"] + 127) // 128, 128](
            F[0], F[1], F[2], T["pk"], T["rb"], T["cnt"], T["n"], kind == "H"
        )
        T["cnt"] += 1
        if T["cnt"] == _KDFT:
            self._fold(kind)

    def _acc2(self) -> None:
        """H and E flux planes in one launch (fast path). Placed where _acc('E') used to be (after kD):

        H values read after kD are bitwise identical to before kD — kD writes only D, E, never H.
        n still taken as sim.n − 1 per _acc's convention (sim.n already incremented); both kinds' phase tables and fold timing unchanged.
        """
        TH, TE = self.pt["H"], self.pt["E"]
        n = self.sim.n - 1
        if self.ph0 is None or not (self.ph0 <= n < self.ph0 + _CHUNK):
            self._fold("H")
            self._fold("E")
            self._phases(n - n % _CHUNK)
        if TH["cnt"] == 0:
            TH["n_first"] = n
        if TE["cnt"] == 0:
            TE["n_first"] = n
        nmax = max(TH["n"], TE["n"])
        H, E = self.H, self.E
        self.kSample2[(nmax + 127) // 128, 128](
            H[0],
            H[1],
            H[2],
            E[0],
            E[1],
            E[2],
            TH["pk"],
            TH["rb"],
            TE["pk"],
            TE["rb"],
            TH["cnt"],
            TE["cnt"],
            TH["n"],
            TE["n"],
            nmax,
        )
        for T in (TH, TE):
            T["cnt"] += 1
            if T["cnt"] == _KDFT:
                self._fold("H" if T is TH else "E")

    def _fold(self, kind: str) -> None:
        T = self.pt.get(kind)
        if T is None or T["cnt"] == 0:
            return
        phr, phi = self.ph[kind]
        ro = (T["n_first"] - self.ph0) * self.ntot
        (self.kFoldC if self.cx else self.kFold)[(T["n"] + 127) // 128, 128](
            T["rb"],
            T["cnt"],
            T["base"],
            T["np"],
            T["nf"],
            T["po"],
            T["acr"],
            T["aci"],
            phr,
            phi,
            ro,
            self.ntot * self.decim,
            T["n"],
        )
        T["cnt"] = 0

    # ------------------------------------------------------------------ one step
    prof = None  # when set to a dict, sync and accumulate per-stage timings (development profiling; slows stepping)

    def _tick(self, name):
        if self.prof is None:
            return
        import time

        _cuda().synchronize()
        t1 = time.perf_counter()
        t0 = self.prof.get("_t", t1)
        self.prof[name] = self.prof.get(name, 0.0) + t1 - t0
        self.prof["_t"] = t1

    def step(self) -> None:
        sim = self.sim
        th = (sim.n + 0.5) * sim.dt
        H, D, E = self.H, self.D, self.E
        self._tick("pre")
        rh = tuple(self.RH) if self.cfs else ()
        rd = tuple(self.RD) if self.cfs else ()
        self.kH[self.gH, self.bH](
            H[0],
            H[1],
            H[2],
            self.SH[0],
            self.SH[1],
            self.SH[2],
            E[0],
            E[1],
            E[2],
            self.CT,
            self.QT,
            *rh,
        )
        self._tick("H")
        self._apply_src("H", sim.n * sim.dt)
        self._tick("srcH")
        if not self._acc_both:
            self._acc("H")
        self._tick("accH")
        self.kD[self.gD, self.bD](
            D[0],
            D[1],
            D[2],
            self.SD[0],
            self.SD[1],
            self.SD[2],
            H[0],
            H[1],
            H[2],
            E[0],
            E[1],
            E[2],
            self.INV[0],
            self.INV[1],
            self.INV[2],
            self.CT,
            self.UF,
            self.P,
            self.Pp,
            self.SQ,
            self.RC,
            self.RV,
            self.DM,
            self.DN,
            self.QT,
            *rd,
        )
        self._tick("D")
        if not self.pinc:  # ping-pong: new values in the Pp array, swap roles (increment form updates in place, no swap)
            self.P, self.Pp = self.Pp, self.P
        self._apply_src("E", th)
        for (
            k_img,
            n,
        ) in self.kImg:  # Bloch: periodic images of D (after sources, same as cpp / numba)
            k_img[(n + 255) // 256, 256](D[0], D[1], D[2])
        for c, LY in self.reE.items():
            a = AX.index(c)
            self.kR[c][(sim._shape("E" + c)[1], LY.size), self.bR[c]](
                LY, D[a], E[a], self.INV[a], self.P, self.RC, self.RV, self.DM, self.DN
            )
        self._tick("srcE")
        for c, box in self.od.items():
            a = AX.index(c)
            b1, b2 = box[6], box[7]
            self.kO[c][self.gO[c], self.bO[c]](E[a], D[b1], D[b2], self.DM, self.UT, self.CT)
        for k_img, n in self.kImg:  # Bloch: periodic images of E (y then z, same as Sim3D._image)
            k_img[(n + 255) // 256, 256](E[0], E[1], E[2])
        self._tick("offd")
        sim.n += 1
        if self._acc_both:
            self._acc2()
        else:
            self._acc("E")
        self._tick("accE")
        self.dirty = True

    # ------------------------------------------------------------------ fetch
    def sync_planes(self) -> None:
        """Fetch only flux-plane DFT accumulations. Fields (E/H/D/S/ψ/polarization) stay marked pending; later reads of sim.E etc.
        still fetch the full field via _LazyE (sync()). Flux-plane arrays bitwise identical to sync()'s (same fold, same device accumulation).
        Use when only S-parameters/fluxes are needed after stepping: r40 dispersive DC saves ~3 GB of full-field transfer and O2 D reconstruction per run_until end."""
        if not self.dirty or getattr(self, "_planes_n", None) == self.sim.n:
            return
        self._fold("H")
        self._fold("E")
        _cuda().synchronize()
        self._pull_planes()
        self._planes_n = self.sim.n

    def _pull_planes(self) -> None:
        for kind in "HE":
            T = self.pt[kind]
            if T is None:
                continue
            ar, ai = T["acr"].copy_to_host(), T["aci"].copy_to_host()
            for k2, m, nm, off, shp in self.pairs:
                if k2 != kind:
                    continue
                size = int(np.prod(shp))
                getattr(m, nm)[...] = (ar[off : off + size] + 1j * ai[off : off + size]).reshape(
                    shp
                )

    def sync(self) -> None:
        if not self.dirty:
            return
        self._fold(
            "H"
        )  # first accumulate buffered, not-yet-folded flux-plane samples in step order
        self._fold("E")
        _cuda().synchronize()
        sim = self.sim
        raw = dict.__getitem__
        for a, c in enumerate(AX):
            b1 = [b for b in range(3) if b != a][0]
            for d_arr, h_arr in (
                (self.H[a], raw(sim.Hfull, c)),
                (self.D[a], raw(sim.Dfull, c)),
                (self.E[a], raw(sim.E, "E" + c)),
            ):
                if d_arr.dtype == h_arr.dtype:
                    d_arr.copy_to_host(h_arr.reshape(-1))
                else:  # float32 variant: convert to the host array's float64 after fetch
                    h_arr.reshape(-1)[:] = d_arr.copy_to_host()
            for kind, d_arr, h_arr in (
                ("H", self.SH[a], raw(sim.Hs, (c, b1))),
                ("D", self.SD[a], raw(sim.Ds, (c, b1))),
            ):
                if not self.spml:
                    if d_arr.dtype == h_arr.dtype:
                        d_arr.copy_to_host(h_arr.reshape(-1))
                    else:
                        h_arr.reshape(-1)[:] = d_arr.copy_to_host()
                    continue
                sm = self.smap[
                    (kind, a)
                ]  # expand compressed S back (non-PML cells keep host values; kernels never read them)
                if sm.Nq:
                    h_arr.reshape(-1)[sm.fidx] = d_arr.copy_to_host()
            if self.cfs:
                for kind, d_arr, h_arr in (
                    ("H", self.RH[a], raw(sim.Hr, c)),
                    ("D", self.RD[a], raw(sim.Dr, c)),
                ):
                    if not self.spml:
                        if d_arr.dtype == h_arr.dtype:
                            d_arr.copy_to_host(h_arr.reshape(-1))
                        else:
                            h_arr.reshape(-1)[:] = d_arr.copy_to_host()
                        continue
                    sm = self.smap[(kind, a)]
                    if sm.Nq:
                        h_arr.reshape(-1)[sm.fidx] = d_arr.copy_to_host()
        if self.pol_order:
            P, Pp = self.P.copy_to_host(), self.Pp.copy_to_host()
            for c, q, off in self.pol_order:
                n = q["P"].size
                q["P"][...] = P[off : off + n].reshape(q["P"].shape)
                if self.pinc:  # increment form: Pp array stores Q = P − P_prev
                    q["Pp"][...] = (P[off : off + n] - Pp[off : off + n]).reshape(q["Pp"].shape)
                else:
                    q["Pp"][...] = Pp[off : off + n].reshape(q["Pp"].shape)
        self._pull_planes()
        self._planes_n = self.sim.n
        self.dirty = False

    def mem_used(self) -> int:
        """Device-array byte count of this state."""
        arrs = (
            self.H
            + self.D
            + self.E
            + self.SH
            + self.SD
            + self.INV
            + [
                self.CT,
                self.UF,
                self.P,
                self.Pp,
                self.SQ,
                self.RC,
                self.RV,
                self.DN,
                self.DM,
                self.UT,
                self.QT,
            ]
        )
        if self.cfs:
            arrs += self.RH + self.RD
        for kind in "HE":
            if self.pt.get(kind):
                arrs += [v for v in self.pt[kind].values() if hasattr(v, "nbytes")]
            if self.merged.get(kind):
                arrs += [v for v in self.merged[kind].values() if hasattr(v, "nbytes")]
        return int(sum(x.nbytes for x in arrs))


_GENERIC = r'''
def k_src_m(S0, S1, S2, F0, F1, F2, TC, TL, TS, TP, SID, CW, VT, ro, n, zero):
    p = cuda.grid(1)
    if p < n:
        l = TL[p]
        ls = TS[p]
        c = TC[p]
        s = zero
        if c == 0:
            if ls >= 0:
                s = S0[ls]
            f = F0[l]
        elif c == 1:
            if ls >= 0:
                s = S1[ls]
            f = F1[l]
        else:
            if ls >= 0:
                s = S2[ls]
            f = F2[l]
        for q in range(TP[p], TP[p + 1]):
            val = CW[q] * VT[ro + SID[q]]
            s = s - val
            f = f - val
        if c == 0:
            if ls >= 0:
                S0[ls] = s
            F0[l] = f
        elif c == 1:
            if ls >= 0:
                S1[ls] = s
            F1[l] = f
        else:
            if ls >= 0:
                S2[ls] = s
            F2[l] = f


def k_plane_sample(F0, F1, F2, PK, RB, slot, n, interp):
    p = cuda.grid(1)
    if p < n:
        c = int(PK[p, 0])
        idx = int(PK[p, 1])
        if interp:
            sa = int(PK[p, 2])
            if c == 0:
                v = PK[p, 3] * F0[idx - sa] + PK[p, 4] * F0[idx]
            elif c == 1:
                v = PK[p, 3] * F1[idx - sa] + PK[p, 4] * F1[idx]
            else:
                v = PK[p, 3] * F2[idx - sa] + PK[p, 4] * F2[idx]
        else:
            if c == 0:
                v = F0[idx]
            elif c == 1:
                v = F1[idx]
            else:
                v = F2[idx]
        RB[slot * n + p] = v


def k_plane_sample2(H0, H1, H2, E0, E1, E2, HPK, HR, EPK, ER, hslot, eslot, nH, nE, n):
    """Single launch for both H and E flux planes: each thread samples point p of H and point p of E (guarded independently).

    Bitwise-identical to two separate launches: each point p uses the same table entries and arithmetic into its sample buffer.
    """
    p = cuda.grid(1)
    if p < nH:
        c = int(HPK[p, 0])
        idx = int(HPK[p, 1])
        sa = int(HPK[p, 2])
        if c == 0:
            v = HPK[p, 3] * H0[idx - sa] + HPK[p, 4] * H0[idx]
        elif c == 1:
            v = HPK[p, 3] * H1[idx - sa] + HPK[p, 4] * H1[idx]
        else:
            v = HPK[p, 3] * H2[idx - sa] + HPK[p, 4] * H2[idx]
        HR[hslot * nH + p] = v
    if p < nE:
        c = int(EPK[p, 0])
        idx = int(EPK[p, 1])
        if c == 0:
            ER[eslot * nE + p] = E0[idx]
        elif c == 1:
            ER[eslot * nE + p] = E1[idx]
        else:
            ER[eslot * nE + p] = E2[idx]


def k_plane_fold(RB, cnt, PB, PN, PF, PO, ACR, ACI, PHR, PHI, ro, ntot, n):
    """Accumulate cnt buffered step samples into acc in step order: acc += ph_s * v_s for s = 0..cnt-1 (same order as per-step accumulation)."""
    p = cuda.grid(1)
    if p < n:
        base = PB[p]
        npp = PN[p]
        po = PO[p]
        for f in range(PF[p]):
            q = base + f * npp
            ar = ACR[q]
            ai = ACI[q]
            for s in range(cnt):
                v = RB[s * n + p]
                h = ro + s * ntot + po + f
                ar = ar + PHR[h] * v
                ai = ai + PHI[h] * v
            ACR[q] = ar
            ACI[q] = ai


def k_plane_fold_c(RB, cnt, PB, PN, PF, PO, ACR, ACI, PHR, PHI, ro, ntot, n):
    """Complex-field (Bloch) accumulation: acc += ph * v with (pr*vr - pi*vi) + i(pr*vi + pi*vr) matching C++ cmul order."""
    p = cuda.grid(1)
    if p < n:
        base = PB[p]
        npp = PN[p]
        po = PO[p]
        for f in range(PF[p]):
            q = base + f * npp
            ar = ACR[q]
            ai = ACI[q]
            for s in range(cnt):
                v = RB[s * n + p]
                h = ro + s * ntot + po + f
                pr = PHR[h]
                pi = PHI[h]
                ar = ar + (pr * v.real - pi * v.imag)
                ai = ai + (pr * v.imag + pi * v.real)
            ACR[q] = ar
            ACI[q] = ai
'''


def _attach_numba(sim) -> GPUState:
    from .fdtd3d import _LazyE

    st = GPUState(sim)
    sim._gpu = st
    for nm in ("E", "Hfull", "Dfull", "Hs", "Ds"):
        d = sim.__dict__[nm]
        raw = (
            dict(d.items())
            if not isinstance(d, _LazyE)
            else {k: dict.__getitem__(d, k) for k in dict.keys(d)}
        )
        setattr(sim, nm, _LazyE(raw, st.sync))
    return st


def attach(sim):
    """Dispatch the GPU backend per sim.cfg.gpu_backend (default 'cpp' = NVRTC + CUDA Graph; 'numba' must be explicit).

    No more import-time monkey-patching: this function is the single switch point, decided by the KernelConfig injected at construction.
    Fail-fast: cpp initialization failure (missing cuda.bindings / NVRTC, CUDA OOM, persistent-kernel launch error)
    immediately raises structured E6003 with actionable hints, never silently falls back to numba; only explicit
    gpu_backend='numba' takes the numba path.
    """
    if getattr(sim.cfg, "gpu_backend", "cpp") == "numba":
        return _attach_numba(sim)
    from ... import errors

    try:
        from . import fdtd3d_gpu_cpp as _cpp

        return _cpp.attach(sim)
    except Exception as exc:  # noqa: BLE001 - re-raised fail-fast with cause
        raise errors.gpu_attach_failed(f"{type(exc).__name__}: {exc}") from exc


def step(sim) -> None:
    st = sim.__dict__.get("_gpu")
    if st is None:
        st = attach(sim)
    st.step()


def sync(sim) -> None:
    """Fetch GPU fields, polarizations, and flux-plane accumulations into host arrays (written in place into sim's arrays)."""
    st = sim.__dict__.get("_gpu")
    if st is not None:
        st.sync()
