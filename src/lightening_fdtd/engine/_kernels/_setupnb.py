"""Numba kernels for the setup phase.

Separate module: numba disk caching (cache=True), and importing fdtd3d does not load numba (with LFDTD_SETUP_NB=0 this module is never touched).

Bitwise principle: per-cell floating-point operations are **formula- and order-identical** to the old numpy path in fdtd3d —
  cell_average3: m1 = ε_bg; mi = 1/ε_bg; in shapes order m1 = m1 + f·(ε_s − ε_bg), mi = mi + f·(1/ε_s − 1/ε_bg);
                 partial fill 1e-14 < f < 1 − 1e-14; normal taken from the last partially filled shape (old code: later overrides earlier).
  Origin of f: Box  f = (g0[i]·g1[j])·g2[k] (old f = ((1.0·g0)·g1)·g2, 1.0·x ≡ x);
            Prism f = Fxy[u, v]·fz[w] (old Fxy[:, :, None] * fz[None, None, :], multiplication commutes);
            _PmlPiece  f = base·fb or base·(1 − fb), fb = (bx·by)·bz;
            _PmlShell  f = (1 − fb)·clip(1 − occ, 0, 1), occ = ((0 + f_1) + f_2) + …;
            other shapes (Sphere etc.) first compute the full fill with numpy, then read per cell (same array as the old path).
  numba runs without fastmath, so LLVM never contracts a·b + c into FMA; rounding matches numpy elementwise operations.
Normals, the partial-fill ε⁻¹ formula, and off-diagonal u still use numpy, but only on partially filled cells (elementwise functions: evaluating a subset equals evaluating the full array then selecting).
"""

import numba
import numpy as np
from numba import prange

TLO = 1e-14
THI = 1 - 1e-14


# ------------------------------------------------------------------ polygon
@numba.njit(cache=True, parallel=True)
def inside2_many(E, x, y):
    """Numba version of Prism.inside2: ray-crossing count, same formula per edge (xi = x1 + (y − y1)(x2 − x1)/(y2 − y1), XOR of c & (xi > x))."""
    n = x.size
    out = np.zeros(n, np.bool_)
    ne = E.shape[0]
    for t in prange(n):
        xx = x[t]
        yy = y[t]
        r = False
        for e in range(ne):
            x1 = E[e, 0]
            y1 = E[e, 1]
            x2 = E[e, 2]
            y2 = E[e, 3]
            if y1 == y2:
                continue
            c = (y1 > yy) != (y2 > yy)
            xi = x1 + (yy - y1) * (x2 - x1) / (y2 - y1)
            if c and (xi > xx):
                r = not r
        out[t] = r
    return out


@numba.njit(cache=True, parallel=True)
def edge_hit(E, xl, xh, yl, yh):
    """Numba version of Prism._edge_hit: cell (i, j) intersects an edge (closed segment). Same formula per edge: column condition xh ≥ ex0 and xl ≤ ex1;
    vertical edges use y range [min, max]; slanted edges ta/tb = clip(xl/xh, ex0, ex1), y = y1 + (t − x1)(y2 − y1)/(x2 − x1)."""
    nx = xl.size
    ny = yl.size
    hit = np.zeros((nx, ny), np.bool_)
    ne = E.shape[0]
    for i in prange(nx):
        for e in range(ne):
            x1 = E[e, 0]
            y1 = E[e, 1]
            x2 = E[e, 2]
            y2 = E[e, 3]
            ex0 = min(x1, x2)
            ex1 = max(x1, x2)
            if not (xh[i] >= ex0 and xl[i] <= ex1):
                continue
            if x1 == x2:
                ya = min(y1, y2)
                yb = max(y1, y2)
            else:
                ta = min(max(xl[i], ex0), ex1)
                tb = min(max(xh[i], ex0), ex1)
                ya_ = y1 + (ta - x1) * (y2 - y1) / (x2 - x1)
                yb_ = y1 + (tb - x1) * (y2 - y1) / (x2 - x1)
                ya = min(ya_, yb_)
                yb = max(ya_, yb_)
            for j in range(ny):
                if yh[j] >= ya and yl[j] <= yb:
                    hit[i, j] = True
    return hit


# ------------------------------------------------------------------ cell averaging
@numba.njit(cache=True)
def _cell(
    i,
    j,
    k,
    nb,
    bkind,
    br,
    bAoff,
    bAn1,
    bA,
    bvoff,
    bv,
    bdi,
    dense,
    hasbox,
    bx,
    by,
    bz,
    ne,
    emode,
    ebase,
    ec1,
    ec2,
    shoff,
    shn,
    shl,
    m1bg,
    mibg,
    fbuf,
    pf,
    tlo,
    thi,
):
    for b in range(nb):
        if bkind[b] == 0:
            r = br[b]
            if r == 0:
                ip = j
                iq = k
                iw = i
            elif r == 1:
                ip = i
                iq = k
                iw = j
            else:
                ip = i
                iq = j
                iw = k
            fbuf[b] = bA[bAoff[b] + ip * bAn1[b] + iq] * bv[bvoff[b] + iw]
        else:
            fbuf[b] = dense[bdi[b], i, j, k]
    fbox = 0.0
    if hasbox:
        fbox = (bx[i] * by[j]) * bz[k]
    m1 = m1bg
    mi = mibg
    anyp = False
    for e in range(ne):
        md = emode[e]
        if md == 0:
            f = fbuf[ebase[e]]
        elif md == 1:
            f = fbuf[ebase[e]] * fbox
        elif md == 2:
            f = fbuf[ebase[e]] * (1.0 - fbox)
        else:
            occ = 0.0
            for t in range(shn[e]):
                occ = occ + fbuf[shl[shoff[e] + t]]
            cl = 1.0 - occ
            cl = max(cl, 0.0)
            cl = min(cl, 1.0)
            f = (1.0 - fbox) * cl
        m1 = m1 + f * ec1[e]
        mi = mi + f * ec2[e]
        isp = f > tlo and f < thi
        pf[e] = isp
        if isp:
            anyp = True
    return m1, mi, anyp


@numba.njit(cache=True)
def _row_full(
    i,
    nx,
    ny,
    nz,
    want_inv,
    a,
    per0,
    per1,
    per2,
    nb,
    bkind,
    br,
    bAoff,
    bAn1,
    bA,
    bvoff,
    bv,
    bdi,
    dense,
    hasbox,
    bx,
    by,
    bz,
    ne,
    emode,
    ebase,
    ec1,
    ec2,
    shoff,
    shn,
    shl,
    m1bg,
    mibg,
    tlo,
    thi,
    cnt,
    inv,
):
    fbuf = np.empty(max(nb, 1))
    pf = np.zeros(max(ne, 1), np.bool_)
    for e in range(ne + 1):
        cnt[i, e] = 0
    for j in range(ny):
        for k in range(nz):
            res = _cell(
                i,
                j,
                k,
                nb,
                bkind,
                br,
                bAoff,
                bAn1,
                bA,
                bvoff,
                bv,
                bdi,
                dense,
                hasbox,
                bx,
                by,
                bz,
                ne,
                emode,
                ebase,
                ec1,
                ec2,
                shoff,
                shn,
                shl,
                m1bg,
                mibg,
                fbuf,
                pf,
                tlo,
                thi,
            )
            m1 = res[0]
            if res[2]:
                cnt[i, ne] += 1
                for e in range(ne):
                    if pf[e]:
                        cnt[i, e] += 1
            if want_inv:
                pec = 1.0
                if a != 0 and per0 == 0 and (i == 0 or i == nx - 1):
                    pec = 0.0
                if a != 1 and per1 == 0 and (j == 0 or j == ny - 1):
                    pec = 0.0
                if a != 2 and per2 == 0 and (k == 0 or k == nz - 1):
                    pec = 0.0
                inv[i, j, k] = (1.0 / m1) * pec


@numba.njit(cache=True, parallel=True)
def _pass_full(
    nx,
    ny,
    nz,
    want_inv,
    a,
    per0,
    per1,
    per2,
    nb,
    bkind,
    br,
    bAoff,
    bAn1,
    bA,
    bvoff,
    bv,
    bdi,
    dense,
    hasbox,
    bx,
    by,
    bz,
    ne,
    emode,
    ebase,
    ec1,
    ec2,
    shoff,
    shn,
    shl,
    m1bg,
    mibg,
    tlo,
    thi,
    cnt,
    inv,
):
    """All cells: cnt[i, e] = number of cells in layer i partially filled by shape e, cnt[i, ne] = cells partially filled by any shape;
    with want_inv, inv = (1/m1)·pec (partially filled cells are overwritten later by the caller)."""
    for i in prange(nx):
        _row_full(
            np.int64(i),
            nx,
            ny,
            nz,
            want_inv,
            a,
            per0,
            per1,
            per2,
            nb,
            bkind,
            br,
            bAoff,
            bAn1,
            bA,
            bvoff,
            bv,
            bdi,
            dense,
            hasbox,
            bx,
            by,
            bz,
            ne,
            emode,
            ebase,
            ec1,
            ec2,
            shoff,
            shn,
            shl,
            m1bg,
            mibg,
            tlo,
            thi,
            cnt,
            inv,
        )


@numba.njit(cache=True)
def _row_lists(
    i,
    nx,
    ny,
    nz,
    nb,
    bkind,
    br,
    bAoff,
    bAn1,
    bA,
    bvoff,
    bv,
    bdi,
    dense,
    hasbox,
    bx,
    by,
    bz,
    ne,
    emode,
    ebase,
    ec1,
    ec2,
    shoff,
    shn,
    shl,
    m1bg,
    mibg,
    tlo,
    thi,
    cnt,
    pos,
    L,
    m1u,
    miu,
):
    if cnt[i, ne] == 0:
        return
    fbuf = np.empty(max(nb, 1))
    pf = np.zeros(max(ne, 1), np.bool_)
    o = np.empty(ne + 1, np.int64)
    for e in range(ne + 1):
        o[e] = pos[i, e]
    u0 = pos[0, ne]
    for j in range(ny):
        for k in range(nz):
            res = _cell(
                i,
                j,
                k,
                nb,
                bkind,
                br,
                bAoff,
                bAn1,
                bA,
                bvoff,
                bv,
                bdi,
                dense,
                hasbox,
                bx,
                by,
                bz,
                ne,
                emode,
                ebase,
                ec1,
                ec2,
                shoff,
                shn,
                shl,
                m1bg,
                mibg,
                fbuf,
                pf,
                tlo,
                thi,
            )
            if not res[2]:
                continue
            fl = (i * ny + j) * nz + k
            u = o[ne]
            L[u] = fl
            m1u[u - u0] = res[0]
            miu[u - u0] = res[1]
            o[ne] = u + 1
            for e in range(ne):
                if pf[e]:
                    L[o[e]] = fl
                    o[e] += 1


@numba.njit(cache=True, parallel=True)
def _pass_lists(
    nx,
    ny,
    nz,
    nb,
    bkind,
    br,
    bAoff,
    bAn1,
    bA,
    bvoff,
    bv,
    bdi,
    dense,
    hasbox,
    bx,
    by,
    bz,
    ne,
    emode,
    ebase,
    ec1,
    ec2,
    shoff,
    shn,
    shl,
    m1bg,
    mibg,
    tlo,
    thi,
    cnt,
    pos,
    L,
    m1u,
    miu,
):
    """Write flat indices of partially filled cells per shape in C order (L[pos[i, e] …], e = ne is the union), recording m1, mi on the union.
    Ascending indices = np.nonzero order."""
    for i in prange(nx):
        _row_lists(
            np.int64(i),
            nx,
            ny,
            nz,
            nb,
            bkind,
            br,
            bAoff,
            bAn1,
            bA,
            bvoff,
            bv,
            bdi,
            dense,
            hasbox,
            bx,
            by,
            bz,
            ne,
            emode,
            ebase,
            ec1,
            ec2,
            shoff,
            shn,
            shl,
            m1bg,
            mibg,
            tlo,
            thi,
            cnt,
            pos,
            L,
            m1u,
            miu,
        )


# ------------------------------------------------------------------ item 4: analytic PML constant ε (pml_analytic=True)
# Shapes are not sliced: each original shape's fill fraction f is computed once, accumulating two material sets: inner (ε∞, ε_bg) and PML (ε(fc), ε_bg(fc)),
#   m1 = fb·m1_inner + (1 − fb)·m1_PML (mi likewise); fb = volume fraction of the cell inside the inner box (cut planes pass only through E_a cells).
# Cells with fb = 1 / 0 reduce to a single material set's accumulation (same value as slicing, different rounding order).
# Partial-fill detection and normals follow the slicing approach (shape e's inner piece f·fb or PML piece f·(1 − fb) partially filled; PML background shell first).
# Pole weights unchanged (still center point × fb), so only ε⁻¹ / u change at rounding level (relative ≤ 3.5e-16, S ≤ 7e-14).
# On by default; pml_analytic=False reverts to slicing.
@numba.njit(cache=True)
def _cell_an(i, j, k, FA, MA, fbuf, pf):
    nb, bkind, br, bAoff, bAn1, bA, bvoff, bv, bdi, dense = FA
    ne, c1i, c2i, c1p, c2p, b1i, b2i, b1p, b2p, bx, by, bz, tlo, thi, hasshell = MA
    for b in range(nb):
        if bkind[b] == 0:
            r = br[b]
            if r == 0:
                ip = j
                iq = k
                iw = i
            elif r == 1:
                ip = i
                iq = k
                iw = j
            else:
                ip = i
                iq = j
                iw = k
            fbuf[b] = bA[bAoff[b] + ip * bAn1[b] + iq] * bv[bvoff[b] + iw]
        else:
            fbuf[b] = dense[bdi[b], i, j, k]
    fb = (bx[i] * by[j]) * bz[k]
    m1i = b1i
    mii = b2i
    m1p = b1p
    mip = b2p
    anyp = False
    occ = 0.0
    for e in range(ne):
        f = fbuf[e]
        m1i = m1i + f * c1i[e]
        mii = mii + f * c2i[e]
        m1p = m1p + f * c1p[e]
        mip = mip + f * c2p[e]
        occ = occ + f
        # partial-fill detection follows slicing: shape e's inner piece f·fb or PML piece f·(1 − fb) partially filled (for fb = 0 / 1 this is just f partially filled)
        fi = f * fb
        fo = f * (1.0 - fb)
        isp = (fi > tlo and fi < thi) or (fo > tlo and fo < thi)
        pf[e] = isp
        if isp:
            anyp = True
    pb = False
    if hasshell:  # PML background shell (1 − fb)·clip(1 − occ, 0, 1) partially filled (caller takes the shell's normal)
        cl = 1.0 - occ
        cl = max(cl, 0.0)
        cl = min(cl, 1.0)
        sv = (1.0 - fb) * cl
        pb = sv > tlo and sv < thi
    pf[ne] = pb
    if pb:
        anyp = True
    if fb == 1.0:
        return m1i, mii, anyp
    if fb == 0.0:
        return m1p, mip, anyp
    return fb * m1i + (1.0 - fb) * m1p, fb * mii + (1.0 - fb) * mip, anyp


@numba.njit(cache=True)
def _row_full_an(i, nx, ny, nz, want_inv, a, per0, per1, per2, FA, MA, cnt, inv):
    ne = MA[0]
    fbuf = np.empty(max(FA[0], 1))
    pf = np.zeros(ne + 1, np.bool_)
    for e in range(ne + 2):
        cnt[i, e] = 0
    for j in range(ny):
        for k in range(nz):
            res = _cell_an(i, j, k, FA, MA, fbuf, pf)
            if res[2]:
                cnt[i, ne] += 1
                for e in range(ne):
                    if pf[e]:
                        cnt[i, e] += 1
                if pf[ne]:
                    cnt[i, ne + 1] += 1
            if want_inv:
                pec = 1.0
                if a != 0 and per0 == 0 and (i == 0 or i == nx - 1):
                    pec = 0.0
                if a != 1 and per1 == 0 and (j == 0 or j == ny - 1):
                    pec = 0.0
                if a != 2 and per2 == 0 and (k == 0 or k == nz - 1):
                    pec = 0.0
                inv[i, j, k] = (1.0 / res[0]) * pec


@numba.njit(cache=True, parallel=True)
def _pass_full_an(nx, ny, nz, want_inv, a, per0, per1, per2, FA, MA, cnt, inv):
    for i in prange(nx):
        _row_full_an(np.int64(i), nx, ny, nz, want_inv, a, per0, per1, per2, FA, MA, cnt, inv)


@numba.njit(cache=True)
def _row_lists_an(i, nx, ny, nz, FA, MA, cnt, pos, L, m1u, miu):
    ne = MA[0]
    if cnt[i, ne] == 0:
        return
    fbuf = np.empty(max(FA[0], 1))
    pf = np.zeros(ne + 1, np.bool_)
    o = np.empty(ne + 2, np.int64)
    for e in range(ne + 2):
        o[e] = pos[i, e]
    u0 = pos[0, ne]
    for j in range(ny):
        for k in range(nz):
            res = _cell_an(i, j, k, FA, MA, fbuf, pf)
            if not res[2]:
                continue
            fl = (i * ny + j) * nz + k
            u = o[ne]
            L[u] = fl
            m1u[u - u0] = res[0]
            miu[u - u0] = res[1]
            o[ne] = u + 1
            for e in range(ne):
                if pf[e]:
                    L[o[e]] = fl
                    o[e] += 1
            if pf[ne]:
                L[o[ne + 1]] = fl
                o[ne + 1] += 1


@numba.njit(cache=True, parallel=True)
def _pass_lists_an(nx, ny, nz, FA, MA, cnt, pos, L, m1u, miu):
    for i in prange(nx):
        _row_lists_an(np.int64(i), nx, ny, nz, FA, MA, cnt, pos, L, m1u, miu)


def pml_analytic_on(sim) -> bool:
    """Item 4 switch (KernelConfig.pml_analytic, on by default); False reverts to slicing (bitwise identical to before the change).
    Only effective on the numba path: with setup_nb=False, slicing is always used."""
    return bool(sim.cfg.pml_analytic)


def _analytic(sim):
    """Sliced sim.shapes → original shape table and two material coefficient sets; returns None if there are no PML pieces."""
    from .fdtd3d import _PmlPiece, _PmlShell

    pcs = [s for s in sim.shapes if isinstance(s, (_PmlPiece, _PmlShell))]
    if not pcs:
        return None
    box = pcs[0].box
    if any(s.box is not box for s in pcs):
        return None
    bases, ein, epm, at = [], [], [], {}
    bg_in = bg_pm = float(sim.eps_bg)
    shell = None
    for s in sim.shapes:
        if isinstance(s, _PmlShell):
            bg_pm = float(s.eps)
            shell = s
        elif isinstance(s, _PmlPiece):
            k = id(s.base)
            if k not in at:
                at[k] = len(bases)
                bases.append(s.base)
                ein.append(float(s.base.eps))
                epm.append(float(s.base.eps))
            if not s.inner:
                epm[at[k]] = float(s.eps)
        else:
            bases.append(s)
            ein.append(float(s.eps))
            epm.append(float(s.eps))
    ein, epm = np.asarray(ein, float), np.asarray(epm, float)
    return dict(
        box=box,
        bases=bases,
        shell=shell,
        c1i=ein - bg_in,
        c2i=1.0 / ein - 1.0 / bg_in,
        c1p=epm - bg_pm,
        c2p=1.0 / epm - 1.0 / bg_pm,
        b=(bg_in, 1.0 / bg_in, bg_pm, 1.0 / bg_pm),
    )


class _Plan:
    """Shape table for one cell-averaging pass (one component's cell bounds): base (underlying shapes, first occurrence) + entries (sim.shapes order)."""

    def __init__(self, shapes, eps_bg, bounds, shp, cache):
        from .fdtd3d import Box, Prism, _PmlPiece, _PmlShell

        self.shapes = list(shapes)
        self.shp = shp
        bases, bidx = [], {}

        def base_of(o):
            k = id(o)
            if k not in bidx:
                bidx[k] = len(bases)
                bases.append(o)
            return bidx[k]

        box = None
        emode, ebase, shl, shoff, shn = [], [], [], [], []
        ok = True
        for s in self.shapes:
            t = type(s)
            if t is _PmlPiece or t is _PmlShell:
                if box is None:
                    box = s.box
                elif s.box is not box:
                    ok = False
                    break
            if t is _PmlPiece:
                emode.append(1 if s.inner else 2)
                ebase.append(base_of(s.base))
                shoff.append(len(shl))
                shn.append(0)
            elif t is _PmlShell:
                emode.append(3)
                ebase.append(-1)
                shoff.append(len(shl))
                ids = [base_of(b) for b in s.bases]
                shl += ids
                shn.append(len(ids))
            else:
                emode.append(0)
                ebase.append(base_of(s))
                shoff.append(len(shl))
                shn.append(0)
        self.ok = ok
        if not ok:
            return
        lo = [np.asarray(bounds[a][0], float).ravel() for a in range(3)]
        hi = [np.asarray(bounds[a][1], float).ravel() for a in range(3)]
        bkind, br, bAoff, bAn1, bvoff, bdi = [], [], [], [], [], []
        As, vs, dens = [], [], []
        nA = nv = 0
        for o in bases:
            t = type(o)
            if t is Box:
                g = [o.axis_frac(a, lo[a], hi[a]) for a in range(3)]
                A = g[0][:, None] * g[1][None, :]
                v, r = g[2], 2
            elif t is Prism:
                pm = o._perm
                key = (
                    id(o),
                    lo[pm[0]].tobytes(),
                    hi[pm[0]].tobytes(),
                    lo[pm[1]].tobytes(),
                    hi[pm[1]].tobytes(),
                    lo[pm[2]].tobytes(),
                    hi[pm[2]].tobytes(),
                )
                got = cache.get(key)
                if got is None:
                    got = o.fill_parts([bounds[p] for p in pm])
                    cache[key] = got
                A, v = got
                r = pm[2]
            else:
                A = None
            if A is None:
                bkind.append(1)
                bdi.append(len(dens))
                dens.append(
                    np.ascontiguousarray(np.broadcast_to(o.fill(bounds), shp), dtype=np.float64)
                )
                br.append(0)
                bAoff.append(0)
                bAn1.append(0)
                bvoff.append(0)
                continue
            A = np.ascontiguousarray(A, dtype=np.float64)
            v = np.ascontiguousarray(v, dtype=np.float64)
            bkind.append(0)
            bdi.append(0)
            br.append(int(r))
            bAoff.append(nA)
            bAn1.append(int(A.shape[1]))
            bvoff.append(nv)
            As.append(A.ravel())
            vs.append(v)
            nA += A.size
            nv += v.size
        i64 = lambda x: np.asarray(x, dtype=np.int64)  # noqa: E731
        self.args = (
            len(bases),
            i64(bkind),
            i64(br),
            i64(bAoff),
            i64(bAn1),
            np.concatenate(As) if As else np.zeros(1),
            i64(bvoff),
            np.concatenate(vs) if vs else np.zeros(1),
            i64(bdi),
            np.stack(dens) if dens else np.zeros((1, 1, 1, 1)),
            box is not None,
            *(
                (box.axis_frac(a, lo[a], hi[a]).astype(np.float64) for a in range(3))
                if box is not None
                else (np.zeros(1), np.zeros(1), np.zeros(1))
            ),
            len(self.shapes),
            i64(emode),
            i64(ebase),
            np.asarray(
                [float(s.eps) - float(eps_bg) for s in self.shapes] + [0.0], dtype=np.float64
            )[: len(self.shapes)],
            np.asarray([1.0 / s.eps - 1.0 / eps_bg for s in self.shapes] + [0.0], dtype=np.float64)[
                : len(self.shapes)
            ],
            i64(shoff),
            i64(shn),
            i64(shl) if shl else np.zeros(1, np.int64),
            float(eps_bg),
            1.0 / eps_bg,
            TLO,
            THI,
        )


def _average(sim, half, want_inv, a, cache, an=None):
    """Averaging over one component's cells: returns (inv or None, flat indices idx of partially filled cells, (ii, jj, kk), m1p, mip, normals n[3] (on idx)).
    Normals follow the old cell_average3 approach: in shapes order, each shape is evaluated once on **its own** full set of partially filled cells (same subset and
    same input-array order as the old code → bitwise identical, including the BLAS matmul case in Prism._normal_uvw); later overrides earlier.
    When an (result of _analytic) is given, uses item 4's analytic approach (shapes not sliced).
    Returns None for unsupported shape combinations (caller falls back to the old path)."""
    from .fdtd3d import Prism

    bounds, centers = sim._voxel(half)
    shp = tuple(int(len(np.asarray(centers[b]).ravel())) for b in range(3))
    plan = _Plan(an["bases"] if an else sim.shapes, sim.eps_bg, bounds, shp, cache)
    if not plan.ok:
        return None
    nx, ny, nz = shp
    ne = len(plan.shapes)
    inv = np.empty(shp) if want_inv else np.empty((1, 1, 1))
    per = [int(bool(p)) for p in sim.per]
    cnt = np.zeros((nx, ne + (2 if an else 1)), np.int64)
    if an:
        bx = an["box"]
        lo1 = [np.asarray(bounds[q][0], float).ravel() for q in range(3)]
        hi1 = [np.asarray(bounds[q][1], float).ravel() for q in range(3)]
        g = [
            np.ascontiguousarray(bx.axis_frac(q, lo1[q], hi1[q]), dtype=np.float64)
            for q in range(3)
        ]
        FA = plan.args[:10]
        MA = (
            ne,
            an["c1i"],
            an["c2i"],
            an["c1p"],
            an["c2p"],
            *an["b"],
            g[0],
            g[1],
            g[2],
            TLO,
            THI,
            an["shell"] is not None,
        )
        _pass_full_an(nx, ny, nz, bool(want_inv), int(a), per[0], per[1], per[2], FA, MA, cnt, inv)
    else:
        _pass_full(nx, ny, nz, bool(want_inv), int(a), per[0], per[1], per[2], *plan.args, cnt, inv)
    tot = cnt.sum(axis=0)
    base = np.concatenate([[0], np.cumsum(tot)])
    pos = base[None, :-1] + np.concatenate(
        [np.zeros((1, cnt.shape[1]), np.int64), np.cumsum(cnt, axis=0)[:-1]], axis=0
    )
    pos = np.ascontiguousarray(pos, dtype=np.int64)
    L = np.empty(int(base[-1]), np.int64)
    nu = int(tot[ne])
    m1p = np.empty(nu)
    mip = np.empty(nu)
    if nu:
        if an:
            _pass_lists_an(nx, ny, nz, FA, MA, cnt, pos, L, m1p, mip)
        else:
            _pass_lists(nx, ny, nz, *plan.args, cnt, pos, L, m1p, mip)
    idx = L[base[ne] : base[ne + 1]]
    ii, rem = np.divmod(idx, ny * nz)
    jj, kk = np.divmod(rem, nz)
    ijk = (ii, jj, kk)
    n = [np.zeros(nu) for _ in range(3)]
    c1 = [np.asarray(centers[b], float).ravel() for b in range(3)]
    lo1 = [np.asarray(bounds[b][0], float).ravel() for b in range(3)]
    hi1 = [np.asarray(bounds[b][1], float).ravel() for b in range(3)]
    if an and an["shell"] is not None:
        # in the slicing approach the PML background shell comes first: its partially filled cells take the shell's normal (nearest finite box-face axis), then shapes override
        ib = L[base[ne + 1] : base[ne + 2]]
        if ib.size:
            si, sr = np.divmod(ib, ny * nz)
            sj, sk = np.divmod(sr, nz)
            nn = an["shell"].normal(c1[0][si], c1[1][sj], c1[2][sk])
            at = np.searchsorted(idx, ib)
            for b in range(3):
                n[b][at] = np.broadcast_to(nn[b], ib.shape)
    for e, s in enumerate(plan.shapes):
        ie = L[base[e] : base[e + 1]]
        if ie.size == 0:
            continue
        ei, er = np.divmod(ie, ny * nz)
        ej, ek = np.divmod(er, nz)
        eijk = (ei, ej, ek)
        cen = [c1[b][eijk[b]] for b in range(3)]
        if isinstance(s, Prism) or getattr(s, "_wants_scale", False):
            w2 = sum((hi1[b][eijk[b]] - lo1[b][eijk[b]]) ** 2 for b in range(3))
            nn = s.normal(*cen, scale=np.sqrt(w2))
        else:
            nn = s.normal(*cen)
        at = np.searchsorted(idx, ie)
        for b in range(3):
            n[b][at] = np.broadcast_to(nn[b], ie.shape)
    return (inv if want_inv else None), idx, ijk, m1p, mip, n


def setup_eps(sim) -> bool:
    """Numba path for Sim3D._setup_eps (averaging = 'subpixel' / 'diag'). On success returns True with sim.inv / sim.u / sim.offdiag written;
    returns False for unsupported shape combinations (nothing written; caller uses the old numpy path)."""
    from .fdtd3d import AX

    cache = {}
    an = _analytic(sim) if pml_analytic_on(sim) else None
    inv_out = {}
    for c in ("Ex", "Ey", "Ez"):
        a = AX.index(c[1])
        _, half = sim._coords(c)
        r = _average(sim, half, True, a, cache, an)
        if r is None:
            return False
        inv, idx, ijk, m1p, mip, n = r
        if idx.size:
            n2 = n[a] ** 2
            val = n2 * mip + (1 - n2) / m1p
            pec = np.ones(idx.size)
            for b in range(3):
                if b != a and not sim.per[b]:
                    nb_ = inv.shape[b]
                    pec[(ijk[b] == 0) | (ijk[b] == nb_ - 1)] = 0.0
            inv.ravel()[idx] = val * pec
        inv_out[c] = inv
    u_out = {}
    if sim.averaging == "subpixel":
        r = _average(sim, [False, False, False], False, -1, cache, an)
        if r is None:
            return False
        _, idx, ijk, m1p, mip, n = r
        shp = tuple(sim.N[b] + 1 for b in range(3))
        for p, q in ((0, 1), (0, 2), (1, 2)):
            u = np.zeros(shp)
            if idx.size:
                u.ravel()[idx] = n[p] * n[q] * (mip - 1.0 / m1p)
            for b in range(3):
                i0 = tuple(0 if c == b else slice(None) for c in range(3))
                iN = tuple(-1 if c == b else slice(None) for c in range(3))
                if sim.per[b]:
                    u[iN] = u[i0]
                else:
                    u[i0] = 0.0
                    u[iN] = 0.0
            if np.any(u != 0):
                u_out[(p, q)] = u
    sim.inv = inv_out
    sim.u = u_out
    sim.offdiag = bool(u_out)
    return True


def setup_eps_anchor(sim, M) -> bool:
    """Anchoring (numba path for Sim3D._setup_eps_anchor): two averaging passes on the same cells — original materials (ε∞) and materials after ε∞ → ε_c substitution;
    idx / normals of partially filled cells depend only on geometry and are identical across passes. Interface cells: mi ← 1/(1/mi_c − (m1_c − m1)), m1 unchanged; cells with m1_c = m1 keep the original mi.
    Returns False for unsupported shape combinations (caller uses the numpy path)."""
    from .fdtd3d import AX

    cache = {}
    an = _analytic(sim) if pml_analytic_on(sim) else None
    sim._anchor_swap(M, True)
    try:
        anc = _analytic(sim) if pml_analytic_on(sim) else None
    finally:
        sim._anchor_swap(M, False)

    def two(half, want_inv, a):
        r = _average(sim, half, want_inv, a, cache, an)
        if r is None:
            return None
        sim._anchor_swap(M, True)
        try:
            rc = _average(sim, half, False, a, cache, anc)
        finally:
            sim._anchor_swap(M, False)
        if rc is None or not np.array_equal(rc[1], r[1]):
            return None
        inv, idx, ijk, m1p, mip, n = r
        x = rc[3] - m1p
        mip = np.where(x != 0, 1.0 / (1.0 / rc[4] - x), mip)
        return inv, idx, ijk, m1p, mip, n

    inv_out = {}
    for c in ("Ex", "Ey", "Ez"):
        a = AX.index(c[1])
        _, half = sim._coords(c)
        r = two(half, True, a)
        if r is None:
            return False
        inv, idx, ijk, m1p, mip, n = r
        if idx.size:
            n2 = n[a] ** 2
            val = n2 * mip + (1 - n2) / m1p
            pec = np.ones(idx.size)
            for b in range(3):
                if b != a and not sim.per[b]:
                    nb_ = inv.shape[b]
                    pec[(ijk[b] == 0) | (ijk[b] == nb_ - 1)] = 0.0
            inv.ravel()[idx] = val * pec
        inv_out[c] = inv
    u_out = {}
    if sim.averaging == "subpixel":
        r = two([False, False, False], False, -1)
        if r is None:
            return False
        _, idx, ijk, m1p, mip, n = r
        shp = tuple(sim.N[b] + 1 for b in range(3))
        for p, q in ((0, 1), (0, 2), (1, 2)):
            u = np.zeros(shp)
            if idx.size:
                u.ravel()[idx] = n[p] * n[q] * (mip - 1.0 / m1p)
            for b in range(3):
                i0 = tuple(0 if c == b else slice(None) for c in range(3))
                iN = tuple(-1 if c == b else slice(None) for c in range(3))
                if sim.per[b]:
                    u[iN] = u[i0]
                else:
                    u[i0] = 0.0
                    u[iN] = 0.0
            if np.any(u != 0):
                u_out[(p, q)] = u
    sim.inv = inv_out
    sim.u = u_out
    sim.offdiag = bool(u_out)
    return True


# ------------------------------------------------------------------ GPU init: ε⁻¹ palette codes (fdtd3d_gpu_cpp._invpal_add)
@numba.njit(cache=True)
def _pal_row(bits, rows, top, code, i, hits):
    n1 = bits.shape[1]
    n2 = bits.shape[2]
    nt = top.size
    h = 0
    for j in range(n1):
        if not rows[i, j]:
            continue
        for k in range(n2):
            x = bits[i, j, k]
            lo = 0
            hi = nt
            while lo < hi:  # np.searchsorted(top, x, side='left')
                mid = (lo + hi) >> 1
                if top[mid] < x:
                    lo = mid + 1
                else:
                    hi = mid
            p = min(lo, nt - 1)
            if top[p] == x:
                code[i, j, k] = p
                h += 1
            else:
                code[i, j, k] = 255
    hits[i] = h


@numba.njit(cache=True, parallel=True)
def pal_codes(bits, rows, top, code):
    """Palette codes: on rows where rows[i, j] is true, code = index when searchsorted(top, bits) hits, else 255; other rows untouched (caller prefills 255).
    Elementwise identical to np.minimum(np.searchsorted(top, flat), top.size − 1), top[pos] == flat. Returns the hit count."""
    n0 = bits.shape[0]
    hits = np.zeros(n0, np.int64)
    for i in prange(n0):
        _pal_row(bits, rows, top, code, np.int64(i), hits)
    return hits.sum()


# ------------------------------------------------------------------ polarization table (Sim3D._setup_pols, point rule)
# Shape inside/outside uses separable structure (no full 3D boolean array):
#   kind 0: T[p, q] (2D boolean, two axes in global axis order) × V[s] (1D boolean, third axis r). Box: T = X ∧ Y, V = Z (r = 2);
#           Prism: T = inside2(u, v), V = (w ≥ z0) ∧ (w < z1) (r = extrusion axis). Same boolean operations as Box.inside / Prism.inside.
#   kind 1: full boolean array (other shapes, call the shape's own inside directly).
#   kind 2: _PmlPiece: base (kind 0/1) ∧ (inner-box inside or its negation); box inside is also an AND of three 1D booleans.
# Four weight-w formulas (elementwise formula-identical to the old numpy code):
#   0 plain shape: w = 1.0 if (in ∧ pec ≠ 0) else 0.0                         (old: m = inside & (pec != 0); m.astype(float))
#   1 inner piece: w = ((1.0 if in_base else 0.0) · fb) · pec                 (old: inside · box.fill · pec)
#   2 background:  w = 1.0 if (¬∨in ∧ pec ≠ 0) else 0.0
#   3 background+shell: w = (1.0 if (¬∨in_base ∧ pec ≠ 0) else 0.0) · fb      (old: (~occ & (pec != 0)) · box.fill)
# fb = (bx[i]·by[j])·bz[k] (same-order product as Box.fill). Bounding box = min/max index per axis over cells with w > 0 (old code's any/nonzero).


@numba.njit(cache=True)
def _memb(m, i, j, k, mk, mr, mToff, mTn1, mT, mVoff, mV, mdi, mdense, mbase, minner, gx, gy, gz):
    kd = mk[m]
    inner = True
    if kd == 2:
        inb = gx[i] and gy[j] and gz[k]
        inner = inb if minner[m] else not inb
        m = mbase[m]
        kd = mk[m]
    if kd == 0:
        r = mr[m]
        if r == 0:
            ip = j
            iq = k
            iw = i
        elif r == 1:
            ip = i
            iq = k
            iw = j
        else:
            ip = i
            iq = j
            iw = k
        v = mT[mToff[m] + ip * mTn1[m] + iq] and mV[mVoff[m] + iw]
    else:
        v = mdense[mdi[m], i, j, k]
    return v and inner


@numba.njit(cache=True)
def _wcell(
    i,
    j,
    k,
    mode,
    nx,
    ny,
    nz,
    a,
    per0,
    per1,
    per2,
    lst,
    mk,
    mr,
    mToff,
    mTn1,
    mT,
    mVoff,
    mV,
    mdi,
    mdense,
    mbase,
    minner,
    gx,
    gy,
    gz,
    bx,
    by,
    bz,
):
    pec = 1.0
    if a != 0 and per0 == 0 and (i == 0 or i == nx - 1):
        pec = 0.0
    if a != 1 and per1 == 0 and (j == 0 or j == ny - 1):
        pec = 0.0
    if a != 2 and per2 == 0 and (k == 0 or k == nz - 1):
        pec = 0.0
    if mode == 0 or mode == 1:
        inn = _memb(
            lst[0],
            i,
            j,
            k,
            mk,
            mr,
            mToff,
            mTn1,
            mT,
            mVoff,
            mV,
            mdi,
            mdense,
            mbase,
            minner,
            gx,
            gy,
            gz,
        )
        if mode == 0:
            return 1.0 if (inn and pec != 0.0) else 0.0
        fb = (bx[i] * by[j]) * bz[k]
        return ((1.0 if inn else 0.0) * fb) * pec
    occ = False
    for t in range(lst.size):
        if _memb(
            lst[t],
            i,
            j,
            k,
            mk,
            mr,
            mToff,
            mTn1,
            mT,
            mVoff,
            mV,
            mdi,
            mdense,
            mbase,
            minner,
            gx,
            gy,
            gz,
        ):
            occ = True
            break
    w = 1.0 if ((not occ) and pec != 0.0) else 0.0
    if mode == 2:
        return w
    fb = (bx[i] * by[j]) * bz[k]
    return w * fb


@numba.njit(cache=True)
def _wrow_any(
    i,
    mode,
    nx,
    ny,
    nz,
    a,
    per0,
    per1,
    per2,
    lst,
    mk,
    mr,
    mToff,
    mTn1,
    mT,
    mVoff,
    mV,
    mdi,
    mdense,
    mbase,
    minner,
    gx,
    gy,
    gz,
    bx,
    by,
    bz,
    J,
    K,
):
    for j in range(ny):
        for k in range(nz):
            w = _wcell(
                i,
                j,
                k,
                mode,
                nx,
                ny,
                nz,
                a,
                per0,
                per1,
                per2,
                lst,
                mk,
                mr,
                mToff,
                mTn1,
                mT,
                mVoff,
                mV,
                mdi,
                mdense,
                mbase,
                minner,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
            )
            if w > 0.0:
                J[i, j] = True
                K[i, k] = True


@numba.njit(cache=True, parallel=True)
def _w_any(
    mode,
    nx,
    ny,
    nz,
    a,
    per0,
    per1,
    per2,
    lst,
    mk,
    mr,
    mToff,
    mTn1,
    mT,
    mVoff,
    mV,
    mdi,
    mdense,
    mbase,
    minner,
    gx,
    gy,
    gz,
    bx,
    by,
    bz,
    J,
    K,
):
    for i in prange(nx):
        _wrow_any(
            np.int64(i),
            mode,
            nx,
            ny,
            nz,
            a,
            per0,
            per1,
            per2,
            lst,
            mk,
            mr,
            mToff,
            mTn1,
            mT,
            mVoff,
            mV,
            mdi,
            mdense,
            mbase,
            minner,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            J,
            K,
        )


@numba.njit(cache=True)
def _wrow_fill(
    t,
    i0,
    mode,
    nx,
    ny,
    nz,
    a,
    per0,
    per1,
    per2,
    lst,
    mk,
    mr,
    mToff,
    mTn1,
    mT,
    mVoff,
    mV,
    mdi,
    mdense,
    mbase,
    minner,
    gx,
    gy,
    gz,
    bx,
    by,
    bz,
    j0,
    k0,
    out,
):
    for jj in range(out.shape[1]):
        for kk in range(out.shape[2]):
            out[t, jj, kk] = _wcell(
                t + i0,
                jj + j0,
                kk + k0,
                mode,
                nx,
                ny,
                nz,
                a,
                per0,
                per1,
                per2,
                lst,
                mk,
                mr,
                mToff,
                mTn1,
                mT,
                mVoff,
                mV,
                mdi,
                mdense,
                mbase,
                minner,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
            )


@numba.njit(cache=True, parallel=True)
def _w_fill(
    mode,
    nx,
    ny,
    nz,
    a,
    per0,
    per1,
    per2,
    lst,
    mk,
    mr,
    mToff,
    mTn1,
    mT,
    mVoff,
    mV,
    mdi,
    mdense,
    mbase,
    minner,
    gx,
    gy,
    gz,
    bx,
    by,
    bz,
    i0,
    j0,
    k0,
    out,
):
    for t in prange(out.shape[0]):
        _wrow_fill(
            np.int64(t),
            np.int64(i0),
            mode,
            nx,
            ny,
            nz,
            a,
            per0,
            per1,
            per2,
            lst,
            mk,
            mr,
            mToff,
            mTn1,
            mT,
            mVoff,
            mV,
            mdi,
            mdense,
            mbase,
            minner,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            np.int64(j0),
            np.int64(k0),
            out,
        )


class _Members:
    """Inside/outside tables of each shape on one E-component grid (see above). add(shape) returns the member id."""

    def __init__(self, sim, coords, shp, box):
        self.coords, self.shp, self.box = coords, shp, box
        self.ids = {}
        self.k, self.r, self.Toff, self.Tn1, self.T, self.Voff, self.V = [], [], [], [], [], [], []
        self.di, self.dense, self.base, self.inner = [], [], [], []
        self.nT = self.nV = 0
        if box is not None:
            self.g = [(coords[a] >= box.lo[a]) & (coords[a] < box.hi[a]) for a in range(3)]
        else:
            self.g = [np.zeros(1, np.bool_)] * 3

    def _push(self, k, r=0, T=None, V=None, dense=None, base=-1, inner=False):
        self.k.append(k)
        self.r.append(r)
        self.base.append(base)
        self.inner.append(inner)
        if T is not None:
            T = np.ascontiguousarray(T, dtype=np.bool_)
            V = np.ascontiguousarray(V, dtype=np.bool_)
            self.Toff.append(self.nT)
            self.Tn1.append(T.shape[1])
            self.Voff.append(self.nV)
            self.T.append(T.ravel())
            self.V.append(V)
            self.nT += T.size
            self.nV += V.size
        else:
            self.Toff.append(0)
            self.Tn1.append(0)
            self.Voff.append(0)
        if dense is not None:
            self.di.append(len(self.dense))
            self.dense.append(
                np.ascontiguousarray(np.broadcast_to(dense, self.shp), dtype=np.bool_)
            )
        else:
            self.di.append(0)
        return len(self.k) - 1

    def add(self, s):
        from .fdtd3d import Box, Prism, _PmlPiece

        key = (id(s), "P") if type(s) is _PmlPiece else id(s)
        if key in self.ids:
            return self.ids[key]
        c = self.coords
        t = type(s)
        if t is Box:
            X, Y, Z = [(c[a] >= s.lo[a]) & (c[a] < s.hi[a]) for a in range(3)]
            m = self._push(0, 2, X[:, None] & Y[None, :], Z)
        elif t is Prism:
            pm = s._perm
            T = s.inside2(c[pm[0]][:, None], c[pm[1]][None, :])
            w = c[pm[2]]
            m = self._push(0, pm[2], T, (w >= s.z0) & (w < s.z1))
        elif t is _PmlPiece and s.box is self.box and type(s.base) in (Box, Prism):
            b = self.add(s.base)
            m = self._push(2, base=b, inner=s.inner)
        else:
            X, Y, Z = np.meshgrid(*c, indexing="ij", sparse=True)
            m = self._push(1, dense=s.inside(X, Y, Z))
        self.ids[key] = m
        return m

    def args(self):
        i64 = lambda x: np.asarray(x, dtype=np.int64)  # noqa: E731
        return (
            i64(self.k),
            i64(self.r),
            i64(self.Toff),
            i64(self.Tn1),
            np.concatenate(self.T) if self.T else np.zeros(1, np.bool_),
            i64(self.Voff),
            np.concatenate(self.V) if self.V else np.zeros(1, np.bool_),
            i64(self.di),
            np.stack(self.dense) if self.dense else np.zeros((1, 1, 1, 1), np.bool_),
            i64(self.base),
            np.asarray(self.inner, dtype=np.bool_),
            *self.g,
        )


def _weights(sim, c, mode, members, lst, box):
    """Weights for mode mode as an array within the w > 0 bounding box plus slice sl; returns None if all zero."""
    from .fdtd3d import AX

    a = AX.index(c)
    shp = sim._shape("E" + c)
    nx, ny, nz = shp
    per = [int(bool(p)) for p in sim.per]
    if box is not None:
        _, half = sim._coords("E" + c)
        bounds, _ = sim._voxel(half)
        bxyz = [
            np.ascontiguousarray(
                box.axis_frac(
                    q,
                    np.asarray(bounds[q][0], float).ravel(),
                    np.asarray(bounds[q][1], float).ravel(),
                ),
                dtype=np.float64,
            )
            for q in range(3)
        ]
    else:
        bxyz = [np.zeros(1)] * 3
    lst = np.asarray(lst, dtype=np.int64)
    margs = members.args()
    J = np.zeros((nx, ny), np.bool_)
    K = np.zeros((nx, nz), np.bool_)
    _w_any(int(mode), nx, ny, nz, a, per[0], per[1], per[2], lst, *margs, *bxyz, J, K)
    ai = np.flatnonzero(J.any(axis=1))
    if ai.size == 0:
        return None
    aj = np.flatnonzero(J.any(axis=0))
    ak = np.flatnonzero(K.any(axis=0))
    sl = (
        slice(int(ai.min()), int(ai.max()) + 1),
        slice(int(aj.min()), int(aj.max()) + 1),
        slice(int(ak.min()), int(ak.max()) + 1),
    )
    out = np.empty(tuple(q.stop - q.start for q in sl))
    _w_fill(
        int(mode),
        nx,
        ny,
        nz,
        a,
        per[0],
        per[1],
        per[2],
        lst,
        *margs,
        *bxyz,
        sl[0].start,
        sl[1].start,
        sl[2].start,
        out,
    )
    return out, sl


def setup_pols(sim) -> bool:
    """Point-rule path for Sim3D._setup_pols (pole_avg = 'point' or averaging = 'stair'). sim.pols contents (c, sl, off, s, P, Pp, k, pole)
    are bitwise identical to the old code; check_stable call order unchanged. Returns False when unsupported (caller uses the old path)."""
    from .dispersion import cd_coeffs, check_stable
    from .fdtd3d import AX, _PmlPiece, _PmlShell

    boxes = {id(s.box): s.box for s in sim.shapes if isinstance(s, (_PmlPiece, _PmlShell))}
    if len(boxes) > 1:
        return False
    box = next(iter(boxes.values())) if boxes else None
    pols = []
    mem = {}

    def members(c):
        if c not in mem:
            (cx, cy, cz), _ = sim._coords("E" + c)
            coords = [np.asarray(cx, float), np.asarray(cy, float), np.asarray(cz, float)]
            mem[c] = _Members(sim, coords, sim._shape("E" + c), box)
        return mem[c]

    def push(c, w, sl, poles):
        for p in poles:
            pols.append(
                dict(
                    c=c,
                    sl=sl,
                    off=np.array([q.start for q in sl], dtype=np.int64),
                    s=np.ascontiguousarray(p.sigma * w),
                    P=np.zeros(w.shape, sim.dtype),
                    Pp=np.zeros(w.shape, sim.dtype),
                    k=cd_coeffs(p, sim.dt),
                    pole=p,
                )
            )

    for sh in sim.shapes:
        poles = tuple(getattr(sh, "poles", ()))
        if not poles:
            continue
        for p in poles:
            check_stable(p, sim.dt)
        for c in AX:
            M = members(c)
            if isinstance(sh, _PmlPiece):
                r = _weights(sim, c, 1, M, [M.add(sh.base)], sh.box)
            else:
                r = _weights(sim, c, 0, M, [M.add(sh)], None)
            if r is None:
                continue
            push(c, r[0], r[1], poles)
    for p in sim.bg_poles:
        check_stable(p, sim.dt)
    if sim.bg_poles:
        shell = [s for s in sim.shapes if isinstance(s, _PmlShell)]
        for c in AX:
            M = members(c)
            if shell:
                bases = []
                for sh in sim.shapes:
                    if isinstance(sh, _PmlPiece):
                        if sh.inner:
                            bases.append(sh.base)
                    elif not isinstance(sh, _PmlShell):
                        bases.append(sh)
                r = _weights(sim, c, 3, M, [M.add(b) for b in bases], shell[0].box)
            else:
                r = _weights(sim, c, 2, M, [M.add(s) for s in sim.shapes], None)
            if r is None:
                continue
            push(c, r[0], r[1], sim.bg_poles)
    sim.pols = pols
    return True
