"""Numba kernels for Sim3D (backend='numba'). Each kernel uses the same operation order as the numpy formulation in fdtd3d.Sim3D,
so results match the numpy backend to rounding (checked in tests/test_fdtd3d.py). Outer loops use prange across CPU cores."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


# prange indices may be unsigned; mixing them with int64 in branches promotes to float64, so always cast to int64
@njit(inline="always")
def _at(i, j, k, ax):
    if ax == 0:
        return np.int64(i)
    if ax == 1:
        return np.int64(j)
    return np.int64(k)


@njit(inline="always")
def _rep(i, j, k, ax, v):
    i, j, k, v = np.int64(i), np.int64(j), np.int64(k), np.int64(v)
    if ax == 0:
        return v, j, k
    if ax == 1:
        return i, v, k
    return i, j, v


@njit(parallel=True, cache=True)
def upd_fwd(Hp, E, ca, cb, d, b, sgn):
    """Hp ← ca·Hp − (sgn·cb)·(∂_b E) (node → half-node difference)."""
    n0, n1, n2 = Hp.shape
    oi, oj, ok = (1, 0, 0) if b == 0 else ((0, 1, 0) if b == 1 else (0, 0, 1))
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                m = _at(i, j, k, b)
                g = (E[i + oi, j + oj, k + ok] - E[i, j, k]) / d[m]
                Hp[i, j, k] = ca[m] * Hp[i, j, k] - (sgn * cb[m]) * g


@njit(parallel=True, cache=True)
def upd_bwd(Dp, H, ca, cb, dual, b, sgn, per, ph):
    """Dp ← ca·Dp + (sgn·cb)·(∂_b H) (half-node → node; zero at PEC ends, images on periodic axes)."""
    n0, n1, n2 = Dp.shape
    N = Dp.shape[b] - 1
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                m = _at(i, j, k, b)
                if m >= 1 and m <= N - 1:
                    g = (H[_rep(i, j, k, b, m)] - H[_rep(i, j, k, b, m - 1)]) / dual[m]
                elif per:
                    g0 = (H[_rep(i, j, k, b, 0)] - H[_rep(i, j, k, b, N - 1)] / ph) / dual[0]
                    g = g0 if m == 0 else g0 * ph
                else:
                    g = 0.0 * Dp[i, j, k]
                Dp[i, j, k] = ca[m] * Dp[i, j, k] + (sgn * cb[m]) * g


@njit(parallel=True, cache=True)
def add2(out, A, B):
    n0, n1, n2 = out.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                out[i, j, k] = A[i, j, k] + B[i, j, k]


@njit(parallel=True, cache=True)
def mul2(out, A, B):
    n0, n1, n2 = out.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                out[i, j, k] = A[i, j, k] * B[i, j, k]


@njit(inline="always")
def _psum(D, b, i, j, k, per, ph):
    """D_b(n+½e_b) + D_b(n−½e_b) at node (i, j, k) (same endpoint rules as Sim3D._pair_sum)."""
    m = _at(i, j, k, b)
    N = D.shape[b]
    if m >= 1 and m <= N - 1:
        return D[_rep(i, j, k, b, m)] + D[_rep(i, j, k, b, m - 1)]
    d0 = D[_rep(i, j, k, b, 0)]
    dl = D[_rep(i, j, k, b, N - 1)]
    if per:
        s = d0 + dl / ph
        return s if m == 0 else s * ph
    return d0 if m == 0 else dl


@njit(parallel=True, cache=True)
def dft_acc(acc, ph, P):
    """acc[f, i, j] += ph[f]·P[i, j] (flux-plane DFT accumulation; P already extracted for the selection)."""
    nf, n0, n1 = acc.shape
    for q in prange(n0):
        for j in range(n1):
            v = P[q, j]
            for f in range(nf):
                acc[f, q, j] += ph[f] * v


@njit(parallel=True, cache=True)
def offdiag(E, a, D1, b1, u1, per1, ph1, D2, b2, u2, per2, ph2, dual, d, mask, box):
    """E_a(n) += [T(n_a) + T(n_a+1)]/(4 d_a)·mask, T(node) = (u_ab1·P_b1 + u_ab2·P_b2)·dual_a.
    box = (i0, i1, j0, j1, k0, k1): compute only within this index range (u = 0 outside, so the increment is exactly 0)."""
    for i in prange(box[0], box[1]):
        for j in range(box[2], box[3]):
            for k in range(box[4], box[5]):
                na = _at(i, j, k, a)
                ii, jj, kk = _rep(i, j, k, a, na)
                T0 = (
                    u1[ii, jj, kk] * _psum(D1, b1, ii, jj, kk, per1, ph1)
                    + u2[ii, jj, kk] * _psum(D2, b2, ii, jj, kk, per2, ph2)
                ) * dual[na]
                ii, jj, kk = _rep(i, j, k, a, na + 1)
                T1 = (
                    u1[ii, jj, kk] * _psum(D1, b1, ii, jj, kk, per1, ph1)
                    + u2[ii, jj, kk] * _psum(D2, b2, ii, jj, kk, per2, ph2)
                ) * dual[na + 1]
                E[i, j, k] += (T0 + T1) / (4.0 * d[na]) * mask[i, j, k]


# ---------------------------------------------------------------------------
# pml_split='pml': split only inside the PML. F = full field, S = split part for the first derivative direction b1 (second part = F − S).
# Grid points where both derivative directions have ca = 1, cb = dt (σ = 0) get the plain Yee update and never touch S; other points use the split formulas.
# box = (lo1, hi1, lo2, hi2): "σ = 0" index intervals [lo, hi) along b1, b2.
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def upd_fwd2(F, S, E1, b1, ca1, cb1, d1, sg1, E2, b2, ca2, cb2, d2, sg2, box):
    """Two parts of H_c: (b1) −sg1·∂_b1 E1, (b2) −sg2·∂_b2 E2 (node → half-node)."""
    n0, n1, n2 = F.shape
    p0, p1, p2 = (1, 0, 0) if b1 == 0 else ((0, 1, 0) if b1 == 1 else (0, 0, 1))
    q0, q1, q2 = (1, 0, 0) if b2 == 0 else ((0, 1, 0) if b2 == 1 else (0, 0, 1))
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                m1 = _at(i, j, k, b1)
                m2 = _at(i, j, k, b2)
                g1 = (E1[i + p0, j + p1, k + p2] - E1[i, j, k]) / d1[m1]
                g2 = (E2[i + q0, j + q1, k + q2] - E2[i, j, k]) / d2[m2]
                if m1 >= box[0] and m1 < box[1] and m2 >= box[2] and m2 < box[3]:
                    F[i, j, k] = F[i, j, k] - (sg1 * cb1[m1]) * g1 - (sg2 * cb2[m2]) * g2
                else:
                    h1 = S[i, j, k]
                    h2 = F[i, j, k] - h1
                    h1 = ca1[m1] * h1 - (sg1 * cb1[m1]) * g1
                    h2 = ca2[m2] * h2 - (sg2 * cb2[m2]) * g2
                    S[i, j, k] = h1
                    F[i, j, k] = h1 + h2


@njit(inline="always")
def _gbwd(H, i, j, k, b, N, dual, per, ph, zero):
    """Half-node → node difference (same endpoint rules as upd_bwd); zero unifies the return type."""
    m = _at(i, j, k, b)
    if m >= 1 and m <= N - 1:
        return (H[_rep(i, j, k, b, m)] - H[_rep(i, j, k, b, m - 1)]) / dual[m]
    if per:
        g0 = (H[_rep(i, j, k, b, 0)] - H[_rep(i, j, k, b, N - 1)] / ph) / dual[0]
        return g0 if m == 0 else g0 * ph
    return zero


@njit(parallel=True, cache=True)
def upd_bwd2(
    F, S, H1, b1, ca1, cb1, dual1, sg1, per1, ph1, H2, b2, ca2, cb2, dual2, sg2, per2, ph2, box
):
    """Two parts of D_c: (b1) +sg1·∂_b1 H1, (b2) +sg2·∂_b2 H2 (half-node → node)."""
    n0, n1, n2 = F.shape
    N1 = F.shape[b1] - 1
    N2 = F.shape[b2] - 1
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                zero = 0.0 * F[i, j, k]
                m1 = _at(i, j, k, b1)
                m2 = _at(i, j, k, b2)
                g1 = _gbwd(H1, i, j, k, b1, N1, dual1, per1, ph1, zero)
                g2 = _gbwd(H2, i, j, k, b2, N2, dual2, per2, ph2, zero)
                if m1 >= box[0] and m1 < box[1] and m2 >= box[2] and m2 < box[3]:
                    F[i, j, k] = F[i, j, k] + (sg1 * cb1[m1]) * g1 + (sg2 * cb2[m2]) * g2
                else:
                    h1 = S[i, j, k]
                    h2 = F[i, j, k] - h1
                    h1 = ca1[m1] * h1 + (sg1 * cb1[m1]) * g1
                    h2 = ca2[m2] * h2 + (sg2 * cb2[m2]) * g2
                    S[i, j, k] = h1
                    F[i, j, k] = h1 + h2


# ---------------------------------------------------------------------------
# CFS stretched-coordinate PML (pml_disp='cfs'): S, R = ψ for the two derivative directions.
# Interior points (inside box) are formula-identical to upd_fwd2/upd_bwd2; elsewhere ψ_d' = cp_d·ψ_d + cg_d·g_d,
# F' = F ∓ (sg_d·Δt)·(g_d − ψ_d') (− for H, + for D).
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def upd_fwd2c(F, S, R, E1, b1, cp1, cg1, cb1, d1, sg1, E2, b2, cp2, cg2, cb2, d2, sg2, box, dt):
    n0, n1, n2 = F.shape
    p0, p1, p2 = (1, 0, 0) if b1 == 0 else ((0, 1, 0) if b1 == 1 else (0, 0, 1))
    q0, q1, q2 = (1, 0, 0) if b2 == 0 else ((0, 1, 0) if b2 == 1 else (0, 0, 1))
    k1 = sg1 * dt
    k2 = sg2 * dt
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                m1 = _at(i, j, k, b1)
                m2 = _at(i, j, k, b2)
                g1 = (E1[i + p0, j + p1, k + p2] - E1[i, j, k]) / d1[m1]
                g2 = (E2[i + q0, j + q1, k + q2] - E2[i, j, k]) / d2[m2]
                if m1 >= box[0] and m1 < box[1] and m2 >= box[2] and m2 < box[3]:
                    F[i, j, k] = F[i, j, k] - (sg1 * cb1[m1]) * g1 - (sg2 * cb2[m2]) * g2
                else:
                    s1 = cp1[m1] * S[i, j, k] + cg1[m1] * g1
                    s2 = cp2[m2] * R[i, j, k] + cg2[m2] * g2
                    S[i, j, k] = s1
                    R[i, j, k] = s2
                    F[i, j, k] = F[i, j, k] - k1 * (g1 - s1) - k2 * (g2 - s2)


@njit(parallel=True, cache=True)
def upd_bwd2c(
    F,
    S,
    R,
    H1,
    b1,
    cp1,
    cg1,
    cb1,
    dual1,
    sg1,
    per1,
    ph1,
    H2,
    b2,
    cp2,
    cg2,
    cb2,
    dual2,
    sg2,
    per2,
    ph2,
    box,
    dt,
):
    n0, n1, n2 = F.shape
    N1 = F.shape[b1] - 1
    N2 = F.shape[b2] - 1
    k1 = sg1 * dt
    k2 = sg2 * dt
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                zero = 0.0 * F[i, j, k]
                m1 = _at(i, j, k, b1)
                m2 = _at(i, j, k, b2)
                g1 = _gbwd(H1, i, j, k, b1, N1, dual1, per1, ph1, zero)
                g2 = _gbwd(H2, i, j, k, b2, N2, dual2, per2, ph2, zero)
                if m1 >= box[0] and m1 < box[1] and m2 >= box[2] and m2 < box[3]:
                    F[i, j, k] = F[i, j, k] + (sg1 * cb1[m1]) * g1 + (sg2 * cb2[m2]) * g2
                else:
                    s1 = cp1[m1] * S[i, j, k] + cg1[m1] * g1
                    s2 = cp2[m2] * R[i, j, k] + cg2[m2] * g2
                    S[i, j, k] = s1
                    R[i, j, k] = s2
                    F[i, j, k] = F[i, j, k] + k1 * (g1 - s1) + k2 * (g2 - s2)


@njit(parallel=True, cache=True)
def pol_cd(P, Pp, E, s, D, off, ginv, g1, oden, o):
    """Dispersive polarization CD update (same formulas and ordering as Meep lorentzian_susceptibility::update_P), then subtract the new P from D.
    P, Pp, s are bounding-box arrays; E, D are full component arrays; off is the bounding-box origin."""
    n0, n1, n2 = P.shape
    for i in prange(n0):
        for j in range(n1):
            for k in range(n2):
                pc = P[i, j, k]
                pn = ginv * (
                    pc * (2 - oden)
                    - g1 * Pp[i, j, k]
                    + o * (s[i, j, k] * E[off[0] + i, off[1] + j, off[2] + k])
                )
                Pp[i, j, k] = pc
                P[i, j, k] = pn
                D[off[0] + i, off[1] + j, off[2] + k] -= pn
