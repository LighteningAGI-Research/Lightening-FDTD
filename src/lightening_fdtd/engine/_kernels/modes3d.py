"""Cross-section full-vector finite-difference eigenmodes (M1), mode sources (M2), mode decomposition (M3).

Coordinates: propagation axis a, transverse (b, c) = (a+1, a+2) cyclic (same order as Sim3D flux planes). The port cross-section sits at a-node k,
window = b-nodes [b0, b1] × c-nodes [c0, c1]; window boundaries are PEC (tangential E = 0).

M1 discretization (the 3D Yee scheme itself, with ∂_a replaced by iκ):
  - Fields take continuous-extension phasors e^{iβa} at their own a positions (E_t at node k, H_t at half-nodes); Yee forward/backward differences ∂_a → iκ,
    κ = (2/Δ_a)·sin(βΔ_a/2); leapfrog in time replaces ω in the frequency-domain equations by ω̃ = (2/Δt)·sin(ωΔt/2).
    Hence (κ, fields) solved with ω̃ are the exact discrete modes of the straight waveguide at that frequency (no approximation beyond the discretization).
  - Transverse differences, ε⁻¹ (including subpixel diagonal entries, the OFFDIAG template of transverse off-diagonal u_bc, PEC masks) are elementwise formula-identical to Sim3D
    (generated with a 3-layer-a slab Sim3D, see plane_data). The waveguide is uniform along a at the port, u_ab = u_ac = 0 (checked).
  - Dispersion: E = U(D − P), P = X(ω)E (X is each pole's σ_pt·χ_CD(ω), pointwise), i.e. (I + U X)E = U D.
  - Unknowns y = [E_b, E_c, H_b, H_c, D_b, D_c], linear generalized eigenproblem A y = κ B y (B zero on D rows),
    shift-invert (A − σB)⁻¹B, σ = ω·max√ε; take the TE-like mode with largest κ (dominant field component is the horizontal transverse one).
  - Criterion 2's n_eff uses continuous ω and continuous β (κ is β): n_eff = κ/ω (transverse discretization only, comparable with MPB).
M3: flux-plane DFT (E at node k, H interpolated from k±½ with hw). A forward mode appears on the plane as (e, γ₊h), backward as (e, −γ₋h),
  γ± = w₋e^{∓iβΔ/2} + w₊e^{±iβΔ/2}. α = Σw(E_b h̄_c − E_c h̄_b) = (a₊ + a₋)N, β = Σw(ē_b H_c − ē_c H_b) = (a₊γ₊ − a₋γ₋)N̄,
  N = Σw(e_b h̄_c − e_c h̄_b). Modes normalized to ½Re(γ̄₊N) = 1 (forward unit power); |a|² is power.
M2: TF/SF-style one-way injection (total field on the a ≥ k side). D_b(k) −= Δt·J_b/Δ̃_a, J_b = −H_c^inc(k−½), J_c = H_b^inc(k−½);
  H(k−½) −= Δt·M/Δ_a, M_b = E_c^inc(k), M_c = −E_b^inc(k) (same signs as continuous J = n̂×H, M = −n̂×E).
  Broadband: solve the discrete mode once at each of Q frequencies (covering the pulse spectrum ±3σ); SVD of [E^inc; H^inc(k−½)] gives low-rank spatial templates,
  coefficients interpolated in frequency, time signal ζ_r(t) = 2∫₀^∞ Ŝ(f)c_r(f)e^{−2πift}df (FFT), field = Re Σ_r U_r ζ_r(t).
  The injected field is then the exact discrete mode at every frequency; backward leakage reduces to interpolation error.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from . import sparse_lu
from ._mode_worker import blas_threads_clamped, strip_cfg_for_worker
from .fdtd3d import AX, Sim3D, _plane
from .mesh import RectilinearMesh

# ---------------------------------------------------------------------------
# Cross-section data
# ---------------------------------------------------------------------------


def _trap(x):
    mid = 0.5 * (x[1:] + x[:-1])
    return np.diff(np.concatenate([[x[0]], mid, [x[-1]]]))


def plane_data(
    lines,
    shapes,
    eps_bg,
    averaging,
    axis,
    k,
    win,
    dt,
    bg_poles=(),
    pml=None,
    pml_alpha=4.0,
    bend_radius=None,
    bend_center=0.0,
    cfg=None,
):
    """Discrete data of the port cross-section. lines: global grid lines (xyz); axis: propagation axis index; k: a-node index;
    win = (b0, b1, c0, c1): window b, c node indices (endpoints included); bg_poles: background dispersion poles (as in Sim3D). Returns a dict.

    pml (optional): PML thickness on the four window edges (t_b_lo, t_b_hi, t_c_lo, t_c_hi) (µm, 0 = that edge stays PEC). Default None:
    PEC all around the window (old behavior, bitwise unchanged). PML uses a frequency-independent complex coordinate stretch s(ρ) = 1 + i·pml_alpha·(ρ/t)² (ρ = depth into the PML,
    outer edge still PEC-backed); it enters only the transverse derivative operators of the mode solve (build_ops), not materials or integration weights.
    Round-trip reflection of an outgoing wave with transverse wavenumber k_t is about exp(−2·k_t·pml_alpha·t/3). Use: read radiation / substrate leakage loss (neff_im).

    bend_radius (optional, bent waveguides / Ring): conformal map x = R·ln(ρ/R), y = R·φ turns the straight cross-section into a bend of radius R
    centered at b = bend_center: ε(b) → ε(b)·exp(2(b − bend_center)/R) (Heiblum–Harris; b is the radial coordinate away from the center,
    outer side b > bend_center). After mapping, E_xx + E_yy + k0²ε·e^{2x/R}E = 0 separates e^{iβy} and **the eigenvalue is the physical β**
    (not βR as in some formulations), so neff / neff_im are directly the original cross-section's quantities, no conversion needed. PML on the outer side (pml's b_hi)
    reads out bend radiation loss: neff_im > 0; power decays per radian as e^{−2·Im(β)·R·φ}.
    For a z-invariant slab cross-section with E along c this is an exact transform (tests use it for a 1D analytic reference); on strip waveguides it is a conformal approximation."""
    a = axis
    b, c = (a + 1) % 3, (a + 2) % 3
    b0, b1, c0, c1 = win
    g = [np.asarray(l, float) for l in lines]
    if not (1 <= k <= g[a].size - 2):
        raise ValueError("Port node must lie inside the interior along axis a")
    da = np.diff(g[a])
    # tolerance includes a coordinate-magnitude term: grid lines are floats lo+i·h; for large |x| adjacent steps can differ by several ulp(x).
    # With only 1e-12·h, r40 misreports ~10 % of lines at x>125 µm (F r40 port 167.5, EC long taper always hits it); loosening affects only the check, not values.
    tol = 1e-12 * da[k] + 8 * np.finfo(float).eps * max(abs(g[a][k - 1]), abs(g[a][k + 1]))
    if abs(da[k - 1] - da[k]) > tol:
        raise ValueError(
            "Grid spacing along axis a must be equal on both sides of the port (uniform port region)"
        )
    L = [None] * 3
    L[a] = g[a][k - 1 : k + 2]
    L[b] = g[b][b0 : b1 + 1]
    L[c] = g[c][c0 : c1 + 1]
    s = Sim3D(
        RectilinearMesh(L, pml=[(0, 0)] * 3),
        shapes,
        eps_bg,
        averaging,
        dt=dt,
        bg_poles=bg_poles,
        cfg=cfg,
    )
    Ea, Eb, Ec = "E" + AX[a], "E" + AX[b], "E" + AX[c]
    inv = {"a": _plane(s.inv[Ea], a, 1), "b": _plane(s.inv[Eb], a, 1), "c": _plane(s.inv[Ec], a, 1)}
    if bend_radius is not None:
        R = float(bend_radius)
        if not (np.isfinite(R) and R > 0):
            raise ValueError("bend_radius must be a positive finite radius")
        fn = np.exp((L[b] - float(bend_center)) / R)  # b nodes (nb+1)
        fh = np.exp((0.5 * (L[b][1:] + L[b][:-1]) - float(bend_center)) / R)  # b half-nodes (nb)
        inv["b"] = inv["b"] / fh[:, None]
        inv["c"] = inv["c"] / fn[:, None]
        inv["a"] = inv["a"] / fn[:, None]
    key = lambda p, q: (min(p, q), max(p, q))  # noqa: E731
    zero = np.zeros((b1 - b0 + 1, c1 - c0 + 1))
    u = s.u.get(key(b, c))
    ubc = _plane(u, a, 1) if u is not None else zero
    for kk in (key(a, b), key(a, c)):
        if kk in s.u and np.max(np.abs(s.u[kk])) > 1e-12:
            raise ValueError(
                "Non-zero u_ab / u_ac near port cross-section (waveguide varies along axis a)"
            )
    # dispersion poles: one (σ_pt plane array, pole) pair per E component per pole
    pol = {"a": [], "b": [], "c": []}
    for q in s.pols:
        cc = q["c"]
        full = np.zeros(s._shape("E" + cc))
        full[q["sl"]] = q["s"]
        nm = {AX[a]: "a", AX[b]: "b", AX[c]: "c"}[cc]
        pol[nm].append((_plane(full, a, 1), q["pole"]))
    if bend_radius is not None:  # ε → ε·f ⇒ 1/ε → (1/ε)/f, χ → χ·f (ε = ε∞ + χ)
        for nm, ff in (("b", fh), ("c", fn), ("a", fn)):
            pol[nm] = [(arr * ff[:, None], q) for arr, q in pol[nm]]
    db, dc = np.diff(L[b]), np.diff(L[c])
    dual = lambda d: np.concatenate([[d[0] / 2], 0.5 * (d[:-1] + d[1:]), [d[-1] / 2]])  # noqa: E731
    pd = dict(
        axis=a,
        k=k,
        win=tuple(win),
        da=float(da[k]),
        db=db,
        dc=dc,
        dualb=dual(db),
        dualc=dual(dc),
        lb=L[b],
        lc=L[c],
        inv=inv,
        ubc=ubc,
        pol=pol,
        dt=float(dt),
        cfg=s.cfg,
        wb=np.outer(db, _trap(L[c])),
        wc=np.outer(_trap(L[b]), dc),
    )
    if pml is not None:
        pd.update(_pml_stretch(L[b], L[c], pml, pml_alpha))
    if bend_radius is not None:
        pd["bend"] = dict(radius=float(bend_radius), center=float(bend_center))
    return pd


def _pml_stretch(lb, lc, pml, alpha):
    """Stretch factors of the port PML: nodes (sb_n, sc_n) and half-nodes (sb_h, sc_h), plus PML masks at E_b / E_c positions."""
    tb0, tb1, tc0, tc1 = (float(t) for t in pml)
    if min(tb0, tb1, tc0, tc1) < 0:
        raise ValueError("pml thickness cannot be negative")
    if not alpha > 0:
        raise ValueError("pml_alpha must be positive")

    def depth(x, l0, l1, t0, t1):
        r0 = np.where(t0 > 0, np.clip((l0 + t0 - x) / (t0 if t0 > 0 else 1.0), 0.0, None), 0.0)
        r1 = np.where(t1 > 0, np.clip((x - (l1 - t1)) / (t1 if t1 > 0 else 1.0), 0.0, None), 0.0)
        return np.maximum(r0, r1)  # normalized depth ρ/t ∈ [0, 1]

    hb, hc = 0.5 * (lb[1:] + lb[:-1]), 0.5 * (lc[1:] + lc[:-1])
    if tb0 + tb1 >= lb[-1] - lb[0] or tc0 + tc1 >= lc[-1] - lc[0]:
        raise ValueError("pml is thicker than the port window")
    rb_n, rb_h = depth(lb, lb[0], lb[-1], tb0, tb1), depth(hb, lb[0], lb[-1], tb0, tb1)
    rc_n, rc_h = depth(lc, lc[0], lc[-1], tc0, tc1), depth(hc, lc[0], lc[-1], tc0, tc1)
    s = lambda r: 1.0 + 1j * alpha * r**2  # noqa: E731
    in_b = np.logical_or.outer(rb_h > 0, rc_n > 0)  # E_b: (b half-node, c node)
    in_c = np.logical_or.outer(rb_n > 0, rc_h > 0)  # E_c: (b node, c half-node)
    return dict(
        pml=(tb0, tb1, tc0, tc1),
        pml_alpha=float(alpha),
        sb_n=s(rb_n),
        sb_h=s(rb_h),
        sc_n=s(rc_n),
        sc_h=s(rc_h),
        pml_mask_b=in_b,
        pml_mask_c=in_c,
        pml_depth=(rb_n, rb_h, rc_n, rc_h),
    )


def _pml_restretch(pd, alpha):
    """Same port cross-section with a different PML strength (stretch factors only); for the PML-insensitivity check."""
    rb_n, rb_h, rc_n, rc_h = pd["pml_depth"]
    s = lambda r: 1.0 + 1j * alpha * r**2  # noqa: E731
    q = dict(pd)
    q.update(pml_alpha=float(alpha), sb_n=s(rb_n), sb_h=s(rb_h), sc_n=s(rc_n), sc_h=s(rc_h))
    return q


def _chi_cd(pole, f, dt):
    w = 2 * np.pi * pole.f0
    g = 2 * np.pi * pole.gamma
    s2 = (2 / dt * np.sin(np.pi * f * dt)) ** 2
    s1 = np.sin(2 * np.pi * f * dt) / dt
    return w * w / ((w * w if pole.lorentz else 0.0) - s2 - 1j * g * s1)


def _chi_cont(pole, f):
    return pole.eps(f) / pole.sigma


# ---------------------------------------------------------------------------
# Eigen solve
# ---------------------------------------------------------------------------


def _fwd(n, d):
    i = np.arange(n)
    return sp.csr_matrix(
        (np.concatenate([-1 / d, 1 / d]), (np.concatenate([i, i]), np.concatenate([i, i + 1]))),
        shape=(n, n + 1),
    )


def _bwd(n, dual):
    j = np.arange(1, n)
    return sp.csr_matrix(
        (
            np.concatenate([1 / dual[j], -1 / dual[j]]),
            (np.concatenate([j, j]), np.concatenate([j, j - 1])),
        ),
        shape=(n + 1, n),
    )


def _pairsum(n):
    """Half-nodes (n) → nodes (n+1): S[k] = D[k] + D[k−1] (endpoints take one side only)."""
    r, cidx = [], []
    for k in range(n + 1):
        if k < n:
            r.append(k)
            cidx.append(k)
        if k >= 1:
            r.append(k)
            cidx.append(k - 1)
    return sp.csr_matrix((np.ones(len(r)), (r, cidx)), shape=(n + 1, n))


def _avg4(n, d):
    """Nodes (n+1) → half-nodes (n): (T[j] + T[j+1])/(4 d_j)."""
    i = np.arange(n)
    return sp.csr_matrix(
        (
            np.concatenate([1 / (4 * d), 1 / (4 * d)]),
            (np.concatenate([i, i]), np.concatenate([i, i + 1])),
        ),
        shape=(n, n + 1),
    )


def build_ops(pd):
    nb, nc = pd["db"].size, pd["dc"].size
    I = lambda n: sp.identity(n, format="csr")  # noqa: E731
    K = sp.kron
    db, dc, dub, duc = pd["db"], pd["dc"], pd["dualb"], pd["dualc"]
    # port PML: derivative-operator steps multiplied by stretch factors (primary steps at half-nodes, dual steps at nodes). Without PML, the same arrays as the old code.
    if "sb_h" in pd:
        sdb, sdc, sdub, sduc = db * pd["sb_h"], dc * pd["sc_h"], dub * pd["sb_n"], duc * pd["sc_n"]
    else:
        sdb, sdc, sdub, sduc = db, dc, dub, duc
    ops = dict(nb=nb, nc=nc)
    ops["Bb"] = K(_bwd(nb, sdub), I(nc + 1), format="csr")  # H_c (nb, nc+1) → nodes
    ops["Bc"] = K(I(nb + 1), _bwd(nc, sduc), format="csr")  # H_b (nb+1, nc) → nodes
    ops["Gb"] = K(_fwd(nb, sdb), I(nc + 1), format="csr")  # E_a nodes → (nb, nc+1)
    ops["Gc"] = K(I(nb + 1), _fwd(nc, sdc), format="csr")  # E_a nodes → (nb+1, nc)
    ops["Fb"] = K(_fwd(nb, sdb), I(nc), format="csr")  # E_c (nb+1, nc) → H_a (nb, nc)
    ops["Fc"] = K(I(nb), _fwd(nc, sdc), format="csr")  # E_b (nb, nc+1) → H_a
    ops["Cc"] = K(I(nb), _bwd(nc, sduc), format="csr")  # H_a → (nb, nc+1)
    ops["Cb"] = K(_bwd(nb, sdub), I(nc), format="csr")  # H_a → (nb+1, nc)
    inv = pd["inv"]
    mb = (inv["b"] != 0).astype(float).ravel()
    mc = (inv["c"] != 0).astype(float).ravel()
    u = pd["ubc"]
    # E_b ← D_c: T = u·dual_b·(D_c(c+½) + D_c(c−½)), E_b = (T[j] + T[j+1])/(4 d_b)
    Tb = sp.diags((u * dub[:, None]).ravel()) @ K(I(nb + 1), _pairsum(nc))
    ops["Obc"] = sp.diags(mb) @ K(_avg4(nb, db), I(nc + 1)) @ Tb
    Tc = sp.diags((u * duc[None, :]).ravel()) @ K(_pairsum(nb), I(nc + 1))
    ops["Ocb"] = sp.diags(mc) @ K(I(nb + 1), _avg4(nc, dc)) @ Tc
    return ops


def _X(pd, comp, f, dt, discrete=True):
    out = np.zeros(pd["inv"][comp].shape, complex)
    for arr, pole in pd["pol"][comp]:
        out = out + arr * (_chi_cd(pole, f, dt) if discrete else _chi_cont(pole, f))
    return out


_K_LEGACY = 4  # nev of the old solve_mode. The default path first solves at k=_K_LEGACY: ARPACK's k changes rounding
# (k=4 vs k=8: κ bitwise identical, eigenvectors differ by 6e-16); filter by pol/mode at the old order first,
# escalate to nev only when nothing matches, so old cases' S-parameters stay bitwise unchanged.


def _mode_matrix(pd, f, discrete, ops, n_hi, factor=True):
    """Assemble the shift-invert operator (A − σB)⁻¹B. Returns a context dict.
    pd's axial dispersion, subpixel terms and PEC masks all enter A here; f enters only through χ(ω̃) and ω̃.
    factor=False assembles A only, no LU (lu=None; the PML-insensitivity check needs only A)."""
    nb, nc = ops["nb"], ops["nc"]
    dt, da = pd["dt"], pd["da"]
    w = 2 * np.pi * f
    wt = (2 / dt) * np.sin(w * dt / 2) if discrete else w
    inv = pd["inv"]
    Xa, Xb, Xc = (_X(pd, q, f, dt, discrete) for q in "abc")
    cplx = any(np.any(np.abs(np.imag(X)) > 0) for X in (Xa, Xb, Xc))
    pml = "sb_h" in pd  # port PML: operator is complex (plane_data's pml)
    dtype = complex if (cplx or pml) else float
    if not cplx:
        Xa, Xb, Xc = (np.real(X) for X in (Xa, Xb, Xc))
    ia = inv["a"] / (1 + inv["a"] * Xa)
    Ia = sp.diags(ia.ravel())
    n1, n2 = nb * (nc + 1), (nb + 1) * nc
    U = sp.bmat(
        [[sp.diags(inv["b"].ravel()), ops["Obc"]], [ops["Ocb"], sp.diags(inv["c"].ravel())]],
        format="csr",
    )
    Xt = sp.diags(np.concatenate([Xb.ravel(), Xc.ravel()]))
    Bb, Bc, Gb, Gc, Fb, Fc, Cb, Cc = (
        ops[k] for k in ("Bb", "Bc", "Gb", "Gc", "Fb", "Fc", "Cb", "Cc")
    )
    E1, E2 = sp.identity(n1), sp.identity(n2)
    # rows: E_b, E_c, H_b, H_c, (constraints) D_b/D_c; columns: E_b, E_c, H_b, H_c, D_b, D_c
    R_Eb = [None, None, -(1 / wt) * (Gb @ Ia @ Bc), wt * E1 + (1 / wt) * (Gb @ Ia @ Bb), None, None]
    R_Ec = [None, None, -wt * E2 - (1 / wt) * (Gc @ Ia @ Bc), (1 / wt) * (Gc @ Ia @ Bb), None, None]
    R_Hb = [(1 / wt) * (Cb @ Fc), -(1 / wt) * (Cb @ Fb), None, None, None, -wt * E2]
    R_Hc = [(1 / wt) * (Cc @ Fc), -(1 / wt) * (Cc @ Fb), None, None, wt * E1, None]
    IUX = (sp.identity(n1 + n2) + U @ Xt).tocsr()
    R_C1 = [-IUX[:n1, :n1], -IUX[:n1, n1:], None, None, U[:n1, :n1], U[:n1, n1:]]
    R_C2 = [-IUX[n1:, :n1], -IUX[n1:, n1:], None, None, U[n1:, :n1], U[n1:, n1:]]
    A = sp.bmat([R_Eb, R_Ec, R_Hb, R_Hc, R_C1, R_C2], format="csc").astype(dtype)
    ntot = A.shape[0]
    bd = np.zeros(ntot)
    bd[: 2 * (n1 + n2)] = 1.0
    if n_hi is None:
        nmax = 0.0
        for q, X in zip("abc", (Xa, Xb, Xc)):
            ok = inv[q] > 0
            if ok.any():
                nmax = max(nmax, float(np.max(1.0 / inv[q][ok] + np.real(X)[ok])))
        n_hi = float(np.sqrt(nmax))
    sig = wt * n_hi
    lu = None
    if factor:
        Ms = (A - sig * sp.diags(bd)).tocsc()
        # port PML (complex): multithreaded PARDISO (when MKL is present, sparse_lu); default PEC path still uses SuperLU, bitwise unchanged
        lu = sparse_lu.factor(Ms, pd.get("cfg")) if pml else sla.splu(Ms)
    # upper bound of material loss on the cross-section, max|Im ε| (dispersion poles only; strictly 0 when lossless, propagation criterion falls back to the old form, see _arpack_pairs)
    im_eps = (
        max(float(np.max(np.abs(np.imag(X)))) if np.size(X) else 0.0 for X in (Xa, Xb, Xc))
        if cplx
        else 0.0
    )
    # pointwise Im ε (grid of each E component): criterion (2) uses it for "the loss the mode field actually sees"; on strongly absorbing
    # cross-sections (metal / heavy doping) this is much tighter than max|Im ε| (see _arpack_pairs (2)). All zero when lossless.
    imX = {q: np.imag(X) for q, X in zip("abc", (Xa, Xb, Xc))}
    return dict(
        lu=lu,
        bd=bd,
        ntot=ntot,
        sig=sig,
        dtype=dtype,
        n1=n1,
        n2=n2,
        nb=nb,
        nc=nc,
        wt=float(wt),
        da=da,
        im_eps=im_eps,
        imX=imX,
        pml=pml,
        f=float(f),
        discrete=discrete,
        n_hi_arg=n_hi,
        A=A if (pml or not factor) else None,
    )


_LOSS_SAFETY = 4.0  # safety factor of the lossy guided-mode criterion, see _arpack_pairs
_LOSS_FIELD = (
    True  # criterion (2)'s material-loss tolerance uses mode-field-weighted Im ε (not max|Im ε|)
)
_PML_TOL = 1e-2  # with port PML, allowed |Im κ|/Re κ cap for leaky / radiation modes (see _arpack_pairs (3))
_PML_FRAC = 0.5  # with port PML, cap on the fraction of transverse E power inside the PML (prefilter: above it = PML mode)
_PML_RECHECK = (
    2.0  # PML-insensitivity check: multiply pml_alpha by this factor and see whether κ moves
)
_PML_STAB_RE = 2e-5  # cap on first-order relative Re κ change for physical modes (measured: physical ≤3.5e-6, substrate / radiation / PML-touching ≥1.2e-4; geometric midpoint)


def _mode_loss(ctx, y, pd):
    """(Im ε, Re ε) weighted by the eigenvector's transverse E power — "the material the mode field actually sees".
    Compared with max|Im ε|, on strongly absorbing cross-sections (metal, heavy doping) the tolerance is not inflated just because
    some absorber sits somewhere in the window; evanescent / cutoff modes' Im κ comes from κ² itself, not material, and is rejected by criterion (2).
    Re ε is pointwise Re(1/inv) from inv (=1/ε); PEC points (inv=0) are excluded from the denominator."""
    n1, n2 = ctx["n1"], ctx["n2"]
    eb, ec = y[:n1], y[n1 : n1 + n2]
    ab, ac = np.abs(eb) ** 2, np.abs(ec) ** 2
    wb, wc = pd["wb"].ravel(), pd["wc"].ravel()
    invb, invc = pd["inv"]["b"].ravel(), pd["inv"]["c"].ravel()
    mb, mc = invb != 0, invc != 0
    im_b = ctx["imX"]["b"].ravel()
    im_c = ctx["imX"]["c"].ravel()
    num_i = float(np.sum(wb * ab * im_b) + np.sum(wc * ac * im_c))
    eb_b = np.zeros_like(invb, dtype=float)
    eb_c = np.zeros_like(invc, dtype=float)
    eb_b[mb] = np.real(1 / invb[mb])
    eb_c[mc] = np.real(1 / invc[mc])
    num_r = float(np.sum(wb * ab * eb_b) + np.sum(wc * ac * eb_c))
    den = float(np.sum(wb * ab) + np.sum(wc * ac))
    return (num_i / den, num_r / den) if den > 0 else (0.0, 0.0)


def _k_first(ctx, kreq):
    """Order solved first. No PML: old order min(nev, _K_LEGACY), keeping the default path bitwise unchanged;
    with PML (new interface, no bitwise constraint): nev directly, saving one ARPACK run and one final filter."""
    return kreq if ctx.get("pml") else min(_K_LEGACY, kreq)


def _pml_stable(ctx, pd, cand, k):
    """PML-insensitivity check (first-order perturbation): A₂ is the operator at pml_alpha·_PML_RECHECK (assembled only, not factored),
    Δκ ≈ xᴴ(A₂ − A₁)y / xᴴBy, y the right eigenvector, x the left eigenvector.
    Left eigenvectors come from the conjugate-transpose solve of the same LU, one adjoint ARPACK run at the same shift σ (same k as forward, same spectrum), paired by κ.
    Complex coordinate stretching is a change of variables for fields decaying in the PML, so physical modes' ∂κ/∂α retains only discretization error; left vectors are mandatory (non-normal operator):
    with the yᴴ Rayleigh quotient, leaky modes also show a spurious 2.8e-4 change.
    Measurements (first-order perturbation vs exact α doubling): all decisions agree;
    first-order values are ~0.5× the exact finite difference; physical modes |ΔRe/Re| ≤ 3.5e-6, substrate / radiation / modes whose field tail enters the PML ≥ 1.2e-4.
    The criterion uses Re κ only: relative Im κ change is reported as pml_im_change in solve_mode results (large = neff_im contains spurious PML loss).
    If left-right pairing fails (no such κ in the adjoint batch, never observed), fall back to the exact method: separate shift-invert on A₂ at κ.
    Returns [(ok, |ΔIm|/|Im|, ΔRe/Re)]."""
    if "_pml_dA" not in ctx:
        pd2 = _pml_restretch(pd, pd["pml_alpha"] * _PML_RECHECK)
        A2 = _mode_matrix(
            pd2, ctx["f"], ctx["discrete"], build_ops(pd2), ctx["n_hi_arg"], factor=False
        )["A"]
        ctx["_pml_A2"] = A2
        ctx["_pml_dA"] = (A2 - ctx["A"]).tocsr()
    dA = ctx["_pml_dA"]
    ntot, bd, lu = ctx["ntot"], ctx["bd"], ctx["lu"]
    left = ctx.get("_pml_left")
    if left is None or left[0] < k:
        opH = sla.LinearOperator(
            (ntot, ntot), matvec=lambda x: lu.solve(bd * x, trans="H"), dtype=complex
        )
        muH, X = sla.eigs(
            opH, k=k, which="LM", v0=(np.ones(ntot) * bd).astype(complex), tol=1e-13, maxiter=20000
        )
        left = (k, np.conj(ctx["sig"] + 1 / muH), X)
        ctx["_pml_left"] = left
    _, kH, X = left
    out = []
    for q in cand:
        kq, y = q["kappa"], q["y"]
        j = int(np.argmin(np.abs(kH - kq)))
        if abs(kH[j] - kq) <= 1e-8 * abs(kq):
            x = X[:, j]
            dk = np.vdot(x, dA @ y) / np.vdot(x, bd * y)
        else:
            A2 = ctx["_pml_A2"]
            lu1 = sparse_lu.factor((A2 - kq * sp.diags(bd)).tocsc(), pd.get("cfg"))
            op1 = sla.LinearOperator(
                (ntot, ntot), matvec=lambda v, lu1=lu1: lu1.solve(bd * v), dtype=complex
            )
            mu1 = sla.eigs(
                op1,
                k=1,
                which="LM",
                v0=(np.ones(ntot) * bd).astype(complex),
                tol=1e-13,
                maxiter=20000,
                return_eigenvectors=False,
            )
            dk = 1 / mu1[0]
        out.append(
            (
                bool(abs(np.real(dk)) <= _PML_STAB_RE * np.real(kq)),
                float(abs(np.imag(dk)) / max(abs(np.imag(kq)), 1e-300)),
                float(np.real(dk) / np.real(kq)),
            )
        )
    return out


def _arpack_pairs(ctx, pd, k, prop_tol=1e-4, pml_leaky=False, lossy_ok=False):
    """Solve k eigenpairs. Returns (kap_all: all converged eigenvalues' Re(κ) descending, pairs: propagating eigenpairs by Re(κ) descending).
    Propagation criterion: Re(κ) > 0 and one of:
      (1) |Im(κ)| ≤ prop_tol·|κ| (old criterion);
      (2) 2·Re(κ)·|Im(κ)| ≤ _LOSS_SAFETY·ω̃²·max|Im ε| (attenuation allowed by material loss).
    Origin of (2): a guided mode's Im(κ²) = 2·Re κ·Im κ comes from material absorption; perturbation theory gives Im(β²) ≈ k²·∫Im ε|E|²/∫|E_t|²·(group-velocity correction),
    for Si wire waveguides this ratio is ≤ ~1 (neff·n_g/n_core² ≈ 0.83), factor 4 leaves margin; evanescent/cutoff modes have Im(κ²) ~ |κ²|, far larger.
    On lossless cross-sections (χ all real, max|Im ε| = 0), (2) holds only when Im κ = 0, which (1) already covers → filtering is bitwise identical to the old code.
    The default prop_tol used to reject lossy guided modes (e.g. Si slab TM0 with Im ε 0.01, Im κ/Re κ ≈ 3e-4) as non-propagating and silently pick another branch.
    With port PML (plane_data's pml), additionally:
      (3) |Im(κ)| ≤ _PML_TOL·Re(κ): leakage / radiation loss has no material bound, relaxed to 1e-2 (Im neff ≈ 0.03, ~1 dB/µm);
      prefilter: fraction of transverse E power inside the PML ≤ _PML_FRAC;
      final filter: PML insensitivity (_pml_stable) — only modes whose first-order Re κ change (left/right eigenvectors) under doubled pml_alpha stays within _PML_STAB_RE are physical.
    The first two criteria alone cannot separate substrate modes of "a thick substrate slab inside the window" (with 2.5 µm of substrate in the window,
    substrate modes have PML fraction 0.08, Im/Re 1.4e-3, neff above the core mode, and would be picked as TE0), hence the final filter. Without PML, (3) and both filters are inactive.
    Each item of pairs is dict(kappa=complex, y=eigenvector, te=TE fraction).
    pml_leaky=True (bend / radiation modes): skip the final "PML insensitivity" rejection, only record it in pml_rejected.
    Rationale: that criterion assumes "physical modes' Re κ is insensitive to PML strength", which is precisely a property of **bound modes**; bend-loss modes'
    Im β/β is itself of order 1e-5–1e-3, and Re's sensitivity to α is of the same order. With pml_leaky, use instead "Im κ > 0 and Im converges with PML thickness"
    (tests compare against the exact 1D cylindrical solution)."""
    ntot, bd, dtype, lu = ctx["ntot"], ctx["bd"], ctx["dtype"], ctx["lu"]
    loss_k2 = _LOSS_SAFETY * ctx["wt"] ** 2 * ctx.get("im_eps", 0.0)
    pml = ctx.get("pml", False)
    if pml:
        mb_p, mc_p = pd["pml_mask_b"].ravel(), pd["pml_mask_c"].ravel()
    op = sla.LinearOperator((ntot, ntot), matvec=lambda x: lu.solve(bd * x), dtype=dtype)
    v0 = (np.ones(ntot) * bd).astype(dtype)
    mu, V = sla.eigs(op, k=k, which="LM", v0=v0, tol=1e-13, maxiter=20000)
    kap = ctx["sig"] + 1 / mu
    kall = np.sort(np.real(kap))[::-1]
    n1, n2 = ctx["n1"], ctx["n2"]
    # horizontal transverse component: propagating x (a=0) → b = y; propagating y (a=1) → c = x
    hz = "b" if pd["axis"] == 0 else "c"
    wb, wc = pd["wb"].ravel(), pd["wc"].ravel()
    out = []
    for i in np.argsort(-np.real(kap)):
        kk = kap[i]
        if np.real(kk) <= 0:
            continue
        y = V[:, i]
        eb, ec = y[:n1], y[n1 : n1 + n2]
        pb = np.sum(np.abs(eb) ** 2 * wb)
        pc = np.sum(np.abs(ec) ** 2 * wc)
        im_mode, eps_mode = _mode_loss(ctx, y, pd) if loss_k2 > 0 else (0.0, 0.0)
        allow = _LOSS_SAFETY * ctx["wt"] ** 2 * (im_mode if _LOSS_FIELD else ctx.get("im_eps", 0.0))
        if (
            abs(np.imag(kk)) > prop_tol * abs(kk)
            and not (allow > 0 and 2 * np.real(kk) * abs(np.imag(kk)) <= allow)
            and not (pml and abs(np.imag(kk)) <= _PML_TOL * np.real(kk))
        ):
            continue
        # strongly absorbing cross-sections: when most of the mode power sits in material with loss tangent > 1 (Im ε > |Re ε|),
        # this branch is a mode of the absorbing medium (polarization mode of metal / heavily doped regions), not a dielectric-waveguide port mode; excluded from selection by default.
        # Rationale: such branches' Re κ can exceed the core mode's (when metal ε' is negative or huge), displacing the whole pol/mode ordering;
        # true dielectric guided modes have tan δ ≪ 1 (Si 1e-9, Ge detector ~1e-3) and are unaffected. lossy_ok=True disables this filter.
        if loss_k2 > 0 and not pml and not lossy_ok and im_mode > abs(eps_mode):
            ctx.setdefault("loss_rejected", []).append(
                (float(np.real(kk)) / (2 * np.pi * ctx["f"]), float(im_mode), float(eps_mode))
            )
            continue
        if pml:
            pin = np.sum((np.abs(eb) ** 2 * wb)[mb_p]) + np.sum((np.abs(ec) ** 2 * wc)[mc_p])
            if pin > _PML_FRAC * (pb + pc):
                continue
        out.append(
            dict(
                kappa=complex(kk),
                y=y,
                te=float((pb if hz == "b" else pc) / (pb + pc)),
                im_eps_mode=float(im_mode),
            )
        )
    if pml and out:
        chk = _pml_stable(ctx, pd, out, k)
        for q, (_, dim, _) in zip(out, chk):
            q["pml_im_change"] = dim
        keep = [(c[0] or pml_leaky) for c in chk]
        rej = [(q, c) for q, c, ok in zip(out, chk, keep) if not ok]
        ctx["pml_rejected"] = [
            (float(np.real(q["kappa"])) / (2 * np.pi * ctx["f"]), q["te"], c[2]) for q, c in rej
        ]
        out = [q for q, ok in zip(out, keep) if ok]
    return kall, out


def _ref_overlap(y, eb_ref, ec_ref, ctx, pd):
    """Power-style overlap |⟨e_ref|e⟩|² / (‖e_ref‖²‖e‖²) of candidate eigenvector y with reference transverse E fields
    (eb_ref: b half-node / c node; ec_ref: b node / c half-node; either may be None); same definition as _e_overlap."""
    eb = y[: ctx["n1"]].reshape(ctx["nb"], ctx["nc"] + 1)
    ec = y[ctx["n1"] : ctx["n1"] + ctx["n2"]].reshape(ctx["nb"] + 1, ctx["nc"])
    wb, wc = pd["wb"], pd["wc"]
    a = 0.0 + 0j
    n = r = 0.0
    for cur, ref, w in ((eb, eb_ref, wb), (ec, ec_ref, wc)):
        if ref is None:
            continue
        a = a + np.sum(w * np.conj(ref) * cur)
        n = n + float(np.sum(w * np.abs(cur) ** 2))
        r = r + float(np.sum(w * np.abs(ref) ** 2))
    return float(abs(a) ** 2 / (n * r)) if (n > 0 and r > 0) else 0.0


def _pick(pairs, pol, mode, pd=None, ctx=None, ref=None):
    """Filter by polarization, then take the mode-th (already sorted by Re(κ) descending). Returns None if nothing matches.
    With ref = (eb_ref, ec_ref), sort by overlap with the reference field instead (picking higher-order modes by index is unreliable on rib / slab cross-sections, see §9)."""
    if pol == "any":
        sel = pairs
    elif pol == "te":
        sel = [q for q in pairs if q["te"] > 0.5]
    else:
        sel = [q for q in pairs if q["te"] <= 0.5]
    if ref is not None and sel:
        eb_ref, ec_ref = ref
        sel = [
            dict(q) for q in sel
        ]  # shallow copy: eigenpairs may be shared by several ports on the same cross-section (ModeSolver); ref_overlap must not leak
        ov = [
            (_ref_overlap(q["y"], eb_ref, ec_ref, ctx, pd), -float(np.real(q["kappa"])))
            for q in sel
        ]
        sel = [q for _, q in sorted(zip(ov, sel), key=lambda t: t[0], reverse=True)]
        for q, (o, _) in zip(sel, sorted(ov, reverse=True)):
            q["ref_overlap"] = o
    return sel[int(mode)] if int(mode) < len(sel) else None


def solve_mode(
    pd,
    f,
    discrete=True,
    nev=8,
    ops=None,
    n_hi=None,
    mode=0,
    pol="te",
    prop_tol=1e-4,
    ref=None,
    pml_leaky=False,
    lossy_ok=False,
    nev_max=64,
):
    """Cross-section mode at frequency f (Meep units). discrete=True: ω̃ and the CD-discrete dispersive χ (the solver's actual discrete modes, for sources and decomposition);
    False: continuous ω, continuous χ (criterion 2's n_eff).

    Multimode: collect all propagating eigenpairs (Re(κ) > 0 and |Im κ| ≤ prop_tol·|κ| or Im κ within the material-loss allowance, see _arpack_pairs), sort by Re(κ)=neff descending, compute each TE fraction
    (share of the horizontal transverse component); te > 0.5 = TE-like, else TM-like. pol='te'/'tm' takes the mode-th of that type, 'any' the mode-th overall.
    ref = (eb_ref, ec_ref) (optional): reference transverse E fields (shapes like pd's eb / ec templates; either may be None); sort by overlap instead and take the mode-th,
    reporting the selected branch's overlap in the result's ref_overlap. For rib / slab-bearing cross-sections (§9: picking TE1/TM0 by index there lands in the slab continuum).
    pml_leaky=True (optional): with port PML, keep branches whose Re is sensitive to PML strength (bend / radiation-loss modes, see _arpack_pairs).
    Default (mode=0, pol='te') selects the same eigenpair as the old version (first eigenpair with te>0.5), bitwise identical:
    filter first at the old order k=min(nev, 4), escalate to nev only when nothing matches (ARPACK's k changes rounding, see _K_LEGACY; with port PML use nev directly, see _k_first).
    Returns dict(kappa, beta, neff, te, eb, ec, hb, hc, neff_im, da, wt, ...) plus mode, pol,
    neff_all (all propagating modes' neff at this frequency, descending), te_all (corresponding TE fractions).
    h is the phasor at a half-nodes (reference phase at node k), normalized to forward unit power."""
    with blas_threads_clamped(1):
        _check_spec(mode, pol)
        if ops is None:
            ops = build_ops(pd)
        pf = _PlaneFreq(pd, f, discrete, ops, n_hi, prop_tol, pml_leaky, lossy_ok)
        return _solve_spec(pf, nev, int(mode), pol, ref, nev_max, full_diag=True)


def _check_spec(mode, pol):
    if pol not in ("te", "tm", "any"):
        raise ValueError("pol must be 'te', 'tm', or 'any'")
    if int(mode) < 0:
        raise ValueError("mode must be a non-negative integer")


class _PlaneFreq:
    """Shift-invert operator for one cross-section at one frequency (one LU) + ARPACK results cached by order k.
    Multiple ports on the same cross-section (e.g. p2 / p2_tm / p2_te1: same window, differing only in pol / mode / ref) share one instance:
    _arpack_pairs is deterministic for the same (ctx, k) (same LU, same v0), so sharing is bitwise identical to recomputing separately."""

    def __init__(self, pd, f, discrete, ops, n_hi, prop_tol, pml_leaky, lossy_ok):
        self.pd, self.f, self.discrete = pd, f, discrete
        self.args = (prop_tol, pml_leaky, lossy_ok)
        self.ctx = _mode_matrix(pd, f, discrete, ops, n_hi)
        self._runs = {}

    def pairs(self, k, catch=False):
        """(kall, pairs) at order k. catch=True: return None on ARPACK failure (same try/except path as solve_mode)."""
        r = self._runs.get(k)
        if r is None:
            try:
                r = _arpack_pairs(self.ctx, self.pd, k, *self.args)
            except Exception as e:  # noqa: BLE001 - cache failures too; never rerun the same order
                r = e
            self._runs[k] = r
        if isinstance(r, Exception):
            if catch:
                return None
            raise r
        return r


def _solve_spec(pf, nev, mode, pol, ref, nev_max, full_diag=True):
    """Branch selection and assembly of solve_mode (original solve_mode body). pf: _PlaneFreq.
    full_diag=True: bitwise identical to the old solve_mode (without PML it always runs k=nev once more, only for the neff_all / te_all diagnostic table and as fallback).
    full_diag=False: skip the k=nev ARPACK run when a branch was already selected at k=min(nev,4) — selected branch, fields, κ bitwise identical to True
    (selection already happens at the old order first); only the diagnostic tables neff_all / te_all list just the old order's propagating branches; escalation on no match is unchanged."""
    pd, ctx = pf.pd, pf.ctx
    if ref is not None:
        want = ((ctx["nb"], ctx["nc"] + 1), (ctx["nb"] + 1, ctx["nc"]))
        for i, r in enumerate(ref):
            if r is not None and np.shape(r) != want[i]:
                raise ValueError(
                    f"ref[{i}] shape {np.shape(r)} does not match transverse E template {want[i]} "
                    "(eb: (nb, nc+1), ec: (nb+1, nc); nb and nc are determined by the window)"
                )
    kreq = max(1, int(nev))
    k0 = _k_first(ctx, kreq)
    kall, pairs = pf.pairs(k0)
    full = None
    if kreq > k0 and full_diag:
        full = pf.pairs(
            kreq, catch=True
        )  # fall back to the old order if ARPACK fails at the larger order (default result unaffected)
    sel = _pick(pairs, pol, mode, pd, ctx, ref)
    if sel is None and kreq > k0 and not full_diag:
        full = pf.pairs(kreq, catch=True)
    if sel is None and full is not None:
        sel = _pick(full[1], pol, mode, pd, ctx, ref)
    nev_used = kreq
    # When selecting by pol, the other polarization on wide cross-sections may sit entirely beyond nev (e.g. TM0 far below the TE group in a 20 µm slab).
    # If nothing matches, escalate by doubling the order up to nev_max (failure path only; default result unchanged).
    if sel is None and ref is None and pol != "any":
        ktry = kreq
        while ktry < nev_max:
            ktry = min(2 * ktry, int(nev_max))
            got_k = pf.pairs(ktry, catch=True)
            if got_k is None:
                break
            call, cpairs = got_k
            nev_used = ktry
            got = _pick(cpairs, pol, mode, pd, ctx, None)
            if got is not None:
                sel, kall, pairs, full = got, call, cpairs, None
                break
    if sel is None and ref is not None:
        msg = f"No guided mode matched the reference field (pol={pol}, mode={mode}, nev={kreq}): reference field has low overlap with all propagating modes in this cross-section"
        raise RuntimeError(msg)
    if sel is None:
        msg = f"No {pol} guided mode found (mode={mode}, nev={kreq})"
        rej = ctx.get("pml_rejected")
        if rej:
            msg += (
                "; port PML sensitivity check rejected "
                + "、".join(f"neff {n:.4f}（te {t:.2f}，ΔRe/Re {d:+.1e}）" for n, t, d in rej[:4])
                + ": their kappa varies with PML strength (either substrate/radiation modes or mode tail touches PML; widen the window or move PML farther away); "
                "increase nev if the core mode has lower neff"
            )
        lrej = ctx.get("loss_rejected")
        if lrej:
            msg += (
                "; modes in strongly absorbing media (loss tangent > 1) were rejected: "
                + "、".join(f"neff {n:.4f}（Im ε {i:.3g} vs Re ε {r:.3g}）" for n, i, r in lrej[:4])
                + ": field energy is concentrated in absorbing media. Pass lossy_ok=True to select them by index, "
                "or increase nev / move absorbing media out of the window to select dielectric waveguide modes"
            )
        raise RuntimeError(msg)
    m = _finish(
        pd, pf.f, pf.discrete, ctx, sel, kall, full[1] if full is not None else pairs, mode, pol
    )
    m["nev_used"] = int(nev_used)
    return m


def solve_mode_multi(
    pd,
    f,
    specs,
    discrete=True,
    nev=8,
    ops=None,
    n_hi=None,
    prop_tol=1e-4,
    pml_leaky=False,
    lossy_ok=False,
    nev_max=64,
    full_diag=True,
):
    """Solve several (mode, pol, ref) on the same cross-section at the same frequency in one call: one LU, each ARPACK order run once.
    specs: [dict(mode=, pol=, ref=), ...] (defaults mode=0, pol='te', ref=None). Returns results in specs order;
    each item is bitwise identical to solve_mode(pd, f, discrete, nev, ops, n_hi, mode, pol, prop_tol, ref, pml_leaky, lossy_ok, nev_max)
    (full_diag=True). full_diag=False: see _solve_spec — selected branch bitwise unchanged, only the diagnostic k=nev ARPACK run is skipped.
    If an item matches no branch, it raises the same exception as solve_mode (the whole call raises)."""
    for s in specs:
        _check_spec(s.get("mode", 0), s.get("pol", "te"))
    if ops is None:
        ops = build_ops(pd)
    pf = _PlaneFreq(pd, f, discrete, ops, n_hi, prop_tol, pml_leaky, lossy_ok)
    return [
        _solve_spec(
            pf, nev, int(s.get("mode", 0)), s.get("pol", "te"), s.get("ref"), nev_max, full_diag
        )
        for s in specs
    ]


def _ports_at(pds, ops, specs, f, ref_map, nev, full_diag):
    """All ports at one frequency: same cross-section (same plane key) shares one _PlaneFreq (one LU, each ARPACK order once).
    specs already sorted by ref dependency (ref points to an earlier index)."""
    pfs: dict = {}
    out: list = []
    for j, s in enumerate(specs):
        pk = s["plane"]
        pf = pfs.get(pk)
        if pf is None:
            pf = pfs[pk] = _PlaneFreq(pds[pk], f, True, ops[pk], None, 1e-4, False, False)
        r = None
        if s.get("ref") is not None:
            mr = out[int(s["ref"])]
            r = ref_map(j, mr) if ref_map is not None else (mr["eb"], mr["ec"])
        out.append(
            _solve_spec(pf, nev, int(s.get("mode", 0)), s.get("pol", "te"), r, 64, full_diag)
        )
    return out


_W_PORTS: dict = {}


def _wp_init(pds, specs, ref_map, nev, full_diag, bootstrap=None) -> None:
    if bootstrap is not None:
        bootstrap()
    _W_PORTS.clear()
    _W_PORTS.update(
        pds=pds,
        specs=specs,
        ref_map=ref_map,
        nev=nev,
        full_diag=full_diag,
        ops={k: build_ops(pd) for k, pd in pds.items()},
    )


def _wp_solve(f):
    w = _W_PORTS
    return _ports_at(w["pds"], w["ops"], w["specs"], f, w["ref_map"], w["nev"], w["full_diag"])


def solve_port_modes(
    pds,
    specs,
    freqs,
    nproc=1,
    nev=8,
    full_diag=False,
    ref_map=None,
    nthreads=1,
    env_ctx=None,
    worker_bootstrap=None,
):
    """Port modes for S-parameter decomposition: all ports × all frequencies.
    pds: {cross-section key: plane_data}; specs: [dict(plane=key, mode=, pol=, ref=earlier item's index or None), ...],
    must be sorted by ref dependency. ref_map(j, m_ref) → (eb, ec): maps the reference item's mode fields onto item j's window grid
    (default: use m_ref's eb / ec as-is, i.e. same window). Returns out[j][i] = item j's mode dict at freqs[i].
    Each item selects the same branch as solve_mode(pd, f, discrete=True, nev=nev, mode=, pol=, ref=), fields and κ bitwise identical:
      - multiple ports on one cross-section (same window, differing pol / mode / ref) share LU and ARPACK results (_PlaneFreq, deterministic, bitwise unchanged);
      - full_diag=False (default): skip the k=nev ARPACK run (used only for the neff_all diagnostic table) when a branch was already selected at k=min(nev,4);
        neff_all / te_all then list only the old order's propagating branches; all other fields bitwise unchanged;
      - nproc>1: frequencies split across nproc processes (spawn, single-threaded BLAS in children). Child single-thread BLAS sums in a different order than
        the parent's multithread BLAS, results differ by ~1e-15 (relative; same metric as test_modes_parallel), not bitwise; default nproc=1 is bitwise.
      - nthreads>1 (with nproc=1): frequencies split across nthreads threads in the same process. Same BLAS (same thread count),
        same code path, each frequency's computation identical to serial, results bitwise identical (SuperLU factor/solve and ARPACK release the GIL in C).
        Cross-sections with port PML (PARDISO) do not use the thread pool (MKL handles and thread settings are process-wide); automatically falls back to serial.
        Note: result bits depend on the process's BLAS thread count (OpenBLAS ddot/dgemv split sums by thread count; 1 vs 16 threads differ by ~8e-15),
        so "bitwise" means under the same BLAS configuration; see numerics_fingerprint.
    On Windows, nproc>1 requires the caller to have an `if __name__ == '__main__':` guard, and ref_map must be picklable."""
    with blas_threads_clamped(1):
        freqs = [float(f) for f in np.atleast_1d(freqs)]
        for j, s in enumerate(specs):
            _check_spec(s.get("mode", 0), s.get("pol", "te"))
            if s.get("ref") is not None and not (0 <= int(s["ref"]) < j):
                raise ValueError(
                    "specs must be ordered by ref dependencies (ref must point to an earlier item)"
                )
        nproc = int(min(max(1, int(nproc or 1)), len(freqs))) if freqs else 1
        nthreads = int(min(max(1, int(nthreads or 1)), len(freqs))) if freqs else 1
        if any("sb_h" in pd for pd in pds.values()):
            nthreads = 1
        if nproc <= 1:
            ops = {k: build_ops(pd) for k, pd in pds.items()}
            if nthreads > 1:
                import concurrent.futures as cf

                with cf.ThreadPoolExecutor(
                    max_workers=nthreads, thread_name_prefix="port-modes"
                ) as ex:
                    per_f = list(
                        ex.map(
                            lambda f: _ports_at(pds, ops, specs, f, ref_map, nev, full_diag),
                            freqs,
                        )
                    )
            else:
                per_f = [_ports_at(pds, ops, specs, f, ref_map, nev, full_diag) for f in freqs]
        else:
            import concurrent.futures as cf
            import multiprocessing as mp
            from contextlib import nullcontext

            with env_ctx if env_ctx is not None else nullcontext():
                with cf.ProcessPoolExecutor(
                    max_workers=nproc,
                    mp_context=mp.get_context("spawn"),
                    initializer=_wp_init,
                    initargs=(
                        strip_cfg_for_worker(pds),
                        specs,
                        ref_map,
                        nev,
                        full_diag,
                        worker_bootstrap,
                    ),
                ) as ex:
                    per_f = list(ex.map(_wp_solve, freqs))
        return [[per_f[i][j] for i in range(len(freqs))] for j in range(len(specs))]


def _blas_libs():
    """Paths of BLAS shared libraries loaded in this process (OpenBLAS / MKL / BLIS). Linux reads /proc/self/maps; other platforms look in numpy.libs / scipy.libs."""
    import glob
    import os

    keys = ("openblas", "mkl_rt", "blis")
    out = []
    try:
        with open("/proc/self/maps") as fh:
            for ln in fh:
                p = ln.split()[-1] if ln.strip() else ""
                if (
                    p.startswith("/")
                    and any(k in os.path.basename(p).lower() for k in keys)
                    and p not in out
                ):
                    out.append(p)
    except OSError:
        import scipy

        for mod in (np, scipy):
            d = os.path.dirname(os.path.dirname(os.path.abspath(mod.__file__)))
            for p in sorted(glob.glob(os.path.join(d, mod.__name__ + ".libs", "*"))):
                if any(k in os.path.basename(p).lower() for k in keys) and p.lower().endswith(
                    (".dll", ".so")
                ):
                    out.append(p)
    return out


def _blas_info(path):
    """Runtime configuration of one BLAS library: thread count, core model, build config (OpenBLAS prefixes / MKL)."""
    import ctypes
    import os

    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        return {"lib": os.path.basename(path), "err": str(e)}
    info = {"lib": os.path.basename(path)}
    pre = ("", "scipy_", "scipy_openblas_", "scipy_openblas64_")
    for what, names, rt in (
        (
            "threads",
            (
                "openblas_get_num_threads",
                "openblas_get_num_threads64_",
                "openblas_get_num_threads_",
            ),
            ctypes.c_int,
        ),
        ("core", ("openblas_get_corename", "openblas_get_corename64_"), ctypes.c_char_p),
        ("config", ("openblas_get_config", "openblas_get_config64_"), ctypes.c_char_p),
        ("mkl_threads", ("MKL_Get_Max_Threads",), ctypes.c_int),
    ):
        for nm in names:
            for p in pre:
                fn = getattr(lib, (p + nm) if not nm.startswith("MKL") else nm, None)
                if fn is None:
                    continue
                fn.restype = rt
                fn.argtypes = []
                v = fn()
                info[what] = v.decode(errors="replace") if isinstance(v, bytes) else v
                break
            if what in info:
                break
    return info


def numerics_fingerprint(cfg=None, env=None):
    """Process-level numerical configuration that determines the bits of port-mode results (for multiprocess frequency splitting).
    For the same code and inputs, mode-solution bits depend only on: numpy/scipy versions, the BLAS library with its thread count and core model (OpenBLAS splits
    ddot/dgemv sums by thread count and picks kernels by CPU), numpy's SIMD dispatch (vector width of np.sum etc.), and the port PML's PARDISO configuration.
    Two processes with identical fingerprints solve the same frequency bitwise identically; differing ones are not assigned work.
    env: thread-configuration snapshot passed by the caller (engine layer); the kernel never reads environment variables."""
    import os
    import platform
    import sys

    import scipy

    try:
        from numpy._core import _multiarray_umath as mu
    except ImportError:  # numpy < 2
        from numpy.core import _multiarray_umath as mu
    feats = getattr(mu, "__cpu_features__", {})
    fp = {
        "py": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "machine": platform.machine(),
        "os": os.name,
        "cpu": sorted(k for k, v in feats.items() if v),
        "cpu_dispatch": list(getattr(mu, "__cpu_dispatch__", [])),
        "blas": [_blas_info(p) for p in _blas_libs()],
        "env": dict(env or {}),
    }
    try:
        fp["pardiso"] = bool(sparse_lu.available(cfg))
    except Exception:  # noqa: BLE001
        fp["pardiso"] = None
    if not any("threads" in b for b in fp["blas"]):
        # BLAS thread count unavailable: substitute an input that determines it (CPU affinity set size)
        try:
            fp["ncpu"] = len(os.sched_getaffinity(0))
        except AttributeError:
            fp["ncpu"] = os.cpu_count()
    return fp


def blas_threads(fp=None):
    """Max thread count across BLAS libraries in the fingerprint; None if unavailable."""
    fp = numerics_fingerprint() if fp is None else fp
    ns = [b["threads"] for b in fp.get("blas", []) if isinstance(b.get("threads"), int)]
    return max(ns) if ns else None


def _finish(pd, f, discrete, ctx, sel, kall, pfull, mode, pol):
    """Assemble the selected eigenpair into solve_mode's return dict (phase normalization + forward unit-power normalization)."""
    kap = float(np.real(sel["kappa"]))
    kapc = sel["kappa"]
    y, te = sel["y"], sel["te"]
    nb, nc, da = ctx["nb"], ctx["nc"], pd["da"]
    w = 2 * np.pi * f
    eb = y[: ctx["n1"]].reshape(nb, nc + 1)
    ec = y[ctx["n1"] : ctx["n1"] + ctx["n2"]].reshape(nb + 1, nc)
    hb = y[ctx["n1"] + ctx["n2"] : ctx["n1"] + 2 * ctx["n2"]].reshape(nb + 1, nc)
    hc = y[ctx["n1"] + 2 * ctx["n2"] : 2 * (ctx["n1"] + ctx["n2"])].reshape(nb, nc + 1)
    hz = "b" if pd["axis"] == 0 else "c"
    if discrete:
        beta_d = (2 / da) * np.arcsin(kap * da / 2)
        betac_d = (2 / da) * np.arcsin(kapc * da / 2 + 0j)
    else:
        beta_d = kap
        betac_d = kapc
    # bent cross-section (conformal map): the eigenvalue is the physical β (derivation in plane_data), no conversion
    beta, betac = beta_d, betac_d
    # phase: positive real at the maximum of the horizontal component
    ref = eb if hz == "b" else ec
    im = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    if (
        ref[im] == 0
    ):  # horizontal component identically zero (pure vertical polarization): use the other component; old path gave 0/0 = nan here
        ref = ec if hz == "b" else eb
        im = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    ph = np.conj(ref[im]) / abs(ref[im])
    eb, ec, hb, hc = (x * ph for x in (eb, ec, hb, hc))
    # sign: the "maximum" above is tied on mirror-symmetric fields like TM0 (horizontal component is a small four-lobe sign-alternating correction)
    # and TE1 (main component has two opposite-sign lobes); which lobe wins is decided by last-bit rounding (changes with BLAS thread count), flipping the whole field → complex S flips sign.
    # Here we only fix ±1: require the positive-weight integral moment Re Σ w·r·E > 0 (_sign_moment). Branches with a single-sign main component whose maximum lies on it (TE0)
    # keep the old sign, bitwise unchanged; TM0 / TE1 / ref chains etc. had an effectively random sign under the old rule and may differ by an overall −1 after the change. Multiplying by −1 is exact.
    if float(np.real(_sign_moment(eb, ec, pd))) < 0:
        eb, ec, hb, hc = (-x for x in (eb, ec, hb, hc))
    pfull = list(pfull)
    neff = float(beta / w)
    neff_all, te_all = [], []
    for q in pfull:
        kq = float(np.real(q["kappa"]))
        neff_all.append(float((((2 / da) * np.arcsin(kq * da / 2)) if discrete else kq) / w))
        te_all.append(float(q["te"]))
    # overwrite the selected branch with the returned κ/te: the same branch at k=4 vs k=nev differs in κ by ~1e-15 (same order, different rounding);
    # the first entry of the diagnostic list must be bitwise consistent with the return value.
    for i, q in enumerate(pfull):
        if abs(float(np.real(q["kappa"])) - kap) <= 1e-9 * abs(kap):
            neff_all[i], te_all[i] = neff, float(te)
            break
    m = dict(
        f=float(f),
        discrete=discrete,
        kappa=kap,
        beta=float(beta),
        neff=neff,
        te=float(te),
        neff_im=float(np.imag(betac) / w),
        eb=eb,
        ec=ec,
        hb=hb,
        hc=hc,
        da=da,
        kap_all=kall,
        wt=float(w),
        mode=mode,
        pol=pol,
        neff_all=neff_all,
        te_all=te_all,
        im_eps_mode=float(sel.get("im_eps_mode", 0.0)),
    )
    if "ref_overlap" in sel:
        m["ref_overlap"] = float(sel["ref_overlap"])
    if "pml_im_change" in sel:
        # with port PML: first-order relative Im κ change when pml_alpha is doubled. Small (<~1e-2) = neff_im is the cross-section's own leakage / radiation loss;
        # large = neff_im contains spurious loss from the mode tail entering the PML (window too tight); neff still usable, neff_im not trustworthy.
        m["pml_im_change"] = float(sel["pml_im_change"])
        m["pml_lu"] = getattr(ctx["lu"], "backend", "superlu")  # 'pardiso' / 'superlu' (sparse_lu)
    normalize(m, pd)
    return m


def _sign_weights(pd):
    """Weights r = (1+u)(1+v) for _sign_moment: u, v are normalized b, c physical coordinates within the window ∈ [−½, ½] (origin at window center),
    r ∈ [¼, 9/4] is positive everywhere and monotonically increasing along +b, +c. Returns (r_b, r_c) with shapes of eb (b half-node × c node), ec (b node × c half-node)."""
    lb, lc = np.asarray(pd["lb"], float), np.asarray(pd["lc"], float)

    def one_plus(x, l):
        return 1.0 + (x - 0.5 * (l[0] + l[-1])) / (l[-1] - l[0])

    hb, hc = 0.5 * (lb[1:] + lb[:-1]), 0.5 * (lc[1:] + lc[:-1])
    return np.outer(one_plus(hb, lb), one_plus(lc, lc)), np.outer(
        one_plus(lb, lb), one_plus(hc, lc)
    )


def _sign_moment(eb, ec, pd):
    """Integral moment P = Σ w_b r_b E_b + Σ w_c r_c E_c for mode sign normalization (r: see _sign_weights).
    Re P > 0 is equivalent to:
      - even-parity main component (TE0's E_b, TM0's E_c): main-component integral positive;
      - odd parity (TE1 etc.): the lobe on the +b (then +c) side positive; four-lobe odd-odd: the +b+c quadrant positive;
      - asymmetric / mixed cross-sections: still a well-defined continuous quantity.
    The integral sums over the whole window; last-bit rounding changes P only by ~1e-16·‖E‖, so the sign cannot flip unless |P| is ~0.
    Returns complex P (near-real when eb / ec have been made near-real by the "maximum" rule)."""
    rb, rc = _sign_weights(pd)
    return np.sum(pd["wb"] * rb * eb) + np.sum(pd["wc"] * rc * ec)


def sign_margin(m, pd):
    """Diagnostic: |Re P| / (‖r‖·‖E‖) (weighted L2). Closer to 0 = closer to sign ambiguity; above 1e-6 rounding cannot flip the sign."""
    rb, rc = _sign_weights(pd)
    P = np.sum(pd["wb"] * rb * m["eb"]) + np.sum(pd["wc"] * rc * m["ec"])
    nr = np.sum(pd["wb"] * rb**2) + np.sum(pd["wc"] * rc**2)
    ne = np.sum(pd["wb"] * np.abs(m["eb"]) ** 2) + np.sum(pd["wc"] * np.abs(m["ec"]) ** 2)
    return float(abs(np.real(P)) / np.sqrt(nr * ne))


def _e_overlap(y, m, pd, ctx):
    """Transverse E-field overlap (power sense, phase-independent) of candidate eigenvector y with the already-selected mode m:
    |Σ w_b ē_b e_b + Σ w_c ē_c e_c|² / (‖e‖²‖e_prev‖²)."""
    nb, nc = ctx["nb"], ctx["nc"]
    eb = y[: ctx["n1"]].reshape(nb, nc + 1)
    ec = y[ctx["n1"] : ctx["n1"] + ctx["n2"]].reshape(nb + 1, nc)
    wb, wc = pd["wb"], pd["wc"]
    a = np.sum(wb * np.conj(eb) * m["eb"]) + np.sum(wc * np.conj(ec) * m["ec"])
    na = np.sum(wb * np.abs(eb) ** 2) + np.sum(wc * np.abs(ec) ** 2)
    nb2 = np.sum(wb * np.abs(m["eb"]) ** 2) + np.sum(wc * np.abs(m["ec"]) ** 2)
    return float(abs(a) ** 2 / (na * nb2))


def solve_mode_track(
    pd,
    freqs,
    mode=0,
    pol="te",
    nev=8,
    ops=None,
    prop_tol=1e-4,
    lossy_ok=False,
    ref=None,
    first=None,
    skip_full_ov=None,
):
    """Broadband mode tracking: solve all propagating modes per frequency, pick the one maximizing transverse E-field overlap |⟨e_i|e_prev⟩|² with the previous frequency's selected mode.
    The first frequency uses solve_mode's (mode, pol) rule. Returns solve_mode results in freqs order
    (each item has an extra track_overlap; None for the first).
    ref = (eb_ref, ec_ref) (optional): affects only the first frequency's selection (same as solve_mode's ref; rib / slab cross-sections select by field pattern);
    afterwards tracking follows the previous frequency's field as usual. Without it, bitwise identical to the old path.
    first (optional): an already-solved result for the first frequency (solve_mode output for the same pd, freqs[0], mode/pol/ref);
    used directly without re-solving — solve_mode is deterministic, bitwise identical to re-solving. mode_source_data's up/down chains share the center point.
    skip_full_ov (optional): skip the k=nev ARPACK run when a k=min(nev,4) candidate overlaps the previous frequency by ≥ this value.
    The same branch is still selected, from the k0 eigenpair set (the old path already preferred k0's), so fields/β/κ are bitwise identical;
    only the diagnostic tables neff_all / te_all list just k0's propagating branches. Precondition: no second branch at k=nev also overlaps the previous field pattern by ≥ this value
    (two distinct modes' transverse E overlap both ≥ 0.99 only in near-identical-field degeneracy; symmetry-degenerate pairs are field-pattern orthogonal, overlap ≈ 0).
    None (default) = old behavior.

    Why needed: near degeneracy TE1/TE2 swap order; selecting mode by per-frequency independent neff sorting jumps to another branch at some frequency,
    so broadband sources and decomposition would use the wrong mode.
    Relation to the old path: if the tracked eigenpair at some frequency also exists in the old-order k=min(nev,4) solution (κ relative difference ≤ 1e-9),
    use that one (bitwise consistent with the old solve_mode); otherwise use the k=nev one."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if ops is None:
        ops = build_ops(pd)
    out: list = []
    prev = None
    for f in freqs:
        if prev is None:
            if first is not None:
                m = first
            else:
                m = solve_mode(
                    pd,
                    f,
                    discrete=True,
                    nev=nev,
                    ops=ops,
                    mode=mode,
                    pol=pol,
                    prop_tol=prop_tol,
                    lossy_ok=lossy_ok,
                    ref=ref,
                )
            m["track_overlap"] = None
            out.append(m)
            prev = m
            continue
        ctx = _mode_matrix(pd, f, True, ops, None)
        kreq = max(1, int(nev))
        k0 = _k_first(ctx, kreq)
        kall, pairs = _arpack_pairs(ctx, pd, k0, prop_tol, lossy_ok=lossy_ok)
        full = None
        if kreq > k0 and skip_full_ov is not None:
            c0 = pairs if pol == "any" else [q for q in pairs if (q["te"] > 0.5) == (pol == "te")]
            if c0 and max(_e_overlap(q["y"], prev, pd, ctx) for q in c0) >= skip_full_ov:
                kreq = k0  # same branch already in k0: skip k=nev (see docstring)
        if kreq > k0:
            try:
                full = _arpack_pairs(ctx, pd, kreq, prop_tol, lossy_ok=lossy_ok)
            except Exception:  # same as solve_mode: fall back to the old order on failure
                full = None
        pool = full[1] if full is not None else pairs
        cand = pool if pol == "any" else [q for q in pool if (q["te"] > 0.5) == (pol == "te")]
        if not cand:
            # no propagating mode of this polarization at this frequency (higher-order modes cut off below the band edge): keep the previous frequency's field pattern (frozen),
            # so the overlap criterion does not pick randomly among unrelated modes. mk_src hits this only in the weak tail of the pulse spectrum.
            m = dict(prev)
            m["f"] = float(f)
            m["track_overlap"] = 0.0
            m["track_frozen"] = True
            out.append(m)
            prev = m
            continue
        ov = [(_e_overlap(q["y"], prev, pd, ctx), i) for i, q in enumerate(cand)]
        best_i = int(np.argmax([o for o, _ in ov]))
        ovbest = ov[best_i][0]
        sel, idx = (
            cand[best_i],
            best_i,
        )  # idx = this mode's index among pol-filtered candidates (same semantics as _pick)
        # if the same branch exists at the old order (κ relative difference ≤ 1e-9), use that one (bitwise consistent with per-frequency old solve_mode)
        for q in pairs:
            if abs(float(np.real(q["kappa"])) - float(np.real(sel["kappa"]))) <= 1e-9 * abs(
                float(np.real(sel["kappa"]))
            ):
                sel = q
                break
        m = _finish(pd, f, True, ctx, sel, kall, full[1] if full is not None else pairs, idx, pol)
        m["track_overlap"] = float(ovbest)
        _align_sign(m, prev, pd)
        out.append(m)
        prev = m
    return out


def _align_sign(m, prev, pd):
    """Sign continuity across frequencies. _finish's phase rule makes the "horizontal-component maximum" positive real; for TM-like / mixed modes the horizontal component
    is a small two-lobe (opposite-sign) correction, and the maximum switches lobes between frequencies, flipping the whole field.
    Broadband sources polynomially interpolate nodal fields; at a flip, interpolated intermediate-frequency fields are wrong — on asymmetric cross-sections this shows as TE1 crosstalk
    (symmetric cross-sections are protected by parity and show nothing). Here multiply by −1 when Re⟨e_prev|e⟩ < 0: active only on flips, and multiplying by −1 is exact, so non-flipping paths stay bitwise unchanged.
    _finish also fixes the sign via the integral moment (_sign_moment), making cross-frequency signs mostly continuous; this remains a fallback (frequencies where the moment crosses zero)."""
    a = np.sum(pd["wb"] * np.conj(prev["eb"]) * m["eb"]) + np.sum(
        pd["wc"] * np.conj(prev["ec"]) * m["ec"]
    )
    if float(np.real(a)) < 0:
        for k in ("eb", "ec", "hb", "hc"):
            m[k] = -m[k]
        m["sign_flipped"] = True
    return m


def gammas(m, hw=(0.5, 0.5)):
    wm, wp = hw
    q = m["beta"] * m["da"] / 2
    return wm * np.exp(-1j * q) + wp * np.exp(1j * q), wm * np.exp(1j * q) + wp * np.exp(-1j * q)


def normalize(m, pd, hw=(0.5, 0.5)):
    gp, _ = gammas(m, hw)
    N = np.sum(pd["wb"] * m["eb"] * np.conj(m["hc"])) - np.sum(
        pd["wc"] * m["ec"] * np.conj(m["hb"])
    )
    P = 0.5 * np.real(np.conj(gp) * N)
    s = 1 / np.sqrt(P)
    for k in ("eb", "ec", "hb", "hc"):
        m[k] = m[k] * s
    m["N"] = N * s * s
    return m


# ---------------------------------------------------------------------------
# M3: mode decomposition
# ---------------------------------------------------------------------------


def overlaps(mon, modes, win, coff=0, boff=0):
    """Overlaps α, β of flux-plane mon (_PlaneDFT) with each frequency's modes (not divided by N; under MPI, per-process partial sums can be added directly).
    win: mode window (b0, b1, c0, c1) (global node indices); boff / coff: added to mon's local b / c indices to get global indices."""
    b0, b1, c0, c1 = win
    (ib, jc), (ib2, jc2) = mon.sel_b, mon.sel_c
    al = np.zeros(len(modes), complex)
    be = np.zeros(len(modes), complex)
    for q, m in enumerate(modes):
        eb = m["eb"][np.ix_(ib + boff - b0, jc + coff - c0)]
        hc = m["hc"][np.ix_(ib + boff - b0, jc + coff - c0)]
        ec = m["ec"][np.ix_(ib2 + boff - b0, jc2 + coff - c0)]
        hb = m["hb"][np.ix_(ib2 + boff - b0, jc2 + coff - c0)]
        al[q] = np.sum(mon.w_b * mon.Eb[q] * np.conj(hc)) - np.sum(
            mon.w_c * mon.Ec[q] * np.conj(hb)
        )
        be[q] = np.sum(mon.w_b * np.conj(eb) * mon.Hc[q]) - np.sum(
            mon.w_c * np.conj(ec) * mon.Hb[q]
        )
    return al, be


def coeffs(al, be, modes, hw=(0.5, 0.5)):
    """Forward / backward mode coefficients a₊, a₋ from α, β (|a|² = power)."""
    ap, am = np.zeros(len(modes), complex), np.zeros(len(modes), complex)
    for q, m in enumerate(modes):
        gp, gm = gammas(m, hw)
        s = al[q] / m["N"]
        d = be[q] / np.conj(m["N"])
        ap[q] = (d + gm * s) / (gp + gm)
        am[q] = s - ap[q]
    return ap, am


# ---------------------------------------------------------------------------
# M2: broadband mode source
# ---------------------------------------------------------------------------

# overlap threshold for skipping the k=nev ARPACK during mode_source_data tracking (solve_mode_track's skip_full_ov; None = old behavior)
_TRACK_SKIP_OV = 0.99


class TabPulse:
    """Time signal looked up by half-step index m = round(2t/Δt) (sources sampled at t = nΔt (H) and (n+½)Δt (E))."""

    def __init__(self, dt, vals):
        self.dt = float(dt)
        self.v = np.asarray(vals, float)

    def __call__(self, t):
        m = int(round(2 * t / self.dt))
        return float(self.v[m]) if 0 <= m < self.v.size else 0.0


def mode_source_data(
    pd,
    pulse,
    nq=9,
    nsig=3.0,
    tol=1e-9,
    t_max=None,
    nproc=None,
    mode=0,
    pol="te",
    ref=None,
    dir=1,
    env_ctx=None,
    worker_bootstrap=None,
):
    """Broadband source injecting (mode, pol) along +a on port cross-section pd. dir=-1 injects along −a (see _broadband_pats).
    pulse: GaussianPulse (real signal s(t)).
    nproc (optional): Chebyshev-frequency solves split across nproc processes (default None = original serial).
    Serial uses solve_mode_track between frequencies (higher-order modes continuous across frequencies, no branch jumps at degeneracy); with nproc>1 and default (te, 0), each frequency selects by index independently,
    bitwise consistent with serial (templates must be bitwise reproducible). With nproc>1 and mode≠0 or pol≠'te', **fall back to serial tracking**: index-based cross-frequency selection jumps branches
    (TE1 switches to another branch near the band edge), and a parallel-built source template would be physically wrong; better slow than a wrong source.
    ref = (eb_ref, ec_ref) (optional): reference-field selection (rib / slab cross-sections), affects only the first tracked frequency
    (the node closest to pulse.f0). With ref, always serial (parallel index-based selection would differ from the reference-field choice).
    Returns dict: pats = [(comp('Eb'/'Ec'/'Hb'/'Hc'), real template 2D array, TabPulse)], plus diagnostics."""
    with blas_threads_clamped(1):
        dt, da = pd["dt"], pd["da"]
        sig_f = pulse.df
        fq = (
            pulse.f0 + nsig * sig_f * np.cos(np.pi * (np.arange(nq) + 0.5) / nq)[::-1]
        )  # Chebyshev nodes
        if ref is not None and nproc is not None and nproc > 1:
            nproc = None  # reference-field selection depends on field pattern, parallel branch selects by index only; fall back to serial
        if nproc is not None and nproc > 1 and (int(mode) != 0 or pol != "te"):
            nproc = None  # higher-order / non-TE: cross-frequency selection must be sequential, see docstring
        if nproc is not None and nproc > 1:
            mods_all = solve_modes(
                {0: pd},
                [(0, float(f)) for f in fq],
                nproc,
                mode=mode,
                pol=pol,
                env_ctx=env_ctx,
                worker_bootstrap=worker_bootstrap,
            )
        else:
            ops = build_ops(pd)
            # Tracking starts at the node closest to pulse.f0 and walks one monotone chain toward high and one toward low frequencies (each starting at the center point).
            # Why not simply ascending fq: Chebyshev nodes extend to f0 ± nsig·df; higher-order modes may already be cut off at the low end
            # (e.g. TE1 on 1 µm Si cuts off near 0.36), and jumping several nodes at once makes adjacent field patterns too different for the overlap criterion.
            # After solving, reorder back to fq's original order; V's column order matches the old path.
            c0 = int(np.argmin(np.abs(fq - pulse.f0)))
            up = np.arange(c0, fq.size)
            dn = np.arange(c0, -1, -1)
            # Solve the center point once (down chain uses first= to attach the up chain's first item; solve_mode deterministic → bitwise identical);
            # during tracking, skip k=nev when k0 already has the same branch (overlap ≥ 0.99) (selected branch, fields, β bitwise identical, see solve_mode_track).
            tu = solve_mode_track(
                pd, fq[up], mode=mode, pol=pol, ops=ops, ref=ref, skip_full_ov=_TRACK_SKIP_OV
            )
            td = solve_mode_track(
                pd,
                fq[dn],
                mode=mode,
                pol=pol,
                ops=ops,
                ref=ref,
                first=tu[0],
                skip_full_ov=_TRACK_SKIP_OV,
            )
            mods_all = [None] * fq.size
            for j, i in enumerate(up):
                mods_all[int(i)] = tu[j]
            for j, i in enumerate(dn):
                mods_all[int(i)] = td[j]
        out = _broadband_pats(
            pd["inv"]["b"].shape,
            pd["inv"]["c"].shape,
            dt,
            da,
            pulse,
            fq,
            mods_all,
            nq,
            nsig,
            tol,
            dir=dir,
        )
        out.update(win=pd["win"], axis=pd["axis"], k=pd["k"], dir=int(dir))
        return out


def _broadband_pats(shb, shc, dt, da, pulse, fq, mods_all, nq, nsig, tol, dir=1):
    """Field patterns mods_all (dict: eb, ec, hb, hc, beta, neff) at Chebyshev nodes fq → low-rank broadband templates pats.
    shb / shc: shapes of the E_b / E_c templates (H_c like E_b, H_b like E_c). Shared by mode_source_data and Sim3D.add_gaussian_source;
    arithmetic order is preserved.

    dir = +1 along +a (default, bitwise unchanged); dir = −1 injects along −a: for the same transverse mode propagating backward, E_t is unchanged and H_t flips sign
    (H ∝ k×E, k_a flips), and the half-node phase factor is conjugated. add_mode_source's TF/SF positions and signs need no change."""
    sig_f = pulse.df
    cols, mods = [], []
    for m in mods_all:
        g = np.exp(-1j * dir * m["beta"] * da / 2)  # H(k−½) = h·e^{−iβΔ/2} (dir = +1)
        cols.append(
            np.concatenate(
                [
                    m["eb"].ravel(),
                    m["ec"].ravel(),
                    (dir * m["hb"] * g).ravel(),
                    (dir * m["hc"] * g).ravel(),
                ]
            )
        )
        mods.append(m)
    V = np.stack(cols, axis=1)
    Uv, S, Wh = np.linalg.svd(V, full_matrices=False)
    r = int(np.sum(S > tol * S[0]))
    Ub = Uv[:, :r]
    C = S[:r, None] * Wh[:r, :]  # V ≈ Ub @ C
    # coefficients polynomially interpolated at Chebyshev nodes (endpoint values outside the interval)
    x = (fq - pulse.f0) / (nsig * sig_f)
    cheb = [
        np.polynomial.chebyshev.Chebyshev.fit(x, C[i].real, nq - 1, domain=[-1, 1])
        for i in range(r)
    ]
    chei = [
        np.polynomial.chebyshev.Chebyshev.fit(x, C[i].imag, nq - 1, domain=[-1, 1])
        for i in range(r)
    ]
    # time signal: sample s(t) on the half-step grid, FFT gives the analytic signal's components
    t_end = pulse.t_end
    M = int(np.ceil(2 * t_end / dt)) + 2
    Nf = 1 << int(np.ceil(np.log2(8 * M)))
    tt = np.arange(Nf) * dt / 2
    s = np.asarray(pulse(tt), float)
    S1 = np.fft.ifft(s)
    fk = np.fft.fftfreq(Nf, d=dt / 2)
    pos = (fk > 0) & (fk < 0.5 / (dt / 2))
    xk = np.clip((fk - pulse.f0) / (nsig * sig_f), -1, 1)
    pats = []
    zeta = []
    for i in range(r):
        ck = cheb[i](xk) + 1j * chei[i](xk)
        z = 2 * np.fft.fft(S1 * ck * pos)
        z[M:] = 0.0  # turn the source off after the pulse ends (as in Meep)
        zeta.append(z[:M])
    # self-check: with c ≡ 1, Re ζ should reproduce s(t)
    z1 = (2 * np.fft.fft(S1 * pos))[:M]
    rec = float(np.max(np.abs(z1.real - s[:M])))
    n1 = int(np.prod(shb))
    n2 = int(np.prod(shc))
    sh = {"Eb": tuple(shb), "Ec": tuple(shc), "Hb": tuple(shc), "Hc": tuple(shb)}
    sl = {
        "Eb": slice(0, n1),
        "Ec": slice(n1, n1 + n2),
        "Hb": slice(n1 + n2, n1 + 2 * n2),
        "Hc": slice(n1 + 2 * n2, 2 * n1 + 2 * n2),
    }
    for i in range(r):
        for part, tf in (("re", zeta[i].real), ("im", -zeta[i].imag)):
            tp = TabPulse(dt, tf)
            for comp in ("Eb", "Ec", "Hb", "Hc"):
                u = Ub[sl[comp], i]
                w = (u.real if part == "re" else u.imag).reshape(sh[comp])
                if np.any(w != 0):
                    pats.append((comp, np.ascontiguousarray(w), tp))
    resid = float(np.max(np.abs(V - Ub @ C)) / np.max(np.abs(V)))
    return dict(
        pats=pats,
        rank=r,
        sv=S.tolist(),
        fq=fq.tolist(),
        f0=float(pulse.f0),
        neff=[m["neff"] for m in mods],
        svd_resid=resid,
        pulse_rec_err=rec,
    )


# ---------------------------------------------------------------------------
# Multiprocess parallel port-mode solving: just distributes several unmodified solve_mode calls across processes.
# ---------------------------------------------------------------------------
_W_PDS: dict = {}
_W_OPS: dict = {}
_W_KW: dict = {}
_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
# Variables the parent temporarily changes before spawning children (effective before children import numpy). NUMBA_NUM_THREADS is excluded:
# os.environ is process-wide; when the runner solves port modes in a background thread and the main thread is compiling numba code, numba's reload_config sees the changed
# thread count and raises RuntimeError (if the parent already started the numba thread pool; children then fail on SemLock and the parent hangs).
# Children's numba thread count is set by the engine-injected worker_bootstrap in the initializer, before importing numba.
_PARENT_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


# numba thread pinning is done by the engine-injected bootstrap (sets env vars before the child imports numba).
# The kernel module itself never reads/writes os.environ; the bootstrap is passed to the initializer via the worker_bootstrap parameter.


def _w_init(pds, mode=0, pol="te", bootstrap=None) -> None:
    if bootstrap is not None:
        bootstrap()
    _W_PDS.clear()
    _W_PDS.update(pds)
    _W_OPS.clear()
    _W_KW.clear()
    _W_KW.update(mode=mode, pol=pol)


def _w_solve(task):
    key, f = task
    pd = _W_PDS[key]
    if key not in _W_OPS:
        _W_OPS[key] = build_ops(pd)  # each process builds ops once per port geometry
    return solve_mode(pd, f, discrete=True, ops=_W_OPS[key], **_W_KW)


def solve_modes(
    pds: dict, tasks, nproc: int, mode=0, pol="te", env_ctx=None, worker_bootstrap=None
):
    """pds: {key: plane_data}; tasks: [(key, f), ...]. Returns solve_mode(pd, f, discrete=True) results in tasks order.
    nproc ≤ 1 runs serially (identical to calling solve_mode one by one). Children's BLAS / OpenMP thread counts are set to 1 during spawning by the caller-provided env_ctx
    (engine-layer context manager); numba thread count is set in the initializer.
    mode / pol pass through to solve_mode (each frequency selects independently, no cross-frequency tracking; see solve_mode_track for that).
    On Windows spawn is used; the caller script needs an `if __name__ == '__main__':` guard."""
    tasks = [(k, float(f)) for k, f in tasks]
    nproc = int(min(max(1, nproc), len(tasks))) if tasks else 1
    if nproc <= 1:
        ops = {}
        out = []
        for k, f in tasks:
            if k not in ops:
                ops[k] = build_ops(pds[k])
            out.append(solve_mode(pds[k], f, discrete=True, ops=ops[k], mode=mode, pol=pol))
        return out
    import concurrent.futures as cf
    import multiprocessing as mp
    from contextlib import nullcontext

    # group tasks of the same geometry together (chunksize) to reduce repeated build_ops per process; results returned in original tasks order
    chunk = max(1, len(tasks) // nproc)
    with env_ctx if env_ctx is not None else nullcontext():
        with cf.ProcessPoolExecutor(
            max_workers=nproc,
            mp_context=mp.get_context("spawn"),
            initializer=_w_init,
            initargs=(strip_cfg_for_worker(pds), mode, pol, worker_bootstrap),
        ) as ex:
            return list(ex.map(_w_solve, tasks, chunksize=chunk))
