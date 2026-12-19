"""Analytic reference solutions for physics verification (extracted from the prototype).

Formulas are carried over verbatim from the prototype analytic reference modules
(``analytic.py``, ``analytic_ext.py``, ``analytic_sphere.py``); docstrings translated.
These are independent closed-form / series references used to verify the engine —
they never import engine code.

Units & conventions (Meep-compatible):
  * length a = 1 um, c = 1, frequency f = 1/lambda[um], vacuum wavenumber k0 = 2*pi*f;
  * time convention e^{-i w t}; lossy media have Im eps > 0; resonances have Im f < 0,
    Q = Re f / (-2 Im f);
  * polarization naming: "Ez" = {Ez, Hx, Hy} (E perpendicular to the 2D plane, s/TE at
    a slab), "Hz" = {Hz, Ex, Ey} (H perpendicular, p/TM); mu = 1 (non-magnetic).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import numpy as np

Pol = Literal["Ez", "Hz"]
EpsLike = complex | float | np.ndarray | Callable[[np.ndarray], np.ndarray]


def _eval_eps(eps: EpsLike, f: np.ndarray) -> np.ndarray:
    val = eps(f) if callable(eps) else eps
    return np.broadcast_to(np.asarray(val, dtype=complex), f.shape).copy()


# ---------------------------------------------------------------- Fresnel / TMM
def slab_RT(
    n: float, d: float, wavelengths: np.ndarray | float, n_out: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Normal-incidence reflectance / transmittance of a single lossless slab (Airy).

    r = (r12 + r23 e^{2i delta}) / (1 + r12 r23 e^{2i delta}), delta = 2 pi n d / lambda,
    r12 = (n_out - n)/(n_out + n), r23 = -r12; R = |r|^2, T = 1 - R (lossless).
    """
    lam = np.asarray(wavelengths, dtype=float)
    r12 = (n_out - n) / (n_out + n)
    r23 = -r12
    ph = np.exp(2j * (2 * np.pi * n * d / lam))
    r = (r12 + r23 * ph) / (1 + r12 * r23 * ph)
    R = np.abs(r) ** 2
    return R, 1.0 - R


def multilayer_RT(
    layers: list[tuple[float, float]],
    wavelengths: np.ndarray | float,
    n_in: float = 1.0,
    n_out: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Normal-incidence lossless multilayer R / T via the characteristic-matrix method.

    layers = [(n_1, d_1), ...]; light travels from n_in through the layers into n_out.
    M_j = [[cos delta, -i sin delta / n], [-i n sin delta, cos delta]], delta = 2 pi n d / lambda;
    [B, C]^T = prod M_j [1, n_out]^T, r = (n_in B - C)/(n_in B + C),
    T = 4 n_in n_out / |n_in B + C|^2. Reduces to slab_RT for a single layer.
    """
    lam = np.atleast_1d(np.asarray(wavelengths, dtype=float))
    B = np.ones(lam.shape, dtype=complex)
    C = np.full(lam.shape, n_out, dtype=complex)
    for n, d in reversed(layers):
        dl = 2 * np.pi * n * d / lam
        c, s = np.cos(dl), np.sin(dl)
        B, C = c * B - 1j * s / n * C, -1j * n * s * B + c * C
    den = n_in * B + C
    r = (n_in * B - C) / den
    R = np.abs(r) ** 2
    T = 4 * n_in * np.real(n_out) / np.abs(den) ** 2
    if np.ndim(wavelengths) == 0:
        return R[0], T[0]
    return R, T


def _kx(eps: np.ndarray, k0: np.ndarray, q: float) -> np.ndarray:
    """Normal wavenumber kx = sqrt(eps k0^2 - q^2) with Im kx >= 0 (and Re kx >= 0 when real)."""
    s = np.sqrt(eps * k0**2 - q**2 + 0j)
    return np.where(s.imag < 0, -s, s)


def _eta(kx: np.ndarray, eps: np.ndarray, k0: np.ndarray, pol: Pol) -> np.ndarray:
    """Tangential-field admittance: Ez pol eta = kx/k0; Hz pol eta = kx/(eps k0)."""
    return kx / k0 if pol == "Ez" else kx / (eps * k0)


class ObliqueRT(NamedTuple):
    r: np.ndarray
    t: np.ndarray
    R: np.ndarray
    T: np.ndarray


def multilayer_oblique(
    f: np.ndarray | float,
    ky: float,
    layers: Sequence[tuple[EpsLike, float]],
    pol: Pol,
    eps_in: float = 1.0,
    eps_out: EpsLike = 1.0,
) -> ObliqueRT:
    """Multilayer reflection / transmission at fixed tangential wavevector ky (oblique).

    layers = [(eps_1, d_1), ...] with interface normal x; q = 2 pi ky fixes the incidence
    angle per frequency: sin theta(f) = ky / (sqrt(eps_in) f). Per layer
    kx_j = sqrt(eps_j k0^2 - q^2) (Im >= 0), delta = kx_j d_j,
    M_j = [[cos delta, -i sin delta / eta], [-i eta sin delta, cos delta]];
    [B, C]^T = prod M_j [1, eta_out]^T,
    r = (eta_in B - C)/(eta_in B + C), t = 2 eta_in/(eta_in B + C),
    R = |r|^2, T = Re(eta_out)/Re(eta_in) |t|^2. Evanescent output gives T = 0;
    evanescent incidence (ky > sqrt(eps_in) f) returns nan. At ky = 0 both polarizations
    give the same R as the normal-incidence formulas.
    """
    if pol not in ("Ez", "Hz"):
        raise ValueError(f"pol must be 'Ez' or 'Hz', got {pol!r}")
    scalar = np.ndim(f) == 0
    f = np.atleast_1d(np.asarray(f, dtype=float))
    if np.any(f <= 0):
        raise ValueError("frequencies must be positive")
    if np.iscomplexobj(eps_in) or eps_in <= 0:
        raise ValueError("eps_in must be real and positive (lossless)")
    k0 = 2 * np.pi * f
    q = 2 * np.pi * ky
    e_in = np.full(f.shape, float(eps_in), dtype=complex)
    e_out = _eval_eps(eps_out, f)
    eta_in = _eta(_kx(e_in, k0, q), e_in, k0, pol)
    eta_out = _eta(_kx(e_out, k0, q), e_out, k0, pol)

    B = np.ones(f.shape, dtype=complex)
    C = eta_out.copy()
    for eps, d in reversed(list(layers)):
        e = _eval_eps(eps, f)
        kx = _kx(e, k0, q)
        dl = kx * d
        c = np.cos(dl)
        s_over_kx = d * np.sinc(dl / np.pi)  # sin(kx d)/kx -> d as kx -> 0
        if pol == "Ez":
            s_over_eta = s_over_kx * k0
            eta_s = kx * np.sin(dl) / k0
        else:
            s_over_eta = s_over_kx * e * k0
            eta_s = kx * np.sin(dl) / (e * k0)
        B, C = c * B - 1j * s_over_eta * C, -1j * eta_s * B + c * C

    den = eta_in * B + C
    evan = np.real(eta_in) <= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (eta_in * B - C) / den
        t = 2 * eta_in / den
        R = np.abs(r) ** 2
        T = np.real(eta_out) / np.real(eta_in) * np.abs(t) ** 2
    for arr in (r, t, R, T):
        arr[evan] = np.nan
    if scalar:
        return ObliqueRT(r[0], t[0], R[0], T[0])
    return ObliqueRT(r, t, R, T)


# ---------------------------------------------------------------- discrete Yee references
def yee_wavenumber(f: np.ndarray | float, n: float, h: float, dt: float) -> np.ndarray:
    """Numerical wavenumber of the 1D Yee scheme (uniform step h, time step dt, index n).

    Dispersion relation: sin(w dt/2)/(dt/2) = (1/n) sin(k~ h/2)/(h/2).
    """
    w = 2 * np.pi * np.asarray(f, dtype=float)
    return (2.0 / h) * np.arcsin(n * h / dt * np.sin(w * dt / 2))


def yee_interface_r(
    f: np.ndarray | float, n1: float, h1: float, n2: float, h2: float, dt: float
) -> np.ndarray:
    """Discrete reflection coefficient of an interface sitting on an E node.

    Left: index n1, step h1; right: index n2, step h2. With the dual-cell averaged eps at
    the node, continuity of E (t = 1 + r) gives
    r = (n1 C1 - n2 C2)/(n1 C1 + n2 C2), C_j = cos(k~_j h_j / 2).
    """
    C1 = np.cos(yee_wavenumber(f, n1, h1, dt) * h1 / 2)
    C2 = np.cos(yee_wavenumber(f, n2, h2, dt) * h2 / 2)
    return (n1 * C1 - n2 * C2) / (n1 * C1 + n2 * C2)


def slab_R_yee(
    f: np.ndarray | float,
    n: float,
    d: float,
    h_in: float,
    h_out: float,
    dt: float,
    n_out: float = 1.0,
) -> np.ndarray:
    """Discrete reflectance of a symmetric slab in the 1D Yee scheme (Fabry-Perot with
    discrete interface coefficients and numerical wavenumber k~ d)."""
    r12 = yee_interface_r(f, n_out, h_out, n, h_in, dt)
    ph = np.exp(2j * yee_wavenumber(f, n, h_in, dt) * d)
    r = (r12 - r12 * ph) / (1 - r12 * r12 * ph)
    return np.abs(r) ** 2


# ---------------------------------------------------------------- dispersion models
def lorentz_eps(
    f: np.ndarray | float, eps_inf: float, sigma: float, f0: float, gamma: float
) -> np.ndarray:
    """Single-pole Lorentz permittivity (Meep LorentzianSusceptibility convention):
    eps(f) = eps_inf + sigma f0^2 / (f0^2 - f^2 - i f gamma)."""
    f = np.asarray(f, dtype=float)
    return eps_inf + sigma * f0**2 / (f0**2 - f**2 - 1j * f * gamma)


def drude_eps(
    f: np.ndarray | float, eps_inf: float, fp: float, gamma: float, sigma: float = 1.0
) -> np.ndarray:
    """Drude permittivity (Meep DrudeSusceptibility convention):
    eps(f) = eps_inf - sigma fp^2 / (f^2 + i f gamma)."""
    f = np.asarray(f, dtype=float)
    return eps_inf - sigma * fp**2 / (f**2 + 1j * f * gamma)


# ---------------------------------------------------------------- slab waveguide dispersion
def _bisect_increasing(
    g: Callable[[float], float], lo: float, hi: float, max_iter: int = 200
) -> float:
    """Root of a monotonically increasing g on [lo, hi], bisected to adjacent floats."""
    glo = g(lo)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        gm = g(mid)
        if (gm < 0) == (glo < 0):
            lo, glo = mid, gm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _slab_phase_mismatch(kx: float, gam: float, d: float, order: int, eta: float) -> float:
    """G = kx d - j pi - 2 arctan(eta gam / kx); G = 0 is the mode-j dispersion equation."""
    return kx * d - order * np.pi - 2 * np.arctan2(eta * gam, kx)


def slab_waveguide_freq(
    k: np.ndarray | float, d: float, n_core: float, pol: Pol, order: int = 0, n_clad: float = 1.0
) -> np.ndarray:
    """Guided-mode frequency f(k) of a symmetric slab (core thickness d, index n_core,
    cladding n_clad). beta = 2 pi k; kappa = sqrt(n_core^2 k0^2 - beta^2),
    gamma = sqrt(beta^2 - n_clad^2 k0^2), eta = 1 (Ez/TE) or (n_core/n_clad)^2 (Hz/TM).
    Unified dispersion G(f) = kappa d - j pi - 2 arctan(eta gamma/kappa) = 0, monotone in
    f on (k/n_core, k/n_clad); returns nan at/below cutoff."""
    if pol not in ("Ez", "Hz"):
        raise ValueError(f"pol must be 'Ez' or 'Hz', got {pol!r}")
    if order < 0:
        raise ValueError("order must be >= 0")
    eta = 1.0 if pol == "Ez" else (n_core / n_clad) ** 2
    ks = np.atleast_1d(np.asarray(k, dtype=float))
    out = np.full(ks.shape, np.nan)
    for i, kk in enumerate(ks):
        beta = 2 * np.pi * abs(kk)
        if beta == 0:
            continue

        def g(fr: float, beta: float = beta) -> float:
            k0 = 2 * np.pi * fr
            kx = np.sqrt(max(n_core**2 * k0**2 - beta**2, 0.0))
            gam = np.sqrt(max(beta**2 - n_clad**2 * k0**2, 0.0))
            return _slab_phase_mismatch(kx, gam, d, order, eta)

        lo, hi = abs(kk) / n_core, abs(kk) / n_clad
        if g(hi) <= 0:
            continue
        out[i] = _bisect_increasing(g, lo, hi)
    return out[0] if np.ndim(k) == 0 else out


def slab_waveguide_k(
    f: np.ndarray | float, d: float, n_core: float, pol: Pol, order: int = 0, n_clad: float = 1.0
) -> np.ndarray:
    """Inverse of slab_waveguide_freq: guided-mode k at frequency f (n_eff = k/f);
    nan at/below cutoff."""
    if pol not in ("Ez", "Hz"):
        raise ValueError(f"pol must be 'Ez' or 'Hz', got {pol!r}")
    eta = 1.0 if pol == "Ez" else (n_core / n_clad) ** 2
    fs = np.atleast_1d(np.asarray(f, dtype=float))
    out = np.full(fs.shape, np.nan)
    for i, fr in enumerate(fs):
        k0 = 2 * np.pi * fr

        def g(kk: float, k0: float = k0) -> float:  # negated to make it increasing
            beta = 2 * np.pi * kk
            kx = np.sqrt(max(n_core**2 * k0**2 - beta**2, 0.0))
            gam = np.sqrt(max(beta**2 - n_clad**2 * k0**2, 0.0))
            return -_slab_phase_mismatch(kx, gam, d, order, eta)

        lo, hi = n_clad * fr, n_core * fr
        if g(lo) >= 0:
            continue
        out[i] = _bisect_increasing(g, lo, hi)
    return out[0] if np.ndim(f) == 0 else out


def slab_waveguide_cutoff_freq(d: float, n_core: float, order: int, n_clad: float = 1.0) -> float:
    """Cutoff frequency of slab mode j: f_c = j / (2 d sqrt(n_core^2 - n_clad^2))
    (same for both polarizations; j = 0 has no cutoff)."""
    return order / (2 * d * np.sqrt(n_core**2 - n_clad**2))


# ---------------------------------------------------------------- Mie / cylinder series
def sphere_coeffs(l, x, n):
    """Mie coefficients (a_l, b_l), Bohren & Huffman 4.53 with xi = x h^(1); x real, n complex."""
    from scipy.special import spherical_jn, spherical_yn

    def _h(l, x, d=False):
        return spherical_jn(l, x, derivative=d) + 1j * spherical_yn(l, x, derivative=d)

    def _psi(l, x):
        return x * spherical_jn(l, x)

    def _dpsi(l, x):
        return spherical_jn(l, x) + x * spherical_jn(l, x, derivative=True)

    def _xi(l, x):
        return x * _h(l, x)

    def _dxi(l, x):
        return _h(l, x) + x * _h(l, x, True)

    m = complex(n)
    pmx, dpmx = _psi(l, m * x), _dpsi(l, m * x)
    px, dpx = _psi(l, x), _dpsi(l, x)
    xx, dxx = _xi(l, x), _dxi(l, x)
    a = (m * pmx * dpx - px * dpmx) / (m * pmx * dxx - xx * dpmx)
    b = (pmx * dpx - m * px * dpmx) / (pmx * dxx - m * xx * dpmx)
    return a, b


def sphere_efficiencies(f, R, n, tol=1e-15):
    """Scattering / extinction efficiencies Q_sca = sigma_sca/(pi R^2), Q_ext per frequency.
    Order starts at x + 4 x^{1/3} + 5 and grows until the last 3 orders contribute < tol.
    Returns (Q_sca, Q_ext, orders_used)."""
    f = np.atleast_1d(np.asarray(f, float))
    Qs, Qe, L = np.empty(f.size), np.empty(f.size), np.empty(f.size, int)
    for i, fi in enumerate(f):
        x = 2 * np.pi * fi * R
        lmax = int(x + 4 * x ** (1 / 3) + 5)
        while True:
            terms = [(2 * l + 1, *sphere_coeffs(l, x, n)) for l in range(1, lmax + 1)]
            s = np.array([w * (abs(a) ** 2 + abs(b) ** 2) for w, a, b in terms])
            if s[-3:].sum() < tol * s.sum() or lmax > 200:
                break
            lmax *= 2
        Qs[i] = 2 / x**2 * s.sum()
        Qe[i] = 2 / x**2 * sum(w * (a + b).real for w, a, b in terms)
        L[i] = lmax
    return Qs, Qe, L


def cylinder_coeffs(orders: np.ndarray, x: float, m: complex, pol: Pol) -> np.ndarray:
    """2D cylinder scattering coefficients (Bohren & Huffman 1983 sec. 8.4; x = k_host r,
    m = n_cyl/n_host), written with the logarithmic derivative D_n = J_n'(mx)/J_n(mx)
    to stay bounded for complex m."""
    import scipy.special as sp

    n = np.asarray(orders)
    mx = m * x
    D = sp.jvp(n, mx) / sp.jv(n, mx)
    J, Jp = sp.jv(n, x), sp.jvp(n, x)
    H, Hp = sp.hankel1(n, x), sp.h1vp(n, x)
    with np.errstate(invalid="ignore", over="ignore"):
        if pol == "Ez":
            c = (Jp - m * D * J) / (Hp - m * D * H)
        else:
            c = (m * Jp - D * J) / (m * Hp - D * H)
    # high orders at small x overflow H_n: denominator inf -> coefficient 0 (negligible)
    return np.where(np.isfinite(c), c, 0.0)


def cylinder_efficiencies(
    f: np.ndarray | float,
    radius: float,
    eps: EpsLike,
    pol: Pol,
    eps_host: float = 1.0,
    tol: float = 1e-12,
    n_max: int = 400,
):
    """2D cylinder scattering efficiencies per unit length (cross section / 2r):
    Q_sca = (2/x) sum |c_n|^2, Q_ext = (2/x) Re sum c_n (optical theorem), Q_abs = Q_ext - Q_sca.
    Returns (Q_sca, Q_ext, Q_abs) arrays (scalars for scalar f)."""
    if pol not in ("Ez", "Hz"):
        raise ValueError(f"pol must be 'Ez' or 'Hz', got {pol!r}")
    scalar = np.ndim(f) == 0
    f = np.atleast_1d(np.asarray(f, dtype=float))
    epsv = _eval_eps(eps, f)
    nh = np.sqrt(eps_host)
    Qs, Qe = np.empty(f.shape), np.empty(f.shape)
    for i, fr in enumerate(f):
        x = 2 * np.pi * fr * nh * radius
        m = np.sqrt(epsv[i] / eps_host)
        N = int(np.ceil(x + 4 * x ** (1 / 3) + 5))
        while True:
            n = np.arange(N + 1)
            c = cylinder_coeffs(n, x, m, pol)
            w = np.where(n == 0, 1.0, 2.0)
            terms = w * np.abs(c) ** 2
            S = terms.sum()
            chg = terms[-3:].sum() / S if S > 0 else 0.0
            if chg < tol * 1e-2:
                break
            N *= 2
            if N > n_max:
                raise RuntimeError(f"f={fr}: series not converged within n_max={n_max}")
        Qs[i] = 2 / x * S
        Qe[i] = 2 / x * np.real(np.sum(w * c))
    if scalar:
        return Qs[0], Qe[0], (Qe - Qs)[0]
    return Qs, Qe, Qe - Qs
