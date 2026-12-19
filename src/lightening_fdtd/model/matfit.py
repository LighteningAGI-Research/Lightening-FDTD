"""Dispersion material fitting: sampled eps(f) -> Lorentz (+ optional Drude) poles.

Model (e^{-i wt} convention, Im eps > 0 = loss; f in Meep units 1/um)::

    eps(f) = eps_inf + sum_k sigma_k f0_k^2 / (f0_k^2 - f^2 - i f gamma_k)
             [ - sigma_D fp^2 / (f^2 + i f gamma_D) ]

Constraints: eps_inf >= 1 (eps_inf < 1 lowers the stable time-step ceiling);
sigma, gamma >= 0 (passive); with a given dt, f0_k <= 0.95/(pi dt) (CD stability:
w0 dt < 2). Objective: least squares on the complex relative residual (real and
imaginary parts separately), best of multiple random starts. The result builds
``engine._kernels.dispersion.Lorentz / Drude`` directly and maps onto Meep's
LorentzianSusceptibility / DrudeSusceptibility. Public entry point:
``lightening_fdtd.fit_material``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .. import errors
from ..engine._kernels.dispersion import Drude, Lorentz, eps_total


@dataclass
class FitResult:
    eps_inf: float
    poles: tuple
    f: np.ndarray
    eps_data: np.ndarray
    rms_rel: float
    max_rel: float
    info: dict = field(default_factory=dict)

    def eps(self, f):
        return eps_total(self.eps_inf, self.poles, f)

    def nk(self, f):
        n = np.sqrt(self.eps(f))
        return n.real, n.imag


def n_group(eps_fun, f, df=1e-6):
    """Group index n_g = n + f dn/df (n = Re sqrt(eps), central difference)."""
    n = lambda x: np.sqrt(eps_fun(x)).real  # noqa: E731
    return n(f) + f * (n(f + df) - n(f - df)) / (2 * df)


def _unpack(p, nl, drude):
    eps_inf = p[0]
    poles = [Lorentz(p[1 + 3 * k], p[2 + 3 * k], p[3 + 3 * k]) for k in range(nl)]
    if drude:
        poles.append(Drude(p[1 + 3 * nl], p[2 + 3 * nl], 1.0))
    return eps_inf, tuple(poles)


def fit_material(
    f,
    eps,
    n_lorentz=1,
    drude=False,
    dt=None,
    f0_guesses=None,
    n_starts=12,
    seed=0,
    weights=None,
    eps_inf_min=1.0,
    band=None,
) -> FitResult:
    """Fit complex eps sampled at frequencies f (1/um); returns the best FitResult.

    ``weights``: per-sample weights (default all 1). ``n_lorentz`` may be 0
    (pure Drude, requires drude=True). ``eps_inf_min``: lower bound on eps_inf;
    a large in-band eps_inf (e.g. 0.9 min Re eps) leaves only the small in-band
    dispersion to the poles, which is what makes subpixel interface averaging
    (of eps_inf alone) meaningful. ``band=(fmin, fmax)`` constrains pole
    frequencies outside the band (f0 > 1.2 fmax or f0 < 0.8 fmin, two random
    start families).
    """
    f = np.asarray(f, float)
    eps = np.asarray(eps, complex)
    if f.ndim != 1 or f.size < 2 or eps.shape != f.shape:
        raise errors.LfdtdError(
            "E4003",
            "material fit needs matching 1-D f / eps arrays with >= 2 samples",
            hint="Pass f (1/um) and complex eps sampled at the same frequencies.",
            msg_key="err.E4003.fit_shape",
        )
    if not np.all(np.isfinite(eps)) or np.any(np.abs(eps) == 0):
        raise errors.LfdtdError(
            "E4003",
            "material fit failed: eps samples must be finite and nonzero",
            hint="Remove NaN/Inf/zero samples; the relative-residual objective divides by |eps|.",
            msg_key="err.E4003.fit_eps",
        )
    if int(n_lorentz) < 0 or (int(n_lorentz) == 0 and not drude):
        raise errors.LfdtdError(
            "E4003",
            f"n_lorentz={n_lorentz} invalid: need >= 0, and n_lorentz=0 requires drude=True",
            hint="Use n_lorentz >= 1, or n_lorentz=0 with drude=True for a pure Drude fit.",
            msg_key="err.E4003.fit_nlorentz",
            params={"value": str(n_lorentz)},
        )
    if dt is not None and (not np.isfinite(dt) or dt <= 0):
        raise errors.LfdtdError(
            "E4003",
            f"dt={dt!r} invalid: the CD stability bound needs a positive finite dt",
            hint="Pass dt > 0 (Meep time units) or omit dt to skip the stability bound.",
            msg_key="err.E4003.fit_dt",
            params={"value": str(dt)},
        )
    if weights is not None:
        w = np.asarray(weights, float)
        if w.shape != f.shape or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
            raise errors.LfdtdError(
                "E4003",
                "weights must match len(f), be finite and nonnegative, and sum > 0",
                hint="Pass one nonnegative weight per sample (or omit weights).",
                msg_key="err.E4003.fit_weights",
            )
    if band is not None:
        bd = np.asarray(band, float)
        if bd.shape != (2,) or not np.all(np.isfinite(bd)) or not (0 < bd[0] < bd[1]):
            raise errors.LfdtdError(
                "E4003",
                f"band={band!r} invalid: need (fmin, fmax) with 0 < fmin < fmax",
                hint="Pass the sampled band as an ascending positive pair, or omit band.",
                msg_key="err.E4003.fit_band",
                params={"value": str(band)},
            )
    wsq = np.sqrt(np.ones_like(f) if weights is None else np.asarray(weights, float))
    fmax_stab = 0.95 / (np.pi * dt) if dt else np.inf
    fc = float(np.mean(f))
    scale = np.abs(eps)

    def resid(p):
        ei, poles = _unpack(p, n_lorentz, drude)
        r = (eps_total(ei, poles, f) - eps) / scale * wsq
        return np.concatenate([r.real, r.imag])

    lo0 = [float(eps_inf_min)] + [1e-3, 0.0, 0.0] * n_lorentz + ([1e-3, 0.0] if drude else [])
    hi0 = (
        [np.inf]
        + [min(fmax_stab, 1e3), np.inf, np.inf] * n_lorentz
        + ([1e3, np.inf] if drude else [])
    )
    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        lo, hi = list(lo0), list(hi0)
        if band is not None:  # each Lorentz pole randomly assigned above/below the band
            side = rng.integers(0, 2, n_lorentz) if n_lorentz else []
            for k, sd in enumerate(side):
                if sd:
                    lo[1 + 3 * k] = max(lo[1 + 3 * k], 1.2 * band[1])
                else:
                    hi[1 + 3 * k] = min(hi[1 + 3 * k], 0.8 * band[0])
            if any(l >= h for l, h in zip(lo, hi)):
                continue
        if f0_guesses is not None and s < len(f0_guesses):
            f0s = list(np.atleast_1d(f0_guesses[s]))
        else:  # poles outside the band (above primarily, also try below), log-uniform
            f0s = list(fc * 10 ** rng.uniform(-0.7, 1.3, n_lorentz))
        f0s = [min(x, 0.9 * fmax_stab) for x in f0s]
        p0 = [max(float(eps_inf_min), float(np.real(eps).mean()) * 0.5)]
        for x in f0s:
            p0 += [x, 0.01 * x, 1.0]
        if drude:
            p0 += [fc * 3, 0.05 * fc]
        lo_a, hi_a = np.array(lo), np.array(hi)
        # Clip margin only on finite bounds (inf - inf would be NaN); infinite
        # upper bounds stay infinite.
        hi_clip = np.full_like(hi_a, np.inf)
        fin = np.isfinite(hi_a)
        hi_clip[fin] = hi_a[fin] - 1e-12 * np.maximum(1, np.abs(hi_a[fin]))
        p0 = np.clip(p0, lo_a + 1e-12 * np.maximum(1, np.abs(lo_a)), hi_clip)
        try:
            r = least_squares(
                resid, p0, bounds=(lo, hi), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000
            )
        except ValueError:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise errors.LfdtdError(
            "E4003",
            "material fit failed: no optimizer start succeeded",
            hint="Check the sampled eps(f) for NaN/Inf or zero scale; relax band/dt constraints "
            "or supply f0_guesses.",
            msg_key="err.E4003.fit_nostart",
        )
    ei, poles = _unpack(best.x, n_lorentz, drude)
    rel = np.abs(eps_total(ei, poles, f) / eps - 1)
    return FitResult(
        ei,
        poles,
        f,
        eps,
        float(np.sqrt(np.mean(rel**2))),
        float(np.max(rel)),
        dict(
            cost=float(best.cost),
            nfev=int(best.nfev),
            fmax_stab=float(fmax_stab),
            n_lorentz=n_lorentz,
            drude=drude,
        ),
    )
