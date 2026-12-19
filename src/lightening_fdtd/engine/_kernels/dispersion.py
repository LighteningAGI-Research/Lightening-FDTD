"""Dispersive materials: Lorentz / Drude poles (Meep convention) and central-difference (CD) auxiliary differential equations.

Continuous model (e^{−iωt}, Im ε > 0 means loss; f, γ in Meep frequency units, ω0 = 2πf0, Γ = 2πγ):
    Lorentz: ε(f) = ε∞ + σ·f0²/(f0² − f² − i·f·γ)      (Meep LorentzianSusceptibility(frequency=f0, gamma, sigma))
    Drude  : ε(f) = ε∞ − σ·fp²/(f² + i·f·γ)             (Meep DrudeSusceptibility(frequency=fp, gamma, sigma))
Time domain: P̈ + ΓṖ + ω0²P = σω0²E (Drude drops the ω0²P term), D = ε∞E + ΣP.

CD discretization (same formulas and ordering as Meep 1.35 lorentzian_susceptibility::update_P):
    P^{n+1} = γ₁⁻¹·[P^n·(2 − ω0²Δt²·[Lorentz]) − γ₁·P^{n−1} + ω0²Δt²·(σ_pt·E^n)], γ₁ = 1 − ΓΔt/2, γ₁⁻¹ = 1/(1 + ΓΔt/2)
    then E^{n+1} = ε∞⁻¹(D^{n+1} − ΣP^{n+1}) (ε∞⁻¹ is the subpixel tensor, including off-diagonal terms).
Closed-form equivalent permittivity of the discrete scheme (derived by substituting a time-harmonic solution; used for unit tests and readback):
    ε_num(f; Δt) = ε∞ + σω0² / ([ω0²] − (2/Δt)²·sin²(πfΔt) − iΓ·sin(2πfΔt)/Δt)
Stability (lossless Lorentz, CD): requires ω0Δt < 2; checked at model build, raises on violation, never silently reduces Δt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Lorentz:
    f0: float
    gamma: float
    sigma: float

    lorentz = True

    def eps(self, f):
        f = np.asarray(f, float)
        return self.sigma * self.f0**2 / (self.f0**2 - f**2 - 1j * f * self.gamma)


@dataclass(frozen=True)
class Drude:
    fp: float
    gamma: float
    sigma: float = 1.0

    lorentz = False

    @property
    def f0(self) -> float:
        return self.fp

    def eps(self, f):
        f = np.asarray(f, float)
        return -self.sigma * self.fp**2 / (f**2 + 1j * f * self.gamma)


Pole = Lorentz | Drude


def eps_total(eps_inf: float, poles, f):
    """Continuous ε(f) = ε∞ + Σ pole terms."""
    out = np.full(np.shape(f), complex(eps_inf))
    for p in poles:
        out = out + p.eps(f)
    return out


def cd_coeffs(p: Pole, dt: float) -> tuple[float, float, float, float]:
    """(γ₁⁻¹, γ₁, ω0²Δt²·[Lorentz], ω0²Δt²); same names and meanings as Meep update_P variables."""
    w = 2 * np.pi * p.f0
    g = 2 * np.pi * p.gamma
    o = w * w * dt * dt
    return 1.0 / (1 + g * dt / 2), 1 - g * dt / 2, (o if p.lorentz else 0.0), o


def check_stable(p: Pole, dt: float) -> None:
    if p.lorentz and 2 * np.pi * p.f0 * dt >= 2.0:
        raise ValueError(
            f"CD dispersion scheme is unstable: omega0*dt = {2 * np.pi * p.f0 * dt:.3f} >= 2 ({p}). "
            "Reduce dt or refit this pole"
        )


def eps_num(eps_inf: float, poles, f, dt: float):
    """Equivalent permittivity of the CD-discretized scheme (see module docstring).
    sin uses detmath (np.sin dispatches by CPU,
    differing by 1 ULP across machines; this function's values feed the PML
    constant ε and frontend PML-segment pole scaling, i.e. host-side table building)."""
    from .detmath import sin as dsin

    f = np.asarray(f, float)
    out = np.full(f.shape, complex(eps_inf))
    s2 = (2 / dt * dsin(np.pi * f * dt)) ** 2
    s1 = dsin(2 * np.pi * f * dt) / dt
    for p in poles:
        w = 2 * np.pi * p.f0
        g = 2 * np.pi * p.gamma
        out = out + p.sigma * w * w / ((w * w if p.lorentz else 0.0) - s2 - 1j * g * s1)
    return out
