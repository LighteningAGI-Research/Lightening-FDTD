"""PML conductivity profile (physical coordinates; independent of grid uniformity)."""

from __future__ import annotations

import numpy as np


def pml_sigma(
    pos: np.ndarray | float,
    lo_end: float,
    hi_end: float,
    p_lo: float,
    p_hi: float,
    R: float = 1e-10,
    m: float = 3,
) -> np.ndarray:
    """Polynomial-graded PML conductivity σ = σmax·u^m.

    Args:
        pos: Physical coordinate (scalar or array).
        lo_end, hi_end: Outer boundaries of the computational domain (PML outer edges).
        p_lo, p_hi: Physical PML thickness on each side (0 = no PML on that side).
        R: Theoretical normal-incidence reflection coefficient (in vacuum).
        m: Polynomial order.

    u is the relative depth into the PML (0 to 1); σmax = −(m+1)·ln(R)/(2p).
    Vacuum round-trip attenuation exp(−2∫σdx) = exp(−2σmax·p/(m+1)) = R.
    ln R uses detmath.log and u^m (integer m) uses
    repeated multiplication — np.log / np.power dispatch by CPU (AVX-512 takes
    SVML), differing by 1 ULP across machines; after this change the σ profile
    is bitwise identical on any machine. Non-integer m still uses np.power
    (no cross-machine bitwise guarantee).
    """
    from .detmath import ipow
    from .detmath import log as dlog

    if not (0 < R < 1):
        raise ValueError("R must be in (0, 1)")
    x = np.asarray(pos, dtype=float)
    sigma = np.zeros_like(x)
    lnR = dlog(R)
    if p_lo > 0:
        smax = -(m + 1) * lnR / (2 * p_lo)
        u = np.clip((lo_end + p_lo - x) / p_lo, 0.0, 1.0)
        sigma = sigma + smax * ipow(u, m)
    if p_hi > 0:
        smax = -(m + 1) * lnR / (2 * p_hi)
        u = np.clip((x - (hi_end - p_hi)) / p_hi, 0.0, 1.0)
        sigma = sigma + smax * ipow(u, m)
    return sigma
