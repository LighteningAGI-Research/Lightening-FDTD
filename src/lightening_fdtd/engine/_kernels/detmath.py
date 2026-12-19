"""Deterministic elementary functions: for host-side geometry/material/PML table building; bitwise identical on any CPU, OS, and numpy version.

Why needed:
  * `np.hypot` calls the C library hypot; glibc and MSVC UCRT can differ by 1 ULP;
  * numpy's `np.sin/np.cos/np.exp/np.log/np.power` dispatch by CPU: AVX-512 machines take SVML, others the bundled implementation or C library;
    different CPUs (Zen3 / Zen5 / Intel) and OSes can differ by 1 ULP;
  * `@` / `np.dot` go through BLAS (OpenBLAS picks kernels by CPU, may use FMA and change summation order).
These 1 ULP differences can flip the normal choice at Prism vertices, making the subpixel tensor u jump at thousands of grid points.

Approach: use only + − × ÷ and sqrt, which IEEE 754 mandates be correctly rounded, in a fixed order (numpy elementwise ufuncs perform one operation at a time and are never
fused into FMA; Python scalar arithmetic likewise). Results therefore depend only on inputs, not the machine. Accuracy: sin/cos ≤ ~1–2 ULP, log ≤ ~2 ULP.
Coefficients 1/n!, 1/(2k+1) are correctly rounded via Python integer fractions (Fraction → float rounds correctly).
"""

from __future__ import annotations

from fractions import Fraction
from math import factorial, frexp

import numpy as np

# Cody–Waite split of π/2 (fdlibm): _PIO2_1 has only 33 significant bits, so q·_PIO2_1 is exact for |q| < 2^20
_PIO2_1 = 1.57079632673412561417e00
_PIO2_1T = 6.07710050650619224932e-11
_PIO2 = 1.5707963267948966  # double nearest to π/2
_LN2_HI = 6.93147180369123816490e-01  # fdlibm: low bits zero, e·_LN2_HI exact for |e| < 2^11
_LN2_LO = 1.90821492927058770002e-10

# Taylor coefficients on |r| ≤ π/4 (truncation error < 1e-25)
_SIN_C = [
    float(Fraction((-1) ** k, factorial(2 * k + 1))) for k in range(1, 13)
]  # from r³: −1/3!, 1/5!, …
_COS_C = [
    float(Fraction((-1) ** k, factorial(2 * k))) for k in range(1, 13)
]  # from r²: −1/2!, 1/4!, …
# log((1+s)/(1−s)) = 2(s + s³/3 + s⁵/5 + …), |s| ≤ 0.1716, s² ≤ 0.0295, up to s³¹ (truncation < 1e-24)
_ATANH_C = [float(Fraction(1, 2 * k + 1)) for k in range(1, 16)]


def hypot2(a, b):
    """√(a² + b²), elementwise; replaces np.hypot (magnitudes here never overflow/underflow)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.sqrt(a * a + b * b)


def _poly_cos_sin(r):
    """(cos r, sin r) for |r| ≤ π/4; Horner scheme, fixed order."""
    r = np.asarray(r, float)
    r2 = r * r
    ps = np.full(r.shape, _SIN_C[-1])
    for c in reversed(_SIN_C[:-1]):
        ps = c + r2 * ps
    pc = np.full(r.shape, _COS_C[-1])
    for c in reversed(_COS_C[:-1]):
        pc = c + r2 * pc
    s = r + (r * r2) * ps
    co = 1.0 + r2 * pc
    return co, s


def _quadrant(q, c, s):
    """(cos, sin) of r + q·π/2: swap/negate by q mod 4 (exact)."""
    q = np.asarray(q) % 4
    cq = np.where(q == 0, c, np.where(q == 1, -s, np.where(q == 2, -c, s)))
    sq = np.where(q == 0, s, np.where(q == 1, c, np.where(q == 2, -s, -c)))
    # strip −0 (so zero angles and symmetric points are bitwise consistent)
    return cq + 0.0, sq + 0.0


def cos_sin(theta):
    """(cos θ, sin θ), elementwise, |θ| < 1e6. Replaces np.cos / np.sin."""
    t = np.asarray(theta, float)
    if np.any(~(np.abs(t) < 1e6)):
        raise ValueError("detmath.cos_sin requires finite values with |theta| < 1e6")
    q = np.rint(t / _PIO2)
    r = (t - q * _PIO2_1) - q * _PIO2_1T
    c, s = _poly_cos_sin(r)
    out = _quadrant(q.astype(np.int64), c, s)
    return (float(out[0]), float(out[1])) if np.ndim(theta) == 0 else out


def cos_sin_turns(k, n: int):
    """(cos 2πk/n, sin 2πk/n), k integer (array), n positive integer. Quadrant reduced exactly in integers, so regular-polygon vertices are exactly symmetric."""
    k = np.asarray(k, np.int64)
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    q = (8 * k + n) // (2 * n)  # round(4k/n) (ties up)
    rem = 4 * k - q * n  # |rem| ≤ n/2 → |r| ≤ π/4
    r = (rem.astype(float) / float(n)) * _PIO2
    c, s = _poly_cos_sin(r)
    out = _quadrant(q, c, s)
    return (float(out[0]), float(out[1])) if np.ndim(k) == 0 else out


def sin(x):
    return cos_sin(x)[1]


def cos(x):
    return cos_sin(x)[0]


def log(x: float) -> float:
    """Natural logarithm (scalar, finite x > 0). Replaces np.log / math.log."""
    x = float(x)
    if not (x > 0 and x < float("inf")):
        raise ValueError(f"detmath.log requires a positive finite value: {x!r}")
    m, e = frexp(x)  # x = m·2^e, m ∈ [0.5, 1), exact
    if m < 0.7071067811865476:
        m, e = m * 2.0, e - 1  # m ∈ [√½, √2), exact
    f = m - 1.0  # exact (Sterbenz)
    s = f / (2.0 + f)
    s2 = s * s
    p = _ATANH_C[-1]
    for c in reversed(_ATANH_C[:-1]):
        p = c + s2 * p
    lm = 2.0 * s + (2.0 * s) * (s2 * p)
    return (e * _LN2_HI) + ((e * _LN2_LO) + lm)


def ipow(u, m):
    """u**m: repeated multiplication (binary powering, fixed order) for non-negative integer m; otherwise falls back to np.power (no cross-machine bitwise guarantee; caller registers this)."""
    mf = float(m)
    u = np.asarray(u, float)
    if mf != int(mf) or mf < 0 or mf > 64:
        return np.power(u, mf)
    n = int(mf)
    out = np.ones_like(u)
    base = u
    while n:
        if n & 1:
            out = out * base
        n >>= 1
        if n:
            base = base * base
    return out
