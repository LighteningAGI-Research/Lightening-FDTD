"""Numba kernel for subpixel area fractions (used by fdtd3d.Prism.fill_xy).

Kept in a separate module for numba disk caching and so importing fdtd3d does
not load numba. Same formulas and ordering as fdtd3d.Prism._area_frac /
_section: breakpoints deduped by exact equality, ascending; per-column section
crossings sorted ascending; summation order unchanged -> bitwise identical
(ε⁻¹ and off-diagonal u arrays SHA-256-identical across 7 cases,
tools/area_check.py).
"""

import numba
import numpy as np


@numba.njit(cache=True)
def _section(E, xm, buf):
    n = 0
    for e in range(E.shape[0]):
        x1, y1, x2, y2 = E[e, 0], E[e, 1], E[e, 2], E[e, 3]
        if (x1 - xm) * (x2 - xm) < 0:
            buf[n] = y1 + (xm - x1) * (y2 - y1) / (x2 - x1)
            n += 1
    return np.sort(buf[:n])


@numba.njit(cache=True)
def _one(E, xl, xh, yl, yh, bp, buf):
    wx, wy = xh - xl, yh - yl
    nb = 0
    bp[nb] = xl
    nb += 1
    if xh != xl:
        bp[nb] = xh
        nb += 1
    for e in range(E.shape[0]):
        x1, y1, x2, y2 = E[e, 0], E[e, 1], E[e, 2], E[e, 3]
        xv = x1
        if xl < xv < xh:
            dup = False
            for q in range(nb):
                if bp[q] == xv:
                    dup = True
                    break
            if not dup:
                bp[nb] = xv
                nb += 1
        if y1 != y2:
            for yc in (yl, yh):
                if (y1 - yc) * (y2 - yc) < 0:
                    xc = x1 + (yc - y1) * (x2 - x1) / (y2 - y1)
                    if xl < xc < xh:
                        dup = False
                        for q in range(nb):
                            if bp[q] == xc:
                                dup = True
                                break
                        if not dup:
                            bp[nb] = xc
                            nb += 1
    s = np.sort(bp[:nb])
    A = 0.0
    for t in range(nb - 1):
        xa, xb = s[t], s[t + 1]
        ys = _section(E, 0.5 * (xa + xb), buf)
        L = 0.0
        for k in range(0, ys.size - 1, 2):
            L += max(0.0, min(yh, ys[k + 1]) - max(yl, ys[k]))
        A += ((xb - xa) / wx) * (L / wy)
    return A


@numba.njit(cache=True)
def area_frac_many(E, xl, xh, yl, yh, ii, jj):
    out = np.zeros(ii.size)
    bp = np.empty(3 * E.shape[0] + 2)
    buf = np.empty(E.shape[0] + 1)
    for q in range(ii.size):
        i, j = ii[q], jj[q]
        if xh[i] > xl[i] and yh[j] > yl[j]:
            out[q] = _one(E, xl[i], xh[i], yl[j], yh[j], bp, buf)
    return out
