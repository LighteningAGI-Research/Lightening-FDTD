"""Flux-plane DFT monitors and lazy field views.

_PlaneDFT accumulates tangential E/H DFTs on a grid plane (S_n = E_b H_c* - E_c H_b*);
_plane extracts a slice in cyclic (b, c) order; _LazyE syncs the GPU backend before
any host read of the field dicts.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Monitors
# ---------------------------------------------------------------------------


class _PlaneDFT:
    """DFT of tangential E, H on the grid plane with normal axis (E at (n+1)dt, H at (n+½)dt).
    b = axis+1, c = axis+2 (cyclic); S_n = E_b H_c* − E_c H_b*. Both component pairs sit at the same in-plane positions."""

    def __init__(self, axis: int, index: int, sel_b, sel_c, w_b, w_c, freqs) -> None:
        self.axis, self.index = axis, index
        self.sel_b, self.sel_c = (
            sel_b,
            sel_c,
        )  # (b indices, c indices) for the E_b/H_c pair, then the E_c/H_b pair
        self.w_b, self.w_c = w_b, w_c  # area weights per pair (2D arrays)
        self.freqs = np.asarray(freqs, float)
        nf = self.freqs.size
        self.Eb = np.zeros((nf,) + w_b.shape, complex)
        self.Hc = np.zeros_like(self.Eb)
        self.Ec = np.zeros((nf,) + w_c.shape, complex)
        self.Hb = np.zeros_like(self.Ec)

    def power(
        self, sign: float = 1.0, ref: "_PlaneDFT | None" = None, beta=None, da: float | None = None
    ) -> np.ndarray:
        """∫ S·n̂ dA (n̂ along +axis); with ref, first subtract the reference run's fields ("subtract incident field").

        beta (optional, scalar or array matching the frequencies): the mode's β at each frequency. When given, the reading is divided
        by the discrete factor cos(βΔa/2) — H on the plane is the average of the two half-node H at k±½, so for a single forward mode
        S_measured = S_true·cos(βΔa/2) (in vacuum at h = 0.1 the raw reading is
        2.054% low, factor 0.979326). Default (beta=None) returns the raw reading, bitwise-identical to old behavior; with backward
        waves present this factor only holds for the forward part."""
        d = (lambda a, b: a - b) if ref is not None else (lambda a, b: a)
        Eb, Hc = d(self.Eb, ref.Eb if ref else 0), d(self.Hc, ref.Hc if ref else 0)
        Ec, Hb = d(self.Ec, ref.Ec if ref else 0), d(self.Hb, ref.Hb if ref else 0)
        p = np.sum(np.real(Eb * np.conj(Hc)) * self.w_b, axis=(1, 2)) - np.sum(
            np.real(Ec * np.conj(Hb)) * self.w_c, axis=(1, 2)
        )
        out = sign * 0.5 * p
        if beta is not None:
            if da is None:
                raise ValueError(
                    "da (step along axis a at this plane) is required when beta is given"
                )
            b = np.atleast_1d(np.asarray(beta, float))
            out = out / np.cos(b * float(da) / 2)
        return out


def _plane(F: np.ndarray, a: int, k: int) -> np.ndarray:
    """Slice at index k on axis a, remaining two axes ordered (b, c) = (a+1, a+2) cyclic."""
    P = np.take(F, k, axis=a)
    return P.T if a == 1 else P


class _LazyE(dict):
    """Sim3D.E when the C++ backend does not materialize E: sync before reads; internal stepping uses the raw dict (Sim3D._Eraw)."""

    def __init__(self, d, sync) -> None:
        super().__init__(d)
        self._sync = sync

    def __getitem__(self, k):
        self._sync()
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self._sync()
        return dict.get(self, k, default)

    def values(self):
        self._sync()
        return dict.values(self)

    def items(self):
        self._sync()
        return dict.items(self)
