"""Time signal: sinusoidal pulse with a Gaussian envelope."""

from __future__ import annotations

import numpy as np


class GaussianPulse:
    """Gaussian pulse J(t) = exp(−½((t−t0)/w)²)·sin(2πf0(t−t0)), zero for t > t_end.

    w = 1/(2π·df), t0 = cutoff·w, t_end = 2·t0.
    The envelope is symmetric about t0 and the sine is antisymmetric about t0;
    the truncation window [0, 2t0] is also symmetric about t0, so the signal
    has strictly zero DC component. Its spectrum is Gaussian centered at ±f0
    with standard deviation df.
    """

    def __init__(self, f0: float, df: float, cutoff: float = 6.0) -> None:
        if f0 <= 0 or df <= 0 or cutoff <= 0:
            raise ValueError("f0, df, and cutoff must be positive")
        self.f0 = float(f0)
        self.df = float(df)
        self.cutoff = float(cutoff)
        self.w = 1.0 / (2 * np.pi * self.df)
        self.t0 = self.cutoff * self.w
        self.t_end = 2 * self.t0

    def __call__(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate J(t); accepts scalars and arrays."""
        t_arr = np.asarray(t, dtype=float)
        tau = t_arr - self.t0
        val = np.exp(-0.5 * (tau / self.w) ** 2) * np.sin(2 * np.pi * self.f0 * tau)
        val = np.where((t_arr >= 0) & (t_arr <= self.t_end), val, 0.0)
        return float(val) if np.ndim(val) == 0 else val

    def __repr__(self) -> str:
        return f"GaussianPulse(f0={self.f0}, df={self.df}, cutoff={self.cutoff})"
