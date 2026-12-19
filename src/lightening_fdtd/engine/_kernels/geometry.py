"""Geometry objects (axis-aligned Block) and per-cell ε averaging.

Physical basis (subpixel smoothing):
    The prototype only computes Ez (1D Ez/Hy and 2D TMz Ez/Hx/Hy). Ez is along
    z, while all material interfaces lie in the x-y plane and extend along z,
    so Ez is always parallel to the interfaces. The parallel electric field is
    continuous across an interface, and the cell average of D = εE equals
    <ε>·E, so the correct subpixel smoothing for the parallel component is the
    arithmetic mean of ε (the perpendicular component would need the mean of
    1/ε, which the prototype does not involve).
"""

from __future__ import annotations

from functools import reduce
from typing import Sequence

import numpy as np


class Block:
    """Axis-aligned box (a segment in 1D, a rectangle in 2D).

    Args:
        center: Center coordinates (length = dimensionality).
        size: Per-axis sizes, must be non-negative.
        index: Refractive index n ≥ 1 (non-dispersive).
        mesh_index: Refractive index used for mesh generation; defaults to index.
        name: Display name only.
    """

    def __init__(
        self,
        center: Sequence[float] | float,
        size: Sequence[float] | float,
        index: float,
        mesh_index: float | None = None,
        name: str = "",
    ) -> None:
        c = np.atleast_1d(np.asarray(center, dtype=float))
        s = np.atleast_1d(np.asarray(size, dtype=float))
        if c.shape != s.shape or c.ndim != 1:
            raise ValueError("center and size must have the same dimensionality")
        if np.any(s < 0):
            raise ValueError(f"Block size cannot be negative: {s}")
        if not np.isfinite(index) or index < 1:
            raise ValueError(f"Refractive index must be >= 1: {index}")
        if mesh_index is not None and (not np.isfinite(mesh_index) or mesh_index < 1):
            raise ValueError(f"mesh_index must be >= 1: {mesh_index}")
        self.center: np.ndarray = c
        self.size: np.ndarray = s
        self.index: float = float(index)
        self._mesh_index: float | None = None if mesh_index is None else float(mesh_index)
        self.name: str = name

    @property
    def dim(self) -> int:
        """Dimensionality."""
        return int(self.center.size)

    @property
    def lo(self) -> np.ndarray:
        """Lower bound on each axis."""
        return self.center - self.size / 2

    @property
    def hi(self) -> np.ndarray:
        """Upper bound on each axis."""
        return self.center + self.size / 2

    @property
    def eps(self) -> float:
        """Permittivity ε = n²."""
        return self.index**2

    @property
    def n_mesh(self) -> float:
        """Refractive index used for mesh computation."""
        return self.index if self._mesh_index is None else self._mesh_index

    def __repr__(self) -> str:
        return (
            f"Block(name={self.name!r}, center={self.center.tolist()}, "
            f"size={self.size.tolist()}, index={self.index})"
        )


def _blocks_overlap(a: Block, b: Block) -> bool:
    """Whether two Blocks intersect with positive measure."""
    return bool(np.all(np.minimum(a.hi, b.hi) - np.maximum(a.lo, b.lo) > 0))


def _outer(arrays: list[np.ndarray]) -> np.ndarray:
    """Outer product of several 1D arrays; result shape (n0, n1, ...)."""
    return reduce(np.multiply.outer, arrays)


def average_eps(
    cell_bounds: Sequence[tuple[np.ndarray, np.ndarray]],
    blocks: Sequence[Block],
    eps_bg: float,
    supersample: int = 16,
) -> np.ndarray:
    """Average ε per cell (arithmetic mean, valid for field components parallel to interfaces).

    Args:
        cell_bounds: cell_bounds[d] = (lo array, hi array), per-cell bounds on axis d.
        blocks: Block list; later blocks override earlier ones (same rule as Meep).
        eps_bg: Background permittivity.
        supersample: Samples per cell per axis when blocks overlap.

    Returns:
        Average ε array of shape (n0, n1, ...).

    Without overlaps, computed exactly as a product of analytic overlap lengths;
    with overlaps, computed by supersampling (midpoint samples).
    """
    dim = len(cell_bounds)
    los = [np.asarray(b[0], dtype=float) for b in cell_bounds]
    his = [np.asarray(b[1], dtype=float) for b in cell_bounds]
    for lo, hi in zip(los, his):
        if lo.shape != hi.shape or np.any(hi < lo):
            raise ValueError("Invalid cell_bounds: hi must be >= lo with matching shape")
    for b in blocks:
        if b.dim != dim:
            raise ValueError(f"Block dimension {b.dim} does not match grid dimension {dim}")
    shape = tuple(lo.size for lo in los)
    active = [b for b in blocks if np.all(b.size > 0)]

    overlap = any(
        _blocks_overlap(active[i], active[j])
        for i in range(len(active))
        for j in range(i + 1, len(active))
    )

    if not overlap:
        # exact: ε = ε_bg + Σ_b (ε_b − ε_bg)·Π_d overlap length / cell length
        eps = np.full(shape, float(eps_bg))
        for b in active:
            fracs = []
            for d in range(dim):
                L = his[d] - los[d]
                ov = np.clip(np.minimum(his[d], b.hi[d]) - np.maximum(los[d], b.lo[d]), 0.0, None)
                with np.errstate(invalid="ignore", divide="ignore"):
                    # zero-length cell: use whether the cell's point lies inside the block
                    f = np.where(
                        L > 0,
                        ov / np.where(L > 0, L, 1.0),
                        ((los[d] >= b.lo[d]) & (los[d] < b.hi[d])).astype(float),
                    )
                fracs.append(f)
            eps += (b.eps - eps_bg) * _outer(fracs)
        return eps

    # overlaps present: supersample; later blocks override earlier ones
    S = int(supersample)
    k = (np.arange(S) + 0.5) / S
    samples = [los[d][:, None] + k[None, :] * (his[d] - los[d])[:, None] for d in range(dim)]
    eps = np.empty(shape)
    # chunk along axis 0 to bound memory (~4e6 sample points per chunk)
    other = int(np.prod([shape[d] * S for d in range(1, dim)])) if dim > 1 else 1
    chunk = max(1, int(4_000_000 // max(1, other * S)))
    for i0 in range(0, shape[0], chunk):
        i1 = min(shape[0], i0 + chunk)
        axes = [samples[0][i0:i1].ravel()] + [samples[d].ravel() for d in range(1, dim)]
        arr = np.full(tuple(a.size for a in axes), float(eps_bg))
        for b in active:
            inds = [(axes[d] >= b.lo[d]) & (axes[d] < b.hi[d]) for d in range(dim)]
            mask = reduce(np.logical_and.outer, inds) if dim > 1 else inds[0]
            arr[mask] = b.eps
        new_shape: list[int] = []
        for d in range(dim):
            n = (i1 - i0) if d == 0 else shape[d]
            new_shape += [n, S]
        arr = arr.reshape(new_shape).mean(axis=tuple(range(1, 2 * dim, 2)))
        eps[i0:i1] = arr
    return eps
