"""Lumerical-style non-uniform rectilinear mesh generator.

Mirrors Lumerical mesh settings: auto non-uniform mesh (mesh accuracy / points per wavelength),
mesh override (local step or equivalent index, with priority, can refine or coarsen),
grading (max ratio between adjacent cells), min/max step, forced symmetry, keypoint alignment.

Each coordinate axis is meshed independently (rectilinear grid lines span the whole domain). Algorithm: see generate_mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import numpy as np

from .geometry import Block

# mesh accuracy → points per wavelength in material
PPW_TABLE: dict[int, int] = {1: 6, 2: 10, 3: 14, 4: 18, 5: 22, 6: 26, 7: 30, 8: 34}


def _trapezoid(y, x):
    """Trapezoidal integral on NumPy 1.26 (np.trapz) and 2.x (np.trapezoid)."""
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = np.trapz
    return fn(y, x)


def default_dt_steps(steps, rule: str = "exact") -> float:
    """Default time step (3D); steps are the step arrays of the three axes. All default-Δt sites go through here: frontend, Sim3D, multi-GPU, mode planes (PLAN §1.6).

    Since 12-18 (user: "change it, gate first"): Δt = (√3/2)·Δt_max, where Δt_max = 1/√(Σ_a 1/min(d_a)²) is the 3D Yee stability limit.
    The safety factor matches the old uniform-grid formula 0.5·min(d); the two are equal for uniform grids. The old formula is too small
    when only some axes are refined: the long taper L300 (x 0.05, yz 0.025) takes 1.1547× Lumerical's step count.
    - When the three axes' min steps differ relatively by ≤ 1e-9 (uniform, or all axes refined together), keep the old 0.5·min, bitwise identical to before;
    - rule='legacy' (KernelConfig.dt_rule) always reverts to the old formula."""
    mins = [float(np.min(np.asarray(d, float))) for d in steps]
    legacy = 0.5 * min(mins)
    if str(rule).strip().lower() == "legacy":
        return legacy
    if max(mins) <= min(mins) * (1.0 + 1e-9):
        return legacy
    return float((math.sqrt(3.0) / 2.0) / math.sqrt(sum(1.0 / (m * m) for m in mins)))


def default_dt(lines, rule: str = "exact") -> float:
    """Grid-line version of default_dt_steps; lines are the grid-line coordinates of the three axes."""
    return default_dt_steps([np.diff(np.asarray(l, float)) for l in lines], rule)


# ---------------------------------------------------------------------------
# Point/edge weight primitives (migrated from fdtd1d.point_weights / fdtd2d.edge_interp_weights)
# ---------------------------------------------------------------------------
SNAP_TOL = 1e-9  # a point closer than SNAP_TOL·local step to a node counts as exactly on the node


def point_weights(lines: np.ndarray, x: float, mode: str = "interp") -> list[tuple[int, float]]:
    """Distribution weights [(node index, weight), ...] of point x on 1D grid lines; weights sum to 1.

    mode="interp": linear interpolation (exact in-cell position, Meep's approach). Degenerates to a single node when x is exactly on a node.
    mode="snap": snap to the nearest node (position error up to half a cell, a first-order error).
    """
    if mode == "snap":
        return [(int(np.argmin(np.abs(lines - x))), 1.0)]
    if mode != "interp":
        raise ValueError(f"Unknown mode: {mode}")
    if not (lines[0] <= x <= lines[-1]):
        raise ValueError(f"Point {x} is outside the grid bounds")
    k = int(np.clip(np.searchsorted(lines, x, side="right") - 1, 0, lines.size - 2))
    h = lines[k + 1] - lines[k]
    t = (x - lines[k]) / h
    if t <= SNAP_TOL:
        return [(k, 1.0)]
    if t >= 1 - SNAP_TOL:
        return [(k + 1, 1.0)]
    return [(k, 1.0 - t), (k + 1, t)]


def edge_interp_weights(lines: np.ndarray, i: int) -> tuple[float, float]:
    """Weights to linearly interpolate quantities at x_{i−½}, x_{i+½} onto node x_i (distance-weighted).

    x_i − x_{i−½} = Δ_{i−1}/2, x_{i+½} − x_i = Δ_i/2,
    F(x_i) = [F_{i−½}·Δ_i + F_{i+½}·Δ_{i−1}] / (Δ_{i−1} + Δ_i).
    On non-uniform grids a plain average is wrong (it introduces an O(Δ_i − Δ_{i−1}) first-order error).
    """
    dm = lines[i] - lines[i - 1]
    dp = lines[i + 1] - lines[i]
    return dp / (dm + dp), dm / (dm + dp)


@dataclass
class MeshOverride:
    """Local mesh override region.

    step: per-axis step, None = no override on that axis; alternatively equivalent_index (λ/(ppw·n_eq)).
    With multiple overrides on one interval, the smallest step in the highest-priority group directly replaces the auto value.
    """

    center: Sequence[float] | float
    size: Sequence[float] | float
    step: Optional[Sequence[Optional[float]]] | float | None = None
    equivalent_index: Optional[float] = None
    priority: int = 0

    def __post_init__(self) -> None:
        self.center = np.atleast_1d(np.asarray(self.center, dtype=float))
        self.size = np.atleast_1d(np.asarray(self.size, dtype=float))
        if self.center.shape != self.size.shape:
            raise ValueError("MeshOverride center and size must have the same dimensionality")
        if np.any(self.size < 0):
            raise ValueError("MeshOverride size cannot be negative")
        if self.step is not None:
            st = [self.step] if np.isscalar(self.step) else list(self.step)
            if len(st) != self.center.size:
                raise ValueError("MeshOverride.step length must equal dimensionality")
            for s in st:
                if s is not None and s <= 0:
                    raise ValueError("MeshOverride step must be positive")
            self.step = st
        if self.equivalent_index is not None and self.equivalent_index < 1:
            raise ValueError("equivalent_index must be >= 1")
        if self.step is None and self.equivalent_index is None:
            raise ValueError("MeshOverride requires step or equivalent_index")

    @property
    def lo(self) -> np.ndarray:
        return self.center - self.size / 2

    @property
    def hi(self) -> np.ndarray:
        return self.center + self.size / 2

    def axis_step(self, d: int, wavelength: float, ppw: float) -> Optional[float]:
        """Override step on axis d; None if that axis is not overridden."""
        if self.step is not None and self.step[d] is not None:
            return float(self.step[d])
        if self.equivalent_index is not None:
            return wavelength / (ppw * self.equivalent_index)
        return None


@dataclass
class AutoMesh:
    """Auto non-uniform mesh parameters (Lumerical's auto non-uniform mesh)."""

    wavelength: float
    accuracy: int = 2
    points_per_wavelength: float | None = None
    grading: float = math.sqrt(2)
    min_step: float = 1e-4
    max_step: float | None = None
    allow_grading: Sequence[bool] | None = None
    force_symmetric: Sequence[bool] | None = None
    snap_to_interfaces: bool = True
    keypoints: Sequence[Sequence[float]] | Sequence[float] | None = None
    slope_fraction: float = 0.6

    def __post_init__(self) -> None:
        if self.wavelength <= 0:
            raise ValueError("wavelength must be positive")
        if self.points_per_wavelength is None and self.accuracy not in PPW_TABLE:
            raise ValueError("accuracy must be an integer in 1..8")
        if self.points_per_wavelength is not None and self.points_per_wavelength <= 0:
            raise ValueError("points_per_wavelength must be positive")
        if not self.grading > 1:
            raise ValueError("grading must be > 1")
        if self.min_step <= 0:
            raise ValueError("min_step must be positive")
        if self.max_step is not None and self.max_step < self.min_step:
            raise ValueError("max_step must be >= min_step")
        if not (0 < self.slope_fraction <= 1):
            raise ValueError("slope_fraction must be in (0, 1]")

    @property
    def ppw(self) -> float:
        """Points per wavelength in material."""
        if self.points_per_wavelength is not None:
            return float(self.points_per_wavelength)
        return float(PPW_TABLE[self.accuracy])

    def axis_flag(self, flags: Sequence[bool] | None, d: int, default: bool) -> bool:
        if flags is None:
            return default
        return bool(flags[d])

    def axis_keypoints(self, d: int, dim: int) -> list[float]:
        """User keypoints on axis d. keypoints is one list per axis; in 1D a flat list is also accepted."""
        if self.keypoints is None:
            return []
        kp = list(self.keypoints)
        if dim == 1 and all(np.isscalar(v) for v in kp):
            return [float(v) for v in kp]
        if len(kp) != dim:
            raise ValueError("keypoints must be a list of coordinate sequences, one per axis")
        return [float(v) for v in np.atleast_1d(kp[d])]


def _normalize_pml(pml: Any, dim: int) -> list[tuple[float, float]]:
    """Normalize the pml argument to [(p_lo, p_hi), ...]. Accepts None, scalar, per-axis scalar, or per-axis pair."""
    if pml is None:
        return [(0.0, 0.0)] * dim
    if np.isscalar(pml):
        return [(float(pml), float(pml))] * dim
    items = list(pml)
    if len(items) != dim:
        raise ValueError("pml length must equal dimensionality")
    out = []
    for it in items:
        if np.isscalar(it):
            out.append((float(it), float(it)))
        else:
            a, b = it
            out.append((float(a), float(b)))
    for a, b in out:
        if a < 0 or b < 0:
            raise ValueError("PML thickness cannot be negative")
    return out


class RectilinearMesh:
    """Rectilinear non-uniform mesh.

    Attributes:
        lines: Grid lines per axis (strictly increasing), including the PML region.
        pml: Actual physical PML thickness on both sides of each axis.
        info: Generation details (keypoints, interval table, repair rounds, warnings, etc.).
    """

    def __init__(
        self,
        lines: Sequence[np.ndarray],
        pml: Sequence[tuple[float, float]] | None = None,
        info: dict | None = None,
    ) -> None:
        self.lines: list[np.ndarray] = [np.asarray(l, dtype=float).copy() for l in lines]
        for l in self.lines:
            if l.ndim != 1 or l.size < 2 or np.any(np.diff(l) <= 0):
                raise ValueError(
                    "Grid lines must be a strictly increasing 1D array with at least 2 points"
                )
        self.pml: list[tuple[float, float]] = _normalize_pml(pml, len(self.lines))
        self.info: dict = info if info is not None else {}

    @classmethod
    def uniform(
        cls,
        lo: Sequence[float] | float,
        hi: Sequence[float] | float,
        step: Sequence[float] | float,
        pml: Any = None,
    ) -> "RectilinearMesh":
        """Uniform mesh: lines = lo + arange(n+1)·step; requires (hi−lo)/step to be an integer."""
        lo_a = np.atleast_1d(np.asarray(lo, dtype=float))
        hi_a = np.atleast_1d(np.asarray(hi, dtype=float))
        st = np.broadcast_to(np.atleast_1d(np.asarray(step, dtype=float)), lo_a.shape)
        lines = []
        for a, b, h in zip(lo_a, hi_a, st):
            n = int(round((b - a) / h))
            if n < 1 or abs(n * h - (b - a)) > 1e-6 * h:
                raise ValueError(
                    f"Interval [{a}, {b}] length is not an integer multiple of step {h}"
                )
            lines.append(a + np.arange(n + 1) * h)
        return cls(lines, pml, {"type": "uniform", "step": st.tolist()})

    @property
    def dim(self) -> int:
        return len(self.lines)

    def steps(self, d: int) -> np.ndarray:
        """Primary grid spacing on axis d: Δ_i = x_{i+1} − x_i."""
        return np.diff(self.lines[d])

    def summary(self) -> dict:
        """Per-axis cell count, min/max step, max adjacent-step ratio, total cell count."""
        axes = []
        total = 1
        for d in range(self.dim):
            h = self.steps(d)
            ratio = float(np.max(np.maximum(h[1:] / h[:-1], h[:-1] / h[1:]))) if h.size > 1 else 1.0
            axes.append(
                {
                    "axis": "xyz"[d],
                    "cells": int(h.size),
                    "min_step": float(h.min()),
                    "max_step": float(h.max()),
                    "max_ratio": ratio,
                    "extent": [float(self.lines[d][0]), float(self.lines[d][-1])],
                    "pml": list(self.pml[d]),
                }
            )
            total *= int(h.size)
        return {"axes": axes, "total_cells": total}

    def __repr__(self) -> str:
        s = self.summary()
        parts = [f"{a['axis']}:{a['cells']}" for a in s["axes"]]
        return f"RectilinearMesh({', '.join(parts)}, total={s['total_cells']})"


# ---------------------------------------------------------------------------
# Single-axis mesh generation
# ---------------------------------------------------------------------------


def _merge_keypoints(pts: Sequence[float], a: float, b: float, min_step: float) -> list[float]:
    """Keep points within [a, b], merging points closer than min_step; a and b are always kept."""
    inner = sorted(p for p in set(pts) if a < p < b)
    out = [a]
    for p in inner:
        if p - out[-1] >= min_step and b - p >= min_step:
            out.append(p)
    out.append(b)
    return out


def _size_field(
    x: np.ndarray, A: np.ndarray, B: np.ndarray, h: np.ndarray, s: float, chunk: int = 8192
) -> np.ndarray:
    """Size field H(x) = min_j [h_j + s·dist(x, [A_j, B_j])], chunked vectorization."""
    out = np.empty_like(x)
    for i in range(0, x.size, chunk):
        xc = x[i : i + chunk, None]
        dist = np.maximum(0.0, np.maximum(A[None, :] - xc, xc - B[None, :]))
        out[i : i + chunk] = np.min(h[None, :] + s * dist, axis=1)
    return out


def _interval_lines(
    Aj: float, Bj: float, A: np.ndarray, B: np.ndarray, h: np.ndarray, s: float, extra: int
) -> np.ndarray:
    """Place grid lines uniformly in Φ(x)=∫dx/H within [Aj, Bj] (both ends included)."""
    # coarse integral estimate first to pick the sample count K
    x0 = np.linspace(Aj, Bj, 257)
    I0 = _trapezoid(1.0 / _size_field(x0, A, B, h, s), x0)
    K = int(np.clip(50 * I0, 256, 200000))
    xs = np.linspace(Aj, Bj, K + 1)
    inv = 1.0 / _size_field(xs, A, B, h, s)
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(xs))])
    I = phi[-1]
    # remove a spurious extra cell from floating-point noise (e.g. I = 5.0000000001)
    N = max(1, int(math.ceil(I - 1e-9))) + extra
    targets = np.linspace(0.0, I, N + 1)
    pts = np.interp(targets, phi, xs)
    pts[0], pts[-1] = Aj, Bj
    return pts


def _bbox(b) -> tuple:
    """Bounding box (lo, hi, size) for mesh generation. Objects with lo/hi/size attributes (Block) use them directly — bitwise identical to before;
    other objects (fdtd3d.Prism etc.) use bounds() → (lo, hi), size = hi − lo."""
    if hasattr(b, "lo") and hasattr(b, "hi") and hasattr(b, "size"):
        return b.lo, b.hi, b.size
    lo, hi = b.bounds()
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    return lo, hi, hi - lo


def _mesh_axis(
    d: int,
    dim: int,
    a0: float,
    a1: float,
    p_lo: float,
    p_hi: float,
    blocks: Sequence[Block],
    auto: AutoMesh,
    overrides: Sequence[MeshOverride],
    n_bg: float,
) -> tuple[np.ndarray, tuple[float, float], dict]:
    """Generate grid lines for axis d. Returns (lines, (actual p_lo, actual p_hi), info).
    blocks: Block, or any object with dim, bounds(), n_mesh (e.g. fdtd3d.Prism; treated by bounding box, see _bbox)."""
    i0, i1 = a0 + p_lo, a1 - p_hi
    if not i1 > i0:
        raise ValueError(f"Axis {d} PML is too thick; inner region is empty")
    lam, ppw = auto.wavelength, auto.ppw
    warnings: list[str] = []
    bbs = [(_bbox(b), b.n_mesh) for b in blocks]

    # --- 1. keypoints ---
    kp: list[float] = [i0, i1]
    if auto.snap_to_interfaces:
        for (blo, bhi, _), _ in bbs:
            kp += [float(blo[d]), float(bhi[d])]
        for b in blocks:  # polygon vertices of Prism etc. (taper tips, cross-section jumps)
            kpf = getattr(b, "keypoints", None)
            if kpf is not None:
                kp += [float(p) for p in kpf(d)]
    ov_axis = [(o, o.axis_step(d, lam, ppw)) for o in overrides]
    ov_axis = [(o, st) for o, st in ov_axis if st is not None]
    for o, _ in ov_axis:
        kp += [float(o.lo[d]), float(o.hi[d])]
    kp += auto.axis_keypoints(d, dim)
    kp = [p for p in kp if i0 <= p <= i1]

    symmetric = auto.axis_flag(auto.force_symmetric, d, False)
    c = 0.5 * (i0 + i1)
    if symmetric:
        kp = kp + [2 * c - p for p in kp] + [c]
        half = _merge_keypoints([p for p in kp if p >= c], c, i1, auto.min_step)
        keys = np.array([2 * c - p for p in reversed(half[1:])] + half)
        keys[0], keys[-1] = i0, i1
    else:
        keys = np.array(_merge_keypoints(kp, i0, i1, auto.min_step))

    # --- 2. target step per interval ---
    A, B = keys[:-1], keys[1:]
    # step_hint: Prism etc. can give a per-axis step cap (long tapers may coarsen along the propagation axis); take min with λ/(ppw·n)
    hints: list[tuple[float, float, float]] = []
    for b in blocks:
        fh = getattr(b, "step_hint", None)
        if fh is None:
            continue
        st = fh(d)
        if st is not None:
            blo, bhi, _ = _bbox(b)
            hints.append((float(blo[d]), float(bhi[d]), float(st)))
    h = np.empty(A.size)
    for j, (Aj, Bj) in enumerate(zip(A, B)):
        n = n_bg
        for (blo, bhi, bsz), bn in bbs:
            if blo[d] < Bj and bhi[d] > Aj and bsz[d] > 0:
                n = max(n, bn)
        hj = lam / (ppw * n)
        st_hint = None  # shape-provided target step (overrides λ/(ppw·n); long tapers may coarsen along the propagation axis)
        for blo, bhi, st in hints:
            if blo < Bj and bhi > Aj:
                st_hint = st if st_hint is None else min(st_hint, st)
        if st_hint is not None:
            hj = st_hint
        hit = [(o.priority, st) for o, st in ov_axis if o.lo[d] < Bj and o.hi[d] > Aj]
        if hit:
            pmax = max(pr for pr, _ in hit)
            hj = min(st for pr, st in hit if pr == pmax)
        hj = max(hj, auto.min_step)
        if auto.max_step is not None:
            hj = min(hj, auto.max_step)
        h[j] = hj
    if symmetric:
        h = np.minimum(
            h, h[::-1]
        )  # interval table is symmetric about c; mirrored intervals are the reversed ones
    if not auto.axis_flag(auto.allow_grading, d, True):
        h[:] = h.min()

    s = auto.slope_fraction * (auto.grading - 1)
    # The size field uses h_eff = min(h_j, L_j): short intervals shorter than the target step force cells below
    # their own length; the size field must "know" this to start smooth grading from there, otherwise the repair
    # loop can only refine neighboring intervals wholesale, causing over-refinement. (Property checks still use the original h_j.)
    h_field = np.minimum(h, B - A)

    # --- 3. generate grid lines + repair loop ---
    if symmetric:
        jstart = A.size // 2  # first interval of the right half (c is a keypoint)
    else:
        jstart = 0
    js = list(range(jstart, A.size))
    extra = {j: 0 for j in js}
    seg: dict[int, np.ndarray] = {}
    rounds = 0
    tol = auto.grading * (1 + 1e-9)

    def assemble() -> tuple[np.ndarray, np.ndarray]:
        parts = [seg[js[0]]] + [seg[j][1:] for j in js[1:]]
        half_lines = np.concatenate(parts)
        owner = np.concatenate([np.full(seg[j].size - 1, j) for j in js])
        return half_lines, owner

    for j in js:
        seg[j] = _interval_lines(A[j], B[j], A, B, h_field, s, 0)
    while True:
        half_lines, owner = assemble()
        if symmetric:
            full = np.concatenate([2 * c - half_lines[::-1][:-1], half_lines])
            full_owner = np.concatenate([owner[::-1], owner])
        else:
            full, full_owner = half_lines, owner
        cells = np.diff(full)
        ratio = np.maximum(cells[1:] / cells[:-1], cells[:-1] / cells[1:])
        bad = np.nonzero(ratio > tol)[0]
        if bad.size == 0:
            break
        if rounds >= 500:
            warnings.append(
                f"Axis {d}: {bad.size} adjacent step ratios still exceed grading after 500 repair passes"
            )
            break
        rounds += 1
        to_fix = set()
        for k in bad:
            big = k if cells[k] > cells[k + 1] else k + 1
            to_fix.add(int(full_owner[big]))
        for j in to_fix:
            extra[j] += 1
            seg[j] = _interval_lines(A[j], B[j], A, B, h_field, s, extra[j])

    full[0], full[-1] = i0, i1

    # --- 4. PML extension ---
    d_lo, d_hi = full[1] - full[0], full[-1] - full[-2]
    n_lo = max(1, int(round(p_lo / d_lo))) if p_lo > 0 else 0
    n_hi = max(1, int(round(p_hi / d_hi))) if p_hi > 0 else 0
    lines = np.concatenate(
        [i0 - d_lo * np.arange(n_lo, 0, -1), full, i1 + d_hi * np.arange(1, n_hi + 1)]
    )
    cells = np.diff(full)
    max_ratio = (
        float(np.max(np.maximum(cells[1:] / cells[:-1], cells[:-1] / cells[1:])))
        if cells.size > 1
        else 1.0
    )
    info = {
        "keypoints": keys.tolist(),
        "intervals": [(float(a), float(b), float(hh)) for a, b, hh in zip(A, B, h)],
        "interior": (i0, i1),
        "repair_rounds": rounds,
        "max_ratio": max_ratio,
        "symmetric": symmetric,
        "warnings": warnings,
    }
    return lines, (n_lo * d_lo, n_hi * d_hi), info


def generate_mesh(
    lo: Sequence[float] | float,
    hi: Sequence[float] | float,
    blocks: Sequence[Block],
    auto: AutoMesh,
    overrides: Sequence[MeshOverride] = (),
    pml: Any = None,
    background_index: float = 1.0,
    points: Sequence[Sequence[float] | float] = (),
) -> RectilinearMesh:
    """Generate a Lumerical-style non-uniform rectilinear mesh.

    points: coordinates of point sources, point probes, etc. ((x, y) in 2D, scalar in 1D); their components are merged into the
    corresponding axis keypoints so these points land exactly on nodes (Lumerical lacks this; with points on nodes, Sim1D/Sim2D interpolation degenerates to a single node).

    Per axis, independently:
      1. Interior region [a0+p, a1−p];
      2. Keypoints: interior ends, Block boundaries (when snapping), override boundaries with a step on this axis,
         user keypoints; merge points closer than min_step;
      3. Interval target step h_j: max n_mesh of overlapping Blocks (≥ background index) gives λ/(ppw·n);
         overrides (smallest step in the highest-priority group) replace it directly; clamped to [min_step, max_step];
         with allow_grading=False everything takes the minimum;
      4. Symmetry: mirror keypoints, mesh only the right half then mirror;
      5. Size field H(x) = min_j[h_j + s·dist(x, [A_j, B_j])], s = slope_fraction·(grading−1);
      6. Within each interval, uniform in Φ(x)=∫dx/H, N_j = ceil(I_j) + extra_j;
      7. Repair loop: when an adjacent ratio exceeds the limit, extra += 1 for the interval owning the larger cell;
      8. PML continues the boundary step.
    """
    lo_a = np.atleast_1d(np.asarray(lo, dtype=float))
    hi_a = np.atleast_1d(np.asarray(hi, dtype=float))
    dim = lo_a.size
    if hi_a.size != dim or np.any(hi_a <= lo_a):
        raise ValueError("Invalid lo/hi bounds")
    for b in blocks:
        if b.dim != dim:
            raise ValueError("Block / shape dimension does not match domain")
        if not (hasattr(b, "lo") and hasattr(b, "size")) and not hasattr(b, "bounds"):
            raise TypeError(
                "blocks elements must provide lo/hi/size (Block) or bounds() (e.g. Prism)"
            )
    for o in overrides:
        if o.center.size != dim:
            raise ValueError("MeshOverride dimension does not match domain")
    pml_n = _normalize_pml(pml, dim)
    if len(points):
        merged = [list(auto.axis_keypoints(d, dim)) for d in range(dim)]
        for p in points:
            pc = np.atleast_1d(np.asarray(p, dtype=float))
            if pc.size != dim:
                raise ValueError("Every point in points must match grid dimensionality")
            for d in range(dim):
                merged[d].append(float(pc[d]))
        auto = replace(auto, keypoints=merged[0] if dim == 1 else merged)
    lines, pml_act, axes_info = [], [], []
    for d in range(dim):
        l, p, inf = _mesh_axis(
            d,
            dim,
            lo_a[d],
            hi_a[d],
            pml_n[d][0],
            pml_n[d][1],
            blocks,
            auto,
            overrides,
            background_index,
        )
        lines.append(l)
        pml_act.append(p)
        axes_info.append(inf)
    info = {
        "type": "auto",
        "wavelength": auto.wavelength,
        "ppw": auto.ppw,
        "grading": auto.grading,
        "snap_to_interfaces": auto.snap_to_interfaces,
        "axes": axes_info,
        "warnings": [w for a in axes_info for w in a["warnings"]],
    }
    return RectilinearMesh(lines, pml_act, info)


def mesh_property_metrics(mesh: RectilinearMesh) -> dict:
    """Check auto-mesh properties (shared by T8 and unit tests).

    Returns per axis: strictly increasing, max cell/h_j ratio, max adjacent-ratio/grading ratio,
    max keypoint-to-nearest-line distance, symmetry error, interior-end errors.
    """
    g = mesh.info["grading"]
    out = []
    for d in range(mesh.dim):
        ax = mesh.info["axes"][d]
        lines = mesh.lines[d]
        i0, i1 = ax["interior"]
        inner = lines[(lines >= i0 - 1e-12) & (lines <= i1 + 1e-12)]
        cells = np.diff(inner)
        mids = 0.5 * (inner[1:] + inner[:-1])
        worst_h = 0.0
        for A, B, hj in ax["intervals"]:
            m = (mids > A) & (mids < B)
            if np.any(m):
                worst_h = max(worst_h, float(np.max(cells[m]) / hj))
        ratio = (
            np.maximum(cells[1:] / cells[:-1], cells[:-1] / cells[1:])
            if cells.size > 1
            else np.array([1.0])
        )
        kp = np.array(ax["keypoints"])
        snap_err = float(np.max(np.min(np.abs(kp[:, None] - lines[None, :]), axis=1)))
        sym_err = float(np.max(np.abs(inner + inner[::-1] - (i0 + i1)))) if ax["symmetric"] else 0.0
        end_err = float(max(abs(inner[0] - i0), abs(inner[-1] - i1)))
        out.append(
            {
                "strictly_increasing": bool(np.all(np.diff(lines) > 0)),
                "max_cell_over_h": worst_h,
                "max_ratio_over_grading": float(np.max(ratio) / g),
                "snap_err": snap_err,
                "sym_err": sym_err,
                "interior_end_err": end_err,
                "repair_rounds": ax["repair_rounds"],
                "warnings": ax["warnings"],
            }
        )
    return {"axes": out}


def mesh_properties_ok(metrics: dict, tol: float = 1e-6) -> bool:
    """Whether all mesh properties pass the T8 criteria."""
    for a in metrics["axes"]:
        if not a["strictly_increasing"]:
            return False
        if a["max_cell_over_h"] > 1 + tol or a["max_ratio_over_grading"] > 1 + tol:
            return False
        if a["snap_err"] > 1e-9 or a["sym_err"] > 1e-9 or a["interior_end_err"] > 1e-12:
            return False
    return True
