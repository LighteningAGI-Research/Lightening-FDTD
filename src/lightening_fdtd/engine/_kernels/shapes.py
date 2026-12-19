"""Geometry shapes and dielectric averaging for the 3D FDTD solver.

Box / Sphere / Prism (extruded polygon, any axis), layer_stack backgrounds, and the
cell-average / point-sample dielectric routines. Subpixel interface normals use
IEEE correctly-rounded arithmetic only (hypot2, elementwise ops — never BLAS) so
results are bitwise-identical across machines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .detmath import hypot2

# Relative tolerance and tie handling for Prism normal ties at vertices (see Prism._normal_uvw).
# These switches now come from KernelConfig injected at construction (Prism.cfg / Sim3D.cfg), no longer read from env vars.
_TIE_REL = 1e-12


def _area_frac_many(E, xl, xh, yl, yh, ii, jj):
    from ._areanb import area_frac_many

    return area_frac_many(
        E,
        np.ascontiguousarray(xl, np.float64),
        np.ascontiguousarray(xh, np.float64),
        np.ascontiguousarray(yl, np.float64),
        np.ascontiguousarray(yh, np.float64),
        ii,
        jj,
    )


AX = "xyz"


def _default_cfg():
    from ...config import KernelConfig

    return KernelConfig()


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


@dataclass
class Box:
    """Axis-aligned cuboid lo ≤ (x, y, z) < hi (±inf allowed), permittivity eps (ε∞ when dispersive poles are present).
    poles: dispersive poles (dispersion.Lorentz / Drude), sampled per point at each E-component position (as in Meep, no subpixel averaging)."""

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    eps: float
    poles: tuple = ()

    def axis_frac(self, a: int, l, h) -> np.ndarray:
        """Overlap fraction of [l, h) with [lo_a, hi_a) on axis a (per-axis factor of fill; _setupnb takes the 1D factor directly, same formula bitwise)."""
        ov = np.clip(np.minimum(h, self.hi[a]) - np.maximum(l, self.lo[a]), 0.0, None)
        w = h - l
        return np.where(w > 0, ov / np.where(w > 0, w, 1.0), 0.0)

    def fill(self, bounds) -> np.ndarray:
        f = 1.0
        for a in range(3):
            l, h = bounds[a]
            f = f * self.axis_frac(a, l, h)
        return f

    def inside(self, x, y, z) -> np.ndarray:
        out = np.ones(np.broadcast(x, y, z).shape, bool)
        for a, c in enumerate((x, y, z)):
            out &= (c >= self.lo[a]) & (c < self.hi[a])
        return out

    def normal(self, x, y, z):
        """Normal of the nearest face (axis-aligned unit vector)."""
        c = np.broadcast_arrays(x, y, z)
        dist = []
        for a in range(3):
            d = np.minimum(np.abs(c[a] - self.lo[a]), np.abs(c[a] - self.hi[a]))
            dist.append(np.where(np.isfinite(d), d, np.inf))
        k = np.argmin(np.stack(dist), axis=0)
        return tuple((k == a).astype(float) for a in range(3))


@dataclass
class Sphere:
    """Sphere with center c, radius R, permittivity eps (ε∞ when dispersive poles are present). nq: midpoint-rule point count in (x, y) for volume fractions.
    poles: dispersive poles, as in Box."""

    c: tuple[float, float, float]
    R: float
    eps: float
    nq: int = 20
    poles: tuple = ()

    def fill(self, bounds) -> np.ndarray:
        (xl, xh), (yl, yh), (zl, zh) = bounds
        shp = np.broadcast(xl, xh, yl, yh, zl, zh).shape
        L = [
            np.broadcast_to(np.asarray(b, float), shp) - self.c[a]
            for a, pair in enumerate(bounds)
            for b in pair
        ]
        XL, XH, YL, YH, ZL, ZH = L
        near = [np.maximum(0, np.maximum(lo, -hi)) for lo, hi in ((XL, XH), (YL, YH), (ZL, ZH))]
        far = [np.maximum(np.abs(lo), np.abs(hi)) for lo, hi in ((XL, XH), (YL, YH), (ZL, ZH))]
        rmin = np.sqrt(sum(n**2 for n in near))
        rmax = np.sqrt(sum(f**2 for f in far))
        frac = np.where(rmax <= self.R, 1.0, 0.0)
        idx = np.nonzero((rmin < self.R) & (rmax > self.R))
        if idx[0].size == 0:
            return frac
        t = (np.arange(self.nq) + 0.5) / self.nq
        R2 = self.R**2
        out = np.empty(idx[0].size)
        for s in range(0, idx[0].size, 2048):
            sl = tuple(i[s : s + 2048] for i in idx)
            xl_, xh_, yl_, yh_, zl_, zh_ = (A[sl][:, None, None] for A in (XL, XH, YL, YH, ZL, ZH))
            xs = xl_ + (xh_ - xl_) * t[None, :, None]
            ys = yl_ + (yh_ - yl_) * t[None, None, :]
            h = np.sqrt(np.clip(R2 - xs**2 - ys**2, 0.0, None))
            chord = np.clip(np.minimum(zh_, h) - np.maximum(zl_, -h), 0.0, None)
            vol = (zh_ - zl_)[:, 0, 0]
            out[s : s + 2048] = chord.mean(axis=(1, 2)) / np.where(vol > 0, vol, 1.0)
        frac[idx] = out
        return frac

    def inside(self, x, y, z) -> np.ndarray:
        return (x - self.c[0]) ** 2 + (y - self.c[1]) ** 2 + (z - self.c[2]) ** 2 < self.R**2

    def normal(self, x, y, z):
        d = [x - self.c[0], y - self.c[1], z - self.c[2]]
        r = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
        r = np.where(r > 0, r, 1.0)
        return tuple(di / r for di in d)


class Prism:
    """Extruded polygon: a simple polygon in the plane perpendicular to axis (vertices verts,
    CW or CCW, possibly non-convex) × interval [z0, z1) along axis; permittivity eps (ε∞ when dispersive poles are present), poles as in Box.

    Axis may be 'x' / 'y' / 'z' (default 'z', bitwise-identical to the old version). verts coordinates are the two
    axes perpendicular to axis, in axis order: 'z' → (x, y); 'x' → (y, z); 'y' → (x, z). With axis='x' the polygon is extruded in the
    yz plane, so slanted sidewalls (trapezoidal cross-sections) can be expressed (EC tapers, PSR tilted sidewalls), no longer limited
    to vertical sidewalls.

    Volume fraction fill: along axis, same formula as Box (interval overlap / width); in the perpendicular plane, the exact area
    fraction of each voxel intersecting a polygon edge is
    A = Σ_k (u_{k+1} − u_k)/w_u · L(ū_k)/w_v, where u_k are breakpoints within the voxel's u interval (polygon vertices, edge
    intersections with v = v_l, v_h), and L(u) is the length of the vertical line u's intersection with the polygon falling inside
    [v_l, v_h] (L is linear in u within each subinterval, so the midpoint rule is exact). For rectangular polygons there is a single
    subinterval and the formula is bitwise-identical to Box's (ov_x/w_x)·(ov_y/w_y)·(ov_z/w_z). Voxels intersecting no edge take
    1 or 0 by center-point inside/outside.
    inside: ray-crossing count (consistent with Box's half-open convention lo ≤ x < hi).
    normal: candidate faces = faces whose true distance is within nearest + scale (voxel diagonal); among candidates pick the smallest
    distance to the supporting plane; ties prefer faces whose dominant normal axis is u, v, w (same as Box picking the nearest coordinate
    face, ties taking the earlier axis). The normal's first nonzero component is made positive.
    Ties carry relative tolerance _TIE_REL (1e-12 × (distance + scale)); still-tied faces at equal priority take a
    sign-aligned average of their normals; all distances use IEEE correctly-rounded arithmetic (no np.hypot / BLAS), bitwise-identical
    across machines.

    Meshing: keypoints(d) gives coordinates on that axis where grid lines should land (polygon vertices; mesh.generate_mesh
    aligns grid lines to taper tips and vertices when snap_to_interfaces); mesh_step can give per-axis target steps (overriding
    λ/(ppw·n_mesh) within the shape's bbox; long tapers may be coarsened along the propagation axis; MeshOverride still takes priority,
    min_step / max_step still apply)."""

    verts: tuple
    z0: float
    z1: float
    eps: float
    poles: tuple = ()

    _PERM = {"x": (1, 2, 0), "y": (0, 2, 1), "z": (0, 1, 2)}  # (u, v, w) → global axes

    def __init__(
        self,
        verts,
        z0: float,
        z1: float,
        eps: float,
        poles: tuple = (),
        n_mesh: float | None = None,
        axis: str = "z",
        mesh_step=None,
        cfg=None,
    ) -> None:
        self.cfg = cfg if cfg is not None else _default_cfg()
        v = np.asarray(verts, float)
        if v.ndim != 2 or v.shape[1] != 2 or v.shape[0] < 3:
            raise ValueError("verts must be an (n >= 3, 2) vertex array")
        if n_mesh is not None and (not np.isfinite(n_mesh) or n_mesh < 1):
            raise ValueError(f"n_mesh must be >= 1: {n_mesh}")
        if axis not in self._PERM:
            raise ValueError("axis must be 'x', 'y', or 'z'")
        self._n_mesh = None if n_mesh is None else float(n_mesh)
        self.axis = axis
        self._perm = self._PERM[axis]
        self._mesh_step = None
        if mesh_step is not None:
            if isinstance(mesh_step, dict):
                st = {int(k): float(h) for k, h in mesh_step.items()}
            else:
                st = {d: float(h) for d, h in enumerate(mesh_step) if h is not None}
            for d, h in st.items():
                if d not in (0, 1, 2) or not np.isfinite(h) or h <= 0:
                    raise ValueError(f"mesh_step[{d}] must be a positive finite step: {h}")
            self._mesh_step = st or None
        self.verts = tuple(map(tuple, v))
        self.z0, self.z1, self.eps, self.poles = float(z0), float(z1), float(eps), tuple(poles)
        self._v = v
        self._e = np.stack([v, np.roll(v, -1, axis=0)], axis=1)  # edges (n, 2 endpoints, 2 coords)
        # Outward normals (by polygon orientation): for CCW, (dy, −dx)/|·| points outward
        area2 = float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
        d = self._e[:, 1] - self._e[:, 0]
        # √(dx²+dy²) instead of np.hypot — hypot goes through the C library and differs by 1 ULP
        # across CPU/OS, which can flip the normal choice at vertices; sqrt and the four arithmetic ops are IEEE correctly-rounded, bitwise-identical on any machine
        ln = hypot2(d[:, 0], d[:, 1])
        if np.any(ln == 0):
            raise ValueError("Polygon has duplicate consecutive vertices")
        s = 1.0 if area2 > 0 else -1.0
        self._en = np.stack([s * d[:, 1] / ln, -s * d[:, 0] / ln], axis=1)
        self._ax = np.where(
            np.abs(self._en[:, 0]) >= np.abs(self._en[:, 1]), 0, 1
        )  # dominant normal axis (for tie ordering)
        # Length scale for vertex tie-breaks (multiplied by relative tolerance _TIE_REL): largest extent of the polygon bbox and extrusion interval
        self._tie_L = float(
            max(
                np.ptp(v[:, 0]),
                np.ptp(v[:, 1]),
                (self.z1 - self.z0) if np.isfinite(self.z1 - self.z0) else 0.0,
            )
        )

    def __repr__(self) -> str:
        ax = "" if self.axis == "z" else f", axis='{self.axis}'"
        return f"Prism({len(self.verts)} verts, {self.axis} in [{self.z0}, {self.z1}), eps={self.eps}, poles={len(self.poles)}{ax})"

    # ---- Interface for nonuniform meshing (mesh.generate_mesh): refine by bounding box, optional vertex keypoints and per-axis step caps
    dim = 3

    def bounds(self):
        """Bounding box (lo, hi): vertex min/max on the two axes perpendicular to axis, [z0, z1) along axis."""
        lo = np.empty(3)
        hi = np.empty(3)
        lo[self._perm[0]], hi[self._perm[0]] = self._v[:, 0].min(), self._v[:, 0].max()
        lo[self._perm[1]], hi[self._perm[1]] = self._v[:, 1].min(), self._v[:, 1].max()
        lo[self._perm[2]], hi[self._perm[2]] = self.z0, self.z1
        return lo, hi

    def keypoints(self, d: int) -> list[float]:
        """Coordinates on axis d where grid lines should land: polygon-vertex projections on the perpendicular axes (taper tips, cross-section jumps); both ends along the extrusion axis."""
        if d == self._perm[2]:
            return [self.z0, self.z1]
        col = self._perm.index(d)
        return [float(x) for x in np.unique(self._v[:, col])]

    def step_hint(self, d: int):
        """Target step on axis d (mesh_step given at construction), else None. Overrides λ/(ppw·n_mesh)."""
        return None if self._mesh_step is None else self._mesh_step.get(int(d))

    @property
    def n_mesh(self) -> float:
        """Refractive index for meshing: default √eps (with dispersive poles eps is ε∞ and may be too small; set via constructor arg n_mesh)."""
        return self._n_mesh if self._n_mesh is not None else float(np.sqrt(self.eps))

    # ---- 2D polygon utilities
    def inside2(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        if self.cfg.setup_nb and x.size >= 4096:
            from ._setupnb import inside2_many

            return inside2_many(
                self._earr(), np.ascontiguousarray(x).ravel(), np.ascontiguousarray(y).ravel()
            ).reshape(x.shape)
        out = np.zeros(x.shape, bool)
        for (x1, y1), (x2, y2) in self._e:
            if y1 == y2:
                continue
            c = (y1 > y) != (y2 > y)
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            out ^= c & (xi > x)
        return out

    def _section(self, xm: float):
        """Intersection of the vertical line x = xm with the polygon: interval endpoints (ascending, paired). xm must not equal any vertex x."""
        ys = []
        for (x1, y1), (x2, y2) in self._e:
            if (x1 - xm) * (x2 - xm) < 0:
                ys.append(y1 + (xm - x1) * (y2 - y1) / (x2 - x1))
        ys.sort()
        return ys

    def _area_frac(self, xl, xh, yl, yh) -> float:
        wx, wy = xh - xl, yh - yl
        bp = {xl, xh}
        for (x1, y1), (x2, y2) in self._e:
            for xv in (x1,):
                if xl < xv < xh:
                    bp.add(xv)
            if y1 != y2:
                for yc in (yl, yh):
                    if (y1 - yc) * (y2 - yc) < 0:
                        xc = x1 + (yc - y1) * (x2 - x1) / (y2 - y1)
                        if xl < xc < xh:
                            bp.add(xc)
        bp = sorted(bp)
        A = 0.0
        for xa, xb in zip(bp[:-1], bp[1:]):
            ys = self._section(0.5 * (xa + xb))
            L = 0.0
            for k in range(0, len(ys) - 1, 2):
                L += max(0.0, min(yh, ys[k + 1]) - max(yl, ys[k]))
            A += ((xb - xa) / wx) * (L / wy)
        return A

    def fill_xy(self, xl, xh, yl, yh) -> np.ndarray:
        """Area fractions (nx, ny) on 1D node intervals [xl, xh) (length nx) × [yl, yh) (length ny)."""
        xl, xh, yl, yh = (np.asarray(a, float).ravel() for a in (xl, xh, yl, yh))
        xc, yc = 0.5 * (xl + xh), 0.5 * (yl + yh)
        F = self.inside2(xc[:, None], yc[None, :]).astype(float)
        if self.cfg.setup_nb and F.size >= 4096:
            from ._setupnb import edge_hit

            hit = edge_hit(
                self._earr(),
                np.ascontiguousarray(xl),
                np.ascontiguousarray(xh),
                np.ascontiguousarray(yl),
                np.ascontiguousarray(yh),
            )
        else:
            hit = self._edge_hit(xl, xh, yl, yh, F.shape)
        ii, jj = np.nonzero(hit)
        if self.cfg.area_nb and ii.size:
            F[ii, jj] = _area_frac_many(
                self._earr(), xl, xh, yl, yh, ii.astype(np.int64), jj.astype(np.int64)
            )
            return F
        for i, j in zip(ii, jj):
            if xh[i] > xl[i] and yh[j] > yl[j]:
                F[i, j] = self._area_frac(float(xl[i]), float(xh[i]), float(yl[j]), float(yh[j]))
            else:
                F[i, j] = 0.0
        return F

    def _edge_hit(self, xl, xh, yl, yh, shape):
        """Voxels intersecting an edge (closed segment): per edge and per x column, the segment's y range within that column (_setupnb.edge_hit is the numba version of the same formula)."""
        hit = np.zeros(shape, bool)
        for (x1, y1), (x2, y2) in self._e:
            ex0, ex1 = min(x1, x2), max(x1, x2)
            cols = np.nonzero((xh >= ex0) & (xl <= ex1))[0]
            if cols.size == 0:
                continue
            if x1 == x2:
                ya = np.full(cols.size, min(y1, y2))
                yb = np.full(cols.size, max(y1, y2))
            else:
                ta = np.clip(xl[cols], ex0, ex1)
                tb = np.clip(xh[cols], ex0, ex1)
                ya_ = y1 + (ta - x1) * (y2 - y1) / (x2 - x1)
                yb_ = y1 + (tb - x1) * (y2 - y1) / (x2 - x1)
                ya, yb = np.minimum(ya_, yb_), np.maximum(ya_, yb_)
            for q, i in enumerate(cols):
                hit[i] |= (yh >= ya[q]) & (yl <= yb[q])
        return hit

    def _earr(self):
        """Edge table (ne, 4): x1, y1, x2, y2 (same order as self._e)."""
        a = getattr(self, "_earr_c", None)
        if a is None:
            a = np.ascontiguousarray(
                [[x1, y1, x2, y2] for (x1, y1), (x2, y2) in self._e], dtype=np.float64
            ).reshape(-1, 4)
            self._earr_c = a
        return a

    # ---- shape interface
    def fill(self, bounds) -> np.ndarray:
        if self._perm == (0, 1, 2):
            return self._fill_uvw(bounds)
        F = self._fill_uvw([bounds[p] for p in self._perm])
        return np.transpose(F, np.argsort(self._perm))

    def _fill_uvw(self, bounds) -> np.ndarray:
        (ul, uh), (vl, vh), (wl, wh) = bounds
        # bounds are already ordered (u, v, w), but the non-singleton dims of the 3D arrays still sit on global axis perm[a]
        # The old check used a itself, so for axis≠'z' Sim3D's _voxel bounds were always misjudged and slanted sidewalls never entered Sim3D.
        for a, b in enumerate(bounds):
            g = self._perm[a]
            for arr in b:
                if np.ndim(arr) == 3 and any(np.shape(arr)[c] != 1 for c in range(3) if c != g):
                    raise ValueError(
                        "Prism.fill requires per-axis separable bounds (as in Sim3D._voxel)"
                    )
        Fxy, fz = self.fill_parts(bounds)
        return Fxy[:, :, None] * fz[None, None, :]

    def fill_parts(self, bounds):
        """The two factors of fill (bounds ordered (u, v, w)): cross-section area fraction Fxy (nu, nv) and extrusion-axis overlap fraction fz (nw,),
        fill = Fxy[:, :, None] * fz[None, None, :] (_setupnb multiplies these two factors per cell, same formula bitwise)."""
        (ul, uh), (vl, vh), (wl, wh) = bounds
        Fxy = self.fill_xy(ul, uh, vl, vh)
        zl_, zh_ = np.asarray(wl, float).ravel(), np.asarray(wh, float).ravel()
        ov = np.clip(np.minimum(zh_, self.z1) - np.maximum(zl_, self.z0), 0.0, None)
        w = zh_ - zl_
        fz = np.where(w > 0, ov / np.where(w > 0, w, 1.0), 0.0)
        return Fxy, fz

    def inside(self, x, y, z) -> np.ndarray:
        c = (x, y, z)
        u, v, w = c[self._perm[0]], c[self._perm[1]], c[self._perm[2]]
        return self.inside2(u, v) & (np.asarray(w) >= self.z0) & (np.asarray(w) < self.z1)

    def normal(self, x, y, z, scale=None):
        if self._perm != (0, 1, 2):
            c = (x, y, z)
            nn = self._normal_uvw(c[self._perm[0]], c[self._perm[1]], c[self._perm[2]], scale)
            out = [None, None, None]
            for k in range(3):
                out[self._perm[k]] = nn[k]
            return tuple(out)
        return self._normal_uvw(x, y, z, scale)

    def _normal_uvw(self, x, y, z, scale=None):
        x, y, z = (np.asarray(a, float) for a in np.broadcast_arrays(x, y, z))
        P = np.stack([x.ravel(), y.ravel()], axis=1)
        zz = z.ravel()
        n = len(self._e)
        dz_out = np.maximum(np.maximum(self.z0 - zz, zz - self.z1), 0.0)  # z-distance to [z0, z1]
        ins = self.inside2(P[:, 0], P[:, 1])
        dtrue, dplane = [], []
        dxy_min = np.full(P.shape[0], np.inf)
        dseg = []
        # Dot products written as elementwise multiply-add (`@` goes through BLAS, picks kernels per CPU, may use FMA); hypot → hypot2;
        # each distance is then built only from IEEE correctly-rounded ops in fixed order, bitwise-identical across machines
        X, Y = P[:, 0], P[:, 1]
        for p1, p2 in self._e:
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            t = np.clip(((X - p1[0]) * dx + (Y - p1[1]) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
            ds = hypot2(X - (p1[0] + t * dx), Y - (p1[1] + t * dy))
            dseg.append(ds)
            dxy_min = np.minimum(dxy_min, ds)
        for k in range(n):
            dtrue.append(hypot2(dseg[k], dz_out))
            ex, ey = self._e[k, 0]
            enx, eny = self._en[k]
            dplane.append(np.abs((X - ex) * enx + (Y - ey) * eny))
        dxy_out = np.where(ins, 0.0, dxy_min)  # xy-distance to the polygon
        for zf in (self.z0, self.z1):
            dtrue.append(hypot2(dxy_out, np.abs(zz - zf)))
            dplane.append(np.abs(zz - zf))
        dtrue, dplane = np.stack(dtrue), np.stack(dplane)
        r = 0.0 if scale is None else np.broadcast_to(np.asarray(scale, float), x.shape).ravel()
        # Tie tolerance: distances within tol = _TIE_REL·(distance + scale) count as equal; scale = max(voxel diagonal r,
        # shape size _tie_L), so dmin = 0 still has an absolute tolerance. Strict equality before let 1-ULP differences switch edges
        # (u jumped 0 ↔ 5e-3 on vertex voxels). Ties: keep minimal pref (dominant normal axis u, v, w first; rectangle corners take the
        # u face, as Box); still-tied at equal pref (vertex / narrow-strip / taper-tip edges): tie_mode='avg' (default) takes the
        # sign-aligned normal average (reference = smallest index, flip dot < 0, sum, normalize) — independent of vertex numbering and
        # winding, mirror-symmetric structures give mirror-symmetric u (smallest-index breaks it: symmetric PSR TE→TM crosstalk floor
        # rose 1e-31 → 5e-15). 'first' = smallest index (diagnostics).
        Ls = np.maximum(r, self._tie_L)
        dt_min = dtrue.min(axis=0)
        cand = dtrue <= dt_min + r + self.cfg.tie_rel * (dt_min + r + Ls)
        dp = np.where(cand, dplane, np.inf)
        dmin = dp.min(axis=0)
        tie = dp <= dmin + self.cfg.tie_rel * (dmin + Ls)
        pref = np.concatenate([self._ax, [2, 2]]).astype(float)[:, None]
        pw = np.where(tie, pref, 99.0)
        k = np.argmin(pw, axis=0)  # smallest index among minimal pref
        NN = np.concatenate(
            [np.concatenate([self._en, np.zeros((n, 1))], axis=1), [[0, 0, 1.0], [0, 0, 1.0]]]
        )
        nv = NN[k]
        if self.cfg.tie_mode == "avg":
            sel = pw == pw.min(axis=0)[None, :]  # candidates participating in the average
            multi = sel.sum(axis=0) > 1
            if multi.any():
                cols = np.nonzero(multi)[0]
                ref = nv[cols]
                acc = np.zeros_like(ref)
                for j in range(NN.shape[0]):  # sum in fixed index order
                    m = sel[j, cols]
                    if not m.any():
                        continue
                    nj = NN[j]
                    dot = ref[:, 0] * nj[0] + ref[:, 1] * nj[1] + ref[:, 2] * nj[2]
                    sgn = np.where(dot < 0, -1.0, 1.0)
                    acc = acc + np.where(m[:, None], sgn[:, None] * nj[None, :], 0.0)
                ln = np.sqrt(acc[:, 0] * acc[:, 0] + acc[:, 1] * acc[:, 1] + acc[:, 2] * acc[:, 2])
                nv[cols] = acc / ln[:, None]
        elif self.cfg.tie_mode != "first":
            raise ValueError(f"tie_mode must be 'avg' or 'first' (got {self.cfg.tie_mode!r})")
        first = np.where(nv[:, 0] != 0, nv[:, 0], np.where(nv[:, 1] != 0, nv[:, 1], nv[:, 2]))
        nv = nv * np.sign(first)[:, None]
        nv = np.where(nv == 0, 0.0, nv)  # remove −0
        return tuple(nv[:, a].reshape(x.shape) for a in range(3))


Shape3 = Box | Sphere | Prism


def layer_stack(axis, layers, lo, hi) -> list[Box]:
    """Multilayer background (PSR / substrate / buried oxide): layers [(a0, a1, eps), ...] stacked along axis, filling [lo, hi] on the other two axes.

    layers in the given order; adjacent layers should abut without overlap (if one voxel is covered by two shapes Sim3D adds both
    permittivities, see cell_average3), so this does not replace voxel averaging, it only saves hand-written coordinates. lo / hi are
    the simulation-domain endpoints on all three axes (including PML), usually within the mesh; the returned Box list can go straight
    into Sim3D / plane_data shapes.
    Example: PSR-type cross-section — SiO₂ below, Si core, SiN above, air on top: just give four (z0, z1, ε) layers."""
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be 'x', 'y', or 'z'")
    a = "xyz".index(axis)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    out = []
    prev = None
    for a0, a1, e in layers:
        a0, a1 = float(a0), float(a1)
        if not a1 > a0:
            raise ValueError(f"Layer interval must satisfy a1 > a0: ({a0}, {a1})")
        if prev is not None and a0 < prev - 1e-12:
            raise ValueError(f"Layers overlap or are out of order: {a0} < previous end {prev}")
        prev = a1
        blo, bhi = lo.copy(), hi.copy()
        blo[a], bhi[a] = a0, a1
        out.append(Box(tuple(blo), tuple(bhi), float(e)))
    return out


def cell_average3(shapes: Sequence[Shape3], eps_bg: float, bounds, centers):
    """Voxel ⟨ε⟩, ⟨1/ε⟩, interface normals (nx, ny, nz) and "partially filled" flags.
    Normals are computed only on partially filled voxels (elementwise identical to computing on all and then selecting); Prism additionally receives the voxel diagonal as candidate-face radius."""
    shp = np.broadcast(*[b for pair in bounds for b in pair], *centers).shape
    m1 = np.full(shp, float(eps_bg))
    mi = np.full(shp, 1.0 / eps_bg)
    n = [np.zeros(shp) for _ in range(3)]
    partial = np.zeros(shp, bool)
    for s in shapes:
        f = np.broadcast_to(s.fill(bounds), shp)
        m1 = m1 + f * (s.eps - eps_bg)
        mi = mi + f * (1.0 / s.eps - 1.0 / eps_bg)
        p = (f > 1e-14) & (f < 1 - 1e-14)
        if p.any():
            idx = np.nonzero(p)
            cen = [np.broadcast_to(c, shp)[idx] for c in centers]
            if isinstance(s, Prism) or getattr(s, "_wants_scale", False):
                w2 = sum(
                    (np.broadcast_to(hi, shp)[idx] - np.broadcast_to(lo, shp)[idx]) ** 2
                    for lo, hi in bounds
                )
                nn = s.normal(*cen, scale=np.sqrt(w2))
            else:
                nn = s.normal(*cen)
            for a in range(3):
                n[a][idx] = np.broadcast_to(nn[a], idx[0].shape)
            partial |= p
    return m1, mi, n, partial


def point_eps3(shapes: Sequence[Shape3], eps_bg: float, x, y, z) -> np.ndarray:
    e = np.full(np.broadcast(x, y, z).shape, float(eps_bg))
    for s in shapes:
        e = np.where(s.inside(x, y, z), s.eps, e)
    return e
