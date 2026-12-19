r"""Layout -> shapes (GDS or inline polygons).

Key decisions, each with a reason:
  * `gdstk.boolean(..., 'or')` must be given an explicit `precision` (the 1e-3 um
    default silently corrupts geometry).
  * Only adjacent duplicate vertices are removed, never collinear points: collinear
    points participate in the `_area_frac` breakpoint set, and dropping them breaks
    bit-exact subpixel averaging.
  * Same-layer polygons are unioned before building Prisms: `cell_average3` adds
    epsilon, so overlapping polygons would silently create a nonexistent material.
  * Holes (inner rings after the union) are split along x into hole-free pieces;
    genuinely nested polygons are rejected before the boolean op.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .. import errors, materials
from ..i18n import t


@dataclass
class LayerReport:
    layer: int
    datatype: int
    n_in: int = 0
    n_out: int = 0
    n_dropped: float = 0.0  # area discarded as sub-threshold fragments
    extended: list[str] = field(default_factory=list)


@dataclass
class ShapeSet:
    prisms: list
    reports: list[LayerReport]
    gds_path: str | None
    gds_sha256: str | None


def _dedup_ring(v: np.ndarray) -> np.ndarray:
    """Drop adjacent duplicate vertices (including the closing vertex), keeping the
    original vertex order; collinear points are always kept."""
    if v.size == 0:
        return v
    keep = [0]
    for i in range(1, len(v)):
        if np.any(v[i] != v[keep[-1]]):
            keep.append(i)
    if len(keep) > 1 and np.all(v[keep[-1]] == v[keep[0]]):
        keep.pop()
    return v[keep]


def _read_gds(path: str, unit: float, top: str | None):
    import gdstk

    lib = gdstk.read_gds(path)
    if abs(lib.unit - unit) / unit > 1e-12:
        raise errors.gds_unit(path, lib.unit, unit)
    if top:
        cells = [c for c in lib.cells if c.name == top]
        if not cells:
            raise errors.LfdtdError(
                "E1005",
                f'GDS has no cell named "{top}"',
                hint=f"Available cells: {', '.join(c.name for c in lib.cells[:20])}",
                msg_key="err.E1005.cell_missing",
                params={"top": top, "cells": ", ".join(c.name for c in lib.cells[:20])},
            )
    else:
        tops = lib.top_level()
        if len(tops) != 1:
            raise errors.LfdtdError(
                "E1005",
                f"GDS has {len(tops)} top-level cells; cannot choose automatically",
                hint="Name the cell in layout.top; available: "
                + ", ".join(c.name for c in tops[:20]),
                msg_key="err.E1005.top_ambiguous",
                params={"n": len(tops), "cells": ", ".join(c.name for c in tops[:20])},
            )
        cells = tops
    return cells[0]


def _collect(cell, layer: int, datatype: int) -> list[list[np.ndarray]]:
    """Polygons on one layer (each a vertex array).

    gdstk 1.0 `Polygon` has no holes attribute: a polygon with a hole comes back as a
    **keyhole ring** (a zero-width slit), so holes must be detected by containment
    before the boolean op, not by counting rings in the result.
    """
    polys = cell.get_polygons(layer=layer, datatype=datatype, depth=None)
    # Nesting requires **all** vertices of a inside b. Checking only the first vertex
    # of a is wrong: when a straight waveguide butts against an S-bend, that vertex
    # lands exactly on the neighbor's edge and contain() returns True for boundary
    # points, so any real layout assembled from several segments (directional
    # coupler, MMI, taper) would be misread as "having a hole".
    for i, a in enumerate(polys):
        pts = [tuple(q) for q in a.points]
        for j, b in enumerate(polys):
            if i != j and len(b.points) >= 3 and all(b.contain(*pts)):
                raise errors.hole_found(1)  # a entirely inside b = hole / nesting
    return [[np.asarray(p.points, float)] for p in polys]


def _has_hole(v: np.ndarray) -> bool:
    """Keyhole ring: the same vertex appears twice (the two ends of the slit), zero width."""
    seen = set()
    for q in map(tuple, v):
        if q in seen:
            return True
        seen.add(q)
    return False


def _union(rings_list: list[list[np.ndarray]], precision: float, origin) -> list[np.ndarray]:
    import gdstk

    polys = []
    for rings in rings_list:
        if len(rings) > 1:
            raise errors.hole_found(1)  # hole already at read time: not supported
        v = rings[0] + np.asarray(origin, float)
        polys.append(gdstk.Polygon(_dedup_ring(v)))
    res = gdstk.boolean(polys, [], "or", precision=precision)
    out = []
    for p in res:
        for q in _split_holes(p, precision):
            out.append(_dedup_ring(np.asarray(q.points, float)))
    return out


def _split_holes(p, precision: float, depth: int = 0) -> list:
    """Split a union result with a hole (keyhole ring) along x into hole-free pieces.

    Ring resonators and racetracks are "with holes": the kernel Prism is a single
    simple polygon and does not support holes. One vertical cut through the hole
    center turns a ring into two C-shaped halves, each hole-free; the two pieces only
    share an edge and never overlap, so the `cell_average3` area fractions add to
    exactly 1 along the shared edge, equivalent to the whole ring.
    """
    import gdstk

    v = np.asarray(p.points, float)
    if not _has_hole(v):
        return [p]
    if depth >= 6:
        raise errors.hole_found(1)
    # Vertical cut at the bounding-box midline: for a ring/racetrack the hole sits in
    # the middle, so one cut halves it; if the cut misses (hole off to one side), recurse.
    x0, x1 = float(v[:, 0].min()), float(v[:, 0].max())
    pieces = gdstk.slice(p, [0.5 * (x0 + x1)], "x", precision=precision)
    flat = [q for grp in pieces for q in grp]
    if len(flat) < 2:
        raise errors.hole_found(1)
    out = []
    for q in flat:
        out += _split_holes(q, precision, depth + 1)
    return out


def _poly_area(v: np.ndarray) -> float:
    # Element-wise multiply then np.sum, not np.dot: BLAS picks kernels/FMA per CPU,
    # giving 1-ULP cross-machine differences that can flip the keep/drop decision when
    # the area lands right at the fragment threshold.
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1))) - float(np.sum(y * np.roll(x, -1))))


def _extend_through_pml(
    vert: np.ndarray, inner: list[tuple[float, float]], outer: list[tuple[float, float]], tol: float
) -> tuple[np.ndarray, list[str]]:
    """Extend straight arms that stop exactly at the PML inner edge (or inside the PML)
    out to the outer boundary.

    Only handles the case where a whole edge lies on a single coordinate (rectangular
    straight arms, the most common); other shapes are returned unchanged and not
    recorded in the report. Never shrinks.
    """
    v = vert.copy()
    tags = []
    for ax, name in ((0, "x"), (1, "y")):
        for side, _lo_side in ((0, "min"), (1, "max")):
            inner_edge = inner[ax][side]
            outer_edge = outer[ax][side]
            coord = v[:, ax]
            extreme = coord.min() if side == 0 else coord.max()
            # Extreme falls between [outer boundary, inner edge] (= stops inside the
            # PML or exactly at the inner edge).
            if side == 0:
                in_band = outer_edge - tol <= extreme <= inner_edge + tol
            else:
                in_band = inner_edge - tol <= extreme <= outer_edge + tol
            if not in_band:
                continue
            sel = np.abs(coord - extreme) <= tol
            if sel.sum() < 2:
                continue
            v[sel, ax] = outer_edge
            tags.append(f"{name}{'−' if side == 0 else '+'}")
    return v, tags


def build(proj, fits: dict, h: float, cfg=None) -> ShapeSet:
    """Generate the Prism list for every patterned layer in the stack."""
    from ..engine._kernels.fdtd3d import Prism

    lay = proj.layout
    gds_path = None
    gds_sha = None
    raw: dict[tuple[int, int], list[list[np.ndarray]]] = {}

    if lay.gds:
        gds_path = proj.resolve(lay.gds)
        if not os.path.isfile(gds_path):
            raise errors.file_missing(gds_path, t("noun.gds"))
        gds_sha = materials.sha256(gds_path)
        if lay.sha256 and gds_sha != lay.sha256:
            raise errors.sha_mismatch("GDS", gds_path, lay.sha256, gds_sha)
        cell = _read_gds(gds_path, lay.unit, lay.top)
        for L in proj.stack.layers:
            raw[(L.layer, L.datatype)] = _collect(cell, L.layer, L.datatype)
    else:
        for item in lay.polygons or []:
            key = (int(item["layer"]), int(item.get("datatype", 0)))
            rings = [[np.asarray(c, float) for c in item["contours"]]]
            raw.setdefault(key, []).extend(rings)

    inner, outer = _inner_outer(proj)
    tol = 1e-9
    prisms, reports = [], []
    for L in proj.stack.layers:
        rings_list = raw.get((L.layer, L.datatype), [])
        rep = LayerReport(L.layer, L.datatype, n_in=len(rings_list))
        if not rings_list:
            raise errors.layer_empty(L.layer, L.datatype)
        eps, poles = materials.resolve(L.material, fits, proj.fit_source)
        polys = _union(rings_list, lay.precision, lay.origin)
        min_area = h * h / 100.0
        for v in polys:
            a = _poly_area(v)
            if a < min_area:
                rep.n_dropped += a
                continue
            v2, tags = _extend_through_pml(v, inner, outer, tol=max(tol, 1e-9))
            rep.extended += tags
            prisms.append(Prism(v2, L.z[0], L.z[1], eps, poles=poles, cfg=cfg))
        rep.n_out = len(prisms) - sum(r.n_out for r in reports)
        reports.append(rep)
    return ShapeSet(prisms, reports, gds_path, gds_sha)


def _inner_outer(proj):
    d = proj.domain
    inner, outer = [], []
    for ax in ("x", "y"):
        lo, hi = d[ax]
        p = d.pml.get(ax, 0.0)
        inner.append((lo + p, hi - p))
        outer.append((lo, hi))
    return inner, outer


LOW_F0 = 0.05  # Lorentz poles below this frequency (1/um, ~0.08x the telecom band) and all Drude poles count as "low-frequency poles"


def pml_poles(eps_inf: float, poles, fcen: float, dt: float):
    """Poles for the PML segment: drop low-frequency poles and scale the remaining
    Lorentz sigma by a common factor so the CD discrete equivalent Re(eps) matches the
    original material at fcen. Returns (poles, description); (None, reason) if impossible.

    Only the poles change, not eps_inf: both sides of the cut share eps_inf and sample
    poles point-wise, so the subpixel-averaging vs pole-sampling structure is identical;
    only the in-band dispersion slope differs slightly (exact at fcen)."""
    import dataclasses

    from ..engine._kernels.dispersion import eps_num

    keep = tuple(p for p in poles if getattr(p, "lorentz", False) and p.f0 >= LOW_F0)
    if len(keep) == len(poles):
        return tuple(poles), ""
    if not keep:
        return None, t("note.pml_no_high_freq")
    tgt = float(np.real(eps_num(eps_inf, poles, fcen, dt))) - eps_inf
    rem = float(np.real(eps_num(eps_inf, keep, fcen, dt))) - eps_inf
    if rem == 0 or tgt / rem <= 0:
        return None, t("note.pml_scale_nonpositive")
    k = tgt / rem
    return tuple(dataclasses.replace(p, sigma=p.sigma * k) for p in keep), t(
        "note.pml_poles_scaled", dropped=len(poles) - len(keep), k=f"{k:.4f}"
    )


def pml_const(
    ss: ShapeSet, proj, fcen: float, dt: float, pml_disp_keep: bool = False, cfg=None
) -> list[str]:
    """Strip low-frequency poles from the part of dispersive Prisms that reaches into
    the PML (mutates ss.prisms in place); returns explanatory notes.

    Why: the split-field PML conductivity does not damp the dispersive polarization P,
    so dispersive material sitting on PML grid points grows exponentially over long
    integrations (the culprit is a near-DC pole, e.g. Si f0 = 0.0027). Background oxide
    poles (f0 0.37, 1.34) are present throughout the PML and do not grow.

    How: each Prism carrying low-frequency poles is cut along the xy and z PML inner
    boundaries (cuts land on grid lines). The inner piece is untouched; the PML pieces
    keep eps_inf, drop the low-frequency poles, and scale the remaining Lorentz sigma
    to match Re(eps) at fcen (`pml_poles`). When no high-frequency pole survives, fall
    back to a constant eps (Re(eps) at fcen). Replacing everything with a constant is
    avoided: across the cut, subpixel averaging vs point-sampled poles would differ in
    structure, shifting the effective index of thin high-index layers and degrading
    return loss. The outer region uses 4 non-overlapping strips for intersection, so
    the result has no holes. Prisms that need no change are left verbatim (structures
    outside the PML stay bit-identical). pml_disp_keep=True disables this (control only).
    """
    if pml_disp_keep:
        return []
    import gdstk

    from ..engine._kernels.dispersion import eps_num
    from ..engine._kernels.fdtd3d import Prism

    d = proj.domain
    prec = float(proj.layout.precision)
    (xi0, xi1), (yi0, yi1) = _inner_outer(proj)[0]
    zlo, zhi = d["z"]
    pz = float(d.pml.get("z", 0.0))
    zi0, zi1 = zlo + pz, zhi - pz
    B = 1e3  # strip outer extent (far larger than any layout)
    strips = [
        gdstk.rectangle((-B, -B), (xi0, B)),
        gdstk.rectangle((xi1, -B), (B, B)),
        gdstk.rectangle((xi0, -B), (xi1, yi0)),
        gdstk.rectangle((xi0, yi1), (xi1, B)),
    ]
    inner_rect = gdstk.rectangle((xi0, yi0), (xi1, yi1))

    def clip(v, other):
        r = gdstk.boolean(gdstk.Polygon(v), other, "and", precision=prec)
        return [np.asarray(q.points, float) for q in r if abs(q.area()) > prec * prec]

    out, n_cut, how = [], 0, set()
    for p in ss.prisms:
        poles = tuple(getattr(p, "poles", ()))
        if not poles or getattr(p, "axis", "z") != "z":
            out.append(p)
            continue
        v = np.asarray(p.verts, float)
        in_xy = (
            v[:, 0].min() >= xi0
            and v[:, 0].max() <= xi1
            and v[:, 1].min() >= yi0
            and v[:, 1].max() <= yi1
        )
        in_z = p.z0 >= zi0 and p.z1 <= zi1
        new_poles, why = pml_poles(p.eps, poles, fcen, dt)
        if (in_xy and in_z) or (new_poles is not None and not why):
            out.append(p)  # outside PML, or no low-frequency poles: unchanged
            continue
        if new_poles is None:
            eo, po = float(np.real(eps_num(p.eps, poles, fcen, dt))), ()
            how.add(t("note.pml_const_eps", eps=f"{eo:.4g}", why=why))
        else:
            eo, po = p.eps, new_poles
            how.add(why)
        n_cut += 1
        zs = [(max(p.z0, zi0), min(p.z1, zi1), True)]
        if p.z0 < zi0:
            zs.append((p.z0, min(p.z1, zi0), False))
        if p.z1 > zi1:
            zs.append((max(p.z0, zi1), p.z1, False))
        for z0, z1, inner in zs:
            if z1 <= z0:
                continue
            if not inner:
                out.append(Prism(v, z0, z1, eo, poles=po, cfg=cfg))
                continue
            for q in clip(v, inner_rect):
                out.append(Prism(q, z0, z1, p.eps, poles=poles, cfg=cfg))
            for s in strips:
                for q in clip(v, s):
                    out.append(Prism(q, z0, z1, eo, poles=po, cfg=cfg))
    if not n_cut:
        return []
    ss.prisms[:] = out
    return [t("note.pml_const_summary", n=n_cut, how="; ".join(sorted(how)), fcen=f"{fcen:.4g}")]


def describe(ss: ShapeSet) -> list[str]:
    out = []
    for r in ss.reports:
        s = t("note.gds_layer", layer=r.layer, datatype=r.datatype, n_in=r.n_in, n_out=r.n_out)
        if r.n_dropped:
            s += t("note.gds_layer_dropped", area=f"{r.n_dropped:.3g}")
        if r.extended:
            s += t("note.gds_layer_extended", tags=", ".join(sorted(set(r.extended))))
        out.append(s)
    return out
