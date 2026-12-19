r"""Mesh: build a RectilinearMesh from domain + mesh.res, and decide whether a res is usable.

`res` is not a free knob: a uniform mesh requires every axis span to be an integer
multiple of 1/res, every port coordinate to land on a grid line, and the steps on the
two sides of a port to be equal (a hard requirement of `modes3d.plane_data`).
"""

from __future__ import annotations

import numpy as np

from .. import errors
from ..i18n import t

AXES = ("x", "y", "z")


def dt_of(mesh, rule: str = "exact") -> float:
    """Time step; must be shared with the mode planes. Computed from the per-axis minimum
    step: (sqrt(3)/2)/sqrt(sum 1/min(d_a)^2). A uniform mesh (equal min steps on all three
    axes) still gives 0.5*min, bit-identical; rule='legacy' falls back to the old formula.
    The formula lives in the kernel ..engine._kernels.mesh.default_dt."""
    from ..engine._kernels.mesh import default_dt

    return default_dt(mesh.lines, rule)


def nearest(g: np.ndarray, v: float, tol: float = 1e-9) -> int:
    i = int(np.argmin(np.abs(g - v)))
    if abs(float(g[i]) - v) > tol:
        raise errors.LfdtdError(
            "E3002",
            f"{v:g} is not on a grid line (nearest {g[i]:.9g}, diff {g[i] - v:+.3e})",
            msg_key="err.E3002.coord_off_grid",
            params={"v": f"{v:g}", "near": f"{g[i]:.9g}", "diff": f"{g[i] - v:+.3e}"},
        )
    return i


def try_build(proj, res: float | None = None, rule: str = "exact"):
    """Build the mesh; raise `LfdtdError` on failure. Returns (mesh, dt).

    mesh.kind="segments": build the base uniform mesh (1/res) first, then subdivide the
    base cells covered by segments by an integer factor. All base grid lines are kept,
    so port/source-plane/flux-box legality is the same as a uniform mesh; dt = 0.5 * the
    global minimum step.
    """
    from ..engine._kernels.mesh import RectilinearMesh

    if getattr(proj.mesh, "kind", "uniform") == "lines":
        mesh = lines_mesh(proj)
        return mesh, dt_of(mesh, rule)
    res_b = float(res if res is not None else proj.mesh.res)
    h = 1.0 / res_b
    d = proj.domain
    lo = [d[a][0] for a in AXES]
    hi = [d[a][1] for a in AXES]
    pml = [(float(d.pml.get(a, 0.0)),) * 2 for a in AXES]
    for a, l, u in zip(AXES, lo, hi):
        n = (u - l) / h
        if abs(n - round(n)) > 1e-9:
            raise errors.mesh_not_integer(a, l, u, h)
    try:
        mesh = RectilinearMesh.uniform(lo, hi, h, pml=pml)
    except Exception as exc:  # kernel-side check
        raise errors.LfdtdError(
            "E3001",
            f"mesh construction failed: {exc}",
            hint="Check domain and pml; the inner region must span at least a few cells.",
            msg_key="err.E3001.build_failed",
            params={"error": str(exc)},
        ) from exc
    segs = list(proj.mesh.segments) if getattr(proj.mesh, "kind", "uniform") == "segments" else []
    if segs:
        # The user's res is absolute; when the base res changes (res sweep), scale by the
        # same factor so the refinement multiplier stays constant.
        scale = res_b / float(proj.mesh.res)
        lines = [
            refine_axis(mesh.lines[i], [s for s in segs if s.axis == a], res_b, scale)
            for i, a in enumerate(AXES)
        ]
        mesh = RectilinearMesh(
            lines,
            pml,
            {"type": "segments", "base_step": h, "segments": [s.model_dump() for s in segs]},
        )
    return mesh, dt_of(mesh, rule)


def lines_mesh(proj):
    """mesh.kind="lines": read the inner-region grid lines and extrapolate pml_layers
    cells of edge step on each end for the PML.

    The inner ends must match domain - pml (within 1e-6 um): port windows, PML slices
    and probe checks are all judged against the inner region. The extrapolated cell
    step equals the first/last inner cell (edge step, like Lumerical's PML).
    """
    import json

    from ..engine._kernels.mesh import RectilinearMesh

    m = proj.mesh
    path = proj.resolve(m.lines_file)
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except FileNotFoundError:
        raise errors.file_missing(path, t("noun.lines_file")) from None
    except json.JSONDecodeError as exc:
        raise errors.json_bad(path, exc) from exc
    if not isinstance(doc, dict):
        raise errors.LfdtdError(
            "E3001",
            f"lines_file {path} must be a JSON object with x/y/z arrays",
            msg_key="err.E3001.lines_bad_doc",
            params={"path": path},
        )
    n = int(m.pml_layers)
    d = proj.domain
    lines, pml = [], []
    for a in AXES:
        if a not in doc:
            raise errors.LfdtdError(
                "E3001",
                f'lines_file {path} is missing the "{a}" axis array',
                msg_key="err.E3001.lines_axis_missing",
                params={"path": path, "axis": a},
            )
        try:
            g = np.asarray(doc[a], float)
        except (TypeError, ValueError) as exc:
            raise errors.LfdtdError(
                "E3001",
                f'lines_file "{a}" array is not a numeric 1-D array: {exc}',
                msg_key="err.E3001.lines_axis_malformed",
                params={"axis": a, "error": str(exc)},
            ) from exc
        if g.ndim != 1 or g.size < 2 or np.any(np.diff(g) <= 0):
            raise errors.LfdtdError(
                "E3001",
                f"lines_file {a} grid lines are not a strictly increasing array",
                msg_key="err.E3001.lines_not_increasing",
                params={"axis": a},
            )
        pm = float(d.pml.get(a, 0.0))
        lo_i, hi_i = d[a][0] + pm, d[a][1] - pm
        if abs(g[0] - lo_i) > 1e-6 or abs(g[-1] - hi_i) > 1e-6:
            raise errors.LfdtdError(
                "E3001",
                f"lines_file {a} inner region [{g[0]:.9g},{g[-1]:.9g}] does not match "
                f"domain-pml [{lo_i:g},{hi_i:g}]",
                msg_key="err.E3001.lines_inner_mismatch",
                params={
                    "axis": a,
                    "glo": f"{g[0]:.9g}",
                    "ghi": f"{g[-1]:.9g}",
                    "ilo": f"{lo_i:g}",
                    "ihi": f"{hi_i:g}",
                },
            )
        g[0], g[-1] = lo_i, hi_i
        h0, h1 = float(g[1] - g[0]), float(g[-1] - g[-2])
        left = g[0] - h0 * np.arange(n, 0, -1)
        right = g[-1] + h1 * np.arange(1, n + 1)
        lines.append(np.concatenate([left, g, right]))
        pml.append((n * h0, n * h1))
    return RectilinearMesh(
        lines,
        pml,
        {
            "type": "lines",
            "file": m.lines_file,
            "pml_layers": n,
            "lumerical": doc.get("lumerical"),
            "mesh_accuracy": doc.get("mesh_accuracy"),
        },
    )


def snap_ports(mesh, proj) -> list[str]:
    """mesh.kind="lines": snap port planes to the nearest grid line (mutates
    proj.ports[i].pos in place); returns notes."""
    notes = []
    for p in proj.ports:
        g = mesh.lines[AXES.index(p.axis)]
        v = float(g[int(np.argmin(np.abs(g - p.pos)))])
        if abs(v - p.pos) > 1e-12:
            notes.append(
                t(
                    "note.port_snapped",
                    pid=p.id,
                    axis=p.axis,
                    pos=f"{p.pos:g}",
                    v=f"{v:.9g}",
                    diff=f"{v - p.pos:+.2e}",
                )
            )
            object.__setattr__(p, "pos", v)
    return notes


def refine_axis(g: np.ndarray, segs, res_b: float, scale: float = 1.0) -> np.ndarray:
    """On base grid lines g, subdivide cells covered by segs into k = seg.res/res_b equal
    parts (overlaps take the largest k)."""
    if not segs:
        return g
    h = 1.0 / res_b
    k = np.ones(g.size - 1, dtype=int)
    for s in segs:
        i0, i1 = _seg_index(g, s.lo, h), _seg_index(g, s.hi, h)
        f = int(round(float(s.res) * scale / res_b))
        k[i0:i1] = np.maximum(k[i0:i1], f)
    out = [g[:1]]
    for i in range(g.size - 1):
        if k[i] == 1:
            out.append(g[i + 1 : i + 2])
        else:
            # Endpoints use the base grid lines directly; interior points are linearly
            # interpolated: base lines are preserved bit-exactly.
            t = np.arange(1, k[i] + 1) / k[i]
            p = g[i] + t * (g[i + 1] - g[i])
            p[-1] = g[i + 1]
            out.append(p)
    return np.concatenate(out)


def _seg_index(g: np.ndarray, v: float, h: float) -> int:
    i = int(np.argmin(np.abs(g - v)))
    if abs(float(g[i]) - v) > 1e-9:
        raise errors.LfdtdError(
            "E3005",
            f"mesh.segments boundary {v:g} is not on a base grid line (nearest {g[i]:.9g})",
            hint=f"segments lo/hi must be integer multiples of the base step {h:g} (counted from the domain lower bound).",
            msg_key="err.E3005.seg_off_grid",
            params={"v": f"{v:g}", "near": f"{g[i]:.9g}", "h": f"{h:g}"},
        )
    return i


def segment_notes(mesh) -> list[str]:
    """Refinement summary and transition-ratio reminders (hint list for build)."""
    if (getattr(mesh, "info", None) or {}).get("type") != "segments":
        return []
    notes = []
    h0 = mesh.info["base_step"]
    for a, g in zip(AXES, mesh.lines):
        st = np.diff(g)
        if st.min() < h0 * (1 - 1e-9):
            r = st[1:] / st[:-1]
            jump = float(np.max(np.maximum(r, 1 / r)))
            notes.append(
                t(
                    "note.mesh_refined",
                    axis=a,
                    hmin=f"{st.min():.4g}",
                    base=f"{h0:g}",
                    n=st.size,
                    jump=f"{jump:.0f}",
                )
            )
            if jump > 2 + 1e-9:
                notes.append(t("note.mesh_jump", axis=a, jump=f"{jump:.0f}"))
    h_min = min(float(np.diff(g).min()) for g in mesh.lines)
    if h_min < h0 * (1 - 1e-9):
        notes.append(t("note.mesh_dt_shrink", ratio=f"{h_min / h0:.3g}", steps=f"{h0 / h_min:.3g}"))
    return notes


def check_ports(mesh, ports) -> list[str]:
    """Ports on grid lines + equal steps on both sides. Returns reminders (e.g. snap
    amount); raises on failure."""
    notes = []
    for p in ports:
        a = AXES.index(p.axis)
        g = mesh.lines[a]
        i = int(np.argmin(np.abs(g - p.pos)))
        d = float(g[i] - p.pos)
        if abs(d) > 1e-9:
            raise errors.port_off_grid(p.id, p.axis, p.pos, float(g[i]))
        if 1 <= i < len(g) - 1:
            dl, dr = float(g[i] - g[i - 1]), float(g[i + 1] - g[i])
            # Same tolerance as the kernel modes3d.plane_data: 1e-12 relative plus a
            # coordinate-magnitude term 8*eps*|x|. Floating-point accumulation leaves
            # last-bit differences even when physically equidistant, so `!=` would
            # false-positive on some port coordinates; a pure 1e-12 relative tolerance
            # false-positives on ~10% of lines at large coordinates (res 40, x > 125 um).
            tol = 1e-12 * dl + 8 * np.finfo(float).eps * max(
                abs(float(g[i - 1])), abs(float(g[i + 1]))
            )
            if abs(dr - dl) > tol:
                raise errors.port_step_mismatch(p.id, p.axis, dl, dr)
        if abs(d) > 1e-12:
            notes.append(t("note.port_snap_check", pid=p.id, v=f"{g[i]:.12g}", diff=f"{d:+.2e}"))
    return notes


def explain(proj, res: float) -> str | None:
    """Why a res is unusable; None when it is usable."""
    if getattr(proj.mesh, "kind", "uniform") == "lines":
        return None  # grid lines come from the file; res is only recorded
    h = 1.0 / res
    d = proj.domain
    for a in AXES:
        n = (d[a][1] - d[a][0]) / h
        if abs(n - round(n)) > 1e-9:
            return t(
                "note.res_span", axis=a, span=f"{(d[a][1] - d[a][0]):g}", h=f"{h:g}", n=f"{n:.4f}"
            )
    for p in proj.ports:
        lo, hi = d[p.axis]
        k = (p.pos - lo) / h
        if abs(k - round(k)) > 1e-9:
            return t(
                "note.res_port",
                pid=p.id,
                axis=p.axis,
                pos=f"{p.pos:g}",
                off=f"{abs(k - round(k)) * h:.3e}",
            )
    if getattr(proj.mesh, "kind", "uniform") == "segments":
        scale = res / float(proj.mesh.res)
        for i, s in enumerate(proj.mesh.segments):
            for v in (s.lo, s.hi):
                k = (v - d[s.axis][0]) / h
                if abs(k - round(k)) > 1e-9:
                    return t("note.res_seg_boundary", i=i, axis=s.axis, v=f"{v:g}")
            f = s.res * scale / res
            if abs(f - round(f)) > 1e-9:
                return t("note.res_seg_factor", i=i, res=f"{res:g}", f=f"{f:.3f}")
    return None


def legal_res(proj, lo: int = 1, hi: int = 200) -> tuple[list[int], dict[int, str]]:
    """Invert the geometry for usable res values (UI/CLI derive them from geometry rather
    than offering fixed presets)."""
    good, why = [], {}
    for r in range(max(1, int(lo)), int(hi) + 1):
        e = explain(proj, r)
        if e is None:
            good.append(r)
        elif r in (5, 10, 15, 20, 25, 30, 40):  # explain common presets only, to avoid spam
            why[r] = e
    return good, why


def summary(mesh, rule: str = "exact") -> dict:
    s = mesh.summary() if hasattr(mesh, "summary") else {}
    s.update(
        {
            "n": [int(l.size - 1) for l in mesh.lines],
            "cells": int(np.prod([l.size - 1 for l in mesh.lines])),
            "dt": dt_of(mesh, rule),
        }
    )
    return s
