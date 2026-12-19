"""Web UI payloads: GDS -> layout polygons / stack -> 3D / fields.npz -> drawable arrays.

Display-only conversion (decimation, ordering, colors); never participates in the
simulation and never enters the bit-exact gate. Reads the new ``SimulationSpec``
shape (``geometry.stack`` / ``grid.domain``) as well as the legacy flat shape.
"""

from __future__ import annotations

import base64
import json
import os

import numpy as np

PALETTE = [
    "#4c8dff",
    "#f4a261",
    "#2a9d8f",
    "#e76f51",
    "#9b5de5",
    "#00bbf9",
    "#e9c46a",
    "#f15bb5",
    "#8ac926",
    "#ff8fab",
    "#43aa8b",
    "#577590",
]


def _top_cell(lib):
    tops = lib.top_level()
    if len(tops) == 1:
        return tops[0]
    return next((c for c in tops if c.name == "TOP"), tops[0])


def _ring(points) -> list[float]:
    a = np.asarray(points, dtype=float)
    if len(a) > 1 and np.allclose(a[0], a[-1]):
        a = a[:-1]
    return [float(v) for v in a.reshape(-1)]


def _area(flat: list[float]) -> float:
    x = np.asarray(flat[0::2])
    y = np.asarray(flat[1::2])
    if len(x) < 3:
        return 0.0
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def layout_payload(gds: str, *, budget: int = 300_000, max_polys: int = 6000) -> dict:
    """Read every layer's polygons, largest-area first up to a point budget.

    Returns ``{cell, unit, bbox, groups: [...]}``; each group's ``polygons`` are
    flat point lists and ``shown``/``count`` flag decimation.
    """
    import gdstk

    from .. import errors
    from ..i18n import t

    if not os.path.isfile(gds):
        raise errors.file_missing(gds, t("noun.gds"))
    lib = gdstk.read_gds(gds)
    cell = _top_cell(lib)

    buckets: dict[tuple[int, int], list] = {}
    for poly in cell.get_polygons(depth=None):
        buckets.setdefault((int(poly.layer), int(poly.datatype)), []).append(poly)

    groups, used_pts, used_polys, total_polys = [], 0, 0, 0
    x0 = y0 = float("inf")
    x1 = y1 = float("-inf")
    for gi, ((lay, dt), polys) in enumerate(sorted(buckets.items())):
        rings = [(p, _ring(p.points)) for p in polys]
        rings.sort(key=lambda t: _area(t[1]), reverse=True)
        kept, gx0 = [], float("inf")
        gy0, gx1, gy1 = float("inf"), float("-inf"), float("-inf")
        for _p, flat in rings:
            npts = len(flat) // 2
            if (used_pts + npts > budget) or (used_polys >= max_polys):
                break
            kept.append(flat)
            used_pts += npts
            used_polys += 1
            xs, ys = flat[0::2], flat[1::2]
            gx0, gx1 = min(gx0, min(xs)), max(gx1, max(xs))
            gy0, gy1 = min(gy0, min(ys)), max(gy1, max(ys))
        total_polys += len(polys)
        if kept:
            x0, y0 = min(x0, gx0), min(y0, gy0)
            x1, y1 = max(x1, gx1), max(y1, gy1)
        groups.append(
            {
                "layer": lay,
                "datatype": dt,
                "color": PALETTE[gi % len(PALETTE)],
                "count": len(polys),
                "shown": len(kept),
                "bbox": [gx0, gy0, gx1, gy1] if kept else None,
                "polygons": kept,
            }
        )

    return {
        "cell": cell.name,
        "unit": float(lib.unit),
        "bbox": [x0, y0, x1, y1] if used_polys else [0.0, 0.0, 0.0, 0.0],
        "groups": groups,
        "total_polys": total_polys,
        "shown_polys": used_polys,
        "decimated": used_polys < total_polys,
    }


def stack_payload(spec: dict, *, colors: dict | None = None) -> dict:
    """Per-layer z ranges for 3D extrusion. Accepts new (geometry.stack) or flat shape."""
    colors = colors or {}
    geom = spec.get("geometry") or {}
    st = geom.get("stack") or spec.get("stack") or {}
    layers = []
    for i, lay in enumerate(st.get("layers") or []):
        z = lay.get("z") or [-0.11, 0.11]
        mat = lay.get("material") or {}
        layers.append(
            {
                "id": lay.get("id") or f"L{i}",
                "layer": lay.get("layer"),
                "datatype": lay.get("datatype", 0),
                "z0": float(min(z)),
                "z1": float(max(z)),
                "role": lay.get("role") or "patterned",
                "material": mat.get("entry") or mat.get("model") or "",
                "color": colors.get(lay.get("layer"), PALETTE[i % len(PALETTE)]),
                "prism": bool(lay.get("role") in (None, "patterned", "waveguide")),
            }
        )
    bg = st.get("background") or {}
    bmat = bg.get("entry") or bg.get("model") or ""
    dom = (spec.get("grid") or {}).get("domain") or spec.get("domain") or {}
    return {
        "layers": layers,
        "background": bmat,
        "domain": {"x": dom.get("x"), "y": dom.get("y"), "z": dom.get("z"), "pml": dom.get("pml")},
    }


def _b64f32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def field_payload(npz: str) -> dict:
    """fields.npz -> browser-drawable arrays (base64 little-endian float32)."""
    if not os.path.isfile(npz):
        return {"planes": {}, "mode": None, "t_snap": None}
    d = np.load(npz)
    planes = {}
    for tag in ("xy", "yz", "xz"):
        if f"I{tag}" not in d:
            continue
        I = np.asarray(d[f"I{tag}"], dtype=float)
        ax = np.asarray(d[f"{tag}_x"], dtype=float).ravel()
        ay = np.asarray(d[f"{tag}_y"], dtype=float).ravel()
        if ax.size < 2 or ay.size < 2:
            ax = np.linspace(0, 1, max(2, I.shape[0]))
            ay = np.linspace(0, 1, max(2, I.shape[1]))
        It = I.T
        planes[tag] = {
            "w": int(It.shape[1]),
            "h": int(It.shape[0]),
            "z": _b64f32(It),
            "x0": float(ax[0]),
            "x1": float(ax[-1]),
            "y0": float(ay[0]),
            "y1": float(ay[-1]),
            "labels": {"xy": ["x", "y"], "yz": ["y", "z"], "xz": ["x", "z"]}[tag],
            "vmax": float(np.max(np.abs(It))) or 1.0,
        }
    mode = None
    if "mode_E2" in d:
        I = np.asarray(d["mode_E2"], dtype=float)
        mode = {
            "w": int(I.shape[1]),
            "h": int(I.shape[0]),
            "z": _b64f32(I),
            "vmax": float(np.max(np.abs(I))) or 1.0,
        }
    ts = d.get("t_snap")
    return {"planes": planes, "mode": mode, "t_snap": float(ts) if ts is not None else None}


def dump(obj) -> str:
    """JSON text: no NaN/Inf (browser JSON.parse would throw)."""
    return json.dumps(_safe(obj), ensure_ascii=False, allow_nan=False)


def _safe(o):
    if isinstance(o, dict):
        return {str(k): _safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_safe(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _safe(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    return o
