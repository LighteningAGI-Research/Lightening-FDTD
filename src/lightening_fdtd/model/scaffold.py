r"""Device-aware modeling: GDS -> ports (one per waveguide) -> stack -> domain -> legal
res -> spec.json.

The produced project file is `lightening_fdtd.spec/1` (SimulationSpec), loaded by
config.load_spec.

Differences from `from_gds` (which only serves crossing / straight waveguides):

  * **Geometry centering**: `layout.origin` moves the layout bounding-box center to the
    origin. Real GDS is often off-origin, while the flux box and domain are written
    symmetric about the origin; without centering the domain would not cover the device.
  * **One port per waveguide**: cut `edge` um inside each bounding-box edge; the number
    of segments hit is the number of waveguides. Multiple waveguides on one side
    (directional coupler, 1x2 MMI output, mode multiplexer) get **explicit windows**
    truncated at the midpoint between neighbors; a single waveguide uses an auto window.
  * **Multi-layer stack**: one GDS layer number + z interval + material per layer (for
    rib / SiN / multi-layer PSR); domain.z is derived from the stack (clear_z cladding +
    PML above and below) rather than hard-coded.
  * **Asymmetric domain**: on a side where a waveguide exits, the domain boundary =
    waveguide end + PML (the waveguide enters the PML and `gds._extend_through_pml`
    extends it to the outer boundary); sides without a waveguide keep `clear` um of
    free space so mode tails / ring radiation do not enter the PML directly.

Modeling looks only at layout geometry (how many waveguides reach each edge), not the
device type. The default band and run time are generic; high-Q / broadband cases are
overridden by the caller (CLI flags or the web "advanced" panel).

Everything is a pure function (reads GDS, writes project.json), shared by web and CLI.
"""

from __future__ import annotations

import json
import math
import os
import re

import numpy as np

from .. import errors
from ..i18n import t

# ---------------------------------------------------------------- defaults
# Band (1/um), post-source run time (um/c), frequency count. Generic values; CLI/web can
# override each: high-Q cavities need t_after in the thousands and hundreds of frequency
# points; broadband devices widen the band.
BAND = (1.5, 1.6)
T_AFTER = 100.0
NF = 31
# Run-time cap (um/c): if the field has not decayed to 1e-3 of peak after t_after
# (resonators, rings), the runner keeps extending until decay or this cap. Non-decaying
# devices (through, crossing, MMI) stop at t_after, bit-identical to having no cap.
T_MAX = 10000.0

# Port mode syntax: 'te0', 'te1', 'tm0', 'any2', ... (pol + branch index, see config.Port)
_MODE_RE = re.compile(r"^\s*(te|tm|any)\s*(\d+)\s*$", re.I)


def parse_modes(spec) -> list[tuple[str, int]]:
    """'TE0,TM0' / ['te0','te1'] -> [('te',0),('tm',0)]. Empty -> [('te',0)]. Duplicates removed."""
    if spec is None or spec == "":
        return [("te", 0)]
    items = spec.split(",") if isinstance(spec, str) else list(spec)
    out = []
    for s in items:
        if isinstance(s, (list, tuple)) and len(s) == 2:
            pm = (str(s[0]).lower(), int(s[1]))
        else:
            m = _MODE_RE.match(str(s))
            if not m:
                raise errors.LfdtdError(
                    "E1003",
                    f"unrecognized port mode syntax: {s!r}",
                    hint="Write polarization+branch index like TE0, TE1, TM0; "
                    "separate multiple modes with commas.",
                    msg_key="err.E1003.mode_syntax",
                    params={"spec": repr(s)},
                )
            pm = (m.group(1).lower(), int(m.group(2)))
        if pm not in out:
            out.append(pm)
    return out or [("te", 0)]


def mode_tag(pol: str, mode: int) -> str:
    return f"{pol}{int(mode)}"


# Builtin materials (entries in builtin:palik_v1)
CORE_ENTRY = "Si (Silicon) - Palik"
CLAD_ENTRY = "SiO2 (Glass) - Palik"

RES_CANDIDATES = (40, 30, 20, 15, 10)


# ---------------------------------------------------------------- read GDS
def _cell(gds: str):
    import gdstk

    if not os.path.isfile(gds):
        raise errors.file_missing(gds, t("noun.gds"))
    lib = gdstk.read_gds(gds)
    tops = lib.top_level()
    return tops[0] if len(tops) == 1 else next((c for c in tops if c.name == "TOP"), tops[0])


def _polys(cell, layer: int, datatype: int) -> list[np.ndarray]:
    ps = cell.get_polygons(layer=layer, datatype=datatype, depth=None)
    return [np.asarray(p.points, float) for p in ps if len(p.points) >= 3]


def _cross(v: np.ndarray, axis: int, at: float) -> list[tuple[float, float]]:
    """Intersection segments of a polygon with the line (axis coordinate = at) under the
    even-odd rule; returns intervals on the other coordinate."""
    u = v[:, axis]
    w = v[:, 1 - axis]
    xs = []
    n = len(v)
    for i in range(n):
        a0, a1 = u[i], u[(i + 1) % n]
        if (
            (a0 - at) * (a1 - at) < 0
            or (a0 == at) != (a1 == at)
            and min(a0, a1) <= at < max(a0, a1)
        ):
            if a1 == a0:
                continue
            t = (at - a0) / (a1 - a0)
            xs.append(w[i] + t * (w[(i + 1) % n] - w[i]))
    xs.sort()
    return [(xs[i], xs[i + 1]) for i in range(0, len(xs) - 1, 2)]


def _merge(iv: list[tuple[float, float]], tol: float = 1e-6) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def section(polys: list[np.ndarray], axis: int, at: float) -> list[tuple[float, float]]:
    """Cross-section intervals of all polygons at axis=at (merged). axis=0 -> y intervals."""
    iv = []
    for v in polys:
        iv += _cross(v, axis, at)
    return _merge(iv)


# ---------------------------------------------------------------- analysis
SIDES = ("x-", "x+", "y-", "y+")


def analyze(gds: str, layer: int = 1, datatype: int = 0, edge: float = 0.5) -> dict:
    """Geometric summary of the layout: bounding box, center, waveguides on each edge
    (cross-section intervals).

    Coordinates are **centered** (center at the origin); `origin` is the translation to
    write into layout.origin.
    """
    cell = _cell(gds)
    polys = _polys(cell, layer, datatype)
    if not polys:
        raise errors.layer_empty(layer, datatype)
    allv = np.vstack(polys)
    x0, y0 = allv.min(axis=0)
    x1, y1 = allv.max(axis=0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    cen = [v - (cx, cy) for v in polys]
    wx, wy = x1 - x0, y1 - y0
    sides = {}
    for s in SIDES:
        ax = 0 if s[0] == "x" else 1
        half = (wx if ax == 0 else wy) / 2
        other = wy if ax == 0 else wx
        if half <= edge:
            sides[s] = []
            continue
        sgn = -1 if s[1] == "-" else 1
        at = sgn * (half - edge)
        near = section(cen, ax, sgn * (half - edge / 5))
        wgs = []
        for a, b in section(cen, ax, at):
            # A waveguide truly "reaching this edge": (1) narrow (<= 4 um) -- a long
            # waveguide running along the edge cuts a long segment; (2) the cross-section
            # is the same at edge and edge/5 from the boundary -- ring tops, bends and
            # tapers change.
            if b - a > 4.0:
                continue
            m = next(((c, d) for c, d in near if c < b and d > a), None)
            if m is None or abs((m[1] - m[0]) - (b - a)) > 0.01 * (b - a) + 2e-3:
                continue
            wgs.append(
                {
                    "lo": a,
                    "hi": b,
                    "center": 0.5 * (a + b),
                    "width": b - a,
                    "straight": _straight(cen, ax, sgn, half, a, b),
                }
            )
        sides[s] = wgs
    return {
        "cell": cell.name,
        "bbox": (float(x0), float(x1), float(y0), float(y1)),
        "size": (float(wx), float(wy)),
        "origin": (float(-cx), float(-cy)),
        "sides": sides,
        "n_polygons": len(polys),
    }


def _straight(cen, ax, sgn, half, a, b, step=0.05, limit=20.0) -> float:
    """Length (um) inward from the edge over which the cross-section stays unchanged (same
    waveguide, constant width, no other structure nearby).

    Ports require a uniform cross-section within +/-lambda_min (ports._uniformity looks at
    the union of **all** structures on the slice), so this also looks at all intervals: a
    ring or another waveguide approaching shortens it.
    """
    ref = None
    d = step
    while d < min(limit, 2 * half):
        iv = section(cen, ax, sgn * (half - d))
        span = (min(x for x, _ in iv), max(y for _, y in iv)) if iv else None
        if ref is None:
            ref = span
        if span is None or abs(span[0] - ref[0]) > 2e-3 or abs(span[1] - ref[1]) > 2e-3:
            return d - step
        d += step
    return d


# ---------------------------------------------------------------- stack
def default_stack(layer: int = 1, datatype: int = 0) -> list[dict]:
    return [
        {
            "id": "si",
            "layer": layer,
            "datatype": datatype,
            "z": [-0.11, 0.11],
            "material": CORE_ENTRY,
        }
    ]


def _material(m) -> dict:
    """Three ways to write a material in the stack: builtin name / {'n': 3.47} / full Material dict."""
    if isinstance(m, dict):
        if "model" in m:
            return m
        if "n" in m:
            return {"model": "const_n", "value": float(m["n"]), "fit": "A"}
        if "eps" in m:
            return {"model": "const_eps", "value": float(m["eps"]), "fit": "A"}
    if isinstance(m, (int, float)):
        return {"model": "const_n", "value": float(m), "fit": "A"}
    return {"model": "dispersion", "entry": str(m), "fit": "A"}


def _z_half(stack: list[dict], clear_z: float, pml: float) -> float:
    zabs = max(max(abs(float(L["z"][0])), abs(float(L["z"][1]))) for L in stack)
    # Multiple of 0.1: 2Z is an integer cell count for the candidate res (10/15/20/30/40).
    z = math.ceil((zabs + clear_z + pml) / 0.1 - 1e-9) * 0.1
    return round(max(z, 2.1), 6)


# ---------------------------------------------------------------- ports and domain
def _grid_up(lo: float, v: float, h: float) -> float:
    return lo + math.ceil((v - lo) / h - 1e-9) * h


def _grid_down(lo: float, v: float, h: float) -> float:
    return lo + math.floor((v - lo) / h + 1e-9) * h


def layout_domain(
    info: dict, res: float, *, pml: float = 1.0, clear: float = 1.0, sides_used: set | None = None
) -> dict:
    """Domain in centered coordinates (may be asymmetric). Port side: waveguide end + PML;
    no-port side: add clear."""
    h = 1.0 / res
    wx, wy = info["size"]
    used = sides_used if sides_used is not None else {s for s, v in info["sides"].items() if v}
    out = {}

    def cells(w, side):
        # Round down on a port side: the waveguide end must land on the PML inner edge or
        # inside the PML so gds._extend_through_pml extends it to the outer boundary.
        # Rounding up leaves a sub-cell gap, the waveguide terminates before the PML and
        # end-face reflection contaminates S (e.g. ~11-14% output power reflected for an
        # MMI at res 10).
        if side in used:
            return math.floor((w / 2 + pml) / h + 1e-9)
        return math.ceil((w / 2 + pml + clear) / h - 1e-9)

    for ax, w in (("x", wx), ("y", wy)):
        lo = -cells(w, f"{ax}-") * h
        hi = cells(w, f"{ax}+") * h
        out[ax] = [
            lo,
            hi,
        ]  # no rounding: domain bounds must match the kernel's grid lines bit-exactly
    return out


def place_ports(
    info: dict,
    dom: dict,
    res: float,
    zwin: tuple[float, float],
    *,
    edge: float = 0.5,
    margin: float = 1.5,
    pml: float = 1.0,
    enabled: dict | None = None,
    lam_min: float = 1.5,
) -> tuple[list[dict], list[str]]:
    """One port per waveguide reaching an edge. Returns (port list, notes).

    Numbering: x- side bottom-to-top, x+ side bottom-to-top, y- side left-to-right,
    y+ side left-to-right, p1, p2, ... (a crossing device gets p1=x-, p2=x+, p3=y-, p4=y+).
    """
    h = 1.0 / res
    notes = []
    ports = []
    n = 0
    for s in SIDES:
        wgs = info["sides"].get(s) or []
        if not wgs:
            continue
        ax = s[0]
        tr = "y" if ax == "x" else "x"
        sign = -1 if s[1] == "-" else 1
        half_w = info["size"][0 if ax == "x" else 1] / 2
        lo_ax, hi_ax = dom[ax]
        # The cross-section must be uniform within +/-lambda_min on both sides of the port
        # (ports._uniformity): when the straight section is too short, move the port toward
        # the edge; if even 2 cells from the edge is not enough, note it (validation reports
        # E5004).
        e = edge
        st = min(w.get("straight", 99.0) for w in wgs)
        if st < e + lam_min:
            e2 = st - lam_min - 0.05
            if e2 >= 2 * h:
                notes.append(
                    t(
                        "note.scaffold_straight_short",
                        side=s,
                        straight=f"{st:.2f}",
                        edge=f"{e2:.2f}",
                        lam=f"{lam_min:.2f}",
                    )
                )
                e = e2
            else:
                notes.append(
                    t(
                        "note.scaffold_straight_too_short",
                        side=s,
                        straight=f"{st:.2f}",
                        need=f"{lam_min + 2 * h:.2f}",
                    )
                )
        pos0 = -half_w + e if sign < 0 else half_w - e
        k = round((pos0 - lo_ax) / h)
        pos = (
            lo_ax + k * h
        )  # no round(): 1/res is non-terminating for res 15/30; rounding drifts 3e-10 um and reads "off grid"
        t_lo, t_hi = dom[tr]
        in_lo, in_hi = t_lo + pml, t_hi - pml
        for i, wg in enumerate(wgs):
            n += 1
            pid = f"p{n}"
            a, b = wg["lo"], wg["hi"]
            wlo, whi = a - margin, b + margin
            clipped = False
            if i > 0:
                mid = 0.5 * (wgs[i - 1]["hi"] + a)
                if wlo < mid:
                    wlo, clipped = mid, True
            if i < len(wgs) - 1:
                mid = 0.5 * (b + wgs[i + 1]["lo"])
                if whi > mid:
                    whi, clipped = mid, True
            wlo, whi = max(wlo, in_lo), min(whi, in_hi)
            # Explicit windows must land on grid lines (mesh.nearest tolerance is relative to
            # cell width): snap inward, never past the midpoint. Likewise no round(...,9):
            # integer multiples of 1/15 cannot be written in 9 decimals.
            glo = _grid_up(t_lo, wlo, h)
            ghi = _grid_down(t_lo, whi, h)
            multi = len(wgs) > 1
            gap_each = min(a - glo, ghi - b)
            if multi and gap_each < 0.5:
                notes.append(t("note.scaffold_window_tight", pid=pid, gap=f"{gap_each:.2f}"))
            if ghi - glo < (b - a) + 2 * h:
                raise errors.LfdtdError(
                    "E5001",
                    f"port {pid} window is narrower than the waveguide",
                    hint="Neighboring waveguides nearly touch; this side cannot be split "
                    "into ports. Check that the layout layer is correct.",
                    msg_key="err.E5001.window_narrower",
                    params={"pid": pid},
                )
            win = (
                {"auto": True, "margin": margin}
                if not multi
                else {
                    "auto": False,
                    "margin": margin,
                    "lo": {ax: None, tr: glo, "z": zwin[0]},
                    "hi": {ax: None, tr: ghi, "z": zwin[1]},
                }
            )
            ports.append(
                {
                    "id": pid,
                    "axis": ax,
                    "pos": pos,
                    "sign": sign,
                    "side": s,
                    "center": wg["center"],
                    "width": wg["width"],
                    "window": win,
                    "clipped": clipped,
                    "enabled": True if enabled is None else bool(enabled.get(pid, True)),
                }
            )
    return ports, notes


def _zwin(zdom: tuple[float, float], pml: float, h: float) -> tuple[float, float]:
    lo, hi = zdom
    return (_grid_up(lo, lo + pml, h), _grid_down(lo, hi - pml, h))


def _t_pulse(fwidth: float = 0.1) -> float:
    # Gaussian envelope length: ~100 at fwidth 0.1 (e.g. t_end 200 = 100 + t_after 100 at res 10).
    return 100.0 * 0.1 / fwidth


def gauss_clear(
    info: dict, stack, gauss: dict | None, clear: float, clear_z: float
) -> tuple[float, float]:
    """A Gaussian source must fit transversely: beam center +/- 2*w0 stays inside the PML
    (field amplitude e^-4, power e^-8).

    Returns the enlarged (clear, clear_z). Returned unchanged when there is no Gaussian source.
    """
    if not gauss:
        return clear, clear_z
    w = float(gauss.get("waist") or GAUSS_WAIST)
    side = gauss.get("side") or "x-"
    b0, c0 = gauss_center(info, stack, gauss)
    tr_half = info["size"][1 if side[0] == "x" else 0] / 2
    need_b = abs(b0) + 2 * w - tr_half
    zabs = max(max(abs(float(L["z"][0])), abs(float(L["z"][1]))) for L in stack)
    need_c = abs(c0) + 2 * w - zabs
    return max(clear, need_b), max(clear_z, need_c)


GAUSS_WAIST = 1.5  # um, 1/e field radius (lensed fiber MFD ~ 3 um)


def gauss_center(info: dict, stack, gauss: dict) -> tuple[float, float]:
    """Default beam center: transverse center of that side's waveguide, core-layer z midpoint."""
    side = gauss.get("side") or "x-"
    if gauss.get("center") is not None:
        return float(gauss["center"][0]), float(gauss["center"][1])
    wgs = info["sides"].get(side) or []
    b0 = float(wgs[0]["center"]) if wgs else 0.0
    L = stack[0]
    return b0, 0.5 * (float(L["z"][0]) + float(L["z"][1]))


def plan(
    info: dict,
    *,
    stack=None,
    res_list=RES_CANDIDATES,
    pml: float = 1.0,
    clear: float = 1.0,
    clear_z: float = 0.9,
    t_after=None,
    edge: float = 0.5,
    margin: float = 1.5,
    enabled=None,
    band=None,
    gauss=None,
) -> dict:
    """For each candidate res: domain, ports, cell count, step count (no file write)."""
    lam_min = float(min(band or BAND))
    stack = stack or default_stack()
    clear, clear_z = gauss_clear(info, stack, gauss, clear, clear_z)
    ta = float(t_after if t_after is not None else T_AFTER)
    zh = _z_half(stack, clear_z, pml)
    cands, why = [], {}
    for r in res_list:
        h = 1.0 / r
        dom = layout_domain(info, r, pml=pml, clear=clear)
        z = (-zh, zh)
        if abs(2 * zh * r - round(2 * zh * r)) > 1e-6:
            why[r] = t("note.scaffold_z_span", span=f"{2 * zh:g}", res=r)
            continue
        try:
            ports, notes = place_ports(
                info,
                dom,
                r,
                _zwin(z, pml, h),
                edge=edge,
                margin=margin,
                pml=pml,
                enabled=enabled,
                lam_min=lam_min,
            )
        except errors.LfdtdError as exc:
            why[r] = exc.message
            continue
        if not ports:
            why[r] = t("note.scaffold_no_ports")
            continue
        nx = round((dom["x"][1] - dom["x"][0]) / h)
        ny = round((dom["y"][1] - dom["y"][0]) / h)
        nz = round(2 * zh / h)
        cells = float(nx * ny * nz)
        steps = float((_t_pulse() + ta) / (0.5 * h))
        cands.append(
            {
                "res": r,
                "domain": {**dom, "z": [-zh, zh]},
                "ports": ports,
                "notes": notes,
                "cells": cells,
                "steps": steps,
                "cost": cells * steps,
                "N": [nx, ny, nz],
            }
        )
    return {"cands": cands, "why": why, "t_after": ta, "z_half": zh}


def _gauss_source(
    info: dict, stack, gauss: dict, pick: dict, pml: float, res: float, ports: list[dict]
) -> dict:
    """Gaussian source: placed at the midpoint between the -side PML inner edge and that
    side's port (snapped to a grid line); the waist sits on the injection plane."""
    side = gauss.get("side") or "x-"
    ax = side[0]
    h = 1.0 / res
    lo = pick["domain"][ax][0]
    inner = lo + pml
    here = [q for q in ports if q["axis"] == ax and q["sign"] < 0]
    if here:
        port_pos = min(q["pos"] for q in here)
        k = math.floor(0.5 * (port_pos - inner) / h + 1e-9)
        if k < 2 or inner + k * h >= port_pos - 2 * h + 1e-9:
            raise errors.LfdtdError(
                "E5004",
                f"no room for a Gaussian source between the PML and the port on side {side}",
                hint="Lengthen the straight sections at both ends of the layout, "
                "or increase the port edge margin.",
                msg_key="err.E5004.gauss_no_room",
                params={"side": side},
            )
        pos = inner + k * h
    else:
        pos = inner + max(2, round(0.3 / h)) * h
    b0, c0 = gauss_center(info, stack, gauss)
    tilt = gauss.get("tilt") or (0.0, 0.0)
    return {
        "kind": "gaussian",
        "axis": ax,
        "pos": pos,
        "waist": float(gauss.get("waist") or GAUSS_WAIST),
        "center": [b0, c0],
        "tilt": [float(tilt[0]), float(tilt[1])],
        "pol": "c" if str(gauss.get("pol") or "b").lower() in ("c", "tm", "z") else "b",
        "amplitude": 1.0,
    }


# ---------------------------------------------------------------- write project
def spec_draft(
    gds: str,
    *,
    layer: int = 1,
    datatype: int = 0,
    stack=None,
    band=None,
    res=None,
    t_after=None,
    nf=None,
    pml: float = 1.0,
    clear: float = 1.0,
    clear_z: float = 0.9,
    edge: float = 0.5,
    margin: float = 1.5,
    enabled=None,
    source: str | None = None,
    flux_z=None,
    budget: float = 4e9,
    title: str | None = None,
    background=CLAD_ENTRY,
    modes=None,
    gauss=None,
    t_max=None,
) -> tuple[dict, dict]:
    """Pure spec construction: GDS -> ``SimulationSpec`` dict + summary (no file write).

    Single source of truth shared by :func:`build_project` (local file) and the
    stateless ``POST /v1/scaffold`` endpoint. All values land on a legal grid.
    """
    info = analyze(gds, layer, datatype, edge=edge)
    stack = stack or default_stack(layer, datatype)
    if gauss:
        side = gauss.get("side") or "x-"
        if side not in SIDES:
            raise errors.LfdtdError(
                "E1003",
                f"unrecognized Gaussian source side {side!r}",
                hint="Write x- or y-.",
                msg_key="err.E1003.gauss_side_unknown",
                params={"side": repr(side)},
            )
        if side[1] != "-":
            raise errors.LfdtdError(
                "E1003",
                f"Gaussian source on side {side}: the kernel injects Gaussian beams only along +{side[0]}",
                hint=f"Place the fiber on the {side[0]}- side (mirror the device in the "
                "layout so the tip points toward -x / -y).",
                msg_key="err.E1003.gauss_side_plus",
                params={"side": side, "axis": side[0]},
            )
    pl = plan(
        info,
        stack=stack,
        pml=pml,
        clear=clear,
        clear_z=clear_z,
        t_after=t_after,
        edge=edge,
        margin=margin,
        enabled=enabled,
        band=band,
        gauss=gauss,
        res_list=(float(res),) if res else RES_CANDIDATES,
    )
    if not pl["cands"]:
        if res:
            raise errors.LfdtdError(
                "E3003",
                f"res {res:g} is not usable on this layout",
                hint="; ".join(f"{k:g}: {v}" for k, v in pl["why"].items()),
                msg_key="err.E3003.res_unavailable",
                params={
                    "res": f"{res:g}",
                    "reasons": "; ".join(f"{k:g}: {v}" for k, v in pl["why"].items()),
                },
            )
        raise errors.LfdtdError(
            "E3004",
            "no usable res found",
            hint="; ".join(f"{k:g}: {v}" for k, v in pl["why"].items()),
            msg_key="err.E3004.no_legal_res",
            params={"reasons": "; ".join(f"{k:g}: {v}" for k, v in pl["why"].items())},
        )
    if res:
        pick = pl["cands"][0]
    else:
        fit = [c for c in pl["cands"] if c["cost"] <= budget]
        pick = fit[0] if fit else min(pl["cands"], key=lambda c: c["cost"])
    r = pick["res"]
    ports = [p for p in pick["ports"] if p.get("enabled", True)]
    if not ports:
        raise errors.LfdtdError(
            "E1003",
            "all ports are disabled",
            hint="Keep at least one port enabled.",
            msg_key="err.E1003.all_ports_disabled",
        )
    lo_hi = band or BAND
    lam_lo, lam_hi = float(min(lo_hi)), float(max(lo_hi))
    p = _project(
        title or os.path.splitext(os.path.basename(gds))[0] or "device",
        os.path.abspath(gds),
        r,
        (1.0 / lam_hi, 1.0 / lam_lo),
        pl["t_after"],
    )
    p["geometry"]["layout"]["top"] = info["cell"]
    p["geometry"]["layout"]["origin"] = list(info["origin"])
    p["excitation"]["band"]["nf"] = int(nf or NF)
    p["geometry"]["stack"]["background"] = _material(background)
    seen = {}
    layers = []
    for i, L in enumerate(stack):
        lid = str(L.get("id") or f"L{i + 1}")
        if lid in seen:
            lid = f"{lid}_{i + 1}"
        seen[lid] = 1
        layers.append(
            {
                "id": lid,
                "layer": int(L["layer"]),
                "datatype": int(L.get("datatype", 0)),
                "z": [float(L["z"][0]), float(L["z"][1])],
                "role": "patterned",
                "material": _material(L.get("material", CORE_ENTRY)),
            }
        )
    p["geometry"]["stack"]["layers"] = layers
    p["grid"]["domain"] = {
        "x": pick["domain"]["x"],
        "y": pick["domain"]["y"],
        "z": pick["domain"]["z"],
        "pml": {"x": pml, "y": pml, "z": pml},
        "auto_pad": None,
    }
    plist = []
    for q in ports:
        for j, (pol, m) in enumerate(parse_modes((modes or {}).get(q["id"]))):
            d = {k: q[k] for k in ("id", "axis", "pos", "sign", "window")}
            if j:
                d["id"] = f"{q['id']}_{mode_tag(pol, m)}"
            if (pol, m) != (
                "te",
                0,
            ):  # default branch omitted; existing project files stay verbatim
                d["pol"], d["mode"] = pol, int(m)
            plist.append(d)
    p["ports"] = plist
    ids = [q["id"] for q in plist]
    if gauss:
        p["excitation"]["source"] = {
            **{
                k: p["excitation"]["source"][k]
                for k in ("fwidth", "cutoff", "center_from_band", "fdp")
            },
            **_gauss_source(info, stack, gauss, pick, pml, r, ports),
        }
    else:
        p["excitation"]["source"]["port"] = source if source in ids else ids[0]
    tm = T_MAX if t_max is None else float(t_max)
    if tm > 0:
        p["numerics"]["t_max"] = max(tm, float(pl["t_after"]))
    zabs = max(max(abs(L["z"][0]), abs(L["z"][1])) for L in layers)
    zin = pick["domain"]["z"][1] - pml
    fz = float(flux_z) if flux_z else round(min(zabs + 0.5, zin - 0.2), 2)
    p["monitors"]["flux_box"]["z"] = fz
    p["meta"]["notes"] = t(
        "note.scaffold_meta",
        gds=os.path.basename(gds),
        res=f"{r:g}",
        n=len(ports),
        x=str(pick["domain"]["x"]),
        y=str(pick["domain"]["y"]),
        z=str(pick["domain"]["z"]),
    )
    summary = {
        "res": r,
        "ports": pick["ports"],
        "notes": pick["notes"],
        "cells": pick["cells"],
        "steps": pick["steps"],
        "domain": pick["domain"],
        "origin": info["origin"],
        "info": info,
        "plan": pl,
    }
    return p, summary


def build_project(
    gds: str,
    root: str,
    *,
    layer: int = 1,
    datatype: int = 0,
    stack=None,
    band=None,
    res=None,
    t_after=None,
    nf=None,
    pml: float = 1.0,
    clear: float = 1.0,
    clear_z: float = 0.9,
    edge: float = 0.5,
    margin: float = 1.5,
    enabled=None,
    source: str | None = None,
    flux_z=None,
    plots=None,
    budget: float = 4e9,
    title: str | None = None,
    background=CLAD_ENTRY,
    modes=None,
    gauss=None,
    t_max=None,
) -> tuple[str, dict]:
    """Generate project.json; returns (path, summary). All values land on a legal grid.

    modes: {port id: 'TE0,TM0' or ['te0','te1']}. Each requested mode of a physical port
           becomes a schema port; the first keeps the original id, the rest are named
           `<id>_<pol><branch>` (e.g. p2_te1), splitting the S matrix by branch (Mode / PSR).
    gauss: {'side': 'x-', 'waist': um, 'center': [b, c] optional, 'tilt': [theta_b, theta_c],
           'pol': 'b'|'c'}; when given, a Gaussian beam (edge-coupler fiber) replaces the
           port-mode source. The kernel injects only along +axis, so it must sit on the
           x- / y- side. Transverse clearance auto-enlarges to beam +/- 2*w0.
    t_max: run-time cap (auto-extends to here when the field has not decayed, see runner);
           None uses T_MAX, 0 disables extension.
    """
    p, summary = spec_draft(
        gds,
        layer=layer,
        datatype=datatype,
        stack=stack,
        band=band,
        res=res,
        t_after=t_after,
        nf=nf,
        pml=pml,
        clear=clear,
        clear_z=clear_z,
        edge=edge,
        margin=margin,
        enabled=enabled,
        source=source,
        flux_z=flux_z,
        budget=budget,
        title=title or os.path.basename(os.path.normpath(root)) or "device",
        background=background,
        modes=modes,
        gauss=gauss,
        t_max=t_max,
    )
    r = summary["res"]
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "project.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    # Self-check immediately with the same grid criteria as runtime: fail at config stage
    # rather than letting all four ports exit with code 2 once running.
    from ..config import load_spec
    from . import mesh as _mesh

    why = _mesh.explain(load_spec(path), r)
    if why:
        raise errors.LfdtdError(
            "E3004",
            f"project generated at res {r:g} failed the mesh self-check: {why}",
            hint="This is a modeling bug (inconsistent grid snapping); please try another res and report it.",
            msg_key="err.E3004.selfcheck_failed",
            params={"res": f"{r:g}", "why": why},
        )
    summary.pop("info", None)
    summary.pop("plan", None)
    if plots is not None:
        summary["plots"] = list(plots)
    return path, summary


# ================================================================ templates
# Templates: generate ready-to-run projects (`init` / `demo`).
#
# Two goals:
#   1. A newcomer without their own GDS can see a curve within minutes (`--case crossing`);
#   2. With their own GDS, `--from-gds` pushes domain / ports / res to **legal** values
#      instead of making the user guess "why won't the mesh build".
TITLE = {
    "crossing": "Crossing waveguide (reference case)",
    "straight": "Straight waveguide (example)",
}


def _write_gds(path, polygons, layer=1, datatype=0):
    import gdstk

    os.makedirs(os.path.dirname(path), exist_ok=True)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    for p in polygons:
        cell.add(gdstk.Polygon(p, layer=layer, datatype=datatype))
    lib.write_gds(path)
    return path


def _disp(entry, fit="A"):
    return {"model": "dispersion", "entry": entry, "fit": fit}


def _project(title, gds_rel, res, band, t_after=100.0):
    """`lightening_fdtd.spec/1` (SimulationSpec) draft. backend/nproc/output belong to
    ExecutionConfig, not the spec."""
    f0, f1 = band
    return {
        "schema": "lightening_fdtd.spec/1",
        "meta": {"title": title, "notes": t("note.scaffold_start_meta")},
        "geometry": {
            "layout": {
                "gds": gds_rel,
                "sha256": None,
                "top": "TOP",
                "unit": 1e-6,
                "precision": 1e-9,
                "origin": [0.0, 0.0],
                "polygons": None,
            },
            "stack": {
                "background": _disp(CLAD_ENTRY),
                "z_ref": 0.0,
                "layers": [
                    {
                        "id": "si",
                        "layer": 1,
                        "datatype": 0,
                        "z": [-0.11, 0.11],
                        "role": "patterned",
                        "material": _disp(CORE_ENTRY),
                    }
                ],
            },
            "materials": {"fit_file": "builtin:palik_v1", "sha256": None},
        },
        "grid": {
            "domain": {
                "x": [-6.1, 6.1],
                "y": [-6.1, 6.1],
                "z": [-2.1, 2.1],
                "pml": {"x": 1.0, "y": 1.0, "z": 1.0},
                "auto_pad": None,
            },
            "mesh": {"kind": "uniform", "res": res, "segments": []},
        },
        "excitation": {
            "band": {"f": [f0, f1], "nf": 31, "unit": "1/um"},
            "source": {
                "port": "p1",
                "kind": "mode",
                "offset": 0.2,
                "window": {"inherit": True},
                "fwidth": 0.1,
                "cutoff": 5.0,
                "center_from_band": True,
                "fdp": True,
                "mode_procs": 1,
            },
        },
        "ports": [],
        "monitors": {"flux_box": {"enabled": True, "z": 0.6}},
        "numerics": {"t_after": t_after, "overlap_modes": False},
    }


def _win(axis, lo, hi):
    """Explicit window: own axis null, the two transverse axes (in x,y,z order) get lo/hi."""
    axes = [q for q in "xyz" if q != axis]
    w_lo = {"x": None, "y": None, "z": None}
    w_hi = {"x": None, "y": None, "z": None}
    for ax, a, b in zip(axes, lo, hi):
        w_lo[ax], w_hi[ax] = a, b
    return {"auto": False, "margin": 1.5, "lo": w_lo, "hi": w_hi}


def crossing(root, res=10):
    """Reference crossing case: two 0.5 um waveguides crossing orthogonally."""
    w, R = 0.25, 7.0
    base = [(R, -w), (R, w), (w, w)]
    poly = []
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        poly += [(c * x - s * y, s * x + c * y) for x, y in base]
    _write_gds(os.path.join(root, "layout", "x1a.gds"), [poly])
    p = _project(t("note.title_crossing"), "layout/x1a.gds", res, (1 / 1.6, 1 / 1.5))
    p["ports"] = [
        {
            "id": "p1",
            "axis": "x",
            "pos": -4.6,
            "sign": -1,
            "window": _win("x", (-1.5, -1.1), (1.5, 1.1)),
        },
        {
            "id": "p2",
            "axis": "x",
            "pos": 4.6,
            "sign": 1,
            "window": _win("x", (-1.5, -1.1), (1.5, 1.1)),
        },
        {
            "id": "p3",
            "axis": "y",
            "pos": 4.6,
            "sign": 1,
            "window": _win("y", (-1.5, -1.1), (1.5, 1.1)),
        },
        {
            "id": "p4",
            "axis": "y",
            "pos": -4.6,
            "sign": -1,
            "window": _win("y", (-1.5, -1.1), (1.5, 1.1)),
        },
    ]
    # Explicit windows keep bit-exact agreement with the reference case; auto:true would
    # derive +/-1.75 from geometry (wider, not equivalent).
    p["meta"]["notes"] = t("note.scaffold_crossing_meta")
    return _save(root, p)


def straight(root, res=10, width=0.5, half=7.0):
    """Straight waveguide: ports use auto windows, demonstrating "runs without hand-filled windows"."""
    w = width / 2
    _write_gds(
        os.path.join(root, "layout", "straight.gds"),
        [[(-half, -w), (half, -w), (half, w), (-half, w)]],
    )
    p = _project(t("note.title_straight"), "layout/straight.gds", res, (1 / 1.6, 1 / 1.5))
    p["grid"]["domain"] = {
        "x": [-6.1, 6.1],
        "y": [-3.0, 3.0],
        "z": [-2.1, 2.1],
        "pml": {"x": 1.0, "y": 1.0, "z": 1.0},
        "auto_pad": None,
    }
    p["ports"] = [
        {"id": "p1", "axis": "x", "pos": -4.6, "sign": -1, "window": {"auto": True, "margin": 1.5}},
        {"id": "p2", "axis": "x", "pos": 4.6, "sign": 1, "window": {"auto": True, "margin": 1.5}},
    ]
    p["meta"]["notes"] = t("note.scaffold_straight_meta")
    return _save(root, p)


def _save(root, p):
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "project.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(p, f, ensure_ascii=False, indent=1)
    return path


# ---------------------------------------------------------------- from GDS
def layers(gds):
    """Polygon count and bounding box per (layer, datatype) in the GDS -- so the user can
    pick the right layer."""
    import gdstk

    from .. import errors

    if not os.path.isfile(gds):
        raise errors.file_missing(gds, t("noun.gds"))
    lib = gdstk.read_gds(gds)
    tops = lib.top_level()
    cell = tops[0] if len(tops) == 1 else next((c for c in tops if c.name == "TOP"), tops[0])
    found = {}
    for p in cell.get_polygons(depth=None):
        found.setdefault((p.layer, p.datatype), []).append(p)
    rows = []
    for (ly, dt), ps in sorted(found.items()):
        xs = [pt[0] for p in ps for pt in p.points]
        ys = [pt[1] for p in ps for pt in p.points]
        rows.append(
            {
                "layer": ly,
                "datatype": dt,
                "polygons": len(ps),
                "bbox": (min(xs), max(xs), min(ys), max(ys)),
            }
        )
    return {"cell": cell.name, "layers": rows}


def scan(
    gds,
    *,
    layer=1,
    datatype=0,
    axis="x",
    axes=None,
    res_candidates=(40, 30, 20, 15, 10),
    pad=1.0,
    t_after=100.0,
):
    """Legal domain bounds, ports and cost per res (`cost` is cells*steps; times COST gives seconds).

    `axes` decides how many port groups: `('x',)` two ends (p1/p2), `('x','y')` four ends
    (p1..p4, crossing device). Returns ``{'cell', 'bbox', 'cands': [{'res', 'ex', 'ey',
    'ports', 'cost'}]}``, `cands` in `res_candidates` order (fine to coarse). No file write.
    """
    axes = tuple(axes or (axis,))
    import gdstk

    from .. import errors

    if not os.path.isfile(gds):
        raise errors.file_missing(gds, t("noun.gds"))
    lib = gdstk.read_gds(gds)
    tops = lib.top_level()
    cell = tops[0] if len(tops) == 1 else next((c for c in tops if c.name == "TOP"), tops[0])
    polys = cell.get_polygons(layer=layer, datatype=datatype, depth=None)
    if not polys:
        raise errors.layer_empty(layer, datatype)
    xs = [pt[0] for p in polys for pt in p.points]
    ys = [pt[1] for p in polys for pt in p.points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    cands = []
    for r in res_candidates:
        h = 1.0 / r
        for extra in (pad, pad + 0.5, pad + 1.0, pad + 2.0):
            # Round domain bounds outward to integer multiples of h (origin at device center).
            ex = np.ceil((max(cx - x1, x1 - cx) + extra) / h) * h
            ey = np.ceil((max(cy - y0, y1 - cy) + extra) / h) * h
            ex = max(ex, 0.5 * (x1 - x0) + extra)
            ey = max(ey, 0.5 * (y1 - y0) + extra)
            ports, ok = [], True
            for ax in axes:
                lo, hi = (x0, x1) if ax == "x" else (y0, y1)
                half = ex if ax == "x" else ey
                for sign in (-1, 1):
                    pos0 = (lo + 0.5) if sign < 0 else (hi - 0.5)
                    k = round((pos0 - (-half)) / h)
                    pos = -half + k * h
                    if not (-half < pos < half):
                        ok = False
                        break
                    ports.append(
                        {
                            "id": f"p{len(ports) + 1}",
                            "axis": ax,
                            "pos": pos,
                            "sign": sign,
                            "window": {"auto": True, "margin": 1.5},
                        }
                    )
                if not ok:
                    break
            if not ok:
                continue
            # Cost ~ cells * steps (dt=0.5/res -> steps ~ 400*res for t_end ~ 200).
            cells = (2 * ex / h + 1) * (2 * ey / h + 1) * (4.2 / h + 1)
            steps = (2 * t_after) / (0.5 * h)
            cands.append(
                {"res": r, "ex": ex, "ey": ey, "ports": ports, "cost": float(cells * steps)}
            )
            break
    return {"cell": cell.name, "bbox": (x0, x1, y0, y1), "cands": cands}


def from_gds(
    gds,
    root,
    *,
    layer=1,
    datatype=0,
    z=(-0.11, 0.11),
    material=CORE_ENTRY,
    band=(1 / 1.6, 1 / 1.5),
    axis="x",
    axes=None,
    res_candidates=(40, 30, 20, 15, 10),
    pad=1.0,
    t_after=100.0,
    budget=4e9,
    res=None,
):
    """Scan res and domain bounds to give a starting point that is **necessarily legal**
    and **runs within half an hour**.

    `budget` is a cells*steps cap (4e9 ~ 40 min single-process CPU at 3.5e-8 s/(cell*step)).
    By default pick the **finest res within budget**; if all exceed it, take the cheapest
    and write the estimated time into `meta.notes`. Given `res`, use only that one (it must
    appear among `scan()`'s candidates, otherwise error rather than force-fit).
    """
    from .. import errors

    s = scan(
        gds,
        layer=layer,
        datatype=datatype,
        axis=axis,
        axes=axes,
        res_candidates=res_candidates,
        pad=pad,
        t_after=t_after,
    )
    if not s["cands"]:
        raise errors.LfdtdError(
            "E3004",
            "no legal res/domain bounds found for this layout",
            hint="Widen res_candidates, or specify the domain manually.",
            msg_key="err.E3004.scan_no_legal",
        )
    if res is not None:
        pick = next((c for c in s["cands"] if abs(c["res"] - res) < 1e-9), None)
        if pick is None:
            raise errors.LfdtdError(
                "E3003",
                f"res {res:g} is not usable on this geometry",
                hint="Available candidates: " + ", ".join(f"{c['res']:g}" for c in s["cands"]),
                msg_key="err.E3003.res_not_candidate",
                params={"res": f"{res:g}", "legal": ", ".join(f"{c['res']:g}" for c in s["cands"])},
            )
    else:
        # Finest within budget; if all exceed it, take the cheapest.
        fit = [c for c in s["cands"] if c["cost"] <= budget]
        pick = fit[0] if fit else min(s["cands"], key=lambda c: c["cost"])
    r, ex, ey, ports, cost = pick["res"], pick["ex"], pick["ey"], pick["ports"], pick["cost"]
    p = _project(os.path.basename(root) or "my device", os.path.abspath(gds), r, band, t_after)
    p["geometry"]["layout"]["top"] = s["cell"]
    p["geometry"]["stack"]["layers"][0]["material"] = _disp(material)
    p["geometry"]["stack"]["layers"][0]["z"] = [z[0], z[1]]
    p["grid"]["domain"] = {
        "x": [-ex, ex],
        "y": [-ey, ey],
        "z": [-2.1, 2.1],
        "pml": {"x": 1.0, "y": 1.0, "z": 1.0},
        "auto_pad": None,
    }
    p["grid"]["mesh"]["res"] = float(r)
    p["ports"] = ports
    p["meta"]["notes"] = t(
        "note.scaffold_from_gds_meta",
        gds=os.path.basename(gds),
        layer=layer,
        datatype=datatype,
        res=r,
        ex=f"{ex:g}",
        ey=f"{ey:g}",
        minutes=f"{cost * 3.5e-8 / 60:.0f}",
    )
    return _save(root, p)
