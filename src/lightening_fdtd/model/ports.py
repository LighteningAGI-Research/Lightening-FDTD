r"""Ports: window derivation (auto / inherit / explicit), cyclic-axis conversion,
S rules, and three hard validations.

  * Windows are stored by x/y/z name; the cyclic order `(b, c)` appears only in
    `win_index()`.
  * `auto` follows six rules (slice the cross-section, n_max, lambda_min, max of
    margin, z spans the inner region, clip to the inner region).
  * Source-plane position = `pos + sign*offset`; `offset>0` points into the device.
  * S rules are derived from the port sign, never written by the user.
  * The three hard checks raise before the run instead of "warn and run anyway".
"""

from __future__ import annotations

import numpy as np

from .. import errors, materials

# Geometry primitives live in the env-free worker leaf so spawned mode
# workers can resample reference fields without importing the model layer.
from ..engine._kernels._mode_worker import _BC, AXES, Geom
from ..i18n import t
from . import mesh as M


# ---------------------------------------------------------------- geometry cross-section
def _slice_spans(prism, axis: int, at: float) -> dict[int, tuple[float, float]]:
    """Intersection of a polygon with the plane axis=at, as spans on each transverse
    axis. Returns {} when there is no intersection."""
    v = np.asarray(prism.verts, float)
    if axis == 0:
        ys = prism._section(at)
        if not ys:
            for eps in (1e-12, -1e-12):  # plane passes exactly through a vertex
                ys = prism._section(at + eps)
                if ys:
                    break
        return {1: (min(ys), max(ys))} if ys else {}
    if axis == 1:
        w = v[:, ::-1]  # (x,y) -> (y,x)
        ys = []
        for (x1, y1), (x2, y2) in zip(w, np.roll(w, -1, axis=0)):
            if (x1 - at) * (x2 - at) < 0:
                ys.append(y1 + (at - x1) * (y2 - y1) / (x2 - x1))
        return {0: (min(ys), max(ys))} if ys else {}
    # z axis: the Prism is extruded along z, so the cross-section is the whole polygon
    if prism.z0 <= at < prism.z1:
        return {
            0: (float(v[:, 0].min()), float(v[:, 0].max())),
            1: (float(v[:, 1].min()), float(v[:, 1].max())),
        }
    return {}


def _slice(proj, shapes, axis: int, at: float) -> dict:
    """Patterned polygons actually intersecting this slice: {layer_id: {axis_name: (lo,hi), material}}.

    Axis names are 'x'/'y'/'z' (not indices): windows are stored by axis name, so this
    is unified here to spare callers a second rename.
    """
    out = {}
    for L, pr in _layer_prisms(proj, shapes):
        spans: dict[str, tuple[float, float]] = {}
        for p in pr:
            for k, (lo, hi) in _slice_spans(p, axis, at).items():
                ak = AXES[k]
                if ak in spans:
                    spans[ak] = (min(spans[ak][0], lo), max(spans[ak][1], hi))
                else:
                    spans[ak] = (lo, hi)
        if spans:
            out[L.id] = dict(spans=spans, material=L.material)
    return out


def _layer_prisms(proj, shapes):
    """Group by layer (build's return order matches the stack order)."""
    idx = 0
    for L in proj.stack.layers:
        n = 0
        # Per-layer Prism count comes from build's report.
        n = next(
            (r.n_out for r in shapes.reports if (r.layer, r.datatype) == (L.layer, L.datatype)), 0
        )
        yield L, shapes.prisms[idx : idx + n]
        idx += n


# ---------------------------------------------------------------- windows
def _snap(lines: np.ndarray, v: float, up: bool) -> float:
    """Snap to a grid line: `up=True` takes the nearest line >= v, otherwise <= v
    (snap outward).

    Auto windows are derived from geometry and almost never land exactly on a grid
    line; `plane_data` requires window endpoints to be node indices, so snapping is
    mandatory. Outward rather than nearest keeps the window "widen only, never shrink"
    -- shrinking would cut the waveguide edge out of the window and the mode solver
    would immediately return a decaying mode.
    """
    i = int(np.searchsorted(lines, v, side="left" if up else "right"))
    if up:
        return float(lines[min(i, len(lines) - 1)])
    return float(lines[max(i - 1, 0)])


def _snap_inside(lines: np.ndarray, lim: float, up: bool) -> float:
    """Clip into the inner region: take the nearest grid line inside the inner boundary."""
    if up:
        return float(lines[min(int(np.searchsorted(lines, lim, side="left")), len(lines) - 1)])
    return float(lines[max(int(np.searchsorted(lines, lim, side="right")) - 1, 0)])


def auto_window(proj, shapes, port, mesh, fits, dt, warn) -> tuple[dict, dict, dict]:
    """The six auto-window rules. Returns (lo, hi, diagnostics)."""
    a = AXES.index(port.axis)
    b, c = _BC[a]
    sl = _slice(proj, shapes, a, port.pos)
    if not sl:
        raise errors.LfdtdError(
            "E5007",
            f"port {port.id} cross-section intersects no patterned layer",
            hint="Is the port placed in empty space? Check pos and the GDS coordinates "
            "(layout.origin is added to the GDS).",
            msg_key="err.E5007.empty_slice",
            params={"pid": port.id},
        )
    fmin, fmax = float(proj.band.f[0]), float(proj.band.f[1])
    fmid = 0.5 * (fmin + fmax)
    lam_min = 1.0 / fmax

    # n_max: max |n| over the materials on this slice (including background) at three frequencies
    mats = [L["material"] for L in sl.values()] + [proj.stack.background]
    nmax = 0.0
    for m in mats:
        eps = [materials.eps_at(fits, m, f, dt=dt) for f in (fmin, fmid, fmax)]
        nmax = max(nmax, max(float(np.sqrt(abs(e))) for e in eps))

    margin = max(float(port.window.margin), 3.0 * lam_min / nmax)
    diag = {"n_max": nmax, "lam_min": lam_min, "margin_used": margin, "slices": sl}

    lo, hi = {}, {}
    inner = _inner(proj)
    for ax in AXES:
        if ax == port.axis:
            lo[ax] = hi[ax] = None
            continue
        if ax == "z":
            L = mesh.lines[2]
            lo[ax] = _snap_inside(L, inner[2][0], up=True)  # rule 5: z spans the whole inner region
            hi[ax] = _snap_inside(L, inner[2][1], up=False)
            continue
        spans = list(sl.values())
        lo_raw = min(s["spans"][ax][0] for s in spans) - margin
        hi_raw = max(s["spans"][ax][1] for s in spans) + margin
        ia = AXES.index(ax)
        L = mesh.lines[ia]
        lo[ax] = _snap(L, lo_raw, up=False)  # snap outward, widen only
        hi[ax] = _snap(L, hi_raw, up=True)
        # rule 6: clip to the inner region and warn
        if lo[ax] < inner[ia][0] or hi[ax] > inner[ia][1]:
            warn(
                t(
                    "note.auto_window_clipped",
                    pid=port.id,
                    axis=ax,
                    lo=f"{inner[ia][0]:g}",
                    hi=f"{inner[ia][1]:g}",
                    margin=f"{margin:.3g}",
                )
            )
            lo[ax] = _snap_inside(L, inner[ia][0], up=True)
            hi[ax] = _snap_inside(L, inner[ia][1], up=False)
    return lo, hi, diag


def _inner(proj):
    d = proj.domain
    return [(d[a][0] + float(d.pml.get(a, 0.0)), d[a][1] - float(d.pml.get(a, 0.0))) for a in AXES]


def explicit_window(proj, port, warn) -> tuple[dict, dict]:
    lo = {ax: (None if ax == port.axis else float(port.window.lo[ax])) for ax in AXES}
    hi = {ax: (None if ax == port.axis else float(port.window.hi[ax])) for ax in AXES}
    inner = _inner(proj)
    for ax in AXES:
        if ax == port.axis:
            continue
        i = AXES.index(ax)
        if lo[ax] < inner[i][0] - 1e-12 or hi[ax] > inner[i][1] + 1e-12:
            raise errors.window_into_pml(port.id, ax, lo[ax], hi[ax], inner[i])
        if not lo[ax] < hi[ax]:
            raise errors.LfdtdError(
                "E5001",
                f"port {port.id} {ax} window has lo>=hi: [{lo[ax]:g}, {hi[ax]:g}]",
                hint="The window must be a physical interval; the two components on the "
                "port's own axis must be null.",
                msg_key="err.E5001.window_lo_hi",
                params={"pid": port.id, "axis": ax, "lo": f"{lo[ax]:g}", "hi": f"{hi[ax]:g}"},
            )
    return lo, hi


def build_geom(proj, shapes, mesh, fits, dt, warn) -> dict[str, Geom]:
    out = {}
    for p in proj.ports:
        if p.window.auto:
            lo, hi, diag = auto_window(proj, shapes, p, mesh, fits, dt, warn)
            auto = True
        else:
            lo, hi = explicit_window(proj, p, warn)
            lo, hi = _snap_explicit(proj, mesh, p.axis, lo, hi, p.id, warn)
            diag, auto = {}, False
        a = AXES.index(p.axis)
        g = Geom(
            p.id,
            p.axis,
            a,
            k=int(np.argmin(np.abs(mesh.lines[a] - p.pos))),
            sign=int(p.sign),
            lo=lo,
            hi=hi,
            win=(0, 0, 0, 0),
            auto=auto,
            pol=p.pol,
            mode=int(p.mode),
            bend_radius=p.bend_radius,
            bend_center=float(p.bend_center),
            ref=p.ref,
        )
        g.win = win_index(mesh.lines, g)
        out[p.id] = g
        if diag and warn:
            warn(
                t(
                    "note.auto_window_diag",
                    pid=p.id,
                    nmax=f"{diag['n_max']:.3f}",
                    lam=f"{diag['lam_min']:.3f}",
                    margin=f"{diag['margin_used']:.3f}",
                )
            )
    return out


def _snap_explicit(proj, mesh, axis, lo, hi, what, warn):
    """mesh.kind="lines": explicit windows may not fall on the non-uniform grid lines;
    snap outward (clamped inside the inner region). Uniform / segments meshes are
    returned unchanged (bit-identical)."""
    if getattr(proj.mesh, "kind", "uniform") != "lines":
        return lo, hi
    inner = _inner(proj)
    lo, hi = dict(lo), dict(hi)
    moved = []
    for ax in AXES:
        if ax == axis:
            continue
        i = AXES.index(ax)
        L = mesh.lines[i]
        a = max(_snap(L, lo[ax], up=False), _snap_inside(L, inner[i][0], up=True))
        b = min(_snap(L, hi[ax], up=True), _snap_inside(L, inner[i][1], up=False))
        if abs(a - lo[ax]) > 1e-12 or abs(b - hi[ax]) > 1e-12:
            moved.append(f"{ax} [{lo[ax]:g},{hi[ax]:g}]→[{a:.6g},{b:.6g}]")
        lo[ax], hi[ax] = a, b
    if moved and warn:
        warn(t("note.explicit_window_snapped", what=what, moved="; ".join(moved)))
    return lo, hi


def win_index(lines, g: Geom) -> tuple[int, int, int, int]:
    """Physical window -> (lo_b, hi_b, lo_c, hi_c) indices (cyclic order appears only here)."""
    b, c = g.b, g.c
    return (
        M.nearest(lines[b], float(g.lo[AXES[b]])),
        M.nearest(lines[b], float(g.hi[AXES[b]])),
        M.nearest(lines[c], float(g.lo[AXES[c]])),
        M.nearest(lines[c], float(g.hi[AXES[c]])),
    )


# ---------------------------------------------------------------- reference field (ref)
def ref_chain(port_id: str, by_id: dict) -> str:
    """Description of the reference-field chain (enters the mode cache key): p2 ref=p1,
    p1 ref=None -> 'p1:te:0:...|'.

    Only parameters that affect the reference field content (id, pol, mode, bend, window);
    the geometry itself is already covered by the prism/mesh hash in the cache key.
    """
    q = by_id[port_id]
    if q.ref is None:
        return ""
    r = by_id[q.ref]
    w = r.window
    wtxt = repr((w.auto, w.margin, sorted((w.lo or {}).items()), sorted((w.hi or {}).items())))
    return f"{r.id}:{r.pol}:{int(r.mode)}:{r.bend_radius}:{r.bend_center}:{wtxt}|" + ref_chain(
        r.id, by_id
    )


def ref_order(ports) -> list:
    """Sort by ref dependency (reference ports solved first); cycles are already rejected
    by the front-end schema, this is only defensive."""
    by_id = {q.id: q for q in ports}
    out, state = [], {}

    def visit(q):
        s = state.get(q.id)
        if s == 2:
            return
        if s == 1:
            raise ValueError(t("note.ref_cycle", pid=q.id))
        state[q.id] = 1
        if q.ref is not None:
            visit(by_id[q.ref])
        state[q.id] = 2
        out.append(q)

    for q in ports:
        visit(q)
    return out


# ---------------------------------------------------------------- source and S
def source_pos(proj) -> float:
    p = next(q for q in proj.ports if q.id == proj.source.port)
    return float(p.pos) + float(p.sign) * float(proj.source.offset)


def source_geom(proj, geoms, mesh, shapes, fits, dt, warn, port_id: str | None = None) -> Geom:
    """Source plane = the source port position shifted by offset; window inherit / auto /
    explicit.

    `port_id` is for `run --ports p2`: each injected port has its own source-plane geometry.
    """
    src = proj.source
    pid = port_id or src.port
    sp = next(p for p in proj.ports if p.id == pid)
    base = geoms[pid]
    pos = float(sp.pos) + float(sp.sign) * float(src.offset)
    w = src.window
    if w.inherit:
        lo, hi = dict(base.lo), dict(base.hi)
    elif w.auto:
        fake = type(sp)(
            **{**sp.model_dump(), "pos": pos, "window": {"auto": True, "margin": w.margin}}
        )
        lo, hi, _ = auto_window(proj, shapes, fake, mesh, fits, dt, warn)
    else:
        lo = {ax: (None if ax == sp.axis else float(w.lo[ax])) for ax in AXES}
        hi = {ax: (None if ax == sp.axis else float(w.hi[ax])) for ax in AXES}
        inner = _inner(proj)
        for ax in AXES:
            if ax != sp.axis and (
                lo[ax] < inner[AXES.index(ax)][0] or hi[ax] > inner[AXES.index(ax)][1]
            ):
                raise errors.window_into_pml(
                    t("note.source_plane"), ax, lo[ax], hi[ax], inner[AXES.index(ax)]
                )
        lo, hi = _snap_explicit(proj, mesh, sp.axis, lo, hi, t("note.source_plane"), warn)
    a = AXES.index(sp.axis)
    g = Geom(
        "__src__",
        sp.axis,
        a,
        k=int(np.argmin(np.abs(mesh.lines[a] - pos))),
        sign=int(sp.sign),
        lo=lo,
        hi=hi,
        win=(0, 0, 0, 0),
        auto=bool(w.auto),
        pol=sp.pol,
        mode=int(sp.mode),
        bend_radius=sp.bend_radius,
        bend_center=float(sp.bend_center),
        ref=sp.ref,
    )
    g.win = win_index(mesh.lines, g)
    return g


def s_rule(ports) -> dict[str, tuple[str, str]]:
    """{id: (incident key, outgoing key)}; key in {'ap','am'}, derived from the port sign."""
    r = {}
    for p in ports:
        s = int(p.sign)
        r[p.id] = ("am" if s > 0 else "ap", "ap" if s > 0 else "am")
    return r


def s_key(out_id: str, in_id: str) -> str:
    """S key name: p1..pN keep the S21 style; other ids use S[out<-in] (unambiguous)."""
    import re

    m1, m2 = re.fullmatch(r"p(\d+)", out_id), re.fullmatch(r"p(\d+)", in_id)
    if m1 and m2:
        return f"S{m1.group(1)}{m2.group(1)}"
    return f"S[{out_id}<-{in_id}]"


# ---------------------------------------------------------------- hard validation
def validate(
    proj, mesh, geoms, src_geom, shapes, fits, dt, warn, deep: bool = True, gauss=None, cfg=None
) -> list[str]:
    """Checks 1/2/3 plus a multi-mode hint, graded as:

      1. cross-section varies > 1% within +/-lambda_min  -> **error** (uniform-mesh premise fails)
      2. port inside PML                                 -> **error**; distance to inner boundary
                                                            < 0.5*lambda_min -> **warning**
      3. source plane in PML / on a boundary node        -> **error**; distance to nearest port
                                                            < 1.5 um -> **warning**

    Making 2/3 hard errors would reject the bundled reference case (its ports sit exactly
    0.5 um from the inner boundary), and ports are only monitors, not injectors -- so these
    warn with numbers instead of refusing to run.
    """
    notes = []
    fmax = float(proj.band.f[1])
    lam_min = 1.0 / fmax
    inner = _inner(proj)
    for p in proj.ports:
        g = geoms[p.id]
        i = g.a
        dist = min(float(p.pos) - inner[i][0], inner[i][1] - float(p.pos))
        if dist <= 0:
            raise errors.port_in_pml(p.id, float(p.pos), inner[i])
        if dist < 0.5 * lam_min:
            notes.append(
                t(
                    "note.port_near_boundary",
                    pid=p.id,
                    dist=f"{dist:.3g}",
                    half=f"{0.5 * lam_min:.3g}",
                )
            )
        if p.axis != "z":
            rel, span = _uniformity(proj, shapes, p)
            if rel > 0.01:
                raise errors.slice_not_uniform(p.id, rel, 0.01, span)
            notes.append(t("note.port_uniformity", pid=p.id, span=f"{span:.3g}", rel=f"{rel:.2%}"))

    # Source plane: first the two "definitely wrong" checks, then distance warnings.
    if gauss is not None:
        # kind="gaussian": position is snapped to a grid line by prepare and passed in (gauss['pos'])
        src = proj.source
        i0 = AXES.index(src.axis)
        spos = float(gauss["pos"])
        if not (inner[i0][0] < spos < inner[i0][1]):
            raise errors.source_in_pml("gaussian", spos, inner[i0])
        lines = mesh.lines[i0]
        if not (1 <= int(np.argmin(np.abs(lines - spos))) <= lines.size - 2):
            raise errors.source_in_pml("gaussian", spos, (float(lines[1]), float(lines[-2])))
        same_axis = [q for q in proj.ports if q.axis == src.axis]
        if same_axis:
            near = min(same_axis, key=lambda q: abs(spos - q.pos))
            d = abs(spos - near.pos)
            if d < 1.5:
                notes.append(t("note.gauss_near_port", pid=near.id, dist=f"{d:.3g}"))
        return notes
    sp = next(q for q in proj.ports if q.id == proj.source.port)
    spos = source_pos(proj)
    i0 = AXES.index(sp.axis)
    if not (inner[i0][0] < spos < inner[i0][1]):
        raise errors.source_in_pml(sp.id, spos, inner[i0])
    lines = mesh.lines[i0]
    if not (1 <= src_geom.k <= lines.size - 2):
        raise errors.source_in_pml(sp.id, spos, (float(lines[1]), float(lines[-2])))
    same_axis = [q for q in proj.ports if q.axis == sp.axis]
    if same_axis:
        near = min(same_axis, key=lambda q: abs(spos - q.pos))
        d = abs(spos - near.pos)
        if d < 1.5:
            notes.append(t("note.source_near_port", pid=near.id, dist=f"{d:.3g}"))
    # 4. multi-mode hint (estimate, not an error); skipped when deep=False (one mode solve, ~1-4 s)
    if deep:
        try:
            from ..config import KernelConfig
            from ..engine._kernels import modes3d as MM

            cfg = cfg if cfg is not None else KernelConfig()
            # Pole-interface anchoring: the validation-stage mode solve also uses the source
            # center frequency as the anchor (the same value as in build).
            if cfg.pole_avg == "anchor" and cfg.pole_fc is None:
                cfg = cfg.model_copy(
                    update={"pole_fc": float(0.5 * (float(proj.band.f[0]) + float(proj.band.f[1])))}
                )
            sg = geoms[proj.source.port]
            pd = MM.plane_data(
                mesh.lines,
                shapes.prisms,
                _eps_bg(proj, fits),
                "subpixel",
                sg.a,
                sg.k,
                sg.win,
                dt,
                bg_poles=_poles_bg(proj, fits),
                bend_radius=sg.bend_radius,
                bend_center=sg.bend_center,
                cfg=cfg,
            )
            fmax_ = float(proj.band.f[1])
            m = MM.solve_mode(pd, fmax_, discrete=True, mode=sg.mode, pol=sg.pol)
            # kap_all is the discrete eigenvalue kappa; it must be converted to physical neff
            # via the arcsin relation in modes3d._finish. Using kappa/(2*pi*f) directly would
            # underestimate neff by a few percent (~6% at da=0.1).
            kap = np.real(np.asarray(m["kap_all"]))
            kap = kap[kap > 0]
            neffs = (
                (2.0 / pd["da"])
                * np.arcsin(np.clip(kap * pd["da"] / 2, -1, 1))
                / (2 * np.pi * fmax_)
            )
            guided = [float(x) for x in neffs if x < 2.0 / (pd["da"] * 2 * np.pi * fmax_)]
            if len(guided) > 1:
                shown = ", ".join(f"{x:.3f}" for x in guided[:6])
                notes.append(
                    t(
                        "note.multi_mode",
                        pid=sg.id,
                        n=len(guided),
                        neffs=shown,
                        pol=sg.pol,
                        mode=sg.mode,
                        neff=f"{m['neff']:.3f}",
                    )
                )
        except errors.LfdtdError:
            raise
        except Exception as exc:  # mode solve failure = wrong window
            raise errors.LfdtdError(
                "E5006",
                f"port {proj.source.port} mode solve failed: {exc}",
                hint="Usually the window is too narrow (structure exits the window) or the "
                "cross-section is not a uniform waveguide. Try increasing window.margin or "
                "check the port position; if you changed mode/pol, first confirm the "
                'fundamental solves with mode=0, pol="te".',
                msg_key="err.E5006.mode_solve_failed",
                params={"pid": proj.source.port, "error": str(exc)},
            ) from exc
    return notes


def _uniformity(proj, shapes, p):
    """Sample cross-section coverage along the port axis within +/-lambda_min; returns
    (max relative variation, sampling span).

    Three planes are sampled (pos-lambda, pos, pos+lambda); each takes the material spans
    actually intersecting that slice. Note `_slice_spans` keys are "the transverse axis being
    cut": an x port yields a y span, a y port an x span, a z port both -- so union by key here,
    do not hard-code the first component of `_BC`.
    """
    lam = 1.0 / float(proj.band.f[1])
    inner = _inner(proj)
    a = AXES.index(p.axis)
    lo = max(inner[a][0] + 1e-12, p.pos - lam)
    hi = min(inner[a][1] - 1e-12, p.pos + lam)
    ts = [lo, 0.5 * (lo + hi), hi]
    cov = []
    for t_ in ts:
        sl = _slice(proj, shapes, a, t_)
        spans = {}
        for s in sl.values():
            for k, (l0, h0) in s["spans"].items():
                spans[k] = (min(spans[k][0], l0), max(spans[k][1], h0)) if k in spans else (l0, h0)
        if not spans:
            continue
        cut = next(iter(spans))  # the transverse axis being cut (only one)
        cov.append(spans[cut][1] - spans[cut][0])
    if len(cov) < 2:
        return 0.0, (hi - lo) / 2
    return float(max(cov) - min(cov)) / max(1e-12, max(cov)), (hi - lo) / 2


def _eps_bg(proj, fits):
    return materials.resolve(proj.stack.background, fits, proj.fit_source)[0]


def _poles_bg(proj, fits):
    return materials.resolve(proj.stack.background, fits, proj.fit_source)[1]


def _nmax_of(proj, fits, dt):
    fmax = float(proj.band.f[1])
    return float(np.sqrt(abs(materials.eps_at(fits, proj.stack.background, fmax, dt=dt))))


# ---------------------------------------------------------------- flux box
def box_faces(proj, warn) -> list[dict]:
    """The six faces of the closed flux box.

    B on a face = the outermost port position on that axis; taken per axis (B_x, B_y).
    When an axis has no ports, fall back to that axis's inner half-width, so the box
    stays closed (e.g. a straight waveguide with only x ports gets B_y = inner half-width).
    """
    mb = proj.monitors.flux_box
    if not mb.enabled:
        return []
    inner = _inner(proj)

    def B_of(ax):
        vals = [abs(float(p.pos)) for p in proj.ports if p.axis == ax]
        if vals:
            return max(vals)
        lo, hi = inner[AXES.index(ax)]
        return 0.5 * (hi - lo)

    Bx, By = B_of("x"), B_of("y")
    Z = float(mb.z)
    if Z >= inner[2][1] or -Z <= inner[2][0]:
        raise errors.LfdtdError(
            "E5001",
            f"flux_box.z={Z:g} is outside the inner region z in [{inner[2][0]:g},{inner[2][1]:g}]",
            hint="The top and bottom faces of the box must be inside the inner region, "
            "otherwise the tally includes PML loss.",
            msg_key="err.E5001.flux_box_z",
            params={"z": f"{Z:g}", "lo": f"{inner[2][0]:g}", "hi": f"{inner[2][1]:g}"},
        )
    faces = [
        ("bxm", "x", -Bx, {"y": (-By, By), "z": (-Z, Z)}),
        ("bxp", "x", +Bx, {"y": (-By, By), "z": (-Z, Z)}),
        ("bym", "y", -By, {"z": (-Z, Z), "x": (-Bx, Bx)}),
        ("byp", "y", +By, {"z": (-Z, Z), "x": (-Bx, Bx)}),
        ("bzm", "z", -Z, {"x": (-Bx, Bx), "y": (-By, By)}),
        ("bzp", "z", +Z, {"x": (-Bx, Bx), "y": (-By, By)}),
    ]
    for _, ax, pos, _span in faces:
        i = AXES.index(ax)
        lim = inner[i]
        if not (lim[0] - 1e-12 <= pos <= lim[1] + 1e-12):
            raise errors.LfdtdError(
                "E5001",
                f"flux box face {ax}={pos:g} lies in PML (inner region [{lim[0]:g},{lim[1]:g}])",
                hint="The whole box must be inside the inner region: B is set by the outermost "
                "port positions; move ports inward or enlarge the domain.",
                msg_key="err.E5001.box_face_pml",
                params={"axis": ax, "pos": f"{pos:g}", "lo": f"{lim[0]:g}", "hi": f"{lim[1]:g}"},
            )
    return [
        dict(name=n, axis=ax, pos=pos, lo=span, sign=-1 if n.endswith("m") else 1)
        for n, ax, pos, span in faces
    ]
