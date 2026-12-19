"""Unified read-only physics pre-check for a SimulationSpec.

Cross-field semantic checks reported all at once; any problem raises
``errors.schema_bad(problems)`` (z-overlap raises ``errors.z_overlap`` on its
own). This only answers "is the spec written correctly" — checks that need a
built mesh (ports on grid lines, windows into PML, uniform cross-sections) live
in ``model.mesh`` / ``model.ports``. ``legal_res(spec)`` delegates to
``model.mesh.legal_res`` to invert the geometry for usable resolutions.

Problem strings render through the i18n ``val.*`` catalog in the active locale.
Does not import engine.runner / engine.executor / engine.comm.
"""

from __future__ import annotations

import math

from .. import errors
from ..config import AUTO_SHUTOFF_ON, AXES, SimulationSpec
from ..i18n import t
from . import mesh as _mesh


def validate_spec(spec: SimulationSpec) -> list[str]:
    """Cross-field checks; reports every problem at once instead of one at a time.

    Returns the problem list ([] when fully legal); raises
    ``errors.schema_bad(problems)`` when any problem exists.
    """
    bad: list[str] = []

    if spec.schema_ != "lightening_fdtd.spec/1":
        bad.append(t("val.schema", actual=spec.schema_))

    ids = [q.id for q in spec.ports]
    if len(set(ids)) != len(ids):
        bad.append(t("val.port_id_dup", ids=ids))
    for q in spec.ports:
        lo, hi = spec.domain[q.axis]
        if not (lo < q.pos < hi):
            bad.append(
                t(
                    "val.port_pos_outside",
                    pid=q.id,
                    pos=f"{q.pos:g}",
                    axis=q.axis,
                    lo=f"{lo:g}",
                    hi=f"{hi:g}",
                )
            )
        if q.bend_radius is not None:
            R = float(q.bend_radius)
            if not (R > 0 and math.isfinite(R)):
                bad.append(t("val.bend_radius", pid=q.id, value=repr(q.bend_radius)))
            elif not math.isfinite(float(q.bend_center)):
                bad.append(t("val.bend_center", pid=q.id))
        if q.ref is not None:
            if q.ref not in ids:
                bad.append(t("val.ref_unknown", pid=q.id, ref=q.ref, ids=", ".join(ids)))
            elif q.ref == q.id:
                bad.append(t("val.ref_self", pid=q.id))
            else:
                r = next(x for x in spec.ports if x.id == q.ref)
                if r.axis != q.axis:
                    bad.append(t("val.ref_axis", pid=q.id, axis=q.axis, ref=q.ref, ref_axis=r.axis))
        w = q.window
        if not w.auto:
            if w.lo is None or w.hi is None:
                bad.append(t("val.window_missing_bounds", pid=q.id))
            else:
                for side, d in (("lo", w.lo), ("hi", w.hi)):
                    for ax in AXES:
                        if ax == q.axis:
                            if d.get(ax) is not None:
                                bad.append(t("val.window_own_axis", pid=q.id, side=side, ax=ax))
                        elif ax not in d or d[ax] is None:
                            bad.append(
                                t("val.window_missing_component", pid=q.id, side=side, ax=ax)
                            )

    # ref chains must be acyclic (solve order follows the chain; a cycle would
    # loop forever before the run even starts)
    for q in spec.ports:
        seen, cur, chain = {q.id}, q.ref, [q.id]
        while cur is not None and cur in ids:
            chain.append(cur)
            if cur in seen:
                bad.append(t("val.ref_cycle", chain=" -> ".join(chain)))
                break
            seen.add(cur)
            cur = next(x for x in spec.ports if x.id == cur).ref

    src = spec.source
    if src.kind == "mode":
        if src.port is None:
            bad.append(t("val.mode_port_required"))
        elif src.port not in ids:
            bad.append(t("val.mode_port_unknown", port=src.port, ids=", ".join(ids)))
        if src.offset <= 0:
            bad.append(t("val.source_offset"))
        if src.mode_procs < 1:
            bad.append(t("val.mode_procs_min"))
        for name in ("axis", "pos", "waist"):
            if getattr(src, name) is not None:
                bad.append(t("val.mode_field_gaussian_only", name=name))
    else:
        if src.port is not None:
            bad.append(t("val.gauss_no_port"))
        for name in ("axis", "pos", "waist"):
            if getattr(src, name) is None:
                bad.append(t("val.gauss_missing", name=name))
        if src.waist is not None and not (src.waist > 0):
            bad.append(t("val.gauss_waist", value=repr(src.waist)))
        if src.amplitude <= 0:
            bad.append(t("val.gauss_amplitude"))
        if src.mode_procs != 1:
            bad.append(t("val.gauss_mode_procs"))
        if src.axis is not None:
            lo, hi = spec.domain[src.axis]
            if src.pos is None:
                pass
            elif not (lo < src.pos < hi):
                bad.append(
                    t(
                        "val.gauss_pos_outside",
                        pos=f"{src.pos:g}",
                        axis=src.axis,
                        lo=f"{lo:g}",
                        hi=f"{hi:g}",
                    )
                )
            bi, ci = (AXES.index(src.axis) + 1) % 3, (AXES.index(src.axis) + 2) % 3
            for j, (nm, val) in enumerate(zip((AXES[bi], AXES[ci]), src.center)):
                blo, bhi = spec.domain[nm]
                if not (blo < val < bhi):
                    bad.append(
                        t(
                            "val.gauss_center_outside",
                            j=j,
                            value=f"{val:g}",
                            axis=nm,
                            lo=f"{blo:g}",
                            hi=f"{bhi:g}",
                        )
                    )
            sb, sc = (math.sin(math.radians(t_)) for t_ in src.tilt)
            if sb**2 + sc**2 >= 1.0 or max(abs(math.radians(t_)) for t_ in src.tilt) >= math.pi / 2:
                bad.append(t("val.gauss_tilt", tilt=src.tilt))

    if spec.band.f[0] >= spec.band.f[1]:
        bad.append(t("val.band_order", f=spec.band.f))
    if min(spec.band.f) <= 0:
        bad.append(t("val.band_positive"))

    if spec.mesh.res <= 0:
        bad.append(t("val.res_positive"))
    if spec.mesh.kind == "lines":
        if not spec.mesh.lines_file:
            bad.append(t("val.lines_file_required"))
        if spec.mesh.segments:
            bad.append(t("val.lines_no_segments"))
        if spec.mesh.pml_layers < 0:
            bad.append(t("val.pml_layers_negative"))
    if spec.mesh.kind == "uniform" and spec.mesh.segments:
        bad.append(t("val.uniform_no_segments"))
    if spec.mesh.kind == "segments":
        if not spec.mesh.segments:
            bad.append(t("val.segments_empty"))
        for i, s in enumerate(spec.mesh.segments):
            k = s.res / spec.mesh.res if spec.mesh.res > 0 else 0
            if s.res <= 0 or abs(k - round(k)) > 1e-9 or round(k) < 1:
                bad.append(
                    t(
                        "val.segment_res_multiple",
                        i=i,
                        seg_res=f"{s.res:g}",
                        res=f"{spec.mesh.res:g}",
                    )
                )
            elif round(k) > 8:
                bad.append(t("val.segment_res_ratio_big", i=i, k=round(k)))
            if not s.lo < s.hi:
                bad.append(t("val.segment_order", i=i, lo=f"{s.lo:g}", hi=f"{s.hi:g}"))
            dlo, dhi = spec.domain[s.axis]
            pm = float(spec.domain.pml.get(s.axis, 0.0))
            if not (dlo + pm <= s.lo and s.hi <= dhi - pm):
                bad.append(
                    t(
                        "val.segment_inside_inner",
                        i=i,
                        axis=s.axis,
                        lo=f"{s.lo:g}",
                        hi=f"{s.hi:g}",
                        inner_lo=f"{dlo + pm:g}",
                        inner_hi=f"{dhi - pm:g}",
                    )
                )

    zs = sorted(spec.stack.layers, key=lambda L: L.z[0])
    for a, b in zip(zs, zs[1:]):
        if b.z[0] < a.z[1] - 1e-12:
            raise errors.z_overlap(
                f"{a.id}({a.layer}/{a.datatype})", f"{b.id}({b.layer}/{b.datatype})", b.z[0], a.z[1]
            )
    for L in spec.stack.layers:
        if L.z[0] >= L.z[1]:
            bad.append(t("val.layer_z_order", id=L.id, z=L.z))
        if not (spec.domain.z[0] < L.z[0] and L.z[1] < spec.domain.z[1]):
            bad.append(
                t(
                    "val.layer_z_outside",
                    id=L.id,
                    lo=f"{L.z[0]:g}",
                    hi=f"{L.z[1]:g}",
                    dlo=f"{spec.domain.z[0]:g}",
                    dhi=f"{spec.domain.z[1]:g}",
                )
            )
        if L.role != "patterned":
            bad.append(t("val.layer_role", id=L.id, role=L.role))

    for ax in AXES:
        lo, hi = spec.domain[ax]
        if not lo < hi:
            bad.append(t("val.domain_order", axis=ax, lo=f"{lo:g}", hi=f"{hi:g}"))
        if ax in spec.domain.pml and spec.domain.pml[ax] < 0:
            bad.append(t("val.pml_negative", axis=ax))
    if spec.domain.auto_pad is not None:
        bad.append(t("val.auto_pad"))

    if spec.layout.gds is None and not spec.layout.polygons:
        bad.append(t("val.layout_required"))

    ids = [tp.id for tp in spec.monitors.time_probes]
    if len(set(ids)) != len(ids):
        bad.append(t("val.probe_id_dup", ids=ids))
    for tp in spec.monitors.time_probes:
        for ax, v in zip(AXES, tp.pos):
            lo, hi = spec.domain[ax]
            pm = float(spec.domain.pml.get(ax, 0.0))
            if not (lo + pm < v < hi - pm):
                bad.append(
                    t(
                        "val.probe_pos_inner",
                        id=tp.id,
                        axis=ax,
                        value=f"{v:g}",
                        lo=f"{lo + pm:g}",
                        hi=f"{hi - pm:g}",
                    )
                )
    if spec.monitors.probe_every is not None and spec.monitors.probe_every < 1:
        bad.append(t("val.probe_every"))
    if spec.numerics.t_after <= 0:
        bad.append(t("val.t_after_positive"))
    if spec.numerics.t_max is not None and spec.numerics.t_max < spec.numerics.t_after:
        bad.append(
            t(
                "val.t_max_lt_after",
                t_max=f"{spec.numerics.t_max:g}",
                t_after=f"{spec.numerics.t_after:g}",
            )
        )
    if (
        not isinstance(spec.numerics.auto_shutoff, bool)
        and spec.numerics.auto_shutoff is not None
        and not (0.0 <= spec.numerics.auto_shutoff < 1.0)
    ):
        bad.append(
            t(
                "val.shutoff_range",
                value=f"{spec.numerics.auto_shutoff:g}",
                default=f"{AUTO_SHUTOFF_ON:g}",
            )
        )
    if spec.numerics.overlap_modes:
        bad.append(t("val.overlap_modes"))

    if bad:
        raise errors.schema_bad(bad)
    return bad


def legal_res(spec: SimulationSpec, lo: int = 1, hi: int = 200) -> tuple[list[int], dict[int, str]]:
    """Invert the geometry for usable resolutions (delegates to model.mesh.legal_res)."""
    return _mesh.legal_res(spec, lo, hi)


def check_inject_ports(spec: SimulationSpec, ports: list[str] | None) -> list[str]:
    """Resolve injection ids; raise E1003 for Gaussian+ports or unknown ports.

    Shared by the executor (parent pre-validation and in-process runs) and the
    runner so every execution mode reports the identical structured error.
    """
    if spec.source.kind == "gaussian":
        if ports:
            raise errors.LfdtdError(
                "E1003",
                "Gaussian source does not inject by port; cannot give --ports",
                hint="Drop --ports; a Gaussian source has a single injection.",
                msg_key="err.E1003.gaussian_ports",
            )
        return ["src"]
    ids = ports or [q.id for q in spec.ports]
    known = {q.id for q in spec.ports}
    bad = [i for i in ids if i not in known and i != "src"]
    if bad:
        raise errors.LfdtdError(
            "E1003",
            f"--ports has unknown ports: {', '.join(bad)}",
            hint=f"Available ports: {', '.join(sorted(known))}",
            msg_key="err.E1003.unknown_ports",
            params={"ports": ", ".join(bad), "available": ", ".join(sorted(known))},
        )
    return ids
