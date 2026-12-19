"""Results: load, summarize, assemble the N x N S-matrix, and compute badges.

Confidence badges use a dual-layer persistence contract: on disk every badge
carries the machine-stable ``grade`` / ``value`` plus ``reason_code`` + ``params``
and a canonical English ``why`` (byte-identical regardless of the compute node's
locale). Clients re-render ``why`` in any installed locale on the fly via
:func:`localize_badges` — historical results switch language instantly.
"""

from __future__ import annotations

import json
import os
import re

import numpy as np

from .. import errors
from ..i18n import get_locale, t, t_in

# ---------------------------------------------------------------- badges
# Three independent checks, each PASS / WARN / FAIL with an explainable number:
#
#   1. Grid phase error — NOT the "20 points per wavelength" rule of thumb: a
#      reference case at res 40 has only ~17 points/lambda inside silicon and
#      would fail that rule. Instead compute the numerical phase error from the
#      Yee dispersion relation (see phase_error below).
#   2. Energy conservation — box_net_rel (closed-box net flux / injected power).
#   3. Mode quality — port-mode |Im neff| and TE fraction.
#
# Only the phase-error thresholds are derived from the dispersion relation;
# the other two are project choices, stated explicitly in the badge text.
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


def phase_error(res: float, n: float, lam_min: float, s: float = 0.5) -> dict:
    """Phase error (rad per wavelength) from Yee dispersion; worst of 3 directions.

    kh  = 2*pi / (res*lambda/n)
    w*dt = kh*S/n                  (S = dt/h; S=0.5 for uniform h, dt=0.5*min(h))
    axis:  sin(k~h/2)        = (n/S)      * sin(w*dt/2)
    face:  sin(k~h/(2*sqrt2)) = (n/(S*sqrt2)) * sin(w*dt/2)
    body:  sin(k~h/(2*sqrt3)) = (n/(S*sqrt3)) * sin(w*dt/2)
    error/lambda = 2*pi*|k~/k - 1|
    """
    kh = 2.0 * np.pi / (res * lam_min / n)
    wdt = kh * s / n
    out = {}
    for name, m in (("axis", 1.0), ("face", np.sqrt(2.0)), ("body", np.sqrt(3.0))):
        arg = (n / (s * m)) * np.sin(0.5 * wdt)
        arg = min(1.0, max(-1.0, arg))
        ktil_h = 2.0 * m * np.arcsin(arg) if m > 1 else 2.0 * np.arcsin(arg)
        ktil = ktil_h / (1.0 / res)
        out[name] = float(2.0 * np.pi * abs(ktil / (kh * res) - 1.0))
    worst = max(out, key=out.get)
    return {
        "rad_per_lam": out[worst],
        "worst": worst,
        "all": out,
        "ppw_in_medium": float(res * lam_min / n),
    }


def grade(v: float, pass_lo: float, warn_lo: float) -> str:
    return PASS if v <= pass_lo else (WARN if v <= warn_lo else FAIL)


def _badge(value, grade_: str, reason_code: str, params: dict) -> dict:
    return {
        "value": value,
        "grade": grade_,
        "reason_code": reason_code,
        "params": params,
        "why": t_in(reason_code, "en", **params),
    }


def compute(
    res: float,
    n_max: float,
    f_max: float,
    *,
    box_net_rel=None,
    ports=None,
    decay_ratio=None,
    growing=None,
    shutoff=None,
) -> dict:
    pe = phase_error(res, n_max, 1.0 / f_max)
    b = {
        "phase": _badge(
            pe,
            grade(pe["rad_per_lam"], 0.05, 0.20),
            "badge.phase.yee_dispersion",
            {"pass_lo": 0.05, "warn_lo": 0.20},
        )
    }
    if box_net_rel is not None:
        v = float(np.max(np.abs(box_net_rel)))
        b["energy"] = _badge(
            v, grade(v, 1e-3, 1e-2), "badge.energy.conservation", {"pass_lo": 1e-3, "warn_lo": 1e-2}
        )
    if ports:
        nim = max(float(np.max(np.abs(p.get("neff_im", [0.0])))) for p in ports.values())
        b["mode"] = _badge(
            nim, grade(nim, 1e-3, 1e-2), "badge.mode.quality", {"pass_lo": 1e-3, "warn_lo": 1e-2}
        )
    if decay_ratio is not None:
        b["decay"] = _badge(
            float(decay_ratio),
            grade(float(decay_ratio), 1e-3, 1e-1),
            "badge.decay.ratio",
            {"pass_lo": 1e-3, "warn_lo": 1e-1},
        )
        if shutoff and shutoff.get("stopped") and not growing:
            # Auto shutoff stops on total energy ratio; the sampled |E| ratio is
            # roughly its square root and may exceed 1e-3 — do not WARN on it.
            b["decay"] = _badge(
                float(decay_ratio),
                PASS,
                "badge.decay.shutoff",
                {"ratio": f"{shutoff['ratio']:.1e}", "threshold": f"{shutoff['threshold']:g}"},
            )
        if growing:
            factor = growing["cur"] / max(growing["ref"], 1e-300)
            b["decay"] = _badge(
                float(decay_ratio),
                FAIL,
                "badge.decay.growing",
                {"t": f"{growing['t']:g}", "factor": f"{factor:.1f}"},
            )
    worst = max(b.values(), key=lambda x: (x["grade"] == FAIL, x["grade"] == WARN))
    b["overall"] = worst["grade"]
    return b


def localize_badges(badges: dict, locale: str | None = None) -> dict:
    """Re-render badge ``why`` texts in ``locale`` from reason_code + params.

    Badges without a reason_code (legacy results) keep their stored ``why``.
    Returns a new dict; the input (and the on-disk canonical form) is untouched.
    """
    loc = locale or get_locale()
    out = {}
    for k, v in badges.items():
        if k == "overall" or not isinstance(v, dict):
            out[k] = v
            continue
        v = dict(v)
        if v.get("reason_code"):
            v["why"] = t_in(v["reason_code"], loc, **(v.get("params") or {}))
        out[k] = v
    return out


def render(b: dict) -> list[str]:
    icon = {PASS: "✔", WARN: "!", FAIL: "✘"}
    lines = []
    for k, v in b.items():
        if k == "overall":
            continue
        val = v["value"]
        s = f"{icon[v['grade']]} {k:6s} {v['grade']:4s}"
        if k == "phase":
            s += "  " + t(
                "res.render.phase",
                value=f"{val['rad_per_lam']:.4f}",
                worst=val["worst"],
                ppw=f"{val['ppw_in_medium']:.1f}",
            )
        else:
            s += f"  {val:.3g}"
        lines.append(s)
    lines.append("  " + t("res.render.overall", grade=b["overall"]))
    return lines


def load(path: str) -> dict:
    if os.path.isdir(path):
        path = os.path.join(path, "result.json")
    if not os.path.isfile(path):
        raise errors.result_bad(path, t("res.load.missing_file"))
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)
    for k in ("freqs", "S", "dt", "res"):
        if k not in d:
            raise errors.result_bad(path, t("res.load.missing_key", key=k))
    return d


def S_of(d: dict) -> dict[str, np.ndarray]:
    return {k: np.array(v[0]) + 1j * np.array(v[1]) for k, v in d["S"].items()}


def summarize(d: dict) -> dict:
    S = S_of(d)
    mag = {k: np.abs(v) for k, v in S.items()}
    out = {
        "max_abs_S": float(max(m.max() for m in mag.values())),
        "min_abs_S": float(min(m.min() for m in mag.values())),
        "mean_abs_S": {k: float(v.mean()) for k, v in mag.items()},
        "ninety_five_pct": {
            k: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for k, v in mag.items()
        },
    }
    if "sumP_modes" in d:
        out["sumP_modes_range"] = [float(np.min(d["sumP_modes"])), float(np.max(d["sumP_modes"]))]
    if "box_net_rel" in d:
        out["box_net_rel_max"] = float(np.max(np.abs(d["box_net_rel"])))
    return out


def add_badges(d: dict) -> dict:
    """Compute badges from the result's model.n_max, band and conservation data (no re-run)."""
    n_max = float((d.get("model") or {}).get("n_max", 0.0))
    if n_max <= 0:
        # Legacy results lack n_max: fall back to the max port-mode neff estimate.
        vals = [float(np.max(p.get("neff", [0.0]))) for p in (d.get("ports") or {}).values()]
        n_max = max(vals) if vals else 1.0
    f_max = float(d["freqs"][-1])
    b = compute(
        d["res"],
        n_max,
        f_max,
        box_net_rel=d.get("box_net_rel"),
        ports=d.get("ports"),
        decay_ratio=d.get("stability", {}).get("decay_ratio"),
        growing=d.get("stability", {}).get("growing"),
        shutoff=(d.get("run") or {}).get("auto_shutoff"),
    )
    d["badges"] = b
    return b


def _ids_of(d: dict) -> dict[str, tuple[str, str]]:
    """S key -> (out port, in port). New results carry S_ids; legacy keys are parsed."""
    if d.get("S_ids"):
        return {k: tuple(v) for k, v in d["S_ids"].items()}
    out, inj = {}, d["injected"]
    for k in d["S"]:
        m = re.fullmatch(r"S(\d)(\d)", k)
        if m:
            out[k] = (f"p{m.group(1)}", f"p{m.group(2)}")
        else:
            v = re.fullmatch(r"S\[(.+)<-(.+)\]", k)
            out[k] = (v.group(1), v.group(2)) if v else (k, inj)
    return out


def matrix(outs: list[dict]) -> dict:
    """Assemble N jobs into an N x N S-matrix (each job is one column), indexed by port id."""
    rows, cols = {}, []
    freqs = outs[0]["freqs"]
    for d in outs:
        inj = d["injected"]
        cols.append(inj)
        ids = _ids_of(d)
        for k, v in d["S"].items():
            o, i = ids[k]
            rows.setdefault(o, {})[i] = v
    S = {o: {i: by_in[i] for i in sorted(by_in)} for o, by_in in rows.items()}
    return {
        "schema": "lightening_fdtd.summary/1",
        "freqs": freqs,
        "injected": cols,
        "rows": sorted(rows),
        "S": S,
        "jobs": [
            {"injected": d["injected"], "res": d["res"], "summary": d.get("summary")} for d in outs
        ],
    }


def show(d: dict) -> list[str]:
    """One-screen human summary in the active locale."""
    S = S_of(d)
    lines = [
        t(
            "res.show.header",
            res=d["res"],
            injected=d["injected"],
            cells=f"{d['cells'] / 1e6:.2f}",
            steps=d["steps"],
            dt=f"{d['dt']:.4g}",
        )
    ]
    mean = t("res.show.s_mean")
    for k, v in S.items():
        a = np.abs(v)
        lines.append(f"  {k:12s} |S| {a.min():.4f}–{a.max():.4f}   {mean} {a.mean():.4f}")
    if "sumP_modes" in d:
        sp = np.asarray(d["sumP_modes"])
        lines.append(f"  Σ|S|²        {sp.min():.4f}–{sp.max():.4f}")
    if "box_net_rel" in d:
        lines.append("  " + t("res.show.box", max=f"{np.max(np.abs(d['box_net_rel'])):.2e}"))
    st = d.get("stability") or {}
    if st:
        lines.append("  " + t("res.show.decay", ratio=f"{st['decay_ratio']:.2e}"))
    w = d.get("wall") or {}
    if w:
        mtxt = (
            t(
                "res.show.modes_overlap",
                modes=f"{w['modes']:.1f}",
                wait=f"{w.get('modes_wait', 0.0):.1f}",
            )
            if w.get("modes_overlapped")
            else t("res.show.modes", modes=f"{w['modes']:.1f}")
        )
        lines.append(
            "  "
            + t(
                "res.show.wall",
                setup=f"{w['setup']:.1f}",
                run=f"{w['run']:.1f}",
                modes=mtxt,
                total=f"{w['total']:.1f}",
            )
        )
    if "badges" in d:
        lines += render(localize_badges(d["badges"]))
    return lines


# ---------------------------------------------------------------- generic metrics
# Device-agnostic: only the S-matrix and the port geometry in the result file
# (model.ports axis / sign / pos) are used. Ports fall into three geometric roles:
#   thru  — same axis, opposite sign: the straight-through path -> insertion loss
#   cross — ports on another axis: crosstalk destinations -> max crosstalk
#   same  — same axis, same sign: same-side neighbors -> counted with reflection
# Output side = thru + cross; exactly two outputs also yields a split ratio.
# Contract: lightening_fdtd.metrics/1. Labels/notes are stored in canonical
# English with label_key/note_key (+ params) so clients can localize on the fly.
METRICS_SCHEMA = "lightening_fdtd.metrics/1"


def _num(v, nd: int | None = None):
    """JSON-safe number: NaN / Inf -> None; nd rounds."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return round(x, nd) if nd is not None else x


def _vals(v, nd: int = 4) -> list:
    return [_num(x, nd) for x in np.asarray(v, float)]


def _port_power(d: dict) -> dict:
    """{out port: |S|^2 array}. Prefer P (one per S key); else recompute from S."""
    ids = _ids_of(d)
    P = d.get("P")
    if P:
        pw = {str(k): np.asarray(v, float) for k, v in P.items()}
    else:
        pw = {
            k: np.abs(np.asarray(v[0], float) + 1j * np.asarray(v[1], float)) ** 2
            for k, v in (d.get("S") or {}).items()
        }
    out: dict[str, np.ndarray] = {}
    for k, v in pw.items():
        o, _i = ids.get(k, (k, d.get("injected")))
        out[o] = (out[o] + v) if o in out else np.asarray(v, float)
    return out


def _db(p):
    """10*log10(|S|^2); points <= 0 become NaN (later converted to None)."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    np.log10(p, out=out, where=p > 0)
    return 10.0 * out


def _dbmax(p):
    """In-band max |S|^2 in dB (reflection / crosstalk)."""
    if p is None:
        return None
    a = np.asarray(p, float)
    m = float(np.nanmax(a)) if a.size and np.isfinite(a).any() else float("nan")
    return _num(10.0 * np.log10(m)) if m > 0 else None


def _pct(a, b):
    """100*a/(a+b); NaN where the denominator <= 0."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    tot = a + b
    out = np.full(tot.shape, np.nan)
    np.divide(100.0 * a, tot, out=out, where=tot > 0)
    return out


def _center(a):
    a = np.asarray(a, float)
    return _num(a[a.size // 2]) if a.size else None


def _sc(
    key: str,
    value,
    unit: str = "",
    kind: str = "derived",
    *,
    label_key: str | None = None,
    note_key: str | None = None,
    params: dict | None = None,
) -> dict:
    v = _num(value, 4)
    params = params or {}
    label_key = label_key or f"metric.{key}"
    if kind == "derived" and v is None:
        kind, note_key = "na", "metric.note.na"
    note = t_in(note_key, "en", **params) if note_key else ""
    return {
        "key": key,
        "label": t_in(label_key, "en", **params),
        "label_key": label_key,
        "label_params": params,
        "value": v,
        "unit": unit,
        "kind": kind,
        "note": note,
        "note_key": note_key,
    }


def _pf(key: str, unit: str, values) -> tuple:
    return key, {
        "label": t_in(f"metric.{key}", "en"),
        "label_key": f"metric.{key}",
        "unit": unit,
        "values": _vals(values),
    }


def port_roles(d: dict) -> dict | None:
    """Split non-injected ports into thru / cross / same by model.ports axis / sign."""
    geom = (d.get("model") or {}).get("ports") or {}
    inj = str(d.get("injected") or "")
    g0 = geom.get(inj)
    src = (d.get("model") or {}).get("source") or {}
    if not g0 and src.get("kind") == "gaussian" and src.get("axis"):
        # A Gaussian source injects along +axis: geometrically an incident port
        # on the -axis side.
        g0 = {"axis": src["axis"], "sign": -1}
    if not g0:
        return None
    ax, sg = g0.get("axis"), g0.get("sign")
    if ax is None or sg is None:
        return None
    roles = {"in": inj, "thru": [], "cross": [], "same": []}
    for pid, g in geom.items():
        pid = str(pid)
        if pid == inj:
            continue
        if g.get("axis") == ax:
            roles["thru" if g.get("sign") == -sg else "same"].append(pid)
        else:
            roles["cross"].append(pid)
    for k in ("thru", "cross", "same"):
        roles[k].sort()
    return roles


def generic_metrics(results_by_inject: dict, injected: str, planned=None) -> dict | None:
    """Device-agnostic metrics: insertion loss, split ratio, crosstalk, reflection,
    sum |S|^2 and energy error.

    results_by_inject maps injected port -> loaded result dict (completed ports
    only); ``planned`` lists the planned injection ids (for basis.total). Returns
    None when geometry is insufficient (legacy results without model.ports).
    """
    d = results_by_inject.get(injected)
    if not d:
        return None
    roles = port_roles(d)
    if not roles:
        return None
    freqs = np.asarray(d.get("freqs") or [], float)
    if freqs.size < 1:
        return None
    lam = 1000.0 / freqs  # 1/um -> nm
    power = {str(pid): _port_power(rs) for pid, rs in results_by_inject.items() if rs}
    p = power.get(injected) or {}

    # Output total = thru (same axis, opposite sign); cross / same are read as
    # crosstalk / reflection respectively.
    outs = [x for x in roles["thru"] if x in p]
    total = np.zeros(freqs.shape)
    for x in outs:
        total = total + np.asarray(p[x], float)
    il = -_db(total)  # insertion loss dB (-10log10)
    xtp = None
    if roles["cross"]:
        xtp = np.max(np.vstack([np.asarray(p[x], float) for x in roles["cross"] if x in p]), axis=0)
    xt = _db(xtp) if xtp is not None else None
    rep = np.asarray(p[injected], float) if injected in p else np.zeros(freqs.shape)
    for x in roles["same"]:
        if x in p:
            rep = rep + np.asarray(p[x], float)
    re = _db(rep) if (injected in p or any(x in p for x in roles["same"])) else None
    ssum = np.zeros(freqs.shape)
    for v in p.values():  # sum over all ports (incl. cross)
        ssum = ssum + np.asarray(v, float)

    plan = [str(x) for x in (planned or [])]
    done = [x for x in plan if x in power] if plan else sorted(power)
    if not plan:
        plan = sorted(power)

    per: dict = {}
    scal: list = []
    per["il_db"] = _pf("il_db", "dB", il)[1]
    out_ports = roles["thru"] + roles["cross"]
    scal.append(_sc("il_center_db", _center(il), "dB", note_key="metric.note.band_center"))
    if len(out_ports) == 2:
        a, b = p.get(out_ports[0]), p.get(out_ports[1])
        if a is not None and b is not None:
            split = _pct(b, a)
            per["split_cross_pct"] = _pf("split_cross_pct", "%", split)[1]
            scal.append(
                _sc(
                    "split_cross_pct",
                    _center(split),
                    "%",
                    label_key="metric.split_cross_label",
                    params={"a": out_ports[0], "b": out_ports[1]},
                    note_key="metric.note.split",
                )
            )
    if xt is not None:
        per["xt_db"] = _pf("xt_db", "dB", xt)[1]
        scal.append(
            _sc(
                "xtalk_db",
                _dbmax(xtp),
                "dB",
                note_key="metric.note.xtalk",
                params={"ports": "/".join(roles["cross"])},
            )
        )
    if re is not None:
        per["re_db"] = _pf("re_db", "dB", re)[1]
        scal.append(_sc("reflection_db", _dbmax(rep), "dB", note_key="metric.note.reflection"))
    scal.append(_sc("sum_s2_center", _center(ssum), "", note_key="metric.note.sum_s2"))
    if d.get("box_net_rel") is not None:
        scal.append(
            _sc(
                "box_net_max",
                float(np.max(np.abs(d["box_net_rel"]))),
                "",
                note_key="metric.note.box",
            )
        )

    return {
        "schema": METRICS_SCHEMA,
        "injected": injected,
        "roles": roles,
        "basis": {"done": len(done), "total": len(plan)},
        "lam_nm": _vals(lam),
        "per_freq": per,
        "scalars": scal,
    }
