"""Pure deterministic IR assembly.

Order: mesh -> layout -> materials -> port windows -> validation -> solver inputs.
Produces only intermediate representation (the :class:`Built` record); it never
touches comm / Sim3DMPI. Runtime ``make_sim`` lives in ``engine/runner.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .. import errors, materials
from ..config import ExecutionConfig, KernelConfig, kernel_config_from_spec
from . import gds, ports
from . import mesh as M
from . import validate as V

AXES = ("x", "y", "z")


@dataclass
class Built:
    proj: object
    res: float
    mesh: object
    dt: float
    fits: dict
    fit_path: str
    fit_sha: str
    shapes: object
    geoms: dict
    src_geom: object
    faces: list
    f: np.ndarray
    pulse: object
    t_end: float
    eps_bg: float
    poles_bg: tuple
    notes: list = field(default_factory=list)
    setup: float = 0.0
    n_max: float = 0.0
    backend: str = "numba"
    gauss: dict | None = None
    ref_cache: dict = field(default_factory=dict)
    cfg: object = None
    exec: object = None


# Lumerical-convention source pulse relation: w = _LUM_KW / df, t0 = _LUM_KT * w.
_LUM_KW = 7.14 * (0.6666666666666666 - 0.625)
_LUM_KT = 33.71 / 7.14


def _pulse_override(proj, fmin=None, fmax=None):
    """Source pulse override -> (w, t0, source) or (None, None, None).

    Driven by ``source.pulse_mode`` (explicit / lumerical / project), no env reads.
    """
    src = proj.source
    mode = getattr(src, "pulse_mode", "lumerical")
    if mode == "explicit":
        w, t0 = src.pulse_w, src.pulse_t0
        if w is None or t0 is None:
            raise errors.LfdtdError(
                "E1001",
                'pulse_mode="explicit" requires pulse_w and pulse_t0',
                msg_key="err.E1001.pulse_explicit",
            )
        w, t0 = float(w), float(t0)
        if not (w > 0 and t0 > 0):
            raise errors.LfdtdError(
                "E1001",
                f"pulse_w={w:g}, pulse_t0={t0:g} must both be positive",
                msg_key="err.E1001.pulse_positive",
                params={"w": f"{w:g}", "t0": f"{t0:g}"},
            )
        return w, t0, "explicit"
    if mode == "lumerical":
        if proj.numerics.shutoff_threshold() <= 0.0:
            return None, None, None
        df = float(fmax) - float(fmin)
        if not df > 0:
            return None, None, None
        wl = _LUM_KW / df
        return wl, _LUM_KT * wl, "lumerical"
    return None, None, None


def _snap_faces(faces: list[dict], mesh, warn) -> list[dict]:
    """Snap the six flux-box faces to the nearest grid line."""
    lines = mesh.lines
    out, moved = [], []
    for fc in faces:
        i = AXES.index(fc["axis"])
        g = lines[i]
        k = int(np.argmin(np.abs(g - fc["pos"])))
        pos = float(g[k])
        if abs(pos - fc["pos"]) > 1e-12:
            moved.append(f"{fc['name']} {fc['pos']:g}->{pos:.6g}")
        out.append(dict(fc, pos=pos))
    if moved:
        warn("flux box faces snapped to grid lines: " + ", ".join(moved))
    return out


def prepare(
    proj,
    res: float | None = None,
    warn=None,
    backend: str | None = None,
    pml_split: str = "pml",
    deep: bool = True,
    cfg: KernelConfig | None = None,
    exec: ExecutionConfig | None = None,
) -> Built:
    """Validate + assemble. ``warn`` is a hint callback (default print), not a failure.

    Semantic cross-field validation runs first so every local / SDK / server run
    fails fast on an invalid spec before any mesh or material work is spent.
    """
    t0 = time.perf_counter()
    V.validate_spec(proj)
    warn = warn or (lambda s: print("  · " + s))
    notes: list[str] = []

    def note(s: str) -> None:
        notes.append(s)
        warn(s)

    cfg = cfg if cfg is not None else kernel_config_from_spec(proj)
    exec = exec if exec is not None else ExecutionConfig()

    res = float(res if res is not None else proj.mesh.res)
    why = M.explain(proj, res)
    if why:
        legal, reasons = M.legal_res(proj)
        raise errors.res_illegal(res, legal, {res: why, **reasons} if res in reasons else reasons)

    mesh, dt = M.try_build(proj, res, rule=cfg.dt_rule)
    for s in M.segment_notes(mesh):
        note(s)
    if proj.mesh.kind == "lines":
        for s in M.snap_ports(mesh, proj):
            note(s)
    notes += M.check_ports(mesh, proj.ports)

    fits, fit_path, fit_sha = materials.open_library(
        proj.fit_source, proj.base_dir, (proj.materials or {}).get("sha256")
    )
    eps_bg, poles_bg = materials.resolve(proj.stack.background, fits, proj.fit_source)
    materials.check_point_stability(poles_bg, dt, "background material")
    for L in proj.stack.layers:
        _, poles = materials.resolve(L.material, fits, proj.fit_source)
        materials.check_point_stability(poles, dt, f"layer {L.id}")

    h = (
        1.0 / res
        if proj.mesh.kind == "uniform"
        else min(float(np.diff(g).min()) for g in mesh.lines)
    )
    shapes = gds.build(proj, fits, h, cfg=cfg)
    notes += gds.describe(shapes)
    band = proj.band
    for s in gds.pml_const(shapes, proj, float(0.5 * (band.f[0] + band.f[1])), dt, cfg=cfg):
        note(s)

    geoms = ports.build_geom(proj, shapes, mesh, fits, dt, note)
    gauss = None
    if proj.source.kind == "gaussian":
        a = AXES.index(proj.source.axis)
        pos = _snap_line(
            mesh.lines[a], float(proj.source.pos), f"Gaussian source plane {proj.source.axis}", note
        )
        gauss = dict(
            axis=proj.source.axis,
            pos=pos,
            waist=float(proj.source.waist),
            center=tuple(float(x) for x in proj.source.center),
            tilt=tuple(float(x) for x in proj.source.tilt),
            pol=proj.source.pol,
            amplitude=float(proj.source.amplitude),
        )
        src_geom = None
    else:
        src_geom = ports.source_geom(proj, geoms, mesh, shapes, fits, dt, note)
    notes += ports.validate(
        proj, mesh, geoms, src_geom, shapes, fits, dt, note, deep=deep, gauss=gauss, cfg=cfg
    )
    faces = ports.box_faces(proj, note)
    faces = _snap_faces(faces, mesh, note)

    fmax, fmin = float(proj.band.f[1]), float(proj.band.f[0])
    n_max = 0.0
    for m in [proj.stack.background] + [L.material for L in proj.stack.layers]:
        for fq in (fmin, 0.5 * (fmin + fmax), fmax):
            n_max = max(n_max, float(np.sqrt(abs(materials.eps_at(fits, m, fq, dt=dt)))))

    band = proj.band
    f = np.linspace(float(band.f[0]), float(band.f[1]), int(band.nf))
    fcen = float(0.5 * (f[0] + f[-1]))
    # Anchor: anchor frequency = source center frequency (injected via cfg, no env write).
    if cfg.pole_avg == "anchor" and cfg.pole_fc is None:
        cfg = cfg.model_copy(update={"pole_fc": fcen})
        note(f"pole interface anchor: anchor frequency = source center {fcen:.6g} 1/um")
    from ..engine._kernels.sources import GaussianPulse

    pw, pt0, psrc = _pulse_override(proj, fmin, fmax)
    if pw is None:
        pulse = GaussianPulse(
            fcen, float(proj.source.fwidth) / (2 * np.pi), cutoff=float(proj.source.cutoff)
        )
    else:
        pulse = GaussianPulse(fcen, 1.0 / (2 * np.pi * pw), cutoff=pt0 / pw)
        pulse.override = {"w": pw, "t0": pt0, "t_end": float(pulse.t_end), "from": psrc}
        note(
            f"source pulse override ({psrc}): w={pw:.4g}, t0={pt0:.4g}, t_end={pulse.t_end:.4g} um/c"
        )
    t_src_proj = (
        float(pulse.t_end)
        if pw is None
        else float(
            GaussianPulse(
                fcen, float(proj.source.fwidth) / (2 * np.pi), cutoff=float(proj.source.cutoff)
            ).t_end
        )
    )
    t_end = float(max(float(pulse.t_end), t_src_proj) + proj.numerics.t_after)
    if pw is not None:
        pulse.override["t_cap_from"] = t_src_proj

    bk = _backend_name(exec, backend)

    return Built(
        proj,
        res,
        mesh,
        dt,
        fits,
        fit_path,
        fit_sha,
        shapes,
        geoms,
        src_geom,
        faces,
        f,
        pulse,
        t_end,
        eps_bg,
        poles_bg,
        notes,
        time.perf_counter() - t0,
        n_max=n_max,
        backend=bk,
        gauss=gauss,
        cfg=cfg,
        exec=exec,
    )


def _snap_line(lines: np.ndarray, pos: float, what: str, note) -> float:
    k = int(np.argmin(np.abs(lines - pos)))
    out = float(lines[k])
    if abs(out - pos) > 1e-12:
        note(f"{what} snapped to grid line: {pos:g}->{out:.6g}")
    return out


def _backend_name(exec, override):
    b = (override or exec.backend).lower()
    return {"cpu": "numba", "numba": "numba", "gpu": "gpu"}.get(b, b)


def box_freq_idx(b: Built):
    """Flux-box DFT frequency indices; None = all frequencies.

    KernelConfig.box_nf (resolved: 11 in fast mode, 0 otherwise) selects a uniform subset.
    """
    nf = np.asarray(b.f).size
    nbx = int(getattr(b.cfg, "box_nf", 0) or 0)
    if 0 < nbx < nf:
        return np.unique(np.round(np.linspace(0, nf - 1, nbx)).astype(int))
    return None


def gauss_yee_cf(b: Built, freqs) -> np.ndarray:
    """Yee grid factor cf(f) = cos(beta_tilde*h/2) for the Gaussian source plane."""
    g = b.gauss
    a = AXES.index(g["axis"])
    lines = np.asarray(b.mesh.lines[a], float)
    k = int(np.argmin(np.abs(lines - float(g["pos"]))))
    h = float(0.5 * (lines[k + 1] - lines[k - 1]))
    n = float(np.sqrt(b.eps_bg))
    freqs = np.atleast_1d(np.asarray(freqs, float))
    wt = (2.0 / b.dt) * np.sin(np.pi * freqs * b.dt)
    beta = (2.0 / h) * np.arcsin(np.clip(n * wt * h / 2.0, -1.0, 1.0))
    return np.cos(beta * h / 2.0)


def gauss_power(b: Built, freqs, yee: bool = True) -> np.ndarray:
    """Gaussian source injected power per frequency (Meep units)."""
    g = b.gauss
    if g is None:
        raise ValueError('gauss_power only for kind="gaussian" sources')
    pulse = b.pulse
    n = 16385
    t = np.linspace(0.0, float(pulse.t_end), n)
    s = np.asarray(pulse(t), float) * float(g["amplitude"])
    wgt = np.full(n, 2.0)
    wgt[1:-1:2] = 4.0
    wgt[2:-1:2] = 2.0
    wgt *= (t[1] - t[0]) / 3
    freqs = np.atleast_1d(np.asarray(freqs, float))
    S = np.empty(freqs.size, complex)
    for i in range(0, freqs.size, 32):
        fi = freqs[i : i + 32]
        S[i : i + 32] = np.sum(
            s[None, :] * wgt[None, :] * np.exp(2j * np.pi * fi[:, None] * t[None, :]), axis=1
        )
    th_b, th_c = (np.radians(t_) for t_ in g["tilt"])
    ct = float(np.sqrt(max(1.0 - np.sin(th_b) ** 2 - np.sin(th_c) ** 2, 0.0)))
    P0 = float(np.sqrt(b.eps_bg)) * np.pi * float(g["waist"]) ** 2 / 4 * np.abs(S) ** 2 * ct
    return P0 * gauss_yee_cf(b, freqs) if yee else P0
