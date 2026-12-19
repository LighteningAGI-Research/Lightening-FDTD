"""PML x dispersion modeling: split dispersive shapes at the inner-box boundary.

Inside the PML, dispersive materials are replaced by the constant Re eps_num(fc);
the inner piece keeps eps_inf + poles. Metals (Re eps < 1)
are intercepted and kept dispersive with a RuntimeWarning. Also the PML layer-count
and pole-averaging / PML-material mode resolvers.
"""

from __future__ import annotations

import numpy as np

from .shapes import Box, Prism, _default_cfg

# ---------------------------------------------------------------------------
# PML × dispersion: dispersive material inside PML replaced by constant ε(fc), modeling change only
# ---------------------------------------------------------------------------


class _PmlPiece:
    """Intersection (inner=True: keeps ε∞ and poles) or difference (inner=False: constant ε(fc), no poles) of shape base with inner box box.
    fill = base.fill × box.fill (or × (1 − box.fill)): the two pieces sum elementwise to base.fill; when the cut plane only crosses voxels
    where base is invariant along the cut axis, the product is the exact volume fraction (the usual case of a waveguide crossing PML). Normals from base."""

    def __init__(self, base, box: Box, inner: bool, eps: float, poles: tuple) -> None:
        self.base, self.box, self.inner = base, box, bool(inner)
        self.eps, self.poles = float(eps), tuple(poles)
        self._wants_scale = isinstance(base, Prism)

    def __repr__(self) -> str:
        return f"_PmlPiece({'inner' if self.inner else 'PML'}, eps={self.eps:.6g}, poles={len(self.poles)}, base={self.base!r})"

    def fill(self, bounds) -> np.ndarray:
        fb = self.box.fill(bounds)
        return self.base.fill(bounds) * (fb if self.inner else 1.0 - fb)

    def inside(self, x, y, z) -> np.ndarray:
        ib = self.box.inside(x, y, z)
        return self.base.inside(x, y, z) & (ib if self.inner else ~ib)

    def normal(self, x, y, z, scale=None):
        return (
            self.base.normal(x, y, z, scale=scale)
            if self._wants_scale
            else self.base.normal(x, y, z)
        )


class _PmlShell:
    """Part of the PML region not covered by any original shape (background), constant ε = ε_bg(fc), no poles. Used only when bg_poles is nonempty.
    Normal = axis of the nearest finite cut face."""

    def __init__(self, bases, box: Box, eps: float) -> None:
        self.bases, self.box, self.eps, self.poles = list(bases), box, float(eps), ()

    def __repr__(self) -> str:
        return f"_PmlShell(eps={self.eps:.6g}, {len(self.bases)} carved base shapes)"

    def fill(self, bounds) -> np.ndarray:
        shp = np.broadcast(*[b for pair in bounds for b in pair]).shape
        occ = np.zeros(shp)
        for s in self.bases:
            occ = occ + np.broadcast_to(s.fill(bounds), shp)
        return (1.0 - np.broadcast_to(self.box.fill(bounds), shp)) * np.clip(1.0 - occ, 0.0, 1.0)

    def inside(self, x, y, z) -> np.ndarray:
        occ = np.zeros(np.broadcast(x, y, z).shape, bool)
        for s in self.bases:
            occ |= np.broadcast_to(s.inside(x, y, z), occ.shape)
        return ~self.box.inside(x, y, z) & ~occ

    def normal(self, x, y, z, scale=None):
        c = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        dist = []
        for a in range(3):
            d = np.minimum(np.abs(c[a] - self.box.lo[a]), np.abs(c[a] - self.box.hi[a]))
            dist.append(np.where(np.isfinite(d), d, np.inf))
        k = np.argmin(np.stack(dist), axis=0)
        return tuple((k == a).astype(float) for a in range(3))


PML_MAT_FC_DEFAULT = 1 / 1.55
PML_MAT_EPS_MIN = 1.0  # below this, a PML piece's constant ε is not substituted (metals/plasmas: negative ε unstable; 0 < ε < 1 gives phase velocity > c, beyond Courant)


def pml_min_layers(se):
    """Minimum PML layer count over all axes/sides (consecutive cells with σ_E > 0); None if no PML. se: node σ_E on the three axes.
    (Sim3DMPI calls it with the global profile.)"""
    out = []
    for a in range(3):
        s = np.asarray(se[a], dtype=float) > 0
        if not s.any():
            continue
        lo = int(np.argmin(s)) if not s.all() else s.size
        hi = int(np.argmin(s[::-1])) if not s.all() else s.size
        out += [v for v in (lo, hi) if v > 0]
    return min(out) if out else None


def pole_avg_mode(cfg=None) -> str:
    """KernelConfig.pole_avg: 'point' (default) / 'fill' / 'anchor' (experimental anchoring)."""
    pa = (cfg if cfg is not None else _default_cfg()).pole_avg
    if pa not in ("point", "fill", "anchor"):
        raise ValueError(f"pole_avg must be 'point', 'fill', or 'anchor' (got {pa!r})")
    return pa


def pml_mat_mode(cfg=None) -> str:
    """KernelConfig.pml_mat: 'const' (**default**, dispersive material inside PML replaced by constant ε(fc)) or 'off' (dispersive material extends into PML unchanged)."""
    m = (cfg if cfg is not None else _default_cfg()).pml_mat
    if m not in ("off", "const"):
        raise ValueError(f"pml_mat must be 'off' or 'const' (got {m!r})")
    return m


def pml_mat_fc(arg=None, cfg=None):
    """Frequency fc (µm⁻¹) and source for the PML pieces' constant ε: constructor arg pml_mat_fc → 'arg'; KernelConfig.pml_mat_fc → 'cfg';
    neither given → (1/1.55, 'auto'): build tables at 1/1.55 first, switch to the first source's center frequency when added (Sim3D._pml_mat_follow)."""
    if arg is not None:
        fc, src = float(arg), "arg"
    elif cfg is not None and cfg.pml_mat_fc is not None:
        fc, src = float(cfg.pml_mat_fc), "cfg"
    else:
        fc, src = PML_MAT_FC_DEFAULT, "auto"
    if not (np.isfinite(fc) and fc > 0):
        raise ValueError(f"PML material frequency fc must be positive (got {fc!r})")
    return fc, src


_pml_mat_fc_resolve = pml_mat_fc


def pml_mat_split(
    lines, pml, shapes, eps_bg: float, bg_poles: tuple, dt: float, fc: float | None = None
):
    """Replace dispersive material inside PML by a constant: split each shape with poles
    into two pieces at the "inner box" boundary — the inner piece keeps ε∞ + poles, the PML piece becomes constant Re ε_num(fc)
    (CD-discretized ε, value-identical to the inner region at fc); when bg_poles is nonempty, also add a PML background shell
    (Re ε_num(fc) of ε_bg) at the front of the list (interface normals are covered by the original shapes' pieces). bg_poles is returned
    unchanged; Sim3D._setup_pols restricts background poles to outside the PML via the inner box.

    **Metal interception**: if a material's Re ε_num(fc) < PML_MAT_EPS_MIN (= 1), no substitution — negative constant ε makes
    FDTD diverge exponentially, 0 < ε < 1 makes phase velocity exceed the c assumed by Courant — that shape (or background) extends into
    PML with poles unchanged (legacy behavior) and a RuntimeWarning is issued; recorded in info['kept_dispersive'].

    Inner box: on each axis with PML, the first half-node plane at or outside the PML inner boundary (low side) / last half-node plane
    (high side); the cut plane then only crosses E_a voxels on that axis (E_b, E_c and off-diagonal voxels are bounded by half-nodes and
    do not cross the cut), and E_a is the longitudinal component along that axis inside PML.
    lines / pml must be the **global** mesh (the MPI wrapper calls this before building submeshes). fc default: see pml_mat_fc().
    Returns (new shape list, inner-box Box or None (if nothing was replaced), info dict)."""
    import warnings

    from .dispersion import eps_num

    if fc is None:
        fc, _ = pml_mat_fc()
    fc = float(fc)
    if not (np.isfinite(fc) and fc > 0):
        raise ValueError(f"PML material frequency fc must be positive (got {fc!r})")
    lo, hi = [-np.inf] * 3, [np.inf] * 3
    for a in range(3):
        g = np.asarray(lines[a], float)
        gh = 0.5 * (g[1:] + g[:-1])
        tol = 1e-9 * float(np.min(np.diff(g)))
        p0, p1 = float(pml[a][0]), float(pml[a][1])
        if p0 > 0:
            lo[a] = float(gh[gh >= g[0] + p0 - tol][0])
        if p1 > 0:
            hi[a] = float(gh[gh <= g[-1] - p1 + tol][-1])
    box = Box(tuple(lo), tuple(hi), 0.0)
    out, info = [], dict(fc=float(fc), box_lo=lo, box_hi=hi, eps_pml={}, kept_dispersive=[])
    changed = False
    for k, sh in enumerate(shapes):
        poles = tuple(getattr(sh, "poles", ()))
        if not poles:
            out.append(sh)
            continue
        ec = float(np.real(eps_num(sh.eps, poles, fc, dt)))
        info["eps_pml"][f"shape{k}"] = ec
        if not ec >= PML_MAT_EPS_MIN:
            warnings.warn(
                f"shape {k} ({sh!r}): Re eps = {ec:.4g} < {PML_MAT_EPS_MIN} at fc = {fc:.6g} 1/um (metal-like); "
                "keeping poles into PML without constant substitution (late-time growth possible)",
                RuntimeWarning,
                stacklevel=3,
            )
            info["kept_dispersive"].append(f"shape{k}")
            out.append(sh)
            continue
        out += [_PmlPiece(sh, box, True, sh.eps, poles), _PmlPiece(sh, box, False, ec, ())]
        changed = True
    if bg_poles:
        eb = float(np.real(eps_num(eps_bg, tuple(bg_poles), fc, dt)))
        info["eps_pml"]["bg"] = eb
        if not eb >= PML_MAT_EPS_MIN:
            warnings.warn(
                f"background: Re eps = {eb:.4g} < {PML_MAT_EPS_MIN} at fc = {fc:.6g} 1/um; keeping poles (no constant substitution)",
                RuntimeWarning,
                stacklevel=3,
            )
            info["kept_dispersive"].append("bg")
        else:
            out = [_PmlShell(shapes, box, eb)] + out
            changed = True
    return out, (box if changed else None), info
