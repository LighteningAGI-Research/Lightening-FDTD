"""3D FDTD solver on nonuniform grids.

- Yee layout (same as Meep / Lumerical):
    Ex (i+½, j, k), Ey (i, j+½, k), Ez (i, j, k+½); Hx (i, j+½, k+½), Hy (i+½, j, k+½), Hz (i+½, j+½, k).
- Equations (c = ε0 = μ0 = 1, D = εE): ∂B/∂t = −∇×E − M, ∂D/∂t = ∇×H − J.
- Each step updates H first ((n+½)dt, magnetic sources at n·dt), then D and E ((n+1)dt, electric sources at (n+½)dt), as in Meep.
- PML: Berenger split fields (each component split into two derivative-direction parts); σ profile from pml.pml_sigma (physical thickness).
- Outer boundaries: per axis, PEC (default) or Bloch periodic (bloch=(kx, ky, kz), None = PEC; phase exp(2πi·k·L)).
  No PML on Bloch axes. Node-type arrays keep images on periodic axes (index N = index 0 × phase).
- Interface ε:
    'subpixel': Meep 1.35 anisotropic average ε⁻¹ = P⟨ε⁻¹⟩ + (1 − P)/⟨ε⟩, P = n nᵀ. Diagonal entries are computed on each
               E component's own dual voxel; off-diagonal u_ab = n_a n_b(⟨ε⁻¹⟩ − 1/⟨ε⟩) uses node normals on the dual voxel
               of node (i, j, k), coupled in Meep's symmetric OFFDIAG form (matched to Meep within 1e-7 in 2D, see the
               fdtd2d_ext module doc), e.g.
               Ex(i+½,j,k) += Σ_{i'=i,i+1} dxt_{i'}/(4dx_i)·[u_xy(i',j,k)(Dy(i',j+½,k)+Dy(i',j−½,k))
                                                         + u_xz(i',j,k)(Dz(i',j,k+½)+Dz(i',j,k−½))];
               coupling is symmetric under the volume-weighted inner product (all coefficients equal u·V_node/4), so the operator is self-adjoint.
    'diag': diagonal terms only. 'stair': point-sample ε at component positions.
- Shapes: Box (axis-aligned cuboid, may be infinite), Sphere. Box volume fractions are exact; Sphere uses the midpoint rule
  in (x, y) and exact chord lengths in z (only voxels intersecting the sphere are computed). Shapes do not overlap; no periodic replication.
- Sources: point electric/magnetic currents (trilinear deposition, divided by component voxel volume); plane sheet sources
  (spanning both transverse axes, multiplied by the Bloch phase on periodic axes).
- Monitors: point probes of any component (trilinear interpolation); DFT flux planes with normal x/y/z (E takes tangential
  components on the plane, H is distance-interpolated from both sides).

Not covered (vs Meep): dispersive materials, symmetries, MPI; Sphere volume fractions use numerical integration
(~1e-4-level difference, like Meep's adaptive integration).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .cpp_stepping import CppStepping
from .mesh import RectilinearMesh, edge_interp_weights, point_weights
from .monitors import _LazyE, _plane, _PlaneDFT
from .pml import pml_sigma
from .pml_shell import (
    PML_MAT_EPS_MIN,
    PML_MAT_FC_DEFAULT,
    _pml_mat_fc_resolve,
    _PmlPiece,
    _PmlShell,
    pml_mat_fc,
    pml_mat_mode,
    pml_mat_split,
    pml_min_layers,
    pole_avg_mode,
)
from .shapes import (
    _TIE_REL,
    AX,
    Box,
    Prism,
    Shape3,
    Sphere,
    _area_frac_many,
    _default_cfg,
    cell_average3,
    layer_stack,
    point_eps3,
)
from .stepping import NumbaStepping

__all__ = [
    "AX",
    "Box",
    "Sphere",
    "Prism",
    "Shape3",
    "_TIE_REL",
    "_area_frac_many",
    "_default_cfg",
    "layer_stack",
    "cell_average3",
    "point_eps3",
    "_PmlPiece",
    "_PmlShell",
    "PML_MAT_FC_DEFAULT",
    "PML_MAT_EPS_MIN",
    "pml_min_layers",
    "pole_avg_mode",
    "pml_mat_mode",
    "pml_mat_fc",
    "_pml_mat_fc_resolve",
    "pml_mat_split",
    "_PlaneDFT",
    "_plane",
    "_LazyE",
    "Sim3D",
]


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


class Sim3D(NumbaStepping, CppStepping):
    """3D FDTD on a nonuniform grid; see the module docstring.

    Args:
        mesh: 3D RectilinearMesh (pml gives physical PML thickness per side).
        shapes: list of Box / Sphere (non-overlapping).
        eps_bg: background permittivity.
        averaging: 'subpixel', 'diag' or 'stair'.
        bloch: (kx, ky, kz); each entry None (PEC) or a Bloch wavevector (same units as Meep k_point).
        dt: time step (default 0.5·min step = Meep Courant 0.5).
        backend: 'numpy' (default) or 'numba' (compiled kernels, multicore; results match numpy to rounding).
    """

    def __init__(
        self,
        mesh: RectilinearMesh,
        shapes: Sequence[Shape3] = (),
        eps_bg: float = 1.0,
        averaging: str = "subpixel",
        bloch=(None, None, None),
        dt: float | None = None,
        pml_R: float = 1e-10,
        pml_order: float = 3,
        backend: str = "numpy",
        pml_split: str = "full",
        bg_poles: tuple = (),
        pml_mat_fc: float | None = None,
        pml_layers_hint: int | None = None,
        cfg=None,
    ) -> None:
        self.cfg = cfg if cfg is not None else _default_cfg()
        self._pml_layers_hint = pml_layers_hint  # for the FAST CFS decision (Sim3DMPI passes it from the global mesh; None on a single GPU)
        if mesh.dim != 3:
            raise ValueError("3D grid is required")
        if averaging not in ("subpixel", "diag", "stair"):
            raise ValueError("averaging must be 'subpixel', 'diag', or 'stair'")
        if backend not in ("numpy", "numba", "cpp", "gpu"):
            raise ValueError("backend must be 'numpy', 'numba', 'cpp', or 'gpu'")
        if backend == "gpu":
            pml_split = "pml"  # GPU kernel (fdtd3d_gpu) uses the same algorithm as C++: split only inside PML
            if bloch[0] is not None:
                raise NotImplementedError(
                    "Bloch periodic axes for backend='gpu' only support y and z (same as backend='cpp')"
                )
        if pml_split not in ("full", "pml"):
            raise ValueError("pml_split must be 'full' or 'pml'")
        if backend == "cpp":
            pml_split = "pml"  # the C++ kernel only implements the split-inside-PML algorithm
            if bloch[0] is not None:
                raise NotImplementedError(
                    "Bloch periodic axes for backend='cpp' only support y and z (x is reserved for domain decomposition)"
                )
        if pml_split == "pml" and backend == "numpy":
            raise ValueError("pml_split='pml' is only supported on numba / cpp backends")
        self.pml_split = pml_split
        self.backend = backend
        self.averaging = averaging
        self.shapes, self.eps_bg = list(shapes), float(eps_bg)
        self.bg_poles = tuple(bg_poles)
        self.g = [l.copy() for l in mesh.lines]  # node coordinates
        self.N = [l.size - 1 for l in self.g]
        self.d = [np.diff(l) for l in self.g]  # primary steps
        self.gh = [0.5 * (l[1:] + l[:-1]) for l in self.g]  # half-node coordinates
        self.per = [b is not None for b in bloch]
        self.k = [float(b) if b is not None else 0.0 for b in bloch]
        for a in range(3):
            if self.per[a] and (mesh.pml[a][0] > 0 or mesh.pml[a][1] > 0):
                raise ValueError(f"Bloch periodic axis ({AX[a]}) cannot have PML")
        self.ph = [
            np.exp(2j * np.pi * self.k[a] * (self.g[a][-1] - self.g[a][0])) if self.per[a] else 1.0
            for a in range(3)
        ]
        self.dtype = complex if any(self.per) else float
        self.dt_ = [self._dual(self.d[a], self.per[a]) for a in range(3)]  # dual steps (nodes)
        dt_max = 1.0 / np.sqrt(sum(1 / dd.min() ** 2 for dd in self.d))
        if dt is None:
            from .mesh import (
                default_dt_steps,  # 12-18: per-axis min step; on uniform grids bitwise-identical to the old 0.5·min
            )

            dt = default_dt_steps(self.d, self.cfg.dt_rule)
        self.dt = float(dt)
        if self.dt > dt_max * (1 + 1e-12):
            raise ValueError(f"dt = {self.dt} exceeds stability limit {dt_max}")
        # PML R and order come from constructor args (make_sim passes SimulationSpec.grid.pml).
        self.se = [
            pml_sigma(self.g[a], self.g[a][0], self.g[a][-1], *mesh.pml[a], pml_R, pml_order)
            for a in range(3)
        ]
        self.sm = [
            pml_sigma(self.gh[a], self.g[a][0], self.g[a][-1], *mesh.pml[a], pml_R, pml_order)
            for a in range(3)
        ]
        # PML × dispersion: with pml_mat='const' (default),
        # dispersive material inside PML is replaced by constant ε(fc) (modeling change only). Shapes already split (the MPI
        # wrapper splits on the global mesh first) are not re-split; 'off' leaves shapes alone. If fc is unset ('auto'), tables
        # are first built at 1/1.55, then switched to the first source's center frequency (_pml_mat_follow).
        self.pml_mat = pml_mat_mode(self.cfg)
        self._pml_box = None
        self.pml_mat_info = None
        self._pml_mat_src = None
        self._pml_mat_fc_src = None
        self._pml_mat_followed = None
        if self.pml_mat == "const":
            fc0, self._pml_mat_fc_src = _pml_mat_fc_resolve(pml_mat_fc, self.cfg)
            pre = [s for s in self.shapes if isinstance(s, (_PmlPiece, _PmlShell))]
            if pre:
                self._pml_box = pre[0].box
            elif (any(getattr(s, "poles", ()) for s in self.shapes) or self.bg_poles) and any(
                float(p) > 0 for pair in mesh.pml for p in pair
            ):
                self._pml_mat_src = (mesh.lines, mesh.pml, list(self.shapes))
                self.shapes, self._pml_box, self.pml_mat_info = pml_mat_split(
                    mesh.lines, mesh.pml, self.shapes, self.eps_bg, self.bg_poles, self.dt, fc0
                )
        self.n = 0
        self.sources: list[dict] = []
        self.planes: dict[str, _PlaneDFT] = {}
        self._setup()
        if pml_split == "pml":
            # Full fields F (3 components each for H, D) + only the first derivative direction b1 split part per component (second part = F − S)
            self.Hfull = {c: np.zeros(self._shape("H" + c), self.dtype) for c in AX}
            self.Dfull = {c: np.zeros(self._shape("E" + c), self.dtype) for c in AX}
            for c in AX:
                a = AX.index(c)
                b2 = [b for b in range(3) if b != a][1]
                del self.Hs[(c, b2)], self.Ds[(c, b2)]
        self._setup_cfs()
        self._setup_pols()

    def _setup_cfs(self) -> None:
        """PML × dispersion: with pml_disp='cfs', PML uses CFS stretched coordinates
        (ψ family, κ = 1, constant α = pml_cfs_a, default 3.0 /tu); default 'off' is bitwise-identical to before.

        Per derivative direction d (active only where σ_d > 0): s_d = 1 + σ_d/(α + jω),
          ψ_d' = cψ_d·ψ_d + cg_d·g_d, cψ = (1 − x)/(1 + x), cg = 2x_σ/(1 + x), x_σ = σ_dΔt/2, x = x_σ + αΔt/2 (where σ_d > 0);
          F' = F ∓ Δt·Σ_d s_d·(g_d − ψ_d') (H takes −, D takes +; s_d is the curl sign); polarization still advances from total E.
        Where σ_d = 0: cψ = 1, cg = 0 (exact), ψ ≡ 0, i.e. the plain Yee update.
        Storage: with pml_split='pml', Hs/Ds[(c, b1)] stores ψ_b1 (no longer the split part) and Hr/Dr[c] stores ψ_b2;
        with pml_split='full', Hpsi/Dpsi[(c, b)] is stored per (c, b) and the split parts H_b, D_b still sum to the full field."""
        cfg = self.cfg
        mode = cfg.pml_disp
        self.pml_disp_auto = None
        if mode == "auto":
            mode = "off"
            # Fast tier (fast_mode, default on): CFS only when PML has ≥ fast_cfs_minl layers per side (default 20);
            # otherwise fall back to split-field PML (same as default).
            if cfg.fast_mode:
                nmin = self._pml_min_layers()
                lim = int(cfg.fast_cfs_minl)
                mode = "cfs" if (nmin is not None and nmin >= lim) else "off"
                self.pml_disp_auto = dict(min_layers=nmin, lim=lim, mode=mode)
                if mode == "off" and nmin is not None:
                    import sys

                    print(
                        f"[lfdtd] FAST: min PML layers per side {nmin} < {lim}; CFS-PML off (split-field PML fallback)",
                        file=sys.stderr,
                        flush=True,
                    )
        if mode not in ("off", "cfs"):
            raise ValueError(f"pml_disp must be 'off' or 'cfs' (got {mode!r})")
        self.pml_disp = mode
        self.pml_cfs_a = None
        if mode == "off":
            return
        al = float(cfg.pml_cfs_a)
        if not np.isfinite(al) or al < 0:
            raise ValueError(f"pml_cfs_a must be finite and non-negative (got {al!r})")
        self.pml_cfs_a = al
        self._cfs_tables()
        pairs = [(c, b) for c in AX for b in range(3) if b != AX.index(c)]
        z = lambda c: np.zeros(self._shape(c), self.dtype)  # noqa: E731
        if self.pml_split == "pml":
            self.Hr = {c: z("H" + c) for c in AX}
            self.Dr = {c: z("E" + c) for c in AX}
        else:
            self.Hpsi = {k: z("H" + k[0]) for k in pairs}
            self.Dpsi = {k: z("E" + k[0]) for k in pairs}

    def _pml_min_layers(self):
        """Minimum PML layer count over all axes/sides (consecutive cells with σ_E > 0); None if no PML.
        Sim3DMPI passes pml_layers_hint (computed on the global mesh; submesh x-side pml=0) so multi-GPU and single-GPU FAST CFS decisions agree."""
        if getattr(self, "_pml_layers_hint", None) is not None:
            return int(self._pml_layers_hint)
        return pml_min_layers(self.se)

    def _cfs_tables(self) -> None:
        """CFS ψ-recursion coefficient tables _cfsH/_cfsD[(c, b)] = (cψ, cg), computed from the current self.sm/self.se.
        Must be recomputed after changing the σ profile (Sim3DMPI calls it after swapping in the global x profile)."""
        al = self.pml_cfs_a

        def coef(sig):
            xs = np.asarray(sig, float) * self.dt / 2
            x = xs + np.where(xs > 0, al * self.dt / 2, 0.0)
            return np.ascontiguousarray((1 - x) / (1 + x)), np.ascontiguousarray(2 * xs / (1 + x))

        pairs = [(c, b) for c in AX for b in range(3) if b != AX.index(c)]
        self._cfsH = {k: coef(self.sm[k[1]]) for k in pairs}
        self._cfsD = {k: coef(self.se[k[1]]) for k in pairs}

    def _setup_pols(self) -> None:
        """Dispersive polarization: one set per (shape, pole, E component), storing P^n, P^{n−1} and strength σ_pt.

        Pole sampling at interface cells is selected by KernelConfig.pole_avg (read at construction, recorded in self.pole_avg):
          'point' (default): legacy — poles taken all-or-nothing per point (shape inside mask); only ε∞ gets subpixel averaging.
          'fill': pole subpixel averaging: strength s = σ · fill_frac,
                  fill_frac = shape fill fraction of the voxel; pure-interior cells are bitwise-identical to 'point'.
        'fill' was withdrawn as default: the DS3 dispersive-sphere error vs the Mie solution
        was ~2.3× the legacy method and the crossing-device transmission was non-monotonic in resolution; it only holds for E parallel to the interface.
        averaging='stair' always uses 'point'. The mode solver (modes3d.plane_data) builds its own Sim3D reading the same setting,
        so port modes and FDTD agree.
        """
        from .dispersion import cd_coeffs, check_stable

        pa = pole_avg_mode(self.cfg)
        self.pole_avg = pa
        # 'anchor' (experimental anchoring mode): poles same as 'fill' (strength × fill fraction); ε∞ tables modified separately by _setup_eps_anchor
        point = self.averaging == "stair" or pa == "point"
        if self.cfg.setup_nb and point:
            from . import _setupnb

            if _setupnb.setup_pols(self):
                return
        self.pols = []
        for sh in self.shapes:
            poles = tuple(getattr(sh, "poles", ()))
            if not poles:
                continue
            for p in poles:
                check_stable(p, self.dt)
            for c in AX:
                a = AX.index(c)
                if point and isinstance(sh, _PmlPiece):
                    # R3: inner-piece pole weight = base center-point mask × voxel volume fraction inside the inner box. Cut planes
                    # only cross E_a voxels, where the center-point rule gives all-or-zero poles; volume-fraction weighting makes ε
                    # at fc match the PML piece's ε(fc) value by value.
                    (cx, cy, cz), half = self._coords("E" + c)
                    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij", sparse=True)
                    bounds, _ = self._voxel(half)
                    w = (
                        np.broadcast_to(sh.base.inside(X, Y, Z), self._shape("E" + c))
                        * np.broadcast_to(sh.box.fill(bounds), self._shape("E" + c))
                        * self._pec_mask("E" + c)
                    )
                    if not np.any(w > 0):
                        continue
                    idx = [
                        np.nonzero((w > 0).any(axis=tuple(b for b in range(3) if b != a_)))[0]
                        for a_ in range(3)
                    ]
                    sl = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
                    fb = np.ascontiguousarray(w[sl], dtype=float)
                elif point:
                    # all-or-nothing per point (legacy method; also used by stair)
                    (cx, cy, cz), _ = self._coords("E" + c)
                    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij", sparse=True)
                    m = np.broadcast_to(sh.inside(X, Y, Z), self._shape("E" + c)) & (
                        self._pec_mask("E" + c) != 0
                    )
                    if not m.any():
                        continue
                    idx = [
                        np.nonzero(m.any(axis=tuple(b for b in range(3) if b != a_)))[0]
                        for a_ in range(3)
                    ]
                    sl = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
                    fb = m[sl].astype(float)
                else:
                    # Pole subpixel: strength s = σ · fill_frac, fill_frac = exact shape fill fraction of the
                    # component voxel. Pure cells (fill = 0/1) are bitwise-identical to legacy; interface cells are weighted by
                    # fill fraction, giving arithmetic-mean effective ε(ω) for E∥.
                    _, half = self._coords("E" + c)
                    bounds, _ = self._voxel(half)
                    fill = np.broadcast_to(sh.fill(bounds), self._shape("E" + c)).copy()
                    fill *= self._pec_mask("E" + c)  # zero at PEC boundaries
                    if not np.any(fill > 0):
                        continue
                    idx = [
                        np.nonzero(fill.any(axis=tuple(b for b in range(3) if b != a_)))[0]
                        for a_ in range(3)
                    ]
                    sl = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
                    fb = np.ascontiguousarray(
                        fill[sl]
                    )  # fill fractions within the bounding box (contiguous array)
                for p in poles:
                    self.pols.append(
                        dict(
                            c=c,
                            sl=sl,
                            off=np.array([q.start for q in sl], dtype=np.int64),
                            s=np.ascontiguousarray(p.sigma * fb),
                            P=np.zeros(fb.shape, self.dtype),
                            Pp=np.zeros(fb.shape, self.dtype),
                            k=cd_coeffs(p, self.dt),
                            pole=p,
                        )
                    )
        # Background dispersion: eps_bg is background ε∞; poles act on E-component points outside all shapes (per point, like shape poles)
        for p in self.bg_poles:
            check_stable(p, self.dt)
        if self.bg_poles:
            for c in AX:
                if point:
                    (cx, cy, cz), _ = self._coords("E" + c)
                    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij", sparse=True)
                    occ = np.zeros(self._shape("E" + c), bool)
                    for sh in self.shapes:
                        occ |= np.broadcast_to(sh.inside(X, Y, Z), occ.shape)
                    m = ~occ & (self._pec_mask("E" + c) != 0)
                    shell = [s for s in self.shapes if isinstance(s, _PmlShell)]
                    if shell:
                        # Background replaced by a constant (PML background shell present): points outside the original shapes (pieces restored to base, shell removed) × inner-box volume fraction
                        bases = []
                        for sh in self.shapes:
                            if isinstance(sh, _PmlPiece):
                                if sh.inner:
                                    bases.append(sh.base)
                            elif not isinstance(sh, _PmlShell):
                                bases.append(sh)
                        occ = np.zeros(self._shape("E" + c), bool)
                        for sh in bases:
                            occ |= np.broadcast_to(sh.inside(X, Y, Z), occ.shape)
                        _, half = self._coords("E" + c)
                        bounds, _ = self._voxel(half)
                        m = (~occ & (self._pec_mask("E" + c) != 0)) * np.broadcast_to(
                            shell[0].box.fill(bounds), occ.shape
                        )
                else:
                    # Pole subpixel: background weight = 1 − Σ shape fill fractions
                    # (shapes non-overlapping), so material pole weights sum to 1 on interface cells; pure cells are 0/1, same as the legacy mask.
                    _, half = self._coords("E" + c)
                    bounds, _ = self._voxel(half)
                    occf = np.zeros(self._shape("E" + c))
                    for sh in self.shapes:
                        occf = occf + np.broadcast_to(sh.fill(bounds), occf.shape)
                    m = np.clip(1.0 - occf, 0.0, 1.0) * self._pec_mask("E" + c)
                    m = np.where(m < 1e-14, 0.0, m)
                if not np.any(m):
                    continue
                idx = [
                    np.nonzero(np.asarray(m).any(axis=tuple(b for b in range(3) if b != a)))[0]
                    for a in range(3)
                ]
                sl = tuple(slice(int(i.min()), int(i.max()) + 1) for i in idx)
                mb = np.ascontiguousarray(np.asarray(m)[sl], dtype=float)
                for p in self.bg_poles:
                    self.pols.append(
                        dict(
                            c=c,
                            sl=sl,
                            off=np.array([q.start for q in sl], dtype=np.int64),
                            s=np.ascontiguousarray(p.sigma * mb),
                            P=np.zeros(mb.shape, self.dtype),
                            Pp=np.zeros(mb.shape, self.dtype),
                            k=cd_coeffs(p, self.dt),
                            pole=p,
                        )
                    )

    def _pol_step(self, Df) -> None:
        """P^{n+1} from P^n, P^{n−1}, E^n (self.E not yet updated), subtracted from D^{n+1} (temporary sum field Df)."""
        for q in self.pols:
            c = q["c"]
            ginv, g1, oden, o = q["k"]
            if self.backend == "numba":
                from .fdtd3d_numba import pol_cd

                pol_cd(q["P"], q["Pp"], self.E["E" + c], q["s"], Df[c], q["off"], ginv, g1, oden, o)
                continue
            P, Pp = q["P"], q["Pp"]
            Pn = ginv * (P * (2 - oden) - g1 * Pp + o * (q["s"] * self.E["E" + c][q["sl"]]))
            Pp[...] = P
            P[...] = Pn
            Df[c][q["sl"]] -= P

    # -------------------------------------------------------------- utilities
    @staticmethod
    def _dual(d: np.ndarray, periodic: bool) -> np.ndarray:
        out = np.empty(d.size + 1)
        out[1:-1] = 0.5 * (d[:-1] + d[1:])
        if periodic:
            out[0] = out[-1] = 0.5 * (d[-1] + d[0])
        else:
            out[0], out[-1] = d[0] / 2, d[-1] / 2
        return out

    @property
    def time(self) -> float:
        return self.n * self.dt

    def _shape(self, comp: str) -> tuple[int, int, int]:
        """Component array shape: E_a is half-node along a, node elsewhere; H_a is node along a, half-node elsewhere."""
        a = AX.index(comp[1])
        if comp[0] == "E":
            return tuple(self.N[b] if b == a else self.N[b] + 1 for b in range(3))
        return tuple(self.N[b] + 1 if b == a else self.N[b] for b in range(3))

    def _coords(self, comp: str):
        a = AX.index(comp[1])
        half = [(b == a) if comp[0] == "E" else (b != a) for b in range(3)]
        return [self.gh[b] if half[b] else self.g[b] for b in range(3)], half

    def _node_bounds(self, a: int):
        """Node dual interval [x_{i−½}, x_{i+½}] (periodic axes extend half a cell at both ends)."""
        x, xh, d = self.g[a], self.gh[a], self.d[a]
        if self.per[a]:
            lo = np.concatenate([[x[0] - d[-1] / 2], xh])
            hi = np.concatenate([xh, [x[-1] + d[0] / 2]])
        else:
            lo = np.concatenate([[x[0]], xh])
            hi = np.concatenate([xh, [x[-1]]])
        return lo, hi

    def _voxel(self, half):
        """Component voxel bounds and centers (broadcast shapes for the three axes)."""
        bounds, centers = [], []
        for a in range(3):
            if half[a]:
                lo, hi, c = self.g[a][:-1], self.g[a][1:], self.gh[a]
            else:
                (lo, hi), c = self._node_bounds(a), self.g[a]
            sh = [1, 1, 1]
            sh[a] = -1
            bounds.append((lo.reshape(sh), hi.reshape(sh)))
            centers.append(c.reshape(sh))
        return bounds, centers

    def _pec_mask(self, comp: str) -> np.ndarray:
        """Mask zeroing E components on PEC faces (tangential: node-type along a non-periodic axis and at an endpoint)."""
        m = np.ones(self._shape(comp))
        a = AX.index(comp[1])
        for b in range(3):
            if b != a and not self.per[b]:
                sl = [slice(None)] * 3
                sl[b] = 0
                m[tuple(sl)] = 0
                sl[b] = -1
                m[tuple(sl)] = 0
        return m

    @staticmethod
    def _coef(sigma: np.ndarray, dt: float, a: int):
        b = sigma * dt / 2
        sh = [1, 1, 1]
        sh[a] = -1
        return ((1 - b) / (1 + b)).reshape(sh), (dt / (1 + b)).reshape(sh)

    def _fwd(self, f: np.ndarray, a: int) -> np.ndarray:
        """Node → half-node difference ∂/∂x_a (periodic axes use images)."""
        sh = [1, 1, 1]
        sh[a] = -1
        return np.diff(f, axis=a) / self.d[a].reshape(sh)

    def _bwd(self, g: np.ndarray, a: int) -> np.ndarray:
        """Half-node → node difference ∂/∂x_a, returning node length (N+1). PEC axis ends are 0; on periodic axes index 0 uses the periodic image and index N is the image."""
        shp = list(g.shape)
        shp[a] += 1
        out = np.zeros(shp, g.dtype)
        sl = lambda s: tuple(s if b == a else slice(None) for b in range(3))  # noqa: E731
        sh = [1, 1, 1]
        sh[a] = -1
        dt_ = self.dt_[a].reshape(sh)
        out[sl(slice(1, -1))] = np.diff(g, axis=a) / dt_[sl(slice(1, -1))]
        if self.per[a]:
            g0 = np.take(g, [0], axis=a)
            gl = np.take(g, [-1], axis=a) / self.ph[a]
            out[sl(slice(0, 1))] = (g0 - gl) / dt_[sl(slice(0, 1))]
            out[sl(slice(-1, None))] = out[sl(slice(0, 1))] * self.ph[a]
        return out

    def _image(self, f: np.ndarray, comp: str) -> None:
        """Periodic images on node-type axes: f[..., N, ...] = f[..., 0, ...]·phase."""
        a = AX.index(comp[1])
        node = [(b != a) if comp[0] == "E" else (b == a) for b in range(3)]
        for b in range(3):
            if self.per[b] and node[b]:
                i0 = tuple(0 if c == b else slice(None) for c in range(3))
                iN = tuple(-1 if c == b else slice(None) for c in range(3))
                f[iN] = f[i0] * self.ph[b]

    def _image_layer(self, f: np.ndarray, comp: str, i: int) -> None:
        """Write periodic images only for the layer at x index i (y, z directions; same formula and order as _image, bitwise-identical)."""
        a = AX.index(comp[1])
        node = [(b != a) if comp[0] == "E" else (b == a) for b in range(3)]
        L = f[i]
        for b in (1, 2):
            if self.per[b] and node[b]:
                i0 = tuple(0 if c == b - 1 else slice(None) for c in range(2))
                iN = tuple(-1 if c == b - 1 else slice(None) for c in range(2))
                L[iN] = L[i0] * self.ph[b]

    def _pair_sum(self, D: np.ndarray, a: int) -> np.ndarray:
        """Half-node quantity → node: S[n] = D[n] + D[n−1] (phase on periodic axes; PEC endpoints take one side only, where u = 0)."""
        shp = list(D.shape)
        shp[a] += 1
        S = np.empty(shp, D.dtype)
        sl = lambda s: tuple(s if b == a else slice(None) for b in range(3))  # noqa: E731
        S[sl(slice(1, -1))] = np.take(D, range(1, D.shape[a]), axis=a) + np.take(
            D, range(0, D.shape[a] - 1), axis=a
        )
        d0, dl = np.take(D, [0], axis=a), np.take(D, [-1], axis=a)
        if self.per[a]:
            S[sl(slice(0, 1))] = d0 + dl / self.ph[a]
            S[sl(slice(-1, None))] = S[sl(slice(0, 1))] * self.ph[a]
        else:
            S[sl(slice(0, 1))], S[sl(slice(-1, None))] = d0, dl
        return S

    # -------------------------------------------------------------- fields and ε
    # ---------------------------------------------------------- Anchoring (pole_avg='anchor', experimental mode)
    def _anchor_fc(self):
        """Anchor frequency: KernelConfig.pole_fc (frontend sets it to the source center frequency in build) > PML constant-ε evaluation frequency > 1/1.55 (with warning)."""
        v = self.cfg.pole_fc
        if v:
            return float(v)
        info = getattr(self, "pml_mat_info", None)
        if info and info.get("fc"):
            return float(info["fc"])
        import warnings

        warnings.warn(
            "pole_avg=anchor without pole_fc: anchoring at 1/1.55 1/um",
            RuntimeWarning,
            stacklevel=3,
        )
        return 1.0 / 1.55

    def _anchor_mutations(self, fc):
        """Anchoring 'ε∞ → Re ε(fc)' replacement table: [(object, original eps, ε_c)] (including _PmlPiece bases), plus background (original, ε_c). None if no poles."""
        from .dispersion import eps_total

        muts, seen = [], set()

        def add(o):
            ps = tuple(getattr(o, "poles", ()) or ())
            if not ps or id(o) in seen:
                return
            seen.add(id(o))
            e0 = float(o.eps)
            muts.append((o, e0, float(np.real(eps_total(e0, ps, fc)))))

        for s in self.shapes:
            add(s)
            b = getattr(s, "base", None)
            if b is not None:
                add(b)
        bg = None
        if self.bg_poles:
            bg = (self.eps_bg, float(np.real(eps_total(self.eps_bg, tuple(self.bg_poles), fc))))
        if not muts and bg is None:
            return None
        return muts, bg

    def _anchor_swap(self, M, to_c):
        muts, bg = M
        for o, e0, ec in muts:
            object.__setattr__(o, "eps", ec if to_c else e0)
        if bg is not None:
            self.eps_bg = bg[1] if to_c else bg[0]

    def _setup_eps_anchor(self, M) -> None:
        """In interface voxels, replace Kottke's ⟨1/ε⟩ with 1/(⟨1/ε_c⟩⁻¹ − ⟨χ_c⟩), keeping ⟨ε∞⟩ (ε_c = Re ε(fc), χ_c = ε_c − ε∞,
        ⟨χ_c⟩ = ⟨ε_c⟩ − ⟨ε∞⟩). Combined with 'fill' poles, the per-voxel tensor ε∞,eff + ⟨χ(ω)⟩·I equals Kottke(ε(fc)) exactly at fc.
        Voxels with ⟨χ_c⟩ = 0 (interfaces between non-dispersive materials) keep their original values (bitwise)."""
        if self.cfg.setup_nb and self.averaging != "stair":
            from . import _setupnb

            if _setupnb.setup_eps_anchor(self, M):
                return
        sh = self.shapes

        def avg(bounds, centers):
            m1, mi, n, partial = cell_average3(sh, self.eps_bg, bounds, centers)
            self._anchor_swap(M, True)
            try:
                m1c, mic, _, _ = cell_average3(sh, self.eps_bg, bounds, centers)
            finally:
                self._anchor_swap(M, False)
            x = m1c - m1
            mi2 = np.where(partial & (x != 0), 1.0 / (1.0 / np.where(partial, mic, 1.0) - x), mi)
            return m1, mi2, n, partial

        self.inv = {}
        for c in ("Ex", "Ey", "Ez"):
            a = AX.index(c[1])
            _, half = self._coords(c)
            bounds, centers = self._voxel(half)
            m1, mi, n, partial = avg(bounds, centers)
            n2 = n[a] ** 2
            inv = np.where(partial, n2 * mi + (1 - n2) / m1, 1.0 / m1)
            self.inv[c] = np.broadcast_to(inv, self._shape(c)) * self._pec_mask(c)
        self.u = {}
        if self.averaging == "subpixel":
            bounds, centers = self._voxel([False, False, False])
            m1, mi, n, partial = avg(bounds, centers)
            shp = tuple(self.N[b] + 1 for b in range(3))
            for p, q in ((0, 1), (0, 2), (1, 2)):
                u = np.broadcast_to(
                    np.where(partial, n[p] * n[q] * (mi - 1.0 / m1), 0.0), shp
                ).copy()
                for b in range(3):
                    i0 = tuple(0 if c == b else slice(None) for c in range(3))
                    iN = tuple(-1 if c == b else slice(None) for c in range(3))
                    if self.per[b]:
                        u[iN] = u[i0]
                    else:
                        u[i0] = 0.0
                        u[iN] = 0.0
                if np.any(u != 0):
                    self.u[(p, q)] = u
        self.offdiag = bool(self.u)

    def _setup_eps(self) -> None:
        """Diagonal ε⁻¹ table inv and off-diagonal u (split out of _setup; formulas and order unchanged; recalled when fc follows a source)."""
        if self.averaging != "stair" and pole_avg_mode(self.cfg) == "anchor":
            M = self._anchor_mutations(self._anchor_fc())
            if M is not None:
                self._setup_eps_anchor(M)
                return
        if self.cfg.setup_nb and self.averaging != "stair":
            from . import _setupnb

            if _setupnb.setup_eps(self):
                return
        sh, sb = self.shapes, self.eps_bg
        self.inv = {}
        for c in ("Ex", "Ey", "Ez"):
            a = AX.index(c[1])
            (cx, cy, cz), half = self._coords(c)
            X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij", sparse=True)
            if self.averaging == "stair":
                inv = 1.0 / point_eps3(sh, sb, X, Y, Z)
            else:
                bounds, centers = self._voxel(half)
                m1, mi, n, partial = cell_average3(sh, sb, bounds, centers)
                n2 = n[a] ** 2
                inv = np.where(partial, n2 * mi + (1 - n2) / m1, 1.0 / m1)
            self.inv[c] = np.broadcast_to(inv, self._shape(c)) * self._pec_mask(c)
        # off-diagonal entries (nodes)
        self.u = {}
        if self.averaging == "subpixel":
            bounds, centers = self._voxel([False, False, False])
            m1, mi, n, partial = cell_average3(sh, sb, bounds, centers)
            shp = tuple(self.N[b] + 1 for b in range(3))
            for p, q in ((0, 1), (0, 2), (1, 2)):
                u = np.broadcast_to(
                    np.where(partial, n[p] * n[q] * (mi - 1.0 / m1), 0.0), shp
                ).copy()
                for b in range(3):
                    i0 = tuple(0 if c == b else slice(None) for c in range(3))
                    iN = tuple(-1 if c == b else slice(None) for c in range(3))
                    if self.per[b]:
                        u[iN] = u[i0]
                    else:
                        u[i0] = 0.0
                        u[iN] = 0.0
                if np.any(u != 0):
                    self.u[(p, q)] = u
        self.offdiag = bool(self.u)

    def _setup(self) -> None:
        self._setup_eps()
        dt = self.dt
        # Fields: each component split into two derivative-direction parts (Berenger)
        z = lambda c: np.zeros(self._shape(c), self.dtype)  # noqa: E731
        self.E = {c: z(c) for c in ("Ex", "Ey", "Ez")}
        self.Ds = {}
        self.Hs = {}
        self.cD, self.cH = {}, {}
        for c in ("x", "y", "z"):
            a = AX.index(c)
            for b in range(3):
                if b == a:
                    continue
                self.Ds[(c, b)] = z("E" + c)
                self.Hs[(c, b)] = z("H" + c)
                self.cD[(c, b)] = self._coef(self.se[b], dt, b)
                self.cH[(c, b)] = self._coef(self.sm[b], dt, b)

    def D(self, c: str) -> np.ndarray:
        if self.pml_split == "pml":
            return self.Dfull[c]
        a = AX.index(c)
        b1, b2 = [b for b in range(3) if b != a]
        return self.Ds[(c, b1)] + self.Ds[(c, b2)]

    def H(self, c: str) -> np.ndarray:
        if self.pml_split == "pml":
            return self.Hfull[c]
        a = AX.index(c)
        b1, b2 = [b for b in range(3) if b != a]
        return self.Hs[(c, b1)] + self.Hs[(c, b2)]

    def field(self, comp: str) -> np.ndarray:
        return self.E[comp] if comp[0] == "E" else self.H(comp[1])

    # -------------------------------------------------------------- sources and monitors
    def _pml_mat_follow(self, f) -> bool:
        """fc follows source: when fc is unset ('auto'), the first source's center frequency f becomes the evaluation
        frequency of the PML constant ε; before stepping starts, shapes are re-split at f and inv/u and polarization tables recomputed.
        Later sources whose center frequency differs by > 5 % only warn (PML can take only one fc). Once stepping has started (or a
        backend is ready), no recompute, warning only. Returns whether a recompute happened."""
        import warnings

        if self.pml_mat != "const" or self._pml_mat_fc_src != "auto" or f is None:
            return False
        f = float(f)
        if not (np.isfinite(f) and f > 0):
            return False
        if self._pml_mat_followed is not None:
            if abs(f - self._pml_mat_followed) > 0.05 * self._pml_mat_followed:
                warnings.warn(
                    f"source center {f:.6g} differs > 5% from the PML constant-eps frequency {self._pml_mat_followed:.6g}; "
                    "for multi-band sources set --kernel pml_mat_fc=... (LFDTD_KERNEL__PML_MAT_FC) explicitly",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return False
        self._pml_mat_followed = f
        if self._pml_mat_src is None or self.pml_mat_info is None or f == self.pml_mat_info["fc"]:
            return False
        if self.n != 0 or "_gpu" in self.__dict__ or "_inv" in self.__dict__:
            warnings.warn(
                "stepping started: PML constant-eps frequency no longer follows the source (stays %.6g)"
                % self.pml_mat_info["fc"],
                RuntimeWarning,
                stacklevel=3,
            )
            return False
        lines, pml, orig = self._pml_mat_src
        self.shapes, self._pml_box, self.pml_mat_info = pml_mat_split(
            lines, pml, orig, self.eps_bg, self.bg_poles, self.dt, f
        )
        self._setup_eps()
        self._setup_pols()
        return True

    @staticmethod
    def _src_f0(pulse):
        return getattr(pulse, "f0", None)

    def _weights(self, comp: str, p) -> list[tuple[tuple[int, int, int], float]]:
        (cx, cy, cz), _ = self._coords(comp)
        return [
            ((i, j, k), wi * wj * wk)
            for i, wi in point_weights(cx, p[0])
            for j, wj in point_weights(cy, p[1])
            for k, wk in point_weights(cz, p[2])
        ]

    def _cell_volume(self, comp: str, idx) -> float:
        _, half = self._coords(comp)
        v = 1.0
        for b in range(3):
            v *= self.d[b][idx[b]] if half[b] else self.dt_[b][idx[b]]
        return v

    def add_point_source(self, comp: str, pos, pulse: Callable, amplitude: complex = 1.0) -> None:
        """Point source: comp = 'Ex'/'Ey'/'Ez' (electric current J) or 'Hx'/'Hy'/'Hz' (magnetic current M). Trilinear deposition, divided by component voxel volume."""
        self._pml_mat_follow(self._src_f0(pulse))
        nodes = [(idx, w / self._cell_volume(comp, idx)) for idx, w in self._weights(comp, pos)]
        self.sources.append(dict(comp=comp, nodes=nodes, pulse=pulse, amp=amplitude))

    def add_plane_source(
        self, comp: str, axis: str, pos: float, pulse: Callable, amplitude: complex = 1.0
    ) -> None:
        """Sheet source: spans both transverse axes on the plane axis = pos (may enter PML), uniform surface density, periodic axes
        multiplied by exp(2πi·k·x). comp must be perpendicular to axis (e.g. axis='x' → comp in Ey, Ez, Hy, Hz)."""
        self._pml_mat_follow(self._src_f0(pulse))
        a = AX.index(axis)
        if AX.index(comp[1]) == a:
            raise ValueError("Sheet source component must be parallel to the plane")
        (cs), half = self._coords(comp)
        nodes = []
        for i, wi in point_weights(cs[a], pos):
            norm = self.d[a][i] if half[a] else self.dt_[a][i]
            rng = []
            for b in range(3):
                if b == a:
                    continue
                n = cs[b].size
                if half[b]:
                    rng.append(range(n))
                elif self.per[b]:
                    rng.append(range(n - 1))  # exclude image
                else:
                    rng.append(range(1, n - 1) if comp[0] == "E" else range(n))
            b1, b2 = [b for b in range(3) if b != a]
            for j in rng[0]:
                for k in rng[1]:
                    idx = [0, 0, 0]
                    idx[a], idx[b1], idx[b2] = i, j, k
                    phase = (
                        np.exp(2j * np.pi * (self.k[b1] * cs[b1][j] + self.k[b2] * cs[b2][k]))
                        if any(self.per)
                        else 1.0
                    )
                    nodes.append((tuple(idx), wi / norm * phase))
        self.sources.append(dict(comp=comp, nodes=nodes, pulse=pulse, amp=amplitude))

    def add_mode_source(self, src: dict, off=(0, 0, 0)) -> int:
        """Broadband mode source (result of modes3d.mode_source_data, global indices; local index = global − off).
        Port cross-section at node k along a, TF/SF one-way injection toward +a: E_c^inc, E_b^inc → magnetic currents at half-node
        k−½, M_b = E_c, M_c = −E_b; H_b^inc, H_c^inc(k−½) → electric currents at node k, J_c = H_b, J_b = −H_c. Only nodes inside
        local arrays are placed; returns the number of sources added. Injection direction comes in via src['pats'] (mode_source_data's
        dir=±1 already flips H and conjugates the half-node phase in the template); positions and signs here work for both directions;
        src['dir'] is diagnostic only."""
        self._pml_mat_follow(src.get("f0", float(np.mean(src["fq"])) if src.get("fq") else None))
        a = src["axis"]
        b, c = (a + 1) % 3, (a + 2) % 3
        k = src["k"]
        b0, b1, c0, c1 = src["win"]
        spec = {
            "Eb": ("H", c, k - 1, -1.0, (True, False)),
            "Ec": ("H", b, k - 1, +1.0, (False, True)),
            "Hb": ("E", c, k, +1.0, (False, True)),
            "Hc": ("E", b, k, -1.0, (True, False)),
        }
        n_added = 0
        for comp, w2, tp in src["pats"]:
            kind, ax, ka, sgn, (bh, ch) = spec[comp]
            name = kind + AX[ax]
            shp = self._shape(name)
            kl = ka - off[a]
            if not (0 <= kl < shp[a]):
                continue
            norm = self.d[a][kl] if kind == "H" else self.dt_[a][kl]
            jb = np.arange(b0, b1 if bh else b1 + 1)
            jc = np.arange(c0, c1 if ch else c1 + 1)
            assert w2.shape == (jb.size, jc.size)
            lb, lc = jb - off[b], jc - off[c]
            mb = (lb >= 0) & (lb < shp[b])
            mc = (lc >= 0) & (lc < shp[c])
            if not mb.any() or not mc.any():
                continue
            nodes = []
            for p in np.nonzero(mb)[0]:
                for q in np.nonzero(mc)[0]:
                    idx = [0, 0, 0]
                    idx[a], idx[b], idx[c] = kl, int(lb[p]), int(lc[q])
                    nodes.append((tuple(idx), sgn * float(w2[p, q]) / norm))
            self.sources.append(dict(comp=name, nodes=nodes, pulse=tp, amp=1.0))
            n_added += 1
        return n_added

    def add_gaussian_source(
        self, axis, pos, waist, center, pulse, amplitude=1.0, eps_bg=None, tilt=(0.0, 0.0), pol="b"
    ) -> dict:
        """Gaussian beam source (fiber input of an edge coupler), one-way injection along +axis, reusing add_mode_source's TF/SF and broadband template.

        axis: 'x'/'y'/'z' or 0/1/2; pos: injection-plane coordinate (must lie on a grid line with equal a-direction steps on both sides);
        waist: 1/e² intensity radius = 1/e field radius w0 (µm), the injection plane is the beam waist; center: (b0, c0) transverse
        coordinates, b = axis+1, c = axis+2 (cyclic order; axis='x' → (y, z)); pulse: GaussianPulse.
        pol: transverse E direction, 'b' (default)/'c', or an axis name (must be b or c; axis='x' → 'y' = b, 'z' = c).
        tilt = (θ_b, θ_c) (degrees): propagation direction deviation from +a, defined via direction cosines:
        k_b = n·ω̃·sinθ_b, k_c = n·ω̃·sinθ_c, k_a = √(n²ω̃² − k_b² − k_c²) (same angle at every frequency).
        Fields (injection plane): E_t = amplitude·G(r)·exp(i(k_b(b−b0) + k_c(c−c0))) along pol;
        H_t from the central plane-wave relation H = k×E/ω̃, E_a fixed by ∇·E = 0 (E_a = −(k_b E_b + k_c E_c)/k_a):
          pol = b: H_c = E_b·(k_a² + k_b²)/(k_a ω̃), H_b = −E_b·k_b k_c/(k_a ω̃);
          pol = c: H_b = −E_c·(k_a² + k_c²)/(k_a ω̃), H_c = E_c·k_b k_c/(k_a ω̃).
        At normal incidence this reduces to H_c = n·E_b (pol = b) / H_b = −n·E_c (pol = c), i.e. H = (1/Z)·n̂×E, Z = 1/n (Meep units).
        Paraxial approximation (good for w0 ≫ λ/n; same approximation as at normal incidence). Note the given E is transverse: when
        tilted, total |E| = |E_t|/cos and power through the injection plane is 1/cosθ times the normal-incidence value (θ = total tilt).
        eps_bg defaults to Sim3D's background ε (self.eps_bg, i.e. background at the injection plane); background dispersion poles
        (bg_poles) are not included in Z. H phase at k−½ uses the discrete plane-wave β: (2/Δa)·sin(βΔa/2) = k_a (= n·ω̃ at normal
        incidence, same convention as mode_source_data). Transverse periodic (Bloch) axes: NotImplementedError.
        Returns a diagnostic dict (rank, svd_resid, win, k, etc.)."""
        from .modes3d import _broadband_pats

        self._pml_mat_follow(self._src_f0(pulse))
        a = AX.index(axis) if isinstance(axis, str) else int(axis)
        b, c = (a + 1) % 3, (a + 2) % 3
        if pol in ("b", AX[b]):
            pc = False
        elif pol in ("c", AX[c]):
            pc = True
        else:
            raise ValueError(f"pol must be 'b', 'c', or transverse axis {AX[b]!r} / {AX[c]!r}")
        th_b, th_c = (float(np.radians(t)) for t in tilt)
        sb_, sc_ = np.sin(th_b), np.sin(th_c)
        if sb_**2 + sc_**2 >= 1.0 or max(abs(th_b), abs(th_c)) >= np.pi / 2:
            raise ValueError("tilt is too large: sin^2(theta_b) + sin^2(theta_c) must be < 1")
        tilted = (th_b, th_c) != (0.0, 0.0)
        if self.per[b] or self.per[c]:
            raise NotImplementedError(
                "Transverse axes of a Gaussian beam source cannot be Bloch periodic"
            )
        if self.per[a]:
            raise ValueError("Injection axis cannot be periodic")
        if waist <= 0:
            raise ValueError("waist must be positive")
        kk = int(np.argmin(np.abs(self.g[a] - pos)))
        if abs(self.g[a][kk] - pos) > 1e-9 * max(1.0, abs(pos)):
            raise ValueError("Injection plane must lie on a grid line")
        if not (1 <= kk <= self.N[a] - 1):
            raise ValueError("Injection plane must lie inside the interior along axis a")
        da = float(self.d[a][kk])
        # Tolerance includes a coordinate-magnitude term (same as modes3d.plane_data): at large |x| the floating-point step difference is a few ulp(x)
        tol = 1e-12 * da + 8 * np.finfo(float).eps * max(
            abs(self.g[a][kk - 1]), abs(self.g[a][kk + 1])
        )
        if abs(self.d[a][kk - 1] - da) > tol:
            raise ValueError(
                "Grid spacing along axis a must be equal on both sides of the injection plane"
            )
        eps = self.eps_bg if eps_bg is None else float(eps_bg)
        n = float(np.sqrt(eps))
        cb, cc = float(center[0]), float(center[1])
        w0 = float(waist)
        # Window: intersection of transverse interior nodes [1, N−1] with |r − r0| ≤ 6·w0 (exp(−36) ≈ 2e−16)
        rcut = 6.0 * w0

        def span(ax, c0):
            x = self.g[ax]
            ok = np.nonzero((x >= c0 - rcut) & (x <= c0 + rcut))[0]
            lo = max(1, int(ok[0]) - 1) if ok.size else 1
            hi = min(self.N[ax] - 1, int(ok[-1]) + 1) if ok.size else self.N[ax] - 1
            if hi <= lo:
                raise ValueError("Gaussian beam lies outside the simulation domain")
            return lo, hi

        b0, b1 = span(b, cb)
        c0, c1 = span(c, cc)
        shb, shc = (b1 - b0, c1 - c0 + 1), (b1 - b0 + 1, c1 - c0)
        nq, nsig, tol = 9, 3.0, 1e-9
        fq = pulse.f0 + nsig * pulse.df * np.cos(np.pi * (np.arange(nq) + 0.5) / nq)[::-1]
        if not tilted and not pc:
            # Normal incidence, polarization along b: formula identical verbatim to the 12-09 first version (bitwise unchanged)
            yb = self.gh[b][b0:b1]  # E_b / H_c: b half-node, c node
            zc = self.g[c][c0 : c1 + 1]
            G = amplitude * np.exp(-((yb[:, None] - cb) ** 2 + (zc[None, :] - cc) ** 2) / w0**2)
            zero = np.zeros(shc, complex)
            mods = []
            for f in fq:
                wt = (2 / self.dt) * np.sin(np.pi * f * self.dt)
                arg = n * wt * da / 2
                if arg >= 1.0:
                    raise ValueError(
                        f"Frequency {f} exceeds discrete plane-wave propagation band for da = {da}"
                    )
                beta = (2 / da) * np.arcsin(arg)
                mods.append(
                    dict(
                        eb=G.astype(complex),
                        ec=zero,
                        hb=zero,
                        hc=(n * G).astype(complex),
                        beta=beta,
                        neff=float(beta / (2 * np.pi * f)),
                    )
                )
        else:
            # E_b / H_c at (b half-node, c node); E_c / H_b at (b node, c half-node)
            pb_ = (self.gh[b][b0:b1][:, None] - cb, self.g[c][c0 : c1 + 1][None, :] - cc)
            pc_ = (self.g[b][b0 : b1 + 1][:, None] - cb, self.gh[c][c0:c1][None, :] - cc)
            Gb = amplitude * np.exp(-(pb_[0] ** 2 + pb_[1] ** 2) / w0**2)
            Gc = amplitude * np.exp(-(pc_[0] ** 2 + pc_[1] ** 2) / w0**2)
            mods = []
            for f in fq:
                wt = (2 / self.dt) * np.sin(np.pi * f * self.dt)
                kb_, kc_ = n * wt * sb_, n * wt * sc_
                ka_ = np.sqrt(max((n * wt) ** 2 - kb_**2 - kc_**2, 0.0))
                arg = ka_ * da / 2
                if arg >= 1.0:
                    raise ValueError(
                        f"Frequency {f} exceeds discrete plane-wave propagation band for da = {da}"
                    )
                beta = (2 / da) * np.arcsin(arg)
                ph_b = np.exp(1j * (kb_ * pb_[0] + kc_ * pb_[1]))  # at E_b positions
                ph_c = np.exp(1j * (kb_ * pc_[0] + kc_ * pc_[1]))  # at E_c positions
                if not pc:
                    eb = Gb * ph_b
                    ec = np.zeros(shc, complex)
                    hc = eb * (ka_**2 + kb_**2) / (ka_ * wt)
                    hb = -(Gc * ph_c) * kb_ * kc_ / (ka_ * wt)
                else:
                    ec = Gc * ph_c
                    eb = np.zeros(shb, complex)
                    hb = -ec * (ka_**2 + kc_**2) / (ka_ * wt)
                    hc = (Gb * ph_b) * kb_ * kc_ / (ka_ * wt)
                mods.append(
                    dict(
                        eb=eb.astype(complex),
                        ec=ec.astype(complex),
                        hb=hb.astype(complex),
                        hc=hc.astype(complex),
                        beta=beta,
                        neff=float(beta / (2 * np.pi * f)),
                    )
                )
        out = _broadband_pats(shb, shc, self.dt, da, pulse, fq, mods, nq, nsig, tol)
        out.update(
            win=(b0, b1, c0, c1),
            axis=a,
            k=kk,
            pol=AX[c] if pc else AX[b],
            tilt=(float(tilt[0]), float(tilt[1])),
        )
        out["n_added"] = self.add_mode_source(out)
        return out

    def probe(self, comp: str, pos) -> Callable[[], complex]:
        w = self._weights(comp, pos)
        return lambda: sum(c * self.field(comp)[idx] for idx, c in w)

    def add_flux_plane(
        self, name: str, axis: str, pos: float, freqs: Sequence[float], lo=None, hi=None
    ) -> _PlaneDFT:
        """Flux plane with normal axis (flux taken along +axis); pos must lie on a grid line. lo/hi: ranges on the two transverse
        axes (b, c) (default full length; one period on periodic axes). Node directions use trapezoidal weights; half-node directions
        take only cells fully inside the range."""
        a = AX.index(axis)
        b, c = (a + 1) % 3, (a + 2) % 3
        kk = int(np.argmin(np.abs(self.g[a] - pos)))
        if abs(self.g[a][kk] - pos) > 1e-9 * max(1.0, abs(pos)):
            raise ValueError("Flux plane must lie on a grid line")
        if self.per[a] or kk == 0 or kk == self.N[a]:
            raise ValueError("Flux plane must lie inside the interior along a non-periodic axis")
        rng = {
            b: (lo[0], hi[0]) if lo is not None else (None, None),
            c: (lo[1], hi[1]) if lo is not None else (None, None),
        }

        def sel(ax, half):
            x = self.g[ax]
            l = x[0] if rng[ax][0] is None else rng[ax][0]
            h = x[-1] if rng[ax][1] is None else rng[ax][1]
            if half:
                cen, wid = self.gh[ax], self.d[ax]
                idx = np.nonzero((cen - wid / 2 >= l - 1e-9) & (cen + wid / 2 <= h + 1e-9))[0]
                return idx, wid[idx]
            if self.per[ax] and rng[ax][0] is None:
                idx = np.arange(self.N[ax])
                return idx, self.dt_[ax][idx]
            idx = np.nonzero((x >= l - 1e-9) & (x <= h + 1e-9))[0]
            cc = x[idx]
            mid = 0.5 * (cc[1:] + cc[:-1])
            return idx, np.diff(np.concatenate([[cc[0]], mid, [cc[-1]]]))

        # (E_b, H_c): half-node along b, node along c; (E_c, H_b): node along b, half-node along c
        ib, wb = sel(b, True)
        jc, wc = sel(c, False)
        ib2, wb2 = sel(b, False)
        jc2, wc2 = sel(c, True)
        mon = _PlaneDFT(a, kk, (ib, jc), (ib2, jc2), np.outer(wb, wc), np.outer(wb2, wc2), freqs)
        mon.hw = edge_interp_weights(self.g[a], kk)
        # Planes identical to an existing one (same axis, layer, selection, frequencies) share accumulator arrays and accumulate once per step (bitwise-identical results)
        for o in self.planes.values():
            if (
                not getattr(o, "_alias", False)
                and o.axis == a
                and o.index == kk
                and o.hw == mon.hw
                and np.array_equal(o.freqs, mon.freqs)
                and all(
                    np.array_equal(x, y) for x, y in zip(o.sel_b + o.sel_c, mon.sel_b + mon.sel_c)
                )
            ):
                mon.Eb, mon.Hc, mon.Ec, mon.Hb = o.Eb, o.Hc, o.Ec, o.Hb
                mon._alias = True
                break
        self.planes[name] = mon
        return mon

    @staticmethod
    def _sel64(m):
        if not hasattr(m, "_s64"):
            m._s64 = tuple(
                tuple(np.ascontiguousarray(x, dtype=np.int64) for x in s)
                for s in (m.sel_b, m.sel_c)
            )
        return m._s64

    def _dft_w(self, t: float, half: bool):
        """DFT accumulation decimation (LFDTD_DFT_DECIM, default 1): returns this step's weight (dt·D), or None when not accumulating.
        D = 1 returns self.dt, bitwise unchanged."""
        D = getattr(self, "_dft_decim", None)
        if D is None:
            D = self._dft_decim = max(1, int(self.cfg.dft_decim))
        if D == 1:
            return self.dt
        k = int(round(t / self.dt - (0.5 if half else 0.0)))
        return None if k % D else self.dt * D

    def _acc_H(self, t: float, Hf=None, part: str | None = None) -> None:
        wdt = self._dft_w(t, True)
        if wdt is None:
            return
        for m in self.planes.values():
            if getattr(m, "_alias", False):
                continue
            if (
                self.backend == "cpp"
            ):  # interpolate and accumulate only on the selection (not the whole plane)
                from .fdtd3d_cpp import dft_plane

                a = m.axis
                b, c = AX[(a + 1) % 3], AX[(a + 2) % 3]
                Hc, Hb = (self.H(c), self.H(b)) if Hf is None else (Hf[c], Hf[b])
                p1 = np.exp(2j * np.pi * m.freqs * t) * wdt
                (ib, jc), (ib2, jc2) = self._sel64(m)
                wm, wp = m.hw
                if part is None:
                    dft_plane(m.Hc, p1, Hc, a, m.index, ib, jc, wm, wp, True)
                    dft_plane(m.Hb, p1, Hb, a, m.index, ib2, jc2, wm, wp, True)
                elif a != 0 or part == "own":
                    xr = (0, self._cpp_xe) if part == "own" else (self._cpp_xe, 1 << 62)
                    xs = None if a == 0 else (1 if a == 1 else 0)
                    dft_plane(m.Hc, p1, Hc, a, m.index, ib, jc, wm, wp, True, xsel=xs, xr=xr)
                    dft_plane(m.Hb, p1, Hb, a, m.index, ib2, jc2, wm, wp, True, xsel=xs, xr=xr)
                continue
            ph = np.exp(2j * np.pi * m.freqs * t)[:, None, None] * wdt
            a = m.axis
            b, c = AX[(a + 1) % 3], AX[(a + 2) % 3]
            wm, wp = m.hw
            Hc, Hb = (self.H(c), self.H(b)) if Hf is None else (Hf[c], Hf[b])
            hc = wm * _plane(Hc, a, m.index - 1) + wp * _plane(Hc, a, m.index)
            hb = wm * _plane(Hb, a, m.index - 1) + wp * _plane(Hb, a, m.index)
            if self.backend in ("numba", "cpp"):
                from .fdtd3d_numba import dft_acc

                p1 = ph[:, 0, 0].astype(complex)
                dft_acc(m.Hc, p1, np.ascontiguousarray(hc[np.ix_(*m.sel_b)], dtype=complex))
                dft_acc(m.Hb, p1, np.ascontiguousarray(hb[np.ix_(*m.sel_c)], dtype=complex))
                continue
            m.Hc += ph * hc[np.ix_(*m.sel_b)][None]
            m.Hb += ph * hb[np.ix_(*m.sel_c)][None]

    def _acc_E(self, t: float, part: str | None = None) -> None:
        wdt = self._dft_w(t, False)
        if wdt is None:
            return
        for m in self.planes.values():
            if getattr(m, "_alias", False):
                continue
            if self.backend == "cpp":
                from .fdtd3d_cpp import dft_plane, dft_plane_ee

                a = m.axis
                b, c = AX[(a + 1) % 3], AX[(a + 2) % 3]
                p1 = np.exp(2j * np.pi * m.freqs * t) * wdt
                (ib, jc), (ib2, jc2) = self._sel64(m)
                if (
                    part is not None and a == 0 and part == "ghost"
                ):  # x-normal planes live only on owned layers, i.e. 'own'
                    continue
                xs, xr = None, None
                if part is not None and a != 0:
                    # 'own': x index < xe (this rank's layers); 'ghost': x index ≥ xe (layers exchanged from the right neighbor). For a = 1, x is the jc dimension
                    xr = (0, self._cpp_xe) if part == "own" else (self._cpp_xe, 1 << 62)
                    xs = 1 if a == 1 else 0
                if (
                    self._cpp_ee
                ):  # E not materialized: E values computed on the fly from the read view
                    dft_plane_ee(m.Eb, p1, self._cpp_ev[b], a, m.index, ib, jc, xsel=xs, xr=xr)
                    dft_plane_ee(m.Ec, p1, self._cpp_ev[c], a, m.index, ib2, jc2, xsel=xs, xr=xr)
                else:
                    Er = self.__dict__.get("_Eraw", self.E)
                    dft_plane(m.Eb, p1, Er["E" + b], a, m.index, ib, jc, xsel=xs, xr=xr)
                    dft_plane(m.Ec, p1, Er["E" + c], a, m.index, ib2, jc2, xsel=xs, xr=xr)
                continue
            ph = np.exp(2j * np.pi * m.freqs * t)[:, None, None] * wdt
            a = m.axis
            b, c = AX[(a + 1) % 3], AX[(a + 2) % 3]
            if self.backend in ("numba", "cpp"):
                from .fdtd3d_numba import dft_acc

                p1 = ph[:, 0, 0].astype(complex)
                dft_acc(
                    m.Eb,
                    p1,
                    np.ascontiguousarray(
                        _plane(self.E["E" + b], a, m.index)[np.ix_(*m.sel_b)], dtype=complex
                    ),
                )
                dft_acc(
                    m.Ec,
                    p1,
                    np.ascontiguousarray(
                        _plane(self.E["E" + c], a, m.index)[np.ix_(*m.sel_c)], dtype=complex
                    ),
                )
                continue
            m.Eb += ph * _plane(self.E["E" + b], a, m.index)[np.ix_(*m.sel_b)][None]
            m.Ec += ph * _plane(self.E["E" + c], a, m.index)[np.ix_(*m.sel_c)][None]

    # -------------------------------------------------------------- time stepping
    # Signs of split parts (component, derivative axis): ∂H_a/∂t = −(∇×E)_a, ∂D_a/∂t = +(∇×H)_a
    # (∇×F)_x = ∂y Fz − ∂z Fy, (∇×F)_y = ∂z Fx − ∂x Fz, (∇×F)_z = ∂x Fy − ∂y Fx
    _CURL = {
        ("x", 1): ("z", +1),
        ("x", 2): ("y", -1),
        ("y", 2): ("x", +1),
        ("y", 0): ("z", -1),
        ("z", 0): ("y", +1),
        ("z", 1): ("x", -1),
    }

    def step(self) -> None:
        if self.backend == "gpu":
            from . import fdtd3d_gpu

            fdtd3d_gpu.step(self)
            return
        if self.backend in ("numba", "cpp"):
            if not (self.pml_split == "full" and getattr(self, "pml_disp", "off") == "cfs"):
                self._step_numba()
                return
            # CFS + full split (numba backend defaults to pml_split='full'): use the numpy reference below
        th = (self.n + 0.5) * self.dt
        cfs = getattr(self, "pml_disp", "off") == "cfs"
        # H
        for (c, b), Hp in self.Hs.items():
            src, sgn = self._CURL[(c, b)]
            if cfs:  # CFS: H_b' = H_b − s·Δt·(g − ψ'), ψ' = cψ·ψ + cg·g (see _setup_cfs)
                g = self._fwd(self.E["E" + src], b)
                cp, cg = (
                    np.reshape(x, [-1 if d == b else 1 for d in range(3)])
                    for x in self._cfsH[(c, b)]
                )
                psi = self.Hpsi[(c, b)]
                psi[...] = cp * psi + cg * g
                Hp -= (sgn * self.dt) * (g - psi)
                continue
            ca, cb = self.cH[(c, b)]
            Hp *= ca
            Hp -= sgn * cb * self._fwd(self.E["E" + src], b)
        for s in self.sources:
            if s["comp"][0] == "H":
                v = s["amp"] * s["pulse"](self.n * self.dt)
                key = self._split_key(s["comp"][1])
                cb = self.cH[key][1]
                for idx, w in s["nodes"]:
                    self.Hs[key][idx] -= np.ravel(cb)[idx[key[1]]] * w * v
        if self.planes:
            self._acc_H(th)
        Hf = {c: self.H(c) for c in AX}
        # D
        for (c, b), Dp in self.Ds.items():
            src, sgn = self._CURL[(c, b)]
            if cfs:
                g = self._bwd(Hf[src], b)
                cp, cg = (
                    np.reshape(x, [-1 if d == b else 1 for d in range(3)])
                    for x in self._cfsD[(c, b)]
                )
                psi = self.Dpsi[(c, b)]
                psi[...] = cp * psi + cg * g
                Dp += (sgn * self.dt) * (g - psi)
                continue
            ca, cb = self.cD[(c, b)]
            Dp *= ca
            Dp += sgn * cb * self._bwd(Hf[src], b)
        for s in self.sources:
            if s["comp"][0] == "E":
                v = s["amp"] * s["pulse"](th)
                key = self._split_key(s["comp"][1])
                cb = self.cD[key][1]
                for idx, w in s["nodes"]:
                    self.Ds[key][idx] -= np.ravel(cb)[idx[key[1]]] * w * v
        Df = {}
        for c in AX:
            Df[c] = self.D(c)
            self._image(Df[c], "E" + c)
        if self.pols:
            self._pol_step(Df)
        for c in AX:
            self.E["E" + c][...] = self.inv["E" + c] * Df[c]
        if self.offdiag:
            self._apply_offdiag(Df)
        for c in AX:
            self._image(self.E["E" + c], "E" + c)
        self.n += 1
        if self.planes:
            self._acc_E(self.n * self.dt)

    def _split_key(self, c: str):
        a = AX.index(c)
        return (c, [b for b in range(3) if b != a][0])

    # -------------------------------------------------------------- misc
    def _weights_grid(self, comp: str) -> np.ndarray:
        """Component voxel volumes (image weight 0 on periodic axes, not double-counted)."""
        _, half = self._coords(comp)
        ws = []
        for b in range(3):
            w = self.d[b].copy() if half[b] else self.dt_[b].copy()
            if self.per[b] and not half[b]:
                w[-1] = 0.0
            ws.append(w)
        return ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]

    def energy(self) -> float:
        """½Σ Re(E·D*)·V + ½Σ|H|²·V (no PML correction; for stability checks)."""
        U = 0.0
        for c in AX:
            U += np.sum(np.real(self.E["E" + c] * np.conj(self.D(c))) * self._weights_grid("E" + c))
            U += np.sum(np.abs(self.H(c)) ** 2 * self._weights_grid("H" + c))
        return 0.5 * float(U)

    def fields_finite(self) -> bool:
        g = self.__dict__.get("_gpu")  # GPU: device-side check, no full-field transfer back
        if g is not None and hasattr(g, "all_finite"):
            r = g.all_finite()
            if r is not None:
                return r
        arrs = list(self.E.values()) + list(self.Hs.values())
        if self.pml_split == "pml":
            arrs += list(self.Hfull.values()) + list(self.Dfull.values())
        return all(np.isfinite(f).all() for f in arrs)

    def run_until(self, t_end: float, callback: Callable[["Sim3D"], None] | None = None) -> None:
        # tskew: when GPU state has step_pair, advance two steps per call when possible (bitwise-identical). The middle step
        # skips the callback, so this only happens if the callback declares pair_ok(n_mid) returning true (always OK without a
        # callback); the second step must also finish before t_end (same total step count as single stepping).
        ok = (lambda m: True) if callback is None else getattr(callback, "pair_ok", None)
        while self.time < t_end - 1e-12:
            st = self.__dict__.get("_gpu")
            pr = getattr(st, "step_pair", None) if (st is not None and ok is not None) else None
            if not (
                pr is not None
                and (self.n + 1) * self.dt < t_end - 1e-12
                and ok(self.n + 1)
                and pr()
            ):
                self.step()
            if callback is not None:
                callback(self)
        if not self.fields_finite():
            raise FloatingPointError("NaN/Inf encountered in fields")
        # Device-side fields_finite no longer fetches fields and flux-plane accumulators via _LazyE; at run_until end the host-side
        # flux planes must be fresh (scripts reading sim.planes[...] directly and Sim3DMPI's DistPlane rely on this).
        # Fetch only flux planes here (sync_planes); fields stay marked pending and _LazyE still fetches the
        # full field when sim.E/H/D is read. Previously every run_until ended with a full-field transfer (~3 GB for r40 dispersive DC plus
        # O2's D rebuild), a fixed cost inside stepping timing. LFDTD_SYNC_PLANES=0 restores full-field fetch.
        g = self.__dict__.get("_gpu")
        if g is not None and hasattr(g, "all_finite"):
            sp = getattr(g, "sync_planes", None)
            if sp is not None and self.cfg.sync_planes:
                sp()
            else:
                g.sync()
