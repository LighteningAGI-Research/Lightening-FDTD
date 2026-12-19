"""Pure-stdlib/numpy worker leaf for spawned port-mode solvers.

Spawned children unpickle ``RefMap`` / ``ModeSolverCfg`` through this module, so
it must never pull pydantic, engine.runner, or the package's eager SDK surface:
numpy is imported lazily inside functions only. The thread-pinning bootstrap
lives in ``engine/_worker_bootstrap.py`` (kernels are AST-gated env-free, and
pinning writes os.environ by design — engine layer only).

Geom / resample_mode moved here from model.ports (re-exported there) so the
worker can resample reference fields without importing the model layer.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import asdict, dataclass

AXES = ("x", "y", "z")
_BC = {0: (1, 2), 1: (2, 0), 2: (0, 1)}  # axis -> cyclic order (b, c)


@dataclass
class Geom:
    id: str
    axis: str
    a: int
    k: int
    sign: int
    lo: dict  # x/y/z -> physical coordinate (None on the port's own axis)
    hi: dict
    win: tuple  # index order (lo_b, hi_b, lo_c, hi_c)
    auto: bool = False
    pol: str = "te"  # the branch this port selects (modes3d.solve_mode pol/mode)
    mode: int = 0
    bend_radius: float | None = None
    bend_center: float = 0.0
    ref: str | None = None  # reference field: id of another same-axis port

    @property
    def b(self):
        return _BC[self.a][0]

    @property
    def c(self):
        return _BC[self.a][1]

    def win_phys(self) -> tuple[tuple[float, float], tuple[float, float]]:
        b, c = self.b, self.c
        return (self.lo[AXES[b]], self.hi[AXES[b]]), (self.lo[AXES[c]], self.hi[AXES[c]])


def _mode_grids(g: Geom, lines) -> dict:
    """Physical coordinates of the port window: E_b on (b half-node, c node), E_c on
    (b node, c half-node)."""
    b, c = g.b, g.c
    b0, b1, c0, c1 = g.win
    lb, lc = lines[b][b0 : b1 + 1], lines[c][c0 : c1 + 1]
    return dict(lb=lb, lc=lc, hb=0.5 * (lb[1:] + lb[:-1]), hc=0.5 * (lc[1:] + lc[:-1]))


def _bilinear(xq, yq, x, y, F):
    """F is defined on grid (x, y) (shape (x.size, y.size)); returns bilinear interpolation
    on (xq[:, None], yq[None, :]), zero outside the grid. Used to resample a reference field
    onto another port's window grid (branch-selection prior only, loose tolerance)."""
    import numpy as np

    from ...i18n import t

    nx, ny = F.shape
    if nx < 2 or ny < 2:
        raise ValueError(t("note.ref_grid_min"))
    ix = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, nx - 2)
    iy = np.clip(np.searchsorted(y, yq, side="right") - 1, 0, ny - 2)
    tx = (xq - x[ix]) / (x[ix + 1] - x[ix])
    ty = (yq - y[iy]) / (y[iy + 1] - y[iy])
    m = ((xq >= x[0]) & (xq <= x[-1]))[:, None] & ((yq >= y[0]) & (yq <= y[-1]))[None, :]
    out = (
        F[np.ix_(ix, iy)] * (1 - tx)[:, None] * (1 - ty)[None, :]
        + F[np.ix_(ix + 1, iy)] * tx[:, None] * (1 - ty)[None, :]
        + F[np.ix_(ix, iy + 1)] * (1 - tx)[:, None] * ty[None, :]
        + F[np.ix_(ix + 1, iy + 1)] * tx[:, None] * ty[None, :]
    )
    out = np.where(m, out, 0.0)
    return out


def resample_mode(m: dict, g_src: Geom, g_dst: Geom, lines) -> tuple:
    """Resample the mode field (m['eb'], m['ec']) solved at the reference port onto the
    target port g_dst's window grid.

    Identical windows (the same set of grid lines) return the original arrays directly,
    without interpolation.
    """
    if g_src.a == g_dst.a and tuple(g_src.win) == tuple(g_dst.win):
        return m["eb"], m["ec"]
    s, d = _mode_grids(g_src, lines), _mode_grids(g_dst, lines)
    eb = _bilinear(d["hb"], d["lc"], s["hb"], s["lc"], m["eb"])
    ec = _bilinear(d["lb"], d["hc"], s["lb"], s["hc"], m["ec"])
    return eb, ec


class RefMap:
    """solve_port_modes ref_map: resample a reference port's mode field onto item j's window grid."""

    def __init__(self, geoms, lines):
        self.geoms, self.lines = geoms, lines

    def __call__(self, j, m_ref):
        g_ref, g = self.geoms[j]
        return resample_mode(m_ref, g_ref, g, self.lines)

    def to_data(self) -> dict:
        import numpy as np

        return {
            "geoms": [[asdict(a) if a is not None else None, asdict(bb)] for a, bb in self.geoms],
            "lines": [np.asarray(l, float) for l in self.lines],
        }

    @classmethod
    def from_data(cls, d) -> RefMap:
        geoms = [(Geom(**a) if a is not None else None, Geom(**bb)) for a, bb in d["geoms"]]
        return cls(geoms, d["lines"])


@dataclass
class ModeSolverCfg:
    """The only KernelConfig fields the spawned mode worker reads (sparse_lu).

    Passing this plain dataclass instead of the Pydantic KernelConfig keeps
    pydantic out of every spawned child's import graph.
    """

    pardiso: bool = True
    pardiso_threads: int | None = None
    pardiso_cnr: bool = False
    mkl_dir: str | None = None

    @classmethod
    def from_cfg(cls, cfg) -> ModeSolverCfg:
        if isinstance(cfg, cls):
            return cfg
        if cfg is None:
            return cls()
        return cls(
            pardiso=bool(getattr(cfg, "pardiso", True)),
            pardiso_threads=getattr(cfg, "pardiso_threads", None),
            pardiso_cnr=bool(getattr(cfg, "pardiso_cnr", False)),
            mkl_dir=getattr(cfg, "mkl_dir", None),
        )


def strip_cfg_for_worker(pds: dict) -> dict:
    """Replace pd['cfg'] KernelConfig objects with the scalar worker view (spawn paths only)."""
    return {
        k: ({**pd, "cfg": ModeSolverCfg.from_cfg(pd.get("cfg"))} if "cfg" in pd else pd)
        for k, pd in pds.items()
    }


_BLAS_HANDLES: list = []
_BLAS_SCANNED: list = []


def _scan_blas():
    """(setter, getter) symbol pairs from the BLAS libraries loaded in this process."""
    pairs = []
    candidates = []
    try:
        candidates.append(ctypes.CDLL(None))
    except OSError:
        pass
    try:
        with open("/proc/self/maps") as fh:
            seen = set()
            for ln in fh:
                p = ln.split()[-1] if ln.strip() else ""
                base = os.path.basename(p).lower()
                if p.startswith("/") and any(k in base for k in ("openblas", "mkl_rt", "blis")):
                    if p not in seen:
                        seen.add(p)
                        try:
                            candidates.append(ctypes.CDLL(p))
                        except OSError:
                            continue
    except OSError:
        pass
    for lib in candidates:
        for setter_name, getter_name in (
            ("openblas_set_num_threads", "openblas_get_num_threads"),
            ("openblas_set_num_threads64_", "openblas_get_num_threads64_"),
            ("MKL_Set_Num_Threads", "MKL_Get_Max_Threads"),
            ("mkl_set_num_threads", "mkl_get_max_threads"),
            ("bli_thread_set_num_threads", "bli_thread_get_num_threads"),
        ):
            try:
                setter = getattr(lib, setter_name)
            except AttributeError:
                continue
            try:
                getter = getattr(lib, getter_name)
            except AttributeError:
                getter = None
            pairs.append((setter, getter))
    return pairs


def _blas_handles():
    # Loaded BLAS libraries are process-lifetime constants; scan once (list
    # mutation, no global statement — kernels stay AST-gate clean).
    if not _BLAS_SCANNED:
        _BLAS_SCANNED.append(True)
        _BLAS_HANDLES.extend(_scan_blas())
    return _BLAS_HANDLES


class _BlasClamp:
    """Scoped live BLAS thread clamp: set every loaded OpenBLAS/MKL/BLIS pool
    to n threads, restore the previous counts on exit. Env pinning alone cannot
    throttle an already-loaded in-process pool."""

    def __init__(self, n=1):
        self.n = int(n)
        self._saved = []

    def __enter__(self):
        for setter, getter in _blas_handles():
            try:
                old = int(getter()) if getter is not None else None
                setter(self.n)
                self._saved.append((setter, old))
            except (OSError, TypeError, ValueError):
                continue
        return self

    def __exit__(self, *exc):
        for setter, old in self._saved:
            if old is not None:
                try:
                    setter(old)
                except (OSError, TypeError, ValueError):
                    pass
        self._saved.clear()
        return False


def blas_threads_clamped(n=1):
    return _BlasClamp(n)
