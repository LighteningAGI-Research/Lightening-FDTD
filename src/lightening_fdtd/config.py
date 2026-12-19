"""Orthogonal two-layer configuration surface for Lightening FDTD.

Three strongly-typed models with zero legacy compatibility:

* :class:`SimulationSpec` — pure physics & numerical convergence description
  (cross-machine reproducible, ``extra="forbid"``).
* :class:`ExecutionConfig` — pure compute & scheduling configuration (``LFDTD_*``).
* :class:`KernelConfig` — constructor-injected low-level kernel tuning knobs.

No legacy environment variable is read anywhere in production code.
"""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .i18n import t

AXES = ("x", "y", "z")

AUTO_SHUTOFF_ON = 1e-8

# Documented operational / launcher / locale / test env vars that are not
# ExecutionConfig fields (see docs/multi-gpu.md, scripts/, tests/conftest).
_ENV_OPERATIONAL = {
    "LFDTD_LANG",
    "LFDTD_HOST",
    "LFDTD_BIND_HOST",
    "LFDTD_COMM_TOKEN_FILE",
    "LFDTD_HALO_P2P",
    "LFDTD_GPU_HOST",
    "LFDTD_CPU_HOST",
    "LFDTD_MIN_GPU_TESTS",
    "LFDTD_CHECK_LOCAL",
    "LFDTD_NUMBA_CACHE_DIR",
}
_ENV_PREFIXES = ("LFDTD_LAUNCH_", "LFDTD_CLUSTER_")


def auto_shutoff_value(v: Any) -> float:
    """``numerics.auto_shutoff`` value -> threshold (0.0 = off)."""
    if v is True:
        return AUTO_SHUTOFF_ON
    if v is False or v is None:
        return 0.0
    return float(v)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# ---------------------------------------------------------------------------
# Geometry / materials
# ---------------------------------------------------------------------------
class Material(_Strict):
    """Material reference: dispersion library entry, or constant n / eps."""

    model: Literal["dispersion", "const_n", "const_eps"] = "dispersion"
    entry: str | None = None
    fit: str = "A"
    value: float | None = None


class Layer(_Strict):
    id: str
    layer: int
    datatype: int = 0
    z: tuple[float, float]
    role: Literal["patterned", "sheet", "box"] = "patterned"
    material: Material
    priority: int = 0


class Stack(_Strict):
    background: Material
    z_ref: float = 0.0
    layers: list[Layer] = Field(min_length=1)


class Layout(_Strict):
    gds: str | None = None
    sha256: str | None = None
    top: str | None = None
    unit: float = 1e-6
    precision: float = 1e-9
    origin: tuple[float, float] = (0.0, 0.0)
    polygons: list[dict[str, Any]] | None = None


class Geometry(_Strict):
    layout: Layout
    stack: Stack
    materials: dict[str, Any] = Field(default_factory=lambda: {"fit_file": "builtin:palik_v1"})


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------
class Domain(_Strict):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]
    pml: dict[str, float] = Field(default_factory=dict)
    auto_pad: float | None = None

    def __getitem__(self, ax: str):
        return getattr(self, ax)


class Segment(_Strict):
    axis: Literal["x", "y", "z"]
    lo: float
    hi: float
    res: float


class Mesh(_Strict):
    """Mesh description. ``kind`` selects uniform / segments / lines."""

    kind: Literal["uniform", "segments", "lines"] = "uniform"
    res: float
    segments: list[Segment] = Field(default_factory=list)
    lines_file: str | None = None
    pml_layers: int = 40


class Pml(_Strict):
    """Explicit optional PML tuning (reflection coefficient & polynomial order)."""

    pml_R: float | None = None
    pml_order: float | None = None


class Grid(_Strict):
    domain: Domain
    mesh: Mesh
    pml: Pml = Field(default_factory=Pml)


# ---------------------------------------------------------------------------
# Excitation
# ---------------------------------------------------------------------------
class Band(_Strict):
    """Frequency band. ``f`` is authoritative; ``wavelength_um`` is an equal-frequency
    sampling sugar resolved to ``f = [1/lambda_max, 1/lambda_min]`` (ascending)."""

    f: tuple[float, float] | None = None
    wavelength_um: tuple[float, float] | None = None
    nf: int = Field(default=15, ge=2)
    unit: Literal["1/um"] = "1/um"

    @model_validator(mode="after")
    def _resolve(self) -> Band:
        if self.f is None and self.wavelength_um is None:
            raise ValueError("band requires either f or wavelength_um")
        if self.f is not None and self.wavelength_um is not None:
            raise ValueError("band: give only one of f / wavelength_um")
        if self.f is None:
            lo, hi = self.wavelength_um
            if not (lo > 0 and hi > 0):
                raise ValueError("wavelength_um must be positive")
            fmin, fmax = 1.0 / max(lo, hi), 1.0 / min(lo, hi)
            object.__setattr__(self, "f", (fmin, fmax))
        if self.f[0] >= self.f[1]:
            raise ValueError(f"band.f must be ascending: {self.f}")
        if min(self.f) <= 0:
            raise ValueError("band.f must be positive frequencies (1/um)")
        return self


class Window(_Strict):
    auto: bool = True
    margin: float = 1.5
    lo: dict[str, float | None] | None = None
    hi: dict[str, float | None] | None = None


class SourceWindow(Window):
    inherit: bool = False


class Port(_Strict):
    id: str
    axis: Literal["x", "y", "z"]
    pos: float
    sign: Literal[-1, 1]
    mode: int = Field(default=0, ge=0)
    pol: Literal["te", "tm", "any"] = "te"
    bend_radius: float | None = None
    bend_center: float = 0.0
    ref: str | None = None
    window: Window = Field(default_factory=Window)


class Source(_Strict):
    """Mode source (default) or Gaussian beam. ``pulse_mode`` keeps the explicit
    pulse-envelope semantics: ``lumerical`` (default) matches the Lumerical
    pulse only when ``auto_shutoff > 0`` and is a no-op otherwise; ``project``
    always keeps the project Gaussian envelope."""

    kind: Literal["mode", "gaussian"] = "mode"
    port: str | None = None
    offset: float = 0.2
    window: SourceWindow = Field(default_factory=lambda: SourceWindow(inherit=True))
    fwidth: float = 0.1
    cutoff: float = 5.0
    center_from_band: bool = True
    fdp: bool = True
    mode_procs: int = 1
    pulse_mode: Literal["project", "lumerical", "explicit"] = "lumerical"
    pulse_w: float | None = None
    pulse_t0: float | None = None
    # gaussian
    axis: Literal["x", "y", "z"] | None = None
    pos: float | None = None
    waist: float | None = None
    center: tuple[float, float] = (0.0, 0.0)
    tilt: tuple[float, float] = (0.0, 0.0)
    pol: Literal["b", "c"] = "b"
    amplitude: float = 1.0


class Excitation(_Strict):
    band: Band
    source: Source = Field(default_factory=Source)


# ---------------------------------------------------------------------------
# Monitors & numerics
# ---------------------------------------------------------------------------
class FluxBox(_Strict):
    enabled: bool = True
    z: float = 0.6


class TimeProbe(_Strict):
    id: str
    comp: Literal["Ex", "Ey", "Ez"] = "Ey"
    pos: tuple[float, float, float]


class Monitors(_Strict):
    flux_box: FluxBox = Field(default_factory=FluxBox)
    time_probes: list[TimeProbe] = Field(default_factory=list)
    probe_every: int | None = None


class Numerics(_Strict):
    t_after: float = 100.0
    t_max: float | None = None
    auto_shutoff: float | bool | None = 0.0
    auto_shutoff_region: Literal["inner", "all"] = "inner"
    auto_shutoff_qty: Literal["e2", "u"] = "e2"
    precision: Literal["float32", "float64"] = "float32"
    fast_mode: bool = True
    overlap_modes: bool = False

    @field_validator("auto_shutoff")
    @classmethod
    def _check_shutoff(cls, v):
        if isinstance(v, bool) or v is None:
            return v
        if not (0.0 <= float(v) < 1.0):
            raise ValueError(f"auto_shutoff={v:g} must be in [0, 1)")
        return v

    def shutoff_threshold(self) -> float:
        thr = auto_shutoff_value(self.auto_shutoff)
        if not (0.0 <= thr < 1.0):
            raise ValueError(f"auto_shutoff threshold must be in [0, 1) (got {thr!r})")
        return thr


class Meta(_Strict):
    title: str = ""
    notes: str = ""
    created: str | None = None


# ---------------------------------------------------------------------------
# SimulationSpec
# ---------------------------------------------------------------------------
class SimulationSpec(_Strict):
    """Pure physics & numerical convergence description (cross-machine reproducible)."""

    schema_: Literal["lightening_fdtd.spec/1"] = Field(
        default="lightening_fdtd.spec/1", alias="schema"
    )
    meta: Meta = Field(default_factory=Meta)
    geometry: Geometry
    grid: Grid
    excitation: Excitation
    ports: list[Port] = Field(min_length=1)
    monitors: Monitors = Field(default_factory=Monitors)
    numerics: Numerics = Field(default_factory=Numerics)

    # Directory relative file references resolve against. Set by load_spec() to
    # the spec file's directory; in-memory specs may pass base_dir= (default: cwd).
    # Private so it never enters JSON serialization or the schema.
    _base_dir: str | None = PrivateAttr(default=None)
    _path: str | None = PrivateAttr(default=None)

    def __init__(self, **data):
        base_dir = data.pop("base_dir", None)
        super().__init__(**data)
        if base_dir is not None:
            self._base_dir = os.path.abspath(base_dir)

    @property
    def base_dir(self) -> str:
        return self._base_dir or os.getcwd()

    @property
    def path(self) -> str:
        """Source spec.json path ('' for in-memory specs); provenance only."""
        return self._path or ""

    def resolve(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.base_dir, p))

    # -- convenience accessors used by the deterministic build/run pipeline --
    @property
    def layout(self) -> Layout:
        return self.geometry.layout

    @property
    def stack(self) -> Stack:
        return self.geometry.stack

    @property
    def materials(self) -> dict[str, Any]:
        return self.geometry.materials

    @property
    def fit_source(self) -> str:
        return str((self.materials or {}).get("fit_file", "builtin:palik_v1"))

    @property
    def domain(self) -> Domain:
        return self.grid.domain

    @property
    def mesh(self) -> Mesh:
        return self.grid.mesh

    @property
    def band(self) -> Band:
        return self.excitation.band

    @property
    def source(self) -> Source:
        return self.excitation.source


# ---------------------------------------------------------------------------
# ExecutionConfig (LFDTD_* environment, pure compute & scheduling)
# ---------------------------------------------------------------------------
class Distributed(_Strict):
    rank: int | None = None
    world: int | None = None
    master: str | None = None
    host: str = "127.0.0.1"
    bind_host: str = "127.0.0.1"
    comm_token_file: str | None = None
    port_base: int = 0
    port_fixed: bool = False
    job: str | None = None
    comm: str = "auto"
    comm_timeout: float = 600.0
    tcp_pumps: int = 4
    tcp_streams: int = 8
    tcp_stripe_min: int = 262144
    halo_async: bool = True
    halo_overlap: bool = True
    halo_p2p: str = "auto"
    halo_p2p_sys: bool = True
    halo_shm: bool = True
    xcuts: str = ""
    ghost: int = 2
    mgprof: int = 0


class ExecutionConfig(BaseSettings):
    """Pure compute & scheduling configuration (prefix ``LFDTD_``)."""

    model_config = SettingsConfigDict(
        env_prefix="LFDTD_", env_nested_delimiter="__", extra="forbid", populate_by_name=True
    )

    backend: Literal["cpu", "gpu"] = "cpu"
    threads: int | None = None
    port_parallel: int = 1
    # None = auto: the runner enables port-mode multiprocessing for nf >= 8 in
    # fast_mode; an explicit integer (including 1) always wins.
    mode_procs: int | None = None
    modes_threads: int = 1
    modes_dist: str = "auto"
    nproc: int = 1
    distributed: Distributed = Field(default_factory=Distributed)
    output_dir: str = "runs"
    plots: list[str] = Field(
        default_factory=lambda: ["s_parameters", "conservation", "fields", "port_mode"]
    )
    # KernelConfig overrides from LFDTD_KERNEL__* (values stay strings here; the
    # engine validates them against KernelConfig at construction). Kernels
    # themselves never read the environment.
    kernel: dict[str, Any] = Field(default_factory=dict)
    remote_url: str | None = None
    remote_token_file: str | None = None

    @field_validator("mode_procs")
    @classmethod
    def _normalize_mode_procs(cls, v):
        # 0 and None both mean auto; negative is a user error, never silently clamped.
        if v is None or v == 0:
            return None
        if v < 0:
            raise ValueError(f"mode_procs={v} must be >= 0 (0 = auto)")
        return v

    @model_validator(mode="before")
    @classmethod
    def _check_nested_fields(cls, data):
        # Unknown kernel/distributed sub-keys must fail with a structured E1007
        # before pydantic's extra="forbid" turns them into a raw ValidationError.
        if isinstance(data, dict):
            from . import errors

            for section, model, sug in (
                ("kernel", KernelConfig, "err.E1007.suggest_kernel_field"),
                ("distributed", Distributed, "err.E1007.suggest_dist_field"),
            ):
                sub = data.get(section)
                if isinstance(sub, dict):
                    known = {n.upper() for n in model.model_fields}
                    for k in sub:
                        if str(k).upper() not in known:
                            hint = t(sug, field=str(k).upper())
                            raise errors.LfdtdError(
                                "E1007",
                                f"unknown {section} field: {k}",
                                hint=hint,
                                field=f"{section}.{k}",
                                msg_key="err.E1007.field",
                                params={"section": section, "field": str(k), "hint": hint},
                            )
        return data

    @model_validator(mode="after")
    def _check_unknown_env(self) -> ExecutionConfig:
        """Fail fast on unknown LFDTD_* env vars (pydantic-settings silently ignores
        them): a typo like LFDTD_TPERSIST must never exit 0 as a silent no-op."""
        from . import errors

        top = {f"LFDTD_{n.upper()}" for n in type(self).model_fields}
        kern = {n.upper() for n in KernelConfig.model_fields}
        dist = {n.upper() for n in Distributed.model_fields}
        for key in os.environ:
            ku = key.upper()
            if not ku.startswith("LFDTD_"):
                continue
            if ku in top or ku in _ENV_OPERATIONAL or ku.startswith(_ENV_PREFIXES):
                continue
            if ku.startswith("LFDTD_KERNEL__"):
                if ku[len("LFDTD_KERNEL__") :] in kern:
                    continue
                raise errors.env_unknown(
                    key, t("err.E1007.suggest_kernel_field", field=ku[len("LFDTD_KERNEL__") :])
                )
            if ku.startswith("LFDTD_DISTRIBUTED__"):
                if ku[len("LFDTD_DISTRIBUTED__") :] in dist:
                    continue
                raise errors.env_unknown(
                    key, t("err.E1007.suggest_dist_field", field=ku[len("LFDTD_DISTRIBUTED__") :])
                )
            bare = ku[len("LFDTD_") :]
            if bare == "PRECISION":
                hint = t("err.E1007.suggest_precision")
            elif bare in kern:
                hint = t("err.E1007.suggest_kernel", field=bare)
            elif bare in dist:
                hint = t("err.E1007.suggest_dist", field=bare)
            else:
                hint = t("err.E1007.suggest_unknown")
            raise errors.env_unknown(key, hint)
        return self


# ---------------------------------------------------------------------------
# KernelConfig (constructor-injected low-level tuning)
# ---------------------------------------------------------------------------
# FAST-dependent switches: (fast default, non-fast default). A field left at None
# resolves to the fast default when fast_mode=True, else the non-fast default;
# an explicit user value always wins (mirrors the historical env setdefault).
_FAST_DEFAULTS: dict[str, tuple[Any, Any]] = {
    "gpu_block": (64, 256),
    "ilp": ("auto", 1),
    "cfs_sparse": (True, False),
    "invpal": (True, False),
    "korows": (True, False),
    "o2": (True, False),
    "seg": (1, 0),
    "psi16": (True, False),
    "spack": (True, False),
    "taildag": (True, False),
    "tpersist": (True, False),
    "nvrtc_cache": (True, False),
    "box_nf": (11, 0),
    "fdp_diag": (False, True),
}

# Bitwise-exact PPU CUDA source transforms (see engine/_kernels/cuda_ppu.py). The
# diag_* transforms from the staging reference compute WRONG physics (timing only) and
# are deliberately absent: ppu_xforms rejects them and any other unknown name.
PPU_XFORM_NAMES: tuple[str, ...] = (
    "ctfold",
    "zpack",
    "tmfix",
    "pqpack",
    "ctdedup",
    "qtarith",
    "i32idx",
    "foldpre",
)
# Out-of-the-box set auto-selected on Alibaba PPU hardware (ppu_xforms='auto').
PPU_AUTO_XFORMS: tuple[str, ...] = ("ctfold", "zpack", "tmfix", "pqpack")


class KernelConfig(_Strict):
    """Low-level kernel tuning, injected at construction time.

    Defaults are the frozen reference-kernel tuning (``fast_mode=True``,
    ``precision='float64'``). The frontend/runner path builds it from
    ``SimulationSpec.numerics`` via :func:`kernel_config_from_spec`.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True, validate_assignment=True)

    fast_mode: bool = True
    precision: Literal["float32", "float64"] = "float64"
    gpu_backend: Literal["cpp", "numba"] = "cpp"

    # fdtd3d.py
    tie_mode: Literal["avg", "first"] = "avg"
    tie_rel: float = 1e-12
    area_nb: bool = True
    setup_nb: bool = True
    dft_decim: int = Field(default=1, ge=1)
    ee: bool = True
    fast_cfs_minl: int = 20
    fuse3: bool = True
    hd: bool = False
    pml_cfs_a: float = 3.0
    pml_mat: Literal["off", "const"] = "const"
    pml_mat_fc: float | None = None
    pml_mat_early: bool = True
    pole_avg: Literal["point", "fill", "anchor"] = "point"
    pole_fc: float | None = None
    polopt: bool = True
    sync_planes: bool = True
    pml_disp: Literal["off", "cfs", "auto"] = "auto"
    dt_rule: Literal["exact", "legacy"] = "exact"

    # fdtd3d_gpu.py
    gpu_map: Literal["flat", "row"] = "flat"
    gpu_div: Literal["recip", "ieee", "mk"] = "recip"
    gpu_erec: bool = True
    gpu_spml: bool = True
    gpu_pinc: bool = True
    gpu_pdmp: bool = False

    # fdtd3d_gpu_cpp.py (FAST-dependent fields default to None -> resolved)
    gpu_block: int | None = None
    ilp: int | Literal["auto"] | None = None
    cfs_sparse: bool | None = None
    invpal: bool | None = None
    korows: bool | None = None
    o2: bool | None = None
    seg: int | None = None
    psi16: bool | None = None
    spack: bool | None = None
    taildag: bool | None = None
    tpersist: bool | None = None
    nvrtc_cache: bool | None = None
    box_nf: int | None = None
    fdp_diag: bool | None = None

    stream: bool = False
    stream_ch: int = 0
    seg_dag: bool = False
    seg_fuse: bool = False
    pdl: bool = False
    pdl_all: bool = False
    cfs_uni: bool = False
    zsplit: bool = False
    cfssp_arith: bool = False
    cfssp_i32: bool = False
    # Native Alibaba PPU bitwise-exact CUDA source transforms: 'auto' (device-resolved),
    # 'off'/'' (none), or a comma-separated whitelist subset of PPU_XFORM_NAMES. On PPU
    # hardware 'auto' resolves to PPU_AUTO_XFORMS; on NVIDIA/other it resolves to off.
    ppu_xforms: str = "auto"
    fold2d: bool = False
    fold2d_n: int = 0
    kalign: bool = False
    tskew: bool = False
    tskew_split: bool = False
    tp_bs: int = 256
    tp_g: int = 0
    tp_nt: int = 4
    tp_minb: int = 6
    tp_noinl: bool = True
    tp_s: int = 1
    tp_fuse: bool = True
    psi16_auto: bool = False
    psi16_maxstep: int = 40000
    psi16_comp: bool = True
    psi16_rnd: Literal["rn", "rz"] = "rn"
    tp_sampfma: Literal["a", "b"] = "a"
    ph_prefetch: bool = True
    tskew_l: int = 0
    nvrtc_cache_dir: str | None = None
    # Machine-local NVRTC search dirs (e.g. from CUDA_HOME/CUDA_PATH), populated by the
    # engine layer. Excluded from the cross-rank digest (not a physics knob).
    cuda_extra_dirs: tuple[str, ...] = ()

    # fdtd3d_cpp.py
    cpp_lib: str | None = None
    cpp_ftz: bool = True

    # sparse_lu.py / modes3d.py
    pardiso: bool = True
    pardiso_threads: int | None = None
    pardiso_cnr: bool = False
    mkl_dir: str | None = None

    # _setupnb.py
    pml_analytic: bool = True

    # diagnostics (explicit opt-in, off by default)
    gpu_dump: str | None = None
    cpp_dump: str | None = None
    cpp_dump_tp: str | None = None

    @model_validator(mode="after")
    def _resolve_fast(self) -> KernelConfig:
        explicit = self.model_fields_set
        for name, (fast, slow) in _FAST_DEFAULTS.items():
            if name not in explicit or getattr(self, name) is None:
                object.__setattr__(self, name, fast if self.fast_mode else slow)
        return self

    @field_validator("ppu_xforms")
    @classmethod
    def _check_ppu_xforms(cls, v: Any) -> str:
        from . import errors

        s = str(v).strip()
        if s in ("auto", "off", ""):
            return s or "off"
        names = [x.strip() for x in s.split(",") if x.strip()]
        bad = [x for x in names if x not in PPU_XFORM_NAMES]
        if bad:
            raise errors.ppu_xforms_invalid(bad, s)
        return ",".join(names)

    @property
    def f32(self) -> bool:
        return self.precision == "float32"

    def digest(self) -> str:
        """Stable summary for cross-rank consistency checks (excludes credentials and
        machine-local paths such as cuda_extra_dirs / nvrtc_cache_dir)."""
        import hashlib
        import json

        dump = self.model_dump(mode="json")
        for k in (
            "cuda_extra_dirs",
            "nvrtc_cache_dir",
            "cpp_lib",
            "mkl_dir",
            "gpu_dump",
            "cpp_dump",
            "cpp_dump_tp",
        ):
            dump.pop(k, None)
        payload = json.dumps(dump, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def kernel_config_from_spec(spec: SimulationSpec, **overrides: Any) -> KernelConfig:
    """Build the frontend-default KernelConfig from a spec's numerics section."""
    base = dict(fast_mode=spec.numerics.fast_mode, precision=spec.numerics.precision)
    base.update(overrides)
    return KernelConfig(**base)


def load_spec(path: str) -> SimulationSpec:
    """Read + validate a ``lightening_fdtd.spec/1`` JSON file (BOM-tolerant read)."""
    import json

    from . import errors

    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise errors.file_missing(path, t("noun.spec_file"))
    try:
        with open(path, encoding="utf-8-sig") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise errors.json_bad(path, exc) from exc
    if (
        isinstance(raw, dict)
        and raw.get("schema", "lightening_fdtd.spec/1") != "lightening_fdtd.spec/1"
    ):
        raise errors.schema_bad(["unsupported schema; expected 'lightening_fdtd.spec/1'"])
    try:
        spec = SimulationSpec.model_validate(raw)
    except Exception as exc:
        raise errors.schema_bad([str(exc)]) from exc
    spec._base_dir = os.path.dirname(path)
    spec._path = path
    return spec


def dumps_spec(spec: SimulationSpec) -> dict:
    return spec.model_dump(by_alias=True, exclude_none=False)


__all__ = [
    "AXES",
    "AUTO_SHUTOFF_ON",
    "PPU_XFORM_NAMES",
    "PPU_AUTO_XFORMS",
    "auto_shutoff_value",
    "SimulationSpec",
    "ExecutionConfig",
    "KernelConfig",
    "Distributed",
    "Geometry",
    "Grid",
    "Excitation",
    "Numerics",
    "Meta",
    "Material",
    "Layer",
    "Stack",
    "Layout",
    "Domain",
    "Segment",
    "Mesh",
    "Pml",
    "Band",
    "Window",
    "SourceWindow",
    "Port",
    "Source",
    "FluxBox",
    "TimeProbe",
    "Monitors",
    "kernel_config_from_spec",
    "load_spec",
    "dumps_spec",
]
