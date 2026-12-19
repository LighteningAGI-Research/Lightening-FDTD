"""Shared client/server protocol models (Pydantic, zero FastAPI dependency).

These models are the single source of truth for the REST contract in
``server/app.py`` and for both clients. The bundled ``data/openapi.json`` is a
static snapshot of the FastAPI-generated OpenAPI 3.1 document so the light
client can export the contract without the ``[server]`` extra installed.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..config import KernelConfig, SimulationSpec

JobStatus = Literal[
    "queued", "running", "canceling", "succeeded", "partial_failed", "failed", "canceled"
]

TERMINAL_STATES = frozenset({"succeeded", "partial_failed", "failed", "canceled"})

MAX_UPLOAD_BYTES = 256 * 1024 * 1024


class ErrorEnvelope(BaseModel):
    """Unified structured error body returned by every endpoint and CLI verb."""

    code: str
    category: str
    message: str
    field: str | None = None
    actual: Any = None
    expected: Any = None
    hint: str | None = None
    suggested_fix: str | None = None


class ExecutionRequest(BaseModel):
    """Client-submittable compute options (whitelist; server-only fields are rejected).

    ``output_dir`` / ``bind_host`` / ``token_file`` / ``distributed`` and any other
    server-owned field are refused by ``extra="forbid"``.
    """

    model_config = ConfigDict(extra="forbid")

    backend: Literal["cpu", "gpu"] = "cpu"
    threads: int | None = Field(default=None, ge=1)
    port_parallel: int = Field(default=1, ge=1)
    mode_procs: int | None = None
    ports: list[str] | None = None
    plots: list[str] = Field(
        default_factory=lambda: ["s_parameters", "conservation", "fields", "port_mode"]
    )
    allow_unconverged: bool = False
    strict: bool = False

    @field_validator("mode_procs")
    @classmethod
    def _normalize_mode_procs(cls, v):
        # Identical semantics to ExecutionConfig: 0/None = auto, negative rejected.
        if v is None or v == 0:
            return None
        if v < 0:
            raise ValueError(f"mode_procs={v} must be >= 0 (0 = auto)")
        return v


class JobRequest(BaseModel):
    """Submit a simulation job. File references inside ``spec`` must be
    ``asset:<sha256>`` (uploaded) or ``builtin:<name>``; raw host paths are rejected."""

    model_config = ConfigDict(extra="forbid")

    spec: SimulationSpec
    kernel: KernelConfig | None = None
    execution_request: ExecutionRequest = Field(default_factory=ExecutionRequest)
    idempotency_key: str | None = None


class PortProgress(BaseModel):
    id: str
    state: str = "pending"
    step: int = 0
    total: int = 0
    elapsed: float | None = None
    eta_s: float | None = None
    error: str | None = None


class JobState(BaseModel):
    id: str
    state: JobStatus
    created: float
    started: float | None = None
    finished: float | None = None
    title: str = ""
    backend: str = "cpu"
    res: float | None = None
    port_ids: list[str] = Field(default_factory=list)
    inject_ids: list[str] = Field(default_factory=list)
    ports: list[PortProgress] = Field(default_factory=list)
    progress: float = 0.0
    elapsed: float | None = None
    eta_s: float | None = None
    error: ErrorEnvelope | None = None
    result_ready: bool = False


class JobSummary(BaseModel):
    id: str
    state: JobStatus
    created: float
    title: str = ""
    backend: str = "cpu"
    res: float | None = None
    ports: int = 0
    progress: float = 0.0


class GpuInfo(BaseModel):
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float | None = None


class BackendInfo(BaseModel):
    id: str
    available: bool
    why: str | None = None
    precision: list[str]
    threads: bool = False
    parallel: bool = False
    cores: int | None = None
    max_threads: int | None = None
    cost: float = 0.0
    mem_gb: float | None = None


class Capabilities(BaseModel):
    version: str
    backends: list[BackendInfo]
    gpus: list[GpuInfo] = Field(default_factory=list)
    cpu_slots: int = 1
    cpu_slots_free: int = 1
    gpu_slots: int = 0
    gpu_slots_free: int = 0
    materials: list[str] = Field(default_factory=list)
    material_libraries: list[dict[str, Any]] = Field(default_factory=list)
    default_material: str = ""
    default_background: str = ""
    default_band_um: tuple[float, float] = (1.5, 1.6)
    cost_table: dict[str, float] = Field(default_factory=dict)
    max_upload_bytes: int = MAX_UPLOAD_BYTES
    locales: list[dict[str, Any]] = Field(default_factory=list)
    default_locale: str = "en"


class AssetInfo(BaseModel):
    asset_id: str
    name: str
    size: int
    sha256: str
    kind: str = "gds"
    inspect: dict[str, Any] | None = None


class ScaffoldRequest(BaseModel):
    """Stateless auto-modeling from an uploaded GDS asset."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    layer: int = 1
    datatype: int = 0
    stack: list[dict[str, Any]] | None = None
    background: str | None = None
    band: tuple[float, float] | None = None
    res: float | None = None
    t_after: float | None = None
    nf: int | None = None
    pml: float = 1.0
    clear: float = 1.0
    clear_z: float = 0.9
    edge: float = 0.5
    margin: float = 1.5
    enabled: dict[str, bool] | None = None
    modes: dict[str, str] | None = None
    gauss: dict[str, Any] | None = None
    t_max: float | None = None
    inject: list[str] | None = None
    backend: str = "local-cpu"
    threads: int | None = None
    parallel: int = 1
    precision: str | None = None


class ScaffoldResponse(BaseModel):
    spec: dict[str, Any]
    info: dict[str, Any]
    cands: list[dict[str, Any]]
    why: dict[str, str]
    nf: int
    t_after: float
    z_half: float
    backend: str


class ValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: SimulationSpec
    backend: str = "local-cpu"
    threads: int | None = None
    parallel: int = 1
    precision: str | None = None
    res: float | None = None
    deep: bool = False


class ValidateResponse(BaseModel):
    ok: bool
    problems: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    estimate: dict[str, Any] | None = None
    legal_res: list[int] = Field(default_factory=list)


class RunResult(BaseModel):
    """Schema surface of ``result.json`` (``lightening_fdtd.result/1``).

    The runner emits additional provenance / diagnostics keys; this model types
    the stable contract consumed by clients and the Web UI.
    """

    model_config = ConfigDict(extra="allow")

    schema_: str = Field(default="lightening_fdtd.result/1", alias="schema")
    case: str = ""
    res: float
    injected: str
    dt: float
    steps: int
    N: list[int]
    cells: int
    freqs: list[float]
    S: dict[str, list[list[float]]]
    S_ids: dict[str, list[str]] = Field(default_factory=dict)
    P: dict[str, list[float]] = Field(default_factory=dict)
    Pin: list[float] = Field(default_factory=list)
    ports: dict[str, Any] = Field(default_factory=dict)
    run: dict[str, Any] = Field(default_factory=dict)
    wall: dict[str, Any] = Field(default_factory=dict)
    stability: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    badges: dict[str, Any] = Field(default_factory=dict)


class DeleteResponse(BaseModel):
    deleted: str


class I18nBundle(BaseModel):
    """Web message subset of a locale catalog (merged over the en reference).

    ``locales`` carries the installed-pack list so the UI can resolve its boot
    language priority chain against real packs before authenticated calls.
    """

    locale: str
    fallback: str = "en"
    messages: dict[str, Any] = Field(default_factory=dict)
    locales: list[dict[str, Any]] = Field(default_factory=list)


class ArtifactFile(BaseModel):
    rel: str
    size: int


class ArtifactListResponse(BaseModel):
    files: list[ArtifactFile] = Field(default_factory=list)


class JobListResponse(BaseModel):
    jobs: list[JobSummary] = Field(default_factory=list)


class FieldPayload(BaseModel):
    """Base64 little-endian float32 field slices for browser rendering."""

    planes: dict[str, Any] = Field(default_factory=dict)
    mode: dict[str, Any] | None = None
    t_snap: float | None = None


class LayoutPayload(BaseModel):
    """2D/3D layout projection payload (decimated polygon groups)."""

    cell: str
    unit: float
    bbox: list[float]
    groups: list[dict[str, Any]] = Field(default_factory=list)
    total_polys: int = 0
    shown_polys: int = 0
    decimated: bool = False


class JobResultResponse(BaseModel):
    port: str
    result: dict[str, Any]
    show: list[str] = Field(default_factory=list)
    matrix: dict[str, Any] | None = None
    done_ports: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] | None = None


# Host-path / machine-local KernelConfig knobs a remote client must never control
# server-side (rejected with a structured 400/422 trust-boundary error).
KERNEL_HOST_PATH_FIELDS = frozenset(
    {
        "nvrtc_cache_dir",
        "cpp_lib",
        "gpu_dump",
        "cpp_dump",
        "cpp_dump_tp",
        "mkl_dir",
        "cuda_extra_dirs",
    }
)


__all__ = [
    "JobStatus",
    "TERMINAL_STATES",
    "MAX_UPLOAD_BYTES",
    "KERNEL_HOST_PATH_FIELDS",
    "ErrorEnvelope",
    "ExecutionRequest",
    "JobRequest",
    "PortProgress",
    "JobState",
    "JobSummary",
    "GpuInfo",
    "BackendInfo",
    "Capabilities",
    "AssetInfo",
    "ScaffoldRequest",
    "ScaffoldResponse",
    "ValidateRequest",
    "ValidateResponse",
    "RunResult",
    "DeleteResponse",
    "I18nBundle",
    "ArtifactFile",
    "ArtifactListResponse",
    "JobListResponse",
    "FieldPayload",
    "LayoutPayload",
    "JobResultResponse",
]
