"""FastAPI OpenAPI 3.1 compute server (optional ``[server]`` extra).

Exposes the full job lifecycle (capabilities / assets / scaffold / validate /
jobs / events / cancel / result / artifacts / fields), a unified structured error
body overriding FastAPI's defaults, loopback random-token + Host/Origin allowlist
auth, and cluster Bearer token-file auth. Single-worker only: the GPU slot
table lives in this process. Static Web UI is mounted when ``enable_web=True``.

``schema_only=True`` builds the app for OpenAPI export / parity without owning a
server root (no Store, scheduler, reconciliation, or root lock). A live app takes
an exclusive lock on its root so a second server cannot reconcile a running one.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import tempfile
import time
from contextlib import asynccontextmanager
from importlib import resources
from urllib.parse import urlparse

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__, errors, i18n
from ..analysis import results as R
from ..client.local import LocalClient
from ..client.protocol import (
    KERNEL_HOST_PATH_FIELDS,
    MAX_UPLOAD_BYTES,
    TERMINAL_STATES,
    ArtifactListResponse,
    AssetInfo,
    Capabilities,
    DeleteResponse,
    ErrorEnvelope,
    FieldPayload,
    I18nBundle,
    JobListResponse,
    JobRequest,
    JobResultResponse,
    JobState,
    LayoutPayload,
    ScaffoldRequest,
    ScaffoldResponse,
    ValidateRequest,
    ValidateResponse,
)
from ..config import SimulationSpec
from ..engine import doctor, executor
from ..i18n import t
from ..model import scaffold as S
from ..web import geometry
from .scheduler import LocalPoolScheduler, aggregate_progress
from .store import Store

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}

# Every endpoint documents the unified error envelope (replaces HTTPValidationError).
# Explicit descriptions keep OpenAPI output identical across Python versions
# (Python 3.13 updated http.HTTPStatus phrases for 413 and 422 per RFC 9110).
_ERROR_DESCRIPTIONS = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    409: "Conflict",
    413: "Request Entity Too Large",
    422: "Unprocessable Entity",
    500: "Internal Server Error",
}
_ERROR_RESPONSES = {
    s: {"model": ErrorEnvelope, "description": desc} for s, desc in _ERROR_DESCRIPTIONS.items()
}


def _status_for(code: str) -> int:
    return {"E9002": 404, "E9003": 409, "E9004": 413, "E8001": 401, "E8002": 403}.get(code, 400)


def _envelope(code: str, message: str, **kw) -> dict:
    return errors.LfdtdError(code, message, **kw).to_dict()


def _resolve_token(host: str, token: str | None, token_file: str | None) -> str:
    loopback = host in _LOOPBACK
    if token_file:
        try:
            st = os.stat(token_file)
            with open(token_file, encoding="utf-8") as f:
                tok = f.read().strip()
        except OSError as exc:
            raise errors.bad_request(
                f"cannot read token file {token_file}: {exc}",
                field="token_file",
                hint="Create a readable token file (0600) and pass --token-file.",
                msg_key="err.E9001.token_file_read",
                params={"path": str(token_file), "error": str(exc)},
            ) from exc
        if not loopback and (st.st_mode & 0o077):
            raise errors.bad_request(
                f"token file must be 0600 for non-loopback bind: {token_file}",
                field="token_file",
                hint="chmod 600 the token file.",
                msg_key="err.E9001.token_file_perms",
                params={"path": str(token_file)},
            )
        if not tok:
            raise errors.bad_request(
                f"token file is empty: {token_file}",
                field="token_file",
                hint="Write a non-empty secret into the token file.",
                msg_key="err.E9001.token_file_empty",
                params={"path": str(token_file)},
            )
        return tok
    if not loopback:
        raise errors.bad_request(
            "non-loopback bind (0.0.0.0) requires --token-file (0600)",
            hint="Generate a token file with 0600 permissions and pass --token-file.",
            msg_key="err.E9001.nonloopback_token",
        )
    return token or secrets.token_urlsafe(24)


def _acquire_root_lock(root: str):
    """Exclusive advisory lock so only one live server owns a root (fail-fast)."""
    import fcntl

    fd = open(os.path.join(root, ".server.lock"), "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fd.close()
        raise errors.conflict(
            f"another live server already owns root {root}",
            hint="Stop the other server, or use a different --root.",
            msg_key="err.E9003.root_locked",
            params={"root": str(root)},
        ) from exc
    fd.write(str(os.getpid()))
    fd.flush()
    return fd


def _release_root_lock(fd) -> None:
    if fd is None or fd.closed:
        return
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        fd.close()


def create_app(
    enable_web: bool = False,
    *,
    root: str | None = None,
    host: str = "127.0.0.1",
    token: str | None = None,
    token_file: str | None = None,
    cpu_slots: int = 1,
    gpu_slots: int | None = None,
    allowed_hosts: list[str] | None = None,
    schema_only: bool = False,
) -> FastAPI:
    loopback = host in _LOOPBACK
    store = None
    scheduler = None
    tok = None
    lock_fd = None
    # Loopback keeps a strict Host/Origin allowlist; cluster mode (mandatory Bearer
    # token-file) accepts any Host so clients can connect via node IP / DNS.
    if loopback:
        hosts = set(allowed_hosts or []) | {host, "127.0.0.1", "localhost"}
    else:
        hosts = set(allowed_hosts) if allowed_hosts else None

    if not schema_only:
        root = os.path.abspath(root or os.path.join(os.getcwd(), "lfdtd_runs"))
        tok = _resolve_token(host, token, token_file)
        os.makedirs(root, exist_ok=True)
        lock_fd = _acquire_root_lock(root)
        try:
            store = Store(root)
            if gpu_slots is None:
                gpu_slots = len(doctor.gpu_devices())
            scheduler = LocalPoolScheduler(store, cpu_slots=cpu_slots, gpu_slots=gpu_slots)
            scheduler.reconcile()
        except BaseException:
            if store is not None:
                store.close()
            _release_root_lock(lock_fd)
            raise

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        try:
            if scheduler is not None:
                await asyncio.to_thread(scheduler.shutdown)
        finally:
            if store is not None:
                store.close()
            _release_root_lock(app.state._root_lock_fd)

    app = FastAPI(
        title="Lightening FDTD",
        version=__version__,
        description="Open, self-hosted 3D non-uniform FDTD compute API.",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.scheduler = scheduler
    app.state.token = tok
    app.state._root_lock_fd = lock_fd

    # ---------------------------------------------------------------- error handlers
    @app.exception_handler(RequestValidationError)
    async def _validation_error(req: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        loc = ".".join(str(x) for x in first.get("loc", ()) if x not in ("body", "query"))
        ctx = first.get("ctx") or {}
        field = loc or t("noun.request_body")
        env = _envelope(
            "E9001",
            f"invalid request field: {field}",
            field=loc or None,
            actual=first.get("input"),
            expected=ctx.get("expected"),
            hint="Fix the field; run `lfdtd schema` for the contract.",
            msg_key="err.E9001.invalid_field",
            params={"field": field},
        )
        return JSONResponse(status_code=422, content=env)

    @app.exception_handler(StarletteHTTPException)
    async def _starlette_http_error(req: Request, exc: StarletteHTTPException):
        # Catches routing 404/405 (and FastAPI HTTPException, a subclass) so every
        # /v1/* response uses the unified envelope, never {"detail": ...}.
        if isinstance(exc.detail, dict) and "code" in exc.detail:
            env = exc.detail
        elif exc.status_code == 404:
            env = errors.not_found(t("noun.route")).to_dict()
        elif exc.status_code == 405:
            env = errors.LfdtdError(
                "E9001", "method not allowed", msg_key="err.E9001.method_not_allowed"
            ).to_dict()
        elif exc.status_code == 401:
            env = errors.unauthorized(t("err.reason.bearer")).to_dict()
        else:
            code = {403: "E8002"}.get(exc.status_code, "E9001")
            env = _envelope(code, str(exc.detail))
        return JSONResponse(status_code=exc.status_code, content=env)

    @app.exception_handler(errors.LfdtdError)
    async def _lfdtd_error(req: Request, exc: errors.LfdtdError):
        return JSONResponse(status_code=_status_for(exc.code), content=exc.to_dict())

    @app.exception_handler(ValidationError)
    async def _pydantic_error(req: Request, exc: ValidationError):
        first = exc.errors()[0]
        loc = ".".join(str(x) for x in first.get("loc", ()))
        field = loc or t("noun.request_body")
        env = _envelope(
            "E9001",
            f"invalid request field: {field}",
            field=loc or None,
            actual=first.get("input"),
            hint="Fix the field; run `lfdtd schema`.",
            msg_key="err.E9001.invalid_field",
            params={"field": field},
        )
        return JSONResponse(status_code=422, content=env)

    @app.exception_handler(Exception)
    async def _unhandled(req: Request, exc: Exception):
        env = _envelope(
            "E6999",
            f"{type(exc).__name__}: {exc}",
            hint="Unexpected internal error; report with the request payload.",
        )
        return JSONResponse(status_code=500, content=env)

    # ---------------------------------------------------------------- auth
    @app.middleware("http")
    async def _auth(req: Request, call_next):
        # /v1/i18n/* is a public read (locale catalogs contain no secrets) so the
        # Web UI can render its shell in the user's language before login.
        if req.url.path.startswith("/v1/") and not req.url.path.startswith("/v1/i18n/"):
            if hosts is not None:
                hostname = req.url.hostname or ""
                if hostname not in hosts:
                    return JSONResponse(
                        status_code=401,
                        content=errors.forbidden(t("err.reason.host", hostname=hostname)).to_dict(),
                    )
                origin = req.headers.get("origin")
                if origin and (urlparse(origin).hostname or "") not in hosts:
                    return JSONResponse(
                        status_code=401,
                        content=errors.forbidden(t("err.reason.origin", origin=origin)).to_dict(),
                    )
            authz = req.headers.get("authorization", "")
            given = authz[7:] if authz.startswith("Bearer ") else ""
            # Encode to bytes so non-ASCII tokens return 401, not a TypeError 500.
            if not given or not secrets.compare_digest(given.encode("utf-8"), tok.encode("utf-8")):
                return JSONResponse(
                    status_code=401,
                    content=errors.unauthorized(t("err.reason.bearer")).to_dict(),
                )
        return await call_next(req)

    # ---------------------------------------------------------------- locale
    # Added after _auth so it wraps it (outermost): error envelopes render in the
    # request locale. Per-request ContextVar binding — concurrent requests never
    # cross-talk; reset(token) at response end.
    @app.middleware("http")
    async def _locale(req: Request, call_next):
        raw = req.query_params.get("lang")
        header = req.headers.get("accept-language")
        if raw:
            code = i18n.normalize_locale(raw)
        elif header:
            code = i18n.locale_from_accept_language(header)
        else:
            code = i18n.get_locale()
        token = i18n.set_locale(code)
        try:
            return await call_next(req)
        finally:
            i18n.reset_locale(token)

    # ---------------------------------------------------------------- helpers
    def _asset_path(asset_id: str) -> str:
        if store.get_asset(asset_id) is None:
            raise errors.not_found(t("noun.asset_id", id=asset_id))
        return store.asset_path(asset_id)

    def _check_file_refs(spec: SimulationSpec) -> None:
        lay = spec.geometry.layout
        if lay.gds is not None and not lay.gds.startswith("asset:"):
            raise errors.bad_request(
                "layout.gds must be an asset:<sha256> reference",
                field="spec.geometry.layout.gds",
                actual=lay.gds,
                hint="Upload the GDS via POST /v1/assets first.",
                msg_key="err.E9001.gds_asset_ref",
            )
        if spec.grid.mesh.lines_file and not spec.grid.mesh.lines_file.startswith("asset:"):
            raise errors.bad_request(
                "mesh.lines_file must be an asset:<sha256> reference",
                field="spec.grid.mesh.lines_file",
                actual=spec.grid.mesh.lines_file,
                msg_key="err.E9001.lines_asset_ref",
            )
        fit = str((spec.geometry.materials or {}).get("fit_file", "builtin:palik_v1"))
        if not fit.startswith(("builtin:", "asset:")):
            raise errors.bad_request(
                "materials.fit_file must be builtin:<name> or asset:<sha256>",
                field="spec.geometry.materials.fit_file",
                actual=fit,
                msg_key="err.E9001.fit_ref",
            )
        if fit.startswith("builtin:"):
            from .. import materials

            name = fit.split(":", 1)[1]
            allowed = {x["lib"].split(":", 1)[1] for x in materials.list_builtin()}
            if name not in allowed:
                raise errors.bad_request(
                    f"unknown builtin material library {name!r}",
                    field="spec.geometry.materials.fit_file",
                    actual=fit,
                    hint="builtin: accepts only a shipped library name; upload external fits as assets.",
                    msg_key="err.E9001.builtin_unknown",
                    params={"name": repr(name)},
                )

    def _check_kernel(kernel) -> None:
        if kernel is None:
            return
        # Only fields the client explicitly set count (model_dump emits all defaults).
        bad = sorted(set(kernel.model_fields_set) & KERNEL_HOST_PATH_FIELDS)
        if bad:
            raise errors.bad_request(
                f"kernel overrides may not set host-path fields: {', '.join(bad)}",
                field="kernel",
                actual=bad,
                hint="Remove machine-local path knobs; the server owns its filesystem layout.",
                msg_key="err.E9001.kernel_host_path",
                params={"fields": ", ".join(bad)},
            )

    def _materialize(spec_dict: dict, dest: str) -> str:
        """Copy asset refs into ``dest`` and rewrite to local relative paths; write spec.json."""
        import shutil

        d = json.loads(json.dumps(spec_dict))
        lay = d["geometry"]["layout"]
        if (lay.get("gds") or "").startswith("asset:"):
            shutil.copy2(_asset_path(lay["gds"][6:]), os.path.join(dest, "in.gds"))
            lay["gds"] = "in.gds"
        mesh = d["grid"]["mesh"]
        if (mesh.get("lines_file") or "").startswith("asset:"):
            shutil.copy2(_asset_path(mesh["lines_file"][6:]), os.path.join(dest, "lines.json"))
            mesh["lines_file"] = "lines.json"
        mats = d["geometry"].setdefault("materials", {})
        fit = str(mats.get("fit_file", "builtin:palik_v1"))
        if fit.startswith("asset:"):
            shutil.copy2(_asset_path(fit[6:]), os.path.join(dest, "materials.json"))
            mats["fit_file"] = "materials.json"
        path = os.path.join(dest, "spec.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        return path

    def _job_state(job: dict) -> dict:
        ports, progress, ready = aggregate_progress(store, job)
        elapsed = None
        if job.get("started"):
            elapsed = (job.get("finished") or time.time()) - job["started"]
        etas = [p["eta_s"] for p in ports if p.get("eta_s") is not None]
        return {
            "id": job["id"],
            "state": job["state"],
            "created": job["created"],
            "started": job.get("started"),
            "finished": job.get("finished"),
            "title": job.get("title") or "",
            "backend": job.get("backend") or "cpu",
            "res": job.get("res"),
            "port_ids": job.get("port_ids") or [],
            "inject_ids": job.get("inject_ids") or [],
            "ports": ports,
            "progress": progress,
            "elapsed": elapsed,
            "eta_s": max(etas) if etas else None,
            "error": job.get("error"),
            "result_ready": ready,
        }

    def _get_job(jid: str) -> dict:
        job = store.get_job(jid)
        if job is None:
            raise errors.not_found(t("noun.job_id", id=jid))
        return job

    def _validate_port(job: dict, port: str | None) -> None:
        valid = set(job.get("port_ids") or []) | set(job.get("inject_ids") or [])
        if port is not None and port not in valid:
            raise errors.bad_request(
                f"unknown port {port!r}",
                field="port",
                actual=port,
                hint=f"Valid ports: {', '.join(sorted(valid)) or '(none)'}",
                msg_key="err.E9001.unknown_port",
                params={"port": repr(port), "valid": ", ".join(sorted(valid)) or "(none)"},
            )

    def _contained(jid: str, *parts: str) -> str:
        base = os.path.abspath(store.job_dir(jid))
        target = os.path.abspath(store.job_dir(jid, *parts))
        if not target.startswith(base + os.sep):
            raise errors.forbidden(f"path escapes the job directory: {os.path.join(*parts)}")
        return target

    # ---------------------------------------------------------------- capabilities
    @app.get("/v1/capabilities", response_model=Capabilities, responses=_ERROR_RESPONSES)
    async def capabilities():
        from .. import materials

        backends = executor.detect_backends()
        libs = materials.list_builtin()
        entries = sorted({e for lib in libs for e in lib["entries"]})
        cpu_free, gpu_free = scheduler.free_slots()
        default_core = S.CORE_ENTRY if S.CORE_ENTRY in entries else (entries[0] if entries else "")
        default_bg = S.CLAD_ENTRY if S.CLAD_ENTRY in entries else default_core
        return {
            "version": __version__,
            "backends": backends,
            "gpus": doctor.gpu_devices(),
            "cpu_slots": scheduler.cpu_slots,
            "cpu_slots_free": cpu_free,
            "gpu_slots": scheduler.gpu_slots,
            "gpu_slots_free": gpu_free,
            "materials": entries,
            "material_libraries": libs,
            "default_material": default_core,
            "default_background": default_bg,
            "default_band_um": S.BAND,
            "cost_table": dict(executor.COST),
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "locales": i18n.available_locales(),
            "default_locale": i18n.REFERENCE_LOCALE,
        }

    # ---------------------------------------------------------------- i18n
    @app.get("/v1/i18n/{locale}", response_model=I18nBundle, responses=_ERROR_RESPONSES)
    async def i18n_bundle(locale: str):
        """Public locale catalog subset for the Web UI (normalized, en-merged)."""
        return {**i18n.web_bundle(locale), "locales": i18n.available_locales()}

    # ---------------------------------------------------------------- assets
    @app.post("/v1/assets", response_model=AssetInfo, responses=_ERROR_RESPONSES)
    async def upload_asset(file: UploadFile = File(...)):
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise errors.payload_too_large(MAX_UPLOAD_BYTES)
        return store.add_asset(data, file.filename or "device.gds")

    @app.get(
        "/v1/assets/{asset_id}/layout", response_model=LayoutPayload, responses=_ERROR_RESPONSES
    )
    async def asset_layout(asset_id: str, budget: int = 300_000):
        return geometry.layout_payload(_asset_path(asset_id), budget=budget)

    @app.delete("/v1/assets/{asset_id}", response_model=DeleteResponse, responses=_ERROR_RESPONSES)
    async def delete_asset(asset_id: str):
        store.delete_asset(asset_id)
        return {"deleted": asset_id}

    # ---------------------------------------------------------------- scaffold
    @app.post("/v1/scaffold", response_model=ScaffoldResponse, responses=_ERROR_RESPONSES)
    async def scaffold(req: ScaffoldRequest):
        gds = _asset_path(req.asset_id)
        opts = dict(
            layer=req.layer,
            datatype=req.datatype,
            stack=req.stack,
            background=req.background or S.CLAD_ENTRY,
            band=req.band,
            t_after=req.t_after,
            nf=req.nf,
            pml=req.pml,
            clear=req.clear,
            clear_z=req.clear_z,
            edge=req.edge,
            margin=req.margin,
            enabled=req.enabled,
            modes=req.modes,
            gauss=req.gauss,
            t_max=req.t_max,
        )
        info = S.analyze(gds, req.layer, req.datatype, edge=req.edge)
        stack = req.stack or S.default_stack(req.layer, req.datatype)
        pl = S.plan(
            info,
            stack=stack,
            pml=req.pml,
            clear=req.clear,
            clear_z=req.clear_z,
            t_after=req.t_after,
            edge=req.edge,
            margin=req.margin,
            enabled=req.enabled,
            band=req.band,
            gauss=req.gauss,
            res_list=(req.res,) if req.res else S.RES_CANDIDATES,
        )
        nf = req.nf or S.NF
        for c in pl["cands"]:
            on = [p["id"] for p in c["ports"] if p.get("enabled", True)]
            inj = [x for x in (req.inject or []) if x in on] or on
            n_inj = 1 if req.gauss else max(1, len(inj))
            c["estimate"] = executor.estimate(
                c["cells"],
                c["steps"],
                n_inj,
                req.backend,
                threads=req.threads,
                parallel=req.parallel,
                precision=req.precision,
                nf=nf,
                planes=len(on),
                res=c["res"],
            )
            c["minutes"] = c["estimate"]["total"] / 60.0
            try:
                cs, _ = S.spec_draft(gds, res=c["res"], source=(req.inject or [None])[0], **opts)
                cs["geometry"]["layout"]["gds"] = f"asset:{req.asset_id}"
                cs["geometry"]["layout"]["sha256"] = req.asset_id
                c["spec"] = cs
            except errors.LfdtdError:
                c["spec"] = None
        spec, _summary = S.spec_draft(gds, res=req.res, source=(req.inject or [None])[0], **opts)
        spec["geometry"]["layout"]["gds"] = f"asset:{req.asset_id}"
        spec["geometry"]["layout"]["sha256"] = req.asset_id
        return {
            "spec": spec,
            "info": info,
            "cands": pl["cands"],
            "why": {str(k): v for k, v in pl["why"].items()},
            "nf": nf,
            "t_after": pl["t_after"],
            "z_half": pl["z_half"],
            "backend": req.backend,
        }

    # ---------------------------------------------------------------- validate
    @app.post("/v1/validate", response_model=ValidateResponse, responses=_ERROR_RESPONSES)
    async def validate(req: ValidateRequest):
        _check_file_refs(req.spec)
        spec_dict = req.spec.model_dump(by_alias=True)
        with tempfile.TemporaryDirectory(prefix="lfdtd_validate_") as td:
            path = _materialize(spec_dict, td)
            res = LocalClient().validate(
                path,
                backend=req.backend,
                threads=req.threads,
                parallel=req.parallel,
                precision=req.precision,
                res=req.res,
                deep=req.deep,
            )
        return res

    # ---------------------------------------------------------------- jobs
    @app.post("/v1/jobs", response_model=JobState, responses=_ERROR_RESPONSES)
    async def submit_job(req: JobRequest):
        _check_file_refs(req.spec)
        _check_kernel(req.kernel)
        ex = req.execution_request.model_dump()
        backend = ex.get("backend", "cpu")
        # Validate admission BEFORE creating any record/dir (no ghost queued jobs).
        if backend == "gpu" and scheduler.gpu_slots == 0:
            raise errors.backend_unavailable("gpu", "no GPU slot on this server")
        if req.idempotency_key:
            for j in store.list_jobs(limit=1000):
                if j.get("idempotency_key") == req.idempotency_key:
                    return _job_state(j)
        spec_dict = req.spec.model_dump(by_alias=True)
        jid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(4)
        job_dir = store.job_dir(jid)
        os.makedirs(job_dir, exist_ok=True)
        try:
            _materialize(spec_dict, job_dir)
            port_ids = [p["id"] for p in spec_dict["ports"]]
            gauss = spec_dict["excitation"]["source"].get("kind") == "gaussian"
            inject = ["src"] if gauss else (ex.get("ports") or port_ids)
            # Only the fields the client actually set override the spec-derived
            # kernel; exclude_unset avoids replaying all 83 defaults over the spec.
            kernel_dump = req.kernel.model_dump(exclude_unset=True) if req.kernel else None
            job = store.create_job(
                jid,
                spec_dict,
                ex,
                kernel_dump,
                req.idempotency_key,
                backend,
                spec_dict["grid"]["mesh"].get("res"),
                port_ids,
                inject,
                spec_dict.get("meta", {}).get("title", ""),
            )
            if job["state"] == "queued":
                try:
                    scheduler.submit(jid)
                except Exception:
                    store.delete_job(jid)  # roll back so a rejected submit leaves no ghost
                    raise
        except Exception:
            # A rejected submit (e.g. missing asset) must leave no directory behind.
            import shutil

            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        return _job_state(store.get_job(jid))

    @app.get("/v1/jobs", response_model=JobListResponse, responses=_ERROR_RESPONSES)
    async def list_jobs(limit: int = 50):
        out = []
        for j in store.list_jobs(limit):
            ports, progress, _ready = aggregate_progress(store, j)
            out.append(
                {
                    "id": j["id"],
                    "state": j["state"],
                    "created": j["created"],
                    "title": j.get("title") or "",
                    "backend": j.get("backend") or "cpu",
                    "res": j.get("res"),
                    "ports": len(j.get("port_ids") or []),
                    "progress": progress,
                }
            )
        return {"jobs": out}

    @app.get("/v1/jobs/{jid}", response_model=JobState, responses=_ERROR_RESPONSES)
    async def get_job(jid: str):
        return _job_state(_get_job(jid))

    @app.get("/v1/jobs/{jid}/events", responses=_ERROR_RESPONSES)
    async def job_events(jid: str):
        _get_job(jid)

        async def stream():
            while True:
                job = store.get_job(jid)
                if job is None:
                    break
                st = _job_state(job)
                yield f"data: {json.dumps(st)}\n\n"
                if st["state"] in TERMINAL_STATES:
                    break
                await asyncio.sleep(1.0)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/v1/jobs/{jid}/cancel", response_model=JobState, responses=_ERROR_RESPONSES)
    async def cancel_job(jid: str):
        scheduler.cancel(jid)
        return _job_state(_get_job(jid))

    @app.delete("/v1/jobs/{jid}", response_model=DeleteResponse, responses=_ERROR_RESPONSES)
    async def delete_job(jid: str):
        job = _get_job(jid)
        if job["state"] not in TERMINAL_STATES:
            raise errors.conflict(
                f"job {jid} is {job['state']}; cancel it before deleting",
                hint="POST /v1/jobs/{id}/cancel first.",
                msg_key="err.E9003.job_not_terminal",
                params={"jid": jid, "state": job["state"]},
            )
        store.delete_job(jid)
        return {"deleted": jid}

    @app.get("/v1/jobs/{jid}/result", response_model=JobResultResponse, responses=_ERROR_RESPONSES)
    async def job_result(jid: str, port: str | None = None):
        job = _get_job(jid)
        _validate_port(job, port)
        res = job.get("res")
        inject = job.get("inject_ids") or job.get("port_ids") or []
        done = [
            pid
            for pid in inject
            if res is not None
            and os.path.isfile(_contained(jid, "runs", f"r{res:g}_{pid}", "result.json"))
        ]
        port = port or (done[0] if done else (inject[0] if inject else None))
        if port is None:
            raise errors.not_found(t("noun.no_port_result"))
        path = _contained(jid, "runs", f"r{res:g}_{port}", "result.json")
        if not os.path.isfile(path):
            raise errors.not_found(t("noun.result_for_port", port=port))
        d = R.load(path)
        R.add_badges(d)
        d["badges"] = R.localize_badges(d["badges"], i18n.get_locale())
        outs = [R.load(_contained(jid, "runs", f"r{res:g}_{pid}", "result.json")) for pid in done]
        mat = R.matrix(outs) if outs else None
        metrics = None
        try:
            metrics = R.generic_metrics({o["injected"]: o for o in outs}, port, inject)
        except Exception:  # noqa: BLE001 - metrics must not block results
            metrics = None
        return {
            "port": port,
            "result": geometry._safe(d),
            "show": R.show(d),
            "matrix": geometry._safe(mat) if mat else None,
            "done_ports": done,
            "metrics": geometry._safe(metrics) if metrics else None,
        }

    @app.get(
        "/v1/jobs/{jid}/artifacts", response_model=ArtifactListResponse, responses=_ERROR_RESPONSES
    )
    async def job_artifacts(jid: str):
        _get_job(jid)
        base = store.job_dir(jid)
        out = []
        for root, _dirs, names in os.walk(base):
            for n in names:
                low = n.lower()
                touchstone = (
                    len(low) == 4
                    and low[0] == "."
                    and low[1] == "s"
                    and low[2].isdigit()
                    and low[3] == "p"
                )
                if not (touchstone or low.endswith((".png", ".npz", ".csv", ".json", ".txt"))):
                    continue
                p = os.path.join(root, n)
                out.append(
                    {
                        "rel": os.path.relpath(p, base).replace(os.sep, "/"),
                        "size": os.path.getsize(p),
                    }
                )
        return {"files": sorted(out, key=lambda x: x["rel"])}

    @app.get("/v1/jobs/{jid}/artifacts/{path:path}", responses=_ERROR_RESPONSES)
    async def job_artifact(jid: str, path: str):
        _get_job(jid)
        target = _contained(jid, path)
        if not os.path.isfile(target):
            raise errors.not_found(t("noun.artifact_path", path=path))
        return FileResponse(target)

    @app.get("/v1/jobs/{jid}/fields", response_model=FieldPayload, responses=_ERROR_RESPONSES)
    async def job_fields(jid: str, port: str | None = None):
        job = _get_job(jid)
        _validate_port(job, port)
        res = job.get("res")
        inject = job.get("inject_ids") or job.get("port_ids") or []
        port = port or (inject[0] if inject else None)
        if port is None or res is None:
            return {"planes": {}, "mode": None, "t_snap": None}
        npz = _contained(jid, "runs", f"r{res:g}_{port}", "plots", "fields.npz")
        return geometry.field_payload(npz)

    # ---------------------------------------------------------------- web UI
    if enable_web:
        from fastapi.responses import HTMLResponse

        static_root = resources.files("lightening_fdtd.web").joinpath("static")

        @app.get("/")
        async def index():
            html = static_root.joinpath("index.html").read_text(encoding="utf-8")
            return HTMLResponse(html)

        @app.get("/static/{name:path}")
        async def static_file(name: str):
            base = os.path.abspath(str(static_root))
            target = os.path.abspath(os.path.join(base, name))
            if not target.startswith(base + os.sep) or not os.path.isfile(target):
                raise errors.not_found(t("noun.static_file", name=name))
            return FileResponse(target)

    return app
