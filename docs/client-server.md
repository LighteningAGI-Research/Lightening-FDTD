# Client–Server Architecture & REST API

Lightening FDTD supports both local execution and a self-hosted compute server using the same `SimulationSpec` format:

- **Local mode (default):** `lfdtd run` and `lf.run` read local files directly and execute in-process or in per-port worker processes.
- **Client–server mode:** `lfdtd serve` hosts a REST API, job scheduler (CPU and GPU slots), SQLite job registry, content-addressed asset store, and optional Web UI. Clients submit specs over HTTP with `--server` (CLI) or `lf.submit` / `RemoteClient` (Python).

```
CLI / Python SDK ── local  ──> FDTD engine (local filesystem)
                 └── remote ──HTTP/SSE──> lfdtd serve ──> scheduler ──> worker processes
                                            │  SQLite jobs, asset & artifact store
                                            └── Web UI (optional, --web)
```

## Deploying the server

Install the server extra on the compute node (add `gpu` on CUDA machines):

```bash
pip install ".[server,gpu]"
```

**Localhost (single workstation):**

```bash
lfdtd serve --web                 # binds 127.0.0.1:8765, prints a one-time Bearer token
```

**Shared cluster node:**

```bash
umask 077 && head -c 32 /dev/urandom | base64 > token
lfdtd serve --host 0.0.0.0 --port 8765 --token-file ./token --web
```

### Operational notes

- **Authentication:** All API requests carry `Authorization: Bearer <token>`. Binding to a non-loopback address requires a `0600` `--token-file` (secrets are never passed on the command line or logged). Front non-loopback HTTP servers with TLS or an SSH tunnel. Loopback servers also enforce a strict Host/Origin allowlist.
- **Single-worker process:** Run a single server process (`--workers 1`, the default) per workspace root; GPU/CPU slot allocation is managed in-process, and the workspace directory is locked to prevent concurrent server instances.
- **Restart recovery:** Running job process-group IDs are recorded in SQLite. If the server restarts unexpectedly, unfinished jobs are marked `failed` and any lingering worker processes are cleaned up before slots are reassigned.

## Assets & job submission

Specs submitted to the server reference uploaded files via `asset:<sha256>` rather than server-side paths. `lfdtd run --server` and `RemoteClient` handle this automatically—uploading local GDS, mesh, or external material files once per SHA-256 hash (up to 256 MB per file) and rewriting references in the submitted spec.

Optional `idempotency_key` on `POST /v1/jobs` prevents duplicate submissions when retrying over unreliable networks: repeating the same key returns the existing job instead of consuming another GPU slot.

## Job lifecycle & cancellation

Job states progress through:

```
queued -> running -> succeeded | partial_failed | failed | canceled
```

Canceling a job (`POST /v1/jobs/{id}/cancel`) is idempotent. Queued jobs cancel immediately; running jobs send `SIGTERM` to the entire worker process group (including mode-solver child processes), escalating to `SIGKILL` on timeout before releasing the compute slot.

## REST API (v1)

Export the full OpenAPI 3.1 contract anytime with `lfdtd schema --target openapi --json`. All error responses use the structured format documented in [Errors & Exit Codes](errors.md).

Pass `?lang=<locale>` or an `Accept-Language` header to localize human-readable error messages, validation notices, and result summaries (see [i18n](i18n.md)); `RemoteClient` sends `Accept-Language` automatically.

| Endpoint | Description |
|---|---|
| `GET /v1/capabilities` | Available backends, GPUs/VRAM, free slots, built-in materials, version, and locales |
| `GET /v1/i18n/{locale}` | Web UI message catalog for a locale (merged over `en`) |
| `POST /v1/assets` | Upload a GDS, material, or mesh file (≤ 256 MB, SHA-256 addressed) |
| `GET /v1/assets/{id}/layout` | 2D/3D layout geometry projection for visualization |
| `DELETE /v1/assets/{id}` | Delete an unreferenced asset |
| `POST /v1/scaffold` | Generate a draft `SimulationSpec` from an uploaded asset |
| `POST /v1/validate` | Validate a spec and return a runtime/memory budget estimate |
| `POST /v1/jobs` | Submit `{spec, kernel?, execution_request, idempotency_key?}` |
| `GET /v1/jobs` | List recent and active jobs |
| `GET /v1/jobs/{id}` | Inspect job state, per-port progress, ETA, and any error details |
| `GET /v1/jobs/{id}/events` | Server-Sent Events (SSE) stream of live job progress snapshots |
| `POST /v1/jobs/{id}/cancel` | Cancel a queued or running job |
| `DELETE /v1/jobs/{id}` | Delete a completed/failed/canceled job record and its artifacts |
| `GET /v1/jobs/{id}/result` | Fetch structured simulation results (including partial per-port results) |
| `GET /v1/jobs/{id}/artifacts` | List generated artifact files |
| `GET /v1/jobs/{id}/artifacts/{path}` | Download a specific artifact file |
| `GET /v1/jobs/{id}/fields` | Fetch base64-encoded `float32` field slices for browser rendering |
