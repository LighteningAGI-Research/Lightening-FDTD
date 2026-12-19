# Client–server architecture

Two execution modes share one spec format and one protocol:

- **Local serverless (default)**: `LocalClient` / `lfdtd run` read local files and run
  the engine in-process (or in per-port child processes). Zero FastAPI dependency.
- **Cluster client–server**: `RemoteClient` / `--server <url>` upload local file
  references as content-addressed assets and drive a remote `lfdtd serve` over
  HTTP/REST + SSE. The server is a single-worker FastAPI app with an in-process
  scheduler (CPU slots + GPU slots), SQLite job state and an artifact store.

```
lfdtd / SDK ── LocalClient ──> engine (local files)
           └── RemoteClient ──HTTP──> lfdtd serve ──> scheduler ──> worker process group
                                        │  SQLite state, asset store, artifacts
                                        └── Web UI (optional, same API)
```

## REST API (v1)

All endpoints return the unified error envelope on failure (see [Errors](errors.md));
FastAPI's default `{detail: ...}` is never exposed. The static contract ships in the
package (`lfdtd schema --target openapi`).

Request language: `?lang=` query parameter > `Accept-Language` header > server
environment default; human-readable text (error messages, validation problems,
result summaries, badge `why`) renders in that locale while codes, categories and
exit statuses stay invariant. `RemoteClient` sends `Accept-Language` automatically.
See [i18n](i18n.md).

| Endpoint | Purpose |
|---|---|
| `GET /v1/capabilities` | backends, GPUs/VRAM, free slots, builtin materials, version, `locales` |
| `GET /v1/i18n/{locale}` | public locale catalog subset for the Web UI (en-merged) |
| `POST /v1/assets` | upload GDS/material/mesh file (≤ 256 MB, SHA-256 addressed) |
| `GET /v1/assets/{id}/layout` | 2D/3D layout projection payload for the Web UI |
| `DELETE /v1/assets/{id}` | explicit deletion of unreferenced assets (no auto TTL) |
| `POST /v1/scaffold` | stateless auto-modeling from an uploaded asset |
| `POST /v1/validate` | stateless pre-check + hardware budget estimate |
| `POST /v1/jobs` | submit `{spec, kernel?, execution_request, idempotency_key?}` |
| `GET /v1/jobs` | list recent & running jobs |
| `GET /v1/jobs/{id}` | state machine, per-port progress, ETA, structured error |
| `GET /v1/jobs/{id}/events` | SSE live progress stream |
| `POST /v1/jobs/{id}/cancel` | idempotent cancel (process-group SIGTERM → SIGKILL) |
| `DELETE /v1/jobs/{id}` | explicit deletion of terminal job records & artifacts |
| `GET /v1/jobs/{id}/result` | structured result (per port; partial results available) |
| `GET /v1/jobs/{id}/artifacts` | enumerate artifact files |
| `GET /v1/jobs/{id}/artifacts/{path}` | safe artifact download (traversal-guarded) |
| `GET /v1/jobs/{id}/fields` | base64 float32 field slices for browser rendering |

## Assets & job submission

File references in a submitted spec must be `asset:<sha256>` — the server **never**
accepts raw server-side paths (no arbitrary file reads). `RemoteClient` transparently
uploads local `layout.gds` / `FileMesh` / external material JSON once per content hash
and rewrites the spec. Server-only execution fields (`output_dir`, `bind_host`,
`token_file`, ...) are rejected. `idempotency_key` makes agent retries safe: the same
key returns the same job instead of occupying a second GPU slot.

## Job lifecycle & cancellation

States: `queued → running → succeeded | partial_failed | failed | canceled`
(`canceling` transient). Cancellation is process-group based: queued jobs flip to
`canceled` immediately; running jobs get SIGTERM to the whole group (mode-solver
children included), escalating to SIGKILL on timeout, then the slot is released.
SQLite persists each running job's `pgid` + process start time; on restart the server
reconciles — killing verified orphans (PID-reuse safe) and marking unfinished jobs
`failed`, so no slot is ever double-booked on top of an orphan. Graceful shutdown
kills all child groups. One worker per server (`--workers > 1` is rejected): the slot
table lives in process memory.

## Authentication

- **Loopback (`127.0.0.1`, default)**: per-launch random token, printed once at
  startup (never printed when `--token-file` is given), plus a strict Host/Origin
  allowlist. Send it as `Authorization: Bearer <token>`.
- **Cluster (`0.0.0.0`)**: `--token-file` (0600) is mandatory; any Host is accepted so
  clients can connect via node IP/DNS. Front plain HTTP with TLS or an SSH tunnel.

## Streaming progress

`GET /v1/jobs/{id}/events` is an SSE stream of job-state snapshots. Browsers consume
it with `fetch` + `Authorization` header (the token is never placed in a URL); the CLI
`jobs wait` blocks on the same stream with `--timeout`. Progress is aggregated from
each port's atomically-written `progress.json`.
