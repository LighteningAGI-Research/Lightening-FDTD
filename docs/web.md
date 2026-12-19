# Web UI

A browser workflow over the same compute API: drag in a GDS, inspect the device,
adjust ports / resolution / post-processing, run, and watch interactive results.
Native JS + canvas, no CDN, offline-capable; served by the compute server itself.

```bash
pip install ".[server]"
lfdtd serve --web                 # loopback default; prints a one-time token
# open http://127.0.0.1:8765 and paste the token
```

Cluster nodes: `lfdtd serve --host 0.0.0.0 --token-file ./token --web` (front with
TLS/SSH). The UI is optional — everything it does is available via CLI/SDK.

## Pages

1. **Start** — drag in a `.gds` (layers/polygon counts parsed client-side from the
   uploaded asset) and reopen recent jobs from the workspace.
2. **Model & run** — 2D layout / 3D extrusion / section views (zoom, pan, port
   toggles); parameter panels for band, resolution (with legal-res hints and budget
   estimates), stack & ports, and advanced numerics. Edits re-derive ports and
   estimates automatically (`POST /v1/scaffold` / `POST /v1/validate`). Per-port
   progress cards stream over SSE; cancel kills the remote process group too.
3. **Results & diagnostics** — injection-port selector, credibility badges
   (phase / energy / mode / decay), S-parameter charts (λ or THz, linear or dB),
   S-matrix table, field slices rendered from base64 float32 planes (`/v1/jobs/{id}/fields`),
   port statistics (neff / TE fraction), and artifact downloads (.sNp, CSV, PNG, JSON).

URL parameters `?job=<id>&page=model|result` are bookmarkable; a refresh reconnects
to the last job.

## Language

The header language selector switches the whole UI between the installed locales
(`en` / `zh-CN` out of the box; options come from `capabilities.locales`, so a
drop-in third pack appears automatically). Priority: URL `?lang=` >
`localStorage["lfdtd.lang"]` > browser language > `en`. Every API call carries
`Accept-Language`, so server-rendered validation problems and error banners match
the UI language; result badges re-render instantly from `reason_code + params`
without refetching. Static PNG artifacts stay in scientific English. See
[i18n](i18n.md).

## Authentication in the browser

On first visit the UI asks for the token and keeps it in `sessionStorage`. Every API
call — including the SSE progress stream and artifact downloads — uses `fetch` with
an `Authorization: Bearer` header; the token is never placed in a URL (no leakage via
logs, history or Referer). Loopback servers also enforce a Host/Origin allowlist.

## Security boundary

- Loopback (`127.0.0.1`) by default; non-loopback requires a `0600` `--token-file`.
- Uploads are content-addressed, size-limited (256 MB) and SHA-256 verified.
- Artifact and static paths are traversal-guarded (`..` rejected); the server never
  reads arbitrary server-side paths from a spec.
- One workspace root is locked to one live server (advisory flock, fail-fast).
