# Web UI

Lightening FDTD includes an offline-capable browser interface served directly by `lfdtd serve --web`. It uses the same `/v1/*` API as the CLI and Python SDK, so everything done in the browser can also be scripted.

## Starting the Web UI

```bash
pip install ".[server]"
lfdtd serve --web                 # listens on http://127.0.0.1:8765 and prints a one-time token
```

Open `http://127.0.0.1:8765` in your browser and paste the printed access token when prompted.

For a shared GPU workstation or cluster node:

```bash
umask 077 && head -c 32 /dev/urandom | base64 > token
lfdtd serve --host 0.0.0.0 --port 8765 --token-file ./token --web
```

Expose non-loopback instances only through TLS or an SSH tunnel (for example `ssh -L 8765:127.0.0.1:8765 user@gpu-node`).

## Workflow pages

1. **Home** — Drag and drop a `.gds` layout file to begin a new simulation, or reopen recent jobs from the workspace.
2. **Model & Run** — Switch between **2D layout**, **3D extrusion**, and **cross-section** views (zoom, pan, distance measurement, and clickable ports). Configure wavelength band, mesh resolution (with runtime and memory estimates), stack layers, port selection, and advanced numerical settings in the side rail. Starting a job streams live per-port progress cards and allows one-click cancellation.
3. **Results & Diagnostics** — Choose an injection port to inspect credibility badges (phase, energy conservation, mode quality, and field decay), interactive S-parameter spectra (wavelength in nm or frequency in THz; linear or dB), the S-matrix summary table, time-domain field slices with optional structure overlay, port mode metrics (`neff` and TE fraction), and downloadable artifacts (Touchstone `.sNp`, CSV, PNG, JSON).

Job URLs (`?job=<id>&page=model|result`) are bookmarkable and reconnect cleanly on refresh.

## Language & theme

- Use the **language menu** in the top bar to switch live between installed languages (`English` and `简体中文` out of the box; newly added locale packs appear automatically). Priority order: URL `?lang=` > saved preference > browser language > `en`.
- Use the **theme button** in the top bar to toggle light and dark modes.

## Authentication & security

- On first visit, the browser prompts for the server's Bearer token and keeps it in `sessionStorage` for the current tab session (you can update it anytime via the key icon in the top bar).
- Every request—including live SSE progress streams and artifact downloads—sends the token in the `Authorization` header rather than in URL query parameters.
- Uploads are limited to 256 MB, stored by SHA-256 hash, and artifact/static downloads reject path traversal.
- Each workspace directory allows only one active `lfdtd serve` process at a time.
