# Lightening FDTD

[![CI](https://github.com/LighteningAGI-Research/Lightening-FDTD/actions/workflows/ci.yml/badge.svg)](https://github.com/LighteningAGI-Research/Lightening-FDTD/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)

**GPU-accelerated, self-hosted 3D FDTD solver for integrated photonics.**

[中文导览](README.zh-CN.md) · [Quickstart](docs/quickstart.md) · [Schema](docs/schema.md) · [GPU & Multi-GPU](docs/multi-gpu.md) · [Limitations](docs/limits.md)

## Overview

Lightening FDTD turns GDSII layouts into broadband S-parameters using a non-uniform 3D FDTD engine with CFS-PML boundaries, Lorentz/Drude material dispersion, and waveguide port mode decomposition.

Run simulations directly on your own workstation via CLI or Python, or host the bundled compute server and Web UI on a shared GPU node—everything is open source under Apache-2.0.

## Quickstart

### 1. Install

```bash
git clone https://github.com/LighteningAGI-Research/Lightening-FDTD
cd Lightening-FDTD
pip install .                  # core CLI, Python SDK, and CPU engine
```

Optional extras:

```bash
pip install ".[gpu]"           # NVIDIA CUDA 12/13 runtime
pip install ".[server]"        # compute server and Web UI
pip install ".[viz]"           # matplotlib plotting
pip install ".[all]"           # all optional components
```

### 2. Verify your setup (~15 s on CPU)

```bash
lfdtd doctor --selftest
```

Or run the minimal straight-waveguide example:

```bash
cd examples/straight_waveguide
python run.py
```

### 3. Simulate your own GDS layout

**Local workflow** (reads and writes local files directly):

```bash
lfdtd inspect device.gds
lfdtd scaffold device.gds -o spec.json --res 20
lfdtd validate spec.json
lfdtd run spec.json --out runs
lfdtd results runs --export    # Touchstone .sNp + CSV
```

**Remote GPU server workflow** (submit the same spec to a compute node):

```bash
# On the compute node:
pip install ".[server,gpu]"
lfdtd serve --host 0.0.0.0 --token-file ./token --web

# On your machine:
lfdtd run spec.json --server http://node:8765 --token-file ./token --detach
lfdtd jobs wait <job_id> --server http://node:8765 --token-file ./token
```

### 4. Interactive Web UI

Prefer a browser workflow? Start the built-in Web UI on your workstation (or a GPU server):

```bash
pip install ".[server]"
lfdtd serve --web              # listens on http://127.0.0.1:8765 and prints a one-time token
```

1. Open `http://127.0.0.1:8765` in your browser and paste the printed access token.
2. Drag and drop a `.gds` file on the **Home** page (or reopen a recent job).
3. On **Model & Run**, inspect 2D / 3D / cross-section views, adjust wavelength band, mesh resolution, and ports, then click **Start run**.
4. Watch live per-port progress, then open **Results & Diagnostics** to inspect S-parameter curves, S-matrix tables, field slices, and download Touchstone `.sNp` / CSV files. Use the top-bar menu to switch between English and Simplified Chinese anytime.

For a remote GPU machine, start `lfdtd serve --web` there and forward the port with `ssh -L 8765:127.0.0.1:8765 user@gpu-node`, or see the [Web UI Guide](docs/web.md) and [Client–Server Guide](docs/client-server.md).

See the [Quickstart Guide](docs/quickstart.md) for the Python SDK walkthrough and full CLI/server examples.

## Bundled Examples

- [`examples/straight_waveguide`](examples/straight_waveguide/README.md) — minimal self-contained CPU walkthrough (`python run.py`)
- Ready-to-run photonic device specs (`examples/<device>/spec.json`) with GDS layouts and built-in dispersive materials (`builtin:palik_v1`):
  `crossing`, `dc` (directional coupler), `mmi`, `mode` (mode converter), `psr` (polarization splitter-rotator), and `ring` (ring resonator).

```bash
lfdtd run examples/ring/spec.json --backend gpu --out runs_ring
```

## Key Capabilities

- **Integrated Photonics Physics**: non-uniform segmented meshes, CFS-PML, arbitrary Lorentz/Drude dispersion poles, subpixel averaging, waveguide port mode solving (TE/TM, higher-order modes, conformal-mapped bent ports), Gaussian beam excitation, closed flux-box energy conservation checks, and time-domain probes with harmonic inversion (Q / resonance extraction) in `float32` or `float64`.
- **Multi-Hardware Acceleration**: native CUDA C++ kernels for NVIDIA GPUs (CUDA 12/13) and Alibaba PPU (`PPU-ZW810E`), multi-GPU domain decomposition across single or multiple nodes, plus a numba CPU backend.
- **Local & Self-Hosted Workflows**: run locally with direct file I/O from the CLI or Python SDK, or deploy the bundled REST server with content-addressed uploads, live SSE progress streaming, and job management.
- **Interactive Web UI**: upload a GDS layout in the browser to inspect 2D, 3D, and cross-section views, configure ports and meshing, launch jobs, and examine interactive S-parameter charts and field slices offline.
- **Script & Agent Friendly**: 9 CLI subcommands (`inspect`, `scaffold`, `validate`, `run`, `jobs`, `results`, `schema`, `doctor`, `serve`) with `--json` output, deterministic exit codes, structured error diagnostics with suggested fixes, and a matching Python SDK.
- **Bilingual Interface (`en` / `zh-CN`)**: native English and Simplified Chinese across CLI, SDK, REST API, and Web UI (`--lang`, `LFDTD_LANG`, `Accept-Language`, or the header language menu), extensible via JSON locale packs.

## Documentation

| Document | Description |
|---|---|
| [Quickstart](docs/quickstart.md) | Installation options, local & remote tutorials, Python SDK |
| [Configuration Schema](docs/schema.md) | `SimulationSpec`, `ExecutionConfig`, `KernelConfig`, and output files |
| [GPU & Multi-GPU](docs/multi-gpu.md) | NVIDIA CUDA, Alibaba PPU, multi-GPU launcher, multi-node runs |
| [Client–Server & API](docs/client-server.md) | Deploying the compute server, authentication, REST endpoints |
| [Web UI](docs/web.md) | Browser workflow, views, language switching, security notes |
| [Errors & Exit Codes](docs/errors.md) | Error format, CLI exit codes, and error-code lookup |
| [Internationalization](docs/i18n.md) | Switching languages and adding custom locale packs |
| [Limitations](docs/limits.md) | Modeling assumptions, numerical tradeoffs, and known boundaries |

## Important Modeling Boundaries

Each port tracks one mode; layout polygons must be hole-free and stack layers must occupy disjoint z intervals. The built-in `builtin:palik_v1` library provides fitted Lorentz models for common silicon photonics materials—for foundry-specific processes, supply your own fitted dispersion JSON. Please review [Limitations](docs/limits.md) before relying on simulation results for design sign-off.

## License

Licensed under the [Apache License 2.0](LICENSE).
