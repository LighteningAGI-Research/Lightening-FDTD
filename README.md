# Lightening FDTD

[![CI](https://github.com/LighteningAGI-Research/Lightening-FDTD/actions/workflows/ci.yml/badge.svg)](https://github.com/LighteningAGI-Research/Lightening-FDTD/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)

**Open, self-hosted, GPU-accelerated 3D FDTD engine for integrated photonics (PIC).**

[中文导览](README.zh-CN.md) · [Quickstart](docs/quickstart.md) · [Schema](docs/schema.md) · [Limitations](docs/limits.md)

## Why Lightening FDTD

Lightening FDTD turns a GDS layout into S-parameters with a non-uniform 3D FDTD
engine (CFS-PML, Lorentz/Drude dispersion, port mode decomposition), while keeping
your data on your own hardware: a light client runs locally with zero services, and
the same spec can be submitted to a self-hosted compute server with a REST API, live
progress streaming and a browser UI. Everything is Apache-2.0 — engine, server, CLI
and Web UI — with no per-run cloud billing.

## 30-second quickstart

Install from source (not yet published to PyPI):

```bash
git clone https://github.com/LighteningAGI-Research/Lightening-FDTD
cd Lightening-FDTD
pip install .                        # light client: no GPU, no server required
lfdtd doctor --selftest              # tiny synthetic waveguide, end-to-end on CPU
```

Run the bundled open example (synthetic materials, no external data):

```bash
cd examples/straight_waveguide
python run.py                        # GDS -> spec -> CPU FDTD -> S-parameters
```

Six real photonic devices (`crossing`, `dc`, `mmi`, `mode`, `psr`, `ring`) ship as
ready-to-run `lightening_fdtd.spec/1` specs with GDS layouts and the
`builtin:palik_v1` dispersion library: `lfdtd run examples/ring/spec.json --backend gpu`.

Your own device, local serverless mode (the default, first-class experience):

```bash
lfdtd scaffold device.gds -o spec.json --res 20
lfdtd validate spec.json
lfdtd run spec.json --out runs
lfdtd results runs --export          # Touchstone .sNp + CSV
```

Cluster client–server mode (same spec, remote compute):

```bash
# on the compute node (from a source checkout):
pip install ".[server,gpu]"
lfdtd serve --host 0.0.0.0 --token-file ./token --web   # token file must be 0600
# on your machine:
lfdtd run spec.json --server http://node:8765 --token-file ./token --detach
lfdtd jobs wait <job_id> --server http://node:8765 --token-file ./token
```

See the [Quickstart](docs/quickstart.md) for the Python SDK equivalents and
[Client–server](docs/client-server.md) for the full API contract.

## Features

- **Physics**: non-uniform segmented meshes, CFS-PML, arbitrary Lorentz/Drude poles,
  subpixel averaging, port mode solving (TE/TM, higher-order, bent cross-sections via
  conformal mapping), Gaussian beam sources, flux-box energy conservation, time probes
  with harmonic inversion (Q / resonance extraction), `float32` / `float64`.
- **Native GPU acceleration**: CUDA C++ backend on NVIDIA GPUs (CUDA 12/13) and
  Alibaba PPU (`PPU-ZW810E`), with multi-GPU domain decomposition; CPU (numba) fallback
  everywhere.
- **Two first-class modes**: local serverless runs (direct file I/O, zero FastAPI
  dependency) and a self-hosted compute server (REST API, content-addressed
  assets, SSE progress, idempotent submit, process-group cancel, restart reconciliation).
- **Agent-native interface**: 9 orthogonal CLI verbs (`inspect`, `scaffold`, `validate`,
  `run`, `jobs`, `results`, `schema`, `doctor`, `serve`), global `--json`,
  deterministic exit codes, structured errors with `suggested_fix`, and an isomorphic
  Python SDK.
- **Native i18n**: English + Simplified Chinese across CLI, SDK, REST and Web UI
  (`--lang` / `LFDTD_LANG` / `Accept-Language` / header selector); machine contracts
  stay locale-invariant and adding a language is a drop-in JSON file. See [i18n](docs/i18n.md).
- **Web UI**: drag a GDS into the browser, inspect 2D/3D/section views, run and watch
  live S-parameter / field-slice results — native JS, no CDN, offline-capable.
- **Safety**: no `pickle` on any user input, typed safe comm frames with HMAC handshake,
  loopback random token or mandatory `0600` cluster token file, path-traversal guards.
- **Verification**: analytic physics tests (Fresnel/TMM conservation, Yee dispersion,
  slab waveguide modes, Mie scattering) and clean-wheel CI smoke.

## Documentation

| Page | Contents |
|---|---|
| [Quickstart](docs/quickstart.md) | install variants, local & cluster walkthroughs, SDK |
| [Schema](docs/schema.md) | `SimulationSpec` / `ExecutionConfig` / `KernelConfig`, units, result files |
| [Client–server](docs/client-server.md) | REST contract, assets, job lifecycle, auth |
| [Errors](docs/errors.md) | error envelope, code segments, exit codes |
| [i18n](docs/i18n.md) | bilingual output, locale resolution, drop-in language packs |
| [Limitations](docs/limits.md) | honest boundaries and workarounds |
| [Web UI](docs/web.md) | pages, browser auth, security boundary |
| [Multi-GPU](docs/multi-gpu.md) | launcher, distributed env contract, trust boundary |

## Limitations

One port carries one mode; geometries must be hole-free with non-overlapping stack
layers. The built-in material library is `builtin:palik_v1` (a fitted Lorentz pole
library for common photonics materials) — bring your own literature-fit JSON for
process-specific materials. Read [Limitations](docs/limits.md) before trusting a curve.

## License

[Apache License 2.0](LICENSE) — explicit patent grant, friendly to academic and
commercial use.