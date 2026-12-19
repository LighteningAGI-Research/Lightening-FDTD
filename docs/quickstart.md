# Quickstart

This guide walks through installing Lightening FDTD, running your first simulation locally, using the Python SDK, and optionally submitting jobs to a remote GPU server.

**Units used everywhere:** length in **µm**, frequency in **1/µm** (for example, λ = 1.5 µm ↔ f = 0.6667 µm⁻¹), and time in **µm/c**. Relative file paths inside a spec resolve against the directory containing that spec file.

## 1. Installation

Lightening FDTD supports Python 3.10–3.13 on Linux:

```bash
git clone https://github.com/LighteningAGI-Research/Lightening-FDTD
cd Lightening-FDTD

pip install .                  # core CLI, Python SDK, and CPU engine
pip install ".[viz]"           # + matplotlib plotting
pip install ".[server]"        # + compute server and Web UI
pip install ".[gpu]"           # + NVIDIA CUDA 12/13 runtime
pip install ".[all]"           # all optional extras
```

If a feature needs an optional package that is not installed, `lfdtd` exits immediately with code `3` and prints the install command. For NVIDIA CUDA details and Alibaba PPU (`PPU-ZW810E`) installation, see [GPU & Multi-GPU](multi-gpu.md).

## 2. Run a 15-second example

Verify your environment with the built-in self-test:

```bash
lfdtd doctor --selftest
```

Or run the bundled straight-waveguide script:

```bash
cd examples/straight_waveguide
python run.py
```

Six ready-to-run photonic device examples are also included under `examples/` (`crossing`, `dc`, `mmi`, `mode`, `psr`, `ring`), each with a GDS layout and a `spec.json` using the built-in `builtin:palik_v1` dispersion library:

```bash
lfdtd run examples/crossing/spec.json --backend gpu --out runs_crossing
lfdtd run examples/ring/spec.json --backend gpu --out runs_ring
```

## 3. Simulate your own GDS layout

In the default local workflow, `lfdtd` reads your GDS and material files directly and writes results to a local directory:

```bash
lfdtd inspect device.gds                                   # list cells and layers
lfdtd scaffold device.gds -o spec.json --res 20 --band 0.625 0.667
lfdtd validate spec.json --deep                            # check geometry, mesh, and runtime estimate
lfdtd run spec.json --out runs                             # run one job per injected port
lfdtd results runs --export --format both                  # print summary + export Touchstone .sNp & CSV
```

### Common `lfdtd run` options

| Option | Purpose |
|---|---|
| `--backend cpu\|gpu` | Select CPU (numba) or GPU (CUDA/NVRTC) execution |
| `--ports p1,p2` | Run only a subset of injection ports |
| `--res R` | Override base mesh resolution (cells/µm) |
| `--precision float32\|float64` | GPU precision (`float32` default; CPU always uses `float64`) |
| `--threads N` / `--parallel N` | CPU threads per port / number of ports run in parallel |
| `--strict` | Exit non-zero if fields have not sufficiently decayed |
| `--plots LIST` | Select plots (`s_parameters,conservation,fields,port_mode`) |
| `--kernel KEY=VAL` | Advanced kernel tuning override (repeatable; see [Schema](schema.md#kernelconfig-advanced-kernel-tuning)) |
| `--json` | Emit machine-readable JSON on stdout (available on all subcommands) |
| `--lang en\|zh-CN` | Set output language (also `LFDTD_LANG`; see [i18n](i18n.md)) |

Flags left unspecified fall back to `LFDTD_*` environment variables (see [ExecutionConfig](schema.md#executionconfig-compute--scheduling)).

## 4. Python SDK

The Python API mirrors the CLI verbs:

```python
import lightening_fdtd as lf

# 1. Inspect and scaffold a simulation from a GDS file
info = lf.inspect_gds("device.gds")
spec = lf.scaffold("device.gds", "model", res=20)

# 2. Validate before running
report = lf.validate(spec)
assert report["ok"], report["problems"]

# 3. Run locally (CPU or GPU)
results = lf.run(
    spec,
    "runs",
    ports=["p1"],
    execution=lf.ExecutionConfig(backend="cpu", threads=4, port_parallel=2),
)

# 4. Load saved results
res = lf.load_result("runs/r20_p1")

# Optional helpers
diag = lf.doctor()  # environment diagnostics
fit = lf.fit_material(f, eps, n_lorentz=2, dt=0.01)  # fit sampled eps(f) to Lorentz poles

with lf.use_locale("zh-CN"):
    zh_report = lf.validate(spec)  # localized diagnostics
```

To submit the same `spec` object to a remote server instead of running locally:

```python
job = lf.submit(spec, "http://node:8765", token_file="./token")
```

## 5. Interactive Web UI

Lightening FDTD ships a browser-based interface for interactive layout inspection, meshing, job execution, and result exploration:

```bash
pip install ".[server]"        # add ",gpu" on CUDA machines: pip install ".[server,gpu]"
lfdtd serve --web              # listens on http://127.0.0.1:8765 and prints a one-time token
```

**Using the browser UI:**

1. Open `http://127.0.0.1:8765` and paste the access token printed by `lfdtd serve` into the prompt (you can change it anytime via the key icon in the top bar).
2. **Home:** drag and drop a `.gds` file onto the upload zone, or click a recent job to resume viewing it.
3. **Model & Run:** switch between **2D**, **3D**, and **Section** views (scroll to zoom, drag to pan/rotate, click a port to inspect it). Adjust wavelength band, mesh resolution, layer stack, injection ports, and advanced settings in the right rail, check the runtime/memory estimate, and click **Start run**.
4. **Results & Diagnostics:** once finished, click **View results** to inspect credibility badges, interactive S-parameter curves (nm / THz, linear / dB), the S-matrix table, field slices, and download Touchstone `.sNp` / CSV / PNG / JSON files.
5. Use the top-bar dropdown to switch live between **English** and **简体中文**, or click the theme button for light/dark mode.

**Using the Web UI on a remote GPU workstation:** run `lfdtd serve --web` on the GPU node (keeping loopback binding) and forward the port from your laptop:

```bash
ssh -L 8765:127.0.0.1:8765 user@gpu-node
```

Then open `http://127.0.0.1:8765` locally. For multi-user cluster binding (`--host 0.0.0.0`), see the next section and [Web UI Guide](web.md).

## 6. Remote compute server (CLI)

Start the compute server on a shared GPU node:

```bash
# Create a private token file (required when binding to a non-loopback interface)
umask 077 && head -c 32 /dev/urandom | base64 > token
lfdtd serve --host 0.0.0.0 --port 8765 --token-file ./token --web
```

When listening on a non-loopback address, put the server behind TLS or an SSH tunnel. On loopback (`127.0.0.1`, the default), `lfdtd serve --web` generates a one-time random token and prints it at startup.

Submit and manage jobs from your laptop:

```bash
lfdtd run spec.json --server http://node:8765 --token-file ./token --detach
lfdtd jobs list   --server http://node:8765 --token-file ./token
lfdtd jobs wait <id> --server http://node:8765 --token-file ./token --timeout 3600
lfdtd jobs fetch <id> --server http://node:8765 --token-file ./token --dest ./local
lfdtd jobs cancel <id> --server http://node:8765 --token-file ./token
```

Local GDS and external material files are uploaded automatically by content hash—no manual file copying is needed.

## 7. Environment diagnostics

```bash
lfdtd doctor --json        # check NumPy/SciPy/Numba, CPU/GPU, NVRTC, materials, sparse LU
lfdtd doctor --selftest    # run a quick end-to-end waveguide check on CPU
```

Include `lfdtd doctor --json` output when reporting environment or hardware issues.

## Next steps

- [Configuration Schema](schema.md) — full reference for `SimulationSpec`, `ExecutionConfig`, and `KernelConfig`
- [GPU & Multi-GPU](multi-gpu.md) — NVIDIA CUDA, Alibaba PPU, and multi-GPU domain decomposition
- [Client–Server & API](client-server.md) — REST endpoints, authentication, and job lifecycle
- [Web UI](web.md) — interactive browser workflow
- [Limitations](limits.md) — modeling assumptions and numerical boundaries
