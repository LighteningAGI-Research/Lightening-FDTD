# Quickstart

Units throughout: length **µm**, frequency **1/µm** (λ = 1.5 µm ↔ f = 0.6667),
time **µm/c**. Relative paths in a spec resolve against the spec file's directory.

Install from source (Python 3.10–3.13, Linux; not yet published to PyPI):

```bash
git clone https://github.com/LighteningAGI-Research/Lightening-FDTD
cd Lightening-FDTD
pip install .                  # light client: local CPU runs, CLI, SDK
pip install ".[viz]"           # + matplotlib plots
pip install ".[server]"        # + compute server & Web UI
pip install ".[gpu]"           # + CUDA/NVRTC runtime (NVIDIA CUDA 12/13)
pip install ".[all]"           # everything
```

Missing optional dependencies fail fast with the exact install command (exit code 3).

**Alibaba PPU (`PPU-ZW810E`).** The GPU backend also runs natively on PPU hardware
(CUDA 13 `PPU_SDK`, NumPy 1.26): install the base package plus your PPU `cuda-bindings`
/ `numba` wheels (the `[gpu]` extra targets NVIDIA CUDA 12). No flags are needed — a
default config auto-detects the PPU and enables the bitwise-exact `ppu_xforms`
(`ctfold,zpack,tmfix,pqpack`) with `tpersist=false`. Force them off with
`--kernel ppu_xforms=off`, or force the same set on NVIDIA for cross-hardware bitwise
testing with `--kernel ppu_xforms=ctfold,zpack,tmfix,pqpack`. `lfdtd doctor --json`
reports `device_name` / `hardware_profile`. See [Limits](limits.md) and
[schema](schema.md#native-ppu-transforms-ppu_xforms).

## Local serverless mode (default)

No service, no uploads: the CLI reads your local GDS / materials / spec and writes
results straight to a local directory.

```bash
lfdtd inspect device.gds                     # cells / layers, read-only
lfdtd scaffold device.gds -o spec.json --res 20 --band 0.625 0.667
lfdtd validate spec.json --res 20 --deep     # all problems at once + budget estimate
lfdtd run spec.json --out runs               # foreground; one job per port
lfdtd results runs --export --format both    # summary + Touchstone .sNp + CSV
```

Useful `run` flags: `--ports p1,p2` (subset of injection ports),
`--precision float32|float64` (omitted: `spec.numerics.precision`, default float32;
CPU always float64), `--threads N`, `--parallel N` (CPU port parallelism),
`--mode-procs N` (port-mode solver processes; omitted: auto — `nf ≥ 8` in fast mode
uses multiprocessing), `--res R` (mesh override), `--strict` (fail on unconverged),
`--plots s_parameters,conservation`, `--no-summary`, `--allow-unconverged`,
`--backend gpu` (CUDA machine), and repeatable `--kernel KEY=VAL` / JSON overrides
(e.g. `--kernel tpersist=false`, `--kernel '{"gpu_backend":"numba"}'`; also
`LFDTD_KERNEL__*` env vars). Omitted flags fall back to `LFDTD_*` env vars
(`ExecutionConfig`); `--server`/`--token-file` fall back to
`LFDTD_REMOTE_URL`/`LFDTD_REMOTE_TOKEN_FILE`. `validate` accepts `--res`/`--deep`;
`results --export` accepts `--format touchstone|csv|both` and `--out`.
Every verb accepts `--json` for machine-readable output on stdout (progress on stderr)
and `--lang en|zh-CN` for bilingual human output (also `LFDTD_LANG`; see [i18n](i18n.md)).

## Bundled examples

`examples/straight_waveguide` is a self-contained synthetic demo (`python run.py`).
Six real photonic devices ship as ready-to-run `lightening_fdtd.spec/1` specs with
their GDS layouts and the `builtin:palik_v1` dispersion library:

```bash
lfdtd run examples/crossing/spec.json --backend gpu --out runs_crossing
lfdtd run examples/ring/spec.json --out runs_ring      # high-Q: long t_after
```

Devices: `crossing`, `dc` (directional coupler), `mmi`, `mode` (mode converter),
`psr` (polarization splitter-rotator), `ring` (ring resonator).

## Python SDK (same verbs)

```python
import lightening_fdtd as lf

lf.inspect_gds("device.gds")
spec = lf.scaffold("device.gds", "model", res=20)  # returns SimulationSpec
report = lf.validate(spec)  # {'ok', 'problems', 'estimate', ...}
results = lf.run(spec, "runs", ports=["p1"])  # local foreground run
results = lf.run(spec, "runs", execution=lf.ExecutionConfig(threads=4, port_parallel=2))
res = lf.load_result("runs/r20_p1")  # result.json dict
lf.doctor()  # environment diagnostics (incl. sparse LU backend: MKL PARDISO / SuperLU)
fit = lf.fit_material(f, eps, n_lorentz=2, dt=0.01)  # sampled eps(f) -> Lorentz poles
with lf.use_locale("zh-CN"):  # bilingual diagnostics
    report = lf.validate(spec)
```

`lf.run` and `LocalClient.run` share one signature and one execution spine
(`engine/executor.execute_local`, which the CLI `run` verb also converges on).
In-memory specs resolve relative file paths against their `base_dir` (the spec
file's directory, or cwd). In-process runs write zero temp files; `port_parallel > 1`
fans out one child per port — file-loaded specs are passed to children unchanged,
while an in-memory spec uses one auto-cleaned temp spec. Strict mode, input error
codes, console language and provenance are identical in both modes.

Remote submission is the same spec object:

```python
job = lf.submit(spec, "http://node:8765", token_file="./token")
```

## Cluster client–server mode

On the compute node (single worker by design; the GPU slot table is in-process):

```bash
umask 077; head -c 32 /dev/urandom | base64 > token   # 0600 secret, never on argv
lfdtd serve --host 0.0.0.0 --port 8765 --token-file ./token --web
```

Non-loopback binds **require** `--token-file` (0600). Plain HTTP on a non-loopback
interface must be fronted by TLS or an SSH tunnel.
On loopback (`127.0.0.1`, the default) the server generates a per-launch random token
and prints it once; with `--token-file` the secret is never printed.

From your machine:

```bash
lfdtd run spec.json --server http://node:8765 --token-file ./token --detach
lfdtd jobs list   --server http://node:8765 --token-file ./token
lfdtd jobs wait <id> --server http://node:8765 --token-file ./token --timeout 3600
lfdtd jobs fetch <id> --server http://node:8765 --token-file ./token --dest ./local
lfdtd jobs cancel <id> --server http://node:8765 --token-file ./token
```

Local GDS / material files are uploaded transparently as content-addressed assets
(`asset:<sha256>`); the server never accepts raw server-side paths. Full endpoint
contract: [Client–server](client-server.md).

## Environment diagnostics

```bash
lfdtd doctor --json        # numpy/scipy/numba, CPU/GPU availability, materials, sparse LU
lfdtd doctor --selftest    # tiny synthetic waveguide end-to-end on CPU
```

`doctor` exits 0 without a GPU (CPU fallback is always available); attach its JSON
output to bug reports.

## Next steps

- [Schema](schema.md) — every field of the three config layers
- [Errors](errors.md) — codes, envelope, exit codes
- [Limitations](limits.md) — read before trusting a curve
- [Multi-GPU](multi-gpu.md) — distributed runs with the launcher
- [Web UI](web.md) — the browser workflow
