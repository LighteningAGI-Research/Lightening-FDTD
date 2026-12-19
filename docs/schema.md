# Configuration schema

Three orthogonal layers, all Pydantic models with `extra="forbid"` — a misspelled
field is rejected, never silently ignored:

| Layer | Describes | Reproducible across machines |
|---|---|---|
| `SimulationSpec` | physics & numerical convergence | yes (part of the cache key & provenance) |
| `ExecutionConfig` | compute & scheduling (`LFDTD_*` env) | no (hardware choice) |
| `KernelConfig` | low-level kernel tuning, injected at construction | defaults frozen to the reference oracle |

Units: length **µm**, frequency **1/µm**, time **µm/c**. Relative paths resolve
against the spec file directory (in-memory specs: their `base_dir`, default cwd —
a private attribute, never serialized). The machine-readable JSON Schema is the
single source of truth: `lfdtd schema --target spec|exec|kernel|validate|result|error`.

## SimulationSpec (physics)

```json
{
  "schema": "lightening_fdtd.spec/1",
  "meta": {"title": "...", "notes": "..."},
  "geometry": {"layout": {...}, "stack": {...}, "materials": {...}},
  "grid": {"domain": {...}, "mesh": {...}, "pml": {...}},
  "excitation": {"band": {...}, "source": {...}},
  "ports": [...],
  "monitors": {...},
  "numerics": {...}
}
```

**geometry.layout** — `gds` path (or inline `polygons`), optional `sha256` integrity
check, `top` cell, `unit` (must match the GDS, default `1e-6`), `precision` (boolean
op precision, default `1e-9` — do not loosen), `origin` shift. Same-layer polygons
are unioned; holes / nested rings are rejected (`E2003`).

**geometry.stack** — `background` material plus `layers[]`: `id`, GDS `layer`/`datatype`,
`z: [z0, z1]` (no z overlap between layers, `E2002`), `material`. Material references:
`{"model": "dispersion", "entry": "<name>", "fit": "A"}` from a fit library, or
`{"model": "const_n"|"const_eps", "value": ...}`. `geometry.materials.fit_file` selects
the library: `builtin:palik_v1` (a fitted Lorentz-pole dispersion library,
default and sole builtin) or a path to your own fit JSON.
Unknown entries fail closed (`E4001`/`E4002`). Fit new materials from sampled
ε(f) with `lightening_fdtd.fit_material` (Lorentz + optional Drude, Meep convention).

**grid.domain** — `x/y/z: [lo, hi]` spans (integer multiples of `1/res`, `E3001`) and
`pml: {"x": ..., "y": ..., "z": ...}` thicknesses. Ports, sources and flux boxes must
sit in the inner region. `grid.pml` optionally tunes `pml_R` / `pml_order`.

**grid.mesh** — discriminated union: `{"kind": "uniform", "res": R}`;
`{"kind": "segments", "res": R, "segments": [{"axis", "lo", "hi", "res"}]}` (integer
refinement ≤ 8×, boundaries on base grid lines, inside the inner region);
`{"kind": "lines", "lines_file": ...}` (explicit per-axis grid lines JSON).
`pml_layers` hints the PML discretization. Δt follows the global minimum step.

**excitation.band** — `f: [fmin, fmax]` (ascending, positive) with `nf ≥ 2` sample
points, or the sugar `wavelength_um: [lo, hi]` defined as *equal-frequency* sampling
(`f = [1/λmax, 1/λmin]`); the user input is recorded verbatim to keep cache keys stable.

**excitation.source** — `kind: "mode"` (default): injects one port mode (`port`,
`offset`, `window` defaulting to the port's window, `fwidth`, `cutoff`,
`center_from_band`, `fdp` frequency-dependent profiles, `pulse_mode`
`project|lumerical|explicit`, default `lumerical`, with optional `pulse_w`/`pulse_t0`).
`lumerical` reproduces the Lumerical pulse relation (w = 7.14·Δf_ref/Δf,
t0 = 33.71/7.14·w) **only when `auto_shutoff > 0`**; with shutoff off it is a no-op
and the project Gaussian envelope is kept. `project` always keeps the project
envelope; `explicit` requires `pulse_w`/`pulse_t0`. Envelopes are never silently
rewritten beyond these declared modes. `kind: "gaussian"`: paraxial beam (`axis`,
`pos`, `waist`, `center`, `tilt`, `pol`, `amplitude`); S-parameters normalize to
source-plane power.

**ports[]** — `id`, `axis`, `pos` (on a grid line, `E3002`), `sign: ±1`, `mode`
(0 = fundamental), `pol: te|tm|any` (TE-fraction classification), optional
`bend_radius`/`bend_center` (conformal-map bent cross-section), `ref` (select by
overlap with another coaxial port's mode), `window` (`auto` with `margin`, or explicit
`lo`/`hi` on the two transverse axes; own axis must be `null`).

**monitors** — `flux_box {enabled, z}` (closed-box energy conservation),
`time_probes [{id, comp, pos}]` + `probe_every` (harmonic inversion for Q / resonances).

**numerics** — `t_after` (run at least this long after the source), `t_max`,
`auto_shutoff` (off by default; `true` → 1e-8 energy-ratio threshold, or a number in
[0, 1)), `auto_shutoff_region: inner|all`, `auto_shutoff_qty: e2|u`,
`precision: float32|float64` (default `float32`; GPU honors it, the CPU numba
kernel is float64-only and coerces), `fast_mode` (tolerance-level fast path,
default on).

Every run (CLI, SDK, server) performs the full cross-field semantic validation
(`model.validate.validate_spec`) at the entry of `model.assembler.prepare`, before
any mesh/material work; `lfdtd validate` reports the same problems read-only.

## ExecutionConfig (compute & scheduling)

Pure execution choices, never physics. Read from `LFDTD_*` environment variables
(nested fields use `__`, e.g. `LFDTD_DISTRIBUTED__WORLD`); unknown keys are rejected.

| Field | Default | Meaning |
|---|---|---|
| `backend` | `cpu` | `cpu` (numba) or `gpu` (CUDA/NVRTC) |
| `threads` | auto | numba/BLAS threads |
| `port_parallel` | 1 | CPU lanes, one child process per port |
| `mode_procs` / `modes_threads` / `modes_dist` | auto / 1 / auto | port-mode solver parallelism; `mode_procs=null` auto-enables multiprocessing for `nf ≥ 8` in `fast_mode`, an explicit integer (incl. 1) always wins |
| `kernel` | `{}` | `KernelConfig` overrides from `LFDTD_KERNEL__*` (e.g. `LFDTD_KERNEL__TPERSIST=false`); CLI `--kernel` wins over env |
| `distributed` | single process | see below |
| `output_dir` | `runs` | local output root |
| `plots` | all four | `s_parameters`, `conservation`, `fields`, `port_mode` |
| `remote_url` / `remote_token_file` | — | defaults for `--server` / `--token-file` |

Omitted `lfdtd run` flags fall back to these `LFDTD_*` env vars; omitted
`--precision` honors `spec.numerics.precision` (CPU coerces to float64).

`distributed` (multi-rank runs, see [Multi-GPU](multi-gpu.md)): `rank`, `world`,
`master` (`host:port`), `host`, `bind_host`, `comm_token_file` (0600), `comm`
(`auto|tcp|mpi`), `ghost`, `xcuts`, halo tuning (`halo_async`, `halo_overlap`,
`halo_p2p`, `halo_shm`, `tcp_pumps`, `tcp_streams`, ...). The effective configuration
(credentials stripped) is snapshotted into every `result.json` / `provenance.json`.

## KernelConfig (low-level tuning)

Construction-time injection only — kernels read **zero** environment variables and
hold no import-time global state (enforced by AST gates in CI). Covers every tuning
degree of freedom of the reference engine: `fast_mode`, `precision`, `gpu_backend`
(`cpp` NVRTC+CUDA Graph / `numba`), tie/area/setup switches, DFT decimation, CFS-PML
parameters, pole averaging, GPU block/map/division options, and more. Defaults match
the frozen reference-oracle snapshot; `lfdtd schema --target kernel` exports the full
field list. Normal users never touch this layer; it exists so no capability is lost.
Overrides reach it via `lfdtd run --kernel KEY=VAL` (repeatable, also accepts a JSON
object, e.g. `--kernel tpersist=false --kernel '{"gpu_backend":"numba"}'`) or
`LFDTD_KERNEL__*` env vars; unknown keys fail closed. The kernels themselves still
read zero environment variables.

### Native PPU transforms (`ppu_xforms`)

`ppu_xforms` (default `"auto"`) selects the bitwise-exact CUDA source / host-layout
transforms for Alibaba PPU (`PPU-ZW810E`) hardware:

| Value | Meaning |
|---|---|
| `"auto"` | resolve by active device: PPU → `ctfold,zpack,tmfix,pqpack`; NVIDIA / other → off |
| `"off"` / `""` | no transforms (frozen reference kernel) |
| comma list | explicit whitelist subset of `ctfold,zpack,tmfix,pqpack,ctdedup,qtarith,i32idx,foldpre` |

Unknown names and the wrong-physics `diag_*` diagnostics are rejected with a structured
`E2001` validation error (`field: kernel.ppu_xforms`). On PPU hardware a default config
also auto-resolves `tpersist=false`, `cfssp_arith=true`, `cfssp_i32=true` — but only for
fields the user did not explicitly set (`KernelConfig.model_fields_set`); explicit values
always win. On NVIDIA the defaults are untouched. An explicit
`--kernel ppu_xforms=ctfold,zpack,tmfix,pqpack` works on NVIDIA too for cross-hardware
bitwise testing. The field flows through the Python SDK, `--kernel`,
`LFDTD_KERNEL__PPU_XFORMS`, the FastAPI `/v1/jobs` `kernel` object, and every rank of
`scripts/launch_multi_gpu.sh`. `lfdtd doctor --json` and `result.json["run"]` report the
active `device_name` and `hardware_profile` (`ppu` / `nvidia` / `other`).

## Result files

Each injection port writes `runs/r<res>_<port>/`:

| Key in `result.json` | Meaning |
|---|---|
| `freqs`, `S`, `P`, `Pin` | frequency grid; complex S as `[re[], im[]]`; \|S\|²; incident power |
| `run` | effective runtime metadata: actual `precision` (KernelConfig), effective `mode_procs`, `threads` (CPU: clamped effective numba pool; GPU: requested value — GPU stepping is thread-independent), `gpu_dtype`, backend, shutoff record; GPU runs also record `device_name` and `hardware_profile` (`ppu`/`nvidia`/`other`) |
| `ports` | per-port `neff`, `neff_im`, `te`, `flux` vs frequency |
| `box`, `box_net_rel`, `sumP_modes` | closed-box fluxes; net flux / incident power; Σ\|S\|² |
| `stability`, `badges` | peak/final field ratio; PASS/WARN/FAIL credibility badges |
| `probes` | time series + harmonic-inversion modes (f, Q) per probe |
| `provenance` | spec/GDS/material hashes, kernel hashes, config snapshot, versions |

Plus `plots/` (PNGs + `fields.npz`), `progress.json` (atomic live state), and a
run-root `summary.json` when all ports have run (required for Touchstone export).

## Exporting the machine-readable schema

```bash
lfdtd schema --target spec --json      # SimulationSpec JSON Schema
lfdtd schema --target openapi --json   # bundled static OpenAPI 3.1 (no FastAPI needed)
```

The light client exports the full API contract with zero server dependencies; CI
checks the bundled `openapi.json` against the FastAPI-generated one.
