# Configuration Schema

Configuration is separated into three typed Pydantic layers. All models enforce strict field validation (`extra="forbid"`), so misspelled or unknown keys fail immediately rather than being silently ignored.

| Layer | Scope | Portable across machines |
|---|---|---|
| `SimulationSpec` | Physics, geometry, mesh, excitation, ports, and numerical accuracy | Yes (determines physical results and cache keys) |
| `ExecutionConfig` | Compute backend, threading, distributed ranks, and output paths (`LFDTD_*` env) | No (machine/runtime choice) |
| `KernelConfig` | Low-level solver and GPU kernel tuning | Optional advanced overrides |

**Units:** length in **µm**, frequency in **1/µm**, time in **µm/c**. Relative file paths in a spec resolve against the spec file's directory (or the current working directory for specs built in memory).

Export the machine-readable JSON Schema for any layer with:

```bash
lfdtd schema --target spec --json      # SimulationSpec JSON Schema
lfdtd schema --target exec --json      # ExecutionConfig JSON Schema
lfdtd schema --target kernel --json    # KernelConfig JSON Schema
lfdtd schema --target openapi --json   # REST API OpenAPI 3.1 schema
```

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

### `geometry.layout`
Specifies the 2D pattern via a `gds` file path (or inline `polygons`), optional `sha256` verification, `top` cell name, `unit` (must match the GDS file, default `1e-6`), boolean `precision` (default `1e-9`), and optional `origin` offset. Polygons on the same layer are unioned; shapes containing inner holes are rejected (`E2003`).

### `geometry.stack` and `geometry.materials`
Defines the `background` material and a list of extruded `layers[]`, each with `id`, GDS `layer`/`datatype`, disjoint `z: [z0, z1]` bounds (`E2002` on overlap), and `material`.

Material definitions support:
- Dispersive entry: `{"model": "dispersion", "entry": "<name>", "fit": "A"}`
- Constant index or permittivity: `{"model": "const_n"|"const_eps", "value": ...}`

`geometry.materials.fit_file` selects the dispersion library: `builtin:palik_v1` (default built-in library for common silicon photonics materials) or a path to your own fit JSON. To fit sampled ε(f) data into Lorentz/Drude poles (Meep convention), use `lightening_fdtd.fit_material`. Unknown library names or fit keys raise `E4001` / `E4002`.

### `grid.domain` and `grid.pml`
Sets the simulation box `x`/`y`/`z: [lo, hi]` (spans must be integer multiples of `1/res`, `E3001`) and absorbing boundary thicknesses `pml: {"x": ..., "y": ..., "z": ...}`. Ports, sources, and flux boxes must lie inside the inner non-PML region. Optional `grid.pml` fields tune `pml_R` and `pml_order`.

### `grid.mesh`
Supports three meshing modes:
- `{"kind": "uniform", "res": R}` — uniform grid at `R` cells/µm
- `{"kind": "segments", "res": R, "segments": [{"axis", "lo", "hi", "res"}]}` — local integer refinement (up to 8×) whose boundaries fall on base grid lines inside the inner region
- `{"kind": "lines", "lines_file": "..."}` — explicit per-axis grid coordinates loaded from JSON

Optional `pml_layers` hints PML discretization. The global time step Δt is set by the smallest cell size in the mesh.

### `excitation.band`
Specifies frequency sampling via `f: [fmin, fmax]` (ascending, positive) and `nf >= 2`, or via `wavelength_um: [lo, hi]`, which samples uniformly in frequency over `[1/λmax, 1/λmin]`.

### `excitation.source`
- `kind: "mode"` (default): injects a waveguide port mode (`port`, `offset`, `window` defaulting to the port window, `fwidth`, `cutoff`, `center_from_band`, `fdp` frequency-dependent profiles, and `pulse_mode`: `lumerical` | `project` | `explicit` with optional `pulse_w` / `pulse_t0`).
  - `lumerical` (default): applies the Lumerical pulse width/delay relation (`w = 7.14 · Δf_ref / Δf`, `t0 = (33.71 / 7.14) · w`) when `auto_shutoff > 0`; when `auto_shutoff` is off, it uses the standard Gaussian envelope.
  - `project`: always uses the standard Gaussian envelope.
  - `explicit`: requires explicit `pulse_w` and `pulse_t0`.
- `kind: "gaussian"`: injects a paraxial Gaussian beam (`axis`, `pos`, `waist`, `center`, `tilt`, `pol`, `amplitude`); S-parameters normalize to incident source-plane power.

### `ports[]`
Each port defines `id`, `axis`, `pos` (aligned to a grid line, `E3002`), propagation `sign: ±1`, `mode` index (`0` = fundamental), polarization filter `pol: te|tm|any`, optional `bend_radius`/`bend_center` for conformal-mapped bent ports, optional `ref` (select mode by overlap with another coaxial port), and `window` (`auto` with `margin`, or explicit transverse `lo`/`hi` bounds with the port's own axis set to `null`).

### `monitors`
- `flux_box: {enabled, z}` — closed flux surface for power conservation checks.
- `time_probes: [{id, comp, pos}]` and `probe_every` — point field recordings for harmonic inversion (Q factor and resonance extraction).

### `numerics`
- `t_after` / `t_max` — minimum stepping time after excitation and optional auto-extension cap.
- `auto_shutoff` — off by default; `true` sets an energy-ratio threshold of `1e-8`, or pass a float in `[0, 1)`. Configured with `auto_shutoff_region: inner|all` and `auto_shutoff_qty: e2|u`.
- `precision` — `float32` (default on GPU) or `float64` (CPU runs always use `float64`).
- `fast_mode` — enabled by default; set `false` for the conservative reference update path.

Full semantic validation runs automatically before every simulation (CLI, SDK, and server) and can be invoked read-only with `lfdtd validate`.

## ExecutionConfig (compute & scheduling)

Controls hardware and runtime execution without affecting physics. Values can be passed in Python, via CLI flags, or via `LFDTD_*` environment variables (using `__` for nested fields, such as `LFDTD_DISTRIBUTED__WORLD`).

| Field | Default | Description |
|---|---|---|
| `backend` | `cpu` | `cpu` (numba) or `gpu` (CUDA/NVRTC) |
| `threads` | auto | CPU thread count for numba/BLAS |
| `port_parallel` | `1` | Number of ports to run concurrently in separate CPU processes |
| `mode_procs` / `modes_threads` / `modes_dist` | auto / `1` / auto | Port-mode solver parallelism (`mode_procs=null` automatically uses multiprocessing when `nf >= 8` in `fast_mode`; an explicit integer always takes precedence) |
| `kernel` | `{}` | Overrides forwarded to `KernelConfig` (also via `LFDTD_KERNEL__*`; CLI `--kernel` takes precedence) |
| `distributed` | single rank | Multi-GPU / multi-node settings (see [GPU & Multi-GPU](multi-gpu.md)) |
| `output_dir` | `runs` | Local output root directory |
| `plots` | all four | Any subset of `s_parameters`, `conservation`, `fields`, `port_mode` |
| `remote_url` / `remote_token_file` | — | Defaults for `--server` and `--token-file` |

## KernelConfig (advanced kernel tuning)

Exposes low-level solver and GPU kernel parameters (`gpu_backend`: `cpp` or `numba`, persistent kernel `tpersist`, CFS-PML options, DFT decimation, CUDA block/launch parameters, and `ppu_xforms`). Most users can leave all defaults unchanged; inspect the full field list with `lfdtd schema --target kernel`.

Pass overrides on the CLI with repeatable `--kernel KEY=VAL` (or a JSON object), via `LFDTD_KERNEL__*` environment variables, or in Python via `ExecutionConfig(kernel=...)`:

```bash
lfdtd run spec.json --backend gpu --kernel tpersist=false
lfdtd run spec.json --backend gpu --kernel '{"gpu_backend": "numba"}'
```

### Native PPU transforms (`ppu_xforms`)

Controls bitwise-exact CUDA kernel and host-layout optimizations for Alibaba PPU (`PPU-ZW810E`) hardware:

| Value | Behavior |
|---|---|
| `"auto"` (default) | Enables `ctfold,zpack,tmfix,pqpack` on PPU hardware; disabled on NVIDIA and other devices |
| `"off"` / `""` | Disables all PPU transforms |
| Comma-separated list | Explicit subset of `ctfold,zpack,tmfix,pqpack,ctdedup,qtarith,i32idx,foldpre` |

On PPU hardware, default configurations also set `tpersist=false`, `cfssp_arith=true`, and `cfssp_i32=true` unless explicitly overridden by the user. Unknown transform names fail validation with `E2001`.

## Output files

Each injected port writes to `runs/r<res>_<port>/`:

| Key in `result.json` | Contents |
|---|---|
| `freqs`, `S`, `P`, `Pin` | Frequency grid; complex S-parameters as `[re[], im[]]`; power |S|²; incident power |
| `run` | Effective runtime metadata: actual `precision`, `mode_procs`, `threads`, `gpu_dtype`, `backend`, shutoff status, plus `device_name` and `hardware_profile` (`nvidia` / `ppu` / `other`) for GPU runs |
| `ports` | Per-port `neff`, `neff_im`, `te` fraction, and `flux` versus frequency |
| `box`, `box_net_rel`, `sumP_modes` | Closed-box fluxes, normalized net flux error, and Σ|S|² |
| `stability`, `badges` | Peak-to-final field ratio and `PASS`/`WARN`/`FAIL` credibility badges |
| `probes` | Time-domain probe traces and harmonic-inversion modes (`f`, `Q`) |
| `provenance` | Input hashes (spec, GDS, materials), effective config snapshot, and package versions |

Each port folder also contains `plots/` (PNG figures and `fields.npz`) and `progress.json`. When all ports complete, a run-root `summary.json` is written for Touchstone/CSV export.
