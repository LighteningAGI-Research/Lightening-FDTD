# Limitations & Modeling Boundaries

Lightening FDTD focuses on simulating single integrated photonic devices from GDSII layout to broadband S-parameters. The boundaries below are intentional design tradeoffs—review them before relying on simulation results for design sign-off.

## Physics & Geometry

- **One mode per port.** Each port tracks a single mode selected by `pol` and `mode` (or by `ref` overlap with another coaxial port). For multi-mode devices, define multiple ports at the same coordinate with different `pol`/`mode` indices and read the resulting S-matrix rows/columns separately. Note that `pol="tm"` selects modes with TE-fraction ≤ 0.5 rather than strict TM0; on rib or hybrid waveguides, prefer `ref` overlap selection.
- **Hole-free polygons.** Polygons containing inner rings (holes) after same-layer boolean union are rejected (`E2003`). Split or bridge holed regions upstream in your layout tool.
- **Disjoint stack layers in z.** Stack layers cannot overlap along z (`E2002`). Define separate layers with non-overlapping `[z0, z1]` intervals.
- **Conformal-mapped bent ports.** `bend_radius` models bent port cross-sections via conformal mapping (Heiblum–Harris) and assumes cross-sectional invariance along the bend; true arc geometries with angle-varying profiles are not modeled by bent ports.
- **Paraxial Gaussian beam sources.** Accurate when `waist ≫ λ/n`. The injection plane coincides with the beam waist, and tilt/polarization coupling is approximate. S-parameters normalize to source-plane power, so |S|² reflects coupling efficiency while absolute phase is not physical.
- **PEC port windows.** Port cross-section mode solves use PEC boundaries by default. Quantifying substrate leakage or bend radiation loss (`neff_im`) requires port PML, which is not yet exposed in the spec layer.

## Numerics & Accuracy

- **`float32` vs. `float64` precision.** `float32` is the default GPU speed tier and is well suited for broadband passive components, but high-Q resonators or narrowband filters should use `precision: "float64"` (near resonance, `float32` spectral values can differ by ~`1e-3`). CPU runs always use `float64`.
- **`fast_mode` tradeoffs.** `numerics.fast_mode` (enabled by default) activates fast update paths, CFS-PML, and compact PML auxiliary storage, trading machine-precision agreement for higher throughput. Set `numerics.fast_mode: false` for the conservative reference path. CFS-PML requires at least 20 PML layers per side; with fewer layers, the engine automatically falls back to split-field PML and logs a notice.
- **Uniform time step Δt across non-uniform meshes.** The global time step is governed by the smallest grid spacing anywhere in the domain. Refining a local segment by k× multiplies the total step count by k. Refinement is configured explicitly via `mesh.kind = "segments"` (there is no automatic adaptive meshing); run a uniform-mesh convergence check first.
- **Auto shutoff threshold.** Disabled by default. When enabled, the threshold applies to *energy* ratio (field amplitude scales as its square root): a loose `1e-5` threshold can truncate late-time tails at ~`3e-3` of peak amplitude and shift S-parameters by ~`1e-3`. Use `1e-8` for precision runs.

## Hardware & Multi-GPU

- **PCIe P2P / CUDA IPC requires P2P-capable GPUs.** On consumer GPUs where `cuDeviceCanAccessPeer` is unavailable, device-to-device IPC halo exchange cannot engage; same-host multi-GPU runs automatically use shared-memory (`shm`) halo exchange (or TCP with `LFDTD_DISTRIBUTED__HALO_SHM=0`), producing the same numerical results without zero-copy P2P speedups. See [GPU & Multi-GPU](multi-gpu.md).

## Materials

- **Built-in material library (`builtin:palik_v1`).** Provides fitted Lorentz dispersion models for common silicon photonics materials (`Si`, `SiO2`, `Si3N4`). It is a general literature-style starting library, not a foundry PDK—validate or replace fits with process-calibrated data before tape-out decisions.
- **Custom dispersion fits.** Supply your own Lorentz/Drude JSON library via `geometry.materials.fit_file`, or fit sampled ε(f) curves with `lightening_fdtd.fit_material`.
- **Dispersive media inside PML.** To prevent late-time instabilities inside the absorbing layer, low-frequency poles are stripped in PML regions while matching ε at the band center. Dispersion slope inside the PML therefore differs slightly from the bulk material at band edges.

## Workflow & Diagnostics

- **External sweeps & optimization.** Parameter sweeps and inverse design are orchestrated outside the solver by scripting the CLI or Python SDK; each run directory is self-contained with its own `provenance.json`.
- **Complete S-matrix required for Touchstone export.** Exporting `.sNp` requires all ports to have been simulated (`summary.json` complete); partial runs refuse export rather than padding missing columns with zeros.
- **Field slices are time-domain |E|² snapshots.** The field maps saved for visualization are qualitative time-domain diagnostics, not frequency-domain DFT field exports.
- **Credibility badges.** The phase-error thresholds (`0.05` / `0.20` rad/λ) follow the Yee numerical dispersion relation; energy conservation and mode-quality thresholds are practical engineering guidelines. At coarse meshes such as `res = 10`, a high-index silicon core has only ~9 cells per wavelength, so a warning or fail phase badge reflects real numerical dispersion.
