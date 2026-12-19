# Limitations (honest boundaries)

Every item below is intentional, with a reason and a workaround — not a surprise.
The scope is "one device, from GDS to trustworthy S-parameters".

## Physics & geometry

- **One port carries one mode.** A port selects a single branch via `pol`/`mode`
  (or `ref` overlap). Multi-mode devices: place two ports at the same position with
  different `pol`/`mode` and read S per branch. `pol="tm"` means TE-fraction ≤ 0.5,
  not a strict TM0 — on rib / hybrid cross-sections use `ref` selection.
- **No holes.** Polygons with inner rings after union are rejected (`E2003`); the
  kernel's prism has a single outer contour. Fill or split the geometry upstream.
- **No z-overlapping layers** (`E2002`): permittivities are summed per cell, so
  overlap would silently create a nonexistent material. Use disjoint z intervals.
- **Bent ports are a conformal map, not arc geometry.** `bend_radius` maps the
  cross-section (Heiblum–Harris) and requires invariance along the bend direction;
  true arc layouts and angle-varying cross-sections are not supported.
- **Gaussian sources are paraxial.** Good for `waist ≫ λ/n`; the injection plane is
  the waist; tilt/polarization coupling is approximate. S normalizes to source-plane
  power, so |S|² is a coupling efficiency; absolute phase is not physical.
- **Port windows are PEC by default.** Substrate leakage / bend radiation loss
  (`neff_im`) requires port PML, which the spec layer does not yet expose.

## Numerics & backends

- **GPU backend coverage.** The CUDA/NVRTC backend (float32/float64) supports
  persistent-kernel + CUDA-Graph replay, NVRTC disk-cache reuse, dispersive
  (Lorentz/Drude) rows, same-process `KernelConfig` switching, server GPU-slot
  isolation with orphan-free cancel, and multi-GPU halo exchange. GPU float64
  S-parameters agree with the CPU float64 reference to near machine precision;
  float32 carries the expected speed-tier error below.
- **Inter-GPU PCIe P2P / CUDA IPC D2D requires P2P-capable GPUs.** On GeForce-class cards
  `cuDeviceCanAccessPeer` reports no peer access, so the device-to-device IPC halo cannot
  activate. Same-host multi-GPU runs use the default shared-memory halo (`shm`) or the
  explicit TCP halo (`LFDTD_DISTRIBUTED__HALO_SHM=0`); both reproduce the single-GPU
  S-parameters. Live P2P zero-copy throughput needs P2P-capable datacenter hardware.
- **Native Alibaba PPU (`PPU-ZW810E`) support.** The CUDA C++ backend runs out of the box
  on PPU: NVRTC discovery picks up the CUDA 13 `PPU_SDK`
  (`/usr/local/PPU_SDK/CUDA_SDK/lib64/libnvrtc.so.13`) when the active device is a PPU or
  the pip `nvidia-cuda-nvrtc` wheel is absent, and the mesh integrator works on both
  NumPy 1.26 (`np.trapz`) and 2.x (`np.trapezoid`). On PPU hardware a default
  `KernelConfig` auto-resolves `tpersist=false` (the persistent kernel is unsupported on
  PPU single-card), `cfssp_arith=true`, `cfssp_i32=true`, and `ppu_xforms="auto"` →
  `ctfold,zpack,tmfix,pqpack`; explicit user values always win. These transforms are
  bitwise-exact source/host-layout rewrites. On NVIDIA / other hardware
  `ppu_xforms="auto"` resolves to off and the NVIDIA defaults are untouched. The
  wrong-physics `diag_*` diagnostics are not supported and are rejected by validation
  (`E2001`). See `docs/schema.md` (`ppu_xforms`).
- **float32 is a speed tier, not a precision tier.** High-Q resonances need
  `precision: "float64"`; float32 spectral values near resonance carry ~1e-3 error.
- **`fast_mode` (default on) changes results at tolerance level** (O2 direct E update,
  CFS-PML, half-precision PML ψ). Set `numerics.fast_mode=false` for the reference
  tier. CFS-PML engages only with ≥ 20 PML layers per side; below that the engine
  falls back to split-field PML and logs one line.
- **Δt follows the global minimum step.** Refining a region k× multiplies total steps
  by k. Refinement is manual (`mesh.kind="segments"`); there is no geometry-adaptive
  auto-meshing. Always run a uniform-resolution convergence reference first.
- **Auto shutoff is off by default.** When enabled, the threshold is an *energy* ratio
  (field amplitude ~ its square root); 1e-5 can truncate tails at ~3e-3 of peak and
  shift S by ~1e-3. Use 1e-8 for precision work.
- **`engine/_kernels/_cpp_legacy/*.cpp` is a retained legacy CPU C++ reference**,
  not built or exposed by default.

## Materials

- **The builtin library is `builtin:palik_v1`** (fitted Lorentz poles for Si, SiO2 and
  Si3N4). It is not a foundry PDK library: verify fits against your process before
  tape-out decisions.
- **Bring your own fits**: external JSON with Lorentz/Drude poles fitted from public
  literature; `lightening_fdtd.fit_material` fits sampled ε(f)
  (CD-stability-aware). Unknown entries/fit keys fail closed (`E4001`/`E4002`).
- **Dispersive structures inside PML** get their low-frequency poles stripped in the
  PML segment (matching ε at band center) to avoid late-time growth; the band-edge
  dispersion slope there differs slightly from the bulk material.

## Workflow

- **No built-in parameter sweeps / optimization.** The CLI is scriptable: loop over
  `--res` / spec variants in your shell or agent; each run is a self-contained directory
  with provenance.
- **Touchstone export needs all ports run** (`summary.json` complete); partial runs
  refuse export rather than zero-filling (which would silently corrupt circuit sims).
- **Field slices are |E|², not ε or frequency-domain DFT.** They are
  cosmetic diagnostics, not a quantitative field export.
- **Badge thresholds**: only the phase-error threshold (0.05 / 0.20 rad/λ from the
  Yee dispersion formula) is scheme-derived; energy and mode-quality thresholds are
  engineering choices, labeled as such in the output. At res 10 a high-index core has
  only ~9 cells/wavelength — a FAIL phase badge there is real, not conservatism.
