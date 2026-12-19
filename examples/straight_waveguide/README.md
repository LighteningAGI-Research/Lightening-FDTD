# Straight Waveguide Example

A minimal end-to-end example that builds a straight silicon-in-silica waveguide GDS layout (`n_core = 3.48`, `n_clad = 1.44`), generates a `lightening_fdtd.spec/1` configuration, validates it, runs the CPU FDTD engine, and reports S-parameters and energy conservation.

## Run

From the repository root:

```bash
pip install .
cd examples/straight_waveguide
python run.py
```

The script runs single-threaded in ~15 seconds on a typical laptop CPU (the first run includes numba JIT compilation).

## Expected output

Values may vary slightly across platforms due to floating-point rounding:

```text
|S21| mean = 1.0000   (lossless straight guide -> ~1)
|S11| mean = 0.0029   (matched ports -> ~0)
R + T      = 1.000031   (energy conservation)
max box net flux error = 6.88e-06
```

## Outputs

Artifacts are written under `output/`:

- `layout/straight.gds` — generated GDSII layout
- `spec.json` — simulation specification
- `runs/r10_p1/result.json` & `provenance.json` — S-parameters, port modes, conservation metrics, and run metadata
- `runs/r10_p1/plots/` — S-parameter spectra, energy conservation, field slices, and port mode plots

## Notes

- The 1.5–1.6 µm band is sampled at 9 equal-frequency points at `res = 10` (~9 cells per wavelength in the core). This coarse mesh is chosen for fast execution; increase `res` (for example `res = 20` or `30`) for production convergence studies. See [Limitations](../../docs/limits.md).
- `R + T = |S11|² + |S21|² ≈ 1` and the closed flux-box net error (≪ 1) provide two independent checks on power conservation.
- To adapt this workflow to your own GDS file, generate a starting spec with `lfdtd scaffold your_device.gds -o spec.json` and run `lfdtd run spec.json`.
