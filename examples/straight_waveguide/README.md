# Straight waveguide (synthetic, fully open)

A minimal end-to-end example: generate a GDS layout, write a `lightening_fdtd.spec/1`
spec, validate it, run the CPU FDTD engine and read S-parameters. Everything is
synthetic — constant-index core (n = 3.48) in cladding (n = 1.44), Apache-2.0, no
external data, no commercial material tables, no GPU required.

```bash
# from the repository root (source install; not yet on PyPI):
pip install .
cd examples/straight_waveguide
python run.py
```

Runs single-threaded in ~15 s on a laptop CPU (the very first run additionally pays
numba JIT compilation). Expected output (values vary slightly with platform rounding):

```text
|S21| mean = 1.0000   (lossless straight guide -> ~1)
|S11| mean = 0.0029   (matched ports -> ~0)
R + T      = 1.000031   (energy conservation)
max box net flux error = 6.88e-06
```

Artifacts land in `output/`: the generated `layout/straight.gds`, `spec.json`, and
`runs/r10_p1/` with `result.json`, `provenance.json` and `plots/` (S-parameters,
conservation, field slices, port mode).

Physics notes:

- The 1.5–1.6 µm band is sampled at 9 equal-frequency points; `res=10` gives ~9
  cells/wavelength in the core, so the phase badge is marginal by design — this is a
  smoke example, not a convergence study. See [limits](../../docs/limits.md).
- `R + T = |S11|² + |S21|² ≈ 1` and the closed flux-box net error ≪ 1 are the two
  independent conservation checks.
- For your own device, replace the explicit spec with
  `lfdtd scaffold your.gds -o spec.json` and keep the same run/results flow.
