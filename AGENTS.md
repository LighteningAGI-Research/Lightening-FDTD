# AGENTS.md

Repository reference for contributors and coding agents.

## Common commands

- Dev environment: `uv sync --group dev --extra server --extra viz`
- Lint & format check: `uv run ruff check . && uv run ruff format --check .`
- Fast CPU test suite: `uv run pytest -m "not gpu and not slow"`
- Full CPU test suite: `uv run pytest -m "not gpu"`
- GPU test suite (CUDA / PPU hardware): `uv run pytest -m gpu`
- Packaging & workflow checks: `uv run python -m repo_review .` · `uvx zizmor .github/workflows`
- Clean wheel smoke test: `uv build && uv venv /tmp/smoke && uv pip install --python /tmp/smoke/bin/python dist/*.whl && (cd /tmp && /tmp/smoke/bin/lfdtd doctor --selftest)`
- Minimal example: `cd examples/straight_waveguide && python run.py`

## Package layout

- `src/lightening_fdtd/`: `config.py` (3 typed config layers), `errors.py`, `materials.py`, `i18n/` (locale catalogs and `t()`)
- `model/`: spec IR, geometry/stack assembly, semantic validation
- `engine/`: runner, local executor, distributed communicator, diagnostics (`doctor`), and `engine/_kernels/` (CPU numba and CUDA/NVRTC/PPU physics kernels)
- `analysis/`: results parsing, time probes / harmonic inversion, Touchstone/CSV export, plotting
- `client/`: local and remote clients sharing the same protocol
- `server/`: FastAPI app, SQLite job store, slot scheduler
- `cli/main.py`: 9 CLI subcommands (`inspect`, `scaffold`, `validate`, `run`, `jobs`, `results`, `schema`, `doctor`, `serve`)
- `web/`: static browser UI and geometry projection helpers

Import direction is strictly layered: `engine/_kernels/` ← `model/` ← `engine/` ← `analysis/` ← `client/` / `server/` / `cli/`. `i18n/` depends only on the Python standard library and may be imported from any layer.

## Engineering invariants

- **Kernel purity:** `engine/_kernels/` and `engine/comm.py` must not read `os.environ`, mutate module-level globals, or run import-time side effects (checked in `tests/test_ast_gates.py`). Any change to numerical update expressions requires explicit numerical parity verification.
- **Strict config:** All Pydantic config models use `extra="forbid"`. Runtime environment variables use the `LFDTD_` prefix with `__` nesting.
- **Safety:** Never use `pickle`, `eval`, `exec`, or `shell=True` on user input. `lfdtd serve` binds `127.0.0.1` by default; non-loopback binds require a `0600` `--token-file`, and file-backed secrets are never printed.
- **Packaged assets:** Always load bundled data, CUDA sources, and static files via `importlib.resources`, never via CWD-relative paths.
- **Numerical tests:** Use `np.testing.assert_allclose(..., rtol=..., atol=...)` with explicit FP32 vs. FP64 tolerances; avoid flaky wall-clock or speedup assertions.
- **Structured errors:** Raise typed errors carrying `code`, `category`, `message`, `field`, and `suggested_fix` matching `docs/errors.md`.
- **Materials:** `builtin:palik_v1` is the built-in dispersion library; any new built-in material entry should record its literature provenance.
- **Localization:** User-facing strings live in `src/lightening_fdtd/i18n/locales/*.json` (`en` reference and `zh-CN` must keep identical keys and `{placeholder}` names, verified by `tests/test_i18n.py`). Source comments, docstrings, and `data/openapi.json` stay in English; plots avoid CJK glyphs for headless Linux compatibility.
- **Result badges:** Persist `reason_code`, `params`, and canonical English `why` in `result.json`; localize on read via `analysis.results.localize_badges`.

## Verification rule

Run the relevant commands above and confirm exit code `0` before marking any change complete.
