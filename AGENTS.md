# AGENTS.md

Facts for coding agents and contributors.

## Commands
- Dev env: `uv sync --group dev --extra server --extra viz`
- Lint: `uv run ruff check .`
- Fast CPU gate (every PR): `uv run pytest -m "not gpu and not slow"`
- Full CPU suite: `uv run pytest -m "not gpu"`
- GPU regression (CUDA hardware only): `uv run pytest -m gpu`
- Repo checks: `uv run python -m repo_review .` · `uvx zizmor .github/workflows`
- Wheel smoke: `uv build && uv venv /tmp/smoke && uv pip install --python /tmp/smoke/bin/python dist/*.whl && (cd /tmp && /tmp/smoke/bin/lfdtd doctor --selftest)`
- Example: `cd examples/straight_waveguide && python run.py`

## Layout
- `src/lightening_fdtd/`: `config.py` (3 typed layers), `errors.py`, `materials.py`, `i18n/` (locale catalogs + `t()`)
- `model/` pure IR/validation; `engine/` runner/executor/comm/doctor; `engine/_kernels/` frozen physics
- `analysis/` results/probes/export/plot; `client/` local+remote+protocol; `server/` app/store/scheduler; `cli/main.py` 9 verbs; `web/` UI
- Dependency DAG is strictly one-way: kernels ← model ← engine ← analysis ← client/server/cli; `i18n/` is a stdlib-only foundation layer importable from anywhere
- Local execution has one spine: `lf.run` = `LocalClient.run` → `engine/executor.execute_local` (CLI `run` converges there too via `run_local`); in-memory specs resolve paths via private `base_dir`; in-process runs write zero temp files, in-memory `port_parallel > 1` fan-out uses one auto-cleaned temp spec + `--base-dir`; strict/errors/locale/provenance are identical across modes (parent pre-validates before spawning)

## Invariants
- `engine/_kernels/` + `engine/comm.py`: zero `os.environ`, zero `global` writes, zero import-time `install()` (AST-gated); never change numerical expressions without a parity report
- Config: `extra="forbid"` everywhere; env prefix `LFDTD_`, nested `__`; no legacy env vars
- No `pickle`/`eval`/`exec`/`shell=True` on user input; server default bind `127.0.0.1`; non-loopback needs 0600 `--token-file`; file-backed secrets never printed
- Package assets via `importlib.resources`, never CWD-relative paths
- Numerical asserts: `np.testing.assert_allclose(..., rtol=, atol=)`; no wall-clock/speedup asserts; FP32 vs FP64 tolerances explicit
- Errors: structured envelope (`code/category/message/field/suggested_fix`), exit codes 0/2/3/4/5/6/130/1 (docs/errors.md)
- Builtin materials: `builtin:palik_v1` is the sole builtin dispersion library (fitted Lorentz poles); new entries require primary literature provenance annotations
- User-facing text goes through `i18n/locales/*.json` (`en` reference + `zh-CN`; key sets and `{placeholder}` sets must match, AST-gated in tests/test_i18n.py); comments/docstrings/OpenAPI are English; zero hardcoded CJK outside `i18n/locales/` and `_kernels/`; plots must render without CJK glyphs on headless Linux
- `result.json` badges persist `reason_code` + `params` + canonical English `why`; localize on read via `analysis.results.localize_badges`, never rewrite disk text per locale

## Evidence rule
Run the exact commands above and check exit codes before claiming a task complete.
