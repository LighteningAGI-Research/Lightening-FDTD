# Errors & exit codes

Every user-facing failure — CLI, SDK and server — carries the same structured
envelope (never a bare traceback, never FastAPI's default `{detail: ...}`):

```json
{
  "code": "E3004",
  "category": "mesh",
  "message": "mesh.res=15 is geometrically illegal. Legal res: ...",
  "field": "grid.mesh.res",
  "actual": 15.0,
  "expected": null,
  "hint": "Pick a listed res or adjust the domain spans.",
  "suggested_fix": "Pick a listed res or adjust the domain spans."
}
```

With `--json`, the envelope is the stdout document and the process exits with the
mapped code; in human mode it renders as `code message` + `suggested fix:` on stderr.
Validation reports **all** problems at once (`E1003`), not just the first. A file
whose `schema` is not `lightening_fdtd.spec/1` is rejected as an invalid spec.

`message` / `hint` / `suggested_fix` render in the active locale (`--lang`,
`LFDTD_LANG`, `lf.use_locale`, request `?lang=` / `Accept-Language`); `code`,
`category`, `field`, `actual`, `expected` and the exit code never change with
language. See [i18n](i18n.md).

Localization coverage: all error factories, validation problems, badges, the
HTTP 401/404/405/422 envelopes and the common nouns (`spec file`, `job {id}`,
`result for port {port}`, …) are catalog-keyed. A minority of ad-hoc server
`bad_request` / internal-bug messages still carry canonical English text only
(they fall back cleanly, never mixed sentences); keying the remainder is tracked
as incremental work — new user-facing errors should always pass a `msg_key`.

## Error code segments

| Segment | Category | Codes |
|---|---|---|
| `E1xxx` | input files | `E1001` missing file · `E1002` JSON parse · `E1003` invalid spec (all problems) · `E1004` sha256 mismatch · `E1005` GDS unit mismatch · `E1006` GDS parse failed on asset upload (HTTP 400 / exit 2; confirm the file is binary GDSII, not OASIS/text or truncated) |
| `E2xxx` | geometry / input value | `E2001` empty layer **or** invalid `kernel.ppu_xforms` (unknown / wrong-physics `diag_*` transform name) · `E2002` z-overlapping layers · `E2003` polygons with holes |
| `E3xxx` | mesh / placement | `E3001` span not a multiple of 1/res · `E3002` port off grid line · `E3003` unequal steps at port · `E3004` illegal res (lists legal ones) · `E3005` refinement segment off base grid |
| `E4xxx` | materials | `E4001` unknown entry/library · `E4002` unknown fit key (lists available) |
| `E5xxx` | port / validation | `E5001` window into PML · `E5002` port in PML · `E5003` source in PML / too close to port · `E5004` cross-section material varies · `E5005` multi-mode window · `E5006` mode solve failed · `E5007` no pattern at port |
| `E6xxx` | runtime / backend | `E6001` field diverged · `E6002` not decayed (strict) · `E6003` backend/optional dep unavailable, incl. fail-fast GPU C++ init failure (CUDA/NVRTC/OOM/persistent kernel; hints: `--kernel tpersist=false`, `--precision float32`, explicit `--kernel gpu_backend=numba`) · `E6004` run dir removed · `E6005` cross-rank config mismatch · `E6006` orphan reconciled · `E6007` ports failed · `E6999` internal bug |
| `E7xxx` | result / export | `E7001` unusable result file |
| `E8xxx` | remote | `E8001` unauthorized · `E8002` forbidden (Host/Origin) · `E8003` server unreachable · `E8004` remote object not found |
| `E9xxx` | request | `E9001` bad request · `E9002` not found · `E9003` conflict (root locked) · `E9004` upload too large · `E9006` wait timeout |

## CLI exit codes

| Exit | Meaning |
|---|---|
| `0` | success (including `--allow-unconverged` passthrough) |
| `2` | config / physics / material rejection (`E1–E5`, `E7`, `E9`) |
| `3` | environment / optional dependency missing (`E6003`) |
| `4` | runtime divergence / unconverged / partial port failure (`E6xxx`) |
| `5` | remote auth / network / missing (`E8xxx`) |
| `6` | `jobs wait` timeout (`E9006`) |
| `130` | Ctrl+C interrupt |
| `1` | internal bug (`E6999`) — report with the spec |
