# Errors & Exit Codes

All user-facing errors across the CLI, Python SDK, and REST API share a single structured JSON envelope:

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

- With `--json`, the error object is printed to stdout and the command exits with the corresponding status code.
- In standard CLI output, `code`, `message`, and `suggested_fix` are printed to stderr.
- Spec validation collects and returns **all** detected issues at once (`E1003`) rather than stopping at the first problem.
- Human-readable fields (`message`, `hint`, `suggested_fix`) follow the active locale (`--lang`, `LFDTD_LANG`, `lf.use_locale`, or `Accept-Language`), while `code`, `category`, `field`, `actual`, `expected`, and CLI exit codes stay constant across locales. See [i18n](i18n.md).

## CLI exit codes

| Exit code | Meaning |
|---|---|
| `0` | Success (including runs with `--allow-unconverged`) |
| `2` | Invalid input, configuration, geometry, mesh, or material (`E1xxx`–`E5xxx`, `E7xxx`, `E9xxx`) |
| `3` | Missing runtime dependency or unavailable backend (`E6003`) |
| `4` | Simulation diverged, did not decay (`--strict`), or port failure (`E6xxx`) |
| `5` | Remote authentication, network, or missing-resource error (`E8xxx`) |
| `6` | `lfdtd jobs wait` timed out (`E9006`) |
| `130` | Interrupted by user (`Ctrl+C`) |
| `1` | Unexpected internal error (`E6999`) |

## Error code reference

| Range | Category | Codes & Common Causes |
|---|---|---|
| `E1xxx` | Input & files | `E1001` file not found · `E1002` invalid JSON · `E1003` spec validation failed (lists all issues) · `E1004` SHA-256 mismatch · `E1005` GDS unit mismatch · `E1006` invalid or unreadable binary GDSII file |
| `E2xxx` | Geometry & parameters | `E2001` empty GDS layer or invalid `kernel.ppu_xforms` value · `E2002` stack layers overlap in z · `E2003` polygon contains inner holes |
| `E3xxx` | Mesh & placement | `E3001` domain span not an integer multiple of `1/res` · `E3002` port not aligned to a grid line · `E3003` non-uniform grid spacing across a port · `E3004` illegal mesh resolution (lists valid values) · `E3005` refinement segment not aligned to base grid |
| `E4xxx` | Materials | `E4001` unknown material library or entry · `E4002` unknown fit key (lists available keys) |
| `E5xxx` | Ports & modes | `E5001` port window enters PML · `E5002` port inside PML · `E5003` source inside PML or too close to port · `E5004` non-uniform cross-section along port · `E5005` ambiguous multi-mode port window · `E5006` mode solve failed · `E5007` no waveguide pattern found at port |
| `E6xxx` | Runtime & backend | `E6001` field diverged · `E6002` field did not decay (`--strict`) · `E6003` backend or optional dependency unavailable (including CUDA/NVRTC/OOM init failures; try `--precision float32`, `--kernel tpersist=false`, or `--kernel gpu_backend=numba`) · `E6004` run directory removed during execution · `E6005` distributed rank config mismatch · `E6006` interrupted job cleaned up on server restart · `E6007` one or more ports failed · `E6999` internal error |
| `E7xxx` | Results & export | `E7001` unreadable or incomplete result file |
| `E8xxx` | Remote server | `E8001` unauthorized token · `E8002` forbidden Host/Origin · `E8003` server unreachable · `E8004` remote job or asset not found |
| `E9xxx` | API requests | `E9001` bad request · `E9002` resource not found · `E9003` workspace conflict (another server holds the lock) · `E9004` uploaded file exceeds 256 MB limit · `E9006` wait timeout |
