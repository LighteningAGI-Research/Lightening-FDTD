"""Lightening FDTD — Open, self-hosted 3D non-uniform FDTD engine for integrated photonics.

Thin top-level Python SDK, isomorphic with the 9 CLI verbs. The default path is
local serverless (direct file I/O, zero FastAPI dependency); ``submit`` /
``RemoteClient`` target a ``lfdtd serve`` compute cluster.

PEP 562 lazy attributes: importing the package must stay cheap so spawned
mode workers (which import submodules through this package) never pay for
pydantic / the config models. Heavy names resolve on first attribute access.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SimulationSpec",
    "ExecutionConfig",
    "KernelConfig",
    "LfdtdError",
    "kernel_config_from_spec",
    "load_spec",
    "run",
    "submit",
    "load_result",
    "validate",
    "inspect_gds",
    "scaffold",
    "doctor",
    "fit_material",
    "set_locale",
    "use_locale",
]

_LAZY = {
    "SimulationSpec": ".config",
    "ExecutionConfig": ".config",
    "KernelConfig": ".config",
    "kernel_config_from_spec": ".config",
    "load_spec": ".config",
    "LfdtdError": ".errors",
    "set_locale": ".i18n",
    "use_locale": ".i18n",
}


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    val = getattr(import_module(mod, __name__), name)
    globals()[name] = val  # cache: resolve once
    return val


def __dir__():
    return sorted(set(__all__) | set(globals()))


def run(
    spec,
    out_dir: str = "runs",
    *,
    res: float | None = None,
    execution=None,
    kernel=None,
    ports: list[str] | None = None,
    allow_unconverged: bool = False,
    strict: bool = False,
    verbose=print,
) -> list[dict]:
    """Run a simulation locally (no server): read local files, write local output dir.

    ``spec`` is a path to a ``lightening_fdtd.spec/1`` JSON file or a SimulationSpec
    (relative file references resolve against ``spec.base_dir``). Signature-isomorphic
    with ``LocalClient.run``; ``ExecutionConfig(port_parallel > 1)`` enables CPU
    port-subprocess parallelism. Returns the list of per-job result dicts.
    """
    from .client.local import LocalClient

    return LocalClient().run(
        spec,
        out_dir,
        res=res,
        execution=execution,
        kernel=kernel,
        ports=ports,
        allow_unconverged=allow_unconverged,
        strict=strict,
        verbose=verbose,
    )


def submit(
    spec,
    server: str,
    *,
    token: str | None = None,
    token_file: str | None = None,
    execution_request: dict | None = None,
    kernel: dict | None = None,
    idempotency_key: str | None = None,
) -> dict:
    """Submit a job to a remote compute server (transparent asset upload). Returns JobState."""
    from .client.remote import RemoteClient

    return RemoteClient(server, token=token, token_file=token_file).submit(
        spec, execution_request=execution_request, kernel=kernel, idempotency_key=idempotency_key
    )


def load_result(run_dir: str) -> dict:
    """Load a local result directory's result.json."""
    import json
    import os

    path = os.path.join(run_dir, "result.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def validate(spec, **kwargs) -> dict:
    """Read-only physics pre-check + local budget estimate (reports all problems)."""
    from .client.local import LocalClient

    return LocalClient().validate(spec, **kwargs)


def inspect_gds(path: str, top: str | None = None, unit: float = 1e-6) -> dict:
    """Read-only GDS inspection (cells / layers)."""
    import gdstk

    lib = gdstk.read_gds(path, unit=unit)
    cells = lib.top_level() if top is None else [c for c in lib.cells if c.name == top]
    out = []
    for c in cells:
        layers = sorted({(p.layer, p.datatype) for p in c.get_polygons()})
        out.append(
            {
                "name": c.name,
                "layers": [{"layer": lay, "datatype": dt} for lay, dt in layers],
                "polygon_count": len(c.get_polygons()),
            }
        )
    return {"cells": out, "unit": unit}


def scaffold(gds_path: str, out_dir: str | None = None, **kwargs):
    """Heuristic auto-modeling from a GDS layout; returns the generated SimulationSpec."""
    from .client.local import LocalClient

    path, _summary = LocalClient().scaffold(gds_path, out_dir, **kwargs)
    from .config import load_spec

    return load_spec(path)


def doctor() -> dict:
    """Environment / CUDA / MPI diagnostics (no GPU required)."""
    from .engine import doctor as D

    return D.doctor()


def fit_material(f, eps, **kwargs):
    """Fit sampled complex eps(f) to Lorentz (+ optional Drude) poles (Meep convention).

    Returns a :class:`~lightening_fdtd.model.matfit.FitResult` whose ``poles``
    build the engine dispersion models directly. See ``model.matfit`` for the
    full parameter list (n_lorentz, drude, dt, band, weights, ...).
    """
    from .model.matfit import fit_material as _fit

    return _fit(f, eps, **kwargs)
