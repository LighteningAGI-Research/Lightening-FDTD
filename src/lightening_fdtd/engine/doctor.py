"""Environment / CUDA / MPI / material diagnostics + built-in synthetic self-check.

``doctor()`` is a fast, GPU-optional environment summary; ``selftest()`` runs a tiny
synthetic straight-waveguide simulation on CPU and checks transmission. Without a
GPU (and when GPU is not explicitly required) both succeed with exit code 0.
"""

from __future__ import annotations

import importlib.util
import os
import tempfile


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def backend_probe(backend: str) -> tuple[bool, str]:
    """Return (available, reason) for a compute backend."""
    if backend in ("cpu", "numba"):
        if not _has_module("numba"):
            return False, "numba is not installed"
        return True, ""
    if backend == "gpu":
        if not _has_module("cuda.bindings"):
            return False, 'cuda-bindings not installed (pip install ".[gpu]")'
        try:
            from cuda.bindings import driver

            res = driver.cuInit(0)
            code = res[0] if isinstance(res, tuple) else res
            if int(code) != 0:
                return False, f"cuInit failed: {code}"
            n = driver.cuDeviceGetCount()
            cnt = n[1] if isinstance(n, tuple) else n
            if int(cnt) < 1:
                return False, "no CUDA device visible"
        except Exception as exc:  # noqa: BLE001
            return False, f"CUDA probe failed: {exc!r}"
        return True, ""
    return False, f"unknown backend: {backend}"


def gpu_devices() -> list[dict]:
    """Per-device name / total / free VRAM (GB). Empty list without CUDA."""
    ok, _ = backend_probe("gpu")
    if not ok:
        return []
    out = []
    try:
        from cuda.bindings import driver

        n = driver.cuDeviceGetCount()
        cnt = int(n[1] if isinstance(n, tuple) else n)
        for i in range(cnt):
            dev = driver.cuDeviceGet(i)
            d = dev[1] if isinstance(dev, tuple) else dev
            name = driver.cuDeviceGetName(128, d)
            nm = name[1] if isinstance(name, tuple) else name
            if isinstance(nm, bytes):
                nm = nm.decode("utf-8", "replace").rstrip("\x00")
            tot = driver.cuDeviceTotalMem(d)
            tv = tot[1] if isinstance(tot, tuple) else tot
            out.append(
                {
                    "index": i,
                    "name": str(nm),
                    "total_vram_gb": float(tv) / 1e9,
                    "free_vram_gb": None,
                }
            )
    except Exception:  # noqa: BLE001 - probe is best-effort
        return out
    return out


def nvrtc_probe() -> dict:
    """Best-effort NVRTC shared-library discovery (CUDA 12 pip wheel or CUDA 13 PPU_SDK)."""
    from ._kernels.cuda_driver import _nvrtc_so

    try:
        path = _nvrtc_so()
        return {"available": True, "path": path, "why": None}
    except Exception as exc:  # noqa: BLE001 - probe is best-effort
        return {"available": False, "path": None, "why": str(exc)}


def doctor() -> dict:
    """Environment summary (no GPU required; exit 0 when GPU is absent)."""
    import numpy as np
    import scipy

    from .. import materials
    from ._kernels import sparse_lu
    from ._kernels.cuda_driver import active_device_name, hardware_profile

    cpu_ok, cpu_why = backend_probe("cpu")
    gpu_ok, gpu_why = backend_probe("gpu")
    pardiso = sparse_lu.available()
    dev_name = active_device_name() if gpu_ok else ""
    return {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": _has_module("numba"),
        "mpi4py": _has_module("mpi4py"),
        "cuda_bindings": _has_module("cuda.bindings"),
        "cpu_available": cpu_ok,
        "cpu_why": cpu_why or None,
        "gpu_available": gpu_ok,
        "gpu_why": gpu_why or None,
        "gpus": gpu_devices() if gpu_ok else [],
        "device_name": dev_name or None,
        "hardware_profile": hardware_profile(dev_name) if gpu_ok else None,
        "nvrtc": nvrtc_probe(),
        "threads": max(1, os.cpu_count() or 1),
        "materials": materials.list_builtin(),
        "sparse_lu": {
            "backend": "MKL PARDISO" if pardiso else "SuperLU",
            "pardiso_available": pardiso,
        },
    }


def _selftest_spec(root: str) -> str:
    """Write a tiny synthetic constant-index straight waveguide spec + GDS."""
    import json

    import gdstk

    os.makedirs(os.path.join(root, "layout"), exist_ok=True)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(
        gdstk.Polygon([(-3.2, -0.25), (3.2, -0.25), (3.2, 0.25), (-3.2, 0.25)], layer=1, datatype=0)
    )
    lib.write_gds(os.path.join(root, "layout", "straight.gds"))
    spec = {
        "schema": "lightening_fdtd.spec/1",
        "meta": {"title": "doctor_selftest"},
        "geometry": {
            "layout": {
                "gds": "layout/straight.gds",
                "top": "TOP",
                "unit": 1e-6,
                "precision": 1e-9,
                "origin": [0.0, 0.0],
            },
            "stack": {
                "background": {"model": "const_n", "value": 1.44},
                "z_ref": 0.0,
                "layers": [
                    {
                        "id": "core",
                        "layer": 1,
                        "datatype": 0,
                        "z": [-0.11, 0.11],
                        "role": "patterned",
                        "material": {"model": "const_n", "value": 3.48},
                    }
                ],
            },
            "materials": {"fit_file": "builtin:palik_v1"},
        },
        "grid": {
            "domain": {
                "x": [-3.2, 3.2],
                "y": [-1.8, 1.8],
                "z": [-1.5, 1.5],
                "pml": {"x": 0.8, "y": 0.8, "z": 0.8},
            },
            "mesh": {"kind": "uniform", "res": 10.0},
        },
        "excitation": {
            "band": {"f": [0.625, 0.6666666666666666], "nf": 9},
            "source": {"port": "p1", "kind": "mode"},
        },
        "ports": [
            {
                "id": "p1",
                "axis": "x",
                "pos": -2.0,
                "sign": -1,
                "window": {
                    "auto": False,
                    "margin": 0.9,
                    "lo": {"x": None, "y": -0.8, "z": -0.6},
                    "hi": {"x": None, "y": 0.8, "z": 0.6},
                },
            },
            {
                "id": "p2",
                "axis": "x",
                "pos": 2.0,
                "sign": 1,
                "window": {
                    "auto": False,
                    "margin": 0.9,
                    "lo": {"x": None, "y": -0.8, "z": -0.6},
                    "hi": {"x": None, "y": 0.8, "z": 0.6},
                },
            },
        ],
        "monitors": {"flux_box": {"enabled": True, "z": 0.5}},
        "numerics": {"t_after": 25.0, "precision": "float64"},
    }
    path = os.path.join(root, "spec.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=1)
    return path


def selftest(verbose=print) -> dict:
    """Run a tiny synthetic straight waveguide on CPU; check transmission ~1.

    Returns {ok, checks, s21_mean, exit_code}. GPU is not required.
    """
    import numpy as np

    from ..analysis import results
    from . import executor

    checks = []
    with tempfile.TemporaryDirectory(prefix="lfdtd_selftest_") as td:
        spec_path = _selftest_spec(td)
        out_dir = os.path.join(td, "runs")
        rc = executor.run_local(
            spec_path,
            out_dir,
            backend="cpu",
            ports=["p1"],
            threads=1,
            allow_unconverged=True,
            verbose=lambda *a: None,
        )
        checks.append({"name": "run_exit_zero", "ok": rc == 0, "detail": f"exit={rc}"})
        s21 = None
        try:
            d = results.load(os.path.join(out_dir, "r10_p1", "result.json"))
            s = np.array(d["S"]["S21"][0]) + 1j * np.array(d["S"]["S21"][1])
            s21 = float(np.mean(np.abs(s)))
            checks.append(
                {"name": "transmission_gt_0.9", "ok": s21 > 0.9, "detail": f"mean|S21|={s21:.4f}"}
            )
            finite = bool(np.all(np.isfinite(s)))
            checks.append({"name": "finite_fields", "ok": finite, "detail": "S21 finite"})
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": "result_loadable", "ok": False, "detail": repr(exc)})
    ok = all(c["ok"] for c in checks)
    if verbose:
        for c in checks:
            verbose(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    return {"ok": ok, "checks": checks, "s21_mean": s21, "exit_code": 0 if ok else 4}
