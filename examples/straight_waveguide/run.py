"""Synthetic straight waveguide: GDS -> spec -> CPU FDTD -> S-parameters.

A fully open, self-contained example: the layout is generated on the fly and the
materials are constant-index synthetic core/cladding (Apache-2.0). No GPU, no
external data, no commercial material tables.

Run:  python run.py          (from this directory; ~15 s single-threaded on a laptop
CPU; the very first run additionally pays numba JIT compilation)

The spec below is written explicitly so every field is visible; in day-to-day use
`lfdtd scaffold device.gds -o spec.json` (or `lightening_fdtd.scaffold`) derives
ports, windows and the domain automatically from the layout.
"""

from __future__ import annotations

import json
from pathlib import Path

import gdstk
import numpy as np

import lightening_fdtd as lf

OUT = Path(__file__).resolve().parent / "output"

SPEC = {
    "schema": "lightening_fdtd.spec/1",
    "meta": {"title": "synthetic_straight_waveguide"},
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gds = OUT / "layout" / "straight.gds"
    gds.parent.mkdir(parents=True, exist_ok=True)
    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(
        gdstk.Polygon([(-3.2, -0.25), (3.2, -0.25), (3.2, 0.25), (-3.2, 0.25)], layer=1, datatype=0)
    )
    lib.write_gds(str(gds))
    print(f"layout: {gds}")
    print(lf.inspect_gds(str(gds)))

    spec_path = OUT / "spec.json"
    spec_path.write_text(json.dumps(SPEC, indent=1), encoding="utf-8")
    spec = lf.load_spec(str(spec_path))

    report = lf.validate(spec)
    assert report["ok"], report
    est = report["estimate"]
    print(f"validate: ok (estimate ~{est['total']:.0f} s, {est['mem_gb']:.2f} GB)")

    results = lf.run(
        spec,
        str(OUT / "runs"),
        ports=["p1"],
        execution=lf.ExecutionConfig(threads=1),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    res = results[0]
    s21 = np.array(res["S"]["S21"][0]) + 1j * np.array(res["S"]["S21"][1])
    s11 = np.array(res["S"]["S11"][0]) + 1j * np.array(res["S"]["S11"][1])
    print(f"|S21| mean = {np.mean(np.abs(s21)):.4f}   (lossless straight guide -> ~1)")
    print(f"|S11| mean = {np.mean(np.abs(s11)):.4f}   (matched ports -> ~0)")
    print(
        f"R + T      = {np.mean(np.abs(s11) ** 2 + np.abs(s21) ** 2):.6f}   (energy conservation)"
    )
    print(f"max box net flux error = {max(abs(x) for x in res['box_net_rel']):.2e}")
    print(f"results -> {OUT / 'runs'}")


if __name__ == "__main__":
    main()
