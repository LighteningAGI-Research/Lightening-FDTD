"""R1 negative controls: non-pole palik variants (L/ref) are never advertised nor
resolvable (structured E4002, not raw KeyError); lines_mesh I/O failures are
structured E1001/E1002/E3001, never raw exceptions."""

from __future__ import annotations

import json

import pytest

from lightening_fdtd import errors, materials
from lightening_fdtd.config import Material
from lightening_fdtd.engine import doctor


def test_builtin_entries_exclude_diagnostic_blocks():
    libs = materials.list_builtin()
    palik = next(lib for lib in libs if lib["lib"] == "builtin:palik_v1")
    for entry, keys in palik["entries"].items():
        assert "L" not in keys and "ref" not in keys, (entry, keys)
        assert "A" in keys, (entry, keys)


def test_doctor_and_capabilities_exclude_diagnostic_blocks(tmp_path):
    d = doctor.doctor()
    blob = json.dumps(d)
    palik = next(lib for lib in d["materials"] if lib["lib"] == "builtin:palik_v1")
    for keys in palik["entries"].values():
        assert "L" not in keys and "ref" not in keys
    assert '"L"' not in blob and '"ref"' not in blob

    from fastapi.testclient import TestClient

    from lightening_fdtd.server.app import create_app

    app = create_app(root=str(tmp_path / "srv"), token="t")
    with TestClient(app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer t"}) as c:
        caps = c.get("/v1/capabilities").json()
    for lib in caps["material_libraries"]:
        for keys in lib["entries"].values():
            assert "L" not in keys and "ref" not in keys


@pytest.mark.parametrize("variant", ["L", "ref"])
def test_selecting_diagnostic_variant_raises_e4002(variant):
    fits, path, _sha = materials.open_library("builtin:palik_v1", ".")
    mat = Material(model="dispersion", entry="Si (Silicon) - Palik", fit=variant)
    with pytest.raises(errors.LfdtdError) as ei:
        materials.resolve(mat, fits, path)
    assert ei.value.code == "E4002"
    # locale-independent: the advertised valid keys never include the variant
    assert variant not in ei.value.params["keys"].split(", ")


def _lines_spec(tmp_path, doc):
    from lightening_fdtd.engine.doctor import _selftest_spec

    path = _selftest_spec(str(tmp_path))
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["grid"]["mesh"] = {"kind": "lines", "res": 10.0, "lines_file": "lines.json", "pml_layers": 8}
    if doc is not None:
        (tmp_path / "lines.json").write_text(json.dumps(doc), encoding="utf-8")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(d), encoding="utf-8")
    return _load(spec_path)


def _load(path):
    from lightening_fdtd.config import load_spec

    return load_spec(str(path))


def test_lines_file_missing_is_e1001(tmp_path):
    from lightening_fdtd.model import mesh as M

    spec = _lines_spec(tmp_path, None)
    with pytest.raises(errors.LfdtdError) as ei:
        M.lines_mesh(spec)
    assert ei.value.code == "E1001"


def test_lines_file_corrupt_is_e1002(tmp_path):
    from lightening_fdtd.model import mesh as M

    spec = _lines_spec(tmp_path, None)
    (tmp_path / "lines.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(errors.LfdtdError) as ei:
        M.lines_mesh(spec)
    assert ei.value.code == "E1002"


def test_lines_file_missing_axis_is_e3001(tmp_path):
    import numpy as np

    from lightening_fdtd.model import mesh as M

    # x/y match the selftest inner region so the loop reaches the missing z axis
    doc = {
        "x": np.arange(-2.4, 2.4 + 1e-9, 0.1).tolist(),
        "y": np.arange(-1.0, 1.0 + 1e-9, 0.1).tolist(),
    }
    spec = _lines_spec(tmp_path, doc)
    with pytest.raises(errors.LfdtdError) as ei:
        M.lines_mesh(spec)
    assert ei.value.code == "E3001"
    assert "z" in ei.value.message


def test_lines_file_malformed_axis_is_e3001(tmp_path):
    from lightening_fdtd.model import mesh as M

    spec = _lines_spec(tmp_path, {"x": "bogus", "y": [0.0, 0.1], "z": [0.0, 0.1]})
    with pytest.raises(errors.LfdtdError) as ei:
        M.lines_mesh(spec)
    assert ei.value.code == "E3001"


def test_lines_file_non_object_is_e3001(tmp_path):
    from lightening_fdtd.model import mesh as M

    spec = _lines_spec(tmp_path, [1, 2, 3])
    with pytest.raises(errors.LfdtdError) as ei:
        M.lines_mesh(spec)
    assert ei.value.code == "E3001"
