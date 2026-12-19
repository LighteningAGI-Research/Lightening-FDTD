"""L1 static AST gates: frozen kernels + comm have zero env/global/import-time install;
whole src has zero legacy prototype imports and zero pickle.load(s); wheel has zero
legacy environment-variable literals."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "lightening_fdtd"
KERNELS = SRC / "engine" / "_kernels"
COMM = SRC / "engine" / "comm.py"


def _violations_env_global(py: Path) -> list[str]:
    tree = ast.parse(py.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            out.append(f"{py}:{node.lineno} global")
        if isinstance(node, ast.Attribute) and node.attr == "environ":
            out.append(f"{py}:{node.lineno} environ")
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            for a in node.names:
                if a.name == "environ":
                    out.append(f"{py}:{node.lineno} from os import environ")
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            fn = stmt.value.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name == "install":
                out.append(f"{py}:{stmt.lineno} import-time install()")
    return out


def test_kernels_and_comm_zero_env_global_install():
    viol = []
    for py in sorted(KERNELS.rglob("*.py")):
        viol += _violations_env_global(py)
    viol += _violations_env_global(COMM)
    assert not viol, "\n".join(viol)


def test_engine_init_strictly_empty():
    assert (SRC / "engine" / "__init__.py").read_bytes() == b""


def test_whole_src_zero_legacy_imports_and_pickle_load():
    viol = []
    for py in sorted(SRC.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "nufdtd" or a.name.startswith(("nufdtd.", "nufdtd_fe")):
                        viol.append(f"{py}:{node.lineno} legacy import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "nufdtd" or node.module.startswith(("nufdtd.", "nufdtd_fe")):
                    viol.append(f"{py}:{node.lineno} legacy from {node.module}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"load", "loads"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "pickle"
            ):
                viol.append(f"{py}:{node.lineno} pickle.{node.func.attr}")
    assert not viol, "\n".join(viol)


def test_src_zero_nufdtd_literals():
    needle = "NUFDTD" + "_"  # legacy env prefix; constructed so this file stays clean
    hits = [str(py) for py in SRC.rglob("*.py") if needle in py.read_text(encoding="utf-8")]
    assert not hits, hits


# Strict one-way layering: _kernels(0) <- model(1) <- analysis(2) <- engine(3) <- app(4).
# Foundation modules (config/errors/materials/data) are importable by every layer (-1).
# A module may import only its own layer or a lower one. Explicit acyclic exceptions:
#   * fdtd3d_mpi -> engine.comm: the MPI shim must reach the runtime comm layer.
#   * materials -> _kernels.dispersion: fit resolution constructs the pure Lorentz/Drude
#     dataclasses (a dependency-free leaf); acyclic, no runtime engine involved.
# The package facade (__init__) and entrypoint (__main__) are the composition root that
# wires every layer and are exempt from layering.
_LAYER_ALLOWLIST = {
    ("engine._kernels.fdtd3d_mpi", "engine.comm"),
    ("materials", "engine._kernels.dispersion"),
}
_FACADE = {"lightening_fdtd", "lightening_fdtd.__main__"}


def _module_name(py: Path) -> str:
    rel = py.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer(mod: str) -> int:
    sub = mod[len("lightening_fdtd.") :] if mod.startswith("lightening_fdtd.") else mod
    if not sub or sub == "lightening_fdtd":
        return -1
    if sub.startswith("engine._kernels"):
        return 0
    if sub.startswith("model"):
        return 1
    if sub.startswith("analysis"):
        return 2
    if sub.startswith("engine"):
        return 3
    if sub.startswith(("client", "server", "cli", "web")):
        return 4
    return -1


def _resolve_importfrom(node: ast.ImportFrom, pkg_parts: list[str]) -> list[str]:
    if node.level == 0:
        base = (node.module or "").split(".") if node.module else []
    else:
        base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
        if node.module:
            base = base + node.module.split(".")
    out = []
    for a in node.names:
        out.append(".".join(base + [a.name]) if a.name != "*" else ".".join(base))
    return out


def test_strict_one_way_dag():
    viol = []
    for py in sorted(SRC.rglob("*.py")):
        mod = _module_name(py)
        if mod in _FACADE:
            continue
        src_layer = _layer(mod)
        pkg_parts = mod.split(".")[:-1] if py.name != "__init__.py" else mod.split(".")
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                targets = _resolve_importfrom(node, pkg_parts)
            for t in targets:
                if not t.startswith("lightening_fdtd"):
                    continue
                tgt_layer = _layer(t)
                if tgt_layer <= src_layer:
                    continue
                tgt_root = t[len("lightening_fdtd.") :]
                src_root = mod[len("lightening_fdtd.") :]
                if any(
                    s == src_root and (tgt_root == r or tgt_root.startswith(r + "."))
                    for s, r in _LAYER_ALLOWLIST
                ):
                    continue
                viol.append(
                    f"{py}:{node.lineno} {src_root} (L{src_layer}) -> {tgt_root} (L{tgt_layer})"
                )
    assert not viol, "layer inversion(s):\n" + "\n".join(viol)
