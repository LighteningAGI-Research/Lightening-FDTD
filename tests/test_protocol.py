"""Protocol contract tests: shared models, error envelope, exit codes, light client
(zero FastAPI dependency) and the offline OpenAPI snapshot."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "lightening_fdtd"


def test_error_envelope_has_all_eight_fields():
    from lightening_fdtd.client.protocol import ErrorEnvelope

    fields = set(ErrorEnvelope.model_fields)
    assert {
        "code",
        "category",
        "message",
        "field",
        "actual",
        "expected",
        "hint",
        "suggested_fix",
    } <= fields


def test_lfdtd_error_to_dict_full_envelope():
    from lightening_fdtd import errors

    e = errors.bad_request("bad", field="spec.x", actual=1, expected="int", hint="fix it")
    d = e.to_dict()
    assert d["code"] == "E9001"
    assert d["category"] == "request"
    assert d["field"] == "spec.x"
    assert d["actual"] == 1
    assert d["suggested_fix"] == "fix it"
    assert set(d) == {
        "code",
        "category",
        "message",
        "field",
        "actual",
        "expected",
        "hint",
        "suggested_fix",
    }


@pytest.mark.parametrize(
    "code,expected",
    [
        ("E1001", 2),
        ("E2001", 2),
        ("E3004", 2),
        ("E4001", 2),
        ("E5001", 2),
        ("E6001", 4),
        ("E6002", 4),
        ("E6003", 3),
        ("E6007", 4),
        ("E7001", 2),
        ("E8001", 5),
        ("E8003", 5),
        ("E9001", 2),
        ("E6999", 1),
    ],
)
def test_exit_code_mapping(code, expected):
    from lightening_fdtd import errors

    assert errors.exit_code(code) == expected


def test_execution_request_rejects_server_only_fields():
    from pydantic import ValidationError

    from lightening_fdtd.client.protocol import ExecutionRequest

    for field in ("output_dir", "bind_host", "token_file", "distributed", "remote_url"):
        with pytest.raises(ValidationError):
            ExecutionRequest(**{field: "x"})


def test_job_request_shape():
    from lightening_fdtd.client.protocol import JobRequest

    fields = set(JobRequest.model_fields)
    assert {"spec", "kernel", "execution_request", "idempotency_key"} <= fields


def test_client_layer_zero_fastapi_import():
    """client/ must not import fastapi/uvicorn (light wheel works without [server])."""
    viol = []
    for py in sorted((SRC / "client").rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                if m.split(".")[0] in ("fastapi", "uvicorn", "starlette"):
                    viol.append(f"{py}:{node.lineno} {m}")
    assert not viol, viol


def test_light_client_imports_without_fastapi():
    """Importing client + CLI must not pull in fastapi even when it is installed."""
    import subprocess

    code = (
        "import sys; import lightening_fdtd.client; import lightening_fdtd.cli.main; "
        'assert "fastapi" not in sys.modules and "uvicorn" not in sys.modules'
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_protocol_models_importable():
    from lightening_fdtd.client import protocol as P

    for name in (
        "JobRequest",
        "JobState",
        "Capabilities",
        "AssetInfo",
        "ScaffoldRequest",
        "ScaffoldResponse",
        "ValidateRequest",
        "ValidateResponse",
        "ErrorEnvelope",
        "ExecutionRequest",
        "RunResult",
        "I18nBundle",
    ):
        assert hasattr(P, name), name


def _normalize_openapi(doc: dict) -> dict:
    """Normalize FastAPI version-specific binary upload annotation.

    FastAPI >= 0.163 emits both ``format: "binary"`` and
    ``contentMediaType: "application/octet-stream"`` for ``UploadFile`` fields;
    FastAPI 0.162.x (Python 3.10) emits ``contentMediaType`` alone.
    """
    import copy

    out = copy.deepcopy(doc)
    for schema in out.get("components", {}).get("schemas", {}).values():
        for prop in schema.get("properties", {}).values():
            if (
                isinstance(prop, dict)
                and prop.get("type") == "string"
                and prop.get("contentMediaType") == "application/octet-stream"
            ):
                prop.pop("format", None)
    return out


def test_openapi_snapshot_parity():
    pytest.importorskip("fastapi")
    import json
    from importlib import resources

    from lightening_fdtd.server.app import create_app

    saved = json.loads(
        resources.files("lightening_fdtd.data").joinpath("openapi.json").read_text(encoding="utf-8")
    )
    assert _normalize_openapi(saved) == _normalize_openapi(create_app(schema_only=True).openapi())


def test_openapi_has_core_endpoints():
    pytest.importorskip("fastapi")
    from lightening_fdtd.server.app import create_app

    paths = create_app(schema_only=True).openapi()["paths"]
    for p in (
        "/v1/capabilities",
        "/v1/assets",
        "/v1/assets/{asset_id}/layout",
        "/v1/assets/{asset_id}",
        "/v1/scaffold",
        "/v1/validate",
        "/v1/jobs",
        "/v1/jobs/{jid}",
        "/v1/jobs/{jid}/events",
        "/v1/jobs/{jid}/cancel",
        "/v1/jobs/{jid}/result",
        "/v1/jobs/{jid}/artifacts",
        "/v1/jobs/{jid}/artifacts/{path}",
        "/v1/jobs/{jid}/fields",
        "/v1/i18n/{locale}",
    ):
        assert p in paths, p


def test_execution_request_mode_procs_zero_auto_negative_rejected():
    from pydantic import ValidationError

    from lightening_fdtd.client.protocol import ExecutionRequest

    assert ExecutionRequest(mode_procs=0).mode_procs is None
    assert ExecutionRequest().mode_procs is None
    assert ExecutionRequest(mode_procs=4).mode_procs == 4
    with pytest.raises(ValidationError):
        ExecutionRequest(mode_procs=-1)
