"""CLI domain tests: 9 verbs, --json stream separation, --lang bilingual output,
deterministic exit codes and the structured error envelope."""

from __future__ import annotations

import contextlib
import io
import json

import pytest

from lightening_fdtd.cli.main import main
from tests._server_utils import make_spec, start_server, stop_server

GDS = "tests/fixtures/straight_waveguide/layout/straight.gds"


def _run(argv, capsys):
    rc = main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _main_json(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(argv)
    return rc, buf.getvalue()


def test_schema_spec_json(capsys):
    rc, out, err = _run(["schema", "--target", "spec", "--json"], capsys)
    assert rc == 0
    d = json.loads(out)
    assert d["title"] == "SimulationSpec"


def test_schema_openapi_json_no_fastapi(capsys):
    rc, out, err = _run(["schema", "--target", "openapi", "--json"], capsys)
    assert rc == 0
    d = json.loads(out)
    assert "/v1/capabilities" in d["paths"]


@pytest.mark.parametrize("target", ["spec", "exec", "kernel", "validate", "result", "error"])
def test_schema_targets(capsys, target):
    rc, out, err = _run(["schema", "--target", target, "--json"], capsys)
    assert rc == 0
    json.loads(out)


def test_doctor_json_exit_zero_without_gpu(capsys):
    rc, out, err = _run(["doctor", "--json"], capsys)
    assert rc == 0
    d = json.loads(out)
    assert d["cpu_available"] is True


def test_inspect_json(capsys):
    rc, out, err = _run(["inspect", GDS, "--json"], capsys)
    assert rc == 0
    d = json.loads(out)
    assert d["cells"][0]["name"] == "TOP"


def test_scaffold_validate_json(capsys, tmp_path):
    spec = str(tmp_path / "spec.json")
    rc, out, err = _run(["scaffold", GDS, "-o", spec, "--res", "10", "--json"], capsys)
    assert rc == 0, err
    assert json.loads(out)["spec_path"] == spec
    rc, out, err = _run(["validate", spec, "--json"], capsys)
    assert rc == 0, out
    assert json.loads(out)["ok"] is True


def test_validate_missing_spec_exit_2(capsys, tmp_path):
    rc, out, err = _run(["validate", str(tmp_path / "nope.json"), "--json"], capsys)
    assert rc == 2
    assert json.loads(out)["code"].startswith("E1")


def test_run_detach_without_server_exit_2(capsys, tmp_path):
    spec = str(tmp_path / "spec.json")
    _run(["scaffold", GDS, "-o", spec, "--res", "10", "--json"], capsys)
    rc, out, err = _run(["run", spec, "--detach", "--json"], capsys)
    assert rc == 2
    assert json.loads(out)["code"] == "E9001"


def test_jobs_without_server_exit_2(capsys):
    rc, out, err = _run(["jobs", "list", "--json"], capsys)
    assert rc == 2


def test_json_stream_separation(capsys, tmp_path):
    spec = str(tmp_path / "spec.json")
    rc, out, err = _run(["scaffold", GDS, "-o", spec, "--res", "10", "--json"], capsys)
    assert rc == 0
    # stdout is exactly one JSON document; progress (if any) goes to stderr
    json.loads(out)
    assert out.strip().startswith("{")


def test_serve_workers_gt1_rejected(capsys):
    rc, out, err = _run(["serve", "--workers", "2", "--json"], capsys)
    assert rc == 2
    assert json.loads(out)["code"] == "E9001"


def _serve_no_run(monkeypatch):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)


@pytest.mark.parametrize("as_json", [True, False])
def test_serve_loopback_token_file_secret_never_disclosed(tmp_path, capsys, monkeypatch, as_json):
    _serve_no_run(monkeypatch)
    secret = "file-backed-secret-do-not-print"
    tf = tmp_path / "token"
    tf.write_text(secret + "\n", encoding="utf-8")
    tf.chmod(0o600)
    argv = [
        "serve",
        "--host",
        "127.0.0.1",
        "--token-file",
        str(tf),
        "--root",
        str(tmp_path / "srv"),
    ]
    if as_json:
        argv.append("--json")
    rc, out, err = _run(argv, capsys)
    assert rc == 0, err
    assert secret not in out
    assert secret not in err
    if as_json:
        assert "token" not in json.loads(out)


@pytest.mark.parametrize("as_json", [True, False])
def test_serve_loopback_random_token_still_disclosed(tmp_path, capsys, monkeypatch, as_json):
    _serve_no_run(monkeypatch)
    argv = ["serve", "--host", "127.0.0.1", "--root", str(tmp_path / "srv")]
    if as_json:
        argv.append("--json")
    rc, out, err = _run(argv, capsys)
    assert rc == 0, err
    if as_json:
        assert json.loads(out)["token"]
    else:
        assert "token:" in err


def test_unknown_verb_help(capsys):
    rc, out, err = _run([], capsys)
    assert rc == 0


def test_global_json_before_subcommand():
    rc, out = _main_json(["--json", "schema", "--target", "error"])
    assert rc == 0
    assert json.loads(out)["title"] == "ErrorEnvelope"


def test_local_run_failure_envelope(tmp_path):
    gds, spec_path = make_spec(tmp_path)
    with open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    spec["grid"]["mesh"]["res"] = 7.0  # illegal res -> runtime validation failure
    bad = str(tmp_path / "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        f.write(json.dumps(spec))
    rc, out = _main_json(["run", bad, "--out", str(tmp_path / "runs"), "--json"])
    assert rc == 2
    d = json.loads(out)
    assert {"code", "category", "message", "hint", "suggested_fix"} <= set(d)


def test_remote_run_out_fail_fast(tmp_path):
    gds, spec_path = make_spec(tmp_path)
    rc, out = _main_json(
        ["run", spec_path, "--server", "http://127.0.0.1:1", "--out", str(tmp_path / "x"), "--json"]
    )
    assert rc == 2
    assert json.loads(out)["code"] == "E9001"


def test_serve_missing_token_file_exit_2(tmp_path):
    rc, out = _main_json(
        ["serve", "--host", "0.0.0.0", "--token-file", str(tmp_path / "nope"), "--json"]
    )
    assert rc == 2
    assert json.loads(out)["code"] == "E9001"


def test_client_missing_token_file_exit_2(tmp_path):
    rc, out = _main_json(
        [
            "jobs",
            "list",
            "--server",
            "http://127.0.0.1:1",
            "--token-file",
            str(tmp_path / "nope"),
            "--json",
        ]
    )
    assert rc == 2
    assert json.loads(out)["code"] == "E9001"


def test_serve_json_cluster_omits_token(tmp_path, monkeypatch):
    _serve_no_run(monkeypatch)
    tf = tmp_path / "tok"
    tf.write_text("CLUSTER-SECRET-0600")
    tf.chmod(0o600)
    rc, out = _main_json(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--token-file",
            str(tf),
            "--root",
            str(tmp_path / "c"),
            "--json",
        ]
    )
    assert rc == 0
    rec = json.loads(out)
    assert "token" not in rec
    assert "CLUSTER-SECRET-0600" not in out


def test_serve_json_loopback_includes_token(tmp_path, monkeypatch):
    _serve_no_run(monkeypatch)
    rc, out = _main_json(["serve", "--root", str(tmp_path / "l"), "--json"])
    assert rc == 0
    assert json.loads(out)["token"]


def test_cli_run_server_detach_end_to_end(tmp_path):
    gds, spec_path = make_spec(tmp_path)
    proc, url, token, rc_client = start_server(tmp_path / "srv")
    try:
        tf = tmp_path / "client_tok"
        tf.write_text(token)
        code, out = _main_json(
            ["run", spec_path, "--server", url, "--token-file", str(tf), "--detach", "--json"]
        )
        assert code == 0
        d = json.loads(out.strip())  # single JSON document (else raises)
        assert d["id"] and d["state"] in ("queued", "running")
        # exactly one asset uploaded once (the GDS) — no double assetization
        assert len(list((tmp_path / "srv" / "assets").iterdir())) == 1
        rc_client.cancel(d["id"])
    finally:
        stop_server(proc)


# ---------------------------------------------------------------- --lang
def test_doctor_lang_en_and_zh(capsys):
    rc_en, out_en, _ = _run(["doctor", "--lang", "en"], capsys)
    rc_zh, out_zh, _ = _run(["doctor", "--lang", "zh-CN"], capsys)
    assert rc_en == 0 and rc_zh == 0
    assert "cpu available" in out_en
    assert "cpu 可用" in out_zh


def test_lang_global_before_subcommand(capsys):
    rc, out, _ = _run(["--lang", "zh-CN", "doctor"], capsys)
    assert rc == 0
    assert "cpu 可用" in out


def test_validate_bad_spec_bilingual_envelope(tmp_path):
    missing = str(tmp_path / "nope.json")
    rc_en, out_en = _main_json(["validate", missing, "--lang", "en", "--json"])
    rc_zh, out_zh = _main_json(["validate", missing, "--lang", "zh-CN", "--json"])
    assert rc_en == 2 and rc_zh == 2
    d_en, d_zh = json.loads(out_en), json.loads(out_zh)
    assert d_en["code"] == d_zh["code"] == "E1001"
    assert d_en["category"] == d_zh["category"] == "input"
    assert d_en["message"] != d_zh["message"]
    assert any("\u4e00" <= ch <= "\u9fff" for ch in d_zh["message"])
    assert any("\u4e00" <= ch <= "\u9fff" for ch in d_zh["hint"])
    # the {what} noun is keyed too: no mixed "spec file不存在" sentence
    assert "spec 文件" in d_zh["message"]
    assert "spec file" not in d_zh["message"]


def test_lang_env_fallback(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LFDTD_LANG", "zh-CN")
    rc, out, _ = _run(["doctor"], capsys)
    assert rc == 0
    assert "cpu 可用" in out


def test_load_spec_unknown_schema_fails_cleanly(tmp_path):
    for schema in ("some.other/1", "legacy.model/1"):
        old = tmp_path / "project.json"
        old.write_text(json.dumps({"schema": schema}), encoding="utf-8")
        rc, o = _main_json(["validate", str(old), "--json"])
        assert rc == 2
        d = json.loads(o)
        assert d["code"] == "E1003"
        assert "migrate" not in json.dumps(d)
        assert "nufdtd" not in json.dumps(d)


def test_run_kernel_overrides_forwarded(tmp_path, monkeypatch):
    from lightening_fdtd.engine import executor

    gds, spec_path = make_spec(tmp_path)
    seen = {}

    def spy(spec, out, **kw):
        seen.update(kw)
        seen["out"] = out
        return 0

    monkeypatch.setattr(executor, "run_local", spy)
    rc, o = _main_json(
        [
            "run",
            spec_path,
            "--out",
            str(tmp_path / "runs"),
            "--kernel",
            "tpersist=false",
            "--kernel",
            '{"gpu_block": 128, "gpu_backend": "numba"}',
            "--kernel",
            "seg=2",
            "--res",
            "10",
            "--strict",
            "--no-summary",
            "--plots",
            "s_parameters,conservation",
            "--mode-procs",
            "1",
            "--json",
        ]
    )
    assert rc == 0, o
    assert seen["kernel_overrides"] == {
        "tpersist": False,
        "gpu_block": 128,
        "gpu_backend": "numba",
        "seg": 2,
    }
    assert seen["res"] == 10.0
    assert seen["strict"] is True
    assert seen["summary"] is False
    assert seen["plots"] == ["s_parameters", "conservation"]
    assert seen["mode_procs"] == 1
    assert seen["precision"] is None  # omitted -> spec default downstream


def test_run_kernel_bad_key_fails_fast_exit_2(tmp_path):
    from lightening_fdtd.engine import doctor

    spec = doctor._selftest_spec(str(tmp_path))
    rc, o = _main_json(
        ["run", spec, "--out", str(tmp_path / "runs"), "--kernel", "not_a_switch=1", "--json"]
    )
    assert rc == 2
    d = json.loads(o)
    assert d["code"] == "E9001" and d["field"] == "kernel"


def test_run_kernel_bad_syntax_exit_2(tmp_path):
    from lightening_fdtd.engine import doctor

    spec = doctor._selftest_spec(str(tmp_path))
    for bad in ("noequals", "{not json", "=1"):
        rc, o = _main_json(
            ["run", spec, "--out", str(tmp_path / "runs"), "--kernel", bad, "--json"]
        )
        assert rc == 2, bad
        assert json.loads(o)["code"] == "E9001"


def test_run_omitted_precision_cpu_records_float64(tmp_path):
    from lightening_fdtd.engine import doctor

    spec = doctor._selftest_spec(str(tmp_path))
    with open(spec, encoding="utf-8") as f:
        d = json.load(f)
    d["numerics"]["precision"] = "float32"  # CPU must coerce to float64 and record it
    with open(spec, "w", encoding="utf-8") as f:
        json.dump(d, f)
    out = str(tmp_path / "runs")
    rc, o = _main_json(
        [
            "run",
            spec,
            "--out",
            out,
            "--ports",
            "p1",
            "--threads",
            "1",
            "--allow-unconverged",
            "--json",
        ]
    )
    assert rc == 0, o
    with open(tmp_path / "runs" / "r10_p1" / "result.json", encoding="utf-8") as f:
        run = json.load(f)["run"]
    assert run["precision"] == "float64"  # CPU coerced, recorded truthfully
    assert run["gpu_dtype"] is None
    assert run["threads"] == "1"


def test_run_env_fallback_threads_and_output(tmp_path, monkeypatch):
    from lightening_fdtd.engine import doctor

    spec = doctor._selftest_spec(str(tmp_path))
    monkeypatch.setenv("LFDTD_THREADS", "1")
    monkeypatch.setenv("LFDTD_OUTPUT_DIR", str(tmp_path / "env_runs"))
    monkeypatch.setenv("LFDTD_KERNEL__TPERSIST", "false")
    rc, o = _main_json(["run", spec, "--ports", "p1", "--allow-unconverged", "--json"])
    assert rc == 0, o
    assert json.loads(o)["out_dir"] == str(tmp_path / "env_runs")
    with open(tmp_path / "env_runs" / "r10_p1" / "result.json", encoding="utf-8") as f:
        d = json.load(f)
    assert d["run"]["threads"] == "1"
    assert d["provenance"]["config"]["kernel"]["tpersist"] is False


def test_validate_res_and_deep_flags(tmp_path):
    from lightening_fdtd.engine import doctor

    spec = doctor._selftest_spec(str(tmp_path))
    rc, o = _main_json(["validate", spec, "--res", "10", "--deep", "--json"])
    assert rc == 0, o
    assert json.loads(o)["ok"] is True
    rc, o = _main_json(["validate", spec, "--res", "7", "--json"])
    assert rc == 2
    assert json.loads(o)["ok"] is False


def test_results_export_format_and_out(tmp_path):
    from lightening_fdtd.engine import doctor

    spec = doctor._selftest_spec(str(tmp_path))
    out = str(tmp_path / "runs")
    rc, o = _main_json(
        ["run", spec, "--out", out, "--threads", "1", "--allow-unconverged", "--json"]
    )
    assert rc == 0, o
    csv_path = str(tmp_path / "export.csv")
    rc, o = _main_json(["results", out, "--export", "--format", "csv", "--out", csv_path, "--json"])
    assert rc == 0, o
    d = json.loads(o)
    assert set(d["export"]) == {"csv"}
    assert (tmp_path / "export.csv").is_file()
    ts_path = str(tmp_path / "export.s2p")
    rc, o = _main_json(
        ["results", out, "--export", "--format", "touchstone", "--out", ts_path, "--json"]
    )
    assert rc == 0, o
    assert (tmp_path / "export.s2p").is_file()
    rc, o = _main_json(["results", out, "--export", "--json"])
    assert rc == 0, o
    assert set(json.loads(o)["export"]) == {"touchstone", "csv"}


def test_doctor_reports_sparse_lu_backend(capsys):
    rc, out, err = _run(["doctor", "--json"], capsys)
    assert rc == 0
    d = json.loads(out)
    assert d["sparse_lu"]["backend"] in ("MKL PARDISO", "SuperLU")
    assert isinstance(d["sparse_lu"]["pardiso_available"], bool)


def test_remote_url_and_token_file_env_wired(tmp_path, monkeypatch):
    tf = tmp_path / "tok"
    tf.write_text("env-token")
    monkeypatch.setenv("LFDTD_REMOTE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("LFDTD_REMOTE_TOKEN_FILE", str(tf))
    rc, o = _main_json(["jobs", "list", "--json"])
    # env URL reached the transport (unreachable -> E8003), not the "needs --server" path
    assert rc == 5
    assert json.loads(o)["code"] == "E8003"


def test_run_remote_kernel_and_flags_forwarded(tmp_path, monkeypatch):
    from lightening_fdtd.client import remote as R

    gds, spec_path = make_spec(tmp_path)
    seen = {}

    def fake_submit(self, spec, execution_request=None, kernel=None, idempotency_key=None):
        seen["kernel"] = kernel
        seen["ex"] = execution_request
        return {"id": "j1", "state": "queued"}

    monkeypatch.setattr(R.RemoteClient, "submit", fake_submit)
    rc, o = _main_json(
        [
            "run",
            spec_path,
            "--server",
            "http://127.0.0.1:9",
            "--kernel",
            "tpersist=false",
            "--kernel",
            '{"gpu_backend": "numba"}',
            "--mode-procs",
            "2",
            "--strict",
            "--plots",
            "s_parameters",
            "--detach",
            "--json",
        ]
    )
    assert rc == 0, o
    assert seen["kernel"] == {"tpersist": False, "gpu_backend": "numba"}
    assert seen["ex"]["mode_procs"] == 2
    assert seen["ex"]["strict"] is True
    assert seen["ex"]["plots"] == ["s_parameters"]


def test_run_env_remote_url_never_silently_local(tmp_path, monkeypatch):
    # F1: LFDTD_REMOTE_URL must dispatch run to the service, not a local CPU run.
    gds, spec_path = make_spec(tmp_path)
    monkeypatch.setenv("LFDTD_REMOTE_URL", "http://127.0.0.1:1")
    monkeypatch.chdir(tmp_path)
    rc, o = _main_json(["run", spec_path, "--json"])
    assert rc == 5
    assert json.loads(o)["code"] == "E8003"
    assert not (tmp_path / "runs").exists()  # no stray local output


def test_validate_env_remote_url_dispatches_remote(tmp_path, monkeypatch):
    gds, spec_path = make_spec(tmp_path)
    monkeypatch.setenv("LFDTD_REMOTE_URL", "http://127.0.0.1:1")
    rc, o = _main_json(["validate", spec_path, "--json"])
    assert rc == 5
    assert json.loads(o)["code"] == "E8003"


def test_run_remote_omitted_flags_fall_back_to_env(tmp_path, monkeypatch):
    from lightening_fdtd.client import remote as R

    gds, spec_path = make_spec(tmp_path)
    monkeypatch.setenv("LFDTD_THREADS", "3")
    monkeypatch.setenv("LFDTD_MODE_PROCS", "2")
    monkeypatch.setenv("LFDTD_PORT_PARALLEL", "2")
    monkeypatch.setenv("LFDTD_PLOTS", '["conservation"]')
    monkeypatch.setenv("LFDTD_KERNEL__TPERSIST", "false")
    monkeypatch.setenv("LFDTD_KERNEL__GPU_BLOCK", "128")
    seen = {}

    def fake_submit(self, spec, execution_request=None, kernel=None, idempotency_key=None):
        seen["ex"] = execution_request
        seen["kernel"] = kernel
        return {"id": "j2", "state": "queued"}

    monkeypatch.setattr(R.RemoteClient, "submit", fake_submit)
    rc, o = _main_json(["run", spec_path, "--server", "http://127.0.0.1:9", "--detach", "--json"])
    assert rc == 0, o
    ex = seen["ex"]
    assert ex["threads"] == 3
    assert ex["mode_procs"] == 2
    assert ex["port_parallel"] == 2
    assert ex["plots"] == ["conservation"]
    # F1: LFDTD_KERNEL__* env overrides are forwarded on --server runs
    assert seen["kernel"] == {"tpersist": "false", "gpu_block": "128"}

    # F1: CLI --kernel wins over env; untouched env keys still forwarded
    rc, o = _main_json(
        [
            "run",
            spec_path,
            "--server",
            "http://127.0.0.1:9",
            "--kernel",
            "tpersist=true",
            "--detach",
            "--json",
        ]
    )
    assert rc == 0, o
    assert seen["kernel"] == {"tpersist": True, "gpu_block": "128"}
