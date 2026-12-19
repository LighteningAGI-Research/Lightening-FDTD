"""Server API domain tests: /v1 operation contracts, unified error body,
idempotency, safe KernelConfig passthrough, capabilities.locales and the
i18n endpoint / request-locale middleware."""

from __future__ import annotations

import json
import sqlite3

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from lightening_fdtd.server.app import create_app  # noqa: E402
from tests._server_utils import make_gds, scaffold_spec, start_server, stop_server, upload  # noqa: E402

TOKEN = "test-token-123"


@pytest.fixture()
def env(tmp_path):
    gds = make_gds(tmp_path / "dev.gds")
    app = create_app(root=str(tmp_path / "srv"), token=TOKEN)
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as client:
        yield app, client, gds, tmp_path


def test_capabilities(env):
    app, client, gds, td = env
    r = client.get("/v1/capabilities")
    assert r.status_code == 200
    d = r.json()
    assert d["materials"]
    assert d["default_material"]
    assert any(b["id"] == "local-cpu" for b in d["backends"])
    assert "local-gpu:float32" in d["cost_table"]


def test_capabilities_locales(env):
    from lightening_fdtd import i18n

    app, client, gds, td = env
    d = client.get("/v1/capabilities").json()
    assert d["default_locale"] == "en"
    assert d["locales"] == i18n.available_locales()
    codes = {x["code"] for x in d["locales"]}
    assert {"en", "zh-CN"} <= codes
    assert all(x["label"] for x in d["locales"])


def test_i18n_bundle_endpoint(env):
    app, client, gds, td = env
    r = client.get("/v1/i18n/zh-CN")
    assert r.status_code == 200
    d = r.json()
    assert d["locale"] == "zh-CN" and d["fallback"] == "en"
    assert d["messages"]["_meta"]["code"] == "zh-CN"
    assert any(k.startswith("ui.") for k in d["messages"])
    assert "err.E1001.message" in d["messages"]
    # BCP-47 normalization + smooth fallback for unknown locales
    assert client.get("/v1/i18n/zh_CN.UTF-8").json()["locale"] == "zh-CN"
    assert client.get("/v1/i18n/fr-FR").json()["locale"] == "en"


def test_i18n_bundle_public_read(env):
    app, client, gds, td = env
    anon = TestClient(app, base_url="http://127.0.0.1")
    assert anon.get("/v1/i18n/en").status_code == 200


def test_assets_upload_layout_delete(env):
    app, client, gds, td = env
    a = upload(client, gds)
    assert a["kind"] == "gds"
    assert a["inspect"]["cell"] == "TOP"
    assert a["asset_id"] == a["sha256"]
    r = client.get(f"/v1/assets/{a['asset_id']}/layout")
    assert r.status_code == 200
    assert r.json()["groups"]
    r = client.delete(f"/v1/assets/{a['asset_id']}")
    assert r.status_code == 200
    r = client.get(f"/v1/assets/{a['asset_id']}/layout")
    assert r.status_code == 404


def test_scaffold_and_validate(env):
    app, client, gds, td = env
    a = upload(client, gds)
    r = client.post("/v1/scaffold", json={"asset_id": a["asset_id"], "res": 10})
    assert r.status_code == 200
    d = r.json()
    assert d["cands"] and d["spec"]["ports"]
    assert d["spec"]["geometry"]["layout"]["gds"] == f"asset:{a['asset_id']}"
    assert d["cands"][0]["estimate"]["total"] > 0
    r = client.post("/v1/validate", json={"spec": d["spec"], "backend": "local-cpu"})
    assert r.status_code == 200
    assert r.json()["ok"], r.json()["problems"]


def test_unified_validation_error_body(env):
    app, client, gds, td = env
    r = client.post("/v1/jobs", json={"spec": {"not": "valid"}})
    assert r.status_code == 422
    d = r.json()
    assert {
        "code",
        "category",
        "message",
        "field",
        "actual",
        "expected",
        "hint",
        "suggested_fix",
    } <= set(d)
    assert d["code"] == "E9001"
    assert "detail" not in d


def test_server_only_field_rejected(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    r = client.post(
        "/v1/jobs", json={"spec": spec, "execution_request": {"output_dir": "/tmp/evil"}}
    )
    assert r.status_code == 422
    d = r.json()
    assert d["code"] == "E9001"
    assert "output_dir" in (d["field"] or "")


def test_ppu_xforms_diag_rejected(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    r = client.post("/v1/jobs", json={"spec": spec, "kernel": {"ppu_xforms": "diag_nopsi"}})
    assert r.status_code == 400
    d = r.json()
    assert d["code"] == "E2001"
    assert d["field"] == "kernel.ppu_xforms"
    assert "detail" not in d


def test_ppu_xforms_whitelist_accepted(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    r = client.post(
        "/v1/jobs",
        json={
            "spec": spec,
            "kernel": {"ppu_xforms": "ctfold,zpack,tmfix,pqpack"},
            "execution_request": {"ports": ["p1"]},
        },
    )
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    client.post(f"/v1/jobs/{jid}/cancel")
    client.delete(f"/v1/jobs/{jid}")


def test_raw_host_path_rejected(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    spec["geometry"]["layout"]["gds"] = "/etc/passwd"
    r = client.post("/v1/jobs", json={"spec": spec})
    assert r.status_code == 400
    assert r.json()["code"] == "E9001"


def test_job_not_found_unified(env):
    app, client, gds, td = env
    r = client.get("/v1/jobs/does-not-exist")
    assert r.status_code == 404
    d = r.json()
    assert d["code"] == "E9002"
    assert "detail" not in d


def test_idempotency_key(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    body = {
        "spec": spec,
        "execution_request": {"backend": "cpu", "ports": ["p1"]},
        "idempotency_key": "key-1",
    }
    r1 = client.post("/v1/jobs", json=body)
    assert r1.status_code == 200
    jid1 = r1.json()["id"]
    r2 = client.post("/v1/jobs", json=body)
    assert r2.json()["id"] == jid1
    # cancel so it does not run a full sim during the test
    client.post(f"/v1/jobs/{jid1}/cancel")


def test_delete_running_job_conflict(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    r = client.post("/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}})
    jid = r.json()["id"]
    r = client.delete(f"/v1/jobs/{jid}")
    assert r.status_code == 409
    assert r.json()["code"] == "E9003"
    client.post(f"/v1/jobs/{jid}/cancel")


def test_cancel_queued_job(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    r = client.post("/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}})
    jid = r.json()["id"]
    r = client.post(f"/v1/jobs/{jid}/cancel")
    assert r.status_code == 200
    assert r.json()["state"] in ("canceled", "canceling")


def test_server_validate_problem_list(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    spec["grid"]["mesh"]["res"] = 7.0  # schema-valid but geometrically illegal
    r = client.post("/v1/validate", json={"spec": spec, "backend": "local-cpu"})
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is False
    assert d["problems"]


def test_partial_kernel_override_stored_minimal(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    jid = client.post(
        "/v1/jobs",
        json={"spec": spec, "kernel": {"dft_decim": 1}, "execution_request": {"ports": ["p1"]}},
    ).json()["id"]
    db = sqlite3.connect(str(td / "srv" / "state.db"))
    kj = db.execute("SELECT kernel_json FROM jobs WHERE id=?", (jid,)).fetchone()[0]
    db.close()
    assert json.loads(kj) == {"dft_decim": 1}  # only the client-set field is stored
    client.post(f"/v1/jobs/{jid}/cancel")


# ---------------------------------------------------------------- request locale
def test_validate_query_lang_localizes_problems(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    spec["grid"]["mesh"]["res"] = 7.0
    r = client.post("/v1/validate?lang=zh-CN", json={"spec": spec, "backend": "local-cpu"})
    assert r.status_code == 200
    problems = r.json()["problems"]
    assert any("\u4e00" <= ch <= "\u9fff" for p in problems for ch in p), problems
    r = client.post(
        "/v1/validate",
        json={"spec": spec, "backend": "local-cpu"},
        headers={"Accept-Language": "en"},
    )
    assert not any("\u4e00" <= ch <= "\u9fff" for p in r.json()["problems"] for ch in p)


def test_accept_language_header_localizes(env):
    app, client, gds, td = env
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    spec["grid"]["mesh"]["res"] = 7.0
    r = client.post(
        "/v1/validate",
        json={"spec": spec, "backend": "local-cpu"},
        headers={"Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
    )
    assert any("\u4e00" <= ch <= "\u9fff" for p in r.json()["problems"] for ch in p)


def test_error_envelope_locale_machine_contract_invariant(env):
    app, client, gds, td = env
    r_en = client.get("/v1/jobs/does-not-exist", headers={"Accept-Language": "en"})
    r_zh = client.get("/v1/jobs/does-not-exist?lang=zh-CN")
    d_en, d_zh = r_en.json(), r_zh.json()
    assert d_en["code"] == d_zh["code"] == "E9002"
    assert d_en["category"] == d_zh["category"]
    assert d_en["message"] != d_zh["message"]
    assert any("\u4e00" <= ch <= "\u9fff" for ch in d_zh["message"])


def _cjk(s):
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)


def test_http_error_bodies_pure_chinese(env):
    """Locale middleware resolves before auth; 401/404/405/422 bodies localize."""
    app, client, gds, td = env
    zh = {"Accept-Language": "zh-CN"}
    anon = TestClient(app, base_url="http://127.0.0.1")
    # 401 from the auth middleware itself (proves locale wraps auth)
    d = anon.get("/v1/capabilities", headers=zh).json()
    assert d["code"] == "E8001"
    assert _cjk(d["message"]) and _cjk(d["hint"])
    assert "missing or invalid" not in d["message"]
    # routing 404 / 405 (authenticated so routing is reached)
    d = client.get("/v1/nope", headers=zh).json()
    assert d["code"] == "E9002" and _cjk(d["message"]) and _cjk(d["hint"])
    d = client.put("/v1/jobs", headers=zh).json()
    assert d["code"] == "E9001" and _cjk(d["message"])
    # 422 malformed body
    r = client.post("/v1/jobs", json={"spec": {"not": "valid"}}, headers=zh)
    assert r.status_code == 422
    d = r.json()
    assert _cjk(d["message"]) and _cjk(d["hint"])
    assert "Field required" not in d["message"]


def test_not_found_nouns_localized(env):
    app, client, gds, td = env
    d = client.get("/v1/jobs/missing-id", headers={"Accept-Language": "zh-CN"}).json()
    assert d["code"] == "E9002"
    assert "作业" in d["message"] and "missing-id" in d["message"]
    assert "job missing-id" not in d["message"]
    a = upload(client, gds)
    spec = scaffold_spec(client, a["asset_id"])
    jid = client.post(
        "/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}}
    ).json()["id"]
    client.post(f"/v1/jobs/{jid}/cancel")
    d = client.get(f"/v1/jobs/{jid}/result", headers={"Accept-Language": "zh-CN"}).json()
    assert d["code"] == "E9002"
    assert _cjk(d["message"])
    assert "result for port" not in d["message"] and "no port result" not in d["message"]


def test_i18n_bundle_carries_installed_locales(env):
    app, client, gds, td = env
    d = client.get("/v1/i18n/en").json()
    codes = {x["code"] for x in d["locales"]}
    assert {"en", "zh-CN"} <= codes


def test_routing_errors_use_envelope(env):
    app, client, gds, td = env
    r = client.get("/v1/nope")
    assert r.status_code == 404
    assert r.json()["code"] == "E9002"
    assert "detail" not in r.json()
    r = client.put("/v1/jobs")
    assert r.status_code == 405
    assert "code" in r.json() and "detail" not in r.json()


@pytest.mark.slow
def test_kernel_and_plots_pass_through(tmp_path):
    from tests._server_utils import make_spec

    proc, url, token, rc = start_server(tmp_path / "srv")
    try:
        gds, spec_path = make_spec(tmp_path)
        job = rc.submit(
            spec_path,
            execution_request={
                "backend": "cpu",
                "threads": 1,
                "ports": ["p1"],
                "allow_unconverged": True,
                "plots": ["s_parameters"],
            },
            kernel={"fast_mode": False},
        )
        jid = job["id"]
        st = rc.wait(jid, timeout=240)
        assert st["state"] == "succeeded", st
        arts = [a["rel"] for a in rc.artifacts(jid)]
        assert not any(a.endswith("fields.npz") for a in arts)  # plots honored (no fields)
        res = rc.result(jid)["result"]
        assert res["provenance"]["config"]["kernel"]["fast_mode"] is False  # kernel honored
        rc.delete(jid)
    finally:
        stop_server(proc)


@pytest.mark.slow
def test_partial_kernel_override_preserves_spec(tmp_path):
    from tests._server_utils import make_spec

    proc, url, token, rc = start_server(tmp_path / "srv")
    try:
        gds, spec_path = make_spec(tmp_path)
        with open(spec_path, encoding="utf-8") as f:
            spec = json.load(f)
        spec["numerics"]["fast_mode"] = False  # non-default spec
        with open(spec_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(spec))
        job = rc.submit(
            spec_path,
            execution_request={
                "backend": "cpu",
                "threads": 1,
                "ports": ["p1"],
                "allow_unconverged": True,
            },
            kernel={"dft_decim": 1},
        )  # unrelated override
        st = rc.wait(job["id"], timeout=240)
        assert st["state"] == "succeeded", st
        kern = rc.result(job["id"])["result"]["provenance"]["config"]["kernel"]
        assert kern["fast_mode"] is False  # spec value survives
        assert kern["box_nf"] == 0
        assert kern["fdp_diag"] is True
        assert kern["dft_decim"] == 1  # the override applied
        rc.delete(job["id"])
    finally:
        stop_server(proc)
