"""Server security domain tests: token-file permissions, Host/Origin allowlists,
non-ASCII Bearer tolerance, path-traversal containment and host-path knob refusal."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from lightening_fdtd import errors  # noqa: E402
from lightening_fdtd.server.app import create_app  # noqa: E402
from tests._server_utils import make_gds, scaffold_spec, upload  # noqa: E402

TOKEN = "test-token-123"


@pytest.fixture()
def client(tmp_path):
    gds = make_gds(tmp_path / "dev.gds")
    app = create_app(root=str(tmp_path / "srv"), token=TOKEN)
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as c:
        yield c, gds, tmp_path


def test_auth_missing_token(client):
    c, gds, td = client
    anon = TestClient(c.app, base_url="http://127.0.0.1")
    r = anon.get("/v1/capabilities")
    assert r.status_code == 401
    assert r.json()["code"] == "E8001"


def test_auth_bad_origin(client):
    c, gds, td = client
    r = c.get("/v1/capabilities", headers={"Origin": "http://evil.example"})
    assert r.status_code == 401
    assert r.json()["code"] == "E8002"


def test_auth_bad_host(client):
    c, gds, td = client
    r = c.get("/v1/capabilities", headers={"Host": "evil.example"})
    assert r.status_code == 401


def test_non_ascii_bearer_returns_401(tmp_path):
    app = create_app(root=str(tmp_path / "srv"), token=TOKEN)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        # Raw bytes header (httpx rejects non-ASCII str); server must return 401, not crash.
        r = c.get("/v1/capabilities", headers={"Authorization": "Bearer tökén".encode()})
        assert r.status_code == 401
        assert r.json()["code"] == "E8001"


def test_non_loopback_requires_token_file(tmp_path):
    with pytest.raises(errors.LfdtdError):
        create_app(root=str(tmp_path / "s"), host="0.0.0.0")


def test_non_loopback_token_file_permissions(tmp_path):
    tf = tmp_path / "tok"
    tf.write_text("secret")
    tf.chmod(0o644)
    with pytest.raises(errors.LfdtdError):
        create_app(root=str(tmp_path / "s"), host="0.0.0.0", token_file=str(tf))
    tf.chmod(0o600)
    app = create_app(root=str(tmp_path / "s2"), host="0.0.0.0", token_file=str(tf))
    try:
        assert app.state.token == "secret"
    finally:
        app.state.store.close()
        app.state._root_lock_fd.close()


def test_cluster_host_accepts_node_ip(tmp_path):
    tf = tmp_path / "tok"
    tf.write_text("cluster-secret")
    tf.chmod(0o600)
    app = create_app(root=str(tmp_path / "srv"), host="0.0.0.0", token_file=str(tf))
    with TestClient(app, base_url="http://10.0.0.5") as c:
        r = c.get(
            "/v1/capabilities",
            headers={"Authorization": "Bearer cluster-secret", "Host": "10.0.0.5"},
        )
        assert r.status_code == 200
        r = c.get("/v1/capabilities", headers={"Host": "10.0.0.5"})  # no token
        assert r.status_code == 401


def test_loopback_host_still_strict(tmp_path):
    app = create_app(root=str(tmp_path / "srv"), token=TOKEN)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        r = c.get(
            "/v1/capabilities", headers={"Authorization": f"Bearer {TOKEN}", "Host": "evil.example"}
        )
        assert r.status_code == 401


def test_cluster_allowed_host_restricts(tmp_path):
    tf = tmp_path / "tok"
    tf.write_text("s")
    tf.chmod(0o600)
    app = create_app(
        root=str(tmp_path / "srv"), host="0.0.0.0", token_file=str(tf), allowed_hosts=["node1"]
    )
    with TestClient(app, base_url="http://node1") as c:
        h = {"Authorization": "Bearer s"}
        assert c.get("/v1/capabilities", headers={**h, "Host": "node1"}).status_code == 200
        assert c.get("/v1/capabilities", headers={**h, "Host": "other"}).status_code == 401


def test_artifact_traversal_blocked(client):
    c, gds, td = client
    a = upload(c, gds)
    spec = scaffold_spec(c, a["asset_id"])
    r = c.post("/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}})
    jid = r.json()["id"]
    c.post(f"/v1/jobs/{jid}/cancel")
    # valid artifact downloads
    r = c.get(f"/v1/jobs/{jid}/artifacts/spec.json")
    assert r.status_code == 200
    # escape attempts are blocked (403 forbidden or 404 after URL normalization)
    for bad in ("../../../etc/passwd", "..%2f..%2fetc%2fpasswd", "/etc/passwd"):
        r = c.get(f"/v1/jobs/{jid}/artifacts/{bad}")
        assert r.status_code >= 400, bad


def test_result_port_traversal_blocked(client):
    c, gds, td = client
    a = upload(c, gds)
    spec = scaffold_spec(c, a["asset_id"])
    jid = c.post("/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}}).json()[
        "id"
    ]
    c.post(f"/v1/jobs/{jid}/cancel")
    for bad in ("p1/../../../../../../etc/passwd", "p1/../../secret", "unknown_port"):
        r = c.get(f"/v1/jobs/{jid}/result", params={"port": bad})
        assert r.status_code in (400, 404), (bad, r.status_code)
        assert "code" in r.json()
    r = c.get(f"/v1/jobs/{jid}/fields", params={"port": "p1/../../x"})
    assert r.status_code == 400


def test_builtin_material_traversal_blocked(client):
    c, gds, td = client
    a = upload(c, gds)
    spec = scaffold_spec(c, a["asset_id"])
    spec["geometry"]["materials"]["fit_file"] = "builtin:../../../../../../etc/passwd"
    r = c.post("/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}})
    assert r.status_code == 400
    assert r.json()["code"] == "E9001"
    assert "site-packages" not in r.text  # no host install path leaked
    assert c.get("/v1/jobs").json()["jobs"] == []


def test_builtin_loader_rejects_unknown_name():
    from lightening_fdtd import materials

    with pytest.raises(errors.LfdtdError) as ei:
        materials.open_library("builtin:../../evil", "/tmp")
    assert ei.value.code == "E4001"
    assert "site-packages" not in str(ei.value)


def test_kernel_host_path_rejected(client):
    c, gds, td = client
    a = upload(c, gds)
    spec = scaffold_spec(c, a["asset_id"])
    for field in ("nvrtc_cache_dir", "cpp_lib", "gpu_dump", "cpp_dump", "cpp_dump_tp", "mkl_dir"):
        r = c.post(
            "/v1/jobs",
            json={
                "spec": spec,
                "kernel": {field: "/tmp/evil"},
                "execution_request": {"ports": ["p1"]},
            },
        )
        assert r.status_code == 400, (field, r.status_code)
        assert r.json()["code"] == "E9001"
    assert c.get("/v1/jobs").json()["jobs"] == []


def test_rejected_gpu_submit_leaves_no_ghost(tmp_path):
    app = create_app(root=str(tmp_path / "srv"), token=TOKEN, gpu_slots=0)
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"Authorization": f"Bearer {TOKEN}"}
    ) as c:
        gds = make_gds(tmp_path / "dev.gds")
        aid = upload(c, gds)["asset_id"]
        spec = scaffold_spec(c, aid)
        r = c.post("/v1/jobs", json={"spec": spec, "execution_request": {"backend": "gpu"}})
        assert r.status_code == 400
        assert r.json()["code"] == "E6003"
        jobs = c.get("/v1/jobs").json()["jobs"]
        assert jobs == []  # no ghost queued job


def test_rejected_submit_leaves_no_dir(client):
    c, gds, td = client
    a = upload(c, gds)
    spec = scaffold_spec(c, a["asset_id"])
    spec["geometry"]["layout"]["gds"] = "asset:" + "0" * 64  # missing asset
    r = c.post("/v1/jobs", json={"spec": spec, "execution_request": {"ports": ["p1"]}})
    assert r.status_code == 404
    jobs_dir = td / "srv" / "jobs"
    assert list(jobs_dir.iterdir()) == []


def test_bad_gds_upload_leaves_no_blob(client):
    c, gds, td = client
    r = c.post(
        "/v1/assets", files={"file": ("bad.gds", b"not a gds file", "application/octet-stream")}
    )
    assert r.status_code == 400
    assert r.json()["code"] == "E1006"
    assets_dir = td / "srv" / "assets"
    assert list(assets_dir.iterdir()) == []
