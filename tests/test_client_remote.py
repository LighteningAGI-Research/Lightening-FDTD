"""RemoteClient domain tests: public submit() asset idempotency, fetch containment,
URL encoding, SSE error signals and Accept-Language passthrough."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from lightening_fdtd import errors, use_locale
from lightening_fdtd.client.remote import RemoteClient
from lightening_fdtd.config import SimulationSpec, load_spec
from tests._server_utils import make_spec, start_server, stop_server


def test_submit_uploads_once_and_accepts_assetized_inputs(tmp_path, monkeypatch):
    gds, spec_path = make_spec(tmp_path)
    rc = RemoteClient("http://127.0.0.1:1", token="x")
    calls = []
    monkeypatch.setattr(
        rc, "upload_asset", lambda path, name=None: (calls.append(path), {"sha256": "a" * 64})[1]
    )
    posted = []

    def fake_request(m, p, **kw):
        posted.append((m, p, kw))
        return SimpleNamespace(json=lambda: {"id": "j", "state": "queued"})

    monkeypatch.setattr(rc, "_request", fake_request)
    job = rc.submit(spec_path)  # path -> exactly 1 upload
    assert job["id"] == "j"
    assert len(calls) == 1
    body_spec = posted[0][2]["json"]["spec"]
    assert body_spec["geometry"]["layout"]["gds"] == "asset:" + "a" * 64
    rc.submit(body_spec, idempotency_key="k2")  # already-assetized dict -> no upload
    assert len(calls) == 1
    rc.submit(SimulationSpec.model_validate(body_spec))  # assetized object -> no upload
    assert len(calls) == 1


def test_remote_submit_detach_end_to_end(tmp_path):
    gds, spec_path = make_spec(tmp_path)
    proc, url, token, rc = start_server(tmp_path / "srv")
    try:
        job = rc.submit(
            spec_path,
            execution_request={
                "backend": "cpu",
                "threads": 1,
                "ports": ["p1"],
                "allow_unconverged": True,
            },
        )
        assert job["state"] in ("queued", "running")
        jid = job["id"]
        # dict submit with already-uploaded asset refs must not re-upload
        with open(gds, "rb") as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        spec_dict = load_spec(spec_path).model_dump(by_alias=True)
        spec_dict["geometry"]["layout"]["gds"] = f"asset:{sha}"
        spec_dict["geometry"]["layout"]["sha256"] = sha
        job2 = rc.submit(
            spec_dict, execution_request={"backend": "cpu", "ports": ["p1"]}, idempotency_key="k2"
        )
        assert job2["id"]
        assert len(list((tmp_path / "srv" / "assets").iterdir())) == 1
        rc.cancel(jid)
        rc.cancel(job2["id"])
    finally:
        stop_server(proc)


def test_fetch_rejects_escaping_listing(tmp_path, monkeypatch):
    rc = RemoteClient("http://127.0.0.1:1", token="x")
    monkeypatch.setattr(rc, "artifacts", lambda jid: [{"rel": "../evil.json", "size": 1}])
    with pytest.raises(errors.LfdtdError):
        rc.fetch("j", str(tmp_path / "dest"))
    monkeypatch.setattr(rc, "artifacts", lambda jid: [{"rel": "/abs/evil.json", "size": 1}])
    with pytest.raises(errors.LfdtdError):
        rc.fetch("j", str(tmp_path / "dest"))


def test_artifact_url_encodes(monkeypatch):
    rc = RemoteClient("http://127.0.0.1:1", token="x")
    seen = {}

    def fake_request(m, p, **k):
        seen["path"] = p
        return SimpleNamespace(content=b"")

    monkeypatch.setattr(rc, "_request", fake_request)
    rc.artifact("j", "runs/r10_p1/result.json")
    assert seen["path"] == "/v1/jobs/j/artifacts/runs/r10_p1/result.json"
    rc.artifact("j", "a b/c.json")
    assert seen["path"] == "/v1/jobs/j/artifacts/a%20b/c.json"


def test_events_raises_on_http_error(monkeypatch):
    rc = RemoteClient("http://127.0.0.1:1", token="x")

    class _Resp:
        status_code = 500

        def iter_lines(self):
            return iter([])

    class _Stream:
        def __enter__(self):
            return _Resp()

        def __exit__(self, *a):
            return False

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, m, p):
            return _Stream()

    monkeypatch.setattr(rc, "_client", lambda: _Client())
    with pytest.raises(errors.LfdtdError):
        list(rc.events("j"))


def test_accept_language_passthrough_localizes_validate(tmp_path):
    gds, spec_path = make_spec(tmp_path)
    proc, url, token, rc = start_server(tmp_path / "srv")
    try:
        aid = rc.upload_asset(gds)["sha256"]
        spec = rc.scaffold({"asset_id": aid, "res": 10, "nf": 9, "t_after": 25})["spec"]
        spec["grid"]["mesh"]["res"] = 7.0  # schema-valid, geometrically illegal
        with use_locale("zh-CN"):
            zh = rc.validate({"spec": spec, "backend": "local-cpu"})
        with use_locale("en"):
            en = rc.validate({"spec": spec, "backend": "local-cpu"})
        assert not zh["ok"] and not en["ok"]
        assert any("\u4e00" <= ch <= "\u9fff" for p in zh["problems"] for ch in p), zh["problems"]
        assert not any("\u4e00" <= ch <= "\u9fff" for p in en["problems"] for ch in p), en[
            "problems"
        ]
    finally:
        stop_server(proc)
