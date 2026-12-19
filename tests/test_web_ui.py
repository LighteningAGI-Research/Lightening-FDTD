"""Web UI domain tests: static asset packaging, hygiene (zero Palik literals /
dead links / token injection), JS-route parity with OpenAPI, i18n wiring and the
full CPU frontend sequence replay (slow, cluster-dispatched)."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src" / "lightening_fdtd"
STATIC = SRC / "web" / "static"


def test_static_files_present():
    assert STATIC.is_dir()
    names = {p.name for p in STATIC.iterdir() if p.is_file()}
    assert {
        "index.html",
        "app.js",
        "util.js",
        "i18n.js",
        "results.js",
        "chart.js",
        "field.js",
        "stage.js",
        "section.js",
        "view2d.js",
        "view3d.js",
        "style.css",
    } <= names


def test_static_zero_palik_and_dead_links():
    for f in sorted(STATIC.rglob("*")):
        if not f.is_file():
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        assert "palik" not in text.lower(), f"{f}: hardcoded Palik literal"
        assert "FRONTEND-V3-CONTRACT" not in text, f"{f}: dead doc link"
        assert "__TOKEN__" not in text and "%%NF_TOKEN%%" not in text, f"{f}: token injection"
        assert "/api/" not in text, f"{f}: legacy /api/ call"


def test_js_paths_subset_of_openapi():
    pytest.importorskip("fastapi")
    from lightening_fdtd.server.app import create_app

    paths = set(create_app(schema_only=True).openapi()["paths"])

    def matches(url_path):
        for tpl in paths:
            pat = "^" + re.sub(r"\{[^}]+\}", r"[^/]+", tpl) + "$"
            if re.match(pat, url_path):
                return True
        return False

    errors = []
    for f in sorted(STATIC.rglob("*.js")):
        text = f.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(r"['\"`](/v1/[A-Za-z0-9_./${}-]+)['\"`]", text):
            raw = m.group(1)
            norm = re.sub(r"\$\{[^}]+\}", "{param}", raw)
            if not matches(norm):
                errors.append(f"{f.name}: {raw!r}")
    assert not errors, "\n".join(errors)


def test_web_static_packaged_via_importlib_resources():
    from importlib import resources

    root = resources.files("lightening_fdtd.web").joinpath("static")
    assert root.joinpath("index.html").is_file()
    assert root.joinpath("i18n.js").is_file()
    assert resources.files("lightening_fdtd.data").joinpath("openapi.json").is_file()


def test_index_html_i18n_wiring():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/static/i18n.js" in html
    assert html.index("/static/i18n.js") < html.index("/static/app.js")
    assert 'id="langSelect"' in html
    assert html.index('id="langSelect"') < html.index('id="themeBtn"')
    assert "data-i18n" in html


def test_util_js_sends_accept_language():
    text = (STATIC / "util.js").read_text(encoding="utf-8")
    assert "Accept-Language" in text


def test_engine_names_and_notes_follow_language_switch():
    text = (STATIC / "app.js").read_text(encoding="utf-8")
    # engine display names are stored as keys and translated at draw time
    assert "nameKey" in text
    assert "NF.t(e.nameKey)" in text
    assert "NF.t(eng.nameKey)" in text
    # server-rendered scaffold notes are re-requested on language change
    m = re.search(r"function onLangChange\(\)[\s\S]*?\n  \}", text)
    assert m and "requestDesign" in m.group(0)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
@pytest.mark.parametrize(
    "scenario,expected",
    [
        ({"url": "?lang=zh-CN"}, "zh-CN"),  # URL parameter wins
        ({"saved": "zh-CN"}, "zh-CN"),  # saved choice
        ({"nav": ["zh-CN", "en"]}, "zh-CN"),  # browser language
        ({"url": "?lang=fr", "saved": "zh-CN"}, "zh-CN"),  # unsupported URL falls through
        ({"url": "?lang=fr", "nav": ["zh-CN"]}, "zh-CN"),  # unsupported URL -> browser
        ({}, "en"),  # no hints -> reference locale
        ({"url": "?lang=zh_CN.UTF-8"}, "zh-CN"),  # BCP-47 normalization
    ],
)
def test_web_boot_locale_priority_chain(tmp_path, scenario, expected):
    """Execute i18n.js boot under Node with stubbed browser globals + real catalogs."""
    import subprocess

    from lightening_fdtd import i18n

    catalogs = {
        "en": json.loads((SRC / "i18n" / "locales" / "en.json").read_text(encoding="utf-8")),
        "zh-CN": json.loads((SRC / "i18n" / "locales" / "zh-CN.json").read_text(encoding="utf-8")),
        "locales": i18n.available_locales(),
    }
    cat_path = tmp_path / "catalogs.json"
    cat_path.write_text(json.dumps(catalogs, ensure_ascii=False), encoding="utf-8")
    harness = Path(__file__).resolve().parent / "_web_boot_harness.cjs"
    r = subprocess.run(
        ["node", str(harness), str(STATIC / "i18n.js"), json.dumps(scenario), str(cat_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["lang"] == expected, (scenario, out)
    if expected == "zh-CN":
        assert "/v1/i18n/zh-CN" in out["fetched"], out["fetched"]
    # boot must consult the public catalog endpoint (not assume en-only locales)
    assert any(u.startswith("/v1/i18n/") for u in out["fetched"])


@pytest.mark.slow
def test_frontend_cpu_sequence_replay(tmp_path):
    pytest.importorskip("fastapi")
    import gdstk
    from fastapi.testclient import TestClient

    from lightening_fdtd.server.app import create_app

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(
        gdstk.Polygon([(-3.2, -0.25), (3.2, -0.25), (3.2, 0.25), (-3.2, 0.25)], layer=1, datatype=0)
    )
    gds = str(tmp_path / "dev.gds")
    lib.write_gds(gds)

    app = create_app(enable_web=True, root=str(tmp_path / "srv"), token="replay-token")
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer replay-token"}
    ) as c:
        # web UI shell is served
        assert c.get("/").status_code == 200
        assert c.get("/static/app.js").status_code == 200
        assert c.get("/static/i18n.js").status_code == 200

        # upload
        with open(gds, "rb") as f:
            r = c.post("/v1/assets", files={"file": ("dev.gds", f, "application/octet-stream")})
        assert r.status_code == 200
        aid = r.json()["asset_id"]
        # layout
        assert c.get(f"/v1/assets/{aid}/layout").status_code == 200
        # scaffold
        r = c.post("/v1/scaffold", json={"asset_id": aid, "res": 10, "nf": 9, "t_after": 25})
        assert r.status_code == 200
        spec = r.json()["spec"]
        # validate
        r = c.post("/v1/validate", json={"spec": spec, "backend": "local-cpu"})
        assert r.status_code == 200 and r.json()["ok"], r.text
        # submit
        r = c.post(
            "/v1/jobs",
            json={
                "spec": spec,
                "execution_request": {
                    "backend": "cpu",
                    "threads": 1,
                    "ports": ["p1"],
                    "allow_unconverged": True,
                    "plots": ["s_parameters", "conservation", "fields", "port_mode"],
                },
            },
        )
        assert r.status_code == 200, r.text
        jid = r.json()["id"]
        # status polling to terminal
        t0 = time.time()
        st = {}
        while time.time() - t0 < 300:
            st = c.get(f"/v1/jobs/{jid}").json()
            if st["state"] in ("succeeded", "partial_failed", "failed", "canceled"):
                break
            time.sleep(2)
        assert st["state"] == "succeeded", st
        # SSE events stream yields a terminal event
        with c.stream("GET", f"/v1/jobs/{jid}/events") as resp:
            assert resp.status_code == 200
            saw_terminal = False
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    ev = json.loads(line[5:].strip())
                    if ev["state"] in ("succeeded", "partial_failed", "failed", "canceled"):
                        saw_terminal = True
                        break
            assert saw_terminal
        # result in explicit English (the server default locale follows its startup
        # environment, which may be zh-CN on some compute nodes — pin it here)
        r = c.get(f"/v1/jobs/{jid}/result?lang=en")
        assert r.status_code == 200
        assert r.json()["port"] == "p1"
        assert "S21" in r.json()["result"]["S"]
        badges = r.json()["result"]["badges"]
        assert badges["phase"]["reason_code"] == "badge.phase.yee_dispersion"
        assert "params" in badges["phase"]
        # same job in Chinese: machine contract identical, why re-rendered
        r_zh = c.get(f"/v1/jobs/{jid}/result?lang=zh-CN")
        b_zh = r_zh.json()["result"]["badges"]
        assert b_zh["phase"]["grade"] == badges["phase"]["grade"]
        assert b_zh["phase"]["value"] == badges["phase"]["value"]
        assert b_zh["phase"]["why"] != badges["phase"]["why"]
        assert any("\u4e00" <= ch <= "\u9fff" for ch in b_zh["phase"]["why"])
        # fields (base64 float32 planes; requires [viz] for fields.npz)
        r = c.get(f"/v1/jobs/{jid}/fields")
        assert r.status_code == 200
        try:
            import matplotlib  # noqa: F401

            have_viz = True
        except ImportError:
            have_viz = False
        if have_viz:
            assert r.json()["planes"], "fields planes empty despite [viz] installed"
        # artifacts list + download
        r = c.get(f"/v1/jobs/{jid}/artifacts")
        assert r.status_code == 200
        files = r.json()["files"]
        assert any(f["rel"].endswith("result.json") for f in files)
        rel = next(f["rel"] for f in files if f["rel"].endswith("result.json"))
        r = c.get(f"/v1/jobs/{jid}/artifacts/{rel}")
        assert r.status_code == 200
        # on-disk result.json badges stay canonical English regardless of request lang
        on_disk = json.loads(r.content)
        assert on_disk["badges"]["phase"]["why"] == badges["phase"]["why"]
        # delete
        r = c.delete(f"/v1/jobs/{jid}")
        assert r.status_code == 200
        assert c.get(f"/v1/jobs/{jid}").status_code == 404
