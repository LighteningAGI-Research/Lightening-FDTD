"""i18n determinism gates: catalog key/placeholder parity, source key reachability,
concurrent ContextVar isolation + BCP-47 fallback, zero hardcoded CJK outside the
locale packs / frozen kernels, drop-in third-locale discovery, and the dual-layer
badge persistence contract."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import string
from pathlib import Path

import pytest

from lightening_fdtd import errors, i18n

SRC = Path(__file__).resolve().parent.parent / "src" / "lightening_fdtd"
LOCALES = SRC / "i18n" / "locales"
CJK = re.compile(r"[\u4e00-\u9fff]")


def _catalogs() -> dict[str, dict]:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(LOCALES.glob("*.json"))
    }


def _placeholders(template: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(template) if f}


# ---------------------------------------------------------------- 1. key parity
def test_locale_key_sets_exactly_equal():
    cats = _catalogs()
    assert "en" in cats and "zh-CN" in cats
    ref = set(cats["en"]) - {"_meta"}
    for code, cat in cats.items():
        assert set(cat) - {"_meta"} == ref, f"{code}: key set differs from en"


# ---------------------------------------------------------------- 2. placeholders
def test_named_placeholder_sets_exactly_equal():
    cats = _catalogs()
    ref = cats["en"]
    for code, cat in cats.items():
        for k, tpl in cat.items():
            if k == "_meta":
                continue
            assert _placeholders(tpl) == _placeholders(ref[k]), f"{code}[{k}] placeholders"


# ---------------------------------------------------------------- 3. reachability
def test_source_and_frontend_keys_reachable():
    ref = _catalogs()["en"]
    missing = []

    def need(key, where):
        if key not in ref:
            missing.append(f"{where}: {key}")

    for py in sorted(SRC.rglob("*.py")):
        if "__pycache__" in py.parts or "_kernels" in py.parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                name = (
                    fn.id
                    if isinstance(fn, ast.Name)
                    else (fn.attr if isinstance(fn, ast.Attribute) else "")
                )
                if (
                    name in ("t", "t_in")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    need(node.args[0].value, f"{py.name}:{node.lineno}")
            if (
                isinstance(node, ast.keyword)
                and node.arg == "msg_key"
                and isinstance(node.value, ast.Constant)
            ):
                need(node.value.value + ".message", f"{py.name}:{node.lineno}")

    static = SRC / "web" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    for m in re.finditer(r'data-i18n(?:-title|-placeholder)?="([^"]+)"', html):
        need(m.group(1), "index.html")
    for js in sorted(static.glob("*.js")):
        text = js.read_text(encoding="utf-8")
        for m in re.finditer(r"""NF\.t\(\s*['"]([^'"]+)['"]""", text):
            key = m.group(1)
            if key.endswith("."):
                continue  # dynamic family prefix (e.g. 'ui.state.' + st); covered below
            need(key, js.name)

    # dynamic key families must cover the machine enums they render
    for st in (
        "queued",
        "running",
        "canceling",
        "succeeded",
        "partial_failed",
        "failed",
        "canceled",
    ):
        need(f"ui.state.{st}", "ui.state family")
    for kind in ("fact", "der", "est", "asm", "gap"):
        need(f"ui.src.{kind}", "ui.src family")
    for role in ("core", "slab", "ignore"):
        need(f"ui.role.{role}", "ui.role family")

    assert not missing, "dangling i18n keys:\n" + "\n".join(missing)


# ---------------------------------------------------------------- 4. isolation
def test_bcp47_normalization_and_fallback():
    assert i18n.normalize_locale("zh_CN.UTF-8") == "zh-CN"
    assert i18n.normalize_locale("zh-Hans-CN") == "zh-CN"
    assert i18n.normalize_locale("zh") == "zh-CN"
    assert i18n.normalize_locale("en_US.UTF-8") == "en"
    assert i18n.normalize_locale("en-GB") == "en"
    assert i18n.normalize_locale("fr-FR") == "en"
    assert i18n.normalize_locale("C") == "en"
    assert i18n.normalize_locale("") == "en"
    assert i18n.normalize_locale(None) == "en"
    assert i18n.locale_from_accept_language("zh-CN,zh;q=0.9,en;q=0.8") == "zh-CN"
    assert i18n.locale_from_accept_language("fr,de;q=0.9,en;q=0.8") == "en"
    assert i18n.locale_from_accept_language("en;q=0.2,zh;q=0.9") == "zh-CN"
    assert i18n.locale_from_accept_language(None) == "en"


def test_concurrent_locale_isolation():
    async def worker(code):
        with i18n.use_locale(code):
            await asyncio.sleep(0.005)
            return i18n.get_locale(), i18n.t("cli.validate.ok")

    async def run():
        codes = ["en", "zh-CN"] * 6
        return codes, await asyncio.gather(*(worker(c) for c in codes))

    codes, out = asyncio.run(run())
    for code, (loc, msg) in zip(codes, out):
        assert loc == code
        assert bool(CJK.search(msg)) == (code == "zh-CN"), (code, msg)


def test_error_machine_contract_invariant_across_locales():
    e = errors.file_missing("/nope/spec.json", "spec file")
    with i18n.use_locale("en"):
        d_en = e.to_dict()
    with i18n.use_locale("zh-CN"):
        d_zh = e.to_dict()
    for k in ("code", "category", "field", "actual", "expected"):
        assert d_en[k] == d_zh[k], k
    assert d_en["code"] == "E1001" and d_en["category"] == "input"
    assert d_en["message"] != d_zh["message"]
    assert d_en["hint"] != d_zh["hint"]
    assert d_zh["suggested_fix"] == d_zh["hint"]
    assert CJK.search(d_zh["message"]) and CJK.search(d_zh["hint"])
    assert not CJK.search(d_en["message"])


# ---------------------------------------------------------------- 5. zero CJK
def test_no_unkeyed_user_facing_error_literals():
    """R6: every user-facing LfdtdError / bad_request / HTTPException literal in
    the CLI / server / client / matfit / materials surface carries a
    msg_key so zh-CN mode never leaks raw English messages."""
    targets = (
        list((SRC / "cli").rglob("*.py"))
        + list((SRC / "server").rglob("*.py"))
        + list((SRC / "client").rglob("*.py"))
        + [
            SRC / "model" / "matfit.py",
            SRC / "materials.py",
            SRC / "engine" / "executor.py",
            SRC / "engine" / "runner.py",
        ]
    )

    def _is_literal(n):
        return (isinstance(n, ast.Constant) and isinstance(n.value, str)) or isinstance(
            n, ast.JoinedStr
        )

    bad = []
    for py in sorted(targets):
        if "__pycache__" in py.parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = (
                fn.id
                if isinstance(fn, ast.Name)
                else (fn.attr if isinstance(fn, ast.Attribute) else "")
            )
            if name not in ("LfdtdError", "bad_request", "conflict", "HTTPException"):
                continue
            if any(k.arg == "msg_key" for k in node.keywords):
                continue
            msg = None
            if name == "LfdtdError":
                if len(node.args) > 1:
                    msg = node.args[1]
                else:
                    msg = next((k.value for k in node.keywords if k.arg == "message"), None)
            elif name in ("bad_request", "conflict"):
                msg = node.args[0] if node.args else None
            else:
                msg = next((k.value for k in node.keywords if k.arg == "detail"), None)
            if msg is not None and _is_literal(msg):
                bad.append(f"{py.relative_to(SRC)}:{node.lineno} {name}")
    assert not bad, "unkeyed user-facing error literals:\n" + "\n".join(bad)


def test_zero_hardcoded_cjk_outside_locale_packs_and_kernels():
    bad = []
    for f in sorted(SRC.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        if f.suffix in (".pyc", ".png", ".npz", ".gds", ".nbc", ".nbi"):
            continue
        rel = f.relative_to(SRC).as_posix()
        if rel.startswith("i18n/locales/") or rel.startswith("engine/_kernels/"):
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), 1):
            if CJK.search(line):
                bad.append(f"{rel}:{idx}: {line.strip()[:80]}")
    assert not bad, "hardcoded CJK outside i18n/locales & _kernels:\n" + "\n".join(bad[:30])


# ---------------------------------------------------------------- drop-in locale
@pytest.fixture()
def isolated_locales(tmp_path, monkeypatch):
    """Point discovery at a tmp copy of the real packs (never writes the package)."""
    loc = tmp_path / "locales"
    loc.mkdir()
    for code in ("en", "zh-CN"):
        (loc / f"{code}.json").write_bytes((LOCALES / f"{code}.json").read_bytes())
    monkeypatch.setattr(i18n, "_locales_dir", lambda: loc)
    i18n._cache.clear()
    yield loc
    i18n._cache.clear()


def test_dropin_third_locale_needs_zero_code_changes(isolated_locales, tmp_path):
    loc = isolated_locales
    (loc / "ja.json").write_text(
        json.dumps(
            {
                "_meta": {"code": "ja", "label": "日本語", "direction": "ltr"},
                "err.E1001.message": "{what}が存在しません：{path}",
                "cli.validate.ok": "spec は有効です",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    codes = [x["code"] for x in i18n.available_locales()]
    assert "ja" in codes
    assert i18n.normalize_locale("ja-JP") == "ja"
    with i18n.use_locale("ja"):
        assert i18n.t("cli.validate.ok") == "spec は有効です"
        assert i18n.t("val.domain_order") == i18n.t_in("val.domain_order", "en")  # en fallback
    bundle = i18n.web_bundle("ja")
    assert bundle["locale"] == "ja" and bundle["fallback"] == "en"
    assert bundle["messages"]["err.E1001.message"] == "{what}が存在しません：{path}"
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from lightening_fdtd.server.app import create_app

    app = create_app(root=str(tmp_path / "srv"), token="t")
    with TestClient(app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer t"}) as c:
        d = c.get("/v1/capabilities").json()
        assert "ja" in {x["code"] for x in d["locales"]}
        b = c.get("/v1/i18n/ja").json()
        assert b["locale"] == "ja"
        assert "ja" in {x["code"] for x in b["locales"]}


def test_malformed_dropin_packs_excluded_with_warning(isolated_locales):
    loc = isolated_locales
    (loc / "badjson.json").write_text("{not json", encoding="utf-8")
    (loc / "notdict.json").write_text("[1, 2]", encoding="utf-8")
    (loc / "badmeta.json").write_text(json.dumps({"_meta": "nope"}), encoding="utf-8")
    (loc / "mismatch.json").write_text(
        json.dumps({"_meta": {"code": "other", "label": "x"}}), encoding="utf-8"
    )
    with pytest.warns(UserWarning, match="malformed locale pack"):
        codes = {x["code"] for x in i18n.available_locales()}
    assert codes == {"en", "zh-CN"}
    # t() truly never raises, even when explicitly pointed at a broken pack
    assert i18n.t_in("cli.validate.ok", "badjson") == i18n.t_in("cli.validate.ok", "en")
    assert i18n.normalize_locale("mismatch") == "en"
    with i18n.use_locale("en"):
        assert i18n.t("cli.validate.ok") == "spec valid"


# ---------------------------------------------------------------- internal tags
def test_no_internal_review_tags_in_user_facing_text():
    pat = re.compile(r"\(T1=A\)|\(T2=A\)|Phase 0 Oracle|fe_default_fast1|pure_kernel_default_fast1")
    bad = []
    for f in sorted(SRC.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        if f.suffix in (".pyc", ".png", ".npz", ".gds", ".nbc", ".nbi"):
            continue
        rel = f.relative_to(SRC).as_posix()
        if rel.startswith("engine/_kernels/"):
            continue
        for idx, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if pat.search(line):
                bad.append(f"{rel}:{idx}")
    assert not bad, "internal review tags in user-facing text:\n" + "\n".join(bad)


# ---------------------------------------------------------------- badges
def test_badge_dual_layer_persistence_and_localization():
    from lightening_fdtd.analysis import results as R

    kw = dict(box_net_rel=[1e-4], ports={"p1": {"neff_im": [1e-5]}}, decay_ratio=1e-4)
    with i18n.use_locale("zh-CN"):
        b_zh_ctx = R.compute(20, 3.48, 0.6667, **kw)
    with i18n.use_locale("en"):
        b_en_ctx = R.compute(20, 3.48, 0.6667, **kw)
    # on-disk form is byte-identical regardless of the compute node locale
    assert json.dumps(b_zh_ctx, sort_keys=True) == json.dumps(b_en_ctx, sort_keys=True)
    b = b_en_ctx
    for name in ("phase", "energy", "mode", "decay"):
        assert b[name]["reason_code"] and isinstance(b[name]["params"], dict)
        assert not CJK.search(b[name]["why"]), name
    assert b["phase"]["reason_code"] == "badge.phase.yee_dispersion"
    zh = R.localize_badges(b, "zh-CN")
    en = R.localize_badges(b, "en")
    for name in ("phase", "energy", "mode", "decay"):
        assert zh[name]["grade"] == b[name]["grade"]
        assert zh[name]["value"] == b[name]["value"]
        assert CJK.search(zh[name]["why"]), name
        assert en[name]["why"] == b[name]["why"]
    assert zh["overall"] == b["overall"]
    # legacy badges without reason_code keep their stored why
    legacy = {"phase": {"value": 0.1, "grade": "WARN", "why": "legacy text"}}
    assert R.localize_badges(legacy, "zh-CN")["phase"]["why"] == "legacy text"


def test_badge_shutoff_and_growing_reason_codes():
    from lightening_fdtd.analysis import results as R

    b = R.compute(
        20,
        3.48,
        0.6667,
        decay_ratio=0.05,
        shutoff={"stopped": True, "ratio": 1e-9, "threshold": 1e-8},
    )
    assert b["decay"]["grade"] == "PASS"
    assert b["decay"]["reason_code"] == "badge.decay.shutoff"
    g = R.compute(20, 3.48, 0.6667, decay_ratio=0.05, growing={"t": 120.0, "cur": 3.0, "ref": 1.0})
    assert g["decay"]["grade"] == "FAIL"
    assert g["decay"]["reason_code"] == "badge.decay.growing"
    assert CJK.search(R.localize_badges(g, "zh-CN")["decay"]["why"])
