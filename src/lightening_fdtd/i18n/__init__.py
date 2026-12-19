"""Native lightweight i18n foundation (stdlib only: json + importlib.resources + contextvars).

Foundation layer: importable from every other layer, zero business dependencies.
Locale catalogs are flat dot-namespaced JSON files under ``locales/``; dropping a
new ``<code>.json`` file there registers a new language with zero code changes
(``available_locales()``, ``GET /v1/capabilities`` and the Web language selector
pick it up automatically).

The active locale lives in a ``contextvars.ContextVar`` so concurrent server
requests / async tasks never cross-talk. Machine contracts (error codes,
categories, fields, exit codes, badge grades) are locale-invariant; only
human-readable text is rendered through :func:`t`.
"""

from __future__ import annotations

import contextvars
import json
import os
import warnings
from contextlib import contextmanager
from importlib import resources

REFERENCE_LOCALE = "en"

_locale_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "lfdtd_locale", default=None
)
_cache: dict[str, tuple[float | None, dict]] = {}
_warned: set[str] = set()


def _locales_dir():
    return resources.files("lightening_fdtd.i18n").joinpath("locales")


def _load(code: str) -> dict:
    path = _locales_dir().joinpath(f"{code}.json")
    try:
        mtime = os.stat(str(path)).st_mtime
    except OSError:
        mtime = None
    hit = _cache.get(code)
    if hit is not None and hit[0] == mtime and mtime is not None:
        return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    _cache[code] = (mtime, data)
    return data


def _pack_problem(code: str, data: dict) -> str | None:
    """Shape check for a drop-in pack: None when loadable, else a reason."""
    if not data:
        return "missing or invalid JSON (top level must be an object)"
    meta = data.get("_meta")
    if not isinstance(meta, dict):
        return '"_meta" must be an object'
    if meta.get("code", code) != code:
        return f'"_meta.code" ({meta.get("code")!r}) does not match the file name ({code!r})'
    return None


def available_locales() -> list[dict]:
    """Installed locale packs (drop-in discovery): [{code, label, direction}].

    Malformed packs are excluded with a one-time warning naming the file, so the
    listed locales are exactly the loadable ones and :func:`t` never raises.
    """
    out = []
    for f in _locales_dir().iterdir():
        if not f.name.endswith(".json"):
            continue
        code = f.name[:-5]
        data = _load(code)
        problem = _pack_problem(code, data)
        if problem:
            if f.name not in _warned:
                _warned.add(f.name)
                warnings.warn(
                    f"i18n: ignoring malformed locale pack {f.name}: {problem}", stacklevel=2
                )
            continue
        meta = data["_meta"]
        out.append(
            {
                "code": meta.get("code", code),
                "label": meta.get("label", code),
                "direction": meta.get("direction", "ltr"),
            }
        )
    out.sort(key=lambda x: (x["code"] != REFERENCE_LOCALE, x["code"]))
    return out


def _installed() -> dict[str, str]:
    return {x["code"].lower(): x["code"] for x in available_locales()}


def _match_installed(tag: str) -> str | None:
    """Best installed match for one BCP-47-ish tag, or None."""
    s = tag.strip().replace("_", "-").split(".", 1)[0].split("@", 1)[0].lower()
    if not s or s in ("c", "posix"):
        return None
    parts = s.split("-")
    installed = _installed()
    for i in range(len(parts), 0, -1):
        cand = "-".join(parts[:i])
        if cand in installed:
            return installed[cand]
    lang = parts[0]
    if lang == "zh":
        # Traditional-Chinese tags fall back to the reference locale unless a
        # matching pack is installed; other zh variants map to Simplified.
        if any(p in ("hant", "tw", "hk", "mo") for p in parts[1:]):
            return None
        for code in installed.values():
            if code.lower().startswith("zh"):
                return code
    return None


def normalize_locale(raw: str | None) -> str:
    """BCP-47 normalization with smooth fallback to ``en`` (never raises).

    ``zh_CN.UTF-8`` / ``zh-Hans-CN`` / ``zh`` -> ``zh-CN``;
    ``en_US.UTF-8`` / ``en-GB`` -> ``en``; unknown codes -> ``en``.
    """
    if not raw:
        return REFERENCE_LOCALE
    return _match_installed(str(raw)) or REFERENCE_LOCALE


def parse_accept_language(header: str | None) -> list[str]:
    """Tags of an Accept-Language header sorted by descending q value."""
    out: list[tuple[float, int, str]] = []
    for idx, item in enumerate((header or "").split(",")):
        bits = item.strip().split(";")
        tag = bits[0].strip()
        q = 1.0
        for b in bits[1:]:
            b = b.strip()
            if b.startswith("q="):
                try:
                    q = float(b[2:])
                except ValueError:
                    q = 0.0
        if tag and tag != "*":
            out.append((-q, idx, tag))
    out.sort()
    return [t for _, _, t in out]


def locale_from_accept_language(header: str | None) -> str:
    for tag in parse_accept_language(header):
        hit = _match_installed(tag)
        if hit:
            return hit
    return REFERENCE_LOCALE


def get_locale() -> str:
    """Active locale: ContextVar > LFDTD_LANG > LC_ALL / LANG > en."""
    v = _locale_var.get()
    if v:
        return v
    for var in ("LFDTD_LANG", "LC_ALL", "LANG"):
        raw = os.environ.get(var)
        if raw:
            return normalize_locale(raw)
    return REFERENCE_LOCALE


def set_locale(code: str | None):
    """Bind the active locale for the current context; returns the reset token."""
    return _locale_var.set(normalize_locale(code) if code else None)


def reset_locale(token) -> None:
    _locale_var.reset(token)


@contextmanager
def use_locale(code: str | None):
    """Scoped locale binding: ``with use_locale('zh-CN'): ...``."""
    token = set_locale(code)
    try:
        yield
    finally:
        _locale_var.reset(token)


def _format(template: str, params: dict) -> str:
    if not params:
        return template
    try:
        return template.format(**params)
    except (KeyError, IndexError, ValueError):
        return template


def t_in(key: str, locale: str, **params) -> str:
    """Render ``key`` in an explicit locale (canonical on-disk text uses 'en')."""
    code = normalize_locale(locale)
    template = _load(code).get(key)
    if template is None and code != REFERENCE_LOCALE:
        template = _load(REFERENCE_LOCALE).get(key)
    if template is None:
        return key
    return _format(str(template), params)


def t(key: str, **params) -> str:
    """Render ``key`` in the active locale (fallback: en, then the key itself)."""
    return t_in(key, get_locale(), **params)


def web_bundle(locale: str | None) -> dict:
    """Frontend message subset: {locale, fallback, messages} merged over en."""
    code = normalize_locale(locale)
    prefixes = ("ui.", "badge.", "err.", "res.", "metric.", "cli.")

    def subset(cat: dict) -> dict:
        return {k: v for k, v in cat.items() if k.startswith(prefixes)}

    messages = subset(_load(REFERENCE_LOCALE))
    if code != REFERENCE_LOCALE:
        messages.update(subset(_load(code)))
    meta = _load(code).get("_meta") or _load(REFERENCE_LOCALE).get("_meta") or {}
    messages["_meta"] = meta
    return {"locale": code, "fallback": REFERENCE_LOCALE, "messages": messages}


__all__ = [
    "REFERENCE_LOCALE",
    "available_locales",
    "normalize_locale",
    "parse_accept_language",
    "locale_from_accept_language",
    "get_locale",
    "set_locale",
    "reset_locale",
    "use_locale",
    "t",
    "t_in",
    "web_bundle",
]
