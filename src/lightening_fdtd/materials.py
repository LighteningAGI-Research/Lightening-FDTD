"""Material library registration & loading.

The builtin dispersion library (``builtin:palik_v1``) plus external fit JSON files
and inline constant-index / permittivity models. Fail-Closed: a reference to a
missing material entry raises a structured error (exit code 2 at the CLI layer).

Fit file shape::

    {"band_f": [...], "fits": {"MaterialName": {"A": {"eps_inf": ..., "poles": [...]}}}}

``palik_v1`` (fitted Lorentz poles for Si, SiO2 and Si3N4) is the sole shipped
builtin library.
"""

from __future__ import annotations

import hashlib
import json
import os
from importlib import resources

from . import errors
from .i18n import t


def _builtin_dir() -> str:
    return str(resources.files("lightening_fdtd.data").joinpath("builtin"))


BUILTIN_DIR = _builtin_dir()


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_fit_entry(v) -> bool:
    """A selectable fit variant must carry poles/eps_inf; auxiliary diagnostic
    blocks (anything without eps_inf) are data, not fits, and are never
    advertised nor resolvable."""
    return isinstance(v, dict) and "eps_inf" in v


def list_builtin() -> list[dict]:
    out = []
    if not os.path.isdir(BUILTIN_DIR):
        return out
    for name in sorted(os.listdir(BUILTIN_DIR)):
        if not name.endswith(".json") or name == "manifest.json":
            continue
        p = os.path.join(BUILTIN_DIR, name)
        with open(p, encoding="utf-8-sig") as f:
            d = json.load(f)
        out.append(
            {
                "lib": "builtin:" + name[:-5],
                "path": p,
                "sha256": sha256(p),
                "entries": {
                    k: sorted(fk for fk, fv in v.items() if _is_valid_fit_entry(fv))
                    for k, v in d.get("fits", {}).items()
                },
                "band_f": d.get("band_f"),
            }
        )
    return out


def manifest_sha(lib: str) -> str | None:
    p = os.path.join(BUILTIN_DIR, "manifest.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8-sig") as f:
        return json.load(f).get(lib)


def open_library(src: str, root: str, want_sha: str | None = None) -> tuple[dict, str, str]:
    """Return (fits dict, resolved path, sha256)."""
    if src.startswith("builtin:"):
        name = src.split(":", 1)[1]
        # builtin: means a shipped library name only — validate against the known
        # list BEFORE touching the filesystem so a crafted name (path separators,
        # '..') cannot probe or read arbitrary host paths (local CLI and server).
        allowed = {x["lib"].split(":", 1)[1] for x in list_builtin()}
        if name not in allowed:
            raise errors.LfdtdError(
                "E4001",
                f'builtin material library "{name}" not found '
                f"(available: {', '.join(sorted(allowed)) or 'none'})",
                hint="builtin: accepts only a shipped library name; "
                "upload external fit files as assets instead.",
                msg_key="err.E4001.builtin_unknown",
                params={"name": name, "available": ", ".join(sorted(allowed)) or "none"},
            )
        path = os.path.join(BUILTIN_DIR, name + ".json")
        got = sha256(path)
        want = want_sha or manifest_sha(name)
        if want and got != want:
            raise errors.sha_mismatch("builtin material library", path, want, got)
    else:
        path = src if os.path.isabs(src) else os.path.normpath(os.path.join(root, src))
        if not os.path.isfile(path):
            raise errors.file_missing(path, t("noun.fit_file"))
        got = sha256(path)
        if want_sha and got != want_sha:
            raise errors.sha_mismatch("fit file", path, want_sha, got)
    with open(path, encoding="utf-8-sig") as f:
        d = json.load(f)
    if "fits" not in d:
        raise errors.LfdtdError(
            "E4001",
            f'{path} is not a fit file (missing "fits")',
            hint='A fit file looks like {"fits": {"Name": {"A": {"eps_inf": ..., "poles": [...]}}}}.',
            msg_key="err.E4001.not_fit_file",
            params={"path": path},
        )
    return d["fits"], path, got


def resolve(mat, fits: dict, src: str):
    """``Material`` -> (eps_inf, poles)."""
    if mat.model == "const_n":
        return float(mat.value) ** 2, ()
    if mat.model == "const_eps":
        return float(mat.value), ()
    entry = mat.entry
    if entry not in fits:
        raise errors.material_unknown(entry, src)
    keys = [k for k, v in fits[entry].items() if _is_valid_fit_entry(v)]
    if mat.fit not in keys:
        raise errors.fit_key_missing(entry, mat.fit, keys)
    q = fits[entry][mat.fit]
    from .engine._kernels.dispersion import Drude, Lorentz

    poles = tuple(
        Lorentz(z["f0"], z["gamma"], z["sigma"])
        if z["kind"] == "Lorentz"
        else Drude(z["f0"], z["gamma"], z["sigma"])
        for z in q.get("poles", ())
    )
    return float(q["eps_inf"]), poles


def eps_at(fits: dict, mat, f: float, dt: float | None = None) -> complex:
    """Complex eps at frequency f (1/um); uses CD-discretized eps when dt is given."""
    from .engine._kernels import dispersion as D

    eps_inf, poles = resolve(mat, fits, "<memory>")
    v = D.eps_num(eps_inf, poles, f, dt) if dt else D.eps_total(eps_inf, poles, f)
    return complex(v)


def check_point_stability(poles, dt: float, where: str) -> None:
    """Each pole requires omega0*dt < 2 (CD stability condition)."""
    from .engine._kernels import dispersion as D

    for p in poles:
        try:
            D.check_stable(p, dt)
        except ValueError as exc:
            raise errors.LfdtdError(
                "E6004",
                f"{where} pole is unstable at this dt: {exc}",
                hint="Use a different fit key, or increase res (dt shrinks accordingly).",
                msg_key="err.E6004.pole_unstable",
                params={"where": where, "detail": str(exc)},
            ) from exc
