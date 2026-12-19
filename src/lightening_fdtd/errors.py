"""Structured error contract for Lightening FDTD.

Every user-facing failure carries ``code / category / message / field /
suggested_fix`` and renders to a dict via :meth:`LfdtdError.to_dict`. Error codes
are segmented by stage:

    E1xxx input files   E2xxx geometry    E3xxx mesh / port placement
    E4xxx materials     E5xxx port window / validation
    E6xxx run / backend E7xxx result / export

Machine contracts (``code``, ``category``, ``field``, ``actual``, ``expected``,
exit codes) are locale-invariant. Human text (``message``, ``hint``,
``suggested_fix``) renders dynamically in the active i18n locale when the error
carries a ``msg_key``; plain-message errors stay verbatim.
"""

from __future__ import annotations

from .i18n import t

_CATEGORY = {
    "E1": "input",
    "E2": "geometry",
    "E3": "mesh",
    "E4": "material",
    "E5": "validation",
    "E6": "runtime",
    "E7": "result",
    "E8": "remote",
    "E9": "request",
}


class LfdtdError(Exception):
    """A user-readable failure with a code, a plain message and a next step.

    ``msg_key`` is an i18n catalog key base (``<key>.message`` / ``<key>.hint``);
    when set, ``message`` / ``hint`` render in the active locale with ``params``.
    The literal ``message`` / ``hint`` arguments remain the canonical English
    fallback for catalogs missing the key.
    """

    def __init__(
        self,
        code: str,
        message: str,
        hint: str | None = None,
        where: str | None = None,
        field: str | None = None,
        actual=None,
        expected=None,
        msg_key: str | None = None,
        params: dict | None = None,
    ):
        self.code = code
        self._message = message
        self._hint = hint
        self.msg_key = msg_key
        self.params = params or {}
        self.where = where
        self.field = field or where
        self.category = _CATEGORY.get(code[:2], "internal")
        self.actual = actual
        self.expected = expected
        super().__init__(message)

    @property
    def message(self) -> str:
        if self.msg_key:
            return t(f"{self.msg_key}.message", **self.params)
        return self._message

    @property
    def hint(self) -> str | None:
        if self.msg_key:
            rendered = t(f"{self.msg_key}.hint", **self.params)
            if rendered != f"{self.msg_key}.hint":
                return rendered
        return self._hint

    @property
    def suggested_fix(self) -> str | None:
        return self.hint

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "category": self.category,
            "message": self.message,
            "field": self.field,
            "actual": self.actual,
            "expected": self.expected,
            "hint": self.hint,
            "suggested_fix": self.suggested_fix,
        }

    def render(self) -> str:
        loc = f" [{self.where}]" if self.where else ""
        out = f"{self.code}{loc} {self.message}"
        if self.hint:
            out += f"\n  suggested fix: {self.hint}"
        return out


# ---- input files -----------------------------------------------------------
def file_missing(path: str, what: str = "file") -> LfdtdError:
    return LfdtdError(
        "E1001",
        f"{what} does not exist: {path}",
        hint="Check the path; relative paths resolve against the spec file directory.",
        msg_key="err.E1001",
        params={"what": what, "path": path},
    )


def json_bad(path: str, exc: Exception) -> LfdtdError:
    return LfdtdError(
        "E1002",
        f"JSON parse failed: {path} ({exc})",
        hint='JSON does not allow comments; put notes in a "_note" field.',
        msg_key="err.E1002",
        params={"path": path, "error": str(exc)},
    )


def schema_bad(problems: list[str]) -> LfdtdError:
    body = "\n".join(f"  - {p}" for p in problems)
    return LfdtdError(
        "E1003",
        f"invalid spec, {len(problems)} problem(s):\n{body}",
        hint="Fix each item; see docs/schema.md for the full field table.",
        msg_key="err.E1003",
        params={"count": len(problems), "problems": body},
    )


def env_unknown(name: str, hint: str) -> LfdtdError:
    return LfdtdError(
        "E1007",
        f"unknown environment variable {name}",
        hint=hint,
        field=name,
        msg_key="err.E1007",
        params={"name": name, "hint": hint},
    )


def sha_mismatch(what: str, path: str, want: str, got: str) -> LfdtdError:
    return LfdtdError(
        "E1004",
        f"{what} sha256 mismatch: {path}\n  recorded {want}\n  actual   {got}",
        hint="Confirm the file was not modified, or update the sha256 in the spec.",
        msg_key="err.E1004",
        params={"what": what, "path": path, "want": want, "got": got},
    )


def gds_unit(path: str, unit: float, want: float) -> LfdtdError:
    return LfdtdError(
        "E1005",
        f"GDS unit mismatch: {path} uses {unit:g}, spec requires {want:g}",
        hint=f"Set layout.unit to {unit:g}, or re-export with matching settings.",
        msg_key="err.E1005",
        params={"path": path, "unit": f"{unit:g}", "want": f"{want:g}"},
    )


def layer_empty(layer: int, datatype: int) -> LfdtdError:
    return LfdtdError(
        "E2001",
        f"layer {layer}/{datatype} is empty in the layout",
        hint="Check stack.layers[].layer/datatype against the actual GDS layer numbers.",
        msg_key="err.E2001",
        params={"layer": layer, "datatype": datatype},
    )


def ppu_xforms_invalid(bad: list[str], raw: str) -> LfdtdError:
    """Reject unknown / wrong-physics diag_* names in KernelConfig.ppu_xforms (E2001)."""
    diag = [b for b in bad if b.startswith("diag_")]
    if diag:
        message = f"ppu_xforms rejects wrong-physics diagnostic transform(s): {', '.join(diag)}"
    else:
        message = f"ppu_xforms has unknown transform(s): {', '.join(bad)}"
    return LfdtdError(
        "E2001",
        message,
        hint=(
            "Use 'auto', 'off', or a comma-separated subset of the bitwise-exact transforms "
            "ctfold,zpack,tmfix,pqpack,ctdedup,qtarith,i32idx,foldpre. "
            "diag_* names compute incorrect physics (timing only) and are forbidden."
        ),
        field="kernel.ppu_xforms",
        actual=raw,
        msg_key="err.E2001.ppu_xforms",
        params={"bad": ", ".join(bad)},
    )


# ---- geometry --------------------------------------------------------------
def z_overlap(a: str, b: str, z0: float, z1: float) -> LfdtdError:
    return LfdtdError(
        "E2002",
        f'stack "{a}" and "{b}" overlap in z: [{z0:g}, {z1:g}]',
        hint="Use non-overlapping z intervals, or merge into a single layer.",
        msg_key="err.E2002",
        params={"a": a, "b": b, "z0": f"{z0:g}", "z1": f"{z1:g}"},
    )


def hole_found(n: int) -> LfdtdError:
    return LfdtdError(
        "E2003",
        f"layout has {n} polygon(s) with holes (inner rings)",
        hint="Hole-free geometry only; fill holes or split into hole-free polygons.",
        msg_key="err.E2003",
        params={"n": n},
    )


# ---- mesh ------------------------------------------------------------------
def mesh_not_integer(axis: str, lo: float, hi: float, h: float) -> LfdtdError:
    return LfdtdError(
        "E3001",
        f"{axis} span [{lo:g}, {hi:g}] is not an integer multiple of step {h:g}"
        f" ({(hi - lo) / h:.6f} cells)",
        hint="Adjust domain bounds to an integer multiple, or pick a legal res.",
        msg_key="err.E3001",
        params={
            "axis": axis,
            "lo": f"{lo:g}",
            "hi": f"{hi:g}",
            "h": f"{h:g}",
            "cells": f"{(hi - lo) / h:.6f}",
        },
    )


def port_off_grid(pid: str, axis: str, pos: float, near: float) -> LfdtdError:
    return LfdtdError(
        "E3002",
        f"port {pid} position {pos:g} is not on the {axis} grid line"
        f" (nearest {near:.6f}, diff {near - pos:+.3e})",
        hint="Move pos to the nearest grid line, or adjust domain/res.",
        msg_key="err.E3002",
        params={
            "pid": pid,
            "axis": axis,
            "pos": f"{pos:g}",
            "near": f"{near:.6f}",
            "diff": f"{near - pos:+.3e}",
        },
    )


def port_step_mismatch(pid: str, axis: str, lo: float, hi: float) -> LfdtdError:
    return LfdtdError(
        "E3003",
        f"port {pid} has unequal {axis} steps on its two sides ({lo:.17g} vs {hi:.17g})",
        hint="Ports must sit on a locally symmetric mesh (plane_data requires da[k-1]==da[k]).",
        msg_key="err.E3003",
        params={"pid": pid, "axis": axis, "lo": f"{lo:.17g}", "hi": f"{hi:.17g}"},
    )


def res_illegal(res: float, legal: list[int], reasons: dict[int, str]) -> LfdtdError:
    good = ", ".join(str(r) for r in legal) if legal else "(none)"
    why = "\n".join(f"  res={r}: {reasons[r]}" for r in sorted(reasons)) if reasons else ""
    return LfdtdError(
        "E3004",
        f"mesh.res={res:g} is geometrically illegal. Legal res: {good}"
        + (f"\n  reasons:\n{why}" if why else ""),
        hint="res is constrained: domain spans must be integer multiples of 1/res and ports on grid lines.",
        msg_key="err.E3004",
        params={"res": f"{res:g}", "legal": good, "reasons": f"\n  reasons:\n{why}" if why else ""},
    )


# ---- materials -------------------------------------------------------------
def material_unknown(entry: str, source: str) -> LfdtdError:
    return LfdtdError(
        "E4001",
        f'material "{entry}" not found in {source}',
        hint="List the builtin library, or point materials.fit_file at your own JSON.",
        msg_key="err.E4001",
        params={"entry": entry, "source": source},
    )


def fit_key_missing(entry: str, fit: str, keys: list[str]) -> LfdtdError:
    return LfdtdError(
        "E4002",
        f'material "{entry}" has no fit="{fit}" (available: {", ".join(keys)})',
        hint="fit is a key in the fit file, not a physical stage.",
        msg_key="err.E4002",
        params={"entry": entry, "fit": fit, "keys": ", ".join(keys)},
    )


# ---- port window -----------------------------------------------------------
def window_into_pml(
    pid: str, axis: str, lo: float, hi: float, lim: tuple[float, float]
) -> LfdtdError:
    return LfdtdError(
        "E5001",
        f"port {pid} window extends into PML along {axis}: "
        f"[{lo:g}, {hi:g}], inner region is [{lim[0]:g}, {lim[1]:g}]",
        hint="Shrink the window or enlarge the domain.",
        msg_key="err.E5001",
        params={
            "pid": pid,
            "axis": axis,
            "lo": f"{lo:g}",
            "hi": f"{hi:g}",
            "lim_lo": f"{lim[0]:g}",
            "lim_hi": f"{lim[1]:g}",
        },
    )


def port_in_pml(pid: str, pos: float, lim: tuple[float, float]) -> LfdtdError:
    return LfdtdError(
        "E5002",
        f"port {pid} sits in PML: position {pos:g}, inner region [{lim[0]:g}, {lim[1]:g}]",
        hint="Ports must be in the inner region (inside PML).",
        msg_key="err.E5002",
        params={"pid": pid, "pos": f"{pos:g}", "lim_lo": f"{lim[0]:g}", "lim_hi": f"{lim[1]:g}"},
    )


def source_in_pml(pid: str, pos: float, lim: tuple[float, float]) -> LfdtdError:
    what = t("err.E5003.what_gaussian") if pid == "gaussian" else t("err.E5003.what_port", pid=pid)
    return LfdtdError(
        "E5003",
        f"{what} sits in PML or on a boundary node: position {pos:g}, "
        f"allowed range ({lim[0]:g}, {lim[1]:g})",
        hint="Move the source into the inner region; TF/SF planes need 1 <= k <= N-1.",
        msg_key="err.E5003.in_pml",
        params={"what": what, "pos": f"{pos:g}", "lim_lo": f"{lim[0]:g}", "lim_hi": f"{lim[1]:g}"},
    )


def source_too_close(pid: str, dist: float, need: float) -> LfdtdError:
    return LfdtdError(
        "E5003",
        f"source plane is only {dist:.3g} um from nearest port {pid}, needs >= {need:.3g} um",
        hint="Increase source.offset or move the port.",
        msg_key="err.E5003.too_close",
        params={"pid": pid, "dist": f"{dist:.3g}", "need": f"{need:.3g}"},
    )


def slice_not_uniform(pid: str, rel: float, tol: float, span: float) -> LfdtdError:
    return LfdtdError(
        "E5004",
        f"port {pid} cross-section material varies {rel:.2%} within +/-{span:.2g} um "
        f"(limit {tol:.1%})",
        hint="Move the port to a straight, uniform waveguide section.",
        msg_key="err.E5004",
        params={"pid": pid, "rel": f"{rel:.2%}", "span": f"{span:.2g}", "tol": f"{tol:.1%}"},
    )


def multi_mode(pid: str, n: int, neffs: list[float]) -> LfdtdError:
    return LfdtdError(
        "E5005",
        f"port {pid} cross-section supports >= {n} guided modes "
        f"(neff~{', '.join(f'{x:.3f}' for x in neffs)}), but a port computes one",
        hint="Select the mode via pol/mode; write two ports to inject TE0+TE1.",
        msg_key="err.E5005",
        params={"pid": pid, "n": n, "neffs": ", ".join(f"{x:.3f}" for x in neffs)},
    )


# ---- run -------------------------------------------------------------------
def backend_unavailable(backend: str, detail: str) -> LfdtdError:
    return LfdtdError(
        "E6003",
        f'backend "{backend}" unavailable: {detail}',
        hint='Run doctor to inspect the environment; use backend="cpu" without a GPU.',
        msg_key="err.E6003",
        params={"backend": backend, "detail": detail},
    )


def gpu_attach_failed(detail: str) -> LfdtdError:
    """Fail-fast GPU C++ backend init failure (CUDA / NVRTC / OOM / persistent kernel).

    Never silently degrades to the numba backend; the hint lists the concrete
    escape hatches and the explicit opt-in fallback.
    """
    return LfdtdError(
        "E6003",
        f"GPU C++ backend initialization failed: {detail}",
        hint="Try --kernel tpersist=false (persistent-kernel init), "
        "--kernel precision=float32 or --precision float32 (VRAM/OOM), "
        "or explicitly --kernel gpu_backend=numba; run lfdtd doctor to inspect CUDA.",
        msg_key="err.E6003.gpu_attach",
        params={"detail": detail},
    )


def gpu_copy_failed(detail: str) -> LfdtdError:
    """Fail-fast GPU device->host copy/sync failure mid-run.

    Never falls back to stale host arrays (which could fabricate decay_ratio=0
    or corrupt shutoff decisions).
    """
    return LfdtdError(
        "E6003",
        f"GPU device-to-host copy failed: {detail}",
        hint="The CUDA context or device memory is unusable (context loss / OOM / ECC error); "
        "check nvidia-smi and dmesg, then re-run. Results computed before the failure are not trustworthy.",
        msg_key="err.E6003.gpu_copy",
        params={"detail": detail},
    )


def diverged(step: int, t: float, what: str) -> LfdtdError:
    return LfdtdError(
        "E6001",
        f"field diverged at t={t:g} (step {step}): {what}",
        hint="Common causes: unstable material poles at dt, mesh too coarse, or abnormal source amplitude.",
        msg_key="err.E6001",
        params={"step": step, "t": f"{t:g}", "what": what},
    )


def not_decayed(ratio: float, t_after: float) -> LfdtdError:
    return LfdtdError(
        "E6002",
        f"field still at {ratio:.1%} of peak after run (t_after={t_after:g})",
        hint="Increase numerics.t_after, or pass --allow-unconverged to accept it.",
        msg_key="err.E6002",
        params={"ratio": f"{ratio:.1%}", "t_after": f"{t_after:g}"},
    )


def run_dir_removed(path: str) -> LfdtdError:
    return LfdtdError(
        "E6004",
        f"run directory was removed during the run: {path}",
        hint="Use a distinct output directory per concurrent run.",
        msg_key="err.E6004",
        params={"path": path},
    )


# ---- result ----------------------------------------------------------------
def result_bad(path: str, why: str) -> LfdtdError:
    return LfdtdError(
        "E7001",
        f"result file unusable: {path} ({why})",
        hint="Results must be produced by this program; re-run if hand-edited.",
        msg_key="err.E7001",
        params={"path": path, "why": why},
    )


# ---- auth / request (server layer) -----------------------------------------
def unauthorized(detail: str = "missing or invalid bearer token") -> LfdtdError:
    return LfdtdError(
        "E8001",
        f"unauthorized: {detail}",
        hint="Send Authorization: Bearer <token>; the token is printed by `lfdtd serve` "
        "or read from --token-file.",
        msg_key="err.E8001",
        params={"detail": detail},
    )


def forbidden(detail: str) -> LfdtdError:
    return LfdtdError(
        "E8002",
        f"forbidden: {detail}",
        hint="Only the configured Host/Origin allowlist may call this server.",
        msg_key="err.E8002",
        params={"detail": detail},
    )


def not_found(what: str) -> LfdtdError:
    return LfdtdError(
        "E9002",
        f"{what} not found",
        hint="Check the id; it may have been deleted or never existed.",
        msg_key="err.E9002",
        params={"what": what},
    )


def bad_request(
    message: str,
    field: str | None = None,
    hint: str | None = None,
    actual=None,
    expected=None,
    msg_key: str | None = None,
    params: dict | None = None,
) -> LfdtdError:
    return LfdtdError(
        "E9001",
        message,
        hint=hint,
        field=field,
        actual=actual,
        expected=expected,
        msg_key=msg_key,
        params=params,
    )


def conflict(
    message: str,
    hint: str | None = None,
    msg_key: str | None = None,
    params: dict | None = None,
) -> LfdtdError:
    return LfdtdError("E9003", message, hint=hint, msg_key=msg_key, params=params)


def payload_too_large(limit_bytes: int) -> LfdtdError:
    mb = limit_bytes // (1024 * 1024)
    return LfdtdError(
        "E9004",
        f"upload exceeds the {mb} MB limit",
        hint="Split the layout or reduce polygon count before uploading.",
        msg_key="err.E9004",
        params={"limit_mb": mb},
    )


def remote_unreachable(url: str, detail: str) -> LfdtdError:
    return LfdtdError(
        "E8003",
        f"cannot reach server {url}: {detail}",
        hint="Check the URL and that `lfdtd serve` is running; for non-loopback use an SSH tunnel.",
        msg_key="err.E8003",
        params={"url": url, "detail": detail},
    )


def remote_not_found(what: str) -> LfdtdError:
    return LfdtdError(
        "E8004",
        f"{what} not found on the server",
        hint="The id may have been deleted; list jobs with `lfdtd jobs list --server <url>`.",
        msg_key="err.E8004",
        params={"what": what},
    )


# ---- deterministic CLI exit codes ------------------------------------------
def exit_code(code: str) -> int:
    """Map a structured error code to the deterministic CLI exit code.

    0 success / 2 config|physics|material / 3 environment|optional-dep /
    4 runtime divergence|unconverged|partial / 5 remote auth|network|missing /
    6 wait timeout / 130 interrupt / 1 internal bug.
    """
    if code in ("E6001", "E6002"):
        return 4
    if code == "E6003":
        return 3
    if code == "E6999":
        return 1
    if code.startswith("E8"):
        return 5
    if code.startswith(("E1", "E2", "E3", "E4", "E5", "E7", "E9")):
        return 2
    if code.startswith("E6"):
        return 4
    return 1
