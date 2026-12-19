"""Lightening FDTD CLI: 9 orthogonal Agent-Native verbs + global ``--json``.

Verbs: inspect / scaffold / validate / run / jobs / results / schema /
doctor / serve.
Strict stdout/stderr separation (``--json`` puts only the final JSON on stdout,
all progress on stderr) and deterministic exit codes:
0 success / 2 config|physics|material / 3 environment|optional-dep /
4 runtime divergence|unconverged|partial / 5 remote auth|network|missing /
6 wait timeout / 130 interrupt / 1 internal bug.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import traceback
from collections.abc import Sequence

from .. import __version__, errors


def _eprint(*a):
    print(*a, file=sys.stderr)


def _emit(args, obj, human=None):
    if getattr(args, "json", False):
        print(json.dumps(obj, ensure_ascii=False, default=str))
    elif human:
        for line in human:
            print(line)


def _print_error(args, exc: errors.LfdtdError):
    if getattr(args, "json", False):
        print(json.dumps(exc.to_dict(), ensure_ascii=False, default=str))
    else:
        _eprint(exc.render())


def _server_url(args) -> str | None:
    """Effective service URL: --server wins, else LFDTD_REMOTE_URL.

    Single source of truth for remote/local dispatch: every verb that can target
    a service must classify through this, so a configured env URL never silently
    degrades to a local run.
    """
    return getattr(args, "server", None) or os.environ.get("LFDTD_REMOTE_URL")


def _remote(args):
    from ..client.remote import RemoteClient

    url = _server_url(args)
    if not url:
        raise errors.bad_request(
            "this action needs --server <url> (or LFDTD_REMOTE_URL)",
            hint="Local serverless mode does not manage service jobs; start `lfdtd serve`.",
            msg_key="err.E9001.needs_server",
        )
    tf = getattr(args, "token_file", None) or os.environ.get("LFDTD_REMOTE_TOKEN_FILE")
    return RemoteClient(url, token_file=tf)


def _verbose(args):
    return (lambda *a: _eprint(*a)) if getattr(args, "json", False) else (lambda *a: print(*a))


# ---------------------------------------------------------------- inspect
def cmd_inspect(args):
    from .. import inspect_gds

    d = inspect_gds(args.gds, top=args.top, unit=args.unit)
    lines = [f"GDS {args.gds} (unit {args.unit:g})"]
    for c in d["cells"]:
        lays = ", ".join(f"{x['layer']}/{x['datatype']}" for x in c["layers"])
        lines.append(f"  cell {c['name']}: {c['polygon_count']} polygons, layers {lays}")
    _emit(args, d, lines)
    return 0


# ---------------------------------------------------------------- scaffold
def cmd_scaffold(args):
    from ..config import load_spec

    gds = os.path.abspath(args.gds)
    opts = dict(layer=args.layer, datatype=args.datatype, res=args.res)
    if args.band:
        opts["band"] = tuple(args.band)
    if args.interactive:
        opts.update(_interactive_scaffold(gds, args))
    out = args.o or (os.path.splitext(gds)[0] + "_run")
    if out.endswith(".json"):
        root = os.path.dirname(os.path.abspath(out)) or "."
        target = os.path.abspath(out)
    else:
        root = os.path.abspath(out)
        target = os.path.join(root, "project.json")
    if _server_url(args):
        rc = _remote(args)
        asset = rc.upload_asset(gds)
        req = {"asset_id": asset["sha256"], **{k: v for k, v in opts.items() if v is not None}}
        d = rc.scaffold(req)
        os.makedirs(root, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(d["spec"], f, ensure_ascii=False, indent=1)
        summary = {"res": d["spec"]["grid"]["mesh"]["res"], "ports": d["spec"]["ports"]}
    else:
        from ..client.local import LocalClient

        path, summary = LocalClient().scaffold(
            gds, root, **{k: v for k, v in opts.items() if v is not None}
        )
        if os.path.abspath(path) != target:
            os.replace(path, target)
    load_spec(target)
    _emit(
        args,
        {"spec_path": target, "summary": summary},
        [
            f"spec -> {target}",
            f"  res {summary.get('res')} | {len(summary.get('ports') or [])} ports",
        ],
    )
    return 0


def _interactive_scaffold(gds: str, args) -> dict:
    from ..model import scaffold as S

    info = S.layers(gds)
    rows = info["layers"]
    _eprint(f"cell {info['cell']}, {len(rows)} patterned layer(s):")
    for i, r in enumerate(rows, 1):
        _eprint(f"  {i}) layer {r['layer']}/{r['datatype']}: {r['polygons']} polygons")
    pick = _ask_int("which layer is the waveguide?", 1, len(rows))
    lay, dt = rows[pick - 1]["layer"], rows[pick - 1]["datatype"]
    band = _ask_band()
    res = _ask_float("resolution (cells per um, e.g. 10)", args.res or 10.0)
    return {"layer": lay, "datatype": dt, "band": band, "res": res}


def _ask_int(q, lo, hi):
    while True:
        try:
            v = int(input(f"{q} [{lo}-{hi}] ") or lo)
            if lo <= v <= hi:
                return v
        except (ValueError, EOFError):
            return lo
        _eprint(f"  enter a number in [{lo}, {hi}]")


def _ask_float(q, default):
    try:
        return float(input(f"{q} [{default:g}] ") or default)
    except (ValueError, EOFError):
        return default


def _ask_band():
    try:
        raw = (input("wavelength range um [1.5-1.6] ") or "1.5-1.6").replace(",", "-")
        lo, hi = (float(x) for x in raw.split("-"))
        if 0 < lo < hi:
            return (lo, hi)
    except (ValueError, EOFError):
        pass
    return (1.5, 1.6)


# ---------------------------------------------------------------- validate
def cmd_validate(args):
    from ..config import load_spec
    from ..i18n import t

    if _server_url(args):
        rc = _remote(args)
        spec = rc._assetize(load_spec(args.spec))
        from ..config import dumps_spec

        res = rc.validate(
            {
                "spec": dumps_spec(spec),
                "backend": args.backend,
                "threads": args.threads,
                "parallel": args.parallel,
                "res": args.res,
                "deep": args.deep,
            }
        )
    else:
        from ..client.local import LocalClient

        res = LocalClient().validate(
            args.spec,
            backend=args.backend,
            threads=args.threads,
            parallel=args.parallel,
            res=args.res,
            deep=args.deep,
        )
    human = ["✔ " + t("cli.validate.ok") if res["ok"] else "✘ " + t("cli.validate.bad")]
    human += ["  " + t("cli.validate.problem", problem=p) for p in res["problems"]]
    human += ["  " + t("cli.validate.note", note=n) for n in res["notes"]]
    if res.get("estimate"):
        human.append(
            "  "
            + t(
                "cli.validate.estimate",
                total=f"{res['estimate']['total']:.0f}",
                mem=f"{res['estimate']['mem_gb']:.2f}",
            )
        )
    _emit(args, res, human)
    return 0 if res["ok"] else 2


# ---------------------------------------------------------------- run
def _kernel_overrides(args) -> dict:
    """Merge repeatable ``--kernel KEY=VAL`` / JSON-object overrides (later wins).

    Values are JSON-decoded when possible (``tpersist=false`` -> bool, ``seg=2``
    -> int); anything else stays a string (``gpu_backend=numba``). Field names
    and types are validated against KernelConfig downstream (extra="forbid").
    """
    out: dict = {}
    for item in getattr(args, "kernel", None) or []:
        s = item.strip()
        if s.startswith("{"):
            try:
                d = json.loads(s)
            except json.JSONDecodeError as exc:
                raise errors.bad_request(
                    f"--kernel JSON object is invalid: {exc}",
                    field="kernel",
                    msg_key="err.E9001.kernel_json_invalid",
                    params={"error": str(exc)},
                ) from exc
            if not isinstance(d, dict):
                raise errors.bad_request(
                    "--kernel JSON must be an object",
                    field="kernel",
                    msg_key="err.E9001.kernel_json_object",
                )
        else:
            if "=" not in s:
                raise errors.bad_request(
                    f"--kernel expects KEY=VAL or a JSON object (got {item!r})",
                    field="kernel",
                    msg_key="err.E9001.kernel_syntax",
                    params={"item": repr(item)},
                )
            k, v = s.split("=", 1)
            k = k.strip()
            if not k:
                raise errors.bad_request(
                    f"--kernel key is empty (got {item!r})",
                    field="kernel",
                    msg_key="err.E9001.kernel_key_empty",
                    params={"item": repr(item)},
                )
            # JSON-decode when possible; plain strings stay (gpu_backend=numba).
            with contextlib.suppress(json.JSONDecodeError):
                v = json.loads(v)
            d = {k: v}
        out.update(d)
    return out


def cmd_run(args):
    remote = _server_url(args)
    if args.detach and not remote:
        raise errors.bad_request(
            "--detach requires a service",
            hint="Pass --server <url> (or set LFDTD_REMOTE_URL), or start `lfdtd serve`.",
            msg_key="err.E9001.detach_needs_server",
        )
    if remote:
        return _run_remote(args)
    from ..config import ExecutionConfig
    from ..engine import executor

    # Omitted flags fall back to LFDTD_* env vars (ExecutionConfig); omitted
    # --precision honors spec.numerics.precision (CPU coerces to float64).
    out = args.out if args.out is not None else ExecutionConfig().output_dir
    ports = args.ports.split(",") if args.ports else None
    # raise_on_error so failures surface as the standard error envelope.
    executor.run_local(
        args.spec,
        out,
        backend=args.backend,
        threads=args.threads,
        parallel=args.parallel,
        ports=ports,
        precision=args.precision,
        allow_unconverged=args.allow_unconverged,
        strict=args.strict,
        summary=not args.no_summary,
        plots=args.plots.split(",") if args.plots else None,
        mode_procs=args.mode_procs,
        kernel_overrides=_kernel_overrides(args) or None,
        res=args.res,
        verbose=_verbose(args),
        raise_on_error=True,
    )
    payload = {"exit_code": 0, "out_dir": os.path.abspath(out)}
    summ = os.path.join(out, "summary.json")
    if os.path.isfile(summ):
        with open(summ, encoding="utf-8") as f:
            payload["summary"] = json.load(f)
    from ..i18n import t

    _emit(args, payload, [t("cli.run.result", path=os.path.abspath(out))])
    return 0


def _run_remote(args):
    from ..config import ExecutionConfig, load_spec

    if args.out is not None:
        raise errors.bad_request(
            "--out is local-only; remote jobs write server-side",
            field="out",
            actual=args.out,
            hint="Use `lfdtd jobs fetch <id> --dest <dir>` to download remote results.",
            msg_key="err.E9001.out_local_only",
        )
    if args.no_summary:
        raise errors.bad_request(
            "--no-summary is local-only; the server always writes the port matrix",
            field="no_summary",
            msg_key="err.E9001.no_summary_local_only",
        )
    rc = _remote(args)
    spec = load_spec(args.spec)
    if args.precision:
        spec.numerics.precision = args.precision
    if args.res is not None:
        spec.grid.mesh.res = float(args.res)
    # Omitted flags fall back to LFDTD_* env vars (ExecutionConfig), matching the
    # local path; explicit flags always win.
    env = ExecutionConfig()
    ex = {
        "backend": args.backend or env.backend,
        "threads": args.threads if args.threads is not None else env.threads,
        "port_parallel": args.parallel if args.parallel is not None else env.port_parallel,
        "mode_procs": args.mode_procs if args.mode_procs is not None else env.mode_procs,
        "plots": args.plots.split(",") if args.plots else env.plots,
        "ports": args.ports.split(",") if args.ports else None,
        "allow_unconverged": args.allow_unconverged,
        "strict": args.strict,
    }
    # LFDTD_KERNEL__* env overrides merge with CLI --kernel (CLI wins), exactly
    # as on the local path; env overrides are never silently dropped remotely.
    kernel = {**env.kernel, **_kernel_overrides(args)} or None
    # submit() assetizes once (accepts a SimulationSpec); no duplicate upload.
    job = rc.submit(spec, execution_request=ex, kernel=kernel, idempotency_key=args.idempotency_key)
    jid = job["id"]
    if args.detach:
        _emit(args, job, [f"job {jid} submitted ({job['state']})"])
        return 0
    _eprint(f"job {jid} submitted; streaming progress…")
    for ev in rc.events(jid):
        _eprint(f"  {ev['state']} {round(ev.get('progress', 0) * 100)}%")
    st = rc.job(jid)
    _emit(args, st, [f"job {jid}: {st['state']}"])
    return {"succeeded": 0, "partial_failed": 4, "failed": 4, "canceled": 130}.get(st["state"], 4)


# ---------------------------------------------------------------- jobs
def cmd_jobs(args):
    rc = _remote(args)
    act = args.action
    if act == "list":
        jobs = rc.jobs(limit=args.limit)
        _emit(
            args,
            {"jobs": jobs},
            [
                f"{j['id']}  {j['state']:14s} {round(j.get('progress', 0) * 100):3d}%  {j.get('title', '')}"
                for j in jobs
            ]
            or ["no jobs"],
        )
        return 0
    if not args.id:
        raise errors.bad_request(
            f"jobs {act} needs a job id",
            msg_key="err.E9001.jobs_need_id",
            params={"act": act},
        )
    if act == "status":
        st = rc.job(args.id)
        _emit(args, st, [f"{args.id}: {st['state']} {round(st.get('progress', 0) * 100)}%"])
        return 0
    if act == "wait":
        st = rc.wait(args.id, timeout=args.timeout)
        _emit(args, st, [f"{args.id}: {st['state']}"])
        return {"succeeded": 0, "partial_failed": 4, "failed": 4, "canceled": 130}.get(
            st["state"], 4
        )
    if act == "cancel":
        st = rc.cancel(args.id)
        _emit(args, st, [f"{args.id}: {st['state']}"])
        return 0
    if act == "delete":
        d = rc.delete(args.id)
        _emit(args, d, [f"deleted {args.id}"])
        return 0
    if act == "fetch":
        dest = args.dest or args.id
        files = rc.fetch(args.id, dest)
        _emit(
            args,
            {"dest": os.path.abspath(dest), "files": files},
            [f"fetched {len(files)} file(s) -> {dest}"],
        )
        return 0
    raise errors.bad_request(
        f"unknown jobs action: {act}",
        msg_key="err.E9001.unknown_jobs_action",
        params={"act": act},
    )


# ---------------------------------------------------------------- results
def cmd_results(args):
    from ..client.local import LocalClient

    d = LocalClient().results(args.run_dir)
    if args.export:
        from ..analysis import export as E

        mat = d.get("matrix")
        if mat is None:
            raise errors.bad_request(
                "export needs a full summary.json (run all ports first)",
                msg_key="err.E9001.export_needs_summary",
            )
        n = len(mat["rows"])
        made = {}
        if args.format in ("touchstone", "both"):
            path = (
                args.out
                if (args.out and args.format == "touchstone")
                else (args.out or os.path.join(args.run_dir, "S_parameters")) + f".s{n}p"
            )
            made["touchstone"] = E.write_touchstone(mat, path)
        if args.format in ("csv", "both"):
            path = (
                args.out
                if (args.out and args.format == "csv")
                else (args.out or os.path.join(args.run_dir, "S_parameters")) + ".csv"
            )
            made["csv"] = E.write_summary_csv(mat, path)
        d["export"] = made
    human = d.get("show") or [f"summary: {len(d.get('matrix', {}).get('rows', []))} ports"]
    _emit(args, d, human)
    return 0


# ---------------------------------------------------------------- schema
def cmd_schema(args):
    from ..client import protocol as P
    from ..config import ExecutionConfig, KernelConfig, SimulationSpec

    target = args.target
    if target == "openapi":
        from importlib import resources

        d = json.loads(
            resources.files("lightening_fdtd.data")
            .joinpath("openapi.json")
            .read_text(encoding="utf-8")
        )
    else:
        model = {
            "spec": SimulationSpec,
            "exec": ExecutionConfig,
            "kernel": KernelConfig,
            "validate": P.ValidateResponse,
            "result": P.RunResult,
            "error": P.ErrorEnvelope,
        }[target]
        d = model.model_json_schema()
    print(json.dumps(d, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- doctor
def cmd_doctor(args):
    from ..engine import doctor as D
    from ..i18n import t

    d = D.doctor()
    if _server_url(args):
        d["remote"] = _remote(args).capabilities()
    if args.selftest:
        st = D.selftest(verbose=_verbose(args))
        d["selftest"] = st
        _emit(
            args,
            d,
            [
                t("cli.doctor.header", cpu=d["cpu_available"], gpu=d["gpu_available"]),
                t("cli.doctor.selftest", result="PASS" if st["ok"] else "FAIL"),
            ],
        )
        return st["exit_code"]
    _emit(
        args,
        d,
        [
            t("cli.doctor.versions", numpy=d["numpy"], scipy=d["scipy"], numba=d["numba"]),
            t("cli.doctor.backends", cpu=d["cpu_available"], gpu=d["gpu_available"]),
            t("cli.doctor.resources", threads=d["threads"], libs=len(d["materials"])),
            t("cli.doctor.sparse_lu", backend=d["sparse_lu"]["backend"]),
        ],
    )
    return 0


# ---------------------------------------------------------------- serve
def cmd_serve(args):
    if args.workers > 1:
        raise errors.bad_request(
            "single-worker only: --workers > 1 is rejected",
            hint="The GPU slot table is in-process; run one worker per server.",
            msg_key="err.E9001.single_worker",
        )
    try:
        import uvicorn

        from ..server.app import _release_root_lock, create_app
    except ImportError as exc:
        raise errors.LfdtdError(
            "E6003",
            f"server extra not installed: {exc}",
            hint='pip install ".[server]"',
            msg_key="err.E6003.server_extra",
            params={"detail": str(exc)},
        ) from exc
    app = create_app(
        enable_web=args.web,
        root=args.root,
        host=args.host,
        token_file=args.token_file,
        cpu_slots=args.cpu_slots,
        gpu_slots=args.gpus,
        allowed_hosts=args.allowed_host or None,
    )
    url = f"http://{args.host}:{args.port}/"
    workspace = os.path.abspath(args.root or "lfdtd_runs")
    loopback = args.host in ("127.0.0.1", "localhost", "::1")
    # Only the loopback per-launch random token may be disclosed; a file-backed
    # secret must never land in stdout/stderr or a shared journal log, even on loopback.
    disclose_token = loopback and not args.token_file
    if args.json:
        record = {
            "url": url,
            "host": args.host,
            "port": args.port,
            "root": workspace,
            "web": args.web,
        }
        if disclose_token:
            record["token"] = app.state.token
        print(json.dumps(record, ensure_ascii=False))
    else:
        _eprint(f"Lightening FDTD server: {url}")
        _eprint(f"  workspace: {workspace}")
        if disclose_token:
            _eprint(
                f"  token: {app.state.token}  (paste into the Web UI; sent as Authorization: Bearer)"
            )
        elif args.token_file:
            _eprint(
                "  token: loaded from --token-file (never printed); send it as Authorization: Bearer."
            )
        else:
            _eprint(
                "  cluster mode: use the --token-file token as Authorization: Bearer (front with TLS/SSH)."
            )
    try:
        uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="warning")
    except KeyboardInterrupt:
        _eprint("stopping…")
    finally:
        # lifespan normally releases the lock; cover early startup failure / no-lifespan paths
        _release_root_lock(app.state._root_lock_fd)
    return 0


# ---------------------------------------------------------------- parser
def _common(p):
    p.add_argument("--json", action="store_true", help="machine-readable JSON on stdout")
    p.add_argument(
        "--lang",
        default=None,
        metavar="LOCALE",
        help="output language (e.g. en, zh-CN); also LFDTD_LANG / system locale",
    )
    p.add_argument("--server", default=None, help="remote compute server URL")
    p.add_argument("--token-file", default=None, help="remote Bearer token file (0600)")
    return p


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lfdtd", description="Lightening FDTD — 3D non-uniform FDTD for integrated photonics."
    )
    ap.add_argument("--version", action="version", version=f"lightening-fdtd {__version__}")
    ap.add_argument(
        "--json",
        action="store_true",
        dest="json_global",
        help="machine-readable JSON on stdout (also accepted after the subcommand)",
    )
    ap.add_argument(
        "--lang",
        default=None,
        dest="lang_global",
        metavar="LOCALE",
        help="output language (also accepted after the subcommand)",
    )
    sub = ap.add_subparsers(dest="cmd")

    p = _common(sub.add_parser("inspect", help="read-only GDS inspection"))
    p.add_argument("gds")
    p.add_argument("--top", default=None)
    p.add_argument("--unit", type=float, default=1e-6)
    p.set_defaults(fn=cmd_inspect)

    p = _common(sub.add_parser("scaffold", help="auto-model a GDS into a spec"))
    p.add_argument("gds")
    p.add_argument("-o", default=None, help="output spec.json path or directory")
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--datatype", type=int, default=0)
    p.add_argument("--res", type=float, default=None)
    p.add_argument("--band", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    p.add_argument("--interactive", action="store_true")
    p.set_defaults(fn=cmd_scaffold)

    p = _common(sub.add_parser("validate", help="read-only physics pre-check + estimate"))
    p.add_argument("spec")
    p.add_argument("--backend", default="local-cpu", choices=["local-cpu", "local-gpu"])
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--res", type=float, default=None, help="override mesh.res for the check")
    p.add_argument(
        "--deep", action="store_true", help="include the expensive multi-mode cross-section hint"
    )
    p.set_defaults(fn=cmd_validate)

    p = _common(sub.add_parser("run", help="run a simulation (local foreground or remote job)"))
    p.add_argument("spec")
    p.add_argument("--out", default=None, help="output dir (default: LFDTD_OUTPUT_DIR or runs)")
    p.add_argument(
        "--backend", default=None, choices=["cpu", "gpu"], help="default: LFDTD_BACKEND or cpu"
    )
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--parallel", type=int, default=None, help="port parallelism (CPU fan-out)")
    p.add_argument("--ports", default=None)
    p.add_argument(
        "--precision",
        default=None,
        choices=["float32", "float64"],
        help="field precision (default: spec.numerics.precision; CPU always float64)",
    )
    p.add_argument("--res", type=float, default=None, help="override mesh.res for this run")
    p.add_argument("--strict", action="store_true", help="fail (exit 4) on unconverged fields")
    p.add_argument(
        "--plots", default=None, help="comma-separated plot set (default: LFDTD_PLOTS or all)"
    )
    p.add_argument("--no-summary", action="store_true", help="skip summary.json (local only)")
    p.add_argument(
        "--mode-procs",
        type=int,
        default=None,
        help="port-mode solver processes (default: auto; nf>=8 fast-mode uses multiprocessing)",
    )
    p.add_argument(
        "--kernel",
        action="append",
        default=None,
        metavar="KEY=VAL|JSON",
        help="repeatable KernelConfig override, e.g. --kernel tpersist=false or "
        '--kernel \'{"gpu_backend":"numba"}\' (also LFDTD_KERNEL__* env vars)',
    )
    p.add_argument("--allow-unconverged", action="store_true")
    p.add_argument(
        "--detach", action="store_true", help="return job_id immediately (requires --server)"
    )
    p.add_argument("--idempotency-key", default=None)
    p.set_defaults(fn=cmd_run)

    p = _common(sub.add_parser("jobs", help="manage service jobs"))
    p.add_argument("action", choices=["list", "status", "wait", "cancel", "fetch", "delete"])
    p.add_argument("id", nargs="?", default=None)
    p.add_argument("--timeout", type=float, default=None)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--dest", default=None)
    p.set_defaults(fn=cmd_jobs)

    p = _common(sub.add_parser("results", help="summarize a local result directory"))
    p.add_argument("run_dir")
    p.add_argument("--export", action="store_true", help="write Touchstone / CSV exports")
    p.add_argument(
        "--format",
        default="both",
        choices=["touchstone", "csv", "both"],
        help="export format (with --export)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="export base path (both) or exact file path (single format); "
        "default: <run_dir>/S_parameters",
    )
    p.set_defaults(fn=cmd_results)

    p = _common(sub.add_parser("schema", help="export JSON Schema / OpenAPI contract"))
    p.add_argument(
        "--target",
        default="spec",
        choices=["spec", "exec", "kernel", "validate", "result", "error", "openapi"],
    )
    p.set_defaults(fn=cmd_schema)

    p = _common(sub.add_parser("doctor", help="environment / CUDA / MPI / material diagnostics"))
    p.add_argument("--selftest", action="store_true", help="run a synthetic waveguide self-check")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("serve", help="start the compute API server (single worker)")
    p.add_argument("--web", action="store_true", help="also host the static Web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--token-file", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--root", default=None)
    p.add_argument("--cpu-slots", type=int, default=1)
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument(
        "--allowed-host",
        action="append",
        default=None,
        help="extra allowed Host/Origin name (repeatable; cluster mode restricts if set)",
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--lang", default=None, metavar="LOCALE", help="startup message language")
    p.set_defaults(fn=cmd_serve)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    from ..i18n import set_locale

    ap = build_parser()
    args = ap.parse_args(argv)
    # --json is global: accepted before the subcommand (json_global) or after it (json).
    args.json = getattr(args, "json", False) or getattr(args, "json_global", False)
    # --lang likewise; None falls through to LFDTD_LANG / LC_ALL / LANG / en.
    set_locale(getattr(args, "lang", None) or getattr(args, "lang_global", None))
    if not getattr(args, "fn", None):
        ap.print_help()
        return 0
    try:
        return int(args.fn(args) or 0)
    except errors.LfdtdError as exc:
        _print_error(args, exc)
        return errors.exit_code(exc.code)
    except TimeoutError as exc:
        _print_error(
            args,
            errors.LfdtdError(
                "E9006",
                str(exc),
                hint="Increase --timeout or poll with jobs status.",
                msg_key="err.E9006",
                params={"detail": str(exc)},
            ),
        )
        return 6
    except KeyboardInterrupt:
        _eprint("interrupted")
        return 130
    except Exception as exc:  # noqa: BLE001 - internal bug surface
        traceback.print_exc()
        _eprint(f"E6999 unexpected error: {exc!r} (this is a bug; report with the spec).")
        if getattr(args, "json", False):
            print(
                json.dumps(
                    errors.LfdtdError(
                        "E6999",
                        f"{type(exc).__name__}: {exc}",
                        msg_key="err.E6999",
                        params={"detail": f"{type(exc).__name__}: {exc}"},
                    ).to_dict(),
                    ensure_ascii=False,
                )
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
