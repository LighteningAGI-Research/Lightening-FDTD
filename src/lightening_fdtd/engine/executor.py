"""Local compute detection, wall-clock / VRAM estimation, and process-group execution.

The single local execution spine: ``lf.run`` / ``LocalClient.run`` / CLI all
converge on :func:`execute_local`. One job injects one port; N ports = N jobs.
Port parallelism (CPU) runs each port in its own child process sharing
``threads // parallel`` numba threads; all children stay in the caller's process
group so a single ``killpg`` cancels the whole tree (no GPU orphans). GPU runs a
single sequential process (single-card parallel has no gain).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

from .. import errors
from ..config import ExecutionConfig, kernel_config_from_spec, load_spec

# Seconds per (cell * step), wall clock. local-cpu is the measured demo median
# (3.2-4.0e-8); local-gpu values are measured single-card references (float64 / float32).
COST = {
    "local-cpu": 3.5e-8,
    "local-gpu:float64": 6.4e-10,
    "local-gpu:float32": 3.7e-10,
}
# Fixed per-port overhead (modeling + plotting); GPU adds kernel compile.
OVERHEAD = {"local-cpu": 8.0, "local-gpu": 10.0}
# Port-mode solve: seconds per (freq * plane * (res/10)^exp). CPU exp=2 (cells),
# GPU exp=3 (cells x SVD). Measured at res 10.
MODE_S = {"local-cpu": 0.30, "local-gpu": 0.24}

ENGINE_IDS = ("local-cpu", "local-gpu")


def local_threads() -> int:
    return max(1, os.cpu_count() or 1)


def engine_backend(engine: str) -> str:
    return "gpu" if engine == "local-gpu" else "cpu"


def estimate(
    cells: float,
    steps: float,
    nports: int,
    engine: str = "local-cpu",
    *,
    threads: int | None = None,
    parallel: int = 1,
    precision: str | None = None,
    nf: int = 31,
    planes: int | None = None,
    res: float = 10.0,
) -> dict:
    """Wall-clock estimate (seconds) -> {per_port, total, mem_gb, modes, parallel}.

    CPU threads scale with a 0.8 power (bandwidth-bound); port parallelism splits
    threads across lanes. Mode solve runs once (cached afterwards); with parallel
    lanes the first wave each solves its own. VRAM/RAM ~ 110 B/cell (float32) or
    200 B/cell (float64) for fields + coefficients + split PML.
    """
    gpu = engine == "local-gpu"
    if precision not in ("float32", "float64"):
        precision = "float32" if gpu else "float64"
    nports = max(1, int(nports))
    planes = int(planes or nports)
    exp = 3.0 if gpu else 2.0
    t_modes = (
        MODE_S.get(engine, 0.35) * max(2, int(nf)) * planes * (max(1.0, float(res)) / 10.0) ** exp
    )
    if gpu:
        per_cs = COST.get(f"{engine}:{precision}", COST["local-gpu:float64"])
        per = cells * steps * per_cs + OVERHEAD.get(engine, 10.0)
        par = 1
    else:
        full = local_threads()
        base = COST.get(engine, COST["local-cpu"])
        par = max(1, min(int(parallel or 1), nports))
        t = max(1, int(threads or full))
        each = max(1.0, t / par)
        per = cells * steps * base * (full / each) ** 0.8 + OVERHEAD.get(engine, 8.0)
    waves = -(-nports // par)
    total = waves * per + t_modes
    bpc = 110 if precision == "float32" else 200
    mem = cells * bpc / 1e9 * (1 if gpu else par)
    return {
        "per_port": per + t_modes / nports,
        "total": total,
        "mem_gb": mem,
        "modes": t_modes,
        "parallel": par,
    }


def estimate_built(
    b,
    engine: str = "local-cpu",
    *,
    threads: int | None = None,
    parallel: int = 1,
    precision: str | None = None,
    nports: int | None = None,
) -> dict:
    """Estimate from an assembled :class:`~lightening_fdtd.model.assembler.Built`."""
    cells = int(
        (b.mesh.lines[0].size - 1) * (b.mesh.lines[1].size - 1) * (b.mesh.lines[2].size - 1)
    )
    steps = int(b.t_end / b.dt)
    n = nports if nports is not None else len(b.proj.ports)
    return estimate(
        cells,
        steps,
        n,
        engine,
        threads=threads,
        parallel=parallel,
        precision=precision,
        nf=int(b.f.size),
        planes=len(b.proj.ports),
        res=float(b.res),
    )


def detect_backends() -> list[dict]:
    """Describe local-cpu / local-gpu availability for /v1/capabilities."""
    from . import doctor

    out = []
    cpu_ok, cpu_why = doctor.backend_probe("cpu")
    n = local_threads()
    out.append(
        {
            "id": "local-cpu",
            "available": cpu_ok,
            "why": cpu_why or None,
            "precision": ["float64"],
            "threads": True,
            "parallel": True,
            "cores": n,
            "max_threads": n,
            "cost": COST["local-cpu"],
            "mem_gb": None,
        }
    )
    gpu_ok, gpu_why = doctor.backend_probe("gpu")
    gpus = doctor.gpu_devices() if gpu_ok else []
    vram = min((g["total_vram_gb"] for g in gpus), default=None)
    out.append(
        {
            "id": "local-gpu",
            "available": gpu_ok,
            "why": gpu_why or None,
            "precision": ["float32", "float64"],
            "threads": False,
            "parallel": False,
            "cores": None,
            "max_threads": None,
            "cost": COST["local-gpu:float32"],
            "mem_gb": vram,
        }
    )
    return out


# ---------------------------------------------------------------- execution
def _child_env(threads: int | None) -> dict:
    import tempfile

    from ..i18n import get_locale

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # ContextVars do not cross process boundaries: export the active locale so
    # fan-out children render console text in the same language as the parent.
    env["LFDTD_LANG"] = get_locale()
    if threads:
        env["NUMBA_NUM_THREADS"] = str(int(threads))
    cache = os.path.join(tempfile.gettempdir(), "lfdtd_numba_cache")
    os.makedirs(cache, exist_ok=True)
    env["NUMBA_CACHE_DIR"] = cache
    return env


def compute_cmd_args(
    plots: list[str] | None, mode_procs: int | None, kernel_overrides: dict | None
) -> list[str]:
    """Worker CLI args forwarding client compute requests (plots/mode_procs/kernel).

    An explicit mode_procs (including 1) is always forwarded so a single-process
    override survives fan-out; None (auto) is left to the child's own resolution.
    """
    args: list[str] = []
    if plots is not None:
        args += ["--plots", ",".join(plots)]
    if mode_procs is not None:
        args += ["--mode-procs", str(int(mode_procs))]
    if kernel_overrides:
        args += ["--kernel", json.dumps(kernel_overrides)]
    return args


def worker_args(
    spec_path: str,
    out_dir: str,
    port: str,
    execution: ExecutionConfig,
    kernel,
    *,
    allow_unconverged: bool,
    strict: bool,
    res: float | None = None,
    base_dir: str | None = None,
) -> list[str]:
    """Single builder deriving a fan-out worker's CLI args from the run configuration.

    Every run flag is forwarded here (or explicitly handled by the child env),
    so a new flag cannot be silently dropped by hand-written partial forwarding.
    """
    cmd = [
        sys.executable,
        "-m",
        "lightening_fdtd.engine.executor",
        "--spec",
        spec_path,
        "--out",
        out_dir,
        "--backend",
        execution.backend,
        "--parallel",
        "1",
        "--ports",
        port,
        "--no-summary",
        "--precision",
        kernel.precision,
    ]
    # Forward the kernel the parent already resolved in full (not just the
    # caller-set fields): a default-reliant override must reach the child exactly
    # as resolved, so port_parallel cannot change the effective kernel.
    cmd += compute_cmd_args(execution.plots, execution.mode_procs, kernel.model_dump())
    if allow_unconverged:
        cmd.append("--allow-unconverged")
    if strict:
        cmd.append("--strict")
    if res is not None:
        cmd += ["--res", str(float(res))]
    if base_dir is not None:
        cmd += ["--base-dir", base_dir]
    return cmd


def _spawn_worker(
    spec_path: str,
    out_dir: str,
    port: str,
    execution: ExecutionConfig,
    kernel,
    *,
    allow_unconverged: bool,
    strict: bool,
    threads: int | None,
    log_prefix: str,
    verbose,
    res: float | None = None,
    base_dir: str | None = None,
) -> tuple[subprocess.Popen, threading.Thread]:
    cmd = worker_args(
        spec_path,
        out_dir,
        port,
        execution,
        kernel,
        allow_unconverged=allow_unconverged,
        strict=strict,
        res=res,
        base_dir=base_dir,
    )
    proc = subprocess.Popen(
        cmd,
        env=_child_env(threads),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    def _pump():
        try:
            for line in proc.stdout:
                verbose(log_prefix + line.rstrip("\n"))
        except Exception:  # noqa: BLE001 - pipe breaks on kill
            pass

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    return proc, t


def run_inprocess(
    spec,
    out_dir: str,
    *,
    execution: ExecutionConfig | None = None,
    kernel=None,
    res: float | None = None,
    ports: list[str] | None = None,
    allow_unconverged: bool = False,
    strict: bool = False,
    summary: bool = True,
    verbose=print,
) -> list[dict]:
    """Prepare + run a spec in this process (foreground). Returns per-job results.

    ``spec`` is a path or an in-memory SimulationSpec (relative file references
    resolve against its ``base_dir``; zero temp files are written).
    Raises :class:`~lightening_fdtd.errors.LfdtdError` on validation / runtime failure.
    """
    from ..model import assembler
    from . import comm, runner

    if isinstance(spec, str):
        spec = load_spec(spec)
    execution = execution if execution is not None else ExecutionConfig(output_dir=out_dir)
    kernel = _resolve_kernel(spec, execution, kernel)
    comm.configure(execution.distributed)
    # deep=False: the run path must not pay a throwaway multi-mode hint solve
    # (validate --deep keeps it); make_sim solves the same port milliseconds later.
    b = assembler.prepare(
        spec, res=res, cfg=kernel, exec=execution, deep=False, warn=lambda s: verbose("  · " + s)
    )
    return runner.run_all(
        b,
        out_dir,
        ports,
        allow_unconverged=allow_unconverged,
        strict=strict,
        verbose=verbose,
        summary=summary,
    )


def _resolve_kernel(spec, execution: ExecutionConfig, kernel):
    """Default kernel from the spec; the single CPU float64 coercion point.

    Precedence: explicit KernelConfig object > LFDTD_KERNEL__* env overrides >
    spec.numerics. The CPU numba kernel is float64-only; GPU honors the
    requested precision.
    """
    from pydantic import ValidationError

    if kernel is None:
        try:
            kernel = kernel_config_from_spec(spec, **execution.kernel)
        except ValidationError as exc:
            raise errors.bad_request(
                f"invalid kernel overrides (LFDTD_KERNEL__*): {exc}",
                field="kernel",
                msg_key="err.E9001.kernel_env_invalid",
                params={"error": str(exc)},
            ) from exc
    if execution.backend == "cpu" and kernel.precision != "float64":
        kernel = kernel.model_copy(update={"precision": "float64"})
    return kernel


def _child_failure(out_dir: str, res: float, failed: list[str]) -> errors.LfdtdError:
    """Re-raise the first failed child's structured error (code/message/hint).

    Falls back to the generic fan-out envelope only when the child left no
    structured record (e.g. killed before writing progress.json).
    """
    pid = failed[0]
    pf = os.path.join(out_dir, f"r{res:g}_{pid}", "progress.json")
    try:
        with open(pf, encoding="utf-8") as f:
            prog = json.load(f)
        if prog.get("state") == "failed" and prog.get("error"):
            return errors.LfdtdError(
                prog["error"],
                prog.get("message") or f"port {pid} failed",
                hint=prog.get("hint"),
            )
    except (OSError, ValueError):
        pass
    return errors.LfdtdError(
        "E6007",
        f"ports failed: {', '.join(failed)}",
        hint="See per-port progress.json / log for the structured error.",
        msg_key="err.E6007.ports_failed",
        params={"ports": ", ".join(failed)},
    )


def execute_local(
    spec,
    out_dir: str = "runs",
    *,
    res: float | None = None,
    execution: ExecutionConfig | None = None,
    kernel=None,
    ports: list[str] | None = None,
    allow_unconverged: bool = False,
    strict: bool = False,
    verbose=print,
    summary: bool = True,
) -> list[dict]:
    """The single local execution spine behind ``lf.run``, ``LocalClient.run`` and the CLI.

    ``spec`` is a path or an in-memory SimulationSpec. ``port_parallel == 1`` (or
    GPU / Gaussian) runs in-process with zero temp files. ``port_parallel > 1``
    (CPU) pre-validates in the parent, then fans out one child process per port
    (all in this process group so ``killpg`` cancels the tree), writes
    ``summary.json`` and returns per-port results. File-loaded specs are passed
    to children unchanged; in-memory specs use one auto-cleaned temp spec plus
    ``--base-dir`` so provenance matches the in-process path byte-for-byte.
    """
    import tempfile

    from ..analysis import results
    from ..config import SimulationSpec, dumps_spec
    from .runner import _default_numba_cache

    _default_numba_cache()
    from ..i18n import t
    from ..model import assembler, validate
    from . import runner

    if isinstance(spec, str):
        spec = load_spec(spec)
    assert isinstance(spec, SimulationSpec)
    execution = execution if execution is not None else ExecutionConfig()
    kernel = _resolve_kernel(spec, execution, kernel)
    ids = validate.check_inject_ports(spec, ports)
    par = (
        max(1, min(int(execution.port_parallel or 1), len(ids)))
        if execution.backend == "cpu"
        else 1
    )

    if par == 1:
        return run_inprocess(
            spec,
            out_dir,
            execution=execution,
            kernel=kernel,
            res=res,
            ports=ports,
            allow_unconverged=allow_unconverged,
            strict=strict,
            summary=summary,
            verbose=verbose,
        )

    # Fail fast in the parent with the exact structured error the child would
    # raise (unknown ports / illegal res / off-grid coordinates), before any
    # compute is spent. deep=False skips only the expensive multi-mode hint.
    assembler.prepare(spec, res=res, cfg=kernel, exec=execution, deep=False, warn=lambda s: None)

    full = execution.threads or local_threads()
    each = max(1, int(full) // par)
    verbose(t("exec.parallel", par=par, each=each))
    eff_res = float(res if res is not None else spec.mesh.res)
    base_dir = None
    td_ctx = None
    if spec.path:
        spec_path = spec.path
    else:
        td_ctx = tempfile.TemporaryDirectory(prefix="lfdtd_exec_")
        spec_path = os.path.join(td_ctx.name, "spec.json")
        with open(spec_path, "w", encoding="utf-8") as f:
            json.dump(dumps_spec(spec), f, ensure_ascii=False)
        base_dir = spec.base_dir
    try:
        queue = list(ids)
        running: list[tuple[str, subprocess.Popen, threading.Thread]] = []
        failed: list[str] = []
        while queue or running:
            while queue and len(running) < par:
                pid = queue.pop(0)
                proc, th = _spawn_worker(
                    spec_path,
                    out_dir,
                    pid,
                    execution,
                    kernel,
                    allow_unconverged=allow_unconverged,
                    strict=strict,
                    threads=each,
                    log_prefix=f"[{pid}] ",
                    verbose=verbose,
                    res=res,
                    base_dir=base_dir,
                )
                running.append((pid, proc, th))
            time.sleep(0.3)
            for item in list(running):
                pid, proc, th = item
                if proc.poll() is not None:
                    th.join(timeout=5)
                    proc.stdout.close()
                    running.remove(item)
                    if proc.returncode != 0:
                        failed.append(pid)
                        verbose(t("exec.port_exit", pid=pid, code=proc.returncode))
        if failed:
            raise _child_failure(out_dir, eff_res, failed)
        outs = []
        for pid in ids:
            f = os.path.join(out_dir, f"r{eff_res:g}_{pid}", "result.json")
            if os.path.isfile(f):
                outs.append(results.load(f))
        if outs:
            runner._write_file(os.path.join(out_dir, "summary.json"), results.matrix(outs))
        return outs
    finally:
        if td_ctx is not None:
            td_ctx.cleanup()


def run_local(
    spec_path: str,
    out_dir: str,
    *,
    backend: str | None = None,
    threads: int | None = None,
    parallel: int | None = None,
    ports: list[str] | None = None,
    precision: str | None = None,
    allow_unconverged: bool = False,
    strict: bool = False,
    summary: bool = True,
    verbose=print,
    plots: list[str] | None = None,
    mode_procs: int | None = None,
    kernel_overrides: dict | None = None,
    raise_on_error: bool = False,
    res: float | None = None,
    base_dir: str | None = None,
) -> int:
    """Flat-argument wrapper over :func:`execute_local` returning a deterministic exit code.

    Used by the worker CLI, the server scheduler and ``doctor --selftest``.
    Omitted (None) options fall back to ``LFDTD_*`` env vars via ExecutionConfig;
    omitted precision honors ``spec.numerics.precision`` (CPU is coerced to
    float64 in :func:`_resolve_kernel`). With ``raise_on_error=True`` failures
    raise :class:`LfdtdError` (CLI envelope) instead of being collapsed to an
    exit code. ``base_dir`` marks a temp spec handed to a fan-out child: it
    resolves relative paths like an in-memory spec (no source-file provenance),
    keeping records identical to the parent path.
    """
    from pydantic import ValidationError

    from ..i18n import t

    try:
        spec = load_spec(spec_path)
        if base_dir is not None:
            spec._base_dir = os.path.abspath(base_dir)
            spec._path = None
        exec_kw = dict(output_dir=out_dir)
        if backend is not None:
            exec_kw["backend"] = backend
        if threads is not None:
            exec_kw["threads"] = threads
        if parallel is not None:
            exec_kw["port_parallel"] = parallel
        if mode_procs is not None:
            exec_kw["mode_procs"] = mode_procs
        if plots is not None:
            exec_kw["plots"] = plots
        try:
            execution = ExecutionConfig(**exec_kw)
        except ValidationError as exc:
            raise errors.bad_request(
                f"invalid execution options (flags / LFDTD_* env): {exc}",
                field="execution",
                msg_key="err.E9001.exec_invalid",
                params={"error": str(exc)},
            ) from exc
        kern_kw = dict(execution.kernel)
        kern_kw.update(kernel_overrides or {})
        if precision is not None:
            kern_kw["precision"] = precision
        try:
            kernel = kernel_config_from_spec(spec, **kern_kw)
        except ValidationError as exc:
            raise errors.bad_request(
                f"invalid kernel overrides (--kernel / LFDTD_KERNEL__*): {exc}",
                field="kernel",
                msg_key="err.E9001.kernel_invalid",
                params={"error": str(exc)},
            ) from exc
        execute_local(
            spec,
            out_dir,
            res=res,
            execution=execution,
            kernel=kernel,
            ports=ports,
            allow_unconverged=allow_unconverged,
            strict=strict,
            verbose=verbose,
            summary=summary,
        )
        return 0
    except errors.LfdtdError as exc:
        if raise_on_error:
            raise
        verbose(exc.render())
        return errors.exit_code(exc.code)
    except KeyboardInterrupt:
        if raise_on_error:
            raise
        verbose(t("exec.interrupted"))
        return 130
    except Exception as exc:  # noqa: BLE001 - surface as internal bug
        if raise_on_error:
            raise
        import traceback

        verbose(traceback.format_exc())
        verbose(f"E6999 unexpected error: {exc!r}")
        return 1


def _worker_main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="lightening_fdtd.engine.executor")
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default=None, choices=["cpu", "gpu"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--ports", default=None)
    ap.add_argument("--precision", default=None, choices=["float32", "float64"])
    ap.add_argument("--allow-unconverged", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--plots", default=None)
    ap.add_argument("--mode-procs", type=int, default=None)
    ap.add_argument("--kernel", default=None, help="JSON KernelConfig overrides")
    ap.add_argument("--res", type=float, default=None)
    ap.add_argument("--base-dir", default=None)
    a = ap.parse_args(argv)
    kernel_overrides = json.loads(a.kernel) if a.kernel else None
    return run_local(
        a.spec,
        a.out,
        backend=a.backend,
        threads=a.threads,
        parallel=a.parallel,
        ports=a.ports.split(",") if a.ports else None,
        precision=a.precision,
        allow_unconverged=a.allow_unconverged,
        strict=a.strict,
        summary=not a.no_summary,
        plots=a.plots.split(",") if a.plots else None,
        mode_procs=a.mode_procs,
        kernel_overrides=kernel_overrides,
        res=a.res,
        base_dir=a.base_dir,
    )


if __name__ == "__main__":
    raise SystemExit(_worker_main())
