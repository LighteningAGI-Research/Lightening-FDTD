"""LocalClient — the default serverless first-class mode.

Operates directly on local file paths (``spec.json``, ``.gds``, materials JSON,
local output dir) with zero server and zero FastAPI dependency. This is the
execution path behind the Python SDK and the default ``lfdtd`` verbs.
"""

from __future__ import annotations

import os

from .. import errors
from ..config import ExecutionConfig, KernelConfig, load_spec


class LocalClient:
    """Direct local-file simulation client (no network, no service)."""

    def inspect_gds(self, path: str, top: str | None = None, unit: float = 1e-6) -> dict:
        from .. import inspect_gds

        return inspect_gds(path, top=top, unit=unit)

    def scaffold(self, gds: str, out_dir: str | None = None, **opts) -> tuple[str, dict]:
        """Auto-model a GDS into a local ``project.json`` spec. Returns (path, summary)."""
        from ..model import scaffold as S

        gds = os.path.abspath(gds)
        root = os.path.abspath(out_dir or os.path.splitext(gds)[0] + "_run")
        path, summary = S.build_project(gds, root, **opts)
        return path, summary

    def validate(
        self,
        spec,
        *,
        backend: str = "local-cpu",
        threads: int | None = None,
        parallel: int = 1,
        precision: str | None = None,
        res: float | None = None,
        deep: bool = False,
    ) -> dict:
        """Read-only physics pre-check + local budget estimate (reports all problems).

        Semantic validation runs inside ``assembler.prepare`` (the single entry
        every run shares), so its problems surface here exactly once.
        """
        from ..engine import executor
        from ..model import assembler
        from ..model import mesh as M

        if isinstance(spec, str):
            spec = load_spec(spec)
        problems: list[str] = []
        notes: list[str] = []
        estimate = None
        legal, _why = M.legal_res(spec)
        try:
            b = assembler.prepare(
                spec,
                res=res,
                warn=lambda s: notes.append(s),
                deep=deep,
                backend="gpu" if backend == "local-gpu" else "cpu",
            )
            estimate = executor.estimate_built(
                b, backend, threads=threads, parallel=parallel, precision=precision
            )
        except errors.LfdtdError as exc:
            problems.append(exc.message)
        return {
            "ok": not problems,
            "problems": problems,
            "notes": notes,
            "estimate": estimate,
            "legal_res": legal,
        }

    def run(
        self,
        spec,
        out_dir: str = "runs",
        *,
        res: float | None = None,
        execution: ExecutionConfig | None = None,
        kernel: KernelConfig | None = None,
        ports: list[str] | None = None,
        allow_unconverged: bool = False,
        strict: bool = False,
        verbose=print,
    ) -> list[dict]:
        """Foreground local run: read local files, write local output dir.

        Signature-isomorphic with ``lf.run``; both delegate to the single local
        execution spine ``engine.executor.execute_local`` (in-memory specs resolve
        relative paths against ``spec.base_dir`` with zero temp files;
        ``execution.port_parallel > 1`` fans out CPU port subprocesses).
        """
        from ..engine import executor

        return executor.execute_local(
            spec,
            out_dir,
            res=res,
            execution=execution,
            kernel=kernel,
            ports=ports,
            allow_unconverged=allow_unconverged,
            strict=strict,
            verbose=verbose,
        )

    def results(self, run_dir: str) -> dict:
        """Summarize a local result directory (summary.json or per-port result.json)."""
        from ..analysis import results as R

        summ = os.path.join(run_dir, "summary.json")
        if os.path.isfile(summ):
            with open(summ, encoding="utf-8") as f:
                import json

                mat = json.load(f)
            return {"kind": "summary", "matrix": mat}
        d = R.load(run_dir)
        R.add_badges(d)
        d["badges"] = R.localize_badges(d["badges"])
        return {"kind": "result", "result": d, "show": R.show(d)}

    def doctor(self) -> dict:
        from ..engine import doctor as D

        return D.doctor()
