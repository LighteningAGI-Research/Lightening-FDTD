"""RemoteClient — ``--server <url>`` mode over HTTP/REST + SSE (httpx).

The user still edits the same local ``spec.json`` / ``.gds``. On submit, local file
references (``layout.gds`` / ``mesh.lines_file`` / external materials JSON) are
transparently uploaded to ``POST /v1/assets`` and rewritten to ``asset:<sha256>``
before ``POST /v1/jobs``. The server never receives raw host paths. Progress is
consumed as an SSE stream with an ``Authorization`` header (token never in URL).
"""

from __future__ import annotations

import json
import os
import time
from urllib.parse import quote

import httpx

from .. import errors
from ..config import SimulationSpec, dumps_spec, load_spec
from ..i18n import t
from .protocol import TERMINAL_STATES


class RemoteClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        token_file: str | None = None,
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        if token is None and token_file:
            try:
                with open(token_file, encoding="utf-8") as f:
                    token = f.read().strip()
            except OSError as exc:
                raise errors.bad_request(
                    f"cannot read token file {token_file}: {exc}",
                    field="token_file",
                    hint="Create a readable token file and pass --token-file.",
                    msg_key="err.E9001.token_file_read",
                    params={"path": str(token_file), "error": str(exc)},
                ) from exc
        self.token = token or ""
        self.timeout = timeout

    # ---------------------------------------------------------------- transport
    def _headers(self) -> dict:
        from ..i18n import get_locale

        h = {"Accept-Language": get_locale()}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url, headers=self._headers(), timeout=self.timeout, trust_env=False
        )

    def _request(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            with self._client() as c:
                r = c.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise errors.remote_unreachable(self.base_url, str(exc)) from exc
        if r.status_code in (401, 403):
            raise errors.unauthorized(_detail(r))
        if r.status_code == 404:
            raise errors.remote_not_found(path)
        if r.status_code >= 400:
            d = _json(r)
            raise errors.LfdtdError(
                d.get("code", "E9001"),
                d.get("message", r.text),
                hint=d.get("suggested_fix"),
                field=d.get("field"),
            )
        return r

    # ---------------------------------------------------------------- endpoints
    def capabilities(self) -> dict:
        return _json(self._request("GET", "/v1/capabilities"))

    def upload_asset(self, path: str, name: str | None = None) -> dict:
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise errors.file_missing(path, t("noun.asset_file"))
        with open(path, "rb") as f:
            data = f.read()
        fname = name or os.path.basename(path)
        r = self._request(
            "POST", "/v1/assets", files={"file": (fname, data, "application/octet-stream")}
        )
        return _json(r)

    def asset_layout(self, asset_id: str, budget: int = 300_000) -> dict:
        return _json(
            self._request("GET", f"/v1/assets/{asset_id}/layout", params={"budget": budget})
        )

    def delete_asset(self, asset_id: str) -> dict:
        return _json(self._request("DELETE", f"/v1/assets/{asset_id}"))

    def scaffold(self, req: dict) -> dict:
        return _json(self._request("POST", "/v1/scaffold", json=req))

    def validate(self, req: dict) -> dict:
        return _json(self._request("POST", "/v1/validate", json=req))

    def submit(
        self,
        spec,
        execution_request: dict | None = None,
        kernel: dict | None = None,
        idempotency_key: str | None = None,
    ) -> dict:
        """Upload local file refs, rewrite to asset:<sha256>, POST /v1/jobs."""
        spec = self._assetize(spec)
        body = {
            "spec": dumps_spec(spec),
            "execution_request": execution_request or {},
            "kernel": kernel,
            "idempotency_key": idempotency_key,
        }
        return _json(self._request("POST", "/v1/jobs", json=body))

    def jobs(self, limit: int = 50) -> list[dict]:
        return _json(self._request("GET", "/v1/jobs", params={"limit": limit})).get("jobs", [])

    def job(self, job_id: str) -> dict:
        return _json(self._request("GET", f"/v1/jobs/{job_id}"))

    def cancel(self, job_id: str) -> dict:
        return _json(self._request("POST", f"/v1/jobs/{job_id}/cancel"))

    def delete(self, job_id: str) -> dict:
        return _json(self._request("DELETE", f"/v1/jobs/{job_id}"))

    def result(self, job_id: str, port: str | None = None) -> dict:
        params = {"port": port} if port else {}
        return _json(self._request("GET", f"/v1/jobs/{job_id}/result", params=params))

    def artifacts(self, job_id: str) -> list[dict]:
        return _json(self._request("GET", f"/v1/jobs/{job_id}/artifacts")).get("files", [])

    def artifact(self, job_id: str, rel: str) -> bytes:
        return self._request("GET", f"/v1/jobs/{job_id}/artifacts/{quote(rel, safe='/')}").content

    def fields(self, job_id: str, port: str | None = None) -> dict:
        params = {"port": port} if port else {}
        return _json(self._request("GET", f"/v1/jobs/{job_id}/fields", params=params))

    def events(self, job_id: str):
        """Yield parsed SSE event dicts until the stream closes."""
        try:
            with self._client() as c, c.stream("GET", f"/v1/jobs/{job_id}/events") as r:
                if r.status_code in (401, 403):
                    raise errors.unauthorized(t("err.reason.sse_rejected"))
                if r.status_code == 404:
                    raise errors.remote_not_found(job_id)
                if r.status_code >= 400:
                    raise errors.LfdtdError(
                        "E9001",
                        f"SSE stream failed: HTTP {r.status_code}",
                        hint="The job events endpoint returned an error; check the job id.",
                        msg_key="err.E9001.sse_failed",
                        params={"status": str(r.status_code)},
                    )
                for line in r.iter_lines():
                    if line.startswith("data:"):
                        payload = line[len("data:") :].strip()
                        if payload:
                            yield json.loads(payload)
        except httpx.HTTPError as exc:
            raise errors.remote_unreachable(self.base_url, str(exc)) from exc

    def wait(self, job_id: str, timeout: float | None = None, poll: float = 1.0) -> dict:
        """Block until terminal state. Raises TimeoutError on timeout (CLI exit 6)."""
        t0 = time.monotonic()
        while True:
            st = self.job(job_id)
            if st.get("state") in TERMINAL_STATES:
                return st
            if timeout is not None and time.monotonic() - t0 >= timeout:
                raise TimeoutError(f"job {job_id} still {st.get('state')} after {timeout}s")
            time.sleep(poll)

    def fetch(self, job_id: str, dest: str) -> list[str]:
        """Download all artifacts into ``dest`` preserving relative paths (contained)."""
        base = os.path.abspath(dest)
        os.makedirs(base, exist_ok=True)
        written = []
        for f in self.artifacts(job_id):
            rel = f["rel"]
            norm = os.path.normpath(rel)
            if os.path.isabs(norm) or norm == ".." or norm.startswith(".." + os.sep):
                raise errors.bad_request(
                    f"artifact path escapes destination: {rel}",
                    hint="The server listing contained an unsafe relative path.",
                    msg_key="err.E9001.artifact_escape",
                    params={"rel": rel},
                )
            target = os.path.abspath(os.path.join(base, norm))
            if not target.startswith(base + os.sep):
                raise errors.bad_request(
                    f"artifact path escapes destination: {rel}",
                    msg_key="err.E9001.artifact_escape",
                    params={"rel": rel},
                )
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as fh:
                fh.write(self.artifact(job_id, rel))
            written.append(target)
        return written

    # ---------------------------------------------------------------- asset rewrite
    def _assetize(self, spec) -> SimulationSpec:
        """Accept a path, SimulationSpec, or spec dict; upload local refs once.

        Already-assetized refs (``asset:<sha256>``) are left untouched, so calling
        this on an already-assetized spec is a no-op (no duplicate uploads).
        """
        if isinstance(spec, str):
            spec = load_spec(spec)
        elif isinstance(spec, dict):
            spec = SimulationSpec.model_validate(spec)
        lay = spec.geometry.layout
        if lay.gds and not lay.gds.startswith("asset:"):
            info = self.upload_asset(spec.resolve(lay.gds))
            lay.gds = f"asset:{info['sha256']}"
            lay.sha256 = info["sha256"]
        mesh = spec.grid.mesh
        if mesh.lines_file and not mesh.lines_file.startswith("asset:"):
            info = self.upload_asset(spec.resolve(mesh.lines_file))
            mesh.lines_file = f"asset:{info['sha256']}"
        mats = spec.geometry.materials
        fit = str((mats or {}).get("fit_file", "builtin:palik_v1"))
        if not fit.startswith(("builtin:", "asset:")):
            info = self.upload_asset(spec.resolve(fit))
            mats["fit_file"] = f"asset:{info['sha256']}"
            mats["sha256"] = info["sha256"]
        return spec


def _json(r: httpx.Response) -> dict:
    try:
        return r.json()
    except ValueError:
        return {}


def _detail(r: httpx.Response) -> str:
    d = _json(r)
    return d.get("message") or r.text or f"HTTP {r.status_code}"
