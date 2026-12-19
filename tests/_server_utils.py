"""Shared helpers for server/client domain tests (GDS/spec fixtures, live server)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time


def make_gds(path) -> str:
    import gdstk

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell("TOP")
    cell.add(
        gdstk.Polygon([(-3.2, -0.25), (3.2, -0.25), (3.2, 0.25), (-3.2, 0.25)], layer=1, datatype=0)
    )
    lib.write_gds(str(path))
    return str(path)


def make_spec(tmp_path):
    """Scaffold a tiny 2-port straight-waveguide spec. Returns (gds_path, spec_path)."""
    from lightening_fdtd.client.local import LocalClient

    gds = make_gds(tmp_path / "dev.gds")
    spec_path, _ = LocalClient().scaffold(gds, str(tmp_path / "model"), res=10, nf=9, t_after=25)
    return gds, spec_path


def upload(client, gds) -> dict:
    with open(gds, "rb") as f:
        r = client.post("/v1/assets", files={"file": ("dev.gds", f, "application/octet-stream")})
    assert r.status_code == 200, r.text
    return r.json()


def scaffold_spec(client, asset_id) -> dict:
    r = client.post("/v1/scaffold", json={"asset_id": asset_id, "res": 10, "nf": 9, "t_after": 25})
    assert r.status_code == 200, r.text
    return r.json()["spec"]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_server(root, host="127.0.0.1", extra=None):
    """Launch a live `lfdtd serve` subprocess. Returns (proc, url, token, RemoteClient)."""
    from lightening_fdtd.client.remote import RemoteClient

    port = free_port()
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "lightening_fdtd",
        "serve",
        "--json",
        "--port",
        str(port),
        "--root",
        str(root),
        "--host",
        host,
        "--cpu-slots",
        "1",
    ]
    cmd += extra or []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rec = json.loads(proc.stdout.readline())
    url, token = rec["url"], rec["token"]
    rc = RemoteClient(url, token=token)
    for _ in range(150):
        try:
            rc.capabilities()
            break
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError("server died: " + proc.stderr.read()) from None
            time.sleep(0.2)
    return proc, url, token, rc


def stop_server(proc) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for s in (proc.stdout, proc.stderr):
        if s is not None:
            s.close()
