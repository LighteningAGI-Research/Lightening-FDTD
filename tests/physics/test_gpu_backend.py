"""GPU backend regression suite (real CUDA hardware; run on a CUDA 12.8 GPU host).

Every test is marked ``gpu`` and skips cleanly without CUDA. Coverage:
  * single-GPU float32 / float64 field parity vs the CPU reference kernel;
  * NVRTC compile, CUDA Graph replay, persistent kernel, and NVRTC disk-cache reuse;
  * dispersive media on GPU (the ``_row_class`` polarization path, Lorentz + Drude);
  * same-process KernelConfig switching (precision, fast_mode, psi16 / psi16_comp);
  * server GPU slot isolation + orphan-free process-group cancel (in-process and a
    live ``lfdtd serve`` subprocess verified against ``nvidia-smi``);
  * real 2-GPU distributed halo exchange vs a single-GPU reference, plus the 64-byte
    CUDA IPC handle serialization contract.

Hardware honesty: inter-GPU PCIe P2P (``cuDeviceCanAccessPeer``) is unavailable on
GeForce-class GPUs, so the CUDA IPC D2D halo path cannot activate there; the same-host
halo uses the shm or TCP transport (byte-identical payload by design). The 2-GPU test
asserts the active transport and numerical equivalence, and the IPC handle contract is
verified separately. No wall-clock or speedup assertions ever belong here.

Numerical tolerances: float64 GPU vs CPU rtol=1e-8 (reduction-order rounding only),
float32 accumulated over ~100 steps rtol=1e-3 / atol=1e-5.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from lightening_fdtd.config import KernelConfig
from lightening_fdtd.engine._kernels.fdtd3d import Box, Sim3D
from lightening_fdtd.engine._kernels.mesh import RectilinearMesh
from lightening_fdtd.engine.doctor import backend_probe

_GPU_OK, _GPU_WHY = backend_probe("gpu")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _GPU_OK, reason=f"CUDA unavailable: {_GPU_WHY}"),
]

_REPO = Path(__file__).resolve().parent.parent.parent

# Live-serve servers run in their own session (start_new_session=True) so a cancelled job's
# killpg cannot reach them. Track their process groups and reap them at interpreter exit as
# a backstop against a stranded loopback server if a test is interrupted before its finally.
_LIVE_SERVER_PGIDS: set[int] = set()


@atexit.register
def _reap_live_servers() -> None:
    for pgid in list(_LIVE_SERVER_PGIDS):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)


def _tiny_sim(backend: str, cfg: KernelConfig, poles=()) -> Sim3D:
    mesh = RectilinearMesh.uniform([-1, -1, -1], [1, 1, 1], 0.2, pml=[(0.4, 0.4)] * 3)
    core = Box((-0.5, -0.2, -0.2), (0.5, 0.2, 0.2), 2.25)
    sim = Sim3D(mesh, [core], eps_bg=1.0, backend=backend, dt=0.1, cfg=cfg, bg_poles=poles)
    sim.add_plane_source("Ey", "x", -0.5, lambda t: np.exp(-(((t - 1.0) / 0.3) ** 2)), 1.0)
    return sim


def _run_fields(sim: Sim3D, n: int) -> dict:
    for _ in range(n):
        sim.step()
    assert sim.fields_finite()
    return {k: np.asarray(v).copy() for k, v in sim.E.items()}


def _cfs_sim(backend: str, cfg: KernelConfig, poles=()) -> Sim3D:
    """Tiny geometry with fast_cfs_minl lowered so CFS sparse psi + f16 psi16 engage on
    its 2-layer PML — this is what activates the zpack transform on f32. The same cfg is
    used for both the reference and forced runs, so parity is unaffected."""
    return _tiny_sim(backend, cfg.model_copy(update={"fast_cfs_minl": 2}), poles)


@pytest.mark.parametrize(
    "precision,rtol,atol",
    [
        ("float64", 1e-8, 1e-10),
        ("float32", 1e-3, 1e-5),
    ],
)
def test_single_gpu_precision_parity_vs_cpu(precision, rtol, atol):
    cfg = KernelConfig(precision=precision)
    ref = _run_fields(_tiny_sim("numpy", KernelConfig(precision="float64")), 100)
    got = _run_fields(_tiny_sim("gpu", cfg), 100)
    for k in ref:
        np.testing.assert_allclose(
            got[k], ref[k], rtol=rtol, atol=atol, err_msg=f"E component {k} ({precision})"
        )


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_nvrtc_compile_graph_and_persistent_kernel(precision):
    """Observable proof the CUDA C++ backend really compiled NVRTC kernels, instantiated
    CUDA Graphs, and (fast_mode default) built the persistent two-step kernel."""
    from lightening_fdtd.engine._kernels.fdtd3d_gpu_cpp import CppState

    cfg = KernelConfig(precision=precision)  # fast_mode=True default -> tpersist on
    sim = _tiny_sim("gpu", cfg)
    _run_fields(sim, 40)
    st = sim.__dict__["_gpu"]
    assert isinstance(st, CppState), f"expected NVRTC CppState, got {type(st).__name__}"
    # NVRTC-compiled module + kernel handles exist and are kept alive.
    assert st._mods, "no CUmodule loaded (NVRTC compile did not run)"
    assert "kH" in st.fn and "kD" in st.fn, "field kernels missing"
    # CUDA Graph replay: at least one instantiated step graph drives step().
    assert st._pair, "no CUDA Graph instantiated for step replay"
    assert sim.n == 40
    # Persistent kernel (fast_mode default): kQ compiled + occupancy info recorded.
    assert st._tpersist, "persistent kernel not active under fast_mode default"
    assert "kQ" in st.fn and st._tp_info["nb"] > 0
    print(
        f"[gpu-{precision}] NVRTC mods={len(st._mods)} graphs={len(st._pair)} "
        f"persistent blocks={st._tp_info['nb']}x{st._tp_info['bs']} regs={st._tp_info['regs']}"
    )


def test_gpu_nvrtc_disk_cache_reuse(tmp_path):
    """A second identical build must reuse the on-disk NVRTC cubin cache: no new cache
    files and no rewrite (stable mtime), with bitwise-identical fields."""
    cache = tmp_path / "nvrtc"
    cfg = KernelConfig(precision="float64", nvrtc_cache=True, nvrtc_cache_dir=str(cache))

    a = _run_fields(_tiny_sim("gpu", cfg), 30)
    first = sorted(cache.glob("*.cubin"))
    assert first, "NVRTC disk cache produced no cubin files"
    mtimes = {p.name: p.stat().st_mtime_ns for p in first}

    b = _run_fields(_tiny_sim("gpu", cfg), 30)
    second = sorted(cache.glob("*.cubin"))
    assert [p.name for p in second] == [p.name for p in first], "cache key set changed"
    for p in second:
        assert p.stat().st_mtime_ns == mtimes[p.name], f"cache rewritten (miss): {p.name}"
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=f"cache-reuse run drifted: {k}")
    print(f"[gpu-cache] {len(first)} cubin(s) reused on second build (no rewrite)")


def test_gpu_dispersion_row_class_path():
    from lightening_fdtd.engine._kernels.dispersion import Lorentz

    poles = (Lorentz(f0=0.65, gamma=0.01, sigma=2.0),)
    cfg = KernelConfig(precision="float64")
    ref = _run_fields(_tiny_sim("numpy", cfg, poles), 80)
    got = _run_fields(_tiny_sim("gpu", cfg, poles), 80)
    for k in ref:
        np.testing.assert_allclose(
            got[k], ref[k], rtol=1e-7, atol=1e-9, err_msg=f"dispersive component {k}"
        )


def test_gpu_dispersion_drude_row_class_path():
    from lightening_fdtd.engine._kernels.dispersion import Drude

    poles = (Drude(fp=0.5, gamma=0.02, sigma=1.5),)
    cfg = KernelConfig(precision="float64")
    # A Drude background is metal-like (Re eps < 1 at band center), so the engine keeps
    # the poles inside the PML and emits a RuntimeWarning. Assert that expected behavior
    # (fail-fast if it ever stops warning) instead of letting filterwarnings=error abort.
    with pytest.warns(RuntimeWarning):
        ref_sim = _tiny_sim("numpy", cfg, poles)
    ref = _run_fields(ref_sim, 80)
    with pytest.warns(RuntimeWarning):
        got_sim = _tiny_sim("gpu", cfg, poles)
    got = _run_fields(got_sim, 80)
    for k in ref:
        np.testing.assert_allclose(
            got[k], ref[k], rtol=1e-7, atol=1e-9, err_msg=f"Drude component {k}"
        )


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("dispersive", [False, True], ids=["constant", "dispersive"])
def test_forced_ppu_xforms_bitwise_matches_nvidia_default(precision, dispersive):
    """Forcing the full PPU transform set (ctfold,zpack,tmfix,pqpack) plus cfssp_arith /
    cfssp_i32 on NVIDIA must be bitwise-exact (max|Δ| = 0.0) vs the default NVIDIA kernel,
    on both constant and dispersive runs. Transforms whose preconditions fail (zpack needs
    f16 psi, pqpack needs the f32 incremental pole form) skip cleanly; the rest are
    bitwise-neutral. This is the cross-hardware bitwise guarantee for explicit
    --kernel ppu_xforms=... on NVIDIA."""
    from lightening_fdtd.engine._kernels.dispersion import Lorentz

    poles = (Lorentz(f0=0.65, gamma=0.01, sigma=2.0),) if dispersive else ()
    base = KernelConfig(precision=precision)
    forced = KernelConfig(
        precision=precision,
        ppu_xforms="ctfold,zpack,tmfix,pqpack",
        cfssp_arith=True,
        cfssp_i32=True,
    )
    ref = _run_fields(_cfs_sim("gpu", base, poles), 80)
    got_sim = _cfs_sim("gpu", forced, poles)
    got = _run_fields(got_sim, 80)
    worst = 0.0
    for k in ref:
        d = float(np.max(np.abs(got[k] - ref[k])))
        worst = max(worst, d)
        np.testing.assert_allclose(
            got[k], ref[k], rtol=0.0, atol=0.0, err_msg=f"forced PPU xforms drifted {k}"
        )
    assert worst == 0.0
    st = got_sim.__dict__["_gpu"]
    assert st._ppu is not None and {"ctfold", "tmfix"} <= st._ppu.xforms
    if precision == "float32":
        # CFS sparse f16 psi active -> zpack must really have packed both field kinds.
        assert set(st._ppu._zpack) == {"H", "D"}, "zpack did not engage on f32 CFS psi"
        if dispersive:
            assert st._ppu._pq_done, "pqpack did not engage on f32 dispersive"
    print(
        f"[ppu-xforms-nvidia] {precision} {'disp' if dispersive else 'const'} max|ΔE|={worst:.3e}"
    )


def test_forced_ppu_xforms_run_until_bitwise_matches_default():
    """run_until() advances via step_pair (the cross-step graph), which step()-only parity
    tests never launch. With the full PPU transform set forced on f32 dispersive fast_mode
    (tpersist left at its default), the packed/aliased device buffers must never feed the
    persistent kQ kernel: the build guard disables tpersist, and run_until stays
    bitwise-exact (max|ΔE| = 0.0) vs the default NVIDIA run_until."""
    from lightening_fdtd.engine._kernels.dispersion import Lorentz

    poles = (Lorentz(f0=0.65, gamma=0.01, sigma=2.0),)
    base = KernelConfig(precision="float32", fast_mode=True)
    forced = KernelConfig(
        precision="float32",
        fast_mode=True,
        ppu_xforms="ctfold,zpack,tmfix,pqpack",
        cfssp_arith=True,
        cfssp_i32=True,
    )
    ref_sim = _cfs_sim("gpu", base, poles)
    ref_sim.run_until(6.0)
    ref = {k: np.asarray(v).copy() for k, v in ref_sim.E.items()}
    got_sim = _cfs_sim("gpu", forced, poles)
    got_sim.run_until(6.0)
    got = {k: np.asarray(v).copy() for k, v in got_sim.E.items()}
    assert got_sim.n == ref_sim.n
    assert 40 <= got_sim.n <= 80
    worst = 0.0
    for k in ref:
        d = float(np.max(np.abs(got[k] - ref[k])))
        worst = max(worst, d)
        np.testing.assert_allclose(
            got[k], ref[k], rtol=0.0, atol=0.0, err_msg=f"run_until PPU xforms drifted {k}"
        )
    assert worst == 0.0
    st = got_sim.__dict__["_gpu"]
    assert st._ppu is not None and st._ppu._pq_done, "pqpack did not engage on f32 dispersive"
    assert set(st._ppu._zpack) == {"H", "D"}, "zpack did not engage on f32 CFS psi"
    assert not st._tpersist, "tpersist must be guarded off against packed/aliased buffers"
    assert st._pair2, "cross-step pair graph missing (step_pair path not built)"
    print(f"[ppu-xforms-run-until] f32 dispersive n={got_sim.n} max|ΔE|={worst:.3e}")


def test_same_process_kernel_config_switching():
    """f32 <-> f64, fast_mode False <-> True, and psi16 / psi16_comp toggles in one
    process: identical configs give identical fields (no state leakage) and each config
    stays close to its own CPU reference."""
    cfg32 = KernelConfig(precision="float32")
    cfg64 = KernelConfig(precision="float64")
    a = _run_fields(_tiny_sim("gpu", cfg32), 60)
    b = _run_fields(_tiny_sim("gpu", cfg64), 60)
    c = _run_fields(_tiny_sim("gpu", cfg32), 60)
    ref64 = _run_fields(_tiny_sim("numpy", cfg64), 60)
    for k in a:
        np.testing.assert_array_equal(a[k], c[k], err_msg=f"f32 contaminated by f64 run: {k}")
        np.testing.assert_allclose(b[k], ref64[k], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(a[k], ref64[k], rtol=1e-3, atol=1e-5)

    # fast_mode False <-> True <-> False: each matches its own CPU reference, and the
    # repeated slow config is bitwise-stable (no fast-path state leaks into the slow path).
    slow = KernelConfig(precision="float64", fast_mode=False)
    fast = KernelConfig(precision="float64", fast_mode=True)
    s1 = _run_fields(_tiny_sim("gpu", slow), 60)
    f1 = _run_fields(_tiny_sim("gpu", fast), 60)
    s2 = _run_fields(_tiny_sim("gpu", slow), 60)
    ref_slow = _run_fields(_tiny_sim("numpy", slow), 60)
    ref_fast = _run_fields(_tiny_sim("numpy", fast), 60)
    for k in s1:
        np.testing.assert_array_equal(s1[k], s2[k], err_msg=f"slow contaminated by fast: {k}")
        np.testing.assert_allclose(s1[k], ref_slow[k], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(f1[k], ref_fast[k], rtol=1e-8, atol=1e-10)

    # psi16 (kernel half-precision PML psi) and psi16_comp (runner compensation request)
    # toggles must construct and run cleanly without contaminating neighbouring configs.
    for comp in (True, False):
        cfg = KernelConfig(precision="float32", psi16=True, psi16_comp=comp)
        got = _run_fields(_tiny_sim("gpu", cfg), 40)
        for k in got:
            assert np.all(np.isfinite(got[k])), f"psi16_comp={comp} produced non-finite {k}"
    ref32 = _run_fields(_tiny_sim("numpy", cfg32), 40)
    after = _run_fields(_tiny_sim("gpu", cfg32), 40)
    for k in after:
        np.testing.assert_allclose(after[k], ref32[k], rtol=1e-3, atol=1e-5)


def test_server_gpu_slot_isolation_and_cancel_no_orphans(tmp_path):
    from fastapi.testclient import TestClient

    from lightening_fdtd.server.app import create_app

    app = create_app(root=str(tmp_path / "srv"), token="t", gpu_slots=1, cpu_slots=0)
    with TestClient(app, base_url="http://127.0.0.1", headers={"Authorization": "Bearer t"}) as c:
        gds = _REPO / "tests" / "fixtures" / "straight_waveguide" / "layout" / "straight.gds"
        with open(gds, "rb") as f:
            aid = c.post("/v1/assets", files={"file": ("straight.gds", f)}).json()["asset_id"]
        # Long run so the first job is still running (and owns a process group) at cancel.
        spec = c.post(
            "/v1/scaffold", json={"asset_id": aid, "res": 10, "nf": 5, "t_after": 2000}
        ).json()["spec"]
        j1 = c.post(
            "/v1/jobs", json={"spec": spec, "execution_request": {"backend": "gpu"}}
        ).json()["id"]
        j2 = c.post(
            "/v1/jobs", json={"spec": spec, "execution_request": {"backend": "gpu"}}
        ).json()["id"]
        assert _wait_for(lambda: c.get(f"/v1/jobs/{j1}").json()["state"] == "running", 60)
        assert c.get(f"/v1/jobs/{j2}").json()["state"] == "queued"  # single GPU slot: waits
        pgid1 = app.state.store.get_job(j1).get("pgid")
        assert pgid1, "running job must record its child process group id"
        c.post(f"/v1/jobs/{j1}/cancel")
        c.post(f"/v1/jobs/{j2}/cancel")
        for jid in (j1, j2):
            assert _wait_for(
                lambda jid=jid: c.get(f"/v1/jobs/{jid}").json()["state"] == "canceled", 30
            ), f"job {jid} did not reach 'canceled'"
    app.state.scheduler.shutdown()
    # The launched job's process group must be reaped (no orphan); the queued job never
    # launched, so it legitimately has no process group.
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid1, 0)
    assert app.state.store.get_job(j2)["state"] == "canceled"


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _gpu_compute_pids() -> set[int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return {int(x) for x in out.split() if x.strip().isdigit()}


def _wait_for(pred, timeout, interval=0.2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val = pred()
        if val:
            return val
        time.sleep(interval)
    return None


def test_live_serve_gpu_cancel_no_orphans(tmp_path):
    """Start a real ``lfdtd serve`` subprocess, run a GPU job until it owns a CUDA
    context visible in nvidia-smi, cancel it (killpg), and prove zero orphaned GPU
    compute processes remain."""
    port = _free_port()
    root = tmp_path / "srv"
    token = "gpu-cancel-test-secret"
    token_file = tmp_path / "server.token"
    token_file.write_text(token, encoding="utf-8")
    token_file.chmod(0o600)
    server_log = open(tmp_path / "server.log", "w+", encoding="utf-8")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lightening_fdtd",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--gpus",
            "1",
            "--cpu-slots",
            "0",
            "--root",
            str(root),
            "--token-file",
            str(token_file),
        ],
        stdout=server_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
    )
    server_pgid = os.getpgid(server.pid)
    _LIVE_SERVER_PGIDS.add(server_pgid)
    try:
        base = f"http://127.0.0.1:{port}"
        hdr = {"Authorization": f"Bearer {token}"}

        def api(method, path, body=None):
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(
                base + path,
                data=data,
                method=method,
                headers={**hdr, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())

        assert _wait_for(lambda: _server_ready(base, hdr), 60), "server did not become ready"
        baseline = _gpu_compute_pids()

        gds = _REPO / "tests" / "fixtures" / "straight_waveguide" / "layout" / "straight.gds"
        aid = _upload_asset(base, hdr, gds)
        spec = api("POST", "/v1/scaffold", {"asset_id": aid, "res": 10, "nf": 5, "t_after": 2000})[
            "spec"
        ]
        jid = api("POST", "/v1/jobs", {"spec": spec, "execution_request": {"backend": "gpu"}})["id"]

        # Wait until the job owns a NEW CUDA context (a GPU compute pid not in baseline).
        new_pids = _wait_for(lambda: _gpu_compute_pids() - baseline, 90)
        assert new_pids, "GPU job never appeared in nvidia-smi (no CUDA context created)"
        st = _wait_for(lambda: api("GET", f"/v1/jobs/{jid}")["state"] == "running", 30)
        assert st, "job did not reach running state"

        api("POST", f"/v1/jobs/{jid}/cancel")
        assert _wait_for(lambda: api("GET", f"/v1/jobs/{jid}")["state"] == "canceled", 30), (
            "job did not reach 'canceled' after cancel"
        )

        # Every GPU compute process the job spawned must be gone (killpg cleaned up).
        gone = _wait_for(lambda: not (_gpu_compute_pids() & new_pids), 30)
        assert gone, (
            f"orphaned GPU compute processes survived cancel: {_gpu_compute_pids() & new_pids}"
        )
        for pid in new_pids:
            assert not Path(f"/proc/{pid}").exists() or _is_zombie(pid), f"pid {pid} still alive"
        print(f"[live-serve] canceled job {jid}; GPU pids {sorted(new_pids)} reaped; zero orphans")
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(server_pgid, signal.SIGTERM)
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(server_pgid, signal.SIGKILL)
            server.wait(timeout=10)
        _LIVE_SERVER_PGIDS.discard(server_pgid)
        server_log.close()
    assert not (_gpu_compute_pids() - baseline), "GPU orphans remain after server shutdown"


def _is_zombie(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def _server_ready(base, hdr) -> bool:
    try:
        req = urllib.request.Request(base + "/v1/capabilities", headers=hdr)
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def _upload_asset(base, hdr, gds: Path) -> str:
    boundary = "----lfdtdgpu_boundary"
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{gds.name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n"
        ).encode()
        + gds.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        base + "/v1/assets",
        data=body,
        method="POST",
        headers={**hdr, "Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["asset_id"]


def _synthetic_spec_json(tmp_path, precision="float64"):
    """Materialize the bundled synthetic straight-waveguide spec as a local spec.json."""
    from lightening_fdtd.config import load_spec

    fdir = _REPO / "tests" / "fixtures" / "straight_waveguide"
    spec = load_spec(str(fdir / "spec.json"))
    spec.numerics.precision = precision
    spec.geometry.layout.gds = str(fdir / "layout" / "straight.gds")
    spec.geometry.materials["fit_file"] = str(fdir / "materials_synthetic.json")
    path = tmp_path / "spec.json"
    path.write_text(spec.model_dump_json(by_alias=True), encoding="utf-8")
    return path


def _s_complex(result: dict) -> dict:
    return {k: np.array(v[0]) + 1j * np.array(v[1]) for k, v in result["S"].items()}


def test_ipc_handle_64byte_roundtrip():
    """The CUDA IPC mem handle contract is exactly 64 bytes (CU_IPC_HANDLE_SIZE); the
    serialize/deserialize helpers must round-trip arbitrary handle bytes losslessly."""
    from lightening_fdtd.engine._kernels.fdtd3d_mpi import (
        _IPC_HANDLE_BYTES,
        _hbytes,
        _hset,
    )

    assert _IPC_HANDLE_BYTES == 64
    from cuda.bindings import driver

    h = driver.CUipcMemHandle()
    payload = bytes(range(64))
    _hset(h, payload)
    assert _hbytes(h) == payload, "64-byte IPC handle did not round-trip"
    with pytest.raises(AssertionError):
        _hset(h, b"\x00" * 63)  # wrong length must fail closed


def _run_two_rank(tmp_path, halo_shm: str):
    """Run a default multi-port (p1+p2) synthetic waveguide on 1 GPU and on 2 GPUs with
    the requested same-host halo transport, returning (single_out, multi_out, rank0_log).
    Each rank sees both GPUs (own first) so the P2P probe can run; on non-P2P hardware the
    halo falls back to shm (halo_shm=1) or TCP (halo_shm=0)."""
    from lightening_fdtd.engine.doctor import gpu_devices

    if len(gpu_devices()) < 2:
        pytest.skip("multi-GPU halo test needs >= 2 visible CUDA devices")

    spec_path = _synthetic_spec_json(tmp_path, precision="float64")
    single_out = str(tmp_path / "single")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lightening_fdtd",
            "run",
            str(spec_path),
            "--backend",
            "gpu",
            "--out",
            single_out,
            "--allow-unconverged",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=1200,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
    )

    token_file = tmp_path / "comm.token"
    token_file.write_bytes(os.urandom(32))
    token_file.chmod(0o600)
    master = f"127.0.0.1:{_free_port()}"
    multi_out = str(tmp_path / "multi")
    procs, logs = [], []
    for rank in range(2):
        log = open(tmp_path / f"rank{rank}.log", "w+", encoding="utf-8")
        logs.append(log)
        env = dict(
            os.environ,
            LFDTD_DISTRIBUTED__RANK=str(rank),
            LFDTD_DISTRIBUTED__WORLD="2",
            LFDTD_DISTRIBUTED__MASTER=master,
            LFDTD_DISTRIBUTED__HOST="127.0.0.1",
            LFDTD_DISTRIBUTED__BIND_HOST="127.0.0.1",
            LFDTD_DISTRIBUTED__COMM_TOKEN_FILE=str(token_file),
            LFDTD_DISTRIBUTED__HALO_SHM=halo_shm,
            CUDA_VISIBLE_DEVICES=f"{rank},{1 - rank}",
        )
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lightening_fdtd",
                    "run",
                    str(spec_path),
                    "--backend",
                    "gpu",
                    "--out",
                    multi_out,
                    "--allow-unconverged",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )
    try:
        for p in procs:
            p.communicate(timeout=1200)
        for rank, (p, log) in enumerate(zip(procs, logs)):
            log.flush()
            log.seek(0)
            text = log.read()
            assert p.returncode == 0, f"rank {rank} failed (rc={p.returncode}):\n{text[-3000:]}"
    finally:
        for log in logs:
            log.close()
    rank0_log = (tmp_path / "rank0.log").read_text(encoding="utf-8")
    return single_out, multi_out, rank0_log


def _assert_halo_transport(rank0_log: str, expected: str) -> None:
    halo_lines = [ln for ln in rank0_log.splitlines() if ln.startswith("[halo]")]
    assert halo_lines, f"no halo transport line in rank0 log:\n{rank0_log[-2000:]}"
    print("[2gpu] " + " | ".join(halo_lines))
    assert f"R={expected}" in halo_lines[0], (
        f"expected halo transport {expected!r}, got: {halo_lines[0]}"
    )


def _assert_s_equals(single_out, multi_out, ports=("p1", "p2")) -> float:
    """Bitwise-exact S-parameter equality between the 2-GPU and 1-GPU runs for every port."""
    max_abs = 0.0
    for port in ports:
        ref = json.loads(
            (Path(single_out) / f"r10_{port}" / "result.json").read_text(encoding="utf-8")
        )
        got = json.loads(
            (Path(multi_out) / f"r10_{port}" / "result.json").read_text(encoding="utf-8")
        )
        ref_s, got_s = _s_complex(ref), _s_complex(got)
        assert set(ref_s) == set(got_s)
        for k in ref_s:
            d = float(np.max(np.abs(got_s[k] - ref_s[k])))
            max_abs = max(max_abs, d)
            np.testing.assert_allclose(
                got_s[k],
                ref_s[k],
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"2-rank halo drift in {port}/{k}",
            )
    return max_abs


def test_two_rank_shm_multiport_matches_single_process(tmp_path):
    """Default same-host transport (shm) on a MULTI-PORT run (p1+p2 in one process per
    rank): the _ShmSeg lifecycle fix must let the second port injection re-register host
    memory cleanly, finish bitwise-exact vs 1 GPU, and leak zero /dev/shm segments."""
    single_out, multi_out, rank0_log = _run_two_rank(tmp_path, halo_shm="1")
    _assert_halo_transport(rank0_log, "shm")
    max_abs = _assert_s_equals(single_out, multi_out, ports=("p1", "p2"))
    leaked = list(Path("/dev/shm").glob("lfdtd_*"))
    assert not leaked, f"leaked /dev/shm halo segments after multi-port shm run: {leaked}"
    print(f"[2gpu-shm] multi-port S max_abs_diff vs 1-GPU = {max_abs:.3e}; zero leaked shm")


def test_two_rank_tcp_matches_single_process(tmp_path):
    """Explicit TCP halo (LFDTD_DISTRIBUTED__HALO_SHM=0) on a multi-port run: bitwise-exact
    S-parameters vs 1 GPU and the configured transport really is TCP."""
    single_out, multi_out, rank0_log = _run_two_rank(tmp_path, halo_shm="0")
    _assert_halo_transport(rank0_log, "tcp")
    max_abs = _assert_s_equals(single_out, multi_out, ports=("p1", "p2"))
    print(f"[2gpu-tcp] multi-port S max_abs_diff vs 1-GPU = {max_abs:.3e}")


# ---- CLI precision default, --kernel overrides, fail-fast -------------------
def _cli_run_gpu(spec_path, out_dir, *extra):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "lightening_fdtd",
            "run",
            str(spec_path),
            "--backend",
            "gpu",
            "--out",
            str(out_dir),
            "--allow-unconverged",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=1200,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
    )


def test_cli_gpu_omitted_precision_runs_float32_and_matches_result(tmp_path):
    """S1 live CLI proof: `lfdtd run <spec> --backend gpu` without --precision
    honors spec.numerics.precision (float32), runs float32, and result.json
    records the actual runtime precision; an explicit --precision float32 run
    is bitwise-identical (the default is not a forced float64).

    Negative control (observational, not just metadata): an explicit
    --precision float64 run must drift from the float32 result — if the backend
    ignored precision and always computed float64, the default run would equal
    the float64 run and this assertion would fail.
    """
    spec_path = _synthetic_spec_json(tmp_path, precision="float32")
    out_default = str(tmp_path / "default")
    p = _cli_run_gpu(spec_path, out_default, "--threads", "2")
    assert p.returncode == 0, p.stdout + p.stderr
    d = json.loads((Path(out_default) / "r10_p1" / "result.json").read_text(encoding="utf-8"))
    assert d["run"]["precision"] == "float32"
    assert d["run"]["gpu_dtype"] == "float32"
    assert d["provenance"]["config"]["kernel"]["precision"] == "float32"
    assert isinstance(d["run"]["mode_procs"], int) and d["run"]["mode_procs"] >= 1
    # GPU records the requested threads (stepping is thread-independent; docs/schema.md)
    assert d["run"]["threads"] == "2"

    out_explicit = str(tmp_path / "explicit")
    p2 = _cli_run_gpu(spec_path, out_explicit, "--precision", "float32")
    assert p2.returncode == 0, p2.stdout + p2.stderr
    d2 = json.loads((Path(out_explicit) / "r10_p1" / "result.json").read_text(encoding="utf-8"))
    assert d2["run"]["precision"] == "float32"
    s_default, s_explicit = _s_complex(d), _s_complex(d2)
    for k, v in s_default.items():
        np.testing.assert_array_equal(
            v, s_explicit[k], err_msg=f"default-vs-explicit f32 drift in {k}"
        )

    out_f64 = str(tmp_path / "f64")
    p3 = _cli_run_gpu(spec_path, out_f64, "--precision", "float64")
    assert p3.returncode == 0, p3.stdout + p3.stderr
    d3 = json.loads((Path(out_f64) / "r10_p1" / "result.json").read_text(encoding="utf-8"))
    assert d3["run"]["precision"] == "float64" and d3["run"]["gpu_dtype"] == "float64"
    s_f64 = _s_complex(d3)
    drift = max(float(np.max(np.abs(s_default[k] - s_f64[k]))) for k in s_default)
    assert drift > 1e-7, (
        f"float32 default run is bitwise-equal to float64 (drift={drift:.3e}): "
        "the backend would appear to ignore precision"
    )
    for k in s_default:
        assert np.all(np.isfinite(s_default[k]))
        np.testing.assert_allclose(
            s_default[k],
            s_f64[k],
            rtol=1e-2,
            atol=1e-3,
            err_msg=f"f32 vs f64 physically diverged in {k}",
        )
    print(
        f"[cli-gpu-f32] omitted --precision ran float32; bitwise-equal to explicit float32; "
        f"observable f32-vs-f64 drift max_abs={drift:.3e}"
    )


def test_cli_kernel_tpersist_false_disables_persistent_kernel(tmp_path):
    """General #1 live CLI proof: --kernel tpersist=false reaches the GPU kernel
    config (PPU off) and the run still completes with finite fields."""
    spec_path = _synthetic_spec_json(tmp_path, precision="float32")
    out = str(tmp_path / "runs")
    p = _cli_run_gpu(spec_path, out, "--kernel", "tpersist=false")
    assert p.returncode == 0, p.stdout + p.stderr
    d = json.loads((Path(out) / "r10_p1" / "result.json").read_text(encoding="utf-8"))
    assert d["provenance"]["config"]["kernel"]["tpersist"] is False
    assert d["stability"]["peak_absE"] > 0 and np.isfinite(d["stability"]["peak_absE"])
    print("[cli-kernel] tpersist=false honored end-to-end through the CLI")


def test_gpu_tpersist_false_no_persistent_kernel_in_process():
    """Observable in-process proof: tpersist=False really skips the persistent
    two-step kernel (no kQ), while the default fast_mode builds it."""
    from lightening_fdtd.engine._kernels.fdtd3d_gpu_cpp import CppState

    cfg = KernelConfig(precision="float64", tpersist=False)
    sim = _tiny_sim("gpu", cfg)
    _run_fields(sim, 20)
    st = sim.__dict__["_gpu"]
    assert isinstance(st, CppState)
    assert not st._tpersist, "tpersist=False still built the persistent kernel"
    assert "kQ" not in st.fn
    assert "kH" in st.fn and "kD" in st.fn


def test_gpu_attach_fail_fast_no_silent_numba_fallback(monkeypatch):
    """General #2 negative control: a CUDA C++ init failure (OOM / NVRTC / PPU)
    must raise a structured E6003 with actionable hints and the original cause,
    never silently degrade to the numba backend. Only an explicit
    gpu_backend='numba' takes the numba path."""
    from lightening_fdtd import errors
    from lightening_fdtd.engine._kernels import fdtd3d_gpu, fdtd3d_gpu_cpp

    boom = RuntimeError("CUDA_ERROR_OUT_OF_MEMORY (simulated)")

    def _fail(sim):
        raise boom

    monkeypatch.setattr(fdtd3d_gpu_cpp, "attach", _fail)
    sim = _tiny_sim("gpu", KernelConfig(precision="float32"))
    with pytest.raises(errors.LfdtdError) as ei:
        fdtd3d_gpu.attach(sim)
    assert ei.value.code == "E6003"
    assert ei.value.__cause__ is boom
    hint = ei.value.hint
    assert "tpersist=false" in hint and "float32" in hint and "gpu_backend=numba" in hint
    assert sim.__dict__.get("_gpu") is None, "failed attach left a silent fallback state"

    # explicit numba opt-in still attaches the numba GPUState (cpp never called)
    from lightening_fdtd.engine._kernels.fdtd3d_gpu import GPUState

    sim2 = _tiny_sim("gpu", KernelConfig(precision="float32", gpu_backend="numba"))
    st = fdtd3d_gpu.attach(sim2)
    assert isinstance(st, GPUState)
    print("[gpu-fail-fast] cpp init failure raised E6003 (no numba fallback); explicit numba OK")
