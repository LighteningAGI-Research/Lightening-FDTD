"""L1/L3 distributed tests: pure-data mode-plan freeze/thaw over real 2-rank TCP (F1),
cross-rank KernelConfig digest fail-fast (F6), and CPU-only kernel-source hash stability
across KernelConfig profiles (F6 / L3). No GPU, no pickle."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from lightening_fdtd.config import KernelConfig
from lightening_fdtd.engine import comm, runner
from lightening_fdtd.engine._kernels.dispersion import Drude, Lorentz
from lightening_fdtd.engine._kernels.modes3d import TabPulse
from lightening_fdtd.model import ports


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _geom(pid: str) -> ports.Geom:
    return ports.Geom(
        id=pid,
        axis="x",
        a=0,
        k=0,
        sign=1,
        lo={"x": None, "y": -1.0, "z": -1.0},
        hi={"x": None, "y": 1.0, "z": 1.0},
        win=(0, 2, 0, 2),
    )


def _live_plan(rank: int) -> dict:
    return {
        "cfg": KernelConfig(fast_mode=True, precision="float64"),
        "poles": (Lorentz(f0=0.65, gamma=0.01, sigma=2.0), Drude(fp=0.5, gamma=0.02, sigma=1.0)),
        "refmap": runner._RefMap([(_geom("p0"), _geom("p1"))], [np.arange(4, dtype=np.float64)]),
        "arr": np.arange(6, dtype=np.complex128).reshape(2, 3) + rank,
        "tup": (1, "x", 2.0),
        "intkey": {5: "a", 7: "b"},
        "rank": rank,
    }


def test_freeze_thaw_roundtrip_inprocess():
    plan = _live_plan(0)
    back = runner._thaw_live(runner._freeze_live(plan))
    assert isinstance(back["cfg"], KernelConfig)
    assert back["cfg"].digest() == plan["cfg"].digest()
    assert isinstance(back["poles"][0], Lorentz) and isinstance(back["poles"][1], Drude)
    assert back["poles"][0] == plan["poles"][0] and back["poles"][1] == plan["poles"][1]
    assert isinstance(back["refmap"], runner._RefMap)
    assert back["refmap"].geoms[0][0].id == "p0" and back["refmap"].geoms[0][1].id == "p1"
    assert np.array_equal(back["refmap"].lines[0], plan["refmap"].lines[0])
    assert np.array_equal(back["arr"], plan["arr"]) and back["arr"].dtype == np.complex128
    assert back["tup"] == (1, "x", 2.0) and back["intkey"] == {5: "a", 7: "b"}
    # the frozen payload must be safe-framable (no live objects / no pickle)
    frozen = runner._freeze_live(plan)
    assert np.array_equal(comm.decode(comm.encode(frozen))["arr"], plan["arr"])


def _plan_rank_worker(rank, size, master, token):
    c = comm.TcpComm(
        rank,
        size,
        master,
        host="127.0.0.1",
        token=token,
        bind_host="127.0.0.1",
        nstream=1,
        timeout=30,
    )
    frozen = runner._freeze_live(_live_plan(rank))
    gathered = c.allgather(frozen)
    other = runner._thaw_live(gathered[1 - rank])
    assert isinstance(other["cfg"], KernelConfig)
    assert other["cfg"].digest() == KernelConfig(fast_mode=True, precision="float64").digest()
    assert isinstance(other["poles"][0], Lorentz) and other["poles"][0].f0 == 0.65
    assert isinstance(other["poles"][1], Drude) and other["poles"][1].fp == 0.5
    assert isinstance(other["refmap"], runner._RefMap)
    assert other["refmap"].geoms[0][1].id == "p1"
    assert np.array_equal(
        other["arr"], np.arange(6, dtype=np.complex128).reshape(2, 3) + (1 - rank)
    )
    assert other["intkey"] == {5: "a", 7: "b"} and other["rank"] == 1 - rank
    c.Barrier()
    c.close()


def test_two_rank_modes_plan_freeze_thaw():
    ctx = mp.get_context("spawn")
    master = f"127.0.0.1:{_free_port()}"
    token = os.urandom(32)
    ps = [ctx.Process(target=_plan_rank_worker, args=(r, 2, master, token)) for r in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    assert [p.exitcode for p in ps] == [0, 0], [p.exitcode for p in ps]


def _digest_worker(rank, size, master, token, fast):
    c = comm.TcpComm(
        rank,
        size,
        master,
        host="127.0.0.1",
        token=token,
        bind_host="127.0.0.1",
        nstream=1,
        timeout=30,
    )
    b = SimpleNamespace(cfg=KernelConfig(fast_mode=fast))
    try:
        runner._check_config_consistency(b, c)
    except Exception as exc:  # noqa: BLE001 - classify by error code
        code = getattr(exc, "code", None)
        c.close()
        raise SystemExit(42 if code == "E6005" else 99) from exc
    c.close()
    raise SystemExit(0)


def _run_two_rank(fast0, fast1):
    ctx = mp.get_context("spawn")
    master = f"127.0.0.1:{_free_port()}"
    token = os.urandom(32)
    p0 = ctx.Process(target=_digest_worker, args=(0, 2, master, token, fast0))
    p1 = ctx.Process(target=_digest_worker, args=(1, 2, master, token, fast1))
    p0.start()
    p1.start()
    p0.join(60)
    p1.join(60)
    for p in (p0, p1):
        if p.is_alive():
            p.terminate()
    return p0.exitcode, p1.exitcode


def test_two_rank_config_digest_mismatch_fails_fast():
    # rank 0 fast, rank 1 slow -> digests differ -> BOTH ranks fail fast with E6005 (exit 42)
    assert _run_two_rank(True, False) == (42, 42)


def test_two_rank_config_digest_match_ok():
    assert _run_two_rank(True, True) == (0, 0)


def test_solver_source_hash_stable_across_profiles():
    # L3 CPU-only: the normalized kernel-source fingerprint hashes the frozen source files,
    # so it must be identical across KernelConfig profiles (config/machine state never leaks
    # into the source hash that keys the solver cache / provenance).
    import hashlib

    profiles = [
        KernelConfig(fast_mode=fm, precision=pr)
        for fm in (True, False)
        for pr in ("float64", "float32")
    ]
    hashes = set()
    for cfg in profiles:
        # machine-local fields differ per profile but must NOT enter the source fingerprint
        cfg = cfg.model_copy(
            update={"cuda_extra_dirs": ("/opt/cudaA/lib64",), "nvrtc_cache_dir": "/tmp/cacheA"}
        )
        assert cfg.digest()  # config is constructible / hashable
        hashes.add(runner._solver_source_hash())
    assert len(hashes) == 1, f"source hash drifted across profiles: {hashes}"

    # independent recomputation: sha256 over sorted (name, file-sha256) of the frozen kernels
    kh = runner._kernel_hashes()
    assert {"fdtd3d.py", "fdtd3d_cpp.py", "fdtd3d_mpi.py", "mesh.py", "modes3d.py"} <= set(kh)
    h = hashlib.sha256()
    for nm, digest in sorted(kh.items()):
        h.update(nm.encode())
        h.update(digest.encode())
    assert h.hexdigest() == next(iter(hashes))


def _source_payload(rank: int) -> dict:
    # mode_source_data-shaped payload: pats = [(comp, 2D template, TabPulse), ...] plus diagnostics.
    dt = 0.01
    t = np.arange(400) * dt
    v = np.exp(-(((t - 2.0) / 0.5) ** 2)) * np.cos(2 * np.pi * 0.65 * t)
    tp = TabPulse(dt, v)
    tmpl = np.arange(12, dtype=np.float64).reshape(3, 4) + rank
    return {
        "pats": [("Eb", tmpl, tp), ("Hc", tmpl * 0.5, tp)],
        "rank": 2,
        "sv": [1.0, 0.5, 0.1],
        "fq": [0.6, 0.65, 0.7],
        "f0": 0.65,
        "neff": [3.48, 3.47, 3.46],
        "svd_resid": 1e-12,
        "pulse_rec_err": 1e-10,
        "win": (0, 4, 0, 4),
        "axis": 0,
        "k": 0,
        "dir": 1,
    }


def test_freeze_thaw_tabpulse_callable_equivalent():
    src = _source_payload(0)
    back = runner._thaw_live(runner._freeze_live(src))
    tp0, tp1 = src["pats"][0][2], back["pats"][0][2]
    assert isinstance(tp1, TabPulse) and callable(tp1)
    assert tp1.dt == tp0.dt and np.array_equal(tp1.v, tp0.v)
    # the consumer (add_mode_source) samples tp(t); rebuilt object must return identical values
    for t in np.arange(0.0, 4.0, 0.005):
        assert tp1(float(t)) == tp0(float(t))
    assert np.array_equal(back["pats"][0][1], src["pats"][0][1])
    assert back["win"] == (0, 4, 0, 4) and back["axis"] == 0 and back["k"] == 0 and back["dir"] == 1
    # the frozen payload must cross the whitelist-only TCP encoder (no live TabPulse)
    comm.decode(comm.encode(runner._freeze_live(src)))
    with pytest.raises(TypeError):
        comm.encode(src)  # the un-frozen live object is rejected


def _source_rank_worker(rank, size, master, token):
    c = comm.TcpComm(
        rank,
        size,
        master,
        host="127.0.0.1",
        token=token,
        bind_host="127.0.0.1",
        nstream=1,
        timeout=30,
    )
    src = _source_payload(rank) if rank == 0 else None
    # mirrors make_sim: freeze -> bcast -> thaw on every rank
    got = runner._thaw_live(c.bcast(runner._freeze_live(src), 0))
    ref = _source_payload(0)
    tp = got["pats"][0][2]
    assert isinstance(tp, TabPulse) and callable(tp)
    assert tp.dt == ref["pats"][0][2].dt and np.array_equal(tp.v, ref["pats"][0][2].v)
    for t in (0.0, 0.5, 1.0, 2.0, 3.99):
        assert tp(t) == ref["pats"][0][2](t)
    assert np.array_equal(got["pats"][0][1], ref["pats"][0][1])
    assert got["fq"] == [0.6, 0.65, 0.7] and got["win"] == (0, 4, 0, 4) and got["dir"] == 1
    c.Barrier()
    c.close()


def test_two_rank_mode_source_broadcast_tcp():
    ctx = mp.get_context("spawn")
    master = f"127.0.0.1:{_free_port()}"
    token = os.urandom(32)
    ps = [ctx.Process(target=_source_rank_worker, args=(r, 2, master, token)) for r in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    assert [p.exitcode for p in ps] == [0, 0], [p.exitcode for p in ps]
