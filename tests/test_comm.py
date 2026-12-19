"""L1 comm tests: typed safe framing whitelist, 2-rank TcpComm real-payload loopback
with role/rank/stream HMAC, and security negative controls."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import struct

import numpy as np
import pytest

from lightening_fdtd.engine import comm


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_framing_whitelist_roundtrip():
    obj = {
        "none": None,
        "bool": True,
        "int": -(2**70),
        "float": 1.5,
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "complex": 1 + 2j,
        "str": "héllo 世界",
        "bytes": bytes(range(64)),
        "tuple": (1, "x", 2.0),
        "list": [1, 2, 3],
        "intkey": {5: "a", 7: "b"},
        "np_int": np.int64(7),
        "np_f32": np.float32(0.5),
        "np_bool": np.bool_(True),
        "carr": np.arange(6, dtype=np.complex128).reshape(2, 3),
        "farr": np.zeros(4, np.float32),
        "iarr": np.arange(3, dtype=np.int64),
    }
    d = comm.decode(comm.encode(obj))
    assert d["none"] is None and d["bool"] is True and d["int"] == -(2**70)
    assert d["complex"] == 1 + 2j and d["bytes"] == bytes(range(64))
    assert d["tuple"] == (1, "x", 2.0) and d["intkey"] == {5: "a", 7: "b"}
    assert np.isnan(d["nan"]) and np.isinf(d["inf"]) and np.isinf(d["ninf"])
    assert isinstance(d["np_int"], np.int64) and d["np_int"] == 7
    assert np.array_equal(d["carr"], obj["carr"]) and d["carr"].dtype == np.complex128
    assert np.array_equal(d["farr"], obj["farr"]) and d["farr"].dtype == np.float32


def test_framing_rejects_unsupported():
    with pytest.raises(TypeError):
        comm.encode(object())
    with pytest.raises(TypeError):
        comm.encode(np.zeros(2, dtype=np.object_))


def test_single_process_world():
    comm.configure(None)
    w = comm.world()
    assert w.Get_size() == 1 and not comm.distributed()
    assert w.bcast({"a": 1}) == {"a": 1}
    assert w.allreduce(3) == 3
    assert w.allgather("x") == ["x"]


@pytest.mark.parametrize("tok", [None, b""])
def test_size_gt1_requires_nonempty_token(tok):
    # F8: both a missing token and a 0-byte token must fail closed (no anonymous HMAC key).
    # F13: the message must state the requirement applies to loopback too and name comm_token_file.
    with pytest.raises(ValueError, match="loopback included") as ei:
        comm.TcpComm(0, 2, "127.0.0.1:1", token=tok)
    assert "comm_token_file" in str(ei.value)


def test_token_from_dist_empty_file_rejected(tmp_path):
    from types import SimpleNamespace

    tf = tmp_path / "tok"
    tf.write_bytes(b"")
    os.chmod(tf, 0o600)
    with pytest.raises(ValueError):
        comm._token_from_dist(SimpleNamespace(comm_token_file=str(tf)))


def test_token_from_dist_world_readable_rejected(tmp_path):
    from types import SimpleNamespace

    tf = tmp_path / "tok"
    tf.write_bytes(b"secret")
    os.chmod(tf, 0o644)
    with pytest.raises(ValueError):
        comm._token_from_dist(SimpleNamespace(comm_token_file=str(tf)))


def test_token_from_dist_valid_0600(tmp_path):
    from types import SimpleNamespace

    tf = tmp_path / "tok"
    tf.write_bytes(b"secret\n")
    os.chmod(tf, 0o600)
    assert comm._token_from_dist(SimpleNamespace(comm_token_file=str(tf))) == b"secret"


def test_recv_frame_rejects_oversized():
    # craft a header claiming a huge frame; _recv_frame must reject before reading
    class FakeSock:
        def __init__(self):
            self.buf = struct.pack("<Q", 1 << 40)
            self.off = 0

        def recv_into(self, mv, n):
            k = min(n, len(self.buf) - self.off)
            mv[:k] = self.buf[self.off : self.off + k]
            self.off += k
            return k

    with pytest.raises(ValueError):
        comm._recv_frame(FakeSock(), max_frame=1 << 20)


def _rank_worker(rank, size, master, token):
    c = comm.TcpComm(
        rank,
        size,
        master,
        host="127.0.0.1",
        token=token,
        bind_host="127.0.0.1",
        nstream=2,
        timeout=30,
    )
    payload = {
        "rank": rank,
        "arr": np.arange(4, dtype=np.complex128),
        9: (1, 2),
        "b": bytes(64),
        "np": np.float32(0.25),
    }
    g = c.allgather(payload)
    assert len(g) == size and g[rank]["rank"] == rank
    assert np.array_equal(g[1 - rank]["arr"], np.arange(4, dtype=np.complex128))
    assert g[1 - rank][9] == (1, 2) and g[1 - rank]["b"] == bytes(64)
    assert c.allreduce(rank + 1) == sum(range(1, size + 1))
    send = np.full(8, rank + 1, np.float64)
    recv = np.zeros(8, np.float64)
    c.exchange({1 - rank: send}, {1 - rank: recv})
    assert np.all(recv == (1 - rank) + 1)
    c.Barrier()
    c.close()


def test_two_rank_tcp_hmac_loopback():
    ctx = mp.get_context("spawn")
    port = _free_port()
    master = f"127.0.0.1:{port}"
    token = os.urandom(32)
    ps = [ctx.Process(target=_rank_worker, args=(r, 2, master, token)) for r in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    assert [p.exitcode for p in ps] == [0, 0], [p.exitcode for p in ps]


def _bad_token_worker(rank, size, master, token):
    # rank 1 presents a wrong token -> HMAC handshake must fail
    c = comm.TcpComm(
        rank,
        size,
        master,
        host="127.0.0.1",
        token=token,
        bind_host="127.0.0.1",
        nstream=1,
        timeout=5,
    )
    c.close()


def test_two_rank_wrong_token_rejected():
    ctx = mp.get_context("spawn")
    port = _free_port()
    master = f"127.0.0.1:{port}"
    good = os.urandom(32)
    bad = os.urandom(32)
    p0 = ctx.Process(target=_rank_worker, args=(0, 2, master, good))
    p1 = ctx.Process(target=_bad_token_worker, args=(1, 2, master, bad))
    p0.start()
    p1.start()
    p1.join(60)
    p0.join(60)
    # the wrong-token rank must NOT succeed (handshake rejected / timeout)
    assert p1.exitcode != 0
    for p in (p0, p1):
        if p.is_alive():
            p.terminate()
