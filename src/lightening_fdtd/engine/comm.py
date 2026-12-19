"""Secure distributed communication layer.

Uses mpi4py when available, otherwise a self-contained TCP implementation. The
mpi4py-style subset used by the engine: ``Get_rank / Get_size / Sendrecv /
allreduce / allgather / bcast / gather / Barrier`` plus ``exchange(sends, recvs)``
for the GPU halo swap.

Security model:
  * Control-plane / collective messages use a **typed safe container frame** — no
    ``pickle``. The whitelist covers None/bool/int/float/complex/str/bytes,
    integer-key dicts, tuple/list, numpy scalars, real & complex ndarrays and
    NaN/Inf. Call sites convert exceptions / ref-maps / IPC handles to pure data
    before sending; the receiver rebuilds fixed error types (never by class name).
  * The **halo hot path** (``exchange``) stays header-less raw bytes: after the
    authenticated handshake it runs inside the trusted intra-cluster boundary.
  * Every stream (rendezvous + each parallel p2p stream) performs an HMAC
    handshake bound to **role + rank + stream index + both nonces**.
  * Every multi-rank TCP run (size>1, loopback included) requires a non-empty
    pre-shared token from a 0600 ``distributed.comm_token_file`` (fail-closed).
    Default bind is loopback (127.0.0.1). Frame length is capped (configurable,
    covers mode broadcasts).

No environment variables are read here; configuration is injected (Distributed).
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import operator
import os
import queue
import selectors
import socket
import struct
import threading
import time

import numpy as np

PROC_NULL = -1

try:  # optional [mpi] extra
    from mpi4py import MPI as _MPI_REAL
except ImportError:  # pragma: no cover - mpi4py absent
    _MPI_REAL = None


def _np_max(a, b):
    return np.maximum(a, b) if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) else max(a, b)


def _np_min(a, b):
    return np.minimum(a, b) if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) else min(a, b)


class _Shim:
    """MPI namespace used by Sim3DMPI when mpi4py is absent (only the constants it needs)."""

    PROC_NULL = PROC_NULL
    SUM = operator.add
    MAX = staticmethod(_np_max)
    MIN = staticmethod(_np_min)
    COMM_WORLD = None


MPI = _MPI_REAL if _MPI_REAL is not None else _Shim


# ---------------------------------------------------------------------------
# Typed safe container framing (no pickle)
# ---------------------------------------------------------------------------
_T_NONE, _T_BOOL, _T_INT, _T_FLOAT, _T_COMPLEX, _T_STR, _T_BYTES = 0, 1, 2, 3, 4, 5, 6
_T_LIST, _T_TUPLE, _T_DICT, _T_NDARRAY, _T_NPSCALAR = 7, 8, 9, 10, 11

_NP_DTYPES = {
    "bool": np.bool_,
    "uint8": np.uint8,
    "int32": np.int32,
    "int64": np.int64,
    "float32": np.float32,
    "float64": np.float64,
    "complex64": np.complex64,
    "complex128": np.complex128,
}
_NP_DTYPE_NAMES = {np.dtype(v): k for k, v in _NP_DTYPES.items()}


def _enc(obj, out: bytearray) -> None:
    if obj is None:
        out.append(_T_NONE)
    elif isinstance(obj, bool):
        out.append(_T_BOOL)
        out.append(1 if obj else 0)
    elif isinstance(obj, int):
        out.append(_T_INT)
        b = obj.to_bytes((obj.bit_length() + 8) // 8 + 1, "little", signed=True)
        out += struct.pack("<I", len(b)) + b
    elif isinstance(obj, float):
        out.append(_T_FLOAT)
        out += struct.pack("<d", obj)
    elif isinstance(obj, complex):
        out.append(_T_COMPLEX)
        out += struct.pack("<dd", obj.real, obj.imag)
    elif isinstance(obj, str):
        out.append(_T_STR)
        b = obj.encode("utf-8")
        out += struct.pack("<I", len(b)) + b
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        out.append(_T_BYTES)
        b = bytes(obj)
        out += struct.pack("<Q", len(b)) + b
    elif isinstance(obj, np.generic):
        out.append(_T_NPSCALAR)
        name = _NP_DTYPE_NAMES.get(np.dtype(obj.dtype))
        if name is None:
            raise TypeError(f"unsupported numpy scalar dtype: {obj.dtype}")
        nb = name.encode()
        out += struct.pack("<I", len(nb)) + nb
        raw = obj.tobytes()
        out += struct.pack("<I", len(raw)) + raw
    elif isinstance(obj, np.ndarray):
        out.append(_T_NDARRAY)
        name = _NP_DTYPE_NAMES.get(np.dtype(obj.dtype))
        if name is None:
            raise TypeError(f"unsupported ndarray dtype: {obj.dtype}")
        nb = name.encode()
        out += struct.pack("<I", len(nb)) + nb
        out += struct.pack("<I", obj.ndim)
        for s in obj.shape:
            out += struct.pack("<Q", int(s))
        raw = np.ascontiguousarray(obj).tobytes()
        out += struct.pack("<Q", len(raw)) + raw
    elif isinstance(obj, (list, tuple)):
        out.append(_T_LIST if isinstance(obj, list) else _T_TUPLE)
        out += struct.pack("<Q", len(obj))
        for x in obj:
            _enc(x, out)
    elif isinstance(obj, dict):
        out.append(_T_DICT)
        out += struct.pack("<Q", len(obj))
        for k, v in obj.items():
            _enc(k, out)
            _enc(v, out)
    else:
        raise TypeError(f"unsupported type for safe framing: {type(obj).__name__}")


def _dec(mv, off: list):
    def take(n):
        i = off[0]
        if i + n > len(mv):
            raise ValueError("truncated frame")
        off[0] = i + n
        return mv[i : i + n]

    tag = take(1)[0]
    if tag == _T_NONE:
        return None
    if tag == _T_BOOL:
        return bool(take(1)[0])
    if tag == _T_INT:
        n = struct.unpack("<I", bytes(take(4)))[0]
        return int.from_bytes(bytes(take(n)), "little", signed=True)
    if tag == _T_FLOAT:
        return struct.unpack("<d", bytes(take(8)))[0]
    if tag == _T_COMPLEX:
        re, im = struct.unpack("<dd", bytes(take(16)))
        return complex(re, im)
    if tag == _T_STR:
        n = struct.unpack("<I", bytes(take(4)))[0]
        return bytes(take(n)).decode("utf-8")
    if tag == _T_BYTES:
        n = struct.unpack("<Q", bytes(take(8)))[0]
        return bytes(take(n))
    if tag == _T_NPSCALAR:
        n = struct.unpack("<I", bytes(take(4)))[0]
        name = bytes(take(n)).decode()
        rn = struct.unpack("<I", bytes(take(4)))[0]
        return np.frombuffer(bytes(take(rn)), dtype=_NP_DTYPES[name])[0]
    if tag == _T_NDARRAY:
        n = struct.unpack("<I", bytes(take(4)))[0]
        name = bytes(take(n)).decode()
        ndim = struct.unpack("<I", bytes(take(4)))[0]
        shape = tuple(struct.unpack("<Q", bytes(take(8)))[0] for _ in range(ndim))
        rn = struct.unpack("<Q", bytes(take(8)))[0]
        return np.frombuffer(bytes(take(rn)), dtype=_NP_DTYPES[name]).reshape(shape).copy()
    if tag in (_T_LIST, _T_TUPLE):
        n = struct.unpack("<Q", bytes(take(8)))[0]
        items = [_dec(mv, off) for _ in range(n)]
        return items if tag == _T_LIST else tuple(items)
    if tag == _T_DICT:
        n = struct.unpack("<Q", bytes(take(8)))[0]
        d = {}
        for _ in range(n):
            k = _dec(mv, off)
            d[k] = _dec(mv, off)
        return d
    raise ValueError(f"unknown frame tag: {tag}")


def encode(obj) -> bytes:
    out = bytearray()
    _enc(obj, out)
    return bytes(out)


def decode(data: bytes):
    return _dec(memoryview(data), [0])


# ---------------------------------------------------------------------------
# Low-level socket helpers
# ---------------------------------------------------------------------------
def _recv_exact(sock, n: int) -> bytearray:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return buf


def _tune(sock) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, opt, 32 << 20)


def _connect(host: str, port: int, timeout: float):
    t0 = time.time()
    while True:
        try:
            s = socket.create_connection((host, port), timeout=10)
            s.settimeout(None)
            _tune(s)
            return s
        except OSError:
            if time.time() - t0 > timeout:
                raise
            time.sleep(0.2)


def _bytes_view(b) -> memoryview:
    if isinstance(b, np.ndarray):
        if not b.flags.c_contiguous:
            raise ValueError("exchange buffer must be C-contiguous")
        return memoryview(b.reshape(-1).view(np.uint8))
    return memoryview(b).cast("B")


def _send_frame(sock, obj, max_frame: int) -> None:
    b = encode(obj)
    if len(b) > max_frame:
        raise ValueError(f"frame too large: {len(b)} > {max_frame}")
    sock.sendall(struct.pack("<Q", len(b)) + b)


def _recv_frame(sock, max_frame: int):
    n = struct.unpack("<Q", bytes(_recv_exact(sock, 8)))[0]
    if n > max_frame:
        raise ValueError(f"frame too large: {n} > {max_frame}")
    return decode(bytes(_recv_exact(sock, n)))


def _send_js(sock, obj) -> None:
    import json

    b = json.dumps(obj).encode()
    sock.sendall(struct.pack("<I", len(b)) + b)


def _recv_js(sock, limit: int = 1 << 20):
    import json

    n = struct.unpack("<I", bytes(_recv_exact(sock, 4)))[0]
    if n > limit:
        raise ValueError("handshake message too long")
    return json.loads(bytes(_recv_exact(sock, n)).decode())


def _mac(key: bytes, *parts: str) -> str:
    return hmac.new(key, "|".join(parts).encode("utf-8"), hashlib.sha256).hexdigest()


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


class _Pump(threading.Thread):
    """Resident thread doing only sends (or only recvs) over a set of non-blocking sockets."""

    def __init__(self, write: bool) -> None:
        super().__init__(daemon=True)
        self.write = write
        self.q = queue.SimpleQueue()
        self.done = queue.SimpleQueue()
        self.sel = selectors.DefaultSelector()
        self.start()

    def run(self) -> None:
        while True:
            chs = self.q.get()
            try:
                self._go(chs)
                self.done.put(None)
            except BaseException as e:  # noqa: BLE001 - handed to main thread
                self.done.put(e)

    def _go(self, chs) -> None:
        ev = selectors.EVENT_WRITE if self.write else selectors.EVENT_READ
        pend = {}
        for sk, mv in chs:
            if len(mv):
                pend[sk] = [mv, 0]
                self.sel.register(sk, ev)
        CH = 4 << 20
        try:
            while pend:
                for key, _ in self.sel.select():
                    sk = key.fileobj
                    mv, o = pend[sk]
                    try:
                        k = (
                            sk.send(mv[o : o + CH])
                            if self.write
                            else sk.recv_into(mv[o:], len(mv) - o)
                        )
                    except BlockingIOError:
                        continue
                    if k == 0 and not self.write:
                        raise ConnectionError("peer closed the connection")
                    o += k
                    pend[sk][1] = o
                    if o == len(mv):
                        del pend[sk]
                        self.sel.unregister(sk)
        finally:
            for sk in list(pend):
                self.sel.unregister(sk)


class TcpComm:
    """TCP collective/point-to-point comm. Single process (world=1) builds no connections.

    All tuning is injected (no environment reads). ``token`` is the pre-shared HMAC
    key (bytes): every multi-rank run (size>1) requires a non-empty token from a
    0600 ``distributed.comm_token_file``, loopback included (fail-closed).
    ``bind_host`` defaults to loopback.
    """

    def __init__(
        self,
        rank: int,
        size: int,
        master: str | None = None,
        host: str | None = None,
        port_base: int | None = None,
        peers=None,
        timeout: float = 600.0,
        npump: int = 4,
        stripe_min: int = 256 << 10,
        nstream: int = 8,
        job: str | None = None,
        token: bytes | None = None,
        bind_host: str = "127.0.0.1",
        port_fixed: bool = False,
        max_frame: int = 1 << 30,
    ) -> None:
        self.rank, self.size = int(rank), int(size)
        self.star = {}
        self.p2p = {}
        self._pumps = {}
        self._npump = max(1, int(npump))
        self._stripe_min = int(stripe_min)
        self._ks = max(1, int(nstream))
        self.max_frame = int(max_frame)
        self.bind_host = bind_host
        self.stats = {"bytes": 0, "calls": 0, "t": 0.0}
        if self.size == 1:
            return
        if token is None or len(bytes(token)) == 0:
            raise ValueError(
                "TcpComm size>1 requires a non-empty pre-shared token (HMAC key) for "
                "every multi-rank TCP run, loopback included; supply a 0600-permission "
                "token file via distributed.comm_token_file"
            )
        self._key = bytes(token)
        mh, mp = master.rsplit(":", 1)
        mp = int(mp)
        pb = int(port_base) if port_base is not None else mp + 1
        self.job = job or f"{master}/{self.size}"
        self.lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        fixed = bool(port_fixed) or port_base is not None
        self.lsock.bind((bind_host, pb + self.rank if fixed else 0))
        myport = self.lsock.getsockname()[1]
        self.lsock.listen(64)
        if self.rank == 0:
            ms = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            ms.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            ms.bind((bind_host, mp))
            ms.listen(self.size + 8)
            ms.settimeout(timeout)
            me = host or mh
            table = {0: (me, myport)}
            nonce0 = os.urandom(16).hex()
            while len(self.star) < self.size - 1:
                c, addr = ms.accept()
                c.settimeout(30)
                try:
                    hj, hw, r, h, p, nr, mac = _recv_js(c)
                    ok = (
                        hj == self.job
                        and hw == self.size
                        and 0 < r < self.size
                        and r not in self.star
                        and hmac.compare_digest(
                            mac, _mac(self._key, "rv", self.job, str(hw), str(r), nr)
                        )
                    )
                except Exception:  # noqa: BLE001 - not our protocol
                    ok = False
                if not ok:
                    try:
                        _send_js(c, "REJECT")
                    finally:
                        c.close()
                    continue
                c.settimeout(None)
                _tune(c)
                self.star[r] = c
                table[r] = (h or addr[0], p)
                _send_js(
                    c,
                    {
                        "nonce": nonce0,
                        "mac": _mac(self._key, "rv0", self.job, str(self.size), nr, nonce0),
                    },
                )
            ms.close()
            for r in range(1, self.size):
                _send_js(self.star[r], {str(k): list(v) for k, v in table.items()})
        else:
            t0 = time.time()
            nr = os.urandom(16).hex()
            while True:
                c = _connect(mh, mp, timeout)
                me = host or c.getsockname()[0]
                try:
                    _send_js(
                        c,
                        [
                            self.job,
                            self.size,
                            self.rank,
                            me,
                            myport,
                            nr,
                            _mac(self._key, "rv", self.job, str(self.size), str(self.rank), nr),
                        ],
                    )
                    ack = _recv_js(c)
                    if not (
                        isinstance(ack, dict)
                        and hmac.compare_digest(
                            ack.get("mac", ""),
                            _mac(self._key, "rv0", self.job, str(self.size), nr, ack["nonce"]),
                        )
                    ):
                        raise ValueError("rendezvous HMAC mismatch")
                    table = _recv_js(c)
                except (ConnectionError, OSError, EOFError, ValueError, KeyError):
                    table = None
                if isinstance(table, dict):
                    table = {int(k): tuple(v) for k, v in table.items()}
                    break
                c.close()
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"rank {self.rank}: {master} did not accept job {self.job}")
                time.sleep(0.5)
            self.star[0] = c
        self.table = table
        self.host = table[self.rank][0]
        want = (
            set(range(self.size))
            if peers == "all"
            else (set(peers) if peers is not None else {self.rank - 1, self.rank + 1})
        )
        want = {p for p in want if 0 <= p < self.size and p != self.rank}
        self.nstream = {p: (1 if table[p][0] == self.host else self._ks) for p in want}
        for p in sorted(q for q in want if q > self.rank):
            h, port = table[p]
            if h == self.host:
                h = "127.0.0.1"
            lst = []
            for i in range(self.nstream[p]):
                s = _connect(h, port, timeout)
                nc = os.urandom(16).hex()
                _send_js(
                    s,
                    [
                        self.job,
                        self.rank,
                        p,
                        i,
                        nc,
                        _mac(self._key, "p2p", self.job, str(self.rank), str(p), str(i), nc),
                    ],
                )
                ack = _recv_js(s)
                if not hmac.compare_digest(
                    ack.get("mac", ""),
                    _mac(
                        self._key,
                        "p2p_ack",
                        self.job,
                        str(self.rank),
                        str(p),
                        str(i),
                        nc,
                        ack["nonce"],
                    ),
                ):
                    s.close()
                    raise ValueError("p2p HMAC mismatch")
                lst.append(s)
            self.p2p[p] = lst
        self.lsock.settimeout(timeout)
        need = {(q, i) for q in want if q < self.rank for i in range(self.nstream[q])}
        got = {}
        while need:
            s, _a = self.lsock.accept()
            s.settimeout(30)
            try:
                hj, r, peer, i, nc, mac = _recv_js(s)
                ok = (
                    hj == self.job
                    and (r, i) in need
                    and peer == self.rank
                    and hmac.compare_digest(
                        mac, _mac(self._key, "p2p", self.job, str(r), str(peer), str(i), nc)
                    )
                )
            except Exception:  # noqa: BLE001
                ok = False
            if not ok:
                s.close()
                continue
            nl = os.urandom(16).hex()
            _send_js(
                s,
                {
                    "nonce": nl,
                    "mac": _mac(self._key, "p2p_ack", self.job, str(r), str(peer), str(i), nc, nl),
                },
            )
            s.settimeout(None)
            _tune(s)
            got[(r, i)] = s
            need.discard((r, i))
        for q in want:
            if q < self.rank:
                self.p2p[q] = [got[(q, i)] for i in range(self.nstream[q])]
        self.lsock.close()
        for lst in self.p2p.values():
            for s in lst:
                s.setblocking(False)
        self._sel = selectors.DefaultSelector()
        self.Barrier()

    # ------------------------------------------------------------ mpi4py-style API
    def Get_rank(self) -> int:
        return self.rank

    def Get_size(self) -> int:
        return self.size

    def exchange(self, sends: dict, recvs: dict) -> None:
        """Raw-bytes halo hot path: {peer: C-contiguous buffer}. Header-less, post-handshake."""
        t0 = time.perf_counter()
        S, R = {}, {}
        nb = 0
        jobs = []
        for D, src, out in ((S, sends, True), (R, recvs, False)):
            for p, b in src.items():
                if p == PROC_NULL or p is None:
                    continue
                mv = _bytes_view(b)
                n = len(mv)
                if out:
                    nb += n
                lst = self.p2p[p]
                K = len(lst) if n >= self._stripe_min else 1
                parts = []
                for i in range(K):
                    a, z = n * i // K, n * (i + 1) // K
                    if z > a:
                        parts.append((i, mv[a:z]))
                if K > 1:
                    ng = min(self._npump, K)
                    for g in range(ng):
                        key = (p, out, g)
                        pump = self._pumps.get(key)
                        if pump is None:
                            pump = self._pumps[key] = _Pump(out)
                        jobs.append((pump, [(lst[i], m) for i, m in parts if i % ng == g]))
                else:
                    for i, m in parts:
                        D[(p, i)] = [m, 0]
        for pump, chs in jobs:
            pump.q.put(chs)
        sel = self._sel
        CH = 4 << 20
        reg = {}
        while S or R:
            for ch in set(S) | set(R):
                ev = (selectors.EVENT_WRITE if ch in S else 0) | (
                    selectors.EVENT_READ if ch in R else 0
                )
                if reg.get(ch) == ev:
                    continue
                sk = self.p2p[ch[0]][ch[1]]
                if ch in reg:
                    sel.modify(sk, ev, ch)
                else:
                    sel.register(sk, ev, ch)
                reg[ch] = ev
            for key, ev in sel.select():
                ch = key.data
                sk = key.fileobj
                if ev & selectors.EVENT_READ and ch in R:
                    mv, o = R[ch]
                    try:
                        k = sk.recv_into(mv[o:], len(mv) - o)
                    except BlockingIOError:
                        k = -1
                    if k == 0:
                        raise ConnectionError(f"rank {ch[0]} closed the connection")
                    if k > 0:
                        R[ch][1] = o + k
                        if o + k == len(mv):
                            del R[ch]
                if ev & selectors.EVENT_WRITE and ch in S:
                    mv, o = S[ch]
                    try:
                        k = sk.send(mv[o : o + CH])
                    except BlockingIOError:
                        k = 0
                    S[ch][1] = o + k
                    if o + k == len(mv):
                        del S[ch]
            for ch in list(reg):
                if ch not in S and ch not in R:
                    sel.unregister(self.p2p[ch[0]][ch[1]])
                    del reg[ch]
        err = None
        for pump, _ in jobs:
            e = pump.done.get()
            err = err or e
        if err is not None:
            raise err
        self.stats["bytes"] += nb
        self.stats["calls"] += 1
        self.stats["t"] += time.perf_counter() - t0

    def Sendrecv(
        self,
        sendbuf,
        dest=PROC_NULL,
        sendtag=0,
        recvbuf=None,
        source=PROC_NULL,
        recvtag=0,
        status=None,
    ):
        if dest == source and dest != PROC_NULL:
            self.exchange({dest: sendbuf}, {source: recvbuf})
            return
        self.exchange({dest: sendbuf}, {source: recvbuf} if recvbuf is not None else {})

    def gather(self, obj, root: int = 0):
        if self.size == 1:
            return [obj]
        if root != 0:
            raise NotImplementedError("TcpComm.gather only supports root=0")
        if self.rank == 0:
            out = [obj] + [None] * (self.size - 1)
            for r in range(1, self.size):
                out[r] = _recv_frame(self.star[r], self.max_frame)
            return out
        _send_frame(self.star[0], obj, self.max_frame)
        return None

    def bcast(self, obj, root: int = 0):
        if self.size == 1:
            return obj
        if root != 0:
            raise NotImplementedError("TcpComm.bcast only supports root=0")
        if self.rank == 0:
            b = encode(obj)
            if len(b) > self.max_frame:
                raise ValueError(f"frame too large: {len(b)} > {self.max_frame}")
            hdr = struct.pack("<Q", len(b))
            for r in range(1, self.size):
                self.star[r].sendall(hdr)
                self.star[r].sendall(b)
            return obj
        return _recv_frame(self.star[0], self.max_frame)

    def allgather(self, obj):
        return self.bcast(self.gather(obj, 0), 0)

    def allreduce(self, obj, op=None):
        op = op or operator.add
        g = self.gather(obj, 0)
        if self.rank == 0:
            acc = g[0]
            for x in g[1:]:
                acc = op(acc, x)
            g = acc
        return self.bcast(g, 0)

    def Barrier(self) -> None:
        self.allreduce(0)

    def Abort(self, code: int = 1) -> None:
        os._exit(code)

    def close(self) -> None:
        for s in [x for lst in self.p2p.values() for x in lst] + list(self.star.values()):
            with contextlib.suppress(OSError):
                s.close()
        self.p2p, self.star = {}, {}


class _MPIWrap:
    """Adds exchange (Irecv all / Isend all / Waitall) to an mpi4py communicator."""

    def __init__(self, comm) -> None:
        self._c = comm
        self.stats = {"bytes": 0, "calls": 0, "t": 0.0}

    def __getattr__(self, k):
        return getattr(self._c, k)

    def exchange(self, sends: dict, recvs: dict) -> None:
        t0 = time.perf_counter()
        reqs = [
            self._c.Irecv(b, source=p, tag=7)
            for p, b in recvs.items()
            if p not in (None, PROC_NULL)
        ]
        reqs += [
            self._c.Isend(b, dest=p, tag=7) for p, b in sends.items() if p not in (None, PROC_NULL)
        ]
        MPI.Request.Waitall(reqs)
        self.stats["bytes"] += sum(
            int(np.asarray(b).nbytes) for p, b in sends.items() if p not in (None, PROC_NULL)
        )
        self.stats["calls"] += 1
        self.stats["t"] += time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Process-global communicator (injected config; no environment reads, no global)
# ---------------------------------------------------------------------------
_STATE: dict = {"dist": None, "world": None}


def configure(dist=None) -> None:
    """Inject the Distributed execution config (called by the runner before use)."""
    _STATE["dist"] = dist
    _STATE["world"] = None


def _token_from_dist(dist) -> bytes | None:
    tf = getattr(dist, "comm_token_file", None)
    if not tf:
        return None
    st = os.stat(tf)
    if st.st_mode & 0o077:
        raise ValueError(f"comm token file must be 0600 (no group/other access): {tf}")
    with open(tf, "rb") as fh:
        data = fh.read().strip()
    if not data:
        raise ValueError(f"comm token file is empty (fail-closed): {tf}")
    return data


def world():
    """Process-global communicator (singleton): built -> mpi4py (if selected) -> injected TCP -> single."""
    if _STATE["world"] is not None:
        return _STATE["world"]
    dist = _STATE["dist"]
    comm_mode = getattr(dist, "comm", "auto") if dist is not None else "auto"
    master = getattr(dist, "master", None) if dist is not None else None
    use_tcp = comm_mode == "tcp" or (comm_mode == "auto" and master)
    if MPI is not _Shim and not use_tcp:
        _STATE["world"] = _MPIWrap(MPI.COMM_WORLD)
    elif dist is not None and getattr(dist, "world", None) and int(dist.world) > 1:
        _STATE["world"] = TcpComm(
            int(dist.rank or 0),
            int(dist.world),
            master,
            getattr(dist, "host", None) or None,
            int(dist.port_base) if getattr(dist, "port_base", 0) else None,
            timeout=float(getattr(dist, "comm_timeout", 600.0)),
            npump=int(getattr(dist, "tcp_pumps", 4)),
            stripe_min=int(getattr(dist, "tcp_stripe_min", 256 << 10)),
            nstream=int(getattr(dist, "tcp_streams", 8)),
            job=getattr(dist, "job", None),
            token=_token_from_dist(dist),
            bind_host=getattr(dist, "bind_host", "127.0.0.1"),
            port_fixed=bool(getattr(dist, "port_fixed", False)),
        )
    else:
        _STATE["world"] = TcpComm(0, 1)
    return _STATE["world"]


def exchange(comm, sends: dict, recvs: dict) -> None:
    if hasattr(comm, "exchange"):
        comm.exchange(sends, recvs)
        return
    _MPIWrap(comm).exchange(sends, recvs)


def distributed() -> bool:
    """Whether this process belongs to a multi-process job (no connections built)."""
    dist = _STATE["dist"]
    if dist is not None and getattr(dist, "world", None):
        return int(dist.world) > 1
    if MPI is not _Shim:
        return MPI.COMM_WORLD.Get_size() > 1
    return False
