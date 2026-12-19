"""x-direction domain-decomposed parallel Sim3D (mpi4py).

Same idea as Meep: cut the x nodes into contiguous chunks; each rank advances only its chunk and exchanges boundary layers.
Meep exchanges once per half-step; here Sim3D's kernels are untouched, using an "overlap region" approach instead: each rank runs a full Sim3D
on "its chunk + G overlap layers on each side", and after each full step overwrites the overlap with the neighbors' owned-region values (E, D split parts, H split parts).
Chunk ends are treated as PEC by Sim3D; the error propagates inward at most 3 layers per step, so with G >= 4 the owned region is always correct (checked against serial).
x-direction PML sigma is sliced from the global profile; y, z are exactly as in serial.

Usage: mpiexec -n 4 python script.py; or without MPI, dcomm's TCP rendezvous (LFDTD_RANK/WORLD/MASTER, see dcomm.py).

backend='gpu' (multi-GPU clusters): one GPU per rank (selected via CUDA_VISIBLE_DEVICES), overlap approach, xchg='E'.
After each full step's GPU graph, the G layers of E at both ends of the owned region are copied D2H into pinned buffers, exchanged with neighbors, then copied H2D into the device overlap layers
(queued on the same stream; the next step's graph runs after the copies). Per-cell update formulas match single-GPU, so owned-region fields are bitwise identical to single-GPU.
"""

from __future__ import annotations

import contextlib

import numpy as np

from .. import comm as dcomm
from ..comm import MPI
from .fdtd3d import AX, Sim3D
from .mesh import RectilinearMesh
from .pml import pml_sigma


class DistPlane:
    """Distributed flux plane: each rank accumulates only its owned x interval; power() sums across ranks."""

    def __init__(self, comm, mon, nf: int, owner=None) -> None:
        self.comm, self.mon, self.nf, self.owner = comm, mon, nf, owner

    def power(self, ref: "DistPlane | None" = None) -> np.ndarray:
        if self.owner is not None:
            self.owner.flush()
        loc = np.zeros(self.nf)
        if self.mon is not None:
            loc = np.asarray(self.mon.power(ref=ref.mon if ref is not None else None), float)
        return self.comm.allreduce(loc, op=MPI.SUM)


def minmax_cuts(w: np.ndarray, k: int, minlen: int) -> np.ndarray:
    """Cut the per-x-node-layer costs w[0..n) into k contiguous segments minimizing the max segment cost (exact DP, each segment ≥ minlen layers).
    Returns cuts[0..k]; segment r is [cuts[r], cuts[r+1]). All ranks get the same result from the same inputs."""
    n = w.size
    S = np.concatenate([[0.0], np.cumsum(w)])
    INF = np.inf
    best = np.full(
        n + 1, INF
    )  # best[j]: min max-cost of cutting the first j layers into m segments
    best[0] = 0.0
    arg = np.zeros((k + 1, n + 1), dtype=np.int64)
    for m in range(1, k + 1):
        new = np.full(n + 1, INF)
        for j in range(m * minlen, n + 1):
            i = np.arange(0, j - minlen + 1)
            v = np.maximum(best[i], S[j] - S[i])
            q = int(np.argmin(v))
            new[j] = v[q]
            arg[m, j] = q
        best = new
    if not np.isfinite(best[n]):
        raise ValueError("Each rank must own at least 2*G x-nodes; reduce rank count")
    cuts = [n]
    for m in range(k, 0, -1):
        cuts.append(int(arg[m, cuts[-1]]))
    return np.array(cuts[::-1], dtype=int)


class _ShmSeg:
    """Shared pinned-memory segment (/dev/shm) between two ranks on the same host: first 4 KiB hold two int64 sequence numbers, followed by two data slots (alternating by step parity).
    Writer D2Hs into a slot, stream-syncs, then publish(slot, k); reader wait(slot, k) then H2Ds directly from the slot.
    Slot-reuse safety: before the writer overwrites a slot at step k+2, it has already waited at step k+1 for the reader's publish(k+1), and before that publish the reader
    stream-synced, so its step-k H2D from this slot finished long ago (queued earlier on the same stream)."""

    PAGE = 4096

    def __init__(self, name: str, nbytes: int, create: bool, drv) -> None:
        import mmap
        import os

        self.path = "/dev/shm/" + name
        self.nb = int(nbytes)
        self.ss = -(-max(self.nb, 1) // self.PAGE) * self.PAGE
        size = self.PAGE + 2 * self.ss
        if create:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
        else:
            fd = os.open(self.path, os.O_RDWR)
            if os.fstat(fd).st_size != size:
                raise RuntimeError(f"{self.path} size mismatch ({os.fstat(fd).st_size} != {size})")
        self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        self.arr = np.frombuffer(self.mm, np.uint8)
        self.hdr = np.frombuffer(self.mm, np.int64, count=2)
        self.base = int(self.arr.ctypes.data)
        self.drv = drv
        drv.chk(drv.drv.cuMemHostRegister(self.base, size, 1), "cuMemHostRegister")  # 1 = PORTABLE

    def addr(self, slot: int) -> int:
        return self.base + self.PAGE + slot * self.ss

    def publish(self, slot: int, k: int) -> None:
        self.hdr[slot] = k

    def wait(self, slot: int, k: int, timeout: float = 600.0) -> None:
        import time

        h = self.hdr
        n = 0
        t0 = None
        while h[slot] != k:
            n += 1
            if n & 0xFFFF == 0:
                t0 = t0 or time.time()
                if time.time() - t0 > timeout:
                    raise TimeoutError(
                        f"{self.path} timed out waiting for step {k} (current {int(h[slot])})"
                    )
                time.sleep(0)

    def unlink(self) -> None:
        import os

        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    def close(self) -> None:
        """Idempotent teardown: unregister the CUDA host mapping BEFORE dropping the numpy
        views and closing the mmap, then unlink. Without the unregister, a second port
        injection in the same process re-maps host memory while the stale registration is
        still live and cuMemHostRegister fails with HOST_MEMORY_ALREADY_REGISTERED.
        Best-effort by design (runs in finally / __del__): a teardown error must not mask
        the original exception or crash interpreter shutdown."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        base = getattr(self, "base", None)
        if base is not None:
            with contextlib.suppress(Exception):
                self.drv.drv.cuMemHostUnregister(base)
        # Drop the numpy views first: they export the mmap buffer, and mm.close() raises
        # BufferError while any export is alive.
        self.arr = None
        self.hdr = None
        mm = getattr(self, "mm", None)
        if mm is not None:
            with contextlib.suppress(Exception):
                mm.close()
        self.mm = None
        self.unlink()

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()


_IPC_HANDLE_BYTES = 64  # CU_IPC_HANDLE_SIZE


def _hbytes(h) -> bytes:
    """IPC handle → 64 bytes. cuda-bindings 12.9's CUipcMemHandle only exposes getPtr() (no .reserved);
    read directly from the underlying struct address; older versions with .reserved also work."""
    if hasattr(h, "getPtr"):
        import ctypes

        return ctypes.string_at(int(h.getPtr()), _IPC_HANDLE_BYTES)
    return bytes(h.reserved)


def _hset(h, b: bytes) -> None:
    b = bytes(b)
    assert len(b) == _IPC_HANDLE_BYTES, len(b)
    if hasattr(h, "getPtr"):
        import ctypes

        ctypes.memmove(int(h.getPtr()), b, _IPC_HANDLE_BYTES)
        return
    try:
        h.reserved = b
    except Exception:  # some cuda-bindings versions want a list
        h.reserved = list(b)


def _gpu_bus(d) -> str:
    """PCI bus id of this rank's device 0 (the rank's GPU), e.g. 0000:17:00.0 (lowercase)."""
    dev = d.chk(d.drv.cuDeviceGet(0), "dev")
    raw = d.chk(d.drv.cuDeviceGetPCIBusId(32, dev), "busid")
    s = (
        (raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw))
        .split("\x00")[0]
        .strip()
        .lower()
    )
    dom, rest = s.split(":", 1)
    return dom[-4:] + ":" + rest


def _bus_numa(bus) -> int:
    try:
        with open(f"/sys/bus/pci/devices/{bus}/numa_node") as f:
            return int(f.read().strip())
    except Exception:
        return -1


class _P2PSeg:
    """P2P receive slots: two-slot device memory on this GPU (cuMemAlloc, IPC handle exported to the neighbor rank).
    The neighbor D2D-writes the G layers of E at both ends of its owned region directly here (PCIe GPU-to-GPU direct write, no host memory); this rank waits for the neighbor's published sequence number,
    then D2D-copies the slot data into its overlap layers on its own stream. Slots alternate by step parity; reuse safety is the same as _ShmSeg (sequence numbers still go through the shm header)."""

    ALIGN = 256

    def __init__(self, nbytes: int, d) -> None:
        self.nb = int(nbytes)
        self.ss = -(-max(self.nb, 1) // self.ALIGN) * self.ALIGN
        self.base = int(d.chk(d.drv.cuMemAlloc(2 * self.ss), "p2p alloc"))
        self.handle = _hbytes(d.chk(d.drv.cuIpcGetMemHandle(self.base), "ipc get"))

    def addr(self, slot: int) -> int:
        return self.base + slot * self.ss


class _MGProf:
    """Multi-GPU per-step profiling (LFDTD_MGPROF=N: sample one adjacent step pair every N steps; off by default — when off, no objects are created and the launch sequence is unchanged).
    Six timing events per step on the same stream:
      e0 before graph A | e1 after graph A | e2 after host finished waiting for neighbors, before queuing unpack copies | e3 after unpack | e4 after graph B | e5 after pack (D2H/P2P write)
    → GPU side: A = e1−e0, idle = e2−e1 (GPU idle-waiting for host exchange), unpack = e3−e2, B = e4−e3, pack = e5−e4,
      step = e0(k+1)−e0(k), gap = step − (e5−e0) (next step's graph A queued late: host-side overhead).
    Non-overlap mode (exchange after the full step): e0 before the full-step graph, e1=e4 after it, e2/e3 around unpack, e5 after pack (order e0 e4 e5 … e2 e3).
    Events are read only on steps already synchronized by _halo_finish; no extra synchronization."""

    KEYS = ("A", "idle", "unpack", "B", "pack", "step", "gap", "xfer", "xwait")

    def __init__(self, every: int, d) -> None:
        self.every = max(2, int(every))
        self.d = d
        self.sets = [[d.chk(d.drv.cuEventCreate(0), "ev") for _ in range(8)] for _ in range(4)]
        self.asy = False  # async exchange: e6/e7 bracket the transfer on stream 2 (xfer = e7−e6, xwait = e6−e5)
        self.k = 0  # sequence number of this step
        self.cur = None  # event group in use this step (None on non-sampled steps)
        self.pend = []  # recorded, awaiting read: (k, group id, mode)
        self.acc = {k: [] for k in self.KEYS}
        self.host = {"fin_sync": [], "shm_wait": [], "net": []}
        self.ks = []

    def begin(self, ovl: bool) -> None:
        k = self.k
        self.k += 1
        m = k % self.every
        self.cur = None
        if (
            m in (0, 1) and k >= 2 * self.every
        ):  # skip the first two rounds (graph build, first step)
            g = (k // self.every * 2 + m) % 4
            self.cur = (k, g, ovl)
            self.rec(0)

    def rec(self, i: int, stream=None) -> None:
        if self.cur is not None:
            d = self.d
            d.chk(
                d.drv.cuEventRecord(
                    self.sets[self.cur[1]][i], d.stream if stream is None else stream
                ),
                "ev rec",
            )

    def end(self) -> None:
        if self.cur is not None:
            self.pend.append(self.cur)
            self.cur = None

    def _el(self, a, b) -> float:
        d = self.d
        return float(d.chk(d.drv.cuEventElapsedTime(a, b), "ev el")) * 1e-3

    def harvest(self, force: bool = False) -> None:
        """Read completed paired samples (step k and step k+1). Call site: after _halo_finish's sync (the stream has passed earlier steps)."""
        d = self.d
        byk = {k: (g, o) for k, g, o in self.pend}
        done = set()
        for k, g, o in self.pend:
            if k % self.every != 0 or (k + 1) not in byk:
                continue
            nx = byk[k + 1]
            e = self.sets[g]
            e_n0 = self.sets[nx[0]][0]
            if not force:
                st = d.drv.cuEventQuery(e_n0)
                st = st[0] if isinstance(st, tuple) else st
                if int(st) != 0:
                    continue
            else:
                d.chk(d.drv.cuEventSynchronize(e_n0), "ev sync")
            done.update((k, k + 1))
            el = self._el
            step = el(e[0], e_n0)
            if o:
                v = dict(
                    A=el(e[0], e[1]),
                    idle=el(e[1], e[2]),
                    unpack=el(e[2], e[3]),
                    B=el(e[3], e[4]),
                    pack=el(e[4], e[5]),
                )
                busy_end = el(e[0], e[5])
            else:
                v = dict(
                    A=0.0,
                    B=el(e[0], e[4]),
                    pack=el(e[4], e[5]),
                    idle=el(e[5], e[2]),
                    unpack=el(e[2], e[3]),
                )
                busy_end = el(e[0], e[3])
            v["step"] = step
            v["gap"] = step - busy_end
            if self.asy:
                v["xfer"] = el(e[6], e[7])
                v["xwait"] = el(e[5], e[6])
            for kk, x in v.items():
                self.acc[kk].append(x)
            self.ks.append(k)
        self.pend = [x for x in self.pend if x[0] not in done]
        if force:
            self.pend = []

    def stats(self) -> dict:
        import numpy as _np

        out = {"every": self.every, "n": len(self.acc["step"])}
        for k, v in list(self.acc.items()) + list(self.host.items()):
            if v:
                a = _np.asarray(v)
                out[k] = {
                    "mean": float(a.mean()),
                    "p50": float(_np.median(a)),
                    "p90": float(_np.percentile(a, 90)),
                    "max": float(a.max()),
                }
        # raw samples (GPU side, seconds): for per-phase (source-on / source-off) analysis by step number
        out["raw"] = {
            "k": self.ks,
            **{k: [round(x * 1e6, 2) for x in self.acc[k]] for k in self.KEYS if self.acc[k]},
        }
        return out


class Sim3DMPI:
    """x-chunked Sim3D. Same parameters as Sim3D, plus comm and ghost (overlap layer count G)."""

    def __init__(
        self,
        mesh: RectilinearMesh,
        shapes=(),
        eps_bg: float = 1.0,
        averaging: str = "subpixel",
        dt: float | None = None,
        comm=None,
        ghost: int = 4,
        backend: str = "numba",
        xcost=None,
        pml_R: float = 1e-10,
        pml_order: float = 3,
        xchg: str = "E",
        pml_split: str = "full",
        bloch=(None, None, None),
        bg_poles: tuple = (),
        pml_mat_fc: float | None = None,
        cfg=None,
        dist=None,
    ) -> None:
        from ...config import Distributed, KernelConfig

        self.cfg = cfg if cfg is not None else KernelConfig()
        self.dist = dist if dist is not None else Distributed()
        # bloch: as in Sim3D, y/z only (x is chunked)
        # pml_split='pml': H, D store only full fields; split parts updated only at PML cells (see Sim3D); with xchg='E' the overlap's full fields are likewise recomputed locally.
        # xchg='E': exchange only the overlap layers of Ex, Ey, Ez each step (needs ghost >= 2). D, H split parts in the overlap are recomputed locally:
        #   H (half-node) depends only on E on both sides, D (node) only on H on both sides, so with correct ghost E, D and H within 1 layer of the chunk end stay correct;
        #   the owned region's off-diagonal terms need Dx(s−½), Dy/Dz(e), all within that range. xchg='full': exchange all 15 arrays (old approach).
        if bloch[0] is not None:
            raise ValueError(
                "Bloch periodic axes in Sim3DMPI only support y and z (x is decomposed)"
            )
        if xchg not in ("E", "full"):
            raise ValueError("xchg must be 'E' or 'full'")
        if pml_split == "pml" and xchg != "E":
            raise ValueError("pml_split='pml' only supports xchg='E'")
        if xchg == "E" and int(ghost) < 2:
            raise ValueError("xchg='E' requires ghost >= 2")
        if backend == "gpu":
            if xchg != "E":
                raise ValueError("backend='gpu' only supports xchg='E'")
            pml_split = "pml"
        self.xchg = xchg
        self.gpu = backend == "gpu"
        self.comm = comm if comm is not None else dcomm.world()
        self.rank, self.size = self.comm.Get_rank(), self.comm.Get_size()
        self.G = G = int(ghost)
        gx = mesh.lines[0]
        nn = gx.size
        if xcost is None:
            cuts = np.round(np.linspace(0, nn, self.size + 1)).astype(int)
        elif backend == "cpp":
            cuts = minmax_cuts(np.asarray(xcost(gx), float), self.size, 2 * G)
        else:
            cw = np.concatenate([[0.0], np.cumsum(np.asarray(xcost(gx), float))])
            cuts = np.round(
                np.interp(np.linspace(0, cw[-1], self.size + 1), cw, np.arange(nn + 1))
            ).astype(int)
            cuts[0], cuts[-1] = 0, nn
        xc = str(self.dist.xcuts or "").strip()
        if xc and self.size > 1:
            # explicit cut points (global node indices, size+1 of them, 0 … nn): computed by cluster/xcal.py from measured per-rank costs.
            # Cuts only affect which layers each rank owns, not any cell's formulas (x normals bitwise, y/z plane partial sums ≤ 1e-12, same partition).
            uc = np.array([int(v) for v in xc.split(",")], dtype=int)
            if uc.size != self.size + 1 or uc[0] != 0 or uc[-1] != nn or np.any(np.diff(uc) <= 0):
                raise ValueError(
                    f"xcuts requires {self.size + 1} strictly increasing cuts 0..{nn}, got {xc}"
                )
            cuts = uc
        self.s, self.e = int(cuts[self.rank]), int(cuts[self.rank + 1])  # owned nodes [s, e)
        if self.size > 1 and int(np.min(np.diff(cuts))) < 2 * G:
            raise ValueError("Each rank must own at least 2*G x-nodes; reduce rank count")
        first, last = self.rank == 0, self.rank == self.size - 1
        self.lo = 0 if first else self.s - G  # local node range [lo, hi)
        self.hi = nn if last else self.e + G
        self.gl = self.s - self.lo  # left overlap layer count (0 or G)
        self.nown = self.e - self.s
        sub = RectilinearMesh(
            [gx[self.lo : self.hi], mesh.lines[1], mesh.lines[2]],
            pml=[(0.0, 0.0), mesh.pml[1], mesh.pml[2]],
        )
        if dt is None:
            from .mesh import default_dt  # 12-18: per-axis min steps (global mesh), as single-GPU

            dt = default_dt(mesh.lines, self.cfg.dt_rule)
        from .fdtd3d import pml_mat_fc as _pml_fc
        from .fdtd3d import pml_mat_mode, pml_mat_split

        orig_shapes, pm_info, pm_box = list(shapes), None, None
        if pml_mat_mode(self.cfg) == "const" and (
            any(getattr(s, "poles", ()) for s in shapes) or bg_poles
        ):
            # PML cut planes must be defined on the global mesh (submesh has x pml=0); Sim3D skips slicing when it sees pre-sliced pieces
            shapes, pm_box, pm_info = pml_mat_split(
                mesh.lines,
                mesh.pml,
                list(shapes),
                eps_bg,
                tuple(bg_poles),
                dt,
                _pml_fc(pml_mat_fc, self.cfg)[0],
            )
        # FAST's CFS decision (PML ≥ 20 layers per side) uses global-mesh layer counts: the submesh has x pml=0, so counting locally would miss the x PML
        # and could differ from the single-GPU decision. PML R/order come from constructor args (make_sim passes spec.grid.pml).
        from .fdtd3d import pml_min_layers as _pml_nl

        nl_hint = _pml_nl(
            [
                pml_sigma(
                    mesh.lines[a],
                    mesh.lines[a][0],
                    mesh.lines[a][-1],
                    *mesh.pml[a],
                    pml_R,
                    pml_order,
                )
                for a in range(3)
            ]
        )
        sim = Sim3D(
            sub,
            shapes,
            eps_bg,
            averaging,
            bloch=bloch,
            dt=dt,
            pml_R=pml_R,
            pml_order=pml_order,
            backend=backend,
            pml_split=pml_split,
            bg_poles=bg_poles,
            pml_mat_fc=pml_mat_fc,
            pml_layers_hint=nl_hint,
            cfg=self.cfg,
        )
        if backend == "gpu" and self.size > 1 and self.dist.halo_overlap:
            sim.gpu_xsplit = True  # GPU backend adds x-layer start i0 to kH; after the first step _overlap_setup splits the graph (see fdtd3d_gpu_cpp)
        if pm_info is not None:  # when fc follows the source, re-slice on the global mesh
            sim._pml_mat_src = (mesh.lines, mesh.pml, orig_shapes)
            sim.pml_mat_info, sim._pml_box = pm_info, pm_box
        # slice the global x PML profile (node sigma_e, half-node sigma_m) and recompute x-direction update coefficients
        se = pml_sigma(gx, gx[0], gx[-1], *mesh.pml[0], pml_R, pml_order)
        sm = pml_sigma(0.5 * (gx[1:] + gx[:-1]), gx[0], gx[-1], *mesh.pml[0], pml_R, pml_order)
        sim.se[0], sim.sm[0] = se[self.lo : self.hi], sm[self.lo : self.hi - 1]
        for c in "yz":  # only y, z components have an x-derivative part (c, 0)
            sim.cD[(c, 0)] = sim._coef(sim.se[0], dt, 0)
            sim.cH[(c, 0)] = sim._coef(sim.sm[0], dt, 0)
        if (
            getattr(sim, "pml_disp", "off") == "cfs"
        ):  # CFS coefficient tables likewise recomputed from the global x profile
            sim._cfs_tables()
        self.sim = sim
        self.mesh = mesh
        self.N = [
            int(l.size - 1) for l in mesh.lines
        ]  # global cell counts (frontend reporting; local ones are self.sim.N)
        self.dt = sim.dt
        # backend='cpp': update only this rank's owned x layers (no recomputation in the overlap), exchange 1 layer after each stage (see _stage).
        # The local mesh still carries G >= 2 overlap layers so ε averaging / off-diagonal u at node e match serial (u at both local-mesh ends is zeroed).
        self.own = backend == "cpp"
        if self.own and self.size > 1 and MPI is dcomm._Shim:
            raise NotImplementedError(
                "Multi-rank backend='cpp' staged non-blocking exchange requires mpi4py (TCP comm only supports numba/gpu halo mode)"
            )
        if self.own:
            if G < 2:
                raise ValueError("backend='cpp' requires ghost >= 2")
            self.xchg = "own"
            sim._xown = (self.gl, self.gl + self.nown)
            sim._xhook = self._stage
            self._od = (
                bool(self.comm.allreduce(int(sim.offdiag), op=MPI.MAX)) if self.size > 1 else False
            )

    # ------------------------------------------------------------ owned-region mode stage exchange (backend='cpp')
    # Owned nodes [s, e), half-nodes [s, e) (half-node i lies between nodes i, i+1). Neighbor data needed (1 layer each):
    #   after H update: H_y, H_z half-node s−1 (∂x of D_y, D_z at node s) ← left; H_x node e (y/z flux planes) ← right
    #   after D update (with off-diagonal terms): D_x half-node s−1 ← left; D_y, D_z node e ← right (off-diagonal terms of E_x(e−½), E_y/E_z(s))
    #   after E update: E_y, E_z node e (∂x of H_y, H_z at half-node e−1, and y/z flux planes) ← right
    def _xfer_start(self, key, toR, fromL, toL, fromR) -> None:
        """Post a bidirectional non-blocking exchange: toR/toL are array lists sent to the right/left neighbor (packed immediately); fromL/fromR unpacked in _xfer_finish.
        Messages to the right use tag 1, to the left tag 2. Buffers cached by key."""
        L = self.rank - 1 if self.rank > 0 else MPI.PROC_NULL
        R = self.rank + 1 if self.rank < self.size - 1 else MPI.PROC_NULL
        bufs = self._bufs.get(key)
        if bufs is None:
            bufs = [
                np.empty(sum(x.size for x in a), self.sim.dtype) for a in (toR, fromL, toL, fromR)
            ]
            self._bufs[key] = bufs
        sR, rL, sL, rR = bufs
        reqs = []
        if fromL:
            reqs.append(self.comm.Irecv(rL, source=L, tag=1))
        if fromR:
            reqs.append(self.comm.Irecv(rR, source=R, tag=2))
        for arrs, buf, dest, tag in ((toR, sR, R, 1), (toL, sL, L, 2)):
            if arrs:
                o = 0
                for x in arrs:
                    buf[o : o + x.size] = x.ravel()
                    o += x.size
                reqs.append(self.comm.Isend(buf, dest=dest, tag=tag))
        self._pend[key] = (reqs, fromL, rL, fromR, rR)

    def _xfer_finish(self, key) -> None:
        p = self._pend.pop(key, None)
        if p is None:
            return
        reqs, fromL, rL, fromR, rR = p
        MPI.Request.Waitall(reqs)
        for arrs, buf in ((fromL, rL), (fromR, rR)):
            o = 0
            for x in arrs:
                x[...] = buf[o : o + x.size].reshape(x.shape)
                o += x.size

    def _stage(self, stage: str, phase: str = "both") -> None:
        """phase: 'start' posts the exchange, 'finish' waits and unpacks, 'both' does both (blocking). H, E use start/finish to overlap with computation."""
        if self.size == 1:
            return
        if not hasattr(self, "_bufs"):
            self._bufs, self._pend = {}, {}
        if phase == "finish":
            self._xfer_finish(stage)
            return
        s = self.sim
        gl, e = self.gl, self.gl + self.nown  # local indices: owned region [gl, e)
        hasL, hasR = self.rank > 0, self.rank < self.size - 1
        if stage == "H":
            F = s.Hfull
            self._xfer_start(
                "H",
                [F["y"][e - 1], F["z"][e - 1]] if hasR else [],
                [F["y"][gl - 1], F["z"][gl - 1]] if hasL else [],
                [F["x"][gl]] if hasL else [],
                [F["x"][e]] if hasR else [],
            )
        elif (
            stage == "HL"
        ):  # single-pass H + D: H_x(s) to the left (left neighbor's y/z flux planes)
            F = s.Hfull
            self._xfer_start(
                "HL", [], [], [F["x"][gl]] if hasL else [], [F["x"][e]] if hasR else []
            )
        elif (
            stage == "HR"
        ):  # single-pass H + D: H_y, H_z(e−1) to the right (right neighbor's ∂x of D_y, D_z(s))
            F = s.Hfull
            self._xfer_start(
                "HR",
                [F["y"][e - 1], F["z"][e - 1]] if hasR else [],
                [F["y"][gl - 1], F["z"][gl - 1]] if hasL else [],
                [],
                [],
            )
        elif stage == "D":
            if not self._od:
                return
            # only ranks with off-diagonal terms in the owned region (_cpp_box non-empty) need neighbors' D; ranks exchange this flag on first call
            if not hasattr(self, "_need"):
                mine = int(any(b is not None for b in s._cpp_box.values()))
                self._need = self.comm.allgather(mine)
            need = self._need
            me = need[self.rank]
            nR = hasR and need[self.rank + 1]  # right neighbor needs my data
            nL = hasL and need[self.rank - 1]
            F = s.Dfull
            # with dispersion, send D − ΣP (the quantity the owned region's off-diagonal terms need); received layers go into D's overlap, read only by off-diagonal terms there
            row = s._cpp_dmrow
            self._xfer_start(
                "D",
                [row("x", e - 1)] if nR else [],
                [F["x"][gl - 1]] if (hasL and me) else [],
                [row("y", gl), row("z", gl)] if nL else [],
                [F["y"][e], F["z"][e]] if (hasR and me) else [],
            )
        elif stage == "E":
            E = s.__dict__.get(
                "_Eraw", s.E
            )  # E not materialized: raw arrays; materialize the sent layers first
            if hasL and s._cpp_ee:
                from . import fdtd3d_cpp as K

                for c in "yz":
                    K.ee_sync(s._cpp_ev[c], gl, gl + 1)
            self._xfer_start(
                "E",
                [],
                [],
                [E["Ey"][gl], E["Ez"][gl]] if hasL else [],
                [E["Ey"][e], E["Ez"][e]] if hasR else [],
            )
        if phase == "both":
            self._xfer_finish(stage)

    def flush(self) -> None:
        """Complete in-flight exchanges and deferred E flux accumulation (called automatically at run_until end; with bare step(), call before reading fluxes)."""
        if self.own:
            self._stage("E", "finish")
            self.sim._cpp_flush()
        self.sync_halo()
        # GPU: bring flux-plane accumulation / fields back to host (DistPlane reads the sub-Sim3D's flux planes directly). Previously triggered incidentally by run_until's
        # trailing fields_finite reading sim.E; after the check moved device-side it no longer triggers (values unchanged).
        g = self.sim.__dict__.get("_gpu")
        if g is not None and hasattr(g, "sync"):
            # Like Sim3D.run_until, fetch only flux planes; fields stay marked pending, reading sim.E etc. still fetches the full field via _LazyE.
            # Previously this did a full-field transfer + host-side O2 D reconstruction; crossing r40 on 2 GPUs cost ~4 s per rank, all counted in stepping (single-GPU has no such item).
            # Flux-plane arrays are bitwise identical to those fetched by sync(). LFDTD_SYNC_PLANES=0 reverts to full-field fetch.
            sp = getattr(g, "sync_planes", None)
            if sp is not None and self.cfg.sync_planes:
                sp()
            else:
                g.sync()

    # ------------------------------------------------------------ boundary-layer exchange
    def _state(self):
        """Arrays to exchange and their x-direction type (True = half-node, one fewer along x)."""
        s = self.sim
        out = [(s.E["E" + c], c == "x") for c in AX]
        if self.xchg == "E":
            return out
        out += [(a, k[0] == "x") for k, a in s.Ds.items()]
        out += [(a, k[0] != "x") for k, a in s.Hs.items()]
        if (
            getattr(s, "pml_disp", "off") == "cfs"
        ):  # CFS: ψ (pml split: ψ_b1 in Hs/Ds, ψ_b2 in Hr/Dr; full: Hpsi/Dpsi)
            if s.pml_split == "pml":
                out += [(s.Dr[c], c == "x") for c in AX]
                out += [(s.Hr[c], c != "x") for c in AX]
            else:
                out += [(a, k[0] == "x") for k, a in s.Dpsi.items()]
                out += [(a, k[0] != "x") for k, a in s.Hpsi.items()]
        return out

    def _swap(self, snd, rcv, dest, src) -> None:
        sb = np.ascontiguousarray(np.concatenate([x.ravel() for x in snd]))
        rb = np.empty(sum(x.size for x in rcv), self.sim.dtype)
        self.comm.Sendrecv(sb, dest=dest, recvbuf=rb, source=src)
        if src != MPI.PROC_NULL:
            o = 0
            for x in rcv:
                x[...] = rb[o : o + x.size].reshape(x.shape)
                o += x.size

    def _exchange(self) -> None:
        if self.size == 1:
            return
        G, gl, no = self.G, self.gl, self.nown
        st = self._state()
        L = self.rank - 1 if self.rank > 0 else MPI.PROC_NULL
        R = self.rank + 1 if self.rank < self.size - 1 else MPI.PROC_NULL
        # send the last G layers of my owned region to the right; left neighbor's data fills the left overlap [0, G)
        self._swap([a[gl + no - G : gl + no] for a, h in st], [a[0:G] for a, h in st], R, L)
        # send the first G layers of my owned region to the left (half-nodes send one fewer); right neighbor's data fills the right overlap
        self._swap(
            [a[gl : gl + G - (1 if h else 0)] for a, h in st],
            [a[a.shape[0] - G + (1 if h else 0) :] for a, h in st],
            L,
            R,
        )

    # ------------------------------------------------------------ time stepping
    @property
    def n(self) -> int:
        return self.sim.n

    @property
    def time(self) -> float:
        return self.sim.time

    # ------------------------------------------------------------ GPU overlap-layer exchange (backend='gpu')
    def _gpu_plan(self) -> None:
        """Build the exchange plan after the first step (GPU state exists only then): byte offsets of each component's send/receive layer segments in the device arrays,
        plus four pinned buffers (send-right, send-left, recv-left, recv-right). x is the slowest axis, so consecutive x layers are one contiguous device-memory span."""
        from .fdtd3d_gpu_cpp import _Drv, _ptr

        st = self.sim.__dict__["_gpu"]
        d = _Drv.get()
        G, gl, no = self.G, self.gl, self.nown
        hasL, hasR = self.rank > 0, self.rank < self.size - 1
        seg = {"sR": [], "sL": [], "rL": [], "rR": []}
        for a, c in enumerate(AX):
            arr = st.E[a]
            shp = self.sim._shape("E" + c)
            isz = int(np.dtype(st.fdtF).itemsize)
            assert int(np.prod(shp)) == int(arr.size), (c, shp, arr.size)
            lay = int(shp[1] * shp[2]) * isz
            nx = int(shp[0])
            h = 1 if c == "x" else 0
            base = _ptr(arr)
            if hasR:
                seg["sR"].append((base + (gl + no - G) * lay, G * lay))
                seg["rR"].append((base + (nx - G + h) * lay, (G - h) * lay))
            if hasL:
                seg["sL"].append((base + gl * lay, (G - h) * lay))
                seg["rL"].append((base, G * lay))
        self._gseg = seg
        self._gbuf = {}
        self._gkeep = []
        for k, lst in seg.items():
            nb = sum(n for _, n in lst)
            if nb == 0:
                self._gbuf[k] = np.zeros(0, np.uint8)
                continue
            hp = d.chk(d.drv.cuMemHostAlloc(nb, 0), "cuMemHostAlloc")
            self._gkeep.append(hp)
            import ctypes

            self._gbuf[k] = np.ctypeslib.as_array((ctypes.c_uint8 * nb).from_address(int(hp)))
        self._gL = self.rank - 1 if hasL else MPI.PROC_NULL
        self._gR = self.rank + 1 if hasR else MPI.PROC_NULL
        self._gt = {"d2h": 0.0, "net": 0.0, "shm_wait": 0.0, "h2d": 0.0, "n": 0}
        self._gk = 0
        # D2H completion event (recorded in _halo_start, waited in _halo_finish); _hpend: an exchange has D2H queued but not yet complete
        self._gev = d.chk(d.drv.cuEventCreate(2), "cuEventCreate")  # 2 = CU_EVENT_DISABLE_TIMING
        self._hpend = False
        _ev = int(self.dist.mgprof)
        self._pf = _MGProf(_ev, d) if _ev > 0 else None
        # same-host neighbors: shared memory (/dev/shm, pinned-registered) direct send/receive — D2H into my send segment, neighbor H2Ds from it,
        # no TCP, no extra copy. LFDTD_DISTRIBUTED__HALO_SHM=0 disables (everything via comm.exchange).
        import os as _os
        import socket as _so

        self._shm_out, self._shm_in = {}, {}
        use = bool(self.dist.halo_shm) and _os.path.isdir("/dev/shm")
        hosts = self.comm.allgather(_so.gethostname() if use else None)
        tok = self.comm.bcast(_os.urandom(6).hex() if self.rank == 0 else None, 0)
        pairs = {"R": (self._gR, "sR", "rR"), "L": (self._gL, "sL", "rL")}
        same = {
            dd: (p != MPI.PROC_NULL and use and hosts[p] == hosts[self.rank])
            for dd, (p, _, _) in pairs.items()
        }
        # GPU-to-GPU direct link (LFDTD_DISTRIBUTED__HALO_P2P=auto|1|0, default auto): for same-host neighbors whose GPUs are mutually P2P-capable,
        # data goes D2D directly into receive slots on the neighbor's GPU (_P2PSeg); the shm segment keeps only the sequence header. Bytes identical to the shm path → bitwise-identical results.
        p2p, why = self._p2p_probe(same)
        for dd, (p, ks, kr) in pairs.items():
            if same[dd]:
                nb = 0 if p2p[dd] else len(self._gbuf[ks])
                self._shm_out[dd] = _ShmSeg(f"lfdtd_{tok}_{self.rank}_{p}", nb, True, d)
        self.comm.Barrier()
        for dd, (p, ks, kr) in pairs.items():
            if same[dd]:
                nb = 0 if p2p[dd] else len(self._gbuf[kr])
                self._shm_in[dd] = _ShmSeg(f"lfdtd_{tok}_{p}_{self.rank}", nb, False, d)
        self.comm.Barrier()
        for s in self._shm_out.values():
            s.unlink()  # both sides mapped: the name can go (no litter even if a process crashes)
        self._p2p_in, self._p2p_out = {}, {}
        for dd, (p, ks, kr) in pairs.items():
            if p2p[dd]:
                self._p2p_in[dd] = _P2PSeg(len(self._gbuf[kr]), d)
        hs = self.comm.allgather({dd: (s.handle, s.ss) for dd, s in self._p2p_in.items()})
        flag = d.drv.CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
        for dd, (p, ks, kr) in pairs.items():
            if p2p[dd]:
                hb, ss = hs[p][
                    "L" if dd == "R" else "R"
                ]  # right neighbor receives my right-send segment on its left side
                h = d.drv.CUipcMemHandle()
                _hset(h, hb)
                self._p2p_out[dd] = (
                    int(d.chk(d.drv.cuIpcOpenMemHandle(h, flag), "ipc open")),
                    int(ss),
                )
        self.comm.Barrier()
        self._gt["shm"] = sorted(set(self._shm_out) - set(self._p2p_out))
        self._gt["p2p"] = sorted(self._p2p_out)
        path = {}
        for dd, (p, _, _) in pairs.items():
            path[dd] = (
                None
                if p == MPI.PROC_NULL
                else ("p2p" if dd in self._p2p_out else "shm" if dd in self._shm_out else "tcp")
            )
        self._gt["path"] = path
        self._gt["p2p_why"] = why
        print(
            f"[halo] rank {self.rank}: L={path['L']} R={path['R']}" + (f" ({why})" if why else ""),
            flush=True,
        )
        self._async_setup(d)

    def _async_setup(self, d) -> None:
        """Async exchange (LFDTD_DISTRIBUTED__HALO_ASYNC, default 1; =0 reverts to same-stream exchange): send layers are first D2D-copied into staging on this GPU (main stream, a few µs);
        the actual transfer (P2P write to the neighbor GPU / D2H into shm or pinned buffers) and the receive H2D run on a second (non-blocking) stream,
        in parallel with the next step's graph A; the main stream waits for the receive event only before graph B. Bytes moved and sync semantics unchanged → bitwise-identical results.
        Ordering argument: see _halo_start_async / _halo_finish_async."""
        self._async = bool(self.dist.halo_async)  # on by default
        if not self._async:
            return
        drv, chk = d.drv, d.chk
        self._s2 = chk(drv.cuStreamCreate(1), "stream2")  # 1 = CU_STREAM_NON_BLOCKING
        self._ev_pk = chk(
            drv.cuEventCreate(2), "ev pack"
        )  # main stream: send layers copied into staging
        self._ev_rcv = chk(drv.cuEventCreate(2), "ev recv")  # stream 2: receive H2D complete
        self._astage = {}
        for dd, ks in (("R", "sR"), ("L", "sL")):
            nb = len(self._gbuf[ks])
            if nb:
                self._astage[dd] = (int(chk(drv.cuMemAlloc(nb), "stage alloc")), nb)
        if self._pf is not None:
            self._pf.asy = True
        print(f"[halo] rank {self.rank}: async (stream2) on", flush=True)

    def _p2p_probe(self, same: dict) -> tuple:
        """Decide per direction whether to use the GPU-to-GPU direct link. All ranks must call (contains collectives). Returns ({'R','L': bool}, explanation).
        Conditions: same host (same), distinct GPUs, neighbor GPU visible to this process (launcher puts all local GPUs in CUDA_VISIBLE_DEVICES with this rank's first),
        cuDeviceCanAccessPeer true both ways; with LFDTD_DISTRIBUTED__HALO_P2P_SYS=0, cross-NUMA GPU pairs are excluded. Result symmetric on both ends (AND)."""
        from .fdtd3d_gpu_cpp import _Drv

        mode = str(self.dist.halo_p2p).strip().lower()
        off = mode in ("0", "off", "no", "false")
        force = mode in ("1", "on", "yes", "true", "force")
        sys_ok = bool(self.dist.halo_p2p_sys)
        d = _Drv.get()
        bus, dev0 = None, None
        if not off:
            try:
                dev0 = d.chk(d.drv.cuDeviceGet(0), "dev")
                bus = _gpu_bus(d)
            except Exception:
                bus = None
        buses = self.comm.allgather(bus)
        numas = self.comm.allgather(_bus_numa(bus) if bus else -1)
        mine, notes = {}, []
        for dd, p in (("R", self._gR), ("L", self._gL)):
            ok, w = False, ""
            if p == MPI.PROC_NULL:
                w = ""
            elif off:
                w = "off"
            elif not same[dd]:
                w = "other host"
            elif bus is None or buses[p] is None:
                w = "no bus id"
            elif buses[p] == bus:
                w = "same gpu"
            elif not sys_ok and numas[p] != numas[self.rank]:
                w = "cross-numa disabled"
            else:
                try:
                    pdv = d.chk(d.drv.cuDeviceGetByPCIBusId(buses[p].encode()), "peer dev")
                    ok = bool(d.chk(d.drv.cuDeviceCanAccessPeer(dev0, pdv), "can peer"))
                    w = "" if ok else "no peer access"
                except Exception as e:
                    w = f"peer not visible ({type(e).__name__})"
            mine[dd] = ok
            if w and p != MPI.PROC_NULL:
                notes.append(f"{dd}:{w}")
        allv = self.comm.allgather(mine)
        res = {}
        for dd, p in (("R", self._gR), ("L", self._gL)):
            res[dd] = bool(mine[dd] and p != MPI.PROC_NULL and allv[p]["L" if dd == "R" else "R"])
            if mine[dd] and not res[dd]:
                notes.append(f"{dd}:peer side refused")
        if force:
            bad = [dd for dd, p in (("R", self._gR), ("L", self._gL)) if same[dd] and not res[dd]]
            if bad:
                raise RuntimeError(
                    f"halo_p2p=1 (LFDTD_DISTRIBUTED__HALO_P2P) but same-host neighbors cannot peer: {'; '.join(notes) or bad}"
                )
        return res, "; ".join(notes)

    def gpu_prepare(self) -> None:
        """Complete GPU initialization (compile, graph build, upload) and the exchange plan (pinned buffers, shm, P2P handles) before stepping, matching the single-GPU runner's
        accounting of _attach into setup. All ranks must call (the exchange plan contains collectives). No numerical change:
        these already happen in the first step, in the same order."""
        if not (self.gpu and self.size > 1):
            return
        if self.sim.__dict__.get("_gpu") is None:
            from . import fdtd3d_gpu as _G

            _G.attach(self.sim)
        if not hasattr(self, "_gseg"):
            self._gpu_plan()

    def _exchange_gpu(self) -> None:
        if self.size == 1:
            return
        if not hasattr(self, "_gseg"):
            self._gpu_plan()
        self._halo_start()
        self._halo_finish()

    def _halo_start(self) -> None:
        """Queue: D2H of the G layers of E at both ends of the owned region (into shm slots or pinned buffers), record event. No waiting."""
        if self._async:
            return self._halo_start_async()
        from .fdtd3d_gpu_cpp import _Drv

        d = _Drv.get()
        drv, chk = d.drv, d.chk
        self._gk += 1
        slot = self._gk & 1
        for dd, ks in (("R", "sR"), ("L", "sL")):
            po = self._p2p_out.get(dd)
            if po is not None:
                # GPU-to-GPU direct write: receive slot on the neighbor's GPU (IPC-mapped into this context), PCIe P2P write
                dst = po[0] + slot * po[1]
                o = 0
                for p, n in self._gseg[ks]:
                    chk(drv.cuMemcpyDtoDAsync(dst + o, p, n, d.stream), "P2P halo")
                    o += n
                continue
            so = self._shm_out.get(dd)
            dst = so.addr(slot) if so is not None else int(self._gbuf[ks].ctypes.data)
            o = 0
            for p, n in self._gseg[ks]:
                chk(drv.cuMemcpyDtoHAsync(dst + o, p, n, d.stream), "D2H halo")
                o += n
        pf = self._pf
        if pf is not None:
            pf.rec(5)
        chk(drv.cuEventRecord(self._gev, d.stream), "event halo")
        self._hpend = True

    def _halo_finish(self) -> None:
        """Wait for D2H completion → publish shm sequence / TCP exchange → wait for same-host neighbors → queue H2D into overlap layers (same stream; the next graph reading the overlap runs after it)."""
        import time as _t

        from .fdtd3d_gpu_cpp import _Drv

        if not self._hpend:
            return
        if self._async:
            return self._halo_finish_async()
        d = _Drv.get()
        drv, chk = d.drv, d.chk
        k = self._gk
        slot = k & 1
        t0 = _t.perf_counter()
        chk(drv.cuEventSynchronize(self._gev), "sync halo")
        for so in self._shm_out.values():
            so.publish(slot, k)
        t1 = _t.perf_counter()
        sends, recvs = {}, {}
        for dd, p, ks, kr in (("R", self._gR, "sR", "rR"), ("L", self._gL, "sL", "rL")):
            if p != MPI.PROC_NULL and dd not in self._shm_out:
                sends[p] = self._gbuf[ks]
                recvs[p] = self._gbuf[kr]
        if sends or recvs:
            dcomm.exchange(self.comm, sends, recvs)
        t2 = _t.perf_counter()
        for si in self._shm_in.values():
            si.wait(slot, k)
        t3 = _t.perf_counter()
        pf = self._pf
        if pf is not None:
            pf.rec(2)
        for dd, kr in (("L", "rL"), ("R", "rR")):
            pi = self._p2p_in.get(dd)
            if pi is not None:
                src = pi.addr(
                    slot
                )  # neighbor has finished writing (it synced its stream before publishing the sequence)
                o = 0
                for p, n in self._gseg[kr]:
                    chk(drv.cuMemcpyDtoDAsync(p, src + o, n, d.stream), "P2P unpack")
                    o += n
                continue
            si = self._shm_in.get(dd)
            src = si.addr(slot) if si is not None else int(self._gbuf[kr].ctypes.data)
            o = 0
            for p, n in self._gseg[kr]:
                chk(drv.cuMemcpyHtoDAsync(p, src + o, n, d.stream), "H2D halo")
                o += n
        t4 = _t.perf_counter()
        self._hpend = False
        g = self._gt
        g["d2h"] += t1 - t0
        g["net"] += t2 - t1
        g["shm_wait"] += t3 - t2
        g["h2d"] += t4 - t3
        g["n"] += 1
        if pf is not None:
            pf.rec(3)
            if pf.cur is not None:
                pf.host["fin_sync"].append(t1 - t0)
                pf.host["net"].append(t2 - t1)
                pf.host["shm_wait"].append(t3 - t2)
            pf.harvest()

    def _halo_start_async(self) -> None:
        """Main stream: D2D-copy send layers into staging (the next step's graph A kD only then overwrites the send layers) → record ev_pk.
        Stream 2: wait ev_pk → P2P write to neighbor slots / D2H into shm slots or pinned buffers → record _gev (host waits for it in _halo_finish).
        Single staging buffer: the next copy into staging happens after the next step's graph B, which the host queues only after waiting for this _gev."""
        from .fdtd3d_gpu_cpp import _Drv

        d = _Drv.get()
        drv, chk = d.drv, d.chk
        self._gk += 1
        slot = self._gk & 1
        s2 = self._s2
        for dd, ks in (("R", "sR"), ("L", "sL")):
            st = self._astage.get(dd)
            if st is None:
                continue
            o = 0
            for p, n in self._gseg[ks]:
                chk(drv.cuMemcpyDtoDAsync(st[0] + o, p, n, d.stream), "stage pack")
                o += n
        pf = self._pf
        if pf is not None:
            pf.rec(5)
        chk(drv.cuEventRecord(self._ev_pk, d.stream), "ev pk")
        chk(drv.cuStreamWaitEvent(s2, self._ev_pk, 0), "wait pk")
        if pf is not None:
            pf.rec(6, s2)
        for dd, ks in (("R", "sR"), ("L", "sL")):
            st = self._astage.get(dd)
            if st is None:
                continue
            po = self._p2p_out.get(dd)
            if po is not None:
                chk(drv.cuMemcpyDtoDAsync(po[0] + slot * po[1], st[0], st[1], s2), "P2P halo")
                continue
            so = self._shm_out.get(dd)
            dst = so.addr(slot) if so is not None else int(self._gbuf[ks].ctypes.data)
            chk(drv.cuMemcpyDtoHAsync(dst, st[0], st[1], s2), "D2H halo")
        if pf is not None:
            pf.rec(7, s2)
        chk(drv.cuEventRecord(self._gev, s2), "event halo")
        self._hpend = True

    def _halo_finish_async(self) -> None:
        """Wait for this rank's transfer to complete (_gev, on stream 2) → publish sequence / TCP exchange → wait for same-host neighbors →
        P2P: main-stream D2D on this GPU from receive slots into overlap layers (as before); shm/TCP: H2D into overlap on stream 2, main stream waits ev_rcv before queuing graph B.
        Overlap E is read only by graph B's boundary kH and written by graph B's kD(0..lo] / [hi..); graph A never touches it (see _overlap_setup),
        so stream-2 H2D can run in parallel with graph A. It is queued after this _gev, which follows the previous step's graph B → no conflict with the previous step's writes.
        Slot reuse: same argument as _ShmSeg/_P2PSeg (stream-2 H2D precedes the next transfer, already covered by the next _gev)."""
        import time as _t

        from .fdtd3d_gpu_cpp import _Drv

        d = _Drv.get()
        drv, chk = d.drv, d.chk
        k = self._gk
        slot = k & 1
        s2 = self._s2
        t0 = _t.perf_counter()
        chk(drv.cuEventSynchronize(self._gev), "sync halo")
        for so in self._shm_out.values():
            so.publish(slot, k)
        t1 = _t.perf_counter()
        sends, recvs = {}, {}
        for dd, p, ks, kr in (("R", self._gR, "sR", "rR"), ("L", self._gL, "sL", "rL")):
            if p != MPI.PROC_NULL and dd not in self._shm_out:
                sends[p] = self._gbuf[ks]
                recvs[p] = self._gbuf[kr]
        if sends or recvs:
            dcomm.exchange(self.comm, sends, recvs)
        t2 = _t.perf_counter()
        for si in self._shm_in.values():
            si.wait(slot, k)
        t3 = _t.perf_counter()
        pf = self._pf
        if pf is not None:
            pf.rec(2)
        h2d = False
        for dd, kr in (("L", "rL"), ("R", "rR")):
            pi = self._p2p_in.get(dd)
            if pi is not None:
                src = pi.addr(slot)
                o = 0
                for p, n in self._gseg[kr]:
                    chk(drv.cuMemcpyDtoDAsync(p, src + o, n, d.stream), "P2P unpack")
                    o += n
                continue
            if not self._gseg[kr]:
                continue
            si = self._shm_in.get(dd)
            src = si.addr(slot) if si is not None else int(self._gbuf[kr].ctypes.data)
            o = 0
            for p, n in self._gseg[kr]:
                chk(drv.cuMemcpyHtoDAsync(p, src + o, n, s2), "H2D halo")
                o += n
            h2d = True
        if h2d:
            chk(drv.cuEventRecord(self._ev_rcv, s2), "ev rcv")
            chk(drv.cuStreamWaitEvent(d.stream, self._ev_rcv, 0), "wait rcv")
        t4 = _t.perf_counter()
        self._hpend = False
        g = self._gt
        g["d2h"] += t1 - t0
        g["net"] += t2 - t1
        g["shm_wait"] += t3 - t2
        g["h2d"] += t4 - t3
        g["n"] += 1
        if pf is not None:
            pf.rec(3)
            if pf.cur is not None:
                pf.host["fin_sync"].append(t1 - t0)
                pf.host["net"].append(t2 - t1)
                pf.host["shm_wait"].append(t3 - t2)
            pf.harvest()

    def sync_halo(self) -> None:
        """In overlap mode, at step end the overlap E still holds locally computed values (exchange deferred into the next step's graph A). Call before reading overlap fields
        (time probes, full-field fetch): completes the exchange immediately. The next step then does not overlap this exchange (values unchanged)."""
        if self.gpu and getattr(self, "_hpend", False):
            self._halo_finish()

    def comm_stats(self) -> dict:
        out = dict(getattr(self, "_gt", {}))
        out["overlap"] = bool(getattr(self, "_ovl", False))
        pf = getattr(self, "_pf", None)
        if pf is not None:
            pf.harvest(force=True)
            out["prof"] = pf.stats()
        hs, hc = getattr(self, "_hstep", None), getattr(self, "_hcb", None)
        if hs:
            a, c = np.asarray(hs), np.asarray(hc)
            med = float(np.median(a))
            big = a > 3 * med
            out["hostprof"] = {
                "steps": int(a.size),
                "step_sum": float(a.sum()),
                "step_p50": med,
                "step_p90": float(np.percentile(a, 90)),
                "step_big_n": int(big.sum()),
                "step_big_sum": float(a[big].sum()),
                "cb_sum": float(c.sum()),
                "cb_p50": float(np.median(c)),
                "cb_big_n": int((c > 1e-3).sum()),
                "cb_big_sum": float(c[c > 1e-3].sum()),
                "slow_steps": [
                    [int(i), round(float(a[i]) * 1e3, 2)] for i in np.argsort(a)[-12:][::-1]
                ],
                "slow_cb": [
                    [int(i), round(float(c[i]) * 1e3, 2)] for i in np.argsort(c)[-12:][::-1]
                ],
            }
        out.update({"comm_" + k: v for k, v in getattr(self.comm, "stats", {}).items()})
        return out

    def _overlap_setup(self) -> bool:
        """After the first step, decide whether to overlap exchange with computation (LFDTD_DISTRIBUTED__HALO_OVERLAP, default 1). kH layer i reads only E x-layers i, i+1
        (Ex reads half-node i); overlap E is nodes [0, G) and [nxn−G, nxn) (Ex's right side is half-node nxn−G). Hence
        kH layers [lo, hi), lo = G (left neighbor) / 0, hi = nxn−G−1 (right neighbor) / n0, never read the overlap and can run during the exchange (graph A)."""
        if not self.dist.halo_overlap:
            return False
        st = self.sim.__dict__.get("_gpu")
        if st is None or not hasattr(st, "build_split"):
            return False
        # kH needs i0: the default tier gets it via _xsplit; segmented (SEG) already has it, using segment-boundary-aligned splitting (_xsplit_seg, incl. z-split launches).
        # Streaming (STREAM) loops over x within a block, no i0; SEG_FUSE/SEG_DAG have different node structure → no overlap (fall back to post-step exchange, values unchanged).
        # Cross-step graphs (TSKEW/TPERSIST) are unused in multi-GPU (this class calls step per step), so overlap is unaffected.
        if getattr(st, "_stream", False) or not (
            getattr(st, "_xsplit", False) or getattr(st, "_xsplit_seg", False)
        ):
            return False
        G = self.G
        nxn = int(self.sim._shape("Ey")[0])
        n0 = int(st.gH[1])
        lo = G if self.rank > 0 else 0
        hi = nxn - G - 1 if self.rank < self.size - 1 else n0
        return bool(st.build_split(lo, hi))

    def step(self) -> None:
        if self.gpu and self.size > 1:
            ovl = getattr(self, "_ovl", None)
            pf = getattr(self, "_pf", None)
            if ovl:
                # graph A (interior kH) → host completes the previous step's exchange (GPU computes A meanwhile) → graph B (boundary kH + rest), then queue the next D2H
                if pf is None:
                    self.sim.__dict__["_gpu"].step_overlap(self._halo_finish)
                    self._halo_start()
                    return
                pf.begin(True)

                def mid():
                    pf.rec(1)
                    self._halo_finish()

                self.sim.__dict__["_gpu"].step_overlap(mid)
                pf.rec(4)
                self._halo_start()
                pf.end()
                return
            if pf is not None:
                pf.begin(False)
            self.sim.step()
            if pf is not None:
                pf.rec(4)
            self._exchange_gpu()
            if pf is not None:
                pf.end()
            if ovl is None:
                self._ovl = self._overlap_setup()
            return
        self.sim.step()  # flux DFT accumulates inside step, using owned-region (correct) values
        if self.gpu:
            self._exchange_gpu()
        elif not self.own:  # owned-region mode already exchanged within step's stages
            self._exchange()

    def run_until(self, t_end: float, callback=None) -> None:
        if getattr(self, "_pf", None) is not None or int(self.dist.mgprof) > 0:
            return self._run_until_prof(t_end, callback)
        while self.time < t_end - 1e-12:
            self.step()
            if callback is not None:
                callback(self)
        self.flush()
        if not self.sim.fields_finite():
            raise FloatingPointError("NaN/Inf encountered in fields")

    def _run_until_prof(self, t_end: float, callback=None) -> None:
        """Same as run_until, additionally recording host-side wall time of each step() and callback (when LFDTD_MGPROF is on; launch sequence unchanged)."""
        import time as _t

        hs = self.__dict__.setdefault("_hstep", [])
        hc = self.__dict__.setdefault("_hcb", [])
        while self.time < t_end - 1e-12:
            t0 = _t.perf_counter()
            self.step()
            t1 = _t.perf_counter()
            if callback is not None:
                callback(self)
            t2 = _t.perf_counter()
            hs.append(t1 - t0)
            hc.append(t2 - t1)
        self.flush()
        if not self.sim.fields_finite():
            raise FloatingPointError("NaN/Inf encountered in fields")

    # ------------------------------------------------------------ sources
    def _pml_mat_follow(self, f) -> None:
        """fc follows the source (Sim3D._pml_mat_follow): all ranks call (the source may land on only some ranks), keeping fc identical across ranks."""
        if self.sim._pml_mat_follow(f) and getattr(self, "own", False):
            self._od = (
                bool(self.comm.allreduce(int(self.sim.offdiag), op=MPI.MAX))
                if self.size > 1
                else False
            )

    def add_plane_source(
        self, comp: str, axis: str, pos: float, pulse, amplitude: complex = 1.0
    ) -> None:
        """Plane source. axis='x': every rank whose local x range (including overlap) strictly contains pos injects (with xchg='E' the overlap's D is not overwritten,
        so neighbors must inject too; copies outside the owned region do not affect owned-region results); axis='y'/'z': all ranks inject.
        Skip when pos falls on the outermost end nodes of the local mesh (in the rounding sense): those nodes are the outermost overlap layers and do not affect the owned region;
        injecting there could, via rounding, put pos slightly outside the local mesh and raise (with 16 ranks at res 40, rank 5's local start was exactly the source plane;
        one rank raising deadlocked the whole MPI job)."""
        self._pml_mat_follow(getattr(pulse, "f0", None))
        if axis == "x":
            gx = self.sim.g[0]
            tol = 1e-9 * float(np.min(np.diff(gx)))
            if not (gx[0] + tol < pos < gx[-1] - tol):
                return
        self.sim.add_plane_source(comp, axis, pos, pulse, amplitude)

    def add_mode_source(self, src: dict) -> int:
        """Broadband mode source (modes3d.mode_source_data, global indices). x normal: every rank whose local x range strictly contains source node k injects
        (same approach as add_plane_source); other normals: each rank injects the part within its local x range. Returns the number of sources added by this rank."""
        self._pml_mat_follow(src.get("f0", float(np.mean(src["fq"])) if src.get("fq") else None))
        nloc = self.sim.N[0]
        if src["axis"] == 0 and not (0 < src["k"] - self.lo < nloc):
            return 0
        return self.sim.add_mode_source(src, off=(self.lo, 0, 0))

    def add_gaussian_source(
        self,
        axis,
        pos,
        waist,
        center,
        pulse,
        amplitude: float = 1.0,
        eps_bg=None,
        tilt=(0.0, 0.0),
        pol: str = "b",
    ):
        """Gaussian beam source (Sim3D.add_gaussian_source, global coordinates). Only ranks whose local x range strictly contains the injection plane inject
        (as in add_plane_source); ranks whose local transverse range does not intersect the 6·w0 support also skip. Each rank builds templates on its local window;
        add_mode_source's off clipping guarantees nodes are neither duplicated nor missed (overlapping ghost nodes are added once in each copy and agree after exchange)."""
        self._pml_mat_follow(getattr(pulse, "f0", None))
        a = AX.index(axis) if isinstance(axis, str) else int(axis)
        b, c = (a + 1) % 3, (a + 2) % 3
        g = self.sim.g[a]
        tol = 1e-9 * float(np.min(np.diff(g)))
        if not (g[0] + tol < pos < g[-1] - tol):
            return None
        rc = 6.0 * float(waist)
        for t, c0 in ((b, center[0]), (c, center[1])):
            lo_, hi_ = float(self.sim.g[t][0]), float(self.sim.g[t][-1])
            if hi_ <= c0 - rc or lo_ >= c0 + rc:
                return None
        out = self.sim.add_gaussian_source(
            axis, pos, waist, center, pulse, amplitude=amplitude, eps_bg=eps_bg, tilt=tilt, pol=pol
        )
        out["k"] = int(out["k"]) + int(
            self.lo
        )  # local k → global k (diagnostics only; the source was placed at local indices)
        return out

    # ------------------------------------------------------------ flux planes
    def add_flux_plane(
        self, name: str, axis: str, pos: float, freqs, lo=None, hi=None
    ) -> DistPlane:
        """Flux plane with normal axis; lo/hi are global ranges on the two transverse axes (b, c) = (axis+1, axis+2 cyclic).
        axis='x': only the rank owning that node layer accumulates; axis='y'/'z': the x range is each rank's owned interval (shared endpoint nodes get trapezoidal half weights, summing to full weight)."""
        a = AX.index(axis)
        b, c = (a + 1) % 3, (a + 2) % 3
        nf = len(np.asarray(freqs))
        lines = self.mesh.lines
        lo_g = list(lo) if lo is not None else [lines[b][0], lines[c][0]]
        hi_g = list(hi) if hi is not None else [lines[b][-1], lines[c][-1]]
        gx = lines[0]
        if a == 0:
            kk = int(np.argmin(np.abs(gx - pos)))
            if not (self.s <= kk < self.e):
                return DistPlane(self.comm, None, nf, self)
            # transverse (y, z) ranges passed to Sim3D as-is: default None takes one period on periodic axes (excluding image layers), full length on non-periodic axes
            mon = self.sim.add_flux_plane(name, axis, pos, freqs, lo=lo, hi=hi)
            return DistPlane(self.comm, mon, nf, self)
        ix = 0 if b == 0 else 1  # position of x within lo/hi
        xl = max(lo_g[ix], float(gx[self.s]))
        xh = min(hi_g[ix], float(gx[min(self.e, gx.size - 1)]))
        if not xh > xl + 1e-12:
            return DistPlane(self.comm, None, nf, self)
        lo_g[ix], hi_g[ix] = xl, xh
        mon = self.sim.add_flux_plane(name, axis, pos, freqs, lo=lo_g, hi=hi_g)
        return DistPlane(self.comm, mon, nf, self)

    # ------------------------------------------------------------ misc
    def local_info(self) -> dict:
        return dict(
            rank=self.rank,
            size=self.size,
            own=(self.s, self.e),
            local=(self.lo, self.hi),
            ghost=self.G,
            local_shape=tuple(n + 1 for n in self.sim.N),
        )

    def close(self) -> None:
        """Release the halo transports so a second port injection in the same process starts
        clean: shm host registrations, P2P IPC mappings, pinned/staging buffers and the async
        stream/events. Idempotent and a no-op for single-rank / CPU runs (no halo state).
        A barrier keeps ranks in lockstep so no peer is mid-exchange when segments drop.
        Resource teardown is best-effort: it runs in the runner's finally and must not mask
        the original exception. No numerical state is touched."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        if self.size > 1:
            with contextlib.suppress(Exception):
                self.comm.Barrier()
        for seg in list(getattr(self, "_shm_out", {}).values()):
            seg.close()
        for seg in list(getattr(self, "_shm_in", {}).values()):
            seg.close()
        if not self.gpu or not hasattr(self, "_gseg"):
            return
        from .fdtd3d_gpu_cpp import _Drv

        d = _Drv.get()
        drv = d.drv
        for ptr, _ss in getattr(self, "_p2p_out", {}).values():
            with contextlib.suppress(Exception):
                drv.cuIpcCloseMemHandle(ptr)
        for seg in getattr(self, "_p2p_in", {}).values():
            with contextlib.suppress(Exception):
                drv.cuMemFree(seg.base)
        for ptr in getattr(self, "_gkeep", []):
            with contextlib.suppress(Exception):
                drv.cuMemFreeHost(ptr)
        for ptr, _nb in getattr(self, "_astage", {}).values():
            with contextlib.suppress(Exception):
                drv.cuMemFree(ptr)
        for ev in ("_gev", "_ev_pk", "_ev_rcv"):
            handle = getattr(self, ev, None)
            if handle is not None:
                with contextlib.suppress(Exception):
                    drv.cuEventDestroy(handle)
        s2 = getattr(self, "_s2", None)
        if s2 is not None:
            with contextlib.suppress(Exception):
                drv.cuStreamDestroy(s2)
