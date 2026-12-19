"""Simulation job lifecycle + ``make_sim`` + provenance + atomic single-file mode cache.

One run = one job (inject one port); N ports = N jobs. Each job writes a directory
with project/spec freeze, provenance, job/progress state, result.json, plots and
fields.npz. The port-mode disk cache is a single atomic ``.npz`` (uint8 UTF-8 JSON
metadata + numeric arrays, ``allow_pickle=False``, pid+random temp file +
``os.replace``). Distributed call sites exchange pure data (no pickle).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import time
import traceback
import warnings
import zipfile

import numpy as np

from .. import errors, materials
from ..analysis import results
from ..model import assembler as B
from ..model import mesh as M
from ..model import ports
from ..model import validate as V
from . import comm
from ._kernels._mode_worker import RefMap as _RefMap
from ._kernels._mode_worker import resample_mode as _resample_mode
from ._worker_bootstrap import pin_child_threads as _pin_child_threads

AXES = ("x", "y", "z")

PACKAGE_VERSION = "0.1.0"
CACHE_FORMAT_VERSION = 1


# ---------------------------------------------------------------- utilities
def _unwrap(mon):
    return mon.mon if hasattr(mon, "mon") else mon


def _flux(mon):
    m = _unwrap(mon)
    return 0.5 * (
        np.sum(np.real(m.Eb * np.conj(m.Hc)) * m.w_b, axis=(1, 2))
        - np.sum(np.real(m.Ec * np.conj(m.Hb)) * m.w_c, axis=(1, 2))
    )


def _gauss_in_box(b) -> str:
    g = b.gauss
    ax = g["axis"]
    fc = {f["name"]: f for f in b.faces}
    lo, hi = fc[f"b{ax}m"]["pos"], fc[f"b{ax}p"]["pos"]
    if not (lo < g["pos"] < hi):
        return "outside"
    a = AXES.index(ax)
    tb, tc = AXES[ports._BC[a][0]], AXES[ports._BC[a][1]]
    span = fc[f"b{ax}m"]["lo"]
    r = 3.0 * float(g["waist"])
    for name, c0 in ((tb, float(g["center"][0])), (tc, float(g["center"][1]))):
        s0, s1 = span[name]
        if not (s0 <= c0 - r and c0 + r <= s1):
            return "partial"
    return "inside"


def _write_file(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    for i in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 39:
                raise
            time.sleep(0.05)
        except FileNotFoundError:
            raise errors.run_dir_removed(os.path.dirname(path)) from None


def _kernel_hashes() -> dict:
    """SHA-256 of the frozen physics-kernel source files (provenance).

    Covers every kernel module and packaged CUDA template: physics is split across
    sub-modules, so the fingerprint (and the mode-cache key derived from it) must
    track all of them."""
    from . import _kernels as K

    root = os.path.dirname(os.path.abspath(K.__file__))
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for nm in sorted(files):
            if nm.endswith((".py", ".cu", ".cuh")):
                p = os.path.join(dirpath, nm)
                rel = os.path.relpath(p, root).replace(os.sep, "/")
                with contextlib.suppress(OSError):
                    out[rel] = materials.sha256(p)
    return out


def _solver_source_hash() -> str:
    h = hashlib.sha256()
    for nm, digest in sorted(_kernel_hashes().items()):
        h.update(nm.encode())
        h.update(digest.encode())
    return h.hexdigest()


def _config_snapshot(b) -> dict:
    """Credential-stripped effective config (Spec + ExecutionConfig + KernelConfig) for
    reproducible provenance. Token files and machine-local paths are removed."""
    exec_dump = b.exec.model_dump(mode="json")
    exec_dump.pop("remote_token_file", None)
    dist = exec_dump.get("distributed") or {}
    dist.pop("comm_token_file", None)
    kern = b.cfg.model_dump(mode="json")
    for k in (
        "cuda_extra_dirs",
        "nvrtc_cache_dir",
        "cpp_lib",
        "mkl_dir",
        "gpu_dump",
        "cpp_dump",
        "cpp_dump_tp",
    ):
        kern.pop(k, None)
    return {
        "spec": b.proj.model_dump(mode="json", by_alias=True),
        "execution": exec_dump,
        "kernel": kern,
    }


def provenance(b, extra: dict | None = None) -> dict:
    p = b.proj
    pj = os.path.dirname(os.path.abspath(p.path)) if p.path else ""
    pp = {x.id: x for x in p.ports}
    kh = _kernel_hashes()
    return {
        "project_sha256": materials.sha256(p.path) if p.path else "",
        "gds_sha256": b.shapes.gds_sha256,
        "fit_sha256": b.fit_sha,
        "fit_source": p.fit_source,
        "kernels": kh,
        "config": _config_snapshot(b),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "package_version": PACKAGE_VERSION,
        "platform": platform.platform(),
        "mesh": M.summary(b.mesh, rule=b.cfg.dt_rule),
        "dt": b.dt,
        "res": b.res,
        "backend": b.exec.backend,
        "paths": {"project_dir": pj, "fit": b.fit_path, "gds": b.shapes.gds_path},
        "resolved": {
            "ports": {
                gid: {
                    "axis": g.axis,
                    "pos": float(pp[gid].pos),
                    "sign": int(g.sign),
                    "window": {"lo": g.lo, "hi": g.hi},
                    "auto": g.auto,
                    "k": g.k,
                    "pol": g.pol,
                    "mode": int(g.mode),
                    "bend_radius": g.bend_radius,
                    "ref": g.ref,
                }
                for gid, g in b.geoms.items()
            },
            "source": (
                {"kind": "gaussian", **{k: v for k, v in b.gauss.items()}}
                if b.gauss is not None
                else {
                    "kind": "mode",
                    "port": p.source.port,
                    "pos": ports.source_pos(p),
                    "window": {"lo": b.src_geom.lo, "hi": b.src_geom.hi},
                    "ref": b.src_geom.ref,
                }
            ),
            "faces": b.faces,
            "shape_report": [r.__dict__ for r in b.shapes.reports],
        },
        "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **(extra or {}),
    }


def _eta(frac: float, elapsed: float) -> float | None:
    return None if frac <= 0 else elapsed * (1 - frac) / frac


class _Growing(Exception):
    def __init__(self, t, ref, cur):
        super().__init__(t)
        self.t, self.ref, self.cur = t, ref, cur


class _Shutoff(Exception):
    """Auto shutoff: full-field energy fell below threshold after the source ended."""


def _shut_flush(sim, dist: bool) -> None:
    if dist:
        sim.flush()


# ---------------------------------------------------------------- atomic single-file .npz mode cache
def _split_obj(obj, arrays: dict):
    """Recursively split an object into a JSON-able skeleton + a dict of ndarrays."""
    if isinstance(obj, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = obj
        return {"__ndarray__": key}
    if isinstance(obj, np.generic):
        return _split_obj(obj.item(), arrays)
    if isinstance(obj, complex):
        return {"__complex__": [obj.real, obj.imag]}
    if isinstance(obj, dict):
        return {
            "__dict__": [[_split_obj(k, arrays), _split_obj(v, arrays)] for k, v in obj.items()]
        }
    if isinstance(obj, (list, tuple)):
        return {
            "__seq__": [_split_obj(x, arrays) for x in obj],
            "__tuple__": isinstance(obj, tuple),
        }
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    raise TypeError(f"mode cache cannot serialize {type(obj).__name__}")


def _merge_obj(sk, arrays):
    if isinstance(sk, dict):
        if "__ndarray__" in sk:
            return arrays[sk["__ndarray__"]]
        if "__complex__" in sk:
            return complex(sk["__complex__"][0], sk["__complex__"][1])
        if "__dict__" in sk:
            return {_merge_obj(k, arrays): _merge_obj(v, arrays) for k, v in sk["__dict__"]}
        if "__seq__" in sk:
            items = [_merge_obj(x, arrays) for x in sk["__seq__"]]
            return tuple(items) if sk.get("__tuple__") else items
        return sk
    return sk


def _mode_key(b, plane, freqs=None) -> str:
    """Cache key: everything that affects the mode solution (mesh, prisms, background,
    plane, dt, frequencies) plus package/cache-format version, fast_mode and solver source hash."""
    h = hashlib.sha256()
    h.update(f"{PACKAGE_VERSION}|{CACHE_FORMAT_VERSION}|fast={int(b.cfg.fast_mode)}|".encode())
    h.update(_solver_source_hash().encode())
    for l in b.mesh.lines:
        h.update(np.ascontiguousarray(l, dtype=float).tobytes())
    for pr in b.shapes.prisms:
        h.update(np.ascontiguousarray(pr.verts, dtype=float).tobytes())
        h.update(repr((pr.z0, pr.z1, pr.eps, pr.poles)).encode())
    h.update(
        repr(
            (
                b.eps_bg,
                b.poles_bg,
                tuple(int(x) for x in plane[:2]),
                tuple(int(x) for x in plane[2]),
                float(b.dt),
            )
        ).encode()
    )
    h.update(repr(plane[3:]).encode())
    h.update(np.ascontiguousarray(b.f if freqs is None else freqs, dtype=float).tobytes())
    return h.hexdigest()[:32]


def _mode_load(cdir: str, key: str):
    f = os.path.join(cdir, key + ".npz")
    try:
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(bytes(z["__meta__"]).decode("utf-8"))
            arrays = {k: z[k] for k in z.files if k != "__meta__"}
        return _merge_obj(meta, arrays)
    except FileNotFoundError:
        return None  # normal cache miss
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        # Corrupt / 0-byte / truncated archive: treat as a miss (the cache is regenerable)
        # but surface the path and concrete error so it is not silently conflated with a miss.
        warnings.warn(
            f"mode cache corrupt, will rebuild: {f} ({type(exc).__name__}: {exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _mode_save(cdir: str, key: str, modes) -> None:
    try:
        os.makedirs(cdir, exist_ok=True)
        arrays: dict = {}
        meta = _split_obj(modes, arrays)
        meta_b = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        f = os.path.join(cdir, key + ".npz")
        tmp = os.path.join(cdir, f".{key}.{os.getpid()}.{os.urandom(6).hex()}.tmp")
        # Pass an OPEN file handle to np.savez so NumPy does not append a .npz suffix
        # (which would make os.replace miss the file).
        with open(tmp, "wb") as fh:
            np.savez(fh, __meta__=np.frombuffer(meta_b, dtype=np.uint8), **arrays)
        os.replace(tmp, f)
    except OSError:
        pass


def _modes_plan(b, cdir: str, freqs=None) -> dict:
    from ..engine._kernels import modes3d as MM

    p = b.proj
    fq = b.f if freqs is None else np.asarray(freqs, float)
    by_id = {q.id: q for q in p.ports}
    order = ports.ref_order(p.ports)
    keys, ck = {}, {}
    for q in order:
        g = b.geoms[q.id]
        keys[q.id] = (
            g.a,
            g.k,
            tuple(g.win),
            g.pol,
            g.mode,
            g.bend_radius,
            g.bend_center,
            g.ref,
            ports.ref_chain(q.id, by_id),
        )
    cache = {}
    hits = 0
    for q in order:
        key = keys[q.id]
        if key not in cache and key not in ck:
            ck[key] = _mode_key(b, key, freqs)
            got = _mode_load(cdir, ck[key])
            if got is not None:
                cache[key] = got
                hits += 1
    specs, idx_of, rep = [], {}, {}
    pds = {}
    geom_pairs = []

    def add(q):
        key = keys[q.id]
        if key in idx_of:
            return idx_of[key]
        r = None
        if q.ref is not None:
            r = add(by_id[q.ref])
        g = b.geoms[q.id]
        pk = (g.a, g.k, tuple(g.win), g.bend_radius, g.bend_center)
        if pk not in pds:
            pds[pk] = MM.plane_data(
                b.mesh.lines,
                b.shapes.prisms,
                b.eps_bg,
                "subpixel",
                g.a,
                g.k,
                g.win,
                b.dt,
                bg_poles=b.poles_bg,
                bend_radius=g.bend_radius,
                bend_center=g.bend_center,
                cfg=b.cfg,
            )
        idx_of[key] = len(specs)
        rep[key] = q.id
        specs.append(dict(plane=pk, mode=int(g.mode), pol=g.pol, ref=r))
        geom_pairs.append((b.geoms[by_id[q.ref].id] if q.ref is not None else None, g))
        return idx_of[key]

    for q in order:
        if keys[q.id] not in cache:
            add(q)
    return dict(
        fq=np.asarray(fq, float),
        keys=keys,
        ck=ck,
        cache=cache,
        hits=hits,
        specs=specs,
        idx_of=idx_of,
        pds=pds,
        ref_map=_RefMap(geom_pairs, b.mesh.lines),
    )


def _modes_solve(plan, idx, nproc=1, nthreads=1, env_ctx=None, worker_bootstrap=None) -> list:
    from ..engine._kernels import modes3d as MM

    if not plan["specs"] or not len(idx):
        return []
    fq = [float(plan["fq"][i]) for i in idx]
    got = MM.solve_port_modes(
        plan["pds"],
        plan["specs"],
        fq,
        nproc=nproc,
        full_diag=False,
        ref_map=plan["ref_map"],
        nthreads=nthreads,
        env_ctx=env_ctx,
        worker_bootstrap=worker_bootstrap,
    )
    return [[got[j][i] for j in range(len(plan["specs"]))] for i in range(len(fq))]


def _modes_finish(b, plan, per_f, cdir: str, verbose) -> dict:
    cache, keys = plan["cache"], plan["keys"]
    for key, j in plan["idx_of"].items():
        if key not in cache:
            cache[key] = [per_f[i][j] for i in range(len(per_f))]
            _mode_save(cdir, plan["ck"][key], cache[key])
    if plan["hits"]:
        verbose(f"      port modes: {plan['hits']}/{len(cache)} cross-sections read from cache")
    return {q.id: cache[keys[q.id]] for q in b.proj.ports}


def _modes_threads(exec) -> int:
    return max(1, int(getattr(exec, "modes_threads", 1) or 1))


def _blas_env_ctx(exec):
    """Context manager (engine layer) limiting BLAS/OpenMP threads to 1 during subprocess spawn."""
    vars_ = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")

    @contextlib.contextmanager
    def ctx():
        old = {v: os.environ.get(v) for v in vars_}
        for v in vars_:
            os.environ[v] = "1"
        try:
            yield
        finally:
            for v, val in old.items():
                if val is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = val

    return ctx()


def _port_modes(b, cdir: str, verbose, freqs=None) -> dict:
    p = b.proj
    plan = _modes_plan(b, cdir, freqs)
    per_f = []
    if plan["specs"]:
        nproc = int(getattr(p.source, "mode_procs", 1) or 1)
        nfq = len(plan["fq"])
        env_np = getattr(b.exec, "mode_procs", None)
        if env_np:
            nproc = max(1, int(env_np))
        elif nproc == 1 and b.cfg.fast_mode and nfq >= 8:
            nproc = max(1, min(16, (os.cpu_count() or 2) // 4, nfq))
        # Record the effective process count for result.json["run"] (the last
        # solve wins: the full-band plan runs after the single-frequency one).
        b._mode_procs_effective = nproc
        per_f = _modes_solve(
            plan,
            range(len(plan["fq"])),
            nproc=nproc,
            nthreads=_modes_threads(b.exec),
            env_ctx=_blas_env_ctx(b.exec),
            worker_bootstrap=_pin_child_threads,
        )
    return _modes_finish(b, plan, per_f, cdir, verbose)


def _err_to_data(exc) -> dict:
    return {"__error__": True, "code": getattr(exc, "code", "E6999"), "message": str(exc)}


def _data_to_err(d):
    if isinstance(d, dict) and d.get("__error__"):
        return errors.LfdtdError(d.get("code", "E6999"), d.get("message", "port mode solve failed"))
    return d


def _check_config_consistency(b, comm_) -> None:
    """First-collective KernelConfig consistency gate: every rank's credential-stripped
    config digest must match rank 0's; fail fast on cross-rank config mismatch."""
    digests = comm_.allgather(b.cfg.digest())
    if any(d != digests[0] for d in digests):
        raise errors.LfdtdError(
            "E6005",
            f"KernelConfig digest mismatch across ranks: {digests}",
            hint="All ranks must receive the identical KernelConfig; check the distributed launch.",
            msg_key="err.E6005",
            params={"digests": str(digests)},
        )


def _freeze_live(obj):
    """Convert live objects (KernelConfig / _RefMap / dispersion poles) in a modes_dist
    plan into pure-data tags so the payload is safe-framable over TCP (no pickle)."""
    import dataclasses

    from ..config import KernelConfig
    from ..engine._kernels.dispersion import Drude, Lorentz
    from ..engine._kernels.modes3d import TabPulse

    if isinstance(obj, KernelConfig):
        return {"__kc__": obj.model_dump(mode="json")}
    if isinstance(obj, _RefMap):
        return {"__refmap__": obj.to_data()}
    if isinstance(obj, (Lorentz, Drude)):
        return {"__pole__": {"kind": type(obj).__name__, **dataclasses.asdict(obj)}}
    if isinstance(obj, TabPulse):
        return {"__tabpulse__": {"dt": obj.dt, "v": obj.v}}
    if isinstance(obj, dict):
        return {k: _freeze_live(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_freeze_live(v) for v in obj)
    return obj


def _thaw_live(obj):
    """Rebuild live objects from pure-data tags on the receiving rank."""
    from ..config import KernelConfig
    from ..engine._kernels.dispersion import Drude, Lorentz
    from ..engine._kernels.modes3d import TabPulse

    if isinstance(obj, dict):
        if "__kc__" in obj:
            return KernelConfig(**obj["__kc__"])
        if "__refmap__" in obj:
            return _RefMap.from_data(obj["__refmap__"])
        if "__pole__" in obj:
            d = dict(obj["__pole__"])
            kind = d.pop("kind")
            return Lorentz(**d) if kind == "Lorentz" else Drude(**d)
        if "__tabpulse__" in obj:
            d = obj["__tabpulse__"]
            return TabPulse(d["dt"], d["v"])
        return {k: _thaw_live(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_thaw_live(v) for v in obj)
    return obj


def _modes_dist_setup(b, cdir: str, comm_, R0: bool, fdp: bool, f_c, fdp_diag: bool = True):
    from ..engine._kernels import modes3d as MM

    p = b.proj
    want = str(getattr(b.exec, "modes_dist", "auto")).strip().lower() if R0 else None
    on = (want != "0" and int(getattr(p.source, "mode_procs", 1) or 1) == 1) if R0 else None
    on = comm_.bcast(on, 0)
    if not on:
        return None
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cpus = list(range(os.cpu_count() or 1))
    fp = MM.numerics_fingerprint(b.cfg)
    alls = comm_.allgather((fp, platform.node(), cpus))
    fps = [a[0] for a in alls]
    full = msg = None
    if R0:
        elig = [r for r in range(len(fps)) if fps[r] == fps[0]]
        if want not in ("1", "on", "yes", "true"):
            nt = MM.blas_threads(fps[0])
            for h in {alls[r][1] for r in elig}:
                rs = [r for r in elig if alls[r][1] == h]
                ncpu = len(set().union(*[set(alls[r][2]) for r in rs]))
                if nt is None or nt * len(rs) > ncpu:
                    elig = [0]
                    break
        full = {}
        if not fdp:
            full["modes_fc"] = _modes_plan(b, cdir, freqs=f_c)
        if fdp or fdp_diag:
            full["modes"] = _modes_plan(b, cdir)
        tasks = [(nm, i) for nm, pl in full.items() if pl["specs"] for i in range(len(pl["fq"]))]
        order = elig[1:] + elig[:1]
        own = {r: [] for r in elig}
        for t, task in enumerate(tasks):
            own[order[t % len(order)]].append(task)
        msg = {
            "plans": {
                nm: _freeze_live({k: v for k, v in pl.items() if k not in ("cache", "keys", "ck")})
                for nm, pl in full.items()
            },
            "own": own,
            "elig": elig,
            "n_tasks": len(tasks),
            "odd": [r for r in range(len(fps)) if fps[r] != fps[0]],
        }
        if len(elig) <= 1 or len(tasks) <= 1:
            msg = None
    msg = comm_.bcast(msg, 0)
    if msg is None:
        return None
    me = comm_.Get_rank()
    plans = {nm: _thaw_live(pl) for nm, pl in msg["plans"].items()}
    return dict(
        plans=plans,
        full=full,
        mine=msg["own"].get(me, []),
        own=msg["own"],
        elig=msg["elig"],
        odd=msg["odd"],
        n_tasks=msg["n_tasks"],
    )


def _modes_dist_bg(md, mbox, nthreads) -> None:
    tm = time.perf_counter()
    try:
        part = {}
        for nm, pl in md["plans"].items():
            idx = [i for (n, i) in md["mine"] if n == nm]
            if idx:
                part[nm] = dict(
                    zip(
                        idx,
                        _modes_solve(
                            pl, idx, nthreads=nthreads, worker_bootstrap=_pin_child_threads
                        ),
                    )
                )
        mbox["part"] = part
    except BaseException as exc:  # noqa: BLE001
        mbox["err"] = exc
    mbox["t"] = time.perf_counter() - tm


def _modes_dist_collect(b, md, mbox, comm_, R0: bool, cdir: str, verbose) -> None:
    err = mbox.pop("err", None)
    if err is not None:
        err = _err_to_data(err)
    got = comm_.gather(
        {"part": mbox.pop("part", {}), "err": err, "t": mbox.get("t"), "n": len(md["mine"])}, 0
    )
    if not R0:
        return
    errs = [g["err"] for g in got if g["err"] is not None]
    if errs:
        mbox["err"] = _data_to_err(errs[0])
        return
    merged: dict = {}
    for g in got:
        for nm, d in g["part"].items():
            merged.setdefault(nm, {}).update(d)
    try:
        for nm, pl in md["full"].items():
            per_f = [merged[nm][i] for i in range(len(pl["fq"]))] if pl["specs"] else []
            mbox[nm] = _modes_finish(b, pl, per_f, cdir, verbose)
    except BaseException as exc:  # noqa: BLE001
        mbox["err"] = exc
        return
    mbox.setdefault("modes", None)
    ts = [g["t"] for g in got]
    mbox["t"] = max([t for t in ts if t is not None] + [0.0])
    mbox["dist_info"] = {
        "ranks": md["elig"],
        "skipped_ranks": md["odd"],
        "tasks": md["n_tasks"],
        "per_rank_n": [g["n"] for g in got],
        "per_rank_t": ts,
    }


def _to_host(a):
    host = getattr(a, "copy_to_host", None)
    if host is not None:
        try:
            return np.asarray(host())
        except Exception as exc:  # noqa: BLE001 - fail-fast, never stale host data
            raise errors.gpu_copy_failed(f"{type(exc).__name__}: {exc}") from exc
    return np.array(a)


def _peak(a, gpu: bool = False) -> float:
    host = getattr(a, "copy_to_host", None)
    if host is not None:
        try:
            a = host()
        except Exception as exc:  # noqa: BLE001 - fail-fast, never a fabricated 0.0
            raise errors.gpu_copy_failed(f"{type(exc).__name__}: {exc}") from exc
    if gpu or getattr(a, "device", None) is not None:
        a = a[::4, ::4, ::4]
    return float(np.max(np.abs(a)))


def _snap_E(s) -> dict:
    g = s.__dict__.get("_gpu")
    if g is not None and getattr(g, "E", None) is not None and not getattr(g, "cx", False):
        try:
            return {
                "E" + c: np.asarray(g.E[a].copy_to_host(), dtype=np.float64).reshape(
                    dict.__getitem__(s.E, "E" + c).shape
                )
                for a, c in enumerate("xyz")
            }
        except Exception as exc:  # noqa: BLE001 - fail-fast, never stale host arrays
            raise errors.gpu_copy_failed(f"{type(exc).__name__}: {exc}") from exc
    return {"E" + c: _to_host(s.E["E" + c]) for c in "xyz"}


def _peak_live(s, gpu: bool = False) -> float:
    g = s.__dict__.get("_gpu")
    dev = getattr(g, "E", None) if g is not None else None
    if dev is not None and hasattr(g, "peak_sub"):
        v = g.peak_sub(0, 4)
        if v is not None:
            return v
    if dev is not None:
        try:
            a = dev[0].copy_to_host().reshape(dict.__getitem__(s.E, "Ex").shape)
            return float(np.max(np.abs(a[::4, ::4, ::4])))
        except Exception as exc:  # noqa: BLE001 - fail-fast, never a fabricated 0.0
            raise errors.gpu_copy_failed(f"{type(exc).__name__}: {exc}") from exc
    return _peak(s.E["Ex"], gpu)


def _peak_dist(s, comm_) -> float:
    loc = s.sim
    shp = loc._shape("Ex")
    g = loc.__dict__.get("_gpu")
    dev = getattr(g, "E", None) if g is not None else None
    if dev is not None and hasattr(g, "peak_sub"):
        hi = min(s.gl + s.nown, shp[0])
        r0 = next((i for i in range(s.gl, hi) if (s.lo + i) % 4 == 0), None)
        v = 0.0 if r0 is None else g.peak_sub(0, 4, x0=r0, nx=hi - r0)
        if v is not None:
            return float(comm_.allreduce(float(v), op=comm.MPI.MAX))
    a = dev[0].copy_to_host().reshape(shp) if dev is not None else np.asarray(loc.E["Ex"])
    rows = [i for i in range(s.gl, min(s.gl + s.nown, shp[0])) if (s.lo + i) % 4 == 0]
    v = float(np.max(np.abs(a[rows][:, ::4, ::4]))) if rows else 0.0
    return float(comm_.allreduce(v, op=comm.MPI.MAX))


# ---------------------------------------------------------------- make_sim (runtime construction)
def _nvrtc_extra_dirs() -> tuple:
    """Machine-local NVRTC search dirs from CUDA_HOME/CUDA_PATH (engine layer reads env;
    kernels stay env-free). Passed into fdtd3d_gpu_cpp via extra_dirs."""
    dirs = []
    for var in ("CUDA_HOME", "CUDA_PATH"):
        ch = os.environ.get(var)
        if ch:
            dirs.append(os.path.join(ch, "lib64"))
    return tuple(dirs)


def make_sim(b, inject: str | None = None, pml_split: str = "pml"):
    """Build a Sim3D (or Sim3DMPI) and attach sources / monitors. Returns (sim, nsrc, mons, box, pwin)."""
    from ..engine._kernels import modes3d as MM
    from ..engine._kernels.fdtd3d import Sim3D, pml_mat_mode

    p = b.proj
    bk = getattr(b, "backend", None) or B._backend_name(b.exec, None)
    if bk == "gpu":
        probe = getattr(b, "_gpu_probe", None)
        if probe is None:
            from . import doctor

            probe = doctor.backend_probe("gpu")
        ok, why_ = probe
        if not ok:
            raise errors.backend_unavailable("gpu", why_)
    b.cfg = b.cfg.model_copy(update={"cuda_extra_dirs": _nvrtc_extra_dirs()})
    kw = {"pml_split": pml_split} if bk == "numba" else {}
    dist = comm.distributed()
    comm_ = comm.world() if dist else None
    pmfc = None
    if pml_mat_mode(b.cfg) == "const" and b.cfg.pml_mat_fc is None and b.cfg.pml_mat_early:
        pmfc = float(b.pulse.f0)
    pml_R = p.grid.pml.pml_R if p.grid.pml.pml_R is not None else 1e-10
    pml_order = p.grid.pml.pml_order if p.grid.pml.pml_order is not None else 3
    if dist:
        from ..engine._kernels.fdtd3d_mpi import Sim3DMPI

        sim = Sim3DMPI(
            b.mesh,
            b.shapes.prisms,
            eps_bg=b.eps_bg,
            averaging="subpixel",
            dt=b.dt,
            comm=comm_,
            ghost=int(b.exec.distributed.ghost),
            backend=bk,
            bg_poles=b.poles_bg,
            xchg="E",
            pml_mat_fc=pmfc,
            pml_R=pml_R,
            pml_order=pml_order,
            cfg=b.cfg,
            dist=b.exec.distributed,
            **kw,
        )
    else:
        sim = Sim3D(
            b.mesh,
            b.shapes.prisms,
            eps_bg=b.eps_bg,
            averaging="subpixel",
            backend=bk,
            bg_poles=b.poles_bg,
            dt=b.dt,
            pml_mat_fc=pmfc,
            pml_R=pml_R,
            pml_order=pml_order,
            cfg=b.cfg,
            **kw,
        )

    if p.source.kind == "gaussian":
        if inject is not None:
            raise errors.LfdtdError(
                "E6003",
                'source.kind="gaussian" is not a port source; cannot specify inject port',
                hint='Drop --ports, or set source.kind back to "mode".',
                msg_key="err.E6003.gaussian_inject",
            )
        g = b.gauss
        info = sim.add_gaussian_source(
            g["axis"],
            g["pos"],
            g["waist"],
            g["center"],
            b.pulse,
            amplitude=g["amplitude"],
            eps_bg=b.eps_bg,
            tilt=g["tilt"],
            pol=g["pol"],
        )
        nsrc = int(info["n_added"]) if info is not None else 0
        if dist:
            nsrc = int(comm_.allreduce(nsrc))
    else:
        inj = inject or p.source.port
        src = None
        if not dist or comm_.Get_rank() == 0:
            sg = b.src_geom if inj == p.source.port else _src_for(p, b, inj)
            pd = MM.plane_data(
                b.mesh.lines,
                b.shapes.prisms,
                b.eps_bg,
                "subpixel",
                sg.a,
                sg.k,
                sg.win,
                b.dt,
                bg_poles=b.poles_bg,
                bend_radius=sg.bend_radius,
                bend_center=sg.bend_center,
                cfg=b.cfg,
            )
            ref = ref_field(b, inj, float(b.pulse.f0))
            kw2 = {} if bool(getattr(p.source, "fdp", True)) else {"nq": 1}
            nproc_src = int(p.source.mode_procs)
            src = MM.mode_source_data(
                pd,
                b.pulse,
                nproc=nproc_src,
                mode=int(sg.mode),
                pol=sg.pol,
                ref=ref,
                dir=-int(getattr(sg, "sign", -1)),
                env_ctx=_blas_env_ctx(b.exec) if nproc_src > 1 else None,
                worker_bootstrap=_pin_child_threads if nproc_src > 1 else None,
                **kw2,
            )
        if dist:
            src = _thaw_live(comm_.bcast(_freeze_live(src), 0))
        nsrc = sim.add_mode_source(src)
        if dist:
            nsrc = int(comm_.allreduce(int(nsrc)))

    mons, pwin = {}, {}
    for q in p.ports:
        g = b.geoms[q.id]
        (lo_b, hi_b), (lo_c, hi_c) = g.win_phys()
        mons[q.id] = sim.add_flux_plane(
            q.id, q.axis, float(q.pos), b.f, lo=(lo_b, lo_c), hi=(hi_b, hi_c)
        )
        pwin[q.id] = g.win
    box = {}
    bi = B.box_freq_idx(b)
    fb = b.f if bi is None else np.asarray(b.f)[bi]
    for fc in b.faces:
        a = AXES.index(fc["axis"])
        b_, c_ = ports._BC[a]
        nb, nc = AXES[b_], AXES[c_]
        lo = (fc["lo"][nb][0], fc["lo"][nc][0])
        hi = (fc["lo"][nb][1], fc["lo"][nc][1])
        box[fc["name"]] = sim.add_flux_plane(fc["name"], fc["axis"], fc["pos"], fb, lo=lo, hi=hi)
    return sim, nsrc, mons, box, pwin


def _src_for(p, b, inj: str):
    return ports.source_geom(
        p, b.geoms, b.mesh, b.shapes, b.fits, b.dt, lambda s: None, port_id=inj
    )


def ref_field(b, pid: str, f: float):
    p = b.proj
    q = next(x for x in p.ports if x.id == pid)
    if q.ref is None:
        return None
    key = (pid, float(f))
    if key in b.ref_cache:
        return b.ref_cache[key]
    from ..engine._kernels import modes3d as MM

    g_ref = b.geoms[q.ref]
    r_ref = ref_field(b, q.ref, f)
    pd = MM.plane_data(
        b.mesh.lines,
        b.shapes.prisms,
        b.eps_bg,
        "subpixel",
        g_ref.a,
        g_ref.k,
        g_ref.win,
        b.dt,
        bg_poles=b.poles_bg,
        bend_radius=g_ref.bend_radius,
        bend_center=g_ref.bend_center,
        cfg=b.cfg,
    )
    m = MM.solve_mode(pd, float(f), discrete=True, mode=int(g_ref.mode), pol=g_ref.pol, ref=r_ref)
    out = _resample_mode(m, g_ref, b.geoms[q.id], b.mesh.lines)
    b.ref_cache[key] = out
    return out


# ---------------------------------------------------------------- run one job
def run_job(
    b,
    inject: str,
    job_dir: str,
    *,
    allow_unconverged=False,
    strict=False,
    verbose=print,
    check_every: int = 200,
) -> dict:
    from ..analysis import plot
    from ..analysis import probes as PR
    from ..engine._kernels import modes3d as MM

    p = b.proj
    exec = b.exec
    dist = comm.distributed()
    comm_ = comm.world() if dist else None
    R0 = (not dist) or comm_.Get_rank() == 0
    _write = _write_file if R0 else (lambda *a, **k: None)
    if not R0:
        verbose = lambda *a, **k: None  # noqa: E731
    if getattr(b, "backend", "") == "gpu":
        from ._kernels.cuda_ppu import resolve_ppu_config

        b.cfg, b._device_name, b._hardware_profile = resolve_ppu_config(b.cfg)
    if dist:
        _check_config_consistency(b, comm_)
    gauss = p.source.kind == "gaussian"
    if R0:
        os.makedirs(job_dir, exist_ok=True)
    if p.path:
        with open(p.path, encoding="utf-8") as f:
            frozen = json.load(f)
    else:
        from ..config import dumps_spec

        frozen = dumps_spec(p)
    _write(os.path.join(job_dir, "spec.json"), frozen)
    prov = provenance(b, {"job": {"injected": inject, "dir": job_dir}})
    _write(os.path.join(job_dir, "provenance.json"), prov)
    _write(
        os.path.join(job_dir, "job.json"), {"id": inject, "state": "setup", "started": time.time()}
    )

    t_all = time.perf_counter()
    sim, nsrc, mons, box, pwin = make_sim(b, None if gauss else inject)
    t_setup = time.perf_counter() - t_all
    try:
        total = int(np.ceil(b.t_end / b.dt))
        prog = {
            "state": "running",
            "injected": inject,
            "step": 0,
            "total_steps": total,
            "t": 0.0,
            "t_end": b.t_end,
            "elapsed": 0.0,
            "eta_s": None,
            "cells": int(np.prod(sim.N)),
        }
        _write(os.path.join(job_dir, "progress.json"), prog)
        peak = 0.0
        last = [0.0, 0]
        n_obs = int(np.floor(float(getattr(b.pulse, "t0", 0.0)) / b.dt))
        snap = {}
        gpu = getattr(b, "backend", "") == "gpu"
        n_sample = min(check_every, max(1, total // 100))
        hist = []
        watch = {"on": False, "peak0": 0.0, "wmin": float("inf")}
        tps = p.monitors.time_probes
        if dist:
            gx = b.mesh.lines[0]
            xown = (float(gx[sim.s]), float(gx[min(sim.e, gx.size - 1)]), sim.rank == sim.size - 1)
            prb = (
                PR.Probes(
                    sim.sim,
                    tps,
                    p.monitors.probe_every or PR.auto_every(float(b.f[-1]), b.dt),
                    xown=xown,
                )
                if tps
                else None
            )
        else:
            prb = (
                PR.Probes(sim, tps, p.monitors.probe_every or PR.auto_every(float(b.f[-1]), b.dt))
                if tps
                else None
            )

        def peak_now(s):
            return _peak_dist(s, comm_) if dist else _peak_live(s, gpu)

        as_thr = p.numerics.shutoff_threshold()
        shut = {
            "on": as_thr > 0.0,
            "peak": 0.0,
            "U": None,
            "step": None,
            "ratio": None,
            "stopped": False,
        }
        if shut["on"]:
            from ..engine._kernels._energy import FieldEnergy

            as_every = int(min(500, max(20, round(2.0 / (float(b.pulse.f0) * b.dt)))))
            n_src = int(np.ceil(float(b.pulse.t_end) / b.dt))
            as_inner = p.numerics.auto_shutoff_region != "all"
            as_qty = "u" if p.numerics.auto_shutoff_qty == "u" else "e2"
            _fe = (
                FieldEnergy(sim.sim, (sim.gl, sim.gl + sim.nown), inner=as_inner, qty=as_qty)
                if dist
                else FieldEnergy(sim, inner=as_inner, qty=as_qty)
            )

            def _energy_now():
                u = _fe()
                return float(comm_.allreduce(u)) if dist else u
        else:
            as_every = n_src = None
            as_inner, as_qty = False, "u"

        step_cb = getattr(exec.distributed, "world", None) is not None

        def cb(s):
            nonlocal peak
            if shut["on"] and s.n % as_every == 0:
                u = _energy_now()
                shut["U"] = u
                shut["peak"] = max(shut["peak"], u)
                if s.n >= n_src and shut["peak"] > 0.0 and u < as_thr * shut["peak"]:
                    shut.update(stopped=True, step=int(s.n), ratio=u / shut["peak"])
                    raise _Shutoff()
            if prb is not None:
                if dist and s.n % prb.every == 0:
                    s.sync_halo()
                prb.sample(s.sim if dist else s, b.dt)
            now = time.perf_counter()
            if dist or step_cb:
                if s.n - last[1] < n_sample:
                    return
            elif now - last[0] < 2.0 and s.n - last[1] < n_sample:
                return
            cur = peak_now(s)
            last[0], last[1] = time.perf_counter(), s.n
            peak = max(peak, cur)
            if not np.isfinite(cur):
                raise errors.diverged(s.n, s.n * b.dt, "|Ex| has NaN/Inf")
            t_now = float(s.n * b.dt)
            hist.append((t_now, cur))
            if watch["on"]:
                ta = float(p.numerics.t_after)
                ref = [c for (t, c) in hist if t_now - 2 * ta <= t < t_now - ta]
                if ref and cur > 4.0 * max(ref) and cur > 1e-6 * watch["peak0"]:
                    raise _Growing(t_now, max(ref), cur)
                if cur > 2.0 * watch["peak0"]:
                    raise _Growing(t_now, watch["peak0"], cur)
                if cur > 10.0 * watch["wmin"] and cur > 1e-4 * watch["peak0"]:
                    raise _Growing(t_now, watch["wmin"], cur)
            if not snap and s.n >= n_obs and not dist:
                snap["E"] = _snap_E(s)
                snap["t"] = float(s.n * b.dt)
            frac = s.n / total
            el = time.perf_counter() - t_all
            _write(
                os.path.join(job_dir, "progress.json"),
                {
                    **prog,
                    "step": int(s.n),
                    "t": float(s.n * b.dt),
                    "elapsed": el,
                    "eta_s": _eta(frac, el),
                    "peak_absE": peak,
                },
            )

        cb.pair_ok = lambda m: (
            (prb is None or m % prb.every != 0)
            and m != n_obs
            and m - last[1] < n_sample
            and not (shut["on"] and m % as_every == 0)
        )

        cdir = os.path.join(os.path.dirname(os.path.abspath(job_dir)), "_modes")
        mbox: dict = {}
        fdp = gauss or bool(getattr(p.source, "fdp", True))
        f_c = np.array([float(b.pulse.f0)])
        fdp_diag = bool(b.cfg.fdp_diag)

        def _bg_modes():
            tm = time.perf_counter()
            try:
                if not fdp:
                    mbox["modes_fc"] = _port_modes(b, cdir, verbose, freqs=f_c)
                    mbox["t_fc"] = time.perf_counter() - tm
                    if not fdp_diag:
                        mbox["modes"] = None
                        mbox["t"] = time.perf_counter() - tm
                        return
                mbox["modes"] = _port_modes(b, cdir, verbose)
            except BaseException as exc:  # noqa: BLE001
                mbox["err"] = exc
            mbox["t"] = time.perf_counter() - tm

        import threading

        mdist = (
            _modes_dist_setup(b, cdir, comm_, R0, fdp, f_c, fdp_diag) if (dist and gpu) else None
        )
        if mdist is not None:
            mth = (
                threading.Thread(
                    target=_modes_dist_bg,
                    args=(mdist, mbox, _modes_threads(exec)),
                    name="port-modes",
                    daemon=True,
                )
                if mdist["mine"]
                else None
            )
        else:
            mth = (
                threading.Thread(target=_bg_modes, name="port-modes", daemon=True)
                if (gpu and R0)
                else None
            )
        if mth is not None:
            mth.start()

        psi16_info = None
        if gpu and b.cfg.psi16_auto:
            t_long = float(b.t_end) + (
                max(0.0, float(p.numerics.t_max) - float(p.numerics.t_after))
                if p.numerics.t_max
                else 0.0
            )
            n_est = int(np.ceil(t_long / b.dt))
            n_max = int(b.cfg.psi16_maxstep)
            psi16_info = {"auto": True, "steps_est": n_est, "max_step": n_max, "off": n_est > n_max}
            if psi16_info["off"]:
                for s_ in ((sim.sim,) if dist else ()) + (sim,):
                    s_.psi16 = False
                if verbose:
                    verbose(
                        f"      est {n_est} steps > {n_max}: disabling half-precision PML psi this run"
                    )
        comp_req = bool(gpu) and bool(b.cfg.psi16_comp)
        if gpu and not dist and sim.__dict__.get("_gpu") is None:
            from ..engine._kernels import fdtd3d_gpu as _G

            _G.attach(sim)
        if gpu and dist and hasattr(sim, "gpu_prepare"):
            sim.gpu_prepare()
        t0 = time.perf_counter()
        try:
            sim.run_until(b.t_end, callback=cb)
        except _Shutoff:
            _shut_flush(sim, dist)
        final = _peak_dist(sim, comm_) if dist else _peak_live(sim, gpu)
        decay = final / peak if peak > 0 else float("inf")
        t_stop = float(b.t_end) if not shut["stopped"] else float(sim.n * b.dt)
        t_cap = (
            None
            if p.numerics.t_max is None
            else float(b.t_end) - float(p.numerics.t_after) + float(p.numerics.t_max)
        )
        ext = 0
        growing = None
        watch["on"] = True
        watch["peak0"] = peak
        watch["wmin"] = max(
            [c for (t, c) in hist if t > float(b.t_end) - float(p.numerics.t_after) - 1e-9]
            + [final]
        )
        while (
            t_cap is not None
            and decay > 1e-3
            and t_stop < t_cap - 1e-9
            and np.isfinite(decay)
            and not shut["stopped"]
        ):
            t_stop = min(t_stop + float(p.numerics.t_after), t_cap)
            ext += 1
            total = int(np.ceil(t_stop / b.dt))
            prog.update(total_steps=total, t_end=t_stop, extended=ext)
            verbose(f"      field not decayed (final/peak {decay:.1e}), extending to t={t_stop:g}")
            try:
                sim.run_until(t_stop, callback=cb)
            except _Growing as g:
                growing = {"t": g.t, "ref": g.ref, "cur": g.cur}
                verbose(
                    f"  ! field growing (ref {g.ref:.2e} -> {g.cur:.2e}, t={g.t:g}): stopping extension"
                )
            except _Shutoff:
                _shut_flush(sim, dist)
            final = _peak_dist(sim, comm_) if dist else _peak_live(sim, gpu)
            decay = final / peak if peak > 0 else float("inf")
            if growing or shut["stopped"]:
                t_stop = float(sim.n * b.dt)
                break
            seg = [c for (t, c) in hist if t > t_stop - float(p.numerics.t_after) - 1e-9] + [final]
            watch["wmin"] = min(watch["wmin"], max(seg))
        watch["on"] = False
        if shut["stopped"]:
            verbose(
                f"      auto shutoff: step {shut['step']} (t={shut['step'] * b.dt:g}) energy fell to "
                f"{shut['ratio']:.2e} of peak (threshold {as_thr:g})"
            )
        _g = sim.__dict__.get("_gpu")
        if _g is not None:
            _sp = getattr(_g, "sync_planes", None)
            (_sp if (_sp is not None and b.cfg.sync_planes) else _g.sync)()
        t_run = time.perf_counter() - t0
        steps = int(sim.n)

        t0 = time.perf_counter()
        if mdist is not None:
            if mth is not None:
                mth.join()
            _modes_dist_collect(b, mdist, mbox, comm_, R0, cdir, verbose)
        elif mth is not None:
            mth.join()
            if "err" in mbox and not dist:
                raise mbox["err"]
        elif R0:
            _bg_modes()
            if "err" in mbox and not dist:
                raise mbox["err"]
        if dist:
            if R0 and "err" in mbox:
                mbox["err"] = _err_to_data(mbox["err"])
            got = comm_.bcast(
                {k: mbox[k] for k in ("modes", "modes_fc", "err") if k in mbox} if R0 else None, 0
            )
            if not R0:
                mbox.update(got)
            if "err" in mbox:
                raise _data_to_err(mbox["err"])
        modes = mbox["modes"]
        t_modes_wait = time.perf_counter() - t0
        t_modes = mbox.get("t", t_modes_wait)

        lo_x = int(getattr(sim, "lo", 0))

        def _ovl(mon, mset, win, nf=None):
            m = _unwrap(mon)
            nf = len(b.f) if nf is None else int(nf)
            if m is None:
                al = be = np.zeros(len(mset), complex)
                fl = np.zeros(nf)
                hw = None
            else:
                a = m.axis
                boff = lo_x if (a + 1) % 3 == 0 else 0
                coff = lo_x if (a + 2) % 3 == 0 else 0
                al, be = (
                    MM.overlaps(m, mset, win, coff=coff, boff=boff)
                    if len(mset)
                    else (np.zeros(0, complex),) * 2
                )
                fl = _flux(m)
                hw = tuple(getattr(m, "hw", (0.5, 0.5)))
            if not dist:
                return al, be, fl, hw
            nq = len(mset)
            v = comm_.allreduce(np.concatenate([al, be, np.asarray(fl, complex)]))
            hw = next(h for h in comm_.allgather(hw) if h is not None)
            return v[:nq], v[nq : 2 * nq], v[2 * nq :].real.copy(), hw

        def _decomp(mset):
            rp = {}
            for q in p.ports:
                al, be, fl, hw = _ovl(mons[q.id], mset[q.id], pwin[q.id])
                ap, am = MM.coeffs(al, be, mset[q.id], hw)
                rp[q.id] = dict(
                    ap=ap,
                    am=am,
                    flux=fl,
                    neff=np.array([m["neff"] for m in mset[q.id]]),
                    te=np.array([m["te"] for m in mset[q.id]]),
                    neff_im=np.array([m.get("neff_im", 0.0) for m in mset[q.id]]),
                )
            return rp

        rule = ports.s_rule(p.ports)

        def _smat(rp):
            if gauss:
                a_in = np.sqrt(B.gauss_power(b, b.f))
                return {
                    ports.s_key(q.id, "src"): rp[q.id][rule[q.id][1]] / a_in for q in p.ports
                }, a_in
            a_in = rp[inject][rule[inject][0]]
            return {
                ports.s_key(q.id, inject): rp[q.id][rule[q.id][1]] / a_in for q in p.ports
            }, a_in

        extra = {}
        if fdp:
            res_p = _decomp(modes)
            S, a_in = _smat(res_p)
        else:
            nf = len(b.f)
            mfc = {k: [v[0]] * nf for k, v in mbox["modes_fc"].items()}
            res_p = _decomp(mfc)
            S, a_in = _smat(res_p)
            if modes is not None:
                rp_f = _decomp(modes)
                Sf, a_f = _smat(rp_f)
                extra = {
                    "S_fdp": {k: [v.real.tolist(), v.imag.tolist()] for k, v in Sf.items()},
                    "P_fdp": {k: (np.abs(v) ** 2).tolist() for k, v in Sf.items()},
                    "Pin_fdp": (np.abs(a_f) ** 2).tolist(),
                    "neff_fdp": {k: r["neff"].tolist() for k, r in rp_f.items()},
                }
        Pin = np.abs(a_in) ** 2

        # Effective runtime metadata (truth, not the requested values): the CPU
        # numba pool is clamped in run_all, so record the live pool size. GPU
        # stepping is thread-independent (no clamp applies); record the requested
        # value, as documented in docs/schema.md ("run" row).
        if gpu:
            threads_eff = str(exec.threads) if exec.threads is not None else None
        else:
            import numba

            threads_eff = str(numba.get_num_threads())
        mode_procs_eff = getattr(b, "_mode_procs_effective", None) or p.source.mode_procs

        out = {
            "schema": "lightening_fdtd.result/1",
            "case": p.meta.title or os.path.basename(p.base_dir),
            "res": b.res,
            "injected": inject,
            "dt": b.dt,
            "steps": steps,
            "N": [int(n) for n in sim.N],
            "cells": int(np.prod(sim.N)),
            "freqs": b.f.tolist(),
            "S": {k: [v.real.tolist(), v.imag.tolist()] for k, v in S.items()},
            "S_ids": {k: [q.id, inject] for q in p.ports for k in [ports.s_key(q.id, inject)]},
            "P": {k: (np.abs(v) ** 2).tolist() for k, v in S.items()},
            "Pin": np.asarray(Pin).tolist(),
            "ports": {
                k: dict(
                    neff_im=r["neff_im"].tolist(),
                    neff=r["neff"].tolist(),
                    te=r["te"].tolist(),
                    flux=r["flux"].tolist(),
                )
                for k, r in res_p.items()
            },
            "run": {
                "backend": getattr(b, "backend", exec.backend),
                "nproc": exec.nproc,
                "t_end": t_stop,
                "t_max": p.numerics.t_max,
                "extended": ext,
                "t_after": p.numerics.t_after,
                "mode_procs": mode_procs_eff,
                "source_nodes": int(nsrc),
                "source_fdp": bool(fdp),
                **({"gauss_pin": "P0*cf"} if gauss else {}),
                "threads": threads_eff,
                "precision": b.cfg.precision,
                "gpu_dtype": b.cfg.precision if gpu else None,
                **(
                    {
                        "device_name": getattr(b, "_device_name", None),
                        "hardware_profile": getattr(b, "_hardware_profile", None),
                    }
                    if gpu
                    else {}
                ),
                "host": platform.node(),
                **({"psi16": psi16_info} if psi16_info is not None else {}),
                **({"psi16_comp": comp_req} if gpu else {}),
                **(
                    {
                        "auto_shutoff": {
                            "threshold": as_thr,
                            "every": as_every,
                            "min_step": n_src,
                            "region": "inner" if as_inner else "all",
                            "qty": as_qty,
                            "pulse": getattr(b.pulse, "override", None),
                            "stopped": bool(shut["stopped"]),
                            "step": shut["step"],
                            "t": None if shut["step"] is None else float(shut["step"] * b.dt),
                            "ratio": shut["ratio"],
                            "last_ratio": (shut["U"] / shut["peak"])
                            if (shut["U"] is not None and shut["peak"] > 0)
                            else None,
                            "peak_energy": shut["peak"],
                        }
                    }
                    if shut["on"]
                    else {}
                ),
            },
            "wall": {
                "setup": t_setup,
                "run": t_run,
                "modes": t_modes,
                "modes_wait": t_modes_wait,
                "modes_overlapped": mth is not None,
                **({"modes_dist": mbox["dist_info"]} if "dist_info" in mbox else {}),
                "modes_threads": _modes_threads(exec),
                **({"modes_fc": mbox.get("t_fc")} if not fdp else {}),
                "total": time.perf_counter() - t_all,
            },
            "stability": {
                "peak_absE": peak,
                "final_absE": final,
                "decay_ratio": decay,
                **({"growing": growing} if growing else {}),
            },
            "model": {
                **prov["resolved"],
                "n_max": b.n_max,
                "band": [float(b.f[0]), float(b.f[-1])],
            },
            "provenance": {
                k: prov[k]
                for k in (
                    "project_sha256",
                    "gds_sha256",
                    "fit_sha256",
                    "kernels",
                    "config",
                    "numpy",
                    "when",
                    "res",
                )
            },
        }
        out.update(extra)
        if box:
            bidx = B.box_freq_idx(b)
            nfb = len(b.f) if bidx is None else len(bidx)
            Fb = {nm: _ovl(m, [], None, nf=nfb)[2] if dist else _flux(m) for nm, m in box.items()}
            out["box"] = {k: v.tolist() for k, v in Fb.items()}
            Pin_b = Pin
            if bidx is not None:
                Pin_b = np.asarray(Pin)[bidx]
                out["box_freq_idx"] = bidx.tolist()
            out_flux = Fb["bxp"] + Fb["byp"] - Fb["bym"] + Fb["bzp"] - Fb["bzm"]
            net = out_flux - Fb["bxm"]
            where = _gauss_in_box(b) if gauss else "outside"
            if where == "outside":
                out["box_net_rel"] = (net / Pin_b).tolist()
            elif where == "inside":
                out["box_net_rel"] = ((net - Pin_b) / Pin_b).tolist()
            else:
                out["box_note"] = (
                    "Gaussian source only partly inside the flux box; energy conservation not assessable."
                )
                verbose("  ! " + out["box_note"])
            out["sumP_modes"] = sum(np.abs(v) ** 2 for v in S.values()).tolist()
            out["P_total_out"] = out["sumP_modes"]

        if prb is not None:
            if dist:
                prb.merge(comm_)
            if R0:
                out["probes"] = prb.result(float(b.f[0]), float(b.f[-1]), float(b.pulse.t_end))
            out["probe_every"] = prb.every
        if dist:
            cs = comm_.allgather(dict(sim.local_info(), **sim.comm_stats(), host=platform.node()))
            out["run"]["world"] = int(comm_.Get_size())
            out["run"]["ghost"] = int(sim.G)
            out["run"]["ranks"] = cs if R0 else None

        out["summary"] = results.summarize(out)
        out["badges"] = results.add_badges(out)
        _write(os.path.join(job_dir, "result.json"), out)

        plots = os.path.join(job_dir, "plots")
        want = set(exec.plots)
        try:
            if R0:
                plot.make_all(out, plots, exec.plots)
            if want & {"fields", "port_mode"} and not dist:
                fields = plot.save_fields(
                    sim,
                    b,
                    plots,
                    port_geom=b.geoms,
                    modes=modes if modes is not None else mbox.get("modes_fc"),
                    inject=inject,
                    E=snap.get("E"),
                    t_snap=snap.get("t"),
                    planes="fields" in want,
                    mode="port_mode" in want,
                )
                if fields:
                    out["fields"] = fields
                    _write(os.path.join(job_dir, "result.json"), out)
        except Exception as exc:  # noqa: BLE001 - plotting is post-processing
            out["plot_error"] = f"{type(exc).__name__}: {exc}"
            _write(os.path.join(job_dir, "result.json"), out)
            verbose(f"  ! plotting failed (result still usable): {exc!r}")

        _write(
            os.path.join(job_dir, "progress.json"),
            {
                **prog,
                "state": "done",
                "step": steps,
                "t": float(steps * b.dt),
                "elapsed": time.perf_counter() - t_all,
                "eta_s": 0,
            },
        )
        _write(
            os.path.join(job_dir, "job.json"),
            {
                "id": inject,
                "state": "done",
                "finished": time.time(),
                "wall_s": time.perf_counter() - t_all,
            },
        )

        if decay > (1e-3 if not allow_unconverged else 1.0) and not shut["stopped"]:
            msg = errors.not_decayed(decay, p.numerics.t_after).render()
            if strict:
                raise errors.not_decayed(decay, p.numerics.t_after)
            verbose("  ! " + msg.replace("\n", "\n    "))
        return out
    finally:
        _sim_close = getattr(sim, "close", None)
        if _sim_close is not None:
            _sim_close()


def _default_numba_cache() -> None:
    """Default writable NUMBA_CACHE_DIR (R4): a cold/read-only package __pycache__
    otherwise pays a full LLVM JIT miss on every run. Engine layer owns env writes."""
    if os.environ.get("NUMBA_CACHE_DIR"):
        return
    import tempfile

    cache = os.path.join(tempfile.gettempdir(), "lfdtd_numba_cache")
    try:
        os.makedirs(cache, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = cache
    except OSError:
        pass


def run_all(
    b,
    out_root: str,
    inject_ports: list[str] | None,
    *,
    allow_unconverged=False,
    strict=False,
    verbose=print,
    summary: bool = True,
) -> list[dict]:
    # CPU numba kernels read the process-global thread pool; GPU host-side work
    # (_setupnb voxel averaging) uses numba too. Honor exec.threads on both
    # backends (the SDK path bypasses executor.run_inprocess) and restore after.
    _default_numba_cache()
    if b.exec.backend == "gpu":
        from . import doctor

        b._gpu_probe = doctor.backend_probe("gpu")
    prev_threads = None
    if b.exec.threads:
        import numba

        prev_threads = numba.get_num_threads()
        numba.set_num_threads(max(1, min(int(b.exec.threads), numba.config.NUMBA_NUM_THREADS)))
    try:
        return _run_all_ports(
            b,
            out_root,
            inject_ports,
            allow_unconverged=allow_unconverged,
            strict=strict,
            verbose=verbose,
            summary=summary,
        )
    finally:
        if prev_threads is not None:
            import numba

            numba.set_num_threads(prev_threads)


def _run_all_ports(
    b,
    out_root: str,
    inject_ports: list[str] | None,
    *,
    allow_unconverged=False,
    strict=False,
    verbose=print,
    summary: bool = True,
) -> list[dict]:
    ids = V.check_inject_ports(b.proj, inject_ports)
    R0 = (not comm.distributed()) or comm.world().Get_rank() == 0
    _write = _write_file if R0 else (lambda *a, **k: None)
    if not R0:
        verbose = lambda *a, **k: None  # noqa: E731
    if R0:
        os.makedirs(out_root, exist_ok=True)
    outs = []
    for n, inj in enumerate(ids, 1):
        d = os.path.join(out_root, f"r{b.res:g}_{inj}")
        verbose(f"[{n}/{len(ids)}] inject {inj} -> {d}")
        t0 = time.perf_counter()
        try:
            out = run_job(
                b, inj, d, allow_unconverged=allow_unconverged, strict=strict, verbose=verbose
            )
        except errors.LfdtdError as exc:
            _write(
                os.path.join(d, "progress.json"),
                {"state": "failed", "error": exc.code, "message": exc.message, "hint": exc.hint},
            )
            raise
        except Exception as exc:
            tb = traceback.format_exc()
            _write(
                os.path.join(d, "progress.json"),
                {"state": "failed", "error": "E6999", "message": repr(exc), "traceback": tb},
            )
            raise
        outs.append(out)
        means = ", ".join(
            f"{k} {np.mean(np.abs(np.array(v[0]) + 1j * np.array(v[1]))):.3f}"
            for k, v in out["S"].items()
        )
        verbose(f"      done: {time.perf_counter() - t0:.1f} s; |S| mean {means}")

    if summary:
        _write(os.path.join(out_root, "summary.json"), results.matrix(outs))
    return outs
