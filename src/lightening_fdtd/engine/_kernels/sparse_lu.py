"""Sparse LU for port PML mode solving: prefer MKL PARDISO (multithreaded, complex unsymmetric mtype 13), fall back to scipy SuperLU if unavailable.

Used only for mode solving on ports with PML (the pml branch of modes3d._mode_matrix). Default PEC ports still use SuperLU directly, bitwise unchanged.
MKL is not a dependency: mkl_rt is probed at runtime in the locations below; if not found, silently falls back to SuperLU.
  1. KernelConfig.mkl_dir (directory containing libmkl_rt.so / mkl_rt*.dll);
  2. sys.prefix/Library/bin, sys.prefix/lib (when mkl is installed into the current environment).
KernelConfig.pardiso=False disables it; pardiso_threads sets the thread count (default min(8, MKL max threads)); pardiso_cnr=True enables bitwise reproducibility.

The cache stores only successfully loaded library handles (keyed by path); **negative "not found" results are never cached**:
the old implementation cached _MKL=False permanently, so after an initial disable/missing library it would fall back to SuperLU forever even if later enabled (negative-cache poisoning).
Now every miss re-probes; disabling PARDISO only returns None for that call and does not pollute later calls.

Reproducibility: with default multithreading, two runs differ by ~1e-13 in the solution; with pardiso_cnr=True, loading calls MKL_CBWR_Set(AUTO) and iparm[33] = thread count,
giving bitwise-identical results on the same machine with the same thread count. MKL_CBWR_Set is process-wide and affects other MKL calls in the same process."""

from __future__ import annotations

import ctypes
import glob
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

# Cache only successfully loaded handles (path -> CDLL); never cache False/None negative results.
_MKL_HANDLE: dict[str, ctypes.CDLL] = {}
# One-time stderr notice for the PARDISO -> SuperLU fallback (list mutation, no global stmt).
_FALLBACK_NOTED: list = []
_I32P = ctypes.POINTER(ctypes.c_int32)
_MKL_CBWR_AUTO = 2


def _candidates(cfg):
    if cfg is not None and getattr(cfg, "mkl_dir", None):
        yield cfg.mkl_dir
    yield os.path.join(sys.prefix, "Library", "bin")
    yield os.path.join(sys.prefix, "lib")


def _load(cfg=None):
    """Return the MKL handle or None. With PARDISO disabled, returns None for this call only (no cache write)."""
    if cfg is not None and not getattr(cfg, "pardiso", True):
        return None
    for d in _candidates(cfg):
        d = os.path.abspath(d)
        cached = _MKL_HANDLE.get(d)
        if cached is not None:
            return cached
        libs = sorted(
            glob.glob(os.path.join(d, "mkl_rt*.dll")) + glob.glob(os.path.join(d, "libmkl_rt.so*"))
        )
        if not libs:
            continue
        try:
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)
            lib = ctypes.CDLL(libs[-1])
            lib.pardiso.restype = None
            lib.MKL_Get_Max_Threads.restype = ctypes.c_int
            lib.MKL_Set_Num_Threads.argtypes = [ctypes.c_int]
            if cfg is not None and getattr(cfg, "pardiso_cnr", False):
                lib.MKL_CBWR_Set.restype = ctypes.c_int
                lib.MKL_CBWR_Set.argtypes = [ctypes.c_int]
                lib.MKL_CBWR_Set(_MKL_CBWR_AUTO)
        except OSError:
            continue
        _MKL_HANDLE[d] = lib
        return lib
    return None


def available(cfg=None):
    return _load(cfg) is not None


class _Pardiso:
    """PARDISO factorization (complex unsymmetric). solve(b, trans) has the same signature as SuperLU: trans = 'N' / 'H' / 'T'."""

    backend = "pardiso"

    def __init__(self, A, lib, threads, cnr=False):
        self._lib = lib
        lib.MKL_Set_Num_Threads(int(threads))
        self.threads = int(threads)
        A = sp.csr_matrix(A, dtype=np.complex128)
        A.sort_indices()
        self.shape = A.shape
        self.n = A.shape[0]
        self._a = np.ascontiguousarray(A.data)
        self._ia = np.ascontiguousarray(A.indptr, dtype=np.int32)
        self._ja = np.ascontiguousarray(A.indices, dtype=np.int32)
        self._pt = np.zeros(64, dtype=np.int64)
        ip = self.iparm = np.zeros(64, dtype=np.int32)
        ip[0] = 1  # no defaults
        ip[1] = 3  # OpenMP METIS reordering
        ip[7] = 0  # iterative refinement steps (see perturbed)
        ip[9] = 13  # pivot perturbation 1e-13
        ip[10] = 1  # scaling
        ip[12] = 1  # weighted matching
        ip[33] = self.threads if cnr else 0  # CNR: bitwise reproducible at this thread count
        ip[34] = 1  # 0-based indexing
        self._alive = False
        self._call(12)
        self._alive = True
        self.perturbed = int(ip[13])
        if self.perturbed > 0:
            ip[7] = 2

    def _call(self, phase, b=None, x=None):
        err = ctypes.c_int32(0)
        i = lambda v: ctypes.byref(ctypes.c_int32(v))  # noqa: E731
        self._lib.pardiso(
            self._pt.ctypes.data_as(ctypes.c_void_p),
            i(1),
            i(1),
            i(13),
            i(phase),
            i(self.n),
            self._a.ctypes.data_as(ctypes.c_void_p),
            self._ia.ctypes.data_as(_I32P),
            self._ja.ctypes.data_as(_I32P),
            None,
            i(1),
            self.iparm.ctypes.data_as(_I32P),
            i(0),
            None if b is None else b.ctypes.data_as(ctypes.c_void_p),
            None if x is None else x.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(err),
        )
        if err.value != 0:
            raise RuntimeError(f"PARDISO phase {phase} returned error {err.value}")

    def solve(self, b, trans="N"):
        self.iparm[11] = {"N": 0, "H": 1, "T": 2}[trans]
        b = np.ascontiguousarray(b, dtype=np.complex128)
        x = np.empty_like(b)
        self._call(33, b, x)
        return x

    def __del__(self):
        if getattr(self, "_alive", False):
            try:
                self._call(-1)
            except Exception:
                pass
            self._alive = False


class _SuperLU:
    backend = "superlu"

    def __init__(self, A):
        self._lu = sla.splu(sp.csc_matrix(A))

    def solve(self, b, trans="N"):
        return self._lu.solve(b, trans=trans)


def factor(A, cfg=None):
    """Factor a complex sparse square matrix. PARDISO if MKL is available, otherwise (or if PARDISO errors) SuperLU. Returns an object with .solve(b, trans) and .backend."""
    lib = _load(cfg)
    if lib is not None:
        th = getattr(cfg, "pardiso_threads", None) if cfg is not None else None
        th = int(th) if th else min(8, int(lib.MKL_Get_Max_Threads()))
        cnr = bool(getattr(cfg, "pardiso_cnr", False)) if cfg is not None else False
        try:
            return _Pardiso(A, lib, max(1, th), cnr=cnr)
        except RuntimeError as exc:
            # Explicitly pinned MKL (mkl_dir): fail fast instead of degrading.
            if cfg is not None and getattr(cfg, "mkl_dir", None):
                raise
            if not _FALLBACK_NOTED:
                _FALLBACK_NOTED.append(True)
                print(
                    f"[lfdtd] MKL PARDISO factorization failed ({exc}); "
                    f"falling back to SuperLU for this process "
                    f"(set KernelConfig.pardiso=False to silence).",
                    file=sys.stderr,
                )
    return _SuperLU(A)
