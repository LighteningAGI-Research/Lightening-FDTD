"""CUDA Driver API + NVRTC compiler / disk cache (host-side plumbing, no physics).

Why NVRTC instead of nvcc: target deployment machines have no nvcc, no MSVC and no
Windows SDK. NVRTC compiles device code only and needs no host compiler, so this path
runs with zero installation beyond the pip ``nvidia-cuda-nvrtc-cu12`` wheel.

The disk cache key is SHA-256(rendered source, arch, options, NVRTC version): editing
any ``cuda/*.cu`` / ``*.cuh`` template changes the rendered source and therefore
invalidates cached cubins automatically. Caching never changes results bit-for-bit;
it only saves compile time.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, byref, c_char_p, c_int, c_size_t, c_uint64, c_void_p

import numpy as np


def _site_bin(*parts) -> str:
    import sysconfig

    sp = sysconfig.get_paths()["purelib"]
    return os.path.join(sp, "nvidia", *parts)


def active_device_name() -> str:
    """Name of the active CUDA device ('' when CUDA is unavailable).

    Reads the current context's device (cuCtxGetDevice); falls back to device 0 only
    when no context exists yet. Never creates a context, never reads the environment
    (CUDA_VISIBLE_DEVICES filtering happens inside the driver itself)."""
    try:
        import cuda.bindings.driver as drv

        if drv.cuInit(0)[0] != drv.CUresult.CUDA_SUCCESS:
            return ""
        r, dev = drv.cuCtxGetDevice()
        if r != drv.CUresult.CUDA_SUCCESS:
            r, dev = drv.cuDeviceGet(0)
            if r != drv.CUresult.CUDA_SUCCESS:
                return ""
        r, nm = drv.cuDeviceGetName(128, dev)
        if r != drv.CUresult.CUDA_SUCCESS:
            return ""
        return nm.split(b"\0")[0].decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - device probe is best-effort
        return ""


def hardware_profile(device_name: str) -> str:
    """Classify a CUDA device name: 'ppu' (Alibaba PPU-ZW810E), 'nvidia', or 'other'."""
    u = (device_name or "").upper()
    if u.startswith("PPU"):
        return "ppu"
    if any(k in u for k in ("NVIDIA", "GEFORCE", "QUADRO", "TESLA")):
        return "nvidia"
    return "other"


def _nvrtc_dll():
    """NVRTC DLL path. nvrtc dlopens nvrtc-builtins64_*.dll itself; on Windows use
    add_dll_directory to add its bin dir to the process search path (without touching
    the PATH environment variable), otherwise nvrtcCompileProgram returns 7."""
    binp = _site_bin("cuda_nvrtc", "bin")
    if os.path.isdir(binp) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(binp)
    for nm in ("nvrtc64_120_0.dll", "nvrtc64_112_0.dll"):
        p = os.path.join(binp, nm)
        if os.path.exists(p):
            return p
    raise RuntimeError("nvrtc DLL not found (pip install nvidia-cuda-nvrtc-cu12)")


_PPU_SDK_LIB = "/usr/local/PPU_SDK/CUDA_SDK/lib64"
_NVRTC_SONAMES = (("libnvrtc.so.13", "13"), ("libnvrtc.so.12", "12"), ("libnvrtc.so", None))
_NVRTC_SYS_DIRS = (
    _PPU_SDK_LIB,
    "/usr/local/cuda/lib64",
    "/usr/local/cuda-13.0/lib64",
    "/usr/local/cuda-12/lib64",
)


def _nvrtc_so(extra_dirs=()):
    """Linux: path to libnvrtc.so.13 / .12 / .so, loading the matching
    libnvrtc-builtins.so.<maj>* first (NVRTC dlopens it at compile time).

    Search order: the pip nvidia-cuda-nvrtc lib dir, extra_dirs, then the system CUDA
    dirs. On a PPU device (or when the pip wheel is absent) the Alibaba PPU_SDK
    (/usr/local/PPU_SDK/CUDA_SDK/lib64, CUDA 13) is preferred so the out-of-the-box
    PPU toolchain is picked up without any environment variable."""
    import glob

    pip_dir = _site_bin("cuda_nvrtc", "lib")
    pip_present = any(os.path.exists(os.path.join(pip_dir, s)) for s, _ in _NVRTC_SONAMES)
    on_ppu = hardware_profile(active_device_name()) == "ppu"
    if on_ppu or not pip_present:
        dirs = [_PPU_SDK_LIB, pip_dir, *extra_dirs, *_NVRTC_SYS_DIRS[1:]]
    else:
        dirs = [pip_dir, *extra_dirs, *_NVRTC_SYS_DIRS]
    for d in dirs:
        for soname, major in _NVRTC_SONAMES:
            p = os.path.join(d, soname)
            if not os.path.exists(p):
                continue
            for mj in [major] if major else ["13", "12"]:
                builtins = sorted(glob.glob(os.path.join(d, f"libnvrtc-builtins.so.{mj}*")))
                if builtins:
                    ctypes.CDLL(builtins[0], mode=ctypes.RTLD_GLOBAL)
                    break
            else:
                builtins = sorted(glob.glob(os.path.join(d, "libnvrtc-builtins.so*")))
                if builtins:
                    ctypes.CDLL(builtins[0], mode=ctypes.RTLD_GLOBAL)
            return p
    raise RuntimeError(
        "libnvrtc.so.13 / .12 / .so not found (pip install nvidia-cuda-nvrtc-cu12, "
        "or install the CUDA 13 PPU_SDK / CUDA toolkit)"
    )


def _nvrtc_open(extra_dirs=()):
    if os.name == "nt":
        return ctypes.WinDLL(_nvrtc_dll())
    return ctypes.CDLL(_nvrtc_so(extra_dirs))


def _nvrtc_cache_dir(cfg=None):
    """Disk cache dir for NVRTC artifacts (KernelConfig.nvrtc_cache / nvrtc_cache_dir).
    Default: enabled with fast_mode (~/.cache/lfdtd/nvrtc), disabled otherwise."""
    if cfg is None or not cfg.nvrtc_cache:
        return None
    v = cfg.nvrtc_cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "lfdtd", "nvrtc")
    try:
        os.makedirs(v, exist_ok=True)
    except OSError:
        return None
    return v


def cache_key(src: bytes, arch: str, opts, nvrtc_version: str) -> str:
    """Disk-cache key: SHA-256(rendered source, arch, options, NVRTC version). Any edit to a
    cuda/ template changes the rendered source and invalidates cached cubins automatically."""
    import hashlib

    h = hashlib.sha256()
    for part in (src, arch.encode(), "\0".join(opts).encode(), nvrtc_version.encode()):
        h.update(part)
        h.update(b"\x00\x01")
    return h.hexdigest()


def nvrtc_compile(
    src: bytes, arch: str, opts=(), ptx: bool = False, cfg=None, extra_dirs=()
) -> bytes:
    """Compile CUDA C++ to cubin (with optional disk cache, see _nvrtc_cache_dir)."""
    cdir = None if ptx else _nvrtc_cache_dir(cfg)
    if cdir:
        nv = _nvrtc_open(extra_dirs)
        mj, mn = ctypes.c_int(0), ctypes.c_int(0)
        nv.nvrtcVersion(byref(mj), byref(mn))
        path = os.path.join(cdir, cache_key(src, arch, opts, f"{mj.value}.{mn.value}") + ".cubin")
        try:
            with open(path, "rb") as fh:
                data = fh.read()
            if data:
                return data
        except OSError:
            pass
        data = _nvrtc_compile_raw(src, arch, opts, ptx, extra_dirs)
        try:
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except OSError:
            pass
        return data
    return _nvrtc_compile_raw(src, arch, opts, ptx, extra_dirs)


def _nvrtc_compile_raw(src: bytes, arch: str, opts=(), ptx: bool = False, extra_dirs=()) -> bytes:
    """Compile CUDA C++ to cubin. Device code only; no host compiler needed.

    ptx=True returns PTX text instead (debugging: compare against numba inspect_asm)."""
    nv = _nvrtc_open(extra_dirs)
    nv.nvrtcCreateProgram.argtypes = [
        POINTER(c_void_p),
        c_char_p,
        c_char_p,
        c_int,
        POINTER(c_char_p),
        POINTER(c_char_p),
    ]
    nv.nvrtcCompileProgram.argtypes = [c_void_p, c_int, POINTER(c_char_p)]
    nv.nvrtcGetCUBINSize.argtypes = [c_void_p, POINTER(c_size_t)]
    nv.nvrtcGetCUBIN.argtypes = [c_void_p, c_char_p]
    nv.nvrtcGetProgramLogSize.argtypes = [c_void_p, POINTER(c_size_t)]
    nv.nvrtcGetProgramLog.argtypes = [c_void_p, c_char_p]
    nv.nvrtcDestroyProgram.argtypes = [POINTER(c_void_p)]

    prog = c_void_p()
    if nv.nvrtcCreateProgram(byref(prog), src, b"lfdtd_kernels.cu", 0, None, None) != 0:
        raise RuntimeError("nvrtcCreateProgram failed")
    o = [b"--std=c++17", ("-arch=" + arch).encode(), *[x.encode() for x in opts]]
    arr = (c_char_p * len(o))(*o)
    rc = nv.nvrtcCompileProgram(prog, len(o), arr)
    ls = c_size_t(0)
    nv.nvrtcGetProgramLogSize(prog, byref(ls))
    log = ""
    if ls.value > 1:
        buf = ctypes.create_string_buffer(ls.value)
        nv.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace")
    if rc != 0:
        nv.nvrtcDestroyProgram(byref(prog))
        raise RuntimeError(f"NVRTC compile failed rc={rc}\n{log}")
    sz = c_size_t(0)
    if ptx:
        nv.nvrtcGetPTXSize.argtypes = [c_void_p, POINTER(c_size_t)]
        nv.nvrtcGetPTX.argtypes = [c_void_p, c_char_p]
        nv.nvrtcGetPTXSize(prog, byref(sz))
        out = ctypes.create_string_buffer(sz.value)
        rc2 = nv.nvrtcGetPTX(prog, out)
        what = "PTX"
    else:
        nv.nvrtcGetCUBINSize(prog, byref(sz))
        out = ctypes.create_string_buffer(sz.value)
        rc2 = nv.nvrtcGetCUBIN(prog, out)
        what = "cubin"
    nv.nvrtcDestroyProgram(byref(prog))
    if rc2 != 0 or sz.value == 0:
        raise RuntimeError(f"NVRTC {what} retrieval failed rc={rc2} size={sz.value}\n{log}")
    return out.raw


def _chk(res, what=""):
    """cuda-bindings returns (CUresult, *values); raise on anything but SUCCESS."""
    from cuda.bindings.driver import CUresult

    code = res[0] if isinstance(res, tuple) else res
    if code != CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what}: {code}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None


class _Drv:
    """Thin driver-side wrapper. Uses cuda-bindings: measured cuLaunchKernel 3.70 us
    vs 5.02 us for raw ctypes (ctypes must build POINTER(c_void_p) arrays; the cython
    side has lower overhead)."""

    _inst = None

    def __init__(self):
        import cuda.bindings.driver as drv

        self.drv = drv
        self.chk = _chk
        _chk(drv.cuInit(0), "cuInit")
        dev = _chk(drv.cuDeviceGet(0), "cuDeviceGet")
        A = drv.CUdevice_attribute
        maj = _chk(
            drv.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "maj"
        )
        minr = _chk(
            drv.cuDeviceGetAttribute(A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "min"
        )
        self.arch = f"sm_{maj}{minr}"
        self.ctx = _chk(drv.cuDevicePrimaryCtxRetain(dev), "retain")
        _chk(drv.cuCtxSetCurrent(self.ctx), "setCurrent")
        self.stream = drv.CUstream(0)

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst


def _ptr(arr) -> int:
    """numba DeviceNDArray -> device address; plain ints (from cuMemAlloc) pass through."""
    if isinstance(arr, int):
        return arr
    return int(arr.device_ctypes_pointer.value)


def _h2d(ptr: int, arr: np.ndarray) -> None:
    """Async host-to-device copy into device address ptr (ordered on the same stream).
    cuda-bindings CUdeviceptr only accepts ints; passing c_void_p raises
    "an integer is required"."""
    d = _Drv.get()
    a = np.ascontiguousarray(arr)
    d.chk(d.drv.cuMemcpyHtoDAsync(int(ptr), int(a.ctypes.data), a.nbytes, d.stream), "H2D")


class _Args:
    """A resident set of kernel parameter cells. Must be kept alive: kernelParams
    stores the addresses of these cells; temporaries freed at expression end become
    dangling pointers (symptom: kernel results silently zero)."""

    def __init__(self, ptrs):
        self.cells = [c_uint64(int(p)) for p in ptrs]
        self.arr = (c_void_p * len(self.cells))(
            *[ctypes.cast(byref(c), c_void_p) for c in self.cells]
        )
