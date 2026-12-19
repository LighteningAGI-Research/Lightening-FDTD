"""Total-field electromagnetic energy (for auto shutoff; frontend run.auto_shutoff).

U = ½ Σ_c Σ_cell ε·E_c²·V + ½ Σ_c Σ_cell H_c²·V (μ = 1).
- ε is the reciprocal of the ε⁻¹ table (sim._inv / sim.inv), quantized to a 255-level log palette + code 0 (PEC cells with ε⁻¹ = 0), 1 byte per cell;
  dispersive materials count only ε∞ (polarization energy omitted). As a relative stop criterion, ~1 % ε quantization and omitted polarization energy are both harmless.
- V is the component cell volume: d on half-node axes, dual step dt_ on node axes (same as Sim3D._weights_grid; image-layer weight 0 on periodic axes).
- Read-only on fields, mutates no state, independent of the stepping graph; never called when auto_shutoff is off → bitwise identical to before the change.
- GPU (CUDA C++ backend): one reduction kernel, per-block shared-memory tree sum writes partial sums, host adds them in fixed order → reproducible result.
  Other backends (numpy / numba / cpp) compute on the host. Bloch complex fields: host path (triggers a full-field sync, slow, but Bloch is rarely used).
- Multiprocess: x_range covers only the x layers owned by this rank (no double counting of overlap layers); caller allreduces.

This module does not modify fdtd3d_gpu_cpp.py; it only borrows its _Drv / nvrtc_compile / _ptr.
"""

from __future__ import annotations

import ctypes

import numpy as np

AX = "xyz"
_NB = 1024  # max partial sums per component (grid size)


def _weights_1d(sim, comp):
    """Three 1D factors of the component cell volume (same formulas as Sim3D._weights_grid)."""
    _, half = sim._coords(comp)
    ws = []
    for b in range(3):
        w = np.array(sim.d[b] if half[b] else sim.dt_[b], dtype=np.float64)
        if sim.per[b] and not half[b]:
            w[-1] = 0.0
        ws.append(np.ascontiguousarray(w))
    return ws


def _inv_table(sim, comp):
    inv = getattr(sim, "_inv", None)
    if not inv or comp not in inv:
        inv = sim.inv
    return np.broadcast_to(np.asarray(inv[comp], dtype=np.float64), sim._shape(comp))


def _eps_codes(inv):
    """ε⁻¹ → (uint8 codes, 256-entry float32 palette). Code 0 = ε⁻¹ ≤ 0 (PEC, weight 0)."""
    pos = inv > 0
    eps = np.zeros(inv.shape, np.float64)
    eps[pos] = 1.0 / inv[pos]
    pal = np.zeros(256, np.float32)
    codes = np.zeros(inv.shape, np.uint8)
    if not pos.any():
        return codes, pal
    lo, hi = float(eps[pos].min()), float(eps[pos].max())
    if hi <= lo * (1 + 1e-12):
        codes[pos] = 1
        pal[1] = lo
        return codes, pal
    le = np.log(eps[pos])
    q = np.clip(np.rint((le - np.log(lo)) / (np.log(hi) - np.log(lo)) * 254), 0, 254).astype(
        np.int64
    )
    codes[pos] = (q + 1).astype(np.uint8)
    pal[1:] = np.exp(np.log(lo) + np.arange(255) / 254 * (np.log(hi) - np.log(lo))).astype(
        np.float32
    )
    return codes, pal


_SRC = r"""
extern "C" __global__ void kU(const {T}* __restrict__ a, const unsigned char* __restrict__ code,
                              const float* __restrict__ pal, const double* __restrict__ w0,
                              const double* __restrict__ w1, const double* __restrict__ w2,
                              int n1, int n2, int i0, int i1, double* __restrict__ part) {{
  __shared__ double s[256];
  const long long m = (long long)n1 * n2;
  const long long tot = (long long)(i1 - i0) * m;
  double acc = 0.0;
  for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < tot; q += (long long)gridDim.x * blockDim.x) {{
    const long long i = i0 + q / m, r = q % m;
    const long long j = r / n2, k = r % n2;
    const long long idx = i * m + r;
    const double v = (double)a[idx];
    const double e = code ? (double)pal[code[idx]] : 1.0;
    acc += e * v * v * (w0[i] * w1[j] * w2[k]);
  }}
  s[threadIdx.x] = acc;
  __syncthreads();
  for (int h = 128; h > 0; h >>= 1) {{
    if (threadIdx.x < h) s[threadIdx.x] += s[threadIdx.x + h];
    __syncthreads();
  }}
  if (threadIdx.x == 0) part[blockIdx.x] = s[0];
}}
"""


class FieldEnergy:
    """U(sim): sim is a Sim3D (in multiprocess runs, pass the local Sim3D and its owned x index range)."""

    def __init__(self, sim, x_range=None, inner=False, qty="u"):
        self.sim = sim
        self.x_range = x_range  # (i0, i1): local indices; None = all
        self.inner = bool(
            inner
        )  # True = only cells with σ = 0 on all three axes (excludes PML; convergence diagnostic switch)
        # qty: 'u' = ½Σ(ε·E² + H²)·V (default); 'e2' = ½Σ E²·V (no ε factor, no H; same quantity as Lumerical auto shutoff).
        # Stopping uses ratios only, so the ½ is irrelevant.
        self.qty = "e2" if str(qty).lower() == "e2" else "u"
        self.comps = [("E" + c) for c in AX] + ([] if self.qty == "e2" else [("H" + c) for c in AX])
        self.w = {c: _weights_1d(sim, c) for c in self.comps}
        if self.inner:
            for c in self.comps:
                _, half = sim._coords(c)
                ws = []
                for b in range(3):
                    sig = np.asarray(sim.sm[b] if half[b] else sim.se[b])
                    w = np.array(self.w[c][b], dtype=np.float64)
                    if sig.shape != w.shape:
                        raise ValueError(
                            f"FieldEnergy(inner): axis {c} side {b} sigma length {sig.shape} != weight {w.shape}"
                        )
                    w[sig > 0] = 0.0
                    ws.append(np.ascontiguousarray(w))
                self.w[c] = ws
        self.codes, self.pal = {}, {}
        if self.qty == "u":
            for c in AX:
                self.codes["E" + c], self.pal["E" + c] = _eps_codes(_inv_table(sim, "E" + c))
        self._dev = None

    def _rng(self, comp):
        n0 = self.sim._shape(comp)[0]
        if self.x_range is None:
            return 0, n0
        return max(0, int(self.x_range[0])), min(n0, int(self.x_range[1]))

    # ---------------------------------------------------------------- host
    def _host(self):
        sim = self.sim
        U = 0.0
        for comp in self.comps:
            i0, i1 = self._rng(comp)
            if i1 <= i0:
                continue
            a = sim.E[comp] if comp[0] == "E" else sim.H(comp[1])
            a = np.asarray(a)[i0:i1]
            v = np.real(a * np.conj(a)) if np.iscomplexobj(a) else a * a
            if comp in self.pal:
                v = v * self.pal[comp][self.codes[comp][i0:i1]]
            w0, w1, w2 = self.w[comp]
            U += float(np.einsum("ijk,i,j,k->", v, w0[i0:i1], w1, w2))
        return 0.5 * U

    # ---------------------------------------------------------------- GPU (CUDA C++ backend)
    def _gpu_state(self):
        st = self.sim.__dict__.get("_gpu")
        if st is None or getattr(st, "cx", False) or not hasattr(st, "cpp_source"):
            return None
        return st

    def _dev_prep(self, st):
        from . import fdtd3d_gpu as G
        from .fdtd3d_gpu_cpp import _Drv, nvrtc_compile

        d = _Drv.get()
        cu = G._cuda()
        T = "float" if np.dtype(st.E[0].dtype) == np.float32 else "double"
        mod = d.chk(
            d.drv.cuModuleLoadData(nvrtc_compile(_SRC.format(T=T).encode(), d.arch)), "energy load"
        )
        dv = {"mod": mod, "fn": d.chk(d.drv.cuModuleGetFunction(mod, b"kU"), "kU"), "keep": []}
        for comp in self.comps:
            w = [cu.to_device(x) for x in self.w[comp]]
            c = (
                cu.to_device(np.ascontiguousarray(self.codes[comp]).reshape(-1))
                if comp in self.codes
                else None
            )
            p = cu.to_device(self.pal[comp]) if comp in self.pal else None
            dv[comp] = (w, c, p)
        dv["part"] = cu.device_array(len(self.comps) * _NB, np.float64)
        self._dev = dv
        return dv

    def _gpu(self, st):
        from .fdtd3d_gpu_cpp import _Drv, _ptr

        d = _Drv.get()
        dv = self._dev or self._dev_prep(st)
        part = _ptr(dv["part"])
        keep = []
        nparts = []
        for q, comp in enumerate(self.comps):
            a = AX.index(comp[1])
            arr = st.E[a] if comp[0] == "E" else st.H[a]
            n0, n1, n2 = self.sim._shape(comp)
            i0, i1 = self._rng(comp)
            tot = (i1 - i0) * n1 * n2
            if tot <= 0:
                nparts.append(0)
                continue
            nb = int(min(_NB, -(-tot // 256)))
            (w0, w1, w2), c, p = dv[comp]
            vals = [
                ctypes.c_uint64(_ptr(arr)),
                ctypes.c_uint64(_ptr(c) if c is not None else 0),
                ctypes.c_uint64(_ptr(p) if p is not None else 0),
                ctypes.c_uint64(_ptr(w0)),
                ctypes.c_uint64(_ptr(w1)),
                ctypes.c_uint64(_ptr(w2)),
                ctypes.c_int(n1),
                ctypes.c_int(n2),
                ctypes.c_int(i0),
                ctypes.c_int(i1),
                ctypes.c_uint64(part + 8 * q * _NB),
            ]
            args = (ctypes.c_void_p * len(vals))(
                *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals]
            )
            keep.append((vals, args))
            d.chk(
                d.drv.cuLaunchKernel(dv["fn"], nb, 1, 1, 256, 1, 1, 0, d.stream, args, 0),
                "kU launch",
            )
            nparts.append(nb)
        d.chk(d.drv.cuStreamSynchronize(d.stream), "energy sync")
        host = dv["part"].copy_to_host()
        U = 0.0
        for q, nb in enumerate(nparts):
            if nb:
                U += float(np.sum(host[q * _NB : q * _NB + nb]))  # fixed order → reproducible
        return 0.5 * U

    def __call__(self) -> float:
        st = self._gpu_state()
        return self._gpu(st) if st is not None else self._host()
