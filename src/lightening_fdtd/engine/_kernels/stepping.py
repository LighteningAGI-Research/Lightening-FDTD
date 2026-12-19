"""Numba CPU stepping paths for Sim3D (mixin).

Full-split (_step_numba) and PML-only-split (_step_numba_pml) Yee updates, source
application and the numpy-reference off-diagonal coupling. Numerical expressions are
frozen: never change them without a parity report.
"""

from __future__ import annotations

import numpy as np

from .shapes import AX


class NumbaStepping:
    """Mixin: numba-accelerated CPU time stepping (see module docstring)."""

    def _nb_prepare(self) -> None:
        """Cache 1D PML coefficients, sum-field buffers, vectorized source indices, PEC masks, and complete u arrays."""
        self._c1H = {
            k: (np.ascontiguousarray(np.ravel(ca)), np.ascontiguousarray(np.ravel(cb)))
            for k, (ca, cb) in self.cH.items()
        }
        self._c1D = {
            k: (np.ascontiguousarray(np.ravel(ca)), np.ascontiguousarray(np.ravel(cb)))
            for k, (ca, cb) in self.cD.items()
        }
        self._Hbuf = {c: np.zeros(self._shape("H" + c), self.dtype) for c in AX}
        self._Dbuf = {c: np.zeros(self._shape("E" + c), self.dtype) for c in AX}
        cplx = self.dtype is complex
        self._phs = [complex(p) if cplx else float(np.real(p)) for p in self.ph]
        self._inv = {c: np.ascontiguousarray(self.inv[c], dtype=float) for c in self.inv}
        nshape = tuple(self.N[b] + 1 for b in range(3))
        zero = np.zeros(nshape)
        self._u_full = {k: self.u.get(k, zero) for k in ((0, 1), (0, 2), (1, 2))}
        # Bounding box of nonzero u (node indices), expanded by 1 layer then clipped to each E component's shape: E_a uses u(n_a), u(n_a+1) along a
        nz = np.zeros(nshape, bool)
        for u in self.u.values():
            nz |= u != 0
        self._odbox = {}
        if nz.any():
            lo = [
                int(np.nonzero(nz.any(axis=tuple(c for c in range(3) if c != b)))[0].min())
                for b in range(3)
            ]
            hi = [
                int(np.nonzero(nz.any(axis=tuple(c for c in range(3) if c != b)))[0].max())
                for b in range(3)
            ]
            for c in AX:
                shp = self._shape("E" + c)
                self._odbox[c] = np.array(
                    [v for b in range(3) for v in (max(lo[b] - 1, 0), min(hi[b] + 2, shp[b]))],
                    dtype=np.int64,
                )
        self._mask = {"E" + c: self._pec_mask("E" + c) for c in AX}
        for s in self.sources:
            key = self._split_key(s["comp"][1])
            cb = np.ravel((self.cH if s["comp"][0] == "H" else self.cD)[key][1])
            idx = np.array([n[0] for n in s["nodes"]], dtype=np.int64).reshape(-1, 3)
            w = np.array([n[1] for n in s["nodes"]])
            s["_vec"] = (key, (idx[:, 0], idx[:, 1], idx[:, 2]), cb[idx[:, key[1]]] * w)
        if self.pml_split == "pml":

            def run(ca, cb):
                """Contiguous index interval [lo, hi) where σ = 0 along this axis (ca = 1, cb = dt hold exactly); empty interval if not contiguous."""
                idx = np.nonzero((ca == 1.0) & (cb == self.dt))[0]
                if idx.size == 0 or idx[-1] - idx[0] + 1 != idx.size:
                    return 0, 0
                return int(idx[0]), int(idx[-1]) + 1

            self._pbox = {}
            for kind, C in (("H", self._c1H), ("D", self._c1D)):
                for c in AX:
                    a = AX.index(c)
                    b1, b2 = [b for b in range(3) if b != a]
                    self._pbox[(kind, c)] = np.array(
                        run(*C[(c, b1)]) + run(*C[(c, b2)]), dtype=np.int64
                    )
        self._nb_ready = True

    @staticmethod
    def _src_blocks(ijk, cw):
        """If source nodes grouped by x index each form a full (j, k) rectangle, return [(i, slice_j, slice_k, 2D weight array)], else None."""
        I, J, K = (np.asarray(x) for x in ijk)
        out = []
        for i in np.unique(I):
            m = I == i
            j, k, w = J[m], K[m], np.asarray(cw)[m]
            j0, j1, k0, k1 = int(j.min()), int(j.max()) + 1, int(k.min()), int(k.max()) + 1
            if (j1 - j0) * (k1 - k0) != j.size:
                return None
            wb = np.zeros((j1 - j0, k1 - k0), dtype=w.dtype)
            wb[j - j0, k - k0] = w
            out.append((int(i), slice(j0, j1), slice(k0, k1), wb))
        return out

    def _src_apply(self, kind: str, t: float) -> None:
        for s in self.sources:
            if s["comp"][0] != kind:
                continue
            if "_vec" not in s:
                self._nb_prepare()
            v = s["amp"] * s["pulse"](t)
            key, ijk, cw = s["_vec"]
            arr = self.Hs[key] if kind == "H" else self.Ds[key]
            if (
                "_uniq" not in s
            ):  # when indices are unique, use plain fancy indexing (each element subtracted once, same as subtract.at but much faster)
                flat = np.ravel_multi_index(ijk, arr.shape)
                s["_uniq"] = np.unique(flat).size == flat.size
                s["_blocks"] = self._src_blocks(ijk, cw) if s["_uniq"] else None
            # CFS (pml_split='pml'): S stores ψ, not the split part; sources are added only to the full field
            ps = self.pml_split == "pml" and getattr(self, "pml_disp", "off") == "cfs"
            if (
                s["_blocks"] is not None
            ):  # sheet sources: full rectangle on each x layer, subtract whole slices (same formula elementwise, bitwise-identical)
                tgt = ([] if ps else [arr]) + (
                    [self.Hfull[key[0]] if kind == "H" else self.Dfull[key[0]]]
                    if self.pml_split == "pml"
                    else []
                )
                for i, sj, sk, wb in s["_blocks"]:
                    val = wb * v
                    for A in tgt:
                        A[i, sj, sk] -= val
                continue
            sub = (
                (lambda A, val: A.__setitem__(ijk, A[ijk] - val))
                if s["_uniq"]
                else (lambda A, val: np.subtract.at(A, ijk, val))
            )
            if not ps:
                sub(arr, cw * v)
            if (
                self.pml_split == "pml"
            ):  # source added to the first part: add to the full field as well
                sub(self.Hfull[key[0]] if kind == "H" else self.Dfull[key[0]], cw * v)

    def _step_numba_pml(self) -> None:
        """pml_split='pml': H, D maintain full fields directly; splitting only at PML cells (see fdtd3d_numba.upd_fwd2/upd_bwd2).
        With backend='cpp' the same algorithm uses the C++ kernels in fdtd3d_cpp (_step_cpp)."""
        if self.backend == "cpp":
            self._step_cpp()
            return
        from . import fdtd3d_numba as K

        th = (self.n + 0.5) * self.dt
        cfs = getattr(self, "pml_disp", "off") == "cfs"
        for c in AX:
            a = AX.index(c)
            b1, b2 = [b for b in range(3) if b != a]
            s1, g1 = self._CURL[(c, b1)]
            s2, g2 = self._CURL[(c, b2)]
            if cfs:
                K.upd_fwd2c(
                    self.Hfull[c],
                    self.Hs[(c, b1)],
                    self.Hr[c],
                    self.E["E" + s1],
                    b1,
                    *self._cfsH[(c, b1)],
                    self._c1H[(c, b1)][1],
                    self.d[b1],
                    float(g1),
                    self.E["E" + s2],
                    b2,
                    *self._cfsH[(c, b2)],
                    self._c1H[(c, b2)][1],
                    self.d[b2],
                    float(g2),
                    self._pbox[("H", c)],
                    self.dt,
                )
                continue
            K.upd_fwd2(
                self.Hfull[c],
                self.Hs[(c, b1)],
                self.E["E" + s1],
                b1,
                *self._c1H[(c, b1)],
                self.d[b1],
                float(g1),
                self.E["E" + s2],
                b2,
                *self._c1H[(c, b2)],
                self.d[b2],
                float(g2),
                self._pbox[("H", c)],
            )
        self._src_apply("H", self.n * self.dt)
        Hf = self.Hfull
        if self.planes:
            self._acc_H(th, Hf)
        for c in AX:
            a = AX.index(c)
            b1, b2 = [b for b in range(3) if b != a]
            s1, g1 = self._CURL[(c, b1)]
            s2, g2 = self._CURL[(c, b2)]
            if cfs:
                K.upd_bwd2c(
                    self.Dfull[c],
                    self.Ds[(c, b1)],
                    self.Dr[c],
                    Hf[s1],
                    b1,
                    *self._cfsD[(c, b1)],
                    self._c1D[(c, b1)][1],
                    self.dt_[b1],
                    float(g1),
                    self.per[b1],
                    self._phs[b1],
                    Hf[s2],
                    b2,
                    *self._cfsD[(c, b2)],
                    self._c1D[(c, b2)][1],
                    self.dt_[b2],
                    float(g2),
                    self.per[b2],
                    self._phs[b2],
                    self._pbox[("D", c)],
                    self.dt,
                )
                continue
            K.upd_bwd2(
                self.Dfull[c],
                self.Ds[(c, b1)],
                Hf[s1],
                b1,
                *self._c1D[(c, b1)],
                self.dt_[b1],
                float(g1),
                self.per[b1],
                self._phs[b1],
                Hf[s2],
                b2,
                *self._c1D[(c, b2)],
                self.dt_[b2],
                float(g2),
                self.per[b2],
                self._phs[b2],
                self._pbox[("D", c)],
            )
        self._src_apply("E", th)
        Df = self.Dfull
        for c in AX:
            self._image(Df[c], "E" + c)
        if self.pols:
            # Dispersion: D is a state variable and must not be modified; subtract P on a copy (E = ε⁻¹(D − ΣP); off-diagonal terms also use D − ΣP, same formula as the full-split path)
            for c in AX:
                np.copyto(self._Dbuf[c], Df[c])
            Df = self._Dbuf
            self._pol_step(Df)
        for c in AX:
            K.mul2(self.E["E" + c], self._inv["E" + c], Df[c])
        if self.offdiag:
            for a in range(3):
                b1, b2 = [b for b in range(3) if b != a]
                u1 = self._u_full[(min(a, b1), max(a, b1))]
                u2 = self._u_full[(min(a, b2), max(a, b2))]
                K.offdiag(
                    self.E["E" + AX[a]],
                    a,
                    Df[AX[b1]],
                    b1,
                    u1,
                    self.per[b1],
                    self._phs[b1],
                    Df[AX[b2]],
                    b2,
                    u2,
                    self.per[b2],
                    self._phs[b2],
                    self.dt_[a],
                    self.d[a],
                    self._mask["E" + AX[a]],
                    self._odbox[AX[a]],
                )
        for c in AX:
            self._image(self.E["E" + c], "E" + c)
        self.n += 1
        if self.planes:
            self._acc_E(self.n * self.dt)

    def _step_numba(self) -> None:
        from . import fdtd3d_numba as K

        if not getattr(self, "_nb_ready", False):
            self._nb_prepare()
        if self.pml_split == "pml":
            self._step_numba_pml()
            return
        th = (self.n + 0.5) * self.dt
        for (c, b), Hp in self.Hs.items():
            src, sgn = self._CURL[(c, b)]
            ca, cb = self._c1H[(c, b)]
            K.upd_fwd(Hp, self.E["E" + src], ca, cb, self.d[b], b, float(sgn))
        self._src_apply("H", self.n * self.dt)
        Hf = {}
        for c in AX:
            a = AX.index(c)
            b1, b2 = [b for b in range(3) if b != a]
            K.add2(self._Hbuf[c], self.Hs[(c, b1)], self.Hs[(c, b2)])
            Hf[c] = self._Hbuf[c]
        if self.planes:
            self._acc_H(th, Hf)
        for (c, b), Dp in self.Ds.items():
            src, sgn = self._CURL[(c, b)]
            ca, cb = self._c1D[(c, b)]
            K.upd_bwd(Dp, Hf[src], ca, cb, self.dt_[b], b, float(sgn), self.per[b], self._phs[b])
        self._src_apply("E", th)
        Df = {}
        for c in AX:
            a = AX.index(c)
            b1, b2 = [b for b in range(3) if b != a]
            K.add2(self._Dbuf[c], self.Ds[(c, b1)], self.Ds[(c, b2)])
            self._image(self._Dbuf[c], "E" + c)
            Df[c] = self._Dbuf[c]
        if self.pols:
            self._pol_step(Df)
        for c in AX:
            K.mul2(self.E["E" + c], self._inv["E" + c], Df[c])
        if self.offdiag:
            for a in range(3):
                b1, b2 = [b for b in range(3) if b != a]
                u1 = self._u_full[(min(a, b1), max(a, b1))]
                u2 = self._u_full[(min(a, b2), max(a, b2))]
                K.offdiag(
                    self.E["E" + AX[a]],
                    a,
                    Df[AX[b1]],
                    b1,
                    u1,
                    self.per[b1],
                    self._phs[b1],
                    Df[AX[b2]],
                    b2,
                    u2,
                    self.per[b2],
                    self._phs[b2],
                    self.dt_[a],
                    self.d[a],
                    self._mask["E" + AX[a]],
                    self._odbox[AX[a]],
                )
        for c in AX:
            self._image(self.E["E" + c], "E" + c)
        self.n += 1
        if self.planes:
            self._acc_E(self.n * self.dt)

    def _apply_offdiag(self, Df) -> None:
        """E_a += Σ_{n'} dual_a/(4 d_a)·Σ_{b≠a} u_ab(node)·[D_b(n+½e_b) + D_b(n−½e_b)]。"""
        for a in range(3):
            T = None
            for b in range(3):
                if b == a:
                    continue
                key = (min(a, b), max(a, b))
                if key not in self.u:
                    continue
                t = self.u[key] * self._pair_sum(Df[AX[b]], b)
                T = t if T is None else T + t
            if T is None:
                continue
            sh = [1, 1, 1]
            sh[a] = -1
            T = T * self.dt_[a].reshape(sh)
            lo = tuple(slice(0, -1) if c == a else slice(None) for c in range(3))
            hi = tuple(slice(1, None) if c == a else slice(None) for c in range(3))
            E = self.E["E" + AX[a]]
            E += (T[lo] + T[hi]) / (4 * self.d[a].reshape(sh)) * self._pec_mask("E" + AX[a])
