"""Optional CPU ctypes stepping path for Sim3D (mixin, backend='cpp').

Isolated from the main solver: requires a user-supplied shared library configured
via KernelConfig.cpp_lib. Standard ExecutionConfig runs use backend='cpu' (numba)
or backend='gpu' (CUDA/NVRTC).
"""

from __future__ import annotations

import numpy as np

from .monitors import _LazyE
from .shapes import AX


class CppStepping:
    """Mixin: legacy ctypes C++ stepping (see module docstring)."""

    # Along x, only update node layers [i0, i1) (and the corresponding half-node layers); after each phase call _xhook(stage) to exchange boundary layers (see Sim3DMPI).
    # Serial: _xown = None (update all), _xhook = None.
    _xown = None
    _xhook = None

    def _xr(self, comp: str):
        """Index range to update along x for component comp (e.g. 'Ex', 'Hy'): node-type [i0, i1), half-node-type [i0, min(i1, Nx))."""
        n = self._shape(comp)[0]
        if self._xown is None:
            return 0, n
        i0, i1 = self._xown
        return i0, min(i1, n)

    _tprof = None  # when set to a dict, accumulate per-phase timings (used by tools/prof_phases.py)

    def _cpp_cfs(self, kind, c, b1, b2):
        """CFS parameters (R, cp1, cg1, cp2, cg2, k1, k2) for the cpp three-component fused kernel; None when the switch is off (CompArgs.R empty, legacy form)."""
        if getattr(self, "pml_disp", "off") != "cfs":
            return None
        tab, R = (self._cfsH, self.Hr) if kind == "H" else (self._cfsD, self.Dr)
        g1, g2 = self._CURL[(c, b1)][1], self._CURL[(c, b2)][1]
        return (R[c], *tab[(c, b1)], *tab[(c, b2)], float(g1) * self.dt, float(g2) * self.dt)

    def _step_cpp(self) -> None:
        from . import fdtd3d_cpp as K

        K.configure(self.cfg)
        if not getattr(self, "_cpp_ready", False):
            if getattr(self, "pml_disp", "off") == "cfs":
                if not self.cfg.fuse3:
                    raise NotImplementedError(
                        "pml_disp='cfs' is only implemented in the fused 3-component kernel (fuse3=True)"
                    )
                if self.pml_split != "pml":
                    raise NotImplementedError(
                        "backend='cpp' with pml_disp='cfs' only supports pml_split='pml'"
                    )
                K.has_cfs()  # old libraries (CompArgs without CFS fields) fail here via the ABI self-check
            self._cpp_box = {}
            for c in AX:
                if c in self._odbox:
                    b = self._odbox[c].copy()
                    i0, i1 = self._xr("E" + c)
                    b[0], b[1] = max(b[0], i0), min(b[1], i1)
                    self._cpp_box[c] = b if b[1] > b[0] else None
            # ε⁻¹ template row (the row at y index 1; far from dielectrics most rows are elementwise identical to it) and per-row equality flags
            self._cpp_urow, self._cpp_uflag = {}, {}
            for c in AX:
                inv = self._inv["E" + c]
                i0 = self._xr("E" + c)[0]
                tm = np.ascontiguousarray(inv[i0, min(1, inv.shape[1] - 1), :])
                self._cpp_urow[c] = tm
                self._cpp_uflag[c] = np.ascontiguousarray(
                    np.all(inv == tm[None, None, :], axis=2), dtype=np.uint8
                )
            self._cpp_args = {}
            self._cpp_fuse3 = bool(self.cfg.fuse3)
            self._cpp_prep_pols(K)
            # Single-pass H + D: off by default (enable via attribute cpp_hd = True or KernelConfig.hd=True); not used with H sources
            # (H sources must be added after all H updates and before D). Single-pass H+D reduces kernel time
            # but longer exchange waits can make wall clock slower, so it is off by default.
            want = getattr(self, "cpp_hd", None)
            want = bool(self.cfg.hd) if want is None else bool(want)
            self._cpp_hd = want and not any(s["comp"][0] == "H" for s in self.sources)
            self._cpp_hwin = (0, max(self._shape("H" + c)[0] for c in AX))
            self._cpp_dwin = (0, max(self._shape("E" + c)[0] for c in AX))
            # x split for flux-plane accumulation: x index < xe = this rank's layers, ≥ xe = exchanged ghost layers (infinity in serial)
            self._cpp_xe = self._xown[1] if self._xown is not None else (1 << 62)
            self._cpp_prep_ee(K)
            self._cpp_ready = True
        P = self._tprof
        if P is not None:
            import time

            pc = time.perf_counter
            t = [pc()]

            def tick(name):
                t1 = pc()
                P[name] = P.get(name, 0.0) + t1 - t[0]
                t[0] = t1
        else:

            def tick(name):
                pass

        # In MPI owned-region mode (_xhook non-None), overlap exchange with computation:
        #   H: compute owned layers except the last half-node layer → wait for the previous step's pending E exchange (right neighbor's E(e))
        #      → flush the deferred E flux accumulation → compute the last layer → add H sources → post the H exchange
        #   D: compute owned layers except the first → wait for the H exchange (left neighbor's H(s−½)) → compute the first layer → H flux accumulation
        #   E: post the E exchange after the off-diagonal terms; wait before the next step's last H layer. All arithmetic is identical to the non-overlapped path.
        hook = self._xhook
        th = (self.n + 0.5) * self.dt
        Er = self.__dict__.get(
            "_Eraw", self.E
        )  # when E is not materialized, internals use the raw arrays (no sync triggered)

        fuse3 = self._cpp_fuse3
        cplx = self.dtype is complex
        per = any(self.per)

        def upd_H(rng, run=True):
            if (
                not fuse3
            ):  # per-component calls (pre-fusion approach; used for comparison when LFDTD_FUSE3=0)
                if cplx:
                    raise NotImplementedError(
                        "Complex fields (Bloch) are only implemented in the fused 3-component kernel (fuse3=True)"
                    )
                for c in AX:
                    a = AX.index(c)
                    b1, b2 = [b for b in range(3) if b != a]
                    s1, g1 = self._CURL[(c, b1)]
                    s2, g2 = self._CURL[(c, b2)]
                    i0, i1 = self._xr("H" + c)
                    r = (
                        (i0, max(i0, i1 - 1))
                        if rng == "bulk"
                        else ((max(i0, i1 - 1), i1) if rng == "last" else (i0, i1))
                    )
                    if r[1] > r[0]:
                        K.upd_fwd2(
                            self.Hfull[c],
                            self.Hs[(c, b1)],
                            Er["E" + s1],
                            b1,
                            *self._c1H[(c, b1)],
                            self.d[b1],
                            float(g1),
                            Er["E" + s2],
                            b2,
                            *self._c1H[(c, b2)],
                            self.d[b2],
                            float(g2),
                            self._pbox[("H", c)],
                            r,
                        )
                return
            key = ("H", rng)
            if (
                key not in self._cpp_args
            ):  # arguments for the three-component fused kernel (array addresses fixed, built once)
                arr, keep = (K.CompArgs * 3)(), []
                for q, c in enumerate(AX):
                    a = AX.index(c)
                    b1, b2 = [b for b in range(3) if b != a]
                    s1, g1 = self._CURL[(c, b1)]
                    s2, g2 = self._CURL[(c, b2)]
                    i0, i1 = self._xr("H" + c)
                    r = (
                        (i0, max(i0, i1 - 1))
                        if rng == "bulk"
                        else ((max(i0, i1 - 1), i1) if rng == "last" else (i0, i1))
                    )
                    arr[q] = K.comp_args(
                        self.Hfull[c],
                        self.Hs[(c, b1)],
                        Er["E" + s1],
                        b1,
                        *self._c1H[(c, b1)],
                        self.d[b1],
                        g1,
                        Er["E" + s2],
                        b2,
                        *self._c1H[(c, b2)],
                        self.d[b2],
                        g2,
                        self._pbox[("H", c)],
                        r,
                        keep=keep,
                        ev=(self._cpp_ev[s1], self._cpp_ev[s2]) if self._cpp_ee else None,
                        cfs=self._cpp_cfs("H", c, b1, b2),
                    )
                self._cpp_args[key] = (arr, keep)
            if run:
                K.upd3(self._cpp_args[key][0], 0, cplx)
            return self._cpp_args[key][0]

        def upd_D(rng, run=True):
            if not fuse3:
                if self.pols or cplx:
                    raise NotImplementedError(
                        "Dispersive materials and complex fields are only implemented in the fused 3-component kernel (fuse3=True)"
                    )
                for c in AX:
                    a = AX.index(c)
                    b1, b2 = [b for b in range(3) if b != a]
                    s1, g1 = self._CURL[(c, b1)]
                    s2, g2 = self._CURL[(c, b2)]
                    i0, i1 = self._xr("E" + c)
                    r = (
                        (min(i0 + 1, i1), i1)
                        if rng == "bulk"
                        else ((i0, min(i0 + 1, i1)) if rng == "first" else (i0, i1))
                    )
                    if r[1] > r[0]:
                        K.upd_bwd2e(
                            self.Dfull[c],
                            self.Ds[(c, b1)],
                            self.Hfull[s1],
                            b1,
                            *self._c1D[(c, b1)],
                            self.dt_[b1],
                            float(g1),
                            self.Hfull[s2],
                            b2,
                            *self._c1D[(c, b2)],
                            self.dt_[b2],
                            float(g2),
                            self._pbox[("D", c)],
                            r,
                            Er["E" + c],
                            self._inv["E" + c],
                            self._cpp_urow[c],
                            self._cpp_uflag[c],
                        )
                return
            key = ("D", rng)
            if key not in self._cpp_args:
                arr, keep = (K.CompArgs * 3)(), []
                for q, c in enumerate(AX):
                    a = AX.index(c)
                    b1, b2 = [b for b in range(3) if b != a]
                    s1, g1 = self._CURL[(c, b1)]
                    s2, g2 = self._CURL[(c, b2)]
                    i0, i1 = self._xr("E" + c)
                    r = (
                        (min(i0 + 1, i1), i1)
                        if rng == "bulk"
                        else ((i0, min(i0 + 1, i1)) if rng == "first" else (i0, i1))
                    )
                    # D update fused with E = ε⁻¹·D; x layers with E sources recompute E after source addition (same formula, bitwise-identical)
                    st = self._cpp_store.get(c) if self._cpp_ee else None
                    arr[q] = K.comp_args(
                        self.Dfull[c],
                        self.Ds[(c, b1)],
                        self.Hfull[s1],
                        b1,
                        *self._c1D[(c, b1)],
                        self.dt_[b1],
                        g1,
                        self.Hfull[s2],
                        b2,
                        *self._c1D[(c, b2)],
                        self.dt_[b2],
                        g2,
                        self._pbox[("D", c)],
                        r,
                        Er["E" + c],
                        self._inv["E" + c],
                        self._cpp_urow[c],
                        self._cpp_uflag[c],
                        keep=keep,
                        pol=self._cpp_pol.get(c),
                        per=(self.per[b1], self.per[b2]),
                        ph=(self._phs[b1], self._phs[b2]),
                        estore=st,
                        cfs=self._cpp_cfs("D", c, b1, b2),
                    )
                self._cpp_args[key] = (arr, keep)
            if run:
                K.upd3(self._cpp_args[key][0], 1, cplx)
            return self._cpp_args[key][0]

        if fuse3 and self._cpp_hd:
            # Single-pass H + D (see fdtd3d_kernels.cpp t_upd3hd; used when there are no H sources). Per-cell arithmetic is identical to the two-pass path.
            # MPI owned region [s, e): the sweep is split at midpoint m so each of the two exchanges has ~half a step of computation to overlap with:
            #   H(s) → post H_x(s) leftward → H, D layers [s+1, m) → wait for E exchange (right neighbor's E(e)) → flush previous step's ghost-layer E flux
            #   → right band H(e−2), H(e−1), D(e−1) → post H_y/H_z(e−1) rightward → H layers [m, e−2), D layers [m, e−1)
            #   → wait for left neighbor's H(s−1) → D(s) → wait for H_x(e). This rank's layers' E flux from the previous step was already accumulated at its
            #   end (the sweep overwrites E); only the ghost layer e part is deferred until after the E exchange.
            aH, aD = upd_H("all", False), upd_D("all", False)
            if hook is None:
                K.upd3hd(aH, aD, self._cpp_hwin, self._cpp_dwin, cplx)
                tick("HD")
            else:
                s0, e0 = self._xown
                m = (s0 + 1 + e0 - 2) // 2
                K.upd3hd(aH, aD, (s0, s0 + 1), (0, 0), cplx)
                hook("HL", "start")
                K.upd3hd(aH, aD, (s0 + 1, m), (s0 + 1, m), cplx)
                tick("HD")
                hook("E", "finish")
                tick("xE")
                self._cpp_flush()
                tick("accE")
                K.upd3hd(aH, aD, (e0 - 2, e0), (e0 - 1, e0), cplx)
                hook("HR", "start")
                K.upd3hd(aH, aD, (m, e0 - 2), (m, e0 - 1), cplx)
                tick("HD")
                hook("HR", "finish")
                tick("xH")
                K.upd3hd(aH, aD, (0, 0), (s0, s0 + 1), cplx)
                hook("HL", "finish")
                tick("D")
            self._src_apply("H", self.n * self.dt)
            tick("srcH")
        else:
            if hook is None:
                upd_H("all")
                tick("H")
            else:
                upd_H("bulk")
                tick("H")
                hook("E", "finish")
                tick("xE")
                self._cpp_flush()
                tick("accE")
                upd_H("last")
                tick("H")
            self._src_apply("H", self.n * self.dt)
            tick("srcH")
            if hook is None:
                upd_D("all")
                tick("D")
            else:
                hook("H", "start")
                upd_D("bulk")
                tick("D")
                hook("H", "finish")
                tick("xH")
                upd_D("first")
                tick("D")
        for (
            c,
            ps,
        ) in (
            self._cpp_pol.items()
        ):  # ping-pong storage: the D update already wrote P^{n+1} into the Pp arrays; swap roles
            K.pol_swap(ps, self._cpp_polq[c])
        if self.planes:
            self._acc_H(th, self.Hfull)
        tick("accH")
        self._src_apply("E", th)
        Df = self.Dfull
        if not hasattr(self, "_cpp_srcE"):
            self._cpp_srcE = []
            for s in self.sources:
                if s["comp"][0] == "E":
                    c = s["comp"][1]
                    i0, i1 = self._xr("E" + c)
                    ii = np.unique(np.array([n[0][0] for n in s["nodes"]], dtype=np.int64))
                    self._cpp_srcE += [(c, int(i)) for i in ii if i0 <= i < i1]
        for c, i in self._cpp_srcE:
            if per:  # periodic axes: rewrite the image for this layer's D after source addition (the kernel wrote images before sources)
                self._image_layer(Df[c], "E" + c, i)
            if c in self._cpp_pol:  # dispersion: E = ε⁻¹(D − ΣP), P already advanced
                K.pol_reE(self._cpp_pol[c], i, Df[c], self._inv["E" + c], Er["E" + c])
            else:
                K.mul2(Er["E" + c][i], self._inv["E" + c][i], Df[c][i])
        tick("srcE")
        if hook is not None:
            hook("D", "both")
        tick("xD")
        if self.offdiag:
            for a in range(3):
                box = self._cpp_box.get(AX[a])
                if box is None:
                    continue
                b1, b2 = [b for b in range(3) if b != a]
                u1 = self._u_full[(min(a, b1), max(a, b1))]
                u2 = self._u_full[(min(a, b2), max(a, b2))]
                K.offdiag(
                    Er["E" + AX[a]],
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
                    box,
                    self._cpp_dm.get(AX[b1]),
                    self._cpp_dm.get(AX[b2]),
                )
        if per:
            for c in AX:
                self._image(Er["E" + c], "E" + c)
        tick("offd")
        self.n += 1
        self._cpp_edirty = self._cpp_ee
        if hook is None:
            if self.planes:
                self._acc_E(self.n * self.dt)
            tick("accE")
        else:
            if fuse3 and self._cpp_hd:
                # Single-pass H + D overwrites E next step: accumulate this rank's layers' E flux now, defer only ghost layers (after the E exchange completes)
                if self.planes:
                    self._acc_E(self.n * self.dt, "own")
                tick("accE")
                self._cpp_pendE_part = "ghost"
            hook("E", "start")
            tick("xE")
            self._cpp_pendE = (
                self.n * self.dt
            )  # E flux accumulation deferred until the E exchange completes (next step or flush)

    _cpp_pendE = None
    _cpp_ee = False
    _cpp_edirty = False

    def _cpp_prep_ee(self, K) -> None:
        """E not materialized (EE, on by default; disable via attribute cpp_ee = False or LFDTD_EE=0; real fields only):
        the D kernel writes E only for "stored rows" — rows inside the off-diagonal and dispersion bounding boxes (where E ≠ ε⁻¹·D),
        and MPI ghost layers exchanged from the right neighbor; other rows are computed on the fly as ε⁻¹·D during H updates and flux-plane
        accumulation (bitwise-identical to write-then-read). External reads of self.E sync first (_cpp_sync_E)."""
        want = getattr(self, "cpp_ee", None)
        want = bool(self.cfg.ee) if want is None else bool(want)
        self._cpp_ee = bool(want and self._cpp_fuse3 and self.dtype is not complex)
        if not self._cpp_ee:
            return
        self._cpp_store, keep = {}, []
        for c in AX:
            st = np.zeros(self._shape("E" + c)[:2], np.uint8)
            box = self._cpp_box.get(c)
            if box is not None:
                st[box[0] : box[1], box[2] : box[3]] = 1
            dm = self._cpp_dm.get(c)
            if dm is not None:
                b = dm[1]
                st[b[0] : b[1], b[2] : b[3]] = 1
            if self._xown is not None and c in "yz" and self._xown[1] < st.shape[0]:
                st[self._xown[1], :] = 1  # E(e) exchanged from the right neighbor
            self._cpp_store[c] = st
        self._Eraw = self.E
        self._cpp_ev = {
            c: K.ee_view(
                self._Eraw["E" + c],
                self.Dfull[c],
                self._inv["E" + c],
                self._cpp_urow[c],
                self._cpp_uflag[c],
                self._cpp_store[c],
                keep,
            )
            for c in AX
        }
        self._cpp_eekeep = keep
        self.E = _LazyE(self._Eraw, self._cpp_sync_E)

    def _cpp_sync_E(self) -> None:
        """EE: fill non-materialized rows on this rank's layers with E = ε⁻¹·D (called automatically before external E reads)."""
        if self._cpp_ee and self._cpp_edirty:
            from . import fdtd3d_cpp as K

            for c in AX:
                K.ee_sync(self._cpp_ev[c], *self._xr("E" + c))
            self._cpp_edirty = False

    _cpp_pendE_part = (
        None  # None: defer all E flux; 'ghost': defer only ghost layers (single-pass H + D)
    )
    _cpp_pol: dict = {}
    _cpp_polq: dict = {}
    _cpp_dm: dict = {}

    def _cpp_prep_pols(self, K) -> None:
        """C++ dispersion: polarization bounding boxes' x range clipped to this rank's owned layers (_xr), one PolSet per E component;
        DM = D − ΣP inside the union of polarization boxes (off-diagonal terms read it; under MPI the D layers neighbors need come from _cpp_dmrow)."""
        self._cpp_pol, self._cpp_dm, keep = {}, {}, []
        new = []
        for q in self.pols:
            i0, i1 = self._xr("E" + q["c"])
            sl = q["sl"]
            lo, hi = max(sl[0].start, i0), min(sl[0].stop, i1)
            if hi <= lo:
                continue
            cut = slice(lo - sl[0].start, hi - sl[0].start)
            q = dict(q, sl=(slice(lo, hi), sl[1], sl[2]))
            q["off"] = np.array([lo, sl[1].start, sl[2].start], dtype=np.int64)
            for nm in ("s", "P", "Pp"):
                q[nm] = np.ascontiguousarray(q[nm][cut])
            q["box"] = np.array(
                [lo, hi, sl[1].start, sl[1].stop, sl[2].start, sl[2].stop], dtype=np.int64
            )
            new.append(q)
        self.pols = new
        opt = bool(self.cfg.polopt)
        self._cpp_polq = {}
        for c in AX:
            ps = [q for q in self.pols if q["c"] == c]
            if not ps:
                continue
            B = np.stack([q["box"] for q in ps])
            b = np.array(
                [v for a in range(3) for v in (B[:, 2 * a].min(), B[:, 2 * a + 1].max())],
                dtype=np.int64,
            )
            DM = np.zeros((b[1] - b[0], b[3] - b[2], b[5] - b[4]), self.dtype)
            self._cpp_dm[c] = (DM, b)
            self._cpp_polq[c] = ps
            self._cpp_pol[c] = K.pol_set(
                ps, DM, b, keep, dmneed=self._cpp_dmneed(c, b) if opt else None, opt=opt
            )
        self._cpp_keep = keep

    def _cpp_dmneed(self, c: str, b) -> np.ndarray:
        """DM (D − ΣP) is read only by off-diagonal terms (the off-diagonal box of component a reading D_c, expanded by 1 layer) and MPI
        exchange (2 layers at each end of the owned region); other rows need not be written every step. With periodic axes on x or y the
        off-diagonal terms wrap around to read the other end, so conservatively write everything."""
        need = np.zeros((b[1] - b[0], b[3] - b[2]), np.uint8)
        if self.per[0] or self.per[1]:
            need[...] = 1
            return need
        for a in range(3):
            box = getattr(self, "_cpp_box", {}).get(AX[a])
            if box is None or AX.index(c) == a:
                continue
            i0, i1 = max(box[0] - 1, b[0]), min(box[1] + 1, b[1])
            j0, j1 = max(box[2] - 1, b[2]), min(box[3] + 1, b[3])
            if i1 > i0 and j1 > j0:
                need[i0 - b[0] : i1 - b[0], j0 - b[2] : j1 - b[2]] = 1
        if self._xown is not None:
            s0, e0 = self._xown
            for i in (s0, s0 + 1, e0 - 2, e0 - 1):
                if b[0] <= i < b[1]:
                    need[i - b[0], :] = 1
        return need

    def _cpp_dmrow(self, c: str, i: int) -> np.ndarray:
        """D − ΣP on x layer i of D_c (for MPI exchange; just D itself if the layer is outside the polarization box)."""
        D = self.Dfull[c][i]
        dm = self._cpp_dm.get(c)
        if dm is None or not (dm[1][0] <= i < dm[1][1]):
            return D
        DM, b = dm
        r = D.copy()
        r[b[2] : b[3], b[4] : b[5]] = DM[i - b[0]]
        return r

    def _cpp_flush(self) -> None:
        """Flush deferred E flux accumulation (MPI overlap mode)."""
        if self._cpp_pendE is not None:
            t, self._cpp_pendE = self._cpp_pendE, None
            if self.planes:
                self._acc_E(t, self._cpp_pendE_part)
