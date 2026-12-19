"""Native Alibaba PPU (PPU-ZW810E) bitwise-exact CUDA acceleration.

Clean, per-instance port of the reference transforms into the frozen kernel
tree: zero monkey-patching, zero module globals, zero ``os.environ``. All transform
state lives on the :class:`PpuTransforms` instance held by ``CppState``; the host-side
packing hooks are called directly from ``CppState`` / the codegen mixins.

Every transform is bitwise-neutral (same IEEE operations, same order): S is identical
to the untransformed kernel. Transforms whose preconditions fail skip cleanly with a
``[lfdtd] ppu:`` log line, falling back to the original source. ``ctfold`` additionally
verifies the folded constants against the device table at the first step and raises
``RuntimeError`` on any mismatch. The wrong-physics ``diag_*`` diagnostics from the
reference are deliberately NOT ported: ``KernelConfig.ppu_xforms`` rejects them.

Device resolution (:func:`resolve_ppu_config`) auto-selects the out-of-the-box PPU
defaults (``tpersist=False``, ``cfssp_arith=True``, ``cfssp_i32=True`` and
``ppu_xforms='auto' -> ctfold,zpack,tmfix,pqpack``) only for fields the user did not
explicitly set. On NVIDIA / other hardware nothing changes: ``ppu_xforms='auto'``
resolves to off and the NVIDIA defaults are untouched.
"""

from __future__ import annotations

import re
import sys

import numpy as np

from ...config import PPU_AUTO_XFORMS
from .cuda_driver import active_device_name, hardware_profile


def resolve_ppu_config(cfg):
    """Apply out-of-the-box PPU defaults to a KernelConfig (idempotent, duck-typed).

    Returns ``(cfg, device_name, hardware_profile)``. Only ``tpersist`` / ``cfssp_arith``
    / ``cfssp_i32`` absent from ``cfg.model_fields_set`` are auto-set on PPU; an explicit
    user value always wins. ``ppu_xforms='auto'`` resolves by device on every hardware.
    The input config is never mutated; a resolved copy is returned only when needed."""
    name = active_device_name()
    prof = hardware_profile(name)
    upd = {}
    if prof == "ppu":
        for fld, val in (("tpersist", False), ("cfssp_arith", True), ("cfssp_i32", True)):
            if fld not in cfg.model_fields_set:
                upd[fld] = val
    if cfg.ppu_xforms == "auto":
        upd["ppu_xforms"] = ",".join(PPU_AUTO_XFORMS) if prof == "ppu" else "off"
    if upd:
        cfg = cfg.model_copy(update=upd)
    return cfg, name, prof


def parse_xforms(s: str) -> tuple[str, ...]:
    """Canonical tuple of transform names ('auto'/'off'/'' -> empty; 'auto' is resolved
    by :func:`resolve_ppu_config` before reaching the kernels)."""
    s = (s or "").strip()
    if s in ("", "off", "auto"):
        return ()
    return tuple(x.strip() for x in s.split(",") if x.strip())


def _ends(src: str, tab: str, n: int) -> dict:
    """Map each ``tab[<off> + ...]`` offset to the next registered offset (table end)."""
    offs = sorted({int(m.group(1)) for m in re.finditer(tab + r"\[(\d+) \+ ", src)} | {n})
    return {o: offs[i + 1] for i, o in enumerate(offs[:-1])}


def runs_of(seg):
    """``seg[m]`` in {-1} U runs where ``seg[m] = m - lo + base``. Return [(lo, hi, base)]
    or None when the segment is not a union of at most such ascending runs / -1 sentinels."""
    r, m, n = [], 0, len(seg)
    while m < n:
        if seg[m] < 0:
            if seg[m] != -1:
                return None
            m += 1
            continue
        lo, base = m, int(seg[m])
        while m < n and seg[m] == base + (m - lo):
            m += 1
        r.append((lo, m, base))
    return r


def select_mode_row(inv):
    """tmfix: reference eps^-1 row profile for the kD 'uniform row' flag = the most
    frequent row (sampled), instead of row (0, 1) which for Ey/Ez sits on the x-boundary
    and matches almost nothing. A row is flagged only when exactly equal (same test as
    before), so iv values are unchanged -> bitwise; fewer palette-code loads."""
    n0, n1, n2 = inv.shape
    orig = np.ascontiguousarray(inv[0, min(1, n1 - 1), :])
    rows = inv.reshape(-1, n2)
    st = max(1, rows.shape[0] // 4000)
    samp = np.ascontiguousarray(rows[::st])
    bt = np.uint64 if samp.dtype.itemsize == 8 else np.uint32
    u, cnt = np.unique(samp.view(bt), axis=0, return_counts=True)
    cand = np.ascontiguousarray(u[int(np.argmax(cnt))]).view(inv.dtype)
    n_o = int(np.all(samp == orig[None, :], axis=1).sum())
    n_c = int(np.all(samp == cand[None, :], axis=1).sum())
    return cand if n_c > n_o else orig


def _kernel_span(src: str, name: str):
    m = re.search(r'extern "C" __global__ void ' + name + r"\(", src)
    if not m:
        return None
    n = src.find('extern "C" __global__', m.end())
    return m.start(), (len(src) if n < 0 else n)


_ZSITE = (
    r"\{ const (\w+) q = ([^\n]*);\n\s*if \(q >= 0\) \{ const \w+ s = [^\n]*;\n"
    r"[^\n]*\(\(const unsigned short\*\)%s\)\[s\]"
)


class PpuTransforms:
    """Per-instance bitwise-exact CUDA source transforms + host packing state.

    ``xforms`` is the resolved whitelist string; ``f32`` selects float32 vs float64
    literal rendering for ctfold. No state is shared across instances or modules."""

    def __init__(self, xforms: str, f32: bool) -> None:
        self.xforms = frozenset(parse_xforms(xforms))
        self.f32 = bool(f32)
        self._folded: dict = {}
        self._qfold: dict = {}
        self._dedup: dict = {}
        self._zpack: dict = {}
        self._zpack_keep: dict = {}
        self._pq = False
        self._pq_done = False
        self._pq_buf = None
        self._verified = False

    # ------------------------------------------------------------------ logging
    @staticmethod
    def _log(msg: str) -> None:
        print(f"[lfdtd] ppu: {msg}", file=sys.stderr, flush=True)

    def _flit(self, v) -> str:
        """Exact floating literal for a folded constant. float32 -> hex float32 ('f'
        suffix); float64 -> hex float64 (never truncated to float32)."""
        if self.f32:
            v = float(np.float32(v))
            return f"({v.hex()}f)" if v != 0 else "(0.0f)"
        v = float(v)
        return f"({v.hex()})" if v != 0 else "(0.0)"

    # ------------------------------------------------------------------ source transforms
    def ctfold(self, src: str, st) -> str:
        ct = np.asarray(st.ct.array())
        nxt = _ends(src, "CT", len(ct))
        n = 0

        def rep(m):
            nonlocal n
            off = int(m.group(1))
            end = min(nxt.get(off, len(ct)), len(ct))
            seg = ct[off:end]
            if seg.size and np.all(seg == seg[0]):
                self._folded[off] = (end, float(seg[0]))
                n += 1
                return self._flit(seg[0])
            return m.group(0)

        out = re.sub(r"CT\[(\d+) \+ (m1|m2|i|j|k)\]", rep, src)
        self._log(f"ctfold: {n} references folded, {len(self._folded)} tables constant")
        return out

    def ctdedup(self, src: str, st) -> str:
        """CT[<off> + v] slices with identical contents (same index variable) -> one
        canonical offset (bitwise; lets the compiler reuse one load)."""
        ct = np.asarray(st.ct.array())
        nxt = _ends(src, "CT", len(ct))
        canon, n = {}, 0

        def rep(m):
            nonlocal n
            off, v = int(m.group(1)), m.group(2)
            end = min(nxt.get(off, len(ct)), len(ct))
            key = (v, ct[off:end].tobytes())
            c = canon.setdefault(key, off)
            if c != off:
                n += 1
                self._dedup[off] = (c, end - off)
                return f"CT[{c} + {v}]"
            return m.group(0)

        out = re.sub(r"CT\[(\d+) \+ (m1|m2|i|j|k)\]", rep, src)
        self._log(f"ctdedup: {n} references redirected, {len(canon)} distinct tables")
        return out

    def qtarith(self, src: str, st) -> str:
        qt = np.asarray(st.qt.array())
        nxt = _ends(src, "QT", len(qt))
        n = skip = 0

        def rep(m):
            nonlocal n, skip
            off, v = int(m.group(1)), m.group(2)
            end = min(nxt.get(off, len(qt)), len(qt))
            rr = runs_of(qt[off:end])
            if rr is None or len(rr) > 3:
                skip += 1
                return m.group(0)
            e = "-1"
            for lo, hi, base in reversed(rr):
                e = f"(({v}) >= {lo} && ({v}) < {hi} ? ({v}) - {lo - base} : {e})"
            self._qfold[off] = (end, rr)
            n += 1
            return "(i64)" + e

        out = re.sub(r"\(i64\)QT\[(\d+) \+ (m1|m2|i|j|k)\]", rep, src)
        self._log(f"qtarith: {n} QT loads -> arithmetic, {skip} left as loads")
        return out

    def i32idx(self, src: str) -> str:
        """psi index math in 32 bit (sizes < 2^31); bitwise."""
        n1 = src.count("const i64 q = (i64)")
        src = src.replace("const i64 q = (i64)", "const int q = (int)").replace(
            "const i64 s = ((i64)(", "const int s = ((int)("
        )
        self._log(f"i32idx: {n1} psi index sites")
        return src

    def foldpre(self, src: str) -> str:
        """kFold2: the 8 sample values per point loaded once, not once per frequency."""
        sp = _kernel_span(src, "kFold2")
        if sp is None:
            return src
        body = src[sp[0] : sp[1]]
        n = 0
        for R in ("HRB", "ERB"):
            m = re.search(r"const double v = " + R + r"\[s \* (\d+) \+ p\];", body)
            if not m or "for (i64 s = 0; s < 8; ++s)" not in body:
                continue
            N = m.group(1)
            pat = re.compile(r"(\n(\s*)for \(int f = 0; f < " + R[0] + r"PF\[p\]; \+\+f\) \{)")
            body, c1 = pat.subn(
                r"\n\2double vv"
                + R[0]
                + r"_[8]; for (int s_ = 0; s_ < 8; ++s_) vv"
                + R[0]
                + r"_[s_] = "
                + R
                + r"[s_ * "
                + N
                + r" + p];\1",
                body,
                count=1,
            )
            body, c2 = re.subn(
                r"const double v = " + R + r"\[s \* " + N + r" \+ p\];",
                "const double v = vv" + R[0] + "_[s];",
                body,
            )
            n += c1 * c2
        self._log(f"foldpre: {n} sample loops")
        return src[: sp[0]] + body + src[sp[1] :]

    def zpack(self, src: str, st) -> str:
        """Hx/Hy (kH) and Ex/Ey (kD) z-psi (R0 / R1, f16) packed into one 32-bit word per
        (i, j, q): one 4-byte load before the Hx block, one 4-byte store after the Hy
        block (low half = comp 0, high = comp 1). Values and arithmetic unchanged ->
        bitwise. Host side: PR[kind][0] replaced by the packed buffer (zpack_alloc)."""
        if not (getattr(st, "_cfssp", False) and getattr(st, "_psi16", False)):
            self._log("zpack: skipped (needs CFS sparse psi + PSI16)")
            return src
        for kern, kind, (A, B) in (("kH", "H", ("Hx", "Hy")), ("kD", "D", ("Ex", "Ey"))):
            ka, kb = st._psp.get((kind, 0, 2)), st._psp.get((kind, 1, 2))
            sp = _kernel_span(src, kern)
            if sp is None or ka is None or kb is None:
                continue
            if not (
                np.array_equal(ka["lay"], kb["lay"])
                and ka["n"][2] == kb["n"][2]
                and ka["L"] == kb["L"]
            ):
                self._log(f"zpack {kern}: z layers differ, skipped")
                continue
            body = src[sp[0] : sp[1]]
            parts = re.split(r"(  // ---- [HE][xyz] ----\n)", body)
            ia = next((t for t in range(1, len(parts), 2) if A in parts[t]), None)
            ib = next((t for t in range(1, len(parts), 2) if B in parts[t]), None)
            if ia is None or ib != ia + 2:
                self._log(f"zpack {kern}: block layout unexpected, skipped")
                continue
            ba, bb = parts[ia + 1], parts[ib + 1]
            da = re.search(r"const int j = Lq / (\d+);", ba)
            db = re.search(r"const int j = Lq / (\d+);", bb)
            ga = re.match(r"\s*if \((.*)\) \{\n", ba)
            gb = re.match(r"\s*if \((.*)\) \{\n", bb)
            za = re.search(_ZSITE % "R0", ba)
            zb = re.search(_ZSITE % "R1", bb)
            lda, sta = (
                ba.count("((const unsigned short*)R0)[s]"),
                ba.count("((unsigned short*)R0)[s] = h_;"),
            )
            ldb, stb = (
                bb.count("((const unsigned short*)R1)[s]"),
                bb.count("((unsigned short*)R1)[s] = h_;"),
            )
            if not (
                da
                and db
                and da.group(1) == db.group(1)
                and ga
                and gb
                and za
                and zb
                and za.group(2) == zb.group(2)
                and lda == sta == ldb == stb >= 1
                and "R0" not in bb
                and "R1" not in ba
                and "Lq" not in za.group(2)
                and re.search(r"const int m2 = k;", ba)
                and re.search(r"const int m2 = k;", bb)
            ):
                self._log(f"zpack {kern}: pattern check failed ({lda},{sta},{ldb},{stb}), skipped")
                continue
            dv, T, qx = int(da.group(1)), za.group(1), za.group(2)
            N0, N1, L = max(ka["n"][0], kb["n"][0]), max(ka["n"][1], kb["n"][1]), int(ka["L"])
            if N0 * N1 * L >= 2**31:
                self._log(f"zpack {kern}: too large, skipped")
                continue
            pro = (
                f"  unsigned zw_ = 0u; int zs_ = -1;\n"
                f"  {{ const int j_ = Lq / {dv}; const int m2 = Lq - j_ * {dv};\n"
                f"    const {T} q = {qx};\n"
                f"    if (q >= 0 && (({ga.group(1)}) || ({gb.group(1)}))) {{ zs_ = (i * {N1} + j_) * {L} + (int)q; zw_ = ((const unsigned*)R0)[zs_]; }} }}\n"
            )
            ba = ba.replace(
                "((const unsigned short*)R0)[s]", "((unsigned short)(zw_ & 0xffffu))"
            ).replace("((unsigned short*)R0)[s] = h_;", "zw_ = (zw_ & 0xffff0000u) | (unsigned)h_;")
            bb = bb.replace(
                "((const unsigned short*)R1)[s]", "((unsigned short)(zw_ >> 16))"
            ).replace(
                "((unsigned short*)R1)[s] = h_;", "zw_ = (zw_ & 0xffffu) | ((unsigned)h_ << 16);"
            )
            bb = bb.rstrip("\n") + "\n  if (zs_ >= 0) ((unsigned*)R0)[zs_] = zw_;\n\n"
            parts[ia] = pro + parts[ia]
            parts[ia + 1], parts[ib + 1] = ba, bb
            body2 = "".join(parts)
            rest = src
            for nm in ("kH", "kD"):
                s2 = _kernel_span(rest, nm)
                if s2:
                    rest = rest[: s2[0]] + rest[s2[1] :]
            if "((const unsigned short*)R0)" in rest or "((const unsigned short*)R1)" in rest:
                self._log(f"zpack {kern}: R0/R1 psi used outside {kern}, skipped")
                continue
            src = src[: sp[0]] + body2 + src[sp[1] :]
            self._zpack[kind] = dict(N0=N0, N1=N1, L=L, na=list(ka["n"]), nb=list(kb["n"]))
            self._log(
                f"zpack {kern}: {A}/{B} z-psi packed, {lda} sites each, buffer {N0}x{N1}x{L} u32"
            )
        return src

    def _pq_kd(self, src: str, st) -> str:
        """pqpack, kD part: P (pole value) and Pp (increment Q) interleaved as float2 at
        the same slot index. The pole value is read with one 8-byte float2 load and the
        new (value, increment) pair written with one 8-byte store; the increment operand
        in the pdm sum stays a scalar load of the .y slot so FMA contraction is unchanged
        -> bitwise. Only the f32 incremental form (pinc) is handled."""
        if st._zs or (st._seg and st._sw.seg_fuse):
            # kDzi/kDzp (zsplit) and kHD (seg_fuse) also read P but are not transformed here.
            self._log("pqpack: skipped (zsplit/seg_fuse launch variants read P untransformed)")
            return src
        sp = _kernel_span(src, "kD")
        if sp is None or not getattr(st, "pinc", False) or not getattr(st, "pol", None):
            return src
        body = src[sp[0] : sp[1]]
        b2, nr = re.subn(
            r"if \(cq(\d+)\) pv\1 = P\[xi\1\];",
            r"float2 pq\1_ = make_float2(0.0f, 0.0f); if (cq\1) { pq\1_ = ((const float2*)P)[xi\1]; pv\1 = pq\1_.x; }",
            body,
        )
        b2, nw = re.subn(
            r"Pp\[xi(\d+)\] = pdm;\n(\s*)P\[xi\1\] = pn;",
            r"((float2*)P)[xi\1] = make_float2(pn, pdm);",
            b2,
        )
        # Read the increment as a scalar memory operand of the interleaved buffer (the .y
        # slot), NOT as the vector-register extract pq_.y: a register extract changes ptxas
        # FMA contraction of the pdm sum on NVIDIA (1-ulp drift), while a scalar load keeps
        # the exact operand form of the original Pp[xi] -> bitwise on both NVIDIA and PPU.
        b2, np_ = re.subn(r"\* Pp\[xi(\d+)\]", r"* ((const float*)P)[2*xi\1+1]", b2)
        left = re.findall(r"(?<![\w.])Pp?\[", b2)
        if not (nr and nr == nw == np_) or left:
            self._log(
                f"pqpack kD: pattern mismatch (reads {nr}, writes {nw}, Pp reads {np_}, leftover {len(left)}), skipped"
            )
            return src
        self._pq = True
        self._log(f"pqpack kD: {nr} pole slots interleaved")
        return src[: sp[0]] + b2 + src[sp[1] :]

    def _pq_other(self, src: str, st) -> str:
        """pqpack, every other kernel that reads P (kR*): P[e] -> ((const float2*)P)[e].x."""
        out = []
        parts = re.split(r'(?=extern "C" __global__ void )', src)
        for p in parts:
            mm = re.match(r'extern "C" __global__ void (\w+)\(', p)
            if mm and mm.group(1) != "kD" and re.search(r"(?<![\w.])P\[", p):
                if re.search(r"(?<![\w.])Pp\[|(?<![\w.])P\[[^\]]*\]\s*=[^=]", p):
                    raise RuntimeError(
                        f"pqpack: kernel {mm.group(1)} writes P or reads Pp; not handled"
                    )
                p, c = re.subn(r"(?<![\w.])P\[([^\[\]]*)\]", r"((const float2*)P)[\1].x", p)
                self._log(f"pqpack {mm.group(1)}: {c} P reads")
            out.append(p)
        return "".join(out)

    # ------------------------------------------------------------------ orchestration
    def apply(self, src: str, st) -> str:
        """Apply the active source transforms in the reference order (called from
        CppState._load before NVRTC compilation; the cache key hashes the result)."""
        if "ctfold" in self.xforms and "CT[" in src:
            src = self.ctfold(src, st)
        if "ctdedup" in self.xforms and "CT[" in src:
            src = self.ctdedup(src, st)
        if "qtarith" in self.xforms and "QT[" in src:
            src = self.qtarith(src, st)
        if "i32idx" in self.xforms:
            src = self.i32idx(src)
        if "foldpre" in self.xforms and "void kFold2(" in src:
            src = self.foldpre(src)
        if "pqpack" in self.xforms:
            if "void kD(" in src:
                src = self._pq_kd(src, st)
            elif self._pq:
                src = self._pq_other(src, st)
        if "zpack" in self.xforms and ("void kH(" in src or "void kD(" in src):
            src = self.zpack(src, st)
        return src

    # ------------------------------------------------------------------ first-step verification
    def verify_first_step(self, st) -> None:
        """Read the device tables back once and confirm every folded constant / dedup /
        arithmetic rewrite matches the uploaded values. Raises RuntimeError on mismatch."""
        if self._verified:
            return
        self._verified = True
        if self._dedup:
            ct = st.CT.copy_to_host()
            bad = [
                o
                for o, (c0, ln) in self._dedup.items()
                if not np.array_equal(
                    ct[o : o + ln].view(np.uint32), ct[c0 : c0 + ln].view(np.uint32)
                )
            ]
            if bad:
                raise RuntimeError(
                    f"[lfdtd] ppu: ctdedup first-step verification MISMATCH offsets {bad[:10]}"
                )
        if self._folded:
            ct = st.CT.copy_to_host()
            scalar = np.float32 if self.f32 else np.float64
            bad = [o for o, (e, v) in self._folded.items() if not np.all(ct[o:e] == scalar(v))]
            if bad:
                raise RuntimeError(
                    f"[lfdtd] ppu: ctfold first-step verification MISMATCH offsets {bad[:10]}"
                )
        if self._qfold:
            qt = st.QT.copy_to_host()
            bad = [o for o, (e, rr) in self._qfold.items() if runs_of(qt[o:e]) != rr]
            if bad:
                raise RuntimeError(
                    f"[lfdtd] ppu: qtarith first-step verification MISMATCH offsets {bad[:10]}"
                )
        if self._folded or self._qfold or self._dedup:
            self._log("first-step constant verification: OK")

    # ------------------------------------------------------------------ zpack host side
    def zpack_alloc(self, st) -> None:
        """After _psp_alloc: pack PR[kind][0]/[1] (f16) into one u32 buffer per kind."""
        if not self._zpack:
            return
        from . import fdtd3d_gpu as G

        cu = G._cuda()
        for kind, z in self._zpack.items():
            N0, N1, L = z["N0"], z["N1"], z["L"]
            a0, a1 = st.PR[kind][0], st.PR[kind][1]
            h0 = np.asarray(a0.copy_to_host()).view(np.uint16)
            h1 = np.asarray(a1.copy_to_host()).view(np.uint16)
            pk = np.zeros((N0, N1, L), np.uint32)
            if h0.any() or h1.any():
                na, nb = z["na"], z["nb"]
                pk[: na[0], : na[1], :] = h0.reshape(na[0], na[1], L)
                pk[: nb[0], : nb[1], :] |= h1.reshape(nb[0], nb[1], L).astype(np.uint32) << 16
            st.PR[kind][0] = cu.to_device(pk.reshape(-1))
            self._log(
                f"zpack host {kind}: packed buffer {pk.nbytes / 1e6:.1f} MB (nonzero start {bool(h0.any() or h1.any())})"
            )

    def zpack_pre_sync(self, st) -> None:
        """Before _psp_sync: unpack the u32 buffer back into two f16 device arrays so the
        base copyback reads the original layout."""
        if not self._zpack:
            return
        from . import fdtd3d_gpu as G

        cu = G._cuda()
        self._zpack_keep = {}
        for kind, z in self._zpack.items():
            N0, N1, L, na, nb = z["N0"], z["N1"], z["L"], z["na"], z["nb"]
            pk = np.asarray(st.PR[kind][0].copy_to_host()).reshape(N0, N1, L)
            self._zpack_keep[kind] = st.PR[kind][0]
            lo = (pk[: na[0], : na[1], :] & 0xFFFF).astype(np.uint16).view(np.float16)
            hi = (pk[: nb[0], : nb[1], :] >> 16).astype(np.uint16).view(np.float16)
            st.PR[kind][0] = cu.to_device(np.ascontiguousarray(lo).reshape(-1))
            st.PR[kind][1] = cu.to_device(np.ascontiguousarray(hi).reshape(-1))

    def zpack_post_sync(self, st) -> None:
        for kind, keep in self._zpack_keep.items():
            st.PR[kind][0] = keep
        self._zpack_keep = {}

    # ------------------------------------------------------------------ pqpack host side
    def pqpack_build(self, st) -> None:
        """Before graph construction: interleave P and Pp into one float2 buffer."""
        if not self._pq or self._pq_done:
            return
        from . import fdtd3d_gpu as G

        cu = G._cuda()
        P, Q = st.P.copy_to_host(), st.Pp.copy_to_host()
        pq = np.empty(2 * P.size, P.dtype)
        pq[0::2] = P
        pq[1::2] = Q
        self._pq_buf = cu.to_device(pq)
        st.P = st.Pp = self._pq_buf
        self._pq_done = True
        self._log(f"pqpack host: interleaved {P.size} slots ({pq.nbytes / 1e6:.1f} MB)")

    def pqpack_unpack(self, st) -> None:
        if not self._pq_done:
            return
        from . import fdtd3d_gpu as G

        cu = G._cuda()
        pq = self._pq_buf.copy_to_host()
        st.P = cu.to_device(np.ascontiguousarray(pq[0::2]))
        st.Pp = cu.to_device(np.ascontiguousarray(pq[1::2]))

    def pqpack_restore(self, st) -> None:
        if not self._pq_done:
            return
        st.P = st.Pp = self._pq_buf
