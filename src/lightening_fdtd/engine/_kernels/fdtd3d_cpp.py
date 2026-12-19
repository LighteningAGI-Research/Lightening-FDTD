"""ctypes wrapper for optional CPU C++ kernels (backend='cpp') plus shared `_row_class` helpers.

Function signatures match the same-named kernels in fdtd3d_numba so Sim3D can swap calls directly.
Library path and FTZ come from the KernelConfig injected at construction (configure(cfg), called by
Sim3D._step_cpp). Fields may be float64 (real) or complex128 (Bloch periodic axes); complex fields
call the _c-suffixed C functions. Coefficients and inv-eps are always float64."""

from __future__ import annotations

import ctypes
import os

import numpy as np

_DEFAULT_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "liblfdtd3d.so")
# Cache only the successfully loaded handle and current config (module-level mutable container, avoids global assignment).
_STATE: dict = {"lib": None, "path": None, "ftz": None}

_P = ctypes.c_void_p
_i = ctypes.c_int
_d = ctypes.c_double
_I = ctypes.c_int64


def configure(cfg) -> None:
    """KernelConfig injected by Sim3D at construction/first step: library path and flush-to-zero (FTZ) for subnormals."""
    path = getattr(cfg, "cpp_lib", None) or _DEFAULT_LIB
    ftz = bool(getattr(cfg, "cpp_ftz", True))
    _STATE["path"] = path
    if _STATE["lib"] is not None and _STATE["ftz"] != ftz:
        _STATE["lib"].set_ftz(1 if ftz else 0)
    _STATE["ftz"] = ftz


def available() -> bool:
    try:
        _load()
        return True
    except OSError:
        return False


def _load():
    if _STATE["lib"] is not None:
        return _STATE["lib"]
    path = _STATE["path"] or _DEFAULT_LIB
    lib = ctypes.CDLL(path)
    lib.upd_fwd2.argtypes = [
        _P,
        _P,
        _P,
        _P,
        _P,
        _i,
        _P,
        _P,
        _P,
        _d,
        _P,
        _P,
        _i,
        _P,
        _P,
        _P,
        _d,
        _P,
        _I,
        _I,
    ]
    lib.upd_bwd2.argtypes = lib.upd_fwd2.argtypes
    lib.upd_bwd2e.argtypes = lib.upd_fwd2.argtypes + [_P, _P, _P, _P]
    lib.mul2.argtypes = [_P, _P, _P, _I]
    lib.mul2_c.argtypes = [_P, _P, _P, _I]
    lib.offdiag.argtypes = [
        _P,
        _P,
        _i,
        _P,
        _P,
        _i,
        _P,
        _P,
        _P,
        _i,
        _P,
        _P,
        _P,
        _P,
        _P,
        _P,
        _P,
        _P,
        _P,
        _P,
    ]
    lib.offdiag_c.argtypes = lib.offdiag.argtypes + [_i, _P, _i, _P]
    lib.dft_plane.argtypes = [_P, _P, _I, _P, _P, _i, _I, _P, _I, _P, _I, _d, _d, _i]
    lib.dft_plane_c.argtypes = lib.dft_plane.argtypes
    lib.dft_plane_x.argtypes = lib.dft_plane.argtypes + [_i, _i, _I, _I]
    lib.pol_reE.argtypes = [_P, _I, _I, _I, _P, _P, _P]
    lib.pol_reE_c.argtypes = lib.pol_reE.argtypes
    lib.upd3.argtypes = [ctypes.POINTER(CompArgs), _i]
    lib.upd3_c.argtypes = lib.upd3.argtypes
    for f in (
        lib.upd_fwd2,
        lib.upd_bwd2,
        lib.upd_bwd2e,
        lib.mul2,
        lib.mul2_c,
        lib.offdiag,
        lib.offdiag_c,
        lib.dft_plane,
        lib.dft_plane_c,
        lib.dft_plane_x,
        lib.pol_reE,
        lib.pol_reE_c,
        lib.upd3,
        lib.upd3_c,
    ):
        f.restype = None
    lib.set_ftz.argtypes = [_i]
    lib.set_ftz.restype = _i
    # flush subnormals to zero by default (KernelConfig.cpp_ftz=False disables)
    ftz = _STATE["ftz"]
    lib.set_ftz(0 if ftz is False else 1)
    _check_abi(lib, path)
    _STATE["lib"] = lib
    _STATE["ftz"] = ftz if ftz is not None else True
    return lib


def _check_abi(lib, path):
    """ABI self-check: the kernel reports the byte size and field count of its compiled PolSet, compared against the Python side.

    Why mandatory: a 12-field kernel with 8-field Python (or vice versa) does not crash; rc/rv/dmneed/pp would read bytes
    past the struct, yielding silently wrong physics. Any mismatch raises immediately; continuing is not allowed.
    """
    try:
        lib.nufdtd_polset_bytes.restype = _i
        lib.nufdtd_polset_nfields.restype = _i
        kb, kf = int(lib.nufdtd_polset_bytes()), int(lib.nufdtd_polset_nfields())
    except AttributeError:
        raise RuntimeError(
            "ABI check failed: %s does not export nufdtd_polset_bytes/nufdtd_polset_nfields; "
            "cannot verify PolSet layout compatibility (rebuild the optional C++ kernel library)"
            % path
        )
    pb, pf = ctypes.sizeof(PolSet), len(PolSet._fields_)
    if (kb, kf) != (pb, pf):
        raise RuntimeError(
            "ABI mismatch: kernel PolSet = %d bytes / %d fields, Python = %d bytes / %d fields (%s). "
            "The shared library and fdtd3d_cpp.py must match." % (kb, kf, pb, pf, path)
        )
    # CompArgs (CFS fields): upd3 takes a CompArgs array; on size mismatch the 2nd and 3rd components are wholly misaligned
    try:
        lib.nufdtd_compargs_bytes.restype = _i
        kc = int(lib.nufdtd_compargs_bytes())
    except AttributeError:
        raise RuntimeError(
            "ABI check failed: %s does not export nufdtd_compargs_bytes (outdated library missing CFS fields); "
            "rebuild the optional C++ kernel library" % path
        )
    if kc != ctypes.sizeof(CompArgs):
        raise RuntimeError(
            "ABI mismatch: kernel CompArgs = %d bytes, Python = %d bytes (%s)"
            % (kc, ctypes.sizeof(CompArgs), path)
        )


def has_cfs() -> bool:
    """Whether the loaded library has CFS kernels (passing the ABI check implies yes: CFS fields and nufdtd_compargs_bytes were added together)."""
    _load()
    return True


_shape_cache: dict = {}


def _p(a: np.ndarray) -> int:
    if a.dtype not in (np.float64, np.complex128) or not a.flags.c_contiguous:
        raise TypeError("C++ kernel only accepts C-contiguous float64 or complex128 arrays")
    return a.ctypes.data


def _pr(a: np.ndarray) -> int:
    """Must be a real array (coefficients, ε⁻¹, u, masks)."""
    if a.dtype != np.float64 or not a.flags.c_contiguous:
        raise TypeError("Coefficient arrays must be C-contiguous float64")
    return a.ctypes.data


def _cx(*arrs) -> bool:
    """Whether the field arrays are complex (fields in one call must share the same type)."""
    c = {a.dtype == np.complex128 for a in arrs}
    if len(c) != 1:
        raise TypeError("All field arrays in a single call must share float64 or complex128 dtype")
    return c.pop()


def _ph(z) -> np.ndarray:
    return np.array([complex(z).real, complex(z).imag], dtype=np.float64)


def _shp(a: np.ndarray) -> int:
    s = _shape_cache.get(a.shape)
    if s is None:
        s = np.array(a.shape, dtype=np.int64)
        _shape_cache[a.shape] = s
    return s.ctypes.data


def _box(box: np.ndarray) -> int:
    if box.dtype != np.int64 or not box.flags.c_contiguous:
        raise TypeError("box must be a C-contiguous int64 array")
    return box.ctypes.data


def _real_only(*arrs):
    if _cx(*arrs):
        raise NotImplementedError(
            "This interface only supports real fields (use fused upd3 for complex fields)"
        )


def upd_fwd2(F, S, E1, b1, ca1, cb1, d1, sg1, E2, b2, ca2, cb2, d2, sg2, box, xr=None):
    _real_only(F, S, E1, E2)
    i0, i1 = (0, F.shape[0]) if xr is None else xr
    _load().upd_fwd2(
        _p(F),
        _p(S),
        _shp(F),
        _p(E1),
        _shp(E1),
        int(b1),
        _p(ca1),
        _p(cb1),
        _p(d1),
        float(sg1),
        _p(E2),
        _shp(E2),
        int(b2),
        _p(ca2),
        _p(cb2),
        _p(d2),
        float(sg2),
        _box(box),
        int(i0),
        int(i1),
    )


def upd_bwd2(
    F,
    S,
    H1,
    b1,
    ca1,
    cb1,
    dual1,
    sg1,
    per1,
    ph1,
    H2,
    b2,
    ca2,
    cb2,
    dual2,
    sg2,
    per2,
    ph2,
    box,
    xr=None,
):
    i0, i1 = (0, F.shape[0]) if xr is None else xr
    if per1 or per2:
        raise NotImplementedError(
            "This interface does not support periodic (Bloch) axes (use fused upd3)"
        )
    _real_only(F, S, H1, H2)
    _load().upd_bwd2(
        _p(F),
        _p(S),
        _shp(F),
        _p(H1),
        _shp(H1),
        int(b1),
        _p(ca1),
        _p(cb1),
        _p(dual1),
        float(sg1),
        _p(H2),
        _shp(H2),
        int(b2),
        _p(ca2),
        _p(cb2),
        _p(dual2),
        float(sg2),
        _box(box),
        int(i0),
        int(i1),
    )


def mul2(out, A, B):
    """out = A·B; A real (ε⁻¹), B and out are fields."""
    lib = _load()
    (lib.mul2_c if _cx(out, B) else lib.mul2)(_p(out), _pr(A), _p(B), out.size)


def offdiag(
    E, a, D1, b1, u1, per1, ph1, D2, b2, u2, per2, ph2, dual, d, mask, box, dm1=None, dm2=None
):
    """dm1/dm2: for dispersion, (DM, dmbox); D1/D2 are D − ΣP within the polarization bounding box (DM read inside the box). per/ph: periodicity and phase of D1, D2 along directions b1, b2."""
    cx = _cx(E, D1, D2)
    q = [(_p(x[0]), _box(x[1])) if x is not None else (None, None) for x in (dm1, dm2)]
    args = [
        _p(E),
        _shp(E),
        int(a),
        _p(D1),
        _shp(D1),
        int(b1),
        _pr(u1),
        _p(D2),
        _shp(D2),
        int(b2),
        _pr(u2),
        _shp(u1),
        _pr(dual),
        _pr(d),
        _pr(mask),
        _box(box),
        *q[0],
        *q[1],
    ]
    lib = _load()
    if not cx:
        if per1 or per2:
            raise TypeError("Periodic axes require complex fields")
        lib.offdiag(*args)
        return
    p1, p2 = _ph(ph1), _ph(ph2)
    lib.offdiag_c(*args, int(bool(per1)), p1.ctypes.data, int(bool(per2)), p2.ctypes.data)


class PolSet(ctypes.Structure):
    """One-to-one with struct PolSet in fdtd3d_kernels.cpp (all dispersive polarizations on one E component)."""

    _fields_ = [
        ("nq", _I),
        ("P", _P),
        ("Pp", _P),
        ("s", _P),
        ("box", _P),
        ("coef", _P),
        ("DM", _P),
        ("dmbox", _P),
        ("rc", _P),
        ("rv", _P),
        ("dmneed", _P),
        ("pp", _I),
    ]


def _row_class(s):
    """Class of each row (i, j) of the polarization strength s (box-shaped array): 0 all-zero, 1 constant (value rv), 2 general."""
    s2 = s.reshape(-1, s.shape[2])
    rv = np.ascontiguousarray(s2[:, 0], dtype=float)
    const = np.all(s2 == rv[:, None], axis=1)
    rc = np.where(const, np.where(rv == 0.0, 0, 1), 2).astype(np.uint8)
    return np.ascontiguousarray(rc), rv


def pol_set(pols, DM, dmbox, keep, dmneed=None, opt=True):
    """pols: polarization list for this component (elements of Sim3D.pols; P/Pp of field type, s a real box-shaped C-contiguous array, 'box' a 6-entry int64 index box);
    DM: D − ΣP array within dmbox (may be empty). keep holds arrays that must stay alive.
    opt: row classification (skip rows with s ≡ 0, constant rows do not read s) + ping-pong storage (caller must call pol_swap after each step's D update);
    dmneed: uint8 array of whether each row in dmbox writes DM (None = write all)."""
    n = len(pols)
    Pa = (_P * n)(*[_p(q["P"]) for q in pols])
    Ppa = (_P * n)(*[_p(q["Pp"]) for q in pols])
    sa = (_P * n)(*[_pr(q["s"]) for q in pols])
    box = np.ascontiguousarray(np.concatenate([q["box"] for q in pols]), dtype=np.int64)
    coef = np.ascontiguousarray(np.concatenate([np.array(q["k"], float) for q in pols]))
    db = np.ascontiguousarray(dmbox, dtype=np.int64)
    keep.extend([Pa, Ppa, sa, box, coef, db])
    ps = PolSet()
    ps.nq, ps.P, ps.Pp, ps.s = n, ctypes.addressof(Pa), ctypes.addressof(Ppa), ctypes.addressof(sa)
    ps.box, ps.coef, ps.dmbox = box.ctypes.data, coef.ctypes.data, db.ctypes.data
    ps.DM = _p(DM) if DM is not None else None
    ps.rc = ps.rv = ps.dmneed = None
    ps.pp = 0
    if opt:
        cls = [_row_class(q["s"]) for q in pols]
        rca = (_P * n)(*[c[0].ctypes.data for c in cls])
        rva = (_P * n)(*[c[1].ctypes.data for c in cls])
        keep.extend([cls, rca, rva])
        ps.rc, ps.rv, ps.pp = ctypes.addressof(rca), ctypes.addressof(rva), 1
    if dmneed is not None:
        dn = np.ascontiguousarray(dmneed, dtype=np.uint8)
        keep.append(dn)
        ps.dmneed = dn.ctypes.data
    keep.append(ps)
    return ps


def pol_swap(ps, pols):
    """Ping-pong storage: after one step's D update, swap the roles of P/Pp (both the PolSet pointer table and the Sim3D.pols dicts) so P holds the latest values."""
    if not ps.pp:
        return
    ps.P, ps.Pp = ps.Pp, ps.P
    for q in pols:
        q["P"], q["Pp"] = q["Pp"], q["P"]


def pol_reE(ps, i, D, inv, E):
    """x layer i with an E source: E = inv·(D − ΣP) (P not advanced), and update DM."""
    lib = _load()
    (lib.pol_reE_c if _cx(D, E) else lib.pol_reE)(
        ctypes.addressof(ps), int(i), int(E.shape[1]), int(E.shape[2]), _p(D), _pr(inv), _p(E)
    )


def dft_plane(acc, ph, F, a, k, ib, jc, wm=0.0, wp=0.0, interp=False, xsel=None, xr=None):
    """Flux-plane DFT accumulation (selection only): acc[f] += ph[f]·F evaluated on (axis a = k, ib × jc); with interp, F is wm·F[k−1] + wp·F[k].
    When xsel/xr are given, accumulate only points with x index ∈ [xr[0], xr[1]) (xsel = 0: x is the ib dimension; 1: x is the jc dimension)."""
    if acc.dtype != np.complex128 or not acc.flags.c_contiguous or ph.dtype != np.complex128:
        raise TypeError("acc and ph must be C-contiguous complex128 arrays")
    lib = _load()
    if xsel is None:
        (lib.dft_plane_c if F.dtype == np.complex128 else lib.dft_plane)(
            acc.ctypes.data,
            ph.ctypes.data,
            ph.size,
            _p(F),
            _shp(F),
            int(a),
            int(k),
            ib.ctypes.data,
            ib.size,
            jc.ctypes.data,
            jc.size,
            float(wm),
            float(wp),
            int(bool(interp)),
        )
        return
    lib.dft_plane_x(
        acc.ctypes.data,
        ph.ctypes.data,
        ph.size,
        _p(F),
        _shp(F),
        int(a),
        int(k),
        ib.ctypes.data,
        ib.size,
        jc.ctypes.data,
        jc.size,
        float(wm),
        float(wp),
        int(bool(interp)),
        int(F.dtype == np.complex128),
        int(xsel),
        int(xr[0]),
        int(xr[1]),
    )


def upd_bwd2e(
    F,
    S,
    H1,
    b1,
    ca1,
    cb1,
    dual1,
    sg1,
    H2,
    b2,
    ca2,
    cb2,
    dual2,
    sg2,
    box,
    xr,
    E,
    inv,
    urow=None,
    uflag=None,
):
    """upd_bwd2 plus E = inv·F in the same pass (only within xr). Real, non-periodic axes only.
    urow/uflag: ε⁻¹ template row, and a uint8 flag over F's first two dimensions (1 where that row's inv equals the template elementwise; read the template instead of the full row)."""
    _real_only(F, S, H1, H2, E)
    i0, i1 = xr
    if E.shape != F.shape or inv.shape != F.shape:
        raise ValueError("E and inv must have the same shape as D")
    if uflag is not None and (
        uflag.dtype != np.uint8
        or not uflag.flags.c_contiguous
        or uflag.shape != F.shape[:2]
        or urow is None
        or urow.size != F.shape[2]
    ):
        raise TypeError(
            "uflag must be C-contiguous uint8 matching F.shape[:2], with len(urow) == F.shape[2]"
        )
    _load().upd_bwd2e(
        _p(F),
        _p(S),
        _shp(F),
        _p(H1),
        _shp(H1),
        int(b1),
        _p(ca1),
        _p(cb1),
        _p(dual1),
        float(sg1),
        _p(H2),
        _shp(H2),
        int(b2),
        _p(ca2),
        _p(cb2),
        _p(dual2),
        float(sg2),
        _box(box),
        int(i0),
        int(i1),
        _p(E),
        _p(inv),
        _p(urow) if urow is not None else None,
        uflag.ctypes.data if uflag is not None else None,
    )


class CompArgs(ctypes.Structure):
    """One-to-one with struct CompArgs in fdtd3d_kernels.cpp (per-component parameters of the fused three-component kernel upd3)."""

    _fields_ = [
        (n, _P)
        for n in (
            "F",
            "S",
            "fs",
            "X1",
            "x1s",
            "ca1",
            "cb1",
            "d1",
            "X2",
            "x2s",
            "ca2",
            "cb2",
            "d2",
            "box",
            "Eout",
            "inv",
            "urow",
            "uflag",
            "pol",
        )
    ] + [
        ("sg1", _d),
        ("sg2", _d),
        ("i0", _I),
        ("i1", _I),
        ("b1", _i),
        ("b2", _i),
        ("per1", _i),
        ("per2", _i),
        ("ph1", _d * 2),
        ("ph2", _d * 2),
        ("ev1", _P),
        ("ev2", _P),
        ("estore", _P),
        # CFS: R empty = original split-field formulation
        ("R", _P),
        ("cp1", _P),
        ("cg1", _P),
        ("cp2", _P),
        ("cg2", _P),
        ("k1", _d),
        ("k2", _d),
    ]


class EView(ctypes.Structure):
    """One-to-one with struct EView in fdtd3d_kernels.cpp (read view of one E component when E is not materialized)."""

    _fields_ = [(n, _P) for n in ("E", "D", "inv", "urow", "uflag", "store", "es")]


def ee_view(E, D, inv, urow, uflag, store, keep):
    """Read view with E not materialized: store (uint8 over E's first two dimensions) = 1 rows have E in the array; other rows compute E = ε⁻¹·D on the fly."""
    _real_only(E, D)
    for a in (uflag, store):
        if a.dtype != np.uint8 or not a.flags.c_contiguous or a.shape != E.shape[:2]:
            raise TypeError("uflag and store must be C-contiguous uint8 matching E.shape[:2]")
    es = np.array(E.shape, dtype=np.int64)
    v = EView()
    v.E, v.D, v.inv, v.urow = _p(E), _p(D), _pr(inv), _pr(urow)
    v.uflag, v.store, v.es = uflag.ctypes.data, store.ctypes.data, es.ctypes.data
    keep.extend([es, v])
    return v


def ee_sync(v, i0, i1):
    """Materialize the non-stored rows on x layers [i0, i1) as E = ε⁻¹·D."""
    f = _load().ee_sync
    if not getattr(f, "_set", False):
        f.argtypes, f.restype, f._set = [_P, _I, _I], None, True
    f(ctypes.addressof(v), int(i0), int(i1))


def dft_plane_ee(acc, ph, v, a, k, ib, jc, xsel=None, xr=None):
    """E flux-plane accumulation; E values come from read view v (non-materialized points compute ε⁻¹·D on the fly). xsel/xr as in dft_plane."""
    if acc.dtype != np.complex128 or not acc.flags.c_contiguous or ph.dtype != np.complex128:
        raise TypeError("acc and ph must be C-contiguous complex128 arrays")
    f = _load().dft_plane_ee
    if not getattr(f, "_set", False):
        f.argtypes = [_P, _P, _I, _P, _i, _I, _P, _I, _P, _I, _i, _I, _I]
        f.restype, f._set = None, True
    xs, x0, x1 = (-1, 0, 0) if xsel is None else (int(xsel), int(xr[0]), int(xr[1]))
    f(
        acc.ctypes.data,
        ph.ctypes.data,
        ph.size,
        ctypes.addressof(v),
        int(a),
        int(k),
        ib.ctypes.data,
        ib.size,
        jc.ctypes.data,
        jc.size,
        xs,
        x0,
        x1,
    )


def comp_args(
    F,
    S,
    X1,
    b1,
    ca1,
    cb1,
    d1,
    sg1,
    X2,
    b2,
    ca2,
    cb2,
    d2,
    sg2,
    box,
    xr,
    E=None,
    inv=None,
    urow=None,
    uflag=None,
    keep=None,
    pol=None,
    per=(False, False),
    ph=(1.0, 1.0),
    ev=None,
    estore=None,
    cfs=None,
):
    """Build CompArgs for one component; the keep list holds shape arrays that must stay alive; pol is this component's PolSet (dispersion, may be empty);
    per/ph: whether derivative directions b1, b2 are periodic and their phases (D only: backward-difference endpoints and image writes).
    E not materialized: H components get ev = (EView of source E1, EView of source E2); D components get estore (write E only for these rows).
    CFS: cfs = (R, cp1, cg1, cp2, cg2, k1, k2); S/R store ψ_b1/ψ_b2 (Sim3D._setup_cfs)."""
    _cx(F, S, X1, X2, *([E] if E is not None else []))
    shp = [np.array(a.shape, dtype=np.int64) for a in (F, X1, X2)]
    if keep is not None:
        keep.extend(shp)
    a = CompArgs()
    a.F, a.S, a.fs = _p(F), _p(S), shp[0].ctypes.data
    a.X1, a.x1s, a.ca1, a.cb1, a.d1 = _p(X1), shp[1].ctypes.data, _pr(ca1), _pr(cb1), _pr(d1)
    a.X2, a.x2s, a.ca2, a.cb2, a.d2 = _p(X2), shp[2].ctypes.data, _pr(ca2), _pr(cb2), _pr(d2)
    a.box = _box(box)
    a.Eout = _p(E) if E is not None else None
    a.inv = _pr(inv) if inv is not None else None
    a.urow = _pr(urow) if urow is not None else None
    a.uflag = uflag.ctypes.data if uflag is not None else None
    a.pol = ctypes.addressof(pol) if pol is not None else None
    a.sg1, a.sg2, a.i0, a.i1, a.b1, a.b2 = (
        float(sg1),
        float(sg2),
        int(xr[0]),
        int(xr[1]),
        int(b1),
        int(b2),
    )
    a.per1, a.per2 = int(bool(per[0])), int(bool(per[1]))
    for nm, z in (("ph1", ph[0]), ("ph2", ph[1])):
        getattr(a, nm)[0], getattr(a, nm)[1] = complex(z).real, complex(z).imag
    if (a.per1 or a.per2) and F.dtype != np.complex128:
        raise TypeError("Periodic axes require complex fields")
    if ev is not None:
        a.ev1, a.ev2 = ctypes.addressof(ev[0]), ctypes.addressof(ev[1])
    if estore is not None:
        a.estore = estore.ctypes.data
    if cfs is not None:
        R, cp1, cg1, cp2, cg2, k1, k2 = cfs
        _cx(F, R)
        if R.shape != F.shape:
            raise ValueError("CFS: R must have the same shape as F")
        a.R = _p(R)
        a.cp1, a.cg1, a.cp2, a.cg2 = _pr(cp1), _pr(cg1), _pr(cp2), _pr(cg2)
        a.k1, a.k2 = float(k1), float(k2)
    return a


def upd3(args3, kind: int, cplx: bool = False):
    """Fused three-component update: args3 is a (CompArgs * 3) array, kind 0 = H, 1 = D (+E); cplx: complex fields."""
    lib = _load()
    (lib.upd3_c if cplx else lib.upd3)(args3, int(kind))


def upd3hd(argsH, argsD, hwin, dwin, cplx: bool = False):
    """Single-pass H + D: ascending x layers, layer i does H first (i ∈ hwin) then D (i ∈ dwin); bitwise identical to upd3(H) followed by upd3(D)."""
    lib = _load()
    f = lib.upd3hd_c if cplx else lib.upd3hd
    if not getattr(f, "_set", False):
        f.argtypes = [ctypes.POINTER(CompArgs), ctypes.POINTER(CompArgs), _I, _I, _I, _I]
        f.restype = None
        f._set = True
    f(argsH, argsD, int(hwin[0]), int(hwin[1]), int(dwin[0]), int(dwin[1]))
