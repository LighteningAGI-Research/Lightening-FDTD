"""Map a KernelConfig (+ Distributed defaults) to the reference effective-value
snapshot structure, for the L3 no-GPU probe (asserts defaults match the reference)."""

from __future__ import annotations

from lightening_fdtd.config import Distributed, KernelConfig
from lightening_fdtd.engine._kernels import fdtd3d_gpu as _G

_SIM3D_INIT_DEFAULTS = {
    "averaging": "subpixel",
    "backend": "numpy",
    "bg_poles": "()",
    "bloch": "(None, None, None)",
    "dt": None,
    "eps_bg": 1.0,
    "pml_R": 1e-10,
    "pml_layers_hint": None,
    "pml_mat_fc": None,
    "pml_order": 3,
    "pml_split": "full",
    "shapes": "()",
}


def effective_snapshot(cfg: KernelConfig, dist: Distributed | None = None) -> dict:
    dist = dist if dist is not None else Distributed()
    ilp_raw = cfg.ilp
    ilp = 1 if ilp_raw == "auto" else int(ilp_raw)
    return {
        "fdtd3d": {
            "Sim3D_init_defaults": dict(_SIM3D_INIT_DEFAULTS),
            "_AREA_NB": cfg.area_nb,
            "_SETUP_NB": cfg.setup_nb,
            "_TIE_MODE": cfg.tie_mode,
            "_TIE_REL": cfg.tie_rel,
            "dft_decim_default": cfg.dft_decim,
            "ee_default": cfg.ee,
            "fast_cfs_minl_default": cfg.fast_cfs_minl,
            "fuse3_default": cfg.fuse3,
            "hd_default": cfg.hd,
            "pml_cfs_a_default": cfg.pml_cfs_a,
            "pml_mat_mode": cfg.pml_mat,
            "pole_avg_default": cfg.pole_avg,
            "polopt_default": cfg.polopt,
            "sync_planes_default": cfg.sync_planes,
        },
        "fdtd3d_gpu": {
            "_CHUNK": _G._CHUNK,
            "_DIV": cfg.gpu_div,
            "_EREC": cfg.gpu_erec,
            "_F32": cfg.f32,
            "_FLAT_B": cfg.gpu_block,
            "_KDFT": _G._KDFT,
            "_MAP": cfg.gpu_map,
            "_PDMP": cfg.gpu_pdmp,
            "_PINC": cfg.gpu_pinc,
            "_SPML": cfg.gpu_spml,
            "_TPB_MAX": _G._TPB_MAX,
        },
        "fdtd3d_gpu_cpp": {
            "_BACKEND": cfg.gpu_backend,
            "_CFSSP": cfg.cfs_sparse,
            "_CFSSP_ARITH": cfg.cfssp_arith,
            "_CFSSP_I32": cfg.cfssp_i32,
            "_CFS_UNI": cfg.cfs_uni,
            "_FOLD2D": cfg.fold2d,
            "_FOLD2D_N": cfg.fold2d_n,
            "_ILP": ilp,
            "_ILP_RAW": str(ilp_raw),
            "_INVPAL": cfg.invpal,
            "_KALIGN": cfg.kalign,
            "_KOROWS": cfg.korows,
            "_O2": cfg.o2,
            "_PDL": cfg.pdl,
            "_PDL_ALL": cfg.pdl_all,
            "_PSI16": cfg.psi16,
            "_SEG": cfg.seg,
            "_SEG_DAG": cfg.seg_dag,
            "_SEG_FUSE": cfg.seg_fuse,
            "_SPACK": cfg.spack,
            "_STREAM": cfg.stream,
            "_STREAM_CH": cfg.stream_ch,
            "_TAILDAG": cfg.taildag,
            "_TPERSIST": cfg.tpersist,
            "_TP_BS": cfg.tp_bs,
            "_TP_FUSE": cfg.tp_fuse,
            "_TP_G": cfg.tp_g,
            "_TP_MINB": cfg.tp_minb,
            "_TP_NOINL": cfg.tp_noinl,
            "_TP_NT": cfg.tp_nt,
            "_TP_S": cfg.tp_s,
            "_TSKEW": cfg.tskew,
            "_TSKEW_SPLIT": cfg.tskew_split,
            "_ZSPLIT": cfg.zsplit,
            "nvrtc_cache_dir_is_enabled": cfg.nvrtc_cache,
        },
        "aux_kernels": {
            "dcomm_mode_default": dist.comm,
            "dcomm_tcp_pumps_default": dist.tcp_pumps,
            "dcomm_tcp_streams_default": dist.tcp_streams,
            "dcomm_tcp_stripe_min_default": dist.tcp_stripe_min,
            "dcomm_timeout_default": dist.comm_timeout,
            "fdtd3d_cpp_ftz_default": cfg.cpp_ftz,
            "mesh_dt_rule_default": cfg.dt_rule,
            "setupnb_pml_analytic_default": cfg.pml_analytic,
            "sparse_lu_pardiso_cnr_default": cfg.pardiso_cnr,
        },
    }


def profile_config(name: str) -> KernelConfig:
    return {
        "pure_kernel_default_fast1": KernelConfig(),
        "fe_default_fast1": KernelConfig(fast_mode=True, precision="float32"),
        "fe_fast0_f32": KernelConfig(fast_mode=False, precision="float32"),
        "fe_fast0_f64": KernelConfig(fast_mode=False, precision="float64"),
    }[name]
