"""L2 analytic verification: Fresnel / transfer-matrix conservation and convergence.

R + T = 1 is checked with R and T computed from *independent* expressions (Airy formula
vs characteristic matrix), so the gate has real constraining power.
"""

from __future__ import annotations

import numpy as np

from . import analytic as A

BAND = np.linspace(0.60, 0.70, 21)  # f = 1/lambda[um], lambda ~ 1.43-1.67 um


def test_single_layer_matrix_matches_airy_formula():
    n, d = 3.48, 0.5
    lam = 1.0 / BAND
    R_airy, T_airy = A.slab_RT(n, d, lam)
    R_tmm, T_tmm = A.multilayer_RT([(n, d)], lam)
    np.testing.assert_allclose(R_tmm, R_airy, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(T_tmm, T_airy, rtol=1e-12, atol=1e-14)


def test_lossless_multilayer_energy_conservation():
    layers = [(3.48, 0.22), (1.44, 0.31), (2.1, 0.17)]
    R, T = A.multilayer_RT(layers, 1.0 / BAND)
    np.testing.assert_allclose(R + T, 1.0, rtol=0, atol=1e-12)
    assert np.all(R >= 0) and np.all(T >= 0)


def test_lossless_multilayer_asymmetric_media_conservation():
    layers = [(2.1, 0.4), (1.44, 0.25)]
    R, T = A.multilayer_RT(layers, 1.0 / BAND, n_in=1.44, n_out=3.48)
    np.testing.assert_allclose(R + T, 1.0, rtol=0, atol=1e-12)


def test_oblique_lossless_conservation_both_polarizations():
    f = np.array([0.645])
    ky = float(np.sin(np.pi / 6) / 1.55)  # 30 deg at lambda = 1.55 um
    for pol in ("Ez", "Hz"):
        res = A.multilayer_oblique(f, ky, [(3.48**2, 0.5)], pol)
        np.testing.assert_allclose(res.R + res.T, 1.0, rtol=0, atol=1e-12)


def test_oblique_normal_incidence_limit_matches_airy():
    lam = 1.0 / BAND
    R_airy, _ = A.slab_RT(3.48, 0.5, lam)
    for pol in ("Ez", "Hz"):
        res = A.multilayer_oblique(BAND, 0.0, [(3.48**2, 0.5)], pol)
        np.testing.assert_allclose(res.R, R_airy, rtol=1e-12, atol=1e-14)


def test_brewster_angle_zero_reflection_for_p_pol():
    n1, n2 = 1.0, 1.44
    theta_b = np.arctan2(n2, n1)
    f = 0.645
    ky = n1 * f * np.sin(theta_b)
    res = A.multilayer_oblique(f, ky, [(n2**2, 0.7)], "Hz", eps_in=n1**2, eps_out=n2**2)
    # single interface between semi-infinite media: thick layer, no back reflection
    np.testing.assert_allclose(res.R, 0.0, rtol=0, atol=1e-24)


def test_total_internal_reflection_evanescent_output():
    f = 0.645
    n1, n2 = 3.48, 1.0
    theta = np.deg2rad(30)  # > critical angle arcsin(1/3.48) ~ 16.7 deg
    ky = n1 * f * np.sin(theta)
    for pol in ("Ez", "Hz"):
        res = A.multilayer_oblique(f, ky, [], pol, eps_in=n1**2, eps_out=n2**2)
        np.testing.assert_allclose(res.R, 1.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res.T, 0.0, rtol=0, atol=1e-12)


def test_yee_slab_reflection_converges_to_continuum():
    # Band-averaged discrete Fabry-Perot reflectance must approach the continuum Airy
    # result as h -> 0 (single-frequency errors oscillate with the fringe position).
    f = np.linspace(0.60, 0.70, 21)
    n, d = 3.48, 0.5
    R_cont, _ = A.slab_RT(n, d, 1.0 / f)
    errs = []
    for h in (0.1, 0.05, 0.025, 0.0125):
        dt = 0.5 * h  # Courant 0.5 in vacuum
        R_yee = A.slab_R_yee(f, n, d, h, h, dt)
        errs.append(float(np.mean(np.abs(R_yee - R_cont))))
    assert errs[1] < errs[0] and errs[2] < errs[1] and errs[3] < errs[2], errs
    assert errs[3] < 5e-3, errs


def test_yee_interface_parasitic_reflection_scaling():
    # vacuum grid-step jump: r ~ k^2 (h2^2 - h1^2) / 16 for small steps
    f, dt = 0.5, 0.02
    k = 2 * np.pi * f
    h1, h2 = 0.04, 0.06
    r = float(A.yee_interface_r(f, 1.0, h1, 1.0, h2, dt))
    np.testing.assert_allclose(r, k**2 * (h2**2 - h1**2) / 16, rtol=2e-2)
