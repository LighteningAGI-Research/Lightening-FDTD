"""L2 engine accuracy: the actual CPU kernels vs independent analytic references.

* plane-wave numerical wavenumber (Sim3D numpy backend) vs the Yee dispersion relation;
* port mode solver neff (modes3d.solve_mode) vs the symmetric slab dispersion equation;
* kernel dispersion permittivities vs independently written Meep-convention formulas;
* slab mode cutoff / mode counting.
"""

from __future__ import annotations

import numpy as np
import pytest

from lightening_fdtd.engine._kernels import dispersion as D
from lightening_fdtd.engine._kernels import modes3d as MM
from lightening_fdtd.engine._kernels.fdtd3d import Box, Sim3D
from lightening_fdtd.engine._kernels.mesh import RectilinearMesh

from . import analytic as A


# ---------------------------------------------------------------- Yee dispersion
def _measure_plane_wave_k(f: float, h: float, eps_bg: float = 1.0) -> float:
    """Drive a monochromatic Ey plane wave along +x (Bloch-periodic transverse boundaries,
    exact for a plane wave) and fit the demodulated phase slope over a multi-probe baseline.
    The long baseline averages out the weak standing-wave ripple from PML reflections."""
    dt = 0.5 * h
    mesh = RectilinearMesh.uniform([-6, -1, -1], [6, 1, 1], h, pml=[(1.0, 1.0), (0, 0), (0, 0)])
    sim = Sim3D(mesh, [], eps_bg=eps_bg, backend="numpy", dt=dt, bloch=(None, 0.0, 0.0))
    ramp_t = 3.0 / f

    def pulse(t):
        r = 0.5 * (1 - np.cos(np.pi * min(t / ramp_t, 1.0)))
        return r * np.sin(2 * np.pi * f * t)

    sim.add_plane_source("Ey", "x", -4.0, pulse, 1.0)
    gx = sim.gh[0]  # Ey lives at x half-nodes
    idx = list(range(25, 76, 5))  # x = -3.45 .. +1.05 um
    z = {i: 0j for i in idx}
    t0, t1 = 10.0, 16.0  # steady state, before far-PML return
    n_steps = int(round(t1 / dt))
    for n in range(1, n_steps + 1):
        sim.step()
        t = n * dt
        if t0 <= t <= t1:
            w = np.exp(-2j * np.pi * f * t)
            for i in idx:
                z[i] += sim.E["Ey"][i].mean() * w
    xs = np.array([gx[i] for i in idx])
    ph = np.unwrap([np.angle(z[i]) for i in idx])
    return float(-np.polyfit(xs, ph, 1)[0])


@pytest.mark.parametrize("eps_bg,n", [(1.0, 1.0), (2.25, 1.5)])
def test_plane_wave_phase_velocity_matches_yee_dispersion(eps_bg, n):
    f, h = 0.5, 0.1
    k_meas = _measure_plane_wave_k(f, h, eps_bg)
    k_yee = float(A.yee_wavenumber(f, n, h, 0.5 * h))
    np.testing.assert_allclose(k_meas, k_yee, rtol=1e-3, atol=1e-4)
    # and the scheme is genuinely dispersive: measurably off the continuum k = 2 pi f n
    assert abs(k_meas - 2 * np.pi * f * n) > 1e-3


def test_yee_wavenumber_continuum_limit():
    f, n = 0.645, 1.5
    errs = [
        abs(float(A.yee_wavenumber(f, n, h, 0.5 * h)) - 2 * np.pi * f * n)
        for h in (0.1, 0.05, 0.025)
    ]
    assert errs[1] < errs[0] / 3 and errs[2] < errs[1] / 3  # O(h^2)


# ---------------------------------------------------------------- slab waveguide modes
def _slab_neff(d: float, n_core: float, f: float, h: float, pol: str, mode: int = 0):
    """Engine port mode solver on an invariant slab, propagation along x.

    A PEC port window forces tangential E to zero at its walls, so the guided slab mode
    must have E along the invariant transverse axis. Two orientations exercise both
    solver selection branches against the same exact slab dispersion:
      pol='te': normal z, invariant y, E along y (horizontal -> TE fraction > 0.5);
      pol='tm': normal y, invariant z, E along z (vertical   -> TE fraction < 0.5).
    Both map to the analytic 'Ez' slab (E perpendicular to the normal/propagation plane).
    """
    fine = np.arange(round(-1.5 / h), round(1.5 / h) + 1) * h
    coarse = np.arange(-2, 3) * h
    if pol == "te":
        lines = [np.array([-h, 0.0, h]), coarse, fine]
        core = Box((-1.0, -1.0, -d / 2), (1.0, 1.0, d / 2), n_core**2)
    else:
        lines = [np.array([-h, 0.0, h]), fine, coarse]
        core = Box((-1.0, -d / 2, -1.0), (1.0, d / 2, 1.0), n_core**2)
    nb, nc = lines[1].size - 1, lines[2].size - 1
    pd = MM.plane_data(lines, [core], 1.0, "subpixel", axis=0, k=1, win=(0, nb, 0, nc), dt=0.5 * h)
    return MM.solve_mode(pd, f, discrete=True, mode=mode, pol=pol)


@pytest.mark.parametrize("pol", ["te", "tm"])
def test_slab_mode_neff_matches_analytic_dispersion(pol):
    d, n_core, f = 0.5, 3.48, 0.645
    neff_exact = float(A.slab_waveguide_k(f, d, n_core, "Ez")) / f
    errs = []
    for h in (0.05, 0.025, 0.0125):
        m = _slab_neff(d, n_core, f, h, pol)
        errs.append(abs(m["neff"] - neff_exact))
    assert errs[1] < errs[0] and errs[2] < errs[1], errs  # converging with resolution
    np.testing.assert_allclose(m["neff"], neff_exact, rtol=2e-3)
    assert m["neff_im"] < 1e-6  # lossless guided mode
    assert 1.0 < m["neff"] < n_core


def test_slab_mode_count_respects_cutoff():
    # order-1 cutoff f_c = 1/(2 d sqrt(n_core^2-1)); d=0.2 puts it above 0.645.
    # Count guided modes (neff above the cladding light cone), not window box modes.
    f, n_core = 0.645, 3.48
    fc1 = A.slab_waveguide_cutoff_freq(0.2, n_core, 1)
    assert fc1 > f
    m = _slab_neff(0.2, n_core, f, 0.025, "te")
    guided = (np.asarray(m["neff_all"]) > 1.0) & (np.asarray(m["te_all"]) > 0.5)
    assert int(np.sum(guided)) == 1  # only the fundamental is guided
    m_wide = _slab_neff(0.5, n_core, f, 0.025, "te")
    guided_wide = (np.asarray(m_wide["neff_all"]) > 1.0) & (np.asarray(m_wide["te_all"]) > 0.5)
    assert int(np.sum(guided_wide)) >= 2


def test_slab_dispersion_inverse_consistency():
    d, n_core = 0.5, 3.48
    for pol in ("Ez", "Hz"):
        for order in (0, 1):
            f = 0.645
            k = float(A.slab_waveguide_k(f, d, n_core, pol, order=order))
            f_back = float(A.slab_waveguide_freq(k, d, n_core, pol, order=order))
            np.testing.assert_allclose(f_back, f, rtol=1e-12)


def test_slab_neff_approaches_cladding_at_cutoff():
    d, n_core = 0.5, 3.48
    fc1 = A.slab_waveguide_cutoff_freq(d, n_core, 1)
    k = float(A.slab_waveguide_k(fc1 * 1.001, d, n_core, "Ez", order=1))
    neff = k / (fc1 * 1.001)
    assert 1.0 <= neff < 1.02


# ---------------------------------------------------------------- dispersion materials
def test_kernel_lorentz_matches_meep_convention():
    f = np.linspace(0.3, 1.2, 37)
    eps_inf, sigma, f0, gamma = 2.25, 1.7, 0.8, 0.05
    got = D.eps_total(eps_inf, [D.Lorentz(f0=f0, gamma=gamma, sigma=sigma)], f)
    want = A.lorentz_eps(f, eps_inf, sigma, f0, gamma)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    assert np.all(got.imag >= 0)  # e^{-iwt}: loss means Im eps > 0


def test_kernel_drude_matches_meep_convention():
    f = np.linspace(0.3, 1.2, 37)
    eps_inf, fp, gamma, sigma = 1.0, 0.9, 0.03, 1.2
    got = D.eps_total(eps_inf, [D.Drude(fp=fp, gamma=gamma, sigma=sigma)], f)
    want = A.drude_eps(f, eps_inf, fp, gamma, sigma)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_cd_discretization_converges_to_continuum_second_order():
    f, dt = 0.645, 0.02
    pole = D.Lorentz(f0=0.8, gamma=0.05, sigma=1.7)
    eps_inf = 2.25
    cont = complex(A.lorentz_eps(f, eps_inf, 1.7, 0.8, 0.05))
    # independent closed form of the CD-discretized permittivity
    w0, g = 2 * np.pi * 0.8, 2 * np.pi * 0.05
    closed = eps_inf + 1.7 * w0**2 / (
        w0**2 - (2 / dt * np.sin(np.pi * f * dt)) ** 2 - 1j * g * np.sin(2 * np.pi * f * dt) / dt
    )
    np.testing.assert_allclose(
        complex(D.eps_num(eps_inf, [pole], f, dt)), closed, rtol=1e-12, atol=1e-12
    )
    errs = [abs(complex(D.eps_num(eps_inf, [pole], f, d)) - cont) for d in (0.02, 0.01, 0.005)]
    np.testing.assert_allclose(errs[0] / errs[1], 4.0, rtol=0.05)
    np.testing.assert_allclose(errs[1] / errs[2], 4.0, rtol=0.05)


def test_cd_stability_gate_rejects_unstable_pole():
    pole = D.Lorentz(f0=0.8, gamma=0.0, sigma=1.0)
    D.check_stable(pole, dt=0.05)  # w0 dt ~ 0.25 < 2
    with pytest.raises(ValueError):
        D.check_stable(pole, dt=0.5)  # w0 dt ~ 2.5 >= 2
