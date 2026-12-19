"""matfit promotion tests: Lorentz/Drude recovery, CD-stability bounds, group
index, and the fail-closed negative control (no optimizer start succeeds)."""

from __future__ import annotations

import numpy as np
import pytest

import lightening_fdtd as lf
from lightening_fdtd.engine._kernels.dispersion import Drude, Lorentz, eps_total
from lightening_fdtd.model.matfit import FitResult, n_group


def test_fit_material_is_exported():
    assert callable(lf.fit_material)
    assert "fit_material" in lf.__all__


def test_fit_material_recovers_lorentz_dispersion():
    f = np.linspace(0.625, 0.6666666666666666, 21)
    truth = (Lorentz(f0=1.3, gamma=0.05, sigma=2.0),)
    eps = eps_total(2.25, truth, f)
    fit = lf.fit_material(f, eps, n_lorentz=1, band=(f[0], f[-1]), n_starts=8)
    assert isinstance(fit, FitResult)
    assert fit.rms_rel < 1e-3
    np.testing.assert_allclose(fit.eps(f), eps, rtol=1e-3, atol=1e-6)
    # band constraint: the pole stays outside the sampled band
    assert all(p.f0 > 1.2 * f[-1] or p.f0 < 0.8 * f[0] for p in fit.poles)


def test_fit_material_drude_only():
    f = np.linspace(0.6, 0.7, 15)
    truth = (Drude(fp=0.4, gamma=0.02, sigma=1.5),)
    eps = eps_total(1.0, truth, f)
    fit = lf.fit_material(f, eps, n_lorentz=0, drude=True, n_starts=6)
    assert fit.info["drude"] is True
    np.testing.assert_allclose(fit.eps(f), eps, rtol=1e-2, atol=1e-4)


def test_fit_material_respects_dt_stability_bound():
    f = np.linspace(0.625, 0.6667, 11)
    eps = eps_total(2.25, (Lorentz(1.3, 0.05, 2.0),), f)
    dt = 0.01
    fit = lf.fit_material(f, eps, n_lorentz=1, dt=dt, n_starts=4)
    fmax_stab = 0.95 / (np.pi * dt)
    assert all(p.f0 <= fmax_stab + 1e-9 for p in fit.poles)
    assert fit.info["fmax_stab"] == pytest.approx(fmax_stab)


def test_n_group_constant_index():
    ng = n_group(lambda x: 4.0 + 0j, 0.65)
    np.testing.assert_allclose(ng, 2.0, rtol=1e-6)


def test_fit_material_fail_closed_on_zero_eps():
    f = np.linspace(0.6, 0.7, 5)
    with pytest.raises(lf.LfdtdError) as ei:
        lf.fit_material(f, np.zeros_like(f, dtype=complex), n_starts=2)
    assert ei.value.code == "E4003"


# ---- R7: input validation negative controls --------------------------------
def test_fit_material_rejects_bad_n_lorentz():
    f = np.linspace(0.6, 0.7, 5)
    eps = eps_total(2.25, (Lorentz(1.3, 0.05, 2.0),), f)
    with pytest.raises(lf.LfdtdError) as ei:
        lf.fit_material(f, eps, n_lorentz=-1)
    assert ei.value.code == "E4003"
    with pytest.raises(lf.LfdtdError) as ei:
        lf.fit_material(f, eps, n_lorentz=0, drude=False)
    assert ei.value.code == "E4003"


@pytest.mark.parametrize("dt", [0.0, -0.01, float("nan"), float("inf")])
def test_fit_material_rejects_bad_dt(dt):
    f = np.linspace(0.6, 0.7, 5)
    eps = eps_total(2.25, (Lorentz(1.3, 0.05, 2.0),), f)
    with pytest.raises(lf.LfdtdError) as ei:
        lf.fit_material(f, eps, dt=dt)
    assert ei.value.code == "E4003"


@pytest.mark.parametrize(
    "weights",
    [[1.0, 1.0], [1.0, -1.0, 1.0, 1.0, 1.0], [float("nan")] * 5, [0.0] * 5],
)
def test_fit_material_rejects_bad_weights(weights):
    f = np.linspace(0.6, 0.7, 5)
    eps = eps_total(2.25, (Lorentz(1.3, 0.05, 2.0),), f)
    with pytest.raises(lf.LfdtdError) as ei:
        lf.fit_material(f, eps, weights=weights)
    assert ei.value.code == "E4003"


@pytest.mark.parametrize("band", [(0.7, 0.6), (0.0, 0.7), (-0.1, 0.7), (0.6,), (0.6, float("inf"))])
def test_fit_material_rejects_bad_band(band):
    f = np.linspace(0.6, 0.7, 5)
    eps = eps_total(2.25, (Lorentz(1.3, 0.05, 2.0),), f)
    with pytest.raises(lf.LfdtdError) as ei:
        lf.fit_material(f, eps, band=band)
    assert ei.value.code == "E4003"


def test_fit_material_real_palik_entry():
    # real builtin:palik_v1 data path: refit the shipped Si
    # "A" poles from their own sampled eps and require a tight relative RMS.
    from lightening_fdtd import materials

    fits, path, _sha = materials.open_library("builtin:palik_v1", ".")
    q = fits["Si (Silicon) - Palik"]["A"]
    poles = tuple(
        Lorentz(z["f0"], z["gamma"], z["sigma"])
        if z["kind"] == "Lorentz"
        else Drude(z["f0"], z["gamma"], z["sigma"])
        for z in q["poles"]
    )
    f = np.linspace(0.625, 0.6666666666666666, 21)
    eps = eps_total(q["eps_inf"], poles, f)
    fit = lf.fit_material(f, eps, n_lorentz=2, dt=0.01, band=(f[0], f[-1]), n_starts=12)
    assert fit.rms_rel < 1e-3
    np.testing.assert_allclose(fit.eps(f), eps, rtol=1e-3, atol=1e-6)
