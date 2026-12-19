"""L2 scattering conservation: Mie sphere / 2D cylinder series vs physical laws.

Lossless scatterers must satisfy Q_ext = Q_sca (zero absorption, optical theorem);
lossy ones Q_abs > 0; small spheres must reproduce the Rayleigh x^4 law.
"""

from __future__ import annotations

import numpy as np
import pytest

from . import analytic as A


@pytest.mark.parametrize("f", [0.3, 0.645, 1.0])
def test_lossless_sphere_zero_absorption(f):
    Qs, Qe, _ = A.sphere_efficiencies(f, R=0.5, n=1.5)
    np.testing.assert_allclose(Qe, Qs, rtol=1e-9, atol=1e-10)
    assert float(Qs[0]) > 0


def test_lossy_sphere_absorbs():
    Qs, Qe, _ = A.sphere_efficiencies(0.645, R=0.5, n=1.5 + 0.1j)
    Qabs = Qe - Qs
    assert float(Qabs[0]) > 1e-3
    assert float(Qe[0]) >= float(Qs[0])


def test_sphere_rayleigh_limit():
    R, n = 0.05, 1.5
    m2 = n**2
    for f in (0.1, 0.2):
        x = 2 * np.pi * f * R
        Qs, _, _ = A.sphere_efficiencies(f, R=R, n=n)
        rayleigh = (8.0 / 3.0) * x**4 * abs((m2 - 1) / (m2 + 2)) ** 2
        np.testing.assert_allclose(float(Qs[0]), rayleigh, rtol=1e-3)


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_lossless_cylinder_zero_absorption(pol):
    Qs, Qe, Qabs = A.cylinder_efficiencies(0.645, radius=0.5, eps=2.25, pol=pol)
    np.testing.assert_allclose(Qabs, 0.0, rtol=0, atol=1e-9)
    assert Qs > 0


def test_lossy_cylinder_absorbs():
    for pol in ("Ez", "Hz"):
        Qs, Qe, Qabs = A.cylinder_efficiencies(0.645, radius=0.5, eps=2.25 + 0.3j, pol=pol)
        assert Qabs > 1e-3
        assert Qe >= Qs
