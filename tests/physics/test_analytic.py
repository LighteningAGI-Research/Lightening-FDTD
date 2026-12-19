"""Lightweight L2 analytic / primitive checks (fast, run locally)."""

from __future__ import annotations

import numpy as np

from lightening_fdtd.engine._kernels import dispersion as D
from lightening_fdtd.engine._kernels.fdtd3d import Sim3D
from lightening_fdtd.engine._kernels.mesh import (
    RectilinearMesh,
    default_dt_steps,
    edge_interp_weights,
    point_weights,
)


def test_point_weights_partition_of_unity():
    lines = np.array([0.0, 0.5, 1.0, 2.0])
    for x in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        w = point_weights(lines, x)
        assert abs(sum(wi for _, wi in w) - 1.0) < 1e-12
    # exactly on a node -> single node
    assert point_weights(lines, 0.5) == [(1, 1.0)]


def test_edge_interp_weights():
    lines = np.array([0.0, 1.0, 2.0])
    wl, wr = edge_interp_weights(lines, 1)
    assert abs(wl + wr - 1.0) < 1e-12
    assert abs(wl - 0.5) < 1e-12 and abs(wr - 0.5) < 1e-12
    # non-uniform: distance-weighted
    lines2 = np.array([0.0, 1.0, 3.0])
    wl2, wr2 = edge_interp_weights(lines2, 1)
    assert abs(wl2 - 2.0 / 3.0) < 1e-12 and abs(wr2 - 1.0 / 3.0) < 1e-12


def test_default_dt_rule():
    # uniform grid: axis rule == legacy 0.5*min
    steps = [np.full(4, 0.1)] * 3
    assert abs(default_dt_steps(steps) - 0.05) < 1e-12
    assert abs(default_dt_steps(steps, "legacy") - 0.05) < 1e-12
    # partially refined: axis rule >= legacy
    steps2 = [np.full(4, 0.05), np.full(4, 0.1), np.full(4, 0.1)]
    assert default_dt_steps(steps2) >= default_dt_steps(steps2, "legacy")


def test_dispersion_lorentz_static_and_stability():
    p = D.Lorentz(f0=0.5, gamma=0.01, sigma=1.0)
    eps0 = D.eps_total(1.0, (p,), 0.0)
    assert np.isfinite(eps0)
    D.check_stable(p, dt=0.05)
    # eps_num (CD-discretized) finite at a band frequency
    assert np.isfinite(D.eps_num(1.0, (p,), 0.65, 0.05))


def test_tiny_vacuum_sim3d_stays_finite():
    m = RectilinearMesh.uniform([-1, -1, -1], [1, 1, 1], 0.5, pml=[(0.5, 0.5)] * 3)
    sim = Sim3D(m, [], eps_bg=1.0, backend="numpy")
    sim.add_plane_source("Ey", "x", -0.5, lambda t: np.exp(-(((t - 2.0) / 0.5) ** 2)), 1.0)
    for _ in range(5):
        sim.step()
    assert sim.fields_finite()
    assert sim.n == 5


def test_row_class_classification():
    # pure-CPU classifier shared by the cpp/GPU dispersion paths (runs in the fast gate)
    from lightening_fdtd.engine._kernels.fdtd3d_cpp import _row_class

    s = np.zeros((2, 3, 4))
    s[0, 1] = 2.5  # constant row
    s[1, 2] = np.arange(4) + 1.0  # general row
    rc, rv = _row_class(s)
    assert rc.tolist() == [0, 1, 0, 0, 0, 2]
    assert rv[1] == 2.5
