"""Unit tests for the Gaussian kernels of :class:`PlaceCellNetwork`.

Covers the fix for issue #105: ``make_connection`` and ``input_bump`` used
``exp(-d / (2 * a**2))`` (exponential in the geodesic length ``d``) while the
docstrings, Chu et al. 2024 and every other kernel in the package use the
Gaussian form ``exp(-0.5 * (d / a)**2)``.

Most ``input_bump`` tests drive the kernel through a stub cost grid with a fixed
cell index, so they stay independent of ``MovementCostGrid.get_cell_index``
position lookup; ``test_input_bump_on_real_grid_centers_on_animal_cell`` covers
the end-to-end path through a real grid.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from canns.models.basic.theta_sweep_model import PlaceCellNetwork
from canns.task.navigation_base import GeodesicDistanceResult, MovementCostGrid

A = 0.3
N_CELLS = 5


def _corridor_distances(dx: float) -> np.ndarray:
    """Linear (geodesic) distances along a corridor of ``N_CELLS`` cells."""
    idx = np.arange(N_CELLS)
    return np.abs(idx[:, None] - idx[None, :]) * dx


class _StubCostGrid:
    """Minimal cost grid whose position lookup returns a fixed cell index."""

    def __init__(self, dx: float, index: int):
        self.dx = dx
        self.dy = dx
        self._index = index

    def get_cell_index(self, pos):
        return self._index


def _make_net(
    dx: float = A,
    distances: np.ndarray | None = None,
    pos_index: int = 0,
    **kwargs,
) -> PlaceCellNetwork:
    if distances is None:
        distances = _corridor_distances(dx)
    accessible_indices = np.stack([np.zeros(N_CELLS, dtype=int), np.arange(N_CELLS)], axis=1)
    env = GeodesicDistanceResult(
        distances=distances,
        accessible_indices=accessible_indices,
        cost_grid=_StubCostGrid(dx, pos_index),
    )
    params = {"a": A, "A": 5.0, "J0": 1.0}
    params.update(kwargs)
    return PlaceCellNetwork(env, **params)


def test_make_connection_is_gaussian():
    net = _make_net()
    conn = np.asarray(net.make_connection())
    norm = 1.0 / (2 * np.pi * A**2)

    # d = 0, a, 2a along the corridor
    assert conn[0, 0] == pytest.approx(norm)
    assert conn[0, 1] == pytest.approx(norm * np.exp(-0.5))
    assert conn[0, 2] == pytest.approx(norm * np.exp(-2.0))
    assert conn.shape == (N_CELLS, N_CELLS)


def test_make_connection_is_not_exponential():
    """Guard against a regression to ``exp(-d / (2 * a**2))``.

    The old form gave exp(-a / (2 * a**2)) = exp(-1 / (2 * a)) ≈ 0.19 at d = a.
    """
    conn = np.asarray(_make_net().make_connection())
    ratio = conn[0, 1] / conn[0, 0]

    assert ratio == pytest.approx(np.exp(-0.5))
    assert ratio != pytest.approx(np.exp(-1.0 / (2 * A)), abs=1e-3)


def test_make_connection_unreachable_cells_are_zero():
    distances = _corridor_distances(A)
    distances[0, -1] = np.inf
    distances[-1, 0] = np.inf
    conn = np.asarray(_make_net(distances=distances).make_connection())

    assert conn[0, -1] == 0.0
    assert conn[-1, 0] == 0.0
    assert np.isfinite(conn).all()


def test_input_bump_is_gaussian():
    bump = np.asarray(_make_net(pos_index=0).input_bump((0.0, 0.0)))

    assert bump[0] == pytest.approx(5.0)
    assert bump[1] == pytest.approx(5.0 * np.exp(-0.5))
    assert bump[2] == pytest.approx(5.0 * np.exp(-2.0))
    assert bump.shape == (N_CELLS,)


def test_input_bump_out_of_bounds_is_zero():
    bump = np.asarray(_make_net(pos_index=-1).input_bump((0.0, 0.0)))

    assert np.all(bump == 0.0)


def test_input_bump_unreachable_cells_are_zero():
    distances = _corridor_distances(A)
    distances[0, -1] = np.inf
    distances[-1, 0] = np.inf
    bump = np.asarray(_make_net(distances=distances, pos_index=0).input_bump((0.0, 0.0)))

    assert bump[-1] == 0.0
    assert np.isfinite(bump).all()


def test_kernels_are_scale_invariant():
    """Scaling the environment by λ while scaling ``a`` by λ leaves the bump unchanged.

    The exponential form failed this: its decay length was ``2 * a**2``, so
    rescaling the environment shrank the kernel.
    """
    lam = 7.0
    bump = np.asarray(_make_net(pos_index=0).input_bump((0.0, 0.0)))
    bump_scaled = np.asarray(_make_net(dx=A * lam, a=A * lam, pos_index=0).input_bump((0.0, 0.0)))

    np.testing.assert_allclose(bump, bump_scaled, rtol=1e-5, atol=1e-6)


def test_conn_shape_is_scale_invariant():
    """Same scale invariance for the recurrent kernel, up to its 2-D normalisation."""
    lam = 7.0
    conn = np.asarray(_make_net().make_connection())
    conn_scaled = np.asarray(_make_net(dx=A * lam, a=A * lam).make_connection())

    np.testing.assert_allclose(
        conn / conn[0, 0], conn_scaled / conn_scaled[0, 0], rtol=1e-5, atol=1e-6
    )


def test_input_bump_on_real_grid_centers_on_animal_cell():
    """End-to-end through ``MovementCostGrid.get_cell_index`` on a 4×5 open grid.

    Covers both fixes together: the bump must peak at the cell that actually
    contains the animal (the y-row lookup used to return the row above, and
    ``-1`` for the whole top row), with the Gaussian profile around it.
    """
    n_rows, n_cols = 4, 5
    costs = np.ones((n_rows, n_cols), dtype=np.int32)
    accessible_indices = np.argwhere(costs == 1)
    index_map = np.arange(n_rows * n_cols).reshape(n_rows, n_cols)
    grid = MovementCostGrid(
        costs=costs,
        x_edges=np.arange(n_cols + 1) * A,
        y_edges=n_rows * A - np.arange(n_rows + 1) * A,
        dx=A,
        dy=A,
        accessible_indices=accessible_indices,
        _index_map=index_map,
    )

    rows = accessible_indices[:, 0]
    cols = accessible_indices[:, 1]
    centres = np.stack([grid.x_centers[cols], grid.y_centers[rows]], axis=1)
    distances = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)

    net = PlaceCellNetwork(
        GeodesicDistanceResult(
            distances=distances, accessible_indices=accessible_indices, cost_grid=grid
        ),
        a=A,
        A=5.0,
        J0=1.0,
    )

    for r, c in accessible_indices:
        idx = int(index_map[r, c])
        bump = np.asarray(net.input_bump((grid.x_centers[c], grid.y_centers[r])))

        assert int(np.argmax(bump)) == idx
        assert bump[idx] == pytest.approx(5.0)
        # 4-neighbour at distance a, diagonal neighbour at distance a·√2
        if c + 1 < n_cols:
            assert bump[int(index_map[r, c + 1])] == pytest.approx(5.0 * np.exp(-0.5))
        if r + 1 < n_rows and c + 1 < n_cols:
            assert bump[int(index_map[r + 1, c + 1])] == pytest.approx(5.0 * np.exp(-1.0))
