"""Unit tests for :meth:`MovementCostGrid.get_cell_index`.

Covers the y-row mapping fix: the row was computed as
``edge_idx_in_descending - 1``, which resolved every position to the cell one
row above (the top row returned ``-1``). The documented convention is
``y_edges[row] > y >= y_edges[row + 1]`` (bottom-inclusive, top-exclusive),
mirroring the x handling.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
import pytest

from canns.task.navigation_base import MovementCostGrid

DX = 0.5
N_ROWS = 4
N_COLS = 5
BLOCKED = ((1, 2),)  # an impassable cell


def _make_grid(blocked=BLOCKED) -> MovementCostGrid:
    costs = np.ones((N_ROWS, N_COLS), dtype=np.int32)
    for r, c in blocked:
        costs[r, c] = np.iinfo(np.int32).max

    accessible_indices = np.argwhere(costs == 1)
    index_map = np.full(costs.shape, -1, dtype=np.int32)
    for idx, (r, c) in enumerate(accessible_indices):
        index_map[r, c] = idx

    return MovementCostGrid(
        costs=costs,
        x_edges=np.arange(N_COLS + 1) * DX,
        y_edges=N_ROWS * DX - np.arange(N_ROWS + 1) * DX,
        dx=DX,
        dy=DX,
        accessible_indices=accessible_indices,
        _index_map=index_map,
    )


def test_cell_centers_map_to_their_own_index():
    grid = _make_grid()
    for r, c in np.argwhere(grid.costs == 1):
        idx = int(grid.get_cell_index((grid.x_centers[c], grid.y_centers[r])))
        assert idx == grid._index_map[r, c]


def test_top_row_is_reachable():
    """Regression: every top-row cell used to resolve to -1."""
    grid = _make_grid(blocked=())
    for c in range(N_COLS):
        idx = int(grid.get_cell_index((grid.x_centers[c], grid.y_centers[0])))
        assert idx == c


def test_y_edges_are_bottom_inclusive_top_exclusive():
    grid = _make_grid(blocked=())
    x = grid.x_centers[0]

    # An interior edge belongs to the cell above it: y_edges[row] > y >= y_edges[row + 1]
    y = grid.y_edges[2]
    assert int(grid.get_cell_index((x, y))) == grid._index_map[1, 0]

    # The bottom edge belongs to the last row
    assert int(grid.get_cell_index((x, grid.y_edges[-1]))) == grid._index_map[N_ROWS - 1, 0]

    # The top edge is out of bounds, mirroring the x right edge
    assert int(grid.get_cell_index((x, grid.y_edges[0]))) == -1


def test_x_edges_are_left_inclusive_right_exclusive():
    grid = _make_grid(blocked=())
    y = grid.y_centers[0]

    assert int(grid.get_cell_index((grid.x_edges[0], y))) == grid._index_map[0, 0]
    assert int(grid.get_cell_index((grid.x_edges[2], y))) == grid._index_map[0, 2]
    assert int(grid.get_cell_index((grid.x_edges[-1], y))) == -1


@pytest.mark.parametrize(
    "pos",
    [
        (-1.0, 1.0),  # left
        (N_COLS * DX + 1.0, 1.0),  # right
        (1.0, N_ROWS * DX + 1.0),  # above
        (1.0, -1.0),  # below
    ],
)
def test_out_of_bounds_returns_minus_one(pos):
    assert int(_make_grid().get_cell_index(pos)) == -1


def test_impassable_cell_returns_minus_one():
    grid = _make_grid()
    r, c = BLOCKED[0]
    assert int(grid.get_cell_index((grid.x_centers[c], grid.y_centers[r]))) == -1


def test_is_jittable():
    grid = _make_grid()
    jitted = jax.jit(grid.get_cell_index)

    for r, c in np.argwhere(grid.costs == 1):
        pos = (grid.x_centers[c], grid.y_centers[r])
        assert int(jitted(pos)) == int(grid.get_cell_index(pos))
