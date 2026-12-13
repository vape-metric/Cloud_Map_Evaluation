"""The Chamfer distance of ``chamfer_distance.py`` against a KD-tree reference of the paper's
eq. 4, on a synthetic room of rough walls and a slanted roof halved at random, at three
transforms of the estimate.

Run from the fork's root: ``python -m pytest map_eval/python/test_chamfer_distance.py``.
"""

import numpy as np
import pytest
from chamfer_distance import ChamferScorer
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_DOWNSAMPLE_M = 0.01
# A floor and two walls on a grid from _LOW_M to _HIGH_M, the walls up to _TOP_M, each plane at
# _PLANE_M from the others' edges, and a roof _ROOF_SHIFT_M along y from the first wall, falling
# from _ROOF_TOP_M with slope _ROOF_SLOPE.
_LOW_M = 1.0
_HIGH_M = 12.0
_TOP_M = 6.0
_PLANE_M = 0.5
_ROOF_SHIFT_M = 5.5
_ROOF_TOP_M = 7.0
_ROOF_SLOPE = 0.3
_SPACING_M = 0.15
_ROUGHNESS_M = 0.002
_SEED = 2026
# Rotation vector (rad) and translation (m) of the estimate.
_TRANSFORMS = (
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.05), (0.2, -0.1, 0.0)),
    ((0.1, -0.05, 0.3), (0.8, 0.5, -0.2)),
)


@pytest.fixture
def halves() -> tuple[np.ndarray, np.ndarray]:
    """A floor, two walls and a slanted roof of rough points, half a metre apart, so that no two
    points share a cell of the 1 cm thinning, split at random into two halves."""
    rng = np.random.default_rng(_SEED)
    long = np.arange(_LOW_M, _HIGH_M, _SPACING_M)
    short = np.arange(_LOW_M, _TOP_M, _SPACING_M)
    floor_x, floor_y = (grid.ravel() for grid in np.meshgrid(long, long, indexing="ij"))
    wall_a, wall_b = (grid.ravel() for grid in np.meshgrid(long, short, indexing="ij"))
    roof_x, roof_y = (
        grid.ravel() for grid in np.meshgrid(long, short + _ROOF_SHIFT_M, indexing="ij")
    )
    room = np.concatenate(
        [
            np.stack([floor_x, floor_y, np.full_like(floor_x, _PLANE_M)], 1),
            np.stack([np.full_like(wall_a, _PLANE_M), wall_a, wall_b], 1),
            np.stack([wall_a, np.full_like(wall_a, _PLANE_M), wall_b], 1),
            np.stack([roof_x, roof_y, _ROOF_TOP_M - _ROOF_SLOPE * (roof_x - _LOW_M)], 1),
        ]
    )
    room += _ROUGHNESS_M * rng.normal(size=room.shape)
    drawn = rng.permutation(len(room))
    half = len(room) // 2
    pair = (room[np.sort(drawn[:half])], room[np.sort(drawn[half : 2 * half])])
    return pair


@pytest.mark.parametrize(("rotation", "translation"), _TRANSFORMS)
def test_chamfer_distance_is_eq_4(
    halves: tuple[np.ndarray, np.ndarray],
    rotation: tuple[float, float, float],
    translation: tuple[float, float, float],
) -> None:
    """The distance is the mean nearest-neighbour distance of the moved estimate's points to the
    reference plus that of the reference's points to the moved estimate."""
    reference, estimate = halves
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    matrix[:3, 3] = translation
    moved = estimate @ matrix[:3, :3].T + matrix[:3, 3]
    expected = cKDTree(reference).query(moved)[0].mean() + cKDTree(moved).query(reference)[0].mean()
    assert ChamferScorer(reference, estimate, _DOWNSAMPLE_M)(matrix) == pytest.approx(
        expected, rel=1e-12
    )
