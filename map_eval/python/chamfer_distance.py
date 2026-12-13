"""MapEval's released Chamfer distance (``MapEval::computeChamferDistance`` in
``src/map_eval.cpp``; Hu et al., 2025, eq. 4) of an estimated map, moved by a transform, and a
reference map, made of the Open3D calls the release makes, through Open3D's Python API::

    CD = mean_{x ∈ E} min_{p ∈ R} ‖x − p‖ + mean_{p ∈ R} min_{x ∈ E} ‖p − x‖,

both maps thinned once to the downsampling voxel (``VoxelDownSample``), as ``map_eval`` thins
every map it loads, the estimate in its own frame, and the thinned estimate moved by the
transform (``Transform``), as ``map_eval`` moves it by its initial matrix. A point's distance is
Open3D's (``ComputePointCloudDistance``: the square root of the squared distance of its one
nearest neighbour in a ``KDTreeFlann``), and each mean adds its distances in point order, as the
release does on one thread.
"""

import numpy as np
import open3d as o3d


class ChamferScorer:
    """The Chamfer distance of one estimated map, under any transform, and one reference map."""

    def __init__(self, reference: np.ndarray, estimate: np.ndarray, downsample_size: float) -> None:
        """Thin both maps once.

        Args:
            reference: Coordinates of the reference map, ``N × 3``.
            estimate: Coordinates of the estimated map, ``M × 3``.
            downsample_size: Voxel edge (m) both maps are thinned to.
        """
        self._reference = _thinned(reference, downsample_size)
        self._estimate = _thinned(estimate, downsample_size)

    def __call__(self, transform: np.ndarray) -> float:
        """The Chamfer distance with the estimate moved by ``transform``.

        Args:
            transform: Transform of the estimate, ``4 × 4``.
        """
        moved = o3d.geometry.PointCloud(self._estimate).transform(transform)
        to_reference = np.asarray(moved.compute_point_cloud_distance(self._reference))
        to_estimate = np.asarray(self._reference.compute_point_cloud_distance(moved))
        distance = _mean_in_order(to_reference) + _mean_in_order(to_estimate)
        return distance


def _thinned(points: np.ndarray, downsample_size: float) -> o3d.geometry.PointCloud:
    """A map's points thinned to the downsampling voxel.

    Args:
        points: Coordinates, ``N × 3``.
        downsample_size: Voxel edge (m).
    """
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    thinned = cloud.voxel_down_sample(downsample_size)
    return thinned


def _mean_in_order(distances: np.ndarray) -> float:
    """The mean of distances added one after another in their order, as a loop adds them.

    Args:
        distances: The distances, at least one.
    """
    mean = float(np.cumsum(distances)[-1]) / len(distances)
    return mean
