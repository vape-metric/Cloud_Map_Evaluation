# How this fork differs from the original Cloud_Map_Evaluation code

**Original:** [JokerJohn/Cloud_Map_Evaluation](https://github.com/JokerJohn/Cloud_Map_Evaluation), commit
`5955f49` (2026-03-22), the code of *MapEval: Towards Unified, Robust and Efficient SLAM Map Evaluation Framework*
(Hu et al., IEEE RA-L 2025).
**Fork:** [vape-metric/Cloud_Map_Evaluation](https://github.com/vape-metric/Cloud_Map_Evaluation), branch
`main`. `git diff 5955f49` shows every change.

The fork serves as a baseline in the comparison of the VAPE project, where MapEval's Chamfer distance scores a
displaced half of a LiDAR scan, the estimated map, against the other half, the reference map, at many candidate
transforms. The released code is unchanged. The fork adds `map_eval/python/chamfer_distance.py`, the release's
`computeChamferDistance` made of the same Open3D calls through Open3D's Python API, so that VAPE scores it with its
own Open3D, the 0.20 Python wheel, and nothing has to be built.

## 1. The Chamfer distance in Python

- `ChamferScorer(reference, estimate, downsample_size)` thins both maps once with `voxel_down_sample`, as
  `map_eval` thins every map it loads, the estimate in its own frame. `scorer(transform)` moves the thinned estimate
  by `transform` and returns `computeChamferDistance(estimate, reference)`: the mean distance of the estimate's
  points to their nearest reference point plus that of the reference's points to the estimate. A point's distance
  is Open3D's `compute_point_cloud_distance`, the square root of the squared distance of its one nearest neighbour
  in a `KDTreeFlann`, as in the release.
- `map_eval` itself moves the estimate the same way with `evaluate_using_initial` and the transform as its initial
  matrix, but in that mode it reports no Chamfer distance of the paper's eq. 4: `map_results.txt` holds
  `FULL CD: 0`, and the console's "Chamfer Distance" is the sum of the inlier RMSEs at the five accuracy levels. The
  program calls `computeChamferDistance` only after its ICP. The scorer applies that function to the two maps as
  they stand in the initial-matrix mode.
- The release sums the per-point distances with OpenMP `reduction(+)`, so its sum depends on the number of
  threads: by 10⁻¹⁵ to 1.5·10⁻¹⁴ relative between 1, 2, 4, 8 and 24 threads on the instances below, while three
  runs on 24 threads agreed. The scorer adds them in point order, which is the release's sum on one thread.
- **Verified** on three registration instances of VAPE's comparison: two single ONCE scans and one accumulated
  ONCE frame, halved at random into 31 261, 33 972 and 101 472 points per half, the estimate displaced by up to 45°
  and 1.5 m and read at the start, the midpoint and the end of its correction. With the coordinates rounded to
  float32, as PCD files hold them, the scorer on Open3D 0.20 equals `computeChamferDistance` of `5955f49` built
  against Open3D 0.19 and run on one thread, bit for bit: 9 of 9 values, read from a copy of `map_eval.cpp` that
  prints the function's value in hexadecimal in the initial-matrix mode. It returns the same bits in a process that
  has imported VAPE's comparison. One evaluation takes 12 to 15 ms on a single scan and about 50 ms on the
  accumulated frame.

## 2. Earlier changes, undone

Three earlier changes (the config path read from `argv[1]`, the authors' open draft pull request
[#18](https://github.com/JokerJohn/Cloud_Map_Evaluation/pull/18), which removes one of the three divisions of the
voxel covariance by `N − 1`, and a second of those divisions removed) altered the program for MapEval's
voxel scores. VAPE compared AWD and SCS with the Chamfer distance and kept only the latter (VAPE's
`doc/solvers/ruler.md` §9). The working tree undoes the code of these commits, so the released program, its AWD
and SCS included, is the authors'. `.gitignore` stays: build products, logs and bytecode.

## 3. Tests

`python -m pytest map_eval/python/test_chamfer_distance.py` from the repository's root, with numpy, scipy and
open3d installed. On a synthetic room of rough walls and a slanted roof, halved at random, the scorer equals a
KD-tree reference of eq. 4 at three transforms of the estimate.
