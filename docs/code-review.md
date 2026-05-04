# Code Review — Cloudrunner (thesis submission)

Review of the as-submitted code in `cloudrunner.cpp`, `cloudrunner.hpp`, `CMakeLists.txt`. Captured for the record; do not apply these fixes to the thesis tag — fix them on the `v2/` branch instead.

## Build / project structure

- **Missing `main.cpp`** — `CMakeLists.txt:31` lists `main.cpp` as a source, but the file isn't in the repo. The project as-checked-in won't build.
- **Hard-coded absolute toolchain path** — `CMakeLists.txt:15` pins `/home/slpdln/SCHOOL/__DP/cloudrunner/vcpkg/...`. Make it overridable (only set if not already provided).
- **No `data/` or `.gitignore`** — runtime expects `./../data/CL360global.ply` etc. (`cloudrunner.cpp:55`, `:58`). Document the layout or include sample data, or take paths via CLI/config.

## Correctness bugs

- **Particle weighting is inverted** — `cloudrunner.cpp:201-207` normalizes weights as `rmse / total_rmse`. Higher RMSE = worse fit, so this gives *more* weight to *worse* particles. Should be e.g. `exp(-rmse² / 2σ²)` or `1/rmse`, then normalize.
- **Dead outer loop** — `cloudrunner.cpp:146-156` regenerates `x_coords` / `y_coords` 10 times; only the last iteration is used. Either drop the loop or accumulate samples.
- **Silent truncation in resampling count** — `int num_particles2 = normalized_weights[it_weight]*total_particles;` (`:215`). With skewed weights some areas get 0 new particles.
- **`numAreas = 0.2*num_particles`** (`:196`) — implicit double→int truncation; with `num_particles=10` gives 2. Make it explicit (`int numAreas = std::max(1, num_particles/5);`) and guard against `numAreas > rmseVector.size()`.
- **Mixed RNGs** — `srand(time(nullptr))` (`:40`) is unused by the MCL path, which uses `std::mt19937`. Remove `srand` or commit to one RNG.
- **Bare `endl`** at `:105`, `:248` — only compiles if `std` is pulled in via PCL/Eigen headers. Use `std::endl`.

## Dead / unused code

- `local_cloud2`, `local_cloud4`, `local_cloud2_down`, `local_cloud3_down`, `local_cloud4_down` (`:44-49`) — declared, never used.
- `int parameter = 0;` (`:132`) — unused.
- Member `PointCloudT::Ptr cloud;` (`hpp:47`) — never used.
- `getMinJsonKey`, `generateRandomNumber`, `removeGround`, `removeOutliers` — defined but never called.
- OpenMP lock (`:158`, `:174-176`, `:179`) wraps `rmseCoords.insert`, but the surrounding `#pragma omp parallel for` is commented out (`:162`). Pure overhead; either re-enable parallelism (and confirm `kdtree->nearestKSearch` thread-safety) or drop the lock.

## Design / maintainability

- **The whole algorithm lives in the constructor** (`:26-278`, ~250 lines). Loading, MCL initialization, resampling, visualization all entangled. Extract `runMCL()`, `resample()`, `visualize()`; keep the constructor for UI wiring only.
- **Magic names** — `rmse_reference6`, `local_cloud3`. Rename to what they represent (`reference_rmse`, `scan_cloud`).
- **`loadPointCloud` duplicated** for `PointXYZ` and `PointXYZRGB` (`:285-323`). Templatize.
- **Hard-coded MCL params** — `num_particles=10`, `total_particles=30`, `sigma=0.05`, `y_deviation=1.0`, ranges `[-60,60] × [-60,100]`. Move to a config struct so experiments don't require recompiling.
- **Signed/unsigned mismatches** — `int i` vs `size()` at `:262`, `:379`. Use `size_t` or range-for.

## Suggested first fixes (priority order, for `v2/` branch)

1. Add `main.cpp` (or remove from `CMakeLists.txt`) so the project builds.
2. Make the vcpkg toolchain path overridable.
3. Fix the inverted particle weighting at `:201-207`.
4. Remove the dead 10-iteration loop at `:146-156`.
5. Delete unused locals/members and the dead OpenMP lock.
