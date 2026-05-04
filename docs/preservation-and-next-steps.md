# Preservation & Next Steps

Notes on preserving the delivered thesis code and evolving it toward Unreal Engine / browser visualization.

## On the delivered code

This is a working thesis artifact — keep it as a historical snapshot, don't refactor it in place. The known issues (inverted particle weighting, dead 10-iteration loop, dead OpenMP lock, missing `main.cpp`, hard-coded vcpkg path, etc.) are part of what was submitted; "fixing" them rewrites history. Preserve the as-submitted version verbatim, then evolve in a new branch.

See `code-review.md` for the full list of issues found during review.

## Preservation steps

1. **Tag the current commit** as `v1.0-thesis` (or `thesis-submission-2023`) and push the tag — immutable reference to what was defended.
2. **Create a GitHub Release** from that tag with:
   - The thesis PDF
   - A short README of build prereqs: Qt5, PCL ≥ 1.7.1, VTK, OpenMP, jsoncpp, vcpkg toolchain
   - The expected `data/` layout (`./../data/CL360global.ply`, `./../data/second_new_icp.ply`, ...)
3. **`main.cpp` was lost** — confirmed missing from all git history. A reconstructed minimal Qt entry point now lives at `/main.cpp` (boilerplate: `QApplication` + `CloudRunner w; w.show();`). Tag this state as `v1.0-thesis-reconstructed` and note in the release that `main.cpp` was rebuilt from the standard Qt pattern because the original wasn't preserved. The reconstruction is mechanical — given `CloudRunner`'s signature there is only one reasonable form.
4. **Pin dependency versions** — record exact PCL / Qt / VTK versions used. PCL 1.7 → 1.14 has breaking API changes. A `vcpkg.json` manifest with locked versions makes the release reproducible years from now.
5. **Archive sample data** — at least one small `.ply` pair (global + local scan) so reviewers can run it. Use Git LFS or attach as release assets.

## Path forward: Unreal / web visualization

The current code is tightly coupled to Qt + PCLVisualizer + VTK — none of that ports. What's reusable:

- **Algorithm:** Monte Carlo localization (particle filter) on point clouds
- **I/O:** PLY loading

Everything else (window, viewer, render loop) is Qt/VTK boilerplate that needs to be replaced per target.

### Option A — Unreal Engine

- Extract the localization core into a **headless C++ library** (no Qt, no VTK) that takes two `pcl::PointCloud` inputs and returns a transform.
- Wrap it as an **Unreal plugin module**.
- PCL itself is heavy to embed in UE5. Consider porting the KD-tree + RMSE bits to **nanoflann** or UE's own spatial structures so PCL doesn't have to live in the engine.
- Visualize the cloud as a Niagara particle system or via `UProceduralMeshComponent`.

### Option B — Web browser

- Convert `.ply` → web format (`.splat`, `.glb`, or raw `Float32Array`) offline.
- Render with **three.js** (`PLYLoader` + `Points`) for small/medium clouds, or **Potree** for large clouds with streaming/LOD.
- Run the localization step server-side (keep the C++ core, expose via a small HTTP service); the browser just renders the result.

## Recommended order

1. **Preservation release first** (steps 1–3 above) — an afternoon's work, locks in a citable artifact.
2. **`v2/` branch** that strips Qt + VTK out of the algorithm into a standalone library. This decoupled core feeds both the Unreal plugin and the web viewer.
3. **Pick one target** (Unreal or web) only after the core library is extracted. Don't bind to a viz target before then.