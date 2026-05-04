# Building cloudrunner

Two paths: **Docker** (recommended on macOS / modern Linux) or **native** (if you already have Qt5 + PCL + VTK installed).

## Docker (recommended)

The container runs its own virtual X server (Xvfb) and a VNC server. You connect
with any VNC client. No host X server (XQuartz) is needed — this avoids GLX
incompatibilities with VTK 7 on Apple Silicon.

### Build & run

```bash
./run.sh build           # builds the cloudrunner:latest image (~5–10 min first time)
./run.sh run             # starts the container and opens a VNC viewer at 127.0.0.1:5900
./run.sh stop            # stops the container
./run.sh shell           # opens a shell inside the container for debugging
```

On macOS, `./run.sh run` opens `vnc://127.0.0.1:5900` via the built-in Screen
Sharing app. On Linux, it tries `vinagre` or `remmina`; otherwise connect any
VNC client to `127.0.0.1:5900` manually.

Override the VNC port with `VNC_PORT=5901 ./run.sh run` if 5900 is taken.

By default `./data` is mounted at `/app/data` read-only. Override with:

```bash
DATA_DIR=/path/to/scans ./run.sh run
```

The code expects PLY files at these names (see `cloudrunner.cpp:55`, `:58`):

- `data/CL360global.ply` — global reference cloud
- `data/second_new_icp.ply` — local scan to localize

## Native build (Linux only, advanced)

Requires Ubuntu 20.04 or equivalent (PCL ≥ 1.10, Qt5, VTK 7).

```bash
sudo apt install build-essential cmake qtbase5-dev libpcl-dev \
                 libvtk7-qt-dev libjsoncpp-dev libomp-dev
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
./build/cloudrunner
```

### With vcpkg

If you have vcpkg installed, set `VCPKG_ROOT` and CMake will pick up the toolchain automatically:

```bash
export VCPKG_ROOT=/path/to/vcpkg
cmake -B build -S .
cmake --build build
```

Or pass the toolchain explicitly:

```bash
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
```

## Notes on the build environment

- The original thesis was built with vcpkg on Linux against PCL 1.7.1, Qt 5, VTK 6/7. Modern PCL (1.12+) and VTK 9 have breaking API changes (e.g. `QVTKWidget` → `QVTKOpenGLNativeWidget`) — Ubuntu 20.04 in the Dockerfile is the last LTS that ships compatible versions out of the box.
- The Ubuntu 16.04 `vtkproj4` workaround in `CMakeLists.txt:26` is harmless on newer systems and is left in place to match the as-submitted thesis build.