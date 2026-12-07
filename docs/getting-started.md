# Getting started

## Build

```{include} ../README.md
:start-after: "<!-- build-steps-start: docs/getting-started.md includes this part -->"
:end-before: "<!-- build-steps-end -->"
```

### Presets and libraries

The build uses the CMake presets in `CMakePresets.json`:

| Preset | System | Libraries from |
|---|---|---|
| `windows` | Windows, Ninja, in a Visual Studio prompt | vcpkg |
| `windows-vs` | Windows, MSBuild, any terminal | vcpkg |
| `vcpkg` | Linux, macOS | vcpkg |
| `default` | Linux, macOS | the system's packages |

Without presets: `cmake -S . -B build` (plus
`-DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake` with vcpkg), then
`cmake --build build --config Release`.

| Library | Needed for |
|---|---|
| Eigen3 | all linear algebra |
| Boost | reading robot files (`property_tree`); Coal (`serialization`, `filesystem`, `math`, `asio`, `iostreams`) |
| Qhull, Assimp | Coal (convex hulls, mesh files); robot meshes. Assimp is downloaded when it is not installed |
| GLFW, glad, Dear ImGui (docking branch) *(optional)* | the viewer and `sorosimulate`; skipped if absent |
| OpenMP *(optional)* | multithreaded joint kinematics and collision |
| git *(at run time, optional)* | downloading robot packages ([Models](models.md#packages-and-downloads)) |

Coal (collision detection) is downloaded and built by CMake:
[our fork](https://github.com/GVSRobotics/coal) of
[Coal](https://github.com/coal-library/coal), pinned to one commit (`COAL_GIT_TAG` in
`cmake/Dependencies.cmake`). The fork adds the truncated cone and contact derivatives.

## Options

| CMake option | Default | |
|---|---|---|
| `SOROSIMPP_BUILD_APPS` | ON | `simulation`, `sorosimulate` |
| `SOROSIMPP_BUILD_VIEWER` | ON | the OpenGL viewer, when its libraries are found |
| `SOROSIMPP_BUILD_VISUALS` | ON | the mesh loader and robot visuals |
| `SOROSIMPP_BUILD_EXAMPLES` | OFF | the short programs in `examples/` |
| `SOROSIMPP_BUILD_TESTS` | OFF | the tests and the headless scenes (CTest) |
| `SOROSIMPP_BUILD_BENCHMARKS` | OFF | the timing programs in `benchmarks/` |
| `SOROSIMPP_BUILD_PYTHON` | OFF | the Python extension module |
| `SOROSIMPP_INSTALL` | ON | the install rules |
| `SOROSIMPP_PORTABLE` | OFF | target x86-64-v3 (AVX2) instead of this computer's CPU |

The defaults that are ON are OFF when SoRoSim++ is part of another CMake project.

The build type is Release unless set: `-O3 -march=native -ffast-math` with GCC and Clang,
`/O2 /arch:AVX2 /fp:fast` with MSVC, plus `EIGEN_NO_DEBUG`. On Linux and macOS the binaries
are tuned to the machine that built them. Use `RelWithDebInfo` (no fast math with GCC and
Clang) to check derivatives. Only the instruction-set flag is passed on to programs that
link the library: Eigen's memory layout depends on it. Link-time optimization is off: with
MSVC it makes the Eigen kernels much slower (`bench_joints`).

## Programs

All programs are in `build/Release`.

| Program | |
|---|---|
| `sorosimulate` | the viewer: opens a scene, a robot file or a world file and steps it live. `--list` lists the scenes, `--headless` runs without a window, `--help` shows all options |
| `simulation` | `simulation [robot.urdf] [trajectory.csv]`: pulls the first actuator of a robot file, simulates 2 s and writes the trajectory |
| `example_*` | one short program per topic (`examples/`) |

A scene is a world file in `models/worlds/` plus a short builder in `apps/scenes/` for its
controller and initial state; copy one and list it in `apps/scenes/registry.cpp` to add your
own.

## Examples

```bash
cmake --preset default -DSOROSIMPP_BUILD_EXAMPLES=ON    # or windows, windows-vs, vcpkg
cmake --build --preset default
./build/Release/example_equilibrium
```

| Example | |
|---|---|
| `example_forward_kinematics` | pose and Jacobian of a section of a soft link |
| `example_inverse_dynamics` | inverse dynamics, mass matrix, gravity force, forward dynamics |
| `example_equilibrium` | static shape under gravity and a tendon |
| `example_tendon` | tendon forces as a function of time |
| `example_closed_chain` | a four-bar linkage with a prescribed joint motion |
| `example_contact` | a soft rod falls on a floor; contact forces |
| `example_length_control` | a tendon follows a displacement |
| `example_derivatives` | analytical against finite differences |
| `example_simulation_class` | saved states, energy, initial state |
| `example_external_force` | a push on the tip |
| `example_tutorial_robot` | the robot of [tutorial 2](tutorials/02_own_robot.md) |

From Python, `python/examples/equilibrium.py` is the static shape of an arm under a tendon, and
`python/examples/viewer.py` shows it moving ([tutorial 4](tutorials/04_python.md)).

## Tests

```bash
cmake --preset default -DSOROSIMPP_BUILD_TESTS=ON
cmake --build --preset default
ctest --preset default
```

See [Testing](testing.md).

## Next

[Tutorials](tutorials/index.md), [conventions](conventions.md), [models](models.md).
