<h1 align="center">SoRoSim++</h1>

<p align="center">
  <b>Fast simulation of rigid-soft robots with the Geometric Variable Strain model</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue.svg" alt="License: BSD-3-Clause"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-blue.svg" alt="C++20">
  <a href="python/README.md"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey.svg" alt="Platforms: Windows, Linux">
</p>

<p align="center">
  <a href="https://gvsrobotics.github.io/sorosimpp/tutorials/">Tutorials</a> &nbsp;·&nbsp;
  <a href="https://gvsrobotics.github.io/sorosimpp/">Documentation</a> &nbsp;·&nbsp;
  <a href="examples">Examples</a> &nbsp;·&nbsp;
  <a href="python/README.md">Python</a> &nbsp;·&nbsp;
  <a href="#authors-and-citation">Citation</a>
</p>

<p align="center">
  <img src="docs/images/hero.gif" width="720" alt="Baxter sweeping a soft rod across a table">
</p>

SoRoSim++ is a C++20 engine for simulating and analyzing rigid-soft robots with the
**Geometric Variable Strain (GVS)** model: each soft link is a Cosserat rod
whose strain is discretized on a chosen basis (Monomial, Legendre, FEM,
Hermite spline), and rigid and soft links combine freely in one robot.

## Features

- **Dynamics** in generalized coordinates, with analytical derivatives
- **Time integration**, implicit and semi-implicit (IMEX), with no allocation per step
- **Constraints**: loop closures, tendons and cables (force or length control), joint limits
- **Contact** between rigid and soft bodies, compliant or rigid, with friction
- **Static equilibrium**
- **Robot files** in URDF, with extensions for soft links ([HURDF](docs/hurdf_spec.md))
- **Interactive viewer** and **Python bindings**

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/images/tdcr_grasp.png" width="100%" alt=""><br><sub>A tendon-driven arm wraps around a bar</sub></td>
    <td align="center" width="50%"><img src="docs/images/gripper_pick_place.png" width="100%" alt=""><br><sub>A hybrid gripper picks and places a box</sub></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/images/a1_soft_trot.png" width="100%" alt=""><br><sub>A quadruped with soft calves trots</sub></td>
    <td align="center" width="50%"><img src="docs/images/plectoneme.png" width="100%" alt=""><br><sub>A twisted rod coils, held by self-contact</sub></td>
  </tr>
</table>

## Example

```cpp
#include "sorosimpp/sorosimpp.hpp"
#include <iostream>

int main()
{
    sorosimpp::Simulation sim("models/robots/cable_arm/cable_arm.urdf"); // three soft segments, nine tendons
    sim.inputs().inputs = [](double t, sorosimpp::GeneralizedData& d) { d.u(0) = -20.0 * t; }; // N, negative pulls
    sim.run(2.0);
    std::cout << sim.link_pose("segment2", 0.5) << "\n"; // the arm's tip
}
```

More in [examples/](examples) and the [tutorials](docs/tutorials/index.md).

## Documentation

| | |
|---|---|
| [Tutorials](docs/tutorials/index.md) | first simulation, your own robot, C++, Python |
| [Conventions](docs/conventions.md) | frames, units, strain order, signs |
| [HURDF specification](docs/hurdf_spec.md) | every element of robot and world files |
| [Theory and algorithms](docs/theory.md) | the equations and the functions that evaluate them |
| [Known limitations](docs/limitations.md) | |
| [All pages](docs/index.md) | |

## Supported platforms

| Platform | Engine and tests | Viewer |
|---|---|---|
| Windows x64 (Visual Studio 2022 or newer) | tested | tested |
| Ubuntu x86-64 (GCC) | built and tested in CI | tested |
| macOS (Apple silicon) | tested |  tested |

## Build

Options, compiler flags and the tests are in [Getting started](docs/getting-started.md).

<!-- build-steps-start: docs/getting-started.md includes this part -->

You need a C++20 compiler (Visual Studio 2022 or newer, GCC 11 or newer, or
Clang 14 or newer), CMake 3.22 or newer, and git. CMake downloads and builds
the collision library, [our fork](https://github.com/GVSRobotics/coal) of Coal,
pinned to one commit. The other libraries are Eigen3, Boost, Qhull and Assimp, and for
the viewer GLFW, glad and Dear ImGui (docking branch).

```bash
git clone https://github.com/GVSRobotics/sorosimpp.git
cd sorosimpp
```

Every way below puts the programs in `build/Release`.

### Windows

[vcpkg](https://vcpkg.io), Microsoft's C++ package manager, provides the
libraries: the first `cmake --preset` builds the versions pinned in
`vcpkg.json`, which takes a while once.

1. Install Visual Studio 2022 or newer (or its Build Tools) with "Desktop
   development with C++", and vcpkg:
   ```bat
   git clone https://github.com/microsoft/vcpkg C:\vcpkg
   C:\vcpkg\bootstrap-vcpkg.bat
   ```
2. Open **x64 Native Tools Command Prompt for VS** from the Start menu, go to
   the repository folder, and build:
   ```bat
   set VCPKG_ROOT=C:\vcpkg
   cmake --preset windows
   cmake --build --preset windows
   ```
   The preset `windows` uses Ninja. In any other terminal use `windows-vs`
   instead, which builds with MSBuild (slower). VS Code and Visual Studio offer
   both presets.

### Ubuntu

Without the viewer, the distribution's packages are enough:

```bash
sudo apt-get install cmake ninja-build g++ git libeigen3-dev libboost-all-dev libqhull-dev libassimp-dev
cmake --preset default
cmake --build --preset default
```

With the viewer, vcpkg provides the libraries:

```bash
sudo apt-get install cmake ninja-build g++ git curl zip unzip tar pkg-config \
     xorg-dev libxinerama-dev libxcursor-dev libglu1-mesa-dev \
     autoconf autoconf-archive automake libtool bison flex gperf
git clone https://github.com/microsoft/vcpkg ~/vcpkg && ~/vcpkg/bootstrap-vcpkg.sh
export VCPKG_ROOT=~/vcpkg
cmake --preset vcpkg
cmake --build --preset vcpkg
```

### macOS

```bash
brew install cmake ninja eigen boost qhull assimp
cmake --preset default
cmake --build --preset default
```

For the viewer, use vcpkg as on Ubuntu.

<!-- build-steps-end -->

## Run

`sorosimulate` opens a scene, a robot file or a world file and steps its physics live:

```bash
./build/Release/sorosimulate --list                   # the scenes
./build/Release/sorosimulate tdcr_grasp               # a tendon-driven arm wraps around a bar
./build/Release/sorosimulate my_robot.urdf --floor    # a robot file, on a floor
./build/Release/sorosimulate parallel_platform --headless  # no window, timing table
```

Keys: Space run/pause, Right step, Backspace reset, `-`/`=` slower/faster, `R` record,
F1 help. Robots with large meshes (Unitree A1 and H1, Baxter) download
on first use, after a prompt; this needs git.

## Use as a library

Install it (`cmake --install build --config Release --prefix <install folder>`), and in
another CMake project, with `<install folder>` on `CMAKE_PREFIX_PATH`:

```cmake
find_package(sorosimpp 0.1 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE sorosimpp::sorosimpp)
```

On Windows, Coal and its dependencies are DLLs: put `<install folder>\bin`
and vcpkg's `x64-windows\bin` (in `build\vcpkg_installed`) on `PATH`, or copy
the DLLs next to your program. Your project must also find Eigen, and Boost for
Coal. Your program inherits the instruction-set flag (`-march=native` or
`/arch:AVX2`), because Eigen's memory layout depends on it, and no other
compiler flag. [Tutorial 3](docs/tutorials/03_control_contact.md) is a complete project.

## Python

```bash
python -m pip install .
```

See [python/README.md](python/README.md).

## Authors and citation

Anup Teejo Mathew, Anees Peringal, Daniele Caradonna, Fathinah Asma Izzati, Mohammed
Tarnini and Federico Renda.

If you use SoRoSim++ in research, please cite the software ([CITATION.cff](CITATION.cff))
and the papers:

- A. T. Mathew, D. Feliu-Talegon, A. Y. Alkayas, F. Boyer, F. Renda,
  "Reduced order modeling of hybrid soft-rigid robots using global, local,
  and state-dependent strain parameterization", *The International Journal
  of Robotics Research* 44(1):129–154, 2025.
  [doi:10.1177/02783649241262333](https://doi.org/10.1177/02783649241262333)
- A. T. Mathew, F. Boyer, V. Lebastard, F. Renda, "Analytical derivatives
  of strain-based dynamic model for hybrid soft-rigid robots", *The
  International Journal of Robotics Research* 45(1):128–158, 2026.
  [doi:10.1177/02783649251346209](https://doi.org/10.1177/02783649251346209)
- A. T. Mathew, A. Peringal, D. Caradonna, F. A. Izzati, V. Lebastard,
  F. Boyer, F. Renda, "Contact mechanics of highly deformable and dynamic
  robots via strain-based modeling", arXiv preprint arXiv:2612.15202, 2026.
  [arXiv:2612.15202](https://arxiv.org/abs/2612.15202)
  
<details>
<summary>BibTeX</summary>

```bibtex
@article{mathew2025reduced,
  author  = {Mathew, Anup Teejo and Feliu-Talegon, Daniel and Alkayas, Abdulaziz Y. and Boyer, Frederic and Renda, Federico},
  title   = {Reduced order modeling of hybrid soft-rigid robots using global, local, and state-dependent strain parameterization},
  journal = {The International Journal of Robotics Research},
  volume  = {44},
  number  = {1},
  pages   = {129--154},
  year    = {2025},
  doi     = {10.1177/02783649241262333}
}

@article{mathew2026analytical,
  author  = {Mathew, Anup Teejo and Boyer, Frederic and Lebastard, Vincent and Renda, Federico},
  title   = {Analytical derivatives of strain-based dynamic model for hybrid soft-rigid robots},
  journal = {The International Journal of Robotics Research},
  volume  = {45},
  number  = {1},
  pages   = {128--158},
  year    = {2026},
  doi     = {10.1177/02783649251346209}
}

@misc{mathew2026contact,
  author        = {Mathew, Anup Teejo and Peringal, Anees and Caradonna, Daniele and Izzati, Fathinah Asma and Lebastard, Vincent and Boyer, Frederic and Renda, Federico},
  title         = {Contact Mechanics of Highly Deformable and Dynamic Robots via Strain-Based Modeling},
  year          = {2026},
  eprint        = {2612.15202},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2612.15202},
  url           = {https://arxiv.org/abs/2612.15202}
}
```

</details>

## License

BSD 3-Clause; see [LICENSE](LICENSE). Libraries and third-party robot models keep their
own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).
