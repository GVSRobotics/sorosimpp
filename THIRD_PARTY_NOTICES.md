# Third-party notices

SoRoSim++ is released under the BSD 3-Clause License ([LICENSE](LICENSE)). The libraries and
robot models below keep their own licenses.

## Libraries

Not part of this repository: found on the system, installed by vcpkg, or downloaded at
configure time. The Python wheels contain compiled copies of Coal, Boost, Assimp (with the
libraries it uses: zlib, minizip, pugixml, poly2tri, kubazip and others) and Qhull.

| Library | License | Copyright | Used for |
|---|---|---|---|
| [Coal](https://github.com/coal-library/coal) ([our fork](https://github.com/GVSRobotics/coal)) | BSD 3-Clause | 2008-2014 Willow Garage, Inc.; 2014-2015 Open Source Robotics Foundation; 2014-2023 CNRS; 2018-2025 INRIA | collision detection |
| [Eigen](https://eigen.tuxfamily.org) | MPL 2.0 (some files BSD 3-Clause, Apache 2.0) | the Eigen authors | linear algebra |
| [Boost](https://www.boost.org) | Boost Software License 1.0 | the Boost authors | XML reading; Coal |
| [Assimp](https://github.com/assimp/assimp) | BSD 3-Clause | 2006-2026 assimp team | mesh files |
| [Qhull](http://www.qhull.org) | Qhull license | 1993-2020 C. B. Barber; The Geometry Center | convex hulls in Coal |
| [GLFW](https://www.glfw.org) | zlib/libpng | 2002-2006 Marcus Geelnard; 2006-2019 Camilla Löwy | viewer window |
| [glad](https://github.com/Dav1dde/glad) | MIT; Khronos headers Apache 2.0 | 2013-2021 David Herberth; 2013-2020 The Khronos Group Inc. | viewer OpenGL loader |
| [Dear ImGui](https://github.com/ocornut/imgui) | MIT | 2014-2026 Omar Cornut | viewer panels |
| [nanobind](https://github.com/wjakob/nanobind) | BSD 3-Clause | 2022 Wenzel Jakob | Python bindings |

## Robot models in this repository

| Folder | Origin | License |
|---|---|---|
| `models/robots/a1_description` | Unitree A1, [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (URDF only) | BSD 3-Clause, `LICENSE` in the folder |
| `models/robots/a1_soft` | derived from the Unitree A1 URDF: soft calves | BSD 3-Clause, `LICENSE` in the folder |
| `models/robots/baxter_deformable` | derived from Rethink Robotics' Baxter, [baxter_common](https://github.com/RethinkRobotics/baxter_common): a soft rod between the grippers | BSD 3-Clause, `LICENSE` in the folder |
| `models/robots/fr3_tdcr` | contains the Franka Research 3 arm, expanded from [franka_description](https://github.com/frankaemika/franka_description) (modified: no collision shapes, a tendon-driven rod added) | Apache 2.0 for the arm, `LICENSE` and `NOTICE` in the folder |

All other robots, objects, meshes and worlds in `models/` are part of SoRoSim++.

## Robot packages downloaded on first use

Not part of this repository; listed in `models/robots/packages.xml`.

| Package | Source | License stated there |
|---|---|---|
| `a1_description`, `h1_description` | [unitree_ros](https://github.com/unitreerobotics/unitree_ros) | BSD 3-Clause |
| `baxter_description` | [baxter_common](https://github.com/RethinkRobotics/baxter_common) | BSD 3-Clause |
| `fr3_meshes`, `franka_hand_meshes` | [franka_description](https://github.com/frankaemika/franka_description) | Apache 2.0 |

## Methods

The complementarity contact solver follows the proximal ADMM of Carpentier, Le Lidec and
Montaut (RSS 2024), and the compliant one the irrotational contact fields of Castro, Han and
Masterjohn (T-RO 2025).
