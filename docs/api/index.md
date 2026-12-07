# C++ API

Generated from the headers in `include/sorosimpp/`. Headers that say "Internal" are not
listed. `#include "sorosimpp/sorosimpp.hpp"` includes the simulation, the algorithms and the
loader.

| Page | |
|---|---|
| [Simulation](simulation.md) | the `Simulation` class, `step()`, `rollout()`, options |
| [Algorithms](algorithms.md) | kinematics, dynamics, equilibrium, energy, contact results |
| [Model](model.md) | `Link`, `Rod`, actuators, `Linkage`, `LinkageData`, collision model |
| [Files](files.md) | robot and world loader, packages, meshes |
| [Math](math.md) | SE(3) operations |

```{toctree}
:hidden:

simulation
algorithms
model
files
math
```
