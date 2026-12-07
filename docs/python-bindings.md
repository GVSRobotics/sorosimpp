# Python Bindings

The package `sorosimpp` ([nanobind](https://github.com/wjakob/nanobind) module
`_sorosimpp`) exposes the engine to Python. Its first rule is to keep the C++ engine's
efficiency: it is built on the static `sorosimpp` library and does not change the C++ hot
path.

```{note}
This page is a design summary. The API, the Gymnasium environment and troubleshooting are
in **`python/README.md`**; every function has a docstring with units and frames.
```

## Two levels

**`Simulation`** wraps the C++ `Simulation`: one object that loads a robot or world file
and steps it with the file's settings, contact included.

```python
import numpy as np
import sorosimpp as srs

sim = srs.Simulation(srs.models.world_path("cube_drop"))
sim.run(1.0)
print(sim.contact_wrench("cube")[3:])                  # N
q, qd, u, t = sim.rollout(np.zeros((100, sim.n_inputs)), substeps=10)
```

**`Linkage` and `LinkageData`** are a model and its state, without contact:
`rollout_linkage` / `rollout_linkage_into` integrate a trajectory under constant inputs.
They use implicit Euler, or IMEX when the model has joint limits or unilateral
length-controlled actuators, which implicit Euler does not handle
(`integrator="auto"`).

```python
model = srs.load_linkage("models/robots/cable_arm/cable_arm.urdf")
data = srs.LinkageData(model)            # q, qd, qdd, u: views of the state
Q, Qd, Qdd, U, T = srs.rollout_linkage(model, data, 1e-3, 2.0, np.zeros(model.n_inputs))
```

## Design rules

1. **Loops run in C++.** `step(n)`, `run`, `rollout` and `rollout_linkage*` cross the
   language boundary once. In place of callbacks, inputs and commands are held vectors
   (`u`, `displacement_command`, `set_velocity_command`, `set_position_command`) or input
   sequences (`rollout`).
2. **Zero copy.** `q`, `qd`, `u` and the other state vectors are NumPy views of the
   engine's memory; the rollouts fill C-contiguous `float64` arrays in place, and refuse
   arrays they would have to copy.
3. **Alignment.** Types with fixed-size Eigen members live on the C++ heap and are never
   copied by the bindings.
4. **The GIL is released** in every integration loop and in the static solve. A
   `Simulation` is for one thread: a call while another thread runs it raises
   `RuntimeError`.
5. **The same build flags** as the library, so the glue inlines against it.

The functions that compute at another state (`mass_matrix`, `forward_dynamics`,
`equilibrium`, ...) use a second workspace: they do not change the simulation. A step that
fails raises `RuntimeError` with the engine's message, a wrong argument `ValueError` or
`TypeError`.

## Install and test

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install .
python -m pip install pytest gymnasium
python -m pytest python/tests
```

With vcpkg, add
`--config-settings=cmake.define.CMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake`
to the install. The build uses `-march=native` on Linux: rebuild it on a different CPU, or
set `SOROSIMPP_PORTABLE=ON`.

## Gymnasium environment

`SoRoSimEnv` drives a `Simulation` of a robot or world file; its `step()` is one C++ call
of `n_substeps` engine steps.

```python
from sorosimpp.gym_env import SoRoSimEnv

env = SoRoSimEnv(srs.models.path("cable_arm"), n_substeps=20, max_steps=500, action_scale=0.5)
obs, info = env.reset()                          # [q; qd]
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Where the code lives

| Piece | File |
|---|---|
| Module, `Linkage`, dynamics functions, `lie` | `bindings/bindings.cpp` |
| `Simulation` | `bindings/SimulationBindings.cpp` |
| Model-level rollout | `bindings/LinkageRollout.hpp`, `bindings/LinkageRollout.cpp` |
| Python package, samples, Gymnasium environment | `python/sorosimpp/` |
| Wheel build, samples and type stubs | `python/CMakeLists.txt`, `pyproject.toml` |
| Tests | `python/tests/`, `python/verify_linkage_rollout.py` |

The bindings do not modify hot-path code under `src/` and `include/`; see
[Architecture → Performance conventions](architecture.md#performance-conventions).
