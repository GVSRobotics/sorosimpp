# SoRoSim++ for Python

Simulation of rigid-soft robots: dynamics, contact, cables, joint limits and loop
closures, computed by the SoRoSim++ C++ engine. State vectors are NumPy views of the
engine's memory, and the loops over time steps run in C++ without the GIL.

## Install

```bash
python -m pip install sorosimpp
```

The wheels (Windows and Linux, x86-64, Python 3.10 to 3.13) need a CPU with AVX2 and
FMA (most CPUs since 2013). `pip install 'sorosimpp[gym]'` adds Gymnasium.
`pip uninstall sorosimpp` removes everything.

### From source

You need a C++20 compiler, CMake, and the engine's C++ dependencies (see the
repository's README). From the repository root, in a virtual environment:

```bash
python -m pip install .
```

With vcpkg:

```bash
python -m pip install . --config-settings=cmake.define.CMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
```

The build has the library's Release flags. On Linux it is tuned to the CPU of the
build machine; `--config-settings=cmake.define.SOROSIMPP_PORTABLE=ON` targets any CPU
with AVX2 instead.

## Quickstart

```python
import numpy as np
import sorosimpp as srs

sim = srs.Simulation(srs.models.world_path("cube_drop"))   # a world file
sim.run(1.0)                                               # s
print(sim.time, sim.link_pose("cube")[:3, 3])              # m, world
print(sim.contact_wrench("cube")[3:])                      # N
for name, force in zip(sim.contacts().name_A, sim.contacts().force):
    print(name, force)

arm = srs.Simulation(srs.models.path("cable_arm"))         # a robot file
arm.u[:] = 0.0
arm.u[0] = -0.5                                            # N, < 0 pulls
arm.step(200)
tip = arm.link_pose("segment2", X=0.2)                     # section of a soft link at X (m)

q, qd, u, t = arm.rollout(np.zeros((100, arm.n_inputs)), substeps=10)
```

Units are SI and world axes; twists, wrenches and Jacobian rows are ordered [angular;
linear]. Every function has a docstring with its units and frames, and the package ships
type stubs.

## Sample files

| Function | Returns |
|---|---|
| `srs.models.names()`, `srs.models.path(name)` | the sample robots, and one's file |
| `srs.models.world_names()`, `srs.models.world_path(name)` | the sample worlds, and one's file |

The samples need no download. The scenes of the viewer add controllers and initial
states to some of these worlds; here the worlds start from q = 0.

## Simulation

`srs.Simulation(path, *, package_dirs=[], control={}, poses={}, ...)` loads a robot
(`.urdf`) or a world (`.world`) with the file's settings. `control` sets joints to
`'passive'`, `'motion'` or `'effort'`; `poses` (world) places robots and fixed models.
Robot files also take `base_pose`, `floating_base`, `gravity`, `collision`,
`self_collision` and `joint_limits` (default on).

A URDF finds the `package://` meshes of its own package and of packages next to it, whatever
the package's folder is called when it has a `package.xml`. For packages elsewhere,
`package_dirs` lists the folders that hold them.

A link is named `"robot/link"`, or `"link"` when only one robot has it. `X` (m) selects a
section of a soft link.

**Stepping**

| Method | Meaning |
|---|---|
| `step(n=1)`, `run(T)` | n steps, or T seconds |
| `rollout(u, *, substeps, displacement, velocity, q_out, qd_out, u_out)` | a whole input sequence, one call; returns `(q, qd, u, t)` |
| `reset()`, `set_initial_state(q, qd)` | back to the initial state at time 0; set it |
| `set_state(q, qd)` | set the current state |
| `save_state()`, `load_state(state)` | keep a state and return to it; runs from one saved state are identical |
| `dt`, `integrator`, `formulation` | step (s), `'imex'` or `'implicit'`, `'compliant'` or `'ncp'` contact |

A step that fails raises `RuntimeError` with the engine's message; go back with
`load_state` or `reset`.

**State and commands** (views of the engine's memory)

| Property | Meaning |
|---|---|
| `time` | s |
| `q`, `qd`, `qdd` | generalized coordinates, velocities, accelerations (read-only) |
| `u` | inputs (writable, held): effort (N m, N) or axial force of a cable (N, < 0 pulls); solved inputs are overwritten |
| `displacement_command` | displacement (m, > 0 reels in) of length-controlled actuators (writable) |
| `point_wrenches` | values of the file's point wrenches, 6 each (writable) |
| `set_velocity_command(qd)`, `set_position_command(q)` | drive motion-controlled joints; held until changed or None |

**Model**: `n_dof`, `n_inputs`, `link_names`, `joint_names`, `input_names`,
`geometry_names`, `has_contact`, `coordinates(name)` (the slice of `q` of a joint or soft
link), and `model` (`Linkage`).

**Contact**: `contacts()` gives the points of the last step as arrays: `geometry_A`,
`geometry_B`, `name_A`, `name_B`, `position`, `normal` (from A to B), `force` and `moment`
(on B; A takes the opposite) and `depth`. `contact_wrench(link)` is the net wrench on a
link or fixed model, about the world origin.

**Frames and wrenches**: `link_pose`, `link_velocity` and `link_jacobian` (`link[, X]`;
velocity and Jacobian are in the frame's own axes), `set_external_wrench(link, force,
moment, point)` in world axes, `clear_external_wrench()`.

**Energy and dynamics**: `energy()` (`kinetic`, `gravitational`, `elastic`, `potential`,
`total`), `momentum()`, `mass_matrix(q)`, `gravity_forces(q)`, `inverse_dynamics(qdd, q, qd,
u)`, `forward_dynamics(u, q, qd)`, `actuation_matrix(q)`. Arguments left out are the current
state. They do not change the simulation. Elastic and damping forces are `K q` and `D qd`
with `model.stiffness` and `model.damping`; they are in `forward_dynamics` and not in
`inverse_dynamics`.

**Equilibrium**: `equilibrium(q0, u, displacement, *, method, ...)` returns `converged`,
`status`, `q`, `u` and the residuals, without changing the simulation. The static solve has
no contact (pass `ignore_contact=True` to leave it out), no joint limits and no unilateral
length control: it raises `ValueError` for such models.

```python
r = arm.equilibrium(u=arm.u)
if r.converged:
    arm.set_state(r.q, np.zeros(arm.n_dof))
```

**Threads**: use one `Simulation` per thread. `step`, `run`, `rollout` and `equilibrium`
release the GIL, so several simulations run in parallel; a call on a simulation that is
running in another thread raises `RuntimeError`. Ctrl-C ends a long run.

## Viewer

`srs.Viewer(sim)` opens the viewer of `sorosimulate` on a simulation:

```python
viewer = srs.Viewer(arm)
while viewer.is_open:
    arm.run(1 / 60)
    viewer.update()
```

| Method | Meaning |
|---|---|
| `update()` | draw the current state, once per monitor frame; returns `is_open` |
| `show()` | show the current state until the window is closed |
| `play(q, t)` | play a trajectory of `rollout` in a loop until the window is closed |
| `screenshot(path, panels=False)` | save a PNG |
| `close()` | close the window; `with srs.Viewer(sim) as viewer:` does it too |

One viewer at a time, in the thread that made it. Pulling bodies with the mouse and the
simulation panels are in `sorosimulate` only.

The wheels have the viewer. It needs OpenGL 3.3, and on Linux an X11 display (or XWayland).
A build from source has it when it finds GLFW, glad and Dear ImGui (docking branch). With
vcpkg, install them by adding
`--config-settings=cmake.define.VCPKG_MANIFEST_FEATURES=viewer` to the command in
[From source](#from-source).

## A model alone

For a model without contact, with the state in your hands:

```python
model = srs.load_linkage(srs.models.path("cable_arm"))     # joint_limits=True by default
data = srs.LinkageData(model)                              # q, qd, qdd, u: writable views
Q, Qd, Qdd, U, T = srs.rollout_linkage(model, data, 1e-3, 2.0, np.zeros(model.n_inputs))
```

| Function | Meaning |
|---|---|
| `load_linkage(path, *, joint_limits=True, package_dirs=[])` | the model (`Linkage`) of a robot file; collision shapes are not loaded |
| `rollout_linkage(model, data, dt, T_total, u, ..., integrator='auto')` | integrates under constant inputs; one row per step |
| `rollout_linkage_into(..., q_out, qd_out, qdd_out, u_out, t_out)` | the same into your C-contiguous float64 arrays |
| `linkage_rollout_num_rows(dt, T_total)` | their number of rows |
| `mass_matrix`, `gravity_forces`, `inverse_dynamics`, `forward_dynamics`, `actuation_matrix` | at the state in `data` |

`integrator='auto'` is implicit Euler, or IMEX for a model with joint limits or unilateral
length-controlled actuators, which implicit Euler does not handle. With
`joint_limits=False` such limits are not loaded.

`Linkage` has `dof`, `n_inputs`, `n_links`, `n_rods`, `n_joints`, `n_joint_limits`,
`n_loop_closures`, `stiffness`, `damping`, `gravity` and `dof_partition` (which entries of
`q` and `u` are given and which solved). `srs.lie` has the SE(3) functions: `exp_SE3`,
`log_SE3`, `Adjoint_SE3`, `hat`, ...

## Gymnasium environment

```python
from sorosimpp.gym_env import SoRoSimEnv

env = SoRoSimEnv(srs.models.path("cable_arm"), n_substeps=20, max_steps=500, action_scale=0.5)
obs, info = env.reset()                          # [q; qd]
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

It takes a robot or a world file and drives `env.sim`, a `Simulation`; each `step` is one
C++ call. The action, in [-1, 1], times `action_scale` is `u`. Options: `dt`,
`reward_fn(obs, u)`, `integrator`, the options of `Simulation`, and
`reset(options={"y0": ...})` for an initial [q; qd]. An episode terminates when a step
fails, with the message in `info["error"]`.

## Tests

```bash
python -m pip install pytest gymnasium
python -m pytest python/tests
```

They compare the simulation with physics: free fall, resting contact forces, the energy and
period of a pendulum, Jacobians by finite differences, and check determinism, the views and
the GIL.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `this sorosimpp was built without the viewer` | The build did not find its libraries: see [Viewer](#viewer). |
| `ModuleNotFoundError: sorosimpp._sorosimpp` | Python imports the source folder `python/sorosimpp`; run from another folder, or install the package. |
| `Could NOT find Boost` during the build | CMake does not see your package manager: pass its toolchain file. |
| `TypeError` from a rollout with your buffers | A buffer is not C-contiguous float64. |
| `RuntimeError: ... did not converge` or `non-finite` | A step failed: use a smaller `dt` or smaller inputs. |
| Illegal instruction at import | The CPU has no AVX2, or the module was built for another CPU: build it on this machine. |
