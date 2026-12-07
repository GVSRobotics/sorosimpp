# Testing

Every `test_*` program is a self-contained check with a pass/fail exit code. Most
compare with finite differences, closed forms or the reference MATLAB
implementation. No test framework is needed.

## What "correct" means here

- **Numerical agreement with the MATLAB reference** ([SoRoSim](https://github.com/GVSRobotics/SoRoSim))
  for a term it has.
- **Finite-difference agreement** for every derivative, with `tests/fd_harness.hpp`.
- Default tolerance is roughly **1e-6 to 1e-9**, loosened near the
  small-`theta` truncation band used by the tangent-operator series (`LieBrary`).
  Sub-1e-12 differences attributable to `-ffast-math` floating-point
  reordering are expected and are **not** a regression.
- Analytical-derivative validation builds should use `RelWithDebInfo`
  (`-O3 -march=native`, **no** `-ffast-math`) rather than `Release`, since
  `-ffast-math`'s reordering/contraction can eat into the FD margins those
  checks rely on.

## Running the suite

Each test is its own executable, registered with CTest. Build everything and
run the suite:

```bash
cmake --preset default -DSOROSIMPP_BUILD_TESTS=ON   # see getting-started.md for the presets
cmake --build build --config Release
ctest --test-dir build -C Release -j 4          # -R <name> for one test, -L scene for the scenes
```

With the viewer, the scenes that need no download are tests too
(`scene_<name>`: `sorosimulate <name> --headless`); a failed step or a constraint solve
that does not converge fails them. Timings are in `benchmarks/`
(`-DSOROSIMPP_BUILD_BENCHMARKS=ON`), not in the tests.

## Test-by-test reference

### `math/` checks

| Test | Checks |
|---|---|
| `test_gauss_legendre` | The Gauss-Legendre rule: closed forms for n = 1..5, exactness up to degree 2n - 1 for n = 1..200, symmetry, end points |
| `test_adjoint_product` | `adjoint_product`/`coadjoint_product`/`coadjointbar_product` against the corresponding dense `adjoint_se3(v)*M` etc. multiplications |
| `test_strain_basis` | `StrainBasis::evaluate` for every `BasisType` |

### `robot/` checks

| Test | Checks |
|---|---|
| `test_link` | `Link`/`Geometry`/`MaterialProperties` validation and derived section properties |
| `test_inertia_tensor` | `rigid_inertia()` — a rigid link's auto-derived spatial inertia `M`/`g_inertia` |
| `test_cs_tensors` | `SectionTensors` — a soft link's per-cross-section `Mbar`/`Sigma`/`Upsilon` |
| `test_routed_actuators` | `RoutedActuator` path/tangent evaluation for `Constant`/`Helicoidal`/`Custom` routings |
| `test_joints` | `Joint`'s Magnus/Zanna kinematics and Jacobian overloads, cross-checked against reference calls and finite differences |
| `test_linkage` | `Linkage` assembly (`add_link`/`add_rod`/`precompute_joints`) on a hand-built branched manipulator, including derived inertia, `K`/`D`, and the known/unknown DAE split |
| `test_hurdf_loader` | `load_robot`/`load_world`: a HURDF soft manipulator against the same robot built by hand, actuation extensions, every joint type's frames and inertia placement (against an independent URDF composition and a finite difference of the potential energy), a `package://` STL collision mesh, world files (robots, environment, disabled pairs, `<joint_control>`, `<physics>`, pose and control overrides), and rejections |
| `test_mesh_loader` | Mesh files of several formats |
| `test_collision_model`, `test_straight_actuator`, `test_urdf_loop_closure` | Collision shapes, pairs and poses; straight cables and their Jacobians; `<loop>` closures |

### `algorithms/` checks

| Test | Checks |
|---|---|
| `test_idforwardpass` | `inverse_dynamics_forward`/`inverse_dynamics_forward_jacobian` on the demo `Linkage` |
| `test_idforwardpass_multithreading` | The OpenMP-parallel `inverse_dynamics_forward_jacobian` against its sequential result, and that it allocates nothing |
| `test_idbackwardpass` | `inverse_dynamics_backward`/`inverse_dynamics_backward_jacobian`, including the analytical Jacobian recursion (`dID_dq`/`dqd`/`dqdd`), cross-checked against finite differences |
| `test_solve_dynamics` | `rollout()` with implicit Euler (and its chord variant) end-to-end on the demo `Linkage` |
| `test_linkage_derivatives` | Finite-difference validation of `Rod::actuation_jacobian` and `algorithms/mechanics/ForwardDynamics`'s `Fx`/`Fu` Jacobians, via the shared `tests/fd_harness.hpp`. Build in `RelWithDebInfo` |
| `test_energy`, `test_body_frame`, `test_simulation` | Energy and momentum; frames of links and sections; the `Simulation` class |
| `test_equilibrium`, `test_closed_chain`, `test_parallel_platform`, `test_point_wrench` | Static equilibrium; closed chains; the parallel robot against its reference solution; point wrenches |
| `test_contact_dynamics` | Contact Jacobians, the ICF and NCP solvers against closed forms, contact with motion-controlled joints |
| `test_length_actuator` | Length-controlled cables (see [Length-Controlled Actuators](length_control.md)): `dl/dq = B^T` for routed and straight cables and the length residual Jacobians by finite differences; HURDF `control="length"` parsing; length tracking with implicit Euler, IMEX, NCP and ICF (unilateral: NCP and ICF); unilateral release, bilateral sign changes and the holding input against the same pose driven by that input; mixed closure/coordinate/length constraints; the static solve; rejection of unilateral cables by implicit Euler, IMEX and the static solve |
| `test_joint_limits` | Joint limits (see [Joint Limits](joint_limits.md)): the HURDF setting and its overrides, `Linkage::add_joint_limit` validation, implicit Euler rejected, the bound held with NCP and ICF from either side with a one-sided limit force, the arm resting on its bounds, the rebound with restitution `e = 0, 0.5, 1`, and that far from every bound a limited model steps exactly like the unlimited one |
| `test_no_malloc` | `step()` makes no heap allocation after warm-up (global `operator new` counted) for closures, bilateral and unilateral cables, joint limits, contacts, contacts with motion-controlled joints, and a changing contact count (NCP with Anderson acceleration and the spectral rule), under implicit Euler, IMEX, NCP and ICF |
| `test_serial_soft_robot` | Reproduces the hybrid serial-robot example from Mathew et al. 2025 §5.1.1: 7 motion-controlled revolute joints (index-1 DAE: `q` known, `u` the reaction torque) driving a passive 20-dof soft tip, at two step sizes with and without chord (Jacobian-reuse) steps — see `tests/demo_serial_soft_robot.hpp` for the topology and the actuation profile |

## Adding a new numerical check

Follow the existing pattern rather than introducing a new framework:

1. A `main()` with `assert`/explicit `throw` on failure, returning non-zero
   on any check failing.
2. For a new derivative/Jacobian, cross-check against finite differences
   using `tests/fd_harness.hpp` (see `test_linkage_derivatives.cpp` for the
   idiom).
3. For a term the MATLAB reference has, compare with its output for the same input.
4. Add its name to `SOROSIMPP_TESTS` in `tests/CMakeLists.txt`.
