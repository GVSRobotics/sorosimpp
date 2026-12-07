# Architecture

## The model

A robot model (`Linkage`) is a tree of rods; a rod is a rigid joint or a soft rod, and is
split into joints for the recursion ([Conventions](conventions.md)). A joint can have several
children. Loop closures are constraints between two joints on top of the tree. A model is
built from a file (`load_robot`, `load_world`) or in C++ (`add_link`, `add_rod`,
`precompute_joints`).

| Object | Holds | Changes while simulating |
|---|---|---|
| `Linkage` | links, rods, joints, actuators, closures, limits | no; may be shared by threads |
| `LinkageData` | state, inputs, and every computed quantity, preallocated | yes; one per thread |
| `CollisionModel`, `CollisionData` | shapes and pairs; their poses and contacts | as above |
| `StepWorkspace` | buffers and warm starts of `step()` | yes |
| `Simulation` | all of these for one file, with its settings | yes |

## Folders

`include/sorosimpp/` and `src/` have the same folders.

| Folder | |
|---|---|
| `math/` | independent of robots: `LieBrary` (SE(3) operations and derivatives), `GaussLegendre`, `StrainBasis`, `ImplicitEulerDAE` (Newton solver of an implicit-Euler step) |
| `robot/` | the model: `Link` (geometry, material), `RoutedActuator`, `StraightActuator`, `Joint` (kinematics of one step), `Rod`, `Linkage`, `LinkageData`, `CollisionModel`, `ContactMaterial` |
| `parsing/` | files: `HurdfLoader`, `PackageMap` (`package://` and downloads), `MeshLoader` |
| `algorithms/kinematics/` | `ForwardPass`, `BodyFrame` |
| `algorithms/mechanics/` | `InverseDynamics`, `ForwardDynamics`, `Actuation`, `Energy`, `EquilibriumSolver`, and the passes and residuals under them |
| `algorithms/constraints/` | `LoopClosure`, `JointLimits` |
| `algorithms/contact/` | `CollisionKinematics`, `ConstraintSolver` (ICF and NCP) |
| `algorithms/integrators/` | `TimeStepping` (`step`, `rollout`), `ImexStepping`, `ImplicitStepping` |
| `Simulation.hpp` | the `Simulation` class; `sorosimpp.hpp` includes everything above |
| `viz/` | the viewer, not used by the engine |

Files that begin with "Internal" are not part of the public API.

## One dynamics evaluation

```
inverse_dynamics_forward*    poses, velocities, accelerations, Jacobians; parent before child
   |
applied wrenches             point and external wrenches, straight cables, closure reactions
   |
inverse_dynamics_backward*   ID = M(q) qdd - F(q, qd), its derivatives and M; child before parent
   |
compute_tau*                 tau = B(q) u - K q - D qd and its derivatives
```

`inverse_dynamics`, `mass_matrix` and `forward_dynamics` run these in order.

## One step

`step()` advances one fixed dt; `rollout()` repeats it and records a `Trajectory`.

- `Integrator::ImplicitEuler`: Newton on R = ID − τ with the equality constraints (closures,
  bilateral length control, motion control).
- `Integrator::Imex`: one symmetric solve for the free velocity; then the constraint rows
  [closures | bilateral cables | joint limits | unilateral cables | contacts], directly when
  all are equalities, with the ICF or NCP solver otherwise.

A motion-controlled joint has a known q and a solved effort; every other coordinate is
solved (`Linkage::dof_partition`).

## Performance conventions

- No allocation per step: buffers are members of `LinkageData` and the workspaces, sized
  once. Products write into them with `.noalias()`; avoid chained products of dynamic
  matrices, which create hidden temporaries. `test_no_malloc` checks it.
- A class with fixed-size Eigen members declares `EIGEN_MAKE_ALIGNED_OPERATOR_NEW`; a
  `std::vector` of such objects uses `Eigen::aligned_allocator`.
- Headers have no `using namespace`; the Eigen names come from `math/types.hpp`.
