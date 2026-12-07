# Length-Controlled Actuators

A length-controlled actuator follows a commanded cable displacement

`y_i = l_i(q0) - l_i(q) = y_cmd,i(t)`,   `q0 = 0` the reference configuration

(`y > 0` reels the cable in) instead of a given input `u_i`; the input becomes
an unknown, solved with the motion. The solvers work with the equivalent target
length `l_cmd = l(q0) - y_cmd`. Both routed cables (`robot/RoutedActuator`, on a `Rod`) and active
straight-line cables (`robot/StraightActuator`) support it.

Because the actuation force is `B(q) u` with `B = (dl/dq)^T`, a length
command is a holonomic constraint with Jacobian row `B_i^T` and multiplier
`u_i`: structurally a loop closure whose multiplier is the actuator input. The
solvers treat it that way, appending the length rows after the closure rows.

## Modes

`Linkage::line_actuator_control` holds one `LineActuatorControl` per global input:

| Mode | Input sign | Use |
|---|---|---|
| `Force` (default) | given | `u` (the axial force) is a known input |
| `LengthBilateral` | free | pressure- or volume-driven chambers, which can push and pull |
| `LengthUnilateral` | `u <= 0` | tendons: a slack cable releases instead of pushing |

Negative input is tension for routed and straight cables alike. A unilateral
cable satisfies `y >= y_cmd` (i.e. `l <= l_cmd`), `u <= 0` and
`(l_cmd - l) * u = 0`.

Closures and bilateral cables are equalities; contacts, unilateral cables and
joint limits ([Joint Limits](joint_limits.md)) are inequalities. A model with a
unilateral cable steps with `Integrator::Imex` only (`ImplicitEuler` throws):

| Model | `integrator` | Solve |
|---|---|---|
| bilateral cables only | implicit Euler (holonomic rows) or IMEX (velocity rows) | Newton / direct Schur |
| a unilateral cable | IMEX: `imex_step`, free velocity + all rows | `opt.imex.solver.method`: NCP (projection) or ICF (one-sided term) |

The inequality rows need no contact geometry: `imex_step` takes `cm == nullptr`
(in a world: `<formulation>ncp</formulation>` or `compliant`, with or without
`<contact>false</contact>`).
The equality-only functions (`compute_implicit_euler_step`, `compute_imex_step`) and
`solve_equilibrium` reject a unilateral cable with `std::invalid_argument`
rather than solve it as bilateral, which would let a slack cable push.

## Setting it up

In C++, set the mode before constructing `LinkageData` and the step workspaces
(changing a mode rebuilds `Linkage::dof_partition`; size the workspaces again
afterwards):

```cpp
model.set_line_actuator_control(input, LineActuatorControl::LengthUnilateral);
StepOptions opt;
opt.imex.solver.method = ConstraintSolver::NcpAdmm; // unilateral: an inequality row, NCP or ICF
StepWorkspace ws(model, nullptr, opt);       // no contact geometry needed
StepInputs in;
in.displacement_command = [input](double t, VectorXd& y)   // cable displacement, m
{
    y(input) = 0.003 * (1.0 - std::cos(t));
};
```

In a HURDF file, any cable `<actuator>` (routed, or straight on a rod, a joint
or the robot) takes `control="force|length"` (default `force`) and
`unilateral="true|false"` (default `false`, i.e. bilateral). Passive straight
cables have no input and cannot be length-controlled.

Length-controlled inputs are unknowns: `dof_partition.length_inputs` lists
them, and `dof_partition.solved_inputs` holds the coordinate-control multipliers
followed by these inputs.

## Commands

`ActuatorDisplacementFunction` (`StepInputs::displacement_command`) fills a full-input vector of
displacements `y` in metres, indexed like `data.u`; only the
length-controlled entries are read. `TimeStepping::step` evaluates it once, at
the step's end time `t + dt`, as for the other callbacks; the step functions
underneath take the values (`const VectorXd* displacement_command`). `set_displacement_command`
stores the command (`data.actuator_displacement_command`) and the target
`data.actuator_length_command = l(q0) - y_cmd`. A slot without a command keeps its last
one, initially `y = 0`: the actuator holds its reference length. The only check
is `y_cmd < l(q0)` (finite), so that the target length `l_cmd` stays positive;
neither `y_cmd` nor `u` is checked for sign.

The reference lengths `data.actuator_reference_lengths = l(q0)` are computed once per
`LinkageData`, on first use, by `compute_length_reference` (a forward pass at
`q = 0` in a temporary workspace; it allocates, at setup only). For an input
shared by several cables the length is the sum of their lengths, consistent
with the sum of their actuation columns.

After every step, the solved multiplier is written to `data.u`, so
reports and the viewer see the cable tension or pressure.

## Length function

`compute_actuator_lengths(model, data)` (`algorithms/mechanics/Actuation`) fills
`data.actuator_lengths` after a forward pass at the same `q`:

- **Routed cables** (`Rod::actuator_lengths`): the integral along the rod of the
  deformed cable tangent's norm, `|omega x dc + v + dcp|`, at the rod's
  quadrature points with its length-scaled weights and the full reference
  strain.
- **Straight cables**: the station geometry of the straight-actuator sweep.

Nothing is evaluated twice per step. The routed-cable `B` loop already forms
each Gauss point's strain and every cable's tangent norm, so it accumulates the
lengths in the same pass (`RodData::routed_actuator_lengths`); `compute_actuator_lengths` reuses
them while `q` is unchanged, and evaluates them itself otherwise. The
straight-cable geometry is computed once per forward pass
(`LinkageData::pose_stamp`) and shared by the cable wrenches, the actuation
columns and the lengths.

Either way `dl/dq = B^T`, checked by finite differences in
`test_length_actuator`. The force derivatives `d(B u)/dq` stay in their
existing paths: routed cables in the actuation Jacobian (`tau_a`), straight
cables in the applied-wrench Jacobian (`ID`).

## Implicit Euler

`compute_dynamics_residual(Jacobians)` appends one row `l(q) - l_cmd = 0` per
length-controlled input after the closure rows, with `dR/dq = B^T`. The
input's column `dR/du = -B` and the `d(B u)/dq` term of the dynamics rows come
from the existing actuation and applied-wrench Jacobians, evaluated at the
current Newton iterate of `u`. The Newton unknowns are the free velocities,
the coordinate-control inputs, the length-controlled inputs and the closure
multipliers: one Newton solve per step, as for a loop closure. Lengths track
the command to Newton tolerance.

## IMEX, equality rows only

`imex_equality_rows` stacks the drift-free velocity row

`B(q_n)^T qd_{n+1} = (l_cmd - l(q_n)) / h`

after the closure rows and solves it on the existing SPD factor through its
Schur complement. The predictor excludes last step's length-controlled inputs
(the constraint solve supplies those forces). The input is recovered as
`u = impulse / h`, including its contribution on prescribed dof.

## IMEX, with inequality rows

The free velocity of `imex_step` leaves the length rows out; they enter the
simultaneous solve of all rows (bilateral cables after the closures, unilateral
cables after the joint limits) with the same velocity row:

- **NCP-ADMM**: bilateral rows are unbounded, like closure rows; unilateral
  impulses are projected onto `(-inf, 0]`, and their feasibility and
  complementarity are part of the convergence test.
- **ICF**: the near-rigid regularization `R = beta^2/(4 pi^2) w`, with cost
  `e^2 / (2R)` for a bilateral row (`beta = 1`) and the one-sided, convex
  `max(e, 0)^2 / (2R)` for a unilateral one (`beta = 0.1`, stiffer), where `e = B(q_n)^T qd_{n+1} - (l_cmd - l(q_n)) / h`. The
  gradient, the active Hessian and the exact line search include the one-sided
  term.

## Accuracy and limits

- Implicit Euler tracks the length to Newton tolerance.
- IMEX and NCP satisfy the frozen velocity row exactly; a nonlinear cable path
  leaves a local second-order position error, corrected by the next step's
  row (no separate position projection).
- ICF adds the compliance error of its near-rigid regularization.
- The active rows must be independent. Two antagonistic cables on a rod with no
  axial stretch have nearly dependent rows (`l_A + l_B` is almost constant
  in planar bending), so commanding both taut at once makes the solve
  singular; pay one out while the other is reeled in, or keep the stretch mode.
  Infeasible commands can also fail the solve.

## Static equilibrium

`solve_equilibrium(model, data, workspace, options, &y)` holds the given
full-input displacement vector fixed and solves the static force balance with the
same bilateral length rows and unknown inputs, together with known coordinates
and loop closures (damped Newton and dogleg alike). Without a displacement vector the
stored command is kept (initially 0, the reference length). Like the rest of
the static residual, it does not include contact.

The viewer's equilibrium action and `sorosimulate <scene> --equilibrium`
hold the scene's known coordinates and cable displacement command.

## Tests

`test_length_actuator` checks `dl/dq = B^T` for both cable types, the residual
Jacobians by finite differences, HURDF parsing, length tracking with implicit
Euler, IMEX, NCP and ICF (unilateral: NCP and ICF), unilateral release and
bilateral sign changes, the
holding input against the same pose driven by that input, mixed
closure/coordinate/length constraints, the static solve, and that implicit
Euler, IMEX and the static solve reject unilateral cables (and joint limits, see [Joint Limits](joint_limits.md)).
