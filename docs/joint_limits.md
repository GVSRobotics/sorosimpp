# Joint Limits

A joint limit `lower <= q <= upper` on a 1-dof revolute (rad) or prismatic (m)
joint is an inequality row, like a contact or a unilateral cable, so a limited
model steps with `Integrator::Imex` (`imex_step`, `algorithms/integrators/ImexStepping`);
`Integrator::ImplicitEuler` throws, and so does the static solve (`solve_equilibrium`).

## Rows

Each limit contributes one row, on its nearer bound at `q_n`, in the form
`J qd_{n+1} <= b` with impulse `<= 0` (`algorithms/constraints/JointLimits`):

| Side | `J` | `b` |
|---|---|---|
| upper, `q <= upper` | `+e_q^T` | `(upper - q_n) / h` |
| lower, `q >= lower` | `-e_q^T` | `(q_n - lower) / h` |

so `q_{n+1} = q_n + h qd_{n+1}` stays within the bound, and a joint that has
passed a bound is returned to it in one step. The rows follow the closure and
length rows in the constraint solve, marked one-sided (`row_one_sided`): NCP
projects their impulse onto `(-inf, 0]`, ICF penalizes `max(e, 0)^2 / (2R)`.
The generalized force on the joint (a torque on a revolute joint), `J^T impulse / h`, is reported in
`data.joint_limit_force`, one entry per limit, zero off the bound; it only ever
pushes `q` back into its range.

**Restitution.** A limit with restitution `e` (`JointLimit::restitution`, in
`[0, 1]`, default 0) rebounds. When the free step would cross the bound
(`v = J qd_free`, the free-step velocity, `h v > gap`),
`b = gap / h - e (v - gap / h)`: `e` times the part of the approach speed that
crosses the bound is reversed (at contact, `gap = 0`, the joint leaves at `e v`).
`e = 0` is a plastic stop: the joint lands on the bound and stays there.

## The gate

Far from every bound a limit adds no row: `joint_limits_near` opens the gate when
some joint is within `ImexStepOptions::joint_limit_margin` (default 0.02 rad or m)
plus `2 h max(|qd_n|, |qd_free|)` of a bound. `imex_step` checks it after the free
velocity, so a joint at rest beside a bound under a sudden torque still gets its
row. A limited model away from its bounds steps exactly like the unlimited model
(IMEX, equality rows solved directly). Once a step has inequality rows, every limit row is present (an inactive
row has a large `b` and carries no impulse).

## Declaring limits

- **Robot file:** the URDF `<limit lower=".." upper=".."/>` of every revolute and
  prismatic joint is enforced, except on motion-controlled joints (their `q` is
  prescribed).
- **World file:** `<joint_limits>false</joint_limits>` in the robot's `<include>` turns
  its limits off.
- **Restitution:** `<joint><hurdf><limit restitution="0.5"/></hurdf>`
  (default 0).
- **C++:** `HurdfOptions::joint_limits = false` turns them off; or `Linkage::add_joint_limit(rod, lower,
  upper, restitution = 0)` on an assembled linkage (a 1-dof Euclidean rigid joint whose `q` is
  unknown; before sizing `LinkageData` and the step workspaces).

## Accuracy

NCP holds a bound to its solver accuracy: about `1e-7` rad at rest, a few
microradians at a hard impact (its proximal regularization). ICF adds its
near-rigid compliance, `R = beta^2/(4 pi^2) w` with `beta = 0.1` for one-sided
rows (a few microradians in `test_joint_limits`).

## Tests

`models/robots/limited_pendulum` is a hybrid double pendulum (two rigid links on
passive revolute joints, shoulder +-0.6 rad and elbow +-0.8 rad, a soft tapered
tip) with joint limits enabled; the tests release it from horizontal.

`test_joint_limits` checks the HURDF setting and its overrides, `add_joint_limit`
validation, implicit Euler rejected, the bound held with NCP and ICF from either
side with a one-sided limit force, the arm resting on its bounds, and that the
gated model steps exactly like the unlimited one.
