# Known limitations

**Time integration**

- Both integrators are first order. Results converge linearly with the step; energy and
  the momentum of free bodies drift by an amount proportional to the step.
- IMEX treats velocity-dependent inertial forces and the configuration dependence of
  actuation explicitly. Fast motion needs a small step; a step that is too large diverges
  (`step()` returns false or throws). Stiffness and damping of rods and joints
  are implicit. Fast spin of a thin body can destabilize it.
- Implicit Euler handles equality constraints only. A model with contact, joint limits or
  unilateral actuators steps with IMEX; asking for implicit Euler throws.
- Spherical and floating joints use exponential coordinates, which are singular when the
  rotation reaches 2π. A body that keeps rolling needs its coordinates changed to an
  equivalent rotation; some scenes do it themselves (`apps/scenes/FloatingRechart.hpp`).
- The step is fixed.

**Contact**

- No swept (continuous) collision detection. A fast or thin body can pass through another
  within one step; use a smaller step.
- Collision shapes are convex. A mesh is replaced by its convex hull.
- A rod is covered with rigid convex cells that follow its centreline; the sections do not
  deform in contact.
- Not tested for contact: two shapes of the same body, shapes on joints one edge apart,
  neighbouring cells of one rod, two fixed objects, and pairs disabled in the files.
- At most `ImexStepOptions::max_contacts` contact points per step (default 256); the rest
  are dropped.
- Compliant contact: the friction bound uses the normal force at the start of the step, so
  friction can exceed μN while a contact loads quickly.
- Chaotic contact scenes are not repeatable across builds and compilers.
- Rolling and torsional friction are off by default in the complementarity solver
  (`NcpAdmmOptions::roll_spin_friction`).
- Contact restitution is one number for the whole model, in the complementarity solver only.

**Derivatives**

- Analytical derivatives exist for the inverse dynamics, the forward dynamics (with loop
  closures), the actuation and the static equilibrium. There are no derivatives of a step
  with contact or joint limits.

**Other**

- Static equilibrium: no contact, no unilateral actuators, no joint limits.
- Loop-closure rows must be independent; a redundant closure throws, except in steps with
  inequality rows, whose solvers regularize.
- Routing points of straight actuators are frictionless.
- Not read from URDF: `<limit effort velocity>`, `<dynamics friction>`, textures. `<mimic>`
  and `planar` joints are rejected.
- The viewer computes the drawn shape of a rod with its own rule, so it differs slightly
  from the simulated one.
- Platforms: Windows x64 is the development platform; Linux is built and tested in CI; macOS
  is not verified. Only x86-64 CPUs with AVX2 are targeted on Windows.
