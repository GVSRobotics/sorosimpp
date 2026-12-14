# Underwater dynamics

Fully submerged circular rigid links and soft rods can include buoyancy, quadratic
translational drag and transverse added inertia. Fluid is stationary, unbounded, and
has constant density. The feature is off by default (`Linkage::fluid_density = 0`).
There is no free surface, partial immersion, current, lift, or interaction between wakes.

## C++ configuration

Set coefficients on each `Link` before assembling the model or constructing its `Rod`:

```cpp
link.hydrodynamics.enabled = true;
link.hydrodynamics.added_mass = Vector3d(0.0, 0.6, 0.6);
link.hydrodynamics.drag = Vector3d(0.0, 1.1, 1.1);
// Assemble links and rods as usual.
model.fluid_density = 1000.0; // kg/m^3
model.precompute_joints();
```

These coefficient values are defaults, not universal calibrated values. Coefficients
are dimensionless and ordered in local x, y, z; x is the longitudinal axis.
Set `link.hydrodynamics.enabled = false` to exclude a link. Active fluid geometry must
be circular, including tapered circular sections; other shapes must be excluded.
Structural section tensors and explicitly supplied rigid inertia remain independent
of displaced geometry. A density of zero skips fluid geometry validation.

For an already assembled model, set `model.fluid_density` and call
`model.precompute_hydrodynamics()`. This rebuilds only fluid caches and preserves
joint indices and data sizes. Soft-link coefficient changes go on
`model.rods[i].rod.link.hydrodynamics`; attached rigid-link changes go on
`model.links[model.link_index[instance]].hydrodynamics`. Call the same method after
changing either. To disable everything, set density to zero and rebuild the caches.
Keep the model fixed during simulation, with separate `LinkageData` per thread.
This initial API is C++; robot/world file syntax and Python configuration are unchanged.

## Force model

For a section of radius r and area A, the displaced mass per unit reference length
is rho A and the added inertia is diag(0,0,0,rho A Cax,rho A Cay,rho A Caz).
Buoyancy is opposite gravity with magnitude rho A |g| per unit length.
The local drag force density is -D |v| v, with
D = rho r diag(pi Cdx/2, Cdy, Cdz), and v the section's linear body velocity.
There is no direct rotational drag; forces at offset samples generate moments.
The section geometry uses reference dimensions when a soft rod stretches.

Soft loads use the rod's existing physical quadrature weights exactly once.
Rigid geometry is integrated along its local x axis, retaining offsets from the
joint frame independently of the structural centre of mass. Added inertia is
transformed and assembled separately from structural inertia. Both contribute to
acceleration and coadjoint velocity terms; only structural mass contributes to weight.
This is a local added-inertia approximation, not a resolved fluid or wake solution.

All inverse-dynamics, mass, forward-dynamics, static and derivative tiers include the
fluid contributions through their shared backward recursion. Implicit Euler receives
analytic position and velocity derivatives, including the zero-speed limit of drag.
IMEX evaluates drag explicitly, so sufficiently strong drag may require smaller steps.
Kinetic energy includes added inertia; gravitational potential includes buoyancy.
`gravity_forces` includes enabled buoyancy in the hydrostatic holding force.
`compute_momentum` continues to report structural-body momentum only.

`test_hydrodynamics` checks rigid and soft bodies, neutral buoyancy, derivative finite
differences, mass-path consistency, dissipative drag, forward dynamics, disabling the
feature, invalid density and allocation-free evaluations when Eigen checks are enabled.

## Examples

See [Underwater examples](underwater_examples.md) for the Trident swimmer,
rise/float/sink scene, timing/refinement runner, and browser replay.
Set `link.hydrodynamics.buoyancy = false` before assembly to isolate drag and
added inertia without the hydrostatic force. Rebuild fluid caches after changing it.
