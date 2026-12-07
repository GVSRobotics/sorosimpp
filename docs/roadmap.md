# Roadmap

Planned or wanted, in no particular order.

**Integration and joints**

- Rotations on the group (Lie-group integration) for spherical and floating joints, so that
  a body can turn without limit.
- Joint servo: position and velocity targets with gains and an effort limit, implicit in the
  step.
- Rotor inertia (armature) of driven joints.
- Joint friction, effort and velocity limits, mimic joints.

**Contact**

- Derivatives of the step with contact.
- Static equilibrium with contact and joint limits.
- Heightfields.
- Restitution per material.

**Actuation**

- Friction of a tendon at its routing points.
- Nonlinear force-length curves for elastic cables.

**Tools**

- Sensors.
- Batched rollouts of many simulations.
- The viewer draws the shape the simulation computed.
- Import from and export to USD, once its deformable schema is final.

**Speed**

- O(n) forward dynamics.
- Sparse factorization along the tree.
