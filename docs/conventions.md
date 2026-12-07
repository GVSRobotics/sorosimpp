# Conventions

**Units.** SI everywhere: m, kg, s, N, N m, Pa, rad. An actuator's `angle` in a robot file
is in degrees.

**Frames.** Poses are 4 x 4 homogeneous matrices that take coordinates of the frame to the
world. Gravity is `0 0 -9.81` unless set.

**Twists and wrenches** are 6-vectors with the angular part first: twist
`[angular; linear]` (rad/s, m/s), wrench `[moment; force]` (N m, N). Velocities and
Jacobians of joints, links and sections are *body* quantities, in the axes of the frame
itself: `frame_velocity = frame_jacobian * qd`. External wrenches, contact results and the
total momentum are in world axes.

**Rods.** A soft link lies along its local x axis. Its section has y and z axes. X is the
curvilinear abscissa: the coordinate of a section along the rod's reference (undeformed)
axis, which stays attached to that section as the rod stretches. In the
engine (`Rod`, `Link`) X is the normalized abscissa in [0, 1]; in robot files and in
`section_frame`, `RobotInfo::frame` and `Simulation::link_pose`, X is in metres, in [0, L].

**Strain** has six components, in this order:

| Component | Meaning | Unit | Unstrained |
|---|---|---|---|
| `twist` | rotation about x per metre | rad/m | 0 |
| `bend_y` | rotation about y per metre | rad/m | 0 |
| `bend_z` | rotation about z per metre | rad/m | 0 |
| `stretch` | length per metre along x | - | 1 |
| `shear_y`, `shear_z` | displacement along y, z per metre | - | 0 |

The pose along the rod solves g' = g ξ^. The strain is ξ(X) = ξ*(X) + Φ(X) q: the rest
strain plus the basis times the rod's coordinates. The basis is scaled by the length, so
the coordinates of twist and bending are angles (rad).

**Rods and joints.** The model is a tree of `Rod`s: each is a rigid joint or a soft rod. For
the recursion every rod is split into `Joint`s. A `Joint` is either a rigid joint, or the
step along a soft rod from one integration point to the next. A rod with n integration
points (its Gauss points and both ends) gives n − 1 joints. `rod_first_joint` and
`rod_last_joint` map a rod to its joints. The pose, velocity and Jacobian of a joint are those
of its tip frame.

**Coordinates.** `q` stacks the coordinates of all rods; `Linkage::rods[i].q_start` and
`.n_dof` give a rod's part. A revolute joint has an angle, a prismatic one a distance. A
spherical or floating joint has exponential coordinates: 3 rotation components, then (for
floating) 3 translation components, the pose being exp(q^). `qd` and `qdd` are the time
derivatives of `q`.

**Equation of motion.** ID(q, q̇, q̈) = τ, with ID = M q̈ − F and τ = B u − K q − D q̇. Gravity,
applied wrenches, straight-cable forces and loop-closure reactions are in ID.

**Inputs.** `u` stacks the inputs. A driven joint's input is its effort (N m or N). An
actuator's input is the axial force along its path: **u < 0 pulls, u > 0 pushes**. The
displacement of a length-controlled actuator is y = l(0) − l(q): **y > 0 reels in**.

**Loop closures and contacts** have two sides, A and B. A is the reference. The constraint
is B relative to A, expressed in A's frame.

- In a loop closure A is the predecessor, B the successor.
- In a contact A is the geometry with the lower index. The normal points from A towards B,
  and the reported force and moment act on B; A takes the opposite. Penetration is
  positive when the bodies overlap.

**Names.** `"robot/link"` names a link of a world; a bare `"link"` is enough when only one
robot has it.

**Threads.** A `Linkage` and a `CollisionModel` are read-only during simulation and can be
shared. Give every thread its own `LinkageData`, workspaces and `BodyFrame`s.
