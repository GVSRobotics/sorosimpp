# HURDF specification

Version 1.0.

HURDF (hybrid URDF) describes robots made of rigid links and soft rods. A robot file is a
URDF: rigid links and joints are plain URDF, and everything else sits in `<hurdf>` and
`<loop>` elements, which URDF tools that skip unknown elements ignore. A world file places
robots among fixed objects; it uses a subset of the SDFormat elements, with a few additions.

HURDF uses OpenUSD physics terms where they exist (for example `youngs_modulus`,
`poissons_ratio` and `density`). Files are not converted to or from USD.

Rules for all files:

- SI units: m, kg, s, N, Pa, rad. An actuator's `angle` is in degrees.
- A pose is `xyz` (m) and `rpy` (roll, pitch, yaw about the fixed x, y, z axes, in rad).
- In the tables, *required* means there is no default.
- Unknown elements inside `<hurdf>`, `<loop>` and world files are errors. Unknown elements
  elsewhere in a robot file (`<transmission>`, `<texture>`, ...) are ignored. Unknown
  attributes are ignored, except in `<contact>`, where they are errors.
- `version="1.0"` may be written on any `<hurdf>` element; another version is an error.
- A filename is relative to the file that names it, `file://<absolute path>`, or
  `package://<package>/<path>`, searched in the list of package folders given by the
  application (`HurdfOptions::package_dirs`, `WorldOptions::package_dirs`), then in the folders
  above the file: a folder of the package's name, or one whose `package.xml` has that name.

The schemas [hurdf.xsd](hurdf.xsd) and [world.xsd](world.xsd) give editors completion, and
`python tools/check_models.py` validates files against them. They check structure and
types; the loader checks the rest (names, ranges that depend on other values). In an
editor that supports it, associate the schema with the file, for example:

```xml
<?xml-model href="../../docs/hurdf.xsd" type="application/xml" schematypens="http://www.w3.org/2001/XMLSchema"?>
```

# Robot file

## `<robot>`

| Child | Count | Meaning |
|---|---|---|
| `<link>` | 1 or more | a rigid or soft body |
| `<joint>` | any | a tree edge; every link but one has exactly one parent |
| `<loop>` | any | a loop closure |
| `<hurdf>` | at most 1 | robot-level additions |

| Attribute | Default | Meaning |
|---|---|---|
| `name` | empty | the robot's name |

The one link without a parent is the root. It must be rigid. The root is fixed in the
world, or on a free joint with 6 dof (`HurdfOptions::floating_base`, or
`<base>floating</base>` in a world).

## `<link>`

A link is rigid unless it has `<hurdf><deformable>`.

| Child | Default | Meaning |
|---|---|---|
| `<inertial>` | none: massless | mass, inertia and centre of mass |
| `<visual>` | none | a shape drawn by the viewer (any number) |
| `<collision>` | none | a shape that takes part in contact (any number) |
| `<hurdf>` | none | `<rigid>` or `<deformable>` |

### `<inertial>`

| Element | Attribute | Unit | Default | Meaning |
|---|---|---|---|---|
| `<origin>` | `xyz`, `rpy` | m, rad | `0 0 0` | centre-of-mass frame in the link frame |
| `<mass>` | `value` | kg | required | mass |
| `<inertia>` | `ixx ixy ixz iyy iyz izz` | kg m² | required | inertia about the centre of mass |

### `<hurdf><rigid>`

In place of `<inertial>`: the inertia of a solid body along the link's x axis, from x = 0
to `length`.

| Element | Attribute | Unit | Default | Meaning |
|---|---|---|---|---|
| `<geometry>` | [cross-section](#cross-section) | m | required | shape |
| `<material>` | `density` | kg/m³ | required | density |

### `<visual>`

| Element | Attribute | Default | Meaning |
|---|---|---|---|
| `<origin>` | `xyz`, `rpy` | `0 0 0` | pose in the link frame |
| `<geometry>` | a [shape](#shapes): box, cylinder, sphere or mesh | required | |
| `<material><color>` | `rgba` | grey | colour, used only when it is written inside the visual |

The visuals of a soft link are ignored; it is drawn from its deformed shape.

### `<collision>`

| Element | Attribute | Default | Meaning |
|---|---|---|---|
| `<origin>` | `xyz`, `rpy` | `0 0 0` | pose in the link frame |
| `<geometry>` | a [shape](#shapes) | required | |
| `<hurdf><contact>` | [contact material](#contact) | the world's | material of this shape |

A soft link has its own [`<collision>`](#rod-collision) inside `<deformable>`; URDF
`<collision>` elements on a soft link are ignored.

### Shapes

| Element | Attributes | Unit | Notes |
|---|---|---|---|
| `<box>` | `size` (x y z) | m | centred |
| `<cylinder>` | `radius`, `length` | m | centred, axis z |
| `<sphere>` | `radius` | m | centred |
| `<mesh>` | `filename`, `scale` (default `1 1 1`) | - | collision: its convex hull; any format Assimp reads |
| `<capsule>` | `radius`, `length` | m | collision only; axis z, length without the caps |
| `<ellipsoid>` | `radii` (x y z) | m | collision only |
| `<cone>` | `radius`, `length` | m | collision only; axis z, apex at +z, centred at mid-height |

The last three are not URDF shapes; other tools may not read them.

### `<contact>`

Any subset; the rest keep the default (the world's `<surface>`, else the values below).

| Attribute | Unit | Default | Meaning |
|---|---|---|---|
| `model` | - | `hunt_crossley` | normal force law: `hunt_crossley` f = k δⁿ (1 − d v), or `kelvin_voigt` f = k δⁿ − c v (δ penetration, v separation speed) |
| `stiffness` | N/mⁿ | 1e4 | k |
| `exponent` | - | 1 | n (1 linear, 1.5 Hertz) |
| `dissipation` | s/m | 0 | d, for `hunt_crossley` |
| `damping` | N s/m | 0 | c, for `kelvin_voigt` |
| `friction` | - | 0.5 | Coulomb friction coefficient |
| `rolling_friction` | m | 0 | rolling resistance |
| `spinning_friction` | m | 0 | torsional friction about the normal |
| `stiction_velocity` | m/s | 1e-4 | sliding speed below which friction is regularized |
| `stiction_angular_velocity` | rad/s | 1e-3 | the same for rolling and spinning |

Two materials in contact combine: friction coefficients by their geometric mean, stiffness
and damping by their harmonic mean, dissipation and stiction speeds by their arithmetic
mean. The stiffness and damping are for the compliant formulation; the complementarity one
is rigid and uses the friction coefficients.

## Cross-section

The attributes of a soft or `<rigid>` link's `<geometry>`.

| Attribute | Unit | Default | Meaning |
|---|---|---|---|
| `length` | m | required | along the local x axis |
| `radius` | m | - | circular section |
| `width`, `height` | m | - | rectangular section: width along y, height along z |
| `radius_tip`, `width_tip`, `height_tip` | m | the base value | tapers linearly to this value at the tip |
| `samples_axial` | - | 20 | points along the rod in the drawing |
| `samples_radial` | - | 16 | points around the rod in the drawing |

Give `radius`, or `width` and `height`.

## `<deformable>`

A soft link: a Cosserat rod along its x axis, from X = 0 at the link frame to X = L at the
tip. A child joint of a soft link sits at its tip.

| Child | Default | Meaning |
|---|---|---|
| `<geometry>` | required | [cross-section](#cross-section) and length |
| `<material>` | required | elastic material |
| `<section>` | none | section tensors in place of the ones from geometry and material |
| `<discretization>` | below | how the strain is discretized |
| `<rest_strain>` | straight | the stress-free shape |
| `<actuation>` | none | actuators along the rod |
| `<collision>` | none: no contact | contact along the rod |
| `<spacer_disks>` | none | rigid rings around the rod |

### `<material>`

| Attribute | Unit | Default | Meaning |
|---|---|---|---|
| `youngs_modulus` | Pa | required, > 0 | E |
| `poissons_ratio` | - | required, in (−1, 0.5] | ν; the shear modulus is G = E / (2 (1 + ν)) |
| `density` | kg/m³ | required, ≥ 0 | ρ |
| `damping` | Pa s | required, ≥ 0 | η, Kelvin-Voigt damping |

Per unit length, in the strain order below, with section area A, polar second moment Ix and
second moments Iy, Iz: inertia ρ (Ix, Iy, Iz, A, A, A), stiffness (G Ix, E Iy, E Iz, E A,
G A, G A), damping η (Ix, 3 Iy, 3 Iz, 3 A, A, A).

### `<section>`

| Child | Unit | Default | Meaning |
|---|---|---|---|
| `<inertia>` | kg m, kg/m | from geometry and material | section inertia |
| `<stiffness>` | N m², N | from geometry and material | section stiffness |
| `<damping>` | N m² s, N s | from geometry and material | section damping |

Each is the element's text: 6 numbers (the diagonal) or 36 (the symmetric matrix, row by
row), constant along the rod, in the order twist, bend_y, bend_z, stretch, shear_y,
shear_z, per unit length.

### `<discretization>`

| Attribute | Default | Meaning |
|---|---|---|
| `method` | `gvs` | the only method |
| `basis` | `legendre` | `legendre`, `monomial` (global polynomials), `fem_linear`, `fem_quadratic`, `fem_cubic`, `hermite` (element-wise) |
| `num_elements` | 1 | number of elements; element-wise bases only |
| `quadrature_points` | see below | Gauss points: over the rod (global bases) or per element |

Without `quadrature_points`: 2 p + 1, at least 2, for the highest order p of a global
basis; 2 (`fem_linear`), 3 (`fem_quadratic`) or 4 (`fem_cubic`, `hermite`) per element.

`<orders>` (child, optional) gives the polynomial order of each strain component. With an
element-wise basis only its sign counts.

| Attribute | Default | Meaning |
|---|---|---|
| `twist` | 2 | order, or −1 to remove the component |
| `bend_y`, `bend_z` | 2 | |
| `stretch` | 0 | |
| `shear_y`, `shear_z` | −1 | |

At least one component must be active.

### `<rest_strain>`

| Attribute | Unit | Default | Meaning |
|---|---|---|---|
| `twist`, `bend_y`, `bend_z` | rad/m | 0 | stress-free twist and curvature about x, y, z |
| `stretch` | - | 1 | 1 = not stretched |
| `shear_y`, `shear_z` | - | 0 | |

Each value is a constant, or a list `c0 c1 c2 ...` of polynomial coefficients in the
normalized abscissa X/L: Σ c_k (X/L)^k. If the element is present, all six are required.

### `<actuation>`

Any number of `<actuator>` elements. Each adds one input: the axial force u (N) along its
path, u < 0 pulls (tendon) and u > 0 pushes (pressure channel). Inputs are numbered as the
tree is assembled; find them by name (`HurdfJoint::u`, `HurdfStraightActuator::u`,
`Linkage::rods[i].input_indices`).

| `type` | Attributes | Unit | Path in the section |
|---|---|---|---|
| `constant` | `radius`; `angle` (default 0) | m, deg | a fixed offset; the angle is from y towards z |
| `linear` | `y0`, `z0`, `y1`, `z1` | m | from (y0, z0) at the base to (y1, z1) at the tip |
| `helicoidal` | `radius`, `pitch`, `handedness` (`left` or `right`); `angle` (default 0) | m, m per turn, -, deg | a helix |
| `straight` | [straight actuator](#straight-actuators), points at `X` (m) | | straight between points |

Every actuator also takes:

| Attribute | Default | Meaning |
|---|---|---|
| `control` | `force` | `force`: u is given. `length`: u is solved so that the actuator follows a commanded displacement y = l(q = 0) − l(q) (m, y > 0 reels in) |
| `unilateral` | `false` | with `control="length"`: u ≤ 0, it only pulls |
| `input` | its own | actuators of the same `input` name, on different links, share one input: a tendon that runs through several soft links |

(rod-collision)=
### `<collision>` of a soft link

Convex cells that cover the rod from end to end, one per collision point.

| Attribute | Default | Meaning |
|---|---|---|
| `points` | `auto` | `auto`: twice the number of computational points, equally spaced; N ≥ 2: N equally spaced points, ends included; `computational`: the computational points (Gauss points and ends); `disks`: the spacer disk centres |

Child `<contact>` (optional): the [contact material](#contact) of the rod.

### `<spacer_disks>`

Rigid rings around a rod with a circular section. They have no mass. With `<collision>`
each is one more collision shape, and every disk must sit on a collision point
(`points="disks"`, or a matching N).

| Attribute | Unit | Default | Meaning |
|---|---|---|---|
| `X` | m | required | centres along the rod, increasing, in [0, L] |
| `thickness` | m | required | along the axis |
| `width` | m | required | outer radius = rod radius at X + width |
| `rgba` | - | light grey | colour |

## `<joint>`

| Attribute | Default | Meaning |
|---|---|---|
| `name` | required | unique among joints and loops |
| `type` | required | `fixed`, `revolute`, `continuous`, `prismatic`, `floating` (6 dof), or `spherical` (3 rotations) |

| Child | Attribute | Unit | Default | Meaning |
|---|---|---|---|---|
| `<parent>` | `link` | - | required | |
| `<child>` | `link` | - | required | |
| `<origin>` | `xyz`, `rpy` | m, rad | `0 0 0` | joint frame in the parent link frame (a soft parent: its tip frame) |
| `<axis>` | `xyz` | - | `1 0 0` | axis in the joint frame, any direction |
| `<limit>` | `lower`, `upper` | rad, m | 0 | limits of a revolute or prismatic joint, enforced when lower < upper and the joint is not motion-controlled |
| `<dynamics>` | `damping` | N m s/rad, N s/m | 0 | viscous damping |
| `<hurdf>` | `control` | - | `passive` | `passive`: no input; `motion`: its motion is prescribed and the effort solved; `effort`: the effort is an input (N m, N) |
| `<hurdf><limit>` | `restitution` | - | 0 | rebound at a limit, in [0, 1] |
| `<hurdf><actuator>` | [straight actuator](#straight-actuators) | | | across the joint |

`spherical` is not a URDF joint type. `<limit effort velocity>` and `<dynamics friction>`
are not used; the loader prints one notice per robot. `<mimic>` and `planar` joints are
errors. A model with joint limits steps with the IMEX integrator only; limits can be turned
off with `HurdfOptions::joint_limits` or a world's `<joint_limits>`. A soft link may hang
from any joint.

## `<loop>`

A loop closure: the successor link constrained relative to the predecessor. A soft link
is taken at its tip.

| Attribute | Default | Meaning |
|---|---|---|
| `name` | required | |
| `type` | required | the motion left free: `fixed` (none), `revolute`/`continuous` (rotation about the axis), `prismatic` (translation along it), `spherical` (3 rotations), `custom` |
| `free` | required with `custom`, else not allowed | `rx ry rz tx ty tz`, 1 = free, in the predecessor frame |

| Child | Attribute | Default | Meaning |
|---|---|---|---|
| `<predecessor>` | `name`; child `<origin>` | required; `0 0 0` | the reference link, and the closure frame on it |
| `<successor>` | `name`; child `<origin>` | required; `0 0 0` | the constrained link, and the closure frame on it |
| `<axis>` | `xyz` | `1 0 0` | along x, y or z of the predecessor closure frame |

The two frames should coincide (in the constrained directions) at the initial state, and
the constraint rows must be independent.

## `<robot><hurdf>`

| Child | Attribute | Default | Meaning |
|---|---|---|---|
| `<zanna>` | `order` | 4 | collocation order of the soft rods, 2 or 4 |
| `<point_wrench>` | `link`, `name`, `frame` (`world` or `local`) | required, empty, `world` | a force and moment applied to a link (a soft link: its tip) at child `<origin>` (default `0 0 0`); the value is set at run time (`LinkageData::point_wrench_values`) |
| `<actuator>` | [straight actuator](#straight-actuators) | | between any links |
| `<disable_collisions>` | `link1`, `link2` | required | no contact between the two links |

## Straight actuators

A cable that is straight between frictionless routing points. `type="straight"` on a soft
link, a movable joint or the robot.

| Attribute | Unit | Default | Meaning |
|---|---|---|---|
| `name` | - | empty | |
| `input` | - | empty: its own | straight actuators of the same `input` name share one input |
| `control`, `unilateral` | - | `force`, `false` | as above |
| `spring_stiffness` | N/m | 0 | a tension-only spring added to the force |
| `rest_length` | m | - | rest length of the spring |
| `prestrain` | - | - | in place of `rest_length`: rest length = (1 − prestrain) × the length at q = 0; below 1 |
| `passive` | - | `false` | robot level only: no input, only the spring |

| Where | `<point>` attributes |
|---|---|
| soft link | `X` (m, increasing, in [0, L]), `xyz` (m, offset in the section frame, default `0 0 0`) |
| joint | `x` = 0 (joint frame, on the parent) and `x` = 1 (child link frame), `xyz` (m) |
| robot | `link` (none: the ground), `X` (m, required for a soft link), `xyz` (m, in the link frame, the section frame or the world) |

The points may be grouped in `<segment>` elements: separate straight pieces on one input.
A cable with a spring has a single segment. A joint with a cable must be movable and not
motion-controlled.

# World file

```xml
<sdf version="1.9">
  <world name="..."> ... </world>
</sdf>
```

## `<world>`

| Child | Count | Default | Meaning |
|---|---|---|---|
| `<gravity>` | at most 1 | `0 0 -9.81` | m/s² |
| `<physics>` | at most 1 | below | simulation settings |
| `<surface>` | at most 1 | the [contact](#contact) defaults | default contact material |
| `<include>` | any | | a robot |
| `<model>` | any | | an object fixed in the world |
| `<joint_control>` | at most 1 | | overrides the robot files |
| `<disable_collisions>` | any | | attributes `a`, `b`: a model name or `robot/link` |

## `<physics>`

The attributes `name` and `type` are not used. The application applies these settings;
`Simulation` and `sorosimulate` do.

| Child | Unit | Default | Meaning |
|---|---|---|---|
| `<max_step_size>` | s | 0.001 | time step |
| `<integrator>` | - | `imex` | `imex` or `implicit` (models without contact, joint limits and unilateral actuators) |
| `<formulation>` | - | `compliant` | contact: `compliant` or `ncp` |
| `<solver>` | - | follows | `icf` for `compliant`, `admm` for `ncp`; give either element |
| `<speculative_margin>` | m | 0.005 | pairs nearer than this get a contact row |
| `<contact_margin>` | m | 0.02 | the shapes' boxes are grown by this in the broadphase |
| `<contact>` | - | `true` | `false`: no contact |
| `<icf><max_iterations>` | - | 20 | |
| `<admm><max_iterations>` | - | 1000 | |
| `<admm><anderson>` | - | off | Anderson acceleration: iterates kept |
| `<admm><tolerance>` | - | 1e-6 | absolute and relative tolerance |
| `<admm><restitution>` | - | 0 | impact law, 0 to 1 |
| `<admm><penetration_correction>` | - | 0.2 | fraction of the penetration removed per step, up to 1 |
| `<admm><rolling_spinning_resistance>` | - | `false` | apply `<rolling>` and `<spinning>` in this solver |
| `<admm><warm_start_penalty>` | - | `true` | start from the last step's penalty |
| `<zanna>` | - | the robots' | collocation order, 2 or 4 |

## `<surface>`

In the world, or in one `<collision>`. The children of `<contact>` are `model`, `stiffness`,
`exponent`, `dissipation`, `damping`; those of `<friction>` are `coefficient`, `rolling`,
`spinning`, `stiction_velocity`, `stiction_angular_velocity`. Units and meaning as in the
[contact](#contact) table. Any subset.

## `<include>`

| Child | Default | Meaning |
|---|---|---|
| `<uri>` | required | the robot file |
| `<name>` | the robot's name | unique in the world |
| `<pose>` | `0 0 0 0 0 0` | x y z roll pitch yaw (m, rad) of the root link |
| `<base>` | `fixed` | `fixed` or `floating` |
| `<self_collide>` | `true` | contacts between the robot's own links |
| `<joint_limits>` | `true` | enforce the joint limits |
| `<mesh_colors>` | `false` | draw meshes in the colours of their file |

## `<model>`

Attribute `name` (required, unique). `<static>true</static>` is required: a moving object
is an `<include>`.

| Element | Child | Default | Meaning |
|---|---|---|---|
| `<model>` | `<pose>` | zero | x y z roll pitch yaw |
| | `<link>` | none | any number |
| `<link>` | `<pose>` | zero | in the model |
| | `<collision>`, `<visual>` | none | any number |
| `<collision>` | `<pose>`, `<geometry>`, `<surface>` | zero, required, the world's | |
| `<visual>` | `<pose>`, `<geometry>`, `<material><diffuse>` | zero, required, grey | `diffuse`: r g b a |

| `<geometry>` | Children |
|---|---|
| `<box>` | `<size>` (x y z) |
| `<cylinder>`, `<capsule>`, `<cone>` | `<radius>`, `<length>` |
| `<sphere>` | `<radius>` |
| `<ellipsoid>` | `<radii>` (x y z) |
| `<mesh>` | `<uri>`, `<scale>` (default `1 1 1`) |
| `<plane>` | `<normal>` (default `0 0 1`), `<two_sided>` (default `false`), `<size>` (not used) |

A plane is a solid floor: everything behind it is inside. With `two_sided` it is a sheet
touched from both sides. A visual capsule, ellipsoid, cone or plane is not drawn (the
viewer draws the collision shapes on request).

## `<joint_control>`

Children `<motion>`, `<effort>` and `<passive>`, each with the attribute `joint`
(`robot/joint`).
