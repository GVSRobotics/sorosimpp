# Models: Robot and World Files

Robots and scenes are described in files, read by `parsing/HurdfLoader`:

- A **robot file** is a URDF. A rigid robot is plain URDF, loaded as written.
  Soft links, actuators, loop closures and other additions sit in `<hurdf>` and
  `<loop>` elements, which URDF tools that skip unknown elements ignore. We call a URDF with
  these extensions a **HURDF** (hybrid URDF).
- A **world file** places one or more robots among fixed objects, and sets the
  contact material, which joints are driven, and the simulation settings. It
  uses the elements and structure of SDFormat (a subset, with a few additions).

The complete element and attribute list is the [HURDF specification](hurdf_spec.md);
[tutorial 2](tutorials/02_own_robot.md) builds a robot step by step. This page explains
how the pieces fit together.

## Where models live

```
models/
  robots/          one folder per robot
    kirchhoff_rod/kirchhoff_rod.urdf           our own robot: its file (plus meshes/ if it has any)
    parallel_platform/parallel_platform.urdf   ... and its meshes/platform.obj
    a1_description/urdf/a1.urdf                a third-party robot: its package as published (with LICENSE)
    packages.xml                               robot packages that are downloaded, not kept in the repo
  worlds/          world files, one per sorosimulate scene
```

A robot's own meshes go in its folder (`meshes/`) and its file names them by a
relative path.

## Robot files

### Rigid robots

A URDF with no `<hurdf>` elements loads as an ordinary rigid robot:

- `<inertial>` gives each link's mass and inertia.
- `<joint>` types `fixed`, `revolute`, `continuous` and `prismatic` take an
  axis in any direction; the loader also accepts `spherical` (3 rotations) and
  `floating` (6 dof).
- `<dynamics damping>` sets joint damping. `<limit lower upper>` is enforced
  (below); `effort` and `velocity` are not used.
- `<visual>` shapes (box, cylinder, sphere, mesh) are drawn by the viewer.
- `<collision>` shapes (box, cylinder, sphere, mesh, and capsule, ellipsoid, cone) take
  part in contact. A
  mesh in any format Assimp reads (`.obj`, `.stl`, `.dae`, ...) becomes its
  convex hull.

Every joint is **passive** unless something declares how it is driven, so a
vendor URDF behaves as a free mechanism until you give it actuators. A joint
is driven in one of two ways:

| Control | Meaning |
|---|---|
| `motion` | the joint's motion is prescribed (through `q`, `qd` or both); its effort is solved |
| `effort` | the joint torque (or force) is an input |

Declare it in the robot file with `<hurdf control="motion"/>` inside the
`<joint>`, in a world file's `<joint_control>` block, or from C++
(`HurdfOptions::control`).

URDF `<limit lower=".." upper=".."/>` values keep every revolute and prismatic
joint that is not motion-controlled within its limits, as an inequality row; see
[Joint Limits](joint_limits.md). `HurdfOptions::joint_limits`, or
`<joint_limits>false</joint_limits>` in the world's `<include>`, turns them off.

A tendon across a movable joint, for example in a finger whose links are
joined by flexures, is a straight actuator, `<actuator type="straight">`,
in the joint's `<hurdf>`.
It runs from an offset in the joint frame (`x="0"`, attached to the parent)
to an offset in the child link frame (`x="1"`):

```xml
<joint name="knuckle" type="revolute"> ...
  <hurdf><actuator type="straight" name="flexor" input="flexor">
    <point x="0" xyz="0.005 0.01 0"/><point x="1" xyz="0.02 0.01 0"/>
  </actuator></hurdf>
</joint>
```

The cable's input is its axial force (tension is negative, as for the rod
cables). Cables with the same `input` name share one input, so one tendon
over several joints and rods is written one cable per body. Exactly one of
the routing points is at `x="0"` and one at `x="1"`. The joint must be movable,
and passive or effort-controlled.

Cables between any links, or from the ground, are robot-level straight
actuators in `<robot><hurdf>`. Each `<point>` names a `link` (a soft link
with `X` along it, a rigid link at `xyz` in its frame) or no link (the ground,
`xyz` in world coordinates), so one straight segment can skip joints or join
two branches.

A tendon made of separate stretches, with no cable between them (one motor
pulling at several places), is one actuator whose points are grouped in
`<segment>`s. The cable is straight within a segment, and the segments share
the actuator's one input:

```xml
<actuator type="straight" name="tendon">
  <segment><point link="a1" xyz="0 0.01 0"/><point link="b1" xyz="0 0.01 0"/></segment>
  <segment><point link="a2" xyz="0 0.01 0"/><point link="b2" xyz="0 0.01 0"/></segment>
</actuator>
```

Segments work the same way in a joint's or a rod's straight actuator.

Any straight actuator can be an elastic, tension-only spring: `spring_stiffness` with either
`rest_length` or `prestrain` (the rest length is then `(1 - prestrain)` times
its length at q = 0); an elastic cable has a single segment. A robot-level
cable can be `passive="true"`: no input, only the spring's force. The
`tensegrity_drop` scene uses these:

```xml
<robot name="tensegrity_prism">
  <hurdf>
    <actuator type="straight" name="bottom_01" passive="true" spring_stiffness="90" prestrain="0.02">
      <point link="strut_0" X="0"/><point link="strut_1" X="0"/>
    </actuator> ...
```

### Soft links

A link carrying `<hurdf><deformable>` is a Cosserat rod:

```xml
<link name="rod">
  <hurdf>
    <deformable>
      <geometry length="0.675" radius="0.02"/>
      <material youngs_modulus="4.0e5" poissons_ratio="0.45" density="1100" damping="200"/>
      <discretization basis="legendre" quadrature_points="10">
        <orders twist="3" bend_y="3" bend_z="3" stretch="3" shear_y="3" shear_z="3"/>
      </discretization>
      <collision/>
    </deformable>
  </hurdf>
</link>
```

- **`geometry`**: the length and cross-section, either circular (`radius`)
  or rectangular (`width`, `height`). A `*_tip` value tapers the
  section linearly from base to tip.
- **`material`**: Young's modulus, Poisson ratio, density and material
  damping.
- **`section`** (optional): the per-length `<inertia>`, `<stiffness>` and
  `<damping>` themselves, for sections no shape and material give; any one left
  out comes from the geometry and material. Each is 6 numbers (the diagonal) or
  36 (the symmetric matrix, row by row, for coupled sections), in the order
  twist, bend_y, bend_z, stretch, shear_y, shear_z.
- **`discretization`**: the strain basis (`monomial`, `legendre`,
  `fem_linear`, `fem_quadratic`, `fem_cubic`, `hermite`), the number of
  elements `num_elements` for the FEM and Hermite bases, the number of quadrature points,
  and a basis order per strain component. An order of `-1` removes that
  component (for example `shear_y="-1"` for an unshearable rod).
- **`rest_strain`** (optional): the reference strain, for a rod that is curved
  or twisted at rest. Each component is a constant or a list `"c0 c1 c2 ..."`
  of polynomial coefficients in the normalized abscissa X in [0, 1]:
  ξ*(X) = Σ c_k X^k.
- **`actuation`** (optional): actuators routed along the rod (tendons, cables or
  pressure channels), each `constant` (a fixed offset), `linear` (offset varying
  from base to tip) or `helicoidal`. Each adds one input, the axial force along
  its path: negative pulls, positive pushes. A `straight` actuator is a
  tendon through backbone spacer disks: straight segments between ordered
  `<point X=".." xyz=".."/>` routing points, where `X` is in metres from
  0 to the rod length and `xyz` is the offset in the section frame there.
  It takes an optional `input` name to share an input with other straight
  cables. The `spacer_disk_rod` scene shows one. Any cable (routed or
  straight, on a rod, a joint or the robot) takes `control="force|length"`
  (default `force`) and `unilateral="true|false"` (default `false`): a
  length-controlled cable follows a commanded displacement
  `y = l(q0) - l(q)` (`y > 0` reels in) and its input is
  solved for; a unilateral one (a tendon) only pulls and goes slack
  otherwise (an inequality row, solved with NCP or ICF). See
  [Length-Controlled Actuators](length_control.md); the `tdcr_grasp` and
  `fr3_tdcr_contact` scenes use them.
- **`collision`** (optional): contact along the rod, with an optional
  `<contact>` material. The rod is covered end to end by convex cells
  (cylinders, frusta or boxes), one per collision point, each spanning the
  midpoints to its neighbours; the end cells run to X = 0 and X = L. Where the
  collision points sit is set by `points`, separately from the dynamics
  (dual discretization):

  | `points` | Collision points |
  |---|---|
  | `auto` (default) | 2 x the rod's computational points, equally spaced |
  | `N` (>= 2) | N equally spaced points, X = 0 and X = L included |
  | `computational` | the computational points themselves (the Gauss points plus the ends) |
  | `disks` | the spacer disk centres |

  The collision cost grows with the number of cells (and the rod's own
  cell pairs with its square), the dynamics cost with `quadrature_points`, so
  the two are tuned separately: enough cells to follow the rod's shape near
  contact, and as few Gauss points as the dynamics allow (at least the basis
  order + 2 for the global bases). A robot that cannot touch itself can drop
  its own pairs with `<self_collide>false</self_collide>` in the world, or
  `HurdfOptions::self_collision`.

A soft link can hang from any joint, so rigid and soft links mix freely in
one tree.

### Other robot-level extensions

| Element | Purpose |
|---|---|
| `<loop type="..">` | a loop closure between a `<predecessor>` and a `<successor>` link: `fixed`, `revolute`, `prismatic` or `continuous` (about `<axis>`), `spherical`, or `custom` with chosen free directions (`free="rx ry rz tx ty tz"`) |
| `<hurdf><zanna order="4"/>` | the collocation order, 2 or 4 (default 4), of the soft rods' joints, disk sub-segments and collision frames |
| `<hurdf><point_wrench link="..">` | an applied force and moment at a point on a link, in world or link axes |
| `<hurdf><disable_collisions link1=".." link2=".."/>` | no contact between two links |
| `<hurdf><rigid>` on a link | rigid-link inertia from geometry and density instead of `<inertial>` |
| `<collision>…<hurdf><contact .../></hurdf>` | a contact material for one shape |

## World files

```xml
<sdf version="1.9">
  <world name="a1_trot">
    <physics name="default" type="sorosimpp">
      <max_step_size>0.002</max_step_size>
      <contact_margin>0.05</contact_margin>
      <icf><max_iterations>60</max_iterations></icf>
    </physics>
    <surface>
      <contact><model>kelvin_voigt</model><stiffness>5.0e5</stiffness><damping>200</damping></contact>
      <friction><coefficient>0.8</coefficient></friction>
    </surface>
    <model name="floor">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal></plane></geometry>
        </collision>
      </link>
    </model>
    <include>
      <uri>package://a1_description/urdf/a1.urdf</uri>
      <name>a1</name>
      <pose>0 0 0.35 0 0 0</pose>
      <base>floating</base>
      <self_collide>false</self_collide>
    </include>
    <joint_control>
      <motion joint="a1/FR_hip_joint"/>
      <!-- ... one line per driven joint ... -->
    </joint_control>
  </world>
</sdf>
```

| Element | Purpose |
|---|---|
| `<gravity>` | gravity (default `0 0 -9.81`) |
| `<physics>` | the step size, integrator (`imex` or `implicit`), contact formulation and solver (below), broadphase margin, solver iterations, the collocation order (`<zanna>`, overriding the robots'), and `<contact>false</contact>` for a scene without contact |
| `<surface>` | the default contact material, for shapes that don't set their own; also inside a `<collision>` |
| `<model>` | an object fixed in the world (`<static>true</static>`) with collision and visual shapes. A plane is a solid floor (everything behind it is inside, so a body that sinks is pushed back up), or with `<two_sided>true</two_sided>` a sheet touched from both sides |
| `<include>` | a robot: its file, name, root pose, whether its `<base>` is `fixed` or `floating`, `<self_collide>`, `<joint_limits>`, and `<mesh_colors>` (draw meshes in their file's own colours) |
| `<disable_collisions a=".." b=".."/>` | no contact between two items; names are a model or `robot/link` |
| `<joint_control>` | how joints are driven (`motion`, `effort` or `passive`), named `robot/joint`; this overrides the robot file |

Steps with inequality rows (contacts, unilateral actuators, joint limits) are
solved in one of two formulations, each with its solver:

| `<formulation>` | `<solver>` | Contact |
|---|---|---|
| `compliant` | `icf` | every contact follows a force law (stiffness, damping, friction) |
| `ncp` | `admm` | complementarity conditions, rigid by default |

Give either element; the other follows. An element the loader does not know is
an error, so a misspelt name is never ignored.

The loader reads `<physics>`; the application that steps the world applies it.
`Simulation` and `sorosimulate` do. Controllers and initial states are code: each scene's
builder in `apps/scenes/` adds them.

## Packages and downloads

A `package://<package>/<path>` filename (for a robot file, a mesh or a
collision shape) is looked up in a list of package directories. The scenes use
`models/robots`, then a per-user asset cache (`%LOCALAPPDATA%/sorosimpp/assets`
on Windows, `~/.cache/sorosimpp/assets` elsewhere).

Robot packages with large meshes are not kept in the repository.
`models/robots/packages.xml` lists where each comes from:

```xml
<package name="h1_description" title="Unitree H1" license="BSD-3-Clause" size="80 MB"
         repository="https://github.com/unitreerobotics/unitree_ros.git" path="robots/h1_description"/>
```

On first use, a scene asks before downloading the package into the cache (or
downloads it straight away with `--fetch`); this needs git.
To add a downloadable robot, add a line to `packages.xml` and reference the
robot as `package://<name>/...`. `parsing/PackageMap` holds the code for this.

## Loading from C++

```cpp
#include "sorosimpp/parsing/HurdfLoader.hpp"
using namespace sorosimpp;

LoadedRobot arm = load_robot("models/robots/serial_soft_arm/serial_soft_arm.urdf");

WorldOptions options;
options.package_dirs = {"models/robots", asset_cache_dir()};
LoadedWorld world = load_world("models/worlds/a1_trot.world", options);
const int hip = world.robot("a1").joint("FR_hip_joint").q; // its index in q
```

Both return a model with `precompute_joints()` already called. Keep the
returned object alive while you use its `linkage`: it owns the cable objects
the linkage points to.

| Option | Purpose |
|---|---|
| `HurdfOptions::base_pose`, `floating_base` | the root link's pose, and a 6-dof free base |
| `HurdfOptions::control` | joint control by joint name, overriding the file |
| `HurdfOptions::gravity` | gravity when the robot is loaded on its own (default `0 0 -9.81`) |
| `HurdfOptions::collision`, `self_collision` | `false` to skip collision shapes, or contacts between the robot's own links |
| `HurdfOptions::joint_limits` | enforce the URDF `<limit>` values (default `true`) |
| `HurdfOptions::package_dirs`, `WorldOptions::package_dirs` | where `package://` paths are looked up |
| `WorldOptions::poses` | a robot's or fixed model's pose, by name |
| `WorldOptions::control` | joint control by `robot/joint`, overriding the world's `<joint_control>` |

Name lookups (`joint(name)`, `rod(link)`, `link_geometries`) map the file's names
to the linkage's indices.

A `Linkage` can also be assembled directly in C++ with
`add_link`/`add_rod`/`precompute_joints` ([API](api/model.md)); `tests/test_linkage.cpp`
does that.
