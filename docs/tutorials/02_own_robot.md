# 2. Your own robot

A soft finger with a tendon and a rigid gripper at its tip, in three steps. The files are
in `examples/tutorial_robot/`; `example_tutorial_robot` loads and runs them all.

## Step 1: a soft link

`step1_soft_link.urdf`:

```xml
<?xml version="1.0"?>
<robot name="finger">
  <hurdf version="1.0"/>
  <link name="base"/>

  <joint name="mount" type="fixed">
    <parent link="base"/>
    <child link="finger"/>
    <origin xyz="0 0 0.5" rpy="0 1.5707963267948966 0"/>
  </joint>

  <link name="finger">
    <hurdf>
      <deformable>
        <geometry length="0.2" radius="0.01"/>
        <material youngs_modulus="1.0e6" poissons_ratio="0.5" density="1000" damping="1.0e4"/>
      </deformable>
    </hurdf>
  </link>
</robot>
```

- The root of a robot must be rigid, so an empty link `base` carries the finger.
- A soft link runs along its x axis. The joint's `origin` turns it down.
- The discretization is the default one: twist and both bendings with Legendre polynomials
  of order 2, constant stretch, no shear. That is 10 coordinates.

Load it and look at the tip:

```cpp
Simulation sim("examples/tutorial_robot/step1_soft_link.urdf");
sim.run(1.0);
std::cout << sim.link_pose("finger", 0.2).topRightCorner<3, 1>().transpose() << "\n";
```

It hangs at z = 0.2998 m: gravity stretches it by 0.2 mm.

## Step 2: a tendon

Add to `<deformable>` (`step2_tendon.urdf`):

```xml
<actuation>
  <actuator type="constant" radius="0.008" angle="0"/>
</actuation>
```

A tendon 8 mm off the axis, in the direction of the section's y axis. It is one input: the
axial force in N. Negative pulls.

```cpp
sim.inputs().inputs = [](double t, GeneralizedData& d) { d.u(0) = -2.0; };
sim.run(2.0);
```

With 2 N the tip moves 30 mm along y. To command the tendon's length instead of its force,
add `control="length" unilateral="true"`; see
[length-controlled actuators](../length_control.md).

## Step 3: a gripper

A rigid palm welded to the tip, and a jaw on a hinge (`step3_gripper.urdf` has the whole
file):

```xml
<joint name="wrist" type="fixed">
  <parent link="finger"/>
  <child link="palm"/>
</joint>

<joint name="grip" type="revolute">
  <parent link="palm"/>
  <child link="jaw"/>
  <origin xyz="0.01 -0.025 0"/>
  <axis xyz="0 0 1"/>
  <limit lower="-0.5" upper="0.8" effort="1" velocity="10"/>
  <dynamics damping="0.005"/>
  <hurdf control="effort"/>
</joint>
```

- A child of a soft link sits at its tip.
- `control="effort"` makes the hinge's torque an input. Without it the joint is passive.
- The limits are enforced. `effort` and `velocity` are not used; the loader says so.
- The links have `<collision>` shapes, and the finger has `<collision/>`: convex cells along
  the rod. `<disable_collisions>` removes the contact between neighbours that overlap.

Find the input by name:

```cpp
const int grip = sim.world().robots[0].joint("grip").u;
sim.inputs().inputs = [grip](double, GeneralizedData& d)
{
    d.u.setZero();
    d.u(grip) = 0.02; // N m
};
```

## A world

`grasp.world` puts the robot above a ball on a table:

```xml
<sdf version="1.9">
  <world name="grasp">
    <physics name="default" type="sorosimpp">
      <max_step_size>0.001</max_step_size>
      <formulation>ncp</formulation>
    </physics>
    <surface>
      <friction><coefficient>0.8</coefficient></friction>
    </surface>
    <model name="table">
      <static>true</static>
      <pose>0 0 0.215 0 0 0</pose>
      <link name="link">
        <collision name="collision"><geometry><box><size>0.1 0.1 0.04</size></box></geometry></collision>
      </link>
    </model>
    <include>
      <uri>step3_gripper.urdf</uri>
      <name>finger</name>
    </include>
    <include>
      <uri>ball.urdf</uri>
      <name>ball</name>
      <pose>0 0 0.253 0 0 0</pose>
      <base>floating</base>
    </include>
  </world>
</sdf>
```

In a world, names are `robot/link`: `sim.contact_wrench("finger/jaw")` is the net contact
wrench on the jaw.

## Check the files

```bash
pip install lxml
python tools/check_models.py examples/tutorial_robot/step3_gripper.urdf examples/tutorial_robot/grasp.world
```

Run all steps:

```bash
./build/Release/example_tutorial_robot
```

Next: [control and contact from C++](03_control_contact.md).
