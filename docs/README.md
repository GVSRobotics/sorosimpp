# SoRoSim++

<p class="lead">A C++ engine for simulating and analyzing rigid-soft robots with the Geometric Variable Strain (GVS) model.</p>

<p><a class="github-button" href="https://github.com/GVSRobotics/sorosimpp">View on GitHub</a></p>

![Baxter sweeping a soft rod across a table](images/hero.gif)

Each soft link is a Cosserat rod whose strain is discretized on a chosen basis, and rigid and
soft links combine freely in one robot. It is based on the formulation of the MATLAB toolbox
[SoRoSim](https://github.com/GVSRobotics/SoRoSim).

## Start here

| Page | What it covers |
|---|---|
| [Getting started](getting-started.md) | Build, options, programs, and tests. |
| [Tutorials](tutorials/index.md) | First simulation, your own robot, C++, and Python. |
| [Conventions](conventions.md) | Frames, twists, rods, and joints. |
| [Models](models.md) | Robot files, world files, and packages. |
| [HURDF specification](hurdf_spec.md) | The robot and world file formats. |
| [Architecture](architecture.md) | The parts of the engine and how they work together. |
| [Theory and algorithms](theory.md) | The equations each algorithm evaluates. |
| [C++ API](api/index.md) | Generated from the headers. |
| [Python bindings](python-bindings.md) | Simulation, dynamics, and rollouts from Python. |

## Examples

| | |
|---|---|
| ![A tendon-driven arm wraps around a bar](images/tdcr_grasp.png) | ![A hybrid gripper picks and places a box](images/gripper_pick_place.png) |
| A tendon-driven arm wraps around a bar | A hybrid gripper picks and places a box |
| ![A quadruped with soft calves trots](images/a1_soft_trot.png) | ![A twisted rod coils, held by self-contact](images/plectoneme.png) |
| A quadruped with soft calves trots | A twisted rod coils, held by self-contact |
