# 1. First simulation

Ten minutes: run a scene, change the robot, change the world.

## Build

Follow [Build](../getting-started.md#build) in Getting started. The programs
are then in `build/Release`. The commands below are for a shell in the repository folder;
in the Windows command prompt write `build\Release\sorosimulate`.

## Run a scene

```bash
./build/Release/sorosimulate --list
./build/Release/sorosimulate soft_rod_drop
```

The first command lists the scenes. The second opens a window with a soft rod that falls
on a floor. Space runs and pauses, the right arrow steps once, Backspace resets. Hold Ctrl
and drag a body to pull it. The panels
show the state and let you change the contact solver and material.

Without a window:

```bash
./build/Release/sorosimulate soft_rod_drop --headless
```

This steps the scene and prints a table of timings.

## Change the robot

The rod is described in `models/robots/soft_rod/soft_rod.urdf`:

```xml
<geometry length="0.7" radius="0.02"/>
<material youngs_modulus="5.0e5" poissons_ratio="0.5" density="1000" damping="200"/>
```

Change `youngs_modulus` to `5.0e6`, save, and start the scene again: the rod is ten times
stiffer.

## Change the world

The scene is `models/worlds/soft_rod_drop.world`. Change the friction coefficient of the
floor and the rod:

```xml
<friction><coefficient>0.7</coefficient> ... </friction>
```

Start the scene again. `<physics>` in the same file has the time step, and
`<formulation>ncp</formulation>` there makes the contact rigid.

All elements are in the [HURDF specification](../hurdf_spec.md).

## The same from C++

```cpp
#include "sorosimpp/sorosimpp.hpp"
#include <iostream>

int main()
{
    sorosimpp::Simulation sim("models/worlds/soft_rod_drop.world");
    sim.run(1.0);
    std::cout << sim.link_pose("rod", 0.7) << "\n"; // the tip, X = 0.7 m
}
```

The short programs in `examples/` each show one thing. Build them with
`-DSOROSIMPP_BUILD_EXAMPLES=ON` and run, for example, `./build/Release/example_contact`.

Next: [your own robot](02_own_robot.md).
