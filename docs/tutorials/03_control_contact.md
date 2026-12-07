# 3. Control and contact from C++

A program in its own CMake project that closes the gripper of
[tutorial 2](02_own_robot.md) with a controlled contact force. The project is
`examples/find_package/`.

## Install the library

In the SoRoSim++ folder, after building it:

```bash
cmake --install build --config Release --prefix installed
```

## The project

`CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.22)
project(my_controller LANGUAGES CXX)

find_package(sorosimpp 0.1 CONFIG REQUIRED)
add_executable(my_controller main.cpp)
target_link_libraries(my_controller PRIVATE sorosimpp::sorosimpp)
```

`main.cpp`:

```{literalinclude} ../../examples/find_package/main.cpp
:language: cpp
```

- The callback `inputs` is called at every step with the time and the generalized data. It
  sets `u`.
- `contact_wrench(link)` is the net wrench on a link, `contacts()` the single contact points,
  both of the last step.
- The controller integrates the force error into the torque.

## Build and run

`CMAKE_PREFIX_PATH` is the installed folder; with vcpkg add its toolchain file. On Windows,
in a terminal of Visual Studio, with libraries installed in `C:\vcpkg`:

```bat
cmake -S examples/find_package -B consumer -DCMAKE_PREFIX_PATH=%CD%\installed -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build consumer --config Release
set PATH=%CD%\installed\bin;C:\vcpkg\installed\x64-windows\bin;%PATH%
consumer\Release\my_controller examples\tutorial_robot\grasp.world
```

If you built SoRoSim++ with the preset `windows`, its libraries are in
`build\vcpkg_installed`: add `-DVCPKG_MANIFEST_MODE=OFF
-DVCPKG_INSTALLED_DIR=%CD%\build\vcpkg_installed`, and put
`build\vcpkg_installed\x64-windows\bin` on `PATH`.

On Linux and macOS:

```bash
cmake -S examples/find_package -B consumer -DCMAKE_PREFIX_PATH="$PWD/installed" -DCMAKE_BUILD_TYPE=Release
cmake --build consumer
./consumer/my_controller examples/tutorial_robot/grasp.world
```

The output ends with two contact forces of about 2 N, one on each side of the ball:

```
gripper torque 0.0822023 N m, 7 contacts
  ...
  at 1.19331e-17   0.0191895    0.252729 m: 1.97061 N
  at 1.07849e-17  -0.0164889    0.249623 m: 1.98571 N
```

## Below the Simulation class

`Simulation` is a thin object around free functions. For full control, hold the model, the
data and the workspace yourself:

```cpp
LoadedWorld world = load_world("grasp.world");
LinkageData data(world.linkage);
StepOptions options = step_options(world);
StepWorkspace workspace(world.linkage, &world.collision, options);
StepInputs inputs;
double t = 0.0;
for (int k = 0; k < 1000; ++k, t += options.dt)
    if (!step(world.linkage, &world.collision, data, workspace, t, inputs, options))
        break; // the step failed
```

Stepping allocates nothing. Several threads may share `world`; each needs its own data and
workspace.

Next: [Python](04_python.md).
