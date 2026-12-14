# Underwater examples

The two built-in scenes use the existing scene registry, viewer and stepping interface.
The reusable Trident builder follows the hand-assembled model pattern used by the tests.
Hydrodynamic settings remain outside the robot loader in this first version.

## Interactive scenes

Build the viewer as described in [Getting started](getting-started.md), then run:

```powershell
build/Release/sorosimulate.exe underwater_trident
build/Release/sorosimulate.exe underwater_buoyancy
```

Trident is a guided swimmer: its main body translates along x, its shaft rotates
at 60 rpm, and three curved fixed hooks carry tapered flexible filaments. It has
47 coordinates, including the prescribed shaft angle, and 2 quadratic elements
per filament. Default filament stiffness is 661900 Pa, with 3 Gauss points per
element. The supplied initial state includes gravitational sag; the motor starts
at its full commanded speed. Bodies and hooks rotate with the model's local frames.
This is axial guided locomotion, not a free six-degree-of-freedom swimmer.

The buoyancy scene shows three horizontal bodies constrained to vertical translation,
with densities 900, 1000 and 1100 kg/m^3, in fluid of density 1000 kg/m^3. The bodies
rise, remain stationary and sink respectively. Give them an initial speed to see drag.

```powershell
build/Release/sorosimulate.exe underwater_trident --set rpm=90 --set added=0
build/Release/sorosimulate.exe underwater_trident --set drag=0 --time 1
build/Release/sorosimulate.exe underwater_trident --set buoyancy=0
build/Release/sorosimulate.exe underwater_buoyancy --set initial_speed=0.1 --set drag=0
build/Release/sorosimulate.exe underwater_buoyancy --set added=0
build/Release/sorosimulate.exe underwater_trident --headless --time 3 --dt 0.001
```

Both scenes accept `rho`, `drag`, `added` and `buoyancy` via `--set`. `rho=0`
disables all fluid effects. `drag` and `added` are nonnegative coefficient
multipliers; `buoyancy` is 0 or 1. Trident also accepts `rpm`, `E` and `gauss`;
the buoyancy scene accepts `initial_speed`. Implicit Euler is the default, with a
1 ms step. There are no contacts, water surface, or wake interactions.

## Recorded trajectory and comparisons

Enable `SOROSIMPP_BUILD_EXAMPLES=ON` to build `example_underwater_trident`.
The example uses the existing implicit residual and DAE Newton solver. It records
forward displacement and velocity at approximately 0.01 s intervals, including
t=0 and the final time. It records optional backbone frames separately from the
solver timing. In a viewer-enabled build, `view` plays back the computed trajectory.

```powershell
build/Release/example_underwater_trident.exe T=3 dt=0.001 csv=trident.csv frames=trident_frames.csv
build/Release/example_underwater_trident.exe view T=3 dt=0.001
build/Release/example_underwater_trident.exe T=3 E=1000000 added=0 csv=no_added_mass.csv
build/Release/example_underwater_trident.exe reference=examples/underwater/trident_60rpm_reference.csv
```

The scalar settings match the scene settings, except the example takes plain
`key=value` arguments and `T`/`dt`. An optional `reference` CSV has columns
`time_s,dx_m,vx_m_s`. Comparison uses linear interpolation over the overlapping
time range and reports displacement and velocity RMSE. Forward displacement is
world +x displacement relative to the initial main-body position; velocity is
world +x velocity. Timing reports solver time, total loop wall time, time per
step and simulated-seconds per solver-second. CSV and frame output are excluded
from solver time; no cross-program speedup is inferred.

Use optimized builds for speed measurements, on the same machine with matching
run duration, tolerances, initial state and output requirements. Diagnostic builds
are useful for checking assertions and allocations, not for performance claims.

```powershell
python tools/benchmark_underwater.py build/Release/example_underwater_trident.exe --output results/trident --duration 3 --steps 0.002 0.001 0.0005 --reference examples/underwater/trident_60rpm_reference.csv --build-label Release
python tools/replay_underwater.py results/trident/trident_frames.csv results/trident/trident_dt_0.0005.csv results/trident/replay.html
```

The benchmark writes each trajectory, its log, the finest run's frames, and
`summary.json`. It reports differences from the finest selected time step as well
as agreement with the optional external trace. The HTML replay needs no external
libraries and provides side, top and end views, playback and a time slider.

## Reference and interpretation

`examples/underwater/trident_60rpm_reference.csv` is the provided 0-3 s, 60 rpm
motion trace from `Trident Locomotion 1/trident_60rpm_motion.csv`. The builder's
dimensions, taper, topology, hook rest curvature, basis and initial coordinates
come from the accompanying saved Trident model. The default filament stiffness
matches the accompanying 60 rpm rerun setup (661900 Pa); the original saved model
uses 1000000 Pa and can be selected with `E=1000000`.

This is a comparison case, not an assertion of identical hydrodynamic models.
The current implementation integrates rigid-body fluid loads along the geometry;
the supplied reference setup uses lumped rigid-body fluid coefficients and also
includes a transverse lift coupling absent from this first version. Mesh refinement,
time integration, tolerances and physical-model differences can all affect the
comparison. Reduced differences with time-step refinement establish numerical
consistency of this implementation; agreement with the external trace alone does
not establish physical accuracy. Reference wall-clock timing is not bundled.

`test_underwater_trident` checks assembly, fixed curved hooks, initial geometry,
mass consistency and a motor-driven implicit step. The existing hydrodynamics
regressions check analytic buoyancy, drag and added-inertia cases independently.
