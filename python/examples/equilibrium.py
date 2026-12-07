# Static shape of a tendon-driven arm as one tendon is pulled harder.
import numpy as np
import sorosimpp

# Three soft segments in series, 0.5 m each, hanging down, with three tendons per segment.
arm = sorosimpp.Simulation(sorosimpp.models.path("cable_arm"))

u = np.zeros(arm.n_inputs)
for tension in [0.0, 100.0, 200.0, 300.0]:
    u[0] = -tension  # N, negative pulls
    result = arm.equilibrium(u=u)
    if not result.converged:
        raise SystemExit(f"not converged at {tension} N: {result.status}")

    # Move the arm to the solution; the next solve starts from there.
    arm.set_state(result.q, np.zeros(arm.n_dof))
    _, y, z = arm.link_pose("segment2", X=0.5)[:3, 3]  # the tip
    print(f"{tension:3.0f} N: tip at y = {y:6.3f} m, z = {z:6.3f} m")
