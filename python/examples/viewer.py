# A tendon-driven arm in the viewer, with a tendon force that changes in time.
import math

import sorosimpp

arm = sorosimpp.Simulation(sorosimpp.models.path("cable_arm"))
viewer = sorosimpp.Viewer(arm)

while viewer.is_open:
    arm.u[0] = -150.0 * (1.0 - math.cos(2.0 * arm.time))  # N, negative pulls
    arm.run(1 / 60)  # s, one frame of a 60 Hz monitor
    viewer.update()
