// A closed chain: a four-bar linkage whose first joint follows a prescribed motion.
#include "sorosimpp/sorosimpp.hpp"

#include <cmath>
#include <iostream>

using namespace sorosimpp;

int main()
{
    HurdfOptions options;
    options.control["joint1"] = JointControl::Motion;
    options.collision = false;
    Simulation sim(MODELS_DIR "robots/four_bar/four_bar.urdf", options);
    sim.options().imex.recover_inputs = true; // also the torque that moves joint1, in u

    const int q1 = sim.world().robots[0].joint("joint1").q;
    sim.inputs().q_cmd = [q1](double t, VectorXd& q) { q(q1) = -0.3 * std::sin(t) * std::sin(t); };

    std::cout << "dof " << sim.model().dof() << ", closure forces " << sim.model().num_closure_rows() << "\n";
    for (int k = 0; k < 5; ++k)
    {
        sim.run(0.2);
        // The loop joins the links link3_tip and closure_frame.
        const Vector3d gap = (sim.link_pose("link3_tip") - sim.link_pose("closure_frame")).topRightCorner<3, 1>();
        std::cout << "t = " << sim.time() << " s, q = " << sim.q().transpose() << ", closure gap " << gap.norm()
                  << " m, force " << sim.data().lambda.transpose() << " N, torque " << sim.u()(0) << " N m\n";
    }
}
