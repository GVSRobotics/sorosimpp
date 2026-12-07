// An external force: push the tip of an arm for half a second, then let go.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>
#include <utility>

using namespace sorosimpp;

int main()
{
    LoadedRobot robot = load_robot(MODELS_DIR "robots/cable_arm/cable_arm.urdf");
    const int tip_joint = robot.linkage.rod_last_joint[robot.rod("segment2")]; // its tip is the rod's tip
    Simulation sim(std::move(robot));

    Vector6d wrench = Vector6d::Zero(); // [moment; force], world axes
    wrench(3) = 5.0;                    // 5 N along x
    sim.data().set_external_wrench(sim.model(), tip_joint, Matrix4d::Identity(), wrench);
    // On a rigid link, by name: sim.set_external_wrench("link", force, moment, point).

    for (int k = 0; k < 10; ++k)
    {
        if (k == 5) sim.clear_external_wrench();
        sim.run(0.1);
        std::cout << "t = " << sim.time() << " s, tip (m): "
                  << sim.link_pose("segment2", 0.5).topRightCorner<3, 1>().transpose() << "\n";
    }
}
