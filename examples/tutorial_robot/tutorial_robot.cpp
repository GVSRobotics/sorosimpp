// Loads the files of docs/tutorials/02_own_robot.md and runs each for a moment.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>

using namespace sorosimpp;

int main()
{
    const std::string folder = TUTORIAL_DIR;
    const auto tip = [](Simulation& sim) { return sim.link_pose("finger", 0.2).topRightCorner<3, 1>().eval(); };

    Simulation link(folder + "step1_soft_link.urdf");
    link.run(1.0);
    std::cout << "step 1: dof " << link.model().dof() << ", tip " << tip(link).transpose() << " m\n";

    Simulation tendon(folder + "step2_tendon.urdf");
    tendon.inputs().inputs = [](double, GeneralizedData& d) { d.u(0) = -2.0; };
    tendon.run(2.0);
    std::cout << "step 2: 2 N on the tendon, tip " << tip(tendon).transpose() << " m\n";

    Simulation gripper(folder + "step3_gripper.urdf");
    const int grip = gripper.world().robots[0].joint("grip").u;
    gripper.inputs().inputs = [&](double, GeneralizedData& d)
    {
        d.u.setZero();
        d.u(grip) = 0.02;
    };
    gripper.run(1.0);
    std::cout << "step 3: dof " << gripper.model().dof() << ", gripper angle "
              << gripper.q()(gripper.world().robots[0].joint("grip").q) << " rad\n";

    Simulation grasp(folder + "grasp.world");
    const int u = grasp.world().robot("finger").joint("grip").u;
    grasp.inputs().inputs = [&](double, GeneralizedData& d)
    {
        d.u.setZero();
        d.u(u) = 0.03;
    };
    try { grasp.run(1.0); } catch (const std::exception& e) { std::cerr << e.what(); return 3; }
    std::cout << "grasp: " << grasp.contacts().size() << " contacts, force of the jaw "
              << grasp.contact_wrench("finger/jaw").tail<3>().norm() << " N, ball at "
              << grasp.link_pose("ball/ball").topRightCorner<3, 1>().transpose() << " m\n";
    return grasp.contacts().empty() ? 1 : 0;
}
