// Static equilibrium of a tendon-driven arm under gravity.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>

using namespace sorosimpp;

int main()
{
    LoadedRobot robot = load_robot(MODELS_DIR "robots/cable_arm/cable_arm.urdf");
    const Linkage& model = robot.linkage;
    LinkageData data(model);
    EquilibriumWorkspace workspace(model);
    BodyFrame tip = robot.frame(model, "segment2", 0.5);

    // Pull the first tendon of the first segment, with more and more force. Each solve
    // starts from the previous solution in data.q.
    for (double tension : {0.0, 100.0, 200.0, 300.0})
    {
        data.u.setZero();
        data.u(0) = -tension; // N, negative pulls
        const EquilibriumResult result = solve_equilibrium(model, data, workspace);
        if (!result.converged)
        {
            std::cerr << "not converged at " << tension << " N\n";
            return 1;
        }
        forward_pose(model, data);
        std::cout << tension << " N: tip (m) " << frame_pose(data, tip).topRightCorner<3, 1>().transpose()
                  << ", " << result.iterations << " iterations, residual " << result.force_norm << "\n";
    }
}
