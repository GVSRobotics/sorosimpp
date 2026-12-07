// Forward kinematics: the pose and the Jacobian of a section of a soft link.
#include "sorosimpp/sorosimpp.hpp"

#include <algorithm>
#include <iostream>

using namespace sorosimpp;

int main()
{
    LoadedRobot robot = load_robot(MODELS_DIR "robots/cable_arm/cable_arm.urdf");
    const Linkage& model = robot.linkage;
    LinkageData data(model);

    // The state: the strain coefficients of the three segments.
    data.q.setConstant(0.5);

    // The section of the last segment at X = 0.5 m, its tip. Resolve it once, use it often.
    BodyFrame tip = robot.frame(model, "segment2", 0.5);

    // Poses and Jacobians of all joints at data.q, then of the tip.
    forward_pose_jacobian(model, data);
    const Matrix4d g = frame_pose(data, tip); // world pose
    Matrix6Xd J(6, model.dof());
    frame_jacobian(data, tip, J);             // body Jacobian, rows [angular; linear]

    std::cout << "tip position (m): " << g.topRightCorner<3, 1>().transpose() << "\n";
    std::cout << "body Jacobian, linear rows:\n" << J.bottomRows<3>() << "\n";

    // Along the backbone.
    for (double X = 0.0; X <= 0.501; X += 0.125)
    {
        BodyFrame section = robot.frame(model, "segment2", std::min(X, 0.5));
        std::cout << "X = " << X << " m: " << frame_pose(data, section).topRightCorner<3, 1>().transpose() << "\n";
    }
}
