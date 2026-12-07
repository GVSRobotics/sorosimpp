#pragma once

// The branched rigid-soft manipulator of models/robots/branched_manipulator/branched_manipulator.urdf,
// loaded for the tests, with the rods they address by role:
//
//   revolute (wrench) -- rigid_link (0.4 m) -- spherical (coordinate) -- soft_body
//       `-- branch (two cables), welded to rigid_link at 0.2 m
//
// The soft rods are Legendre order 1 per strain component, 5 Gauss points
// (12 dof each). spherical_active = false makes the spherical joint passive;
// revolute_wrench_ctrl = false makes the revolute motion-controlled (q
// known, u the unknown reaction torque). precompute_joints() already called.

#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <memory>
#include <string>
#include <vector>

namespace sorosimpp
{
    using namespace std;
    using namespace Eigen;

    struct DemoLinkage
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Linkage S;
        std::vector<std::unique_ptr<RoutedActuator>> actuators; // the branch's cables (S points to them)
        RobotInfo robot; // name maps and visuals of the file
        int revolute_rod = Linkage::NO_PARENT;
        int spherical_rod = Linkage::NO_PARENT;
        int soft_body_rod = Linkage::NO_PARENT;
        int branch_soft_rod = Linkage::NO_PARENT;
    };

    inline DemoLinkage build_demo_linkage(bool spherical_active = true, bool revolute_wrench_ctrl = true)
    {
        HurdfOptions options;
        options.control["spherical"] = spherical_active ? JointControl::Motion : JointControl::Passive;
        options.control["revolute"] = revolute_wrench_ctrl ? JointControl::Effort : JointControl::Motion;
        LoadedRobot file = load_robot(std::string(ROOT_DIR) + "/models/robots/branched_manipulator/branched_manipulator.urdf", options);
        DemoLinkage demo;
        demo.revolute_rod = file.joint_rod("revolute");
        demo.spherical_rod = file.joint_rod("spherical");
        demo.soft_body_rod = file.rod("soft_body");
        demo.branch_soft_rod = file.rod("branch");
        demo.robot = file;
        demo.S = std::move(file.linkage);
        demo.actuators = std::move(file.actuators);
        return demo;
    }
}
