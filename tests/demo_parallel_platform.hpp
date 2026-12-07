#pragma once

// The hybrid parallel robot of models/robots/parallel_platform/parallel_platform.urdf (Mathew et
// al. 2025, IJRR, Sec. 6.1.1, Fig. 13), loaded for the tests: three soft
// pillars carry a rigid triangular platform through spherical joints; pillars
// 2 and 3 close onto the ground through revolute closures. 63 dof, 10
// closure multipliers, one point wrench at the platform's center of mass
// (world axes, values in point_wrench_values). precompute_joints()
// already called.

#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <string>

namespace sorosimpp
{
    using namespace std;
    using namespace Eigen;

    struct ParallelPlatform
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Linkage S;
        int platform_rod = Linkage::NO_PARENT;       // spherical joint carrying the platform
        Matrix4d platform_com = Matrix4d::Identity(); // center of mass in the platform joint's frame
        double thickness = 0.01;                    // platform plate [m]
    };

    inline ParallelPlatform build_parallel_platform()
    {
        LoadedRobot file = load_robot(std::string(ROOT_DIR) + "/models/robots/parallel_platform/parallel_platform.urdf");
        ParallelPlatform p;
        p.platform_rod = file.rod("platform");
        p.platform_com = file.point_wrenches.at(0).origin;
        p.S = std::move(file.linkage);
        return p;
    }
}
