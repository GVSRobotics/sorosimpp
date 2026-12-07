#pragma once

// The hybrid serial robot of models/robots/serial_soft_arm/serial_soft_arm.urdf (Mathew et al.
// 2025, "Analytical derivatives of strain-based dynamic model for hybrid
// soft-rigid robots", Sec. 5.1.1): seven motion-controlled revolute joints
// (axes alternating local x / z) ending in a passive soft Kirchhoff rod,
// loaded for the tests, plus the reference model's joint actuation profile.
// precompute_joints() already called.

#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <array>
#include <cmath>
#include <string>

namespace sorosimpp
{
    using namespace std;
    using namespace Eigen;

    struct SerialSoftRobot
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        static constexpr int n_joints = 7;

        Linkage S;
        std::array<int, n_joints> joint_rod;
        int soft_rod = Linkage::NO_PARENT;
        RobotInfo robot; // name maps and visuals of the file
    };

    inline SerialSoftRobot build_serial_soft_robot()
    {
        LoadedRobot file = load_robot(std::string(ROOT_DIR) + "/models/robots/serial_soft_arm/serial_soft_arm.urdf");
        SerialSoftRobot demo;
        for (int j = 0; j < SerialSoftRobot::n_joints; ++j)
            demo.joint_rod[j] = file.joint_rod("joint" + std::to_string(j + 1));
        demo.soft_rod = file.rod("soft_tip");
        demo.robot = file;
        demo.S = std::move(file.linkage);
        return demo;
    }

    // Per-joint (q, qd, qdd) at time t, the reference model's ActuationInput.m:
    // joints 1/3/6 (1-based) sinusoidal, joints 2/4/7 ride a quartic spline
    // through knots at t=2.5/5/7.5/10, joint 5 fixed. f4's numerator uses
    // "t-7" not "t-5", as the reference does. Only qd drives the
    // motion-controlled joints (see InputFunction); q/qdd are
    // carried along for reference/diagnostics.
    inline std::array<Vector3d, SerialSoftRobot::n_joints> serial_soft_actuation_input(double t)
    {
        const double f1 = t * (t - 5) * (t - 7.5) * (t - 10) / (2.5 * (2.5 - 5) * (2.5 - 7.5) * (2.5 - 10));
        const double f2 = t * (t - 2.5) * (t - 7.5) * (t - 10) / (5 * (5 - 2.5) * (5 - 7.5) * (5 - 10));
        const double f3 = t * (t - 2.5) * (t - 5) * (t - 10) / (7.5 * (7.5 - 2.5) * (7.5 - 5) * (7.5 - 10));
        const double f4 = t * (t - 2.5) * (t - 7) * (t - 7.5) / (10 * (10 - 2.5) * (10 - 5) * (10 - 7.5));

        const double fd1 = -(32.0 * t * t * t) / 1875.0 + (36.0 * t * t) / 125.0 - (104.0 * t) / 75.0 + 8.0 / 5.0;
        const double fd2 = (16.0 * t * t * t) / 625.0 - (48.0 * t * t) / 125.0 + (38.0 * t) / 25.0 - 6.0 / 5.0;
        const double fd3 = -(32.0 * t * t * t) / 1875.0 + (28.0 * t * t) / 125.0 - (56.0 * t) / 75.0 + 8.0 / 15.0;
        const double fd4 = (8.0 * t * t * t) / 1875.0 - (34.0 * t * t) / 625.0 + (71.0 * t) / 375.0 - 7.0 / 50.0;

        const double fdd1 = (72.0 * t) / 125.0 - (32.0 * t * t) / 625.0 - 104.0 / 75.0;
        const double fdd2 = (48.0 * t * t) / 625.0 - (96.0 * t) / 125.0 + 38.0 / 25.0;
        const double fdd3 = (56.0 * t) / 125.0 - (32.0 * t * t) / 625.0 - 56.0 / 75.0;
        const double fdd4 = (8.0 * t * t) / 625.0 - (68.0 * t) / 625.0 + 71.0 / 375.0;

        std::array<Vector3d, SerialSoftRobot::n_joints> qjt;

        // j = 1
        qjt[0] = Vector3d(M_PI / 3.0 * std::sin(0.3 * M_PI * t),
                          M_PI / 3.0 * 0.3 * M_PI * std::cos(0.3 * M_PI * t),
                          -M_PI / 3.0 * (0.3 * M_PI) * (0.3 * M_PI) * std::sin(0.3 * M_PI * t));
        // j = 2
        qjt[1] = Vector3d(-M_PI / 6.0 * f1 + 0.0 * f2 - M_PI / 6.0 * f3 - M_PI / 3.0 * f4,
                          -M_PI / 6.0 * fd1 + 0.0 * fd2 - M_PI / 6.0 * fd3 - M_PI / 3.0 * fd4,
                          -M_PI / 6.0 * fdd1 + 0.0 * fdd2 - M_PI / 6.0 * fdd3 - M_PI / 3.0 * fdd4);
        // j = 3
        qjt[2] = Vector3d(M_PI / 6.0 * std::sin(2 * M_PI * t),
                          M_PI / 6.0 * 2 * M_PI * std::cos(2 * M_PI * t),
                          -M_PI / 6.0 * (2 * M_PI) * (2 * M_PI) * std::sin(2 * M_PI * t));
        // j = 4 (whole row negated, per the reference's own "qjt(j,:) = -1*qjt(j,:);")
        qjt[3] = -Vector3d(M_PI / 6.0 * f1 + M_PI / 4.0 * f2 + 0.0 * f3 - M_PI / 6.0 * f4,
                           M_PI / 6.0 * fd1 + M_PI / 4.0 * fd2 + 0.0 * fd3 - M_PI / 6.0 * fd4,
                           M_PI / 6.0 * fdd1 + M_PI / 4.0 * fdd2 + 0.0 * fdd3 - M_PI / 6.0 * fdd4);
        // j = 5 -- fixed throughout
        qjt[4] = Vector3d::Zero();
        // j = 6
        qjt[5] = Vector3d(-M_PI / 3.0 * std::sin(0.5 * M_PI * t),
                          -M_PI / 3.0 * 0.5 * M_PI * std::cos(0.5 * M_PI * t),
                          M_PI / 3.0 * (0.5 * M_PI) * (0.5 * M_PI) * std::sin(0.5 * M_PI * t));
        // j = 7
        qjt[6] = Vector3d(-M_PI / 4.0 * f1 + M_PI / 6.0 * f2 - M_PI / 6.0 * f3 - M_PI / 4.0 * f4,
                          -M_PI / 4.0 * fd1 + M_PI / 6.0 * fd2 - M_PI / 6.0 * fd3 - M_PI / 4.0 * fd4,
                          -M_PI / 4.0 * fdd1 + M_PI / 6.0 * fdd2 - M_PI / 6.0 * fdd3 - M_PI / 4.0 * fdd4);

        return qjt;
    }
} // namespace sorosimpp
