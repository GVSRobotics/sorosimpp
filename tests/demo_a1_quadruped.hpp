#pragma once

// Unitree A1 quadruped standing on a floor, models/worlds/a1_trot.world (the
// robot is its public URDF, BSD licensed, whose copy in models/robots is what
// the world's package://a1_description resolves to here; no meshes needed): a
// free-floating trunk and four 3-dof legs (hip ab/adduction about local x,
// thigh and calf flexion about local y), all 12 leg joints coordinate-
// controlled (q known, u the unknown reaction torque). No self-collision.
// trunk_height: height of the trunk frame at t = 0 (level, at the origin).

#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <array>
#include <string>

namespace sorosimpp
{
    using namespace std;
    using namespace Eigen;

    struct A1Leg
    {
        int hip_rod = Linkage::NO_PARENT, thigh_rod = Linkage::NO_PARENT, calf_rod = Linkage::NO_PARENT;
    };

    struct A1Quadruped
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        Linkage        S;
        CollisionModel cm;
        ContactParams  contact;   // the world's contact material
        int            trunk_rod = Linkage::NO_PARENT;
        std::array<A1Leg, 4> legs; // FR, FL, RR, RL
    };

    inline A1Quadruped build_a1_quadruped(double trunk_height)
    {
        WorldOptions options;
        options.package_dirs = {std::filesystem::path(ROOT_DIR) / "models" / "robots"}; // the URDF; no meshes needed
        Matrix4d base = Matrix4d::Identity();
        base(2, 3) = trunk_height;
        options.poses["a1"] = base;
        LoadedWorld world = load_world(std::string(ROOT_DIR) + "/models/worlds/a1_trot.world", options);
        const RobotInfo& a1 = world.robot("a1");
        A1Quadruped q;
        q.trunk_rod = a1.rod("trunk");
        const std::array<const char*, 4> names = {"FR", "FL", "RR", "RL"};
        for (int i = 0; i < 4; ++i)
        {
            const std::string leg = names[i];
            q.legs[i] = {a1.joint_rod(leg + "_hip_joint"), a1.joint_rod(leg + "_thigh_joint"),
                         a1.joint_rod(leg + "_calf_joint")};
        }
        q.contact = world.contact;
        q.S = std::move(world.linkage);
        q.cm = std::move(world.collision);
        return q;
    }
} // namespace sorosimpp
