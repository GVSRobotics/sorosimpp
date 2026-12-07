#pragma once

// Shared contact scene for the contact tests, models/worlds/precurved_cantilever.world:
// a cantilevered soft rod along +x with a built-in downward rest curvature,
// over a floor plane. The rod's stress-free shape already droops toward the
// floor, so gravity presses it into a gentle sustained multi-point contact
// without the bending energy a straight cantilever would store. ground_z
// moves the floor (geometry 0).

#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <string>

namespace sorosimpp
{
    using namespace std;
    using namespace Eigen;

    struct ContactScene
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Linkage        S;
        CollisionModel cm;
        int            rod = Linkage::NO_PARENT;
        double         ground_z = -0.05;
    };

    inline ContactScene build_contact_scene(double ground_z = -0.05)
    {
        WorldOptions options;
        Matrix4d floor = Matrix4d::Identity();
        floor(2, 3) = ground_z;
        options.poses["floor"] = floor;
        LoadedWorld world = load_world(std::string(ROOT_DIR) + "/models/worlds/precurved_cantilever.world", options);
        ContactScene sc;
        sc.ground_z = ground_z;
        sc.rod = world.robot("rod").rod("rod");
        sc.S = std::move(world.linkage);
        sc.cm = std::move(world.collision);
        return sc;
    }
} // namespace sorosimpp
