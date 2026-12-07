#pragma once

// Shared visualization types and generalized-DOF helpers for the OpenGL viewer

#include "sorosimpp/math/types.hpp"
#include <array>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/parsing/MeshLoader.hpp"

namespace sorosimpp
{
    // A triangle mesh attached to a rod. Instances may share a mesh.
    struct VisualMeshInstance
    {
        int rod;                                  // rod index this attaches to
        double X = 1.0;                           // normalized abscissa on that rod (rigid joints: always 1)
        Matrix4d g_offset = Matrix4d::Identity();  // placement relative to that (rod, X) frame
        const TriangleMesh* mesh = nullptr;        // pre-loaded mesh (caller owns; must outlive the call)
        std::array<double, 3> color = {0.82, 0.82, 0.85};
    };

    // A rigid body spanning two rods via a fixed g_offset -- rigid *joint*
    // Rods carry no Link of their own, so this supplies one to render.
    struct RigidBodySegment
    {
        int after_rod;      // segment starts at after_rod's tip frame
        int before_rod;     // and ends at before_rod's base frame
        const Link* link;  // cross-section geometry (must outlive the call)
    };

    // A rigid body centered on one rod's own frame (e.g. a free joint's
    // hub), extruded +-link->length()/2 along its local X.
    struct RigidHub
    {
        int rod;            // whose tip frame to center this body on
        const Link* link;   // cross-section geometry; L = extent along local X
    };

    // One entry per active strain component of an elastic rod.
    struct DofComponent
    {
        std::string name;
        int local_start;
        std::vector<std::string> mode_labels;
    };

    // Per-local-dof category: rigid joint dof by name (rotation_x, ...),
    // elastic rod dof grouped by strain component (see DofComponent).
    std::vector<std::string> categorize_rigid_dof(const Rod& rod);
    std::vector<DofComponent> categorize_elastic_dof(const Rod& rod);
}
