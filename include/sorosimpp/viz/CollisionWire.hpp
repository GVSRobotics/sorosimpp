#pragma once

// Local-space edge wireframe for one collision geometry's Coal shape, drawn by
// Viewer's collision overlay. No OpenGL, so it lives in the core library
// (test_collision_model checks it headless).

#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <coal/collision_object.h>

namespace sorosimpp
{
    // A shape's own wireframe: vertices in the geometry's local frame plus the
    // edge index pairs to draw as line segments. Ring-based shapes (sphere/
    // cylinder/capsule/cone/ellipsoid) approximate their curved surface with
    // a fixed 16-point ring; polytopes (box, ConvexBase-decomposed pieces)
    // draw their real vertices + shared-face edges. Coal's curved shapes
    // (Cylinder/Capsule/Cone/TruncatedCone) are Z-axial, so the along-axis
    // coordinate is Z here.
    struct Wire
    {
        std::vector<Eigen::Vector3d> v;
        std::vector<std::pair<int, int>> e;
    };

    // Builds `shape`'s wireframe (local space -- caller transforms by the
    // geometry's own world pose, e.g. CollisionData::world_g[i]).
    Wire collision_wire(const coal::CollisionGeometry& shape);
}
