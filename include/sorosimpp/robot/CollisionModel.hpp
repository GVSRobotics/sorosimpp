#pragma once

// CollisionModel: the convex shapes attached to a Linkage and the world, their contact
// materials, and the pairs to test. Built by the HURDF loader, or with add_link_collision /
// add_environment_primitive / build_rod_collision_geometries and then build_contact_pairs.

#include "sorosimpp/math/types.hpp"
#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <coal/fwd.hh> // shapes: include <coal/shape/geometric_shapes.h> where you make them

#include "sorosimpp/robot/ContactMaterial.hpp"
#include "sorosimpp/robot/Joint.hpp"

namespace sorosimpp
{
    // The convex shape of one geometry: any Coal shape (coal::Sphere, coal::Capsule,
    // coal::Cylinder, coal::Cone, coal::TruncatedCone, coal::Ellipsoid, coal::Halfspace,
    // coal::ConvexBase, ...). Rectangular rod cells are a coal::ConvexBase of 8 vertices.
    using ShapePtr = std::shared_ptr<coal::CollisionGeometry>;

    // An unbounded shape, with no finite AABB: coal::Halfspace (solid, n.x <= d) or
    // coal::Plane (the two-sided sheet n.x = d). Environment-only; the broadphase
    // tests a box's distance to its surface instead of a box overlap.
    bool is_unbounded_shape(const coal::CollisionGeometry& shape);

    // Dual-discretization frame at collision point X, attached to the joint at
    // the preceding computational point Xs[k]. Its Zanna sub-segment [Xs[k], X]
    // gives:
    //   g = joints[parent_joint].global.g * g_offset_joint * sub(q_rod)
    //   J = Ad(sub^-1) * (Ad(g_offset_joint^-1) * J_parent + S_sub)
    // For k == 0, g_offset_joint is the first joint's offset; otherwise it is
    // identity. `sub` integrates its own interval, and
    // its exact Jacobian (and derivatives) must be computed through `sub`.
    struct CollisionFrame
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        int      parent_joint        = -1;
        Matrix4d g_offset_joint      = Matrix4d::Identity(); // joints[rod_first_joint].g_offset when k == 0, else I
        Matrix6d Ad_offset_joint_inv = Matrix6d::Identity(); // Ad(g_offset_joint^-1)
        Joint    sub;                                        // [Xs[k], X], h = (X - Xs[k]) * L
        int      q_start             = 0;                    // the rod's coordinates
        int      n_dof               = 0;
        int      n_dof_total                = 0;                    // the Linkage's total dof (J's width)
    };

    using CollisionFrameVector = std::vector<CollisionFrame, aligned_allocator<CollisionFrame>>;

    // One convex body, rigidly welded to a joint's X=1 frame, or to a
    // collision frame when frame >= 0:
    //   world pose = data.joints[parent_joint].global.g * g_offset   (frame == -1)
    //   world pose = frame_g[frame] * g_offset                        (frame >= 0)
    // parent_joint == -1 with frame == -1 is a world-fixed geometry (world pose ==
    // g_offset). rod/cell/X: a soft rod's geometries, cell = index of the collision
    // point along the rod, X = that point's normalized abscissa.
    struct CollisionGeometry
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        ShapePtr shape;
        int      parent_joint = -1;              // index into Linkage::joints; -1 == world
        Matrix4d g_offset     = Matrix4d::Identity();
        std::optional<ContactParams> material;        // contact material; empty = the solver's default
        int      frame = -1;                     // index into CollisionModel::frames; -1 == the joint's frame
        int      rod   = -1;                     // Linkage::rods index for a soft-rod cell, else -1
        int      cell  = -1;                     // collision point index along that rod
        double   X     = -1.0;                   // that point's normalized abscissa

        // True for an obstacle fixed in the world.
        bool world_fixed() const { return parent_joint < 0 && frame < 0; }
    };

    using CollisionGeometryVector = std::vector<CollisionGeometry, aligned_allocator<CollisionGeometry>>;

    // A geometry pair (indices into geometries, A < B) that narrowphase should test.
    struct ContactPair
    {
        int A = -1;
        int B = -1;
    };

    // A Linkage's collision geometry: a flat geometry list plus the filtered
    // contact pair list (per-pair warm states are added on top). Pure data --
    // world poses are resolved by the algorithms/ layer against a solved
    // LinkageData. Built once alongside the Linkage.
    struct CollisionModel
    {
        CollisionGeometryVector    geometries;
        CollisionFrameVector frames;  // dual-discretization collision points (see CollisionFrame)
        std::vector<ContactPair>  pairs;

        // Manually-disabled pairs, honoured by build_contact_pairs on top of the
        // automatic same-body / adjacent-body / env-env filter. Joint pairs
        // exclude every geometry pair welded to those two joints (SRDF-style, and
        // stable across geometry edits); geometry pairs are one-off (a -1 joint /
        // world geometry is a valid endpoint in either).
        std::set<std::pair<int, int>> disabled_joint_pairs;
        std::set<std::pair<int, int>> disabled_geometry_pairs;

        // No contact between the geometries of joints a and b (call before build_contact_pairs).
        void disable_joint_pair(int a, int b) { disabled_joint_pairs.emplace(std::min(a, b), std::max(a, b)); }
        // No contact between geometries a and b (call before build_contact_pairs).
        void disable_geometry_pair(int a, int b) { disabled_geometry_pairs.emplace(std::min(a, b), std::max(a, b)); }

        // Contact materials. A geometry's material applies to every contact it is
        // part of; a pair's parameters are combine_contact_params of its two
        // geometries' materials (a geometry without one uses the solver default). A
        // pair override replaces that combination for one geometry pair.
        std::map<std::pair<int, int>, ContactParams> pair_params; // key (min, max) geometry index
        std::vector<std::optional<ContactParams>> pair_override;  // per entry of `pairs`, precomputed from pair_params
        // The contact material of one geometry.
        void set_geometry_contact_params(int geometry, const ContactParams& p) { geometries[geometry].material = p; }
        // The parameters of one geometry pair, in place of the combined materials.
        void set_pair_contact_params(int a, int b, const ContactParams& p)
        {
            const int lo = std::min(a, b), hi = std::max(a, b);
            pair_params[{lo, hi}] = p;
            for (std::size_t i = 0; i < pairs.size() && i < pair_override.size(); ++i) // already built: update in place
                if (pairs[i].A == lo && pairs[i].B == hi)
                    pair_override[i] = p;
        }
        // Remove a pair override: the pair goes back to combining its geometries' materials.
        void clear_pair_contact_params(int a, int b)
        {
            const int lo = std::min(a, b), hi = std::max(a, b);
            pair_params.erase({lo, hi});
            for (std::size_t i = 0; i < pairs.size() && i < pair_override.size(); ++i)
                if (pairs[i].A == lo && pairs[i].B == hi)
                    pair_override[i].reset();
        }

        // World-fixed obstacle (ground plane, static box, ...). Returns its index.
        int add_environment_primitive(ShapePtr shape, const Matrix4d& g_world = Matrix4d::Identity())
        {
            return add_geometry(-1, g_world, std::move(shape));
        }

        // The same, from a Coal shape value: add_environment_primitive(coal::Halfspace(n, d)).
        // Allocated with new, not make_shared, for the shape's aligned operator new.
        template <class Shape, class = std::enable_if_t<std::is_base_of<coal::CollisionGeometry, Shape>::value>>
        int add_environment_primitive(Shape shape, const Matrix4d& g_world = Matrix4d::Identity())
        {
            return add_environment_primitive(ShapePtr(new Shape(std::move(shape))), g_world);
        }

        // Shape welded to joints[joint]'s X=1 frame at g_offset, for hand-placed
        // rigid-link geometry and imported mesh pieces. Returns its index.
        // A soft rod's shapes: build_rod_collision_geometries.
        int add_link_collision(int joint, const Matrix4d& g_offset, ShapePtr shape)
        {
            if (joint < 0) throw std::invalid_argument("add_link_collision: joint index must be >= 0");
            return add_geometry(joint, g_offset, std::move(shape));
        }

        // The same, from a Coal shape value.
        template <class Shape, class = std::enable_if_t<std::is_base_of<coal::CollisionGeometry, Shape>::value>>
        int add_link_collision(int joint, const Matrix4d& g_offset, Shape shape)
        {
            return add_link_collision(joint, g_offset, ShapePtr(new Shape(std::move(shape))));
        }

        // Shape welded to collision frame `frame` at g_offset. Returns its index.
        int add_frame_collision(int frame, const Matrix4d& g_offset, ShapePtr shape)
        {
            const int p = add_geometry(frames.at(frame).parent_joint, g_offset, std::move(shape));
            geometries[p].frame = frame;
            return p;
        }

    private:
        int add_geometry(int joint, const Matrix4d& g_offset, ShapePtr shape);
    };

    class Linkage;

    // Emplaces a soft rod's collision geometries, one cell per collision point,
    // X=0 and X=1 included. Point i's cell spans [(X[i-1]+X[i])/2,
    // (X[i]+X[i+1])/2]; the end cells run to the rod ends, so the rod is
    // covered end to end. `points` selects the collision points:
    //   no value (default): dual discretization off -- the rod's computational
    //                points Xs, each cell welded to its point's joint frame
    //                (point 0: the parent joint's X=1 frame times the rod's
    //                mounting offset; for a rod rooted at the world, an
    //                environment geometry);
    //   N (>= 2):    dual discretization -- N equally spaced points including
    //                X=0 and X=1, each one a CollisionFrame hanging off the
    //                computational point at or below it (a point on a
    //                computational point uses that point's joint frame directly).
    // Matches the HURDF <collision points="..."/>: attribute absent -> no value.
    // Circular section -> coal::Cylinder or coal::TruncatedCone, rectangular ->
    // coal::ConvexBase (a box or, tapering, a frustum). No-op for a rigid rod.
    void build_rod_collision_geometries(const Linkage& linkage, CollisionModel& cm, int rod,
                                  std::optional<int> points = std::nullopt);

    // The same on explicit collision points X (normalized, increasing, in [0, 1],
    // any spacing); the end cells run to the rod ends.
    void build_rod_collision_geometries(const Linkage& linkage, CollisionModel& cm, int rod, const VectorXd& X);

    // One more geometry on a collision point of soft rod `rod` (a spacer disk or
    // another rigid body the rod carries there), after build_rod_collision_geometries:
    // welded at g_offset to the frame of the point at normalized abscissa X (its
    // joint or CollisionFrame, the one the point's cell is on), with that point's
    // cell index. Throws when the rod has no collision point at X. Returns its index.
    int add_rod_collision(const Linkage& linkage, CollisionModel& cm, int rod, double X,
                        const Matrix4d& g_offset, ShapePtr shape);

    // Neighbouring geometries: geometries of the same or consecutive collision points
    // of one soft rod, or geometries on joints one edge apart (from
    // joints[].parent_joint).
    bool geometries_adjacent(const Linkage& linkage, const CollisionModel& cm, int a, int b);

    // (Re)builds cm.pairs: every geometry pair minus same-body, adjacent
    // (geometries_adjacent), environment-environment, and any pair in
    // cm.disabled_{joint,geometry}_pairs. Two cells of one rod are tested by cell
    // index alone (adjacent cells skipped, all others kept). Call after all
    // geometries are added and any disable*Pair() calls.
    void build_contact_pairs(const Linkage& linkage, CollisionModel& cm);

} // namespace sorosimpp
