#include "sorosimpp/robot/CollisionModel.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

#include <coal/shape/geometric_shapes.h>

#include "sorosimpp/robot/Linkage.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // Coal's curved shapes use local +Z; the rod axis is joint-local +X.
        // ZTO_X aligns the axes, while ZTO_NEG_X also reverses the ends when the
        // tapered segment's larger radius is at its hi side.
        const Matrix3d ZTO_X    = (Matrix3d() << 0, 0, 1, 0, 1, 0, -1, 0, 0).finished();
        const Matrix3d ZTO_NEG_X = (Matrix3d() << 0, 0, -1, 0, 1, 0, 1, 0, 0).finished();

        // Eight corners of a rectangular frustum, axial along local +X and
        // centred at the segment midpoint. Qhull derives the hull topology.
        shared_ptr<vector<coal::Vec3s>> rect_frustum_vertices(double h_lo, double w_lo,
                                                            double h_hi, double w_hi, double L)
        {
            auto pts = make_shared<vector<coal::Vec3s>>();
            pts->reserve(8);
            const double half_L = 0.5 * L;
            for (double sx : {-1.0, 1.0})
            {
                const double h = (sx < 0.0) ? h_lo : h_hi;
                const double w = (sx < 0.0) ? w_lo : w_hi;
                for (double sy : {-1.0, 1.0})
                    for (double sz : {-1.0, 1.0})
                        pts->emplace_back(sx * half_L, sy * 0.5 * w, sz * 0.5 * h); // w along y, h along z
            }
            return pts;
        }

        // Build a rectangular box or frustum from its eight corners via Qhull.
        // It is already in the joint-local X-axial frame.
        ShapePtr make_rect_segment(double h_lo, double w_lo, double h_hi, double w_hi, double L)
        {
            auto pts = rect_frustum_vertices(h_lo, w_lo, h_hi, w_hi, L);
            coal::ConvexBase* hull = coal::ConvexBase::convexHull(pts, 8, /*keepTriangles=*/false);
            return ShapePtr(hull);
        }
    } // namespace

    bool is_unbounded_shape(const coal::CollisionGeometry& shape)
    {
        const coal::NODE_TYPE t = shape.getNodeType();
        return t == coal::GEOM_HALFSPACE || t == coal::GEOM_PLANE;
    }

    int CollisionModel::add_geometry(int joint, const Matrix4d& g_offset, ShapePtr shape)
    {
        shape->computeLocalAABB(); // fills shape->aabb_local, read every step by compute_collision_update
        geometries.push_back(CollisionGeometry{std::move(shape), joint, g_offset});
        return static_cast<int>(geometries.size()) - 1;
    }

    void build_rod_collision_geometries(const Linkage& linkage, CollisionModel& cm, int rod, optional<int> points)
    {
        const Rod& r = linkage.rods[rod].rod;
        if (r.is_rigid_joint)
            return;
        // N equally spaced points include both ends, spacing 1/(N-1): N >= 2.
        if (points && *points < 2)
            throw std::invalid_argument("build_rod_collision_geometries: points must be >= 2 "
                                        "(no value: the computational points)");

        const VectorXd& Xs = r.integration_points();
        const int n_ip = r.num_integration_points();

        // Collision points: the computational points (dual discretization off),
        // or *points equally spaced.
        const int n = points ? *points : n_ip;
        VectorXd X(n);
        if (!points)
            X = Xs;
        else
            for (int i = 0; i < n; ++i)
                X(i) = Xs(0) + (Xs(n_ip - 1) - Xs(0)) * static_cast<double>(i) / (n - 1);
        build_rod_collision_geometries(linkage, cm, rod, X);
    }

    void build_rod_collision_geometries(const Linkage& linkage, CollisionModel& cm, int rod, const VectorXd& X)
    {
        const Rod& r = linkage.rods[rod].rod;
        if (r.is_rigid_joint)
            return;
        const VectorXd& Xs = r.integration_points();
        const int n_ip = r.num_integration_points();
        const double L = r.length();
        const int j0 = linkage.rod_first_joint[rod]; // joints index of segment 0's joint
        const auto& geom = r.link.geometry;
        const int n = static_cast<int>(X.size());
        if (n < 1)
            throw std::invalid_argument("build_rod_collision_geometries: no collision points");
        for (int i = 0; i < n; ++i)
            if (X(i) < Xs(0) - 1e-12 || X(i) > Xs(n_ip - 1) + 1e-12 || (i > 0 && X(i) <= X(i - 1)))
                throw std::invalid_argument("build_rod_collision_geometries: points must increase within [0, 1]");

        // Computational point 0 (X=0) is the parent joint's X=1 frame times
        // segment 0's mounting offset; point k >= 1 is joint j0+k-1's X=1 frame.
        const auto& node0 = linkage.joints[j0];
        const int base_joint = node0.parent_joint;
        const Matrix4d g_base = node0.is_offset ? node0.g_offset : Matrix4d::Identity();
        auto point_joint = [&](int k) { return (k == 0) ? base_joint : j0 + (k - 1); };

        for (int i = 0; i < n; ++i)
        {
            // The end cells run to the rod ends (where the end points sit unless X is given).
            const double lo = (i == 0) ? Xs(0) : 0.5 * (X(i - 1) + X(i));
            const double hi = (i + 1 == n) ? Xs(n_ip - 1) : 0.5 * (X(i) + X(i + 1));
            const double mid = 0.5 * (lo + hi);
            const double Lseg = (hi - lo) * L;

            // Computational point k at or just below X(i).
            int k = 0;
            while (k + 1 < n_ip && Xs(k + 1) <= X(i) + 1e-12)
                ++k;
            const bool on_point = std::abs(X(i) - Xs(k)) <= 1e-12;

            Matrix4d g_offset = Matrix4d::Identity();
            ShapePtr shape;

            switch (geom.type)
            {
            case CrossSectionType::Circular:
            {
                const double r_lo = geom.radius(lo);
                const double r_hi = geom.radius(hi);
                if (std::abs(r_lo - r_hi) <= 1e-9 * std::max({r_lo, r_hi, 1.0}))
                {
                    shape = ShapePtr(new coal::Cylinder(geom.radius(mid), Lseg));
                    g_offset.topLeftCorner<3, 3>() = ZTO_X;
                }
                else if (r_lo >= r_hi)
                {
                    // larger radius at the lo (-L/2) end: Coal's own bottom-at-
                    // -halfLength convention already lines up under ZTO_X.
                    shape = ShapePtr(new coal::TruncatedCone(r_lo, r_hi, Lseg));
                    g_offset.topLeftCorner<3, 3>() = ZTO_X;
                }
                else
                {
                    // larger radius at the hi (+L/2) end: construct with it as
                    // R_bottom (Coal's convention) and use the axis-reversing
                    // rotation so R_bottom still lands at the hi end.
                    shape = ShapePtr(new coal::TruncatedCone(r_hi, r_lo, Lseg));
                    g_offset.topLeftCorner<3, 3>() = ZTO_NEG_X;
                }
                break;
            }
            case CrossSectionType::Rectangular:
                shape = make_rect_segment(geom.height(lo), geom.width(lo),
                                        geom.height(hi), geom.width(hi), Lseg);
                break;
            default:
                throw std::runtime_error(
                    "build_rod_collision_geometries: only Circular and Rectangular cross-sections are supported");
            }

            g_offset(0, 3) = (mid - X(i)) * L; // point i's frame sits at X[i]; centre the shape on [lo,hi]

            int p;
            if (on_point)
            {
                const int joint = point_joint(k);
                if (k == 0)
                    g_offset = g_base * g_offset; // point 0 hangs off the parent joint
                p = (joint < 0) ? cm.add_environment_primitive(std::move(shape), g_offset)
                                : cm.add_link_collision(joint, g_offset, std::move(shape));
            }
            else
            {
                // Zanna sub-segment [Xs[k], X(i)] of the rod, as Rod::build_joints
                // builds a segment, with its own Zanna points inside [Xs[k], X(i)]
                // (see CollisionFrame for this choice and its derivatives).
                CollisionFrame fr;
                fr.parent_joint = point_joint(k);
                fr.g_offset_joint = (k == 0) ? g_base : Matrix4d::Identity();
                fr.Ad_offset_joint_inv = Adjoint_SE3(inverse_SE3(fr.g_offset_joint));
                fr.sub = r.segment_joint(Xs(k), X(i), linkage.zanna_order);
                fr.q_start = node0.q_start;
                fr.n_dof = node0.n_dof;
                fr.n_dof_total = linkage.dof();
                cm.frames.push_back(fr);
                p = cm.add_frame_collision(static_cast<int>(cm.frames.size()) - 1, g_offset, std::move(shape));
            }
            cm.geometries[p].rod = rod;
            cm.geometries[p].cell = i;
            cm.geometries[p].X = X(i);
        }
    }

    int add_rod_collision(const Linkage& linkage, CollisionModel& cm, int rod, double X,
                        const Matrix4d& g_offset, ShapePtr shape)
    {
        for (int p = 0; p < static_cast<int>(cm.geometries.size()); ++p)
        {
            const CollisionGeometry& cell = cm.geometries[p];
            if (cell.rod != rod || cell.cell < 0 || std::abs(cell.X - X) > 1e-9)
                continue;
            const int frame = cell.frame, joint = cell.parent_joint, index = cell.cell;
            int q;
            if (frame >= 0) // the point's CollisionFrame
                q = cm.add_frame_collision(frame, g_offset, std::move(shape));
            else
            {
                // A computational point: its joint frame; point 0 is the parent
                // joint's X=1 frame times the rod's mounting offset (the world for a
                // world-rooted rod).
                const auto& node0 = linkage.joints[linkage.rod_first_joint[rod]];
                const bool base = std::abs(X - linkage.rods[rod].rod.integration_points()(0)) <= 1e-12;
                const Matrix4d g = (base && node0.is_offset) ? Matrix4d(node0.g_offset * g_offset) : g_offset;
                q = (joint < 0) ? cm.add_environment_primitive(std::move(shape), g)
                                : cm.add_link_collision(joint, g, std::move(shape));
            }
            cm.geometries[q].rod = rod;
            cm.geometries[q].cell = index;
            cm.geometries[q].X = X;
            return q;
        }
        throw std::invalid_argument("add_rod_collision: rod " + std::to_string(rod) +
                                    " has no collision point at X = " + std::to_string(X));
    }

    bool geometries_adjacent(const Linkage& linkage, const CollisionModel& cm, int a, int b)
    {
        const CollisionGeometry& pa = cm.geometries[a];
        const CollisionGeometry& pb = cm.geometries[b];
        if (pa.rod >= 0 && pa.rod == pb.rod)
            return std::abs(pa.cell - pb.cell) <= 1; // the same cell: a point's rod cell and what it carries
        const int ja = pa.parent_joint, jb = pb.parent_joint;
        if (ja < 0 || jb < 0 || ja == jb)
            return false; // a world geometry is jointed to nothing
        return linkage.joints[ja].parent_joint == jb || linkage.joints[jb].parent_joint == ja;
    }

    void build_contact_pairs(const Linkage& linkage, CollisionModel& cm)
    {
        const auto& geometries = cm.geometries;
        const int n = static_cast<int>(geometries.size());

        const bool has_disables = !cm.disabled_joint_pairs.empty() || !cm.disabled_geometry_pairs.empty();

        cm.pairs.clear();
        for (int a = 0; a < n; ++a)
        {
            const int ja = geometries[a].parent_joint;
            for (int b = a + 1; b < n; ++b)
            {
                const int jb = geometries[b].parent_joint;
                if (geometries[a].world_fixed() && geometries[b].world_fixed()) continue; // environment vs environment
                const bool same_rod = geometries[a].rod >= 0 && geometries[a].rod == geometries[b].rod;
                if (!same_rod && ja >= 0 && ja == jb) continue; // same body
                if (geometries_adjacent(linkage, cm, a, b)) continue; // neighbouring cells / bodies one joint apart
                if (has_disables)
                {
                    if (cm.disabled_geometry_pairs.count({a, b})) continue;
                    if (cm.disabled_joint_pairs.count({std::min(ja, jb), std::max(ja, jb)})) continue;
                }
                cm.pairs.push_back({a, b});
            }
        }

        // Precompute per-pair material overrides (read by index at assembly).
        cm.pair_override.assign(cm.pairs.size(), std::nullopt);
        for (size_t i = 0; i < cm.pairs.size(); ++i)
        {
            const auto it = cm.pair_params.find({cm.pairs[i].A, cm.pairs[i].B});
            if (it != cm.pair_params.end())
                cm.pair_override[i] = it->second;
        }
    }

} // namespace sorosimpp
