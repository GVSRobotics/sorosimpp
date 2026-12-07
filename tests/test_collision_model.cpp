// CollisionModel builders + build_contact_pairs + compute_collision_update.

#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

#include <coal/collision.h>
#include <coal/shape/geometric_shapes.h>

#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/math/LieBrary.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/viz/CollisionWire.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "demo_linkage.hpp"
#include "demo_serial_soft_robot.hpp"
#include "check.hpp"

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace
{
    template <class Shape>
    const Shape* shape_as(const CollisionGeometry& p) { return dynamic_cast<const Shape*>(p.shape.get()); }

} // namespace

static int run();

int main()
{
    try { return run(); }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "test_collision_model FAILED: %s\n", e.what());
        return 1;
    }
}

static int run()
{
    // ---- manual builders --------------------------------------------------
    {
        CollisionModel cm;
        const int g  = cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0));
        const int cap = cm.add_link_collision(3, Matrix4d::Identity(), coal::Capsule(0.04, 0.3));
        assert(g == 0 && cap == 1);
        assert(cm.geometries.size() == 2);
        assert(cm.geometries[g].parent_joint == -1);
        assert(cm.geometries[cap].parent_joint == 3);
        assert(shape_as<coal::Halfspace>(cm.geometries[g]));
        assert(shape_as<coal::Capsule>(cm.geometries[cap]));

        CollisionModel moved = std::move(cm); // move-only container (shared_ptr shapes moved along)
        assert(moved.geometries.size() == 2);
    }

    // ---- build_rod_collision_geometries on the demo's tapering circular rod ----
    {
        SerialSoftRobot demo = build_serial_soft_robot();

        const int rod = demo.soft_rod;
        const Rod& r = demo.S.rods[rod].rod;
        const int n_ip = r.num_integration_points();
        const double L = r.length();
        const int j0 = demo.S.rod_first_joint[rod];
        const int j1 = demo.S.rod_last_joint[rod];

        CollisionModel cm;
        build_rod_collision_geometries(demo.S, cm, rod);

        std::printf("soft rod: n_ip=%d  L=%.3f  joints [%d..%d]  -> %zu geometries\n",
                    n_ip, L, j0, j1, cm.geometries.size());

        // one geometry per computational point; point 0 hangs off the rod's parent joint
        const auto& node0 = demo.S.joints[j0];
        require(node0.parent_joint >= 0, "serial demo's soft rod should sit on a rigid link");
        require(static_cast<int>(cm.geometries.size()) == n_ip, "one geometry per computational point");
        const Matrix4d g_base = node0.is_offset ? node0.g_offset : Matrix4d::Identity();

        double span_sum = 0.0;
        double prev_Rbot = 1e9;
        for (int k = 0; k < static_cast<int>(cm.geometries.size()); ++k)
        {
            const CollisionGeometry& p = cm.geometries[k];
            if (k == 0)
                require(p.parent_joint == node0.parent_joint, "X=0 geometry must weld to the parent joint");
            else
                require(p.parent_joint == j0 + k - 1 && p.parent_joint <= j1, "point k welds to joint j0+k-1");
            // shape pose in point k's own frame
            const Matrix4d g_loc = (k == 0) ? Matrix4d(inverse_SE3(g_base) * p.g_offset) : p.g_offset;

            const auto* tc = shape_as<coal::TruncatedCone>(p);
            assert(tc && "tapering circular section -> TruncatedCone");
            assert(tc->radiusBottom > tc->radiusTop && tc->radiusTop >= 0.0);
            assert(tc->radiusBottom <= prev_Rbot + 1e-12); // radius decreases along the rod
            prev_Rbot = tc->radiusBottom;
            span_sum += 2.0 * tc->halfLength;

            // Coal's TruncatedCone axis is local Z; build_rod_collision_geometries
            // reorients it onto the joint's local X (the rod's axis).
            // r decreases toward +X here (no flip), so it's the plain Z->X
            // rotation, translation only in x.
            const Matrix3d Rg = g_loc.topLeftCorner<3, 3>();
            assert((Rg * Vector3d::UnitZ()).isApprox(Vector3d::UnitX(), 1e-12));
            assert(Rg.isUnitary(1e-12)); // still a proper rotation
            assert((std::abs(g_loc(1, 3)) < 1e-12 && std::abs(g_loc(2, 3)) < 1e-12));

            // the end geometries start/stop exactly at the rod ends (point 0 at X=0, last at X=L)
            const double Xk = r.integration_points()(k) * L;
            if (k == 0)
                require(std::abs(g_loc(0, 3) - tc->halfLength) < 1e-12, "X=0 geometry must start at X=0");
            if (k + 1 == n_ip)
                require(std::abs(Xk + g_loc(0, 3) + tc->halfLength - L) < 1e-12, "tip geometry must end at X=L");
        }
        // segments tile [0, 1] exactly -> lengths sum to the rod length
        std::printf("  sum of segment lengths = %.9f  (rod L = %.9f)\n", span_sum, L);
        assert(std::abs(span_sum - L) < 1e-9);
    }

    // ---- build_rod_collision_geometries on a tapering RECTANGULAR rod ----------
    {
        DemoLinkage demo = build_demo_linkage();

        const int rod = demo.soft_body_rod; // Rectangular, h/w both linear(big -> small)
        const Rod& r = demo.S.rods[rod].rod;
        const int n_ip = r.num_integration_points();
        const double L = r.length();

        CollisionModel cm;
        build_rod_collision_geometries(demo.S, cm, rod);
        require(static_cast<int>(cm.geometries.size()) == n_ip, "one geometry per computational point");

        double span_sum = 0.0;
        double prev_cross = 1e9;
        for (const CollisionGeometry& p : cm.geometries)
        {
            const auto* poly = shape_as<coal::ConvexBase>(p);
            assert(poly && "rectangular section -> ConvexBase");
            assert(poly->num_points == 8 && "a rect frustum has 8 corners");

            // split the 8 corners into the two caps by local x, compare y/z extents
            double xlo = 1e9, xhi = -1e9;
            for (unsigned int vi = 0; vi < poly->num_points; ++vi)
            {
                const Vector3d v = (*poly->points)[vi];
                xlo = std::min(xlo, v.x()); xhi = std::max(xhi, v.x());
            }
            span_sum += xhi - xlo;
            const double xmid = 0.5 * (xlo + xhi);
            double lo_y = 0, lo_z = 0, hi_y = 0, hi_z = 0;
            for (unsigned int vi = 0; vi < poly->num_points; ++vi)
            {
                const Vector3d v = (*poly->points)[vi];
                if (v.x() < xmid) { lo_y = std::max(lo_y, std::abs(v.y())); lo_z = std::max(lo_z, std::abs(v.z())); }
                else              { hi_y = std::max(hi_y, std::abs(v.y())); hi_z = std::max(hi_z, std::abs(v.z())); }
            }
            assert(hi_y <= lo_y + 1e-12 && hi_z <= lo_z + 1e-12); // section shrinks toward +X
            const double cross = lo_y * lo_z;
            assert(cross <= prev_cross + 1e-12);                   // and shrinks along the rod
            prev_cross = cross;
        }
        std::printf("rect rod: n_ip=%d  L=%.3f  -> %zu ConvexBase geometries, sum span = %.9f\n",
                    n_ip, L, cm.geometries.size(), span_sum);
        assert(std::abs(span_sum - L) < 1e-9);
    }

    // ---- collision frames: a frame built from a rod segment's own joint IS ----
    // ---- that joint (pose and Jacobian to machine precision) ----------------
    for (bool use_demo_linkage : {false, true})
    {
        SerialSoftRobot serial = build_serial_soft_robot();
        DemoLinkage branched = build_demo_linkage();
        Linkage& S = use_demo_linkage ? branched.S : serial.S;
        const int rod = use_demo_linkage ? branched.soft_body_rod : serial.soft_rod;
        const int j0 = S.rod_first_joint[rod], j1 = S.rod_last_joint[rod];
        const auto& node0 = S.joints[j0];

        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), -100.0)); // 0
        for (int j = j0; j <= j1; ++j)
        {
            CollisionFrame fr;
            fr.parent_joint = S.joints[j].parent_joint;
            fr.g_offset_joint = S.joints[j].is_offset ? S.joints[j].g_offset : Matrix4d::Identity();
            fr.Ad_offset_joint_inv = Adjoint_SE3(inverse_SE3(fr.g_offset_joint));
            fr.sub = S.joints[j].joint;
            fr.q_start = node0.q_start; fr.n_dof = node0.n_dof; fr.n_dof_total = S.dof();
            cm.frames.push_back(fr);
            cm.add_frame_collision(static_cast<int>(cm.frames.size()) - 1, Matrix4d::Identity(),
                                 ShapePtr(new coal::Sphere(0.01)));
        }
        build_contact_pairs(S, cm);

        LinkageData data(S);
        for (int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.04 * std::sin(1.3 * i + 0.2);
        inverse_dynamics_forward_jacobian(S, data);
        CollisionData cd(cm);
        compute_collision_update(cm, data, cd);
        compute_broadphase(cm, cd, 1e6);
        for (size_t i = 0; i < cd.broadphase_active_pairs.size(); ++i)
            cd.contacts[i].in_contact = true; // mark every frame as in contact
        compute_frame_jacobians(cm, data, cd);

        double eg = 0.0, e_J = 0.0;
        for (int j = j0; j <= j1; ++j)
        {
            const int f = j - j0;
            require(cd.frame_J_valid[f], "frame Jacobian of an in-contact geometry not computed");
            eg = std::max(eg, (cd.frame_g[f] - data.joints[j].global.g).cwiseAbs().maxCoeff());
            e_J = std::max(e_J, (cd.frame_J[f] - data.joints[j].global.J).cwiseAbs().maxCoeff());
        }
        std::printf("collision frames == rod joints (%s, parent %d): max |dg| = %.2e, |dJ| = %.2e\n",
                    use_demo_linkage ? "branched" : "serial", node0.parent_joint, eg, e_J);
        require(eg < 1e-12 && e_J < 1e-10, "collision frame does not reproduce its rod joint");
    }

    // ---- dual discretization: equally spaced cells, FD-checked frames --------
    for (bool use_demo_linkage : {false, true})
    {
        SerialSoftRobot serial = build_serial_soft_robot();
        DemoLinkage branched = build_demo_linkage();
        Linkage& S = use_demo_linkage ? branched.S : serial.S;
        const int rod = use_demo_linkage ? branched.soft_body_rod : serial.soft_rod;
        const Rod& r = S.rods[rod].rod;
        const double L = r.length();
        const int points = 2 * r.num_integration_points() + 3; // off the computational points except X = 0, 1

        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), -100.0)); // 0
        build_rod_collision_geometries(S, cm, rod, points);
        const int n = static_cast<int>(cm.geometries.size());
        require(n == points + 1, "one geometry per collision point");
        // a collision point on a computational point reuses its joint; every other is a frame
        int on_points = 0;
        for (int i = 0; i < points; ++i)
        {
            const double Xi = static_cast<double>(i) / (points - 1);
            for (int k = 0; k < r.num_integration_points(); ++k)
                if (std::abs(r.integration_points()(k) - Xi) <= 1e-12) { ++on_points; break; }
        }
        require(on_points >= 2 && static_cast<int>(cm.frames.size()) == points - on_points,
                "collision points off the computational points are frames");
        for (int p = 1; p < n; ++p)
        {
            const bool is_frame = cm.geometries[p].frame >= 0;
            const double Xi = static_cast<double>(p - 1) / (points - 1);
            bool on = false;
            for (int k = 0; k < r.num_integration_points(); ++k)
                on = on || std::abs(r.integration_points()(k) - Xi) <= 1e-12;
            require(is_frame != on, "frame iff off a computational point");
        }

        // cells tile the rod, equally spaced (end cells half length)
        const double h = L / (points - 1);
        double span = 0.0;
        for (int p = 1; p < n; ++p)
        {
            const CollisionGeometry& px = cm.geometries[p];
            require(px.rod == rod && px.cell == p - 1, "rod cell indices");
            const coal::CollisionGeometry* g = px.shape.get();
            double len = 0.0;
            if (const auto* c = dynamic_cast<const coal::Cylinder*>(g)) len = 2.0 * c->halfLength;
            else if (const auto* t = dynamic_cast<const coal::TruncatedCone*>(g)) len = 2.0 * t->halfLength;
            else
            {
                const auto* hull = dynamic_cast<const coal::ConvexBase*>(g);
                require(hull != nullptr, "unexpected rod cell shape");
                double xlo = 1e9, xhi = -1e9;
                for (unsigned int vi = 0; vi < hull->num_points; ++vi)
                {
                    xlo = std::min(xlo, (*hull->points)[vi].x());
                    xhi = std::max(xhi, (*hull->points)[vi].x());
                }
                len = xhi - xlo;
            }
            const bool end = (p == 1 || p == n - 1);
            require(std::abs(len - (end ? 0.5 * h : h)) < 1e-12, "equally spaced cells");
            span += len;
        }
        require(std::abs(span - L) < 1e-12, "cells cover the rod end to end");

        // same-rod pairs: adjacent cells skipped, every other cell pair kept
        build_contact_pairs(S, cm);
        auto kept = [&](int a, int b) {
            for (const ContactPair& pr : cm.pairs)
                if (pr.A == a && pr.B == b) return true;
            return false;
        };
        for (int a = 1; a < n; ++a)
            for (int b = a + 1; b < n; ++b)
                require(kept(a, b) == (b - a > 1), "same-rod cell pair filter");

        LinkageData data(S);
        for (int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.05 * std::cos(0.7 * i + 0.3);
        inverse_dynamics_forward_jacobian(S, data);
        CollisionData cd(cm);
        compute_collision_update(cm, data, cd);
        compute_broadphase(cm, cd, 1e6);
        for (size_t i = 0; i < cd.broadphase_active_pairs.size(); ++i)
            cd.contacts[i].in_contact = true;
        compute_frame_jacobians(cm, data, cd);

        // FD: d(world_g[p])/dq_d == world_g[p] * hat(Jp.col(d)), Jp = geometry_body_jacobian
        const double hq = 1e-6;
        double fd_max = 0.0;
        Matrix<double, 6, Dynamic> Jp(6, S.dof());
        LinkageData dp(S), dm(S);
        CollisionData cdp(cm), cdm(cm);
        for (int d = 0; d < S.dof(); ++d)
        {
            dp.q = data.q; dp.q(d) += hq;
            dm.q = data.q; dm.q(d) -= hq;
            inverse_dynamics_forward_jacobian(S, dp); compute_collision_update(cm, dp, cdp);
            inverse_dynamics_forward_jacobian(S, dm); compute_collision_update(cm, dm, cdm);
            for (int p = 1; p < n; ++p)
            {
                if (cm.geometries[p].world_fixed()) continue;
                geometry_body_jacobian(cm, data, cd, p, Jp);
                const Matrix4d fd = (cdp.world_g[p] - cdm.world_g[p]) / (2.0 * hq);
                const Matrix4d ana = cd.world_g[p] * hat(Vector6d(Jp.col(d)));
                fd_max = std::max(fd_max, (fd - ana).cwiseAbs().maxCoeff());
            }
        }
        std::printf("dual discretization (%s): %d points, %zu frames, FD max |d(world_g)/dq - analytic| = %.2e\n",
                    use_demo_linkage ? "branched" : "serial", points, cm.frames.size(), fd_max);
        require(fd_max < 1e-6, "collision frame Jacobian disagrees with finite differences");

        // a stale frame Jacobian is refused, not silently used
        compute_collision_update(cm, data, cd);
        bool threw = false;
        try { geometry_body_jacobian(cm, data, cd, 2, Jp); } catch (const std::logic_error&) { threw = true; }
        require(cm.geometries[2].frame >= 0 && threw, "stale collision frame Jacobian must throw");
    }

    // ---- add_rod_collision: one more geometry on a collision point's own frame -----
    for (bool use_demo_linkage : {false, true})
    {
        SerialSoftRobot serial = build_serial_soft_robot();
        DemoLinkage branched = build_demo_linkage();
        Linkage& S = use_demo_linkage ? branched.S : serial.S;
        const int rod = use_demo_linkage ? branched.soft_body_rod : serial.soft_rod;
        const int points = 2 * S.rods[rod].rod.num_integration_points() + 3;
        const auto& node0 = S.joints[S.rod_first_joint[rod]];
        const Matrix4d g_base = node0.is_offset ? node0.g_offset : Matrix4d::Identity();

        CollisionModel cm;
        build_rod_collision_geometries(S, cm, rod, points);
        const int n = static_cast<int>(cm.geometries.size());
        const size_t frames = cm.frames.size();
        Matrix4d T = Matrix4d::Identity();
        T.topRightCorner<3, 1>() << 0.001, 0.002, -0.003;
        for (int p = 0; p < n; ++p)
        {
            const int q = add_rod_collision(S, cm, rod, cm.geometries[p].X, T, ShapePtr(new coal::Sphere(0.02)));
            require(cm.geometries[q].frame == cm.geometries[p].frame && cm.geometries[q].parent_joint == cm.geometries[p].parent_joint
                    && cm.geometries[q].cell == cm.geometries[p].cell && cm.geometries[q].rod == rod,
                    "attached geometry on its point's frame, with its cell");
        }
        require(cm.frames.size() == frames, "attached geometries reuse the points' frames");
        bool threw = false;
        try { add_rod_collision(S, cm, rod, 0.5 / (points - 1), T, ShapePtr(new coal::Sphere(0.02))); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw && static_cast<int>(cm.geometries.size()) == 2 * n, "no collision point at X: refused");

        // pose: the point's frame times T
        LinkageData data(S);
        for (int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.05 * std::cos(0.7 * i + 0.3);
        inverse_dynamics_forward_jacobian(S, data);
        CollisionData cd(cm);
        compute_collision_update(cm, data, cd);
        double eg = 0.0;
        for (int p = 0; p < n; ++p)
        {
            const bool base = cm.geometries[p].frame < 0 && cm.geometries[p].X == 0.0;
            const Matrix4d point = cd.world_g[p] * inverse_SE3(cm.geometries[p].g_offset) * (base ? g_base : Matrix4d::Identity());
            eg = std::max(eg, (cd.world_g[n + p] - point * T).cwiseAbs().maxCoeff());
        }
        require(eg < 1e-12, "attached geometry pose");

        // pairs: an attached geometry skips its own and the neighbouring cells, keeps the others
        build_contact_pairs(S, cm);
        auto kept = [&](int a, int b) {
            for (const ContactPair& pr : cm.pairs)
                if (pr.A == std::min(a, b) && pr.B == std::max(a, b)) return true;
            return false;
        };
        for (int a = 0; a < n; ++a)
            for (int b = 0; b < n; ++b)
                require(kept(n + a, b) == (std::abs(a - b) > 1), "attached geometry pair filter");
        std::printf("add_rod_collision (%s): %d attached geometries on %zu frames, max |dg| = %.2e\n",
                    use_demo_linkage ? "branched" : "serial", n, frames, eg);
    }

    // ---- build_contact_pairs: same-body / adjacent-body / env-env excluded --
    {
        SerialSoftRobot demo = build_serial_soft_robot();
        const int rod = demo.soft_rod;

        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0)); // 0
        for (int j = 0; j <= 6; ++j)                                        // one hull per rigid link
            cm.add_link_collision(j, Matrix4d::Identity(), coal::Capsule(0.06, 0.1));
        cm.add_link_collision(3, Matrix4d::Identity(), coal::Sphere(0.05)); // 2nd piece on link 3
        build_rod_collision_geometries(demo.S, cm, rod);                       // rod geometries
        const int n = static_cast<int>(cm.geometries.size());

        build_contact_pairs(demo.S, cm);

        auto adjacent = [&](int ja, int jb) {
            if (ja < 0 || jb < 0) return false;
            return demo.S.joints[ja].parent_joint == jb || demo.S.joints[jb].parent_joint == ja;
        };
        auto kept = [&](int a, int b) {
            for (const ContactPair& p : cm.pairs)
                if (p.A == a && p.B == b) return true;
            return false;
        };

        // every stored pair is legal; every excluded pair fails a rule
        for (const ContactPair& p : cm.pairs)
        {
            assert(p.A < p.B);
            const int ja = cm.geometries[p.A].parent_joint, jb = cm.geometries[p.B].parent_joint;
            assert(!(ja < 0 && jb < 0) && ja != jb && !adjacent(ja, jb));
        }
        int expect = 0;
        for (int a = 0; a < n; ++a)
            for (int b = a + 1; b < n; ++b)
            {
                const int ja = cm.geometries[a].parent_joint, jb = cm.geometries[b].parent_joint;
                const bool legal = !(ja < 0 && jb < 0) && ja != jb && !adjacent(ja, jb);
                assert(kept(a, b) == legal);
                expect += legal;
            }
        assert(static_cast<int>(cm.pairs.size()) == expect);

        // spot checks (geometry 0 = ground; 1..7 = capsules on joints 0..6;
        //              8 = 2nd piece on joint 3; 9.. = rod geometries, the X=0 one on the
        //              rod's parent joint, then joints 7..)
        assert(!kept(1, 2));     // joints 0,1 -> adjacent -> excluded
        assert(kept(1, 3));      // joints 0,2 -> 2 hops   -> kept
        assert(!kept(4, 5));     // joints 3,4 -> adjacent -> excluded
        assert(!kept(4, 8));     // both on joint 3        -> same body -> excluded
        assert(kept(0, 5));      // ground vs a robot link -> kept
        std::printf("contact pairs: %d geometries -> %zu pairs (of %d)\n", n, cm.pairs.size(), n * (n - 1) / 2);

        // manual disables on top of the automatic filter
        const size_t before = cm.pairs.size();
        assert(kept(1, 3) && kept(0, 1) && kept(3, 5)); // will be disabled below
        cm.disable_geometry_pair(3, 1);                       // order-agnostic
        cm.disable_joint_pair(-1, 0);                      // ground (j=-1) vs joint 0 -> hits geometries 0 & 1
        cm.disable_joint_pair(2, 4);                       // joints 2 & 4 -> geometries (3,5)
        build_contact_pairs(demo.S, cm);
        assert(!kept(1, 3) && !kept(0, 1) && !kept(3, 5));
        assert(cm.pairs.size() == before - 3);
        assert(kept(0, 2) && kept(1, 4));               // unrelated pairs untouched
    }

    // ---- compute_collision_update: world poses track FK, AABBs valid ----------
    {
        SerialSoftRobot demo = build_serial_soft_robot();
        Linkage& S = demo.S;

        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0));
        for (int j = 0; j <= 6; ++j)
            cm.add_link_collision(j, Matrix4d::Identity(), coal::Sphere(0.05));
        build_rod_collision_geometries(S, cm, demo.soft_rod);
        const int n = static_cast<int>(cm.geometries.size());

        LinkageData data(S);
        for (int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.03 * (i + 1) - 0.1;
        inverse_dynamics_forward_jacobian(S, data);

        CollisionData cd(cm);
        compute_collision_update(cm, data, cd);

        for (int p = 0; p < n; ++p)
        {
            const CollisionGeometry& px = cm.geometries[p];
            const Matrix4d expect = px.parent_joint < 0
                                        ? px.g_offset
                                        : Matrix4d(data.joints[px.parent_joint].global.g * px.g_offset);
            assert((cd.world_g[p] - expect).cwiseAbs().maxCoeff() < 1e-12);
            const bool is_plane = shape_as<coal::Halfspace>(px) != nullptr;
            assert((cd.has_aabb[p] == 0) == is_plane);
            if (cd.has_aabb[p])
                assert(cd.world_aabb[p].valid());
        }

        // FD: d(world_g[p])/dq_d  vs  g_j * hat(J_j.col(d)) * g_offset
        const double h = 1e-6;
        double fd_max = 0.0;
        LinkageData dp(S), dm(S);
        CollisionData cdp(cm), cdm(cm);
        for (int d = 0; d < S.dof(); ++d)
        {
            dp.q = data.q; dp.q(d) += h;
            dm.q = data.q; dm.q(d) -= h;
            inverse_dynamics_forward_jacobian(S, dp); compute_collision_update(cm, dp, cdp);
            inverse_dynamics_forward_jacobian(S, dm); compute_collision_update(cm, dm, cdm);
            for (int p = 0; p < n; ++p)
            {
                const int pj = cm.geometries[p].parent_joint;
                if (pj < 0) continue; // world geometry: constant
                const Matrix4d fd = (cdp.world_g[p] - cdm.world_g[p]) / (2.0 * h);
                const Matrix4d ana = data.joints[pj].global.g *
                                     hat(Vector6d(data.joints[pj].global.J.col(d))) *
                                     cm.geometries[p].g_offset;
                fd_max = std::max(fd_max, (fd - ana).cwiseAbs().maxCoeff());
            }
        }
        std::printf("compute_collision_update: %d geometries, FD max |d(world_g)/dq - analytic| = %.2e\n", n, fd_max);
        assert(fd_max < 1e-6);
    }

    // ---- compute_broadphase: broadphase_active_pairs == AABB-overlapping subset ---------
    {
        SerialSoftRobot demo = build_serial_soft_robot();
        Linkage& S = demo.S;

        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0));
        for (int j = 0; j <= 6; ++j)
            cm.add_link_collision(j, Matrix4d::Identity(), coal::Sphere(0.05));
        build_rod_collision_geometries(S, cm, demo.soft_rod);
        build_contact_pairs(S, cm);

        LinkageData data(S); // q = 0
        inverse_dynamics_forward_jacobian(S, data);
        CollisionData cd(cm);
        compute_collision_update(cm, data, cd);

        // reference: same test compute_broadphase applies, recomputed here
        auto ref_keep = [&](const ContactPair& pr, double m) {
            if (cd.has_aabb[pr.A] && cd.has_aabb[pr.B])
                return overlaps(cd.world_aabb[pr.A].expanded(m), cd.world_aabb[pr.B]);
            const int pl = cd.has_aabb[pr.A] ? pr.B : pr.A;
            const int ot = cd.has_aabb[pr.A] ? pr.A : pr.B;
            const auto* plane = shape_as<coal::Halfspace>(cm.geometries[pl]);
            const Vector3d nw = (cd.world_g[pl].block<3, 3>(0, 0) * plane->n).normalized();
            const double dw = plane->d + nw.dot(cd.world_g[pl].block<3, 1>(0, 3));
            double md = 0.0;
            for (int i = 0; i < 3; ++i)
                md += std::min(nw(i) * cd.world_aabb[ot].lo(i), nw(i) * cd.world_aabb[ot].hi(i));
            return (md - dw) <= m;
        };
        auto in_active = [&](const ContactPair& pr) {
            for (const ContactPair& q : cd.broadphase_active_pairs)
                if (q.A == pr.A && q.B == pr.B) return true;
            return false;
        };

        size_t at_zero = 0, at_big = 0;
        for (double m : {0.0, 0.02, 1000.0})
        {
            compute_broadphase(cm, cd, m);
            int n_keep = 0;
            for (const ContactPair& pr : cm.pairs)
            {
                const bool k = ref_keep(pr, m);
                assert(in_active(pr) == k);
                n_keep += k;
            }
            assert(static_cast<int>(cd.broadphase_active_pairs.size()) == n_keep);
            if (m == 0.0) at_zero = cd.broadphase_active_pairs.size();
            if (m > 1.0) at_big = cd.broadphase_active_pairs.size();
        }
        assert(at_big == cm.pairs.size()); // a huge margin keeps every candidate
        std::printf("compute_broadphase: %zu candidates -> %zu active @margin 0, %zu @margin 1000\n",
                    cm.pairs.size(), at_zero, at_big);
    }

    // ---- compute_narrowphase: values match a direct coal::collide() call; ----
    // ---- manifold tier is opt-in. --------------------------------------------
    {
        SerialSoftRobot demo = build_serial_soft_robot();
        Linkage& S = demo.S;

        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0)); // 0
        for (int j = 0; j <= 6; ++j)                                        // 1..7
            cm.add_link_collision(j, Matrix4d::Identity(), coal::Sphere(0.12));
        build_rod_collision_geometries(S, cm, demo.soft_rod);                     // 8..

        LinkageData data(S);
        for (int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.02 * (i + 1) - 0.05;
        inverse_dynamics_forward_jacobian(S, data);

        // Extra ground plane, added AFTER the rod geometries (higher geometry index)
        // so its in-contact pairs mirror geometry 0's at (near-)identical gap,
        // just with A and B's roles swapped versus the original ground.
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), -1e-4));
        build_contact_pairs(S, cm);

        CollisionData cd(cm);
        assert(cd.contacts.size() == cm.pairs.size()); // fixed pool
        compute_collision_update(cm, data, cd);
        compute_broadphase(cm, cd, 1e3); // everything active
        compute_narrowphase(cm, cd);
        assert(cd.broadphase_active_pairs.size() == cm.pairs.size());

        const int n_pairs = static_cast<int>(cd.broadphase_active_pairs.size());

        int n_penetrating = 0, n_separated = 0;
        for (int i = 0; i < n_pairs; ++i)
        {
            const ContactResult& c = cd.contacts[i];
            n_penetrating += c.in_contact;
            n_separated += !c.in_contact;
            if (c.in_contact)
                assert(c.normal.norm() > 0.99 && c.normal.norm() < 1.01); // unit normal
        }
        assert(n_penetrating + n_separated == n_pairs);

        // value parity: an actually-touching sphere-sphere pair (geometries 1..7,
        // one per rigid link) against a direct coal::collide() call on the
        // same two shapes/pose -- an independent check of this file's
        // frame-conversion glue, not of Coal itself. coal::collide() only
        // reports a Contact for pairs that actually touch, so this searches
        // for one rather than assuming a fixed index.
        {
            int found_i = -1, found_A = -1, found_B = -1;
            for (int i = 0; i < n_pairs && found_i < 0; ++i)
            {
                const ContactPair& pr = cd.broadphase_active_pairs[i];
                if (cd.contacts[i].in_contact && pr.A >= 1 && pr.A <= 7 && pr.B >= 1 && pr.B <= 7)
                    { found_i = i; found_A = pr.A; found_B = pr.B; }
            }
            if (found_i < 0)
            {
                std::printf("value parity: no in-contact sphere-sphere pair at this q -- skipped\n");
            }
            else
            {
                const auto* sa = shape_as<coal::Sphere>(cm.geometries[found_A]);
                const auto* sb = shape_as<coal::Sphere>(cm.geometries[found_B]);
                assert(sa && sb);
                const coal::Transform3s tfa(Matrix3d(cd.world_g[found_A].block<3, 3>(0, 0)),
                                            Vector3d(cd.world_g[found_A].block<3, 1>(0, 3)));
                const coal::Transform3s tfb(Matrix3d(cd.world_g[found_B].block<3, 3>(0, 0)),
                                            Vector3d(cd.world_g[found_B].block<3, 1>(0, 3)));
                coal::CollisionRequest req; req.num_max_contacts = 1;
                coal::CollisionResult res;
                coal::collide(sa, tfa, sb, tfb, req, res);
                assert(res.numContacts() == 1);
                if (res.numContacts() == 1)
                {
                    const coal::Contact& ref = res.getContact(0);
                    const ContactResult& c = cd.contacts[found_i];
                    assert(std::abs(c.gap - ref.penetration_depth) < 1e-9);
                    const Matrix3d Ra = cd.world_g[found_A].block<3, 3>(0, 0);
                    const Vector3d ta = cd.world_g[found_A].block<3, 1>(0, 3);
                    assert((c.witness_A - Ra.transpose() * (Vector3d(ref.nearest_points[0]) - ta)).norm() < 1e-9);
                    assert((c.witness_B - Ra.transpose() * (Vector3d(ref.nearest_points[1]) - ta)).norm() < 1e-9);

                    // analytic sphere-sphere cross-check, independent of Coal itself
                    const Vector3d caw = ta, cbw = Vector3d(cd.world_g[found_B].block<3, 1>(0, 3));
                    const double d = (cbw - caw).norm();
                    const double gap_ref = d - sa->radius - sb->radius;
                    assert(std::abs(c.gap - gap_ref) < 1e-9);
                    std::printf("value parity: geometries (%d,%d) match direct coal::collide() and analytic sphere-sphere\n",
                                found_A, found_B);
                }
            }
        }

        // degeneracy / manifold tier is opt-in
        assert(cd.contacts[0].contact_manifold_dim == -1); // not computed by default
        NarrowphaseOptions npo;
        npo.manifold = true;
        compute_narrowphase(cm, cd, npo);
        for (int i = 0; i < n_pairs; ++i)
        {
            const ContactResult& c = cd.contacts[i];
            if (!c.in_contact) continue;
            assert(c.contact_manifold_dim >= 0);
            assert(c.n_manifold_points > 0 && c.n_manifold_points <= ContactResult::MAX_MANIFOLD_POINTS);
        }

        std::printf("compute_narrowphase: %d contacts (%d in-contact, %d apart)\n",
                    n_pairs, n_penetrating, n_separated);
    }

    // Analytic signed gaps must agree with and without the manifold tier.
    // A positive security margin admits separated pairs without changing their gap.
    {
        CollisionModel cm;
        cm.add_environment_primitive(coal::Sphere(1.0));
        cm.add_link_collision(0, Matrix4d::Identity(), coal::Sphere(1.0));
        cm.pairs.push_back({0, 1});
        CollisionData cd(cm);
        cd.broadphase_active_pairs = cm.pairs;
        NarrowphaseOptions npo;
        npo.security_margin = 0.01;
        for (bool manifold : {false, true})
        {
            npo.manifold = manifold;
            for (double distance : {1.5, 2.0, 2.005})
            {
                cd.world_g[1](0, 3) = distance;
                compute_narrowphase(cm, cd, npo);
                const ContactResult& c = cd.contacts[0];
                require(c.in_contact, "sphere pair inside security margin was rejected");
                require(std::abs(c.gap - (distance - 2.0)) < 1e-9,
                        "sphere signed gap changed sign or depends on manifold mode");
                require((c.normal - Vector3d::UnitX()).norm() < 1e-9,
                        "sphere contact normal has wrong direction");
            }
            cd.world_g[1](0, 3) = 2.1;
            compute_narrowphase(cm, cd, npo);
            require(!cd.contacts[0].in_contact, "separated sphere pair remained in contact");
        }
    }

    // The caller's sample cap must not change a face contact's geometric dimension.
    {
        CollisionModel cm;
        cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0));
        cm.add_link_collision(0, Matrix4d::Identity(), coal::Box(2.0, 2.0, 2.0));
        cm.pairs.push_back({0, 1});
        CollisionData cd(cm);
        cd.world_g[1](2, 3) = 0.9;
        cd.broadphase_active_pairs = cm.pairs;
        NarrowphaseOptions npo;
        npo.manifold = true;
        for (int count : {-1, 0, 1, 2, 3, 4, 8})
        {
            npo.manifold_K = count;
            compute_narrowphase(cm, cd, npo);
            const ContactResult& c = cd.contacts[0];
            require(c.in_contact && std::abs(c.gap + 0.1) < 1e-9,
                    "box-plane patch has incorrect penetration");
            require(c.n_manifold_points == std::clamp(count, 1, ContactResult::MAX_MANIFOLD_POINTS),
                    "manifold_K did not cap retained points");
            require(c.contact_manifold_dim == 2, "sample cap changed a face into a line or point");
        }
    }

    // Unbounded environment shapes: a solid Halfspace (z <= 0 inside) and a two-sided
    // Plane (the sheet z = 0), against a sphere of radius 0.1 at height h. Broadphase
    // (margin 0): the Halfspace keeps every h <= 0.1, the Plane only |h| <= 0.1.
    // Narrowphase: in contact with gap |h| - 0.1 on the Plane from either side.
    {
        for (bool two_sided : {false, true})
        {
            CollisionModel cm;
            if (two_sided) cm.add_environment_primitive(coal::Plane(Vector3d::UnitZ(), 0.0));
            else cm.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0));
            cm.add_link_collision(0, Matrix4d::Identity(), coal::Sphere(0.1));
            cm.pairs.push_back({0, 1});
            CollisionData cd(cm);
            require(is_unbounded_shape(*cm.geometries[0].shape) && !is_unbounded_shape(*cm.geometries[1].shape),
                    "Halfspace / Plane are the unbounded shapes");
            require(cd.plane_pairs.size() == 1, "the pair with an unbounded shape is a plane pair");
            const char* what = two_sided ? "Plane" : "Halfspace";
            for (double h : {0.3, 0.05, -0.05, -0.3})
            {
                cd.has_aabb[0] = 0;
                cd.has_aabb[1] = 1;
                cd.world_g[1] = Matrix4d::Identity();
                cd.world_g[1](2, 3) = h;
                cd.world_aabb[1].lo = Vector3d(-0.1, -0.1, h - 0.1);
                cd.world_aabb[1].hi = Vector3d(0.1, 0.1, h + 0.1);
                compute_broadphase(cm, cd, 0.0);
                const bool expect = two_sided ? std::abs(h) <= 0.1 : h <= 0.1;
                if ((cd.broadphase_active_pairs.size() == 1) != expect)
                {
                    std::printf("%s, h = %g: broadphase kept %zu pairs\n", what, h, cd.broadphase_active_pairs.size());
                    require(false, "unbounded-shape broadphase");
                }
                if (!expect) continue;
                NarrowphaseOptions npo;
                npo.manifold = true;
                compute_narrowphase(cm, cd, npo);
                const ContactResult& c = cd.contacts[0];
                const double gap = two_sided ? std::abs(h) - 0.1 : h - 0.1;
                require(c.in_contact, "unbounded-shape pair in the broadphase is in contact");
                if (std::abs(c.gap - gap) > 1e-9)
                {
                    std::printf("%s, h = %g: gap %.6f, expected %.6f\n", what, h, c.gap, gap);
                    require(false, "unbounded-shape signed gap");
                }
            }
        }
        std::printf("unbounded shapes: Halfspace (solid) and Plane (two-sided) broadphase + narrowphase: PASS\n");
    }

    // Convex hull edges come from topology, so slender boxes and frusta retain
    // all twelve edges even when their edge lengths differ substantially.
    for (bool taper : {false, true})
    {
        auto points = std::make_shared<std::vector<coal::Vec3s>>();
        for (double sx : {-1.0, 1.0})
            for (double sy : {-1.0, 1.0})
                for (double sz : {-1.0, 1.0})
                {
                    const double scale = taper && sx > 0.0 ? 0.5 : 1.0;
                    points->emplace_back(2.0 * sx, 0.2 * sy * scale, 0.1 * sz * scale);
                }
        const ShapePtr shape(coal::ConvexBase::convexHull(points, 8, false));
        const Wire wire = collision_wire(*shape);
        require(wire.v.size() == 8 && wire.e.size() == 12, "convex wireframe lost hull edges");
        std::array<int, 8> degree{};
        for (const auto& edge : wire.e)
        {
            require(edge.first >= 0 && edge.second >= 0 && edge.first < 8 && edge.second < 8,
                    "convex wireframe has invalid vertex index");
            ++degree[edge.first]; ++degree[edge.second];
        }
        for (int d : degree) require(d == 3, "box/frustum corner must have three incident edges");
    }

    std::printf("signed gaps, manifold caps and convex wire topology: PASS\n");
    std::printf("test_collision_model: PASS\n");
    return 0;
}
