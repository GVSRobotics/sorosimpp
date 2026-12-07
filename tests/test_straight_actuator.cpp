// Straight-line cable actuators (robot/StraightActuator, algorithms/StraightActuation)
// on the branched rigid-soft demo linkage:
//
//   revolute (wrench) -- rigid_link -- spherical (passive) -- soft_body
//       `-- branch (two routed cables), welded to rigid_link
//
// Cables across the spherical and the revolute joint (X = 0 parent side, X = 1
// child side), on soft_body (through its base, an integration point, disks
// between integration points -- frame joints --, and its tip, with offsets) and
// on branch, which already carries routed cables. The cables' forces enter ID
// as applied wrenches; their generalized force is tau_c = -(ID with them - ID
// without), at qd = qdd = 0. Checks:
//   1. B = (dl/dq)^T (u < 0 is tension) against central finite differences of the
//      length, zero rows outside the cable's columns;
//   2. B against an independent reference: full-width world Jacobians of the
//      routing points and equal-and-opposite segment forces;
//   3. tau_c = B u, and d(tau_c)/dq from the backward pass against finite differences;
//   4. B and tau_c agree between the forward tiers (cheap, mass, Jacobian, equilibrium);
//   5. frame joints change nothing when the cables carry no force (M, ID and
//      their Jacobians in every tier);
//   6. rejection of invalid routings and zero-length segments;
//   7. a HURDF file (FEM rod, general-axis revolute) loading both kinds;
//   8. HURDF <segment>s: one input, the same B as cables sharing an input;
//   9. with SOROSIMPP_CHECK_EIGEN_ALLOCATIONS: every cable evaluation malloc-free.
// Also: one tendon over several bodies (shared input), multi-body cables
// (skipping joints, ground, branch to branch) and elastic/passive cables
// (the tensegrity file).
#include "demo_linkage.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"
#include "sorosimpp/math/LieBrary.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace std;

using namespace sorosimpp;
using namespace Eigen;

namespace
{
    double rel_error(const MatrixXd& a, const MatrixXd& b)
    {
        return (a - b).cwiseAbs().maxCoeff() / std::max(1.0, b.cwiseAbs().maxCoeff());
    }

    // Lengths of every straight actuator at q (position tier only).
    VectorXd lengths(const Linkage& model, LinkageData& data, const VectorXd& q)
    {
        data.q = q;
        forward_pose(model, data);
        compute_straight_actuator_geometry(model, data);
        return data.straight.length;
    }

    // Central finite differences of f: R^n -> R^m at q.
    MatrixXd fd(const std::function<VectorXd(const VectorXd&)>& f, const VectorXd& q, double h = 1e-6)
    {
        const VectorXd f0 = f(q);
        MatrixXd J(f0.size(), q.size());
        for (int j = 0; j < q.size(); ++j)
        {
            VectorXd qp = q, qm = q;
            qp(j) += h;
            qm(j) -= h;
            J.col(j) = (f(qp) - f(qm)) / (2.0 * h);
        }
        return J;
    }

    // The cables' generalized force tau_c = -(ID with their wrenches - ID
    // without) at (q, qd = qdd = 0, u), Jacobian tier, and its q-Jacobian.
    VectorXd cable_force(const Linkage& m, LinkageData& d, const VectorXd& q, const VectorXd& u, MatrixXd* dq = nullptr)
    {
        d.q = q;
        d.qd.setZero(m.dof());
        d.qdd.setZero(m.dof());
        d.u = u;
        inverse_dynamics_forward_jacobian(m, d);
        compute_straight_actuator_wrenches(m, d, true);
        inverse_dynamics_backward_jacobian(m, d);
        const VectorXd with = d.ID;
        const MatrixXd dwith = d.dID_dq;
        inverse_dynamics_backward_jacobian(m, d); // the slots were consumed: without the cables
        if (dq) *dq = -(dwith - d.dID_dq);
        return -(with - d.ID);
    }

    // Same from the cheap tier (inverse_dynamics_forward / inverse_dynamics_backward).
    VectorXd cable_force_cheap(const Linkage& m, LinkageData& d, const VectorXd& q, const VectorXd& u)
    {
        d.q = q;
        d.qd.setZero(m.dof());
        d.qdd.setZero(m.dof());
        d.u = u;
        inverse_dynamics_forward(m, d);
        compute_straight_actuator_wrenches(m, d, false);
        inverse_dynamics_backward(m, d);
        const VectorXd with = d.ID;
        inverse_dynamics_backward(m, d);
        return -(with - d.ID);
    }

    // Full-width (6 x n) body Jacobian and world pose of a routing station, from
    // the forward pass's global quantities (inverse_dynamics_forward_jacobian) of its joint.
    void station_world(const Linkage& model, const LinkageData& data, int s, Matrix4d& G, MatrixXd& J)
    {
        const RoutingStation& st = model.routing_stations[static_cast<size_t>(s)];
        if (st.joint < 0) // the ground (or a station fixed to it)
        {
            G = st.offset;
            J.setZero(6, model.dof());
            return;
        }
        const auto& global = data.joints[static_cast<size_t>(st.joint)].global;
        G = global.g * st.offset;
        J = Adjoint_SE3(inverse_SE3(st.offset)) * global.J;
    }

    // Reference generalized force of actuator a at unit tension: equal and
    // opposite forces +-e_i at the two ends of every segment, mapped by the
    // full-width world point Jacobians.
    VectorXd reference_column(const Linkage& model, const LinkageData& data, int a)
    {
        const StraightActuator& sa = model.straight_actuators[static_cast<size_t>(a)];
        const int n = model.dof();
        const size_t n_points = sa.points.size();
        std::vector<Vector3d> r(n_points);
        std::vector<MatrixXd> P(n_points);
        for (size_t i = 0; i < n_points; ++i)
        {
            Matrix4d G;
            MatrixXd J;
            station_world(model, data, sa.stations[i], G, J);
            const Matrix3d R = G.topLeftCorner<3, 3>();
            const Vector3d& d = sa.points[i].d;
            r[i] = G.topRightCorner<3, 1>() + R * d;
            P[i] = R * (J.bottomRows(3) - skew(d) * J.topRows(3)); // world point velocity Jacobian
        }
        VectorXd tau = VectorXd::Zero(n);
        for (size_t i = 0; i + 1 < n_points; ++i)
        {
            const Vector3d e = (r[i + 1] - r[i]).normalized();
            tau += P[i].transpose() * e;       // unit tension: point i pulled towards i+1
            tau -= P[i + 1].transpose() * e;   // point i+1 pulled towards i
        }
        // u = -1 is unit tension, so the column (per unit u) is minus that.
        return -tau;
    }

    // For every listed cable at a random q: B against d(l)/dq by finite
    // differences and against the full-width reference, exact zeros outside its
    // columns (and ~0 in both checks there); then, under tension, tau_c = B u and
    // d(tau_c)/dq against finite differences.
    void check_cables(const Linkage& model, const std::vector<int>& cables, const std::string& label)
    {
        const int n = model.dof();
        LinkageData data(model), fd_data(model);
        const VectorXd q = 0.4 * VectorXd::Random(n);
        data.q = q;
        data.u.setZero(model.num_actuators());
        inverse_dynamics_forward_jacobian(model, data);
        compute_actuation_force_jacobians(model, data);
        const MatrixXd B = data.B;
        const MatrixXd dl = fd([&](const VectorXd& x) { return lengths(model, fd_data, x); }, q);
        for (int a : cables)
        {
            const StraightActuator& sa = model.straight_actuators[static_cast<size_t>(a)];
            const VectorXd col = B.col(sa.input_index), fd_col = dl.row(a).transpose(), ref = reference_column(model, data, a);
            VectorXd outside = col, ref_out = ref, fd_out = fd_col;
            for (const auto& b : sa.blocks)
            {
                outside.segment(b.q_start, b.n).setZero();
                ref_out.segment(b.q_start, b.n).setZero();
                fd_out.segment(b.q_start, b.n).setZero();
            }
            const double e_fd = rel_error(col, fd_col), e_ref = rel_error(col, ref);
            std::cout << label << " cable " << a << " (ancestor joint " << sa.ancestor << ", " << sa.joints.size()
                      << " joints, " << sa.m << " columns): |B - dl/dq| = " << e_fd << ", |B - reference| = " << e_ref
                      << ", outside its columns: reference " << ref_out.cwiseAbs().maxCoeff() << ", dl/dq "
                      << fd_out.cwiseAbs().maxCoeff() << '\n';
            require(col.norm() > 1e-6, label + ": cable column must be nonzero");
            require(e_fd < 1e-6, label + ": B != (dl/dq)^T");
            require(e_ref < 1e-10, label + ": B differs from the full-Jacobian reference");
            require(outside.isZero(0.0), label + ": B must be zero outside the cable's columns");
            require(ref_out.cwiseAbs().maxCoeff() < 1e-10 && fd_out.cwiseAbs().maxCoeff() < 1e-7,
                    label + ": coordinates outside the cable's columns must not change the length");
        }
        VectorXd u = VectorXd::Zero(model.num_actuators());
        for (int a : cables) u(model.straight_actuators[static_cast<size_t>(a)].input_index) = -1.5 - 0.5 * a;
        MatrixXd dtau;
        const VectorXd tau = cable_force(model, data, q, u, &dtau);
        const double e_F = rel_error(tau, B * u);
        const double e_J = rel_error(dtau, fd([&](const VectorXd& x) { return cable_force(model, fd_data, x, u); }, q));
        std::cout << label << ": |tau_c - B u| = " << e_F << ", d(tau_c)/dq vs finite differences = " << e_J << '\n';
        require(e_F < 1e-12, label + ": the cables' generalized force differs from B u");
        require(e_J < 1e-6, label + ": d(tau_c)/dq differs from finite differences");
    }

    struct Routed
    {
        DemoLinkage demo;
        int a_spherical = -1, a_revolute = -1, a_soft = -1, a_soft_shared = -1, a_branch = -1;
        double sub_X = 0.0;
    };

    Routed build_routed()
    {
        Routed out;
        out.demo = build_demo_linkage(/*spherical_active=*/false, /*revolute_wrench_ctrl=*/true);
        Linkage& m = out.demo.S;

        m.add_straight_actuator(out.demo.spherical_rod,
                              {{0.0, Vector3d(0.010, 0.020, -0.015)}, {1.0, Vector3d(0.030, -0.010, 0.020)}});
        out.a_spherical = m.num_straight_actuators() - 1;
        m.add_straight_actuator(out.demo.revolute_rod,
                              {{0.0, Vector3d(0.000, 0.030, 0.010)}, {1.0, Vector3d(0.050, 0.020, -0.010)}});
        out.a_revolute = m.num_straight_actuators() - 1;

        const Rod& soft = m.rods[static_cast<size_t>(out.demo.soft_body_rod)].rod;
        const VectorXd& Xs = soft.integration_points();
        const double L = soft.length();
        require(Xs.size() >= 5, "demo soft rod expected to have >= 5 integration points");
        out.sub_X = 0.6 * Xs(2) + 0.4 * Xs(3); // strictly between two integration points
        m.add_straight_actuator(out.demo.soft_body_rod,
                              {{0.0, Vector3d(0.0, 0.010, 0.005)},
                               {0.5 * Xs(1) * L, Vector3d(0.0, 0.012, -0.004)},   // spacer in the first segment
                               {Xs(2) * L, Vector3d(0.0, 0.008, 0.006)},          // on an integration point
                               {out.sub_X * L, Vector3d(0.002, 0.009, -0.003)},    // spacer between points
                               {L, Vector3d(0.0, 0.005, 0.004)}});
        out.a_soft = m.num_straight_actuators() - 1;
        m.add_straight_actuator(out.demo.soft_body_rod,                              // shares the spacer station
                              {{out.sub_X * L, Vector3d(0.0, -0.010, 0.004)}, {L, Vector3d(0.0, -0.006, -0.002)}});
        out.a_soft_shared = m.num_straight_actuators() - 1;

        const Rod& branch = m.rods[static_cast<size_t>(out.demo.branch_soft_rod)].rod;
        const VectorXd& Xb = branch.integration_points();
        m.add_straight_actuator(out.demo.branch_soft_rod,
                              {{0.0, Vector3d(0.0, -0.010, 0.000)},
                               {0.5 * (Xb(1) + Xb(2)) * branch.length(), Vector3d(0.0, -0.008, 0.003)},
                               {branch.length(), Vector3d(0.0, -0.004, 0.002)}});
        out.a_branch = m.num_straight_actuators() - 1;
        return out;
    }

    template <class F>
    void expect_throws(F&& f, const std::string& reason)
    {
        try { f(); }
        catch (const std::exception& e)
        {
            require(std::string(e.what()).find(reason) != std::string::npos,
                    "Unexpected rejection: " + std::string(e.what()));
            return;
        }
        throw std::runtime_error("Expected rejection: " + reason);
    }
}

int main()
{
    try
    {
        Routed routed = build_routed();
        Linkage& model = routed.demo.S;
        const int n = model.dof();
        const int n_act = model.num_actuators();
        require(model.num_straight_actuators() == 5, "expected five straight actuators");

        // Station sharing: the second soft-body cable reuses the first one's disk station and tip.
        const auto& s1 = model.straight_actuators[static_cast<size_t>(routed.a_soft)].stations;
        const auto& s2 = model.straight_actuators[static_cast<size_t>(routed.a_soft_shared)].stations;
        require(s2[0] == s1[3] && s2[1] == s1[4], "shared routing locations must share their station");
        auto on_frame = [&](int s) {
            const RoutingStation& st = model.routing_stations[static_cast<size_t>(s)];
            return st.frame && model.joints[static_cast<size_t>(st.joint)].is_frame;
        };
        require(on_frame(s1[3]) && on_frame(s1[1]) && !on_frame(s1[2]) && !model.routing_stations[static_cast<size_t>(s1[2])].frame,
                "disks between integration points must sit on frame joints, the integration point not");
        require(model.num_joints() > model.num_tree_joints(), "frame joints must follow the tree's joints");
        for (const auto& sa : model.straight_actuators)
            require(std::find(model.dof_partition.given_inputs.begin(), model.dof_partition.given_inputs.end(), sa.input_index)
                        != model.dof_partition.given_inputs.end(),
                    "straight-actuator tensions must be known inputs");

        LinkageData data(model);
        std::srand(11);
        const VectorXd q = 0.4 * VectorXd::Random(n);
        data.q = q;
        data.u.setZero(n_act);
        VectorXd u = VectorXd::Zero(n_act);
        for (const auto& sa : model.straight_actuators) u(sa.input_index) = -1.0 - 4.0 * std::abs(std::sin(sa.input_index + 1.0)); // tension

        // ---- 4. the forward tiers agree: B, and tau_c from the cheap and Jacobian tiers.
        inverse_dynamics_forward(model, data);
        compute_actuation_matrix(model, data);
        const MatrixXd Bcheap = data.B;
        inverse_dynamics_forward_mass(model, data);
        compute_actuation_matrix(model, data);
        const MatrixXd Bmass = data.B;
        inverse_dynamics_forward_jacobian(model, data);
        compute_actuation_force_jacobians(model, data);
        const MatrixXd Bjac = data.B;
        LinkageData fd_data(model);
        MatrixXd dtau;
        const VectorXd tau_J = cable_force(model, data, q, u, &dtau);
        const VectorXd tau_C = cable_force_cheap(model, fd_data, q, u);
        const double tier_err = std::max({rel_error(Bcheap, Bjac), rel_error(Bmass, Bjac), rel_error(tau_C, tau_J)});
        std::cout << "B and tau_c, cheap / mass / Jacobian tiers: " << tier_err << '\n';
        require(tier_err < 1e-12, "straight actuators differ between the forward tiers");

        // ---- 1. B = (dl/dq)^T, and 2. the full-width reference.
        const MatrixXd dl = fd([&](const VectorXd& x) { return lengths(model, fd_data, x); }, q);
        data.q = q;
        inverse_dynamics_forward_jacobian(model, data); // global J for the reference
        for (int a = 0; a < model.num_straight_actuators(); ++a)
        {
            const StraightActuator& sa = model.straight_actuators[static_cast<size_t>(a)];
            const Linkage::RodNode& body = model.rods[static_cast<size_t>(sa.rod)];
            const VectorXd col = Bjac.col(sa.input_index);
            const VectorXd fd_col = dl.row(a).transpose();
            const double e_fd = rel_error(col, fd_col);
            const VectorXd ref = reference_column(model, data, a);
            const double e_ref = rel_error(col, ref);
            VectorXd outside = col;
            outside.segment(body.q_start, body.n_dof).setZero();
            VectorXd ref_outside = ref, fd_outside = fd_col;
            ref_outside.segment(body.q_start, body.n_dof).setZero();
            fd_outside.segment(body.q_start, body.n_dof).setZero();
            std::cout << "actuator " << a << ": |B - dl/dq| = " << e_fd << ", |B - reference| = " << e_ref
                      << ", reference outside the body = " << ref_outside.cwiseAbs().maxCoeff()
                      << ", dl/dq outside the body = " << fd_outside.cwiseAbs().maxCoeff() << '\n';
            require(col.norm() > 1e-6, "actuator column must be nonzero");
            require(e_fd < 1e-6, "B != (dl/dq)^T");
            require(e_ref < 1e-10, "B differs from the full-Jacobian reference");
            require(outside.isZero(0.0), "B must be zero outside the actuator's body");
            require(ref_outside.cwiseAbs().maxCoeff() < 1e-10, "upstream/downstream forces must cancel in the reference");
            require(fd_outside.cwiseAbs().maxCoeff() < 1e-7, "length must not depend on other bodies' coordinates");
        }

        // ---- 3. tau_c = B u, and d(tau_c)/dq against finite differences.
        const double e_F = rel_error(tau_J, Bjac * u);
        const double e_jac = rel_error(dtau, fd([&](const VectorXd& x) { return cable_force(model, fd_data, x, u); }, q));
        std::cout << "|tau_c - B u| = " << e_F << ", d(tau_c)/dq vs finite differences: " << e_jac
                  << "  (|dtau| = " << dtau.cwiseAbs().maxCoeff() << ")\n";
        require(e_F < 1e-12, "the cables' generalized force differs from B u");
        require(e_jac < 1e-6, "d(tau_c)/dq differs from finite differences");

        // Equilibrium Jacobian tier gives the same Jacobian.
        fd_data.q = q;
        fd_data.u = u;
        forward_equilibrium_jacobian(model, fd_data);
        compute_straight_actuator_wrenches(model, fd_data, true);
        backward_equilibrium_jacobian(model, fd_data);
        const MatrixXd d_with = fd_data.dID_dq;
        backward_equilibrium_jacobian(model, fd_data);
        require(rel_error(-(d_with - fd_data.dID_dq), dtau) < 1e-12, "equilibrium Jacobian tier differs");
        std::cout << "[ok] straight actuators: B = (dl/dq)^T, reference forces, tau_c = B u, d(tau_c)/dq, tiers\n";

        // ---- 5. frame joints are massless and change nothing without cable forces:
        // M, ID and their Jacobians equal those of the same linkage without cables.
        {
            DemoLinkage plain = build_demo_linkage(/*spherical_active=*/false, /*revolute_wrench_ctrl=*/true);
            Linkage& m0 = plain.S;
            require(m0.dof() == n, "the plain demo linkage has the same coordinates");
            LinkageData d0(m0), d1(model);
            for (LinkageData* d : {&d0, &d1})
            {
                d->q = q;
                d->qd = VectorXd::Random(n);
                d->qdd = VectorXd::Random(n);
            }
            d1.qd = d0.qd;
            d1.qdd = d0.qdd;
            d1.u.setZero(n_act); // no cable force
            double e = 0.0;
            inverse_dynamics_forward_jacobian(m0, d0); inverse_dynamics_backward_jacobian(m0, d0);
            inverse_dynamics_forward_jacobian(model, d1); compute_straight_actuator_wrenches(model, d1, true); inverse_dynamics_backward_jacobian(model, d1);
            e = std::max({e, rel_error(d1.ID, d0.ID), rel_error(d1.M, d0.M),
                          rel_error(d1.dID_dq, d0.dID_dq), rel_error(d1.dID_dqd, d0.dID_dqd)});
            inverse_dynamics_forward(m0, d0); inverse_dynamics_backward(m0, d0);
            inverse_dynamics_forward(model, d1); compute_straight_actuator_wrenches(model, d1, false); inverse_dynamics_backward(model, d1);
            e = std::max(e, rel_error(d1.ID, d0.ID));
            inverse_dynamics_forward_mass(m0, d0); inverse_dynamics_backward_mass(m0, d0);
            inverse_dynamics_forward_mass(model, d1); compute_straight_actuator_wrenches(model, d1, false); inverse_dynamics_backward_mass(model, d1);
            e = std::max({e, rel_error(d1.ID, d0.ID), rel_error(d1.M, d0.M)});
            backward_mass(m0, d0); backward_mass(model, d1);
            e = std::max(e, rel_error(d1.M, d0.M));
            forward_equilibrium_jacobian(m0, d0); backward_equilibrium_jacobian(m0, d0);
            forward_equilibrium_jacobian(model, d1); compute_straight_actuator_wrenches(model, d1, true); backward_equilibrium_jacobian(model, d1);
            e = std::max({e, rel_error(d1.ID, d0.ID), rel_error(d1.dID_dq, d0.dID_dq)});
            std::cout << "frame joints without cable forces vs no cables (ID, M, dID, every tier): " << e << '\n';
            require(e < 1e-12, "frame joints must not change M, ID or their Jacobians");
        }
        std::cout << "[ok] straight actuators: frame joints are massless\n";

        // ---- One tendon over several bodies: one piece per body sharing an input,
        // its column the sum of the bodies' blocks = d(l_1 + l_2 + l_3)/dq.
        {
            DemoLinkage d = build_demo_linkage(/*spherical_active=*/false, true);
            Linkage& m = d.S;
            const int before = m.num_actuators();
            const int us = m.add_straight_actuator(d.revolute_rod,
                                                 {{0.0, Vector3d(0.0, 0.02, 0.01)}, {1.0, Vector3d(0.04, 0.02, 0.0)}});
            m.add_straight_actuator(d.spherical_rod,
                                  {{0.0, Vector3d(0.0, 0.015, 0.0)}, {1.0, Vector3d(0.02, 0.012, 0.005)}}, us);
            const double L = m.rods[static_cast<size_t>(d.soft_body_rod)].rod.length();
            m.add_straight_actuator(d.soft_body_rod,
                                  {{0.0, Vector3d(0.0, 0.01, 0.0)}, {0.37 * L, Vector3d(0.0, 0.01, 0.0)},
                                   {L, Vector3d(0.0, 0.008, 0.0)}}, us);
            require(m.num_actuators() == before + 1, "shared input must not add inputs");
            LinkageData ds(m), dsf(m);
            const int n_dof = m.dof();
            const VectorXd qs = 0.4 * VectorXd::Random(n_dof);
            const MatrixXd dls = fd([&](const VectorXd& x) { return lengths(m, dsf, x); }, qs);
            const VectorXd dl_sum = dls.colwise().sum().transpose();
            VectorXd us_u = VectorXd::Zero(m.num_actuators());
            us_u(us) = -3.0;
            ds.q = qs;
            inverse_dynamics_forward_jacobian(m, ds);
            compute_actuation_force_jacobians(m, ds);
            const double e_S = rel_error(ds.B.col(us), dl_sum);
            MatrixXd dtau_s;
            cable_force(m, ds, qs, us_u, &dtau_s);
            const double e_SJ = rel_error(dtau_s, fd([&](const VectorXd& x) { return cable_force(m, dsf, x, us_u); }, qs));
            std::cout << "shared input over 3 bodies: |B - d(sum l)/dq| = " << e_S << ", d(tau_c)/dq vs FD = " << e_SJ << '\n';
            require(e_S < 1e-6 && e_SJ < 1e-6, "shared-input tendon differs from its total length");
        }
        std::cout << "[ok] straight actuators: one input over several bodies\n";

        // ---- Multi-body cables: a segment skipping a joint and a rod, a ground
        // anchor, and a cable between the two branches.
        {
            DemoLinkage d = build_demo_linkage(/*spherical_active=*/false, true);
            Linkage& m = d.S;
            const double Ls = m.rods[static_cast<size_t>(d.soft_body_rod)].rod.length();
            const double Lb = m.rods[static_cast<size_t>(d.branch_soft_rod)].rod.length();
            m.add_straight_actuator({{0.0, Vector3d(0.0, 0.03, 0.01), d.revolute_rod},          // parent side of the revolute
                                   {1.0, Vector3d(0.20, 0.03, 0.0), d.revolute_rod},          // on rigid_link
                                   {Ls, Vector3d(0.0, 0.01, 0.0), d.soft_body_rod}});         // soft tip: skips spherical + rod
            m.add_straight_actuator({{0.0, Vector3d(0.1, 0.25, 0.3), -1},                       // ground
                                   {0.42 * Lb, Vector3d(0.0, 0.01, 0.0), d.branch_soft_rod},   // disk on branch
                                   {Lb, Vector3d(0.0, 0.008, 0.002), d.branch_soft_rod}});
            m.add_straight_actuator({{0.55 * Ls, Vector3d(0.0, 0.012, 0.0), d.soft_body_rod},  // branch to branch
                                   {0.6 * Lb, Vector3d(0.0, -0.01, 0.0), d.branch_soft_rod},
                                   {Ls, Vector3d(0.0, 0.0, 0.008), d.soft_body_rod}});
            require(m.straight_actuators[0].rod == -1, "a multi-body cable has no single body");
            require(m.straight_actuators[1].ancestor == -1, "a ground-anchored cable's sweep must reach the ground");
            require(m.straight_actuators[2].ancestor == m.rod_last_joint[static_cast<size_t>(d.revolute_rod)],
                    "a branch-to-branch sweep must stop at the branches' common ancestor (the revolute)");
            check_cables(m, {0, 1, 2}, "multi-body");
            expect_throws([&] { m.add_straight_actuator({{0.0, Vector3d::Zero(), d.revolute_rod}, {0.0, Vector3d::Zero(), d.revolute_rod}}); },
                         "identical to the previous point");
            expect_throws([&] { m.add_straight_actuator({{0.0, Vector3d::Zero(), -1}, {0.0, Vector3d::UnitX(), -1}}); },
                         "no coordinate moves");
            expect_throws([&] { m.add_straight_actuator({{0.0, Vector3d::Zero(), 99}, {0.0, Vector3d::UnitX(), -1}}); },
                         "out of range");
            require(m.num_straight_actuators() == 3, "rejected cables must not be kept");
        }
        std::cout << "[ok] straight actuators: multi-body cables (skipping joints, ground, branch to branch)\n";

        // ---- Elastic cables: the tensegrity prism file (robot-level cables between
        // floating soft struts, six passive springs, three driven springs, prestrain).
        {
            HurdfOptions no_gravity;
            no_gravity.gravity.setZero();
            LoadedRobot file = load_robot(std::string(ROOT_DIR) + "/models/robots/tensegrity_prism/tensegrity_prism.urdf", no_gravity);
            Linkage& m = file.linkage;
            require(m.num_straight_actuators() == 9 && m.num_actuators() == 3 && file.straight_actuators.size() == 9,
                    "tensegrity: nine cables, three inputs");
            int passive = 0;
            for (const auto& c : file.straight_actuators) passive += c.u < 0;
            require(passive == 6, "tensegrity: six passive cables");
            LinkageData d(m), df(m);
            const int n_dof = m.dof();
            d.q.setZero();
            forward_pose(m, d);
            compute_straight_actuator_geometry(m, d);
            for (const auto& sa : m.straight_actuators)
                require(sa.stiffness > 0.0, "tensegrity: every cable elastic");
            for (int a = 0; a < 9; ++a)
                require(std::abs(m.straight_actuators[static_cast<size_t>(a)].rest_length - 0.98 * d.straight.length(a)) < 1e-12,
                        "tensegrity: rest length = (1 - prestrain) x assembled length");
            // Every cable joins two struts, so its sweep stops at the hub. A cable
            // between two strut bases (X = 0) needs only the floating coordinates.
            for (const auto& sa : m.straight_actuators)
                require(sa.ancestor == m.rod_last_joint[0], "tensegrity: cables between struts meet at the hub");
            require(m.straight_actuators[0].m == 12, "tensegrity: a base-to-base cable acts on the two floating joints only");

            // tau_c from both tiers, and d(tau_c)/dq (springs + inputs) against finite differences.
            const VectorXd qt = 0.05 * VectorXd::Random(n_dof);
            VectorXd ut(m.num_actuators());
            ut << -1.0, -2.5, -0.5;
            MatrixXd dt;
            const VectorXd tj = cable_force(m, d, qt, ut, &dt);
            const double e_tier = rel_error(cable_force_cheap(m, df, qt, ut), tj);
            const double e_J = rel_error(dt, fd([&](const VectorXd& x) { return cable_force(m, df, x, ut); }, qt));
            int taut = 0;
            for (int a = 0; a < 9; ++a)
                taut += d.straight.length(a) > m.straight_actuators[static_cast<size_t>(a)].rest_length;
            std::cout << "elastic cables (" << taut << "/9 taut): tau_c cheap vs Jacobian tier = " << e_tier
                      << ", d(tau_c)/dq vs FD = " << e_J << '\n';
            require(taut >= 3, "tensegrity: expected taut cables at the test state");
            require(e_tier < 1e-12, "elastic cables: tau_c differs between the tiers");
            require(e_J < 1e-6, "elastic cables: d(tau_c)/dq differs from finite differences");
            expect_throws([&] { m.set_straight_actuator_elasticity(0, -1.0, 0.2); }, "stiffness >= 0");
        }
        std::cout << "[ok] straight actuators: elastic and passive cables (tensegrity file)\n";

        // ---- 6. rejections.
        {
            DemoLinkage d = build_demo_linkage(/*spherical_active=*/true, true); // spherical motion-controlled
            Linkage& m = d.S;
            const double L = m.rods[static_cast<size_t>(d.soft_body_rod)].rod.length();
            expect_throws([&] { m.add_straight_actuator(d.spherical_rod, {{0.0, Vector3d::Zero()}, {1.0, Vector3d::UnitY()}}); },
                         "motion-controlled");
            expect_throws([&] { m.add_straight_actuator(d.revolute_rod, {{0.0, Vector3d::Zero()}, {0.5, Vector3d::UnitY()}, {1.0, Vector3d::UnitZ()}}); },
                         "X = 0 (parent side) and X = 1 (child side) only");
            expect_throws([&] { m.add_straight_actuator(d.soft_body_rod, {{0.0, Vector3d::Zero()}, {1.5 * L, Vector3d::Zero()}}); },
                         "out of the rod's range");
            expect_throws([&] { m.add_straight_actuator(d.soft_body_rod, {{0.5 * L, Vector3d::Zero()}, {0.2 * L, Vector3d::Zero()}}); },
                         "strictly increasing");
            expect_throws([&] { m.add_straight_actuator(d.soft_body_rod, {{0.5 * L, Vector3d::Zero()}}); },
                         "at least two routing points");
            expect_throws([&] { m.add_straight_actuator(0, {{0.0, Vector3d::Zero()}, {1.0, Vector3d::Zero()}}); },
                         "no generalized coordinates");
            expect_throws([&] { m.add_straight_actuator(99, {{0.0, Vector3d::Zero()}, {1.0, Vector3d::Zero()}}); },
                         "out of range");

            // A cable through the revolute axis at both ends: zero length at every q.
            m.add_straight_actuator(d.revolute_rod, {{0.0, Vector3d::Zero()}, {1.0, Vector3d::Zero()}});
            LinkageData dz(m);
            inverse_dynamics_forward(m, dz);
            expect_throws([&] { compute_actuation_matrix(m, dz); }, "zero length");
        }
        std::cout << "[ok] straight actuators: invalid routings rejected\n";

        // ---- 7. HURDF: a cable across a general-axis revolute and one on an FEM rod.
        {
            const std::filesystem::path path = std::filesystem::temp_directory_path()
                / ("sorosimpp_straight_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".urdf");
            std::ofstream(path) <<
                "<robot name='t'>"
                "<link name='base'/>"
                "<link name='arm'><inertial><mass value='0.2'/><inertia ixx='1e-4' iyy='1e-4' izz='1e-4' ixy='0' ixz='0' iyz='0'/></inertial></link>"
                "<joint name='hinge' type='revolute'><parent link='base'/><child link='arm'/>"
                "<origin xyz='0 0 0.1'/><axis xyz='0 1 1'/>"
                "<hurdf><actuator type='straight' name='flexor'><point x='0' xyz='0.01 0.02 0'/><point x='1' xyz='0.03 0 0.01'/></actuator></hurdf></joint>"
                "<link name='rod'><hurdf><deformable>"
                "<geometry length='0.2' radius='0.01'/>"
                "<material youngs_modulus='1e6' poissons_ratio='0.5' density='1e3' damping='1e3'/>"
                "<discretization basis='fem_linear' num_elements='3' quadrature_points='2'>"
                "<orders twist='0' bend_y='0' bend_z='0' stretch='-1' shear_y='-1' shear_z='-1'/>"
                "</discretization>"
                "<actuation><actuator type='straight' name='tendon'>"
                "<point X='0' xyz='0 0.008 0'/><point X='0.05' xyz='0 0.008 0'/><point X='0.13' xyz='0 0.008 0.002'/>"
                "<point X='0.2' xyz='0 0.006 0'/></actuator></actuation>"
                "</deformable></hurdf></link>"
                "<joint name='mount' type='fixed'><parent link='arm'/><child link='rod'/><origin xyz='0.05 0 0'/></joint>"
                "</robot>";
            LoadedRobot file = load_robot(path.string());
            std::filesystem::remove(path);
            Linkage& m = file.linkage;
            require(m.num_straight_actuators() == 2 && file.straight_actuators.size() == 2, "HURDF cables not loaded");
            require(file.straight_actuators[0].name == "flexor" && file.straight_actuators[0].joint == "hinge"
                        && file.straight_actuators[1].name == "tendon" && file.straight_actuators[1].link == "rod",
                    "HURDF cable names/owners");
            // Offsets are given in the URDF joint frame; check the X = 0 point's world position.
            LinkageData d(m);
            const int n_dof = m.dof();
            d.q = 0.3 * VectorXd::Random(n_dof);
            forward_pose(m, d);
            compute_straight_actuator_geometry(m, d);
            std::vector<Vector3d> pts;
            straight_actuator_world_points(m, d, 0, pts);
            require((pts[0] - Vector3d(0.01, 0.02, 0.1)).norm() < 1e-12, "joint cable X = 0 point not in the URDF joint frame");
            const Vector3d axis = Vector3d(0, 1, 1).normalized();
            const double th = d.q(m.rods[static_cast<size_t>(file.straight_actuators[0].rod)].q_start);
            const Vector3d expected1 = Vector3d(0, 0, 0.1) + AngleAxisd(th, axis) * Vector3d(0.03, 0, 0.01);
            require((pts[1] - expected1).norm() < 1e-12, "joint cable X = 1 point not in the URDF child frame");

            const VectorXd qh = d.q;
            const VectorXd uh = VectorXd::Constant(m.num_actuators(), -2.0);
            inverse_dynamics_forward_jacobian(m, d);
            compute_actuation_force_jacobians(m, d);
            const MatrixXd Bh = d.B;
            LinkageData dd(m);
            const MatrixXd dlh = fd([&](const VectorXd& x) { return lengths(m, dd, x); }, qh);
            for (int a = 0; a < 2; ++a)
                require(rel_error(Bh.col(m.straight_actuators[static_cast<size_t>(a)].input_index), dlh.row(a).transpose()) < 1e-6,
                        "HURDF cable: B != (dl/dq)^T");
            MatrixXd dtau_h;
            cable_force(m, d, qh, uh, &dtau_h);
            const double eh = rel_error(dtau_h, fd([&](const VectorXd& x) { return cable_force(m, dd, x, uh); }, qh));
            std::cout << "HURDF FEM rod + general-axis joint: d(tau_c)/dq vs FD = " << eh << '\n';
            require(eh < 1e-6, "HURDF cable: d(tau_c)/dq differs from finite differences");
        }
        std::cout << "[ok] straight actuators: HURDF joint and rod cables\n";

        // ---- 8. HURDF segments: one actuator with two disconnected stretches is
        // one input and one column, identical to two cables sharing an input name.
        {
            auto load = [](const std::string& extension)
            {
                const std::filesystem::path path = std::filesystem::temp_directory_path()
                    / ("sorosimpp_segments_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".urdf");
                const std::string inertial = "<inertial><mass value='0.2'/><inertia ixx='1e-4' iyy='1e-4' izz='1e-4' ixy='0' ixz='0' iyz='0'/></inertial>";
                std::string urdf = "<robot name='t'><link name='base'/>";
                const char* parents[] = {"base", "l1", "l2"};
                const char* axes[] = {"0 0 1", "0 1 0", "1 0 1"};
                for (int i = 0; i < 3; ++i)
                {
                    const std::string child = "l" + std::to_string(i + 1);
                    urdf += "<link name='" + child + "'>" + inertial + "</link>"
                            "<joint name='j" + std::to_string(i + 1) + "' type='revolute'><parent link='" + parents[i]
                            + "'/><child link='" + child + "'/><origin xyz='0.1 0 0'/><axis xyz='" + axes[i] + "'/></joint>";
                }
                urdf += "<hurdf>" + extension + "</hurdf></robot>";
                std::ofstream(path) << urdf;
                LoadedRobot file = load_robot(path.string());
                std::filesystem::remove(path);
                return file;
            };
            const std::string p1 = "<point xyz='0.05 0.02 0'/><point link='l1' xyz='0.02 0.01 0.01'/>";
            const std::string p2 = "<point link='l2' xyz='0.01 0 0.02'/><point link='l3' xyz='0.03 0.02 0'/>";
            LoadedRobot seg = load("<actuator type='straight' name='tendon'><segment>" + p1 + "</segment><segment>" + p2
                                   + "</segment></actuator>");
            LoadedRobot two = load("<actuator type='straight' name='a' input='tendon'>" + p1 + "</actuator>"
                                   "<actuator type='straight' name='b' input='tendon'>" + p2 + "</actuator>");
            Linkage& m = seg.linkage;
            require(m.num_actuators() == 1 && m.num_straight_actuators() == 2 && seg.straight_actuators.size() == 2,
                    "segments: one input, one piece per segment");
            require(seg.straight_actuators[0].u == 0 && seg.straight_actuators[1].u == 0
                        && seg.straight_actuators[0].segment == 0 && seg.straight_actuators[1].segment == 1,
                    "segments: both pieces on the actuator's input");
            require(two.linkage.num_actuators() == 1, "shared input name: one input");

            LinkageData ds(m), dt(two.linkage);
            const VectorXd qq = 0.4 * VectorXd::Random(m.dof());
            const VectorXd uu = VectorXd::Constant(1, -3.0);
            for (LinkageData* dp : {&ds, &dt})
                dp->q = qq;
            inverse_dynamics_forward_jacobian(m, ds);
            compute_actuation_force_jacobians(m, ds);
            inverse_dynamics_forward_jacobian(two.linkage, dt);
            compute_actuation_force_jacobians(two.linkage, dt);
            const double e_B = (ds.B - dt.B).norm();
            MatrixXd ja, jb;
            cable_force(m, ds, qq, uu, &ja);
            cable_force(two.linkage, dt, qq, uu, &jb);
            const double e_D = (ja - jb).norm();
            std::cout << "HURDF segments vs shared input name: |dB| = " << e_B << ", |d(dtau_c/dq)| = " << e_D << '\n';
            require(e_B < 1e-14 && e_D < 1e-14, "segments differ from two cables sharing an input");
            LinkageData dd(m);
            const MatrixXd dlq = fd([&](const VectorXd& x) { return lengths(m, dd, x); }, qq);
            require(rel_error(ds.B.col(0), (dlq.row(0) + dlq.row(1)).transpose()) < 1e-6,
                    "segments: B != d(l_1 + l_2)/dq");

            expect_throws([&] { load("<actuator type='straight' name='t' spring_stiffness='50' prestrain='0.01'><segment>" + p1
                                    + "</segment><segment>" + p2 + "</segment></actuator>"); },
                         "an elastic cable has a single segment");
            expect_throws([&] { load("<actuator type='straight' name='t'>" + p1 + "<segment>" + p2 + "</segment></actuator>"); },
                         "put every <point> in a <segment>");
        }
        std::cout << "[ok] straight actuators: HURDF segments\n";

#ifdef EIGEN_RUNTIME_NO_MALLOC
        // ---- 9. Malloc-free once sized: every cable evaluation on the spacer-disk
        // rod (frame joints) and the tensegrity (elastic, multi-body).
        for (const char* robot : {"spacer_disk_rod", "tensegrity_prism"})
        {
            LoadedRobot file = load_robot(std::string(ROOT_DIR) + "/models/robots/" + robot + "/" + robot + ".urdf");
            const Linkage& m = file.linkage;
            LinkageData d(m);
            d.q = 0.2 * VectorXd::Random(m.dof());
            d.u = VectorXd::Constant(m.num_actuators(), -1.0);
            MatrixXd H = MatrixXd::Zero(m.dof(), m.dof());
            auto evaluate = [&]
            {
                inverse_dynamics_forward(m, d);
                compute_actuation_matrix(m, d);
                compute_straight_actuator_wrenches(m, d, false);
                inverse_dynamics_backward(m, d);
                inverse_dynamics_forward_mass(m, d);
                compute_actuation_force(m, d);
                compute_straight_actuator_wrenches(m, d, false);
                inverse_dynamics_backward_mass(m, d);
                add_straight_cable_stiffness(m, d, 1e-6, H);
                inverse_dynamics_forward_jacobian(m, d);
                compute_straight_actuator_wrenches(m, d, true);
                inverse_dynamics_backward_jacobian(m, d);
                compute_actuation_force_jacobians(m, d);
            };
            evaluate(); // first call sizes nothing new, but keep it outside the check
            Eigen::internal::set_is_malloc_allowed(false);
            for (int repeat = 0; repeat < 3; ++repeat) evaluate();
            Eigen::internal::set_is_malloc_allowed(true);
        }
        std::cout << "[ok] straight actuators: cable evaluation is malloc-free\n";
#endif
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
