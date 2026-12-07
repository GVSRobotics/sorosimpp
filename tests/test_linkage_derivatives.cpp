// Finite-difference validation of Rod::actuation_jacobian and of the forward-dynamics
// Jacobians (ForwardDynamics Fx, Fu).
//
// Build: cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo (-O3 -march=native, no fast-math).

#include "fd_harness.hpp"
#include "demo_linkage.hpp"
#include "sorosimpp/algorithms/mechanics/DynamicsResidual.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"

#include <cstdio>

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace
{
    constexpr double TOL = 1.0e-6;

    // ===== Rod::actuation_jacobian, d[Phi_a(xi;q) u]/dq =====
    // branch_soft_rod (elastic, LegendrePolynomial, 2 straight cables) --
    // the only actuated elastic rod in the shared demo topology.
    bool check_rod_actuation_jacobian()
    {
        const DemoLinkage demo = build_demo_linkage();
        const Rod& rod = demo.S.rods[demo.branch_soft_rod].rod;
        const int n = rod.dof();
        const int m = rod.num_actuators();

        double max_err_dq = 0.0, max_err_du = 0.0;
        for(unsigned seed : {101u, 202u, 303u})
        {
            const VectorXd q0 = fdcheck::seeded_vector(n, seed, 0.05);
            const VectorXd u0 = fdcheck::seeded_vector(m, seed + 1, 8.0);

            VectorXd tau_a(n);
            MatrixXd dtau_a_dq(n, n);
            MatrixXd B(n, m);
            rod.actuation_jacobian(q0, u0, tau_a, dtau_a_dq, B);

            const MatrixXd fd_dq = fdcheck::numerical_jacobian(
                [&](const VectorXd& q) -> VectorXd { return rod.actuation_matrix(q) * u0; }, q0);
            const MatrixXd fd_du = fdcheck::numerical_jacobian(
                [&](const VectorXd& u) -> VectorXd { return rod.actuation_matrix(q0) * u; }, u0);

            max_err_dq = std::max(max_err_dq, fdcheck::rel_error(dtau_a_dq, fd_dq));
            max_err_du = std::max(max_err_du, fdcheck::rel_error(B, fd_du));
        }

        std::printf("Rod::actuation_jacobian: dtau_a_dq max rel err %.2e, B(=dtau_a_du) max rel err %.2e (tol %.0e)\n",
                    max_err_dq, max_err_du, TOL);
        return max_err_dq <= TOL && max_err_du <= TOL;
    }

    // ===== ForwardDynamics Fx/Fu = d(qdd)/d(q,qd,u) =====

    VectorXd qdd_at(const Linkage& model, LinkageData& data, ForwardDynamicsWorkspace& ws,
                   const VectorXd& q, const VectorXd& qd, const VectorXd& u)
    {
        data.q = q;
        data.qd = qd;
        data.u = u;
        compute_forward_dynamics(model, data, ws);
        return data.qdd;
    }

    bool check_forward_dynamics_jacobians(bool is_damped)
    {
        DemoLinkage demo = build_demo_linkage();
        demo.S.set_gravity_vector(Vector3d(0.5, -1.2, -9.81)); // non-axis-aligned, same as test_idbackwardpass
        demo.S.is_damped = is_damped;

        const Linkage& model = demo.S;
        const int n = model.dof();
        const int m = model.num_actuators();

        LinkageData data(model);
        ForwardDynamicsWorkspace ws;
        ws.resize(n);

        double max_err_dq = 0.0, max_err_dqd = 0.0, max_err_du = 0.0;
        for(unsigned seed : {11u, 22u, 33u})
        {
            const VectorXd q0  = fdcheck::seeded_vector(n, seed,       0.05);
            const VectorXd qd0 = fdcheck::seeded_vector(n, seed + 100, 0.1);
            const VectorXd u0  = fdcheck::seeded_vector(m, seed + 200, 2.0);

            data.q = q0;
            data.qd = qd0;
            data.u = u0;

            MatrixXd dqdd_dq(n, n), dqdd_dqd(n, n), dqdd_du(n, m);
            compute_forward_dynamics_jacobians(model, data, ws, dqdd_dq, dqdd_dqd, dqdd_du);

            // qdd(.) probed via the SAME cheap primitive compute_forward_dynamics
            // relies on internally -- an independent evaluation of the same
            // "ID+M-only" ledger-11 code path, not of the Jacobian sweep
            // itself, so this is a genuine FD cross-check.
            const MatrixXd fd_dq = fdcheck::numerical_jacobian(
                [&](const VectorXd& q) { return qdd_at(model, data, ws, q, qd0, u0); }, q0);
            // At fixed q/u, acceleration is quadratic in qd (Coriolis) plus
            // linear damping, so centered differences have no truncation
            // error in this variable. A wider step avoids subtracting ~1e6
            // elastic accelerations to recover an O(1) undamped derivative.
            const MatrixXd fd_dqd = fdcheck::numerical_jacobian(
                [&](const VectorXd& qd) { return qdd_at(model, data, ws, q0, qd, u0); }, qd0, 1.0e-1);
            const MatrixXd fd_du = fdcheck::numerical_jacobian(
                [&](const VectorXd& u) { return qdd_at(model, data, ws, q0, qd0, u); }, u0);

            max_err_dq  = std::max(max_err_dq,  fdcheck::rel_error(dqdd_dq,  fd_dq));
            max_err_dqd = std::max(max_err_dqd, fdcheck::rel_error(dqdd_dqd, fd_dqd));
            max_err_du  = std::max(max_err_du,  fdcheck::rel_error(dqdd_du,  fd_du));
        }

        std::printf("ForwardDynamics Fx/Fu (damping %s): dqdd_dq max rel err %.2e, dqdd_dqd max rel err %.2e, "
                    "dqdd_du max rel err %.2e (tol %.0e)\n",
                    is_damped ? "on" : "off", max_err_dq, max_err_dqd, max_err_du, TOL);
        return max_err_dq <= TOL && max_err_dqd <= TOL && max_err_du <= TOL;
    }

    bool check_damping_toggle()
    {
        DemoLinkage demo = build_demo_linkage();
        Linkage& model = demo.S;
        const int n = model.dof();
        const int m = model.num_actuators();
        Linkage reference = model;
        reference.D.setZero(); // Independent undamped reference, with its toggle still enabled.
        reference.is_damped = true;

        LinkageData data(model), reference_data(reference);
        data.q = reference_data.q = fdcheck::seeded_vector(n, 901, 0.05);
        data.qd = reference_data.qd = fdcheck::seeded_vector(n, 902, 0.1);
        data.qdd = reference_data.qdd = fdcheck::seeded_vector(n, 903, 0.2);
        data.u = reference_data.u = fdcheck::seeded_vector(m, 904, 2.0);
        const VectorXd damping_force = model.D * data.qd;
        if (damping_force.norm() < 1.0e-8)
        {
            std::printf("Damping toggle test requires a nonzero damping force\n");
            return false;
        }

        ImplicitEulerWorkspace residual, reference_residual;
        residual.resize(n, m);
        reference_residual.resize(n, m);
        model.is_damped = true;
        compute_dynamics_residual_jacobians(model, data, residual);
        const VectorXd damped_R = residual.R;
        const MatrixXd damped_dR_dqd = residual.dR_dqd;

        model.is_damped = false;
        compute_dynamics_residual_jacobians(model, data, residual);
        compute_dynamics_residual_jacobians(reference, reference_data, reference_residual);
        double max_err = fdcheck::rel_error(residual.R, reference_residual.R);
        max_err = std::max(max_err, fdcheck::rel_error(data.tau, reference_data.tau));
        max_err = std::max(max_err, fdcheck::rel_error(residual.dR_dqd, reference_residual.dR_dqd));
        max_err = std::max(max_err, fdcheck::rel_error(damped_R - residual.R, damping_force));
        max_err = std::max(max_err, fdcheck::rel_error(damped_dR_dqd - residual.dR_dqd, model.D));
        compute_dynamics_residual(model, data, residual);
        max_err = std::max(max_err, fdcheck::rel_error(residual.R, reference_residual.R));

        ForwardDynamicsWorkspace ws, reference_ws;
        ws.resize(n);
        reference_ws.resize(n);
        MatrixXd dqdd_dq(n, n), dqdd_dqd(n, n), dqdd_du(n, m);
        MatrixXd reference_dqdd_dq(n, n), reference_dqdd_dqd(n, n), reference_dqdd_du(n, m);
        compute_forward_dynamics_jacobians(model, data, ws, dqdd_dq, dqdd_dqd, dqdd_du);
        compute_forward_dynamics_jacobians(reference, reference_data, reference_ws,
                                        reference_dqdd_dq, reference_dqdd_dqd, reference_dqdd_du);
        max_err = std::max(max_err, fdcheck::rel_error(data.qdd, reference_data.qdd));
        max_err = std::max(max_err, fdcheck::rel_error(dqdd_dq, reference_dqdd_dq));
        max_err = std::max(max_err, fdcheck::rel_error(dqdd_dqd, reference_dqdd_dqd));
        max_err = std::max(max_err, fdcheck::rel_error(dqdd_du, reference_dqdd_du));
        std::printf("Disabled damping vs zero-D reference: max rel err %.2e (tol 1e-9)\n", max_err);
        return max_err <= 1.0e-9;
    }

    // Sanity: compute_forward_dynamics (cheap, ID+M-only) and
    // compute_forward_dynamics_jacobians must agree on qdd EXACTLY -- the
    // Jacobian entry point's step (1) IS a call to the cheap one, so this
    // just guards against a future edit breaking that reuse silently.
    bool check_cheap_primitive_agrees_with_jacobian_entry_point()
    {
        DemoLinkage demo = build_demo_linkage();
        demo.S.set_gravity_vector(Vector3d(0.5, -1.2, -9.81));

        const Linkage& model = demo.S;
        const int n = model.dof();
        const int m = model.num_actuators();

        LinkageData data_cheap(model);
        LinkageData data_full(model);
        ForwardDynamicsWorkspace ws_cheap, ws_full;
        ws_cheap.resize(n);
        ws_full.resize(n);

        const VectorXd q0  = fdcheck::seeded_vector(n, 555, 0.05);
        const VectorXd qd0 = fdcheck::seeded_vector(n, 666, 0.1);
        const VectorXd u0  = fdcheck::seeded_vector(m, 777, 2.0);

        const VectorXd qdd_cheap = qdd_at(model, data_cheap, ws_cheap, q0, qd0, u0);

        data_full.q = q0;
        data_full.qd = qd0;
        data_full.u = u0;
        MatrixXd dqdd_dq(n, n), dqdd_dqd(n, n), dqdd_du(n, m);
        compute_forward_dynamics_jacobians(model, data_full, ws_full, dqdd_dq, dqdd_dqd, dqdd_du);

        const double err = (qdd_cheap - data_full.qdd).cwiseAbs().maxCoeff();
        std::printf("compute_forward_dynamics vs compute_forward_dynamics_jacobians qdd agreement: max abs err %.2e (tol 1e-9)\n", err);
        return err <= 1.0e-9;
    }
}

int main()
{
    bool ok = true;

    std::printf("--- Rod::actuation_jacobian, d[Phi_a u]/dq ---\n");
    ok = check_rod_actuation_jacobian() && ok;

    std::printf("\n--- ForwardDynamics Fx/Fu ---\n");
    ok = check_cheap_primitive_agrees_with_jacobian_entry_point() && ok;
    ok = check_damping_toggle() && ok;
    ok = check_forward_dynamics_jacobians(true) && ok;
    ok = check_forward_dynamics_jacobians(false) && ok;

    std::printf(ok ? "ALL PASS\n" : "FAILURES PRESENT\n");
    return ok ? 0 : 1;
}
