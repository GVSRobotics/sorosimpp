#include "demo_linkage.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"

#include <chrono>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include "check.hpp"

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace
{

    double error(const MatrixXd& a, const MatrixXd& b)
    {
        return (a - b).norm() / std::max(1.0, b.norm());
    }

    void check_derivatives(bool closed, int z_order, bool small_rotation = false)
    {
        auto demo = build_demo_linkage();
        auto& model = demo.S;
        model.zanna_order = z_order;
        model.precompute_joints(); // rebuild the joints at this zanna_order
        model.set_gravity_vector(Vector3d(0.4, -1.2, -9.81));
        model.is_joints_multithreaded = false;
        LinkageData data(model), reference(model);
        const int n = model.dof(), a = model.num_actuators();
        auto set_state = [&]()
        {
            for (int i = 0; i < n; ++i) data.q(i) = 0.06 * std::sin(i + 0.3);
            for (int i = 0; i < a; ++i) data.u(i) = 0.7 * std::cos(i + 0.7);
            // Deliberately poison velocity-dependent fields: equilibrium must ignore them.
            data.qd.setConstant(2.0);
            data.qdd.setConstant(3.0);
            data.M.setConstant(17.0);
            data.dID_dqd.setConstant(19.0);
        };
        set_state();
        if (closed)
        {
            forward_equilibrium_jacobian(model, data);
            const int ja = model.rod_last_joint[demo.soft_body_rod];
            const int jb = model.rod_last_joint[demo.branch_soft_rod];
            Matrix4d ga = exp_SE3((Vector6d() << 0.1, -0.05, 0.02, 0.01, 0.02, 0.03).finished());
            Matrix4d gb = inverse_SE3(data.joints[jb].global.g) * data.joints[ja].global.g * ga;
            // Nonzero rotational/translation mismatch exercises the log differential.
            const double angle_scale = small_rotation ? 0.001 : 1.0;
            gb = (gb * exp_SE3((Vector6d() << 0.2 * angle_scale, -0.1 * angle_scale,
                0.15 * angle_scale, 0.03, -0.02, 0.04).finished())).eval();
            model.add_loop_closure(ja, jb, ga, gb);
            // Second, partially constrained loop, with reversed endpoint order.
            model.add_loop_closure(jb, ja, gb, ga, {0, 0, 1, 0, 0, 0});
            data.resize(model); // the model changed: re-size its data, then restore the state
            set_state();
        }
        EquilibriumWorkspace ws(model);
        for (int i = 0; i < model.num_closure_rows(); ++i) data.lambda(i) = 0.3 * std::cos(i + 0.4);
        reference.q = data.q;
        reference.u = data.u;
        reference.qd.setZero();
        reference.qdd.setZero();
        inverse_dynamics_forward_jacobian(model, reference);
        inverse_dynamics_backward_jacobian(model, reference);
        compute_tau_jacobians(model, reference);
        // lambda = 0 first: the closure reaction rides ID, so compare plain ID.
        const VectorXd lambda0 = data.lambda;
        data.lambda.setZero();
        compute_equilibrium_residual_jacobians(model, data, ws);
        require(error(data.ID, reference.ID) < 1e-11, "Static ID differs from full ID");
        require(error(data.dID_dq, reference.dID_dq) < 1e-10,
                "Static gravity Jacobian differs from full ID");
        const VectorXd static_ID = data.ID;
        data.lambda = lambda0;
        compute_equilibrium_residual_jacobians(model, data, ws);
        require(error(data.tau, reference.tau) < 1e-12, "Static tau includes damping");
        require((data.qd.array() == 2.0).all() && (data.qdd.array() == 3.0).all(),
                "Residual evaluator modified velocities");
        require((data.M.array() == 17.0).all() && (data.dID_dqd.array() == 19.0).all(),
                "Equilibrium computed unused dynamics derivatives");
        if (closed)
            require(error(static_ID - data.ID, data.constraint_jacobian.transpose() * data.lambda) < 1e-11,
                    "Closure reaction folded into ID differs from A^T lambda");
        const MatrixXd analytical_q = ws.dR_dq, analytical_u = ws.dR_du, analytical_lambda = ws.dR_dlambda;
        const VectorXd initial_R = ws.R;
        if (closed)
        {
            const VectorXd constraint = data.constraint_residual;
            const MatrixXd dC_dq = data.d_constraint_residual_dq;
            const Vector6d slot_F = data.applied_wrenches[model.num_point_wrenches() + 1].F;
            const MatrixXd slot_dF = data.applied_wrenches[model.num_point_wrenches() + 1].dF_dq;
            const auto* relative_storage = data.loop_closure.J_rel.data();
            const auto* omega_storage = data.loop_closure.dOmega_AB_dq.data();
            const auto* scratch_storage = data.loop_closure.J_A_cl.data();
            // Guard the complete closure step, including its calls into the
            // joint wrench projection, not just explicit local declarations.
#ifdef EIGEN_RUNTIME_NO_MALLOC
#ifdef EIGEN_NO_DEBUG
#error Allocation tests require Eigen assertions enabled
#endif
            Eigen::internal::set_is_malloc_allowed(false);
#endif
            for (int repeat = 0; repeat < 4; ++repeat)
            {
                closure_constraints_equilibrium(model, data);
                closure_jacobians_equilibrium(model, data);
            }
#ifdef EIGEN_RUNTIME_NO_MALLOC
            Eigen::internal::set_is_malloc_allowed(true);
#endif
            require(relative_storage == data.loop_closure.J_rel.data()
                        && omega_storage == data.loop_closure.dOmega_AB_dq.data()
                        && scratch_storage == data.loop_closure.J_A_cl.data(),
                    "Constraint evaluation reallocated scratch buffers");
            require(error(data.constraint_residual, constraint) < 1e-12 && error(data.d_constraint_residual_dq, dC_dq) < 1e-12
                        && error(data.applied_wrenches[model.num_point_wrenches() + 1].F, slot_F) < 1e-12
                        && error(data.applied_wrenches[model.num_point_wrenches() + 1].dF_dq, slot_dF) < 1e-12,
                    "Reused constraint scratch changed the results");
        }
        compute_equilibrium_residual(model, data, ws);
        require(error(initial_R, ws.R) < 1e-12, "Value and derivative tiers disagree");
        const double h = 1e-6;
        auto finite_difference = [&](VectorXd& x)
        {
            MatrixXd result(ws.R.size(), x.size());
            for (int k = 0; k < x.size(); ++k)
            {
                const double saved = x(k);
                x(k) = saved + h;
                compute_equilibrium_residual(model, data, ws);
                const VectorXd plus = ws.R;
                x(k) = saved - h;
                compute_equilibrium_residual(model, data, ws);
                result.col(k) = (plus - ws.R) / (2 * h);
                x(k) = saved;
            }
            return result;
        };
        const MatrixXd fd_q = finite_difference(data.q);
        const double q_error = error(analytical_q, fd_q);
        const double u_error = error(analytical_u, finite_difference(data.u));
        const double lambda_error = error(analytical_lambda, finite_difference(data.lambda));
        std::cout << "Z" << z_order << (closed ? " closed" : " open") << " derivative errors q/u/lambda: "
                  << q_error << " / " << u_error << " / " << lambda_error << '\n';
        require(q_error < 2e-6 && u_error < 2e-6 && lambda_error < 2e-6, "Equilibrium finite difference mismatch");
        // Separate closure checks prevent stiffness from hiding errors in small blocks.
        if (closed)
        {
            require(error(analytical_q.bottomRows(model.num_closure_rows()), fd_q.bottomRows(model.num_closure_rows())) < 2e-6,
                    "Closure pose Jacobian mismatch");
            const VectorXd saved_lambda = data.lambda;
            data.lambda.setZero();
            compute_equilibrium_residual_jacobians(model, data, ws);
            const MatrixXd no_reaction_q = ws.dR_dq;
            const MatrixXd fd_no_reaction = finite_difference(data.q);
            require(error(analytical_q - no_reaction_q, fd_q - fd_no_reaction) < 2e-6,
                    "Closure reaction derivative mismatch");
            data.lambda = saved_lambda;
        }
    }

    Link mass(double value)
    {
        Link link;
        link.is_soft = false;
        link.geometry.type = CrossSectionType::Custom;
        link.M = Matrix6d::Identity();
        link.M.bottomRightCorner<3, 3>() *= value;
        link.validate();
        return link;
    }

    int add_slider(Linkage& model, int instance, double stiffness, bool active = false, bool prescribed = false)
    {
        Rod slider({0, 0, 0, 1, 0, 0}, Vector6d::Zero(),
                   stiffness * MatrixXd::Identity(1, 1), 0.5 * MatrixXd::Identity(1, 1),
                   !active ? JointControl::Passive : prescribed ? JointControl::Motion : JointControl::Effort);
        return model.add_rod(slider, Linkage::NO_PARENT, Matrix4d::Identity(), {instance});
    }

    void check_solves()
    {
        Linkage model;
        const int a = model.add_link(mass(1.0)), b = model.add_link(mass(2.0));
        const int ra = add_slider(model, a, 10.0), rb = add_slider(model, b, 20.0);
        model.set_gravity_vector(Vector3d(-9.81, 0, 0));
        model.precompute_joints();
        model.add_loop_closure(model.rod_last_joint[ra], model.rod_last_joint[rb],
                             Matrix4d::Identity(), Matrix4d::Identity(), {1, 1, 1, 0, 1, 1});
        LinkageData data(model);
        data.q << 0.1, -0.2;
        EquilibriumWorkspace ws(model);
        auto solved = solve_equilibrium(model, data, ws);
        require(solved.converged, "Coupled slider equilibrium failed");
        require((data.q.array() + 0.981).abs().maxCoeff() < 1e-10,
                "Closed equilibrium differs from analytic spring solution");
        require(solved.constraint_norm < 1e-10 && solved.force_norm < 1e-10, "Unbalanced closed solution");

        // Different stiffnesses produce a nonzero closure reaction.
        model.K(1, 1) = 30.0;
        solved = solve_equilibrium(model, data, ws);
        require(solved.converged && (data.q.array() + 29.43 / 40.0).abs().maxCoeff() < 1e-10,
                "Closed equilibrium with reaction failed");
        // lambda = closure force ON body b (joint_B) in a's frame, so it opposes a's spring load.
        require(std::abs(data.lambda(0) + (10.0 * data.q(0) + 9.81)) < 1e-10,
                "Wrong closure reaction sign or magnitude");

        Linkage controlled;
        const int c = controlled.add_link(mass(2.0));
        add_slider(controlled, c, 10.0, true, true);
        controlled.set_gravity_vector(Vector3d(-9.81, 0, 0));
        controlled.precompute_joints();
        LinkageData held(controlled);
        held.q(0) = 0.2;
        held.u(0) = -5.0;
        held.qd.setOnes();
        EquilibriumWorkspace held_ws;
        solved = solve_equilibrium(controlled, held, held_ws);
        require(solved.converged && held.q(0) == 0.2, "Prescribed position moved");
        require(std::abs(held.u(0) - 21.62) < 1e-10, "Wrong holding force");
        require(held.qd.isZero() && held.qdd.isZero(), "Solver left nonzero velocities");

        Linkage forced;
        const int f = forced.add_link(mass(2.0));
        add_slider(forced, f, 10.0, true, false);
        forced.set_gravity_vector(Vector3d(-9.81, 0, 0));
        forced.precompute_joints();
        LinkageData free(forced);
        free.u(0) = 5;
        EquilibriumWorkspace free_ws(forced);
        solved = solve_equilibrium(forced, free, free_ws);
        require(solved.converged && free.u(0) == 5, "Prescribed input changed");
        require(std::abs(free.q(0) + 1.462) < 1e-10, "Wrong forced equilibrium");

        EquilibriumOptions options;
        options.max_iterations = 0;
        free.q(0) = 0;
        solved = solve_equilibrium(forced, free, free_ws, options);
        require(!solved.converged && solved.status == EquilibriumStatus::MaxIterations
                    && free.q(0) == 0, "Iteration limit not reported");
        forced.K.setZero();
        solved = solve_equilibrium(forced, free, free_ws);
        require(!solved.converged && solved.status == EquilibriumStatus::SingularJacobian,
                "Unbalanced unconstrained translation must fail");
        options.force_tolerance = -1;
        bool rejected = false;
        try { solve_equilibrium(forced, free, free_ws, options); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Invalid tolerance accepted");
        // Scratch follows the LinkageData lifecycle and does not alias copies.
        LinkageData copied = data;
        require(copied.loop_closure.J_rel.data() != data.loop_closure.J_rel.data(),
                "Copied LinkageData shares constraint scratch");
        copied.resize(controlled);
        require(copied.loop_closure.J_rel.cols() == controlled.dof()
                    && copied.loop_closure.dOmega_AB_dq.cols() == controlled.dof()
                    && copied.loop_closure.J_A_cl.cols() == controlled.dof(),
                "Constraint scratch did not follow LinkageData::resize");
        copied.loop_closure.clear();
        require(copied.loop_closure.J_rel.size() == 0
                    && copied.loop_closure.dOmega_AB_dq.size() == 0
                    && copied.loop_closure.J_A_cl.size() == 0,
                "Constraint scratch clear retained dynamic storage");
        std::cout << "[ok] Closed equilibrium, reactions, prescribed coordinates/inputs, failure statuses\n";
    }

    void check_soft_solve()
    {
        auto demo = build_demo_linkage(true, false);
        LinkageData data(demo.S);
        data.q.setZero();
        data.u.setConstant(0.2);
        EquilibriumWorkspace ws(demo.S);
        EquilibriumOptions options;
        options.max_iterations = 80;
        const auto result = solve_equilibrium(demo.S, data, ws, options);
        std::cout << "Soft equilibrium: iterations=" << result.iterations << " force residual=" << result.force_norm << '\n';
        require(result.converged, "Actuated branched soft equilibrium did not converge");
        require(data.q.norm() > 1e-5, "Soft equilibrium did not deform");
        for (int i : demo.S.dof_partition.driven_dofs) require(data.q(i) == 0, "Moved held coordinate");
        for (int i : demo.S.dof_partition.given_inputs) require(data.u(i) == 0.2, "Changed known tension");

        // The trust-region dogleg from the same guess reaches the same root.
        EquilibriumOptions dogleg = options;
        dogleg.method = EquilibriumMethod::TrustRegionDogleg;
        {
            LinkageData dd(demo.S);
            dd.q.setZero();
            dd.u.setConstant(0.2);
            EquilibriumWorkspace dws(demo.S);
            const auto d = solve_equilibrium(demo.S, dd, dws, dogleg);
            const double diff = (dd.q - data.q).cwiseAbs().maxCoeff();
            std::cout << "Soft equilibrium (dogleg): iterations=" << d.iterations
                      << " residual evals=" << d.residual_evaluations << " |q - q_newton|=" << diff << '\n';
            require(d.converged && diff < 1e-8, "Dogleg soft equilibrium differs from damped Newton");

            // A small initial radius forces truncated Cauchy / dogleg steps
            // and radius growth before the Gauss-Newton step fits.
            EquilibriumOptions small = dogleg;
            small.initial_radius = 1e-4;
            small.max_iterations = 200;
            dd.q.setZero();
            const auto s = solve_equilibrium(demo.S, dd, dws, small);
            const double diff_small = (dd.q - data.q).cwiseAbs().maxCoeff();
            std::cout << "Soft equilibrium (dogleg, small radius): iterations=" << s.iterations
                      << " residual evals=" << s.residual_evaluations << " |q - q_newton|=" << diff_small << '\n';
            require(s.converged && s.iterations > d.iterations && diff_small < 1e-8,
                    "Dogleg with an active trust region failed");
        }

        // Close two deformed soft tips at the solved relative pose, then
        // perturb the guess and require both force and pose convergence.
        const int ja = demo.S.rod_last_joint[demo.soft_body_rod];
        const int jb = demo.S.rod_last_joint[demo.branch_soft_rod];
        const Matrix4d offset = inverse_SE3(data.joints[jb].global.g) * data.joints[ja].global.g;
        demo.S.add_loop_closure(ja, jb, Matrix4d::Identity(), offset);
        const VectorXd solved_q = data.q, solved_u = data.u;
        data.resize(demo.S); // the model changed: re-size its data, then restore the state
        data.q = solved_q;
        data.u = solved_u;
        for (int i : demo.S.dof_partition.free_dofs) data.q(i) += 0.02 * std::sin(i + 1.0);
        const VectorXd guess_q = data.q, guess_lambda = data.lambda;
        const auto closed = solve_equilibrium(demo.S, data, ws, options);
        std::cout << "Soft closed equilibrium: iterations=" << closed.iterations
                  << " force=" << closed.force_norm << " closure=" << closed.constraint_norm << '\n';
        require(closed.converged, "Deformed soft-tip closed equilibrium failed");
        {
            LinkageData dd(demo.S);
            dd.q = guess_q;
            dd.u = solved_u;
            dd.lambda = guess_lambda;
            EquilibriumWorkspace dws(demo.S);
            const auto d = solve_equilibrium(demo.S, dd, dws, dogleg);
            const double diff = (dd.q - data.q).cwiseAbs().maxCoeff();
            std::cout << "Soft closed equilibrium (dogleg): iterations=" << d.iterations
                      << " residual evals=" << d.residual_evaluations << " |q - q_newton|=" << diff << '\n';
            require(d.converged && diff < 1e-8, "Dogleg closed equilibrium differs from damped Newton");
        }
    }

    void benchmark()
    {
        auto demo = build_demo_linkage();
        demo.S.is_joints_multithreaded = false; // Compare the algorithms on one thread.
        LinkageData full(demo.S), equilibrium(demo.S);
        for (int i = 0; i < demo.S.dof(); ++i) full.q(i) = 0.05 * std::sin(i + 1.0);
        full.u.setConstant(0.5);
        equilibrium.q = full.q;
        equilibrium.u = full.u;
        EquilibriumWorkspace ws(demo.S);
        VectorXd R(demo.S.dof());
        MatrixXd J(demo.S.dof(), demo.S.dof());
        double checksum = 0;
        auto time = [&](auto&& function)
        {
            for (int i = 0; i < 100; ++i) function();
            std::vector<double> batches;
            for (int batch = 0; batch < 7; ++batch)
            {
                auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 500; ++i) function();
                batches.push_back(std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - start).count() / 500);
                checksum += full.ID.sum() + equilibrium.ID.sum();
            }
            std::sort(batches.begin(), batches.end());
            return batches[batches.size() / 2];
        };
        const double old_value = time([&] {
            inverse_dynamics_forward(demo.S, full); inverse_dynamics_backward(demo.S, full);
            compute_tau(demo.S, full); R = full.tau - full.ID;
        });
        const double new_value = time([&] { compute_equilibrium_residual(demo.S, equilibrium, ws); });
        const double old_jac = time([&] {
            inverse_dynamics_forward_jacobian(demo.S, full); inverse_dynamics_backward_jacobian(demo.S, full);
            compute_tau_jacobians(demo.S, full); R = full.tau - full.ID;
            J = full.dtau_dq - full.dID_dq;
        });
        const double new_jac = time([&] { compute_equilibrium_residual_jacobians(demo.S, equilibrium, ws); });
        std::cout << "Benchmark (median us/call, open actuated branched linkage, one thread):\n"
                  << "  Residual: full=" << old_value << " equilibrium=" << new_value
                  << " speedup=" << old_value / new_value << "x\n"
                  << "  Residual+Jacobian: full=" << old_jac << " equilibrium=" << new_jac
                  << " speedup=" << old_jac / new_jac << "x (checksum=" << checksum << ")\n";
    }
}

int main(int argc, char** argv)
{
    try
    {
        for (int z : {2, 4})
        {
            check_derivatives(false, z);
            check_derivatives(true, z);
            check_derivatives(true, z, true);
        }
        check_solves();
        check_soft_solve();
        if (argc > 1 && std::string(argv[1]) == "--benchmark") benchmark();
        std::cout << "[ok] Equilibrium tests passed\n";
#ifdef EIGEN_RUNTIME_NO_MALLOC
        std::cout << "[ok] Closure values and Jacobians evaluated with Eigen heap allocation disabled\n";
#endif
        return 0;
    }
    catch (const std::exception& e) { std::cerr << "[FAIL] " << e.what() << '\n'; return 1; }
}
