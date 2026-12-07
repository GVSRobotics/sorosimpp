#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
#ifdef SOROSIMPP_TEST_VIEWER
#include "sorosimpp/viz/Viewer.hpp"
#include "sorosimpp/viz/HurdfVisuals.hpp"
#endif
#include "demo_linkage.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include "check.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{

    void check_last_newton_update()
    {
        DAEKnownUnknown idx;
        idx.free_dofs = {0};
        ImplicitEulerWorkspace ws;
        ws.resize(1, 0);
        const VectorXd q_n = VectorXd::Zero(1);
        const VectorXd qd_n = VectorXd::Zero(1);
        VectorXd q = q_n, qd = qd_n, qdd = qd_n, u(0), lambda(0); // no loop closures
        const double dt = 0.25;
        DAEResidualFn linear_residual = [&](bool want_jacobian)
        {
            ws.R(0) = qdd(0) - 2.0;
            if (want_jacobian)
            {
                ws.dR_dq.setZero();
                ws.dR_dqd.setZero();
                ws.dR_dqdd.setIdentity();
            }
        };
        ImplicitEulerStats stats;
        require(implicit_euler_DAE_solve(idx, q_n, qd_n, dt, q, qd, qdd, u, lambda,
                                     ws, linear_residual, 1.0e-12, 1, 0.0, &stats),
                "a linear residual solved by the final Newton update was reported as a failure");
        require(std::abs(q(0) - 0.125) < 1.0e-12 && std::abs(qd(0) - 0.5) < 1.0e-12
                && std::abs(qdd(0) - 2.0) < 1.0e-12 && ws.R.norm() < 1.0e-12,
                "last-iteration convergence did not leave a consistent backward-Euler state");
        require(stats.n_jacobian_refreshes == 1, "linear residual should need exactly one Newton update");

        // A genuinely unconverged last update must still report failure.
        qd(0) = 0.25; // initial acceleration = 1; Newton takes it to 1.5, not sqrt(2).
        DAEResidualFn nonlinear_residual = [&](bool want_jacobian)
        {
            ws.R(0) = qdd(0) * qdd(0) - 2.0;
            if (want_jacobian)
            {
                ws.dR_dq.setZero();
                ws.dR_dqd.setZero();
                ws.dR_dqdd(0, 0) = 2.0 * qdd(0);
            }
        };
        require(!implicit_euler_DAE_solve(idx, q_n, qd_n, dt, q, qd, qdd, u, lambda,
                                      ws, nonlinear_residual, 1.0e-12, 1),
                "an unconverged final Newton update was reported as successful");
        require(std::abs(ws.R(0) - 0.25) < 1.0e-12,
                "failed Newton solve did not leave the final residual synchronized");
        std::cout << "[ok] last allowed Newton update reports convergence accurately\n";
    }

    // Builds the scenario this test is exercising: spherical joint fully
    // passive (is_active=false -- unforced, no actuator, not part of
    // dof_partition at all), revolute joint motion-controlled instead of
    // effort-controlled (q known/prescribed via a caller-given qd each
    // step, u the solved reaction torque), branch_soft_rod's two straight
    // cables effort-controlled as usual (u given) -- soft_body_rod (behind
    // the spherical joint) is always passive, see demo_linkage.hpp.
    DemoLinkage build_scenario()
    {
        DemoLinkage demo = build_demo_linkage(/*spherical_active=*/false,
                                            /*revolute_wrench_ctrl=*/false);
        demo.S.set_gravity_vector(Vector3d(0, 0, -9.81));
        return demo;
    }

    // Independent re-check of the residual at a given (q, qd, qdd, u) state
    // -- deliberately re-derives ID/tau from scratch rather than trusting
    // compute_implicit_euler_step's own internal convergence flag, so a bug in
    // that flag itself wouldn't silently pass this test.
    double residual_norm(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward_jacobian(model, data);
        inverse_dynamics_backward_jacobian(model, data);
        compute_tau(model, data);
        return (data.ID - data.tau).norm();
    }
}

int main(int argc, char** argv)
{
    // "gl" opts into the native viewer at the end (blocking, opens a
    // window) -- off by default so a plain test run stays fast/headless.
    bool show_viewer = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "gl") show_viewer = true;

    try
    {
        check_last_newton_update();
        DemoLinkage demo = build_scenario();
        const Linkage& model = demo.S;
        const auto& ku = model.dof_partition;

        // Topology sanity for this specific config: only the revolute
        // joint is motion-controlled (spherical is passive,
        // not part of dof_partition at all).
        require(ku.n_driven == 1, "expected exactly 1 known-q dof (revolute), got " + std::to_string(ku.n_driven));
        require(ku.driven_dofs.size() == 1, "driven_dofs size mismatch");
        require(ku.solved_inputs.size() == 1, "solved_inputs size mismatch");
        require(model.num_actuators() == 3,
                "expected 3 actuators (revolute + 2 cables, spherical excluded since passive), got "
                + std::to_string(model.num_actuators()));
        std::cout << "[ok] scenario topology: revolute motion-controlled, spherical passive, "
                  << "n_driven=" << ku.n_driven << " n_act=" << model.num_actuators() << "\n";

        const int revolute_q = ku.driven_dofs[0];
        const int revolute_u = ku.solved_inputs[0];
        const double revolute_qd_const = 2.0; // rad/s, prescribed -- ~1 full turn every ~3.14s

        LinkageData data(model);
        data.q.setZero();
        data.qd.setZero();
        data.qdd.setZero();
        data.u.setZero();

        const double q0_revolute = data.q(revolute_q);

        const double dt = 0.01;
        const double T_total = 10.0; // 0 -> 10s, 1000 steps
        const double u_final = -10.0; // N

        InputFunction inputs = [&](double t, GeneralizedData& gen)
        {
            gen.qd(revolute_q) = revolute_qd_const;
            const double ramp = u_final * (t / T_total); // linear 0 -> u_final over [0, T_total]
            for (int idx : ku.given_inputs)
                gen.u(idx) = ramp;
        };

        // chord_tol left at its default (0.0, disabled): a modified-Newton/
        // chord Jacobian-reuse mode exists (see ImplicitStepping.hpp) but this
        // linkage's revolute joint keeps rotating continuously, so the
        // Jacobian goes stale almost every 10ms step -- residual rarely stays
        // below any useful chord_tol long enough to pay off. ode15s gets real
        // mileage out of the same trick by pairing it with *adaptive step
        // size* (grow dt while the Jacobian stays valid); without that, reuse
        // isn't worth enabling here. Kept available as an opt-in for scenarios
        // that actually suit it (slowly-varying states, or large-dof systems
        // where LU factorization cost dominates more) -- see the chord-reuse
        // correctness check further down for it exercised on this same model.
        Trajectory traj;
        const auto start = std::chrono::steady_clock::now();
        StepOptions opt;
        opt.dt = dt;
        opt.integrator = Integrator::ImplicitEuler;
        rollout(model, nullptr, data, T_total, {inputs}, opt, traj);
        const auto end = std::chrono::steady_clock::now();
        std::cout << "[ok] rollout() (implicit Euler) completed without throwing "
                     "(every step's Newton solve converged)\n";

        const int n_steps = static_cast<int>(std::lround(T_total / dt));
        const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "[info] dof=" << model.dof() << " n_joints=" << model.num_joints()
                  << " n_steps=" << n_steps << "\n";
        std::cout << "[time] rollout() (implicit Euler): " << total_ms << " ms total, "
                  << (total_ms / n_steps) * 1000.0 << " us/step (dt=" << dt << "s, T=" << T_total << "s)\n";

        require(traj.T.size() == n_steps + 1, "Trajectory.T size mismatch");
        require(traj.Q.cols() == n_steps + 1 && traj.Qd.cols() == n_steps + 1 && traj.Qdd.cols() == n_steps + 1,
                "Trajectory Q/Qd/Qdd column count mismatch");
        require(traj.Q.rows() == model.dof(), "Trajectory row count != model.dof()");
        require(traj.U.rows() == model.num_actuators() && traj.U.cols() == n_steps + 1,
                "Trajectory U size mismatch");
        for (int s = 0; s <= n_steps; ++s)
            require(std::abs(traj.T(s) - s * dt) < 1.0e-12, "T(" + std::to_string(s) + ") mismatch");
        std::cout << "[ok] Trajectory (Q/Qd/Qdd/U/T) preallocated/filled at the expected size\n";

        // The prescribed joint's q must match the EXACT implicit-Euler
        // integration of the constant prescribed qd -- not an
        // approximation, this is the literal q_{n+1}=q_n+dt*qd_{n+1}
        // relation with qd_{n+1} pinned to revolute_qd_const every step.
        double max_q_err = 0.0;
        for (int s = 0; s <= n_steps; ++s)
        {
            const double expected = q0_revolute + s * dt * revolute_qd_const;
            max_q_err = std::max(max_q_err, std::abs(traj.Q(revolute_q, s) - expected));
            require(std::abs(traj.Qd(revolute_q, s) - (s == 0 ? 0.0 : revolute_qd_const)) < 1.0e-9,
                    "revolute qd not held at the prescribed constant at step " + std::to_string(s));
        }
        require(max_q_err < 1.0e-9, "revolute q deviates from the prescribed-qd integration, max err = "
                                    + std::to_string(max_q_err));
        std::cout << "[ok] prescribed (motion-controlled) revolute q/qd match the exact "
                     "backward-Euler integration of the constant input, max q err = " << max_q_err << "\n";

        // Trajectory.U's own recorded history must match data.u
        // at the final step (the live state rollout() (implicit Euler) leaves behind).
        require((traj.U.col(n_steps) - data.u).norm() < 1.0e-12,
                "Trajectory.U's last column doesn't match the final live state");
        std::cout << "[ok] Trajectory.U's recorded history matches the live final state\n";

        // Independent residual re-check at the final state.
        LinkageData check(model);
        check.q = data.q;
        check.qd = data.qd;
        check.qdd = data.qdd;
        check.u = data.u;
        const double final_res = residual_norm(model, check);
        require(final_res < 1.0e-8, "independently-recomputed residual at final state is too large: "
                                    + std::to_string(final_res));
        std::cout << "[ok] independently-recomputed residual at final state: " << final_res << "\n";

        // The passive spherical joint (free_dofs, unforced, under gravity) must
        // have moved: it is free, not pinned.
        const int spherical_q0 = model.rods[demo.spherical_rod].q_start;
        const int spherical_ndof = model.rods[demo.spherical_rod].n_dof;
        double spherical_motion = 0.0;
        for (int i = 0; i < spherical_ndof; ++i)
            spherical_motion += std::abs(data.q(spherical_q0 + i));
        require(spherical_motion > 1.0e-6, "passive spherical joint did not move under gravity");
        std::cout << "[ok] passive spherical joint moved under gravity (sum|q| = " << spherical_motion << ")\n";

        // The solved reaction actuation at the revolute joint must be
        // finite (a real Newton solution, not garbage/NaN).
        require(std::isfinite(data.u(revolute_u)), "revolute reaction u is not finite");
        std::cout << "[ok] solved revolute reaction u = " << data.u(revolute_u) << " N*m (finite)\n";

        // Cable inputs actually landed where expected (the last call's ramp value).
        for (int idx : ku.given_inputs)
            require(std::abs(data.u(idx) - u_final) < 1.0e-9,
                    "cable u at final step != prescribed ramp endpoint");
        std::cout << "[ok] cable actuation reached the prescribed ramp endpoint (" << u_final << " N)\n";

        // Chord (Jacobian-reuse) correctness check: re-run the identical
        // scenario from scratch with chord_tol enabled and confirm (a) it
        // actually gets exercised -- n_chord_iters > 0, not a silent no-op --
        // and (b) reuse doesn't change the answer: the resulting trajectory
        // matches the chord-disabled run above to tight tolerance. This
        // scenario isn't chord-favorable overall (see the comment above
        // rollout() (implicit Euler) -- the Jacobian goes stale almost every step), but
        // individual Newton iterations within/across steps still see small,
        // shrinking residuals often enough to engage reuse -- exactly the
        // self-correcting mechanism implicit_euler_DAE_solve's chord_tol gate
        // is meant to exercise here.
        {
            DemoLinkage chord_demo = build_scenario();
            const Linkage& chord_model = chord_demo.S;
            LinkageData chord_data(chord_model);
            chord_data.q.setZero();
            chord_data.qd.setZero();
            chord_data.qdd.setZero();
            chord_data.u.setZero();

            Trajectory chord_traj;
            NewtonStats chord_stats;
            const double chord_tol = 1.0e-2;
            const auto chord_start = std::chrono::steady_clock::now();
            StepOptions chord_opt = opt;
            chord_opt.chord_tol = chord_tol;
            rollout(chord_model, nullptr, chord_data, T_total, {inputs}, chord_opt, chord_traj, nullptr, &chord_stats);
            const auto chord_end = std::chrono::steady_clock::now();
            const double chord_ms = std::chrono::duration<double, std::milli>(chord_end - chord_start).count();

            require(chord_stats.n_chord_iters > 0,
                    "chord_tol > 0 never actually triggered a chord (Jacobian-reuse) iteration "
                    "-- the reuse path isn't being exercised by this test");
            std::cout << "[ok] chord reuse engaged: " << chord_stats.n_chord_iters
                      << " chord iterations across " << chord_stats.n_steps << " steps ("
                      << chord_stats.n_jacobian_refreshes << " full refreshes)\n";
            std::cout << "[time] rollout() (implicit Euler) (chord_tol=" << chord_tol << "): " << chord_ms
                      << " ms total, " << (chord_ms / total_ms) * 100.0
                      << "% of the chord-disabled reference time\n";

            // Both runs independently converge each step to the same
            // tol=1.0e-10 residual, but via different iteration paths (chord
            // vs. always-refresh), so they land at slightly different points
            // within that tolerance ball; over 1000 steps those differences
            // accumulate. 1.0e-4 is generous relative to that (~1e-7/step)
            // while still catching an actually-wrong chord result.
            const double traj_err = (chord_traj.Q - traj.Q).norm();
            require(traj_err < 1.0e-4, "chord-enabled trajectory diverges from the chord-disabled "
                                       "reference, err = " + std::to_string(traj_err));
            std::cout << "[ok] chord-enabled trajectory matches the chord-disabled reference "
                         "(||Q_chord - Q_ref|| = " << traj_err << ")\n";
        }

        std::cout << "test_solve_dynamics: all checks passed\n";

        // Optionally show the trajectory.
#ifdef SOROSIMPP_TEST_VIEWER
        if (show_viewer)
        {
            const HurdfVisuals visuals = load_hurdf_visuals(demo.robot, {ROOT_DIR});
            play_trajectory(model, traj.Q, traj.T, {}, {}, visuals.instances);
        }
#endif

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] uncaught exception: " << e.what() << std::endl;
        return 1;
    }
}
