// Recreates the "hybrid serial robot" example in Mathew et al. 2025
// ("Analytical derivatives of strain-based dynamic model for hybrid
// soft-rigid robots", Section 5.1.1): 7 motion-controlled revolute
// joints (index-1 DAE: q known, u the reaction torque) + one passive soft
// tip, driven by the reference's own ActuationInput.m -- see
// demo_serial_soft_robot.hpp for the topology and the actuation profile.
//
// q/qd/qdd for the 7 known-q joints are pinned to ActuationInput(t) every
// step via InputFunction (qd) and KnownTrajectoryFunction (q, qdd).
// The soft tip's 20 dof are the only real ODE unknowns, integrated by
// implicit Euler at dt=0.01 and dt=0.001, with and without chord
// (Jacobian-reuse) steps.
//
// What's asserted here is self-contained:
// an independently-recomputed residual at the final state, and cross-
// checking the chord-enabled trajectory against the chord-disabled one.
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
#ifdef SOROSIMPP_TEST_VIEWER
#include "sorosimpp/viz/Viewer.hpp"
#include "sorosimpp/viz/HurdfVisuals.hpp"
#endif
#include "demo_serial_soft_robot.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{

    SerialSoftRobot build_scenario()
    {
        SerialSoftRobot demo = build_serial_soft_robot();
        demo.S.set_gravity_vector(Vector3d(0, 0, -9.81));
        return demo;
    }

    // Independent residual re-check: re-derives ID/tau from scratch rather
    // than trusting the solver's own convergence flag.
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
        SerialSoftRobot demo = build_scenario();
        const Linkage& model = demo.S;
        const auto& ku = model.dof_partition;

        // Topology sanity: 7 motion-controlled revolute joints, soft
        // tip fully passive. 27 = 7 joint dof + 20 soft dof, matching the
        // reference's q0 (27) / u0 (7) in SerialRobot.mat.
        const int expected_dof = SerialSoftRobot::n_joints + 20;
        require(ku.n_driven == SerialSoftRobot::n_joints,
                "expected " + std::to_string(SerialSoftRobot::n_joints) + " known-q dof, got "
                + std::to_string(ku.n_driven));
        require(static_cast<int>(ku.driven_dofs.size()) == SerialSoftRobot::n_joints, "driven_dofs size mismatch");
        require(static_cast<int>(ku.solved_inputs.size()) == SerialSoftRobot::n_joints, "solved_inputs size mismatch");
        require(ku.given_inputs.empty(), "expected no known-u actuation (soft tip is passive)");
        require(model.num_actuators() == SerialSoftRobot::n_joints,
                "expected " + std::to_string(SerialSoftRobot::n_joints) + " actuators (one reaction torque "
                "per motion-controlled joint), got " + std::to_string(model.num_actuators()));
        require(model.dof() == expected_dof,
                "expected " + std::to_string(expected_dof) + " total dof (7 joints + 20 for the "
                "4th-order no-shear soft rod), got " + std::to_string(model.dof()));
        std::cout << "[ok] scenario topology: " << SerialSoftRobot::n_joints
                  << " motion-controlled revolute joints, passive soft tip, "
                  << "n_driven=" << ku.n_driven << " n_act=" << model.num_actuators()
                  << " dof=" << model.dof() << "\n";

        std::array<int, SerialSoftRobot::n_joints> joint_q_index;
        for (int j = 0; j < SerialSoftRobot::n_joints; ++j)
            joint_q_index[j] = model.rods[demo.joint_rod[j]].q_start;

        // Initial condition, matching Driver_ode15s.m:
        //  - qd0 = ActuationInput(0)'s qd column (q(0)=0 everywhere, qd(0) isn't).
        //  - soft tip q0 is the pre-solved static-equilibrium shape under
        //    gravity at t=0 (not straight), the reference's q0(8:27).
        LinkageData data0(model);
        data0.q.setZero();
        data0.qd.setZero();
        data0.qdd.setZero();
        data0.u.setZero();
        {
            const auto qjt0 = serial_soft_actuation_input(0.0);
            for (int j = 0; j < SerialSoftRobot::n_joints; ++j)
                data0.qd(joint_q_index[j]) = qjt0[j](1);
        }
        {
            static const double soft_rod_q0[20] = {
                2.73313224908048e-19, 3.97891448337728e-19, 1.6596215278573e-19,
                6.32653434752139e-20, 6.04846324394874e-20,
                0.000721115221727452, -0.00091096876026584, 0.00016976709929496,
                -9.33784270948607e-05, -8.22376979079439e-05,
                0.618313606744795, -0.781101775167764, 0.145565236052307,
                -0.0800664724714421, -0.0705139568154444,
                0.00123983577873402, -0.000870740493754134, -0.000329939090537919,
                2.4553938400413e-06, -6.60064103636071e-05};
            const int soft_start_q = model.rods[demo.soft_rod].q_start;
            for (int i = 0; i < 20; ++i)
                data0.q(soft_start_q + i) = soft_rod_q0[i];
        }

        // Prescribed inputs for the 7 motion-controlled joints: q/qd/qdd
        // pinned to ActuationInput(t) every step. inputs (qd) is required by
        // rollout() (implicit Euler); known_inputs (q, qdd) removes the remaining O(dt)
        // backward-Euler bias for those dof.
        InputFunction inputs = [&](double t, GeneralizedData& gen)
        {
            const auto qjt = serial_soft_actuation_input(t);
            for (int j = 0; j < SerialSoftRobot::n_joints; ++j)
                gen.qd(joint_q_index[j]) = qjt[j](1);
        };
        KnownTrajectoryFunction known_inputs = [&](double t, VectorXd& q_known, VectorXd& qdd_known)
        {
            const auto qjt = serial_soft_actuation_input(t);
            for (int j = 0; j < SerialSoftRobot::n_joints; ++j)
            {
                q_known(joint_q_index[j]) = qjt[j](0);
                qdd_known(joint_q_index[j]) = qjt[j](2);
            }
        };

        const double T_total = 10.0; // 0 -> 10s, matches Driver_ode15s.m

        Trajectory last_traj;
        for (double dt : {0.01, 0.001})
        {
            Trajectory baseline_traj;
            // chord_tol=0.0 (fresh Jacobian every step) vs 1.0e-2 (chord
            // reuse, see implicit_euler_DAE_solve and test_solve_dynamics.cpp):
            // both should converge to the same trajectory, just via a
            // different iteration path/cost.
            for (double chord_tol : {0.0, 1.0e-2})
            {
                LinkageData data(model);
                data.generalized_data() = data0.generalized_data();

                const int n_steps = static_cast<int>(std::lround(T_total / dt));
                Trajectory traj;
                NewtonStats stats;
                const auto start = std::chrono::steady_clock::now();
                StepOptions opt;
                opt.dt = dt;
                opt.integrator = Integrator::ImplicitEuler;
                opt.chord_tol = chord_tol;
                rollout(model, nullptr, data, T_total, {inputs, known_inputs}, opt, traj, nullptr, &stats);
                const auto end = std::chrono::steady_clock::now();
                const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
                const long long total_iters = stats.n_jacobian_refreshes + stats.n_chord_iters;
                std::cout << "\n[time] rollout() (implicit Euler): " << total_ms << " ms total, "
                          << (total_ms / n_steps) * 1000.0 << " us/step (dt=" << dt << "s, T="
                          << T_total << "s, " << n_steps << " steps, chord_tol=" << chord_tol << ")\n";
                std::cout << "[stats] " << stats.n_jacobian_refreshes << " full Newton + "
                          << stats.n_chord_iters << " chord iterations across " << stats.n_steps
                          << " steps (" << (static_cast<double>(total_iters) / stats.n_steps)
                          << " avg iters/step)\n";

                // Independent residual re-check at the final state.
                LinkageData check(model);
                check.q = data.q;
                check.qd = data.qd;
                check.qdd = data.qdd;
                check.u = data.u;
                const double final_res = residual_norm(model, check);
                require(final_res < 1.0e-8, "independently-recomputed residual at final state is too large: "
                                            + std::to_string(final_res));
                std::cout << "[ok] independently-recomputed residual at final state (dt=" << dt
                          << ", chord_tol=" << chord_tol << "): " << final_res << "\n";

                // Passive soft tip must actually move under gravity -- confirms
                // genuine free dynamics, not accidentally pinned.
                const int soft_q0 = model.rods[demo.soft_rod].q_start;
                const int soft_ndof = model.rods[demo.soft_rod].n_dof;
                double soft_motion = 0.0;
                for (int i = 0; i < soft_ndof; ++i)
                    soft_motion += std::abs(data.q(soft_q0 + i));
                require(soft_motion > 1.0e-6, "passive soft tip did not move under gravity");

                // Solved reaction torques must be finite (real Newton solution, not NaN).
                require(data.u.allFinite(), "some joint reaction torque is not finite");

                if (chord_tol == 0.0)
                    baseline_traj = traj;
                else
                {
                    const double traj_err = (traj.Q - baseline_traj.Q).norm();
                    require(traj_err < 1.0e-4, "chord-enabled trajectory diverges from the chord-disabled "
                                                "reference by more than expected -- ||Q_chord - Q_ref|| = "
                                                + std::to_string(traj_err));
                    std::cout << "[ok] chord-enabled trajectory matches the chord-disabled reference "
                                 "(||Q_chord - Q_ref|| = " << traj_err << ")\n";
                }

                last_traj = traj;
            }
        }
        std::cout << "\ntest_serial_soft_robot: all checks passed\n";

        // Show the finer (dt=0.001) run, with the robot file's visuals.
#ifdef SOROSIMPP_TEST_VIEWER
        if (show_viewer)
        {
            const HurdfVisuals visuals = load_hurdf_visuals(demo.robot, {ROOT_DIR});
            play_trajectory(model, last_traj.Q, last_traj.T, {}, {}, visuals.instances);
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
