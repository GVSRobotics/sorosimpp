// Loads models/robots/four_bar/four_bar.urdf (see that file's own header
// comment for the mechanism's geometry, a planar four-bar whose loop is the
// file's closed_chain joint) with load_robot, checks forward kinematics via
// viz/Configuration's compute_configuration against an independent composition
// of the URDF joints, and then checks that the loop closure actually HOLDS
// under real dynamics: implicit Euler (algorithms/LoopClosure's
// Baumgarte-stabilized Lagrange-multiplier KKT in algorithms/DynamicsResidual
// + math/ImplicitEulerDAE), IMEX, and the contact path with a driven crank.
#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/viz/Configuration.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"
#include "sorosimpp/algorithms/integrators/ImexStepping.hpp"
#include "sorosimpp/robot/CollisionData.hpp"

#include <Eigen/Geometry>

#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{

    // World frame of a URDF link: its owner rod's tip times the folded offset.
    Matrix4d link_frame(const LoadedRobot& chain, const ConfigurationFrames& frames, const std::string& link)
    {
        return frames.tip_frames[chain.link_rods.at(link)] * chain.link_offsets.at(link);
    }
}

int main(int argc, char** argv)
{
    try
    {
        const std::string path = (argc > 1) ? argv[1]
                                : std::string(ROOT_DIR) + "/models/robots/four_bar/four_bar.urdf";

        HurdfOptions no_limits; // equality rows only: implicit Euler and the static solve
        no_limits.joint_limits = false;
        LoadedRobot chain = load_robot(path, no_limits);
        Linkage& model = chain.linkage;

        require(model.num_links() == 6,
                "Expected world/link1/link2/link3/link3_tip/closure_frame");
        require(model.num_joints() == 4,
                "Expected the root joint + 3 revolute joints (the fixed joints fold into their owners)");
        require(model.dof() == 3, "Expected 3 revolute joints (joint1/joint2/joint3)");
        require(model.is_fully_assembled(), "Every declared link instance must be attached");

        // The file's closure pins link3_tip (link3's true endpoint: link3's
        // own frame sits at its base) to closure_frame, constraining only
        // {linear_x, linear_y}. Every joint rotates about z and every link
        // lies in the z = 0 plane, so angular_x, angular_y and linear_z are
        // structurally zero for every reachable q; constraining them too
        // would make the KKT system's Schur complement singular. The
        // ground-fixed closure_frame is the reference (A), so the constraint
        // and lambda are expressed in a fixed world-aligned frame.
        require(model.num_loop_closures() == 1, "Expected exactly one loop closure");
        require(model.num_closure_rows() == 2, "2 constrained dof: linear_x, linear_y");

        // ---- Independent URDF-side FK, for cross-checking Linkage's own
        // ---- forward kinematics against a from-scratch recomputation
        auto urdf_frames = [&](const VectorXd& q)
        {
            std::map<std::string, Matrix4d> frames{{chain.root, Matrix4d::Identity()}};
            for (const auto& joint : chain.joints)
            {
                Matrix4d motion = Matrix4d::Identity();
                if (joint.movable)
                    motion.topLeftCorner<3, 3>() =
                        AngleAxisd(q(joint.q), Vector3d::UnitZ()).toRotationMatrix();
                frames[joint.child] = frames.at(joint.parent) * joint.offset * motion;
            }
            return frames;
        };

        // ---- Forward kinematics at q = 0 (this file's own reference pose,
        // ---- designed so link3_tip already coincides with
        // ---- closure_frame's position, see the URDF's header comment). ----
        VectorXd q0 = VectorXd::Zero(model.dof());
        ConfigurationFrames frames0 = compute_configuration(model, q0);
        std::map<std::string, Matrix4d> ref0 = urdf_frames(q0);

        for (const auto& [name, rod] : chain.link_rods)
            require(link_frame(chain, frames0, name).isApprox(ref0.at(name), 1e-9),
                    "Linkage/URDF frame mismatch at q=0 for " + name);

        const Vector3d tip_pos0 = link_frame(chain, frames0, "link3_tip").topRightCorner<3, 1>();
        const Vector3d closure_pos0 = link_frame(chain, frames0, "closure_frame").topRightCorner<3, 1>();
        const double gap0 = (tip_pos0 - closure_pos0).norm();
        require(gap0 < 1e-6, "URDF's q=0 reference pose should already be loop-consistent");

        // ---- Forward kinematics at a nonzero q, still cross-checked
        // ---- against the independent URDF-side composition -- this is the
        // ---- actual point of the test: compute_configuration must track an
        // ---- arbitrary q correctly, not just the special q = 0 case. ----
        VectorXd q1(3);
        q1 << 0.30, -0.20, 0.15;
        ConfigurationFrames frames1 = compute_configuration(model, q1);
        std::map<std::string, Matrix4d> ref1 = urdf_frames(q1);

        for (const auto& [name, rod] : chain.link_rods)
            require(link_frame(chain, frames1, name).isApprox(ref1.at(name), 1e-9),
                    "Linkage/URDF frame mismatch at q!=0 for " + name);

        const Vector3d tip_pos1 = link_frame(chain, frames1, "link3_tip").topRightCorner<3, 1>();
        const Vector3d closure_pos1 = link_frame(chain, frames1, "closure_frame").topRightCorner<3, 1>();
        const double gap1 = (tip_pos1 - closure_pos1).norm();

        std::cout << "Loaded " << path << "\nLinks: " << model.num_links()
                  << ", dof: " << model.dof() << ", loop closures: " << model.num_loop_closures()
                  << " (n_lambda=" << model.num_closure_rows() << ")\n"
                  << "link3_tip <-> closure_frame gap (pure FK, unsolved q):\n"
                  << "  q = 0                : " << gap0 << " m (loop-consistent by construction)\n"
                  << "  q = [" << q1.transpose() << "] : " << gap1
                  << " m (nonzero -- expected: q1 is an ARBITRARY pose plugged straight into\n"
                  << "                       forward kinematics, not the output of a constrained\n"
                  << "                       dynamics solve -- the loop closure only pulls q\n"
                  << "                       shut during rollout(), checked next)\n";
        std::cout << "[ok] Forward kinematics matched the independent URDF composition at both q,"
                     " and the q=0 reference pose is loop-consistent\n";

        // ---- Validate algorithms/LoopClosure's analytical
        // ---- d_constraint_residual_dq (de_i/dq) against an INDEPENDENT
        // ---- finite difference of constraint_residual -- NOT the finite
        // ---- difference inside the code under test -- at a nontrivial, nonzero
        // ---- q/qd/qdd, so every term in the analytical derivation is
        // ---- actually exercised.
        {
            LinkageData fd_data(model);
            fd_data.q = q1; // the same arbitrary nonzero pose checked above
            fd_data.qd << 0.4, -0.3, 0.2;
            fd_data.qdd << 0.1, 0.05, -0.15;

            inverse_dynamics_forward_jacobian(model, fd_data);
            closure_jacobians(model, fd_data);
            const MatrixXd analytical_dq = fd_data.d_constraint_residual_dq;

            constexpr double eps = 1.0e-6;
            MatrixXd fd_dq(model.num_closure_rows(), model.dof());
            LinkageData probe(model);
            for (int k = 0; k < model.dof(); ++k)
            {
                probe.q = fd_data.q;
                probe.qd = fd_data.qd;
                probe.qdd = fd_data.qdd;

                probe.q(k) += eps;
                inverse_dynamics_forward(model, probe);
                closure_constraints(model, probe);
                const VectorXd plus = probe.constraint_residual;

                probe.q = fd_data.q;
                probe.q(k) -= eps;
                inverse_dynamics_forward(model, probe);
                closure_constraints(model, probe);
                const VectorXd minus = probe.constraint_residual;

                fd_dq.col(k) = (plus - minus) / (2.0 * eps);
            }

            const double dq_err = (analytical_dq - fd_dq).cwiseAbs().maxCoeff();
            std::cout << "\nAnalytical vs. finite-difference d_constraint_residual_dq: "
                      << "max abs error = " << dq_err << "\n";
            require(dq_err < 1.0e-6, "Analytical de_dq does not match finite differences (error "
                                    + std::to_string(dq_err) + ")");
        }
        std::cout << "[ok] Analytical loop-closure constraint Jacobian (dq) matches finite differences\n";

        // ---- The reaction -A'*lambda is folded into ID by the single backward
        // ---- pass (closure reactions filled as applied wrenches). Check the
        // ---- full dynamics residual's dR/dq against an INDEPENDENT central
        // ---- finite difference of R, at a nonzero arbitrary lambda so the
        // ---- reaction's q-sensitivity is actually exercised.
        {
            LinkageData fd_data(model);
            fd_data.q = q1;
            fd_data.qd << 0.4, -0.3, 0.2;
            fd_data.qdd << 0.1, 0.05, -0.15;
            fd_data.lambda << 1.3, -0.7;

            ImplicitEulerWorkspace rws;
            rws.resize(model.dof(), model.num_actuators(), model.num_closure_rows());
            compute_dynamics_residual_jacobians(model, fd_data, rws);
            const MatrixXd analytical_dR = rws.dR_dq;
#ifdef EIGEN_RUNTIME_NO_MALLOC
            // The closure step and both residual tiers must not allocate once sized.
            Eigen::internal::set_is_malloc_allowed(false);
            for (int repeat = 0; repeat < 3; ++repeat)
            {
                compute_dynamics_residual_jacobians(model, fd_data, rws);
                compute_dynamics_residual(model, fd_data, rws);
            }
            Eigen::internal::set_is_malloc_allowed(true);
            compute_dynamics_residual_jacobians(model, fd_data, rws);
            std::cout << "[ok] Closed-chain dynamics residual (value + Jacobian tiers) is malloc-free\n";
#endif
            const VectorXd R0 = rws.R;

            // Value tier must agree with the Jacobian tier.
            LinkageData probe(model);
            probe.generalized_data() = fd_data.generalized_data();
            compute_dynamics_residual(model, probe, rws);
            const double tier_err = (rws.R - R0).cwiseAbs().maxCoeff();
            require(tier_err < 1.0e-10, "Dynamics residual value and Jacobian tiers disagree (error "
                                       + std::to_string(tier_err) + ")");

            constexpr double eps = 1.0e-6;
            MatrixXd fd_dR(R0.size(), model.dof());
            for (int k = 0; k < model.dof(); ++k)
            {
                probe.generalized_data() = fd_data.generalized_data();
                probe.q(k) += eps;
                compute_dynamics_residual(model, probe, rws);
                const VectorXd plus = rws.R;

                probe.q = fd_data.q;
                probe.q(k) -= eps;
                compute_dynamics_residual(model, probe, rws);
                fd_dR.col(k) = (plus - rws.R) / (2.0 * eps);
            }

            const double dR_err = (analytical_dR - fd_dR).cwiseAbs().maxCoeff();
            std::cout << "Analytical vs. finite-difference dR_dq (reaction folded into ID): "
                      << "max abs error = " << dR_err << "\n";
            require(dR_err < 1.0e-6, "Analytical dR_dq does not match finite differences (error "
                                    + std::to_string(dR_err) + ")");
        }
        std::cout << "[ok] Dynamics residual Jacobian (dq), closure reaction included, matches finite differences\n";

        // ---- Closed-chain forward dynamics (KKT via Schur complement): the
        // ---- solved (qdd, lambda) must zero the full dynamics residual, and
        // ---- dqdd/dq, dqdd/dqd must match central differences of the solve.
        {
            LinkageData fd_data(model);
            fd_data.q = q1;
            fd_data.qd << 0.4, -0.3, 0.2;
            fd_data.lambda << 5.0, -5.0; // overwritten by the solve

            ForwardDynamicsWorkspace fws;
            fws.resize(model);
            const int n = model.dof();
            MatrixXd dqdd_dq(n, n), dqdd_dqd(n, n), dqdd_du(n, model.num_actuators());
            compute_forward_dynamics_jacobians(model, fd_data, fws, dqdd_dq, dqdd_dqd, dqdd_du);
#ifdef EIGEN_RUNTIME_NO_MALLOC
            Eigen::internal::set_is_malloc_allowed(false);
            for (int repeat = 0; repeat < 3; ++repeat)
            {
                compute_forward_dynamics(model, fd_data, fws);
                compute_forward_dynamics_jacobians(model, fd_data, fws, dqdd_dq, dqdd_dqd, dqdd_du);
            }
            Eigen::internal::set_is_malloc_allowed(true);
            std::cout << "[ok] Closed-chain forward dynamics (value + Jacobian tiers) is malloc-free\n";
#endif
            ImplicitEulerWorkspace rws;
            rws.resize(n, model.num_actuators(), model.num_closure_rows());
            LinkageData check(model);
            check.generalized_data() = fd_data.generalized_data();
            compute_dynamics_residual(model, check, rws);
            const double kkt_err = rws.R.cwiseAbs().maxCoeff();
            std::cout << "Forward dynamics: |R(qdd, lambda)| = " << kkt_err
                      << ", lambda = [" << fd_data.lambda.transpose() << "]\n";
            require(kkt_err < 1.0e-9, "Forward dynamics does not satisfy the KKT system (residual "
                                     + std::to_string(kkt_err) + ")");

            // dqdd/dq reaches ~2e4 at this unclosed pose, so a 1e-6 step is
            // round-off dominated; 1e-5 balances round-off and truncation.
            constexpr double eps = 1.0e-5;
            LinkageData probe(model);
            ForwardDynamicsWorkspace pws;
            pws.resize(model);
            auto fd_column = [&](VectorXd& x, int k)
            {
                const double saved = x(k);
                x(k) = saved + eps;
                compute_forward_dynamics(model, probe, pws);
                const VectorXd plus = probe.qdd;
                x(k) = saved - eps;
                compute_forward_dynamics(model, probe, pws);
                x(k) = saved;
                return VectorXd((plus - probe.qdd) / (2.0 * eps));
            };
            MatrixXd fd_dq(n, n), fd_dqd(n, n);
            probe.generalized_data() = fd_data.generalized_data();
            for (int k = 0; k < n; ++k)
            {
                fd_dq.col(k) = fd_column(probe.q, k);
                fd_dqd.col(k) = fd_column(probe.qd, k);
            }
            const double dq_err = (dqdd_dq - fd_dq).cwiseAbs().maxCoeff();
            const double dqd_err = (dqdd_dqd - fd_dqd).cwiseAbs().maxCoeff();
            std::cout << "Forward dynamics Jacobians vs finite differences: dq " << dq_err
                      << ", dqd " << dqd_err << "\n";
            require(dq_err < 1.0e-5 && dqd_err < 1.0e-5,
                    "Closed-chain forward-dynamics Jacobians do not match finite differences");
        }
        std::cout << "[ok] Closed-chain forward dynamics: KKT residual and Jacobians\n";

        // ---- The actual point of this test: does rollout() keep the
        // ---- loop closed under real (unconstrained-by-any-actuator)
        // ---- dynamics, not just at the URDF's own designed reference pose?
        // ---- Starts at rest at q=0 (already loop-consistent) with gravity
        // ---- in-plane (-Y) so the mechanism actually swings; no actuation
        // ---- anywhere (is_active=false on every rod) -- gravity alone must
        // ---- drive the motion, with algorithms/LoopClosure's reaction
        // ---- force being the ONLY thing keeping link3_tip welded to
        // ---- closure_frame throughout.
        model.set_gravity_vector(Vector3d(0.0, -9.81, 0.0));
        LinkageData data(model); // built AFTER add_loop_closure, so lambda is sized num_closure_rows()
        data.q = q0;
        // A nonzero initial velocity, not just gravity from rest: q=0 is
        // this (left-right mirror-symmetric) mechanism's own gravity
        // equilibrium, so starting AT REST there is a degenerate case that
        // (correctly) barely moves regardless of whether the constraint is
        // enforced -- an initial kick makes "did it actually move" and "did
        // the loop stay shut while it did" unambiguous checks.
        data.qd.setZero();
        data.qd(0) = 0.5;

        constexpr double dt = 0.001, T_total = 0.5;
        InputFunction no_actuation = [](double, GeneralizedData&) {};
        Trajectory trajectory;
        NewtonStats stats;
        StepOptions implicit_opt;
        implicit_opt.dt = dt;
        implicit_opt.integrator = Integrator::ImplicitEuler;
        rollout(model, nullptr, data, T_total, {no_actuation}, implicit_opt, trajectory, nullptr, &stats);

        require(trajectory.Q.allFinite() && trajectory.Lambda.allFinite(), "Non-finite trajectory");

        double max_gap = 0.0;
        for (int k = 0; k <= trajectory.T.size() - 1; ++k)
        {
            const ConfigurationFrames frames = compute_configuration(model, trajectory.Q.col(k));
            const Vector3d tip = link_frame(chain, frames, "link3_tip").topRightCorner<3, 1>();
            const Vector3d anchor = link_frame(chain, frames, "closure_frame").topRightCorner<3, 1>();
            max_gap = std::max(max_gap, (tip - anchor).norm());
        }

        std::cout << "\nrollout() under gravity, " << stats.n_steps << " steps, no actuation:\n"
                  << "  max |link3_tip - closure_frame| over the whole trajectory: " << max_gap << " m\n"
                  << "  final q: [" << data.q.transpose() << "]\n"
                  << "  final lambda: [" << data.lambda.transpose() << "]\n";
        require(max_gap < 1.0e-3, "Loop closure did not hold under rollout() (gap " +
                                 std::to_string(max_gap) + " m)");
        // The mechanism must actually have MOVED (this isn't vacuously true
        // from e.g. a degenerate all-zero solve) -- the initial qd(0)=0.5
        // kick over 0.5s should carry joint1 well past FD/Newton-tolerance
        // noise, constraint or not.
        require(std::abs(data.q(0)) > 1.0e-3,
                "Mechanism did not appear to move -- suspiciously static solve");

        std::cout << "[ok] Loop stayed closed (max gap " << max_gap
                  << " m) under a real rollout() rollout with no actuation, gravity only\n";

        // ---- Same rollout with IMEX (free solve, then the closure rows by a
        // ---- Schur complement): the loop must hold, and the motion must
        // ---- agree with implicit Euler to first order in dt.
        {
            LinkageData imex_data(model);
            imex_data.q = q0;
            imex_data.qd.setZero();
            imex_data.qd(0) = 0.5;
            Trajectory imex_traj;
            StepOptions imex_opt;
            imex_opt.dt = dt;
            imex_opt.integrator = Integrator::Imex;
            rollout(model, nullptr, imex_data, T_total, {no_actuation}, imex_opt, imex_traj);
            require(imex_traj.Q.allFinite() && imex_traj.Lambda.allFinite(), "Non-finite IMEX trajectory");

            double imex_gap = 0.0;
            for (int k = 0; k < imex_traj.T.size(); ++k)
            {
                const ConfigurationFrames frames = compute_configuration(model, imex_traj.Q.col(k));
                const Vector3d tip = link_frame(chain, frames, "link3_tip").topRightCorner<3, 1>();
                const Vector3d anchor = link_frame(chain, frames, "closure_frame").topRightCorner<3, 1>();
                imex_gap = std::max(imex_gap, (tip - anchor).norm());
            }
            const double q_diff = (imex_traj.Q - trajectory.Q).cwiseAbs().maxCoeff();
            std::cout << "\nIMEX rollout: max gap " << imex_gap << " m, max |q_imex - q_implicit| "
                      << q_diff << "\n  final lambda: [" << imex_data.lambda.transpose() << "]\n";
            require(imex_gap < 1.0e-3, "Loop closure did not hold under the IMEX rollout (gap " +
                                      std::to_string(imex_gap) + " m)");
            require(q_diff < 2.0e-2, "IMEX and implicit-Euler closed-chain rollouts disagree (" +
                                    std::to_string(q_diff) + ")");

#ifdef EIGEN_RUNTIME_NO_MALLOC
            ImexWorkspace iws;
            iws.resize(model);
            DAEKnownUnknown idx;
            idx.free_dofs = model.dof_partition.free_dofs;
            idx.driven_dofs = model.dof_partition.driven_dofs;
            const VectorXd q_n = imex_data.q, qd_n = imex_data.qd;
            compute_imex_step(model, imex_data, dt, idx, q_n, qd_n, iws);
            Eigen::internal::set_is_malloc_allowed(false);
            for (int repeat = 0; repeat < 3; ++repeat)
                compute_imex_step(model, imex_data, dt, idx, q_n, qd_n, iws);
            Eigen::internal::set_is_malloc_allowed(true);
            std::cout << "[ok] Closed-chain IMEX step is malloc-free\n";
#endif
        }
        std::cout << "[ok] Loop stayed closed under the IMEX rollout and matches implicit Euler\n";

        // ---- Motion-controlled joint inside the loop, through the contact
        // ---- path: joint1 is a commanded crank (the loop's one mobility), so
        // ---- the contact solve projects onto the free dof and carries the
        // ---- closure rows there (J_cl,u v_u = b - J_cl,k v_k). Compared with the
        // ---- contact-free implicit-Euler DAE, which handles both in its residual.
        {
            HurdfOptions drive = no_limits;
            drive.control["joint1"] = JointControl::Motion;
            LoadedRobot driven = load_robot(path, drive);
            Linkage& dm = driven.linkage;
            dm.set_gravity_vector(Vector3d(0.0, -9.81, 0.0));
            const int crank = driven.joint("joint1").q;
            require(crank >= 0 && dm.dof_partition.driven_dofs.size() == 1, "Expected one motion-controlled joint");

            // q1(t) = 0.06 (1 - cos(pi t)): starts at rest at the loop-consistent q = 0
            // and stays inside the loop's reachable crank range (it cannot close
            // beyond q1 ~ 0.21 rad, where the free joints' closure Jacobian
            // degenerates); peak 0.12 rad.
            auto cmd = [](double t) { return 0.06 * (1.0 - std::cos(M_PI * t)); };
            auto cmdd = [](double t) { return 0.06 * M_PI * std::sin(M_PI * t); };
            auto cmddd = [](double t) { return 0.06 * M_PI * M_PI * std::cos(M_PI * t); };
            InputFunction prescribe = [&](double t, GeneralizedData& g) { g.qd(crank) = cmdd(t); };
            KnownTrajectoryFunction known = [&](double t, VectorXd& qk, VectorXd& qddk)
            {
                qk(crank) = cmd(t);
                qddk(crank) = cmddd(t);
            };
            PositionCommandFunction qcmd = [&](double t, VectorXd& qk) { qk(crank) = cmd(t); };

            constexpr double dt_D = 1.0e-3, TD = 1.0;
            auto check = [&](const Trajectory& traj, const char* name)
            {
                double crank_err = 0.0, gap = 0.0;
                LinkageData c(dm);
                for (int k = 0; k < traj.Q.cols(); ++k)
                {
                    crank_err = std::max(crank_err, std::abs(traj.Q(crank, k) - cmd(traj.T(k))));
                    c.q = traj.Q.col(k);
                    forward_pose(dm, c);
                    closure_constraints_equilibrium(dm, c);
                    gap = std::max(gap, c.constraint_residual.cwiseAbs().maxCoeff());
                }
                std::cout << "Driven crank (" << name << "): max |q1 - cmd| = " << crank_err
                          << ", max closure residual " << gap << '\n';
                require(traj.Q.allFinite() && crank_err < 1e-10, std::string(name) + ": crank does not follow its command");
                require(gap < 1e-3, std::string(name) + ": loop opened with a driven joint");
            };

            LinkageData ref(dm);
            Trajectory ref_traj;
            StepOptions ref_opt;
            ref_opt.dt = dt_D;
            ref_opt.integrator = Integrator::ImplicitEuler;
            rollout(dm, nullptr, ref, TD, {prescribe, known}, ref_opt, ref_traj);
            check(ref_traj, "implicit Euler");

            // Holding input of the crank: implicit Euler solves it as an unknown;
            // IMEX and the contact path recover it from the known row.
            const int uu = dm.dof_partition.solved_inputs[0];
            const double u_scale = ref_traj.U.row(uu).cwiseAbs().maxCoeff();
            auto check_input = [&](const Trajectory& traj, const char* name)
            {
                const double err = (traj.U.row(uu) - ref_traj.U.row(uu)).tail(traj.U.cols() - 1)
                                       .cwiseAbs().maxCoeff();
                std::cout << "  holding input (" << name << "): max |u - u_implicit| = " << err
                          << " (max |u_implicit| = " << u_scale << ")\n";
                require(err < 0.05 * u_scale, std::string(name) + ": recovered holding input differs");
            };
            {
                LinkageData d(dm);
                Trajectory traj;
                StepOptions imex_opt;
                imex_opt.dt = dt_D;
                imex_opt.integrator = Integrator::Imex;
                imex_opt.imex.recover_inputs = true;
                rollout(dm, nullptr, d, TD, {prescribe, known}, imex_opt, traj);
                check(traj, "IMEX");
                check_input(traj, "IMEX");
            }

            CollisionModel no_contacts; // contact path with closures only
            for (ConstraintSolver method : {ConstraintSolver::IcfLagged, ConstraintSolver::NcpAdmm})
            {
                const char* name = method == ConstraintSolver::IcfLagged ? "contact path, ICF" : "contact path, NCP";
                LinkageData d(dm);
                StepOptions opt;
                opt.dt = dt_D;
                opt.integrator = Integrator::Imex; // a collision model: IMEX only
                opt.imex.solver.method = method;
                opt.imex.recover_inputs = true;
                Trajectory traj;
                rollout(dm, &no_contacts, d, TD, {prescribe, {}, qcmd}, opt, traj);
                check(traj, name);
                check_input(traj, name);
                const double diff = (traj.Q - ref_traj.Q).cwiseAbs().maxCoeff();
                std::cout << "  max |q - q_implicit| = " << diff << '\n';
                require(diff < 2e-2, std::string(name) + ": differs from the implicit-Euler reference");
            }
        }
        std::cout << "[ok] Motion-controlled joint inside the loop: crank follows its command, loop stays "
                     "closed (implicit Euler, contact path with ICF and NCP)\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
