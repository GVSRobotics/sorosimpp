// Baxter holding a soft rod between its grippers
// (models/worlds/baxter_deformable.world). The rod is clamped in the right
// gripper and its deformed tip is welded to the left gripper by a
// closed_chain joint. The 14 arm joints and the head pan hold fixed
// motion-controlled angles; the rod is passive. No contact pairs.
//
// The rod's straight reference shape does not meet the left gripper, so the
// scene starts from a stable static equilibrium at the commanded angles
// (stability: the closure-reduced tangent stiffness is positive definite). When the
// direct solve fails, it continues from the closure frame met by the
// undeformed rod, without gravity, to the URDF closure frame with gravity.
//
// The Baxter meshes are not in the repository: on first use the scene offers
// to download them into the user asset cache (see parsing/PackageMap.hpp).
//
// Start-state snapshot (models/robots/baxter_deformable/start_state.txt):
// a `--headless --set save` run writes the final configuration there; later runs
// start from it, at rest, instead of the equilibrium. It is independent of
// the rod's discretization: the joint angles by name and the rod's strain
// field xi(X) sampled at SNAPSHOT_SAMPLES points, least-squares fitted onto
// the current strain basis on load (exact when the new basis contains the
// old one, e.g. a higher Legendre order).
//
// Settings (--set): save[=<file>]  after a headless run, write the final
//                                 configuration as the start state
//                  start=<file>   start-state file (default above)
//                  fresh          ignore the start state: start from the
//                                 static equilibrium
//                  unstable       keep the first equilibrium found even when
//                                 it is unstable (default: step off along
//                                 its unstable modes to a stable one)
//                  traj=<name>    built-in trajectory: sweep_far (default), drag (rod out
//                                 to Baxter's reach over the far side of the
//                                 table, down, dragged back toward the robot,
//                                 arms spread to push the objects over the
//                                 near edge, up, back), sweep_far (rod down
//                                 at the near edge with the hands spread,
//                                 swept forward to push the objects off the
//                                 far edge), sweep (rod up and back toward
//                                 the body, down behind the near edge, forward
//                                 across the table, up, back)
//                                 or push (rod forward and down against the
//                                 cuboid)
//                  move=<j[:da],..>  instead of traj: one pose, reached over
//                                 dur. j = joint suffix (both arms: s0
//                                 shoulder yaw, s1 shoulder pitch, e1 elbow
//                                 bend, ...) or full name (left_s1: one arm,
//                                 overrides the suffix); da = offset [rad]
//                                 from the start angle (default amp)
//                  amp=<rad>      default offset (0.4)
//                  dur=<s>        duration of the `move` pose (default 2)
//                  t0=<s>         motion start (default 0.5)

#include "Scene.hpp"
#include "FloatingRechart.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <Eigen/Eigenvalues>

#include "sorosimpp/algorithms/mechanics/EquilibriumResidual.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/math/LieBrary.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        const std::map<std::string, double> start_angles = {
            {"left_s0", -0.5109}, {"left_s1", -1.1314}, {"left_e0", -0.0424}, {"left_e1", 2.0173},
            {"left_w0", 0.2738}, {"left_w1", -0.8437}, {"left_w2", -0.1746},
            {"right_s0", 0.1645}, {"right_s1", -1.0606}, {"right_e0", 0.5154}, {"right_e1", 1.9954},
            {"right_w0", -0.0494}, {"right_w1", -0.7790}, {"right_w2", -0.1136}, {"head_pan", 0.0}};

        // Sweep waypoints (joint offsets from start_angles, see `traj`).
        // High and back toward the body (aimed at z = 1.5 m, x = 0.45-0.58 m;
        // the wrist pitch w1 pulls the grippers back; the lowering blends in
        // at 75% of that leg, so the peak falls short of it), down through a
        // lower pose over the near side without stopping (straight down from
        // the high pose swings the rod's loop into the objects), onto the
        // table behind its near edge (x = 0.45 m), held 0.5 s to settle.
        const char* const SWEEP_BACK = "s1:-0.8,e1:0.6,w1:-0.6,left_s1:-0.5,left_w1:-0.72";
        const char* const SWEEP_DOWN = "s1:-0.3,e1:0.55";
        // right_s0 opens the right shoulder (lowering and sweep) so the rod
        // also catches the sphere on the right instead of letting it slip past.
        const char* const SWEEP_NEAR = "s1:0.65,e1:0.55,right_s1:0.8,right_e1:0.2,left_s1:0.5,right_s0:-0.15";
        const char* const SWEEP_FAR = "s1:1.2,e1:-1.2,right_s0:-0.15";
        const char* const SWEEP_LIFT = "s1:0.8,e1:-1.0";
        // Drag waypoints: out over the objects at Baxter's reach (the shoulder
        // yaws turn both arms toward the middle), down onto the far side of
        // the table, back toward the robot, up.
        const char* const DRAG_OUT = "s1:1.2,e1:-1.95,right_s0:0.4,left_s0:-0.2";
        const char* const DRAG_FAR = "s1:1.4,e1:-1.8,right_s0:0.4,left_s0:-0.2";
        // Hands back past the near edge (x = 0.34-0.38 m) and spread (0.85 m apart)
        // so the rod trailing ahead of them reaches the near end of the table.
        const char* const DRAG_NEAR = "s1:0.65,e1:0.55,left_s1:0.5,left_s0:0.5,right_s0:-0.5";
        // Then the arms spread (hands 1.09 m apart, under the rod's 1.2 m):
        // the rod's U straightens toward the robot and pushes the objects
        // over the near edge of the table.
        const char* const DRAG_SPREAD = "s1:0.65,e1:0.55,left_s1:0.5,left_s0:1.0,right_s0:-1.0";
        const char* const DRAG_LIFT = "s1:0.3,e1:0.55,left_s1:0.2,left_s0:0.6,right_s0:-0.6";
        // Sweep to the far edge (after DRAG_LIFT, DRAG_SPREAD): via points
        // with less shoulder yaw as the arms extend (extending alone spreads
        // the hands), the hands 1.0-1.1 m apart, x = 0.5 -> 0.98 m.
        const char* const FAR_OVER = "s1:-0.3,e1:0.55,left_s0:0.4,right_s0:-0.4"; // high, back over the objects
        const char* const FAR_VIA1 = "s1:0.84,e1:-0.04,left_s1:0.72,left_s0:0.45,right_s0:-0.4";
        const char* const FAR_VIA2 = "s1:1.025,e1:-0.625,left_s1:0.95,left_s0:0.2,right_s0:-0.1";
        const char* const FAR_VIA3 = "s1:1.21,e1:-1.21,left_s1:1.17,left_s0:0.05,right_s0:0.1";
        const char* const FAR_END = "s1:1.4,e1:-1.8,right_s0:0.2,left_s0:0.1";
        const char* const FAR_LIFT = "s1:1.1,e1:-1.8,right_s0:0.2,left_s0:0.1";

        // Static equilibrium at the prescribed angles: soft coordinates,
        // holding torques and closure multipliers. Throws when it cannot
        // be found.
        void solve_start_pose(const Linkage& model, LinkageData& data)
        {
            EquilibriumWorkspace ws(model);
            EquilibriumOptions options;
            options.method = EquilibriumMethod::TrustRegionDogleg;
            options.max_iterations = 200;
            options.force_tolerance = 1e-7;
            options.constraint_tolerance = 1e-8;

            const VectorXd q0 = data.q;
            if (solve_equilibrium(model, data, ws, options).converged) return;

            // Continuation: start from the closure frame the undeformed rod
            // meets, without gravity, then ramp to the URDF frame and gravity.
            Linkage ramp = model;
            const Vector3d gravity = model.gravity_twist().tail<3>();
            data.q = q0;
            data.u.setZero();
            data.lambda.setZero();
            forward_pose_jacobian(model, data);
            std::vector<Matrix4d, aligned_allocator<Matrix4d>> start_frames;
            for (int i = 0; i < ramp.num_loop_closures(); ++i)
            {
                const auto& lc = ramp.loop_closures[i];
                const Matrix4d g_A_cl = inverse_SE3(data.joints[lc.joint_A].global.g) * data.joints[lc.joint_B].global.g * lc.g_B_cl;
                ramp.set_loop_closure_frames(i, g_A_cl, lc.g_B_cl);
                start_frames.push_back(g_A_cl);
            }
            ramp.set_gravity_vector(Vector3d::Zero());
            if (!solve_equilibrium(ramp, data, ws, options).converged)
                throw std::runtime_error("baxter_deformable: could not start the equilibrium continuation");

            double progress = 0.0, step = 0.025;
            for (int attempt = 0; progress < 1.0 && attempt < 400; ++attempt)
            {
                const double next = std::min(1.0, progress + step);
                for (int i = 0; i < ramp.num_loop_closures(); ++i)
                {
                    const Matrix4d& start = start_frames[i];
                    const Matrix4d& target = model.loop_closures[i].g_A_cl;
                    Matrix4d frame = target;
                    if (next < 1.0)
                    {
                        frame.topLeftCorner<3, 3>() = Quaterniond(start.topLeftCorner<3, 3>())
                                                          .slerp(next, Quaterniond(target.topLeftCorner<3, 3>()))
                                                          .toRotationMatrix();
                        frame.topRightCorner<3, 1>() =
                            (1.0 - next) * start.topRightCorner<3, 1>() + next * target.topRightCorner<3, 1>();
                    }
                    ramp.set_loop_closure_frames(i, frame, ramp.loop_closures[i].g_B_cl);
                }
                ramp.set_gravity_vector(next * gravity);
                const VectorXd q = data.q, u = data.u, lambda = data.lambda;
                if (solve_equilibrium(ramp, data, ws, options).converged)
                {
                    progress = next;
                    step = std::min(0.1, step * 1.5);
                }
                else
                {
                    data.q = q;
                    data.u = u;
                    data.lambda = lambda;
                    step *= 0.5;
                    if (step < 1e-5)
                        throw std::runtime_error("baxter_deformable: equilibrium continuation stalled at "
                                                 + std::to_string(progress));
                }
            }
            if (progress < 1.0 || !solve_equilibrium(model, data, ws, options).converged)
                throw std::runtime_error("baxter_deformable: no static equilibrium at the start angles");
        }
        // Stability of a static equilibrium: the tangent stiffness dR/dq of the
        // passive (q_unknown) force rows, geometric closure stiffness included,
        // reduced to the motions the closure allows (null space of de/dq).
        // Returns its eigenvalues (ascending) and, in mode, the eigenvector of
        // the lowest one in q_unknown coordinates. Negative: unstable.
        VectorXd reduced_stiffness(const Linkage& model, LinkageData& data, VectorXd* mode = nullptr,
                                  double* asymmetry = nullptr)
        {
            EquilibriumResidualWorkspace ws(model);
            compute_equilibrium_residual_jacobians(model, data, ws);
            const auto& U = model.dof_partition.free_dofs;
            const int n_u = static_cast<int>(U.size()), n = model.dof(), n_lambda = model.num_closure_rows();
            MatrixXd H(n_u, n_u), A(n_lambda, n_u);
            for (int j = 0; j < n_u; ++j)
            {
                for (int i = 0; i < n_u; ++i) H(i, j) = ws.dR_dq(U[i], U[j]);
                for (int i = 0; i < n_lambda; ++i) A(i, j) = ws.dR_dq(n + i, U[j]);
            }
            if (asymmetry) *asymmetry = (H - H.transpose()).norm() / std::max(H.norm(), 1e-300);
            MatrixXd Z;
            if (n_lambda > 0)
            {
                Eigen::FullPivLU<MatrixXd> lu(A);
                Z = lu.kernel();
                Z = Eigen::HouseholderQR<MatrixXd>(Z).householderQ() * MatrixXd::Identity(n_u, Z.cols());
            }
            else
                Z = MatrixXd::Identity(n_u, n_u);
            const MatrixXd Hs = 0.5 * (H + H.transpose());
            Eigen::SelfAdjointEigenSolver<MatrixXd> eig(Z.transpose() * Hs * Z);
            if (mode) *mode = Z * eig.eigenvectors().col(0);
            return eig.eigenvalues();
        }

        // Shifted Newton on the passive coordinates and the closure
        // multipliers: [H + c I, dR/dlambda; de/dq, 0] [dq; dlambda] = -[R; e].
        // With c above the most negative reduced stiffness eigenvalue every
        // unstable equilibrium repels the iteration and every stable one
        // attracts it (each mode contracts by c / (h + c)). Step length
        // limited to max_step. Returns true once |R| < force_tolerance and |e| < 1e-6.
        bool shifted_newton(const Linkage& model, LinkageData& data, double c, double max_step, int max_iterations,
                           double force_tolerance)
        {
            EquilibriumResidualWorkspace ws(model);
            const auto& U = model.dof_partition.free_dofs;
            const int n_u = static_cast<int>(U.size()), n = model.dof(), n_lambda = model.num_closure_rows();
            MatrixXd K(n_u + n_lambda, n_u + n_lambda);
            VectorXd r(n_u + n_lambda);
            for (int it = 0; it < max_iterations; ++it)
            {
                compute_equilibrium_residual_jacobians(model, data, ws);
                K.setZero();
                for (int i = 0; i < n_u; ++i)
                {
                    r(i) = ws.R(U[i]);
                    for (int j = 0; j < n_u; ++j) K(i, j) = ws.dR_dq(U[i], U[j]);
                    K(i, i) += c;
                    for (int j = 0; j < n_lambda; ++j) K(i, n_u + j) = ws.dR_dlambda(U[i], j);
                }
                for (int i = 0; i < n_lambda; ++i)
                {
                    r(n_u + i) = ws.R(n + i);
                    for (int j = 0; j < n_u; ++j) K(n_u + i, j) = ws.dR_dq(n + i, U[j]);
                }
                // Loose stop: far enough from the unstable equilibrium for the
                // caller's Newton polish (it converges only linearly here).
                if (r.head(n_u).lpNorm<Eigen::Infinity>() < force_tolerance && r.tail(n_lambda).lpNorm<Eigen::Infinity>() < 1e-6)
                    return true;
                VectorXd dz = -K.colPivHouseholderQr().solve(r);
                const double len = dz.head(n_u).norm();
                if (!std::isfinite(len)) return false;
                if (len > max_step) dz *= max_step / len;
                for (int i = 0; i < n_u; ++i) data.q(U[i]) += dz(i);
                data.lambda += dz.tail(n_lambda);
            }
            return false;
        }

        // From an equilibrium in data, leaves it along its unstable mode with
        // the shifted Newton iteration, polishes the result with the
        // equilibrium solver, and repeats until it is stable (all reduced
        // stiffness eigenvalues positive). Throws when it cannot find one.
        void stabilize(const Linkage& model, LinkageData& data)
        {
            EquilibriumWorkspace ws(model);
            EquilibriumOptions options;
            options.method = EquilibriumMethod::TrustRegionDogleg;
            options.max_iterations = 300;
            options.force_tolerance = 1e-7;
            options.constraint_tolerance = 1e-8;
            const auto& U = model.dof_partition.free_dofs;
            for (int round = 0; round < 10; ++round)
            {
                VectorXd mode;
                double asym = 0.0;
                const VectorXd ev = reduced_stiffness(model, data, &mode, &asym);
                const int negatives = static_cast<int>((ev.array() < 0.0).count());
                std::cout << "baxter_deformable: equilibrium " << round << ": lowest reduced stiffness eigenvalues";
                for (int i = 0; i < std::min<int>(4, static_cast<int>(ev.size())); ++i) std::cout << ' ' << ev(i);
                std::cout << " (" << negatives << " negative, asymmetry " << asym << ")\n";
                if (negatives == 0) return;

                VectorXd q_U(U.size());
                for (size_t i = 0; i < U.size(); ++i) q_U(i) = data.q(U[i]);
                const double scale = std::max(q_U.norm(), 1.0);
                const double c = 4.0 * std::abs(ev(0));
                const VectorXd q0 = data.q, u0 = data.u, l0 = data.lambda;
                bool moved = false;
                for (double sign : {1.0, -1.0})
                {
                    data.q = q0;
                    data.u = u0;
                    data.lambda = l0;
                    for (size_t i = 0; i < U.size(); ++i) data.q(U[i]) += sign * 1e-3 * scale * mode(i);
                    if (!shifted_newton(model, data, c, 0.05 * scale, 5000, 5e-4)) continue;
                    if (!solve_equilibrium(model, data, ws, options).converged) continue;
                    if ((data.q - q0).norm() > 1e-4 * scale)
                    {
                        moved = true;
                        break;
                    }
                }
                if (!moved)
                {
                    data.q = q0;
                    data.u = u0;
                    data.lambda = l0;
                    throw std::runtime_error("baxter_deformable: could not leave the unstable equilibrium");
                }
            }
            throw std::runtime_error("baxter_deformable: no stable equilibrium within 10 rounds");
        }

        // Joint-offset waypoints (q index -> offset from the start angle
        // [rad]) at times t[0] < t[1] < ...; pose[0] is zero. A waypoint is a
        // stop (zero velocity) unless marked via: then the motion passes
        // through it at the Catmull-Rom velocity (p[k+1] - p[k-1]) /
        // (t[k+1] - t[k-1]). Segments are quintic Hermite with zero
        // acceleration at both ends: between two stops, minimum jerk. The
        // last pose is held.
        struct WaypointMotion
        {
            std::vector<double> t;     // t[k]: time pose[k] is reached
            std::vector<double> start; // start[k]: leg k -> k+1 starts (t[k] unless it blends in early)
            std::vector<std::map<int, double>> pose;
            std::vector<bool> via;

            static double at(const std::map<int, double>& p, int qi)
            {
                const auto it = p.find(qi);
                return it == p.end() ? 0.0 : it->second;
            }
            double velocity(size_t k, int qi) const
            {
                if (!via[k] || k == 0 || k + 1 >= t.size()) return 0.0;
                return (at(pose[k + 1], qi) - at(pose[k - 1], qi)) / (t[k + 1] - t[k - 1]);
            }
            // Offset and rate of joint qi at time time: the sum of every
            // leg's quintic increment, so a leg that starts before the
            // previous one ends blends into it (C2) instead of stopping.
            void eval(int qi, double time, double& q, double& qd) const
            {
                q = qd = 0.0;
                for (size_t k = 0; k + 1 < pose.size(); ++k)
                {
                    const double a = start[k], b = t[k + 1];
                    if (time <= a) continue;
                    const double p0 = at(pose[k], qi), p1 = at(pose[k + 1], qi);
                    if (time >= b) { q += p1 - p0; continue; }
                    const double T = b - a, s = (time - a) / T;
                    const double v0 = velocity(k, qi) * T, v1 = velocity(k + 1, qi) * T;
                    const double s2 = s * s, s3 = s2 * s, s4 = s3 * s, s5 = s4 * s;
                    const double h5 = 10 * s3 - 15 * s4 + 6 * s5, h1 = s - 6 * s3 + 8 * s4 - 3 * s5,
                                 h4 = -4 * s3 + 7 * s4 - 3 * s5;
                    const double d5 = 30 * s2 - 60 * s3 + 30 * s4, d1 = 1 - 18 * s2 + 32 * s3 - 15 * s4,
                                 d4 = -12 * s2 + 28 * s3 - 15 * s4;
                    q += (p1 - p0) * h5 + v0 * h1 + v1 * h4;
                    qd += ((p1 - p0) * d5 + v0 * d1 + v1 * d4) / T;
                }
            }
        };

        constexpr int SNAPSHOT_SAMPLES = 201;

        std::string default_snapshot_path()
        {
            return (models_dir() / "robots" / "baxter_deformable" / "start_state.txt").string();
        }

        // Writes the movable joint angles (by name) and each soft link's strain
        // xi(X) = Phi(X) q + xi*(X) at SNAPSHOT_SAMPLES points X in [0, 1].
        void save_snapshot(const std::string& path, const Linkage& S, const RobotInfo& robot, const VectorXd& q)
        {
            std::ofstream out(path);
            if (!out) throw std::runtime_error("baxter_deformable: cannot write " + path);
            out.precision(17);
            out << "# baxter_deformable start state (apps/scenes/baxter_deformable.cpp)\n";
            for (const auto& j : robot.joints)
                if (j.movable) out << "joint " << j.name << ' ' << q(j.q) << '\n';
            for (const auto& [link, r] : robot.soft_link_rods)
            {
                const auto& node = S.rods[r];
                out << "rod " << link << ' ' << SNAPSHOT_SAMPLES << '\n';
                MatrixXd Phi(6, node.n_dof);
                for (int k = 0; k < SNAPSHOT_SAMPLES; ++k)
                {
                    const double X = static_cast<double>(k) / (SNAPSHOT_SAMPLES - 1);
                    node.rod.strain_basis(X, Phi);
                    const Vector6d xi = Phi * q.segment(node.q_start, node.n_dof) + node.rod.rest_strain(X);
                    out << X;
                    for (int i = 0; i < 6; ++i) out << ' ' << xi(i);
                    out << '\n';
                }
            }
        }

        // Fills q from a snapshot: joint angles by name; soft-link coordinates
        // by least squares on the sampled strain. False when there is no file.
        bool load_snapshot(const std::string& path, const Linkage& S, const RobotInfo& robot, VectorXd& q)
        {
            std::ifstream in(path);
            if (!in) return false;
            std::string line;
            while (std::getline(in, line))
            {
                std::istringstream ls(line);
                std::string kind, name;
                if (!(ls >> kind) || kind[0] == '#') continue;
                ls >> name;
                if (kind == "joint")
                {
                    double angle;
                    ls >> angle;
                    q(robot.joint(name).q) = angle;
                }
                else if (kind == "rod")
                {
                    int n = 0;
                    ls >> n;
                    const auto& node = S.rods[robot.rod(name)];
                    MatrixXd A(6 * n, node.n_dof), Phi(6, node.n_dof);
                    VectorXd b(6 * n);
                    for (int k = 0; k < n; ++k)
                    {
                        double X;
                        Vector6d xi;
                        in >> X >> xi(0) >> xi(1) >> xi(2) >> xi(3) >> xi(4) >> xi(5);
                        node.rod.strain_basis(X, Phi);
                        A.middleRows(6 * k, 6) = Phi;
                        b.segment<6>(6 * k) = xi - node.rod.rest_strain(X);
                    }
                    if (!in) throw std::runtime_error("baxter_deformable: truncated start state " + path);
                    q.segment(node.q_start, node.n_dof) = A.completeOrthogonalDecomposition().solve(b);
                    const double fit = (A * q.segment(node.q_start, node.n_dof) - b).norm() / std::max(b.norm(), 1e-300);
                    std::cout << "baxter_deformable: rod " << name << " fitted onto " << node.n_dof
                              << " coordinates, relative strain residual " << fit << '\n';
                }
            }
            return true;
        }
    } // namespace

    std::unique_ptr<Scene> build_baxter_deformable_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        const auto m = load_scene(*sc, "baxter_deformable", args, visuals);
        const Linkage& S = m->world.linkage;
        const RobotInfo& baxter = m->world.robot("baxter");
        sc->T = 5.0;

        // The commanded joints: their q index and angle.
        auto held = std::make_shared<std::vector<std::pair<int, double>>>();
        for (const auto& [name, angle] : start_angles)
        {
            const HurdfJoint& j = baxter.joint(name);
            if (angle < j.lower || angle > j.upper)
                throw std::runtime_error("baxter_deformable: start angle outside the URDF limits: " + name);
            held->emplace_back(j.q, angle);
            sc->q0(j.q) = angle;
        }

        // Start at rest: from the saved start state when there is one, else
        // in static equilibrium (closure satisfied). The commanded angles
        // always win over the snapshot's.
        const std::string snapshot = args.count("start") ? args.at("start") : default_snapshot_path();
        const bool from_snapshot = !arg_flag(args, "fresh") && load_snapshot(snapshot, S, baxter, sc->q0);
        for (const auto& [qi, angle] : *held) sc->q0(qi) = angle;
        if (from_snapshot)
            std::cout << "baxter_deformable: starting from " << snapshot << '\n';
        else
        {
            // Solved on Baxter alone (same URDF, same commanded joints): the
            // free table-top objects have no static equilibrium without
            // contact. Copied into the world by joint and soft-link name.
            HurdfOptions opt;
            for (const auto& [name, angle] : start_angles) opt.control[name] = JointControl::Motion;
            opt.collision = false;
            opt.joint_limits = false; // the static solve has equality rows only
            opt.package_dirs = package_dirs();
            const LoadedRobot alone = load_robot(baxter.path, opt);
            LinkageData data(alone.linkage);
            data.q.setZero();
            for (const auto& [name, angle] : start_angles) data.q(alone.joint(name).q) = angle;
            solve_start_pose(alone.linkage, data);
            if (!arg_flag(args, "unstable")) stabilize(alone.linkage, data);
            for (const auto& j : alone.joints)
                if (j.movable) sc->q0(baxter.joint(j.name).q) = data.q(j.q);
            for (const auto& [link, r] : alone.soft_link_rods)
            {
                const auto& from = alone.linkage.rods[r];
                const auto& to = S.rods[baxter.rod(link)];
                sc->q0.segment(to.q_start, to.n_dof) = data.q.segment(from.q_start, from.n_dof);
            }
        }

        // Trajectory: joint-offset waypoints. A pose is a list
        // "joint:offset,..." where joint is a suffix (s0, s1, e0, e1, w0, w1,
        // w2: both arms) or a full name (left_s1: that arm only, overriding a
        // suffix entry). `move` gives one pose reached over [t0, t0 + dur];
        // otherwise `traj` picks a built-in sequence (default sweep).
        auto motion = std::make_shared<WaypointMotion>();
        auto parse_pose = [&](const std::string& list, double amp)
        {
            std::map<int, double> pose;
            std::stringstream ss(list);
            for (std::string item; std::getline(ss, item, ',');)
            {
                const auto colon = item.find(':');
                const std::string name = item.substr(0, colon);
                const double offset = colon == std::string::npos ? amp : std::stod(item.substr(colon + 1));
                const bool one_arm = name.rfind("left_", 0) == 0 || name.rfind("right_", 0) == 0;
                for (const char* side : {"left_", "right_"})
                {
                    const std::string full = one_arm ? name : side + name;
                    if (one_arm && side != std::string(name.substr(0, name.find('_') + 1))) continue;
                    const HurdfJoint& j = baxter.joint(full);
                    const double end = start_angles.at(full) + offset;
                    if (end < j.lower || end > j.upper)
                        throw std::runtime_error("baxter_deformable: " + full + " would leave its URDF limits");
                    pose[j.q] = offset;
                }
            }
            return pose;
        };
        {
            const double t0 = arg_num(args, "t0", 0.5);
            motion->t = {t0};
            motion->pose = {{}};
            motion->via = {false};
            const std::string traj = args.count("traj") ? args.at("traj") : "sweep_far";
            struct Leg
            {
                double duration;
                std::string pose;
                bool via = false;   // pass through this waypoint without stopping
                double blend = 1.0; // start at this fraction of the previous leg (< 1: blend into it)
            };
            std::vector<Leg> legs;
            if (args.count("move"))
                legs = {{arg_num(args, "dur", 2.0), args.at("move")}};
            else if (traj == "push") // rod forward and down, against the cuboid
                legs = {{2.0, "s1:0.8,e1:-0.9"}};
            else if (traj == "drag")
                legs = {{1.5, DRAG_OUT}, {1.0, DRAG_FAR}, {3.0, DRAG_NEAR}, {1.5, DRAG_SPREAD},
                        {1.0, DRAG_SPREAD}, {1.0, DRAG_LIFT}, {1.5, ""}};
            else if (traj == "sweep_far")
                // Up and back over the objects, down at the near edge with the
                // hands spread (the rod nearly straight between them), then
                // forward through via points that keep the hands 1.0-1.1 m
                // apart (under the rod's 1.2 m) to the far edge, up, back.
                legs = {{1.5, FAR_OVER}, {1.0, DRAG_SPREAD}, {0.8, FAR_VIA1, true}, {0.8, FAR_VIA2, true},
                        {0.8, FAR_VIA3, true}, {0.8, FAR_END}, {0.5, FAR_END}, {1.0, FAR_LIFT}, {1.5, ""}};
            else if (traj == "sweep")
                // High and back toward the body; at 75% of that leg the
                // lowering starts, one continuous descent through a lower
                // pose to behind the near edge of the table, then a short
                // hold, forward across it, up, and back to the start pose.
                // The left arm needs less shoulder pitch for the same height
                // (the pose is not mirrored).
                legs = {{1.5, SWEEP_BACK}, {1.0 / 1.4, SWEEP_DOWN, true, 0.75}, {1.0 / 1.4, SWEEP_NEAR},
                        {0.5, SWEEP_NEAR}, {2.5, SWEEP_FAR}, {1.0, SWEEP_LIFT}, {1.5, ""}};
            else
                throw std::runtime_error("baxter_deformable: unknown traj=" + traj + " (drag, sweep_far, sweep, push)");
            const double amp = arg_num(args, "amp", 0.4);
            double leg_start = t0, prev_duration = 0.0;
            for (const Leg& leg : legs)
            {
                leg_start += leg.blend * prev_duration;
                prev_duration = leg.duration;
                motion->start.push_back(leg_start);
                motion->t.push_back(std::max(motion->t.back(), leg_start + leg.duration));
                motion->pose.push_back(parse_pose(leg.pose, amp));
                motion->via.push_back(leg.via);
            }
        }
        // Gripper positions (rod base = right, closure frame = left) at each
        // waypoint: kinematics only.
        {
            LinkageData d(S);
            std::set<int> joints;
            for (const auto& p : motion->pose)
                for (const auto& [qi, off] : p) joints.insert(qi);
            const auto& lc = S.loop_closures.at(0);
            const int parent = S.joints[S.rod_first_joint[baxter.rod("right_soft_object")]].parent_joint;
            for (size_t k = 0; k < motion->pose.size(); ++k)
            {
                d.q = sc->q0;
                for (int qi : joints) d.q(qi) += WaypointMotion::at(motion->pose[k], qi);
                forward_pose_jacobian(S, d);
                std::cout << "baxter_deformable: waypoint " << k << " (t = " << motion->t[k] << " s) grippers: right "
                          << d.joints[parent].global.g.topRightCorner<3, 1>().transpose() << ", left "
                          << (d.joints[lc.joint_A].global.g * lc.g_A_cl).topRightCorner<3, 1>().transpose() << " m\n";
            }
            // Largest hand separation along the whole trajectory: above the
            // rod's length the rod is stretched.
            double max_gap = 0.0, t_gap = 0.0;
            for (double time = motion->t.front(); time <= motion->t.back(); time += 0.02)
            {
                d.q = sc->q0;
                double q, qd;
                for (int qi : joints)
                {
                    motion->eval(qi, time, q, qd);
                    d.q(qi) += q;
                }
                forward_pose_jacobian(S, d);
                const double gap = (d.joints[parent].global.g.topRightCorner<3, 1>()
                                    - (d.joints[lc.joint_A].global.g * lc.g_A_cl).topRightCorner<3, 1>()).norm();
                if (gap > max_gap) { max_gap = gap; t_gap = time; }
            }
            const double rod_length = S.rods[baxter.rod("right_soft_object")].rod.length();
            std::cout << "baxter_deformable: largest hand separation " << max_gap << " m at t = " << t_gap << " s (rod "
                      << rod_length << " m)" << (max_gap > rod_length ? "  WARNING: the rod is stretched" : "") << '\n';
        }
        sc->T = motion->t.back() + 1.5;
        sc->show_contacts = true;
        sc->contact_arrow_scale = 0.25;
        sc->samples_per_rod = 80; // finer rod rendering (viewer only)
        // The same look as the other application scenes: light theme, plain floor, faint reflection, light from
        // the camera; framed from the front right, Baxter behind the table.
        sc->view.camera = std::array<float, 7>{0.42f, 0.0f, 1.00f, 3.1f, -32.f, 18.f, 34.f};
        sc->view.light_theme = true;
        sc->view.world_axes = false;
        sc->view.floor_color = std::array<float, 3>{0.70f, 0.73f, 0.77f};
        sc->view.reflection = 0.14f;
        sc->inputs = [held, motion](double t, GeneralizedData& g)
        {
            g.u.setZero();
            double q, qd;
            for (const auto& [qi, angle] : *held)
            {
                motion->eval(qi, t, q, qd);
                g.qd(qi) = qd;
            }
        };
        sc->q_cmd = [held, motion](double t, VectorXd& qc)
        {
            double q, qd;
            for (const auto& [qi, angle] : *held)
            {
                motion->eval(qi, t, q, qd);
                qc(qi) = angle + q;
            }
        };

        // headless: the closure gap and the rod's tip position at the end.
        const Linkage* model = &S;
        const int rod = baxter.rod("right_soft_object");
        const std::string save_path =
            !args.count("save") ? std::string() : args.at("save").empty() ? default_snapshot_path() : args.at("save");
        const RobotInfo* robot = &baxter;
        // headless: clearance of the rod surface (its joint frames, radius
        // subtracted) to the cuboid and to the table top over the run; < 0
        // is penetration. The table's extents match models/worlds/baxter_deformable.world;
        // the cuboid's, models/robots/cuboid.
        struct Clearance
        {
            double cuboid = 1e9, table = 1e9, t_cuboid = -1, t_table = -1;
            long steps = 0;
        };
        auto clr = std::make_shared<Clearance>();
        const double radius = S.rods[rod].rod.link.geometry.radius(0.5);
        const Scene* scene = sc.get();
        const RobotInfo& cuboid_robot = m->world.robot("cuboid");
        const int cuboid_joint = S.rod_last_joint[cuboid_robot.rod(cuboid_robot.root)];
        const Matrix4d cuboid_offset = cuboid_robot.link_offsets.at(cuboid_robot.root);
        // The movable objects: name and the joint holding their body frame.
        auto objects = std::make_shared<std::vector<std::pair<std::string, int>>>();
        for (const auto& r : m->world.robots)
            if (r.name != "baxter") objects->emplace_back(r.name, S.rod_last_joint[r.rod(r.root)]);
        // `log=<file>`: every object's position, linear and angular speed, every step (CSV).
        std::shared_ptr<std::ofstream> log;
        if (args.count("log"))
        {
            log = std::make_shared<std::ofstream>(args.at("log"));
            *log << "t";
            for (const auto& [name, j] : *objects) *log << ',' << name << "_x," << name << "_y," << name << "_z," << name << "_v," << name << "_w";
            *log << '\n';
        }
        // `joints_at=<t>` (figures): at time t, prints every movable Baxter joint's world position and axis, the
        // rod's clamped base and its closure end, one "name x y z ax ay az" line each.
        struct JointPrint { double at = -1.0; bool done = false; std::vector<std::tuple<std::string, int, Vector3d>> joints; int base = -1, tip = -1; };
        auto jp = std::make_shared<JointPrint>();
        if (args.count("joints_at"))
        {
            jp->at = std::stod(args.at("joints_at"));
            for (const auto& j : baxter.joints)
                if (j.movable && j.rod >= 0) jp->joints.emplace_back(j.name, S.rod_last_joint[j.rod], j.axis);
            jp->base = S.rod_first_joint[rod];
            jp->tip = S.rod_last_joint[rod];
        }
        sc->monitor = [model, rod, radius, clr, scene, cuboid_joint, cuboid_offset, objects, log, jp](LinkageData& data)
        {
            ++clr->steps;
            forward_pose_jacobian(*model, data);
            if (jp->at >= 0.0 && !jp->done && clr->steps * scene->dt >= jp->at - 1e-9)
            {
                jp->done = true;
                for (const auto& [name, jj, axis] : jp->joints)
                {
                    const Matrix4d& g = data.joints[jj].global.g;
                    const Vector3d a = g.topLeftCorner<3, 3>() * axis;
                    std::cout << "joint " << name << ' ' << g.topRightCorner<3, 1>().transpose() << ' ' << a.transpose() << std::endl;
                }
                std::cout << "joint rod_base " << data.joints[jp->base].global.g.topRightCorner<3, 1>().transpose() << " 0 0 0" << std::endl;
                std::cout << "joint rod_tip " << data.joints[jp->tip].global.g.topRightCorner<3, 1>().transpose() << " 0 0 0" << std::endl;
                // The closed-chain joint's two frames: A on the left gripper, B on the rod's tip (rotation columns).
                const auto& lc = model->loop_closures.at(0);
                const Matrix4d g_A_cl = data.joints[lc.joint_A].global.g * lc.g_A_cl, g_B_cl = data.joints[lc.joint_B].global.g * lc.g_B_cl;
                for (const auto& [name, g] : {std::pair<const char*, Matrix4d>{"frame_A", g_A_cl}, {"frame_B", g_B_cl}})
                    std::cout << name << ' ' << g.topRightCorner<3, 1>().transpose() << ' '
                              << Eigen::Map<const Matrix<double, 1, 9>>(Matrix3d(g.topLeftCorner<3, 3>()).data()) << std::endl;
            }
            if (log)
            {
                *log << clr->steps * scene->dt;
                for (const auto& [name, j] : *objects)
                {
                    const auto& G = data.joints[j].global;
                    *log << ',' << G.g(0, 3) << ',' << G.g(1, 3) << ',' << G.g(2, 3) << ',' << G.eta.tail<3>().norm() << ','
                         << G.eta.head<3>().norm();
                }
                *log << '\n';
            }
            auto box_distance = [](const Vector3d& p, const Vector3d& c, const Vector3d& half)
            {
                const Vector3d d = (p - c).cwiseAbs() - half;
                return d.cwiseMax(0.0).norm() + std::min(d.maxCoeff(), 0.0);
            };
            // The cuboid moves: measure in its body frame (center, axes).
            const Matrix4d gc = data.joints[cuboid_joint].global.g * cuboid_offset;
            for (int j = model->rod_first_joint[rod]; j <= model->rod_last_joint[rod]; ++j)
            {
                const Vector3d p = data.joints[j].global.g.topRightCorner<3, 1>();
                const Vector3d pc = gc.topLeftCorner<3, 3>().transpose() * (p - gc.topRightCorner<3, 1>());
                const double dc = box_distance(pc, Vector3d::Zero(), {0.05, 0.05, 0.1}) - radius;
                const double dt = box_distance(p, {0.65, 0.0, 0.73}, {0.2, 0.6, 0.02}) - radius;
                const double t = clr->steps * scene->dt;
                if (dc < clr->cuboid) clr->cuboid = dc;
                if (dt < clr->table) clr->table = dt;
                if (dc <= 1e-3 && clr->t_cuboid < 0) clr->t_cuboid = t;
                if (dt <= 1e-3 && clr->t_table < 0) clr->t_table = t;
            }
        };
        const VectorXd q0 = sc->q0;
        sc->report = [model, rod, robot, save_path, clr, objects, q0](std::ostream& os, LinkageData& data)
        {
            {
                LinkageData start(*model);
                start.q = q0;
                forward_pose_jacobian(*model, start);
                forward_pose_jacobian(*model, data);
                for (const auto& [name, j] : *objects)
                    os << "  " << name << " speed " << data.joints[j].global.eta.norm() << ", moved "
                       << (data.joints[j].global.g.topRightCorner<3, 1>()
                           - start.joints[j].global.g.topRightCorner<3, 1>()).norm()
                       << " m, now at " << data.joints[j].global.g.topRightCorner<3, 1>().transpose() << '\n';
            }
            {
                const auto& node = model->rods[rod];
                os << "  rod |qd| " << data.qd.segment(node.q_start, node.n_dof).norm() << '\n';
            }
            os << "  rod min clearance: cuboid " << clr->cuboid << " m (first touch t = " << clr->t_cuboid
               << " s), table " << clr->table << " m (first touch t = " << clr->t_table << " s)\n";
            if (!save_path.empty())
            {
                save_snapshot(save_path, *model, *robot, data.q);
                os << "  start state saved to " << save_path << '\n';
            }
            forward_pose_jacobian(*model, data);
            for (const auto& lc : model->loop_closures)
            {
                const Matrix4d a = data.joints[lc.joint_A].global.g * lc.g_A_cl;
                const Matrix4d b = data.joints[lc.joint_B].global.g * lc.g_B_cl;
                os << "  closure gap " << (a.topRightCorner<3, 1>() - b.topRightCorner<3, 1>()).norm() << " m, "
                   << AngleAxisd(b.topLeftCorner<3, 3>().transpose() * a.topLeftCorner<3, 3>()).angle() << " rad\n";
            }
            os << "  rod tip "
               << data.joints[model->rod_last_joint[rod]].global.g.topRightCorner<3, 1>().transpose() << " m\n";
        };
        // The free objects tumble and roll through many radians once they leave the table: re-chart their
        // floating-base coordinates before the exponential map's singularity at |theta| = 2 pi.
        auto chart = std::make_shared<FloatingRechart>(S);
        if (!arg_flag(args, "norechart")) sc->rechart = [chart](double t, LinkageData& data) { return chart->apply(t, data); };
        return sc;
    }
} // namespace sorosimpp
