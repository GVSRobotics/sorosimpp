// Pick and place with the hybrid soft-rigid gripper (models/worlds/gripper_pick_place.world): the three-finger
// gripper of soft_rigid_gripper (rigid phalanges on soft flexures, one tendon input) hangs from an industrial
// gantry, prismatic X -> prismatic Z -> revolute wrist about the vertical. The gantry joints are coordinate-
// controlled (position-primary q_cmd, like the A1 legs); the box is a free rigid body, moved only by contact.
//
// Sequence (keyframes below, minimum-jerk between them): travel over the pick station while the wrist turns the
// fingers to the box (one finger square on a face), descend, pull the tendon (fingers wrap the box), lift, carry to
// the place station while turning the box, lower, release a little above the floor (the box drops), retreat.
//
// Settings (--set): tension=<N> (peak tendon tension, default 14)  turn=<deg> (box rotation during the carry,
//                  default 45)  release_height=<m> (flange height, .145)  release_time=<s> (.15)
//                  trail=<file.csv> (measured box pose/twist, commanded gantry and tension, run id)
//                  verify (headless: fail unless lift, carry, rotation and final placement meet tolerances)

#include "Scene.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>

#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // One keyframe: time [s], gantry x [m], wrist flange height z [m], wrist angle [rad], tendon tension [N].
        struct Key { double t, x, z, psi, T; };

        struct Audit
        {
            double time = 0.0, last_time = -1.0, max_height = 0.03;
            double min_carry_height = std::numeric_limits<double>::infinity();
            double max_carry_offset = 0.0, max_carry_yaw_error = 0.0, max_carry_tilt = 0.0;
            long long carry_samples = 0;
            int run = 0;
        };

        // Minimum-jerk blend between consecutive keyframes, per channel: s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
        // has zero velocity and acceleration at both ends, so every segment starts and stops smoothly.
        struct Plan
        {
            std::vector<Key> keys;
            // value and rate of channel c (0 x, 1 z, 2 psi, 3 T) at time t
            void eval(double t, std::array<double, 4>& v, std::array<double, 4>& vd) const
            {
                const auto ch = [](const Key& k, int c) { return c == 0 ? k.x : c == 1 ? k.z : c == 2 ? k.psi : k.T; };
                if (t <= keys.front().t || t >= keys.back().t)
                {
                    const Key& k = t <= keys.front().t ? keys.front() : keys.back();
                    for (int c = 0; c < 4; ++c) { v[c] = ch(k, c); vd[c] = 0.0; }
                    return;
                }
                size_t i = 1;
                while (keys[i].t < t) ++i;
                const Key& a = keys[i - 1]; const Key& b = keys[i];
                const double h = b.t - a.t, tau = (t - a.t) / h;
                const double s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau));
                const double sd = 30.0 * tau * tau * (1.0 - tau) * (1.0 - tau) / h;
                for (int c = 0; c < 4; ++c)
                {
                    const double d = ch(b, c) - ch(a, c);
                    v[c] = ch(a, c) + d * s;
                    vd[c] = d * sd;
                }
            }
        };
    } // namespace

    std::unique_ptr<Scene> build_gripper_pick_place_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        const auto m = load_scene(*sc, "gripper_pick_place", args, visuals);
        const Linkage* S = &m->world.linkage;
        const RobotInfo& gantry = m->world.robot("gantry");
        const RobotInfo& box = m->world.robot("box");

        const double deg = M_PI / 180.0;
        const double T_max = arg_num(args, "tension", 14.0);
        const double turn = arg_num(args, "turn", 45.0) * deg;
        // Stations (the world file's box pose and the gantry's floor pads): pick at x = -0.2 with the box turned
        // 20 deg, place at x = +0.2. Heights: z = flange (palm face); the 0.126 m fingers at their
        // 15 degree outward rest angle hang 0.122 m below it. Contact bends them as the tendon pulls.
        const double xp = -0.20, xd = 0.20, yaw0 = 20.0 * deg;
        const double z_high = 0.32, z_grasp = 0.140;
        const double z_release = arg_num(args, "release_height", 0.145);
        const double release_time = arg_num(args, "release_time", 0.15);
        if (!(release_time > 0.0 && release_time <= 0.8) || !(z_release >= z_grasp && z_release <= z_high)
            || !(T_max > 0.0) || !std::isfinite(T_max) || !std::isfinite(turn))
            throw std::invalid_argument("Gripper requires positive tension, finite turn, release_time in (0,0.8], release_height in [0.14,0.32]");
        auto plan = std::make_shared<Plan>();
        plan->keys = {
            {0.0, 0.0, z_high, 0.0, 0.0},
            {1.6, xp, z_high, yaw0, 0.0},            // travel, turning a finger square to a box face
            {3.0, xp, z_grasp, yaw0, 0.0},           // descend around the box
            {4.2, xp, z_grasp, yaw0, T_max},          // pull the tendon: the fingers wrap the box
            {4.6, xp, z_grasp, yaw0, T_max},
            {6.0, xp, z_high, yaw0, T_max},           // lift
            {8.6, xd, z_high, yaw0 + turn, T_max},    // carry, turning the box
            {10.0, xd, z_release, yaw0 + turn, T_max},// lower to just above the floor
            {10.4, xd, z_release, yaw0 + turn, T_max},
            {10.4 + release_time, xd, z_release, yaw0 + turn, 0.0}, // let go just above the floor
            {12.6, xd, z_high, yaw0 + turn, 0.0},    // retreat
            {14.0, 0.0, z_high, 0.0, 0.0},
        };
        if (release_time < 0.8)
            plan->keys.insert(plan->keys.end() - 2, {11.2, xd, z_release, yaw0 + turn, 0.0});
        sc->T = 14.5;

        const std::array<int, 3> qi = {gantry.joint("x_slide").q, gantry.joint("z_slide").q, gantry.joint("wrist").q};
        const int tendon = gantry.straight_actuators.front().u; // the three finger tendons' shared input
        {
            std::array<double, 4> v{}, vd{};
            plan->eval(0.0, v, vd);
            for (int c = 0; c < 3; ++c) sc->q0(qi[c]) = v[c];
        }
        sc->q_cmd = [plan, qi](double t, VectorXd& qc)
        {
            std::array<double, 4> v{}, vd{};
            plan->eval(t, v, vd);
            for (int c = 0; c < 3; ++c) qc(qi[c]) = v[c];
        };
        auto audit = std::make_shared<Audit>();
        sc->inputs = [plan, qi, tendon, audit](double t, GeneralizedData& g)
        {
            audit->time = t; // actual solver time, also correct with dt overrides and viewer reset
            std::array<double, 4> v{}, vd{};
            plan->eval(t, v, vd);
            g.u.setZero();
            g.u(tendon) = -v[3]; // u < 0 pulls
            for (int c = 0; c < 3; ++c) g.qd(qi[c]) = vd[c];
        };
        sc->show_contacts = true;
        sc->contact_arrow_scale = 0.25;
        // No sc->light_dir: the viewer's default light comes from the camera, so the shadows fall behind the gantry.
        sc->view.camera = std::array<float, 7>{0.f, -0.015f, 0.58f, 2.65f, -72.f, 18.f, 34.f};
        sc->view.light_theme = true;
        sc->view.world_axes = false;
        sc->view.floor_color = std::array<float, 3>{0.70f, 0.73f, 0.77f};
        sc->view.reflection = 0.14f;

        // Box pose (its free joint) after every step: for the report and the optional trail.
        const int box_joint = S->rod_last_joint[static_cast<size_t>(box.rod_begin)];
        std::shared_ptr<std::ofstream> trail;
        if (const auto it = args.find("trail"); it != args.end())
        {
            trail = std::make_shared<std::ofstream>(it->second);
            if (!*trail) throw std::runtime_error("Cannot open gripper trail: " + it->second);
            *trail << std::setprecision(12)
                   << "t,box_x,box_y,box_z,box_yaw,gantry_x,gantry_z,wrist,tension,box_tilt,box_speed,box_angular_speed,run\n";
        }
        sc->monitor = [S, box_joint, trail, audit, plan, qi](LinkageData& data)
        {
            forward_pose_jacobian(*S, data);
            const Matrix4d& g = data.joints[static_cast<size_t>(box_joint)].global.g;
            std::array<double, 4> v{}, vd{};
            const double t = audit->time;
            if (t <= audit->last_time)
            {
                const int run = audit->run + 1;
                *audit = Audit{};
                audit->run = run;
                audit->time = t;
            }
            audit->last_time = t;
            plan->eval(t, v, vd);
            audit->max_height = std::max(audit->max_height, g(2, 3));
            if (t >= 6.0 && t <= 8.6)
            {
                audit->min_carry_height = std::min(audit->min_carry_height, g(2, 3));
                audit->max_carry_offset = std::max(audit->max_carry_offset, std::hypot(g(0, 3) - v[0], g(1, 3)));
                audit->max_carry_yaw_error = std::max(audit->max_carry_yaw_error,
                    std::abs(std::remainder(std::atan2(g(1, 0), g(0, 0)) - v[2], 2.0 * M_PI)));
                audit->max_carry_tilt = std::max(audit->max_carry_tilt, std::acos(std::clamp(g(2, 2), -1.0, 1.0)));
                ++audit->carry_samples;
            }
            if (!trail) return;
            *trail << t << ',' << g(0, 3) << ',' << g(1, 3) << ',' << g(2, 3) << ',' << std::atan2(g(1, 0), g(0, 0));
            for (int c = 0; c < 3; ++c) *trail << ',' << data.q(qi[c]);
            const Vector6d eta = data.joints[static_cast<size_t>(box_joint)].global.J * data.qd;
            *trail << ',' << v[3] << ',' << std::acos(std::clamp(g(2, 2), -1.0, 1.0))
                   << ',' << eta.tail<3>().norm() << ',' << eta.head<3>().norm() << ',' << audit->run << '\n';
        };
        sc->report = [S, box_joint, xd, yaw0, turn, audit, verify = arg_flag(args, "verify")](std::ostream& os, LinkageData& data)
        {
            forward_pose_jacobian(*S, data);
            const Matrix4d& g = data.joints[static_cast<size_t>(box_joint)].global.g;
            const double yaw = std::atan2(g(1, 0), g(0, 0));
            const double xy_error = std::hypot(g(0, 3) - xd, g(1, 3));
            const double yaw_error = std::abs(std::remainder(yaw - yaw0 - turn, 2.0 * M_PI));
            const double tilt = std::acos(std::clamp(g(2, 2), -1.0, 1.0));
            const Vector6d eta = data.joints[static_cast<size_t>(box_joint)].global.J * data.qd;
            const bool success = audit->time >= 14.4 && audit->carry_samples > 0 && std::isfinite(audit->min_carry_height)
                && audit->min_carry_height > 0.18 && audit->max_carry_yaw_error < 2.0 * M_PI / 180.0
                && audit->max_carry_tilt < 6.0 * M_PI / 180.0
                && audit->max_carry_offset < 0.003 && xy_error < 0.005 && yaw_error < 2.0 * M_PI / 180.0
                && tilt < 2.0 * M_PI / 180.0 && std::abs(g(2, 3) - 0.03) < 0.003
                && eta.tail<3>().norm() < 0.01 && eta.head<3>().norm() < 0.1;
            os << "box: position (" << g.topRightCorner<3, 1>().transpose() << ") m, yaw " << yaw * 180.0 / M_PI
               << " deg, tilt " << tilt * 180.0 / M_PI << " deg\n"
               << "target: x = " << xd << " m, yaw " << (yaw0 + turn) * 180.0 / M_PI << " deg\n"
               << "grasp audit: maximum box height=" << audit->max_height << " m, minimum carry height=" << audit->min_carry_height
               << " m, maximum carry XY offset=" << audit->max_carry_offset << " m\n"
               << "carry orientation: maximum yaw error=" << audit->max_carry_yaw_error * 180.0 / M_PI
               << " deg, maximum tilt=" << audit->max_carry_tilt * 180.0 / M_PI << " deg\n"
               << "placement: XY error=" << xy_error << " m, yaw error=" << yaw_error * 180.0 / M_PI
               << " deg, speed=" << eta.tail<3>().norm() << " m/s, angular speed=" << eta.head<3>().norm() << " rad/s\n"
               << "pick/place verification: " << (success ? "PASS" : "INCOMPLETE OR FAILED") << '\n';
            if (verify && !success) throw std::runtime_error("Pick/place trajectory did not meet lift, retention and placement tolerances");
        };
        return sc;
    }
} // namespace sorosimpp
