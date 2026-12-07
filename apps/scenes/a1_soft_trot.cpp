// Unitree A1 quadruped (its public URDF, models/worlds/a1_trot.world) walking
// an open-loop diagonal trot: each leg's foot follows a hand-specified (x, z)
// curve in the hip's sagittal plane (hip ab/adduction held at 0), converted to
// (thigh, calf) angles by closed-form 2-link IK and fed to the coordinate-
// controlled leg joints as a position command. The trunk's free joint is a
// passive 6-dof body: it moves only through the feet pushing on the ground.
//
// Gait: (FR,RL) swing together, then (FL,RR), a half-cycle apart.
//
// duty must be exactly 0.5. With duty > 0.5 the two diagonal pairs' stance
// windows overlap, so at t = 0 one pair starts a fresh stance stroke while the
// other is already ~90% through its own. That lopsided start locks into a
// persistent limit cycle (seen with both ICF and NCP-ADMM) where one diagonal
// does all the pushing and the other only brakes. Swapping which diagonal
// starts fresh flips the dominant pair; duty = 0.5 removes it. Not a data or
// solver bug.
//
// The gait is pure feedforward, with no body-attitude feedback. duty = 0.5
// leaves exactly two diagonal feet on the ground, which has no rotational
// stability about the line joining them, so the trunk visibly rolls and
// pitches (~15 deg peak) each half-cycle, and a swing foot's world clearance
// can be erased by that tip even though its commanded hip-relative swing is
// tracked exactly. That dragging is not a leg-tracking or gait-timing bug.
//
// The A1's meshes are not in the repository: on first use the scene offers
// to download them into the user asset cache (see parsing/PackageMap.hpp).
//
// Settings (--set): stride=<m>  duty=<fraction>  trail=<file.csv>

#include "Scene.hpp"

#include <array>
#include <fstream>
#include <memory>
#include <iostream>

#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        struct GaitParams
        {
            double T_cycle = 1.0;   // s per full cycle
            double duty    = 0.5;   // stance fraction -- see the note at the top before changing
            double stride  = 0.14;  // fore-aft foot travel [m]
            double z0      = -0.28; // stance foot height below the hip [m]
            double swing_h = 0.05;  // swing foot lift [m]; 0.04 dragged the rear feet, 0.07 destabilized the gait
            double L1      = 0.2;   // thigh length [m]
            // The soft calf is a curved blade (see a1_soft.urdf), so the IK's
            // "calf" is the straight line knee -> blade tip at rest: its length,
            // and its angle from the blade's straight mount direction (+ =
            // toward the calf's front). Recompute both if the blade changes.
            double L2       = 0.1982; // knee -> blade tip chord [m]
            double calf_off = 0.3568; // chord angle [rad]; added to the IK calf angle
        };

        // Foot target (x, z) relative to the hip at gait phase t/T_cycle +
        // phase_offset (mod 1). Stance: foot planted, sweeps +stride/2 ->
        // -stride/2. Swing: foot lifts and sweeps back. Raised cosines, so
        // x(s) and z(s) have zero derivative at both ends and the commanded
        // foot velocity is continuous across every stance/swing transition
        // (a velocity jump is tracked exactly and kicks the trunk backward).
        Vector2d foot_target(double t, double phase_offset, const GaitParams& g)
        {
            double phase = std::fmod(t / g.T_cycle + phase_offset, 1.0);
            if (phase < 0.0) phase += 1.0;
            double x, z;
            if (phase < g.duty)
            {
                const double s = phase / g.duty;
                x = g.stride * 0.5 * std::cos(M_PI * s);
                z = g.z0;
            }
            else
            {
                const double s = (phase - g.duty) / (1.0 - g.duty);
                x = -g.stride * 0.5 * std::cos(M_PI * s);
                z = g.z0 + g.swing_h * 0.5 * (1.0 - std::cos(2.0 * M_PI * s));
            }
            return Vector2d(x, z);
        }

        // Closed-form 2-link planar IK (elbow-back, matching the calf's URDF limits).
        void leg_IK(double x, double z, double L1, double L2, double& thigh, double& calf)
        {
            const double Xp = -x, Zp = -z;
            double D = (Xp * Xp + Zp * Zp - L1 * L1 - L2 * L2) / (2.0 * L1 * L2);
            D = std::max(-1.0, std::min(1.0, D));
            calf = -std::acos(D);
            thigh = std::atan2(Xp, Zp) - std::atan2(L2 * std::sin(calf), L1 + L2 * std::cos(calf));
        }

        struct A1Walk
        {
            GaitParams gp;
            std::array<double, 4> phase_offset = {0.0, 0.5, 0.5, 0.0}; // FR, FL, RR, RL
            std::array<std::array<int, 3>, 4> q;                         // hip, thigh, calf q index per leg
            int trunk_joint = -1;
            double max_abs_pitch = 0.0, max_abs_roll = 0.0;
            double min_z = 1e9, max_z = -1e9; // trunk height range after the first cycle (bounce)
            int monitor_calls = 0;
        };
    } // namespace

    std::unique_ptr<Scene> build_a1_soft_trot_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        const auto m = load_scene(*sc, "a1_soft_trot", args, visuals);
        const Linkage* S = &m->world.linkage;
        const RobotInfo& a1 = m->world.robot("a1");
        sc->link_rods = a1.link_rods;
        for (const auto& [link, rod] : a1.soft_link_rods) sc->link_rods[link] = rod;
        auto w = std::make_shared<A1Walk>();
        w->gp.stride = arg_num(args, "stride", w->gp.stride);
        w->gp.duty = arg_num(args, "duty", w->gp.duty);
        w->gp.T_cycle = arg_num(args, "period", w->gp.T_cycle);
        w->gp.swing_h = arg_num(args, "swing", w->gp.swing_h);
        w->gp.z0 = arg_num(args, "z0", w->gp.z0);
        const std::array<const char*, 4> legs = {"FR", "FL", "RR", "RL"};
        for (int i = 0; i < 4; ++i)
            for (int k = 0; k < 3; ++k)
                w->q[i][k] = a1.joint(std::string(legs[i]) + std::array<const char*, 3>{"_hip_joint", "_thigh_joint",
                                                                                     "_calf_joint"}[k]).q;
        w->trunk_joint = S->rod_last_joint[a1.rod("trunk")];

        // Each leg starts exactly on its own t = 0 gait target.
        for (int i = 0; i < 4; ++i)
        {
            const Vector2d p0 = foot_target(0.0, w->phase_offset[i], w->gp);
            double th0, ca0;
            leg_IK(p0.x(), p0.y(), w->gp.L1, w->gp.L2, th0, ca0);
            sc->q0(w->q[i][1]) = th0;
            sc->q0(w->q[i][2]) = ca0 + w->gp.calf_off;
        }

        // Position-primary: q_cmd gives the exact joint angles and the
        // integrator derives qd/qdd, so the legs track with no open-loop drift.
        sc->q_cmd = [w](double t, VectorXd& qc)
        {
            for (int i = 0; i < 4; ++i)
            {
                const Vector2d p = foot_target(t, w->phase_offset[i], w->gp);
                double th, ca;
                leg_IK(p.x(), p.y(), w->gp.L1, w->gp.L2, th, ca);
                qc(w->q[i][0]) = 0.0; // ab/adduction held at 0
                qc(w->q[i][1]) = th;
                qc(w->q[i][2]) = ca + w->gp.calf_off;
            }
        };
        // Finite-difference qd for the driven dof (only an initial guess once
        // q_cmd is supplied).
        sc->inputs = [w](double t, GeneralizedData& g)
        {
            g.u.setZero();
            g.qd.setZero();
            const double h = 1.0e-5;
            for (int i = 0; i < 4; ++i)
            {
                const Vector2d p0 = foot_target(t, w->phase_offset[i], w->gp);
                const Vector2d p1 = foot_target(t + h, w->phase_offset[i], w->gp);
                double th0, ca0, th1, ca1;
                leg_IK(p0.x(), p0.y(), w->gp.L1, w->gp.L2, th0, ca0);
                leg_IK(p1.x(), p1.y(), w->gp.L1, w->gp.L2, th1, ca1);
                g.qd(w->q[i][1]) = (th1 - th0) / h;
                g.qd(w->q[i][2]) = (ca1 - ca0) / h;
            }
        };

        sc->T = 8.0;
        sc->show_contacts = true; // contact-force arrows from the start

        // Trunk attitude: peak |pitch| / |roll| is a real stability metric for
        // this gait (two diagonal feet on the ground at any instant).
        const auto trunk_pose = [w, S](LinkageData& data) -> const Matrix4d&
        {
            forward_pose_jacobian(*S, data);
            return data.joints[w->trunk_joint].global.g;
        };
        // trail=<file.csv>: write t, the trunk position and the four blade tips (FR, FL, RR, RL) in world
        // coordinates after every step (figures: foot and body paths).
        std::shared_ptr<std::ofstream> trail;
        std::array<int, 4> tip_joint{};
        if (const auto it = args.find("trail"); it != args.end())
        {
            trail = std::make_shared<std::ofstream>(it->second);
            *trail << "t,trunk_x,trunk_y,trunk_z";
            for (int i = 0; i < 4; ++i)
            {
                tip_joint[i] = S->rod_last_joint[a1.rod(std::string(legs[i]) + "_calf_soft")];
                for (const char* c : {"_x", "_y", "_z"}) *trail << ',' << legs[i] << "_tip" << c;
            }
            *trail << '\n';
        }
        sc->monitor = [w, trunk_pose, dt = sc->dt, trail, tip_joint](LinkageData& data) // called once per step
        {
            const Matrix4d& g = trunk_pose(data);
            if (trail)
            {
                *trail << (w->monitor_calls + 1) * dt << ',' << g(0, 3) << ',' << g(1, 3) << ',' << g(2, 3);
                for (const int j : tip_joint)
                {
                    const Matrix4d& gt = data.joints[j].global.g;
                    *trail << ',' << gt(0, 3) << ',' << gt(1, 3) << ',' << gt(2, 3);
                }
                *trail << '\n';
            }
            const double pitch = std::atan2(-g(2, 0), std::sqrt(g(2, 1) * g(2, 1) + g(2, 2) * g(2, 2)));
            const double roll = std::atan2(g(2, 1), g(2, 2));
            w->max_abs_pitch = std::max(w->max_abs_pitch, std::abs(pitch));
            if (++w->monitor_calls * dt > w->gp.T_cycle)
            {
                w->min_z = std::min(w->min_z, g(2, 3));
                w->max_z = std::max(w->max_z, g(2, 3));
            }
            w->max_abs_roll = std::max(w->max_abs_roll, std::abs(roll));
        };
        sc->report = [w, trunk_pose](std::ostream& os, LinkageData& data)
        {
            const Matrix4d& g = trunk_pose(data);
            const double yaw = std::atan2(g(1, 0), g(0, 0));
            const double pitch = std::atan2(-g(2, 0), std::sqrt(g(2, 1) * g(2, 1) + g(2, 2) * g(2, 2)));
            os << "  peak |pitch|=" << w->max_abs_pitch << " rad  peak |roll|=" << w->max_abs_roll << " rad\n"
               << "  trunk height range=[" << w->min_z << ", " << w->max_z << "] m (after the first cycle)\n"
               << "  final trunk pos=(" << g(0, 3) << "," << g(1, 3) << "," << g(2, 3)
               << ") yaw=" << yaw << " rad  pitch=" << pitch << " rad\n";
        };
        return sc;
    }
} // namespace sorosimpp
