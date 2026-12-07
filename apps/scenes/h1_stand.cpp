// Unitree H1 humanoid (models/worlds/h1_stand.world: its public URDF, loaded
// unmodified, on a floor). Every joint is motion-controlled; the pelvis is
// a passive 6-dof body carried by the feet. After 1 s standing in its default
// pose it squats slowly (knee bend with equal hip and ankle pitch, so the
// torso stays upright over the feet) while swinging its arms.
//
// The H1 package is not in the repository: on first use the scene offers to
// download it into the user asset cache (see parsing/PackageMap.hpp).
//
// Settings (--set): depth=<rad> squat knee bend (default 0.6)
#include "Scene.hpp"

#include <array>
#include <cmath>

#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        struct H1Motion
        {
            double depth = 0.6;   // knee bend at the bottom of the squat [rad]
            double period = 4.0;  // squat and arm-swing period [s]
            double start = 1.0;   // standing time before moving [s]
            std::array<int, 2> hip, knee, ankle, shoulder; // q index, left and right

            // Command (q, qd) of the moving joints at time t; s = squat phase in [0, 1].
            void command(double t, VectorXd* q, VectorXd* qd) const
            {
                const double w = 2.0 * M_PI / period, tau = std::max(0.0, t - start);
                const double s = 0.5 * (1.0 - std::cos(w * tau)), sd = t > start ? 0.5 * w * std::sin(w * tau) : 0.0;
                const double swing = 0.4 * std::sin(w * tau), swingd = t > start ? 0.4 * w * std::cos(w * tau) : 0.0;
                for (int side = 0; side < 2; ++side)
                {
                    // Default stance (hip -0.1, knee 0.3, ankle -0.2), then the squat.
                    const double arm = side == 0 ? swing : -swing, armd = side == 0 ? swingd : -swingd;
                    if (q)
                    {
                        (*q)(hip[side]) = -0.1 - 0.5 * depth * s;
                        (*q)(knee[side]) = 0.3 + depth * s;
                        (*q)(ankle[side]) = -0.2 - 0.5 * depth * s;
                        (*q)(shoulder[side]) = arm;
                    }
                    if (qd)
                    {
                        (*qd)(hip[side]) = -0.5 * depth * sd;
                        (*qd)(knee[side]) = depth * sd;
                        (*qd)(ankle[side]) = -0.5 * depth * sd;
                        (*qd)(shoulder[side]) = armd;
                    }
                }
            }
        };
    } // namespace

    std::unique_ptr<Scene> build_h1_stand_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        const auto m = load_scene(*sc, "h1_stand", args, visuals);
        const RobotInfo& h1 = m->world.robot("h1");
        auto motion = std::make_shared<H1Motion>();
        motion->depth = arg_num(args, "depth", motion->depth);
        const std::array<const char*, 2> sides = {"left_", "right_"};
        for (int side = 0; side < 2; ++side)
        {
            const std::string p = sides[side];
            motion->hip[side] = h1.joint(p + "hip_pitch_joint").q;
            motion->knee[side] = h1.joint(p + "knee_joint").q;
            motion->ankle[side] = h1.joint(p + "ankle_joint").q;
            motion->shoulder[side] = h1.joint(p + "shoulder_pitch_joint").q;
        }
        motion->command(0.0, &sc->q0, nullptr);
        sc->T = 9.0;

        // Position-primary: q_cmd gives the exact joint angles; qd is the initial guess.
        sc->q_cmd = [motion](double t, VectorXd& q) { motion->command(t, &q, nullptr); };
        sc->inputs = [motion](double t, GeneralizedData& g)
        {
            g.u.setZero();
            g.qd.setZero();
            motion->command(t, nullptr, &g.qd);
        };

        // headless: pelvis height range and peak tilt (it should stay upright).
        auto stats = std::make_shared<std::array<double, 3>>(std::array<double, 3>{1e9, -1e9, 0.0});
        const Linkage* S = &m->world.linkage;
        const int pelvis = S->rod_last_joint[h1.rod("pelvis")];
        sc->monitor = [stats, S, pelvis](LinkageData& data)
        {
            forward_pose_jacobian(*S, data);
            const Matrix4d& g = data.joints[pelvis].global.g;
            (*stats)[0] = std::min((*stats)[0], g(2, 3));
            (*stats)[1] = std::max((*stats)[1], g(2, 3));
            (*stats)[2] = std::max((*stats)[2], std::acos(std::clamp(g(2, 2), -1.0, 1.0)));
        };
        sc->report = [stats](std::ostream& os, LinkageData&)
        {
            os << "  pelvis height " << (*stats)[0] << " .. " << (*stats)[1] << " m, peak tilt " << (*stats)[2]
               << " rad\n";
        };
        return sc;
    }
} // namespace sorosimpp
