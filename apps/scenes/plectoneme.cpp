// Twisted rod -> plectoneme: a soft rod clamped at the wall, its tip welded to
// a chuck on two commanded joints. Phase 1 twists the chuck `turns` turns about
// the rod axis with the ends a rod length apart; phase 2 slides the chuck
// toward the wall until the ends are `gap` apart; then it holds. The stored
// twist converts into writhe: the rod buckles into a loop that winds into a
// plectoneme, kept apart by self-contact. Smooth ramps (zero rate at both
// ends): r(tau) = tau - sin(2 pi tau) / (2 pi).
//
// Default (models/worlds/plectoneme.world): a 0.5 m rod, frictionless
// self-contact, rigid NCP-ADMM. `friction` (plectoneme_friction.world): a 1 m
// rod with mu = 0.3, ICF.
//
// Settings (--set): friction
//                  turns=<n> (4)  gap=<m> (0.05; friction: 0.1)
//                  t_twist=<s> (2; friction: 3)  t_approach=<s> (3; friction: 5)
//                  t_hold=<s> (3)

#include "Scene.hpp"

#include <algorithm>
#include <cmath>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_plectoneme_scene(const SceneArgs& args, bool visuals)
    {
        const bool friction = arg_flag(args, "friction");
        const double L = friction ? 1.0 : 0.5;
        const double turns = arg_num(args, "turns", 4.0), gap = arg_num(args, "gap", friction ? 0.1 : 0.05);
        const double T1 = arg_num(args, "t_twist", friction ? 3.0 : 2.0);
        const double T2 = T1 + arg_num(args, "t_approach", friction ? 5.0 : 3.0);

        auto sc = std::make_unique<Scene>();
        const auto m = load_scene(*sc, friction ? "plectoneme_friction" : "plectoneme", args, visuals);
        if (friction)
        {
            sc->show_contacts = true;
            sc->samples_per_rod = 120;
        }
        else
        {
            sc->show_contacts = true;
            sc->samples_per_rod = 100;
        }
        sc->name = "plectoneme";
        sc->T = T2 + arg_num(args, "t_hold", 3.0);
        sc->floor = false;
        sc->contact_arrow_scale = 0.5;

        const auto& robot = m->world.robot("rod");
        const int slide = robot.joint("slide").q, twist = robot.joint("twist").q;
        const double angle = 2 * M_PI * turns, travel = -(L - gap);
        auto ramp = [](double tau) { tau = std::clamp(tau, 0.0, 1.0); return tau - std::sin(2 * M_PI * tau) / (2 * M_PI); };
        auto rate = [](double tau) { return (tau <= 0.0 || tau >= 1.0) ? 0.0 : 1.0 - std::cos(2 * M_PI * tau); };
        sc->q_cmd = [=](double t, VectorXd& q)
        {
            q(twist) = angle * ramp(t / T1);
            q(slide) = travel * ramp((t - T1) / (T2 - T1));
        };
        sc->inputs = [=](double t, GeneralizedData& g)
        {
            g.qd(twist) = angle * rate(t / T1) / T1;
            g.qd(slide) = travel * rate((t - T1) / (T2 - T1)) / (T2 - T1);
        };
        return sc;
    }
} // namespace sorosimpp
