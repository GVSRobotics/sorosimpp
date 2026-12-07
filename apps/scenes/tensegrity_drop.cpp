// Soft-strut tensegrity prism dropped on a floor (models/robots/tensegrity_prism/tensegrity_prism.urdf):
// three elastic struts, each on its own floating joint, held together only by
// nine straight-line cables between their ends (robot-level cables, each acting
// on two struts). Every cable is an elastic, tension-only spring with 2 %
// prestrain (StraightActuator::stiffness), its stiffness in the integrator's
// implicit matrix like the struts' own. The three diagonal cables also take a
// tension input: pulled together (default) or in turn (wave=1), the prism
// twists and squats.
// It is dropped tilted onto a floor; the diagonals start pulling once it has landed.

#include "Scene.hpp"
#include "FloatingRechart.hpp"

#include <algorithm>
#include <cmath>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_tensegrity_drop_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        auto model = load_scene(*sc, "tensegrity_drop", args, visuals);
        sc->T = 12.0;

        const RobotInfo& robot = model->world.robot("prism");
        std::vector<int> diagonals; // inputs of the actuated (diagonal) cables, in order
        for (const auto& cable : robot.straight_actuators)
            if (cable.u >= 0) diagonals.push_back(cable.u);

        const double tension = arg_num(args, "tension", 3.0);  // peak added tension [N]
        const double period = arg_num(args, "period", 4.0);    // [s]
        const double wave = arg_num(args, "wave", 0.0);        // 1: the diagonals pull in turn
        const double t0 = arg_num(args, "start", 1.5);       // actuation start [s]
        sc->inputs = [diagonals, tension, period, wave, t0](double t, GeneralizedData& gen)
        {
            gen.u.setZero();
            const double s = t - t0;
            if (s <= 0.0) return;
            const double ramp = std::min(1.0, s);
            for (size_t i = 0; i < diagonals.size(); ++i)
            {
                const double ph = 2.0 * M_PI * (s / period - wave * static_cast<double>(i) / diagonals.size());
                gen.u(diagonals[i]) = -tension * ramp * 0.5 * (1.0 - std::cos(ph)); // u < 0 pulls
            }
        };

        std::vector<int> float_q; // first coordinate of each strut's floating joint (rotation part)
        for (int i = 0; i < 3; ++i) float_q.push_back(robot.joint("float_" + std::to_string(i)).q);

        // A strut spins freely about its own axis (its cables attach on the axis and its axial
        // inertia is tiny): re-chart before its floating joint's coordinates reach 2 pi.
        auto chart = std::make_shared<FloatingRechart>(*sc->S, 3.5);
        sc->rechart = [chart](double t, LinkageData& data) { return chart->apply(t, data); };
        sc->report = [float_q](std::ostream& os, LinkageData& data)
        {
            os << "strut rotation angles |q_rot| [rad]:";
            for (int q0 : float_q) os << ' ' << data.q.segment<3>(q0).norm();
            os << "\ncable lengths [m]:";
            for (int a = 0; a < data.straight.length.size(); ++a) os << ' ' << data.straight.length(a);
            os << '\n';
        };
        return sc;
    }
} // namespace sorosimpp
