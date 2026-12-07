// Two-section continuum arm (models/robots/continuum_arm): tendons 1 to 3 run through both
// sections to the tip, tendons 4 to 6 end at the first section. Each group is pulled in turn
// (u < 0 is tension), the second half a period behind the first, so the arm sweeps and curls.

#include "Scene.hpp"

#include <algorithm>
#include <cmath>

namespace sorosimpp
{
    std::unique_ptr<Scene> build_continuum_arm_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        const auto m = load_scene(*sc, "continuum_arm", args, visuals);
        sc->T = 12.0;

        const RobotInfo& arm = m->world.robot("arm");
        const std::vector<int> u = m->world.linkage.rods[static_cast<size_t>(arm.rod("section_1"))].input_indices; // tendons 1 to 6

        const double tension = arg_num(args, "tension", 60.0); // peak [N]
        const double period = arg_num(args, "period", 4.0);    // [s]
        sc->inputs = [u, tension, period](double t, GeneralizedData& g)
        {
            g.u.setZero();
            const double ramp = std::min(1.0, t);
            for (size_t i = 0; i < u.size(); ++i)
            {
                const size_t group = i / 3; // 0: to the tip, 1: to the first section
                const double phase = 2.0 * M_PI * (t / period - static_cast<double>(i % 3) / 3.0) - M_PI * static_cast<double>(group);
                g.u(u[i]) = -tension * ramp * 0.5 * (1.0 + std::sin(phase));
            }
        };
        return sc;
    }
} // namespace sorosimpp
