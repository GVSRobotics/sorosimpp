// Tendon-driven continuum rod with backbone spacer disks
// (models/robots/spacer_disk_rod/spacer_disk_rod.urdf): three straight-line
// tendons at 120 deg through seven disks along a hanging 0.3 m backbone. The
// tendons are pulled in turn (u < 0 is tension), so the tip circles; the
// cables are drawn as straight segments kinked at the disks. No contact.

#include "Scene.hpp"

#include <algorithm>
#include <cmath>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_spacer_disk_rod_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        auto world = load_scene(*sc, "spacer_disk_rod", args, visuals); // disks: the URDF's <spacer_disks>
        sc->T = 12.0;

        const RobotInfo& robot = world->world.robot("rod");
        const int rod = robot.rod("backbone");

        // Tension in turn on the three tendons (u < 0 pulls), ramped in over 1 s.
        const double T0 = arg_num(args, "tension", 0.4);       // N
        const double period = arg_num(args, "period", 4.0);    // s
        std::vector<int> inputs;
        for (const auto& cable : robot.straight_actuators) inputs.push_back(cable.u);
        sc->inputs = [inputs, T0, period](double t, GeneralizedData& gen)
        {
            gen.u.setZero();
            const double ramp = std::min(1.0, t);
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                const double phase = 2.0 * M_PI * (t / period - static_cast<double>(i) / inputs.size());
                gen.u(inputs[i]) = -T0 * ramp * std::max(0.0, std::sin(phase));
            }
        };

        const int tip_joint = world->world.linkage.rod_last_joint[static_cast<size_t>(rod)];
        sc->report = [tip_joint](std::ostream& os, LinkageData& data)
        {
            os << "tip position [m]: " << data.joints[static_cast<size_t>(tip_joint)].global.g.topRightCorner<3, 1>().transpose() << '\n';
            os << "tendon lengths [m]:";
            for (int a = 0; a < data.straight.length.size(); ++a) os << ' ' << data.straight.length(a);
            os << '\n';
        };
        return sc;
    }
} // namespace sorosimpp
