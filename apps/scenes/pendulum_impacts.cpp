// Soft pendulum impacts (models/worlds/pendulum_impacts.world): two planar FEM
// pendulums one diameter apart; the left one is released from 90 degrees and
// they hit each other repeatedly, frictionless and fully elastic (rigid
// NCP-ADMM, restitution 1).

#include "Scene.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_pendulum_impacts_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        auto m = load_scene(*sc, "pendulum_impacts", args, visuals);
        sc->show_contacts = true;
        sc->samples_per_rod = 100;
        sc->q0(m->world.robot("left").joint("hinge").q) = M_PI / 2.0;
        sc->floor = false;
        sc->T = 5.0;
        sc->contact_arrow_scale = 0.6;
        return sc;
    }
} // namespace sorosimpp
