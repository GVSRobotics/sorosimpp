// Soft cantilever on a cylinder (models/worlds/cantilever_on_cylinder.world): a
// clamped beam released onto a horizontal cylinder under 2/5 of its span, the
// cylinder's axis turned 45 degrees about gravity, mu = 0.5 (rigid NCP-ADMM).

#include "Scene.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_cantilever_on_cylinder_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        load_scene(*sc, "cantilever_on_cylinder", args, visuals);
        sc->show_contacts = true;
        sc->samples_per_rod = 100;
        sc->floor = false;
        sc->T = 5.0;
        sc->contact_arrow_scale = 0.2;
        return sc;
    }
} // namespace sorosimpp
