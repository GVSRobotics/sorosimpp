// Three independent soft rods released together from staggered heights, so
// they reach the ground at different times (models/worlds/three_rod_drop.world).
// Full contact: rod-vs-plane and rod-vs-rod.

#include "Scene.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_three_rod_drop_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        load_scene(*sc, "three_rod_drop", args, visuals); // spawn poses are in the world file
        sc->T = 10.0;

        return sc;
    }
} // namespace sorosimpp
