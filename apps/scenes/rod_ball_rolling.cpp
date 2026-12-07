// Rolling and spinning friction (models/worlds/rod_ball_rolling.world): a rigid
// ball rests on the floor; a free soft rod dropped off-centre onto it spins it
// and pushes it into a roll, then lands and rolls itself. With rolling/spin
// resistance (rigid NCP-ADMM with its rolling/spin cone) both come to rest.
// (`--set noroll`: both keep rolling).

#include "Scene.hpp"
#include "FloatingRechart.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    std::unique_ptr<Scene> build_rod_ball_rolling_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        load_scene(*sc, "rod_ball_rolling", args, visuals);
        sc->show_contacts = true;
        sc->samples_per_rod = 100;
        // The free bodies roll through many turns: re-chart their floating bases.
        auto chart = std::make_shared<FloatingRechart>(*sc->S);
        sc->rechart = [chart](double t, LinkageData& data) { return chart->apply(t, data); };
        sc->T = 5.0;
        sc->contact_arrow_scale = 0.5;
        return sc;
    }
} // namespace sorosimpp
