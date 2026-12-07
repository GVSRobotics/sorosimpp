// Hybrid parallel robot of Mathew et al. 2025 (IJRR, Sec. 6.1.1;
// models/robots/parallel_platform/parallel_platform.urdf): three soft pillars carry a rigid
// triangular platform through spherical joints; two pillars close onto the
// ground through revolute loop closures. No input: it moves under gravity. No contact.

#include "Scene.hpp"

namespace sorosimpp
{
    std::unique_ptr<Scene> build_parallel_platform_scene(const SceneArgs& args, bool visuals)
    {
        auto sc = std::make_unique<Scene>();
        load_scene(*sc, "parallel_platform", args, visuals);
        sc->T = 10.0;
        return sc;
    }
} // namespace sorosimpp
