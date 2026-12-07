#pragma once

#include "Options.hpp"

namespace sorosimpp
{
    // Builds a scene; when a robot package is missing, asks on the console to download it (or just
    // does, with the `fetch` setting).
    std::unique_ptr<Scene> build_scene_console(const SceneEntry& entry, SceneArgs args, bool visuals);

    // Builds a scene; throws MissingPackage when a robot package is missing.
    std::unique_ptr<Scene> build_scene(const SceneEntry& entry, const SceneArgs& args, bool visuals);

    // A run of scene.T seconds without a window; prints the timings. Process exit code.
    int run_headless(const Scene& scene);

    // A static solve from the initial pose with each method. Process exit code.
    int run_equilibrium(const Scene& scene);
}
