// sorosimulate: the interactive viewer. Opens a built-in scene, a robot file or a world file, steps
// its physics in step with the wall clock and draws it; --headless runs it without a window.
//
//   sorosimulate                     the first scene
//   sorosimulate a1_trot             a scene by name (--list shows them)
//   sorosimulate my_robot.urdf       a robot file, or a .world file
//   sorosimulate --help              every option
//
// apps/sorosimulate: Options (command line), SceneRunner (state and stepping), App and Panels (the
// window), Headless, ViewOptions (view settings, camera motion), Pacer (run speed), PullSpring.
// apps/scenes: the scenes and how their files are loaded.

#include <iostream>

#include "sorosimulate/App.hpp"
#include "sorosimulate/Headless.hpp"
#include "sorosimulate/Options.hpp"

using namespace sorosimpp;

int main(int argc, char** argv)
{
    try
    {
        Options options;
        switch (parse_options(argc, argv, options))
        {
        case Command::Exit: return 0;
        case Command::Headless: return run_headless(*build_scene_console(options.scene, options.args, /*visuals=*/false));
        case Command::Equilibrium: return run_equilibrium(*build_scene_console(options.scene, options.args, /*visuals=*/false));
        case Command::Run: break;
        }
        return App(options).run();
    }
    catch (const std::exception& e)
    {
        std::cerr << "sorosimulate: " << e.what() << "\n";
        return 1;
    }
}
