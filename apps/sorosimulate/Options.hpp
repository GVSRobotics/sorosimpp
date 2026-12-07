#pragma once

// The command line of sorosimulate.

#include <string>

#include "scenes/Scene.hpp"

namespace sorosimpp
{
    struct Options
    {
        SceneEntry scene;  // what to open
        SceneArgs  args;   // every setting, by key
    };

    // What main() does after parsing.
    enum class Command { Run, Headless, Equilibrium, Exit };

    // Parses the command line; help and lists are printed here (Command::Exit). Throws
    // std::invalid_argument, with the reason, for an unknown option or a bad value. An unknown
    // scene gives a warning and the default scene.
    Command parse_options(int argc, char** argv, Options& options);
}
