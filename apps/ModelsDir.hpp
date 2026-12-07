#pragma once

#include <filesystem>

namespace sorosimpp
{
    // The models folder (robots/, worlds/, objects/): the environment variable SOROSIMPP_MODELS,
    // else ../share/sorosimpp/models or models next to the executable, else the source tree's.
    std::filesystem::path models_dir();
}
