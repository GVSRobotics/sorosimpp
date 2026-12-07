#include "ModelsDir.hpp"

#include <cstdlib>
#include <string>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace fs = std::filesystem;

namespace sorosimpp
{
    namespace
    {
        // The folder of the running executable; empty when unknown.
        fs::path executable_dir()
        {
#ifdef _WIN32
            wchar_t path[4096];
            const DWORD n = GetModuleFileNameW(nullptr, path, 4096);
            return n > 0 && n < 4096 ? fs::path(std::wstring(path, n)).parent_path() : fs::path();
#elif defined(__APPLE__)
            char path[4096];
            uint32_t n = sizeof(path);
            return _NSGetExecutablePath(path, &n) == 0 ? fs::path(path).parent_path() : fs::path();
#else
            std::error_code ec;
            const fs::path path = fs::read_symlink("/proc/self/exe", ec);
            return ec ? fs::path() : path.parent_path();
#endif
        }
    }

    fs::path models_dir()
    {
        if (const char* env = std::getenv("SOROSIMPP_MODELS"); env && *env) return fs::path(env);
        if (const fs::path exe = executable_dir(); !exe.empty())
            for (const fs::path& dir : {exe / ".." / "share" / "sorosimpp" / "models", exe / "models"})
            {
                std::error_code ec;
                if (fs::is_directory(dir, ec)) return dir.lexically_normal();
            }
        return fs::path(ROOT_DIR) / "models";
    }
}
