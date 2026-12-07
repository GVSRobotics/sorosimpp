#pragma once

// Finding the files that robot and world files name. A package://<package>/<path>
// URI resolves against a list of package directories (the scenes use the
// repository's models/robots, then the per-user asset cache). Packages not
// kept in the repository are listed in a package list file
// (models/robots/packages.xml: name, repository, folder, license) and
// downloaded on first use into the cache.

#include <filesystem>
#include <string>
#include <vector>

namespace sorosimpp
{
    // A resource URI: package://<package>/<path>, file://<absolute path>, or a
    // path relative to `base`, the folder of the file that names it. Empty when
    // the file does not exist. A package is looked for in package_dirs, then in
    // `base` and the folders above it: a folder of the package's name in one of
    // them, or one of them whose package.xml has that name.
    std::filesystem::path resolve_resource(const std::string& uri, const std::filesystem::path& base,
                                          const std::vector<std::filesystem::path>& package_dirs);

    // One <package> of a package list.
    struct RobotPackage
    {
        std::string name;       // the package:// name (and the cache folder)
        std::string title;      // shown when asking to download
        std::string repository; // git repository holding the package
        std::string path;       // the package's folder inside that repository
        std::string license, size;
    };

    // Reads a package list file (<packages><package name=".." .../></packages>).
    std::vector<RobotPackage> load_robot_packages(const std::filesystem::path& file);

    // The entry named `name`; throws when the list has none.
    const RobotPackage& find_robot_package(const std::vector<RobotPackage>& packages, const std::string& name);

    // Per-user asset cache: %LOCALAPPDATA%/sorosimpp/assets on Windows,
    // $XDG_CACHE_HOME or ~/.cache/sorosimpp/assets elsewhere. Its
    // subdirectories are package roots.
    std::filesystem::path asset_cache_dir();

    // Whether the package is already in the cache.
    bool has_robot_package(const RobotPackage& package);

    // The cache directory holding the package (asset_cache_dir()), fetching it
    // first when missing and `download` is set (a sparse git clone, so git
    // must be installed). Throws when it is missing and not downloaded,
    // naming how to get it.
    std::filesystem::path robot_package(const RobotPackage& package, bool download);

} // namespace sorosimpp
