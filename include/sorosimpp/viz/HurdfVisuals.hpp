#pragma once

// Visuals of a HURDF robot or world (parsing/HurdfLoader) for the viewer: meshes,
// boxes, cylinders and spheres. Needs the Assimp-backed mesh loader: link
// sorosimpp_hurdf_visuals.

#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "sorosimpp/viz/VisualTypes.hpp"

#include <filesystem>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace sorosimpp
{
    // Owns the meshes referenced by instances; keep alive while rendering.
    // Map nodes keep mesh addresses stable when assets are added or moved.
    struct HurdfVisuals
    {
        using Key = std::tuple<std::string, double, double, double>;
        std::map<Key, TriangleMesh> assets;
        std::vector<VisualMeshInstance> instances;

        HurdfVisuals() = default;
        HurdfVisuals(const HurdfVisuals&) = delete;
        HurdfVisuals& operator=(const HurdfVisuals&) = delete;
        HurdfVisuals(HurdfVisuals&&) = default;
        HurdfVisuals& operator=(HurdfVisuals&&) = default;
    };

    using PackageDirs = std::vector<std::filesystem::path>;

    // Loads the visuals of model.visuals (recorded by load_robot). package_dirs
    // are searched in order for the packages of package:// mesh URIs;
    // relative URIs resolve against model.path. A missing mesh file throws, or
    // with skip_missing_meshes is left out (primitives still load).
    HurdfVisuals load_hurdf_visuals(const RobotInfo& model,
                                  const PackageDirs& package_dirs,
                                  bool skip_missing_meshes = false);

    // Every robot's visuals plus the world-fixed environment visuals.
    HurdfVisuals load_world_visuals(const LoadedWorld& world,
                                  const PackageDirs& package_dirs,
                                  bool skip_missing_meshes = false);

} // namespace sorosimpp
