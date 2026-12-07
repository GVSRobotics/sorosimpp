#include "sorosimpp/viz/HurdfVisuals.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <stdexcept>

using namespace std;

namespace sorosimpp
{
using namespace Eigen;

namespace
{
    void require(bool condition, const std::string& message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    // URDF cylinders are centered on their local origin, length along +Z.
    TriangleMesh cylinder_mesh(double radius, double length)
    {
        require(std::isfinite(radius) && radius > 0.0
                    && std::isfinite(length) && length > 0.0,
                "Cylinder radius and length must be finite and positive");
        constexpr int sides = 48;
        TriangleMesh mesh;
        for (int end = 0; end < 2; ++end)
            for (int i = 0; i < sides; ++i)
            {
                const double angle = 2.0 * std::acos(-1.0) * i / sides;
                mesh.vertices.emplace_back(static_cast<float>(radius * std::cos(angle)),
                                           static_cast<float>(radius * std::sin(angle)),
                                           static_cast<float>((end - 0.5) * length));
            }
        mesh.vertices.emplace_back(0.0f, 0.0f, static_cast<float>(-0.5 * length));
        mesh.vertices.emplace_back(0.0f, 0.0f, static_cast<float>(0.5 * length));
        for (int i = 0; i < sides; ++i)
        {
            const int next = (i + 1) % sides;
            mesh.triangles.push_back({i, next, sides + next});
            mesh.triangles.push_back({i, sides + next, sides + i});
            mesh.triangles.push_back({2 * sides, next, i});
            mesh.triangles.push_back({2 * sides + 1, sides + i, sides + next});
        }
        return mesh;
    }

    // Centered box with side lengths `size`.
    TriangleMesh box_mesh(const Vector3d& size)
    {
        TriangleMesh mesh;
        for (int i = 0; i < 8; ++i)
            mesh.vertices.emplace_back(static_cast<float>(((i & 1) ? 0.5 : -0.5) * size.x()),
                                       static_cast<float>(((i & 2) ? 0.5 : -0.5) * size.y()),
                                       static_cast<float>(((i & 4) ? 0.5 : -0.5) * size.z()));
        mesh.triangles = {{0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6},  // -z, +z
                          {0, 1, 5}, {0, 5, 4}, {2, 6, 7}, {2, 7, 3},  // -y, +y
                          {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5}}; // -x, +x
        return mesh;
    }

    // UV sphere centered on its origin.
    TriangleMesh sphere_mesh(double radius)
    {
        constexpr int rings = 16, sides = 32;
        const double pi = std::acos(-1.0);
        TriangleMesh mesh;
        mesh.vertices.emplace_back(0.0f, 0.0f, static_cast<float>(-radius));
        for (int r = 1; r < rings; ++r)
        {
            const double polar = pi * r / rings;
            for (int i = 0; i < sides; ++i)
            {
                const double angle = 2.0 * pi * i / sides;
                mesh.vertices.emplace_back(static_cast<float>(radius * std::sin(polar) * std::cos(angle)),
                                           static_cast<float>(radius * std::sin(polar) * std::sin(angle)),
                                           static_cast<float>(-radius * std::cos(polar)));
            }
        }
        const int top = static_cast<int>(mesh.vertices.size());
        mesh.vertices.emplace_back(0.0f, 0.0f, static_cast<float>(radius));
        auto at = [](int r, int i) { return 1 + (r - 1) * sides + (i % sides); };
        for (int i = 0; i < sides; ++i)
        {
            mesh.triangles.push_back({0, at(1, i + 1), at(1, i)});
            mesh.triangles.push_back({top, at(rings - 1, i), at(rings - 1, i + 1)});
            for (int r = 1; r + 1 < rings; ++r)
            {
                mesh.triangles.push_back({at(r, i), at(r, i + 1), at(r + 1, i + 1)});
                mesh.triangles.push_back({at(r, i), at(r + 1, i + 1), at(r + 1, i)});
            }
        }
        return mesh;
    }

    // Resolved mesh path; empty when missing and skip_missing (else throws).
    std::filesystem::path mesh_path(const std::string& uri,
                                   const std::filesystem::path& hurdf_path,
                                   const PackageDirs& package_dirs,
                                   bool skip_missing)
    {
        const auto path = resolve_resource(uri, hurdf_path.parent_path(), package_dirs);
        if (skip_missing && path.empty())
            return {};
        require(!path.empty(), "Visual mesh not found: " + uri
                + ". Add the directory containing the URDF's mesh package to package_dirs.");
        return std::filesystem::weakly_canonical(path);
    }

    // The mesh of one spec, loaded once per distinct asset; nullptr when a
    // missing mesh is skipped.
    const TriangleMesh* spec_mesh(const HurdfVisualSpec& spec, const std::string& source_path,
                                 const PackageDirs& package_dirs, bool skip_missing,
                                 HurdfVisuals& result)
    {
        using Kind = HurdfVisualSpec::Kind;
        HurdfVisuals::Key key;
        switch (spec.kind)
        {
            case Kind::Mesh:
            {
                const auto path = mesh_path(spec.mesh, source_path, package_dirs, skip_missing);
                if (path.empty()) return nullptr;
                key = {path.string(), spec.scale.x(), spec.scale.y(), spec.scale.z()};
                auto [asset, inserted] = result.assets.try_emplace(key);
                if (inserted)
                {
                    asset->second = load_mesh_file(path.string(), /*grid_res=*/0);
                    require(!asset->second.vertices.empty() && !asset->second.triangles.empty(),
                            "Empty visual mesh: " + path.string());
                    for (auto& vertex : asset->second.vertices)
                        vertex = vertex.cwiseProduct(spec.scale.cast<float>()).eval();
                    if (spec.scale.prod() < 0.0)
                        for (auto& triangle : asset->second.triangles)
                            std::swap(triangle[1], triangle[2]);
                }
                return &asset->second;
            }
            case Kind::Cylinder: key = {"hurdf:cylinder", spec.radius, spec.length, 0.0}; break;
            case Kind::Box:      key = {"hurdf:box", spec.size.x(), spec.size.y(), spec.size.z()}; break;
            case Kind::Sphere:   key = {"hurdf:sphere", spec.radius, 0.0, 0.0}; break;
        }
        auto [asset, inserted] = result.assets.try_emplace(key);
        if (inserted)
            asset->second = spec.kind == Kind::Cylinder ? cylinder_mesh(spec.radius, spec.length)
                          : spec.kind == Kind::Box      ? box_mesh(spec.size)
                                                        : sphere_mesh(spec.radius);
        return &asset->second;
    }

    // One single-material part of a multi-material mesh (vertices compacted), cached in result.assets.
    const TriangleMesh* material_part(const TriangleMesh& mesh, int material, HurdfVisuals& result)
    {
        const HurdfVisuals::Key key{"material-part:" + std::to_string(reinterpret_cast<std::uintptr_t>(&mesh)),
                                    static_cast<double>(material), 0.0, 0.0};
        auto [asset, inserted] = result.assets.try_emplace(key);
        if (inserted)
        {
            std::vector<int> remap(mesh.vertices.size(), -1);
            TriangleMesh& part = asset->second;
            for (size_t t = 0; t < mesh.triangles.size(); ++t)
            {
                if (mesh.triangle_material[t] != material) continue;
                std::array<int, 3> tri;
                for (int c = 0; c < 3; ++c)
                {
                    int& v = remap[mesh.triangles[t][c]];
                    if (v < 0)
                    {
                        v = static_cast<int>(part.vertices.size());
                        part.vertices.push_back(mesh.vertices[mesh.triangles[t][c]]);
                    }
                    tri[c] = v;
                }
                part.triangles.push_back(tri);
            }
        }
        return &asset->second;
    }

    void add_robot_visuals(const RobotInfo& model, const PackageDirs& package_dirs,
                         bool skip_missing, HurdfVisuals& result)
    {
        for (const HurdfVisualSpec& spec : model.visuals)
            if (const TriangleMesh* mesh = spec_mesh(spec, model.path, package_dirs, skip_missing, result))
            {
                // Retain the original visual frame across folded fixed chains.
                const int rod = model.link_rods.at(spec.link);
                const Matrix4d frame = model.link_offsets.at(spec.link) * spec.origin;
                const bool own_colors = model.mesh_colors && !spec.has_color && !mesh->material_colors.empty()
                                       && mesh->triangle_material.size() == mesh->triangles.size();
                if (!own_colors)
                {
                    result.instances.push_back({rod, 1.0, frame, mesh, spec.color});
                    continue;
                }
                // <mesh_colors>: one instance per material, in the mesh file's colours.
                for (int k = 0; k < static_cast<int>(mesh->material_colors.size()); ++k)
                {
                    const TriangleMesh* part = material_part(*mesh, k, result);
                    if (part->triangles.empty()) continue;
                    const auto& c = mesh->material_colors[k];
                    result.instances.push_back({rod, 1.0, frame, part, {c[0], c[1], c[2]}});
                }
            }

        // Spacer disks: cylinders (axis along the rod's x) at their abscissa on the soft rod.
        Matrix4d z_to_X = Matrix4d::Identity();
        z_to_X.topLeftCorner<3, 3>() << 0, 0, 1, 0, 1, 0, -1, 0, 0; // +90 deg about y: z -> x
        for (const HurdfSpacerDisks& disks : model.spacer_disks)
            for (size_t i = 0; i < disks.X.size(); ++i)
            {
                const HurdfVisuals::Key key{"hurdf:cylinder", disks.outer_radius[i], disks.thickness, 0.0};
                auto [asset, inserted] = result.assets.try_emplace(key);
                if (inserted) asset->second = cylinder_mesh(disks.outer_radius[i], disks.thickness);
                result.instances.push_back({disks.rod, std::min(1.0, disks.X[i] / disks.length), z_to_X,
                                            &asset->second, disks.color});
            }
    }
} // namespace

    HurdfVisuals load_hurdf_visuals(const RobotInfo& model, const PackageDirs& package_dirs,
                                  bool skip_missing_meshes)
    {
        HurdfVisuals result;
        add_robot_visuals(model, package_dirs, skip_missing_meshes, result);
        require(skip_missing_meshes || !result.instances.empty(), "No visuals found in " + model.path);
        return result;
    }

    HurdfVisuals load_world_visuals(const LoadedWorld& world, const PackageDirs& package_dirs,
                                  bool skip_missing_meshes)
    {
        HurdfVisuals result;
        for (const RobotInfo& robot : world.robots)
            add_robot_visuals(robot, package_dirs, skip_missing_meshes, result);
        for (const HurdfVisualSpec& spec : world.visuals)
            if (const TriangleMesh* mesh = spec_mesh(spec, world.path, package_dirs, skip_missing_meshes, result))
                result.instances.push_back({-1, 1.0, spec.origin, mesh, spec.color});
        return result;
    }
} // namespace sorosimpp
