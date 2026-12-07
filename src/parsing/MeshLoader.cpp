#include "sorosimpp/parsing/MeshLoader.hpp"

#include <assimp/Importer.hpp>
#include <assimp/config.h>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <vector>
#include <string>
#include <iterator>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <cctype>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // Simple vertex-clustering decimation: bin vertices into a
        // grid_res^3 grid over the mesh's own bounding box, replace every
        // vertex with the average position of its cell, then drop any
        // triangle degenerate after that remap (two or more corners landed
        // in the same cell). Crude compared to a proper edge-collapse /
        // quadric-error decimator, but cheap, dependency-free, and keeps
        // the overall silhouette -- which is all a canvas-2D physics-viewer
        // render needs.
        TriangleMesh decimate(const TriangleMesh& in, int grid_res)
        {
            if (in.vertices.empty() || grid_res <= 0)
                return in;

            Eigen::Vector3f lo = in.vertices.front();
            Eigen::Vector3f hi = in.vertices.front();
            for (const auto& v : in.vertices)
            {
                lo = lo.cwiseMin(v);
                hi = hi.cwiseMax(v);
            }
            const Eigen::Vector3f size = (hi - lo).cwiseMax(1e-9f);

            using Cell = std::array<int, 3>;
            const auto cell_of = [&](const Eigen::Vector3f& v) -> Cell
            {
                const Eigen::Vector3f t = (v - lo).cwiseQuotient(size) * static_cast<float>(grid_res);
                const auto clamp = [&](float x)
                { return std::min(grid_res - 1, std::max(0, static_cast<int>(x))); };
                return {clamp(t.x()), clamp(t.y()), clamp(t.z())};
            };

            // Pass 1: accumulate each occupied cell's vertex sum/count.
            std::map<Cell, std::pair<Eigen::Vector3f, int>> cells;
            for (const auto& v : in.vertices)
            {
                // Eigen's default constructor leaves coefficients uninitialized.
                auto& e = cells.try_emplace(cell_of(v), Eigen::Vector3f::Zero(), 0).first->second;
                e.first += v;
                e.second += 1;
            }

            // Assign each occupied cell an output vertex index + averaged position.
            std::map<Cell, int> cell_index;
            TriangleMesh out;
            out.vertices.reserve(cells.size());
            for (const auto& [cell, sum] : cells)
            {
                cell_index[cell] = static_cast<int>(out.vertices.size());
                out.vertices.push_back(sum.first / static_cast<float>(sum.second));
            }

            // Pass 2: remap triangles, dropping any collapsed to degenerate.
            out.triangles.reserve(in.triangles.size());
            out.material_colors = in.material_colors;
            const bool materials = in.triangle_material.size() == in.triangles.size();
            for (size_t i = 0; i < in.triangles.size(); ++i)
            {
                const auto& t = in.triangles[i];
                const int a = cell_index[cell_of(in.vertices[t[0]])];
                const int b = cell_index[cell_of(in.vertices[t[1]])];
                const int c = cell_index[cell_of(in.vertices[t[2]])];
                if (a == b || b == c || a == c)
                    continue;
                out.triangles.push_back({a, b, c});
                if (materials) out.triangle_material.push_back(in.triangle_material[i]);
            }
            return out;
        }
    } // namespace

    namespace
    {
        // A binary STL with Materialise per-face colours ("COLOR=r g b a" in the
        // header = the default colour; each face's 16-bit attribute: bit 15 clear =
        // its own colour, 5 bits each, red in bits 0-4, green 5-9, blue 10-14).
        // Assimp imports these files with one material (it drops the face colours),
        // so read them here: one colour group per distinct colour. False if `path`
        // is not such a file (the caller falls back to Assimp).
        bool load_colored_stl(const std::string& path, TriangleMesh& out)
        {
            std::string ext = path.size() >= 4 ? path.substr(path.size() - 4) : "";
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
            if (ext != ".stl") return false;
            std::ifstream in(path, std::ios::binary);
            if (!in) return false;
            std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (bytes.size() < 84) return false;
            const std::string header(bytes.data(), 80);
            const size_t tag = header.find("COLOR=");
            std::uint32_t n = 0;
            std::memcpy(&n, bytes.data() + 80, 4);
            if (tag == std::string::npos || tag + 10 > 80 || bytes.size() != 84 + 50ull * n) return false;
            const std::array<float, 3> fallback{static_cast<unsigned char>(header[tag + 6]) / 255.0f,
                                                static_cast<unsigned char>(header[tag + 7]) / 255.0f,
                                                static_cast<unsigned char>(header[tag + 8]) / 255.0f};
            std::map<std::array<int, 3>, int> group;
            out.vertices.reserve(3 * n);
            out.triangles.reserve(n);
            out.triangle_material.reserve(n);
            for (std::uint32_t f = 0; f < n; ++f)
            {
                const char* rec = bytes.data() + 84 + 50ull * f;
                float v[9];
                std::memcpy(v, rec + 12, sizeof v);
                std::uint16_t attr = 0;
                std::memcpy(&attr, rec + 48, 2);
                const int base = static_cast<int>(out.vertices.size());
                for (int k = 0; k < 3; ++k) out.vertices.emplace_back(v[3 * k], v[3 * k + 1], v[3 * k + 2]);
                out.triangles.push_back({base, base + 1, base + 2});
                std::array<int, 3> key;
                if (attr & 0x8000) // no face colour: the header default
                    key = {static_cast<int>(std::lround(fallback[0] * 31)), static_cast<int>(std::lround(fallback[1] * 31)),
                           static_cast<int>(std::lround(fallback[2] * 31))};
                else
                    key = {attr & 31, (attr >> 5) & 31, (attr >> 10) & 31};
                auto [it, inserted] = group.try_emplace(key, static_cast<int>(out.material_colors.size()));
                if (inserted) out.material_colors.push_back({key[0] / 31.0f, key[1] / 31.0f, key[2] / 31.0f});
                out.triangle_material.push_back(it->second);
            }
            return true;
        }
    } // namespace

    TriangleMesh load_mesh_file(const std::string& path, int grid_res)
    {
        if (TriangleMesh colored; load_colored_stl(path, colored))
            return decimate(colored, grid_res);

        Assimp::Importer importer;
        // Without this, Assimp's Collada importer rotates the whole scene
        // (baked into every vertex once aiProcess_PreTransformVertices runs)
        // to normalize a declared <up_axis> onto its own internal Y-up
        // convention, even when the file already declares Z_UP -- matching
        // URDF/ROS's own Z-up world. Disabling it preserves the source
        // file's own authored frame, which is the frame a URDF's
        // <visual><origin> assumes.
        importer.SetPropertyInteger(AI_CONFIG_IMPORT_COLLADA_IGNORE_UP_DIRECTION, 1);
        const aiScene* scene = importer.ReadFile(
            path,
            aiProcess_Triangulate | aiProcess_JoinIdenticalVertices | aiProcess_PreTransformVertices
                | aiProcess_ImproveCacheLocality | aiProcess_RemoveRedundantMaterials);
        if (scene == nullptr || (scene->mFlags & AI_SCENE_FLAGS_INCOMPLETE) != 0 || scene->mRootNode == nullptr)
            throw std::runtime_error("load_mesh_file: Assimp failed to import '" + path
                                     + "': " + importer.GetErrorString());

        TriangleMesh out;
        // Diffuse colour of every material, linear -> sRGB display values (Collada
        // exporters write linear colours; the viewer's colours are display values).
        const auto to_srgb = [](float c)
        {
            c = std::clamp(c, 0.0f, 1.0f);
            return c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
        };
        for (unsigned int i = 0; i < scene->mNumMaterials; ++i)
        {
            aiColor4D diffuse(0.7f, 0.7f, 0.7f, 1.0f);
            scene->mMaterials[i]->Get(AI_MATKEY_COLOR_DIFFUSE, diffuse);
            out.material_colors.push_back({to_srgb(diffuse.r), to_srgb(diffuse.g), to_srgb(diffuse.b)});
        }
        for (unsigned int m = 0; m < scene->mNumMeshes; ++m)
        {
            const aiMesh* mesh = scene->mMeshes[m];
            const int base = static_cast<int>(out.vertices.size());
            out.vertices.reserve(out.vertices.size() + mesh->mNumVertices);
            for (unsigned int v = 0; v < mesh->mNumVertices; ++v)
            {
                const aiVector3D& p = mesh->mVertices[v];
                out.vertices.emplace_back(p.x, p.y, p.z);
            }
            out.triangles.reserve(out.triangles.size() + mesh->mNumFaces);
            // Per-vertex colours (e.g. an STL's per-face colours, which Assimp imports as
            // vertex colours, already display values): each triangle takes its first
            // vertex's colour, one colour group (a material_colors entry) per distinct colour.
            const bool vertex_colors = mesh->HasVertexColors(0);
            std::map<std::array<int, 3>, int> color_group;
            for (unsigned int f = 0; f < mesh->mNumFaces; ++f)
            {
                const aiFace& face = mesh->mFaces[f];
                if (face.mNumIndices != 3)
                    continue; // aiProcess_Triangulate above guarantees this in practice
                out.triangles.push_back({base + static_cast<int>(face.mIndices[0]),
                                         base + static_cast<int>(face.mIndices[1]),
                                         base + static_cast<int>(face.mIndices[2])});
                if (vertex_colors)
                {
                    const aiColor4D& c = mesh->mColors[0][face.mIndices[0]];
                    const auto q = [](float x) { return static_cast<int>(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f)); };
                    const std::array<int, 3> key{q(c.r), q(c.g), q(c.b)};
                    auto [it, inserted] = color_group.try_emplace(key, static_cast<int>(out.material_colors.size()));
                    if (inserted)
                        out.material_colors.push_back({key[0] / 255.0f, key[1] / 255.0f, key[2] / 255.0f});
                    out.triangle_material.push_back(it->second);
                }
                else if (!out.material_colors.empty())
                    out.triangle_material.push_back(static_cast<int>(mesh->mMaterialIndex));
            }
        }
        return decimate(out, grid_res);
    }
} // namespace sorosimpp
