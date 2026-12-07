#include "sorosimpp/parsing/MeshLoader.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace
{
    // A dense ellipsoid (stacks x slices quads, split into triangles), written
    // as an .obj and as an ASCII .stl, so the vertex-clustering simplifier has
    // far more vertices than grid cells to merge.
    void write_ellipsoid(const std::filesystem::path& obj, const std::filesystem::path& stl)
    {
        const int stacks = 120, slices = 240;
        const Eigen::Vector3f radii(0.12f, 0.05f, 0.03f);
        auto point = [&](int i, int j)
        {
            const double theta = M_PI * i / stacks, phi = 2.0 * M_PI * j / slices;
            return Eigen::Vector3f(radii.x() * static_cast<float>(std::sin(theta) * std::cos(phi)),
                                   radii.y() * static_cast<float>(std::sin(theta) * std::sin(phi)),
                                   radii.z() * static_cast<float>(std::cos(theta)));
        };
        auto index = [&](int i, int j) { return i * slices + (j % slices) + 1; }; // .obj is 1-based
        std::ofstream o(obj), s(stl);
        s << "solid ellipsoid\n";
        for (int i = 0; i <= stacks; ++i)
            for (int j = 0; j < slices; ++j)
            {
                const Eigen::Vector3f p = point(i, j);
                o << "v " << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
            }
        auto triangle = [&](int a0, int a1, int b0, int b1, int c0, int c1)
        {
            o << "f " << index(a0, a1) << ' ' << index(b0, b1) << ' ' << index(c0, c1) << '\n';
            s << "facet normal 0 0 0\nouter loop\n";
            for (const Eigen::Vector3f& p : {point(a0, a1), point(b0, b1), point(c0, c1)})
                s << "vertex " << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
            s << "endloop\nendfacet\n";
        };
        for (int i = 0; i < stacks; ++i)
            for (int j = 0; j < slices; ++j)
            {
                triangle(i, j, i + 1, j, i + 1, j + 1);
                triangle(i, j, i + 1, j + 1, i, j + 1);
            }
        s << "endsolid ellipsoid\n";
    }
}

int main()
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path()
        / ("sorosimpp_mesh_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try
    {
        std::filesystem::create_directories(dir);
        const std::vector<std::filesystem::path> files = {dir / "ellipsoid.obj", dir / "ellipsoid.stl"};
        write_ellipsoid(files[0], files[1]);
        for (const auto& file : files)
        {
            const std::string path = file.string();
            const TriangleMesh raw = load_mesh_file(path, 0);
            if (raw.vertices.empty() || raw.triangles.empty())
                throw std::runtime_error("Empty source mesh: " + path);

            Eigen::Vector3f lo = raw.vertices.front(), hi = lo;
            for (const auto& v : raw.vertices)
            {
                lo = lo.cwiseMin(v);
                hi = hi.cwiseMax(v);
            }

            const TriangleMesh reduced = load_mesh_file(path);
            if (reduced.vertices.empty() || reduced.triangles.empty()
                || reduced.vertices.size() >= raw.vertices.size())
                throw std::runtime_error("Invalid simplified mesh: " + path);

            // Cell averages must stay finite and inside the source bounding box.
            // This catches uninitialized Eigen vectors in the cell accumulators.
            for (const auto& v : reduced.vertices)
                for (int axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(v(axis)) || v(axis) < lo(axis) - 1e-5f
                        || v(axis) > hi(axis) + 1e-5f)
                        throw std::runtime_error("Corrupt simplified vertex: " + path);
            for (const auto& triangle : reduced.triangles)
                for (int index : triangle)
                    if (index < 0 || static_cast<size_t>(index) >= reduced.vertices.size())
                        throw std::runtime_error("Invalid triangle index: " + path);
            std::cout << file.extension().string() << ": " << raw.vertices.size() << " -> "
                      << reduced.vertices.size() << " vertices\n";
        }
        std::filesystem::remove_all(dir);
        std::cout << "test_mesh_loader: simplified meshes have finite, bounded vertices\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::cerr << e.what() << '\n';
        return 1;
    }
}
