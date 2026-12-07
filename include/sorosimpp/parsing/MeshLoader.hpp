#pragma once

// Loads a mesh file (Collada/STL/OBJ or any format Assimp supports) into a
// single triangle soup for URDF <visual> imports. Implemented via Assimp
// (FetchContent'd in CMakeLists.txt), so formats used by robot packages work
// without changing this file.
//
// Lives in the separate sorosimpp_mesh library (CMakeLists.txt), not the
// core sorosimpp engine -- an ordinary Linkage/algorithms build
// never needs Assimp at all.
//
// All node transforms in the source file are baked into vertex positions
// (aiProcess_PreTransformVertices) and every sub-mesh in the scene is
// flattened into one triangle soup -- this loader has no notion of a scene
// graph or skinning; it's meant for a single static rigid visual asset per
// URDF link, nothing more. It does keep each triangle's material colour
// (diffuse, converted from linear to sRGB display values; or, for a mesh
// with per-vertex colours such as an STL's per-face colours, one colour
// group per distinct colour), so a viewer can
// draw a multi-material mesh in its authored colours (HURDF <mesh_colors>).

#include <array>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace sorosimpp
{
    struct TriangleMesh
    {
        std::vector<Eigen::Vector3f> vertices;
        std::vector<std::array<int, 3>> triangles; // indices into vertices
        // Material per triangle (index into material_colors, sRGB 0..1); both
        // empty when the file has no materials.
        std::vector<int> triangle_material;
        std::vector<std::array<float, 3>> material_colors;
    };

    // Throws std::runtime_error on a missing file or an Assimp import failure.
    //
    // grid_res > 0: decimate the mesh by vertex clustering on a grid_res^3
    // bounding-box grid; grid_res <= 0 keeps the raw mesh. This is a rough
    // visual simplification for browser rendering; fine detail can disappear.
    TriangleMesh load_mesh_file(const std::string& path, int grid_res = 60);
} // namespace sorosimpp
