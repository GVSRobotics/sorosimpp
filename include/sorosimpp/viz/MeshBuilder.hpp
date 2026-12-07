#pragma once

// GPU meshes of the viewer. Their topology is fixed at init(); update() only rewrites the vertex
// data, so a running viewer allocates no GPU memory per frame.

#include "sorosimpp/math/types.hpp"
#include <array>
#include <vector>
#include <Eigen/Dense>

#include "sorosimpp/parsing/MeshLoader.hpp"

namespace sorosimpp
{
    // An extruded tube (a soft rod, or a rigid connector or hub), closed at both ends. update() takes
    // the rings of extrude_link (viz/Configuration).
    class TubeMesh
    {
    public:
        TubeMesh() = default;
        ~TubeMesh();

        TubeMesh(const TubeMesh&) = delete;
        TubeMesh& operator=(const TubeMesh&) = delete;
        TubeMesh(TubeMesh&& other) noexcept;
        TubeMesh& operator=(TubeMesh&& other) noexcept;

        // color: the color of every vertex, until set_colors(). flat_shaded: each face has its own
        // vertices and normal, for sections with edges (rectangular); else neighbouring faces share
        // smoothed normals.
        void init(int n_rings, int n_per_ring, const std::array<double, 3>& color_RGB, bool flat_shaded = false);

        // rings.size() must equal n_rings, each rings[k].size() == n_per_ring.
        void update(const std::vector<std::vector<Vector3d>>& rings);

        // Color per vertex (n_rings x n_per_ring), e.g. a strain colormap; reset_colors(): back to color.
        void set_colors(const std::vector<std::vector<std::array<float, 3>>>& ring_colors);
        void reset_colors();

        // Opacity, for the caller to apply.
        void set_alpha(float a) { alpha_ = a; }
        float alpha() const { return alpha_; }

        void draw() const;
        const std::array<float, 3>& color() const { return color_; }

    private:
        unsigned int vao_ = 0, vbo_pos_ = 0, vbo_normal_ = 0, vbo_color_ = 0, ebo_ = 0;
        int n_rings_ = 0, n_per_ring_ = 0, n_verts_ = 0, n_indices_ = 0;
        bool flat_shaded_ = false;
        std::array<float, 3> color_{0.6f, 0.6f, 0.6f};
        float alpha_ = 1.0f;
        std::vector<float> pos_stage_, normal_stage_, color_stage_;

        // First of the 4 vertices of face j of segment k (flat shading): (k,j), (k,j+1), (k+1,j), (k+1,j+1).
        int side_face_base(int k, int j) const { return (k * n_per_ring_ + j) * 4; }

        void release();
    };

    // A triangle mesh on a rigid frame, flat-shaded (a normal per triangle, in local coordinates).
    class TriMesh
    {
    public:
        TriMesh() = default;
        ~TriMesh();

        TriMesh(const TriMesh&) = delete;
        TriMesh& operator=(const TriMesh&) = delete;
        TriMesh(TriMesh&& other) noexcept;
        TriMesh& operator=(TriMesh&& other) noexcept;

        void init(const TriangleMesh& mesh, const std::array<double, 3>& color_RGB);

        // world: the pose of the mesh (rotation and translation).
        void update(const Matrix4d& world);

        void draw() const;
        const std::array<float, 3>& color() const { return color_; }

    private:
        unsigned int vao_ = 0, vbo_pos_ = 0, vbo_normal_ = 0;
        int n_verts_ = 0;
        std::array<float, 3> color_{0.82f, 0.82f, 0.85f};
        std::vector<Vector3f> local_pos_;    // n_verts_, 3 consecutive per triangle
        std::vector<Vector3f> local_normal_; // n_verts_, one flat normal per triangle (repeated x3)
        std::vector<float> pos_stage_, normal_stage_;

        void release();
    };

    // An arrow head. The world-space vertices are recomputed by update(), since a cone of any
    // proportions is not a rigid transform of a fixed one.
    class ConeMesh
    {
    public:
        ConeMesh() = default;
        ~ConeMesh();

        ConeMesh(const ConeMesh&) = delete;
        ConeMesh& operator=(const ConeMesh&) = delete;
        ConeMesh(ConeMesh&& other) noexcept;
        ConeMesh& operator=(ConeMesh&& other) noexcept;

        void init(int segments = 10);

        // apex: the tip; axis: unit vector from base to tip. Zero sizes give a degenerate (invisible) cone.
        void update(const Vector3d& apex, const Vector3d& axis, double length, double radius);

        void draw() const;

    private:
        unsigned int vao_ = 0, vbo_pos_ = 0, vbo_normal_ = 0;
        int segments_ = 0, n_verts_ = 0;
        std::vector<float> pos_stage_, normal_stage_;

        void release();
    };

    enum class LineMode { Strip, Lines };

    // An unlit polyline (Strip) or separate segments (Lines).
    class LineMesh
    {
    public:
        LineMesh() = default;
        ~LineMesh();

        LineMesh(const LineMesh&) = delete;
        LineMesh& operator=(const LineMesh&) = delete;
        LineMesh(LineMesh&& other) noexcept;
        LineMesh& operator=(LineMesh&& other) noexcept;

        void init(int n_points, LineMode mode);
        void update(const std::vector<Vector3d>& points); // points.size() must equal n_points

        void draw() const;

    private:
        unsigned int vao_ = 0, vbo_ = 0;
        int n_points_ = 0;
        LineMode mode_ = LineMode::Strip;
        std::vector<float> pos_stage_;

        void release();
    };
}
