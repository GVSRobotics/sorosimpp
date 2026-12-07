#pragma once

// Helpers shared by the viewer's source files.

#include "sorosimpp/viz/Viewer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace sorosimpp::viewer_detail
{
    inline constexpr int SHADOW_MAP_SIZE = 4096;
    // The shadow volume is a box around the bodies' bounding sphere: half-extent = the sphere
    // radius plus SHADOW_PAD (the bodies' thickness and their shadows' reach), rounded up to a
    // multiple of SHADOW_EXTENT_STEP, at least SHADOW_MIN_HALF_EXTENT.
    inline constexpr float SHADOW_PAD = 0.35f, SHADOW_EXTENT_STEP = 0.25f, SHADOW_MIN_HALF_EXTENT = 0.75f;

    // Colors of links that set none.
    inline constexpr std::array<std::array<double, 3>, 10> PALETTE = {{
        {0.306, 0.475, 0.655}, {0.949, 0.557, 0.169}, {0.882, 0.341, 0.349}, {0.463, 0.718, 0.698},
        {0.349, 0.631, 0.310}, {0.929, 0.788, 0.282}, {0.690, 0.478, 0.631}, {1.000, 0.616, 0.655},
        {0.612, 0.459, 0.373}, {0.729, 0.690, 0.675}
    }};

    // The link's color, or the next palette color (equal links share one).
    inline std::array<double, 3> resolve_color(const Link& link, int& palette_idx,
                                              std::vector<std::pair<Link, std::array<double, 3>>>& seen)
    {
        if (link.color) return *link.color;
        for (const auto& [seen_link, seen_color] : seen)
            if (seen_link == link) return seen_color;
        const std::array<double, 3> c = PALETTE[static_cast<std::size_t>(palette_idx++) % PALETTE.size()];
        seen.emplace_back(link, c);
        return c;
    }

    // Vertices per ring. Link::n_r is only a request: a rectangular section always has 4.
    inline int num_rings(const Link& link)
    {
        return static_cast<int>(link.geometry.boundary_YZ(0.0, link.n_r).size());
    }

    // Sharp-edged section, drawn with flat shading (TubeMesh::init).
    inline bool is_faceted(const Link& link) { return link.geometry.type == CrossSectionType::Rectangular; }

    // Frame at origin with x along x_axis_dir and y, z from the world up axis.
    inline Matrix4d tube_frame(const Vector3d& origin, const Vector3d& x_axis_dir)
    {
        const Vector3d up = (std::abs(x_axis_dir.z()) < 0.99) ? Vector3d(0.0, 0.0, 1.0) : Vector3d(1.0, 0.0, 0.0);
        Vector3d y_axis = up.cross(x_axis_dir);
        y_axis = (y_axis.norm() < 1e-12) ? Vector3d(0.0, 1.0, 0.0) : y_axis.normalized();

        Matrix4d g = Matrix4d::Identity();
        g.block<3, 1>(0, 0) = x_axis_dir;
        g.block<3, 1>(0, 1) = y_axis;
        g.block<3, 1>(0, 2) = x_axis_dir.cross(y_axis).normalized();
        g.block<3, 1>(0, 3) = origin;
        return g;
    }

    // Frame at normalized abscissa X of a rod's sampled frames: the two bracketing frames
    // blended and re-orthonormalized.
    inline Matrix4d frame_at_abscissa(const std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>>& frames, double X)
    {
        const int n = static_cast<int>(frames.size()) - 1;
        if (n <= 0) return frames.front();
        const double t = std::clamp(X * n, 0.0, static_cast<double>(n));
        const int k = std::min(n - 1, static_cast<int>(std::floor(t)));
        const double f = t - static_cast<double>(k);
        const Matrix4d& A = frames[static_cast<std::size_t>(k)];
        const Matrix4d& B = frames[static_cast<std::size_t>(k + 1)];

        Vector3d x = (1.0 - f) * A.block<3, 1>(0, 0) + f * B.block<3, 1>(0, 0);
        x.normalize();
        Vector3d y = (1.0 - f) * A.block<3, 1>(0, 1) + f * B.block<3, 1>(0, 1);
        y -= y.dot(x) * x;
        y.normalize();

        Matrix4d g = Matrix4d::Identity();
        g.block<3, 1>(0, 0) = x;
        g.block<3, 1>(0, 1) = y;
        g.block<3, 1>(0, 2) = x.cross(y);
        g.block<3, 1>(0, 3) = (1.0 - f) * A.block<3, 1>(0, 3) + f * B.block<3, 1>(0, 3);
        return g;
    }

    // An arrow is a 2-point line (build_arrow_points, stopping short of the tip) and a cone at the
    // tip (arrow_head). The head's size follows the arrow length up to cap_len.
    inline constexpr int ARROW_POINT_COUNT = 2;
    inline constexpr double HEAD_LEN_FRAC = 0.18, HEAD_RADIUS_FRAC = 0.22;
    inline constexpr float DEFAULT_LINE_WIDTH = 1.5f, ARROW_LINE_WIDTH = 3.0f;

    inline std::vector<Vector3d> build_arrow_points(const Vector3d& tail, const Vector3d& tip, double cap_len = 0.5)
    {
        const double len = (tip - tail).norm();
        if (len < 1e-9) return {tail, tip};
        return {tail, tip - std::min(len, cap_len) * HEAD_LEN_FRAC / len * (tip - tail)};
    }

    struct ArrowHead { Vector3d apex, dir; double length, radius; };

    inline ArrowHead arrow_head(const Vector3d& tail, const Vector3d& tip, double cap_len = 0.5)
    {
        const double len = (tip - tail).norm();
        if (len < 1e-9) return {tip, Vector3d::UnitX(), 0.0, 0.0};
        const double head_len = std::min(len, cap_len) * HEAD_LEN_FRAC;
        return {tip, (tip - tail) / len, head_len, head_len * HEAD_RADIUS_FRAC};
    }

    // Strain at offset (y, z) in the section. xi = [twist bend_y bend_z stretch shear_y shear_z];
    // strain = xi - rest strain. Axial strain varies with bending, shear with twist.
    inline double surface_strain_value(StrainComponent comp, const Vector6d& xi, const Vector6d& strain, double y, double z)
    {
        switch (comp)
        {
            case StrainComponent::EpsXX:   return strain(3) - y * strain(2) + z * strain(1);
            case StrainComponent::GammaXY: return strain(4) - z * strain(0);
            case StrainComponent::GammaXZ: return strain(5) + y * strain(0);
            case StrainComponent::Xi1: return xi(0);
            case StrainComponent::Xi2: return xi(1);
            case StrainComponent::Xi3: return xi(2);
            case StrainComponent::Xi4: return xi(3);
            case StrainComponent::Xi5: return xi(4);
            case StrainComponent::Xi6: return xi(5);
            default: return 0.0;
        }
    }

    // "rotation_x" or "translation_z" -> is_rotation, axis_index.
    inline bool parse_rigid_dof_label(const std::string& label, bool& is_rotation, int& axis_index)
    {
        const std::size_t us = label.rfind('_');
        if (us == std::string::npos) return false;
        const std::string kind = label.substr(0, us);
        const std::string axis = label.substr(us + 1);
        if (axis == "x") axis_index = 0; else if (axis == "y") axis_index = 1; else if (axis == "z") axis_index = 2; else return false;
        is_rotation = kind == "rotation";
        return is_rotation || kind == "translation";
    }

    // Local date and time, for file names.
    std::string timestamp();

    inline Vector3f axis_color(int axis_index)
    {
        switch (axis_index)
        {
            case 0: return Vector3f(0.85f, 0.20f, 0.20f);
            case 1: return Vector3f(0.20f, 0.75f, 0.20f);
            default: return Vector3f(0.25f, 0.45f, 0.95f);
        }
    }
}
