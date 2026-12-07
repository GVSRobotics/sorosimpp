// Viewer: picking bodies and collision geometries with the mouse.

#include "sorosimpp/viz/Viewer.hpp"

#include "ViewerInternal.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>

#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/viz/Configuration.hpp"

#include <cmath>
#include <limits>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    using namespace viewer_detail;

    namespace
    {
        constexpr double MISS = -1.0;

        // Distance along the ray (origin, unit dir) to a box, or MISS.
        double ray_box(const Vector3d& origin, const Vector3d& dir, const Vector3d& lo, const Vector3d& hi)
        {
            double t_min = 0.0, t_max = numeric_limits<double>::max();
            for (int i = 0; i < 3; ++i)
            {
                if (std::abs(dir(i)) < 1e-12)
                {
                    if (origin(i) < lo(i) || origin(i) > hi(i)) return MISS;
                    continue;
                }
                double t0 = (lo(i) - origin(i)) / dir(i), t1 = (hi(i) - origin(i)) / dir(i);
                if (t0 > t1) std::swap(t0, t1);
                t_min = std::max(t_min, t0);
                t_max = std::min(t_max, t1);
                if (t_min > t_max) return MISS;
            }
            return t_min;
        }

        // Distance along the ray to a triangle, or MISS (Moller-Trumbore).
        double ray_triangle(const Vector3d& origin, const Vector3d& dir, const Vector3d& a, const Vector3d& b, const Vector3d& c)
        {
            const Vector3d e1 = b - a, e2 = c - a, p = dir.cross(e2);
            const double det = e1.dot(p);
            if (std::abs(det) < 1e-18) return MISS;
            const Vector3d s = origin - a;
            const double u = s.dot(p) / det;
            if (u < 0.0 || u > 1.0) return MISS;
            const Vector3d q = s.cross(e1);
            const double v = dir.dot(q) / det;
            if (v < 0.0 || u + v > 1.0) return MISS;
            const double t = e2.dot(q) / det;
            return t > 0.0 ? t : MISS;
        }

        // Distance along the ray to a capsule around the segment [p0, p1], or MISS: the closest
        // approach of the two lines, minus the half chord there.
        double ray_capsule(const Vector3d& origin, const Vector3d& dir, const Vector3d& p0, const Vector3d& p1, double radius)
        {
            const Vector3d d = p1 - p0, w = origin - p0;
            const double dd = d.squaredNorm(), b = dir.dot(d), det = dd - b * b;
            double s = det > 1e-12 * dd ? (d.dot(w) - b * dir.dot(w)) / det : 0.0;
            s = std::clamp(s, 0.0, 1.0);
            const Vector3d c = p0 + s * d;
            const double t = dir.dot(c - origin);
            if (t <= 0.0) return MISS;
            const double miss2 = (origin + t * dir - c).squaredNorm();
            if (miss2 > radius * radius) return MISS;
            return std::max(0.0, t - std::sqrt(radius * radius - miss2));
        }
    }

    void Viewer::cursor_ray(double x, double y, Vector3d& origin, Vector3d& dir) const
    {
        const float nx = static_cast<float>(2.0 * x / std::max(1, last_fb_[0]) - 1.0);
        const float ny = static_cast<float>(1.0 - 2.0 * y / std::max(1, last_fb_[1]));
        const Matrix4f inv = Matrix4f(Map<const Matrix4f>(last_VP_.data())).inverse();
        const Vector4f n = inv * Vector4f(nx, ny, -1.0f, 1.0f), f = inv * Vector4f(nx, ny, 1.0f, 1.0f);
        origin = (n.head<3>() / n.w()).cast<double>();
        dir = ((f.head<3>() / f.w()).cast<double>() - origin).normalized();
    }

    optional<Viewer::PickHit> Viewer::pick_body(const Vector3d& origin, const Vector3d& dir)
    {
        fk_data_->q = current_q_;
        forward_pose(*S_, *fk_data_);
        const ConfigurationFrames cfg = compute_configuration(*S_, current_q_, samples_per_rod_);

        double best = numeric_limits<double>::max();
        int best_rod = -1, best_joint = -1; // best_joint < 0: found from the rod and the hit point
        const auto offer = [&](double t, int rod, int joint)
        {
            if (t < 0.0 || t >= best) return;
            best = t;
            best_rod = rod;
            best_joint = joint;
        };

        for (int r = 0; r < S_->num_rods(); ++r) // soft links: capsules along the centreline
        {
            const Rod& rod = S_->rods[static_cast<size_t>(r)].rod;
            if (rod.is_rigid_joint) continue;
            const auto& frames = cfg.rod_frames[static_cast<size_t>(r)];
            for (size_t k = 0; k + 1 < frames.size(); ++k)
            {
                const double X = (static_cast<double>(k) + 0.5) / static_cast<double>(frames.size() - 1);
                double radius = 0.0; // largest distance of the section's boundary from the axis
                for (const auto& p : rod.link.geometry.boundary_YZ(X, rod.link.n_r))
                    radius = std::max(radius, std::hypot(p.x(), p.y()));
                offer(ray_capsule(origin, dir, frames[k].block<3, 1>(0, 3), frames[k + 1].block<3, 1>(0, 3), radius), r, -1);
            }
        }
        for (const VisualMeshInstance& inst : visual_mesh_instances_) // fixed objects hide what is behind them
        {
            const Matrix4d base = inst.rod >= 0 ? frame_at_abscissa(cfg.rod_frames[static_cast<size_t>(inst.rod)], inst.X)
                                                : Matrix4d(Matrix4d::Identity());
            const Matrix4d world = base * inst.g_offset;
            const Matrix3d Rt = world.block<3, 3>(0, 0).transpose();
            const Vector3d o = Rt * (origin - world.block<3, 1>(0, 3)), d = Rt * dir;
            const auto& v = inst.mesh->vertices;
            for (const auto& tri : inst.mesh->triangles)
                offer(ray_triangle(o, d, v[static_cast<size_t>(tri[0])].cast<double>(), v[static_cast<size_t>(tri[1])].cast<double>(),
                                  v[static_cast<size_t>(tri[2])].cast<double>()), inst.rod, -1);
        }
        if (collision_ != nullptr) // bodies drawn by nothing else: the boxes around their collision shapes
        {
            compute_collision_update(*collision_, *fk_data_, *col_data_);
            for (size_t p = 0; p < collision_->geometries.size(); ++p)
            {
                const CollisionGeometry& g = collision_->geometries[p];
                const Wire& wire = collision_wires_local_[p];
                if (g.rod >= 0 || g.parent_joint < 0 || wire.v.empty()) continue;
                Vector3d lo = wire.v.front(), hi = lo;
                for (const Vector3d& w : wire.v) { lo = lo.cwiseMin(w); hi = hi.cwiseMax(w); }
                const Matrix4d& gw = col_data_->world_g[p];
                const Matrix3d Rt = gw.block<3, 3>(0, 0).transpose();
                offer(ray_box(Rt * (origin - gw.block<3, 1>(0, 3)), Rt * dir, lo, hi), -1, g.parent_joint);
            }
        }

        if (best_rod < 0 && best_joint < 0) return nullopt;
        PickHit hit;
        hit.point = origin + best * dir;
        hit.joint = best_joint;
        if (hit.joint < 0)
        {
            // A soft link is a chain of joints: the one whose tip is nearest the point.
            double nearest = numeric_limits<double>::max();
            for (int j = S_->rod_first_joint[static_cast<size_t>(best_rod)]; j <= S_->rod_last_joint[static_cast<size_t>(best_rod)]; ++j)
            {
                const double d = (fk_data_->joints[static_cast<size_t>(j)].global.g.topRightCorner<3, 1>() - hit.point).norm();
                if (d < nearest) { nearest = d; hit.joint = j; }
            }
        }
        if (hit.joint < 0 || S_->joints[static_cast<size_t>(hit.joint)].col_end == 0) return nullopt; // fixed
        return hit;
    }

    bool Viewer::begin_grab(double x, double y)
    {
        Vector3d origin, dir;
        cursor_ray(x, y, origin, dir);
        const auto hit = pick_body(origin, dir);
        if (!hit) return false;
        Grab g;
        g.joint = hit->joint;
        const Matrix4d& gj = fk_data_->joints[static_cast<size_t>(hit->joint)].global.g;
        g.offset.block<3, 1>(0, 3) = gj.block<3, 3>(0, 0).transpose() * (hit->point - gj.block<3, 1>(0, 3));
        g.point = g.target = hit->point;
        const Vector3f p = hit->point.cast<float>();
        const Vector4f clip = Matrix4f(Map<const Matrix4f>(last_VP_.data())) * Vector4f(p.x(), p.y(), p.z(), 1.0f);
        grab_depth_ = clip.z() / clip.w();
        grab_ = g;
        return true;
    }

    void Viewer::move_grab(double x, double y)
    {
        if (!grab_) return;
        const float nx = static_cast<float>(2.0 * x / std::max(1, last_fb_[0]) - 1.0);
        const float ny = static_cast<float>(1.0 - 2.0 * y / std::max(1, last_fb_[1]));
        const Vector4f p = Matrix4f(Map<const Matrix4f>(last_VP_.data())).inverse() * Vector4f(nx, ny, grab_depth_, 1.0f);
        grab_->target = (p.head<3>() / p.w()).cast<double>();
    }

    bool Viewer::grab_at(double x, double y, double target_x, double target_y)
    {
        if (!begin_grab(x, y)) return false;
        move_grab(target_x, target_y);
        return true;
    }

    void Viewer::refresh_grab()
    {
        if (!grab_) return;
        fk_data_->q = current_q_;
        forward_pose(*S_, *fk_data_);
        grab_->point = (fk_data_->joints[static_cast<size_t>(grab_->joint)].global.g * grab_->offset).topRightCorner<3, 1>();
    }

    bool Viewer::pull_active() const
    {
        return pull_mode_ || glfwGetKey(window_, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS
            || glfwGetKey(window_, GLFW_KEY_RIGHT_CONTROL) == GLFW_PRESS;
    }

    void Viewer::draw_pull()
    {
        if (!grab_ && (!pull_active() || ImGui::GetIO().WantCaptureMouse)) return;
        const ImGuiViewport& view = *ImGui::GetMainViewport();
        ImDrawList& draw = *ImGui::GetForegroundDrawList();
        const Matrix4f VP = Map<const Matrix4f>(last_VP_.data());
        const auto screen = [&](const Vector3d& p)
        {
            const Vector3f f = p.cast<float>();
            const Vector4f c = VP * Vector4f(f.x(), f.y(), f.z(), 1.0f);
            return ImVec2(view.Pos.x + 0.5f * (c.x() / c.w() + 1.0f) * view.Size.x, view.Pos.y + 0.5f * (1.0f - c.y() / c.w()) * view.Size.y);
        };
        const ImU32 color = IM_COL32(255, 60, 160, 255), dark = IM_COL32(0, 0, 0, 200), white = IM_COL32(255, 255, 255, 255);
        const auto label = [&](const ImVec2& at, const std::string& text)
        {
            const ImVec2 p(at.x + 16.0f, at.y + 12.0f), size = ImGui::CalcTextSize(text.c_str());
            draw.AddRectFilled(ImVec2(p.x - 5.0f, p.y - 3.0f), ImVec2(p.x + size.x + 5.0f, p.y + size.y + 3.0f), dark, 4.0f);
            draw.AddText(p, white, text.c_str());
        };
        const ImVec2 mouse = ImGui::GetIO().MousePos;

        if (grab_)
        {
            const ImVec2 a = screen(grab_->point), b = screen(grab_->target);
            const float dx = b.x - a.x, dy = b.y - a.y, len = std::sqrt(dx * dx + dy * dy);
            draw.AddCircleFilled(a, 6.0f, color);
            draw.AddCircle(a, 6.0f, white, 0, 1.5f);
            if (len > 14.0f) // an arrow from the grabbed point to the mouse
            {
                const float ux = dx / len, uy = dy / len, h = 12.0f;
                draw.AddLine(a, ImVec2(b.x - h * ux, b.y - h * uy), color, 3.0f);
                draw.AddTriangleFilled(b, ImVec2(b.x - h * ux - 0.5f * h * uy, b.y - h * uy + 0.5f * h * ux),
                                       ImVec2(b.x - h * ux + 0.5f * h * uy, b.y - h * uy - 0.5f * h * ux), color);
            }
            if (!pull_text_.empty()) label(b, pull_text_);
            return;
        }

        // Before the press: what would be pulled.
        double x, y;
        framebuffer_cursor(x, y);
        Vector3d origin, dir;
        cursor_ray(x, y, origin, dir);
        if (const auto hit = pick_body(origin, dir))
        {
            draw.AddCircle(screen(hit->point), 8.0f, color, 0, 2.5f);
            label(mouse, "drag to pull");
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }
        else if (glfwGetTime() < pull_miss_until_sec_) label(mouse, "nothing movable here");
        else if (pull_mode_) label(mouse, "point at a moving body");
    }

    void Viewer::pick_geometry(double x, double y)
    {
        if (collision_ == nullptr || !col_data_.has_value()) return;
        Vector3d origin, dir;
        cursor_ray(x, y, origin, dir);
        int best = -1;
        double best_t = numeric_limits<double>::max();
        for (size_t p = 0; p < col_data_->world_aabb.size(); ++p)
        {
            if (!col_data_->has_aabb[p]) continue;
            const auto& box = col_data_->world_aabb[p];
            const double t = ray_box(origin, dir, Vector3d(box.lo[0], box.lo[1], box.lo[2]), Vector3d(box.hi[0], box.hi[1], box.hi[2]));
            if (t >= 0.0 && t < best_t) { best_t = t; best = static_cast<int>(p); }
        }
        picked_geometry_ = best;
        pick_until_sec_ = (best >= 0) ? (glfwGetTime() + 2.5) : -1.0;
    }
}
