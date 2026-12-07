#include "ViewOptions.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        constexpr float DEG = static_cast<float>(M_PI / 180.0);

        void set_camera_degrees(Viewer& viewer, double tx, double ty, double tz, double distance, double yaw, double pitch, double fov)
        {
            viewer.set_camera(Vector3f(float(tx), float(ty), float(tz)), float(distance), float(yaw) * DEG, float(pitch) * DEG, float(fov));
        }
    }

    std::vector<double> number_list(const std::string& text)
    {
        std::vector<double> v;
        std::stringstream ss(text);
        for (std::string token; std::getline(ss, token, ',');) v.push_back(arg_num({{text, token}}, text, 0.0));
        return v;
    }

    void apply_scene_view(Viewer& viewer, const Scene& sc, bool toggles)
    {
        if (sc.light_dir) viewer.set_light_direction(Vector3f(sc.light_dir->cast<float>()));
        else viewer.set_light_follows_camera();
        viewer.set_contact_arrow_scale(sc.contact_arrow_scale);
        viewer.set_coordinate_labels(sc.rod_names, sc.q_lower, sc.q_upper);
        if (!toggles) return;
        if (sc.view.light_theme)
        {
            viewer.set_light_theme(*sc.view.light_theme);
            if (*sc.view.light_theme) viewer.set_background_color(1.f, 1.f, 1.f);
        }
        if (sc.view.world_axes) viewer.set_world_axes_visible(*sc.view.world_axes);
        if (sc.view.floor_color)
        {
            const auto& c = *sc.view.floor_color;
            viewer.set_floor_colors({c[0], c[1], c[2]}, {c[0], c[1], c[2]});
        }
        if (sc.view.reflection) viewer.set_floor_reflection(*sc.view.reflection);
        viewer.set_floor_visible(sc.has_contact() && sc.floor);
        viewer.set_contacts_visible(sc.has_contact() && sc.show_contacts);
    }

    void apply_view_settings(Viewer& viewer, const SceneArgs& args, const Scene& sc)
    {
        const auto has = [&](const char* key) { return arg_flag(args, key); };
        if (has("light")) { viewer.set_light_theme(true); viewer.set_background_color(1.f, 1.f, 1.f); }
        if (has("noaxes")) viewer.set_world_axes_visible(false);
        if (has("nofloor")) viewer.set_floor_visible(false);
        if (has("joints")) viewer.set_joint_symbols_visible(true);
        if (has("frames")) viewer.set_frames_visible(true);
        if (has("collision")) viewer.set_collision_visible(true);
        if (has("nocontacts")) viewer.set_contacts_visible(false);
        const std::string floor = arg_text(args, "floor_color");
        if (floor == "blue") viewer.set_floor_colors({0.16f, 0.25f, 0.36f}, {0.36f, 0.42f, 0.50f});
        if (floor == "white") viewer.set_floor_colors({1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f});
        if (floor == "gray") viewer.set_floor_colors({0.70f, 0.71f, 0.73f}, {0.70f, 0.71f, 0.73f});
        if (has("collision_links"))
        {
            vector<int> rods;
            std::stringstream ss(arg_text(args, "collision_links"));
            for (std::string prefix; std::getline(ss, prefix, ',');)
                for (const auto& [link, rod] : sc.link_rods)
                    if (rod >= 0 && !prefix.empty() && link.rfind(prefix, 0) == 0 && std::find(rods.begin(), rods.end(), rod) == rods.end())
                        rods.push_back(rod);
            viewer.set_collision_rods(rods);
            viewer.set_collision_visible(true);
        }
        if (has("noshadow")) viewer.set_shadows(false);
        if (has("reflect")) viewer.set_floor_reflection(static_cast<float>(arg_num(args, "reflect", 0.2)));
        if (has("arrow_scale")) viewer.set_contact_arrow_scale(arg_num(args, "arrow_scale", 1.0));
        if (has("cable_width")) viewer.set_cable_line_width(static_cast<float>(arg_num(args, "cable_width", 1.5)));
        if (has("stripe")) viewer.set_surface_stripe(true, arg_num(args, "stripe", 90.0));
        if (has("light_dir"))
        {
            const auto v = number_list(arg_text(args, "light_dir"));
            if (v.size() != 3) throw std::invalid_argument("light_dir=x,y,z");
            viewer.set_light_direction(Vector3f(float(v[0]), float(v[1]), float(v[2])));
        }
        if (has("cam"))
        {
            const auto v = number_list(arg_text(args, "cam"));
            if (v.size() < 6) throw std::invalid_argument("cam=tx,ty,tz,distance,yaw,pitch[,fov]");
            set_camera_degrees(viewer, v[0], v[1], v[2], v[3], v[4], v[5], v.size() > 6 ? v[6] : 45.0);
        }
        if (has("strain"))
        {
            static const std::map<std::string, StrainComponent> names = {
                {"epsxx", StrainComponent::EpsXX}, {"gammaxy", StrainComponent::GammaXY}, {"gammaxz", StrainComponent::GammaXZ},
                {"xi1", StrainComponent::Xi1}, {"xi2", StrainComponent::Xi2}, {"xi3", StrainComponent::Xi3},
                {"xi4", StrainComponent::Xi4}, {"xi5", StrainComponent::Xi5}, {"xi6", StrainComponent::Xi6}};
            const StrainComponent c = names.at(arg_text(args, "strain"));
            double lo, hi;
            default_strain_range(c, lo, hi);
            viewer.set_strain_coloring(c, arg_num(args, "strain_min", lo), arg_num(args, "strain_max", hi));
        }
    }

    void frame_scene(Viewer& viewer, const Scene& sc, const VectorXd& q)
    {
        viewer.sync(sc.q_view.size() == q.size() ? sc.q_view : q);
        viewer.frame_model();
        viewer.sync(q);
        if (sc.view.camera)
        {
            const auto& c = *sc.view.camera;
            set_camera_degrees(viewer, c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
        }
    }

    CameraMotion::CameraMotion(const SceneArgs& args)
    {
        if (arg_flag(args, "collision_at"))
        {
            collision_window_ = number_list(arg_text(args, "collision_at"));
            if (collision_window_.size() != 2) throw std::invalid_argument("collision_at=t0,t1");
        }
        if (arg_flag(args, "cam")) camera_ = number_list(arg_text(args, "cam"));
        moving_ = camera_.size() >= 6 && (arg_flag(args, "orbit") || arg_flag(args, "cam_vel"));
        orbit_ = arg_num(args, "orbit", 0.0);
        if (arg_flag(args, "cam_vel")) velocity_ = number_list(arg_text(args, "cam_vel"));
        velocity_.resize(3, 0.0);

        const std::string file = arg_text(args, "cam_path");
        if (file.empty()) return;
        std::ifstream in(file);
        if (!in) throw std::runtime_error("cam_path: cannot open " + file);
        for (std::string line; std::getline(in, line);)
        {
            if (const auto comment = line.find('#'); comment != std::string::npos) line.resize(comment);
            std::replace(line.begin(), line.end(), ',', ' ');
            std::stringstream ss(line);
            std::array<double, 8> k{};
            size_t n = 0;
            while (n < 8 && ss >> k[n]) ++n;
            if (n == 8) keys_.push_back(k);
            else if (n != 0) throw std::runtime_error("cam_path: 8 numbers per line");
        }
        if (keys_.size() < 2) throw std::runtime_error("cam_path: needs at least two keys");
    }

    void CameraMotion::apply(Viewer& viewer, double t) const
    {
        if (!collision_window_.empty()) viewer.set_collision_visible(t >= collision_window_[0] && t < collision_window_[1]);
        if (!keys_.empty())
        {
            const auto& K = keys_;
            const size_t n = K.size();
            std::array<double, 8> c{};
            if (t <= K.front()[0]) c = K.front();
            else if (t >= K.back()[0]) c = K.back();
            else
            {
                size_t i = 1;
                while (K[i][0] < t) ++i;
                const double t0 = K[i - 1][0], h = K[i][0] - t0, s = (t - t0) / h;
                const double h00 = 2 * s * s * s - 3 * s * s + 1, h10 = s * s * s - 2 * s * s + s;
                const double h01 = -2 * s * s * s + 3 * s * s, h11 = s * s * s - s * s;
                for (size_t ch = 1; ch < 8; ++ch)
                {
                    const auto tangent = [&](size_t k)
                    { return (k == 0 || k == n - 1) ? 0.0 : (K[k + 1][ch] - K[k - 1][ch]) / (K[k + 1][0] - K[k - 1][0]); };
                    c[ch] = h00 * K[i - 1][ch] + h10 * h * tangent(i - 1) + h01 * K[i][ch] + h11 * h * tangent(i);
                }
            }
            set_camera_degrees(viewer, c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
        }
        else if (moving_)
            set_camera_degrees(viewer, camera_[0] + velocity_[0] * t, camera_[1] + velocity_[1] * t, camera_[2] + velocity_[2] * t,
                             camera_[3], camera_[4] + orbit_ * t, camera_[5], camera_.size() > 6 ? camera_[6] : 45.0);
    }
}
