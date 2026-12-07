#include "sorosimpp/viz/Viewer.hpp"

#include "ViewerIcon.hpp"
#include "ViewerInternal.hpp"
#include "ViewerShaders.hpp"

#include <glad/glad.h>
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    using namespace viewer_detail;

    namespace
    {
        int g_n_glfw_refs = 0;
    }

    Viewer::Viewer(const Linkage& S, const vector<RigidBodySegment>& rigid_bodies,
                           const vector<RigidHub>& rigid_hubs, const vector<VisualMeshInstance>& visual_meshes,
                           int samples_per_rod, int width, int height, const string& title,
                           const CollisionModel* collision, bool take_focus)
        : S_(&S), rigid_bodies_(rigid_bodies), rigid_hubs_(rigid_hubs), visual_mesh_instances_(visual_meshes),
          samples_per_rod_(samples_per_rod), title_(title), collision_(collision)
    {
        if (g_n_glfw_refs == 0 && !glfwInit())
            throw runtime_error("Viewer: glfwInit() failed.");
        ++g_n_glfw_refs;

        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
        // macOS gives a 3.3 context only as forward-compatible; elsewhere that would drop the
        // deprecated lines wider than one pixel.
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif
        glfwWindowHint(GLFW_SAMPLES, 4);
        glfwWindowHint(GLFW_FOCUSED, take_focus ? GLFW_TRUE : GLFW_FALSE);
        glfwWindowHint(GLFW_FOCUS_ON_SHOW, take_focus ? GLFW_TRUE : GLFW_FALSE);

        window_ = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
        if (!window_)
        {
            if (--g_n_glfw_refs == 0) glfwTerminate();
            throw runtime_error("Viewer: glfwCreateWindow() failed.");
        }
        glfwMakeContextCurrent(window_);
        glfwSwapInterval(1);

        if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress)))
        {
            glfwDestroyWindow(window_);
            window_ = nullptr;
            if (--g_n_glfw_refs == 0) glfwTerminate();
            throw runtime_error("Viewer: gladLoadGLLoader() failed.");
        }

        set_window_icon(window_);

        glEnable(GL_DEPTH_TEST);
        glEnable(GL_MULTISAMPLE);
        glLineWidth(1.5f);

        glfwSetWindowUserPointer(window_, this);
        glfwSetCursorPosCallback(window_, cursor_pos_callback);
        glfwSetMouseButtonCallback(window_, mouse_button_callback);
        glfwSetScrollCallback(window_, scroll_callback);
        glfwSetKeyCallback(window_, key_callback);
        glfwSetDropCallback(window_, drop_callback);

        // Installed after our own callbacks, so imgui chains to them.
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        // No saved layout: the panels are laid out at every start.
        io.IniFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        apply_theme(dark_theme_);
        {
            // A system font, sized for the monitor; imgui's built-in one if none is found.
            float sx = 1.0f, sy = 1.0f;
            glfwGetWindowContentScale(window_, &sx, &sy);
            for (const char* path : {"C:/Windows/Fonts/segoeui.ttf",
                                     "/System/Library/Fonts/Supplemental/Arial.ttf",
                                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                                     "/usr/share/fonts/TTF/DejaVuSans.ttf"})
                if (std::filesystem::exists(path))
                {
                    io.Fonts->AddFontFromFileTTF(path, std::round(16.0f * sx));
                    break;
                }
        }
        ImGui_ImplGlfw_InitForOpenGL(window_, true);
        ImGui_ImplOpenGL3_Init("#version 330");
        imgui_initialized_ = true;

        phong_shader_ = Shader(body_vertex_shader(true), body_fragment_shader(true));
        phong_vertex_shader_ = Shader(body_vertex_shader(false), body_fragment_shader(false));
        line_shader_ = Shader(LINE_VS, LINE_FS);
        shadow_depth_shader_ = Shader(SHADOW_DEPTH_VS, SHADOW_DEPTH_FS);
        setup_shadow_map();

        current_q_ = VectorXd::Zero(S_->dof());

        fk_data_.emplace(*S_);
        if (collision_ != nullptr)
            col_data_.emplace(*collision_);

        build_scene();
    }

    Viewer::~Viewer()
    {
        stop_recording();

        if (window_)
        {
            // The GL objects go while the context is current, before the member destructors run.
            glfwMakeContextCurrent(window_);

            if (imgui_initialized_)
            {
                ImGui_ImplOpenGL3_Shutdown();
                ImGui_ImplGlfw_Shutdown();
                ImGui::DestroyContext();
                imgui_initialized_ = false;
            }

            release_scene();
            if (shadow_fbo_) { glDeleteFramebuffers(1, &shadow_fbo_); shadow_fbo_ = 0; }
            if (shadow_map_tex_) { glDeleteTextures(1, &shadow_map_tex_); shadow_map_tex_ = 0; }
            phong_shader_ = Shader{};
            phong_vertex_shader_ = Shader{};
            line_shader_ = Shader{};
            shadow_depth_shader_ = Shader{};
            release_window_icon(window_);
            glfwDestroyWindow(window_);
            window_ = nullptr;
        }
        if (--g_n_glfw_refs == 0) glfwTerminate();
    }

    void Viewer::release_scene()
    {
        rod_meshes_.clear();
        gap_meshes_.clear();
        hub_meshes_.clear();
        mesh_instances_.clear();
        cable_meshes_.clear();
        straight_cable_meshes_.clear();
        stripe_meshes_.clear();
        stripe_rods_.clear();
        joint_glyph_meshes_.clear();
        collision_wire_meshes_.clear();
        collision_aabb_meshes_.clear();
        pair_connector_meshes_.clear();
        contact_normal_meshes_.clear();
        contact_force_meshes_.clear();
        contact_friction_meshes_.clear();
        contact_normal_cones_.clear();
        contact_force_cones_.clear();
        contact_friction_cones_.clear();
        axis_x_ = LineMesh{}; axis_y_ = LineMesh{}; axis_z_ = LineMesh{};
        axis_cone_X_ = ConeMesh{}; axis_cone_Y_ = ConeMesh{}; axis_cone_Z_ = ConeMesh{};
        gravity_arrow_ = LineMesh{};
        gravity_arrow_cone_ = ConeMesh{};
        triad_x_ = LineMesh{}; triad_y_ = LineMesh{}; triad_z_ = LineMesh{};
        triad_cones_X_.clear(); triad_cones_Y_.clear(); triad_cones_Z_.clear();
        if (floor_vao_) { glDeleteVertexArrays(1, &floor_vao_); floor_vao_ = 0; }
        if (floor_vbo_pos_) { glDeleteBuffers(1, &floor_vbo_pos_); floor_vbo_pos_ = 0; }
        if (floor_vbo_normal_) { glDeleteBuffers(1, &floor_vbo_normal_); floor_vbo_normal_ = 0; }
        if (floor_vbo_color_) { glDeleteBuffers(1, &floor_vbo_color_); floor_vbo_color_ = 0; }
        cable_refs_.clear();
        rod_mesh_index_.clear();
        joint_glyph_slots_.clear();
        collision_wires_local_.clear();
        n_floor_verts_ = 0;
    }

    void Viewer::set_model(const Linkage& S, const vector<RigidBodySegment>& rigid_bodies,
                              const vector<RigidHub>& rigid_hubs, const vector<VisualMeshInstance>& visual_meshes,
                              int samples_per_rod, const CollisionModel* collision)
    {
        glfwMakeContextCurrent(window_);
        release_scene();

        S_ = &S;
        rigid_bodies_ = rigid_bodies;
        rigid_hubs_ = rigid_hubs;
        visual_mesh_instances_ = visual_meshes;
        samples_per_rod_ = samples_per_rod;
        collision_ = collision;

        clear_trajectory();
        live_contacts_ = nullptr;
        fn_ref_ = ft_ref_ = 1e-9;
        rod_names_.clear();
        coordinate_lower_.resize(0);
        coordinate_upper_.resize(0);
        grab_.reset();
        highlighted_rod_ = -1;
        picked_geometry_ = -1;
        q_edited_ = false;
        current_q_ = VectorXd::Zero(S_->dof());

        fk_data_.reset();
        col_data_.reset();
        fk_data_.emplace(*S_);
        if (collision_ != nullptr)
            col_data_.emplace(*collision_);

        build_scene();
        refresh_geometry();
    }

    void Viewer::rebind_model(const Linkage& S, const CollisionModel* collision)
    {
        if (S.dof() != S_->dof() || S.num_rods() != S_->num_rods() || (collision == nullptr) != (collision_ == nullptr))
            throw invalid_argument("Viewer::rebind_model: not the displayed model.");
        S_ = &S;
        collision_ = collision;
        fk_data_.emplace(S);
        if (collision_ != nullptr) col_data_.emplace(*collision_);
        grab_.reset();
    }

    void Viewer::set_coordinate_labels(vector<string> rod_names, VectorXd lower, VectorXd upper)
    {
        rod_names_ = std::move(rod_names);
        coordinate_lower_ = std::move(lower);
        coordinate_upper_ = std::move(upper);
    }

    void Viewer::set_live_contacts(const vector<ContactForceSample>* contacts)
    {
        live_contacts_ = contacts;
        fn_ref_ = ft_ref_ = 1e-9;
    }

    bool Viewer::is_open() const { return window_ != nullptr && !glfwWindowShouldClose(window_); }

    void Viewer::sync(const VectorXd& q)
    {
        current_q_ = q;
        playing_ = false;
        current_traj_idx_ = -1;
        refresh_geometry();
    }

    void Viewer::set_trajectory(const MatrixXd& Q, const VectorXd& T,
                                   const vector<vector<ContactForceSample>>* contact_force_log)
    {
        if (Q.rows() != S_->dof())
            throw invalid_argument("Viewer::set_trajectory: Q rows must equal Linkage::dof().");
        if (Q.cols() != T.size())
            throw invalid_argument("Viewer::set_trajectory: Q column count must equal T size.");
        if (T.size() < 2)
            throw invalid_argument("Viewer::set_trajectory: T must have at least 2 frames.");

        traj_q_ = Q;
        traj_t_ = T;
        traj_contact_forces_ = contact_force_log;
        has_trajectory_ = true;
        playing_ = true;
        play_start_sim_sec_ = 0.0;
        play_start_wall_sec_ = glfwGetTime();
        compute_force_refs();
        set_trajectory_frame(0);
        if (!visual_mesh_instances_.empty()) fit_mesh_view();
    }

    void Viewer::fit_mesh_view(bool with_origin)
    {
        const auto cfg = compute_configuration(*S_, current_q_, samples_per_rod_);
        Vector3d lo = Vector3d::Zero(), hi = Vector3d::Zero();
        bool have_bounds = false;
        const auto include = [&](const Vector3d& p) {
            if (!have_bounds) { lo = hi = p; have_bounds = true; }
            else { lo = lo.cwiseMin(p); hi = hi.cwiseMax(p); }
        };
        if (with_origin) include(Vector3d::Zero());
        for (const auto& frames : cfg.rod_frames)
            for (const auto& frame : frames) include(frame.block<3, 1>(0, 3));
        for (const auto& inst : visual_mesh_instances_)
        {
            const Matrix4d base = inst.rod >= 0
                ? frame_at_abscissa(cfg.rod_frames[static_cast<size_t>(inst.rod)], inst.X)
                : Matrix4d::Identity();
            const Matrix4d world = base * inst.g_offset;
            for (const auto& vertex : inst.mesh->vertices)
                include(world.block<3, 3>(0, 0) * vertex.cast<double>() + world.block<3, 1>(0, 3));
        }
        if (!have_bounds) return;
        int width = 0, height = 0;
        glfwGetFramebufferSize(window_, &width, &height);
        const float aspect = static_cast<float>(std::max(1, width)) / std::max(1, height);
        const float half_fov = std::min(camera_.fov_y * 0.5f,
                                      std::atan(std::tan(camera_.fov_y * 0.5f) * aspect));
        const float radius = std::max(0.05f, static_cast<float>((hi - lo).norm()) * 0.5f);
        camera_.target = ((lo + hi) * 0.5).cast<float>();
        camera_.distance = 1.2f * radius / std::sin(half_fov);
        camera_.far_z = std::max(camera_.far_z, camera_.distance + 2.0f * radius);
    }

    void Viewer::compute_force_refs()
    {
        fn_ref_ = ft_ref_ = 1e-9;
        if (traj_contact_forces_ == nullptr) return;
        vector<double> fns, fts;
        for (const auto& frame : *traj_contact_forces_)
        {
            for (const ContactForceSample& c : frame)
            {
                const double fn_mag = std::abs(c.force.dot(c.normal)); // |n|==1
                const double ft_mag = (c.force - c.force.dot(c.normal) * c.normal).norm();
                if (fn_mag > 1e-9) fns.push_back(fn_mag);
                if (ft_mag > 1e-9) fts.push_back(ft_mag);
            }
        }
        const auto pct = [](vector<double>& v, double p) -> double
        {
            if (v.empty()) return 1e-9;
            std::sort(v.begin(), v.end());
            const size_t idx = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())));
            return v[idx] > 0.0 ? v[idx] : 1e-9;
        };
        fn_ref_ = pct(fns, 0.90);
        ft_ref_ = pct(fts, 0.90);
    }

    void Viewer::clear_trajectory()
    {
        has_trajectory_ = false;
        traj_contact_forces_ = nullptr;
        current_traj_idx_ = -1;
    }

    void Viewer::set_trajectory_frame(int idx)
    {
        idx = std::max(0, std::min(static_cast<int>(traj_t_.size()) - 1, idx));
        current_traj_idx_ = idx;
        current_q_ = traj_q_.col(idx);
        refresh_geometry();
    }

    void Viewer::tick_playback()
    {
        if (!has_trajectory_ || !playing_) return;
        const double t_end = traj_t_(traj_t_.size() - 1);
        if (t_end <= 0.0) return;
        const double elapsed = glfwGetTime() - play_start_wall_sec_;
        double sim_time = std::fmod(play_start_sim_sec_ + elapsed, t_end);
        if (sim_time < 0.0) sim_time += t_end;

        // The last frame at or before sim_time.
        int idx = 0;
        for (int i = 0; i < traj_t_.size(); ++i) { if (traj_t_(i) <= sim_time) idx = i; else break; }
        if (idx != current_traj_idx_) set_trajectory_frame(idx);
    }

    void Viewer::render(double sim_time, long long n_steps)
    {
        glfwPollEvents();
        tick_playback();

        // Every frame, so that a toggle shows its overlay while paused too.
        if (collision_ != nullptr && (toggles_.collision || toggles_.broadphase || toggles_.contacts))
            refresh_collision();

        int fbw = 0, fbh = 0;
        glfwGetFramebufferSize(window_, &fbw, &fbh);
        if (fbw <= 0 || fbh <= 0)
        {
            glfwSwapBuffers(window_);
            return;
        }

        if (light_follow_)   // set_light_follows_camera()
        {
            Vector3f f = camera_.target - camera_.eye(); f.z() = 0.0f;
            f = f.squaredNorm() > 1e-12f ? f.normalized() : Vector3f(1.0f, 0.0f, 0.0f);
            const float el = light_elevation_ * 3.14159265f / 180.0f;
            light_dir_ = (std::cos(el) * f - std::sin(el) * Vector3f::UnitZ()).normalized();
        }
        const Matrix4f light_VP = compute_light_VP();
        render_shadow_pass(light_VP);
        glViewport(0, 0, fbw, fbh);

        if (has_background_) glClearColor(background_[0], background_[1], background_[2], 1.0f);
        else if (dark_theme_) glClearColor(0.16f, 0.16f, 0.17f, 1.0f);
        else glClearColor(0.92f, 0.92f, 0.93f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        const Matrix4f V = camera_.view();
        const Matrix4f P = camera_.proj(static_cast<float>(fbw) / static_cast<float>(fbh));
        const Matrix4f VP = P * V;
        std::copy(VP.data(), VP.data() + 16, last_VP_.begin()); last_fb_ = {fbw, fbh};
        const Vector3f eye_pos = camera_.eye();

        // The body shaders sample the shadow map from texture unit 0.
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, shadow_map_tex_);

        draw_scene(VP, eye_pos, light_VP);
        draw_overlays(VP, fbw, fbh);

        capture_scene(fbw, fbh, sim_time, n_steps); // before the panels are drawn over the view

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        draw_gui();
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        capture_window(fbw, fbh);

        ostringstream oss;
        oss << title_;
        if (has_trajectory_) oss << "  t=" << fixed << setprecision(3) << traj_t_(current_traj_idx_ < 0 ? 0 : current_traj_idx_) << "s";
        else
        {
            oss << "  t=" << fixed << setprecision(3) << sim_time << "s";
            if (n_steps >= 0) oss << "  step=" << n_steps;
        }
        if (record_file_) oss << "  [REC]";
        glfwSetWindowTitle(window_, oss.str().c_str());

        glfwSwapBuffers(window_);
    }

    void Viewer::framebuffer_cursor(double& x, double& y) const
    {
        int ww = 0, wh = 0, fbw = 0, fbh = 0;
        glfwGetWindowSize(window_, &ww, &wh);
        glfwGetFramebufferSize(window_, &fbw, &fbh);
        x = ww > 0 ? last_cursor_X_ * fbw / ww : last_cursor_X_;
        y = wh > 0 ? last_cursor_Y_ * fbh / wh : last_cursor_Y_;
    }

    void Viewer::on_cursor_pos(double x, double y)
    {
        const double dx = x - last_cursor_X_, dy = y - last_cursor_Y_;
        last_cursor_X_ = x;
        last_cursor_Y_ = y;

        if (grab_)
        {
            double fx, fy;
            framebuffer_cursor(fx, fy);
            move_grab(fx, fy);
            return;
        }
        if (ImGui::GetIO().WantCaptureMouse) return;

        if (std::abs(dx) + std::abs(dy) > 5.0) left_was_drag_ = true;

        if (left_down_)
            camera_.orbit(static_cast<float>(-dx) * 0.008f, static_cast<float>(dy) * 0.008f);
        else if (right_down_)
            camera_.pan(static_cast<float>(dx) * 0.002f * camera_.distance, static_cast<float>(dy) * 0.002f * camera_.distance);
    }

    void Viewer::on_mouse_button(int button, int action, int mods)
    {
        if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_RELEASE && grab_)
        {
            grab_.reset();
            left_down_ = false;
            return;
        }
        if (ImGui::GetIO().WantCaptureMouse) { left_down_ = right_down_ = false; return; }

        glfwGetCursorPos(window_, &last_cursor_X_, &last_cursor_Y_);
        double fx, fy;
        framebuffer_cursor(fx, fy);
        if (button == GLFW_MOUSE_BUTTON_LEFT)
        {
            if (action == GLFW_PRESS)
            {
                if (pull_mode_ || (mods & GLFW_MOD_CONTROL))
                {
                    if (begin_grab(fx, fy)) return;
                    pull_miss_until_sec_ = glfwGetTime() + 1.5;
                }
                left_down_ = true;
                left_was_drag_ = false;
            }
            else if (action == GLFW_RELEASE)
            {
                left_down_ = false;
                if (!left_was_drag_ && toggles_.collision && collision_ != nullptr) pick_geometry(fx, fy);
            }
        }
        else if (button == GLFW_MOUSE_BUTTON_RIGHT) right_down_ = (action == GLFW_PRESS);
    }

    void Viewer::on_scroll(double /*xoffset*/, double yoffset)
    {
        if (ImGui::GetIO().WantCaptureMouse) return;
        camera_.zoom(static_cast<float>(yoffset));
    }

    void Viewer::on_key(int key, int /*scancode*/, int action, int /*mods*/)
    {
        if (key != GLFW_KEY_R || action != GLFW_PRESS) return;
        if (ImGui::GetIO().WantCaptureKeyboard) return;
        if (is_recording()) stop_recording();
        else start_recording("recording_" + timestamp());
    }

    void Viewer::drop_callback(GLFWwindow* w, int count, const char** paths)
    {
        auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w));
        if (self && self->file_drop_callback_ && count > 0) self->file_drop_callback_(paths[0]);
    }

    void Viewer::cursor_pos_callback(GLFWwindow* w, double x, double y)
    {
        if (auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w))) self->on_cursor_pos(x, y);
    }

    void Viewer::mouse_button_callback(GLFWwindow* w, int button, int action, int mods)
    {
        if (auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w))) self->on_mouse_button(button, action, mods);
    }

    void Viewer::key_callback(GLFWwindow* w, int key, int scancode, int action, int mods)
    {
        if (auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w))) self->on_key(key, scancode, action, mods);
    }

    void Viewer::scroll_callback(GLFWwindow* w, double xoffset, double yoffset)
    {
        if (auto* self = static_cast<Viewer*>(glfwGetWindowUserPointer(w))) self->on_scroll(xoffset, yoffset);
    }

    void play_trajectory(const Linkage& S, const MatrixXd& trajectory_q, const VectorXd& trajectory_t,
                const vector<RigidBodySegment>& rigid_bodies, const vector<RigidHub>& rigid_hubs,
                const vector<VisualMeshInstance>& visual_meshes, int samples_per_rod,
                const CollisionModel* collision, const vector<vector<ContactForceSample>>* contact_force_log,
                bool show_collision_by_default)
    {
        if (trajectory_t.size() < 2)
            throw invalid_argument("play_trajectory: trajectory_t must have at least 2 frames.");
        if (trajectory_q.cols() != trajectory_t.size())
            throw invalid_argument("play_trajectory: trajectory_q column count must equal trajectory_t size.");

        Viewer viewer(S, rigid_bodies, rigid_hubs, visual_meshes, samples_per_rod,
                          1280, 800, "SoRoSim++", collision);
        if (show_collision_by_default) viewer.set_collision_visible(true);
        viewer.set_trajectory(trajectory_q, trajectory_t, contact_force_log);
        cout << "[INFO] Window open -- left-drag orbit, right-drag pan, scroll zoom, R to record. "
                "Replaying the trajectory (Play/Pause/scrub in the panel); close the window to exit.\n";

        while (viewer.is_open()) viewer.render();
    }
}
