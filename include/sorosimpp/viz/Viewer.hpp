#pragma once

// OpenGL viewer of a Linkage: the model at a configuration q, drawn live while it is simulated
// or replayed from a recorded trajectory, with an imgui interface (left panel: the host app's
// sections, playback, rendering; right panel: the host app's control section and coordinate
// sliders; overlays: info and help).
//
// Live simulation:
//   Viewer viewer(model, rigid_bodies, rigid_hubs, visual_meshes);
//   while (viewer.is_open()) {
//       step(...);               // advance data.q
//       viewer.sync(data.q);     // update the drawn pose
//       viewer.render();         // draw, handle input
//   }
// Trajectory playback: set_trajectory(Q, T), then loop render() (play_trajectory does it in one call).
// Only a pose: loop render(); q stays at zero or what the sliders set.
//
// One window, one thread: call everything from the thread that owns the model.
//
// Files: Viewer.cpp (window, input, frame), ViewerScene.cpp (meshes), ViewerDraw.cpp (drawing),
// ViewerGui.cpp (panels), ViewerPick.cpp (mouse picking), ViewerCapture.cpp (video, images).

#include "sorosimpp/math/types.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "sorosimpp/algorithms/contact/ConstraintSolver.hpp" // ContactForceSample
#include "sorosimpp/robot/CollisionData.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/viz/CollisionWire.hpp" // Wire
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "sorosimpp/viz/VisualTypes.hpp" // RigidBodySegment / RigidHub / DofComponent
#include "sorosimpp/viz/Configuration.hpp"
#include "sorosimpp/viz/Camera.hpp"
#include "sorosimpp/viz/MeshBuilder.hpp"
#include "sorosimpp/viz/Shader.hpp"

struct GLFWwindow;

namespace sorosimpp
{
    // Which quantity, if any, colors an elastic rod's surface. EpsXX/GammaXY/GammaXZ are relative
    // to the rest strain (Phi(X) q, zero at q = 0); Xi* are the strain twist rest_strain + Phi(X) q.
    enum class StrainComponent
    {
        None, EpsXX, GammaXY, GammaXZ, Xi1, Xi2, Xi3, Xi4, Xi5, Xi6
    };

    // Label shown in the panel's strain-colormap dropdown / colorbar.
    inline const char* strain_component_label(StrainComponent c)
    {
        switch (c)
        {
            case StrainComponent::None:    return "solid color";
            case StrainComponent::EpsXX:   return "eps_xx axial";
            case StrainComponent::GammaXY: return "gamma_xy shear";
            case StrainComponent::GammaXZ: return "gamma_xz shear";
            case StrainComponent::Xi1:     return "xi1 torsion";
            case StrainComponent::Xi2:     return "xi2 bend_y";
            case StrainComponent::Xi3:     return "xi3 bend_z";
            case StrainComponent::Xi4:     return "xi4 elongation";
            case StrainComponent::Xi5:     return "xi5 shear_y";
            case StrainComponent::Xi6:     return "xi6 shear_z";
        }
        return "";
    }

    // Color range a newly selected strain component starts with (editable in the panel).
    inline void default_strain_range(StrainComponent c, double& lo, double& hi)
    {
        switch (c)
        {
            case StrainComponent::Xi1: lo = -3.0;  hi = 3.0;  break; // torsion
            case StrainComponent::Xi2: lo = -10.0; hi = 10.0; break; // bend_y
            case StrainComponent::Xi3: lo = -10.0; hi = 10.0; break; // bend_z
            case StrainComponent::Xi4: lo = 0.9;   hi = 1.1;  break; // elongation (about the unstretched xi4=1)
            case StrainComponent::None:
            case StrainComponent::EpsXX:
            case StrainComponent::GammaXY:
            case StrainComponent::GammaXZ:
            case StrainComponent::Xi5: // shear_y
            case StrainComponent::Xi6: // shear_z
            default: lo = -0.1; hi = 0.1; break;
        }
    }

    // Blue-cyan-green-yellow-red colormap, t in [0, 1].
    inline std::array<float, 3> jet_color(double t)
    {
        t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
        const auto lobe = [](double c) { return static_cast<float>(std::max(0.0, std::min(1.0, 1.5 - std::abs(c)))); };
        return {lobe(4 * t - 3), lobe(4 * t - 2), lobe(4 * t - 1)};
    }

    class Viewer
    {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        // samples_per_rod: axial resolution of every elastic rod's tube mesh. collision: optional;
        // enables the collision overlays. The model, collision model and meshes must outlive the
        // viewer (or the next set_model). take_focus false: the window opens without keyboard focus.
        explicit Viewer(const Linkage& S,
                            const std::vector<RigidBodySegment>& rigid_bodies = {},
                            const std::vector<RigidHub>& rigid_hubs = {},
                            const std::vector<VisualMeshInstance>& visual_meshes = {},
                            int samples_per_rod = 20,
                            int width = 1280, int height = 800,
                            const std::string& title = "SoRoSim++",
                            const CollisionModel* collision = nullptr,
                            bool take_focus = true);
        ~Viewer();

        Viewer(const Viewer&) = delete;
        Viewer& operator=(const Viewer&) = delete;

        // False once the user closes the window.
        bool is_open() const;

        // Shows the model at q (size dof). Stops trajectory playback.
        void sync(const VectorXd& q);

        // Points the camera at the model in its current pose (and the world
        // origin, so the floor stays in view), at a distance that fits it.
        void frame_model() { fit_mesh_view(/*with_origin=*/true); }

        // Registers a trajectory for playback (looping; play/pause/scrub in the panel). Q is
        // n_dof x n_frames, T the n_frames times. contact_force_log, if given, holds each frame's
        // contact forces (world frame); it must outlive the viewer.
        void set_trajectory(const MatrixXd& Q, const VectorXd& T,
                           const std::vector<std::vector<ContactForceSample>>* contact_force_log = nullptr);

        // Back to showing the q of sync() or the panel.
        void clear_trajectory();

        // World-fixed RGB axis triads (x red, y green, z blue) of the given
        // length, drawn every frame regardless of the triad toggle. An empty
        // list removes them.
        void set_marker_frames(const std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>>& frames,
                             double length);

        // Handles input, draws one frame and shows it; advances a playing trajectory by wall
        // clock. sim_time and n_steps are shown in the window title (without a trajectory).
        void render(double sim_time = 0.0, long long n_steps = -1);

        // Records the 3D view to recordings/<name>.mp4 (in the current directory) through ffmpeg,
        // one frame per 1/60 s of sim_time (of wall time when n_steps < 0). Does nothing, with a
        // message, when ffmpeg is not found.
        void start_recording(const std::string& name);
        // Recorded frames per second of simulated time (default 60; set before
        // start_recording). Higher rates give smooth slow motion; the
        // simulation must then advance less than 1/fps between rendered frames.
        void set_record_fps(int fps) { record_fps_ = fps > 0 ? fps : 60; }
        // Cable-path line width [px] (default 1.5, as the other plain lines).
        void set_cable_line_width(float w) { cable_line_width_ = w > 0.f ? w : 1.5f; }
        // Visual-only surface stripe on every soft rod: a line at a fixed angle `phase_deg` (from the local y axis
        // towards z) in the cross-section, drawn from the rod frames -- shows the twist; not part of the model.
        void set_surface_stripe(bool on, double phase_deg = 90.0) { stripe_on_ = on; stripe_phase_ = phase_deg * M_PI / 180.0; }
        void stop_recording();
        bool is_recording() const { return record_file_ != nullptr; }

        // Saves the next rendered frame as a PNG: the whole window, or the 3D view without panels.
        void request_screenshot(const std::string& path) { screenshot_path_ = path; }
        void request_scene_shot(const std::string& path) { scene_shot_path_ = path; }
        // The last rendered frame's view-projection matrix (column-major) and framebuffer size: world point p maps to
        // pixel ((x/w + 1)/2 * width, (1 - y/w)/2 * height) with (x, y, z, w) = VP * (p, 1). For figure overlays.
        const std::array<float, 16>& last_view_projection() const { return last_VP_; }
        std::array<int, 2> last_framebuffer_size() const { return last_fb_; }

        // Display toggles of the panel.
        void set_collision_visible(bool v) { toggles_.collision = v; }
        void set_joint_symbols_visible(bool v) { toggles_.joint_symbols = v; }
        // Collision view restricted to some rods (rendering only; empty = all): only their geometries' wireframes are drawn
        // and only their bodies go translucent, the rest of the robot stays opaque.
        void set_collision_rods(const std::vector<int>& rods) { collision_rods_ = rods; }
        // Floor look (rendering only): checker colours, and a planar reflection of the bodies of strength r in [0,1)
        // (the scene mirrored through z = 0, seen through the floor drawn with opacity 1 - r).
        void set_floor_colors(const std::array<float, 3>& a, const std::array<float, 3>& b);
        void set_floor_reflection(float r) { floor_reflect_ = std::clamp(r, 0.0f, 0.95f); }
        // Shadows on/off (figures: off gives flat, shadow-free renders).
        void set_shadows(bool on) { shadows_ = on; }
        void set_frames_visible(bool v) { toggles_.frames = v; }
        void set_contacts_visible(bool v) { toggles_.contacts = v; }
        void set_floor_visible(bool v) { toggles_.grid = v; }
        void set_world_axes_visible(bool v) { toggles_.world_axes = v; }
        void set_light_theme(bool light)
        {
            dark_theme_ = !light;
            if (imgui_initialized_) apply_theme(dark_theme_);
        }
        // Viewport background color, overriding the theme's (e.g. white for
        // figures).
        void set_background_color(float r, float g, float b) { background_ = {r, g, b}; has_background_ = true; }
        // Contact-force arrow lengths (and the normal tick) are scaled by s;
        // 1 suits robot-sized scenes, larger for scenes of many metres.
        void set_contact_arrow_scale(double s) { contact_arrow_scale_ = s; }

        // The direction the one directional light travels (world frame; it
        // need not be unit). Shading and shadows both follow it.
        static Vector3f default_light_direction() { return Vector3f(-0.35f, -0.5f, -1.0f).normalized(); }
        void set_light_direction(const Vector3f& d) { light_dir_ = d.normalized(); light_follow_ = false; }
        // Light from the camera: every frame it travels along the camera's horizontal viewing direction, tilted down
        // by elevation_deg, so the lit faces are the ones seen and the shadows fall behind the objects.
        void set_light_follows_camera(float elevation_deg = 45.0f) { light_follow_ = true; light_elevation_ = elevation_deg; }

        // Strain colormap on the elastic rods, as the panel's dropdown and
        // range fields would set it (for unattended recordings). None turns
        // it off. The range is fixed (not auto-scaled), so colors compare
        // across time.
        void set_strain_coloring(StrainComponent c, double lo, double hi)
        {
            strain_component_ = c; strain_min_ = lo; strain_max_ = hi;
            if (c == StrainComponent::None) reset_strain_colors(); else refresh_strain_colors();
        }
        // Camera pose (world frame; yaw about Z, pitch above the XY plane,
        // radians; vertical field of view in degrees), e.g. a side view of a
        // planar scene. Call after frame_model(), which would overwrite it.
        void set_camera(const Vector3f& target, float distance, float yaw, float pitch, float fov_ydeg = 45.0f)
        {
            camera_.target = target; camera_.distance = distance; camera_.yaw = yaw; camera_.pitch = pitch;
            camera_.fov_y = fov_ydeg * static_cast<float>(M_PI) / 180.0f;
        }

        // ---- live simulation (apps/sorosimulate) ----

        // Replaces the displayed model (camera, theme and display toggles are kept; trajectory,
        // selection and q are reset). Lifetimes as in the constructor.
        void set_model(const Linkage& S,
                      const std::vector<RigidBodySegment>& rigid_bodies = {},
                      const std::vector<RigidHub>& rigid_hubs = {},
                      const std::vector<VisualMeshInstance>& visual_meshes = {},
                      int samples_per_rod = 20,
                      const CollisionModel* collision = nullptr);

        // Points the viewer at another copy of the displayed model (the same topology, e.g. the
        // scene rebuilt by a reset), keeping the GPU meshes.
        void rebind_model(const Linkage& S, const CollisionModel* collision);

        // Contacts of the current step (world frame), drawn by the "contact forces" toggle. Not
        // owned; updated in place by the caller. nullptr: none.
        void set_live_contacts(const std::vector<ContactForceSample>* contacts);

        // Live axial force of every straight cable (index-aligned with
        // Linkage::straight_actuators, u < 0 = tension): a cable in tension is
        // drawn red, a slack one black. Not owned; the caller updates it in
        // place each step. nullptr (default): every cable black.
        void set_live_cable_forces(const std::vector<double>* forces) { live_cable_forces_ = forces; }

        // The host app's imgui sections, drawn every frame at the top of the left and of the right
        // panel, and over everything (popups).
        void set_gui_callback(std::function<void()> cb) { gui_callback_ = std::move(cb); }
        void set_control_callback(std::function<void()> cb) { control_callback_ = std::move(cb); }
        void set_popup_callback(std::function<void()> cb) { popup_callback_ = std::move(cb); }

        // Called with the path of a file dropped on the window.
        void set_file_drop_callback(std::function<void(const std::string&)> cb) { file_drop_callback_ = std::move(cb); }

        // What the coordinate sliders show: a name per rod ("" = its index), and a range per
        // coordinate (lower >= upper = the default range). Kept until the next set_model.
        void set_coordinate_labels(std::vector<std::string> rod_names, VectorXd lower, VectorXd upper);

        // Pull mode, or Ctrl held: dragging a body in the 3D view grabs it at the point under the
        // cursor, instead of orbiting. The host app applies the pulling force (grab()) and gives
        // the text drawn at the cursor meanwhile.
        struct Grab
        {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            int joint = -1;                            // Linkage::joints index of the grabbed body
            Matrix4d offset = Matrix4d::Identity();    // grabbed point in the joint's tip frame (translation)
            Vector3d point = Vector3d::Zero();         // grabbed point, world
            Vector3d target = Vector3d::Zero();        // where the mouse pulls it, world
        };
        void set_pull_mode(bool on) { pull_mode_ = on; if (!on) grab_.reset(); }
        bool pull_mode() const { return pull_mode_; }
        void set_pull_text(const std::string& text) { pull_text_ = text; }
        const Grab* grab() const { return grab_ ? &*grab_ : nullptr; }
        // Grabs the body at a point of the 3D view and pulls it to another, as a mouse drag would
        // (framebuffer pixels). False: no movable body there.
        bool grab_at(double x, double y, double target_x, double target_y);

        // Text overlays on the 3D view: info at the bottom-left (F2), help at the top-left (F1).
        void set_info_text(const std::string& text) { info_text_ = text; }
        void set_help_text(const std::string& text) { help_text_ = text; }

        // The displayed q, and whether the panel's sliders/reset changed it
        // since the last call (so a paused simulation can adopt the edit).
        const VectorXd& q() const { return current_q_; }
        bool consume_coordinate_edit() { const bool e = q_edited_; q_edited_ = false; return e; }

    private:
        const Linkage* S_; // not owned; replaced by set_model()
        std::vector<RigidBodySegment> rigid_bodies_;
        std::vector<RigidHub> rigid_hubs_;
        std::vector<VisualMeshInstance> visual_mesh_instances_;
        int samples_per_rod_;
        std::string title_; // window title prefix (render() appends the time)
        const CollisionModel* collision_; // optional, not owned

        GLFWwindow* window_ = nullptr;
        Shader phong_shader_;      // flat uColor -- gaps/hubs/mesh instances
        Shader phong_vertex_shader_; // per-vertex aColor -- rod tubes (strain colormap)
        Shader line_shader_;
        Shader shadow_depth_shader_; // position-only depth pass -- see render_shadow_pass()

        // Shadow map of the directional light.
        unsigned int shadow_fbo_ = 0, shadow_map_tex_ = 0;
        // The shadow volume, fitted to the model.
        Vector3f shadow_center_ = Vector3f(0.0f, 0.0f, 0.3f);
        float shadow_half_extent_ = 1.5f;
        bool shadow_fitted_ = false; // see refresh_geometry(): the volume is sticky once fitted
        Vector3f light_dir_ = default_light_direction(); // see set_light_direction()
        bool light_follow_ = false; float light_elevation_ = 45.0f; // see set_light_follows_camera()
        void setup_shadow_map();
        Matrix4f compute_light_VP() const;
        void render_shadow_pass(const Matrix4f& light_VP);
        Camera camera_;
        bool imgui_initialized_ = false;
        bool dark_theme_ = true;   // toggled by the panel's theme checkbox -- see ViewerGui.cpp
        std::array<float, 3> background_{};  // set_background_color(); else the theme's
        bool has_background_ = false;
        bool dock_layout_built_ = false; // one-shot: programmatic right-docked layout built on the first draw_gui() call

        // Index-aligned with the subset of S_.rods where !rod.is_rigid_joint
        // (see rod_mesh_index_), in that relative order.
        std::vector<TubeMesh> rod_meshes_;
        std::vector<int> rod_mesh_index_; // rod_mesh_index_[i] = index into rod_meshes_, or -1

        std::vector<TubeMesh> gap_meshes_;  // index-aligned with rigid_bodies_
        std::vector<TubeMesh> hub_meshes_;  // index-aligned with rigid_hubs_
        std::vector<TriMesh> mesh_instances_; // index-aligned with visual_mesh_instances_

        struct CableRef { int rod_index; int act_index; };
        std::vector<CableRef> cable_refs_;
        std::vector<LineMesh> cable_meshes_; // index-aligned with cable_refs_
        std::vector<LineMesh> straight_cable_meshes_; // one per Linkage::straight_actuators entry: the routing polyline
        std::vector<int> stripe_rods_;        // soft rods (circular section) that get a visual stripe
        std::vector<LineMesh> stripe_meshes_; // index-aligned with stripe_rods_
        bool stripe_on_ = false;
        double stripe_phase_ = M_PI / 2;

        // Checkered ground floor: a grid of colored quads, built once.
        unsigned int floor_vao_ = 0, floor_vbo_pos_ = 0, floor_vbo_normal_ = 0, floor_vbo_color_ = 0;
        int n_floor_verts_ = 0;
        std::array<float, 3> floor_color_A_{0.40f, 0.41f, 0.43f}, floor_color_B_{0.56f, 0.57f, 0.59f}; // neutral greys
        float floor_reflect_ = 0.0f;
        bool shadows_ = true;
        std::vector<int> collision_rods_;            // set_collision_rods (empty = every rod)
        bool collision_rod_selected(int rod) const;
        bool geometry_selected(std::size_t p) const;
        void build_floor();

        // Arrows: a line (shaft) and a cone (head) each.
        LineMesh axis_x_, axis_y_, axis_z_;
        ConeMesh axis_cone_X_, axis_cone_Y_, axis_cone_Z_;
        LineMesh gravity_arrow_;
        ConeMesh gravity_arrow_cone_;

        // Local frames at every rod's base and tip: one LineMesh per axis, one cone per frame and axis.
        LineMesh triad_x_, triad_y_, triad_z_;
        std::vector<ConeMesh> triad_cones_X_, triad_cones_Y_, triad_cones_Z_;

        // World-fixed marker triads (see set_marker_frames()), sized on each call.
        LineMesh marker_x_, marker_y_, marker_z_;
        bool has_markers_ = false;

        // Joint symbols: an arc (rotation) or a short line (translation) per rigid-joint axis.
        struct JointGlyphSlot { int rod_index; int axis_index; bool is_rotation; };
        std::vector<JointGlyphSlot> joint_glyph_slots_;
        std::vector<LineMesh> joint_glyph_meshes_;

        // Collision overlay: a wireframe and an AABB per geometry, a connector line per pair.
        std::vector<Wire> collision_wires_local_;
        std::vector<LineMesh> collision_wire_meshes_;
        std::vector<LineMesh> collision_aabb_meshes_;
        std::vector<LineMesh> pair_connector_meshes_;
        // Contact arrows: a normal tick, the normal force and the friction force per contact.
        std::vector<LineMesh> contact_normal_meshes_;
        std::vector<LineMesh> contact_force_meshes_; // blue
        std::vector<LineMesh> contact_friction_meshes_; // orange
        std::vector<ConeMesh> contact_normal_cones_, contact_force_cones_, contact_friction_cones_;
        void ensure_contact_glyph_capacity(std::size_t n);

        // Reference normal and friction force: arrow lengths are relative to them. With a
        // trajectory log its 90th percentiles, else a slowly decaying running maximum.
        double fn_ref_ = 1e-9, ft_ref_ = 1e-9;
        void compute_force_refs();

        std::optional<LinkageData> fk_data_;   // forward-kinematics workspace (joints[].global.g)
        std::optional<CollisionData> col_data_;

        // --------------------------------------------------------- q state ---
        VectorXd current_q_;

        // -------------------------------------------------- trajectory state ---
        bool has_trajectory_ = false;
        MatrixXd traj_q_;
        VectorXd traj_t_;
        const std::vector<std::vector<ContactForceSample>>* traj_contact_forces_ = nullptr; // not owned
        const std::vector<ContactForceSample>* live_contacts_ = nullptr;              // not owned, see set_live_contacts()
        const std::vector<double>* live_cable_forces_ = nullptr;                        // not owned, see set_live_cable_forces()
        std::function<void()> gui_callback_, control_callback_, popup_callback_;
        std::function<void(const std::string&)> file_drop_callback_;
        std::vector<std::string> rod_names_;         // set_coordinate_labels
        VectorXd coordinate_lower_, coordinate_upper_;
        bool q_edited_ = false;
        std::string info_text_, help_text_;
        std::string screenshot_path_; // pending request_screenshot(), cleared once written
        std::string scene_shot_path_;  // pending request_scene_shot(), cleared once written
        std::array<float, 16> last_VP_{}; // see last_view_projection() (plain floats: no Eigen alignment requirement)
        std::array<int, 2> last_fb_{};
        bool show_left_panel_ = true, show_right_panel_ = true; // Tab / Shift+Tab
        bool show_info_ = true, show_help_ = false;           // F2 / F1
        bool playing_ = true;
        int current_traj_idx_ = -1;
        double play_start_wall_sec_ = 0.0, play_start_sim_sec_ = 0.0;

        // --------------------------------------------------------- GUI state ---
        StrainComponent strain_component_ = StrainComponent::None;
        // Fixed color range, so colors compare across time; values outside saturate.
        double strain_min_ = -0.5, strain_max_ = 0.5;

        struct Toggles
        {
            bool frames = false;
            bool joint_symbols = false;
            bool cables = true;
            bool grid = true;
            bool gravity = false;
            bool collision = false;
            bool broadphase = false;
            bool contacts = false;
            bool world_axes = true; // the origin triad
        } toggles_;
        float broadphase_margin_ = 0.0f;
        double contact_arrow_scale_ = 1.0; // see set_contact_arrow_scale()

        // Opening a soft link in the panel outlines it briefly in the 3D view.
        int highlighted_rod_ = -1;
        double highlight_until_sec_ = -1.0;

        // Clicking a wireframe in the collision view picks its geometry (-1: none).
        int picked_geometry_ = -1;
        double pick_until_sec_ = -1.0;

        // Pulling (set_pull_mode).
        bool pull_mode_ = false;
        std::optional<Grab> grab_;
        float grab_depth_ = 0.0f;   // NDC depth of the grabbed point: the mouse moves it in that plane
        std::string pull_text_;
        double pull_miss_until_sec_ = -1.0; // a press that found no movable body
        struct PickHit { int joint = -1; Vector3d point = Vector3d::Zero(); };
        std::optional<PickHit> pick_body(const Vector3d& origin, const Vector3d& dir);
        void cursor_ray(double x, double y, Vector3d& origin, Vector3d& dir) const; // framebuffer pixels
        bool begin_grab(double x, double y);
        void move_grab(double x, double y);
        void refresh_grab();        // the grabbed point at the drawn pose
        bool pull_active() const;   // pull mode, or Ctrl held
        void draw_pull();           // hover mark, pull arrow and text, over the 3D view
        void framebuffer_cursor(double& x, double& y) const; // window cursor -> framebuffer pixels

        // Mouse/orbit input state.
        double last_cursor_X_ = 0.0, last_cursor_Y_ = 0.0;
        bool left_down_ = false, right_down_ = false;
        bool left_was_drag_ = false; // set once a left-drag exceeds a small pixel threshold

        // Recording; a resized window stops it.
        FILE* record_file_ = nullptr;
        int record_width_ = 0, record_height_ = 0;
        int n_record_frames_ = 0;
        double record_next_time_ = 0.0; // time of the next recorded frame
        float cable_line_width_ = 1.5f;
        int record_fps_ = 60;          // recorded frames per second of simulated time
        std::vector<unsigned char> record_buf_;
        std::string record_mp4_path_; // ffmpeg's output path, piped to live
        std::string record_log_path_; // ffmpeg's stderr, redirected here -- deleted on a clean stop

        // Neutral grey imgui theme.
        static void apply_theme(bool dark);
        void build_scene();
        void release_scene(); // frees every per-model GL mesh (context must be current)
        void build_joint_glyphs();
        void build_collision_meshes();

        // Updates every mesh to current_q_.
        void refresh_geometry();
        void fit_mesh_view(bool with_origin = false);
        void refresh_collision();
        void refresh_strain_colors();
        void reset_strain_colors();

        void tick_playback();          // advances current_traj_idx_ by wall clock when playing_
        void set_trajectory_frame(int idx); // sets current_q_ = traj_q_.col(idx), refreshes, updates GUI state

        void draw_scene(const Matrix4f& VP, const Vector3f& eye_pos, const Matrix4f& light_VP);
        void draw_floor_and_shadows(const Matrix4f& VP);
        void draw_overlays(const Matrix4f& VP, int fbw, int fbh);
        void draw_contacts_overlay(const Matrix4f& VP);
        void draw_gui();
        void draw_coordinates();       // the right panel's sliders
        void capture_scene(int fbw, int fbh, double sim_time, long long n_steps); // recording, scene shots
        void capture_window(int fbw, int fbh);                                     // screenshots
        void pick_geometry(double x, double y); // framebuffer pixels

        void on_cursor_pos(double x, double y);
        void on_mouse_button(int button, int action, int mods);
        void on_scroll(double xoffset, double yoffset);
        void on_key(int key, int scancode, int action, int mods);

        static void cursor_pos_callback(GLFWwindow* w, double x, double y);
        static void mouse_button_callback(GLFWwindow* w, int button, int action, int mods);
        static void scroll_callback(GLFWwindow* w, double xoffset, double yoffset);
        static void key_callback(GLFWwindow* w, int key, int scancode, int action, int mods);
        static void drop_callback(GLFWwindow* w, int count, const char** paths);
    };

    // Plays a recorded trajectory (Q n_dof x n_frames, T its times) in a window until it is closed.
    // show_collision_by_default: the collision geometry shown from the start.
    void play_trajectory(const Linkage& S, const MatrixXd& trajectory_q, const VectorXd& trajectory_t,
                const std::vector<RigidBodySegment>& rigid_bodies = {},
                const std::vector<RigidHub>& rigid_hubs = {},
                const std::vector<VisualMeshInstance>& visual_meshes = {},
                int samples_per_rod = 20,
                const CollisionModel* collision = nullptr,
                const std::vector<std::vector<ContactForceSample>>* contact_force_log = nullptr,
                bool show_collision_by_default = false);
}
