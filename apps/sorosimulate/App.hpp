#pragma once

// The interactive window: steps the physics in step with the wall clock, draws it, and handles the
// panels' requests. App.cpp: the loop; Panels.cpp: the imgui sections.

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "Options.hpp"
#include "Pacer.hpp"
#include "SceneRunner.hpp"
#include "ViewOptions.hpp"
#include "sorosimpp/viz/Viewer.hpp"

namespace sorosimpp
{
    class App
    {
    public:
        explicit App(const Options& options);
        ~App();
        int run();

    private:
        using Clock = std::chrono::steady_clock;

        SceneArgs args_;
        std::vector<SceneEntry> entries_; // the built-in scenes, then opened files
        int current_ = 0;                 // index of the shown one
        std::unique_ptr<Scene> scene_;
        std::unique_ptr<SceneRunner> sim_;
        std::unique_ptr<Viewer> viewer_;
        CameraMotion camera_motion_;
        Pacer pacer_;
        bool unattended_ = false; // selftest, screenshot, record, snap: no keyboard focus, keys ignored
        bool run_ = true;

        // Requests of the panels and keys, served between frames.
        int  request_load_ = -1;
        bool request_reset_ = false, request_step_ = false, request_equilibrium_ = false, request_shot_ = false;

        // Drawn contacts: the last step's, or those of the last step with a force, held a moment.
        std::vector<ContactForceSample> shown_;
        Clock::time_point shown_at_{};
        double shown_at_sim_ = -1e300, hold_sim_ = -1.0;
        std::vector<double> cable_forces_; // axial force of every straight cable (u < 0 = tension)

        // Profiler: time per step and phase, smoothed over frames [us].
        RunStats previous_;
        double us_free_ = 0.0, us_collision_ = 0.0, us_solve_ = 0.0;

        // Equilibrium section.
        int  eq_method_ = 1; // 0 damped Newton, 1 trust-region dogleg
        std::optional<EquilibriumResult> eq_result_;
        double eq_ms_ = 0.0;
        std::string eq_error_;

        // Control section: slider ranges of forces [N, N m] and lengths [m].
        double force_range_ = 10.0, length_range_ = 0.05;

        float pull_strength_ = 1.0f; // times the spring of PullSpring

        std::string status_; // last message of the Simulation section (image saved, ...)

        // Popups: an error, or a missing robot package and its download.
        struct Download
        {
            std::thread thread;
            std::atomic<int> state{0}; // 0 running, 1 done, 2 failed
            std::string error;
        };
        std::string error_text_;
        std::optional<RobotPackage> missing_;
        bool missing_required_ = false;
        int  missing_scene_ = -1; // the entry that needs it
        std::shared_ptr<Download> download_;

        // Loading. try_load: false, with a popup, when the scene cannot load (the shown one stays).
        std::unique_ptr<Scene> try_build(int index, bool visuals);
        bool try_load(int index);
        void show(int index, std::unique_ptr<Scene> scene);
        void reset();
        void open_file(const std::string& path);
        void start_download();
        void poll_download();

        // Physics.
        bool step_and_show();
        void update_profiler();
        void solve_equilibrium();
        void update_pull();

        // Unattended runs.
        int  run_snapshots();
        bool unattended_frame(); // false: the run is over
        int  shot_state_ = -1, record_state_ = -1; // -1 off, 0 waiting, 1 requested / recording
        Clock::time_point scene_start_{};
        long long frames_ = 0;

        // Panels.cpp
        void draw_simulation_panel();
        void draw_physics();
        void draw_equilibrium();
        void draw_control();
        void draw_popups();
        void update_info();
        int  speed_index() const;
        void set_speed_index(int i);
    };
}
