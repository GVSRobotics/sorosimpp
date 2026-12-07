#include "App.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "Headless.hpp"

using namespace std;
using namespace Eigen;
namespace fs = std::filesystem;

namespace sorosimpp
{
    namespace
    {
        // Contact arrows stay this long [wall s] after the last step with a contact force, so that an
        // impact of a few steps is seen.
        constexpr double CONTACT_HOLD = 0.3;

        double seconds_since(std::chrono::steady_clock::time_point t)
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        }
    }

    App::App(const Options& options) : args_(options.args), entries_(scene_registry()), camera_motion_(options.args)
    {
        for (const char* key : {"selftest", "screenshot", "record", "snap", "pull_at"}) unattended_ = unattended_ || arg_flag(args_, key);
        hold_sim_ = arg_num(args_, "contact_hold", -1.0);
        if (const std::string s = arg_text(args_, "speed"); s == "max") pacer_.speed = Pacer::MAX;
        else pacer_.speed = arg_num(args_, "speed", 1.0);

        int wanted = -1;
        for (int i = 0; i < static_cast<int>(entries_.size()); ++i)
            if (entries_[static_cast<size_t>(i)].name == options.scene.name) wanted = i;
        if (wanted < 0)
        {
            entries_.push_back(options.scene);
            wanted = static_cast<int>(entries_.size()) - 1;
        }
        // Unattended runs ask on the console and fail at once; in the window a scene that cannot
        // load opens as a popup over the first scene.
        std::unique_ptr<Scene> first;
        if (unattended_ || arg_flag(args_, "fetch")) first = build_scene_console(entries_[static_cast<size_t>(wanted)], args_, true);
        else first = try_build(wanted, true);
        if (!first)
        {
            wanted = 0;
            first = build_scene(entries_.front(), {}, true);
        }
        std::unique_ptr<SceneRunner> sim(new SceneRunner(*first));
        int size[2] = {1280, 800};
        if (arg_flag(args_, "window"))
        {
            const auto v = number_list(arg_text(args_, "window"));
            if (v.size() != 2 || v[0] < 100 || v[1] < 100) throw std::invalid_argument("window=w,h");
            size[0] = static_cast<int>(v[0]);
            size[1] = static_cast<int>(v[1]);
        }
        viewer_ = std::make_unique<Viewer>(*first->S, std::vector<RigidBodySegment>{}, std::vector<RigidHub>{}, first->visual_meshes,
                                           first->samples_per_rod, size[0], size[1], "sorosimulate", first->cm, !unattended_);
        scene_ = std::move(first);
        sim_ = std::move(sim);
        current_ = wanted;
        run_ = !scene_->start_paused && !missing_ && error_text_.empty();
        viewer_->set_live_contacts(scene_->has_contact() ? &shown_ : nullptr);
        viewer_->set_live_cable_forces(&cable_forces_);
        apply_scene_view(*viewer_, *scene_, /*toggles=*/true);
        frame_scene(*viewer_, *scene_, sim_->data.q);
        apply_view_settings(*viewer_, args_, *scene_);
        print_header(*scene_);

        viewer_->set_help_text("Space: run / pause\n"
                             "Right arrow: one step (paused)\n"
                             "Backspace: reset\n"
                             "- and =: slower, faster\n"
                             "Drop a robot or world file to open it");
        viewer_->set_gui_callback([this] { draw_simulation_panel(); draw_physics(); draw_equilibrium(); });
        viewer_->set_control_callback([this] { draw_control(); });
        viewer_->set_popup_callback([this] { draw_popups(); });
        viewer_->set_file_drop_callback([this](const std::string& path) { open_file(path); });
    }

    App::~App()
    {
        if (download_ && download_->thread.joinable())
        {
            if (download_->state == 0) download_->thread.detach(); // ends with the process
            else download_->thread.join();
        }
    }

    // ---- scenes ----

    std::unique_ptr<Scene> App::try_build(int index, bool visuals)
    {
        // Settings given for one scene are not another's: keep the general ones only.
        SceneArgs args = args_;
        for (const SceneEntry& e : entries_)
            if (e.name != entries_[static_cast<size_t>(index)].name)
                for (const SceneSetting& s : e.settings) args.erase(s.key);
        try
        {
            return build_scene(entries_[static_cast<size_t>(index)], args, visuals);
        }
        catch (const MissingPackage& e)
        {
            missing_ = e.package;
            missing_required_ = e.required;
            missing_scene_ = index;
            download_.reset();
        }
        catch (const std::exception& e)
        {
            error_text_ = entries_[static_cast<size_t>(index)].title + " cannot be opened:\n" + e.what();
            std::cerr << error_text_ << "\n";
        }
        return nullptr;
    }

    bool App::try_load(int index)
    {
        std::unique_ptr<Scene> next = try_build(index, /*visuals=*/true);
        if (!next) return false;
        show(index, std::move(next));
        return true;
    }

    // Shows a newly loaded scene. The panel's formulation choice is kept, unless the scene's file
    // names one; the rest is the scene's own.
    void App::show(int index, std::unique_ptr<Scene> next)
    {
        std::unique_ptr<SceneRunner> sim(new SceneRunner(*next));
        if (!next->formulation_fixed)
        {
            sim->opt.solver.method = sim_->opt.solver.method;
            sim->opt.solver.ncp.rigid = sim_->opt.solver.ncp.rigid;
        }
        sim->match_workspace();
        viewer_->set_pull_mode(false);
        viewer_->set_model(*next->S, {}, {}, next->visual_meshes, next->samples_per_rod, next->cm);
        shown_.clear();
        cable_forces_.clear();
        viewer_->set_live_contacts(next->has_contact() ? &shown_ : nullptr);
        apply_scene_view(*viewer_, *next, /*toggles=*/true);
        sim_ = std::move(sim);
        scene_ = std::move(next);
        current_ = index;
        run_ = !scene_->start_paused;
        eq_result_.reset();
        eq_error_.clear();
        status_.clear();
        previous_ = RunStats{};
        pacer_.restart();
        print_header(*scene_);
        frame_scene(*viewer_, *scene_, sim_->data.q);
    }

    // Everything restarts, the controller too: the scene is rebuilt (its meshes are kept). The
    // panel's settings stay.
    void App::reset()
    {
        std::unique_ptr<Scene> next = try_build(current_, /*visuals=*/false);
        if (!next) return;
        next->visual_meshes = scene_->visual_meshes;
        next->visual_owner = scene_->visual_owner;
        std::unique_ptr<SceneRunner> sim(new SceneRunner(*next));
        sim->dt = sim_->dt;
        sim->opt = sim_->opt;
        if (!can_have_inequality_rows(*next->S, next->cm)) sim->integrator = sim_->integrator;
        sim->match_workspace();
        viewer_->rebind_model(*next->S, next->cm);
        shown_.clear();
        sim_ = std::move(sim);
        scene_ = std::move(next);
        eq_result_.reset();
        eq_error_.clear();
        previous_ = RunStats{};
        pacer_.restart();
        viewer_->sync(sim_->data.q);
    }

    void App::open_file(const std::string& path)
    {
        entries_.push_back(file_scene(path));
        request_load_ = static_cast<int>(entries_.size()) - 1;
    }

    void App::start_download()
    {
        auto d = std::make_shared<Download>();
        download_ = d;
        d->thread = std::thread([d, package = *missing_]
        {
            try
            {
                robot_package(package, /*download=*/true);
                d->state = 1;
            }
            catch (const std::exception& e)
            {
                d->error = e.what();
                d->state = 2;
            }
        });
    }

    void App::poll_download()
    {
        if (!download_ || download_->state == 0) return;
        if (download_->thread.joinable()) download_->thread.join();
        if (download_->state != 1) return; // the popup shows the error
        download_.reset();
        missing_.reset();
        try_load(missing_scene_);
    }

    // ---- physics ----

    bool App::step_and_show()
    {
        const bool ok = sim_->step();
        const auto& cables = scene_->S->straight_actuators;
        cable_forces_.resize(cables.size());
        for (size_t a = 0; a < cables.size(); ++a)
        {
            double f = cables[a].input_index >= 0 ? sim_->data.u(cables[a].input_index) : 0.0;
            if (cables[a].stiffness > 0.0 && static_cast<int>(a) < sim_->data.straight.length.size())
                f -= std::max(0.0, cables[a].stiffness * (sim_->data.straight.length(static_cast<int>(a)) - cables[a].rest_length));
            cable_forces_[a] = f;
        }
        const bool pushing = std::any_of(sim_->forces.begin(), sim_->forces.end(),
                                         [](const ContactForceSample& c) { return c.force.squaredNorm() > 0.0; });
        const bool expired = hold_sim_ >= 0.0 ? sim_->t - shown_at_sim_ > hold_sim_ : seconds_since(shown_at_) > CONTACT_HOLD;
        if (pushing || expired)
        {
            shown_ = sim_->forces;
            if (pushing) { shown_at_ = Clock::now(); shown_at_sim_ = sim_->t; }
        }
        if (!ok) run_ = false;
        return ok;
    }

    void App::update_profiler()
    {
        const RunStats& st = sim_->stats;
        const double n = static_cast<double>(st.steps - previous_.steps);
        if (n > 0.0)
        {
            const double a = 0.1;
            us_free_      += a * (1.0e6 * (st.timings.free_solve - previous_.timings.free_solve) / n - us_free_);
            us_collision_ += a * (1.0e6 * (st.timings.collision - previous_.timings.collision) / n - us_collision_);
            us_solve_     += a * (1.0e6 * (st.timings.solve - previous_.timings.solve) / n - us_solve_);
        }
        previous_ = st;
    }

    void App::solve_equilibrium()
    {
        run_ = false;
        eq_error_.clear();
        try
        {
            eq_result_ = sim_->solve_static(eq_method_ == 0 ? EquilibriumMethod::DampedNewton : EquilibriumMethod::TrustRegionDogleg, eq_ms_);
        }
        catch (const std::exception& e)
        {
            eq_error_ = e.what(); // e.g. inputs the static solve cannot hold
            eq_result_.reset();
        }
        viewer_->sync(sim_->data.q);
    }

    void App::update_pull()
    {
        if (const Viewer::Grab* g = viewer_->grab())
        {
            sim_->set_pull(g->joint, g->offset, g->target, pull_strength_);
            char text[64];
            std::snprintf(text, sizeof(text), "pull: %.3g N", sim_->pull_force());
            viewer_->set_pull_text(run_ ? text : "paused: press Space to pull");
        }
        else sim_->clear_pull();
    }

    // ---- unattended runs ----

    // Steps unthrottled and saves the 3D view at each requested time, with the camera (framebuffer
    // size, then the view-projection matrix by columns) for overlays.
    int App::run_snapshots()
    {
        std::vector<double> times = number_list(arg_text(args_, "snap"));
        std::sort(times.begin(), times.end());
        const std::string prefix = arg_text(args_, "snap_name", scene_->name);
        const fs::path dir("recordings");
        fs::create_directories(dir);
        for (const double t : times)
        {
            while (sim_->t < t - 1e-9 && sim_->error.empty()) step_and_show();
            viewer_->sync(sim_->data.q);
            camera_motion_.apply(*viewer_, sim_->t);
            char name[64];
            std::snprintf(name, sizeof(name), "_%.3f.png", t);
            viewer_->render(sim_->t, sim_->stats.steps); // settles the shadow map and the buffers
            viewer_->request_scene_shot((dir / (prefix + name)).string());
            viewer_->render(sim_->t, sim_->stats.steps);
            if (!sim_->error.empty()) std::cerr << "stopped at t = " << sim_->t << ": " << sim_->error << "\n";
        }
        std::ofstream cam(dir / (prefix + "_camera.txt"));
        cam << viewer_->last_framebuffer_size()[0] << ' ' << viewer_->last_framebuffer_size()[1] << '\n';
        for (const float v : viewer_->last_view_projection()) cam << std::setprecision(9) << v << ' ';
        cam << '\n';
        return sim_->error.empty() ? 0 : 1;
    }

    bool App::unattended_frame()
    {
        if (shot_state_ == 1) return false; // the frame after the request has been drawn
        if (record_state_ == 0)
        {
            viewer_->set_record_fps(static_cast<int>(arg_num(args_, "record_fps", 60)));
            viewer_->start_recording(arg_text(args_, "record"));
            record_state_ = 1;
            if (!viewer_->is_recording()) return false;
        }
        else if (record_state_ == 1 && (sim_->t >= scene_->T - 1e-9 || !sim_->error.empty()))
        {
            viewer_->stop_recording();
            if (!sim_->error.empty()) std::cerr << "recording stopped: " << sim_->error << std::endl;
            return false;
        }
        if (shot_state_ == 0 && (sim_->t >= arg_num(args_, "at", 2.0) || !sim_->error.empty()))
        {
            viewer_->request_screenshot(fs::path(arg_text(args_, "screenshot")).replace_extension(".png").string());
            shot_state_ = 1;
        }
        if (arg_flag(args_, "selftest") && seconds_since(scene_start_) > 2.0)
        {
            std::cout << "[selftest] " << entries_[static_cast<size_t>(current_)].name << ": " << frames_ << " frames, " << sim_->stats.steps
                      << " steps, t=" << sim_->t << " s, speed " << pacer_.achieved() << "x"
                      << (sim_->error.empty() ? "" : "  ERROR: " + sim_->error) << std::endl;
            int next = current_ + 1;
            while (next < static_cast<int>(entries_.size()) && !try_load(next))
            {
                std::cout << "[selftest] " << entries_[static_cast<size_t>(next)].name << ": skipped\n";
                missing_.reset();
                error_text_.clear();
                ++next;
            }
            if (next >= static_cast<int>(entries_.size())) return false;
            scene_start_ = Clock::now();
            frames_ = 0;
        }
        ++frames_;
        return true;
    }

    // ---- the loop ----

    int App::run()
    {
        if (arg_flag(args_, "snap")) return run_snapshots();
        if (arg_flag(args_, "screenshot")) shot_state_ = 0;
        if (arg_flag(args_, "record"))
        {
            record_state_ = 0;
            run_ = true;
        }
        std::vector<double> pull_at;
        if (arg_flag(args_, "pull_at"))
        {
            pull_at = number_list(arg_text(args_, "pull_at"));
            if (pull_at.size() != 4) throw std::invalid_argument("pull_at=x,y,dx,dy");
        }
        scene_start_ = Clock::now();
        std::cout << "Window open. Space run/pause, Right step, Backspace reset, - and = speed, R record, F1 help.\n";

        while (viewer_->is_open())
        {
            poll_download();
            if (unattended_ && !unattended_frame()) break;

            if (request_load_ >= 0)
            {
                const int index = request_load_;
                request_load_ = -1;
                request_reset_ = false;
                try_load(index);
            }
            if (request_reset_)
            {
                request_reset_ = false;
                reset();
            }
            if (viewer_->consume_coordinate_edit()) // a pose set with the sliders: adopted at rest, paused
            {
                run_ = false;
                sim_->set_pose(viewer_->q());
                shown_.clear();
            }
            if (request_equilibrium_)
            {
                request_equilibrium_ = false;
                solve_equilibrium();
            }
            if (!pull_at.empty() && frames_ > 3 && !viewer_->grab())
            {
                viewer_->set_pull_mode(true);
                if (!viewer_->grab_at(pull_at[0], pull_at[1], pull_at[0] + pull_at[2], pull_at[1] + pull_at[3]))
                    std::cout << "pull_at: nothing to pull there\n";
                else
                    std::cout << "pull_at: joint " << viewer_->grab()->joint << " at " << viewer_->grab()->point.transpose() << "\n";
                pull_at.clear();
            }
            update_pull();

            bool stepped = false;
            if (run_)
                stepped = pacer_.frame(sim_->dt, [this] { return step_and_show(); }) > 0.0 || !run_;
            else
            {
                pacer_.restart();
                if (request_step_ && sim_->error.empty()) stepped = step_and_show();
            }
            request_step_ = false;
            if (stepped)
            {
                viewer_->sync(sim_->data.q);
                update_profiler();
            }
            if (request_shot_)
            {
                request_shot_ = false;
                for (int n = 1;; ++n)
                {
                    const fs::path file = fs::path("recordings") / (scene_->name + "_" + std::to_string(n) + ".png");
                    if (fs::exists(file)) continue;
                    viewer_->request_screenshot(file.string());
                    status_ = "saved " + fs::absolute(file).string();
                    break;
                }
            }
            update_info();
            camera_motion_.apply(*viewer_, sim_->t);
            viewer_->render(sim_->t, sim_->stats.steps);
        }
        return 0;
    }
}
