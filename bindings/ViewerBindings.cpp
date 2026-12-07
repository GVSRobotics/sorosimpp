// Python class Viewer: the OpenGL viewer (sorosimpp/viz/Viewer.hpp) of a Simulation.
// Built only with the viewer's packages (SOROSIMPP_HAVE_VIEWER).

#include "Bindings.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/string.h>

#include "sorosimpp/Simulation.hpp"
#include "sorosimpp/parsing/PackageMap.hpp"
#include "sorosimpp/viz/HurdfVisuals.hpp"
#include "sorosimpp/viz/Viewer.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace Eigen;

namespace nb = nanobind;
using namespace sorosimpp;
using namespace nb::literals;

namespace
{
    using Matrix = Eigen::Matrix<double, Dynamic, Dynamic, RowMajor>;

    bool viewer_exists = false; // the imgui context is global: one viewer at a time

    class PyViewer
    {
        public:
            PyViewer(nb::handle simulation, int width, int height, const std::string& title) : simulation_(simulation)
            {
                if (width < 1 || height < 1) throw std::invalid_argument("width and height must be positive");
                if (viewer_exists) throw std::runtime_error("another Viewer is open; close() it first");
                with_simulation(simulation_, [&](Simulation& sim)
                {
                    warn_missing_meshes(sim.world());
                    visuals_ = load_world_visuals(sim.world(), package_dirs(simulation_), /*skip_missing_meshes=*/true);
                    const CollisionModel* collision = sim.collision_model();
                    viewer_ = std::make_unique<Viewer>(sim.model(), std::vector<RigidBodySegment>{},
                                                       std::vector<RigidHub>{}, visuals_.instances, 20, width, height,
                                                       title, collision);
                    viewer_->set_light_follows_camera();
                    viewer_->set_floor_visible(collision && !collision->pairs.empty());
                    viewer_->set_pull_text("pulling works in sorosimulate only");
                    set_labels(sim);
                    copy_state(sim);
                });
                viewer_exists = true;
                viewer_->sync(q_);
                viewer_->frame_model();
            }

            ~PyViewer()
            {
                // The OpenGL objects belong to the thread of the window: elsewhere they are left alone.
                if (viewer_ && std::this_thread::get_id() != thread_) (void)viewer_.release();
                else destroy();
            }

            PyViewer(const PyViewer&) = delete;
            PyViewer& operator=(const PyViewer&) = delete;

            bool is_open() const { return viewer_ && viewer_->is_open(); }

            void close()
            {
                if (!viewer_) return;
                check_thread();
                destroy();
            }

            bool update()
            {
                if (!is_open()) return false;
                check_thread();
                sync_now();
                render();
                return is_open();
            }

            void show()
            {
                require_open();
                sync_now();
                loop();
            }

            void play(const Ref<const Matrix>& q, const VectorXd& t)
            {
                require_open();
                require_size(q.cols(), q_.size(), "a row of q");
                require_size(t.size(), q.rows(), "t");
                if (t.size() < 2) throw std::invalid_argument("play: needs at least 2 samples");
                viewer_->set_live_contacts(nullptr); // those of the current state, not of the samples
                viewer_->set_live_cable_forces(nullptr);
                viewer_->set_trajectory(q.transpose(), (t.array() - t(0)).matrix());
                loop();
            }

            void screenshot(const std::filesystem::path& path, bool panels)
            {
                require_open();
                if (path.extension() != ".png") throw std::invalid_argument("screenshot: the file must end in .png");
                const std::filesystem::path folder = std::filesystem::absolute(path).parent_path();
                if (!std::filesystem::is_directory(folder))
                    throw std::invalid_argument("screenshot: no such folder: " + folder.string());
                sync_now();
                render(); // settles the shadow map and the panels
                if (panels) viewer_->request_screenshot(path.string());
                else viewer_->request_scene_shot(path.string());
                render();
            }

        private:
            void destroy()
            {
                if (!viewer_) return;
                viewer_.reset();
                viewer_exists = false;
            }

            void check_thread() const
            {
                if (std::this_thread::get_id() != thread_)
                    throw std::runtime_error("use a Viewer only in the thread that made it");
            }

            void require_open() const
            {
                if (!is_open()) throw std::runtime_error("the viewer is closed");
                check_thread();
            }

            void warn_missing_meshes(const LoadedWorld& world) const
            {
                int n_missing = 0;
                std::string first;
                const auto check = [&](const auto& visuals, const std::string& path)
                {
                    for (const HurdfVisualSpec& v : visuals)
                        if (v.kind == HurdfVisualSpec::Kind::Mesh
                            && resolve_resource(v.mesh, std::filesystem::path(path).parent_path(),
                                               package_dirs(simulation_)).empty()
                            && n_missing++ == 0)
                            first = v.mesh;
                };
                for (const RobotInfo& r : world.robots) check(r.visuals, r.path);
                check(world.visuals, world.path);
                if (n_missing == 0) return;
                const std::string text = std::to_string(n_missing) + " visual mesh(es) not found and not shown, the first "
                                         + first + "; give Simulation the folder of the package in package_dirs";
                if (PyErr_WarnEx(PyExc_UserWarning, text.c_str(), 1) != 0) throw nb::python_error();
            }

            void copy_state(Simulation& sim)
            {
                q_ = sim.q();
                time_ = sim.time();
                contacts_ = sim.contacts();
                // Force of each straight cable, with its spring's (< 0: tension).
                const LinkageData& data = sim.data();
                const auto& cables = sim.model().straight_actuators;
                cable_forces_.resize(cables.size());
                for (size_t a = 0; a < cables.size(); ++a)
                {
                    double f = cables[a].input_index >= 0 ? data.u(cables[a].input_index) : 0.0;
                    if (cables[a].stiffness > 0.0 && static_cast<Index>(a) < data.straight.length.size())
                        f -= std::max(0.0, cables[a].stiffness
                                               * (data.straight.length(static_cast<Index>(a)) - cables[a].rest_length));
                    cable_forces_[a] = f;
                }
                if (!live_)
                {
                    live_ = true;
                    viewer_->set_live_contacts(sim.collision_model() ? &contacts_ : nullptr);
                    viewer_->set_live_cable_forces(&cable_forces_);
                }
            }

            void sync_now()
            {
                with_simulation(simulation_, [&](Simulation& sim) { copy_state(sim); });
                viewer_->sync(q_);
            }

            // Waits for the monitor: without the GIL.
            void render()
            {
                nb::gil_scoped_release release;
                viewer_->render(time_);
            }

            void loop()
            {
                while (viewer_->is_open())
                {
                    render();
                    if (PyErr_CheckSignals() != 0) // Ctrl-C
                    {
                        viewer_->clear_trajectory();
                        live_ = false;
                        throw nb::python_error();
                    }
                }
            }

            // Names and joint limits for the panel's coordinate sliders.
            void set_labels(const Simulation& sim)
            {
                const Linkage& model = sim.model();
                const auto& robots = sim.world().robots;
                std::vector<std::string> names(static_cast<size_t>(model.num_rods()));
                VectorXd lower = VectorXd::Zero(model.dof()), upper = VectorXd::Zero(model.dof());
                for (const RobotInfo& r : robots)
                {
                    const std::string prefix = robots.size() > 1 ? r.name + "/" : "";
                    for (const HurdfJoint& j : r.joints)
                    {
                        if (!j.movable || j.rod < 0) continue;
                        names[static_cast<size_t>(j.rod)] = prefix + j.name;
                        if (j.lower < j.upper && (j.type == "revolute" || j.type == "prismatic"))
                        {
                            lower(j.q) = j.lower;
                            upper(j.q) = j.upper;
                        }
                    }
                    for (const auto& [link, rod] : r.soft_link_rods) names[static_cast<size_t>(rod)] = prefix + link;
                    for (int i = r.rod_begin; i < r.rod_end; ++i) // a floating base is no joint of the file
                        if (names[static_cast<size_t>(i)].empty() && model.rods[static_cast<size_t>(i)].n_dof > 0)
                            names[static_cast<size_t>(i)] = prefix + r.root + " (base)";
                }
                viewer_->set_coordinate_labels(std::move(names), std::move(lower), std::move(upper));
            }

            nb::handle simulation_; // kept alive by the Python object
            std::thread::id thread_ = std::this_thread::get_id();
            // Copies of the simulation's state, which the viewer points to while it draws.
            VectorXd q_;
            double time_ = 0.0;
            bool live_ = false; // the viewer shows contacts_ and cable_forces_
            std::vector<ContactForceSample> contacts_;
            std::vector<double> cable_forces_;
            HurdfVisuals visuals_;
            std::unique_ptr<Viewer> viewer_; // last: goes before what it points to
    };
}

void sorosimpp::bind_viewer(nb::module_& m)
{
    nb::class_<PyViewer>(m, "Viewer",
        "A window that shows a Simulation: the viewer of sorosimulate.\n\n"
        "Left-drag orbits, right-drag pans, the wheel zooms, R records a video (needs ffmpeg). The panels have\n"
        "the display options. One viewer at a time, used in the thread that made it.")
        .def("__init__",
             [](PyViewer* self, nb::object simulation, int width, int height, const std::string& title)
             { new (self) PyViewer(simulation, width, height, title); },
             "simulation"_a, nb::kw_only(), "width"_a = 1280, "height"_a = 800, "title"_a = "SoRoSim++",
             nb::keep_alive<1, 2>(),
             nb::sig("def __init__(self, simulation: Simulation, *, width: int = 1280, height: int = 800, "
                     "title: str = 'SoRoSim++') -> None"),
             "Open a window on the simulation. Visual meshes that are not found are left out, with a warning.")
        .def_prop_ro("is_open", &PyViewer::is_open, "False once the window is closed.")
        .def("update", &PyViewer::update,
             "Draw the simulation's current state and handle the mouse and keyboard; waits for the monitor's next\n"
             "frame. Returns is_open. Call it in a loop with step or run.")
        .def("show", &PyViewer::show,
             "Show the current state until the window is closed. The panel's sliders move the drawn robot only,\n"
             "not the simulation.")
        .def("play", &PyViewer::play, "q"_a, "t"_a,
             "Play a trajectory in a loop, in real time, until the window is closed: q (n, n_dof) and t (n,) in s,\n"
             "as rollout returns them.")
        .def("screenshot", &PyViewer::screenshot, "path"_a, nb::kw_only(), "panels"_a = false,
             "Save the current state as a PNG: the 3D view, or with panels the whole window.")
        .def("close", &PyViewer::close, "Close the window.")
        .def("__enter__", [](nb::object self) { return self; })
        .def("__exit__", [](PyViewer& self, nb::args) { self.close(); });
}
