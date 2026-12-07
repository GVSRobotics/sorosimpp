// Python class Simulation: the engine's Simulation (sorosimpp/Simulation.hpp) with held
// commands in place of callbacks, so no step calls back into Python.

#include "Bindings.hpp"

#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/eigen/dense.h>

#include "sorosimpp/Simulation.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"
#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using namespace Eigen;

namespace nb = nanobind;
using namespace sorosimpp;
using namespace nb::literals;

namespace
{
    using Matrix = Eigen::Matrix<double, Dynamic, Dynamic, RowMajor>;
    using Points = Eigen::Matrix<double, Dynamic, 3, RowMajor>;
    using MatrixIn = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using MatrixOut = nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using Paths = std::vector<std::filesystem::path>;
    using Vec3 = std::array<double, 3>;
    using Controls = std::map<std::string, std::string>;

    // What drives the motion-controlled coordinates (full-dof vectors, held).
    struct Commands
    {
        std::optional<VectorXd> q, qd;
    };

    struct State
    {
        std::unique_ptr<SimulationState> state;
        Commands commands;
    };

    struct Contacts
    {
        VectorXi geometry_A, geometry_B;
        std::vector<std::string> name_A, name_B;
        Points position, normal, force, moment;
        VectorXd depth;
    };

    struct Equilibrium
    {
        bool converged = false;
        std::string status;
        int iterations = 0;
        double force_norm = 0.0, constraint_norm = 0.0;
        VectorXd q, u;
    };

    JointControl joint_control(const std::string& joint, const std::string& name)
    {
        if (name == "passive") return JointControl::Passive;
        if (name == "motion") return JointControl::Motion;
        if (name == "effort") return JointControl::Effort;
        throw std::invalid_argument("control of " + joint + " must be 'passive', 'motion' or 'effort', not '" + name
                                    + "'");
    }

    std::map<std::string, JointControl> joint_controls(const Controls& control)
    {
        std::map<std::string, JointControl> out;
        for (const auto& [joint, name] : control) out[joint] = joint_control(joint, name);
        return out;
    }

    std::unique_ptr<Simulation> load(const std::filesystem::path& path, const Paths& package_dirs,
                                     const Controls& control, const std::map<std::string, Matrix4d>& poses,
                                     const std::optional<Matrix4d>& base_pose, const std::optional<bool>& floating_base,
                                     const std::optional<Vec3>& gravity, const std::optional<bool>& collision,
                                     const std::optional<bool>& self_collision, const std::optional<bool>& joint_limits)
    {
        require_file(path);
        const std::string file = path.string();
        if (is_world_file(file))
        {
            if (base_pose || floating_base || gravity || collision || self_collision || joint_limits)
                throw std::invalid_argument("base_pose, floating_base, gravity, collision, self_collision and "
                                            "joint_limits are options of a robot file; a world file sets them itself");
            WorldOptions options;
            options.package_dirs = package_dirs;
            options.control = joint_controls(control);
            options.poses = poses;
            return std::make_unique<Simulation>(file, options);
        }
        if (!poses.empty())
            throw std::invalid_argument("poses is an option of a world file; give base_pose");
        HurdfOptions options;
        options.package_dirs = package_dirs;
        options.control = joint_controls(control);
        if (base_pose) options.base_pose = *base_pose;
        if (floating_base) options.floating_base = *floating_base;
        if (gravity) options.gravity = Map<const Vector3d>(gravity->data());
        if (collision) options.collision = *collision;
        if (self_collision) options.self_collision = *self_collision;
        if (joint_limits) options.joint_limits = *joint_limits;
        return std::make_unique<Simulation>(file, options);
    }

    const char* status_name(EquilibriumStatus status)
    {
        switch (status)
        {
            case EquilibriumStatus::Converged: return "converged";
            case EquilibriumStatus::MaxIterations: return "max_iterations";
            case EquilibriumStatus::SingularJacobian: return "singular_jacobian";
            case EquilibriumStatus::StepFailed: return "step_failed";
            case EquilibriumStatus::NonFinite: return "non_finite";
        }
        return "unknown";
    }

    class PySimulation
    {
        public:
            PySimulation(std::unique_ptr<Simulation> simulation, Paths package_dirs)
                : sim_(std::move(simulation)), package_dirs_(std::move(package_dirs))
            {
                sim_->options().imex.recover_inputs = true; // u shows the holding efforts
                const LoadedWorld& world = sim_->world();
                geometry_names_.resize(world.collision.geometries.size());
                auto add = [&](const std::string& name, const std::vector<int>& geometries)
                {
                    for (int g : geometries) geometry_names_.at(g) = name;
                };
                for (const RobotInfo& r : world.robots)
                    for (const auto& [link, geometries] : r.link_geometries) add(r.name + "/" + link, geometries);
                for (const auto& [name, geometries] : world.environment_geometries) add(name, geometries);

                const int n = world.linkage.num_actuators();
                input_names_.resize(n);
                auto name = [&](int u, const std::string& text)
                {
                    if (u >= 0 && u < n && input_names_[u].empty()) input_names_[u] = text;
                };
                for (const RobotInfo& r : world.robots)
                {
                    for (const HurdfJoint& j : r.joints)
                    {
                        if (j.u < 0) continue;
                        const std::vector<int>& us = world.linkage.rods[j.rod].input_indices;
                        for (size_t k = 0; k < us.size(); ++k)
                            name(us[k], r.name + "/" + j.name + (us.size() > 1 ? "[" + std::to_string(k) + "]" : ""));
                    }
                    for (const HurdfStraightActuator& a : r.straight_actuators)
                        if (!a.input.empty() || !a.name.empty())
                            name(a.u, r.name + "/" + (a.input.empty() ? a.name : a.input));
                    for (const auto& [link, rod] : r.soft_link_rods)
                    {
                        const std::vector<int>& us = world.linkage.rods[rod].input_indices;
                        for (size_t k = 0; k < us.size(); ++k)
                            name(us[k], r.name + "/" + link + "[" + std::to_string(k) + "]");
                    }
                }
                for (int i = 0; i < n; ++i) name(i, "u[" + std::to_string(i) + "]");
            }

            // Read access without the lock: sizes, names, views.
            Simulation& raw() { return *sim_; }
            const Simulation& raw() const { return *sim_; }
            const Paths& package_dirs() const { return package_dirs_; }

            // Exclusive use of the simulation while a call runs: the GIL is released in the
            // long ones, so another thread could enter.
            class Lock
            {
                public:
                    explicit Lock(PySimulation& s) : s_(s)
                    {
                        if (s_.busy_.exchange(true))
                            throw std::runtime_error("this Simulation is running in another thread; use one per thread");
                    }
                    ~Lock() { s_.busy_ = false; }
                    Lock(const Lock&) = delete;
                    Lock& operator=(const Lock&) = delete;
                    Simulation* operator->() { return s_.sim_.get(); }
                    Simulation& operator*() { return *s_.sim_; }

                private:
                    PySimulation& s_;
            };

            // Lets Ctrl-C end a long call; called with the GIL released.
            class Interrupt
            {
                public:
                    void check()
                    {
                        if ((++n_calls_ & 15) != 0) return;
                        const auto now = std::chrono::steady_clock::now();
                        if (now - last_ < std::chrono::milliseconds(100)) return;
                        last_ = now;
                        nb::gil_scoped_acquire gil;
                        if (PyErr_CheckSignals() != 0) throw nb::python_error();
                    }

                private:
                    unsigned n_calls_ = 0;
                    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
            };

            void step(long long n)
            {
                if (n < 0) throw std::invalid_argument("step: n must not be negative");
                Lock sim(*this);
                nb::gil_scoped_release release;
                Interrupt interrupt;
                for (long long i = 0; i < n; ++i)
                {
                    sim->step();
                    interrupt.check();
                }
            }

            void run(double T)
            {
                if (!(T >= 0.0)) throw std::invalid_argument("run: T must not be negative");
                step(std::llround(T / sim_->options().dt));
            }

            void reset()
            {
                Lock sim(*this);
                set_commands({});
                sim->reset();
            }

            void set_initial_state(const VectorXd& q, const VectorXd& qd)
            {
                Lock sim(*this);
                require_size(q.size(), sim->model().dof(), "q");
                require_size(qd.size(), sim->model().dof(), "qd");
                set_commands({});
                sim->set_initial_state(q, qd);
            }

            void set_state(const VectorXd& q, const VectorXd& qd)
            {
                Lock sim(*this);
                require_size(q.size(), sim->model().dof(), "q");
                require_size(qd.size(), sim->model().dof(), "qd");
                SimulationState s = sim->save_state();
                s.q = q;
                s.qd = qd;
                s.qdd.setZero();
                s.lambda.setZero();
                sim->load_state(s);
            }

            State save_state()
            {
                Lock sim(*this);
                return State{std::unique_ptr<SimulationState>(new SimulationState(sim->save_state())), commands_};
            }

            void load_state(const State& s)
            {
                Lock sim(*this);
                if (s.state->q.size() != sim->q().size())
                    throw std::invalid_argument("load_state: the state is from another model");
                sim->load_state(*s.state);
                set_commands(s.commands);
            }

            void set_position_command(const std::optional<VectorXd>& q)
            {
                Lock sim(*this);
                if (q) require_size(q->size(), sim->model().dof(), "q");
                set_commands({q, commands_.qd});
            }

            void set_velocity_command(const std::optional<VectorXd>& qd)
            {
                Lock sim(*this);
                if (qd) require_size(qd->size(), sim->model().dof(), "qd");
                set_commands({commands_.q, qd});
            }

            // u is N x n_inputs, each row held for `substeps` steps; sample k is the state after row k - 1.
            void rollout(const MatrixIn& u, int substeps, const std::optional<MatrixIn>& displacement,
                         const std::optional<MatrixIn>& velocity, MatrixOut& q_out, MatrixOut& qd_out,
                         MatrixOut& u_out, VectorXd& t)
            {
                Lock sim(*this);
                const Linkage& model = sim->model();
                const Index N = static_cast<Index>(u.shape(0)), n = model.dof(), n_act = model.num_actuators();
                if (substeps < 1) throw std::invalid_argument("rollout: substeps must be at least 1");
                check_shape(u.shape(0), u.shape(1), N, n_act, "u");
                if (displacement) check_shape(displacement->shape(0), displacement->shape(1), N, n_act, "displacement");
                if (velocity) check_shape(velocity->shape(0), velocity->shape(1), N, n, "velocity");
                check_shape(q_out.shape(0), q_out.shape(1), N + 1, n, "q_out");
                check_shape(qd_out.shape(0), qd_out.shape(1), N + 1, n, "qd_out");
                check_shape(u_out.shape(0), u_out.shape(1), N + 1, n_act, "u_out");
                if (velocity && commands_.q)
                    throw std::invalid_argument("rollout: a position command is set and wins over velocity; "
                                                "remove it with set_position_command(None)");
                t.resize(N + 1);

                Map<const Matrix> U(u.data(), N, n_act);
                Map<Matrix> Q(q_out.data(), N + 1, n), Qd(qd_out.data(), N + 1, n), Uo(u_out.data(), N + 1, n_act);
                LinkageData& data = sim->data();
                auto write = [&](Index k)
                {
                    Q.row(k) = data.q.transpose();
                    Qd.row(k) = data.qd.transpose();
                    Uo.row(k) = data.u.transpose();
                    t(k) = sim->time();
                };
                if (velocity) set_commands({std::nullopt, VectorXd(VectorXd::Zero(n))});

                nb::gil_scoped_release release;
                Interrupt interrupt;
                write(0);
                for (Index k = 0; k < N; ++k)
                {
                    for (int i : model.dof_partition.given_inputs) data.u(i) = U(k, i);
                    if (displacement)
                        data.actuator_displacement_command =
                            Map<const VectorXd>(displacement->data() + k * n_act, n_act);
                    if (velocity) *commands_.qd = Map<const VectorXd>(velocity->data() + k * n, n);
                    for (int s = 0; s < substeps; ++s)
                    {
                        sim->step();
                        interrupt.check();
                    }
                    write(k + 1);
                }
            }

            Contacts contacts()
            {
                Lock sim(*this);
                const auto& samples = sim->contacts();
                const Index n = static_cast<Index>(samples.size());
                Contacts c;
                c.geometry_A.resize(n);
                c.geometry_B.resize(n);
                c.depth.resize(n);
                for (Points* p : {&c.position, &c.normal, &c.force, &c.moment}) p->resize(n, 3);
                for (Index i = 0; i < n; ++i)
                {
                    const ContactForceSample& s = samples[static_cast<size_t>(i)];
                    c.geometry_A(i) = s.geometry_A;
                    c.geometry_B(i) = s.geometry_B;
                    c.name_A.push_back(geometry_names_.at(s.geometry_A));
                    c.name_B.push_back(geometry_names_.at(s.geometry_B));
                    c.position.row(i) = s.point.transpose();
                    c.normal.row(i) = s.normal.transpose();
                    c.force.row(i) = s.force.transpose();
                    c.moment.row(i) = s.moment.transpose();
                    c.depth(i) = s.depth;
                }
                return c;
            }

            // Runs f with an unknown link name raised as ValueError.
            template <class F>
            static auto named(F&& f)
            {
                try
                {
                    return f();
                }
                catch (const std::invalid_argument&)
                {
                    throw;
                }
                catch (const std::runtime_error& e)
                {
                    throw std::invalid_argument(e.what());
                }
            }

            // The first index and the count in q (rods) of "robot/joint" or a soft "robot/link".
            std::pair<int, int> coordinates(const std::string& name) const
            {
                const Linkage::RodNode& rod = sim_->model().rods[find_rod(name)];
                return {rod.q_start, rod.n_dof};
            }

            std::vector<std::string> link_names() const
            {
                std::vector<std::string> out;
                for (const RobotInfo& r : sim_->world().robots)
                {
                    for (const auto& [link, rod] : r.link_rods) out.push_back(r.name + "/" + link);
                    for (const auto& [link, rod] : r.soft_link_rods)
                        if (!r.link_rods.count(link)) out.push_back(r.name + "/" + link);
                }
                return out;
            }

            std::vector<std::string> joint_names() const
            {
                std::vector<std::string> out;
                for (const RobotInfo& r : sim_->world().robots)
                    for (const HurdfJoint& j : r.joints)
                        if (j.movable) out.push_back(r.name + "/" + j.name);
                return out;
            }

            const std::vector<std::string>& geometry_names() const { return geometry_names_; }
            const std::vector<std::string>& input_names() const { return input_names_; }

            // A second workspace at the current state, so the functions below leave the simulation as it is.
            LinkageData& scratch(const std::optional<VectorXd>& q, const std::optional<VectorXd>& qd,
                                 const std::optional<VectorXd>& u)
            {
                const Linkage& model = sim_->model();
                if (!scratch_) scratch_.reset(new LinkageData(model));
                const LinkageData& d = sim_->data();
                LinkageData& s = *scratch_;
                if (q) require_size(q->size(), model.dof(), "q");
                if (qd) require_size(qd->size(), model.dof(), "qd");
                if (u) require_size(u->size(), model.num_actuators(), "u");
                s.q = q ? *q : d.q;
                s.qd = qd ? *qd : d.qd;
                s.u = u ? *u : d.u;
                s.qdd = d.qdd;
                s.lambda = d.lambda;
                s.point_wrench_values = d.point_wrench_values;
                s.actuator_displacement_command = d.actuator_displacement_command;
                s.external_wrench = d.external_wrench;
                s.applied_wrenches.back().joint = d.applied_wrenches.back().joint;
                return s;
            }

            MatrixXd mass_matrix_at(const std::optional<VectorXd>& q)
            {
                Lock sim(*this);
                return mass_matrix(sim->model(), scratch(q, {}, {}));
            }

            VectorXd gravity_at(const std::optional<VectorXd>& q)
            {
                Lock sim(*this);
                return gravity_forces(sim->model(), scratch(q, {}, {}));
            }

            VectorXd inverse_dynamics_at(const VectorXd& qdd, const std::optional<VectorXd>& q,
                                       const std::optional<VectorXd>& qd, const std::optional<VectorXd>& u)
            {
                Lock sim(*this);
                require_size(qdd.size(), sim->model().dof(), "qdd");
                LinkageData& d = scratch(q, qd, u);
                d.qdd = qdd;
                inverse_dynamics(sim->model(), d);
                return d.ID;
            }

            VectorXd forward_dynamics_at(const std::optional<VectorXd>& u, const std::optional<VectorXd>& q,
                                       const std::optional<VectorXd>& qd)
            {
                Lock sim(*this);
                return forward_dynamics(sim->model(), scratch(q, qd, u));
            }

            MatrixXd actuation_matrix_at(const std::optional<VectorXd>& q)
            {
                Lock sim(*this);
                LinkageData& d = scratch(q, {}, {});
                forward_pose(sim->model(), d);
                compute_actuation_matrix(sim->model(), d);
                return d.B;
            }

            Equilibrium equilibrium(const std::optional<VectorXd>& q0, const std::optional<VectorXd>& u,
                                    const std::optional<VectorXd>& displacement, const std::string& method,
                                    double force_tolerance, double constraint_tolerance, int max_iterations,
                                    bool ignore_contact)
            {
                Lock sim(*this);
                const Linkage& model = sim->model();
                if (sim->collision_model() && !ignore_contact)
                    throw std::invalid_argument(
                        "equilibrium: the static solve has no contact and this simulation has collision pairs; "
                        "pass ignore_contact=True, or load the robot with collision=False");
                if (model.num_joint_limits() > 0)
                    throw std::invalid_argument("equilibrium: the static solve has no joint limits; load the robot "
                                                "with joint_limits=False");
                if (model.has_unilateral_length_control())
                    throw std::invalid_argument("equilibrium: the static solve has no unilateral length-controlled "
                                                "actuators");
                EquilibriumOptions options;
                if (method == "dogleg")
                    options.method = EquilibriumMethod::TrustRegionDogleg;
                else if (method != "newton")
                    throw std::invalid_argument("equilibrium: method must be 'newton' or 'dogleg', not '" + method + "'");
                options.force_tolerance = force_tolerance;
                options.constraint_tolerance = constraint_tolerance;
                options.max_iterations = max_iterations;

                LinkageData& d = scratch(q0, {}, u);
                d.lambda.setZero();
                if (displacement)
                {
                    require_size(displacement->size(), model.num_actuators(), "displacement");
                    d.actuator_displacement_command = *displacement;
                }
                EquilibriumResult r;
                {
                    nb::gil_scoped_release release;
                    if (!equilibrium_) equilibrium_.reset(new EquilibriumWorkspace(model));
                    r = solve_equilibrium(model, d, *equilibrium_, options);
                }
                return {r.converged, status_name(r.status), r.iterations, r.force_norm, r.constraint_norm, d.q, d.u};
            }

        private:
            static void check_shape(size_t rows, size_t cols, Index r, Index c, const char* name)
            {
                if (rows != static_cast<size_t>(r) || cols != static_cast<size_t>(c))
                    throw std::invalid_argument(std::string("rollout: ") + name + " must have shape ("
                                                + std::to_string(r) + ", " + std::to_string(c) + "), not ("
                                                + std::to_string(rows) + ", " + std::to_string(cols) + ")");
            }

            // Robots' joints and soft links, by "robot/name" or a bare name of one robot only.
            int find_rod(const std::string& name) const
            {
                int found = -1, count = 0;
                for (const RobotInfo& r : sim_->world().robots)
                {
                    auto add = [&](const std::string& part, int rod)
                    {
                        if (name != part && name != r.name + "/" + part) return;
                        if (rod == found) return;
                        found = rod;
                        ++count;
                    };
                    for (const HurdfJoint& j : r.joints)
                        if (j.movable && j.rod >= 0) add(j.name, j.rod);
                    for (const auto& [link, rod] : r.soft_link_rods) add(link, rod);
                }
                if (count == 0) throw std::invalid_argument("no movable joint or soft link named " + name);
                if (count > 1) throw std::invalid_argument(name + " is ambiguous: use robot/name");
                return found;
            }

            void set_commands(Commands commands)
            {
                commands_ = std::move(commands);
                StepInputs& in = sim_->inputs();
                in.q_cmd = nullptr;
                in.inputs = nullptr;
                if (commands_.q)
                    in.q_cmd = [this](double, VectorXd& q)
                    {
                        for (int i : sim_->model().dof_partition.driven_dofs) q(i) = (*commands_.q)(i);
                    };
                if (commands_.qd)
                    in.inputs = [this](double, GeneralizedData& d)
                    {
                        for (int i : sim_->model().dof_partition.driven_dofs) d.qd(i) = (*commands_.qd)(i);
                    };
            }

            std::unique_ptr<Simulation> sim_;
            Paths package_dirs_;
            std::atomic<bool> busy_{false};
            Commands commands_;
            std::vector<std::string> geometry_names_, input_names_;
            std::unique_ptr<LinkageData> scratch_;
            std::unique_ptr<EquilibriumWorkspace> equilibrium_;
    };

    using Handle = nb::handle_t<PySimulation>;
    Simulation& simulation(Handle h) { return nb::cast<PySimulation&>(h).raw(); }

    MatrixOut new_matrix(size_t rows, size_t cols)
    {
        double* data = new double[rows * cols + 1];
        nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        return MatrixOut(data, {rows, cols}, owner);
    }
}

void sorosimpp::with_simulation(nb::handle simulation, const std::function<void(Simulation&)>& f)
{
    if (!nb::isinstance<PySimulation>(simulation)) throw nb::type_error("expected a Simulation");
    PySimulation::Lock sim(nb::cast<PySimulation&>(simulation));
    f(*sim);
}

const std::vector<std::filesystem::path>& sorosimpp::package_dirs(nb::handle simulation)
{
    return nb::cast<PySimulation&>(simulation).package_dirs();
}

void sorosimpp::bind_simulation(nb::module_& m)
{
    nb::class_<Energy>(m, "Energy", "Energies (J).")
        .def_ro("kinetic", &Energy::kinetic, "Kinetic energy (J).")
        .def_ro("gravitational", &Energy::gravitational, "Potential energy of gravity (J), zero at the world origin.")
        .def_ro("elastic", &Energy::elastic, "Elastic energy of soft links, joint springs and elastic cables (J).")
        .def_prop_ro("potential", &Energy::potential, "gravitational + elastic (J).")
        .def_prop_ro("total", &Energy::total, "kinetic + gravitational + elastic (J).")
        .def("__repr__", [](const Energy& e)
             {
                 return "Energy(kinetic=" + std::to_string(e.kinetic) + ", gravitational="
                        + std::to_string(e.gravitational) + ", elastic=" + std::to_string(e.elastic) + ")";
             });

    nb::class_<Contacts>(m, "Contacts",
                         "The contact points of a step, n of them; world axes. Forces act on geometry B; geometry A "
                         "takes the opposite.")
        .def_ro("geometry_A", &Contacts::geometry_A, "Geometry A of each point (n,): index into geometry_names.")
        .def_ro("geometry_B", &Contacts::geometry_B, "Geometry B of each point (n,).")
        .def_ro("name_A", &Contacts::name_A, "The link ('robot/link') or fixed model of geometry A, n names.")
        .def_ro("name_B", &Contacts::name_B, "The link or fixed model of geometry B, n names.")
        .def_ro("position", &Contacts::position, "Contact points (n, 3), m.")
        .def_ro("normal", &Contacts::normal, "Unit normals from A toward B (n, 3).")
        .def_ro("force", &Contacts::force, "Contact forces on B (n, 3), N.")
        .def_ro("moment", &Contacts::moment, "Contact couples (rolling, spinning) on B (n, 3), N m.")
        .def_ro("depth", &Contacts::depth, "Penetration (n,), m, > 0 overlapping.")
        .def("__len__", [](const Contacts& c) { return c.depth.size(); })
        .def("__repr__", [](const Contacts& c) { return "Contacts(" + std::to_string(c.depth.size()) + " points)"; });

    nb::class_<State>(m, "SimulationState", "A state saved by Simulation.save_state.")
        .def_prop_ro("time", [](const State& s) { return s.state->time; }, "Time (s).")
        .def_prop_ro("q", [](const State& s) -> VectorXd { return s.state->q; }, "Generalized coordinates (copy).")
        .def_prop_ro("qd", [](const State& s) -> VectorXd { return s.state->qd; }, "Their velocities (copy).")
        .def_prop_ro("u", [](const State& s) -> VectorXd { return s.state->u; }, "Inputs (copy).");

    nb::class_<Equilibrium>(m, "EquilibriumResult", "Result of Simulation.equilibrium.")
        .def_ro("converged", &Equilibrium::converged, "Whether both tolerances are met.")
        .def_ro("status", &Equilibrium::status,
                "'converged', 'max_iterations', 'singular_jacobian', 'step_failed' or 'non_finite'.")
        .def_ro("iterations", &Equilibrium::iterations, "Iterations taken.")
        .def_ro("force_norm", &Equilibrium::force_norm, "Largest generalized force imbalance (N m, N, N m^2, ...).")
        .def_ro("constraint_norm", &Equilibrium::constraint_norm, "Largest closure or length error (rad, m).")
        .def_ro("q", &Equilibrium::q, "Coordinates of the last iterate.")
        .def_ro("u", &Equilibrium::u, "Inputs, with the solved ones.")
        .def("__repr__", [](const Equilibrium& r)
             { return "EquilibriumResult(" + r.status + ", iterations=" + std::to_string(r.iterations) + ")"; });

    nb::class_<PySimulation>(m, "Simulation",
        "A robot or world file, loaded and stepped with the file's settings.\n\n"
        "SI units, world axes; twists and wrenches are ordered [angular; linear]. Links are named\n"
        "'robot/link', or by the bare link name when one robot has it. Use one Simulation per thread:\n"
        "step, run, rollout and equilibrium release the GIL.")
        .def("__init__",
             [](PySimulation* self, const std::filesystem::path& path, const Paths& package_dirs,
                const Controls& control, const std::map<std::string, Matrix4d>& poses,
                const std::optional<Matrix4d>& base_pose, const std::optional<bool>& floating_base,
                const std::optional<Vec3>& gravity, const std::optional<bool>& collision,
                const std::optional<bool>& self_collision, const std::optional<bool>& joint_limits)
             {
                 new (self) PySimulation(load(path, package_dirs, control, poses, base_pose, floating_base, gravity,
                                              collision, self_collision, joint_limits),
                                         package_dirs);
             },
             "path"_a, nb::kw_only(), "package_dirs"_a = Paths(), "control"_a = Controls(),
             "poses"_a = std::map<std::string, Matrix4d>(), "base_pose"_a = nb::none(), "floating_base"_a = nb::none(),
             "gravity"_a = nb::none(), "collision"_a = nb::none(), "self_collision"_a = nb::none(),
             "joint_limits"_a = nb::none(),
             "Load a world file (.world) or a robot file (.urdf).\n\n"
             "package_dirs: folders searched for package:// files, before those above the file.\n"
             "control: 'passive', 'motion' or 'effort' per joint ('joint' in a robot file, 'robot/joint' in a world).\n"
             "poses (world file): 4x4 pose per robot or fixed model name.\n"
             "Robot file only: base_pose (4x4, the root link), floating_base (default False), gravity (m/s^2,\n"
             "default (0, 0, -9.81)), collision, self_collision and joint_limits (default True).")

        // Stepping
        .def("step", &PySimulation::step, "n"_a = 1,
             "n steps of dt. Raises RuntimeError if a step fails; then load_state or reset.")
        .def("run", &PySimulation::run, "T"_a, "Steps for T seconds: round(T / dt) steps.")
        .def("rollout",
             [](PySimulation& self, const MatrixIn& u, int substeps, const std::optional<MatrixIn>& displacement,
                const std::optional<MatrixIn>& velocity, std::optional<MatrixOut> q_out,
                std::optional<MatrixOut> qd_out, std::optional<MatrixOut> u_out)
             {
                 const Linkage& model = self.raw().model();
                 const size_t rows = u.shape(0) + 1;
                 MatrixOut q = q_out ? *q_out : new_matrix(rows, model.dof());
                 MatrixOut qd = qd_out ? *qd_out : new_matrix(rows, model.dof());
                 MatrixOut uo = u_out ? *u_out : new_matrix(rows, model.num_actuators());
                 VectorXd t;
                 self.rollout(u, substeps, displacement, velocity, q, qd, uo, t);
                 return nb::make_tuple(q, qd, uo, t);
             },
             "u"_a, nb::kw_only(), "substeps"_a = 1, "displacement"_a = nb::none(), "velocity"_a = nb::none(),
             "q_out"_a.noconvert() = nb::none(), "qd_out"_a.noconvert() = nb::none(),
             "u_out"_a.noconvert() = nb::none(),
             "Steps from the current state under an input sequence, in C++ with the GIL released.\n\n"
             "u: (N, n_inputs), row k is held for `substeps` steps (its given inputs are used).\n"
             "displacement: (N, n_inputs), m, commands of length-controlled actuators.\n"
             "velocity: (N, n_dof), rad/s or m/s, velocities of motion-controlled joints.\n"
             "Returns (q, qd, u, t) with N + 1 rows: row 0 is the state before, row k + 1 the state after u[k];\n"
             "u includes the solved inputs. q_out, qd_out, u_out: C-contiguous float64 arrays to fill instead of\n"
             "new ones. Raises RuntimeError if a step fails (rows up to it are written).")
        .def("reset", &PySimulation::reset,
             "Back to the initial state (set_initial_state, else zero) at time 0, with no inputs, commands or "
             "external wrench.")
        .def("set_initial_state", &PySimulation::set_initial_state, "q"_a, "qd"_a,
             "Set the state reset() returns to, and reset to it.")
        .def("set_state", &PySimulation::set_state, "q"_a, "qd"_a,
             "Set the current state; time, inputs and commands stay.")
        .def("save_state", &PySimulation::save_state,
             "The state, inputs, commands and wrenches at this time (a copy).")
        .def("load_state", &PySimulation::load_state, "state"_a,
             "Continue from a saved state. Solver warm starts are not part of it: runs from the same saved state "
             "are identical.")

        // Settings
        .def_prop_rw("dt", [](PySimulation& s) { return s.raw().options().dt; },
                     [](PySimulation& s, double dt)
                     {
                         if (!(dt > 0.0)) throw std::invalid_argument("dt must be positive");
                         PySimulation::Lock(s)->options().dt = dt;
                     },
                     "Step size (s).")
        .def_prop_rw("integrator",
                     [](PySimulation& s)
                     { return s.raw().options().integrator == Integrator::Imex ? "imex" : "implicit"; },
                     [](PySimulation& s, const std::string& name)
                     {
                         PySimulation::Lock sim(s);
                         if (name != "imex" && name != "implicit")
                             throw std::invalid_argument("integrator must be 'imex' or 'implicit', not '" + name + "'");
                         if (name == "implicit" && can_have_inequality_rows(sim->model(), sim->collision_model()))
                             throw std::invalid_argument(
                                 "implicit Euler does not handle contact, joint limits or unilateral length-controlled "
                                 "actuators; this model can have them");
                         sim->options().integrator = name == "imex" ? Integrator::Imex : Integrator::ImplicitEuler;
                     },
                     "'imex' (semi-implicit Euler, any model) or 'implicit' (implicit Euler, models without contact, "
                     "joint limits and unilateral length control).")
        .def_prop_rw("formulation",
                     [](PySimulation& s)
                     {
                         return s.raw().options().imex.solver.method == ConstraintSolver::NcpAdmm ? "ncp"
                                                                                                  : "compliant";
                     },
                     [](PySimulation& s, const std::string& name)
                     {
                         PySimulation::Lock sim(s);
                         if (name != "ncp" && name != "compliant")
                             throw std::invalid_argument("formulation must be 'compliant' or 'ncp', not '" + name + "'");
                         sim->options().imex.solver.method =
                             name == "ncp" ? ConstraintSolver::NcpAdmm : ConstraintSolver::IcfLagged;
                     },
                     "Contact formulation: 'compliant' or 'ncp' (rigid).")

        // State
        .def_prop_ro("time", [](PySimulation& s) { return s.raw().time(); }, "Time (s).")
        .def_prop_ro("q", [](Handle h) { return const_array_view(simulation(h).q(), h); },
                     "Generalized coordinates (rad, m, or strain coefficients); read-only view of the current state, "
                     "set with set_state.")
        .def_prop_ro("qd", [](Handle h) { return const_array_view(simulation(h).qd(), h); },
                     "Their velocities; read-only view.")
        .def_prop_ro("qdd", [](Handle h) { return const_array_view(simulation(h).data().qdd, h); },
                     "Their accelerations at the last step; read-only view.")
        .def_prop_ro("u", [](Handle h) { return array_view(simulation(h).data().u, h); },
                     "Inputs: effort (N m or N) or axial force (N, < 0 pulls, > 0 pushes); writable view, held "
                     "until changed. Solved inputs are overwritten by the step.")
        .def_prop_ro("displacement_command",
                     [](Handle h) { return array_view(simulation(h).data().actuator_displacement_command, h); },
                     "Commanded displacement l(q0) - l(q) (m, > 0 reels in) per input, used for length-controlled "
                     "ones; writable view.")
        .def_prop_ro("point_wrenches",
                     [](Handle h) { return array_view(simulation(h).data().point_wrench_values, h); },
                     "Values of the file's point wrenches, [moment; force] (N m, N) each, 6 entries per wrench, in "
                     "their own frames; writable view.")
        .def("set_position_command", &PySimulation::set_position_command, "q"_a.none(),
             "Positions (rad, m) of the motion-controlled joints, reached in the next step and held: a vector of "
             "n_dof (other entries are not read). None removes it.")
        .def("set_velocity_command", &PySimulation::set_velocity_command, "qd"_a.none(),
             "Velocities (rad/s, m/s) of the motion-controlled joints, held: a vector of n_dof. None removes it; a "
             "position command wins.")

        // Model
        .def_prop_ro("name", [](PySimulation& s) { return s.raw().world().name; }, "Name of the world or robot.")
        .def_prop_ro("model", [](PySimulation& s) -> const Linkage& { return s.raw().model(); },
                     nb::rv_policy::reference_internal, "The model.")
        .def_prop_ro("n_dof", [](PySimulation& s) { return s.raw().model().dof(); },
                     "Number of generalized coordinates.")
        .def_prop_ro("n_inputs", [](PySimulation& s) { return s.raw().model().num_actuators(); },
                     "Number of inputs (length of u).")
        .def_prop_ro("has_contact", [](PySimulation& s) { return s.raw().collision_model() != nullptr; },
                     "Whether the simulation solves contact.")
        .def_prop_ro("link_names", &PySimulation::link_names, "All links, 'robot/link'.")
        .def_prop_ro("joint_names", &PySimulation::joint_names, "All movable joints, 'robot/joint'.")
        .def_prop_ro("input_names", &PySimulation::input_names,
                     "The joint, straight actuator or 'robot/soft link[k]' of each input.")
        .def_prop_ro("geometry_names", &PySimulation::geometry_names,
                     "The link ('robot/link') or fixed model of each collision geometry.")
        .def("coordinates",
             [](PySimulation& s, const std::string& name)
             {
                 const auto [start, n] = s.coordinates(name);
                 return nb::slice(nb::int_(start), nb::int_(start + n), nb::none());
             },
             "name"_a, "The slice of q that belongs to a movable joint or a soft link.")

        // Contact, frames, wrenches
        .def("contacts", &PySimulation::contacts, "The contact points of the last step (copies).")
        .def("contact_wrench",
             [](PySimulation& s, const std::string& link) -> Vector6d
             {
                 PySimulation::Lock sim(s);
                 return PySimulation::named([&] { return sim->contact_wrench(link); });
             },
             "link"_a,
             "Net contact wrench [moment; force] (N m, N) of the last step on a link or fixed model, world axes, "
             "about the world origin.")
        .def("link_pose",
             [](PySimulation& s, const std::string& link, std::optional<double> X) -> Matrix4d
             {
                 PySimulation::Lock sim(s);
                 return PySimulation::named([&] { return X ? sim->link_pose(link, *X) : sim->link_pose(link); });
             },
             "link"_a, "X"_a = nb::none(),
             "4x4 world pose (m) of a link frame, or of the section of a soft link at abscissa X (m).")
        .def("link_velocity",
             [](PySimulation& s, const std::string& link, std::optional<double> X) -> Vector6d
             {
                 PySimulation::Lock sim(s);
                 return PySimulation::named([&] { return X ? sim->link_velocity(link, *X) : sim->link_velocity(link); });
             },
             "link"_a, "X"_a = nb::none(),
             "Body velocity [angular; linear] (rad/s, m/s) of that frame, in its own axes.")
        .def("link_jacobian",
             [](PySimulation& s, const std::string& link, std::optional<double> X) -> Matrix6Xd
             {
                 PySimulation::Lock sim(s);
                 return PySimulation::named([&] { return X ? sim->link_jacobian(link, *X) : sim->link_jacobian(link); });
             },
             "link"_a, "X"_a = nb::none(), "Body Jacobian of that frame, 6 x n_dof: link_velocity = J qd.")
        .def("set_external_wrench",
             [](PySimulation& s, const std::string& link, const Vec3& force, const Vec3& moment,
                const Vec3& point)
             {
                 PySimulation::Lock sim(s);
                 using In = Map<const Vector3d>;
                 PySimulation::named([&] { sim->set_external_wrench(link, In(force.data()), In(moment.data()),
                                                                  In(point.data())); });
             },
             "link"_a, "force"_a, "moment"_a = Vec3{0.0, 0.0, 0.0}, "point"_a = Vec3{0.0, 0.0, 0.0},
             "Apply a force (N) and moment (N m), world axes, to a link at `point` (m, link frame) from now on; one "
             "at a time.")
        .def("clear_external_wrench",
             [](PySimulation& s) { PySimulation::Lock(s)->clear_external_wrench(); }, "Remove the external wrench.")

        // Energies and dynamics
        .def("energy", [](PySimulation& s) { return PySimulation::Lock(s)->energy(); },
             "Energies (J) of the current state.")
        .def("momentum", [](PySimulation& s) -> Vector6d { return PySimulation::Lock(s)->momentum(); },
             "Total momentum [angular; linear] (N m s, N s) about the world origin, world axes.")
        .def("mass_matrix", &PySimulation::mass_matrix_at, "q"_a = nb::none(),
             "Mass matrix M(q), n_dof x n_dof, at q or the current state.")
        .def("gravity_forces", &PySimulation::gravity_at, "q"_a = nb::none(),
             "Gravity term G(q): G(q) + K q is the generalized force that holds the model at rest "
             "(K = model.stiffness).")
        .def("inverse_dynamics", &PySimulation::inverse_dynamics_at, "qdd"_a, "q"_a = nb::none(), "qd"_a = nb::none(),
             "u"_a = nb::none(),
             "M(q) qdd + Coriolis and gravity terms - wrench, straight-actuator and loop-closure forces, at the "
             "given or current state.\n\n"
             "No contact, elastic or damping forces: the generalized input force is the result + K q + D qd "
             "(model.stiffness, model.damping).")
        .def("forward_dynamics", &PySimulation::forward_dynamics_at, "u"_a = nb::none(), "q"_a = nb::none(),
             "qd"_a = nb::none(),
             "Acceleration qdd under the inputs u at the given or current state, with loop closures, without "
             "contact and joint limits. Motion-controlled joints move under their entries of u.")
        .def("actuation_matrix", &PySimulation::actuation_matrix_at, "q"_a = nb::none(),
             "Actuation matrix B(q), n_dof x n_inputs: the generalized input force is B u.")
        .def("equilibrium", &PySimulation::equilibrium, "q0"_a = nb::none(), "u"_a = nb::none(),
             "displacement"_a = nb::none(), nb::kw_only(), "method"_a = "newton", "force_tolerance"_a = 1e-9,
             "constraint_tolerance"_a = 1e-9, "max_iterations"_a = 50, "ignore_contact"_a = false,
             "Static equilibrium from q0 (default: the current q) under inputs u and length commands displacement "
             "(m; defaults: the current ones).\n\n"
             "method: 'newton' (damped Newton) or 'dogleg' (trust region). The simulation's state does not change:\n"
             "pass the result's q to set_state. Check result.converged. Raises ValueError for what the static solve\n"
             "has no support for: contact (unless ignore_contact), joint limits, unilateral length control.");
}
