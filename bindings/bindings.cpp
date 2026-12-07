// nanobind glue for SoRoSim++: the module _sorosimpp, its lie submodule and the
// Linkage part; Simulation is in SimulationBindings.cpp.
//
// The integration loops run in C++ with the GIL released; state vectors and rollout
// buffers are NumPy arrays on the engine's or the caller's memory.

#include "Bindings.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/eigen/dense.h>

#include "sorosimpp/math/LieBrary.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"
#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "LinkageRollout.hpp"

#include <filesystem>
#include <memory>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace nb = nanobind;
using namespace sorosimpp;
using namespace nb::literals;

namespace
{
    using DataHandle = nb::handle_t<LinkageData>;

    void require_data(const Linkage& model, const LinkageData& data)
    {
        if (data.q.size() != model.dof() || data.u.size() != model.num_actuators()
            || data.joints.size() != static_cast<size_t>(model.num_joints()))
            throw std::invalid_argument("data was made for another model");
    }

    StepOptions rollout_options(const Linkage& model, const LinkageData& data, const VectorXd& u,
                               const std::string& integrator, double tol, int max_iters, double chord_tol)
    {
        require_data(model, data);
        require_size(u.size(), model.num_actuators(), "u");
        StepOptions opt;
        opt.integrator = rollout_integrator(model, integrator);
        opt.newton_tol = tol;
        opt.newton_max_iters = max_iters;
        opt.chord_tol = chord_tol;
        return opt;
    }

    void bind_lie(nb::module_& m)
    {
        auto lie = m.def_submodule("lie", "SE(3) and se(3): twists are 6-vectors [angular; linear].");
        lie.def("hat", &hat, "v"_a, "The 4x4 matrix of a twist.");
        lie.def("vee", &vee, "g"_a, "The twist of a 4x4 se(3) matrix.");
        lie.def("skew", &skew, "v"_a, "The 3x3 skew matrix of a 3-vector.");
        lie.def("inverse_SE3", &inverse_SE3, "g"_a, "The inverse of a 4x4 pose.");
        lie.def("exp_SE3", static_cast<Matrix4d (*)(const Vector6d&)>(&exp_SE3), "v"_a,
                "Exponential: twist -> 4x4 pose.");
        lie.def("log_SE3", &log_SE3, "g"_a, "Logarithm: 4x4 pose -> twist.");
        lie.def("Adjoint_SE3", &Adjoint_SE3, "g"_a, "The 6x6 Adjoint of a pose (moves twists).");
        lie.def("co_Adjoint_SE3", &co_Adjoint_SE3, "g"_a, "The 6x6 coAdjoint of a pose (moves wrenches).");
        lie.def("adjoint_se3", &adjoint_se3, "v"_a, "The 6x6 adjoint of a twist.");
        lie.def("coadjoint_se3", &coadjoint_se3, "v"_a, "The 6x6 coadjoint of a twist.");
        lie.def("tangent_SE3", static_cast<Matrix6d (*)(const Vector6d&)>(&tangent_SE3), "v"_a,
                "The 6x6 tangent operator of the exponential.");
        lie.def("tangent_dot_SE3",
                static_cast<Matrix6d (*)(const Vector6d&, const Vector6d&)>(&tangent_dot_SE3),
                "v"_a, "v_dot"_a, "Time derivative of the tangent operator.");
    }
}

void sorosimpp::bind_linkage(nb::module_& m)
{
    nb::class_<Linkage::DofPartition>(m, "DofPartition",
                                      "Which coordinates and inputs are given and which are solved.")
        .def_ro("n_driven", &Linkage::DofPartition::n_driven, "Number of motion-controlled coordinates.")
        .def_ro("free_dofs", &Linkage::DofPartition::free_dofs, "Indices into q solved by the dynamics.")
        .def_ro("driven_dofs", &Linkage::DofPartition::driven_dofs, "Indices into q that are motion-controlled.")
        .def_ro("given_inputs", &Linkage::DofPartition::given_inputs, "Indices into u that are given.")
        .def_ro("solved_inputs", &Linkage::DofPartition::solved_inputs,
                "Indices into u that are solved: holding efforts of motion-controlled joints, then "
                "forces of length-controlled actuators.")
        .def_ro("length_inputs", &Linkage::DofPartition::length_inputs,
                "Indices into u of the length-controlled actuators.");

    nb::class_<Linkage>(m, "Linkage", "A robot model (constant). SI units.")
        .def_prop_ro("dof", &Linkage::dof, "Number of generalized coordinates.")
        .def_prop_ro("n_inputs", &Linkage::num_actuators, "Number of inputs (length of u).")
        .def_prop_ro("n_links", &Linkage::num_links, "Number of links.")
        .def_prop_ro("n_rods", &Linkage::num_rods, "Number of rods (rigid joints and soft links).")
        .def_prop_ro("n_joints", &Linkage::num_joints, "Number of joints the recursion runs over.")
        .def_prop_ro("n_joint_limits", &Linkage::num_joint_limits, "Number of enforced joint limits.")
        .def_prop_ro(
            "joint_limits",
            [](const Linkage& l)
            {
                std::vector<std::tuple<int, double, double>> limits;
                for (const auto& jl : l.joint_limits) limits.emplace_back(jl.q_index, jl.lower, jl.upper);
                return limits;
            },
            "Enforced joint limits as (q index, lower, upper) tuples.")
        .def_prop_ro("n_loop_closures", &Linkage::num_loop_closures, "Number of loop closures.")
        .def_ro("stiffness", &Linkage::K, "Generalized stiffness matrix K, dof x dof (read-only view).")
        .def_ro("damping", &Linkage::D, "Generalized damping matrix D, dof x dof (read-only view).")
        .def_prop_ro("gravity", [](const Linkage& l) -> Vector3d { return l.gravity_vector; },
                     "Gravity acceleration (m/s^2), world axes.")
        .def_prop_ro("dof_partition", [](Linkage& l) -> Linkage::DofPartition& { return l.dof_partition; },
                     nb::rv_policy::reference_internal, "The given and solved entries of q and u.");

    m.def("load_linkage",
          [](const std::filesystem::path& path, bool joint_limits,
             const std::vector<std::filesystem::path>& package_dirs) -> std::shared_ptr<Linkage>
          {
              require_file(path);
              HurdfOptions options;
              options.joint_limits = joint_limits;
              options.collision = false; // the model's own rollouts have no contact
              options.package_dirs = package_dirs;
              // The returned pointer shares the LoadedRobot, which owns the model's cables.
              auto owner = std::make_shared<LoadedRobot>(load_robot(path.string(), options));
              return std::shared_ptr<Linkage>(owner, &owner->linkage);
          },
          "path"_a, nb::kw_only(), "joint_limits"_a = true,
          "package_dirs"_a = std::vector<std::filesystem::path>(),
          "Load a robot file (HURDF) as a model without contact (Simulation loads one with contact).\n\n"
          "joint_limits: enforce the <limit>s of passive and effort-controlled joints.\n"
          "package_dirs: folders searched for package:// files.");

    nb::class_<LinkageData>(m, "LinkageData", "The state and the workspace for one model; one per thread.")
        .def(nb::init<const Linkage&>(), "linkage"_a, "A workspace sized for the model, with a zero state.")
        .def_prop_ro("q", [](DataHandle h) { return array_view(nb::cast<LinkageData&>(h).q, h); },
                     "Generalized coordinates (rad, m, or strain coefficients); writable view.")
        .def_prop_ro("qd", [](DataHandle h) { return array_view(nb::cast<LinkageData&>(h).qd, h); },
                     "Their velocities; writable view.")
        .def_prop_ro("qdd", [](DataHandle h) { return array_view(nb::cast<LinkageData&>(h).qdd, h); },
                     "Their accelerations; writable view.")
        .def_prop_ro("u", [](DataHandle h) { return array_view(nb::cast<LinkageData&>(h).u, h); },
                     "Inputs: effort (N m or N) or axial force (N, < 0 pulls, > 0 pushes); writable view.");

    m.def("mass_matrix",
          [](const Linkage& model, LinkageData& data) -> MatrixXd
          {
              require_data(model, data);
              return mass_matrix(model, data);
          },
          "model"_a, "data"_a, "The mass matrix M(q) at data.q, dof x dof.");
    m.def("gravity_forces",
          [](const Linkage& model, LinkageData& data) -> VectorXd
          {
              require_data(model, data);
              return gravity_forces(model, data);
          },
          "model"_a, "data"_a,
          "The gravity term G(q) at data.q: G(q) + K q is the generalized force that holds the model at rest.");
    m.def("inverse_dynamics",
          [](const Linkage& model, LinkageData& data) -> VectorXd
          {
              require_data(model, data);
              inverse_dynamics(model, data);
              return data.ID;
          },
          "model"_a, "data"_a,
          "M(q) qdd + Coriolis and gravity terms - wrench, straight-actuator and loop-closure forces,\n"
          "at data.q, qd, qdd, u.\n\n"
          "Elastic and damping forces are not in it: the generalized input force is the result + K q + D qd.");
    m.def("forward_dynamics",
          [](const Linkage& model, LinkageData& data) -> VectorXd
          {
              require_data(model, data);
              return forward_dynamics(model, data);
          },
          "model"_a, "data"_a,
          "The acceleration qdd at data.q, qd, u, with loop closures, without contact and joint limits.\n\n"
          "It is also left in data.qdd. Motion-controlled joints move under their entries of u.");
    m.def("actuation_matrix",
          [](const Linkage& model, LinkageData& data) -> MatrixXd
          {
              require_data(model, data);
              forward_pose(model, data);
              compute_actuation_matrix(model, data);
              return data.B;
          },
          "model"_a, "data"_a,
          "The actuation matrix B(q) at data.q, dof x n_inputs: the generalized input force is B u.");

    m.def("linkage_rollout_num_rows", &linkage_rollout_num_rows, "dt"_a, "T_total"_a,
          "Rows of a rollout over [0, T_total] (s) at step dt (s): round(T_total / dt) + 1.");

    m.def("rollout_linkage_into",
          [](const Linkage& model, LinkageData& data,
             double dt, double T_total,
             const Eigen::Ref<const VectorXd>& u_const,
             Eigen::Ref<RowMatrixXd> q_out, Eigen::Ref<RowMatrixXd> qd_out,
             Eigen::Ref<RowMatrixXd> qdd_out, Eigen::Ref<RowMatrixXd> u_out,
             Eigen::Ref<VectorXd> t_out,
             double tol, int max_iters, double chord_tol, const std::string& integrator) -> std::size_t
          {
              const VectorXd u = u_const;
              const StepOptions opt = rollout_options(model, data, u, integrator, tol, max_iters, chord_tol);
              require_size(q_out.cols(), model.dof(), "a row of q_out");
              require_size(qd_out.cols(), model.dof(), "a row of qd_out");
              require_size(qdd_out.cols(), model.dof(), "a row of qdd_out");
              require_size(u_out.cols(), model.num_actuators(), "a row of u_out");
              nb::gil_scoped_release release;
              return rollout_linkage_into(model, data, dt, T_total, u, q_out, qd_out, qdd_out, u_out, t_out, opt);
          },
          "model"_a, "data"_a, "dt"_a, "T_total"_a, "u"_a,
          "q_out"_a, "qd_out"_a, "qdd_out"_a, "u_out"_a, "t_out"_a,
          "tol"_a = 1e-10, "max_iters"_a = 20, "chord_tol"_a = 0.0, "integrator"_a = "auto",
          "rollout_linkage into the caller's C-contiguous float64 arrays, without copies.\n\n"
          "q_out, qd_out, qdd_out: (rows, dof); u_out: (rows, n_inputs); t_out: (rows,), with\n"
          "rows = linkage_rollout_num_rows(dt, T_total). Rows beyond the arrays' are not written.\n"
          "Returns the rows written.");

    m.def("rollout_linkage",
          [](const Linkage& model, LinkageData& data,
             double dt, double T_total,
             const Eigen::Ref<const VectorXd>& u_const,
             double tol, int max_iters, double chord_tol, const std::string& integrator)
          {
              const VectorXd u = u_const;
              const StepOptions opt = rollout_options(model, data, u, integrator, tol, max_iters, chord_tol);
              const Index rows = static_cast<Index>(linkage_rollout_num_rows(dt, T_total));
              RowMatrixXd Q(rows, model.dof()), Qd(rows, model.dof()), Qdd(rows, model.dof());
              RowMatrixXd U(rows, model.num_actuators());
              VectorXd T(rows);
              {
                  nb::gil_scoped_release release;
                  rollout_linkage_into(model, data, dt, T_total, u, Q, Qd, Qdd, U, T, opt);
              }
              return std::make_tuple(std::move(Q), std::move(Qd), std::move(Qdd), std::move(U), std::move(T));
          },
          "model"_a, "data"_a, "dt"_a, "T_total"_a, "u"_a,
          "tol"_a = 1e-10, "max_iters"_a = 20, "chord_tol"_a = 0.0, "integrator"_a = "auto",
          "Integrate from the state in data for T_total (s) at step dt (s) under constant inputs u, no contact.\n\n"
          "Returns (q, qd, qdd, u, t), one row per sample, and leaves the final state in data. Only the\n"
          "dof_partition.given_inputs entries of u are used.\n"
          "integrator: 'implicit' (implicit Euler: Newton tolerance tol, at most max_iters iterations,\n"
          "chord_tol > 0 reuses Jacobians), 'imex', or 'auto': implicit, but imex for a model with joint\n"
          "limits or unilateral length-controlled actuators, which implicit Euler does not handle.\n"
          "Raises RuntimeError if a step fails. The GIL is released.");
}

NB_MODULE(_sorosimpp, m)
{
    m.doc() = "SoRoSim++: simulation of rigid-soft robots.";
    bind_lie(m);
    bind_linkage(m);
    bind_simulation(m);
#ifdef SOROSIMPP_HAVE_VIEWER
    bind_viewer(m);
#endif
}
