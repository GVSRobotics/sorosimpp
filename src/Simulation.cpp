#include "sorosimpp/Simulation.hpp"

#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        LoadedWorld as_world(LoadedRobot robot)
        {
            LoadedWorld world;
            world.name = robot.name;
            world.path = robot.path;
            world.linkage = std::move(robot.linkage);
            world.actuators = std::move(robot.actuators);
            world.collision = std::move(robot.collision);
            world.robots.push_back(std::move(static_cast<RobotInfo&>(robot)));
            return world;
        }

        LoadedWorld load_file(const std::string& path, const WorldOptions& options)
        {
            if (is_world_file(path)) return load_world(path, options);
            HurdfOptions robot;
            robot.package_dirs = options.package_dirs;
            if (!options.poses.empty() || !options.control.empty())
                throw std::invalid_argument("Simulation: " + path + " is a robot file; give HurdfOptions");
            return as_world(load_robot(path, robot));
        }
    }

    StepOptions step_options(const LoadedWorld& world)
    {
        StepOptions opt;
        const WorldPhysics& o = world.physics;
        if (o.timestep) opt.dt = *o.timestep;
        if (o.integrator) opt.integrator = *o.integrator == "implicit" ? Integrator::ImplicitEuler : Integrator::Imex;
        contact_options(world, opt.imex);
        return opt;
    }

    void contact_options(const LoadedWorld& world, ImexStepOptions& opt)
    {
        const WorldPhysics& o = world.physics;
        NcpAdmmOptions& ncp = opt.solver.ncp;
        opt.contact = world.contact;
        if (o.formulation)
            opt.solver.method = *o.formulation == "ncp" ? ConstraintSolver::NcpAdmm : ConstraintSolver::IcfLagged;
        if (o.margin) opt.broadphase_margin = *o.margin;
        if (o.speculative_margin) opt.speculative_margin = *o.speculative_margin;
        if (o.icf_iterations) opt.solver.icf.newton_max_iters = *o.icf_iterations;
        if (o.admm_iterations) ncp.max_iters = *o.admm_iterations;
        if (o.admm_anderson) ncp.anderson_capacity = *o.admm_anderson;
        if (o.admm_tolerance) ncp.eps_abs = ncp.eps_rel = *o.admm_tolerance;
        if (o.admm_restitution) ncp.restitution = *o.admm_restitution;
        if (o.admm_penetration_correction) ncp.baumgarte = *o.admm_penetration_correction;
        if (o.admm_rolling_spinning) ncp.roll_spin_friction = *o.admm_rolling_spinning;
        if (o.admm_warmstart_rho) ncp.warmstart_rho = *o.admm_warmstart_rho;
    }

    Simulation::Simulation(const std::string& path, const WorldOptions& options) : world_(load_file(path, options))
    {
        initialize();
    }

    Simulation::Simulation(const std::string& robot_path, const HurdfOptions& options)
        : world_(as_world(load_robot(robot_path, options)))
    {
        initialize();
    }

    Simulation::Simulation(LoadedWorld world) : world_(std::move(world)) { initialize(); }

    Simulation::Simulation(LoadedRobot robot) : world_(as_world(std::move(robot))) { initialize(); }

    void Simulation::initialize()
    {
        options_ = step_options(world_);
        data_.resize(world_.linkage);
        q0_ = data_.q;
        qd0_ = data_.qd;
        resize_workspace();
    }

    void Simulation::resize_workspace()
    {
        workspace_.resize(world_.linkage, collision_model(), options_);
        sized_contacts_ = options_.imex.max_contacts;
        sized_roll_spin_ = options_.imex.solver.ncp.roll_spin_friction;
        contacts_.reserve(static_cast<size_t>(sized_contacts_));
    }

    const CollisionModel* Simulation::collision_model() const
    {
        return world_.physics.contact && !world_.collision.pairs.empty() ? &world_.collision : nullptr;
    }

    void Simulation::step()
    {
        diagnostics_.forces = &contacts_;
        if (!sorosimpp::step(world_.linkage, collision_model(), data_, workspace_, time_, inputs_, options_,
                             &diagnostics_))
            throw std::runtime_error("Simulation::step: " + diagnostics_.error + " at t = "
                                     + std::to_string(time_ + options_.dt));
        if (!warned_dropped_contacts_ && workspace_.contact.n_dropped > 0)
        {
            std::cerr << "sorosimpp: " << workspace_.contact.n_dropped << " contact points dropped at t = "
                      << time_ + options_.dt << " (more than options().imex.max_contacts = "
                      << options_.imex.max_contacts << "); warned once\n";
            warned_dropped_contacts_ = true;
        }
        time_ += options_.dt;
    }

    void Simulation::run(double T)
    {
        const long n = std::lround(T / options_.dt);
        for (long i = 0; i < n; ++i) step();
    }

    void Simulation::reset()
    {
        if (sized_contacts_ != options_.imex.max_contacts
            || sized_roll_spin_ != options_.imex.solver.ncp.roll_spin_friction)
            resize_workspace();
        workspace_.restart();
        time_ = 0.0;
        data_.q = q0_;
        data_.qd = qd0_;
        data_.qdd.setZero();
        data_.u.setZero();
        data_.lambda.setZero();
        data_.joint_limit_force.setZero();
        data_.actuator_displacement_command.setZero();
        for (int i = 0; i < world_.linkage.num_point_wrenches(); ++i)
            data_.point_wrench_values.segment<6>(6 * i) = world_.linkage.point_wrenches[i].wrench;
        data_.clear_external_wrench();
        contacts_.clear();
        diagnostics_ = StepDiagnostics();
    }

    void Simulation::set_initial_state(const VectorXd& q, const VectorXd& qd)
    {
        if (q.size() != model().dof() || qd.size() != model().dof())
            throw std::invalid_argument("Simulation::set_initial_state: q and qd must have model().dof() entries");
        q0_ = q;
        qd0_ = qd;
        reset();
    }

    SimulationState Simulation::save_state() const
    {
        SimulationState s;
        s.time = time_;
        s.q = data_.q;
        s.qd = data_.qd;
        s.qdd = data_.qdd;
        s.u = data_.u;
        s.lambda = data_.lambda;
        s.point_wrench_values = data_.point_wrench_values;
        s.displacement_command = data_.actuator_displacement_command;
        s.external_wrench = data_.external_wrench;
        s.external_wrench_joint = data_.applied_wrenches.back().joint;
        return s;
    }

    void Simulation::load_state(const SimulationState& s)
    {
        if (s.q.size() != data_.q.size() || s.u.size() != data_.u.size() || s.lambda.size() != data_.lambda.size()
            || s.point_wrench_values.size() != data_.point_wrench_values.size())
            throw std::invalid_argument("Simulation::load_state: the state is from another model");
        workspace_.restart();
        time_ = s.time;
        data_.q = s.q;
        data_.qd = s.qd;
        data_.qdd = s.qdd;
        data_.u = s.u;
        data_.lambda = s.lambda;
        data_.point_wrench_values = s.point_wrench_values;
        data_.actuator_displacement_command = s.displacement_command;
        data_.external_wrench = s.external_wrench;
        data_.applied_wrenches.back().joint = s.external_wrench_joint;
        contacts_.clear();
    }

    Vector6d Simulation::contact_wrench(const std::string& link) const
    {
        return net_contact_wrench(contacts_, world_.geometries(link));
    }

    void Simulation::update_kinematics() { inverse_dynamics_forward_mass(world_.linkage, data_); }

    namespace
    {
        Matrix6Xd jacobian(const LinkageData& data, BodyFrame frame)
        {
            Matrix6Xd J(6, data.q.size());
            frame_jacobian(data, frame, J);
            return J;
        }
    }

    Matrix4d Simulation::link_pose(const std::string& link)
    {
        update_kinematics();
        BodyFrame f = world_.frame(link);
        return frame_pose(data_, f);
    }

    Matrix4d Simulation::link_pose(const std::string& link, double X)
    {
        update_kinematics();
        BodyFrame f = world_.frame(link, X);
        return frame_pose(data_, f);
    }

    Vector6d Simulation::link_velocity(const std::string& link)
    {
        update_kinematics();
        BodyFrame f = world_.frame(link);
        return frame_velocity(data_, f);
    }

    Vector6d Simulation::link_velocity(const std::string& link, double X)
    {
        update_kinematics();
        BodyFrame f = world_.frame(link, X);
        return frame_velocity(data_, f);
    }

    Matrix6Xd Simulation::link_jacobian(const std::string& link)
    {
        update_kinematics();
        return jacobian(data_, world_.frame(link));
    }

    Matrix6Xd Simulation::link_jacobian(const std::string& link, double X)
    {
        update_kinematics();
        return jacobian(data_, world_.frame(link, X));
    }

    void Simulation::set_external_wrench(const std::string& link, const Vector3d& force, const Vector3d& moment,
                                       const Vector3d& point)
    {
        const BodyFrame f = world_.frame(link);
        if (f.joint < 0)
            throw std::invalid_argument("Simulation::set_external_wrench: " + link + " is fixed to the ground");
        Matrix4d offset = Matrix4d::Identity();
        offset.topRightCorner<3, 1>() = point;
        Vector6d wrench;
        wrench << moment, force;
        data_.set_external_wrench(world_.linkage, f.joint, f.offset * offset, wrench);
    }

} // namespace sorosimpp
