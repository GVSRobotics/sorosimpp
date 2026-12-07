#pragma once

// Simulation: one object that loads a robot or world file and steps it, with the file's
// settings (step, integrator, contact formulation, material). It holds the model, the
// state, the workspaces and the options, and calls step() (algorithms/integrators/
// TimeStepping); stepping does not allocate. SI units, world frame.
//
//   Simulation sim("scene.world");
//   sim.inputs().inputs = [](double t, GeneralizedData& d) { d.u(0) = -1.0; };
//   sim.run(2.0);

#include "sorosimpp/algorithms/mechanics/Energy.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/algorithms/kinematics/BodyFrame.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <string>
#include <vector>

namespace sorosimpp
{
    // The step options a world file asks for (<physics>, <surface>); what it does not set
    // keeps the StepOptions defaults.
    StepOptions step_options(const LoadedWorld& world);
    // Only the contact and solver part, into opt.
    void contact_options(const LoadedWorld& world, ImexStepOptions& opt);

    // What Simulation::save_state keeps. Solver warm starts are not part of it.
    struct SimulationState
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        double time = 0.0;
        VectorXd q, qd, qdd, u, lambda;
        VectorXd point_wrench_values, displacement_command;
        LinkageData::ExternalWrench external_wrench;
        int external_wrench_joint = -1;
    };

    class Simulation
    {
        public:
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW

            // From a world file (<sdf>) or a robot file (<robot>, default options).
            explicit Simulation(const std::string& path, const WorldOptions& options = {});
            // From a robot file with its own loading options (base, control, gravity, ...).
            Simulation(const std::string& robot_path, const HurdfOptions& options);
            // From a loaded world or robot, with the world's settings.
            explicit Simulation(LoadedWorld world);
            explicit Simulation(LoadedRobot robot); // the same, from one robot

            Simulation(Simulation&&) = default;
            Simulation& operator=(Simulation&&) = default;

            // One step of options().dt. Throws std::runtime_error if the step fails.
            void step();
            // Steps for T seconds (round(T / dt) steps).
            void run(double T);
            // Back to the initial state (set_initial_state, else q = qd = 0) at time 0, with no
            // inputs, commands or external wrench and no solver history: a run after it
            // repeats the first one exactly. Call it too after changing
            // options().imex.max_contacts or the rolling/spin option (it resizes the workspace).
            void reset();
            // The state reset() returns to, also made the current one.
            void set_initial_state(const VectorXd& q, const VectorXd& qd);

            // The state at this time. load_state continues from it without the solver
            // histories, so two runs from the same saved state are identical.
            SimulationState save_state() const;
            void load_state(const SimulationState& state); // back to a saved state

            double time() const { return time_; }              // s
            const VectorXd& q() const { return data_.q; }       // generalized coordinates
            const VectorXd& qd() const { return data_.qd; }     // their velocities
            const VectorXd& u() const { return data_.u; }       // inputs (given and solved)

            const Linkage& model() const { return world_.linkage; } // the robot model
            LinkageData& data() { return data_; }                   // its state and results
            const LinkageData& data() const { return data_; }
            const LoadedWorld& world() const { return world_; }     // names, links, geometries
            // The collision model, nullptr when the simulation has no contact.
            const CollisionModel* collision_model() const;
            // The step's settings; change them between steps.
            StepOptions& options() { return options_; }
            const StepOptions& options() const { return options_; }
            // The callbacks evaluated each step; unset ones leave u and the commands as they are.
            StepInputs& inputs() { return inputs_; }
            // Counters and timings of the steps so far.
            const StepDiagnostics& diagnostics() const { return diagnostics_; }

            // The last step's contact points (world axes, m and N).
            const std::vector<ContactForceSample>& contacts() const { return contacts_; }
            // Their net wrench [moment; force] (N m, N; world axes, about the world origin) on
            // "robot/link" or a fixed model.
            Vector6d contact_wrench(const std::string& link) const;

            // World pose of "robot/link" (a bare link name when one robot has it) at the current
            // state; with X (m), of the section of a soft link at abscissa X. For a loop over
            // many links or steps, resolve world().frame(..) once and use the functions of
            // BodyFrame.hpp after update_kinematics().
            Matrix4d link_pose(const std::string& link);
            // Pose of the section of a soft link at abscissa X (m).
            Matrix4d link_pose(const std::string& link, double X);
            // Body velocity [angular; linear] (rad/s, m/s; the link's own axes).
            Vector6d link_velocity(const std::string& link);
            // Body velocity of the section at abscissa X (m).
            Vector6d link_velocity(const std::string& link, double X);
            // Body Jacobian (6 x dof): link_velocity = J qd.
            Matrix6Xd link_jacobian(const std::string& link);
            // Body Jacobian of the section at abscissa X (m).
            Matrix6Xd link_jacobian(const std::string& link, double X);
            // The joints' pose, velocity and Jacobian at the current state, in data().
            void update_kinematics();

            // A force (N) and moment (N m), world axes, applied to a link in every step at `point`
            // (m, in the link frame). One at a time; clear_external_wrench removes it.
            void set_external_wrench(const std::string& link, const Vector3d& force,
                                   const Vector3d& moment = Vector3d::Zero(),
                                   const Vector3d& point = Vector3d::Zero());
            void clear_external_wrench() { data_.clear_external_wrench(); } // removes it

            // Energies (J) of the current state (algorithms/mechanics/Energy).
            Energy energy() { return compute_energy(world_.linkage, data_); }
            // Total momentum [angular; linear] (N m s, N s) about the world origin, world axes.
            Vector6d momentum() { return compute_momentum(world_.linkage, data_); }

        private:
            void initialize();
            void resize_workspace();

            LoadedWorld world_;
            LinkageData data_;
            StepWorkspace workspace_;
            StepOptions options_;
            StepInputs inputs_;
            StepDiagnostics diagnostics_;
            std::vector<ContactForceSample> contacts_;
            VectorXd q0_, qd0_;
            double time_ = 0.0;
            int sized_contacts_ = 0;
            bool sized_roll_spin_ = false;
            bool warned_dropped_contacts_ = false;
    };

} // namespace sorosimpp
