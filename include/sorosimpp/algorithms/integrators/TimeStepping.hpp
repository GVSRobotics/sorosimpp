#pragma once

// The one entry point for advancing a Linkage in time: step() advances one
// fixed step, rollout() runs and records a whole trajectory.
//
//   step() / rollout()                                         (this file)
//    |-- Integrator::ImplicitEuler (models with equality rows only; else throws)
//    |      compute_implicit_euler_step   Newton on the DAE: dynamics + closures,
//    |                                 bilateral actuators, motion control (ImplicitStepping)
//    '-- Integrator::Imex: imex_step (any model)                (ImexStepping)
//           1. free velocity: H qd_free = rhs (M, K, D frozen at q_n)
//           2. rows: equality   [closures | bilateral actuators]
//                    inequality [joint limits | unilateral tendons | contacts]
//           3. equality only -> direct Schur solve on H's factor;
//              any inequality -> NCP / ICF over all rows (ConstraintSolver)
//           4. q_{n+1} = q_n + h qd_{n+1}; u, lambda, limit forces from the impulses
//
// Motion-controlled joints (Linkage::dof_partition.driven_dofs) follow the
// commands in StepInputs in every scheme. The user's callbacks are evaluated
// here only: the step functions underneath take values.

#include "sorosimpp/math/types.hpp"
#include <functional>
#include <string>
#include <vector>

#include "sorosimpp/algorithms/integrators/ImexStepping.hpp"
#include "sorosimpp/algorithms/integrators/ImplicitStepping.hpp"
#include "sorosimpp/robot/CollisionData.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"

namespace sorosimpp
{
    // A recorded run: one column per step (and the initial state).
    struct Trajectory
    {
        MatrixXd Q;      // generalized coordinates
        MatrixXd Qd;     // their velocities
        MatrixXd Qdd;    // their accelerations
        MatrixXd U;      // inputs
        MatrixXd Lambda; // loop-closure multipliers (n_lambda x n_steps+1; 0 rows without closures)
        VectorXd T;      // time (s)

        void resize(int n_dof, int n_act, int n_steps, int n_lambda = 0); // zeroed, n_steps + 1 columns
    };

    // Sets the step's inputs at time t: u (the given inputs) and the velocity
    // of the motion-controlled dof.
    using InputFunction = std::function<void(double t, GeneralizedData& gen)>;

    // Exact position and acceleration of the motion-controlled dof at time
    // t (an analytic trajectory), full-dof vectors.
    using KnownTrajectoryFunction = std::function<void(double t, VectorXd& q_known, VectorXd& qdd_known)>;

    // Exact position of the motion-controlled dof at time t (full-dof
    // vector); their qd and qdd follow from it, so q lands on the command with
    // no drift.
    using PositionCommandFunction = std::function<void(double t, VectorXd& q_cmd)>;
    // Commanded displacement y_i = l_i(q0) - l_i(q) [m] per input (size n_act, like u;
    // read only for length-controlled inputs), q0 = 0, y > 0 reels in. Unset: last value, initially 0.
    using ActuatorDisplacementFunction = std::function<void(double t, VectorXd& displacement_command)>;

    // The integrator. Implicit Euler handles equality rows only (closures, bilateral
    // actuators, motion control): a model that can have an inequality row (collision
    // model, unilateral tendon, joint limit) steps with Imex, and ImplicitEuler throws.
    enum class Integrator
    {
        Imex,         // semi-implicit Euler, one linear solve per step
        ImplicitEuler // implicit Euler, Newton per step
    };

    struct StepOptions
    {
        double dt = 1.0e-3;
        Integrator integrator = Integrator::Imex; // ImplicitEuler: equality-only models

        // Implicit Euler's Newton solve (see compute_implicit_euler_step).
        double newton_tol = 1.0e-10;
        int newton_max_iters = 20;
        double chord_tol = 0.0; // > 0 reuses the Newton Jacobian while the residual contracts

        // imex_step: contacts, the iterative solver of its inequality rows, the joint-limit
        // margin and recover_inputs (the holding inputs of the motion-controlled dof).
        ImexStepOptions imex;
    };

    // What drives the step. `inputs` is called at the step's end time and sets
    // u (the given inputs) and the velocity of the motion-controlled dof.
    // Optional, for those dof, in order of priority:
    //   known: exact q and qdd (an analytic trajectory); a step solved with
    //          inequality rows recomputes qdd from qd.
    //   q_cmd: exact q; qd and qdd follow from it (position-primary, no drift).
    struct StepInputs
    {
        InputFunction inputs;
        KnownTrajectoryFunction known;
        PositionCommandFunction q_cmd;
        ActuatorDisplacementFunction displacement_command;
    };

    // Optional per-step outputs. Counters and timings accumulate (+=).
    struct StepDiagnostics
    {
        ConstraintSolveStats solve;      // the last iterative constraint solve (IMEX steps with inequality rows)
        ImexStepTimings timings;     // contact steps: free solve / collision / contact solve [s]
        NewtonStats newton;      // implicit Euler: steps, Jacobian refreshes, chord iterations
        std::vector<ContactForceSample>* forces = nullptr; // set to receive the step's contact forces
        std::string error;              // why step() returned false
    };

    // Everything step() needs besides the model and the state, preallocated
    // once for (model, collision model, options): stepping does not allocate.
    struct StepWorkspace
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        DAEKnownUnknown idx;
        ImplicitEulerWorkspace implicit;
        ImexWorkspace imex;
        CollisionData collision;
        ConstraintWorkspace contact;
        VectorXd q_n, qd_n;                     // pre-step state
        VectorXd q_known, qd_known, qdd_known;  // commands for the motion-controlled dof
        VectorXd displacement_command;

        StepWorkspace() = default;
        StepWorkspace(const Linkage& model, const CollisionModel* cm, const StepOptions& opt = {})
        {
            resize(model, cm, opt);
        }
        // Sizes everything for (model, collision model, options).
        void resize(const Linkage& model, const CollisionModel* cm, const StepOptions& opt = {});
        // Forgets everything carried from earlier steps (contact and row warm starts,
        // the solver histories, collision warm starts, the implicit-Euler chord
        // Jacobian), keeping the allocations: the next step from any state matches
        // one on a freshly sized workspace. Call it when a run restarts from a new state.
        void restart();
    };

    // True if the model can have an inequality row: a collision model, a unilateral
    // tendon or a joint limit. Such a model steps with Integrator::Imex only.
    bool can_have_inequality_rows(const Linkage& model, const CollisionModel* cm);

    // One fixed step from the state in data at time t to t + opt.dt,
    // in place. cm: the collision model, or nullptr without contact geometry (the
    // workspace must have been sized for the same choice). opt.integrator picks
    // compute_implicit_euler_step or imex_step; ImplicitEuler on a model that can have
    // inequality rows throws std::invalid_argument.
    // Returns false, with diag->error set when given, if the step fails (the
    // Newton solve did not converge, or the state went non-finite).
    bool step(const Linkage& model, const CollisionModel* cm, LinkageData& data,
              StepWorkspace& ws, double t, const StepInputs& in, const StepOptions& opt,
              StepDiagnostics* diag = nullptr);

    // Steps from t = 0 to T_total (round(T_total / dt) steps) from the state in
    // data, recording every step into traj (sized here). force_log
    // (contact only, optional) receives each frame's contact forces (frame 0
    // empty); newton (optional) accumulates the implicit-Euler counters.
    // Throws std::runtime_error if a step fails.
    void rollout(const Linkage& model, const CollisionModel* cm, LinkageData& data,
                 double T_total, const StepInputs& in, const StepOptions& opt, Trajectory& traj,
                 std::vector<std::vector<ContactForceSample>>* force_log = nullptr,
                 NewtonStats* newton = nullptr);

} // namespace sorosimpp
