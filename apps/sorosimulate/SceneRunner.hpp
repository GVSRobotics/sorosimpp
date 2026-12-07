#pragma once

// A scene's live state: the workspaces, the current (q, qd, t), and the manual inputs and the
// mouse pull of the viewer.

#include <string>
#include <vector>

#include "PullSpring.hpp"
#include "scenes/Scene.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"

namespace sorosimpp
{
    // Totals over the steps taken since the last reset.
    struct RunStats
    {
        long long steps = 0;
        long long solve_steps = 0;      // steps solved iteratively (an inequality row)
        long long contact_steps = 0;    // steps with at least one contact
        long long nonconverged = 0;     // iterative solves not converged
        long long iterations = 0;       // iterative-solve iterations, summed
        int       max_iterations = 0;
        long long contacts = 0;         // contact constraints, summed
        long long broadphase_pairs = 0;
        double    peak_penetration = 0.0;
        ImexStepTimings timings;        // free solve / collision / constraint solve [s]
    };

    class SceneRunner
    {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        explicit SceneRunner(const Scene& scene);
        SceneRunner(const SceneRunner&) = delete;

        const Scene&          scene;
        LinkageData           data;
        double                dt;
        Integrator            integrator; // IMEX only when the model can have inequality rows
        ImexStepOptions       opt;        // dt, integrator and opt may be edited between steps
        double                t = 0.0;
        RunStats              stats;
        std::string           error;      // set when a step fails
        std::vector<ContactForceSample> forces; // contacts of the last step, world frame

        // Manual inputs (one value per scene.controls entry): they drive the model when the scene
        // has no controller, or while `manual` overrides it. Lengths and motions follow their
        // values smoothly.
        std::vector<double> inputs;
        bool manual = false;
        void set_manual(bool on);   // on: starts from the current inputs
        void clear_inputs();        // forces and lengths to zero, motions back to the start pose
        double current_input(int i) const; // what drives control i now

        // Pulls a point of the model toward a target (PullSpring); nullptr: no pull.
        void set_pull(int joint, const Matrix4d& offset, const Vector3d& target, double strength);
        double pull_force() const { return pull_force_; } // [N]
        void clear_pull();

        bool step();                       // one step; false, with `error` set, on failure
        void set_pose(const VectorXd& q);   // a new pose at rest, a fresh start for the solvers
        // Re-sizes the step workspace when the NCP rolling/spin option no longer matches it.
        void match_workspace();

        // Static equilibrium from the current pose and inputs (no contact). Converged: adopts the
        // solution at rest; otherwise the state is restored.
        EquilibriumResult solve_static(EquilibriumMethod method, double& ms);

    private:
        StepWorkspace ws_;
        StepInputs    in_;
        EquilibriumWorkspace equilibrium_ws_;
        VectorXd      displacement_command_;
        std::vector<double> value_, rate_; // smoothed lengths and motions
        bool          pulling_ = false;
        double        pull_force_ = 0.0;
        PullSpring    pull_;

        StepOptions step_options() const;
        void connect_inputs();
        void advance_manual();
        void apply_pull();
    };

    const char* formulation_name(const ImexStepOptions& opt); // Compliant, NCP (rigid), NCP (compliant)
    const char* status_name(EquilibriumStatus status);
    void print_header(const Scene& sc);
}
