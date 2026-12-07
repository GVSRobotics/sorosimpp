#pragma once

// Static equilibrium: the q (and unknown inputs and closure forces) at which the model is
// at rest under its given inputs. No contact, unilateral tendons or joint limits.

#include "sorosimpp/math/types.hpp"
#include <Eigen/QR>
#include <limits>
#include "sorosimpp/algorithms/mechanics/EquilibriumResidual.hpp"

namespace sorosimpp
{
    // Root finders for the static residual (algorithms/EquilibriumResidual). They share the
    // unknowns, scaling, convergence test and result, and differ in the step rule.
    enum class EquilibriumMethod
    {
        DampedNewton,      // Newton step + backtracking on the scaled residual norm
        TrustRegionDogleg, // Powell dogleg (Gauss-Newton / Cauchy) in a trust region on ||dz||
    };

    struct EquilibriumOptions
    {
        EquilibriumMethod method = EquilibriumMethod::DampedNewton;
        double force_tolerance = 1e-9;      // Infinity norm of generalized force balance.
        double constraint_tolerance = 1e-9; // Infinity norm of closure/length residuals (rad/m).
        int max_iterations = 50;
        int max_step_trials = 20;            // Per iteration: step halvings 1, 1/2, ... (damped
                                           // Newton) or rejected trust-region steps (dogleg).
        // Dogleg only:
        double initial_radius = 1.0;        // Initial trust radius on ||dz||_2.
        double accept_ratio = 1e-4;         // Accept a step when actual/predicted reduction exceeds it.
    };

    enum class EquilibriumStatus { Converged, MaxIterations, SingularJacobian, StepFailed, NonFinite };

    struct EquilibriumResult
    {
        bool converged = false;
        EquilibriumStatus status = EquilibriumStatus::MaxIterations;
        int iterations = 0;
        int residual_evaluations = 0;
        int jacobian_evaluations = 0;
        double force_norm = std::numeric_limits<double>::infinity();
        double constraint_norm = std::numeric_limits<double>::infinity();
    };

    // The residual workspace (R and its Jacobians, algorithms/EquilibriumResidual)
    // plus the solver scratch.
    struct EquilibriumWorkspace : EquilibriumResidualWorkspace
    {
        // Unknowns z = [q_unknown, u_unknown, lambda]. dR_dz = dR/dz, with
        // R scaled by the tolerances (r = rhs); factored by qr.
        MatrixXd dR_dz;
        VectorXd rhs, step, q_saved, u_saved, lambda_saved;
        Eigen::ColPivHouseholderQR<MatrixXd> qr;
        // Dogleg: r at the iterate, gradient J'r, Gauss-Newton and Cauchy
        // steps, J*step.
        VectorXd r0, gradient, step_GN, step_cauchy, Jstep;

        void resize(const Linkage& model); // sizes everything for the model
        EquilibriumWorkspace() = default;
        explicit EquilibriumWorkspace(const Linkage& model) { resize(model); }
    };

    // Solves for q_unknown, u_unknown and the closure multipliers
    // (lambda, kept between solves as a warm start) with
    // options.method. Prescribes q_known/u_known, with qd/qdd zero on all
    // returns. Returns the last accepted iterate and residual norms; invalid
    // options/partitions throw. Length control: l(q) = l(q0) - y_cmd (nullptr: stored
    // y_cmd). Equality rows only: unilateral tendons and joint limits throw.
    // Damped Newton stops with SingularJacobian on a rank-deficient J; the
    // dogleg uses the least-squares Gauss-Newton step there (e.g. a neutral direction).
    EquilibriumResult solve_equilibrium(const Linkage& model, LinkageData& data,
                                      EquilibriumWorkspace& ws,
                                      const EquilibriumOptions& options = {},
                                      const VectorXd* displacement_command = nullptr);
}
