#pragma once

// Implicit Euler for a system with known and solved coordinates and inputs, by Newton or
// chord iterations on a caller-supplied residual.
// Internal: use step() (algorithms/integrators/TimeStepping). Not part of the public API.

#include "sorosimpp/math/types.hpp"
#include <functional>
#include <limits>
#include <vector>
#include <Eigen/Dense>

namespace sorosimpp
{
    // Generic known/unknown split for one implicit-Euler DAE step.
    struct DAEKnownUnknown
    {
        std::vector<int> free_dofs;
        std::vector<int> driven_dofs;
        std::vector<int> given_inputs;
        std::vector<int> solved_inputs;

        // Extra algebraic unknowns, all solved every step (the closures' Lagrange
        // multipliers). 0: none.
        int n_lambda = 0;

        // # coordinate-constrained dof. solved_inputs may append further unknown
        // inputs, each with its own residual row (actuator length control).
        int n_k() const { return static_cast<int>(driven_dofs.size()); }
    };

    struct ImplicitEulerWorkspace
    {
        // State at the start of the step (caller fills before calling implicit_euler_DAE_solve).
        VectorXd q_n, qd_n;

        // Residual and its Jacobians wrt q/qd/qdd/u/lambda, filled by the
        // caller's DAEResidualFn. R (and every dR_*) has n_dof + n_lambda +
        // n_length rows: the dynamics residual ID - tau (- constraint reaction),
        // then the caller's algebraic rows (e.g. the Baumgarte-stabilized
        // loop-closure constraint, the actuator length rows).
        // dR_dq/dqd/dqdd have n_dof columns, dR_dlambda n_lambda.
        VectorXd R;
        MatrixXd dR_dq, dR_dqd, dR_dqdd, dR_du, dR_dlambda;

        // Total dR/dqd through the implicit-Euler chain rule (rows = R.size(),
        // cols = n_dof; lambda has no chain rule of its own, dR_dlambda is used
        // as-is), and the Newton matrix dR/dz for the unknowns
        // z = [free qd, solved u, lambda] gathered from it.
        MatrixXd dR_total_dqd;
        MatrixXd dR_dz;
        VectorXd delta;
        VectorXd neg_R;
        VectorXd s_equil; // sqrt(|diag J|) -- Jacobi equilibration of the Newton system
        Eigen::PartialPivLU<MatrixXd> lu;

        // Diagonal equilibration of the Newton system is kept off.
        bool equilibrate = false;

        // Snapshot for undoing a failed chord (Jacobian-reuse) step.
        VectorXd qd_rollback, u_rollback, lambda_rollback;
        // Snapshot of the state just before the last Newton step, so a step that
        // increased the residual can be backtracked (line search).
        VectorXd qd_pre, u_pre, lambda_pre;
        bool jacobian_valid = false;

        // Residual norm at last convergence (or give-up); gates chord reuse on the next call.
        double last_residual_norm = std::numeric_limits<double>::infinity();

        // Newton unknowns are exactly qd (every q free, in order; no unknown u, no lambda):
        // factor (equilibrated) dR_total_dqd directly instead of gathering dR_dz.
        bool only_velocity_unknowns = false;

        void resize(int n_dof, int n_act, int n_lambda = 0, int n_length = 0); // sizes everything
    };

    // Fills ws.R, and if want_jacobian also ws.dR_dq/dR_dqd/dR_dqdd/dR_du, at the
    // current (q, qd, qdd, u).
    using DAEResidualFn = std::function<void(bool want_jacobian)>;

    struct ImplicitEulerStats
    {
        long long n_jacobian_refreshes = 0;
        long long n_chord_iters = 0;
    };

    // q_{n+1} = q_n + dt*qd_{n+1};  qdd_{n+1} = (qd_{n+1} - qd_n)/dt
    void backward_euler_sync(const VectorXd& q_n, const VectorXd& qd_n, double dt,
                           const VectorXd& qd, VectorXd& q, VectorXd& qdd);

    // Single Newton update from the already-assembled ws.dR_total_dqd/ws.dR_du/ws.dR_dlambda.
    // lambda must be sized idx.n_lambda (empty when there are no closed-chain
    // constraints -- see DAEKnownUnknown::n_lambda).
    void implicit_euler_DAE_newton_update(const DAEKnownUnknown& idx,
                                      VectorXd& qd, VectorXd& u, VectorXd& lambda,
                                      ImplicitEulerWorkspace& ws,
                                      bool refresh_jacobian = true);

    // Drives one implicit-Euler DAE step to Newton convergence. chord_tol > 0
    // enables Jacobian reuse (modified Newton): the cached LU,
    // possibly from an earlier step, is kept while the residual contracts by
    // at least half per iteration, else refreshed; a chord step that increases
    // the residual rolls back and refreshes. chord_tol = 0.0 disables reuse.
    // Only chord_tol's sign matters.
    // Prescribed-motion overrides for idx.driven_dofs's dof (indexed by full dof):
    //  - q_known only        -> position-primary: q is set, qd/qdd derived from it
    //                           via the backward-Euler stencil (drift-free q, no
    //                           independent velocity input).
    //  - q_known + qdd_known -> caller has a consistent analytic trajectory: q and
    //                           qdd set independently, qd stays as inputs() set it.
    //  - qdd_known only       -> qdd overridden, q/qd integrate.
    //  - neither              -> plain backward-Euler for those dof.
    // lambda must be sized idx.n_lambda on entry (empty without closures); it is
    // Newton-updated like qd and u, starting from the value passed in.
    bool implicit_euler_DAE_solve(const DAEKnownUnknown& idx,
                               const VectorXd& q_n, const VectorXd& qd_n, double dt,
                               VectorXd& q, VectorXd& qd, VectorXd& qdd, VectorXd& u, VectorXd& lambda,
                               ImplicitEulerWorkspace& ws, const DAEResidualFn& eval_residual,
                               double tol = 1.0e-10, int max_iters = 20, double chord_tol = 0.0,
                               ImplicitEulerStats* stats = nullptr,
                               const VectorXd* qdd_known = nullptr,
                               const VectorXd* q_known = nullptr);

} // namespace sorosimpp
