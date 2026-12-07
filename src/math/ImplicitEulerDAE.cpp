#include "sorosimpp/math/ImplicitEulerDAE.hpp"

#include <algorithm>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        bool only_velocity_unknowns(const DAEKnownUnknown& idx, int n_dof)
        {
            if (idx.n_lambda != 0 || !idx.solved_inputs.empty())
                return false; // unknown u or lambda: gather dR_dz
            if (!idx.driven_dofs.empty() || static_cast<int>(idx.free_dofs.size()) != n_dof)
                return false;
            for (int i = 0; i < n_dof; ++i)
                if (idx.free_dofs[i] != i)
                    return false;
            return true;
        }
    }

    void ImplicitEulerWorkspace::resize(int n_dof, int n_act, int n_lambda, int n_length)
    {
        const int n_rows = n_dof + n_lambda + n_length;

        q_n.resize(n_dof);
        qd_n.resize(n_dof);
        R.resize(n_rows);
        dR_dq.resize(n_rows, n_dof);
        dR_dqd.resize(n_rows, n_dof);
        dR_dqdd.resize(n_rows, n_dof);
        dR_du.resize(n_rows, n_act);
        dR_dlambda.resize(n_rows, n_lambda);
        dR_total_dqd.resize(n_rows, n_dof);
        // Square: unknowns [free qd; unknown u; lambda], one row each.
        dR_dz.resize(n_rows, n_rows);
        delta.resize(n_rows);
        neg_R.resize(n_rows);
        s_equil.setOnes(n_rows);
        qd_rollback.resize(n_dof);
        u_rollback.resize(n_act);
        lambda_rollback.resize(n_lambda);
        qd_pre.resize(n_dof);
        u_pre.resize(n_act);
        lambda_pre.resize(n_lambda);
    }

    void backward_euler_sync(const VectorXd& q_n, const VectorXd& qd_n, double dt,
                           const VectorXd& qd, VectorXd& q, VectorXd& qdd)
    {
        q.noalias() = q_n;
        q.noalias() += dt * qd;
        qdd.noalias() = qd;
        qdd.noalias() -= qd_n;
        qdd *= (1.0 / dt);
    }

    void implicit_euler_DAE_newton_update(const DAEKnownUnknown& idx,
                                      VectorXd& qd, VectorXd& u, VectorXd& lambda,
                                      ImplicitEulerWorkspace& ws,
                                      bool refresh_jacobian)
    {
        const int n_free = static_cast<int>(idx.free_dofs.size());
        const int n_qk = static_cast<int>(idx.solved_inputs.size());
        const int n_lambda = idx.n_lambda;

        if (refresh_jacobian)
        {
            if (ws.only_velocity_unknowns)
            {
                // Jacobi equilibration rescales dR_total_dqd to improve conditioning:
                // Jhat = S^-1 J S^-1, S = diag(sqrt|J_ii|). Solve Jhat (S dq) =
                // S^-1 (-R), then recover dq = S^-1 (S dq).
                if (ws.equilibrate)
                {
                    ws.s_equil = ws.dR_total_dqd.diagonal().cwiseAbs().cwiseMax(1.0e-30).cwiseSqrt();
                    ws.dR_total_dqd.array().colwise() /= ws.s_equil.array();
                    ws.dR_total_dqd.array().rowwise() /= ws.s_equil.transpose().array();
                }
                else
                    ws.s_equil.setOnes(ws.dR_total_dqd.rows()); // downstream unscales become no-ops
                ws.lu.compute(ws.dR_total_dqd);
            }
            else
            {
                for (int k = 0; k < n_free; ++k)
                    ws.dR_dz.col(k) = ws.dR_total_dqd.col(idx.free_dofs[k]);
                for (int k = 0; k < n_qk; ++k)
                    ws.dR_dz.col(n_free + k) = ws.dR_du.col(idx.solved_inputs[k]);
                // lambda is always fully unknown (no index array): its
                // columns come directly from dR_dlambda, in order, same as
                // u's unknown columns come directly from dR_du.
                for (int k = 0; k < n_lambda; ++k)
                    ws.dR_dz.col(n_free + n_qk + k) = ws.dR_dlambda.col(k);
                ws.lu.compute(ws.dR_dz);
            }
            ws.jacobian_valid = true;
        }

        ws.neg_R.noalias() = -ws.R;
        if (ws.only_velocity_unknowns)
            ws.neg_R.array() /= ws.s_equil.array(); // S^-1 (-R)
        // Manual permute + triangular-solve instead of ws.lu.solve(...) --
        // the generic Solve<> expression assignment allocates a heap temporary
        // even though ws.delta is already sized; this in-place form doesn't.
        ws.delta.noalias() = ws.lu.permutationP()*ws.neg_R;
        ws.lu.matrixLU().template triangularView<Eigen::UnitLower>().solveInPlace(ws.delta);
        ws.lu.matrixLU().template triangularView<Eigen::Upper>().solveInPlace(ws.delta);
        if (ws.only_velocity_unknowns)
            ws.delta.array() /= ws.s_equil.array(); // dq = S^-1 (S dq)

        // Step cap: near-singular Jacobians can create absurd Newton steps.
        // Bound the largest update component to a physical scale so the solver
        // takes several bounded steps instead of exploding. No-op for normal
        // well-scaled Jacobians.
        {
            constexpr double STEP_CAP_ABS = 1.0e3; // rad/s or m/s -- nothing physical steps this far;
                                                  // absolute (not state-relative) so a runaway can't
                                                  // inflate its own cap.
            const double delta_max = ws.delta.cwiseAbs().maxCoeff();
            if (delta_max > STEP_CAP_ABS)
                ws.delta *= (STEP_CAP_ABS / delta_max);
        }

        for (int k = 0; k < n_free; ++k)
            qd(idx.free_dofs[k]) += ws.delta(k);
        for (int k = 0; k < n_qk; ++k)
            u(idx.solved_inputs[k]) += ws.delta(n_free + k);
        for (int k = 0; k < n_lambda; ++k)
            lambda(k) += ws.delta(n_free + n_qk + k);
    }

    namespace
    {
        // dR/dqd_eff = dt*dR_dq + dR_dqd + (1/dt)*dR_dqdd -- the implicit-Euler
        // chain rule through q = q_n + dt*qd and qdd = (qd - qd_n)/dt.
        void combine_implicit_euler_jacobian(double dt, ImplicitEulerWorkspace& ws)
        {
            ws.dR_total_dqd.noalias() = dt * ws.dR_dq;
            ws.dR_total_dqd.noalias() += ws.dR_dqd;
            ws.dR_total_dqd.noalias() += (1.0 / dt) * ws.dR_dqdd;
        }

        // Chord convergence is only linear, not quadratic like a fresh Newton
        // step -- require at least this much reduction per chord step, or
        // escalate to a refresh instead of crawling for the rest of max_iters.
        constexpr double CHORD_PROGRESS_FACTOR = 0.1;
    }

    bool implicit_euler_DAE_solve(const DAEKnownUnknown& idx,
                               const VectorXd& q_n, const VectorXd& qd_n, double dt,
                               VectorXd& q, VectorXd& qd, VectorXd& qdd, VectorXd& u, VectorXd& lambda,
                               ImplicitEulerWorkspace& ws, const DAEResidualFn& eval_residual,
                               double tol, int max_iters, double chord_tol,
                               ImplicitEulerStats* stats, const VectorXd* qdd_known,
                               const VectorXd* q_known)
    {
        // idx is invariant for the step -- scan once instead of on every refresh.
        ws.only_velocity_unknowns = only_velocity_unknowns(idx, static_cast<int>(qd.size()));

        // backward_euler_sync, then apply the prescribed-motion overrides for the
        // known dof:
        //  - q_known without qdd_known -> position-primary: q is set and qd/qdd
        //    are *derived* from it via the backward-Euler stencil, so q[known]
        //    lands on the command exactly with no drift and there is no
        //    independent (possibly inconsistent) velocity input.
        //  - both given -> the caller has a mutually-consistent analytic
        //    trajectory: q and qdd are set independently, qd stays as inputs()
        //    prescribed it (O(dt)-accurate on all three).
        //  - qdd_known only -> acceleration override, q/qd integrate.
        const bool position_primary = q_known && !qdd_known;
        auto sync_state = [&]()
        {
            backward_euler_sync(q_n, qd_n, dt, qd, q, qdd);
            if (position_primary)
            {
                for (int k : idx.driven_dofs)
                {
                    q(k)   = (*q_known)(k);
                    qd(k)  = (q(k) - q_n(k)) / dt;
                    qdd(k) = (qd(k) - qd_n(k)) / dt;
                }
            }
            else
            {
                if (qdd_known)
                    for (int k : idx.driven_dofs)
                        qdd(k) = (*qdd_known)(k);
                if (q_known)
                    for (int k : idx.driven_dofs)
                        q(k) = (*q_known)(k);
            }
        };

        // Reuse (chord_tol > 0): start from the cached factorization, possibly
        // from an earlier step, and keep it while the residual contracts; the
        // first iteration has no previous norm to compare against.
        const bool reuse = chord_tol > 0.0;
        bool have_factorization = ws.jacobian_valid;
        bool try_chord = reuse && have_factorization;
        double prev_norm = std::numeric_limits<double>::infinity();

        // Rollback target for the first chord attempt: this call's entry state.
        ws.qd_rollback = qd;
        ws.u_rollback = u;
        ws.lambda_rollback = lambda;

        // After one rollback, disable chord for the rest of this step --
        // retrying would just reproduce the same failure.
        bool chord_disabled_this_step = false;

        const int n_free_lu = static_cast<int>(idx.free_dofs.size());
        const int n_qk_lu   = static_cast<int>(idx.solved_inputs.size());
        const int n_lambda_lu = idx.n_lambda;
        bool prev_step_was_newton = false; // last applied step was a full (backtrackable) Newton step
        bool prev_step_was_chord = false;  // last applied step reused the factorization

        for (int iter = 0; iter < max_iters; ++iter)
        {
            sync_state();
            eval_residual(!try_chord);
            double norm = ws.R.norm();

            // Chord step made things worse -- undo and refresh (Jacobian too stale).
            if (prev_step_was_chord && norm >= prev_norm)
            {
                qd = ws.qd_rollback;
                u = ws.u_rollback;
                lambda = ws.lambda_rollback;
                sync_state();
                eval_residual(true);
                norm = ws.R.norm(); // == prev_norm (same state) up to fp reordering
                try_chord = false;
                chord_disabled_this_step = true;
            }

            // A full Newton step overshot; backtrack until residual drops,
            // then refresh at the backtracked state.
            else if (prev_step_was_newton && norm > prev_norm)
            {
                try_chord = false;
                double alpha = 1.0;
                int bt = 0;
                for (; bt < 12 && norm > prev_norm; ++bt)
                {
                    alpha *= 0.5;
                    qd = ws.qd_pre;
                    u  = ws.u_pre;
                    lambda = ws.lambda_pre;
                    for (int k = 0; k < n_free_lu; ++k)
                        qd(idx.free_dofs[k]) += alpha * ws.delta(k);
                    for (int k = 0; k < n_qk_lu; ++k)
                        u(idx.solved_inputs[k]) += alpha * ws.delta(n_free_lu + k);
                    for (int k = 0; k < n_lambda_lu; ++k)
                        lambda(k) += alpha * ws.delta(n_free_lu + n_qk_lu + k);
                    sync_state();
                    eval_residual(false);
                    norm = ws.R.norm();
                }
                if (bt > 0)
                {
                    eval_residual(true);
                    norm = ws.R.norm();
                }
            }

            if (norm < tol)
            {
                ws.jacobian_valid = have_factorization; // reusable by the next step
                ws.last_residual_norm = norm;
                return true;
            }

            // A chord step that helped too little: keep its state, but refresh
            // the Jacobian there before the next update.
            if (try_chord && prev_step_was_chord && norm >= CHORD_PROGRESS_FACTOR * prev_norm)
            {
                eval_residual(true);
                norm = ws.R.norm();
                try_chord = false;
            }

            if (try_chord)
            {
                ws.qd_rollback = qd;
                ws.u_rollback = u;
                ws.lambda_rollback = lambda;
                if (stats) ++stats->n_chord_iters;
                implicit_euler_DAE_newton_update(idx, qd, u, lambda, ws, /*refresh_jacobian=*/false);
                prev_step_was_newton = false;
                prev_step_was_chord = true;
            }
            else
            {
                combine_implicit_euler_jacobian(dt, ws);
                if (stats) ++stats->n_jacobian_refreshes;
                ws.qd_pre = qd;
                ws.u_pre = u;
                ws.lambda_pre = lambda;
                implicit_euler_DAE_newton_update(idx, qd, u, lambda, ws, /*refresh_jacobian=*/true);
                have_factorization = true;
                prev_step_was_newton = true;
                prev_step_was_chord = false;
            }

            // Next iteration reuses the factorization (modified Newton); its
            // contraction is checked once its residual is known.
            try_chord = reuse && !chord_disabled_this_step;
            prev_norm = norm;
        }

        ws.jacobian_valid = false;
        ws.last_residual_norm = std::numeric_limits<double>::infinity();
        // The last allowed update may have converged. Sync and check it before
        // reporting exhaustion of the iteration budget.
        sync_state();
        eval_residual(false);
        const double final_norm = ws.R.norm();
        if (final_norm < tol)
        {
            ws.last_residual_norm = final_norm;
            return true;
        }
        return false;
    }

} // namespace sorosimpp
