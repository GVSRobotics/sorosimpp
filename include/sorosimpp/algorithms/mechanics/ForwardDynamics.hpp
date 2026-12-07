#pragma once

// Forward dynamics qdd(q, qd, u), with loop closures, and its derivatives. No contacts or
// joint limits: those are solved by step().

#include "sorosimpp/math/types.hpp"
#include <Eigen/Cholesky>

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // TODO (performance):
    // - Value tier: ABA (O(n), no M) instead of building and factoring M (O(n^3)).
    // - Jacobian tier: skip inverse_dynamics_backward_jacobian's dID_dqdd (== M, already factored).
    // - Jacobian tier: reuse inverse_dynamics_forward_mass's kinematics (only etad depends on qdd).
    // - tau is assembled twice (compute_tau, then compute_tau_jacobians).

    // The Cholesky factor of M(q), shared by the qdd solve and the three
    // Jacobian solves, plus the closure Schur complement. Heap-free after resize().
    struct ForwardDynamicsWorkspace
    {
        Eigen::LLT<MatrixXd> llt;   // M
        // Loop closures only (n_lambda > 0):
        MatrixXd W;                 // M^-1 A'           (n_dof x n_lambda)
        MatrixXd S;                 // A M^-1 A'         (n_lambda x n_lambda)
        Eigen::LLT<MatrixXd> S_llt; // factor of S
        MatrixXd T_q, T_u;          // Schur right-hand sides (n_lambda x n_dof / n_actuators)

        // Pre-sizes everything so the first real solve doesn't allocate.
        void resize(int n_dof, int n_lambda = 0, int n_act = 0)
        {
            llt.compute(MatrixXd::Identity(n_dof, n_dof));
            W.setZero(n_dof, n_lambda);
            S.setZero(n_lambda, n_lambda);
            S_llt.compute(MatrixXd::Identity(n_lambda, n_lambda));
            T_q.setZero(n_lambda, n_dof);
            T_u.setZero(n_lambda, n_act);
        }
        // The same, from the model's counts.
        void resize(const Linkage& model) { resize(model.dof(), model.num_closure_rows(), model.num_actuators()); }
    };

    // Solves for qdd (and, with loop closures, lambda):
    //   [M  -A'] [qdd   ]   [tau - bias]
    //   [A   0 ] [lambda] = [-e0       ],  bias = ID(q,qd,0), e0 = e(q,qd,0)
    // using inverse_dynamics_forward_mass -> closures + point wrenches -> inverse_dynamics_backward_mass and a
    // Schur complement on the factored M: qdd_f = M^-1 (tau - bias),
    // lambda = S^-1 (-e0 - A qdd_f), qdd = qdd_f + M^-1 A' lambda.
    // A must have full row rank (S is factored by Cholesky; throws otherwise).
    // Writes qdd, lambda, M, ID (= bias), tau_a, tau, B; leaves the
    // factors in ws.
    void compute_forward_dynamics(const Linkage& model, LinkageData& data, ForwardDynamicsWorkspace& ws);

    // qdd at data.q, qd, u (compute_forward_dynamics). No allocation.
    const VectorXd& forward_dynamics(const Linkage& model, LinkageData& data, ForwardDynamicsWorkspace& ws);
    // The same with a temporary workspace (allocates).
    const VectorXd& forward_dynamics(const Linkage& model, LinkageData& data);

    // d(qdd)/d(q, qd, u), by the implicit function theorem on the residual
    // R = [ID(q,qd,qdd) - A'lambda - tau(q,qd,u); e(q,qd,qdd)] = 0
    // (dR/d[qdd; lambda] = the KKT matrix above):
    //   d[qdd; lambda]/dx = KKT^-1 [dtau/dx - dID/dx; -de/dx],  x = q, qd, u
    // with dtau/dq = d(B u)/dq - K, dtau/dqd = -D, dtau/du = B, de/du = 0.
    // Two sweeps: the derivatives must be taken at the solved qdd/lambda, so
    // the cheap compute_forward_dynamics runs first, then one Jacobian sweep at
    // that state, reusing ws's factors.
    // Thread-safe on a shared Linkage with per-thread data and workspace.
    // Outputs (overwritten): dqdd_dq, dqdd_dqd (n_dof x n_dof), dqdd_du
    // (n_dof x n_actuators).
    void compute_forward_dynamics_jacobians(const Linkage& model, LinkageData& data,
                                         ForwardDynamicsWorkspace& ws,
                                         Eigen::Ref<MatrixXd> dqdd_dq,
                                         Eigen::Ref<MatrixXd> dqdd_dqd,
                                         Eigen::Ref<MatrixXd> dqdd_du);

} // namespace sorosimpp
