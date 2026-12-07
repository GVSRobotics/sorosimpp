#include "sorosimpp/algorithms/mechanics/ForwardDynamics.hpp"

#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/PointWrench.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"

#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void compute_forward_dynamics(const Linkage& model, LinkageData& data, ForwardDynamicsWorkspace& ws)
    {
        GeneralizedData& gen = data;
        const int n_lambda = model.num_closure_rows();

        // (1) M(q) and bias = ID(q,qd,0) from the cheap ID+M sweep. With
        // closures, lambda = 0 so the bias carries no reaction; the closure
        // step also gives e0 = e(q,qd,0) and A.
        gen.qdd.setZero();
        inverse_dynamics_forward_mass(model, data);
        compute_point_wrenches(model, data, /*jacobians=*/false);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/false);
        if (n_lambda > 0)
        {
            if (ws.W.rows() != model.dof() || ws.W.cols() != n_lambda)
                throw std::invalid_argument("compute_forward_dynamics: call ws.resize(model) for loop closures");
            gen.lambda.setZero();
            closure_constraints(model, data, /*constraint_jacobian=*/true); // fill A which is de/dqdd.
        }
        inverse_dynamics_backward_mass(model, data);   // gen.ID now holds the bias; gen.M holds M(q)

        // (2) tau = B(q) u - K q - D qd, no actuation Jacobian.
        compute_tau(model, data);

        // (3) qdd_f = M^-1 (tau - bias), one Cholesky factor of M(q).
        ws.llt.compute(gen.M);
        gen.qdd = gen.tau;
        gen.qdd -= gen.ID;
        ws.llt.solveInPlace(gen.qdd);
        if (n_lambda == 0) return;

        // (4) Schur complement: S = A M^-1 A', lambda = S^-1 (-e0 - A qdd_f),
        // qdd = qdd_f + M^-1 A' lambda.
        const MatrixXd& A = gen.constraint_jacobian;
        ws.W = A.transpose();
        ws.llt.solveInPlace(ws.W);
        ws.S.noalias() = A * ws.W;
        ws.S_llt.compute(ws.S);
        if (ws.S_llt.info() != Eigen::Success)
            throw std::runtime_error("compute_forward_dynamics: closure Jacobian A is rank deficient");
        gen.lambda = -gen.constraint_residual;
        gen.lambda.noalias() -= A * gen.qdd;
        ws.S_llt.solveInPlace(gen.lambda);
        gen.qdd.noalias() += ws.W * gen.lambda;
    }

    const VectorXd& forward_dynamics(const Linkage& model, LinkageData& data, ForwardDynamicsWorkspace& ws)
    {
        compute_forward_dynamics(model, data, ws);
        return data.qdd;
    }

    const VectorXd& forward_dynamics(const Linkage& model, LinkageData& data)
    {
        ForwardDynamicsWorkspace ws;
        ws.resize(model);
        return forward_dynamics(model, data, ws);
    }

    void compute_forward_dynamics_jacobians(const Linkage& model, LinkageData& data,
                                         ForwardDynamicsWorkspace& ws,
                                         Eigen::Ref<MatrixXd> dqdd_dq,
                                         Eigen::Ref<MatrixXd> dqdd_dqd,
                                         Eigen::Ref<MatrixXd> dqdd_du)
    {
        GeneralizedData& gen = data;
        const int n_lambda = model.num_closure_rows();

        // (1) the cheap primal: qdd, lambda, M(q) factored (ws.llt), S factored.
        compute_forward_dynamics(model, data, ws);

        // (2) dID/dq, dID/dqd (including the reaction -A'lambda) and de/dq,
        // de/dqd AT the solved qdd/lambda -- the only full Jacobian sweep.
        inverse_dynamics_forward_jacobian(model, data);
        compute_point_wrenches(model, data, /*jacobians=*/true);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/true);
        if (n_lambda > 0)
            closure_jacobians(model, data);
        inverse_dynamics_backward_jacobian(model, data);

        // (3) dtau_a/dq, B = dtau_a/du.
        compute_tau_jacobians(model, data);          // dtau_dq = dtau_a_dq - K; also reassembles tau

        // (4) Top-block right-hand sides, then M^-1 (the open-chain answer).
        dqdd_dq = gen.dtau_dq;
        dqdd_dq -= gen.dID_dq;
        dqdd_dqd = -gen.dID_dqd;
        if (model.is_damped)
            dqdd_dqd -= model.D;
        dqdd_du = gen.B;
        ws.llt.solveInPlace(dqdd_dq);
        ws.llt.solveInPlace(dqdd_dqd);
        ws.llt.solveInPlace(dqdd_du);
        if (n_lambda == 0) return;

        // (5) Schur correction for each right-hand side [r1; r2]:
        // y1 = M^-1 r1 + W S^-1 (r2 - A M^-1 r1), with r2 = -de/dx (0 for u).
        const MatrixXd& A = gen.constraint_jacobian;
        ws.T_q = -gen.d_constraint_residual_dq;
        ws.T_q.noalias() -= A * dqdd_dq;
        ws.S_llt.solveInPlace(ws.T_q);
        dqdd_dq.noalias() += ws.W * ws.T_q;

        ws.T_q = -gen.d_constraint_residual_dqd;
        ws.T_q.noalias() -= A * dqdd_dqd;
        ws.S_llt.solveInPlace(ws.T_q);
        dqdd_dqd.noalias() += ws.W * ws.T_q;

        ws.T_u.setZero();
        ws.T_u.noalias() -= A * dqdd_du;
        ws.S_llt.solveInPlace(ws.T_u);
        dqdd_du.noalias() += ws.W * ws.T_u;
    }

} // namespace sorosimpp
