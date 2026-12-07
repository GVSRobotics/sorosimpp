#include "sorosimpp/algorithms/mechanics/EquilibriumResidual.hpp"

#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"
#include "sorosimpp/algorithms/mechanics/PointWrench.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        void length_residual(const Linkage& model, LinkageData& data,
                            EquilibriumResidualWorkspace& ws, bool jacobians)
        {
            if (model.num_length_actuators() == 0) return;
            compute_actuator_lengths(model, data);
            const int first = model.dof() + model.num_closure_rows();
            for (int i = 0; i < model.num_length_actuators(); ++i)
            {
                const int u = model.dof_partition.length_inputs[i];
                const int r = first + i;
                ws.R(r) = data.actuator_lengths(u) - data.actuator_length_command(u);
                if (jacobians)
                {
                    ws.dR_dq.row(r) = data.B.col(u).transpose(); // dl/dq = B'
                    ws.dR_du.row(r).setZero();
                    ws.dR_dlambda.row(r).setZero();
                }
            }
        }
    }

    void EquilibriumResidualWorkspace::resize(const Linkage& model)
    {
        const int n = model.dof(), m = model.num_closure_rows(), a = model.num_actuators();
        const int rows = n + m + model.num_length_actuators();
        R.setZero(rows);
        dR_dq.setZero(rows, n);
        dR_du.setZero(rows, a);
        dR_dlambda.setZero(rows, m);
    }

    // Order: forward pass, applied wrenches (closure
    // reactions -A'*lambda, point wrenches), one backward pass -- so ID /
    // dID_dq already contain them. tau = tau_a - K*q.

    void compute_equilibrium_residual(const Linkage& model, LinkageData& data, EquilibriumResidualWorkspace& ws)
    {
        const int n_dof = model.dof();
        const int n_lambda = model.num_closure_rows();
        GeneralizedData& gen = data;

        forward_pose(model, data);
        compute_point_wrenches(model, data, /*jacobians=*/false);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/false);
        if (n_lambda > 0)
            closure_constraints_equilibrium(model, data);
        backward_equilibrium(model, data);
        compute_actuation_force(model, data);
        gen.tau = gen.tau_a;
        gen.tau.noalias() -= model.K * gen.q;

        ws.R.head(n_dof).noalias() = gen.ID;
        ws.R.head(n_dof).noalias() -= gen.tau;
        if (n_lambda > 0)
            ws.R.segment(n_dof, n_lambda) = gen.constraint_residual;
        length_residual(model, data, ws, false);
    }

    void compute_equilibrium_residual_jacobians(const Linkage& model, LinkageData& data,
                                             EquilibriumResidualWorkspace& ws)
    {
        const int n_dof = model.dof();
        const int n_lambda = model.num_closure_rows();
        GeneralizedData& gen = data;

        forward_equilibrium_jacobian(model, data);
        compute_point_wrenches(model, data, /*jacobians=*/true);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/true);
        if (n_lambda > 0)
            closure_jacobians_equilibrium(model, data);
        backward_equilibrium_jacobian(model, data);
        compute_actuation_force_jacobians(model, data);
        gen.tau = gen.tau_a;
        gen.tau.noalias() -= model.K * gen.q;
        gen.dtau_dq = gen.dtau_a_dq - model.K;

        ws.R.head(n_dof).noalias() = gen.ID;
        ws.R.head(n_dof).noalias() -= gen.tau;

        ws.dR_dq.topRows(n_dof).noalias() = gen.dID_dq;
        ws.dR_dq.topRows(n_dof).noalias() -= gen.dtau_dq;

        ws.dR_du.topRows(n_dof).noalias() = -gen.B; // d(ID)/du = 0, d(tau)/du = B

        if (n_lambda > 0)
        {
            ws.R.segment(n_dof, n_lambda) = gen.constraint_residual;
            ws.dR_dq.middleRows(n_dof, n_lambda) = gen.d_constraint_residual_dq;
            // Reaction -A'*lambda is linear in lambda (its q-sensitivity is in
            // dID_dq). Non-symmetric with the de_dq rows.
            ws.dR_dlambda.topRows(n_dof).noalias() = -gen.constraint_jacobian.transpose();
        }
        length_residual(model, data, ws, true);
    }

} // namespace sorosimpp
