#include "sorosimpp/algorithms/mechanics/DynamicsResidual.hpp"

#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        void length_residual(const Linkage& model, LinkageData& data, ImplicitEulerWorkspace& ws, bool jacobians)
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
                    ws.dR_dqd.row(r).setZero();
                    ws.dR_dqdd.row(r).setZero();
                    ws.dR_du.row(r).setZero();
                    ws.dR_dlambda.row(r).setZero();
                }
            }
        }
    }
    // Order: forward pass, applied wrenches (closure
    // reactions -A'*lambda, point wrenches), one backward pass.

    void compute_dynamics_residual(const Linkage& model, LinkageData& data, ImplicitEulerWorkspace& ws)
    {
        const int n_dof = model.dof();
        const int n_lambda = model.num_closure_rows();

        inverse_dynamics(model, data);
        compute_tau(model, data);

        ws.R.head(n_dof).noalias() = data.ID;
        ws.R.head(n_dof).noalias() -= data.tau;
        if (n_lambda > 0)
            ws.R.segment(n_dof, n_lambda) = data.constraint_residual;
        length_residual(model, data, ws, false);
    }

    void compute_dynamics_residual_jacobians(const Linkage& model, LinkageData& data, ImplicitEulerWorkspace& ws)
    {
        const int n_dof = model.dof();
        const int n_lambda = model.num_closure_rows();

        inverse_dynamics_jacobian(model, data);
        compute_tau_jacobians(model, data); // also fills data.tau

        ws.R.head(n_dof).noalias() = data.ID;
        ws.R.head(n_dof).noalias() -= data.tau;

        ws.dR_dq.topRows(n_dof).noalias() = data.dID_dq;
        ws.dR_dq.topRows(n_dof).noalias() -= data.dtau_dq;

        ws.dR_dqd.topRows(n_dof).noalias() = data.dID_dqd;
        if (model.is_damped)
            ws.dR_dqd.topRows(n_dof).noalias() += model.D; // d(tau)/dqd = -D when damping is enabled

        ws.dR_dqdd.topRows(n_dof).noalias() = data.dID_dqdd; // tau has no qdd dependence

        ws.dR_du.topRows(n_dof).noalias() = -data.B; // d(tau)/du = B of the rods, d(ID)/du = -B of the straight cables

        if (n_lambda > 0)
        {
            ws.R.segment(n_dof, n_lambda) = data.constraint_residual;

            // Reaction -A'*lambda is linear in lambda (its q-sensitivity is in dID_dq).
            ws.dR_dlambda.topRows(n_dof).noalias() = -data.constraint_jacobian.transpose();
            ws.dR_dlambda.middleRows(n_dof, n_lambda).setZero(); // constraint residual has no lambda dependence

            ws.dR_dq.middleRows(n_dof, n_lambda) = data.d_constraint_residual_dq;
            ws.dR_dqd.middleRows(n_dof, n_lambda) = data.d_constraint_residual_dqd;
            ws.dR_dqdd.middleRows(n_dof, n_lambda) = data.constraint_jacobian; // == A
            ws.dR_du.middleRows(n_dof, n_lambda).setZero();
        }
        length_residual(model, data, ws, true);
    }

} // namespace sorosimpp
