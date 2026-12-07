#pragma once

// The residual of the static equilibrium and its Jacobians.
// Internal: use solve_equilibrium. Not part of the public API.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // The static residual and its Jacobians, independent of the solver that
    // drives them (algorithms/EquilibriumSolver).
    // TODO: equilibrium with contact.
    struct EquilibriumResidualWorkspace
    {
        // R = [ID(q,0,0) - A'*lambda - tau(q,0,u); e(q); l(q)-l_cmd], same sign as the
        // dynamics residual. The closure rows live in data as in
        // the dynamics: lambda, constraint_residual = e_i = Phi' log(g_AB),
        // d_constraint_residual_dq = de_dq, constraint_jacobian = A_i = Phi' J_rel.
        // The reaction rides the backward pass (as applied wrenches), so
        // ID / dID_dq already include -A'*lambda.
        VectorXd R;
        MatrixXd dR_dq, dR_du, dR_dlambda; // closure rows of dR_du / dR_dlambda stay zero once sized

        void resize(const Linkage& model); // sizes everything for the model
        EquilibriumResidualWorkspace() = default;
        explicit EquilibriumResidualWorkspace(const Linkage& model) { resize(model); }
    };

    // The residual at q, u, lambda. Sets ID/tau/tau_a/B and the closure rows. Data and ws
    // must be sized for model (not checked here).
    void compute_equilibrium_residual(const Linkage& model, LinkageData& data, EquilibriumResidualWorkspace& ws);
    // Also dID_dq, dtau_a_dq/dtau_dq and the workspace derivatives.
    void compute_equilibrium_residual_jacobians(const Linkage& model, LinkageData& data,
                                             EquilibriumResidualWorkspace& ws);

} // namespace sorosimpp
