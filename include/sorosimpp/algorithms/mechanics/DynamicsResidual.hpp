#pragma once

// The residual of the equations of motion and its Jacobians, for the implicit integrator.
// Internal: use step(). Not part of the public API.

#include "sorosimpp/math/ImplicitEulerDAE.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // R = [ID(q,qd,qdd) - A'*lambda - tau(q,qd,u); e(q,qd,qdd)] at the state in
    // data; e is the acceleration-level Baumgarte closure residual
    // (algorithms/LoopClosure); then l(q) - l_cmd per length-controlled input.
    void compute_dynamics_residual(const Linkage& model, LinkageData& data, ImplicitEulerWorkspace& ws);

    // As above, plus the Jacobians of R (e rows included) wrt q, qd, qdd, u,
    // lambda (ws.dR_dq/dR_dqd/dR_dqdd/dR_du/dR_dlambda).
    void compute_dynamics_residual_jacobians(const Linkage& model, LinkageData& data, ImplicitEulerWorkspace& ws);

} // namespace sorosimpp
