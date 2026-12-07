#pragma once

// The backward pass of the recursive inverse dynamics.
// Internal: call inverse_dynamics, mass_matrix or gravity_forces (InverseDynamics.hpp), which
// run the passes in order. Not part of the public API.

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Recursive inverse dynamics over Linkage::joints, child before parent. Each tier
    // pairs with the forward tier of the same name.
    // Applied wrenches are an input: the caller computes them between the passes (closure
    // step, PointWrench, StraightActuation), so the order is forward -> applied ->
    // backward. Each tier adds the pending LinkageData::applied_wrenches.

    // ID only.
    void inverse_dynamics_backward(const Linkage& model, LinkageData& data);
    // ID, dID_dq, dID_dqd and dID_dqdd (= M, also written to M).
    void inverse_dynamics_backward_jacobian(const Linkage& model, LinkageData& data);
    // ID and M, without the q/qd derivatives: needs only J from
    // inverse_dynamics_forward_mass. Cheapest way to get M and the bias (used by IMEX).
    void inverse_dynamics_backward_mass(const Linkage& model, LinkageData& data);

    // M only (data.M = dID_dqdd): no ID, no bias. Needs the poses and J.
    // TODO replace with CRBA-style mass matrix assembly.
    void backward_mass(const Linkage& model, LinkageData& data);

    // Static inverse dynamics ID(q, 0, 0): gravity plus the pending applied wrenches. Call
    // the matching equilibrium forward tier and the applied-wrench step first.
    void backward_equilibrium(const Linkage& model, LinkageData& data);
    // The same, and dID_dq.
    void backward_equilibrium_jacobian(const Linkage& model, LinkageData& data);

} // namespace sorosimpp
