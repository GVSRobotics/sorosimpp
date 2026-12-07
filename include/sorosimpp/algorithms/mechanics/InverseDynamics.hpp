#pragma once

// Inverse dynamics, mass matrix and gravity force of a Linkage.

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Inverse dynamics: ID = M(q) qdd - F(q, qd), the generalized force balance left
    // after gravity, point and external wrenches, straight-actuator forces (at data.u) and loop-closure
    // reactions (at data.lambda), from data.q, qd, qdd. Result in data.ID, with the
    // closure residual in data.constraint_residual.
    // Runs the forward pass, the applied wrenches and the backward pass in order.
    void inverse_dynamics(const Linkage& model, LinkageData& data);

    // Also data.dID_dq, dID_dqd, dID_dqdd (= M) and the closure Jacobians.
    void inverse_dynamics_jacobian(const Linkage& model, LinkageData& data);

    // The mass matrix M(q) at data.q (dof x dof, in data.M). No allocation.
    const MatrixXd& mass_matrix(const Linkage& model, LinkageData& data);

    // The gravity term G(q) = ID(q, 0, 0) at data.q, without wrenches, actuators or closures
    // (dof, in data.ID): the generalized force that holds the model against gravity is
    // G(q) + K q. No allocation.
    const VectorXd& gravity_forces(const Linkage& model, LinkageData& data);
}
