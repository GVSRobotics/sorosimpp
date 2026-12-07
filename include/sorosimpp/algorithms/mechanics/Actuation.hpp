#pragma once

// The actuation matrix B(q), tau_a = B u, its derivatives, and the actuator lengths.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // B(q) (dof x inputs, data.B). Straight actuators (algorithms/mechanics/
    // StraightActuation) have their columns in B (after any forward pass at the same q), but
    // their forces are not in tau_a: they enter ID as applied wrenches.
    void compute_actuation_matrix(const Linkage& model, LinkageData& data);
    // l(q) per input (m; summed over a shared input's actuators; 0 for joint inputs), after
    // a forward pass at q. Reuses the actuation pass's routed lengths at the same q.
    void compute_actuator_lengths(const Linkage& model, LinkageData& data);
    // y = l(q0) - l(q), q0 = 0, y > 0 reels in. Stores displacement_command = y_cmd (nullptr: keep, initially 0)
    // and the target l_cmd = l(q0) - y_cmd.
    void set_displacement_command(const Linkage& model, LinkageData& data, const VectorXd* displacement_command);
    // actuator_reference_lengths = l(q0), q0 = 0 (temporary workspace; allocates).
    void compute_length_reference(const Linkage& model, LinkageData& data);

    // B, and tau_a: the rods' actuation forces (routed actuators, joint inputs).
    void compute_actuation_force(const Linkage& model, LinkageData& data);

    // Also dtau_a_dq (dtau_a/du = B).
    void compute_actuation_force_jacobians(const Linkage& model, LinkageData& data);

} // namespace sorosimpp
