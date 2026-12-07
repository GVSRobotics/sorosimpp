#pragma once

// The generalized force of actuation, elasticity and damping, tau = B u - K q - D qd.

#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // data.tau = tau_a - K q - D qd at data.q, qd, u (compute_actuation_force, then K and D).
    void compute_tau(const Linkage& model, LinkageData& data);

    // data.tau from the data.tau_a already there.
    void assemble_tau_from_actuation(const Linkage& model, LinkageData& data);

    // data.tau and data.dtau_dq = dtau_a_dq - K. The others are dtau/dqd = -D (Linkage::D) and
    // dtau/du = B (data.B).
    void compute_tau_jacobians(const Linkage& model, LinkageData& data);

} // namespace sorosimpp
