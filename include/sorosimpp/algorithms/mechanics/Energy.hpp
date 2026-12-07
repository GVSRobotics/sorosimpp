#pragma once

// Energies (J) and total spatial momentum of a Linkage at data.q, data.qd. Each
// function runs its own forward pass, so it is valid after any step; it overwrites
// the joint kinematics in data, not the state. No allocation.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    struct Energy
    {
        double kinetic = 0.0;       // 0.5 qd' M qd
        double gravitational = 0.0; // -sum m g . p_com, zero at the world origin
        double elastic = 0.0;       // 0.5 q' K q (rods, joint stiffness) + straight actuators' springs

        double potential() const { return gravitational + elastic; }       // J
        double total() const { return kinetic + gravitational + elastic; } // J
    };

    // All energies at data.q, data.qd.
    Energy compute_energy(const Linkage& model, LinkageData& data);
    // Total momentum [angular; linear] (N m s, N s) about the world origin, world axes.
    Vector6d compute_momentum(const Linkage& model, LinkageData& data);

} // namespace sorosimpp
