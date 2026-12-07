#pragma once

// The loop closures' constraint and reaction, in the dynamics and the equilibrium.
// Internal: closures come from Linkage::add_loop_closure. Not part of the public API.

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Loop-closure constraint rows stacked over
    // model.loop_closures into num_closure_rows() rows.
    //
    // Convention: A is the reference, B relative to A in A's
    // closure frame. g_AB = (g_A g_A_cl)^-1 (g_B g_B_cl), Omega_AB = log(g_AB); J_A/J_B,
    // eta_A/eta_B are joint_A/joint_B's J/eta transported through g_A_cl/g_B_cl; lambda is
    // the closure wrench on B in A's frame.
    //
    // Value tier (needs only g/eta/etad, e.g. inverse_dynamics_forward): queues the reaction
    // wrenches and fills
    //   constraint_residual  e_i = Phi' (Ad_g_AB etad_B - etad_A - ad(eta_A) Ad_g_AB eta_B
    //                                   + (2/T_BS)(Ad_g_AB eta_B - eta_A) + Omega_AB/T_BS^2)
    // constraint_jacobian = true also fills A (below; needs global.J) -- for forward dynamics.
    void closure_constraints(const Linkage& model, LinkageData& data, bool constraint_jacobian = false);

    // Jacobian tier (needs inverse_dynamics_forward_jacobian's J/R/A/Y/Jdot): also fills, all
    // analytical, and queues the reaction wrenches' q-sensitivities:
    //   constraint_jacobian  A_i = Phi' J_rel                    (== d e_i/dqdd)
    //   d_constraint_residual_dq  = Phi' (A_rel + K_J J_rel + K_v R_rel + ad(eta_rel) R_A)
    //   d_constraint_residual_dqd = Phi' (Y_rel + K_v J_rel + ad(eta_rel) J_A)
    // with
    //   X_rel   = Ad_g_AB XB - XA  for X = J, R, A, Y  (endpoint quantities
    //             transported like J: R = d(eta)/dq (global.R),
    //             A = d(etad)/dq (global.A), Y = d(etad)/dqd (global.Y))
    //   eta_rel = Ad_g_AB eta_B - eta_A,  eta_B_A = Ad_g_AB eta_B,  etad_B_A = Ad_g_AB etad_B
    //   K_v     = (2/T_BS) I - ad(eta_A)
    //   K_J     = T(Omega_AB)^-1 / T_BS^2 - ad(etad_B_A) - K_v ad(eta_B_A)
    // K_J's ad terms come from Ad_g_AB's own q-dependence
    // (d(Ad_g_AB x)/dq = -ad(Ad_g_AB x) J_rel). The code folds the transports
    // and the K's into fixed 6x6 coefficients on each endpoint's global
    // J/R/A/Y (no R_rel/R_A buffers), then projects once with Phi'.
    void closure_jacobians(const Linkage& model, LinkageData& data);

    // Equilibrium (static) closure rows, into the same generalized fields as
    // the dynamics. Both read lambda and queue the reaction
    // -A' lambda as applied wrenches for the next equilibrium backward pass.
    //
    //   constraint_residual  e_i = Phi' log(g_AB)
    void closure_constraints_equilibrium(const Linkage& model, LinkageData& data);

    // Jacobian tier: also  fills, and queues the reaction wrenches' q-sensitivities:
    //   constraint_jacobian      A_i = Phi' J_rel
    //   d_constraint_residual_dq  = Phi' T(Omega_AB)^-1 J_rel
    void closure_jacobians_equilibrium(const Linkage& model, LinkageData& data);

    // Velocity-level rows for the IMEX step: constraint_residual = e_i =
    // Phi' log(g_AB) and constraint_jacobian = A 
    // Queues no reaction: IMEX applies it in its own solve.
    void closure_velocity(const Linkage& model, LinkageData& data);

} // namespace sorosimpp
