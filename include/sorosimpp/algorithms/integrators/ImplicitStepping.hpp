#pragma once

// One implicit-Euler step of a Linkage.
// Internal, except NewtonStats: use step(). Not part of the public API.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/algorithms/mechanics/DynamicsResidual.hpp"
#include "sorosimpp/math/ImplicitEulerDAE.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Counters of the implicit-Euler steps (accumulated).
    struct NewtonStats
    {
        long long n_steps = 0;
        long long n_jacobian_refreshes = 0;
        long long n_chord_iters = 0;
    };

    // One implicit-Euler step: Newton on the DAE, dynamics + the equality rows (loop closures,
    // bilateral actuators, motion control); Linkage::dof_partition selects which qd/u are
    // solved. chord_tol > 0 reuses the cached Newton
    // Jacobian across iterations and steps while the residual keeps
    // contracting (see implicit_euler_DAE_solve); 0.0 disables reuse. Throws for unilateral
    // tendons and joint limits (inequality rows).
    bool compute_implicit_euler_step(const Linkage& model, LinkageData& data, double dt,
                                  const DAEKnownUnknown& idx,
                                  const VectorXd& q_n, const VectorXd& qd_n,
                                  ImplicitEulerWorkspace& ws,
                                  double tol = 1.0e-10, int max_iters = 20,
                                  double chord_tol = 0.0, NewtonStats* stats = nullptr,
                                  const VectorXd* qdd_known = nullptr,
                                  const VectorXd* q_known = nullptr,
                                  const VectorXd* displacement_command = nullptr); // actuator displacements

} // namespace sorosimpp
