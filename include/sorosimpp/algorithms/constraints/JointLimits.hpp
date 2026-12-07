#pragma once

// Joint limits as rows of the IMEX constraint solve.
// Internal: limits come from Linkage::add_joint_limit. Not part of the public API.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Joint limits (Linkage::joint_limits) as inequality rows of the IMEX
    // equality + inequality solve (algorithms/ImexStepping). One row per limit,
    // on its nearer bound at q_n, in the form J qd_{n+1} <= b with impulse <= 0:
    //   upper:  J = +e_q,  gap = upper - q_n;   lower:  J = -e_q,  gap = q_n - lower
    //   b = gap / h - e (v - gap / h)  when the free step would cross the bound (v = J qd_free, h v > gap),
    //   else gap / h;  e = JointLimit::restitution (0: plastic, lands on the bound)
    // so q_{n+1} = q_n + h qd_{n+1} stays within the bound, and e reverses e x the crossing speed;
    // generalized force on q = J^T impulse / h.

    // True if some joint is within margin + 2 h max(|qd_n|, |qd_free|) of a bound:
    // the step then has the limit rows. Far from every bound the limits add no row.
    bool joint_limits_near(const Linkage& model, const VectorXd& q, const VectorXd& qd_n, const VectorXd& qd_free,
                         double h, double margin);

    // The rows (num_joint_limits x n) and their right-hand sides at q_n (qd_free: the free-step velocity).
    void joint_limit_rows(const Linkage& model, const VectorXd& q_n, const VectorXd& qd_free, double h,
                        Ref<MatrixXd> J, Ref<VectorXd> b);

    // data.joint_limit_force from the solved row impulses.
    void joint_limit_forces(const Linkage& model, const Ref<const MatrixXd>& J,
                           const Ref<const VectorXd>& impulse, double h, LinkageData& data);

} // namespace sorosimpp
