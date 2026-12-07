#include "sorosimpp/algorithms/constraints/JointLimits.hpp"

#include <algorithm>
#include <cmath>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    bool joint_limits_near(const Linkage& model, const VectorXd& q, const VectorXd& qd_n, const VectorXd& qd_free,
                         double h, double margin)
    {
        for (const Linkage::JointLimit& l : model.joint_limits)
        {
            const double gap = std::min(l.upper - q(l.q_index), q(l.q_index) - l.lower);
            const double speed = std::max(std::abs(qd_n(l.q_index)), std::abs(qd_free(l.q_index)));
            if (gap <= margin + 2.0 * h * speed) return true;
        }
        return false;
    }

    void joint_limit_rows(const Linkage& model, const VectorXd& q_n, const VectorXd& qd_free, double h,
                        Ref<MatrixXd> J, Ref<VectorXd> b)
    {
        J.setZero();
        for (int i = 0; i < model.num_joint_limits(); ++i)
        {
            const Linkage::JointLimit& l = model.joint_limits[static_cast<size_t>(i)];
            const double q = q_n(l.q_index);
            const bool upper = l.upper - q <= q - l.lower;
            const double s = upper ? 1.0 : -1.0;
            const double gap = upper ? l.upper - q : q - l.lower;
            const double v = s * qd_free(l.q_index); // free-step approach speed (> 0 toward the bound)
            J(i, l.q_index) = s;
            // TODO: a violated limit (gap < 0) is removed in one step, which throws a joint that
            // starts far outside it; correct gap / max(T_BS, h) as the loop closures do.
            b(i) = gap / h;
            if (h * v > gap) b(i) -= l.restitution * (v - b(i)); // reverse e x the crossing speed
        }
    }

    void joint_limit_forces(const Linkage& model, const Ref<const MatrixXd>& J,
                           const Ref<const VectorXd>& impulse, double h, LinkageData& data)
    {
        for (int i = 0; i < model.num_joint_limits(); ++i)
            data.joint_limit_force(i) = J(i, model.joint_limits[static_cast<size_t>(i)].q_index) * impulse(i) / h;
    }

} // namespace sorosimpp
