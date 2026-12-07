#include "sorosimpp/algorithms/integrators/ImplicitStepping.hpp"

#include <stdexcept>

#include "sorosimpp/algorithms/mechanics/Actuation.hpp" // setDisplacementCommand

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    bool compute_implicit_euler_step(const Linkage& model, LinkageData& data, double dt,
                                  const DAEKnownUnknown& idx,
                                  const VectorXd& q_n, const VectorXd& qd_n,
                                  ImplicitEulerWorkspace& ws,
                                  double tol, int max_iters,
                                  double chord_tol, NewtonStats* stats,
                                  const VectorXd* qdd_known, const VectorXd* q_known,
                                  const VectorXd* displacement_command)
    {
        ws.q_n = q_n;
        ws.qd_n = qd_n;
        // Equality rows only: an inequality row needs complementarity inside Newton.
        if (model.has_unilateral_length_control() || model.num_joint_limits() > 0)
            throw std::invalid_argument("compute_implicit_euler_step: unilateral cables and joint limits are "
                                        "inequality rows (imex_step)");
        if (model.num_length_actuators() > 0)
            set_displacement_command(model, data, displacement_command); // l_cmd = l(q0) - y_cmd

        // One pointer captured: fits std::function's inline storage (no allocation).
        struct Context { const Linkage* model; LinkageData* data; ImplicitEulerWorkspace* ws; };
        const Context context{&model, &data, &ws};
        DAEResidualFn eval_residual = [c = &context](bool want_jacobian)
        {
            if (want_jacobian)
                compute_dynamics_residual_jacobians(*c->model, *c->data, *c->ws);
            else
                compute_dynamics_residual(*c->model, *c->data, *c->ws);
        };

        ImplicitEulerStats newton_stats;
        const bool converged = implicit_euler_DAE_solve(idx, ws.q_n, ws.qd_n, dt,
                                                      data.q, data.qd,
                                                      data.qdd, data.u,
                                                      data.lambda,
                                                      ws, eval_residual, tol, max_iters, chord_tol,
                                                      stats ? &newton_stats : nullptr, qdd_known, q_known);

        if (stats)
        {
            ++stats->n_steps;
            stats->n_jacobian_refreshes += newton_stats.n_jacobian_refreshes;
            stats->n_chord_iters += newton_stats.n_chord_iters;
        }

        return converged;
    }

} // namespace sorosimpp
