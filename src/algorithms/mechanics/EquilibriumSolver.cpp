#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void EquilibriumWorkspace::resize(const Linkage& model)
    {
        EquilibriumResidualWorkspace::resize(model);
        const int n = model.dof(), m = model.num_closure_rows(), a = model.num_actuators();
        const int rows = n + m + model.num_length_actuators();
        dR_dz.setZero(rows, rows);
        rhs.setZero(rows);
        step.setZero(rows);
        q_saved.resize(n);
        u_saved.resize(a);
        lambda_saved.resize(m);
        for (VectorXd* v : {&r0, &gradient, &step_GN, &step_cauchy, &Jstep})
            v->setZero(rows);
    }

    namespace
    {
        void validate(const Linkage& model, const LinkageData& data, EquilibriumWorkspace& ws)
        {
            const int n = model.dof(), m = model.num_closure_rows(), a = model.num_actuators();
            if (data.q.size() != n || data.u.size() != a
                || data.qd.size() != n || data.qdd.size() != n
                || data.lambda.size() != m
                || data.joints.size() != static_cast<std::size_t>(model.num_joints())
                || data.rods.size() != model.rods.size())
                throw std::invalid_argument("Equilibrium: data is not sized for model");
            if (model.rod_last_joint.size() != model.rods.size())
                throw std::invalid_argument("Equilibrium: call precompute_joints first");
            int constraints = 0;
            for (const auto& lc : model.loop_closures)
            {
                if (lc.joint_A < 0 || lc.joint_A >= model.num_joints()
                    || lc.joint_B < 0 || lc.joint_B >= model.num_joints()
                    || lc.Phi_lambda.rows() != 6 || lc.Phi_lambda.cols() != lc.n_lambda)
                    throw std::invalid_argument("Equilibrium: invalid loop closure");
                constraints += lc.n_lambda;
            }
            if (constraints != m) throw std::invalid_argument("Equilibrium: inconsistent closure dimensions");
            const int rows = n + m + model.num_length_actuators();
            if (ws.R.size() != rows || ws.dR_dq.cols() != n || ws.dR_du.cols() != a
                || ws.dR_dlambda.cols() != m || ws.r0.size() != rows)
                ws.resize(model);
        }

        void validate_partition(const std::vector<int>& unknown, const std::vector<int>& known, int size)
        {
            std::vector<bool> seen(size, false);
            for (const auto* indices : {&unknown, &known})
                for (int i : *indices)
                {
                    if (i < 0 || i >= size || seen[i])
                        throw std::invalid_argument("Equilibrium: invalid known/unknown index partition");
                    seen[i] = true;
                }
            for (bool present : seen)
                if (!present) throw std::invalid_argument("Equilibrium: incomplete known/unknown index partition");
        }
    }

    EquilibriumResult solve_equilibrium(const Linkage& model, LinkageData& data,
                                      EquilibriumWorkspace& ws, const EquilibriumOptions& options,
                                      const VectorXd* displacement_command)
    {
        validate(model, data, ws);
        if (!std::isfinite(options.force_tolerance) || options.force_tolerance <= 0
            || !std::isfinite(options.constraint_tolerance) || options.constraint_tolerance <= 0
            || options.max_iterations < 0 || options.max_step_trials < 0
            || !(options.initial_radius > 0) || !(options.accept_ratio >= 0 && options.accept_ratio < 1))
            throw std::invalid_argument("Equilibrium: invalid tolerances, limits or trust-region options");
        const auto& ku = model.dof_partition;
        const int n = model.dof(), m = model.num_closure_rows();
        const int constraints = m + model.num_length_actuators();
        validate_partition(ku.free_dofs, ku.driven_dofs, n);
        validate_partition(ku.solved_inputs, ku.given_inputs, model.num_actuators());
        if (ku.free_dofs.size() + ku.solved_inputs.size() != static_cast<std::size_t>(n + model.num_length_actuators()))
            throw std::invalid_argument("Equilibrium: unknown q/u count must equal number of coordinates");

        // Inequality rows need complementarity in the static solve: with equilibrium with contact.
        if (model.has_unilateral_length_control() || model.num_joint_limits() > 0)
            throw std::invalid_argument("Equilibrium: unilateral cables and joint limits (inequality rows) "
                                        "are not implemented yet in the static solve");
        if (model.num_length_actuators() > 0)
            set_displacement_command(model, data, displacement_command); // l_cmd = l(q0) - y_cmd

        data.qd.setZero();
        data.qdd.setZero();
        EquilibriumResult result;
        auto update_norms = [&]()
        {
            result.force_norm = n ? ws.R.head(n).lpNorm<Eigen::Infinity>() : 0.0;
            result.constraint_norm = constraints ? ws.R.tail(constraints).lpNorm<Eigen::Infinity>() : 0.0;
        };
        // r = R scaled by the tolerances (into ws.rhs); returns ||r||.
        auto scaled_norm = [&]()
        {
            ws.rhs.head(n) = ws.R.head(n) / options.force_tolerance;
            ws.rhs.tail(constraints) = ws.R.tail(constraints) / options.constraint_tolerance;
            return ws.rhs.stableNorm();
        };
        auto save = [&]()
        {
            ws.q_saved = data.q;
            ws.u_saved = data.u;
            ws.lambda_saved = data.lambda;
        };
        // z = z_saved + alpha * step, written into the unknown q/u entries and lambda.
        auto apply_step = [&](const VectorXd& step, double alpha)
        {
            int column = 0;
            for (int i : ku.free_dofs)
                data.q(i) = ws.q_saved(i) + alpha * step(column++);
            for (int i : ku.solved_inputs)
                data.u(i) = ws.u_saved(i) + alpha * step(column++);
            data.lambda = ws.lambda_saved + alpha * step.tail(m);
        };
        auto restore = [&]()
        {
            data.q = ws.q_saved;
            data.u = ws.u_saved;
            data.lambda = ws.lambda_saved;
            compute_equilibrium_residual(model, data, ws);
            ++result.residual_evaluations;
            update_norms();
        };
        auto fail = [&](EquilibriumStatus status)
        {
            result.status = status;
            return result;
        };

        // ---- Damped Newton: full Newton step, halved until the scaled norm drops.
        // Returns false (status set) when it stops.
        auto damped_newton_step = [&](double old_norm)
        {
            ws.qr.compute(ws.dR_dz);
            if (ws.qr.rank() != n + constraints) { result.status = EquilibriumStatus::SingularJacobian; return false; }
            ws.step = ws.qr.solve(-ws.rhs);
            if (!ws.step.allFinite()) { result.status = EquilibriumStatus::NonFinite; return false; }
            save();
            double alpha = 1.0;
            for (int trial = 0; trial <= options.max_step_trials; ++trial, alpha *= 0.5)
            {
                apply_step(ws.step, alpha);
                compute_equilibrium_residual(model, data, ws);
                ++result.residual_evaluations;
                if (ws.R.allFinite() && scaled_norm() <= (1.0 - 1e-4 * alpha) * old_norm)
                    return true;
            }
            restore();
            result.status = EquilibriumStatus::StepFailed;
            return false;
        };

        // ---- Powell dogleg on f = 1/2 ||r||^2 in the plain norm ||dz||.
        // Rejected trials shrink the radius and reuse the factorization.
        double radius = options.initial_radius;
        auto dogleg_step = [&](double old_norm)
        {
            const VectorXd& r = ws.r0;
            ws.r0 = ws.rhs;

            // Gauss-Newton step (if J has full rank) and the Cauchy step, the
            // minimizer of the model along -g: t = ||g||^2 / ||J g||^2.
            ws.gradient.noalias() = ws.dR_dz.transpose() * r;
            ws.Jstep.noalias() = ws.dR_dz * ws.gradient;
            const double g_norm_p2 = ws.gradient.squaredNorm();
            const double Jg_norm_p2 = ws.Jstep.squaredNorm();
            if (!(g_norm_p2 > 0.0) || !(Jg_norm_p2 > 0.0))
            {
                result.status = EquilibriumStatus::StepFailed; // stationary but not converged
                return false;
            }
            ws.step_cauchy = (-g_norm_p2 / Jg_norm_p2) * ws.gradient;
            ws.qr.compute(ws.dR_dz);
            // Rank-deficient J (e.g. a neutral direction): the pivoted QR's basic
            // least-squares solution is still the Gauss-Newton step.
            ws.step_GN = ws.qr.solve(-r);
            const bool gauss_newton = ws.step_GN.allFinite();
            const double length_GN = gauss_newton ? ws.step_GN.norm() : 0.0;
            const double length_C = ws.step_cauchy.norm();

            save();
            const double f0 = 0.5 * old_norm * old_norm;
            for (int trial = 0; trial <= options.max_step_trials; ++trial)
            {
                if (gauss_newton && length_GN <= radius)
                    ws.step = ws.step_GN;
                else if (!gauss_newton || length_C >= radius)
                    ws.step = std::min(1.0, radius / length_C) * ws.step_cauchy;
                else
                {
                    // Cauchy point + tau (GN - Cauchy), tau in [0,1] on ||step|| = radius.
                    ws.step = ws.step_GN - ws.step_cauchy;
                    const double a = ws.step.squaredNorm();
                    const double b = 2.0 * ws.step_cauchy.dot(ws.step);
                    const double c = length_C * length_C - radius * radius;
                    const double tau = (-b + std::sqrt(b * b - 4.0 * a * c)) / (2.0 * a);
                    ws.step = ws.step_cauchy + tau * ws.step;
                }
                const double step_length = ws.step.norm();
                ws.Jstep.noalias() = ws.dR_dz * ws.step;
                ws.Jstep += r;
                const double predicted = f0 - 0.5 * ws.Jstep.squaredNorm();

                apply_step(ws.step, 1.0);
                compute_equilibrium_residual(model, data, ws);
                ++result.residual_evaluations;
                const bool finite = ws.R.allFinite();
                const double new_norm = finite ? scaled_norm() : 0.0;
                const double rho = finite && predicted > 0.0
                                 ? (f0 - 0.5 * new_norm * new_norm) / predicted : -1.0;

                if (rho < 0.25)
                    radius = 0.25 * step_length;
                else if (rho > 0.75 && step_length >= 0.99 * radius)
                    radius = 2.0 * radius;
                if (rho > options.accept_ratio)
                    return true;
                if (!(radius > 1e-14 * (1.0 + length_GN)))
                    break;
            }
            restore();
            result.status = EquilibriumStatus::StepFailed;
            return false;
        };

        for (;;)
        {
            compute_equilibrium_residual_jacobians(model, data, ws);
            ++result.residual_evaluations;
            ++result.jacobian_evaluations;
            update_norms();
            if (!ws.R.allFinite() || !data.q.allFinite()
                || !data.u.allFinite() || !data.lambda.allFinite())
                return fail(EquilibriumStatus::NonFinite);
            if (result.force_norm <= options.force_tolerance && result.constraint_norm <= options.constraint_tolerance)
            {
                result.converged = true;
                result.status = EquilibriumStatus::Converged;
                return result;
            }
            if (result.iterations >= options.max_iterations) return result;

            int column = 0;
            for (int i : ku.free_dofs) ws.dR_dz.col(column++) = ws.dR_dq.col(i);
            for (int i : ku.solved_inputs) ws.dR_dz.col(column++) = ws.dR_du.col(i);
            ws.dR_dz.rightCols(m) = ws.dR_dlambda;
            ws.dR_dz.topRows(n) /= options.force_tolerance;
            ws.dR_dz.bottomRows(constraints) /= options.constraint_tolerance;
            const double old_norm = scaled_norm();
            if (!ws.dR_dz.allFinite() || !std::isfinite(old_norm))
                return fail(EquilibriumStatus::NonFinite);

            const bool stepped = options.method == EquilibriumMethod::TrustRegionDogleg
                               ? dogleg_step(old_norm) : damped_newton_step(old_norm);
            if (!stepped) return result;
            ++result.iterations;
        }
    }
}
