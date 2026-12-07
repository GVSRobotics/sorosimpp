#pragma once

// Internal: what ConstraintSolver.cpp, IcfSolver.cpp and AdmmSolver.cpp share. Not part of the public API.

#include "sorosimpp/algorithms/contact/ConstraintSolver.hpp"

#include <cmath>

namespace sorosimpp::internal
{
    struct NormalForceEvaluation
    {
        double force, dforce_ddepth, dforce_dvn;
    };

    // The same physical normal law serves both the frozen old-state load
    // and the implicit new-state impulse. Derivatives are partials: the
    // caller adds the predictive-depth chain rule only for the latter.
    inline NormalForceEvaluation normal_contact_force(const ContactParams& p, double depth, double vn)
    {
        const double phi = p.n == 1.0 ? depth : (depth > 0.0 ? std::pow(depth, p.n) : 0.0);
        const double dphi = p.n == 1.0 ? 1.0 : (depth > 0.0 ? p.n * std::pow(depth, p.n - 1.0) : 0.0);
        if (p.normal_model == ContactParams::NormalModel::HuntCrossley)
        {
            const double rate = 1.0 - p.d * vn;
            if (phi <= 0.0 || rate <= 0.0) return {0.0, 0.0, 0.0};
            return {p.k * phi * rate, p.k * dphi * rate, -p.k * phi * p.d};
        }
        const double force = p.k * phi - p.c * vn;
        if (force <= 0.0) return {0.0, 0.0, 0.0};
        return {force, p.k * dphi, -p.c};
    }

    // Resolve each active contact's parameters: pair override, else the combination
    // of its two geometries' materials (a missing material is the default), else the
    // default itself.
    void resolve_contact_params(const ContactParams& fallback, ConstraintWorkspace& cws);

    // The compliant solver (IcfSolver.cpp): convex Newton on ICF-linearized contacts.
    ConstraintSolveStats solve_constraints_icf(double dt, const MatrixXd& A,
                                             const VectorXd& qd_free,
                                             ConstraintWorkspace& cws,
                                             const IcfOptions& icf_opt,
                                             const std::vector<Vector3d>* geometry_velocity_bias = nullptr,
                                             const std::vector<Vector3d>* geometry_angular_velocity_bias = nullptr);
}
