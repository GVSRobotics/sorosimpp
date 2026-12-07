#pragma once
// Finite-difference validation utilities for the analytical derivatives.
//
// Contract (derivative-validation skill):
//   - central differences (f(x+h e_i) - f(x-h e_i)) / 2h, h = h0 * max(1, |x_i|)
//   - error metric: max_ij |A_ij - FD_ij| / max(1, ||FD||_inf)
//   - fixed hardcoded seeds -> reproducible across runs and machines
//   - run in RelWithDebInfo (-O3 -march=native, NO -ffast-math)

#include <Eigen/Dense>

#include <cmath>
#include <functional>
#include <random>

namespace sorosimpp
{
    using namespace std;
    using namespace Eigen;

namespace fdcheck
{

// Central-difference Jacobian of f: R^n -> R^m at x.
inline Eigen::MatrixXd numerical_jacobian(
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& f,
    const Eigen::VectorXd& x,
    double h0 = 1e-6)
{
    const Eigen::Index n = x.size();
    Eigen::MatrixXd J;
    Eigen::VectorXd xp = x;
    Eigen::VectorXd xm = x;
    for(Eigen::Index i = 0; i < n; i++)
    {
        const double h = h0 * std::max(1.0, std::abs(x[i]));
        xp[i] = x[i] + h;
        xm[i] = x[i] - h;
        const Eigen::VectorXd fp = f(xp);
        const Eigen::VectorXd fm = f(xm);
        if(i == 0)
            J.resize(fp.size(), n);
        J.col(i) = (fp - fm) / (2.0 * h);
        xp[i] = x[i];
        xm[i] = x[i];
    }
    return J;
}

// Relative error, infinity-norm normalized (matrixCompare.m equivalent).
inline double rel_error(const Eigen::MatrixXd& A, const Eigen::MatrixXd& FD)
{
    const double denom = std::max(1.0, FD.cwiseAbs().maxCoeff());
    return (A - FD).cwiseAbs().maxCoeff() / denom;
}

// Deterministic pseudo-random vector in [-amp, amp] from a fixed seed.
inline Eigen::VectorXd seeded_vector(Eigen::Index n, unsigned seed, double amp = 1.0)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-amp, amp);
    Eigen::VectorXd v(n);
    for(Eigen::Index i = 0; i < n; i++)
        v[i] = dist(gen);
    return v;
}

} // namespace fdcheck
} // namespace sorosimpp
