#pragma once

// The strain bases of a rod: global polynomials (monomial, Legendre) with one order per
// strain component, or element-wise ones (FEM, Hermite) with a number of elements.
// Internal: rods evaluate them (Rod::strain_basis). Not part of the public API.

#include <Eigen/Dense>
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace sorosimpp
{
    // The strain basis of a soft rod.
    enum class BasisType 
    {
        Monomial,
        LegendrePolynomial,
        FEMLinear,
        FEMQuadratic,
        FEMCubic,
        HermiteSpline
    };

    class StrainBasis 
    {
        public:
            // Phi (6 x dof) at s in [0, 1] of a global basis: one polynomial order per strain component.
            static void evaluate(const std::vector<int>& active_strains, 
                                const std::vector<int>& xi_order, 
                                double s, 
                                BasisType basis_type, 
                                Eigen::Ref<Eigen::MatrixXd> Phi);

            // Phi (6 x dof) at s in [0, 1] of an element-wise basis with n_ele elements.
            static void evaluate(const std::vector<int>& active_strains, 
                                int n_ele, 
                                double s, 
                                BasisType basis_type, 
                                Eigen::Ref<Eigen::MatrixXd> Phi);

            // Phi (6 x dof) of a rigid joint: one column per active strain.
            static void evaluate(const std::vector<int>& active_strains, 
                                Eigen::Ref<Eigen::MatrixXd> Phi);

        private:
            static void evaluate_monomial(const std::vector<int>& active_strains, const std::vector<int>& xi_order, double s, Eigen::Ref<Eigen::MatrixXd> Phi);
            static void evaluate_legendre(const std::vector<int>& active_strains, const std::vector<int>& xi_order, double s, Eigen::Ref<Eigen::MatrixXd> Phi);
            static void evaluate_FEM_linear(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi);
            static void evaluate_FEM_quadratic(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi);
            static void evaluate_FEM_cubic(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi);
            static void evaluate_hermite_spline(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi);
    };

} // namespace sorosimpp