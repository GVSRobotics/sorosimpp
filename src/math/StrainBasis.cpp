#include "sorosimpp/math/StrainBasis.hpp" // Adjust if your header name is Strain_Basis.hpp
#include <cmath>
#include <cassert>
#include <stdexcept>
#include <algorithm>

using namespace std;
using namespace Eigen;

namespace sorosimpp {

// =========================================================
// 1. Global bases (a 6-vector xi_order)
// =========================================================
void StrainBasis::evaluate(const std::vector<int>& active_strains, 
                           const std::vector<int>& xi_order, 
                           double s, 
                           BasisType basis_type, 
                           Eigen::Ref<Eigen::MatrixXd> Phi)
{
    if (active_strains.size() != 6) throw std::invalid_argument("StrainBasis: active_strains must have 6 entries");
    if (xi_order.size() != 6) throw std::invalid_argument("StrainBasis: orders must have 6 entries");
    
    // Checks
    if (basis_type == BasisType::FEMLinear || 
        basis_type == BasisType::FEMQuadratic || 
        basis_type == BasisType::FEMCubic || 
        basis_type == BasisType::HermiteSpline) 
    {
        throw std::invalid_argument("Error: For local bases, passing a 6-vector xi_order is not allowed. Pass a single integer (n_elements) instead.");
    }

    Phi.setZero();

    switch (basis_type) {
        case BasisType::Monomial:
            evaluate_monomial(active_strains, xi_order, s, Phi); break;
        case BasisType::LegendrePolynomial:
            evaluate_legendre(active_strains, xi_order, s, Phi); break;
        default:
            throw std::invalid_argument("Unknown Global BasisType provided.");
    }
}

// =========================================================
// 2. Local bases (an element count n_ele)
// =========================================================
void StrainBasis::evaluate(const std::vector<int>& active_strains, 
                           int n_ele, 
                           double s, 
                           BasisType basis_type, 
                           Eigen::Ref<Eigen::MatrixXd> Phi)
{
    if (active_strains.size() != 6) throw std::invalid_argument("StrainBasis: active_strains must have 6 entries");
    if (n_ele <= 0) throw std::invalid_argument("StrainBasis: the number of elements must be positive");

    // Checks
    if (basis_type == BasisType::Monomial || basis_type == BasisType::LegendrePolynomial) 
    {
        throw std::invalid_argument("Error: Global bases require a 6-vector xi_order.");
    }

    Phi.setZero();

    switch (basis_type) {
        case BasisType::FEMLinear:
            evaluate_FEM_linear(active_strains, n_ele, s, Phi); break;
        case BasisType::FEMQuadratic:
            evaluate_FEM_quadratic(active_strains, n_ele, s, Phi); break;
        case BasisType::FEMCubic:
            evaluate_FEM_cubic(active_strains, n_ele, s, Phi); break;
        case BasisType::HermiteSpline:
            evaluate_hermite_spline(active_strains, n_ele, s, Phi); break;
        default:
            throw std::invalid_argument("Unknown Local BasisType provided.");
    }
}

// =========================================================
// 3. Rigid joints (active_strains only)
// =========================================================
void StrainBasis::evaluate(const std::vector<int>& active_strains, 
                           Eigen::Ref<Eigen::MatrixXd> Phi)
{
    if (active_strains.size() != 6) throw std::invalid_argument("StrainBasis: active_strains must have 6 entries");
    
    Phi.setZero();
    int col_idx = 0;

    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 1) {
            Phi(i, col_idx++) = 1.0; 
        }
    }
}

// =========================================================
// The bases
// =========================================================

void StrainBasis::evaluate_monomial(const std::vector<int>& active_strains, 
                                   const std::vector<int>& xi_order, 
                                   double s, 
                                   Eigen::Ref<Eigen::MatrixXd> Phi)
{
    int col_idx = 0; 
    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 0) continue;

        int order = xi_order[i];
        double s_pow = 1.0;
        
        for (int j = 0; j <= order; ++j) {
            Phi(i, col_idx++) = s_pow;
            s_pow *= s; 
        }
    }
}

void StrainBasis::evaluate_legendre(const std::vector<int>& active_strains, 
                                   const std::vector<int>& xi_order, 
                                   double s, 
                                   Eigen::Ref<Eigen::MatrixXd> Phi)
{
    int col_idx = 0; 
    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 0) continue;

        int order = xi_order[i];

        if (order >= 0) Phi(i, col_idx++) = 1.0;                     
        if (order >= 1) Phi(i, col_idx++) = 2.0 * s - 1.0;           

        double P_nm2 = 1.0;
        double P_nm1 = 2.0 * s - 1.0;

        for (int n = 2; n <= order; ++n) {
            double P_n = ((2.0 * n - 1.0) * (2.0 * s - 1.0) * P_nm1 - (n - 1.0) * P_nm2) / n;
            Phi(i, col_idx++) = P_n;
            P_nm2 = P_nm1;
            P_nm1 = P_n;
        }
    }
}

void StrainBasis::evaluate_FEM_linear(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi)
{
    double s_scaled = s * n_ele;
    int elem = std::min(static_cast<int>(std::floor(s_scaled)), n_ele - 1);
    double Xc = s_scaled - elem; 
    
    double N1 = 1.0 - Xc;
    double N2 = Xc;

    int col_idx = 0; 
    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 0) continue;
        Phi(i, col_idx + elem)     = N1;
        Phi(i, col_idx + elem + 1) = N2;
        col_idx += (n_ele + 1); 
    }
}

void StrainBasis::evaluate_FEM_quadratic(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi)
{
    double s_scaled = s * n_ele;
    int elem = std::min(static_cast<int>(std::floor(s_scaled)), n_ele - 1);
    double Xc = s_scaled - elem;

    double N1 =  2.0 * (Xc - 0.5) * (Xc - 1.0);
    double N2 = -4.0 * Xc * (Xc - 1.0);
    double N3 =  2.0 * Xc * (Xc - 0.5);

    int col_idx = 0;
    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 0) continue;
        Phi(i, col_idx + 2 * elem)     = N1;
        Phi(i, col_idx + 2 * elem + 1) = N2;
        Phi(i, col_idx + 2 * elem + 2) = N3;
        col_idx += (2 * n_ele + 1);
    }
}

void StrainBasis::evaluate_FEM_cubic(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi)
{
    double s_scaled = s * n_ele;
    int elem = std::min(static_cast<int>(std::floor(s_scaled)), n_ele - 1);
    double Xc = s_scaled - elem;

    double xc_m_1_3 = Xc - 1.0/3.0;
    double xc_m_2_3 = Xc - 2.0/3.0;
    double xc_m_1   = Xc - 1.0;

    double N1 = -4.5 * xc_m_1_3 * xc_m_2_3 * xc_m_1;
    double N2 = 13.5 * Xc * xc_m_2_3 * xc_m_1;
    double N3 = -13.5 * Xc * xc_m_1_3 * xc_m_1;
    double N4 =  4.5 * Xc * xc_m_1_3 * xc_m_2_3;

    int col_idx = 0;
    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 0) continue;
        Phi(i, col_idx + 3 * elem)     = N1;
        Phi(i, col_idx + 3 * elem + 1) = N2;
        Phi(i, col_idx + 3 * elem + 2) = N3;
        Phi(i, col_idx + 3 * elem + 3) = N4;
        col_idx += (3 * n_ele + 1);
    }
}

void StrainBasis::evaluate_hermite_spline(const std::vector<int>& active_strains, int n_ele, double s, Eigen::Ref<Eigen::MatrixXd> Phi)
{
    double s_scaled = s * n_ele;
    int elem = std::min(static_cast<int>(std::floor(s_scaled)), n_ele - 1);
    double Xc = s_scaled - elem;
    
    double Xc2 = Xc * Xc;
    double Xc3 = Xc2 * Xc;

    double N1 =  1.0 - 3.0 * Xc2 + 2.0 * Xc3;
    double N2 =  Xc - 2.0 * Xc2 + Xc3;
    double N3 =  3.0 * Xc2 - 2.0 * Xc3;
    double N4 = -Xc2 + Xc3;

    int col_idx = 0;
    for (int i = 0; i < 6; ++i) {
        if (active_strains[i] == 0) continue;
        Phi(i, col_idx + 2 * elem)     = N1;
        Phi(i, col_idx + 2 * elem + 1) = N2;
        Phi(i, col_idx + 2 * elem + 2) = N3;
        Phi(i, col_idx + 2 * elem + 3) = N4;
        col_idx += (2 * n_ele + 2);
    }
}
} // namespace sorosimpp
