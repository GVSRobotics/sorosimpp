#include "sorosimpp/math/StrainBasis.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    void require_near(const MatrixXd& actual, const MatrixXd& expected,
                     double tol, const std::string& message)
    {
        if(actual.rows() != expected.rows() || actual.cols() != expected.cols())
            throw std::runtime_error(message + " size mismatch");

        const double err = (actual - expected).cwiseAbs().maxCoeff();
        if(err > tol)
            throw std::runtime_error(message + " max error = " + std::to_string(err));
    }
}

int main()
{
    try
    {
        const double X = 0.3;
        // active_strains is a strict active/inactive flag (StrainBasis.cpp:
        // "if (active_strains[i] == 0) continue;") -- any nonzero value means
        // "active", contributing exactly xi_order[i]+1 columns. It is NOT
        // a repeat multiplier. Using varied nonzero values here (not just
        // 1s) deliberately checks that only zero-vs-nonzero is what
        // matters, not the specific value.
        const std::vector<int> active_strains = {2, 0, 1, 0, 3, 1};
        const std::vector<int> xi_order = {1, 4, 2, 3, 0, 1};

        int dof = 0;
        for(int i = 0; i < 6; ++i)
            if(active_strains[i] != 0)
                dof += xi_order[i] + 1;

        MatrixXd Phi = MatrixXd::Zero(6, dof);
        StrainBasis::evaluate(active_strains, xi_order, X, BasisType::Monomial, Phi);

        MatrixXd expected = MatrixXd::Zero(6, dof);
        int k = 0;
        for(int i = 0; i < 6; ++i)
        {
            if(active_strains[i] == 0) continue;
            const int n_terms = xi_order[i] + 1;
            double X_pow = 1.0;
            for(int j = 0; j < n_terms; ++j)
            {
                expected(i, k++) = X_pow;
                X_pow *= X;
            }
        }

        require_near(Phi, expected, 1.0e-14, "monomial basis");
        std::cout << "test_strain_basis: monomial basis matches the expected layout\n";

        // FEMCubic column count at n_ele>1: 3*n_ele+1 per active DOF (4-node
        // cubic element, 3*n_ele+1 shared global nodes) -- NOT HermiteSpline's
        // 2*n_ele+2. An under-sized buffer must throw.
        {
            const std::vector<int> fem_boolean = {1, 0, 1, 0, 0, 0};
            const int n_ele = 3;
            const int fem_dof = 2 * (3 * n_ele + 1);
            MatrixXd fem_Phi = MatrixXd::Zero(6, fem_dof);
            StrainBasis::evaluate(fem_boolean, n_ele, 0.55, BasisType::FEMCubic, fem_Phi);

            // Each active row's 4 nonzero cubic-shape-function entries must
            // land inside [0, 3*n_ele+1) of that row's own column block, not
            // spill into (or past) the next active DOF's block.
            const int per_dof = 3 * n_ele + 1;
            for(int row : {0, 2})
            {
                const int block = (row == 0) ? 0 : per_dof;
                int n_nonzero = 0;
                for(int c = 0; c < fem_dof; ++c)
                    if(fem_Phi(row, c) != 0.0) { n_nonzero++; if(c < block || c >= block + per_dof) throw std::runtime_error("FEMCubic n_ele>1: nonzero outside its DOF's column block"); }
                if(n_nonzero != 4)
                    throw std::runtime_error("FEMCubic n_ele>1: expected 4 nonzero shape-function entries, got " + std::to_string(n_nonzero));
            }
        }
        std::cout << "test_strain_basis: FEMCubic n_ele>1 column layout (3*n_ele+1) correct\n";
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << "[FAIL] uncaught exception: " << e.what() << std::endl;
        return 1;
    }
}
