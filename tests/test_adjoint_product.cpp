// adjoint_product(v, M) == adjoint_se3(v) * M,
// coadjoint_product(v, M) == coadjoint_se3(v) * M, and
// coadjointbar_product(v, M) == coadjointbar_se3(v) * M, for v: 6x1, M: 6xN.
// benchmarks/bench_adjoint_product.cpp times them.
#include "sorosimpp/math/LieBrary.hpp"

#include <iostream>
#include <string>
#include "check.hpp"

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    template <typename KernelFn, typename DenseFn>
    void check_product(const std::string& name, const Vector6d& v, KernelFn kernel, DenseFn dense)
    {
        for (int n : {1, 2, 3, 4, 5, 6, 10, 20, 50, 100, 500})
        {
            const Matrix6Xd M = Matrix6Xd::Random(6, n);
            Matrix6Xd product(6, n);
            kernel(v, M, product);
            const Matrix6Xd reference = dense(v, M);
            const double error = (product - reference).cwiseAbs().maxCoeff();
            require(error < 1.0e-12, name + ", N = " + std::to_string(n) + ": error " + std::to_string(error));
        }
        std::cout << "[ok] " << name << "\n";
    }
}

int main()
try
{
    Vector6d v;
    v << 0.5377, 1.8339, -2.2588, 0.8622, 0.3188, -1.3077;

    check_product("adjoint_product", v,
        [](const Vector6d& w, const Matrix6Xd& M, Matrix6Xd& out) { adjoint_product(w, M, out); },
        [](const Vector6d& w, const Matrix6Xd& M) -> Matrix6Xd { return adjoint_se3(w) * M; });
    check_product("coadjoint_product", v,
        [](const Vector6d& w, const Matrix6Xd& M, Matrix6Xd& out) { coadjoint_product(w, M, out); },
        [](const Vector6d& w, const Matrix6Xd& M) -> Matrix6Xd { return coadjoint_se3(w) * M; });
    check_product("coadjointbar_product", v,
        [](const Vector6d& w, const Matrix6Xd& M, Matrix6Xd& out) { coadjointbar_product(w, M, out); },
        [](const Vector6d& w, const Matrix6Xd& M) -> Matrix6Xd { return coadjointbar_se3(w) * M; });

    std::cout << "test_adjoint_product: all checks passed\n";
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << "test_adjoint_product FAILED: " << e.what() << std::endl;
    return 1;
}
