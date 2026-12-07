// Speed of adjoint_product, coadjoint_product and coadjointbar_product (v: 6x1,
// M: 6xN) against the dense multiplications.
#include "sorosimpp/math/LieBrary.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace std;
using namespace std::chrono;
using namespace Eigen;
using namespace sorosimpp;

// Runs one (kernel, dense) matchup across all N and returns whether every check passed.
template <typename KernelFn, typename DenseFn>
bool run_benchmark(const string& name, const Vector6d& v, const vector<int>& Ns,
                    long long total_ops, double tol, KernelFn kernel, DenseFn dense)
{
    bool all_ok = true;

    cout << "\n" << name << "\n";
    cout << left
         << setw(10) << "N"
         << setw(12) << "iters"
         << setw(16) << "kernel(us)"
         << setw(16) << "dense(us)"
         << setw(12) << "speedup"
         << setw(12) << "max_err"
         << setw(8) << "OK"
         << endl;

    for (int N : Ns)
    {
        int iterations = static_cast<int>(max<long long>(10, total_ops / N));

        Matrix6Xd M = Matrix6Xd::Random(6, N);

        // Both output buffers are preallocated once, matching how these kernels are
        // meant to be called (write into a caller-provided buffer instead of
        // allocating a fresh result on every call).
        Matrix6Xd result_kernel(6, N), result_dense(6, N);

        // Warm-up (avoids first-touch / cache effects skewing the first-measured method)
        kernel(v, M, result_kernel);
        dense(v, M, result_dense);

        double max_err = (result_kernel - result_dense).cwiseAbs().maxCoeff();
        bool ok = max_err < tol;
        all_ok &= ok;

        auto start_kernel = high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i)
            kernel(v, M, result_kernel);
        auto stop_kernel = high_resolution_clock::now();

        // The dense matrix (adjoint_se3(v) / coadjoint_se3(v) / coadjointbar_se3(v)) is
        // rebuilt every iteration, matching real usage where v changes on every call
        // (see Joint.cpp: xi1/xi2/eta[k] are freshly computed per Gauss point and
        // used in exactly one multiply, never cached and reused across several M's).
        // Hoisting it out would hide real construction cost and understate the dense
        // path's true per-call cost.
        auto start_dense = high_resolution_clock::now();
        for (int i = 0; i < iterations; ++i)
            dense(v, M, result_dense);
        auto stop_dense = high_resolution_clock::now();

        double us_kernel = duration_cast<duration<double, micro>>(stop_kernel - start_kernel).count() / iterations;
        double us_dense = duration_cast<duration<double, micro>>(stop_dense - start_dense).count() / iterations;

        cout << left
             << setw(10) << N
             << setw(12) << iterations
             << setw(16) << us_kernel
             << setw(16) << us_dense
             << setw(12) << (us_dense / us_kernel)
             << setw(12) << max_err
             << setw(8) << (ok ? "PASS" : "FAIL")
             << endl;
    }

    return all_ok;
}

int main()
{
    const vector<int> Ns = {1, 2, 3, 4, 5, 6, 10, 20, 50, 100, 500};
    const long long total_ops = 20000000LL;
    const double tol = 1e-12;

    Vector6d v;
    v << 0.5377, 1.8339, -2.2588, 0.8622, 0.3188, -1.3077;

    bool ok_adjoint = run_benchmark(
        "adjoint_product vs adjoint_se3(v) * M", v, Ns, total_ops, tol,
        [](const Vector6d& v, const Matrix6Xd& M, Matrix6Xd& out) { adjoint_product(v, M, out); },
        [](const Vector6d& v, const Matrix6Xd& M, Matrix6Xd& out) { out.noalias() = adjoint_se3(v) * M; });

    bool ok_coadjoint = run_benchmark(
        "coadjoint_product vs coadjoint_se3(v) * M", v, Ns, total_ops, tol,
        [](const Vector6d& v, const Matrix6Xd& M, Matrix6Xd& out) { coadjoint_product(v, M, out); },
        [](const Vector6d& v, const Matrix6Xd& M, Matrix6Xd& out) { out.noalias() = coadjoint_se3(v) * M; });

    bool ok_coadjointbar = run_benchmark(
        "coadjointbar_product vs coadjointbar_se3(v) * M", v, Ns, total_ops, tol,
        [](const Vector6d& v, const Matrix6Xd& M, Matrix6Xd& out) { coadjointbar_product(v, M, out); },
        [](const Vector6d& v, const Matrix6Xd& M, Matrix6Xd& out) { out.noalias() = coadjointbar_se3(v) * M; });

    bool all_ok = ok_adjoint && ok_coadjoint && ok_coadjointbar;

    cout << "\n" << (all_ok ? "All checks passed." : "SOME CHECKS FAILED.") << endl;

    return all_ok ? 0 : 1;
}
