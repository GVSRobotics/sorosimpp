// The Gauss-Legendre rule: closed-form points and weights of the small orders, exactness for
// every polynomial up to degree 2n - 1, symmetry, and the zero-weight end points.
#include "sorosimpp/math/GaussLegendre.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace sorosimpp;

int main()
{
    try
    {
        // Closed forms on [-1, 1].
        const double s65 = std::sqrt(6.0 / 5.0), s107 = std::sqrt(10.0 / 7.0);
        const double x4a = std::sqrt(3.0 / 7.0 + 2.0 / 7.0 * s65), x4b = std::sqrt(3.0 / 7.0 - 2.0 / 7.0 * s65);
        const double x5a = std::sqrt(5.0 + 2.0 * s107) / 3.0, x5b = std::sqrt(5.0 - 2.0 * s107) / 3.0;
        const double w4a = (18.0 - std::sqrt(30.0)) / 36.0, w4b = (18.0 + std::sqrt(30.0)) / 36.0;
        const double w5a = (322.0 - 13.0 * std::sqrt(70.0)) / 900.0, w5b = (322.0 + 13.0 * std::sqrt(70.0)) / 900.0;
        const std::vector<std::vector<double>> x = {
            {0.0}, {-1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)}, {-std::sqrt(0.6), 0.0, std::sqrt(0.6)},
            {-x4a, -x4b, x4b, x4a}, {-x5a, -x5b, 0.0, x5b, x5a}};
        const std::vector<std::vector<double>> w = {
            {2.0}, {1.0, 1.0}, {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0}, {w4a, w4b, w4b, w4a}, {w5a, w5b, 128.0 / 225.0, w5b, w5a}};
        double closed = 0.0;
        for (int n = 1; n <= 5; ++n)
        {
            const GaussLegendre gl(n, -1.0, 1.0);
            require(gl.points.size() == size_t(n + 2) && gl.weights.size() == size_t(n + 2), "wrong number of points");
            for (int k = 0; k < n; ++k)
            {
                closed = std::max(closed, std::abs(gl.points[k + 1] - x[n - 1][k]));
                closed = std::max(closed, std::abs(gl.weights[k + 1] - w[n - 1][k]));
            }
        }
        std::cout << "closed forms, n = 1..5: max err = " << closed << "\n";
        require(closed < 2e-15, "closed-form points and weights");

        // Exactness on [-1, 1]: the integral of x^d is 2/(d+1) for even d, else 0.
        double exact = 0.0, symmetry = 0.0;
        for (int n = 1; n <= 200; ++n)
        {
            const GaussLegendre gl(n, -1.0, 1.0);
            std::vector<double> power(gl.points.size(), 1.0);
            for (int d = 0; d <= 2 * n - 1; ++d)
            {
                double sum = 0.0;
                for (size_t k = 0; k < gl.points.size(); ++k)
                {
                    sum += gl.weights[k] * power[k];
                    power[k] *= gl.points[k];
                }
                exact = std::max(exact, std::abs(sum - (d % 2 == 0 ? 2.0 / (d + 1) : 0.0)));
            }
            for (size_t k = 0; k < gl.points.size(); ++k)
            {
                symmetry = std::max(symmetry, std::abs(gl.points[k] + gl.points[gl.points.size() - 1 - k]));
                require(k == 0 || gl.points[k] > gl.points[k - 1], "points must increase, n = " + std::to_string(n));
            }
        }
        std::cout << "exactness, n = 1..200: max err = " << exact << ", symmetry err = " << symmetry << "\n";
        require(exact < 1e-13, "polynomials up to degree 2n - 1");
        require(symmetry == 0.0, "symmetric points");

        // Another interval, and the end points.
        const GaussLegendre gl(21, 0.25, 1.75);
        double sum = 0.0, cubic = 0.0;
        for (size_t k = 0; k < gl.points.size(); ++k)
        {
            sum += gl.weights[k];
            cubic += gl.weights[k] * gl.points[k] * gl.points[k] * gl.points[k];
        }
        require(std::abs(sum - 1.5) < 1e-14, "weights sum to the interval length");
        require(std::abs(cubic - (std::pow(1.75, 4) - std::pow(0.25, 4)) / 4.0) < 1e-13, "cubic on [0.25, 1.75]");
        require(gl.points.front() == 0.25 && gl.points.back() == 1.75, "end points");
        require(gl.weights.front() == 0.0 && gl.weights.back() == 0.0, "end points have zero weight");

        bool threw = false;
        try { GaussLegendre(0, 0.0, 1.0); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "n = 0 must throw");

        std::cout << "test_gauss_legendre: all checks passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << std::endl;
        return 1;
    }
}
