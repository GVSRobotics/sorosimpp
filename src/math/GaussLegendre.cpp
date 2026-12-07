#include "sorosimpp/math/GaussLegendre.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace sorosimpp
{
    namespace
    {
        struct Legendre
        {
            double value;        // P_n(x)
            double derivative;   // P_n'(x)
        };

        // Bonnet's recursion (k+1) P_{k+1} = (2k+1) x P_k - k P_{k-1}, |x| < 1.
        Legendre legendre(int n, double x)
        {
            double previous = 1.0, current = x;
            for (int k = 1; k < n; ++k)
            {
                const double next = ((2 * k + 1) * x * current - k * previous) / (k + 1);
                previous = current;
                current = next;
            }
            return {current, n * (previous - x * current) / ((1.0 - x) * (1.0 + x))};
        }
    }

    GaussLegendre::GaussLegendre(int n, double a, double b)
    {
        if (n < 1) throw std::invalid_argument("GaussLegendre: the number of points must be at least 1");

        const double center = 0.5 * (a + b), half = 0.5 * (b - a);
        points.assign(n + 2, center);
        weights.assign(n + 2, 0.0);
        points.front() = a;
        points.back() = b;

        // The points are the roots of P_n, symmetric about 0: the positive ones by Newton's
        // method from the Chebyshev estimate, the middle one of an odd rule is 0.
        for (int i = 1; i <= (n + 1) / 2; ++i)
        {
            const bool middle = 2 * i == n + 1;
            double x = middle ? 0.0 : std::cos(std::numbers::pi * (i - 0.25) / (n + 0.5));
            for (int iteration = 0; !middle && iteration < 100; ++iteration)
            {
                const Legendre p = legendre(n, x);
                const double dx = p.value / p.derivative;
                x -= dx;
                if (std::abs(dx) < 1e-15) break;
            }
            const double dp = legendre(n, x).derivative;
            const double w = 2.0 / ((1.0 - x) * (1.0 + x) * dp * dp);

            points[i] = center - half * x;
            points[n + 1 - i] = center + half * x;
            weights[i] = weights[n + 1 - i] = half * w;
        }
    }
} // namespace sorosimpp
