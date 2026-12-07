#pragma once

// Internal: the quadrature points of the rods. Not part of the public API.

#include <vector>

namespace sorosimpp
{
    // The n-point Gauss-Legendre rule on [a, b], exact for polynomials up to degree 2n - 1,
    // with both ends added as points of zero weight: n + 2 points in increasing order.
    struct GaussLegendre
    {
        std::vector<double> points;
        std::vector<double> weights;

        GaussLegendre(int n, double a, double b);   // throws std::invalid_argument if n < 1
    };
} // namespace sorosimpp
