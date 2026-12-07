#pragma once

// The spatial inertia of a rigid link from its geometry and density.
// Internal: called by Link::validate. Not part of the public API.

#include <Eigen/Dense>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/math/GaussLegendre.hpp"
#include "sorosimpp/math/LieBrary.hpp"

namespace sorosimpp
{
// The spatial inertia [angular; linear] (kg m^2, kg) at the centre of mass, and the
// transform from the joint frame to it.
inline std::pair<Matrix6d, Eigen::Matrix4d>
rigid_inertia(const Link& link, int gauss_order = 10)
{
    Matrix6d M = Matrix6d::Zero();
    Eigen::Matrix4d g_inertia = Eigen::Matrix4d::Identity();

    if (link.is_soft)
        throw std::runtime_error(
            "rigid_inertia: cannot compute rigid-body inertia for a soft link.");

    const double L   = link.length();
    const double rho = link.material.rho;

    if (!(L > 0.0)) {
        return {M, g_inertia};
    }

    // Gauss-Legendre quadrature over normalized X in [0, 1].
    const GaussLegendre quad(gauss_order, 0.0, 1.0);
    const std::vector<double>& Xs = quad.points;
    const std::vector<double>& Ws = quad.weights;

    struct SectionSample {
        double X;
        double x;
        double dx_weight;
        double A;
        double Ixx;
        double Iyy;
        double Izz;
    };

    std::vector<SectionSample> samples;
    samples.reserve(Xs.size());

    for (std::size_t i = 1; i + 1 < Xs.size(); ++i) {
        const double X = Xs[i];
        const double W = Ws[i];

        const double x        = X * L;
        const double dx_weight = W * L;

        const double A   = link.geometry.A(X);
        const double Ixx = link.geometry.Ixx(X);
        const double Iyy = link.geometry.Iyy(X);
        const double Izz = link.geometry.Izz(X);

        samples.push_back({X, x, dx_weight, A, Ixx, Iyy, Izz});
    }

    // ---------------------------------------------------------------------
    // 1. Compute volume and first moment of volume
    // ---------------------------------------------------------------------

    double V = 0.0;
    double first_moment = 0.0;

    for (const auto& s : samples) {
        V           += s.dx_weight * s.A;
        first_moment += s.dx_weight * s.A * s.x;
    }

    double cx = 0.5 * L;

    if (V > 0.0)
        cx = first_moment / V;

    const double mass = rho * V;

    // ---------------------------------------------------------------------
    // 2. Compute geometric inertia integrals
    // ---------------------------------------------------------------------

    double Ix_geo = 0.0;
    double Iy_geo = 0.0;
    double Iz_geo = 0.0;

    for (const auto& s : samples) {
        const double d  = s.x - cx;
        const double d2 = d * d;

        // About rod axis: no parallel-axis shift
        Ix_geo += s.dx_weight * s.Ixx;

        // About y and z axes through whole-body COM:
        // I = I_centroid + A*d^2
        Iy_geo += s.dx_weight * (s.Iyy + s.A * d2);
        Iz_geo += s.dx_weight * (s.Izz + s.A * d2);
    }

    const double Ix = rho * Ix_geo;
    const double Iy = rho * Iy_geo;
    const double Iz = rho * Iz_geo;

    // ---------------------------------------------------------------------
    // 3. Build spatial inertia matrix at COM
    // ---------------------------------------------------------------------

    M.diagonal() <<
        Ix,
        Iy,
        Iz,
        mass,
        mass,
        mass;

    // Joint/base frame to COM frame.
    g_inertia.setIdentity();
    g_inertia(0, 3) = cx;

    return {M, g_inertia};
}

} // namespace sorosimpp
