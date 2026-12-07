#pragma once

// The inertia, stiffness and damping tensors (per length) of a soft link's section.
// Internal: used by Rod. Not part of the public API.

#include <Eigen/Dense>
#include <stdexcept>

#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/math/LieBrary.hpp"

namespace sorosimpp
{
class SectionTensors {
public:
    Matrix6d Mbar    = Matrix6d::Zero(); // inertia
    Matrix6d Sigma   = Matrix6d::Zero(); // stiffness
    Matrix6d Upsilon = Matrix6d::Zero(); // damping

    SectionTensors() = default;

    // At X in [0, 1] of a soft link.
    SectionTensors(const Link& link, double X)
    {
        compute(link, X);
    }

private:
    void compute(const Link& link, double X)
    {
        if (!link.is_soft)
            throw std::runtime_error("SectionTensors: link must be soft.");

        if (!(X >= 0.0 && X <= 1.0))
            throw std::runtime_error("SectionTensors: X must be in [0, 1].");

        const double rho = link.material.rho;
        const double E   = link.material.E;
        const double G   = link.material.shear_modulus();
        const double eta = link.material.eta;

        Mbar.setZero();
        Sigma.setZero();
        Upsilon.setZero();

        // Explicit section tensors (Link::section_inertia/Stiffness/Damping)
        // replace the geometry + material ones; derived damping needs the
        // geometry only when eta > 0.
        const bool need_geometry = !link.section_inertia || !link.section_stiffness ||
                                  (!link.section_damping && eta != 0.0);
        const double A  = need_geometry ? link.geometry.A(X) : 0.0;
        const double Ix = need_geometry ? link.geometry.Ixx(X) : 0.0;
        const double Iy = need_geometry ? link.geometry.Iyy(X) : 0.0;
        const double Iz = need_geometry ? link.geometry.Izz(X) : 0.0;

        if (link.section_inertia)
            Mbar = *link.section_inertia;
        else
        {
            Mbar.diagonal() <<
                Ix,
                Iy,
                Iz,
                A,
                A,
                A;

            Mbar *= rho;
        }

        if (link.section_stiffness)
            Sigma = *link.section_stiffness;
        else
            Sigma.diagonal() <<
                G * Ix,
                E * Iy,
                E * Iz,
                E * A,
                G * A,
                G * A;

        if (link.section_damping)
            Upsilon = *link.section_damping;
        else
        {
            Upsilon.diagonal() <<
                Ix,
                3.0 * Iy,
                3.0 * Iz,
                3.0 * A,
                A,
                A;

            Upsilon *= eta;
        }
    }
};

} // namespace sorosimpp
