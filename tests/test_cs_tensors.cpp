#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/robot/SectionTensors.hpp"
#include "check.hpp"

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

void expect_off_diagonal_zero(
    const Matrix6d& M,
    const std::string& name,
    double tol = 1.0e-12)
{
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            if (i == j) continue;

            if (std::abs(M(i, j)) > tol) {
                std::cerr << "FAILED: " << name << " off diagonal\n";
                std::cerr << "  entry (" << i << "," << j << ") = " << M(i, j) << "\n";
                throw std::runtime_error("off-diagonal entry is not zero: " + name);
            }
        }
    }
}

void test_circular_CS_tensors()
{
    Link link;
    link.is_soft = true;

    const double r   = 0.01;
    const double rho = 1000.0;
    const double E   = 1.0e6;
    const double nu  = 0.4;
    const double eta = 1.0e4;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = constant(r);

    link.material.rho = rho;
    link.material.E   = E;
    link.material.nu  = nu;
    link.material.eta = eta;

    link.validate();

    const double X = 0.5;
    SectionTensors cs(link, X);

    const double G = link.material.shear_modulus();

    const double A  = pi * r * r;
    const double Ix = pi * r * r * r * r / 2.0;
    const double Iy = pi * r * r * r * r / 4.0;
    const double Iz = Iy;

    expect_near(cs.Mbar(0, 0), rho * Ix, "circular Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "circular Mbar(1,1)");
    expect_near(cs.Mbar(2, 2), rho * Iz, "circular Mbar(2,2)");
    expect_near(cs.Mbar(3, 3), rho * A,  "circular Mbar(3,3)");
    expect_near(cs.Mbar(4, 4), rho * A,  "circular Mbar(4,4)");
    expect_near(cs.Mbar(5, 5), rho * A,  "circular Mbar(5,5)");

    expect_near(cs.Sigma(0, 0), G * Ix, "circular Sigma(0,0)");
    expect_near(cs.Sigma(1, 1), E * Iy, "circular Sigma(1,1)");
    expect_near(cs.Sigma(2, 2), E * Iz, "circular Sigma(2,2)");
    expect_near(cs.Sigma(3, 3), E * A,  "circular Sigma(3,3)");
    expect_near(cs.Sigma(4, 4), G * A,  "circular Sigma(4,4)");
    expect_near(cs.Sigma(5, 5), G * A,  "circular Sigma(5,5)");

    expect_near(cs.Upsilon(0, 0), eta * Ix,       "circular Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "circular Upsilon(1,1)");
    expect_near(cs.Upsilon(2, 2), eta * 3.0 * Iz, "circular Upsilon(2,2)");
    expect_near(cs.Upsilon(3, 3), eta * 3.0 * A,  "circular Upsilon(3,3)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "circular Upsilon(4,4)");
    expect_near(cs.Upsilon(5, 5), eta * A,        "circular Upsilon(5,5)");

    expect_off_diagonal_zero(cs.Mbar, "circular Mbar");
    expect_off_diagonal_zero(cs.Sigma, "circular Sigma");
    expect_off_diagonal_zero(cs.Upsilon, "circular Upsilon");

    std::cout << "PASSED: test_circular_CS_tensors\n";
}

void test_tapered_circular_CS_tensors()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = linear(0.02, 0.01);

    link.material.rho = 1000.0;
    link.material.E   = 1.0e6;
    link.material.nu  = 0.4;
    link.material.eta = 1.0e4;

    link.validate();

    const double X = 0.5;
    SectionTensors cs(link, X);

    const double rho = link.material.rho;
    const double E   = link.material.E;
    const double G   = link.material.shear_modulus();
    const double eta = link.material.eta;

    const double A  = link.geometry.A(X);
    const double Ix = link.geometry.Ixx(X);
    const double Iy = link.geometry.Iyy(X);
    const double Iz = link.geometry.Izz(X);

    expect_near(cs.Mbar(0, 0), rho * Ix, "tapered circular Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "tapered circular Mbar(1,1)");
    expect_near(cs.Mbar(2, 2), rho * Iz, "tapered circular Mbar(2,2)");
    expect_near(cs.Mbar(3, 3), rho * A,  "tapered circular Mbar(3,3)");
    expect_near(cs.Mbar(4, 4), rho * A,  "tapered circular Mbar(4,4)");
    expect_near(cs.Mbar(5, 5), rho * A,  "tapered circular Mbar(5,5)");

    expect_near(cs.Sigma(0, 0), G * Ix, "tapered circular Sigma(0,0)");
    expect_near(cs.Sigma(1, 1), E * Iy, "tapered circular Sigma(1,1)");
    expect_near(cs.Sigma(2, 2), E * Iz, "tapered circular Sigma(2,2)");
    expect_near(cs.Sigma(3, 3), E * A,  "tapered circular Sigma(3,3)");
    expect_near(cs.Sigma(4, 4), G * A,  "tapered circular Sigma(4,4)");
    expect_near(cs.Sigma(5, 5), G * A,  "tapered circular Sigma(5,5)");

    expect_near(cs.Upsilon(0, 0), eta * Ix,       "tapered circular Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "tapered circular Upsilon(1,1)");
    expect_near(cs.Upsilon(2, 2), eta * 3.0 * Iz, "tapered circular Upsilon(2,2)");
    expect_near(cs.Upsilon(3, 3), eta * 3.0 * A,  "tapered circular Upsilon(3,3)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "tapered circular Upsilon(4,4)");
    expect_near(cs.Upsilon(5, 5), eta * A,        "tapered circular Upsilon(5,5)");

    expect_off_diagonal_zero(cs.Mbar, "tapered circular Mbar");
    expect_off_diagonal_zero(cs.Sigma, "tapered circular Sigma");
    expect_off_diagonal_zero(cs.Upsilon, "tapered circular Upsilon");

    std::cout << "PASSED: test_tapered_circular_CS_tensors\n";
}

void test_rectangular_CS_tensors()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Rectangular;

    link.geometry.h = constant(0.002);
    link.geometry.w = linear(0.02, 0.01);

    link.material.rho = 1000.0;
    link.material.E   = 1.0e6;
    link.material.nu  = 0.4;
    link.material.eta = 1.0e4;

    link.validate();

    const double X = 0.5;
    SectionTensors cs(link, X);

    const double rho = link.material.rho;
    const double E   = link.material.E;
    const double G   = link.material.shear_modulus();
    const double eta = link.material.eta;

    const double A  = link.geometry.A(X);
    const double Ix = link.geometry.Ixx(X);
    const double Iy = link.geometry.Iyy(X);
    const double Iz = link.geometry.Izz(X);

    expect_near(cs.Mbar(0, 0), rho * Ix, "rectangular Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "rectangular Mbar(1,1)");
    expect_near(cs.Mbar(2, 2), rho * Iz, "rectangular Mbar(2,2)");
    expect_near(cs.Mbar(3, 3), rho * A,  "rectangular Mbar(3,3)");
    expect_near(cs.Mbar(4, 4), rho * A,  "rectangular Mbar(4,4)");
    expect_near(cs.Mbar(5, 5), rho * A,  "rectangular Mbar(5,5)");

    expect_near(cs.Sigma(0, 0), G * Ix, "rectangular Sigma(0,0)");
    expect_near(cs.Sigma(1, 1), E * Iy, "rectangular Sigma(1,1)");
    expect_near(cs.Sigma(2, 2), E * Iz, "rectangular Sigma(2,2)");
    expect_near(cs.Sigma(3, 3), E * A,  "rectangular Sigma(3,3)");
    expect_near(cs.Sigma(4, 4), G * A,  "rectangular Sigma(4,4)");
    expect_near(cs.Sigma(5, 5), G * A,  "rectangular Sigma(5,5)");

    expect_near(cs.Upsilon(0, 0), eta * Ix,       "rectangular Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "rectangular Upsilon(1,1)");
    expect_near(cs.Upsilon(2, 2), eta * 3.0 * Iz, "rectangular Upsilon(2,2)");
    expect_near(cs.Upsilon(3, 3), eta * 3.0 * A,  "rectangular Upsilon(3,3)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "rectangular Upsilon(4,4)");
    expect_near(cs.Upsilon(5, 5), eta * A,        "rectangular Upsilon(5,5)");

    expect_off_diagonal_zero(cs.Mbar, "rectangular Mbar");
    expect_off_diagonal_zero(cs.Sigma, "rectangular Sigma");
    expect_off_diagonal_zero(cs.Upsilon, "rectangular Upsilon");

    std::cout << "PASSED: test_rectangular_CS_tensors\n";
}

void test_tapered_rectangular_CS_tensors()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Rectangular;
    link.geometry.h    = linear(0.002, 0.004);
    link.geometry.w    = linear(0.02, 0.01);

    link.material.rho = 1000.0;
    link.material.E   = 1.0e6;
    link.material.nu  = 0.4;
    link.material.eta = 1.0e4;

    link.validate();

    const double X = 0.5;
    SectionTensors cs(link, X);

    const double rho = link.material.rho;
    const double E   = link.material.E;
    const double G   = link.material.shear_modulus();
    const double eta = link.material.eta;

    const double A  = link.geometry.A(X);
    const double Ix = link.geometry.Ixx(X);
    const double Iy = link.geometry.Iyy(X);
    const double Iz = link.geometry.Izz(X);

    expect_near(cs.Mbar(0, 0), rho * Ix, "tapered rectangular Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "tapered rectangular Mbar(1,1)");
    expect_near(cs.Mbar(2, 2), rho * Iz, "tapered rectangular Mbar(2,2)");
    expect_near(cs.Mbar(3, 3), rho * A,  "tapered rectangular Mbar(3,3)");
    expect_near(cs.Mbar(4, 4), rho * A,  "tapered rectangular Mbar(4,4)");
    expect_near(cs.Mbar(5, 5), rho * A,  "tapered rectangular Mbar(5,5)");

    expect_near(cs.Sigma(0, 0), G * Ix, "tapered rectangular Sigma(0,0)");
    expect_near(cs.Sigma(1, 1), E * Iy, "tapered rectangular Sigma(1,1)");
    expect_near(cs.Sigma(2, 2), E * Iz, "tapered rectangular Sigma(2,2)");
    expect_near(cs.Sigma(3, 3), E * A,  "tapered rectangular Sigma(3,3)");
    expect_near(cs.Sigma(4, 4), G * A,  "tapered rectangular Sigma(4,4)");
    expect_near(cs.Sigma(5, 5), G * A,  "tapered rectangular Sigma(5,5)");

    expect_near(cs.Upsilon(0, 0), eta * Ix,       "tapered rectangular Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "tapered rectangular Upsilon(1,1)");
    expect_near(cs.Upsilon(2, 2), eta * 3.0 * Iz, "tapered rectangular Upsilon(2,2)");
    expect_near(cs.Upsilon(3, 3), eta * 3.0 * A,  "tapered rectangular Upsilon(3,3)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "tapered rectangular Upsilon(4,4)");
    expect_near(cs.Upsilon(5, 5), eta * A,        "tapered rectangular Upsilon(5,5)");

    expect_off_diagonal_zero(cs.Mbar, "tapered rectangular Mbar");
    expect_off_diagonal_zero(cs.Sigma, "tapered rectangular Sigma");
    expect_off_diagonal_zero(cs.Upsilon, "tapered rectangular Upsilon");

    std::cout << "PASSED: test_tapered_rectangular_CS_tensors\n";
}

void test_elliptical_CS_tensors()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Elliptical;

    link.geometry.a = constant(0.02);
    link.geometry.b = constant(0.01);

    link.material.rho = 1200.0;
    link.material.E   = 2.0e6;
    link.material.nu  = 0.3;
    link.material.eta = 5.0e3;

    link.validate();

    const double X = 0.25;
    SectionTensors cs(link, X);

    const double rho = link.material.rho;
    const double E   = link.material.E;
    const double G   = link.material.shear_modulus();
    const double eta = link.material.eta;

    const double A  = link.geometry.A(X);
    const double Ix = link.geometry.Ixx(X);
    const double Iy = link.geometry.Iyy(X);
    const double Iz = link.geometry.Izz(X);

    expect_near(cs.Mbar(0, 0), rho * Ix, "elliptical Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "elliptical Mbar(1,1)");
    expect_near(cs.Mbar(2, 2), rho * Iz, "elliptical Mbar(2,2)");
    expect_near(cs.Mbar(3, 3), rho * A,  "elliptical Mbar(3,3)");
    expect_near(cs.Mbar(4, 4), rho * A,  "elliptical Mbar(4,4)");
    expect_near(cs.Mbar(5, 5), rho * A,  "elliptical Mbar(5,5)");

    expect_near(cs.Sigma(0, 0), G * Ix, "elliptical Sigma(0,0)");
    expect_near(cs.Sigma(1, 1), E * Iy, "elliptical Sigma(1,1)");
    expect_near(cs.Sigma(2, 2), E * Iz, "elliptical Sigma(2,2)");
    expect_near(cs.Sigma(3, 3), E * A,  "elliptical Sigma(3,3)");
    expect_near(cs.Sigma(4, 4), G * A,  "elliptical Sigma(4,4)");
    expect_near(cs.Sigma(5, 5), G * A,  "elliptical Sigma(5,5)");

    expect_near(cs.Upsilon(0, 0), eta * Ix,       "elliptical Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "elliptical Upsilon(1,1)");
    expect_near(cs.Upsilon(2, 2), eta * 3.0 * Iz, "elliptical Upsilon(2,2)");
    expect_near(cs.Upsilon(3, 3), eta * 3.0 * A,  "elliptical Upsilon(3,3)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "elliptical Upsilon(4,4)");
    expect_near(cs.Upsilon(5, 5), eta * A,        "elliptical Upsilon(5,5)");

    expect_off_diagonal_zero(cs.Mbar, "elliptical Mbar");
    expect_off_diagonal_zero(cs.Sigma, "elliptical Sigma");
    expect_off_diagonal_zero(cs.Upsilon, "elliptical Upsilon");

    std::cout << "PASSED: test_elliptical_CS_tensors\n";
}

void test_tapered_elliptical_CS_tensors()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Elliptical;
    link.geometry.a    = linear(0.02, 0.01);
    link.geometry.b    = linear(0.01, 0.005);

    link.material.rho = 1200.0;
    link.material.E   = 2.0e6;
    link.material.nu  = 0.3;
    link.material.eta = 5.0e3;

    link.validate();

    const double X = 0.25;
    SectionTensors cs(link, X);

    const double rho = link.material.rho;
    const double E   = link.material.E;
    const double G   = link.material.shear_modulus();
    const double eta = link.material.eta;

    const double A  = link.geometry.A(X);
    const double Ix = link.geometry.Ixx(X);
    const double Iy = link.geometry.Iyy(X);
    const double Iz = link.geometry.Izz(X);

    expect_near(cs.Mbar(0, 0), rho * Ix, "tapered elliptical Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "tapered elliptical Mbar(1,1)");
    expect_near(cs.Mbar(2, 2), rho * Iz, "tapered elliptical Mbar(2,2)");
    expect_near(cs.Mbar(3, 3), rho * A,  "tapered elliptical Mbar(3,3)");
    expect_near(cs.Mbar(4, 4), rho * A,  "tapered elliptical Mbar(4,4)");
    expect_near(cs.Mbar(5, 5), rho * A,  "tapered elliptical Mbar(5,5)");

    expect_near(cs.Sigma(0, 0), G * Ix, "tapered elliptical Sigma(0,0)");
    expect_near(cs.Sigma(1, 1), E * Iy, "tapered elliptical Sigma(1,1)");
    expect_near(cs.Sigma(2, 2), E * Iz, "tapered elliptical Sigma(2,2)");
    expect_near(cs.Sigma(3, 3), E * A,  "tapered elliptical Sigma(3,3)");
    expect_near(cs.Sigma(4, 4), G * A,  "tapered elliptical Sigma(4,4)");
    expect_near(cs.Sigma(5, 5), G * A,  "tapered elliptical Sigma(5,5)");

    expect_near(cs.Upsilon(0, 0), eta * Ix,       "tapered elliptical Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "tapered elliptical Upsilon(1,1)");
    expect_near(cs.Upsilon(2, 2), eta * 3.0 * Iz, "tapered elliptical Upsilon(2,2)");
    expect_near(cs.Upsilon(3, 3), eta * 3.0 * A,  "tapered elliptical Upsilon(3,3)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "tapered elliptical Upsilon(4,4)");
    expect_near(cs.Upsilon(5, 5), eta * A,        "tapered elliptical Upsilon(5,5)");

    expect_off_diagonal_zero(cs.Mbar, "tapered elliptical Mbar");
    expect_off_diagonal_zero(cs.Sigma, "tapered elliptical Sigma");
    expect_off_diagonal_zero(cs.Upsilon, "tapered elliptical Upsilon");

    std::cout << "PASSED: test_tapered_elliptical_CS_tensors\n";
}

// Link::section_inertia/Stiffness/Damping replace the geometry + material
// diagonals, constant along the rod; any one left unset is still derived.
void test_section_overrides()
{
    Link link;
    link.is_soft = true;

    const double rho = 1000.0, E = 1.0e6, nu = 0.4, eta = 1.0e4;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = linear(0.01, 0.005); // tapered: derived tensors vary with X

    link.material.rho = rho;
    link.material.E   = E;
    link.material.nu  = nu;
    link.material.eta = eta;

    Vector6d m, k, d;
    m << 10, 10, 10, 1, 1, 1;
    k << 500, 500, 500, 1e4, 1e4, 1e4;
    d << 1, 2, 3, 4, 5, 6;

    link.section_inertia = Matrix6d(m.asDiagonal());
    link.section_stiffness = Matrix6d(k.asDiagonal());
    link.section_damping = Matrix6d(d.asDiagonal());
    link.validate();
    for (double X : {0.0, 0.3, 1.0}) {
        SectionTensors cs(link, X);
        for (int i = 0; i < 6; ++i) {
            expect_near(cs.Mbar(i, i), m(i), "section Mbar");
            expect_near(cs.Sigma(i, i), k(i), "section Sigma");
            expect_near(cs.Upsilon(i, i), d(i), "section Upsilon");
        }
        expect_off_diagonal_zero(cs.Mbar, "section Mbar");
        expect_off_diagonal_zero(cs.Sigma, "section Sigma");
        expect_off_diagonal_zero(cs.Upsilon, "section Upsilon");
    }

    // Only the stiffness given: inertia and damping still from geometry.
    link.section_inertia.reset();
    link.section_damping.reset();
    link.validate();
    const double X = 0.3;
    const double A  = link.geometry.A(X);
    const double Ix = link.geometry.Ixx(X);
    const double Iy = link.geometry.Iyy(X);
    SectionTensors cs(link, X);
    for (int i = 0; i < 6; ++i)
        expect_near(cs.Sigma(i, i), k(i), "stiffness-only Sigma");
    expect_near(cs.Mbar(0, 0), rho * Ix, "stiffness-only Mbar(0,0)");
    expect_near(cs.Mbar(1, 1), rho * Iy, "stiffness-only Mbar(1,1)");
    expect_near(cs.Mbar(3, 3), rho * A,  "stiffness-only Mbar(3,3)");
    expect_near(cs.Upsilon(0, 0), eta * Ix,       "stiffness-only Upsilon(0,0)");
    expect_near(cs.Upsilon(1, 1), eta * 3.0 * Iy, "stiffness-only Upsilon(1,1)");
    expect_near(cs.Upsilon(4, 4), eta * A,        "stiffness-only Upsilon(4,4)");

    // Negative entries are rejected.
    link.section_damping = Matrix6d((-d).asDiagonal());
    bool threw = false;
    try {
        link.validate();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error("FAILED: negative section_damping did not throw.");

    std::cout << "PASSED: test_section_overrides\n";
}

void test_rigid_link_throws()
{
    Link link;
    link.is_soft = false;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = constant(0.01);
    link.material.rho  = 1000.0;

    link.validate();

    bool threw = false;

    try {
        SectionTensors cs(link, 0.5);
        (void)cs;
    } catch (const std::runtime_error&) {
        threw = true;
    }

    if (!threw) {
        throw std::runtime_error("FAILED: test_rigid_link_throws did not throw.");
    }

    std::cout << "PASSED: test_rigid_link_throws\n";
}

void test_invalid_abscissa_throws()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = constant(0.01);

    link.material.rho = 1000.0;
    link.material.E   = 1.0e6;
    link.material.nu  = 0.4;
    link.material.eta = 1.0e4;

    link.validate();

    bool threw = false;

    try {
        SectionTensors cs(link, 1.2);
        (void)cs;
    } catch (const std::runtime_error&) {
        threw = true;
    }

    if (!threw) {
        throw std::runtime_error("FAILED: test_invalid_abscissa_throws did not throw.");
    }

    std::cout << "PASSED: test_invalid_abscissa_throws\n";
}

} 

int main()
{
    try {
        test_circular_CS_tensors();
        test_rectangular_CS_tensors();
        test_elliptical_CS_tensors();
        test_tapered_circular_CS_tensors();
        test_tapered_rectangular_CS_tensors();
        test_tapered_elliptical_CS_tensors();
        test_section_overrides();
        test_rigid_link_throws();
        test_invalid_abscissa_throws();

        std::cout << "\nAll SectionTensors tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest failed: " << e.what() << "\n";
        return 1;
    }
}
