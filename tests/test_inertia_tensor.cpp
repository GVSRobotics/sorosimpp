#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/robot/RigidInertia.hpp"
#include "check.hpp"

using namespace std;
using namespace Eigen;

using namespace sorosimpp;

namespace {

constexpr double pi = 3.141592653589793238462643383279502884;

void test_uniform_circular_rigid_link()
{
    Link link;
    link.is_soft = false;

    const double L   = 1.0;
    const double r   = 0.01;
    const double rho = 2700.0;

    link.geometry.L    = L;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = constant(r);
    link.material.rho  = rho;

    link.validate();

    auto result = rigid_inertia(link);
    const Matrix6d& M = result.first;
    const Eigen::Matrix4d& g_inertia = result.second;

    const double mass_expected = rho * pi * r * r * L;

    const double Ix_expected = 0.5 * mass_expected * r * r;

    const double Iy_expected =
        (1.0 / 12.0) * mass_expected * (3.0 * r * r + L * L);

    const double Iz_expected = Iy_expected;

    expect_near(M(0, 0), Ix_expected, "circular M(0,0) = Ix");
    expect_near(M(1, 1), Iy_expected, "circular M(1,1) = Iy");
    expect_near(M(2, 2), Iz_expected, "circular M(2,2) = Iz");

    expect_near(M(3, 3), mass_expected, "circular M(3,3) = mass");
    expect_near(M(4, 4), mass_expected, "circular M(4,4) = mass");
    expect_near(M(5, 5), mass_expected, "circular M(5,5) = mass");

    expect_near(g_inertia(0, 3), 0.5 * L, "circular g_inertia cx");
    expect_near(g_inertia(1, 3), 0.0, "circular g_inertia y");
    expect_near(g_inertia(2, 3), 0.0, "circular g_inertia z");

    std::cout << "PASSED: test_uniform_circular_rigid_link\n";
}

void test_uniform_rectangular_rigid_link()
{
    Link link;
    link.is_soft = false;

    const double L   = 0.3;
    const double h   = 0.002;
    const double w   = 0.02;
    const double rho = 1000.0;

    link.geometry.L    = L;
    link.geometry.type = CrossSectionType::Rectangular;
    link.geometry.h    = constant(h);
    link.geometry.w    = constant(w);
    link.material.rho  = rho;

    link.validate();

    auto result = rigid_inertia(link);
    const Matrix6d& M = result.first;
    const Eigen::Matrix4d& g_inertia = result.second;

    const double X = 0.5;

    const double A   = link.geometry.A(X);
    const double Ixx = link.geometry.Ixx(X);
    const double Iyy = link.geometry.Iyy(X);
    const double Izz = link.geometry.Izz(X);

    const double mass_expected = rho * A * L;

    const double Ix_expected = rho * Ixx * L;

    const double parallel_axis_integral = A * L * L * L / 12.0;

    const double Iy_expected =
        rho * (Iyy * L + parallel_axis_integral);

    const double Iz_expected =
        rho * (Izz * L + parallel_axis_integral);

    expect_near(M(0, 0), Ix_expected, "rectangular M(0,0) = Ix");
    expect_near(M(1, 1), Iy_expected, "rectangular M(1,1) = Iy");
    expect_near(M(2, 2), Iz_expected, "rectangular M(2,2) = Iz");

    expect_near(M(3, 3), mass_expected, "rectangular M(3,3) = mass");
    expect_near(M(4, 4), mass_expected, "rectangular M(4,4) = mass");
    expect_near(M(5, 5), mass_expected, "rectangular M(5,5) = mass");

    expect_near(g_inertia(0, 3), 0.5 * L, "rectangular g_inertia cx");
    expect_near(g_inertia(1, 3), 0.0, "rectangular g_inertia y");
    expect_near(g_inertia(2, 3), 0.0, "rectangular g_inertia z");

    std::cout << "PASSED: test_uniform_rectangular_rigid_link\n";
}

void test_soft_link_throws()
{
    Link link;
    link.is_soft = true;

    link.geometry.L    = 0.3;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = constant(0.01);
    link.material.rho  = 1000.0;
    link.material.E    = 1.0e6;
    link.material.nu   = 0.4;
    link.material.eta  = 1.0e4;

    link.validate();

    bool threw = false;

    try {
        auto result = rigid_inertia(link);
        (void)result;
    } catch (const std::runtime_error&) {
        threw = true;
    }

    if (!threw) {
        throw std::runtime_error("FAILED: test_soft_link_throws did not throw.");
    }

    std::cout << "PASSED: test_soft_link_throws\n";
}

} 

void test_tapered_circular_rigid_link()
{
    Link link;
    link.is_soft = false;

    const double L   = 1.0;
    const double r0  = 0.02;
    const double r1  = 0.01;
    const double rho = 2700.0;

    link.geometry.L    = L;
    link.geometry.type = CrossSectionType::Circular;
    link.geometry.r    = linear(r0, r1);
    link.material.rho  = rho;

    link.validate();

    auto result = rigid_inertia(link);
    const Matrix6d& M = result.first;
    const Eigen::Matrix4d& g_inertia = result.second;

    // Basic consistency checks for a circular tapered rod.
    expect_near(M(1, 1), M(2, 2), "tapered circular Iy = Iz");

    expect_near(M(3, 3), M(4, 4), "tapered circular mass x = mass y");
    expect_near(M(3, 3), M(5, 5), "tapered circular mass x = mass z");

    expect_near(g_inertia(1, 3), 0.0, "tapered circular g_inertia y");
    expect_near(g_inertia(2, 3), 0.0, "tapered circular g_inertia z");

    // Since r0 > r1, the rod is heavier near X = 0,
    // so center of mass should be left of L/2.
    if (!(g_inertia(0, 3) < 0.5 * L)) {
        throw std::runtime_error("FAILED: tapered circular cx should be less than L/2.");
    }

    // Basic positivity checks.
    if (!(M(0, 0) > 0.0 && M(1, 1) > 0.0 && M(2, 2) > 0.0)) {
        throw std::runtime_error("FAILED: tapered circular inertias must be positive.");
    }

    if (!(M(3, 3) > 0.0)) {
        throw std::runtime_error("FAILED: tapered circular mass must be positive.");
    }

    std::cout << "PASSED: test_tapered_circular_rigid_link\n";
}

void test_tapered_rectangular_rigid_link()
{
    Link link;
    link.is_soft = false;

    const double L   = 0.3;
    const double h0  = 0.002;
    const double h1  = 0.004;
    const double w0  = 0.02;
    const double w1  = 0.01;
    const double rho = 1000.0;

    link.geometry.L    = L;
    link.geometry.type = CrossSectionType::Rectangular;
    link.geometry.h    = linear(h0, h1);
    link.geometry.w    = linear(w0, w1);
    link.material.rho  = rho;

    link.validate();

    auto result = rigid_inertia(link);
    const Matrix6d& M = result.first;
    const Eigen::Matrix4d& g_inertia = result.second;

    expect_near(M(3, 3), M(4, 4), "tapered rectangular mass x = mass y");
    expect_near(M(3, 3), M(5, 5), "tapered rectangular mass x = mass z");

    expect_near(g_inertia(1, 3), 0.0, "tapered rectangular g_inertia y");
    expect_near(g_inertia(2, 3), 0.0, "tapered rectangular g_inertia z");

    if (!(g_inertia(0, 3) >= 0.0 && g_inertia(0, 3) <= L)) {
        throw std::runtime_error("FAILED: tapered rectangular cx should be inside [0, L].");
    }

    if (!(M(0, 0) > 0.0 && M(1, 1) > 0.0 && M(2, 2) > 0.0)) {
        throw std::runtime_error("FAILED: tapered rectangular inertias must be positive.");
    }

    if (!(M(3, 3) > 0.0)) {
        throw std::runtime_error("FAILED: tapered rectangular mass must be positive.");
    }

    std::cout << "PASSED: test_tapered_rectangular_rigid_link\n";
}

int main()
{
    try {
        test_uniform_circular_rigid_link();
        test_uniform_rectangular_rigid_link();
        test_soft_link_throws();
        test_tapered_circular_rigid_link();
        test_tapered_rectangular_rigid_link();

        std::cout << "\nAll rigid_inertia tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest failed: " << e.what() << "\n";
        return 1;
    }
}
