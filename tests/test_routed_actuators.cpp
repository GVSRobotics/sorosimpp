#include "sorosimpp/robot/RoutedActuator.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace std;

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    constexpr double TOL = 1.0e-8;

    template <typename ActualDerived, typename ExpectedDerived>
    void require_near(const MatrixBase<ActualDerived>& actual,
                     const MatrixBase<ExpectedDerived>& expected,
                     double tol, const std::string& message)
    {
        require(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
                message + " size mismatch");
        const double err = (actual.derived() - expected.derived()).cwiseAbs().maxCoeff();
        if(err > tol)
            throw std::runtime_error(message + " max error = " + std::to_string(err));
    }

    void check_routed_path_helpers()
    {
        const double pi = std::acos(-1.0);

        const auto constant_path = constant_routed_path(0.02, 0.5*pi);
        require_near(constant_path.dc(0.3), Vector3d(0.0, 0.0, 0.02), TOL,
                    "constant routed path");
        require_near(constant_path.dcp(0.3), Vector3d::Zero(), TOL,
                    "constant routed tangent");

        const Vector3d d0(0.0, 0.01, -0.02);
        const Vector3d d1(0.0, 0.03,  0.04);
        const double L = 0.5;
        const auto linear_path = linear_routed_path(d0, d1, L);
        require_near(linear_path.dc(0.25), 0.5*(d0 + d1), TOL,
                    "linear routed path");
        require_near(linear_path.dcp(0.25), (d1 - d0)/L, TOL,
                    "linear routed tangent");
        const LinearRoutedActuator linear_actuator(d0, d1, L);
        require_near(linear_actuator.actuation_path(0.25), linear_path.dc(0.25), TOL,
                    "LinearRoutedActuator path");
        require_near(linear_actuator.prime_actuation_path(0.25), linear_path.dcp(0.25), TOL,
                    "LinearRoutedActuator tangent");

        const double R = 0.01;
        const double phase = 0.3;
        const double pitch = 0.2;
        const double s = 0.04;
        const double omega = -2.0*pi/pitch;
        const double theta = omega*s + phase;
        const auto helical_path = helical_routed_path(R, phase, pitch, "left");
        require_near(helical_path.dc(s), R*Vector3d(0.0, std::cos(theta), std::sin(theta)),
                    TOL, "helical routed path");
        require_near(helical_path.dcp(s),
                    omega*R*Vector3d(0.0, -std::sin(theta), std::cos(theta)),
                    TOL, "helical routed tangent");

        const auto custom_path = custom_routed_path(
            [](double x) -> Vector3d { return Vector3d(x, x*x, 1.0); },
            [](double x) -> Vector3d { return Vector3d(1.0, 2.0*x, 0.0); });
        require_near(custom_path.dc(0.2), Vector3d(0.2, 0.04, 1.0), TOL,
                    "custom routed path");
        require_near(custom_path.dcp(0.2), Vector3d(1.0, 0.4, 0.0), TOL,
                    "custom routed tangent");
    }

    void check_local_wrench_basis_jacobian()
    {
        HelicoidalRoutedActuator route(0.012, 0.4, 0.25, "right");
        std::vector<RoutedActuator*> routes = {&route};
        const RoutedActuation routed_actuation(routes);

        Vector6d xi;
        xi << 0.2, -0.1, 0.3, 1.0, 0.15, -0.05;
        const double s = 0.07;
        const std::vector<Vector3d> d = {route.actuation_path(s)};
        const std::vector<Vector3d> d_prime = {route.prime_actuation_path(s)};

        MatrixXd Phi_a(6, routed_actuation.num_actuators());
        std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> PHI_A;
        routed_actuation.local_wrench_basis_jacobian(xi, d, d_prime, Phi_a, PHI_A);

        const auto out = routed_actuation.local_wrench_basis_jacobian(xi, d, d_prime);
        require_near(out.Phi_a, Phi_a, TOL, "local_wrench_basis_jacobian return Phi_a");
        require(static_cast<int>(out.PHI_A.size()) == routed_actuation.num_actuators(),
                "local_wrench_basis_jacobian return PHI_A size");
        require_near(out.PHI_A[0], PHI_A[0], TOL, "local_wrench_basis_jacobian return PHI_A");

        std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> PHI_A_only;
        routed_actuation.local_wrench_basis_jacobian(xi, d, d_prime, PHI_A_only);
        require(static_cast<int>(PHI_A_only.size()) == routed_actuation.num_actuators(),
                "local_wrench_basis_jacobian PHI_A-only size");
        require_near(PHI_A_only[0], PHI_A[0], TOL, "local_wrench_basis_jacobian PHI_A-only");

        MatrixXd Phi_a_direct(6, routed_actuation.num_actuators());
        routed_actuation.local_wrench_basis(xi, d, d_prime, Phi_a_direct);
        require_near(Phi_a, Phi_a_direct, TOL, "local_wrench_basis_jacobian Phi_a");

        constexpr double eps = 1.0e-6;
        Matrix6d numerical = Matrix6d::Zero();
        for(int j = 0; j < 6; ++j)
        {
            Vector6d xi_plus = xi;
            Vector6d xi_minus = xi;
            xi_plus[j] += eps;
            xi_minus[j] -= eps;

            MatrixXd Phi_a_plus(6, routed_actuation.num_actuators());
            MatrixXd Phi_a_minus(6, routed_actuation.num_actuators());
            routed_actuation.local_wrench_basis(xi_plus, d, d_prime, Phi_a_plus);
            routed_actuation.local_wrench_basis(xi_minus, d, d_prime, Phi_a_minus);
            numerical.col(j) = (Phi_a_plus.col(0) - Phi_a_minus.col(0)) / (2.0*eps);
        }

        require_near(PHI_A[0], numerical, 1.0e-6, "local_wrench_basis_jacobian finite difference");
    }
}

int main()
{
    check_routed_path_helpers();
    check_local_wrench_basis_jacobian();
    std::cout << "test_routed_actuators: all routed actuator helper checks passed\n";
    return 0;
}
