// Timings of Joint::kinematics_jacobians: rigid, revolute (general and Euclidean
// path), Z2 and Z4 soft joints.
#include "sorosimpp/math/StrainBasis.hpp"
#include "sorosimpp/robot/Joint.hpp"
#include "sorosimpp/robot/Rod.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    int monomial_dof(const std::vector<int>& active_strains, const std::vector<int>& xi_order)
    {
        int dof = 0;
        for(int i = 0; i < DOF; ++i)
            dof += active_strains[i]*(xi_order[i] + 1);
        return dof;
    }

    int active_dof(const std::vector<int>& active_strains)
    {
        int dof = 0;
        for(const int active : active_strains)
            dof += active != 0;
        return dof;
    }

    Matrix6Xd make_monomial_basis(const std::vector<int>& active_strains,
                                const std::vector<int>& xi_order,
                                double X)
    {
        Matrix6Xd basis(DOF, monomial_dof(active_strains, xi_order));
        StrainBasis::evaluate(active_strains, xi_order, X, BasisType::Monomial, basis);
        return basis;
    }

    Matrix6Xd make_rigid_basis(const std::vector<int>& active_strains)
    {
        Matrix6Xd basis(DOF, active_dof(active_strains));
        StrainBasis::evaluate(active_strains, basis);
        return basis;
    }

    Vector6d make_twist(double seed)
    {
        Vector6d v;
        for(int i = 0; i < DOF; ++i)
            v(i) = 0.05*std::sin(seed + 0.9*i) + 0.03*std::cos(0.4*seed - 0.6*i);
        return v;
    }

    VectorXd make_vector(int dof, double seed)
    {
        VectorXd v(dof);
        for(int i = 0; i < dof; ++i)
            v(i) = 0.06*std::sin(seed + 0.8*i) - 0.04*std::cos(0.2*seed + 0.5*i);
        return v;
    }

    void time_full_kinematics_jacobians(const std::string& name, const Joint& joint,
                                     const VectorXd& q, const VectorXd& qd,
                                     const VectorXd& qdd)
    {
        constexpr int repeats = 200000;

        Matrix4d g;
        Vector6d eta;
        Vector6d etad;
        Matrix6Xd Z(DOF, joint.dof);
        Matrix6Xd Zd(DOF, joint.dof);
        Matrix6Xd Zdd(DOF, joint.dof);
        Matrix6Xd S(DOF, joint.dof);
        Matrix6Xd Sd(DOF, joint.dof);
        Matrix6Xd deta_dq(DOF, joint.dof);
        Matrix6Xd detad_dq(DOF, joint.dof);
        Vector6d Omega;
        Matrix6d T;
        Matrix6d ad_power[5];
        Vector4d f;
        double theta = 0.0;
        Matrix6d T_theta_coeff;

        for(int i = 0; i < 1000; ++i)
            joint.kinematics_jacobians(q, qd, qdd, g, eta, etad, Z, Zd, Zdd,
                                      S, Sd, deta_dq, detad_dq,
                                      Omega, T, ad_power, f, theta, T_theta_coeff);

        const auto start = std::chrono::steady_clock::now();
        for(int i = 0; i < repeats; ++i)
            joint.kinematics_jacobians(q, qd, qdd, g, eta, etad, Z, Zd, Zdd,
                                      S, Sd, deta_dq, detad_dq,
                                      Omega, T, ad_power, f, theta, T_theta_coeff);
        const auto end = std::chrono::steady_clock::now();

        const double total_us =
            std::chrono::duration<double, std::micro>(end - start).count();
        std::cout << "[time] " << name << " full kinematics_jacobians: "
                  << total_us/repeats << " us/call (" << repeats << " calls)\n";
    }
}

int main()
{
    const double h = 0.1;
    const std::vector<int> rigid_dof = {1, 1, 1, 1, 1, 1};
    const std::vector<int> active_strains = {1, 1, 1, 1, 1, 1};
    const std::vector<int> xi_order = {3, 3, 3, 3, 3, 3};
    const int rigid_n_q = active_dof(rigid_dof);
    const int soft_n_q = monomial_dof(active_strains, xi_order);

    const double scale = 10.0;
    const VectorXd q_rigid = scale * make_vector(rigid_n_q, 0.1);
    const VectorXd qd_rigid = make_vector(rigid_n_q, 1.1);
    const VectorXd qdd_rigid = make_vector(rigid_n_q, 2.1);
    const VectorXd q_soft = scale * make_vector(soft_n_q, 0.1);
    const VectorXd qd_soft = make_vector(soft_n_q, 1.1);
    const VectorXd qdd_soft = make_vector(soft_n_q, 2.1);

    const Matrix6Xd Phi = make_rigid_basis(rigid_dof);
    const Matrix6Xd Phi_Z1 = make_monomial_basis(active_strains, xi_order, 0.5 - std::sqrt(3.0)/6.0);
    const Matrix6Xd Phi_Z2 = make_monomial_basis(active_strains, xi_order, 0.5 + std::sqrt(3.0)/6.0);
    const Vector6d xi = make_twist(0.8);
    const Vector6d xi_Z1 = make_twist(1.8);
    const Vector6d xi_Z2 = make_twist(2.8);

    Joint rigid(true, Phi, rigid_n_q, xi);
    Joint z2(false, h, soft_n_q, Phi_Z1, xi_Z1);
    Joint z4(false, h, soft_n_q, Phi_Z1, Phi_Z2, xi_Z1, xi_Z2);

    int axis = 0;
    const std::vector<int> revolute = {0, 0, 1, 0, 0, 0};
    const Joint::EuclideanKind kind = Rod::classify_euclidean(revolute, axis);
    const Joint rev(true, make_rigid_basis(revolute), 1, Vector6d::Zero(), kind, axis);
    Joint rev_general = rev;
    rev_general.is_euclidean_ = false;
    const VectorXd q1 = scale * make_vector(1, 0.1), qd1 = make_vector(1, 1.1), qdd1 = make_vector(1, 2.1);

    time_full_kinematics_jacobians("revolute (general path)", rev_general, q1, qd1, qdd1);
    time_full_kinematics_jacobians("revolute (Euclidean path)", rev, q1, qd1, qdd1);
    time_full_kinematics_jacobians("rigid", rigid, q_rigid, qd_rigid, qdd_rigid);
    time_full_kinematics_jacobians("Z2", z2, q_soft, qd_soft, qdd_soft);
    time_full_kinematics_jacobians("Z4", z4, q_soft, qd_soft, qdd_soft);
    return 0;
}
