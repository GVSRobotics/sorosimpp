#include "sorosimpp/robot/Joint.hpp"
#include "sorosimpp/robot/Rod.hpp"
#include "sorosimpp/math/StrainBasis.hpp"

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
    constexpr double FINITE_DIFF_TOL = 1.0e-5;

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

    VectorXd generalized_force(const Joint& joint, const VectorXd& q, const Vector6d& F_C)
    {
        Matrix4d g;
        Matrix6Xd Z(DOF, joint.dof);
        Matrix6Xd S(DOF, joint.dof);
        joint.kinematics_jacobians(q, g, Z, S);
        return S.transpose()*F_C;
    }

    MatrixXd finite_difference_generalized_force_jacobian(const Joint& joint,
                                                      const VectorXd& q,
                                                      const Vector6d& F_C)
    {
        const double eps = 1.0e-6;
        MatrixXd jac(joint.dof, joint.dof);
        for(int i = 0; i < joint.dof; ++i)
        {
            VectorXd qp = q;
            VectorXd qm = q;
            qp(i) += eps;
            qm(i) -= eps;
            jac.col(i) = (generalized_force(joint, qp, F_C) -
                          generalized_force(joint, qm, F_C))/(2.0*eps);
        }
        return jac;
    }

    Matrix6Xd finite_difference_eta_jacobian(const Joint& joint,
                                          const VectorXd& q,
                                          const VectorXd& qd)
    {
        const double eps = 1.0e-6;
        Matrix6Xd jac(DOF, joint.dof);
        for(int i = 0; i < joint.dof; ++i)
        {
            VectorXd qp = q;
            VectorXd qm = q;
            qp(i) += eps;
            qm(i) -= eps;

            Matrix4d gp;
            Matrix4d gm;
            Vector6d etap;
            Vector6d etam;
            joint.kinematics(qp, qd, gp, etap);
            joint.kinematics(qm, qd, gm, etam);
            jac.col(i) = (etap - etam)/(2.0*eps);
        }
        return jac;
    }

    Matrix6Xd finite_difference_etad_jacobian(const Joint& joint,
                                           const VectorXd& q,
                                           const VectorXd& qd,
                                           const VectorXd& qdd)
    {
        const double eps = 1.0e-6;
        Matrix6Xd jac(DOF, joint.dof);
        for(int i = 0; i < joint.dof; ++i)
        {
            VectorXd qp = q;
            VectorXd qm = q;
            qp(i) += eps;
            qm(i) -= eps;

            Matrix4d gp;
            Matrix4d gm;
            Vector6d etap;
            Vector6d etam;
            Vector6d etadp;
            Vector6d etadm;
            joint.kinematics(qp, qd, qdd, gp, etap, etadp);
            joint.kinematics(qm, qd, qdd, gm, etam, etadm);
            jac.col(i) = (etadp - etadm)/(2.0*eps);
        }
        return jac;
    }

    void check_constructors_and_fields()
    {
        Joint empty;
        require(!empty.is_rigid, "default joint is_rigid");
        require(empty.dof == 0, "default joint dof");
        require(empty.zanna_order == 0, "default joint zanna_order");
        require(empty.Phi.rows() == DOF && empty.Phi.cols() == 0, "default Phi size");

        const double h = 0.37;
        const std::vector<int> rigid_dof = {1, 0, 1, 0, 1, 1};
        const std::vector<int> active_strains = {1, 1, 0, 1, 0, 1};
        const std::vector<int> xi_order = {1, 0, 2, 0, 0, 1};
        const int rigid_n_q = active_dof(rigid_dof);
        const int soft_n_q = monomial_dof(active_strains, xi_order);
        const Matrix6Xd Phi = make_rigid_basis(rigid_dof);
        const Matrix6Xd Phi_Z1 = make_monomial_basis(active_strains, xi_order, 0.5 - std::sqrt(3.0)/6.0);
        const Matrix6Xd Phi_Z2 = make_monomial_basis(active_strains, xi_order, 0.5 + std::sqrt(3.0)/6.0);
        const Vector6d xi = make_twist(0.4);
        const Vector6d xi2 = make_twist(1.2);

        Joint rigid(true, Phi, rigid_n_q, xi);
        require(rigid.is_rigid, "rigid is_rigid");
        require(rigid.dof == rigid_n_q, "rigid dof");
        require(rigid.zanna_order == 0, "rigid zanna_order");
        require(rigid.Delta_X == 1.0 && rigid.half_Delta_X == 0.5, "rigid length");
        require_near(rigid.Phi, Phi, TOL, "rigid Phi");
        require_near(rigid.xi_star, xi, TOL, "rigid xi_star");

        Joint z2(false, h, soft_n_q, Phi_Z1, xi);
        require(!z2.is_rigid, "Z2 is_rigid");
        require(z2.dof == soft_n_q, "Z2 dof");
        require(z2.zanna_order == 2, "Z2 order");
        require_near(z2.Phi_Z, Phi_Z1, TOL, "Z2 Phi_Z");
        require_near(z2.xi_star_Z, xi, TOL, "Z2 xi_star_Z");

        Joint z4(false, h, soft_n_q, Phi_Z1, Phi_Z2, xi, xi2);
        require(!z4.is_rigid, "Z4 is_rigid");
        require(z4.dof == soft_n_q, "Z4 dof");
        require(z4.zanna_order == 4, "Z4 order");
        require_near(z4.Phi_Z1, Phi_Z1, TOL, "Z4 Phi_Z1");
        require_near(z4.Phi_Z2, Phi_Z2, TOL, "Z4 Phi_Z2");

        z4.set_length(0.5);
        require_near(Vector3d(z4.Delta_X, z4.half_Delta_X, z4.zanna_coeff),
                    Vector3d(0.5, 0.25, std::sqrt(3.0)/12.0*0.25),
                    TOL, "set_length");
    }

    void check_kinematics_consistency(const Joint& joint,
                                    const VectorXd& q,
                                    const VectorXd& qd,
                                    const VectorXd& qdd)
    {
        Matrix4d g_full;
        Vector6d eta_full;
        Vector6d etad_full;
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
        joint.kinematics_jacobians(q, qd, qdd, g_full, eta_full, etad_full,
                                  Z, Zd, Zdd, S, Sd, deta_dq, detad_dq,
                                  Omega, T, ad_power, f, theta, T_theta_coeff);

        require_near(eta_full, S*qd, TOL, "eta = S*qd");
        require_near(etad_full, S*qdd + Sd*qd, TOL, "etad = S*qdd + Sd*qd");
        if(!joint.is_euclidean_) // Euclidean joints do not fill T (S = Z = Phi)
            require_near(S, T*Z, TOL, "S = T*Z");
        require(Omega.size() == DOF, "Omega size");
        require(T.rows() == DOF && T.cols() == DOF, "T size");

        Matrix4d g_full_short;
        Vector6d eta_full_short;
        Vector6d etad_full_short;
        Matrix6Xd Z_short(DOF, joint.dof);
        Matrix6Xd Zd_short(DOF, joint.dof);
        Matrix6Xd Zdd_short(DOF, joint.dof);
        Matrix6Xd S_short(DOF, joint.dof);
        Matrix6Xd Sd_short(DOF, joint.dof);
        Matrix6Xd deta_short(DOF, joint.dof);
        Matrix6Xd detad_short(DOF, joint.dof);
        joint.kinematics_jacobians(q, qd, qdd, g_full_short, eta_full_short, etad_full_short,
                                  Z_short, Zd_short, Zdd_short, S_short, Sd_short,
                                  deta_short, detad_short);
        require_near(g_full_short, g_full, TOL, "short full jac g");
        require_near(eta_full_short, eta_full, TOL, "short full jac eta");
        require_near(etad_full_short, etad_full, TOL, "short full jac etad");
        require_near(S_short, S, TOL, "short full jac S");

        Matrix4d g_pose;
        joint.kinematics(q, g_pose);
        require_near(g_pose, g_full, TOL, "pose-only overload");

        Matrix4d g_vel;
        Vector6d eta;
        joint.kinematics(q, qd, g_vel, eta);
        require_near(g_vel, g_full, TOL, "pose+eta g");
        require_near(eta, eta_full, TOL, "pose+eta eta");

        Matrix4d g_bias;
        Vector6d eta_bias;
        Vector6d etad_bias;
        joint.kinematics(q, qd, g_bias, eta_bias, etad_bias);
        require_near(g_bias, g_full, TOL, "bias overload g");
        require_near(eta_bias, eta_full, TOL, "bias overload eta");

        Matrix4d g_qdd0;
        Vector6d eta_qdd0;
        Vector6d etad_qdd0;
        joint.kinematics(q, qd, VectorXd::Zero(joint.dof), g_qdd0,
                         eta_qdd0, etad_qdd0);
        require_near(etad_bias, etad_qdd0, TOL, "etad_bias equals etad with qdd=0");

        Matrix4d g_subspace;
        Vector6d eta_subspace;
        Vector6d etad_subspace;
        Matrix6Xd Z_subspace(DOF, joint.dof);
        Matrix6Xd S_subspace(DOF, joint.dof);
        joint.kinematics_subspace(q, qd, qdd, g_subspace, eta_subspace,
                                  etad_subspace, Z_subspace, S_subspace);
        require_near(g_subspace, g_full, TOL, "subspace g");
        require_near(eta_subspace, eta_full, TOL, "subspace eta");
        require_near(etad_subspace, etad_full, TOL, "subspace etad");
        require_near(Z_subspace, Z, TOL, "subspace Z");
        require_near(S_subspace, S, TOL, "subspace S");

        Matrix4d g_subspace_bias;
        Vector6d eta_subspace_bias;
        Vector6d etad_subspace_bias;
        Matrix6Xd Z_subspace_bias(DOF, joint.dof);
        Matrix6Xd S_subspace_bias(DOF, joint.dof);
        joint.kinematics_subspace(q, qd, g_subspace_bias, eta_subspace_bias,
                                  etad_subspace_bias, Z_subspace_bias,
                                  S_subspace_bias);
        require_near(g_subspace_bias, g_full, TOL, "subspace bias g");
        require_near(eta_subspace_bias, eta_full, TOL, "subspace bias eta");
        require_near(etad_subspace_bias, etad_qdd0, TOL, "subspace etad_bias");
        require_near(Z_subspace_bias, Z, TOL, "subspace bias Z");
        require_near(S_subspace_bias, S, TOL, "subspace bias S");

        Matrix4d g_pose_s;
        Matrix6Xd Z_pose(DOF, joint.dof);
        Matrix6Xd S_pose(DOF, joint.dof);
        joint.kinematics_jacobians(q, g_pose_s, Z_pose, S_pose);
        require_near(g_pose_s, g_full, TOL, "jac pose g");
        require_near(Z_pose, Z, TOL, "jac pose Z");
        require_near(S_pose, S, TOL, "jac pose S");

        Matrix4d g_jac_vel;
        Vector6d eta_jac_vel;
        Matrix6Xd Z_jac_vel(DOF, joint.dof);
        Matrix6Xd Zd_jac_vel(DOF, joint.dof);
        Matrix6Xd S_jac_vel(DOF, joint.dof);
        Matrix6Xd deta_jac_vel(DOF, joint.dof);
        joint.kinematics_jacobians(q, qd, g_jac_vel, eta_jac_vel, Z_jac_vel,
                                  Zd_jac_vel, S_jac_vel, deta_jac_vel);
        require_near(g_jac_vel, g_full, TOL, "jac no-qdd g");
        require_near(eta_jac_vel, eta_full, TOL, "jac no-qdd eta");
        require_near(Z_jac_vel, Z, TOL, "jac no-qdd Z");
        require_near(Zd_jac_vel, Zd, TOL, "jac no-qdd Zd");
        require_near(S_jac_vel, S, TOL, "jac no-qdd S");
        require_near(deta_jac_vel, deta_dq, TOL, "jac no-qdd deta_dq");

        Matrix4d g_bias_jac;
        Vector6d eta_bias_jac;
        Vector6d etad_bias_jac;
        Matrix6Xd Z_bias_jac(DOF, joint.dof);
        Matrix6Xd Zd_bias_jac(DOF, joint.dof);
        Matrix6Xd S_bias_jac(DOF, joint.dof);
        Matrix6Xd Sd_bias_jac(DOF, joint.dof);
        Matrix6Xd deta_bias_jac(DOF, joint.dof);
        Matrix6Xd detad_bias_jac(DOF, joint.dof);
        joint.kinematics_jacobians(q, qd, g_bias_jac, eta_bias_jac, etad_bias_jac,
                                  Z_bias_jac, Zd_bias_jac, S_bias_jac, Sd_bias_jac,
                                  deta_bias_jac, detad_bias_jac);
        require_near(g_bias_jac, g_full, TOL, "jac bias g");
        require_near(eta_bias_jac, eta_full, TOL, "jac bias eta");
        require_near(etad_bias_jac, etad_qdd0, TOL, "jac bias etadot_bias");
        require_near(Z_bias_jac, Z, TOL, "jac bias Z");
        require_near(Zd_bias_jac, Zd, TOL, "jac bias Zd");
        require_near(S_bias_jac, S, TOL, "jac bias S");
        require_near(Sd_bias_jac, Sd, TOL, "jac bias Sdot");
        require_near(deta_bias_jac, deta_dq, TOL, "jac bias deta_dq");
        require_near(detad_bias_jac,
                    finite_difference_etad_jacobian(joint, q, qd, VectorXd::Zero(joint.dof)),
                    FINITE_DIFF_TOL, "jac bias detadot_bias_dq finite difference");

        require_near(deta_dq, finite_difference_eta_jacobian(joint, q, qd),
                    FINITE_DIFF_TOL, "deta_dq finite difference");
        require_near(detad_dq, finite_difference_etad_jacobian(joint, q, qd, qdd),
                    FINITE_DIFF_TOL, "detad_dq finite difference");
    }

    void check_generalized_force_jacobian(const Joint& joint, const VectorXd& q)
    {
        const Vector6d F_C = make_twist(2.3);

        Matrix4d g;
        Matrix6Xd Z(DOF, joint.dof);
        Matrix6Xd S(DOF, joint.dof);
        Vector6d Omega;
        Matrix6d T;
        Matrix6d ad_power[5];
        Vector4d f;
        double theta = 0.0;
        Matrix6d T_theta_coeff;
        joint.kinematics_jacobians(q, g, Z, S, Omega, T, ad_power, f, theta, T_theta_coeff);

        MatrixXd analytical(joint.dof, joint.dof);
        Matrix6Xd scratch(6, joint.dof);
        joint.generalized_force_jacobian(F_C, Omega, T, ad_power, f, theta, T_theta_coeff, Z, analytical, scratch);

        const MatrixXd numerical = finite_difference_generalized_force_jacobian(joint, q, F_C);
        require_near(analytical, numerical, FINITE_DIFF_TOL, "generalized_force_jacobian finite difference");
    }

    // Euclidean fast path vs the general SE(3) path on the same joint
    // (is_euclidean_ forced off on a copy): every output must agree.
    void check_euclidean_matches_general(const Joint& joint, const VectorXd& q,
                                      const VectorXd& qd, const VectorXd& qdd)
    {
        require(joint.is_euclidean_, "expected a Euclidean joint");
        Joint general = joint;
        general.is_euclidean_ = false;
        const double tol = 1e-12;
        const int n = joint.dof;

        struct Out
        {
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW
            Matrix4d g; Vector6d eta, etad, eta_s, etad_s, etad_bias;
            Matrix6Xd Z, Zd, Zdd, S, Sd, deta_dq, detad_dq, Z_s, S_s;
            MatrixXd dSTFC_dq;
        };
        auto run = [&](const Joint& j, Out& o) {
            for(Matrix6Xd* m : {&o.Z, &o.Zd, &o.Zdd, &o.S, &o.Sd, &o.deta_dq, &o.detad_dq, &o.Z_s, &o.S_s})
                m->setConstant(DOF, n, 7.0); // stale values must be overwritten
            Vector6d Omega; Matrix6d T, T_theta_coeff; Matrix6d ad_power[5]; Vector4d f; double theta = 0.0;
            j.kinematics_jacobians(q, qd, qdd, o.g, o.eta, o.etad, o.Z, o.Zd, o.Zdd, o.S, o.Sd,
                                  o.deta_dq, o.detad_dq, Omega, T, ad_power, f, theta, T_theta_coeff);
            const Vector6d F_C = make_twist(2.3);
            o.dSTFC_dq.setConstant(n, n, 7.0);
            Matrix6Xd scratch(6, n);
            j.generalized_force_jacobian(F_C, Omega, T, ad_power, f, theta, T_theta_coeff, o.Z, o.dSTFC_dq, scratch);
            Matrix4d g2;
            j.kinematics_subspace(q, qd, qdd, g2, o.eta_s, o.etad_s, o.Z_s, o.S_s);
            Vector6d eta_b;
            j.kinematics(q, qd, g2, eta_b, o.etad_bias);
        };
        Out fast, gen;
        run(joint, fast);
        run(general, gen);

        require_near(fast.g, gen.g, tol, "Euclidean g");
        require_near(fast.eta, gen.eta, tol, "Euclidean eta");
        require_near(fast.etad, gen.etad, tol, "Euclidean etad");
        require_near(fast.Z, gen.Z, tol, "Euclidean Z");
        require_near(fast.Zd, gen.Zd, tol, "Euclidean Zd");
        require_near(fast.Zdd, gen.Zdd, tol, "Euclidean Zdd");
        require_near(fast.S, gen.S, tol, "Euclidean S");
        require_near(fast.Sd, gen.Sd, tol, "Euclidean Sd");
        require_near(fast.deta_dq, gen.deta_dq, tol, "Euclidean deta_dq");
        require_near(fast.detad_dq, gen.detad_dq, tol, "Euclidean detad_dq");
        require_near(fast.dSTFC_dq, gen.dSTFC_dq, tol, "Euclidean d(S^T F_C)/dq");
        require_near(fast.eta_s, gen.eta_s, tol, "Euclidean Kinematics_Subspace eta");
        require_near(fast.etad_s, gen.etad_s, tol, "Euclidean Kinematics_Subspace etad");
        require_near(fast.S_s, gen.S_s, tol, "Euclidean Kinematics_Subspace S");
        require_near(fast.etad_bias, gen.etad_bias, tol, "Euclidean etad_bias");
        require_near(fast.S, joint.Phi, 0.0, "Euclidean S == Phi");
    }

}

int main()
try
{
    check_constructors_and_fields();
    std::cout << "[ok] constructors, fields, set_length\n";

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

    check_kinematics_consistency(rigid, q_rigid, qd_rigid, qdd_rigid);
    std::cout << "[ok] rigid kinematics overloads and kinematic Jacobian finite differences\n";
    check_kinematics_consistency(z2, q_soft, qd_soft, qdd_soft);
    std::cout << "[ok] Z2 kinematics overloads and kinematic Jacobian finite differences\n";
    check_kinematics_consistency(z4, q_soft, qd_soft, qdd_soft);
    std::cout << "[ok] Z4 kinematics overloads and kinematic Jacobian finite differences\n";

    check_generalized_force_jacobian(rigid, q_rigid);
    std::cout << "[ok] rigid generalized_force_jacobian finite difference\n";
    check_generalized_force_jacobian(z2, q_soft);
    std::cout << "[ok] Z2 generalized_force_jacobian finite difference\n";
    check_generalized_force_jacobian(z4, q_soft);
    std::cout << "[ok] Z4 generalized_force_jacobian finite difference\n";

    // Euclidean rigid joints: Rod::classify_euclidean decides from
    // active_strains = [rot | trans] and passes the kind to the Joint.
    require(!rigid.is_euclidean_, "rigid joint built with the default kind takes the general path");
    require(!z2.is_euclidean_ && !z4.is_euclidean_, "soft joints must not be Euclidean");
    {
        using Kind = Joint::EuclideanKind;
        const Vector6d zero = Vector6d::Zero();
        auto make = [&](const std::vector<int>& b, const Vector6d& xi_star) {
            int axis;
            const Kind kind = Rod::classify_euclidean(b, axis);
            return Joint(true, make_rigid_basis(b), active_dof(b), xi_star, kind, axis);
        };
        require(make({1, 1, 1, 1, 1, 1}, zero).euclidean_kind == Kind::None, "free joint is not Euclidean");
        require(make({1, 1, 1, 0, 0, 0}, zero).euclidean_kind == Kind::None, "spherical joint is not Euclidean");
        require(make({0, 0, 1, 1, 0, 0}, zero).euclidean_kind == Kind::None, "revolute z + slide x is not Euclidean");
        require(make({0, 0, 0, 0, 0, 0}, zero).euclidean_kind == Kind::Translation, "fixed joint kind");
        require(make({0, 0, 0, 1, 1, 1}, zero).euclidean_kind == Kind::Translation, "prismatic kind");
        const Joint cyl = make({1, 0, 0, 1, 0, 0}, zero);
        require(cyl.euclidean_kind == Kind::Axis && cyl.euclidean_axis == 0, "cylindrical x kind");

        const std::vector<std::pair<std::string, std::vector<int>>> cases = {
            {"revolute x", {1, 0, 0, 0, 0, 0}},
            {"revolute y", {0, 1, 0, 0, 0, 0}},
            {"revolute z", {0, 0, 1, 0, 0, 0}},
            {"prismatic y", {0, 0, 0, 0, 1, 0}},
            {"prismatic xyz", {0, 0, 0, 1, 1, 1}},
            {"cylindrical x", {1, 0, 0, 1, 0, 0}},
            {"cylindrical z", {0, 0, 1, 0, 0, 1}}};
        for(const auto& c : cases)
        {
            const int n_q = active_dof(c.second);
            const Joint euclid = make(c.second, zero);
            const VectorXd qe = scale * make_vector(n_q, 0.1);
            const VectorXd qde = make_vector(n_q, 1.1);
            const VectorXd qdde = make_vector(n_q, 2.1);
            check_euclidean_matches_general(euclid, qe, qde, qdde);
            check_kinematics_consistency(euclid, qe, qde, qdde);
            check_generalized_force_jacobian(euclid, qe);
            std::cout << "[ok] Euclidean " << c.first << ": fast path == general path, finite differences\n";
        }
        // xi_star = Phi*q_star (same axis as the joint)
        Vector6d xi_axis = Vector6d::Zero();
        xi_axis(2) = 0.3;
        xi_axis(5) = -0.1;
        const Joint cyl_offset = make({0, 0, 1, 0, 0, 1}, xi_axis);
        check_euclidean_matches_general(cyl_offset, scale * make_vector(2, 0.1), make_vector(2, 1.1), make_vector(2, 2.1));
        std::cout << "[ok] Euclidean cylindrical with xi_star = Phi*q_star\n";
    }

    std::cout << "test_joints: all Joint property and method checks passed\n";
    return 0;
}
catch(const std::exception& e)
{
    std::cerr << "test_joints FAILED: " << e.what() << std::endl;
    return 1;
}
