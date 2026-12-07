#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "demo_linkage.hpp"

#include <functional>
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
    constexpr double TOL = 1.0e-9;         // Exact/near-exact identities (eta==J*qd, tier separation, ...).
    constexpr double FINITE_DIFF_TOL = 1.0e-5;

    void require_near(const MatrixXd& actual, const MatrixXd& expected,
                     double tol, const std::string& message)
    {
        require(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
                message + " size mismatch");
        const double err = (actual - expected).cwiseAbs().maxCoeff();
        if(err > tol)
            throw std::runtime_error(message + " max error = " + std::to_string(err));
    }

    using Extractor = std::function<Vector6d(const LinkageData&, int)>;

    Vector6d extract_eta(const LinkageData& d, int j)  { return d.joints[j].global.eta; }
    Vector6d extract_etad(const LinkageData& d, int j) { return d.joints[j].global.etad; }

    // Central-difference Jacobian of extract(data, joint) wrt the n_dof
    // entries of data.q (perturb == false) or .qd (perturb ==
    // true), re-evaluated each time via inverse_dynamics_forward -- the
    // kinematics-only tier is all that's needed since only g/eta/etad
    // (not J/Jdot/R/A/Y) are read back out.
    MatrixXd finite_difference(const Linkage& model, const LinkageData& base,
                              int joint, bool wrt_qd, const Extractor& extract)
    {
        const double eps = 1.0e-6;
        const int n_dof = model.dof();
        MatrixXd jac = MatrixXd::Zero(6, n_dof);
        LinkageData plus(model);
        LinkageData minus(model);
        for(int k = 0; k < n_dof; ++k)
        {
            plus.q = base.q;
            minus.q = base.q;
            plus.qd = base.qd;
            minus.qd = base.qd;
            plus.qdd = base.qdd;
            minus.qdd = base.qdd;

            VectorXd& p = wrt_qd ? plus.qd : plus.q;
            VectorXd& m = wrt_qd ? minus.qd : minus.q;
            p(k) += eps;
            m(k) -= eps;

            inverse_dynamics_forward(model, plus);
            inverse_dynamics_forward(model, minus);
            jac.col(k) = (extract(plus, joint) - extract(minus, joint))/(2.0*eps);
        }
        return jac;
    }

    // R = d(eta)/dq, A = d(etad)/dq, J = d(eta)/dqd (exact -- eta is linear
    // in qd by construction, so this should match to near machine
    // precision, not just finite-difference tolerance), and
    // Y = d(etad)/dqd, all checked against finite difference at one joint.
    // Y = Jdot + R holds by definition, so Y is checked against finite differences.
    void check_joint_jacobians(const Linkage& model, const LinkageData& data, int joint)
    {
        const std::string tag = "joint " + std::to_string(joint);
        const auto& g = data.joints[joint].global;

        require_near(g.R, finite_difference(model, data, joint, false, extract_eta),
                    FINITE_DIFF_TOL, tag + " R");
        require_near(g.A, finite_difference(model, data, joint, false, extract_etad),
                    FINITE_DIFF_TOL, tag + " A");
        require_near(g.J, finite_difference(model, data, joint, true, extract_eta),
                    FINITE_DIFF_TOL, tag + " J (wrt qd)");

        const MatrixXd Y_formula = g.Jdot + g.R;
        require_near(g.Y, Y_formula, TOL, tag + " Y matches its own closed form");
        require_near(g.Y, finite_difference(model, data, joint, true, extract_etad),
                    FINITE_DIFF_TOL, tag + " Y (wrt qd)");
    }

    void check_correctness(const DemoLinkage& demo)
    {
        const Linkage& model = demo.S;
        LinkageData data(model);
        for(int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.02*(i + 1) - 0.05;
        for(int i = 0; i < data.qd.size(); ++i)
            data.qd(i) = 0.03*(i + 1);
        for(int i = 0; i < data.qdd.size(); ++i)
            data.qdd(i) = -0.01*(i + 1);

        inverse_dynamics_forward_jacobian(model, data);


        // Pose-only public forward kinematics must reproduce the global pose
        // propagated by the full ID forward pass at every significant joint.
        std::vector<Matrix4d> poses;
        forward_kinematics(model, data.q, poses);
        require(poses.size() == static_cast<std::size_t>(model.num_joints()),
                "forward_kinematics output size != model.num_joints()");
        for(int j = 0; j < model.num_joints(); ++j)
            require_near(poses[j], data.joints[j].global.g, TOL,
                        "forward_kinematics joint " + std::to_string(j));
        std::cout << "[ok] forward_kinematics returns the global SE(3) pose of every significant joint\n";

        // Position-only public geometric Jacobians must reproduce the J
        // propagated by the full ID Jacobian pass at every significant joint.
        std::vector<MatrixXd> geometric_jacobians;
        body_jacobian(model, data.q, geometric_jacobians);
        require(geometric_jacobians.size() ==
                    static_cast<std::size_t>(model.num_joints()),
                "body_jacobian output size != model.num_joints()");
        for(int j = 0; j < model.num_joints(); ++j)
        {
            require(geometric_jacobians[j].rows() == 6 &&
                        geometric_jacobians[j].cols() == model.dof(),
                    "body_jacobian joint " + std::to_string(j) +
                        " has incorrect dimensions");
            require_near(geometric_jacobians[j], data.joints[j].global.J, TOL,
                        "body_jacobian joint " + std::to_string(j));
        }
        std::cout << "[ok] body_jacobian returns a 6 x n_dof tip-frame Jacobian at every significant joint\n";

        std::vector<Matrix4d> dposes;
        std::vector<MatrixXd> differential_jacobians;
        std::vector<Vector6d> screw_velocities;
        std::vector<MatrixXd> geometric_jacobian_dots;
        forward_kinematics_with_jacobian(model, data.q,
                       dposes, differential_jacobians);
        body_velocity(model, data.q, data.qd,
                      screw_velocities);
        body_jacobian_dot(model, data.q, data.qd,
                             geometric_jacobian_dots);
        require(dposes.size() == static_cast<std::size_t>(model.num_joints()) &&
                    differential_jacobians.size() == dposes.size() &&
                    screw_velocities.size() == dposes.size() &&
                    geometric_jacobian_dots.size() == dposes.size(),
                "public differential-kinematics output size mismatch");
        for(int j = 0; j < model.num_joints(); ++j)
        {
            require_near(dposes[j], data.joints[j].global.g, TOL,
                        "forward_kinematics_with_jacobian g joint " + std::to_string(j));
            require_near(differential_jacobians[j], data.joints[j].global.J, TOL,
                        "forward_kinematics_with_jacobian J joint " + std::to_string(j));
            require_near(screw_velocities[j], data.joints[j].global.eta, TOL,
                        "body_velocity joint " + std::to_string(j));
            require_near(geometric_jacobian_dots[j], data.joints[j].global.Jdot, TOL,
                        "body_jacobian_dot joint " + std::to_string(j));
        }
        std::cout << "[ok] forward_kinematics_with_jacobian, body_velocity, and body_jacobian_dot match the full forward pass\n";

        // Jdot must be the actual time derivative of the body Jacobian, not
        // merely a matrix with the same contraction Jdot*qd.
        {
            constexpr double eps = 1.0e-6;
            std::vector<MatrixXd> J_plus, J_minus;
            body_jacobian(model, data.q + eps*data.qd, J_plus);
            body_jacobian(model, data.q - eps*data.qd, J_minus);
            for(int j = 0; j < model.num_joints(); ++j)
                require_near(geometric_jacobian_dots[j],
                            (J_plus[j] - J_minus[j])/(2.0*eps),
                            FINITE_DIFF_TOL,
                            "body_jacobian_dot finite difference joint " +
                                std::to_string(j));
        }
        std::cout << "[ok] body_jacobian_dot matches the finite-difference time derivative of J\n";

        std::vector<Vector6d> differentiated_eta;
        std::vector<MatrixXd> velocity_R;
        std::vector<MatrixXd> velocity_J;
        std::vector<Vector6d> screw_accelerations;
        std::vector<Vector6d> differentiated_etad;
        std::vector<MatrixXd> acceleration_A;
        std::vector<MatrixXd> acceleration_Y;
        std::vector<MatrixXd> acceleration_J;
        body_velocity_with_derivatives(model, data.q, data.qd,
                       differentiated_eta, velocity_R, velocity_J);
        body_acceleration(model, data.q, data.qd,
                          data.qdd, screw_accelerations);
        body_acceleration_with_derivatives(model, data.q, data.qd,
                           data.qdd, differentiated_etad,
                           acceleration_A, acceleration_Y, acceleration_J);
        for(int j = 0; j < model.num_joints(); ++j)
        {
            const auto& global = data.joints[j].global;
            require_near(differentiated_eta[j], global.eta, TOL,
                        "body_velocity_with_derivatives eta joint " + std::to_string(j));
            require_near(velocity_R[j], global.R, TOL,
                        "body_velocity_with_derivatives R joint " + std::to_string(j));
            require_near(velocity_J[j], global.J, TOL,
                        "body_velocity_with_derivatives J joint " + std::to_string(j));
            require_near(screw_accelerations[j], global.etad, TOL,
                        "body_acceleration joint " + std::to_string(j));
            require_near(differentiated_etad[j], global.etad, TOL,
                        "body_acceleration_with_derivatives etad joint " + std::to_string(j));
            require_near(acceleration_A[j], global.A, TOL,
                        "body_acceleration_with_derivatives A joint " + std::to_string(j));
            require_near(acceleration_Y[j], global.Y, TOL,
                        "body_acceleration_with_derivatives Y joint " + std::to_string(j));
            require_near(acceleration_J[j], global.J, TOL,
                        "body_acceleration_with_derivatives J joint " + std::to_string(j));
        }
        std::cout << "[ok] screw-velocity and screw-acceleration derivatives match R/J/A/Y\n";

        // Tier separation: inverse_dynamics_forward alone must reproduce the exact
        // same g/eta/etad, and must leave J/Jdot/R/A/Y untouched (zero, fresh
        // off resize()).
        {
            LinkageData kin(model);
            kin.q = data.q;
            kin.qd = data.qd;
            kin.qdd = data.qdd;
            inverse_dynamics_forward(model, kin);
            for(int j = 0; j < model.num_joints(); ++j)
            {
                const auto& gk = kin.joints[j].global;
                const auto& gj = data.joints[j].global;
                require_near(gk.g, gj.g, TOL, "joint " + std::to_string(j) + " g (kinematics tier)");
                require_near(gk.eta, gj.eta, TOL, "joint " + std::to_string(j) + " eta (kinematics tier)");
                require_near(gk.etad, gj.etad, TOL, "joint " + std::to_string(j) + " etad (kinematics tier)");
                require(gk.J.norm() == 0.0 && gk.Jdot.norm() == 0.0 &&
                        gk.R.norm() == 0.0 && gk.A.norm() == 0.0 && gk.Y.norm() == 0.0,
                        "inverse_dynamics_forward touched J/Jdot/R/A/Y at joint " + std::to_string(j));
            }
        }
        std::cout << "[ok] inverse_dynamics_forward matches g/eta/etad, leaves J/Jdot/R/A/Y untouched\n";

        // eta == J*qd, etad == J*qdd + Jdot*qd at every joint.
        for(int j = 0; j < model.num_joints(); ++j)
        {
            const auto& g = data.joints[j].global;
            require_near(g.J*data.qd, g.eta, TOL,
                        "joint " + std::to_string(j) + " eta == J*qd");
            require_near(g.J*data.qdd + g.Jdot*data.qd, g.etad, TOL,
                        "joint " + std::to_string(j) + " etad == J*qdd + Jdot*qd");
        }
        std::cout << "[ok] eta == J*qd and etad == J*qdd + Jdot*qd at every joint\n";

        // R/A/J/Y via finite difference: root, one hop, both rod
        // tips, and every internal Zanna sub-joint of the soft rods (the
        // deepest, most-coupled composition depth in the demo topology).
        std::vector<int> probe_joints = {0, 1};
        for(int j = model.rod_first_joint[demo.soft_body_rod]; j <= model.rod_last_joint[demo.soft_body_rod]; ++j)
            probe_joints.push_back(j);
        probe_joints.push_back(model.rod_last_joint[demo.branch_soft_rod]);
        for(int j : probe_joints)
            check_joint_jacobians(model, data, j);
        std::cout << "[ok] R/A/J/Y match finite difference at " << probe_joints.size()
                  << " probe joints (root, 1-hop, full soft-rod depth, branch tip)\n";

        // Repeated calls on the same LinkageData -- no stale-state leaks.
        {
            LinkageData repeat(model);
            repeat.q = data.q*1.7;
            repeat.qd = data.qd*0.8;
            repeat.qdd = data.qdd*1.3;
            inverse_dynamics_forward_jacobian(model, repeat);
            inverse_dynamics_forward_jacobian(model, repeat);
            for(int j = 0; j < model.num_joints(); ++j)
            {
                const auto& g = repeat.joints[j].global;
                require_near(g.J*repeat.qd, g.eta, TOL,
                            "joint " + std::to_string(j) + " repeated-call staleness");
            }
        }
        std::cout << "[ok] repeated calls don't accumulate stale state\n";
    }
}

int main()
{
    DemoLinkage demo = build_demo_linkage();
    demo.S.set_gravity_vector(Vector3d(0.5, -1.2, -9.81)); // non-axis-aligned

    check_correctness(demo);

    std::cout << "test_idforwardpass: all inverse_dynamics_forward/inverse_dynamics_forward_jacobian checks passed\n";
    return 0;
}
