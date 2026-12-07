// Frames by link name and at any abscissa (BodyFrame): poses against forward_kinematics,
// velocities and Jacobians against finite differences of the pose, on the branched
// rigid-soft manipulator.
#include "demo_linkage.hpp"
#include "sorosimpp/algorithms/kinematics/BodyFrame.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/math/LieBrary.hpp"

#include "check.hpp"
#include <iostream>

using namespace std;
using namespace Eigen;
using namespace sorosimpp;

namespace
{
    double error(const MatrixXd& a, const MatrixXd& b) { return (a - b).cwiseAbs().maxCoeff(); }

    Matrix4d pose_at(const Linkage& model, LinkageData& data, BodyFrame& f, const VectorXd& q)
    {
        data.q = q;
        forward_pose(model, data);
        return frame_pose(data, f);
    }

    // frame_jacobian and frame_velocity against central differences of the pose.
    void check_derivatives(const Linkage& model, LinkageData& data, BodyFrame f, const VectorXd& q,
                          const VectorXd& qd, const string& name)
    {
        const int n = model.dof();
        data.q = q;
        data.qd = qd;
        inverse_dynamics_forward_mass(model, data);
        Matrix6Xd J(6, n);
        frame_jacobian(data, f, J);
        const Vector6d eta = frame_velocity(data, f);
        require(error(eta, J * qd) < 1e-12, name + ": velocity is J qd");
        const double h = 1e-6;
        Matrix6Xd fd(6, n);
        for (int k = 0; k < n; ++k)
        {
            const VectorXd dq = h * VectorXd::Unit(n, k);
            const Matrix4d plus = pose_at(model, data, f, q + dq), minus = pose_at(model, data, f, q - dq);
            fd.col(k) = log_SE3(inverse_SE3(minus) * plus) / (2 * h);
        }
        const double err = error(J, fd);
        cout << name << ": Jacobian vs finite differences " << err << '\n';
        require(err < 1e-7, name + ": Jacobian");
    }
}

int main()
{
    try
    {
        DemoLinkage demo = build_demo_linkage();
        const Linkage& model = demo.S;
        LinkageData data(model);
        srand(11);
        const VectorXd q = 0.4 * VectorXd::Random(model.dof());
        const VectorXd qd = VectorXd::Random(model.dof());
        vector<Matrix4d> g;
        forward_kinematics(model, q, g);

        // Rigid link: its joint's pose times its offset.
        BodyFrame rigid = demo.robot.frame(model, "rigid_link");
        const Matrix4d expected = g[model.rod_last_joint[demo.robot.link_rods.at("rigid_link")]]
                                  * demo.robot.link_offsets.at("rigid_link");
        require(error(pose_at(model, data, rigid, q), expected) < 1e-12, "rigid link pose");
        check_derivatives(model, data, rigid, q, qd, "rigid_link");

        // Soft link: at an integration point, the joint's own pose; in between, a section
        // of the same rod; X = 0 is the link's base frame.
        for (const auto& [name, rod_index] : {pair{string("soft_body"), demo.soft_body_rod},
                                             pair{string("branch"), demo.branch_soft_rod}})
        {
            const Rod& rod = model.rods[rod_index].rod;
            const VectorXd& Xs = rod.integration_points();
            for (int k = 1; k < Xs.size(); ++k)
            {
                BodyFrame f = demo.robot.frame(model, name, Xs(k) * rod.length());
                require(!f.has_segment && error(pose_at(model, data, f, q), g[model.rod_first_joint[rod_index] + k - 1]) < 1e-12,
                        name + ": pose at an integration point");
            }
            BodyFrame base = demo.robot.frame(model, name);
            BodyFrame zero = demo.robot.frame(model, name, 0.0);
            require(error(pose_at(model, data, base, q), pose_at(model, data, zero, q)) < 1e-12, name + ": base frame");
            // Continuous at an integration point from below.
            BodyFrame below = demo.robot.frame(model, name, (Xs(2) - 1e-7) * rod.length());
            require(error(pose_at(model, data, below, q), g[model.rod_first_joint[rod_index] + 1]) < 1e-6,
                    name + ": continuous between integration points");
            check_derivatives(model, data, base, q, qd, name + " base");
            check_derivatives(model, data, demo.robot.frame(model, name, 0.5 * Xs(1) * rod.length()), q, qd, name + " first cell");
            check_derivatives(model, data, demo.robot.frame(model, name, 0.37 * rod.length()), q, qd, name + " X = 0.37 L");
            check_derivatives(model, data, demo.robot.frame(model, name, rod.length()), q, qd, name + " tip");
        }

#ifdef EIGEN_RUNTIME_NO_MALLOC
        BodyFrame f = demo.robot.frame(model, "branch", 0.37 * model.rods[demo.branch_soft_rod].rod.length());
        Matrix6Xd J(6, model.dof());
        Eigen::internal::set_is_malloc_allowed(false);
        frame_pose(data, f);
        frame_velocity(data, f);
        frame_jacobian(data, f, J);
        Eigen::internal::set_is_malloc_allowed(true);
#endif

        for (const auto& bad : {pair{string("nothing"), 0.0}, pair{string("branch"), 1.0e3}})
        {
            bool threw = false;
            try { demo.robot.frame(model, bad.first, bad.second); }
            catch (const std::exception&) { threw = true; }
            require(threw, "unknown link or X out of range accepted");
        }
        cout << "[ok] Body frames by link name and abscissa\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
