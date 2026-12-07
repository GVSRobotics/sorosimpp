// Applied point wrenches (Linkage::PointWrench): a follower and a global wrench at different joints with offset
// frames, on the branched rigid-soft demo linkage. Checks the generalized
// force against an independent -J_o' F_o, dID_dq against finite differences,
// the ID+M tier, and the equilibrium residual Jacobian.
#include "demo_linkage.hpp"
#include "sorosimpp/algorithms/mechanics/PointWrench.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/math/LieBrary.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include "check.hpp"

using namespace std;

using namespace sorosimpp;
using namespace Eigen;

namespace
{

    double rel_error(const MatrixXd& a, const MatrixXd& b)
    {
        return (a - b).cwiseAbs().maxCoeff() / std::max(1.0, b.cwiseAbs().maxCoeff());
    }

    VectorXd id_value(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward(model, data);
        compute_point_wrenches(model, data, false);
        inverse_dynamics_backward(model, data);
        return data.ID;
    }
}

int main()
{
    try
    {
        DemoLinkage demo = build_demo_linkage();
        Linkage& model = demo.S;

        // Follower wrench at the soft body's tip, offset and rotated; global
        // wrench at an interior joint of the branch rod, offset.
        const int joint_local = model.rod_last_joint[demo.soft_body_rod];
        const int joint_global = model.rod_last_joint[demo.branch_soft_rod] - 1;
        const Matrix4d off_local = exp_SE3((Vector6d() << 0.3, -0.2, 0.5, 0.02, 0.01, -0.03).finished());
        const Matrix4d off_global = exp_SE3((Vector6d() << -0.4, 0.1, 0.2, -0.01, 0.04, 0.02).finished());
        const Vector6d w_local = (Vector6d() << 0.05, -0.02, 0.03, 1.5, -0.7, 2.0).finished();
        const Vector6d w_global = (Vector6d() << -0.04, 0.06, 0.01, -0.3, 0.9, -1.2).finished();
        model.add_point_wrench(joint_local, off_local, w_local, /*is_local_wrench=*/true);
        model.add_point_wrench(joint_global, off_global, w_global, /*is_local_wrench=*/false);

        LinkageData data(model);
        require(data.point_wrench_values.size() == 12 && data.point_wrench_values.head<6>() == w_local,
                "point_wrench_values not initialized from PointWrench::wrench");
        std::srand(3);
        const int n = model.dof();
        data.q = 0.4 * VectorXd::Random(n);
        data.qd = VectorXd::Random(n);
        data.qdd = VectorXd::Random(n);
        data.u = VectorXd::Random(model.num_actuators());

        // ---- value: ID(F) - ID(0) == -sum J_o' F_o (independent of the pass)
        const VectorXd ID_with = id_value(model, data);
        inverse_dynamics_forward_jacobian(model, data); // for global.J
        VectorXd expected = VectorXd::Zero(n);
        for (int i = 0; i < 2; ++i)
        {
            const auto& pw = model.point_wrenches[i];
            const auto& global = data.joints[pw.joint].global;
            const MatrixXd J_o = Adjoint_SE3(inverse_SE3(pw.g_offset)) * global.J; // body Jacobian of the wrench frame
            Vector6d F_o = data.point_wrench_values.segment<6>(6 * i);
            if (!pw.is_local_wrench)
            {
                const Matrix3d R_o = (global.g * pw.g_offset).topLeftCorner<3, 3>();
                F_o << R_o.transpose() * F_o.head<3>(), R_o.transpose() * F_o.tail<3>();
            }
            expected -= J_o.transpose() * F_o;
        }
        const VectorXd saved = data.point_wrench_values;
        data.point_wrench_values.setZero();
        const VectorXd ID_without = id_value(model, data);
        data.point_wrench_values = saved;
        const double value_err = rel_error(ID_with - ID_without, expected);
        std::cout << "ID(F) - ID(0) vs -J_o' F_o: rel error = " << value_err << '\n';
        require(value_err < 1e-12, "Point-wrench generalized force differs from -J_o' F_o");

        // ---- ID+M tier gives the same ID
        inverse_dynamics_forward_mass(model, data);
        compute_point_wrenches(model, data, false);
        inverse_dynamics_backward_mass(model, data);
        require(rel_error(data.ID, ID_with) < 1e-12, "ID+M tier ignores point wrenches");

        // ---- dID_dq vs central finite differences
        inverse_dynamics_forward_jacobian(model, data);
        compute_point_wrenches(model, data, true);
        inverse_dynamics_backward_jacobian(model, data);
        const MatrixXd dID_dq = data.dID_dq;
#ifdef EIGEN_RUNTIME_NO_MALLOC
        // Point wrenches through every ID tier must not allocate once sized.
        Eigen::internal::set_is_malloc_allowed(false);
        for (int repeat = 0; repeat < 3; ++repeat)
        {
            inverse_dynamics_forward(model, data);         compute_point_wrenches(model, data, false); inverse_dynamics_backward(model, data);
            inverse_dynamics_forward_mass(model, data);     compute_point_wrenches(model, data, false); inverse_dynamics_backward_mass(model, data);
            inverse_dynamics_forward_jacobian(model, data); compute_point_wrenches(model, data, true);  inverse_dynamics_backward_jacobian(model, data);
        }
        Eigen::internal::set_is_malloc_allowed(true);
        std::cout << "[ok] Point wrenches through the ID / ID+M / Jacobian tiers are malloc-free\n";
#endif
        require(rel_error(data.ID, ID_with) < 1e-12, "Jacobian tier ID differs");
        const double h = 1e-6;
        MatrixXd fd(n, n);
        const VectorXd q0 = data.q;
        for (int k = 0; k < n; ++k)
        {
            data.q = q0; data.q(k) += h;
            const VectorXd plus = id_value(model, data);
            data.q = q0; data.q(k) -= h;
            fd.col(k) = (plus - id_value(model, data)) / (2 * h);
        }
        data.q = q0;
        const double jac_err = rel_error(dID_dq, fd);
        std::cout << "dID_dq vs finite differences: rel error = " << jac_err << '\n';
        require(jac_err < 1e-6, "Point-wrench dID_dq differs from finite differences");

        // ---- equilibrium residual includes them, with a consistent Jacobian
        EquilibriumWorkspace ws(model);
        compute_equilibrium_residual_jacobians(model, data, ws);
        const MatrixXd dR_dq = ws.dR_dq;
        MatrixXd fd_R(ws.R.size(), n);
        for (int k = 0; k < n; ++k)
        {
            data.q = q0; data.q(k) += h;
            compute_equilibrium_residual(model, data, ws);
            const VectorXd plus = ws.R;
            data.q = q0; data.q(k) -= h;
            compute_equilibrium_residual(model, data, ws);
            fd_R.col(k) = (plus - ws.R) / (2 * h);
        }
        data.q = q0;
        const double eq_err = rel_error(dR_dq, fd_R);
        std::cout << "equilibrium dR_dq vs finite differences: rel error = " << eq_err << '\n';
        require(eq_err < 1e-6, "Equilibrium point-wrench Jacobian differs from finite differences");

        std::cout << "[ok] Point wrenches: follower + global, offset frames, ID / ID+M / Jacobian / equilibrium\n";

        // ---- external wrench (set at run time, world axes), on a joint of its own:
        // value against a PointWrench with the same frame, dID_dq against FD.
        for (int joint : {model.rod_last_joint[demo.branch_soft_rod], joint_global})
        {
            DemoLinkage twin = build_demo_linkage(); // the same wrench declared at assembly
            twin.S.add_point_wrench(joint, off_local, w_global, false);
            LinkageData ref(twin.S);
            data.point_wrench_values.setZero();
            ref.q = data.q; ref.qd = data.qd; ref.qdd = data.qdd; ref.u = data.u;
            data.set_external_wrench(model, joint, off_local, w_global);
            const VectorXd ext = id_value(model, data);
            require(rel_error(ext, id_value(twin.S, ref)) < 1e-12, "External wrench differs from a point wrench");
            inverse_dynamics_forward_mass(model, data);
            compute_point_wrenches(model, data, false);
            inverse_dynamics_backward_mass(model, data);
            require(rel_error(data.ID, ext) < 1e-12, "ID+M tier ignores the external wrench");
            inverse_dynamics_forward_jacobian(model, data);
            compute_point_wrenches(model, data, true);
            inverse_dynamics_backward_jacobian(model, data);
            const MatrixXd dID = data.dID_dq;
            for (int k = 0; k < n; ++k)
            {
                data.q = q0; data.q(k) += h;
                const VectorXd plus = id_value(model, data);
                data.q = q0; data.q(k) -= h;
                fd.col(k) = (plus - id_value(model, data)) / (2 * h);
            }
            data.q = q0;
            require(rel_error(dID, fd) < 1e-6, "External-wrench dID_dq differs from finite differences");
#ifdef EIGEN_RUNTIME_NO_MALLOC
            Eigen::internal::set_is_malloc_allowed(false);
            data.set_external_wrench(model, joint, off_global, w_local);
            inverse_dynamics_forward(model, data);         compute_point_wrenches(model, data, false); inverse_dynamics_backward(model, data);
            inverse_dynamics_forward_jacobian(model, data); compute_point_wrenches(model, data, true);  inverse_dynamics_backward_jacobian(model, data);
            data.clear_external_wrench();
            Eigen::internal::set_is_malloc_allowed(true);
#endif
            data.clear_external_wrench();
            require(rel_error(id_value(model, data), ID_without) < 1e-12, "clear_external_wrench left a wrench behind");
        }
        bool threw = false;
        try { data.set_external_wrench(model, model.num_joints(), Matrix4d::Identity(), w_global); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "set_external_wrench accepted a joint out of range");
        std::cout << "[ok] External wrench: value, ID+M, Jacobian vs finite differences, set / clear\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
