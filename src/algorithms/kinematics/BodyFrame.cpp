#include "sorosimpp/algorithms/kinematics/BodyFrame.hpp"

#include "sorosimpp/math/LieBrary.hpp"

#include <cmath>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    BodyFrame joint_frame(const Linkage& model, int joint, const Matrix4d& offset)
    {
        if (joint < -1 || joint >= model.num_joints())
            throw std::invalid_argument("joint_frame: joint out of range");
        BodyFrame f;
        f.joint = joint;
        f.offset = offset;
        f.Adoffinv = Adjoint_SE3(inverse_SE3(offset));
        return f;
    }

    BodyFrame section_frame(const Linkage& model, int rod, double X)
    {
        constexpr double TOL = 1e-12;
        if (rod < 0 || rod >= model.num_rods() || model.rods[rod].rod.is_rigid_joint)
            throw std::invalid_argument("section_frame: rod is not an elastic rod of the model");
        if (static_cast<int>(model.rod_first_joint.size()) != model.num_rods())
            throw std::invalid_argument("section_frame: call model.precompute_joints() first");
        const Rod& r = model.rods[rod].rod;
        const double Xn = X / r.length();
        if (!(Xn >= -TOL && Xn <= 1.0 + TOL))
            throw std::invalid_argument("section_frame: X must be in [0, L]");

        // The integration point k at or just below X: its joint, or at k = 0 the rod's
        // parent joint times the rod's mounting offset.
        const VectorXd& Xs = r.integration_points();
        int k = 0;
        while (k + 1 < Xs.size() && Xs(k + 1) <= Xn + TOL) ++k;
        const int j0 = model.rod_first_joint[rod];
        const Linkage::JointNode& first = model.joints[j0];
        BodyFrame f = k == 0 ? joint_frame(model, first.parent_joint,
                                          first.is_offset ? first.g_offset : Matrix4d::Identity())
                             : joint_frame(model, j0 + k - 1);
        if (Xn - Xs(k) <= TOL) return f;
        f.has_segment = true;
        f.segment = r.segment_joint(Xs(k), Xn, model.zanna_order);
        f.q_start = model.rods[rod].q_start;
        f.n_dof = model.rods[rod].n_dof;
        f.q.setZero(f.n_dof);
        f.qd.setZero(f.n_dof);
        f.Z.setZero(6, f.n_dof);
        f.S.setZero(6, f.n_dof);
        return f;
    }

    Matrix4d frame_pose(const LinkageData& data, BodyFrame& f)
    {
        Matrix4d g = f.offset;
        if (f.joint >= 0) g = data.joints[f.joint].global.g * f.offset;
        if (f.has_segment)
        {
            Matrix4d g_seg;
            f.q = data.q.segment(f.q_start, f.n_dof);
            f.segment.kinematics(f.q, g_seg);
            g = g * g_seg;
        }
        return g;
    }

    Vector6d frame_velocity(const LinkageData& data, BodyFrame& f)
    {
        Vector6d eta = Vector6d::Zero();
        if (f.joint >= 0) eta.noalias() = f.Adoffinv * data.joints[f.joint].global.eta;
        if (f.has_segment)
        {
            Matrix4d g_seg;
            Vector6d eta_seg;
            f.q = data.q.segment(f.q_start, f.n_dof);
            f.qd = data.qd.segment(f.q_start, f.n_dof);
            f.segment.kinematics(f.q, f.qd, g_seg, eta_seg);
            eta_seg += eta;
            eta.noalias() = Adjoint_SE3(inverse_SE3(g_seg)) * eta_seg;
        }
        return eta;
    }

    void frame_jacobian(const LinkageData& data, BodyFrame& f, Ref<Matrix6Xd> J)
    {
        if (J.cols() != data.q.size())
            throw std::invalid_argument("frame_jacobian: J must be 6 x dof");
        Matrix6d Ad = f.Adoffinv;
        if (f.has_segment)
        {
            Matrix4d g_seg;
            f.q = data.q.segment(f.q_start, f.n_dof);
            f.segment.kinematics_subspace(f.q, g_seg, f.Z, f.S);
            const Matrix6d Ad_seg_inv = Adjoint_SE3(inverse_SE3(g_seg));
            Ad = Ad_seg_inv * f.Adoffinv;
            if (f.joint >= 0) J.noalias() = Ad * data.joints[f.joint].global.J;
            else J.setZero();
            J.middleCols(f.q_start, f.n_dof).noalias() += Ad_seg_inv * f.S;
            return;
        }
        if (f.joint >= 0) J.noalias() = Ad * data.joints[f.joint].global.J;
        else J.setZero();
    }

} // namespace sorosimpp
