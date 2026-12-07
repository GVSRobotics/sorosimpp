#include "PullSpring.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        constexpr double FREQUENCY = 20.0;       // [rad/s] spring stiffness = mass FREQUENCY^2
        constexpr double STIFFNESS_BOUND = 0.1;   // x effective mass / dt^2
        constexpr double DAMPING_BOUND = 0.2;     // x effective mass / dt
        constexpr double FORCE_LIMIT = 20.0 * 9.81; // x mass
        constexpr int    UPDATE_EVERY = 10;       // [steps]

        int root_of(const Linkage& model, int joint)
        {
            while (model.joints[static_cast<size_t>(joint)].parent_joint >= 0)
                joint = model.joints[static_cast<size_t>(joint)].parent_joint;
            return joint;
        }
    }

    void PullSpring::attach(const Linkage& model, int joint, const Matrix4d& offset)
    {
        if (work_model_ != &model)
        {
            work_.emplace(model);
            work_model_ = &model;
            joint_ = -1;
        }
        if (joint_ == joint && offset_ == offset) return;
        joint_ = joint;
        offset_ = offset;
        steps_to_update_ = 0;
        mass_ = 0.0;
        const int root = root_of(model, joint);
        for (int j = 0; j < model.num_joints(); ++j)
            if (!model.joints[static_cast<size_t>(j)].is_frame && root_of(model, j) == root)
                mass_ += model.joints[static_cast<size_t>(j)].M(3, 3);
    }

    void PullSpring::update_gains(const Linkage& model, double dt, const MatrixXd& J)
    {
        backward_mass(model, *work_);
        MatrixXd H = work_->M + dt * dt * model.K;
        if (model.is_damped) H += dt * model.D;
        const auto& free = model.dof_partition.free_dofs;
        const int n = static_cast<int>(free.size());
        MatrixXd Hff(n, n), Jf(3, n);
        for (int c = 0; c < n; ++c)
        {
            Jf.col(c) = J.col(free[static_cast<size_t>(c)]);
            for (int r = 0; r < n; ++r) Hff(r, c) = H(free[static_cast<size_t>(r)], free[static_cast<size_t>(c)]);
        }
        stiffness_ = damping_ = 0.0;
        const LLT<MatrixXd> llt(Hff);
        if (n == 0 || llt.info() != Success) return;
        const Matrix3d mobility = Jf * llt.solve(Jf.transpose());
        const double largest = SelfAdjointEigenSolver<Matrix3d>(mobility).eigenvalues().maxCoeff();
        if (!(largest > 1e-12)) return; // driven or fixed: it does not give way
        const double effective = 1.0 / largest;
        stiffness_ = std::min(strength_ * mass_ * FREQUENCY * FREQUENCY, STIFFNESS_BOUND * effective / (dt * dt));
        damping_ = std::min(2.0 * std::sqrt(stiffness_ * std::max(effective, 0.1 * mass_)), DAMPING_BOUND * effective / dt);
    }

    Vector6d PullSpring::wrench(const Linkage& model, const LinkageData& data, double dt)
    {
        work_->q = data.q;
        work_->qd = data.qd;
        inverse_dynamics_forward_mass(model, *work_);
        const auto& global = work_->joints[static_cast<size_t>(joint_)].global;
        const Matrix3d R = global.g.topLeftCorner<3, 3>();
        const Vector3d r = offset_.topRightCorner<3, 1>();
        const Vector3d p = global.g.topRightCorner<3, 1>() + R * r;

        // Point Jacobian, world axes: v = R (v_tip + omega x r).
        MatrixXd J = MatrixXd::Zero(3, model.dof());
        for (int c = 0; c < global.J.cols(); ++c)
            J.col(c) = R * (global.J.col(c).tail<3>() + Vector3d(global.J.col(c).head<3>()).cross(r));

        if (steps_to_update_-- <= 0)
        {
            update_gains(model, dt, J);
            steps_to_update_ = UPDATE_EVERY;
        }
        Vector3d f = stiffness_ * (target_ - p);
        const double limit = std::max(1.0, strength_) * FORCE_LIMIT * mass_;
        if (f.norm() > limit) f *= limit / f.norm();
        f -= damping_ * (J * data.qd);

        Vector6d w;
        w << Vector3d::Zero(), f;
        return w;
    }
}
