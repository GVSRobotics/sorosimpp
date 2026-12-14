#pragma once
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Fluid load in inverse-dynamics sign, and its local velocity derivative.
    inline Vector6d fluid_load(const Linkage::JointNode& node, const Vector6d& eta, const Vector6d& G,
                               Matrix6d* velocity_derivative = nullptr,
                               Matrix6d* gravity_derivative = nullptr)
    {
        Vector6d load = Vector6d::Zero();
        if (velocity_derivative) velocity_derivative->setZero();
        if (gravity_derivative) gravity_derivative->setZero();
        for (const auto& s : node.fluid_samples)
        {
            const Vector6d velocity = s.Ad_inv * eta;
            const Vector3d v = velocity.tail<3>();
            const double speed = v.norm();
            const Vector6d local_G = s.Ad_inv * G;
            Vector6d force = Vector6d::Zero();
            force.tail<3>() = s.displaced_mass * local_G.tail<3>() + speed * s.drag.cwiseProduct(v);
            load.noalias() += s.Ad_inv.transpose() * force;
            if (velocity_derivative && speed > 0.0)
            {
                Matrix6d tangent = Matrix6d::Zero();
                tangent.bottomRightCorner<3, 3>() =
                    s.drag.asDiagonal() * (speed * Matrix3d::Identity() + v * v.transpose() / speed);
                const Matrix6d tmp = s.Ad_inv.transpose() * tangent;
                velocity_derivative->noalias() += tmp * s.Ad_inv;
            }
            if (gravity_derivative)
            {
                Matrix6d displaced = Matrix6d::Zero();
                displaced.bottomRightCorner<3, 3>().diagonal().setConstant(s.displaced_mass);
                const Matrix6d tmp = s.Ad_inv.transpose() * displaced;
                gravity_derivative->noalias() += tmp * s.Ad_inv;
            }
        }
        return load;
    }
} // namespace sorosimpp
