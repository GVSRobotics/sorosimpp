#pragma once

// The mouse pull: a spring and damper from a point of the model to the mouse.

#include <optional>

#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // The force is applied explicitly, so it must not move the point faster than one step can
    // follow: stiffness and damping are bounded by the point's effective mass, the inverse of the
    // largest eigenvalue of J H^-1 J' with H = M + dt D + dt^2 K (the mass the step itself sees) on
    // the free coordinates.
    class PullSpring
    {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        // The point: `offset` (translation) in the tip frame of `joint`.
        void attach(const Linkage& model, int joint, const Matrix4d& offset);
        void detach() { joint_ = -1; steps_to_update_ = 0; }
        void set_target(const Vector3d& target) { target_ = target; }
        void set_strength(double s) { if (s != strength_) { strength_ = s; steps_to_update_ = 0; } } // times the stiffness

        int joint() const { return joint_; }
        const Matrix4d& offset() const { return offset_; }

        // The wrench [0; force] at the point, world axes, at the state in data.
        Vector6d wrench(const Linkage& model, const LinkageData& data, double dt);

    private:
        int joint_ = -1;
        Matrix4d offset_ = Matrix4d::Identity();
        Vector3d target_ = Vector3d::Zero();
        double strength_ = 1.0;
        double mass_ = 0.0;         // of the bodies that hang on the point's root [kg]
        double stiffness_ = 0.0, damping_ = 0.0;
        int steps_to_update_ = 0;     // the bounds are recomputed every few steps
        std::optional<LinkageData> work_;
        const Linkage* work_model_ = nullptr;

        void update_gains(const Linkage& model, double dt, const MatrixXd& J);
    };
}
