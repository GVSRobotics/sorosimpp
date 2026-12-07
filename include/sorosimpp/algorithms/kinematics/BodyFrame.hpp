#pragma once

// A frame fixed on a body: a frame on a rigid body, or the section frame of a soft
// link at any abscissa. Resolve it once (RobotInfo::frame, LoadedWorld::frame,
// joint_frame, section_frame), then read its pose, velocity and Jacobian without
// allocation. World pose g; body velocity and Jacobian ordered [angular; linear], in
// the frame's own axes.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/Joint.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    struct BodyFrame
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        int      joint    = -1;                    // Linkage::joints index whose tip carries it, -1 = ground
        Matrix4d offset   = Matrix4d::Identity();  // in that joint's tip frame
        Matrix6d Adoffinv = Matrix6d::Identity();  // Ad(offset^-1)

        // A section between two integration points: the rod's sub-segment up to X (its
        // own Zanna collocation, as a collision frame), on the rod's coordinates.
        bool  has_segment = false;
        Joint segment;
        int   q_start = 0, n_dof = 0;

        VectorXd  q, qd;  // scratch: the rod's coordinates (one BodyFrame per thread)
        Matrix6Xd Z, S;
    };

    // The frame at `offset` in the tip frame of `joint` (Linkage::joints).
    BodyFrame joint_frame(const Linkage& model, int joint, const Matrix4d& offset = Matrix4d::Identity());
    // The section frame of elastic rod `rod` at abscissa X (m, in [0, L]).
    BodyFrame section_frame(const Linkage& model, int rod, double X);

    // These read the joints' kinematics in data, so they follow a forward pass at the
    // state of interest: forward_pose for frame_pose, inverse_dynamics_forward for
    // frame_velocity, forward_pose_jacobian or inverse_dynamics_forward_mass for
    // frame_jacobian. (A step leaves the kinematics of its start state.)

    // World pose of the frame.
    Matrix4d frame_pose(const LinkageData& data, BodyFrame& frame);
    // Its body velocity [angular; linear] (rad/s, m/s).
    Vector6d frame_velocity(const LinkageData& data, BodyFrame& frame);
    // Its body Jacobian, 6 x dof: frame_velocity = J qd.
    void frame_jacobian(const LinkageData& data, BodyFrame& frame, Eigen::Ref<Matrix6Xd> J);

} // namespace sorosimpp
