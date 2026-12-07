#pragma once

// Forward kinematics of a Linkage: poses, velocities, accelerations and Jacobians of all
// joint tips (for a link by name or a section of a soft link: BodyFrame.hpp). World poses;
// twists and Jacobians [angular; linear] in the tip (body) frame.

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

#include <vector>

namespace sorosimpp
{
    // Forward passes over Linkage::joints, parent before child, at data.q, qd, qdd. The
    // result is in data.joints[k].global (tip frame of joint k) and .local.

    // Pose g, velocity eta, acceleration etad, and the local motion subspace S.
    void inverse_dynamics_forward(const Linkage& model, LinkageData& data);
    // Also J, Jdot, R = deta/dq, A = detad/dq, Y = detad/dqd = Jdot + R.
    void inverse_dynamics_forward_jacobian(const Linkage& model, LinkageData& data);
    // inverse_dynamics_forward plus J: what inverse_dynamics_backward_mass needs for M(q).
    void inverse_dynamics_forward_mass(const Linkage& model, LinkageData& data);

    // Position-only passes: they read q and leave qd, qdd untouched.

    // Pose g.
    void forward_pose(const Linkage& model, LinkageData& data);
    // Pose g and Jacobian J.
    void forward_pose_jacobian(const Linkage& model, LinkageData& data);
    // g and J, plus the local tangent caches of the static Jacobians.
    void forward_equilibrium_jacobian(const Linkage& model, LinkageData& data);

    // ===== Standalone kinematics queries ===== //
    // Allocate their own outputs/workspace; convenience/inspection API, not for
    // per-step hot loops (use the LinkageData tiers above there).

    // Forward kinematics at every significant joint. The returned vector has
    // model.num_joints() entries in joints order, and g[k] is the global SE(3)
    // pose of significant joint k. model must have been finalized with
    // precompute_joints(), and q must contain exactly model.dof() coordinates.
    void forward_kinematics(const Linkage& model,
                       const Eigen::VectorXd& q,
                       std::vector<Eigen::Matrix4d>& g);

    // Geometric Jacobian at every significant joint. The returned vector has
    // model.num_joints() entries in joints order, and J[k] is the 6 x
    // model.dof() body (tip-frame) Jacobian of significant joint k. Only q is
    // required; velocity, acceleration, and Jacobian-derivative quantities
    // are not computed. model must have been finalized with
    // precompute_joints(), and q must contain exactly model.dof() coordinates.
    void body_jacobian(const Linkage& model,
                           const Eigen::VectorXd& q,
                           std::vector<Eigen::MatrixXd>& J);

    // Combined pose and geometric-Jacobian evaluation.
    // Computing both in one traversal avoids repeating each joint's local
    // pose evaluation and the parent-to-child walk.
    void forward_kinematics_with_jacobian(const Linkage& model,
                        const Eigen::VectorXd& q,
                        std::vector<Eigen::Matrix4d>& g,
                        std::vector<Eigen::MatrixXd>& J);

    // Body/tip-frame screw velocity at every significant joint. eta[k] is in
    // R^6 and equals J[k] * qdot, without forming
    // the full Jacobian matrices.
    void body_velocity(const Linkage& model,
                       const Eigen::VectorXd& q,
                       const Eigen::VectorXd& qdot,
                       std::vector<Vector6d>& eta);

    // Time derivative of the body/tip-frame geometric Jacobian at every
    // significant joint. Jdot[k] has size 6 x model.dof().
    void body_jacobian_dot(const Linkage& model,
                              const Eigen::VectorXd& q,
                              const Eigen::VectorXd& qdot,
                              std::vector<Eigen::MatrixXd>& Jdot);

    // Screw velocity and its configuration/velocity derivatives at every
    // significant joint: R[k] = d eta[k]/d q and
    // J[k] = d eta[k]/d qdot.
    void body_velocity_with_derivatives(const Linkage& model,
                        const Eigen::VectorXd& q,
                        const Eigen::VectorXd& qdot,
                        std::vector<Vector6d>& eta,
                        std::vector<Eigen::MatrixXd>& R,
                        std::vector<Eigen::MatrixXd>& J);

    // Body/tip-frame screw acceleration at every significant joint.
    void body_acceleration(const Linkage& model,
                           const Eigen::VectorXd& q,
                           const Eigen::VectorXd& qdot,
                           const Eigen::VectorXd& qddot,
                           std::vector<Vector6d>& etad);

    // Screw acceleration and its derivatives in the ID-forward-pass notation:
    // A = d etad/d q, Y = d etad/d qdot, and J = d etad/d qddot. Notice that
    // Y is not Jdot; Y = Jdot + R.
    void body_acceleration_with_derivatives(const Linkage& model,
                            const Eigen::VectorXd& q,
                            const Eigen::VectorXd& qdot,
                            const Eigen::VectorXd& qddot,
                            std::vector<Vector6d>& etad,
                            std::vector<Eigen::MatrixXd>& A,
                            std::vector<Eigen::MatrixXd>& Y,
                            std::vector<Eigen::MatrixXd>& J);

} // namespace sorosimpp
