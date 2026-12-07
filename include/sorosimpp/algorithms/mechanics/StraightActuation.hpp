#pragma once

// Straight actuators (robot/StraightActuator.hpp; called cables below): their
// forces as point forces on the bodies, carried by the backward pass, and
// their columns of the actuation matrix. The derivation is in
// docs/theory.md ("Straight-line cables").
// Internal: inverse_dynamics and step() call these. Not part of the public API.
//
// Model. Routing point i sits on station frame g_i (a joint's tip times a fixed
// offset; a disk between integration points has its own frame joint) at the
// offset d_i. In the world frame, with R_i, p_i the rotation and position of g_i:
//
//   r_i = p_i + R_i d_i,   l_i = |r_{i+1} - r_i|,   e_i = (r_{i+1} - r_i) / l_i,
//   l = sum_i l_i,   f_i = e_{i-1} - e_i   (e_{-1} = e_{n-1} = 0).
//
// The axial force is u_a = u + f_el (u < 0 is tension; f_el = -max(0, k (l - l0))
// for an elastic cable). Point i carries the force u_a f_i: equal and opposite
// pairs along each segment, so the cable's forces cancel beyond the common
// ancestor of its points.
//
// Generalized force. At station s the point forces are the body wrench
//
//   W_s = sum_{i at s} [ tilde(d_i) f_i^b ; f_i^b ],   f_i^b = R_s^T (u_a f_i),
//
// an applied wrench (LinkageData::applied_wrenches) the backward pass projects
// into ID like a point wrench or a closure reaction: ID += -B u_a. So the
// cables are in ID, not in tau_a (they still have their columns in B).
//
// Jacobian. The wrench's full q-sensitivity goes with it, and the backward
// pass's Jacobian recursion does the rest. With J_s = [J_w; J_v] the station
// frame's body Jacobian:
//
//   dW_s/dq = sum_i [tilde(d_i); I] ( R_s^T dF_i/dq + tilde(f_i^b) J_w,s ),
//   dF_i/dq = u_a (de_{i-1}/dq - de_i/dq) + f_i du_a/dq,
//   de_j/dq = (I - e_j e_j^T)/l_j (Jr_{j+1} - Jr_j),   Jr_i = R_i (J_v,i - tilde(d_i) J_w,i),
//   du_a/dq = -k b^T while taut (l > l0), else 0,
//
// covering the turning of the segment directions, the rotation of the station
// frames, and the spring.
//
// Actuation column. b = (dl/dq)^T = sum_i Jr_i^T f_i, the generalized force of
// unit point forces: a projection sweep from the stations down to the cable's
// common ancestor, tau_alpha = S_alpha^T Ad*_{g_alpha} C_alpha (no Jacobians).
//
// TODO: friction at the routing points. They are frictionless, so the
// tension is the same on every segment. With friction (capstan law at each
// point, T_out = T_in exp(+-mu * wrap angle), the sign set by the sliding
// direction) the segments carry different tensions, f_i becomes
// T_{i-1} e_{i-1} - T_i e_i, B is not (dl/dq)^T, and the friction
// direction (stick/slip) needs the cable's sliding velocity.
//
// TODO: musculoskeletal use (ligaments, Hill-type muscles). The path and its
// moment arms b = (dl/dq)^T are already what such models use, and a passive
// cable is a ligament. Missing: a nonlinear force-length curve f(l) in place
// of k (l - l0) (small: force and stiffness from any function of l); a
// force-velocity term f_v(l_dot), l_dot = b^T qd, which needs d(tau)/d(qd) in
// the residual (the same gap as viscous cable damping); activation dynamics,
// one extra state per muscle outside q, qd; and wrapping of the path around
// bones (cylinders, ellipsoids), i.e. routing points that slide on a surface.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

#include <vector>

namespace sorosimpp
{
    // Cable geometry at the current q, after any forward pass: station poses,
    // point positions, segment directions and lengths, cable lengths (all in
    // data.straight, world frame). Throws on a zero-length segment. Once per
    // forward pass (LinkageData::pose_stamp).
    void compute_straight_actuator_geometry(const Linkage& model, LinkageData& data);

    // The cables' forces as applied wrenches, one slot per station: geometry,
    // axial forces (data.straight.force) and, with jacobians (after
    // inverse_dynamics_forward_jacobian / forward_equilibrium_jacobian), their q-sensitivities.
    // Call between the forward and backward passes, like compute_point_wrenches.
    void compute_straight_actuator_wrenches(const Linkage& model, LinkageData& data, bool jacobians);

    // Adds the cables' columns (dl/dq)^T to data.B (cables with an
    // input) and stores every cable's column in data.straight.col; after any
    // forward pass. Computes the geometry itself.
    void add_straight_actuation_matrix(const Linkage& model, LinkageData& data);

    // Adds scale * k b b^T of each taut elastic cable to H: its spring
    // stiffness, made implicit in IMEX (scale = dt^2). Uses the columns and
    // lengths from the last add_straight_actuation_matrix.
    void add_straight_cable_stiffness(const Linkage& model, LinkageData& data, double scale, Ref<MatrixXd> H);

    // World positions of cable a's routing points, from the last geometry
    // (for drawing; allocates).
    void straight_actuator_world_points(const Linkage& model, const LinkageData& data, int a,
                                     std::vector<Vector3d>& out);
} // namespace sorosimpp
