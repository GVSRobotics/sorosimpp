#pragma once

// The point wrenches and the external wrench as loads of the next backward pass.
// Internal: set them in LinkageData (point_wrench_values, set_external_wrench); inverse_dynamics
// and step() call this. Not part of the public API.

#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Fills the LinkageData::applied_wrenches entries of the point wrenches (values in
    // point_wrench_values) and of the external wrench (LinkageData::external_wrench) for
    // the next backward pass: forward pass -> applied wrenches -> backward pass.
    // F_o acts in the frame g_joint*g_offset: follower, or given in world axes
    // (then dF_o/dq = -coadjbar(F_o)*I_theta*J_o). Stored at the joint tip,
    // F_tip = Ad(g_offset^-1)' F_o, in ID's sign (ID gets -J' F_tip).
    // Needs global.g; jacobians also needs global.J.
    void compute_point_wrenches(const Linkage& model, LinkageData& data, bool jacobians);

} // namespace sorosimpp
