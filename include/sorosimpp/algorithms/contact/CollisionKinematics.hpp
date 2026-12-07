#pragma once

// Collision geometry at a state: world poses, broadphase, narrowphase, Jacobians. Call in
// that order after a forward pass; step() does it on its own. World frame unless stated.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/robot/CollisionData.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // Fills out.world_g / world_aabb / has_aabb for every geometry in cm, from a
    // LinkageData whose forward pass has already populated joints[].global.g.
    //   geometry on a joint:            world_g = joints[parent_joint].global.g * g_offset
    //   geometry on a collision frame:  world_g = frame_g * g_offset
    // The collision frames' poses are computed here, each from its coarse
    // joint's g (forward pass) times its own sub-segment exponential at q:
    //   frame_g = joints[parent_joint].global.g * g_offset_joint * exp(sub-segment)
    // Their Jacobians are not computed here: frame_J_valid is reset to 0 (the
    // stored frame_J are from the previous q) until compute_frame_jacobians runs.
    // q: the coordinates the forward pass ran at (default data.q).
    void compute_collision_update(const CollisionModel& cm, const LinkageData& data, CollisionData& out,
                                const VectorXd* q = nullptr);

    // Fills out.frame_J (body-frame tip Jacobian, 6 x dof) for every collision
    // frame carrying a geometry of an in-contact pair, from joints[].global.J.
    // Call after compute_narrowphase, with the same data as
    // compute_collision_update: it reuses that call's frame twists and poses (no
    // q needed). No-op for a model without collision frames.
    void compute_frame_jacobians(const CollisionModel& cm, const LinkageData& data, CollisionData& out);

    // Geometry p's body-frame velocity Jacobian (6 x dof) into J: Ad(g_offset^-1)
    // times its joint's global.J or its frame's frame_J; zero for a
    // world-fixed geometry. A frame geometry needs compute_frame_jacobians first.
    void geometry_body_jacobian(const CollisionModel& cm, const LinkageData& data, const CollisionData& cd,
                           int p, Ref<Matrix<double, 6, Dynamic>> J);

    // Fills out.broadphase_active_pairs with the subset of cm.pairs whose geometry world AABBs
    // overlap (each expanded by margin); a pair with a Halfspace is kept when the
    // other geometry's AABB comes within margin of its surface or reaches inside, a pair
    // with a (two-sided) Plane when the AABB comes within margin of the sheet on
    // either side -- call after compute_collision_update.
    // Sort and sweep on x when cm.pairs is large against n log n geometries, else every pair;
    // the output (order included) is the same either way.
    void compute_broadphase(const CollisionModel& cm, CollisionData& out, double margin = 0.0);

    // Runs Coal's collide() (+ computeContactPatch() when npo.manifold) for
    // each active pair and fills 1:1 out.contacts, in geometry A's frame (A =
    // the lower-index geometry of the pair -- Coal itself handles the shape-type
    // dispatch internally, no swap-for-numerical-reasons needed on our side).
    // Requires both update and broadphase to have run. Values only: no
    // narrowphase derivatives.
    void compute_narrowphase(const CollisionModel& cm, CollisionData& out, const NarrowphaseOptions& npo = {});

} // namespace sorosimpp
