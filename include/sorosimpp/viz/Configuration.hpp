#pragma once

// Sampled forward kinematics of a Linkage at a configuration q (q = 0 is
// the reference configuration), plus
// cross-section extrusion -- the geometry Viewer draws. No OpenGL, so it
// lives in the core library (test_closed_chain uses it headless).

#include "sorosimpp/math/types.hpp"
#include <string>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "sorosimpp/robot/Linkage.hpp"

namespace sorosimpp
{
    struct ConfigurationFrames
    {
        // One polyline per rod (rods index order): the SE(3) frame at each
        // abscissa sample, base (X=0) to tip (X=1), in the global frame.
        // A rigid joint contributes exactly 2 frames (its base and tip); an
        // elastic rod contributes samples_per_rod+1.
        std::vector<std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>>> rod_frames;

        // Global tip frame of each rod (== rod_frames[i].back()).
        std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>> tip_frames;
    };

    // Walks S.rods in index order (parents are always added before their
    // children, so a single forward pass suffices), composing each rod's
    // g_offset and strain xi(X) = rest_strain(X) + Phi(X)*q_local onto its
    // parent's tip frame:
    //   - rigid joint (dof == 0): identity (a fixed joint has no shape).
    //   - rigid joint (dof  > 0): g = exp_SE3(rest_strain + Phi*q_local) -- Phi is
    //     constant for a rigid joint.
    //   - elastic rod: samples_per_rod uniform segments, each integrated via
    //     the 2nd-order (midpoint) quadrature plotq.m uses: for segment
    //     [X0, X0+H], Gamma = H*L*(rest_strain(mid) + Phi(mid)*q_local),
    //     g *= exp_SE3(Gamma).
    // q must have size == S.dof(); each rod reads its own q.segment(q_start, n_dof).
    ConfigurationFrames compute_configuration(const Linkage& S, const VectorXd& q, int samples_per_rod = 20);

    // Extrudes `link`'s cross-section boundary along a sequence of frames
    // (e.g. one entry of ConfigurationFrames::rod_frames for an elastic rod
    // whose own Rod::link is real; or any other 2+ frame sequence, such as a
    // rigid connecting segment's [base, tip] pair), returning one boundary
    // ring (global 3D points, open -- caller closes it) per frame. `link`'s
    // geometry is evaluated at normalized X = k/(frames.size()-1) for ring k.
    // Returns per-frame empty rings if link.geometry.type == Custom.
    std::vector<std::vector<Vector3d>> extrude_link(const Link& link,
                                         const std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>>& frames,
                                         int n_r = 16);
}
