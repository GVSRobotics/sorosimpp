#pragma once

// CollisionData: the poses, boxes and contacts of a CollisionModel at one state,
// preallocated (the collision side of LinkageData). Internal to step(), apart from reading
// ContactResult.

#include "sorosimpp/math/types.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <vector>

#include <Eigen/Dense>

#include "sorosimpp/robot/CollisionModel.hpp"

namespace sorosimpp
{
    // World-space axis-aligned bounding box (broadphase cull box). Default is
    // empty (lo = +inf, hi = -inf), so valid() is false until it is filled.
    struct Aabb
    {
        Vector3d lo = Vector3d::Constant(std::numeric_limits<double>::infinity());
        Vector3d hi = Vector3d::Constant(-std::numeric_limits<double>::infinity());

        // False while empty.
        bool valid() const { return (lo.array() <= hi.array()).all(); }

        // Grown by `margin` (m) on every side.
        Aabb expanded(double margin) const
        {
            Aabb o = *this;
            o.lo.array() -= margin;
            o.hi.array() += margin;
            return o;
        }
    };

    // True if the two boxes intersect.
    inline bool overlaps(const Aabb& a, const Aabb& b)
    {
        return (a.lo.array() <= b.hi.array()).all() && (b.lo.array() <= a.hi.array()).all();
    }

    // One narrowphase contact in geometry A's frame (A = lower pair index), from
    // Coal: values always; the manifold tier with NarrowphaseOptions::manifold
    // (contact_manifold_dim == -1 if not computed).
    struct ContactResult
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        // A manifold is a point (dim 0), a shared line (dim 1, 2 endpoints) or a
        // patch (dim 2, 4 corners) -- never more than 4 sample points.
        static constexpr int MAX_MANIFOLD_POINTS = 4;

        // --- value tier (always) ---
        double   gap        = 0.0; // signed distance: > 0 apart, < 0 penetrating
        Vector3d witness    = Vector3d::Zero(); // Coal's contact point (midway between the surfaces)
        Vector3d normal     = Vector3d::Zero(); // unit, points from A's surface toward B
        Vector3d witness_A  = Vector3d::Zero(); // on geometry A's real surface
        Vector3d witness_B  = Vector3d::Zero(); // on geometry B's real surface
        bool     in_contact = false; // Coal reported a contact (within the security margin)

        // --- manifold tier (opt-in) ---
        int contact_manifold_dim = -1; // 0 point, 1 shared line, 2 patch; -1 not computed
        int n_manifold_points    = 0;  // valid entries in manifold_points[] (0..MAX_MANIFOLD_POINTS)
        std::array<Vector3d, MAX_MANIFOLD_POINTS> manifold_points{}; // geometry A's frame

        // Resets every field compute_narrowphase fills, before each pair.
        void clear_for_solve()
        {
            in_contact = false;
            gap = 0.0;
            witness.setZero(); normal.setZero(); witness_A.setZero(); witness_B.setZero();
            contact_manifold_dim = -1;
            n_manifold_points = 0;
        }
    };

    // What compute_narrowphase fills beyond the always-on value tier:
    //   manifold -> contact_manifold_dim + manifold_points (Coal contact patch)
    struct NarrowphaseOptions
    {
        bool   manifold   = false;
        int    manifold_K = 4;   // retained patch sample count; clamped to [1, MAX_MANIFOLD_POINTS]
        double security_margin = 0.0; // flat admission floor [m] -- admit a pair as in_contact
                                      // within this distance, even before actual overlap
    };

    // World pose and world AABB of every geometry, index-aligned with
    // CollisionModel::geometries. Preallocated once from a CollisionModel, refilled
    // each timestep by compute_collision_update (malloc-free), like LinkageData.
    struct CollisionData
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        std::vector<Matrix4d, aligned_allocator<Matrix4d>> world_g;
        std::vector<Aabb>                                  world_aabb;
        std::vector<char>                                  has_aabb; // 0 for a Halfspace or Plane (infinite box)

        // Collision frames (CollisionModel::frames): pose every step
        // (compute_collision_update), tip Jacobian only for frames in contact
        // (compute_frame_jacobians; frame_J_valid marks which are current).
        std::vector<Matrix4d, aligned_allocator<Matrix4d>> frame_g;
        std::vector<Matrix4d, aligned_allocator<Matrix4d>> frame_g_sub; // sub-segment pose, reused by the J tier
        std::vector<Vector6d, aligned_allocator<Vector6d>> frame_Omega, frame_xi1, frame_xi2; // pose tier's twist and
                                                                                         // collocation strains, reused by the J tier
        std::vector<Matrix6Xd>                             frame_J;     // 6 x Linkage dof, body frame
        std::vector<char>                                  frame_J_valid;
        std::vector<VectorXd>                              frame_q;     // the rod's coordinates (scratch)
        std::vector<Matrix6Xd>                             frame_Z, frame_S; // 6 x rod dof (scratch)
        Matrix6Xd                                     frame_scratch;    // 6 x Linkage dof

        // Subset of CollisionModel::pairs whose AABBs overlap this step (filled
        // by compute_broadphase; what narrowphase then runs Coal over).
        // broadphase_active_pair_index[i] is the index of broadphase_active_pairs[i] within
        // CollisionModel::pairs (contact solvers key persistent state by it).
        std::vector<ContactPair> broadphase_active_pairs;
        std::vector<int>         broadphase_active_pair_index;
        // Sort-and-sweep broadphase (compute_broadphase): pair_table[a*n + b] = the index in
        // CollisionModel::pairs of the pair {a, b}, or -1 (built by resize; pair_table_num_pairs
        // guards against pairs rebuilt after it -- the broadphase then tests every pair);
        // plane_pairs: the pairs with a Halfspace or Plane; sweep_order / sweep_keep: scratch.
        // TODO: Replace pair_table's O(n^2) storage with per-geometry CSR partner/pair
        // indices, reducing memory to O(cm.pairs) while preserving sweep results.
        std::vector<int>         pair_table;
        std::size_t              pair_table_num_pairs = 0;
        std::vector<int>         plane_pairs;
        std::vector<int>         sweep_order, sweep_keep;

        // Warm start across steps (speed only, on by default): the sweep re-sorts the
        // previous order by insertion (near O(n) under coherent motion), and each pair
        // starts GJK from its last search direction and support vertices
        // (Coal's GJKInitialGuess::CachedGuess). Per pair, index-aligned with
        // CollisionModel::pairs; gjk_guess_valid = 0 until the pair's first query.
        bool                warmstart = true;
        bool                sweep_order_valid = false;
        std::vector<Vector3d>    gjk_guess;
        std::vector<Eigen::Vector2i> gjk_support_guess;
        std::vector<char>        gjk_guess_valid;

        // Fixed-size pool: contacts.size() == cm.pairs.size(). Only
        // contacts[0 .. broadphase_active_pairs.size()) are valid after compute_narrowphase.
        std::vector<ContactResult, aligned_allocator<ContactResult>> contacts;

        // OpenMP threads for compute_collision_update (collision-frame poses) and
        // compute_narrowphase (pairs); 1 = serial. Results do not depend on it.
        int threads = 1;

        CollisionData() = default;
        explicit CollisionData(const CollisionModel& cm) { resize(cm); }

        // Drops the warm start (GJK guesses, sweep order): the next query runs as
        // on fresh data. For a run restarted from a new state.
        void clear_warmstart()
        {
            sweep_order_valid = false;
            std::fill(gjk_guess_valid.begin(), gjk_guess_valid.end(), 0);
        }

        // Sizes everything for the collision model.
        void resize(const CollisionModel& cm)
        {
            const std::size_t n = cm.geometries.size();
            world_g.assign(n, Matrix4d::Identity());
            world_aabb.assign(n, Aabb{});
            has_aabb.assign(n, 1);

            const std::size_t n_frames = cm.frames.size();
            frame_g.assign(n_frames, Matrix4d::Identity());
            frame_g_sub.assign(n_frames, Matrix4d::Identity());
            frame_Omega.assign(n_frames, Vector6d::Zero());
            frame_xi1.assign(n_frames, Vector6d::Zero());
            frame_xi2.assign(n_frames, Vector6d::Zero());
            frame_J.resize(n_frames);
            frame_J_valid.assign(n_frames, 0);
            frame_q.resize(n_frames);
            frame_Z.resize(n_frames);
            frame_S.resize(n_frames);
            int n_dof_total = 0;
            for (std::size_t f = 0; f < n_frames; ++f)
            {
                const CollisionFrame& fr = cm.frames[f];
                frame_J[f] = Matrix6Xd::Zero(6, fr.n_dof_total);
                frame_q[f] = VectorXd::Zero(fr.n_dof);
                frame_Z[f] = Matrix6Xd::Zero(6, fr.n_dof);
                frame_S[f] = Matrix6Xd::Zero(6, fr.n_dof);
                n_dof_total = std::max(n_dof_total, fr.n_dof_total);
            }
            frame_scratch = Matrix6Xd::Zero(6, n_dof_total);

            broadphase_active_pairs.clear();
            broadphase_active_pairs.reserve(cm.pairs.size());
            broadphase_active_pair_index.clear();
            broadphase_active_pair_index.reserve(cm.pairs.size());
            contacts.assign(cm.pairs.size(), ContactResult{});
            pair_table.assign(n * n, -1);
            plane_pairs.clear();
            for (std::size_t pi = 0; pi < cm.pairs.size(); ++pi)
            {
                const ContactPair& pr = cm.pairs[pi];
                pair_table[static_cast<std::size_t>(pr.A) * n + static_cast<std::size_t>(pr.B)] = static_cast<int>(pi);
                pair_table[static_cast<std::size_t>(pr.B) * n + static_cast<std::size_t>(pr.A)] = static_cast<int>(pi);
                if (is_unbounded_shape(*cm.geometries[pr.A].shape) || is_unbounded_shape(*cm.geometries[pr.B].shape))
                    plane_pairs.push_back(static_cast<int>(pi));
            }
            pair_table_num_pairs = cm.pairs.size();
            sweep_order.clear();
            sweep_order.reserve(n);
            sweep_order_valid = false;
            sweep_keep.reserve(cm.pairs.size());
            gjk_guess.assign(cm.pairs.size(), Vector3d::UnitX());
            gjk_support_guess.assign(cm.pairs.size(), Eigen::Vector2i::Zero());
            gjk_guess_valid.assign(cm.pairs.size(), 0);
        }
    };

} // namespace sorosimpp
