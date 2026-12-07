#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <coal/collision.h>
#include <coal/contact_patch.h>
#include <coal/shape/geometric_shapes.h>

#include "sorosimpp/robot/Linkage.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // World AABB of `shape` posed by `g`. Sets finite = false for an unbounded
        // shape (Halfspace, Plane: infinite box).
        Aabb world_aabb_of(const coal::CollisionGeometry& shape, const Matrix4d& g, bool& finite)
        {
            if (is_unbounded_shape(shape))
            {
                finite = false;
                return {};
            }
            finite = true;
            const Matrix3d R = g.block<3, 3>(0, 0);
            const Vector3d t = g.block<3, 1>(0, 3);
            const coal::AABB world = coal::translate(coal::rotate(shape.aabb_local, R), t);
            Aabb box;
            box.lo = world.min_;
            box.hi = world.max_;
            return box;
        }
    } // namespace

    void compute_collision_update(const CollisionModel& cm, const LinkageData& data, CollisionData& out,
                                const VectorXd* q)
    {
        const int n = static_cast<int>(cm.geometries.size());
        if (static_cast<int>(out.world_g.size()) != n)
            throw std::invalid_argument("compute_collision_update: CollisionData not sized for this CollisionModel");

        // Collision frames: pose only (the sub-segment's g, no Z / S). n_frames == 0
        // when dual discretization is off (every geometry is on a joint).
        const VectorXd& qg = q ? *q : data.q;
        const int n_frames = static_cast<int>(cm.frames.size());
        // independent per frame: OpenMP over out.threads (16 frames or more)
        const int n_thr = out.threads > 1 ? out.threads : 1;
        #pragma omp parallel for if(n_thr > 1 && n_frames >= 16) num_threads(n_thr) schedule(static)
        for (int f = 0; f < n_frames; ++f)
        {
            const CollisionFrame& fr = cm.frames[f];
            out.frame_q[f] = qg.segment(fr.q_start, fr.n_dof);
            fr.sub.kinematics(out.frame_q[f], out.frame_g_sub[f],
                              out.frame_Omega[f], out.frame_xi1[f], out.frame_xi2[f]); // kept for the J tier
            if (fr.parent_joint < 0)
                out.frame_g[f].noalias() = fr.g_offset_joint * out.frame_g_sub[f];
            else if (!fr.g_offset_joint.isIdentity(0.0))
                out.frame_g[f].noalias() = (data.joints[fr.parent_joint].global.g * fr.g_offset_joint) * out.frame_g_sub[f];
            else
                out.frame_g[f].noalias() = data.joints[fr.parent_joint].global.g * out.frame_g_sub[f];
            // The Jacobian is not computed here: compute_frame_jacobians fills it
            // after narrowphase, only for frames whose geometries are in contact.
            out.frame_J_valid[f] = 0;
        }

        for (int p = 0; p < n; ++p)
        {
            const CollisionGeometry& geometry = cm.geometries[p];
            if (geometry.frame >= 0)
                out.world_g[p].noalias() = out.frame_g[geometry.frame] * geometry.g_offset;
            else if (geometry.parent_joint < 0)
                out.world_g[p] = geometry.g_offset;
            else
                out.world_g[p].noalias() = data.joints[geometry.parent_joint].global.g * geometry.g_offset;

            bool finite = true;
            const Aabb box = world_aabb_of(*geometry.shape, out.world_g[p], finite);
            out.has_aabb[p] = finite ? 1 : 0;
            if (finite)
                out.world_aabb[p] = box;
        }
    }

    void compute_frame_jacobians(const CollisionModel& cm, const LinkageData& data, CollisionData& out)
    {
        if (cm.frames.empty())
            return;

        auto frame_jacobian = [&](int f) {
            if (f < 0 || out.frame_J_valid[f])
                return;
            const CollisionFrame& fr = cm.frames[f];
            // Z and S from the pose tier's Omega / xi (compute_collision_update,
            // same q): no Omega, no exponential recomputed here.
            fr.sub.subspace(out.frame_Omega[f], out.frame_xi1[f], out.frame_xi2[f],
                            out.frame_Z[f], out.frame_S[f]);
            const Matrix4d& g_sub = out.frame_g_sub[f];

            // J = Ad(sub^-1) * (Ad(g_offset_joint^-1) * J_parent + S on the rod's block)
            Matrix6Xd& Jb = out.frame_scratch;
            if (fr.parent_joint < 0)
                Jb.setZero();
            else if (!fr.g_offset_joint.isIdentity(0.0))
                Jb.noalias() = fr.Ad_offset_joint_inv * data.joints[fr.parent_joint].global.J;
            else
                Jb = data.joints[fr.parent_joint].global.J;
            Jb.middleCols(fr.q_start, fr.n_dof) += out.frame_S[f];
            out.frame_J[f].noalias() = Adjoint_SE3(inverse_SE3(g_sub)) * Jb;
            out.frame_J_valid[f] = 1;
        };

        for (size_t i = 0; i < out.broadphase_active_pairs.size(); ++i)
        {
            if (!out.contacts[i].in_contact)
                continue;
            const ContactPair& pr = out.broadphase_active_pairs[i];
            frame_jacobian(cm.geometries[pr.A].frame);
            frame_jacobian(cm.geometries[pr.B].frame);
        }
    }

    void geometry_body_jacobian(const CollisionModel& cm, const LinkageData& data, const CollisionData& cd,
                           int p, Ref<Matrix<double, 6, Dynamic>> J)
    {
        const CollisionGeometry& px = cm.geometries[p];
        if (px.frame >= 0)
        {
            if (!cd.frame_J_valid[px.frame])
                throw std::logic_error("geometry_body_jacobian: collision frame Jacobian not computed "
                                       "(call compute_frame_jacobians after compute_narrowphase)");
            J.noalias() = Adjoint_SE3(inverse_SE3(px.g_offset)) * cd.frame_J[px.frame];
            return;
        }
        if (px.parent_joint < 0)
        {
            J.setZero();
            return;
        }
        J.noalias() = Adjoint_SE3(inverse_SE3(px.g_offset)) * data.joints[px.parent_joint].global.J;
    }


    namespace
    {
        // Distance from `box` to the world surface n.x = d of an unbounded geometry (local
        // n, d; posed by g). Halfspace (solid n.x <= d): the box's smallest signed
        // distance, negative when it reaches inside. Plane (a two-sided sheet): how far
        // the box's signed-distance interval [lo, hi] is from 0 on either side, <= 0
        // when the box straddles the sheet.
        double aabb_to_plane(const Vector3d& n, double d, bool two_sided, const Matrix4d& g, const Aabb& box)
        {
            const Vector3d n_w = (g.block<3, 3>(0, 0) * n).normalized();
            const double d_w = d + n_w.dot(g.block<3, 1>(0, 3));
            double min_dot = 0.0, max_dot = 0.0;
            for (int i = 0; i < 3; ++i)
            {
                min_dot += std::min(n_w(i) * box.lo(i), n_w(i) * box.hi(i));
                max_dot += std::max(n_w(i) * box.lo(i), n_w(i) * box.hi(i));
            }
            const double lo = min_dot - d_w, hi = max_dot - d_w;
            return two_sided ? std::max(lo, -hi) : lo;
        }

        double aabb_to_unbounded(const coal::CollisionGeometry& shape, const Matrix4d& g, const Aabb& box)
        {
            switch (shape.getNodeType())
            {
            case coal::GEOM_HALFSPACE:
            {
                const auto& h = static_cast<const coal::Halfspace&>(shape);
                return aabb_to_plane(h.n, h.d, false, g, box);
            }
            case coal::GEOM_PLANE:
            {
                const auto& p = static_cast<const coal::Plane&>(shape);
                return aabb_to_plane(p.n, p.d, true, g, box);
            }
            default: // checked in Release too (assert is not)
                throw std::logic_error("compute_broadphase: a geometry without a finite AABB must be a Halfspace or a Plane");
            }
        }
    } // namespace

    void compute_broadphase(const CollisionModel& cm, CollisionData& out, double margin)
    {
        out.broadphase_active_pairs.clear();
        out.broadphase_active_pair_index.clear();
        auto plane_pair_kept = [&](const ContactPair& pr) {
            // exactly one is unbounded (env-env is filtered out of cm.pairs)
            const int plane_idx = out.has_aabb[pr.A] ? pr.B : pr.A;
            const int other_idx = out.has_aabb[pr.A] ? pr.A : pr.B;
            return aabb_to_unbounded(*cm.geometries[plane_idx].shape, out.world_g[plane_idx], out.world_aabb[other_idx]) <= margin;
        };
        auto pair_kept = [&](const ContactPair& pr) {
            if (out.has_aabb[pr.A] && out.has_aabb[pr.B])
                return overlaps(out.world_aabb[pr.A].expanded(margin), out.world_aabb[pr.B]);
            return plane_pair_kept(pr);
        };

        const size_t n = cm.geometries.size();
        // The sweep costs ~ n log n plus the x-overlapping candidates (up to n^2 / 2
        // when the geometries line up across x); with few allowed pairs (e.g. one rod
        // against the environment, no self-contact) the all-pairs loop is cheaper.
        const double n_log_n = static_cast<double>(n) * std::log2(static_cast<double>(std::max<size_t>(n, 2)));
        const bool sweep = static_cast<double>(cm.pairs.size()) > 2.0 * n_log_n;
        if (!sweep || out.pair_table_num_pairs != cm.pairs.size() || out.pair_table.size() != n * n)
        {
            // few pairs, or pairs changed after CollisionData::resize: test every pair
            for (size_t pi = 0; pi < cm.pairs.size(); ++pi)
                if (pair_kept(cm.pairs[pi]))
                {
                    out.broadphase_active_pairs.push_back(cm.pairs[pi]);
                    out.broadphase_active_pair_index.push_back(static_cast<int>(pi));
                }
            return;
        }

        // Sort and sweep on x over the finite boxes: only geometries whose x intervals
        // (one grown by the margin) overlap are tested, and only if they are a pair.
        // The kept pair indices are sorted, so the output (and everything keyed by
        // its order) is exactly the all-pairs loop's.
        // Warm start (CollisionData::warmstart): re-sort the previous order by
        // insertion, near O(n) when the boxes move little between steps; a full sort
        // when the set of finite boxes changed (or on the first step).
        out.sweep_keep.clear();
        auto lo_x = [&](int p) { return out.world_aabb[p].lo.x(); };
        bool reuse = out.warmstart && out.sweep_order_valid;
        if (reuse)
        {
            size_t finite = 0;
            for (size_t p = 0; p < n; ++p) finite += out.has_aabb[p] ? 1 : 0;
            reuse = finite == out.sweep_order.size();
            for (size_t i = 0; reuse && i < out.sweep_order.size(); ++i)
                reuse = out.has_aabb[out.sweep_order[i]] != 0;
        }
        if (reuse)
            for (size_t i = 1; i < out.sweep_order.size(); ++i)
            {
                const int key = out.sweep_order[i];
                const double kx = lo_x(key);
                size_t j = i;
                for (; j > 0 && lo_x(out.sweep_order[j - 1]) > kx; --j)
                    out.sweep_order[j] = out.sweep_order[j - 1];
                out.sweep_order[j] = key;
            }
        else
        {
            out.sweep_order.clear();
            for (size_t p = 0; p < n; ++p)
                if (out.has_aabb[p])
                    out.sweep_order.push_back(static_cast<int>(p));
            std::sort(out.sweep_order.begin(), out.sweep_order.end(), [&](int a, int b) { return lo_x(a) < lo_x(b); });
        }
        out.sweep_order_valid = true;
        const size_t m = out.sweep_order.size();
        for (size_t i = 0; i < m; ++i)
        {
            const int a = out.sweep_order[i];
            const Aabb grown = out.world_aabb[a].expanded(margin);
            for (size_t k = i + 1; k < m; ++k)
            {
                const int b = out.sweep_order[k];
                if (out.world_aabb[b].lo.x() > grown.hi.x())
                    break;
                const int pi = out.pair_table[static_cast<size_t>(a) * n + static_cast<size_t>(b)];
                if (pi >= 0 && overlaps(grown, out.world_aabb[b]))
                    out.sweep_keep.push_back(pi);
            }
        }
        for (int pi : out.plane_pairs)
            if (plane_pair_kept(cm.pairs[pi]))
                out.sweep_keep.push_back(pi);
        std::sort(out.sweep_keep.begin(), out.sweep_keep.end());
        for (int pi : out.sweep_keep)
        {
            out.broadphase_active_pairs.push_back(cm.pairs[pi]);
            out.broadphase_active_pair_index.push_back(pi);
        }
    }

    namespace
    {
        // Downsample an (ordered, convex) contact-patch polygon to at most
        // ContactResult::MAX_MANIFOLD_POINTS points by taking every stride-th
        // vertex -- ContactResult's manifold array is fixed-size (line = 2
        // endpoints, patch = 4 corners).
        // Coal can return more points for curved or multi-sided contact areas.
        // Evenly-spaced subsampling keeps a reasonable convex approximation;
        // a proper inscribed-subpatch reduction is a possible follow-up if needed.
        int fill_manifold_points(const coal::ContactPatch& patch, const Matrix3d& Ra, const Vector3d& ta,
                               int max_points, ContactResult& c)
        {
            const int n = static_cast<int>(patch.size());
            if (n <= 0)
                return 0;
            const int n_points = std::min(n, std::clamp(max_points, 1, ContactResult::MAX_MANIFOLD_POINTS));
            const double stride = static_cast<double>(n) / static_cast<double>(n_points);
            for (int k = 0; k < n_points; ++k)
            {
                const int idx = std::min(n - 1, static_cast<int>(k * stride));
                const Vector3d p_world = patch.getPoint(static_cast<size_t>(idx));
                c.manifold_points[k] = Ra.transpose() * (p_world - ta);
            }
            return n_points;
        }
    } // namespace

    void compute_narrowphase(const CollisionModel& cm, CollisionData& out, const NarrowphaseOptions& npo)
    {
        if (out.contacts.size() != cm.pairs.size())
            throw std::invalid_argument("compute_narrowphase: CollisionData not sized for this CollisionModel");

        coal::CollisionRequest creq;
        creq.num_max_contacts = 1; // one gap/normal/witness per pair, matching the existing contract;
        creq.enable_contact = true; // the manifold (when requested) comes from a separate computeContactPatch call
        creq.security_margin = npo.security_margin;

        // Keep Coal's default curved-shape sampling (12). manifold_K only caps
        // how many sampled patch vertices are retained; lower sampling starves
        // cylinder contacts of support points and worsens the manifold.
        coal::ContactPatchRequest preq(1, coal::ContactPatch::default_preallocated_size);

        // The GJK warm start is keyed by the pair's index in cm.pairs, so it runs only
        // when broadphase_active_pair_index is filled alongside the active pairs
        // (compute_broadphase does; a caller that sets the active pairs itself gets cold GJK).
        const bool use_guess = out.warmstart
            && out.broadphase_active_pair_index.size() == out.broadphase_active_pairs.size()
            && out.gjk_guess_valid.size() == cm.pairs.size();
        auto narrow_pair = [&](size_t i, coal::CollisionRequest& creq, coal::CollisionResult& cres,
                              coal::ContactPatchResult& pres)
        {
            const ContactPair& pr = out.broadphase_active_pairs[i];
            const int pi = use_guess ? out.broadphase_active_pair_index[i] : -1;
            ContactResult& c = out.contacts[i];
            c.clear_for_solve();

            const coal::CollisionGeometry* sa = cm.geometries[pr.A].shape.get();
            const coal::CollisionGeometry* sb = cm.geometries[pr.B].shape.get();
            const Matrix4d& ga = out.world_g[pr.A];
            const Matrix4d& gb = out.world_g[pr.B];
            const Matrix3d Ra = ga.block<3, 3>(0, 0);
            const Vector3d ta = ga.block<3, 1>(0, 3);
            const coal::Transform3s tfa(Ra, ta);
            const coal::Transform3s tfb(Matrix3d(gb.block<3, 3>(0, 0)), Vector3d(gb.block<3, 1>(0, 3)));

            cres.clear();
            // GJK warm start (CollisionData::warmstart): this pair's last search
            // direction and support vertices; the result is the same up to GJK's tolerance
            const bool warm = pi >= 0 && out.gjk_guess_valid[pi];
            creq.gjk_initial_guess = warm ? coal::GJKInitialGuess::CachedGuess : coal::GJKInitialGuess::DefaultGuess;
            if (warm)
            {
                creq.cached_gjk_guess = out.gjk_guess[pi];
                creq.cached_support_func_guess = out.gjk_support_guess[pi];
            }
            coal::collide(sa, tfa, sb, tfb, creq, cres);
            if (pi >= 0)
            {
                out.gjk_guess[pi] = cres.cached_gjk_guess;
                out.gjk_support_guess[pi] = cres.cached_support_func_guess;
                out.gjk_guess_valid[pi] = out.gjk_guess[pi].allFinite() && out.gjk_guess[pi].squaredNorm() > 0.0;
            }
            c.in_contact = cres.numContacts() > 0;
            if (!c.in_contact)
                return;

            const coal::Contact& ct = cres.getContact(0);
            // Coal's penetration_depth is a signed distance -- positive when
            // apart, negative when penetrating 
            c.gap = ct.penetration_depth;
            // Coal keeps the pair order: normal already points A -> B.
            c.normal = Ra.transpose() * Vector3d(ct.normal); // world -> geometry A's frame
            c.witness   = Ra.transpose() * (Vector3d(ct.pos) - ta);
            c.witness_A = Ra.transpose() * (Vector3d(ct.nearest_points[0]) - ta);
            c.witness_B = Ra.transpose() * (Vector3d(ct.nearest_points[1]) - ta);

            if (npo.manifold)
            {
                pres.clear();
                coal::computeContactPatch(sa, tfa, sb, tfb, cres, preq, pres);
                if (pres.numContactPatches() > 0)
                {
                    const coal::ContactPatch& patch = pres.getContactPatch(0);
                    c.n_manifold_points = fill_manifold_points(patch, Ra, ta, npo.manifold_K, c);
                    // Dimension describes the full patch, even when the caller
                    // retains only one or two of its support points.
                    c.contact_manifold_dim = (patch.size() >= 3) ? 2 : (patch.size() == 2 ? 1 : 0);

                    // For shared-edge/shared-face contacts, the raw GJK/EPA
                    // normal and depth can be poorly conditioned. Prefer the
                    // patch solver's values for every manifold point.
                    //
                    // ContactPatch::penetration_depth already uses gap's
                    // convention: >0 apart and <0 penetrating.
                    c.gap = patch.penetration_depth;
                    c.normal = Ra.transpose() * patch.getNormal();
                }
            }
        };
        const int n_pairs = static_cast<int>(out.broadphase_active_pairs.size());
        // independent per pair: OpenMP over out.threads (16 pairs or more). Coal's
        // results are thread_local: allocated once per thread, not per call.
        if (out.threads > 1 && n_pairs >= 16)
        {
            #pragma omp parallel num_threads(out.threads)
            {
                thread_local coal::CollisionResult cres_thread;
                thread_local coal::ContactPatchResult pres_thread(preq);
                coal::CollisionRequest creq_thread = creq; // per thread: the guess fields are set per pair
                #pragma omp for schedule(static)
                for (int i = 0; i < n_pairs; ++i)
                    narrow_pair(static_cast<size_t>(i), creq_thread, cres_thread, pres_thread);
            }
        }
        else
        {
            thread_local coal::CollisionResult cres;
            thread_local coal::ContactPatchResult pres(preq);
            for (int i = 0; i < n_pairs; ++i)
                narrow_pair(static_cast<size_t>(i), creq, cres, pres);
        }
    }

} // namespace sorosimpp
