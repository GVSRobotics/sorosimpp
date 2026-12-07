#include "sorosimpp/algorithms/contact/ConstraintSolver.hpp"
#include "ConstraintSolverInternal.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/math/LieBrary.hpp"

using namespace std;
using namespace Eigen;

namespace
{
    // Sizes the NCP-ADMM row buffers for blocks of width bw (3: Coulomb only,
    // 6: with rolling/spin rows) on every contact of the pool, plus the closure
    // rows. A stored Anderson history keeps its column count.
    void size_ncp_rows(sorosimpp::ConstraintWorkspace& cws, int n_dof, int bw)
    {
        using namespace Eigen;
        const int mc = static_cast<int>(cws.ncp_mu.size());
        const int rows = bw * mc + cws.n_model_rows;
        cws.ncp_block_cap = bw;
        cws.ncp_J_local.resize(rows, n_dof);
        cws.ncp_AinvJ_t.resize(n_dof, rows);
        cws.ncp_scratch_qd.resize(n_dof);
        cws.ncp_G.resize(rows, rows);
        cws.ncp_G_R_eta.resize(rows, rows);
        cws.ncp_Ma.resize(rows, rows);
        cws.ncp_Rdiag.resize(rows);
        cws.ncp_gbias.resize(rows);
        cws.ncp_f.resize(rows); cws.ncp_y.resize(rows); cws.ncp_z.resize(rows);
        cws.ncp_f_prev.resize(rows); cws.ncp_y_prev.resize(rows); cws.ncp_z_prev.resize(rows);
        cws.ncp_s.resize(rows); cws.ncp_rhs.resize(rows);
        cws.ncp_shifted.resize(rows); cws.ncp_r_prim.resize(rows); cws.ncp_r_dual.resize(rows);
        cws.ncp_pol_GP.resize(rows, rows);
        cws.ncp_pol_A.resize(rows, rows); cws.ncp_pol_N.resize(rows, rows);
        cws.ncp_pol_X.resize(rows); cws.ncp_pol_B.resize(rows); cws.ncp_pol_R.resize(rows);
        cws.ncp_pol_Y.resize(rows); cws.ncp_pol_sig.resize(rows); cws.ncp_pol_Z.resize(rows); cws.ncp_pol_gam.resize(rows);
        cws.ncp_pol_mode.resize(mc + cws.n_model_rows);
        cws.ncp_pol_Eq.resize(rows); cws.ncp_pol_Yu.resize(rows);
        cws.ncp_lanczos_V.resize(rows);
        cws.ncp_lanczos_W.resize(rows);
        cws.ncp_lanczos_V_prev.resize(rows);
        if (cws.ncp_aa_F.cols() > 0)
        {
            cws.ncp_aa_F.setZero(rows, cws.ncp_aa_F.cols());
            cws.ncp_aa_Z.setZero(rows, cws.ncp_aa_Z.cols());
            cws.ncp_aa_dZ.setZero(rows, cws.ncp_aa_dZ.cols());
            cws.ncp_aa_M.setZero(rows, cws.ncp_aa_M.cols());
        }
    }

    // Shared by ConstraintWorkspace::resize and ::resize_reduced
    void size_constraint_workspace(sorosimpp::ConstraintWorkspace& cws, int n_dof, int max_contacts,
                              int n_model_rows, int ncp_block_width)
    {
        using namespace sorosimpp;
        using namespace Eigen;

        cws.n_dof = n_dof;
        cws.n_model_rows = n_model_rows;
        cws.row_J.setZero(n_model_rows, n_dof);
        cws.row_b.setZero(n_model_rows);
        cws.row_impulse.setZero(n_model_rows);
        cws.icf_XR.setZero(n_dof, n_model_rows);
        cws.row_one_sided.assign(n_model_rows, 0);
        cws.row_Rinv.setZero(n_model_rows);
        cws.row_residual.setZero(n_model_rows);
        cws.row_scaled.setZero(n_model_rows);
        cws.row_direction.setZero(n_model_rows);
        cws.row_W.setZero(n_model_rows, n_dof);
        cws.row_AinvJt.setZero(n_dof, n_model_rows);
        cws.row_llt.compute(MatrixXd::Identity(n_dof, n_dof));
        {
            const size_t mcs = static_cast<size_t>(max_contacts < 1 ? 1 : max_contacts);
            cws.ncp_prev_pair.assign(mcs, -1);
            cws.ncp_prev_used.assign(mcs, 0);
            cws.ncp_prev_witness.assign(mcs, Vector3d::Zero());
            cws.ncp_prev_impulse.assign(mcs, Vector3d::Zero());
            cws.ncp_prev_moment_impulse.assign(mcs, Vector3d::Zero());
            cws.ncp_n_prev = 0;
        }
        cws.ncp_rho_warm = -1.0;
        cws.ncp_p_warm = 0.0;

        // Preallocate the contact pool and Jacobians; excess contacts are clamped.
        cws.active_pool.resize(static_cast<size_t>(max_contacts < 1 ? 1 : max_contacts));
        for (ContactConstraint& cc : cws.active_pool)
        {
            cc.Jc.resize(3, n_dof);
            cc.Jcw.resize(3, n_dof);
        }
        cws.n_active = 0;
        cws.n_dropped = 0;

        cws.A.resize(n_dof, n_dof);
        cws.H.resize(n_dof, n_dof);
        cws.A_const.resize(n_dof, n_dof);
        cws.a_const_dt = -1.0;
        cws.r.resize(n_dof);
        cws.dqd.resize(n_dof);
        cws.qd.resize(n_dof);
        cws.qd_trial.resize(n_dof);
        cws.qd_free.resize(n_dof);
        cws.qd_rel.resize(n_dof);
        cws.qd_prev.resize(n_dof);
        cws.qd_prev_valid = false;
        cws.r_trial.resize(n_dof);
        cws.J_A.resize(6, n_dof);
        cws.J_B.resize(6, n_dof);
        cws.J_rel.resize(6, n_dof);
        cws.R_Jc.resize(3, n_dof);
        cws.s_equil.resize(n_dof);
        cws.r_equil.resize(n_dof);
        cws.A_delta.resize(n_dof);
        {
            const int mcs = max_contacts < 1 ? 1 : max_contacts;
            cws.icf_AinvJ.resize(n_dof, 6 * mcs);
            cws.icf_Vd.resize(6 * mcs, n_dof);
            cws.icf_AinvJ_ready.assign(static_cast<size_t>(2 * mcs), 0);
            cws.icf_U.resize(n_dof, n_dof);
            cws.icf_S.resize(n_dof, n_dof);
            cws.icf_y.resize(n_dof);
            cws.icf_t.resize(n_dof);
        }
        cws.icf_scale.setOnes(n_dof);
        cws.icf_fact_valid = cws.icf_fact_fresh = false;
        {
            const size_t mcs = static_cast<size_t>(max_contacts < 1 ? 1 : max_contacts);
            cws.ls_vc0.assign(mcs, Vector3d::Zero());
            cws.icf_vc.assign(mcs, Vector3d::Zero());
            cws.icf_gamma.assign(mcs, Vector3d::Zero());
            cws.icf_w.assign(mcs, Vector3d::Zero());
            cws.icf_m.assign(mcs, Vector3d::Zero());
            cws.icf_G.assign(mcs, Matrix3d::Zero());
            cws.icf_Gw.assign(mcs, Matrix3d::Zero());
            cws.ls_dvc.assign(mcs, Vector3d::Zero());
            cws.ls_w0.assign(mcs, Vector3d::Zero());
            cws.ls_dw.assign(mcs, Vector3d::Zero());
            cws.velocity_bias.reserve(mcs);
            cws.omega_bias.reserve(mcs);
        }

        // NCP-ADMM scratch, ncp_block_width-row blocks.
        const int mc = max_contacts < 1 ? 1 : max_contacts;
        cws.ncp_R_local.assign(static_cast<size_t>(mc), Matrix3d::Identity());
        cws.ncp_mu.resize(mc);
        cws.ncp_mu_roll.resize(mc);
        cws.ncp_mu_spin.resize(mc);
        cws.ncp_roll_scale.resize(mc);
        cws.ncp_spin_scale.resize(mc);
        cws.ncp_r_comp.resize(mc);
        cws.ncp_lanczos_alpha.resize(ConstraintWorkspace::NCP_LANCZOS_CAP);
        cws.ncp_lanczos_beta.resize(ConstraintWorkspace::NCP_LANCZOS_CAP);
        size_ncp_rows(cws, n_dof, ncp_block_width == 6 ? 6 : 3);
    }
} // namespace

namespace sorosimpp
{
    using namespace internal;

    // Sizes this workspace for the real model (all its dof).
    void ConstraintWorkspace::resize(const Linkage& model, int max_contacts, int ncp_block_width)
    {
        // Rows [closures | bilateral cables | joint limits | unilateral cables]; the
        // last two one-sided.
        const int n_eq = model.num_closure_rows() + model.num_bilateral_length_actuators();
        const int n_constraints = n_eq + model.num_joint_limits() + model.num_unilateral_length_actuators();
        size_constraint_workspace(*this, model.dof(), max_contacts, n_constraints, ncp_block_width);
        for (int i = n_eq; i < n_constraints; ++i)
            row_one_sided[i] = 1;

        // Cache the DAE index split -- pure copy of model-derived
        // data, so it never changes across steps.
        dae_index.free_dofs = model.dof_partition.free_dofs;
        dae_index.driven_dofs = model.dof_partition.driven_dofs;
        dae_index.given_inputs = model.dof_partition.given_inputs;
        dae_index.solved_inputs = model.dof_partition.solved_inputs;
        qd_free_k.resize(static_cast<int>(dae_index.driven_dofs.size()));


        // Build the null-space-projection companion only when the model has
        // motion-controlled dof; dropped otherwise, so a model that
        // loses its known dof doesn't carry stale scratch around.
        if (!dae_index.driven_dofs.empty())
        {
            reduced = std::make_unique<ConstraintWorkspace>();
            reduced->resize_reduced(static_cast<int>(dae_index.free_dofs.size()), max_contacts,
                                   n_constraints, ncp_block_width);
        }
        else
        {
            reduced.reset();
        }
    }

    // Sizes this workspace as a smaller, model-less companion (n_u dof only).
    void ConstraintWorkspace::resize_reduced(int n_u, int max_contacts, int n_model_rows, int ncp_block_width)
    {
        size_constraint_workspace(*this, n_u, max_contacts, n_model_rows, ncp_block_width);

        dae_index.free_dofs.resize(n_dof);
        dae_index.solved_inputs.resize(n_dof);
        for (int i = 0; i < n_dof; ++i)
        {
            dae_index.free_dofs[i] = i;
            dae_index.solved_inputs[i] = i;
        }
        dae_index.driven_dofs.clear();
        dae_index.given_inputs.clear();
    }

    void assemble_contact_constraints(const Linkage& model, const LinkageData& data_q0,
                                    const CollisionModel& cm, const CollisionData& cd,
                                    ConstraintWorkspace& cws, const VectorXd* qd_start)
    {
        if (cws.n_dof != model.dof())
            throw std::invalid_argument("assemble_contact_constraints: ConstraintWorkspace not sized for this model");

        // Fill the first n_act pool slots; cws.n_active = n_act at the end. The pool and
        // every slot's Jc / Jcw were sized to max_contacts in resize(), so this
        // never allocates. A step with more contacts than the pool holds is
        // clamped -- the extra are dropped for that step.
        const size_t cap = cws.active_pool.size();
        size_t n_act = 0;
        bool overflow = false;

        for (size_t i = 0; i < cd.broadphase_active_pairs.size() && !overflow; ++i)
        {
            const ContactResult& c = cd.contacts[i];
            if (!c.in_contact)
                continue;

            const ContactPair& pr = cd.broadphase_active_pairs[i];
            const int pair_idx = (i < cd.broadphase_active_pair_index.size()) ? cd.broadphase_active_pair_index[i] : -1;

            const Matrix4d g_AB = inverse_SE3(cd.world_g[pr.A]) * cd.world_g[pr.B]; // B in A's frame
            geometry_body_jacobian(cm, data_q0, cd, pr.A, cws.J_A);
            geometry_body_jacobian(cm, data_q0, cd, pr.B, cws.J_B);

            // J_rel: relative twist of B wrt A, expressed in A's frame.
            cws.J_rel.noalias() = Adjoint_SE3(g_AB) * cws.J_B;
            cws.J_rel -= cws.J_A;

            // Normal and depth are one-per-pair (the narrowphase reports a single
            // gap / normal, not a per-point profile); only the support point varies.
            const Vector3d n = c.normal.normalized();
            const double depth0 = -c.gap; // gap > 0 apart -> depth < 0; penetrating -> depth > 0

            // Support points for this pair come straight from the narrowphase: a reported
            // line/patch manifold (contact_manifold_dim > 0) contributes its
            // sample points; otherwise the single narrowphase witness x*.
            const bool use_manifold = c.contact_manifold_dim > 0 && c.n_manifold_points > 0;
            const int n_points = use_manifold ? c.n_manifold_points : 1;

            for (int k = 0; k < n_points; ++k)
            {
                if (n_act >= cap)
                {
                    overflow = true;
                    break;
                }
                const Vector3d x = use_manifold ? c.manifold_points[k] : c.witness;

                ContactConstraint& cc = cws.active_pool[n_act++];
                cc.pair     = pair_idx;
                cc.geometry_A  = pr.A;
                cc.geometry_B  = pr.B;
                cc.pair2    = -1;
                cc.material_A    = cm.geometries[pr.A].material ? &*cm.geometries[pr.A].material : nullptr;
                cc.material_B    = cm.geometries[pr.B].material ? &*cm.geometries[pr.B].material : nullptr;
                cc.material_pair = (pair_idx >= 0 && pair_idx < static_cast<int>(cm.pair_override.size()) &&
                               cm.pair_override[pair_idx])
                                  ? &*cm.pair_override[pair_idx] : nullptr;
                cc.witness  = x;
                cc.normal   = n;
                cc.depth0   = depth0;
                cc.gamma_n0 = 0.0;

                // vc = velocity of B relative to A at the common contact point x,
                // in A's frame: vc = [ -tilde(x) | I ] * J_rel * qd.
                const Matrix3d Xt = skew(x);
                cc.Jc.noalias()  = -Xt * cws.J_rel.topRows<3>();
                cc.Jc.noalias() +=        cws.J_rel.bottomRows<3>();

                // omega = relative angular velocity at the contact, B rel A,
                // A's frame (point-independent): omega = J_rel[0:3] * qd.
                cc.Jcw = cws.J_rel.topRows<3>();
            }
        }

        // Count what the full pool dropped (only when it is full: no cost otherwise).
        cws.n_dropped = 0;
        if (overflow)
        {
            for (size_t i = 0; i < cd.broadphase_active_pairs.size(); ++i)
            {
                const ContactResult& c = cd.contacts[i];
                if (c.in_contact)
                    cws.n_dropped += (c.contact_manifold_dim > 0 && c.n_manifold_points > 0) ? c.n_manifold_points : 1;
            }
            cws.n_dropped -= n_act;
        }
        cws.n_active = n_act; // pool storage (and every slot's buffers) retained as-is

        // ---- Junction merge (see ConstraintWorkspace::junction_merge_tol) ----
        // Contacts P (geometries A,C) and Q (B,C), A,B adjacent (geometries_adjacent),
        // |x_P - x_Q|_world <= tol, n_P.n_Q >= 0.99 (both in C's frame), merge to
        //   Jc = (Jc_P + Jc_Q)/2,  Jcw = (Jcw_P + Jcw_Q)/2,  x = (x_P + x_Q)/2,
        //   n = unit(n_P + n_Q),  depth0 = mean.
        if (cws.junction_merge_tol > 0.0)
        {
            // Re-express cc with c as geometry_A (c was geometry B, s the other body):
            //   g_cs = g_c^-1 g_s,  R = R_cs,  p = p_cs
            //   Jc' = -R Jc,  Jcw' = -R Jcw,  n' = -R n,  x' = R x + p
            // (minus: "c relative to s" becomes "s relative to c").
            auto to_frame_of = [&](ContactConstraint& cc, int c) {
                if (cc.geometry_A == c)
                    return;
                const int s_ = cc.geometry_A;
                const Matrix4d g_cs = inverse_SE3(cd.world_g[c]) * cd.world_g[s_];
                const Matrix3d R_cs = g_cs.topLeftCorner<3, 3>();
                cws.R_Jc.noalias() = -R_cs * cc.Jc;
                cc.Jc = cws.R_Jc;
                cws.R_Jc.noalias() = -R_cs * cc.Jcw;
                cc.Jcw = cws.R_Jc;
                cc.normal = -(R_cs * cc.normal);
                cc.witness = R_cs * cc.witness + g_cs.topRightCorner<3, 1>();
                std::swap(cc.geometry_A, cc.geometry_B);
            };
            auto world_point = [&](const ContactConstraint& cc) {
                const Matrix4d& g = cd.world_g[cc.geometry_A];
                return Vector3d(g.topLeftCorner<3, 3>() * cc.witness + g.topRightCorner<3, 1>());
            };
            const double tol = cws.junction_merge_tol;
            for (size_t p = 0; p < n_act; ++p)
            {
                for (size_t q = p + 1; q < n_act; ++q)
                {
                    ContactConstraint& P = cws.active_pool[p];
                    ContactConstraint& Q = cws.active_pool[q];
                    if (P.pair2 >= 0 || Q.pair2 >= 0 || P.pair == Q.pair)
                        continue;
                    // shared body c and the two other sides
                    int c = -1, sp = -1, sq = -1;
                    if (P.geometry_A == Q.geometry_A)      { c = P.geometry_A; sp = P.geometry_B; sq = Q.geometry_B; }
                    else if (P.geometry_A == Q.geometry_B) { c = P.geometry_A; sp = P.geometry_B; sq = Q.geometry_A; }
                    else if (P.geometry_B == Q.geometry_A) { c = P.geometry_B; sp = P.geometry_A; sq = Q.geometry_B; }
                    else if (P.geometry_B == Q.geometry_B) { c = P.geometry_B; sp = P.geometry_A; sq = Q.geometry_A; }
                    else continue;
                    if (!geometries_adjacent(model, cm, sp, sq))
                        continue;
                    if ((world_point(P) - world_point(Q)).norm() > tol)
                        continue;
                    to_frame_of(P, c);
                    to_frame_of(Q, c);
                    if (P.normal.dot(Q.normal) < 0.99) // same surface normal only
                        continue;
                    P.Jc += Q.Jc;  P.Jc *= 0.5;
                    P.Jcw += Q.Jcw;  P.Jcw *= 0.5;
                    P.witness = 0.5 * (P.witness + Q.witness);
                    P.normal  = (P.normal + Q.normal).normalized();
                    P.depth0  = 0.5 * (P.depth0 + Q.depth0);
                    P.pair2 = Q.pair;
                    // remove Q: swap with the last active slot (buffers swap, no alloc)
                    std::swap(cws.active_pool[q], cws.active_pool[n_act - 1]);
                    --n_act;
                    break; // P is merged; move to the next P
                }
            }
            cws.n_active = n_act;
        }

        // Evaluate on the full known state, after merging transformed rows.
        // The free predictor and the prescribed next-step velocities are not qd_n.
        const VectorXd& qd_n = qd_start ? *qd_start : data_q0.qd;
        for (ContactConstraint& cc : cws.active())
        {
            const Vector3d vc0 = cc.Jc * qd_n;
            cc.vn0 = cc.normal.dot(vc0);
        }
    }

    Vector6d net_contact_wrench(std::span<const ContactForceSample> samples, std::span<const int> geometries,
                              const Vector3d& about)
    {
        Vector6d w = Vector6d::Zero();
        const auto in_set = [&](int g) { return std::find(geometries.begin(), geometries.end(), g) != geometries.end(); };
        for (const ContactForceSample& s : samples)
        {
            const double sign = (in_set(s.geometry_B) ? 1.0 : 0.0) - (in_set(s.geometry_A) ? 1.0 : 0.0);
            if (sign == 0.0) continue;
            w.head<3>() += sign * (s.moment + (s.point - about).cross(s.force));
            w.tail<3>() += sign * s.force;
        }
        return w;
    }

    void internal::resolve_contact_params(const ContactParams& fallback, ConstraintWorkspace& cws)
    {
        for (ContactConstraint& cc : cws.active())
        {
            if (cc.material_pair)
                cc.params = *cc.material_pair;
            else if (cc.material_A || cc.material_B)
                cc.params = combine_contact_params(cc.material_A ? *cc.material_A : fallback,
                                                 cc.material_B ? *cc.material_B : fallback);
            else
                cc.params = fallback;
        }
    }

    namespace
    {
        // A = M + dt*D + dt^2*K (frozen at q_free); dt*D + dt^2*K is constant for a
        // fixed dt, cached in cws.A_const/a_const_dt and rebuilt only when dt
        // changes. Writes cws.A. Shared by both solvers.
        void assemble_step_matrix(const Linkage& model, double dt, const MatrixXd& M, ConstraintWorkspace& cws)
        {
            if (cws.a_const_dt != dt || cws.a_const_damped != model.is_damped)
            {
                cws.A_const.setZero();
                if (model.is_damped)
                    cws.A_const.noalias() += dt * model.D;
                cws.A_const.noalias() += (dt * dt) * model.K;
                cws.a_const_dt = dt;
                cws.a_const_damped = model.is_damped;
            }
            if (cws.step_A)
            {
                cws.A = *cws.step_A; // the step's H, elastic straight cables included
                return;
            }
            cws.A = M;
            cws.A.noalias() += cws.A_const;
        }

        // ---- Null-space projection ----------
        // Reduce qd[k] == qd_free[k] to free coordinates, folding known
        // contributions into velocity/omega biases. The caller solves cws_u,
        // then restores the full system with unproject_contact_system().
        void project_contact_system(const Linkage::DofPartition& idx, const MatrixXd& A,
                                  const VectorXd& qd_free, ConstraintWorkspace& cws_full, ConstraintWorkspace& cws_u,
                                  vector<Vector3d>& velocity_bias, vector<Vector3d>& omega_bias)
        {
            const int n_u = static_cast<int>(idx.free_dofs.size());
            const int n_k = static_cast<int>(idx.driven_dofs.size());
            const int n_contacts = static_cast<int>(cws_full.active().size());
            assert(n_contacts <= static_cast<int>(cws_u.active_pool.size()) && "cws_u not sized for this many contacts");
            cws_u.n_active = static_cast<size_t>(n_contacts);

            for (int r = 0; r < n_u; ++r)
                for (int c = 0; c < n_u; ++c)
                    cws_u.A(r, c) = A(idx.free_dofs[r], idx.free_dofs[c]);

            for (int r = 0; r < n_u; ++r)
                cws_u.qd_free(r) = qd_free(idx.free_dofs[r]);
            VectorXd& qd_free_k = cws_full.qd_free_k;
            for (int r = 0; r < n_k; ++r)
                qd_free_k(r) = qd_free(idx.driven_dofs[r]);

            velocity_bias.resize(static_cast<size_t>(n_contacts)); // within the reserved capacity
            omega_bias.resize(static_cast<size_t>(n_contacts));
            int ci = 0;
            for (const ContactConstraint& cc : cws_full.active())
            {
                ContactConstraint& ccu = cws_u.active_pool[static_cast<size_t>(ci)];
                ccu.pair     = cc.pair;
                ccu.pair2    = cc.pair2;
                ccu.geometry_B  = cc.geometry_B;
                ccu.material_A    = cc.material_A;
                ccu.material_B    = cc.material_B;
                ccu.material_pair = cc.material_pair;
                ccu.params   = cc.params;
                ccu.geometry_A  = cc.geometry_A;
                ccu.witness  = cc.witness;
                ccu.normal   = cc.normal;
                ccu.depth0   = cc.depth0;
                ccu.vn0      = cc.vn0;
                ccu.gamma_n0 = cc.gamma_n0;

                // Angular rows only when this contact has rolling/spin friction
                // the solvers skip them otherwise.
                const bool has_w = cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0;
                for (int r = 0; r < n_u; ++r)
                {
                    ccu.Jc.col(r) = cc.Jc.col(idx.free_dofs[r]);
                    if (has_w)
                        ccu.Jcw.col(r) = cc.Jcw.col(idx.free_dofs[r]);
                }
                Vector3d vb = Vector3d::Zero(), ob = Vector3d::Zero();
                for (int r = 0; r < n_k; ++r)
                {
                    vb += cc.Jc.col(idx.driven_dofs[r]) * qd_free_k(r);
                    if (has_w)
                        ob += cc.Jcw.col(idx.driven_dofs[r]) * qd_free_k(r);
                }
                velocity_bias[static_cast<size_t>(ci)]   = vb;
                omega_bias[static_cast<size_t>(ci)] = ob;
                ++ci;
            }

            // Closure rows on the free dof; the known dof's (fixed) velocities move to b.
            cws_u.n_model_rows = cws_full.n_model_rows;
            std::copy(cws_full.row_one_sided.begin(), cws_full.row_one_sided.end(), cws_u.row_one_sided.begin());
            if (cws_full.n_model_rows > 0)
            {
                for (int r = 0; r < n_u; ++r)
                    cws_u.row_J.col(r) = cws_full.row_J.col(idx.free_dofs[r]);
                cws_u.row_b = cws_full.row_b;
                for (int r = 0; r < n_k; ++r)
                    cws_u.row_b.noalias() -= cws_full.row_J.col(idx.driven_dofs[r]) * qd_free_k(r);
            }

            // Per-pair warm-start state IN: cws_full is the single source of
            // truth (assemble_contact_constraints reads/writes it every step);
            // cws_u is pure per-call scratch for the reduced-dof numerics.
            for (int r = 0; r < n_u; ++r)
                cws_u.icf_scale(r) = cws_full.icf_scale(idx.free_dofs[r]);
            const int n_prev = cws_full.ncp_n_prev;
            std::copy_n(cws_full.ncp_prev_pair.begin(), n_prev, cws_u.ncp_prev_pair.begin());
            std::copy_n(cws_full.ncp_prev_witness.begin(), n_prev, cws_u.ncp_prev_witness.begin());
            std::copy_n(cws_full.ncp_prev_impulse.begin(), n_prev, cws_u.ncp_prev_impulse.begin());
            std::copy_n(cws_full.ncp_prev_moment_impulse.begin(), n_prev, cws_u.ncp_prev_moment_impulse.begin());
            cws_u.ncp_n_prev = n_prev;
            cws_u.step_llt = cws_full.step_llt; // the step factor is the free-dof block's
            cws_u.step_scale = cws_full.step_scale;
        }

        // Reverse of project_contact_system: splices cws_u.qd back into
        // cws_full.qd (known dof unchanged -- never move during contact
        // resolution), copies per-contact impulses, and syncs the per-pair
        // warm-start state back out.
        void unproject_contact_system(const Linkage::DofPartition& idx, const VectorXd& qd_free,
                                    ConstraintWorkspace& cws_full, ConstraintWorkspace& cws_u)
        {
            const int n_u = static_cast<int>(idx.free_dofs.size());

            const int n_prev = cws_u.ncp_n_prev;
            std::copy_n(cws_u.ncp_prev_pair.begin(), n_prev, cws_full.ncp_prev_pair.begin());
            std::copy_n(cws_u.ncp_prev_witness.begin(), n_prev, cws_full.ncp_prev_witness.begin());
            std::copy_n(cws_u.ncp_prev_impulse.begin(), n_prev, cws_full.ncp_prev_impulse.begin());
            std::copy_n(cws_u.ncp_prev_moment_impulse.begin(), n_prev, cws_full.ncp_prev_moment_impulse.begin());
            cws_full.ncp_n_prev = n_prev;
            cws_u.step_llt = nullptr;
            cws_u.step_scale = nullptr;

            cws_full.qd = qd_free;
            for (int r = 0; r < n_u; ++r)
                cws_full.qd(idx.free_dofs[r]) = cws_u.qd(r);
            if (cws_full.n_model_rows > 0)
                cws_full.row_impulse = cws_u.row_impulse;

            int ci = 0;
            for (ContactConstraint& cc : cws_full.active())
            {
                cc.impulse        = cws_u.active_pool[static_cast<size_t>(ci)].impulse;
                cc.moment_impulse = cws_u.active_pool[static_cast<size_t>(ci)].moment_impulse;
                ++ci;
            }
        }
    } // namespace

    void clear_warmstart(ConstraintWorkspace& cws)
    {
        for (ConstraintWorkspace* w : {&cws, cws.reduced.get()})
            if (w)
            {
                w->qd_prev_valid = false; // next ICF solve starts cold
                w->ncp_n_prev = 0;      // next NCP solve: no contact warm start
                w->row_impulse.setZero(); // nor a row warm start
            }
    }

    void reset_solver_history(ConstraintWorkspace& cws)
    {
        clear_warmstart(cws);
        for (ConstraintWorkspace* w : {&cws, cws.reduced.get()})
            if (w)
            {
                w->ncp_rho_warm = -1.0;
                w->ncp_p_warm = 0.0;
                w->ncp_polish_credit = 0.0;
                w->ncp_polish_backoff = 1.0;
                w->icf_fact_valid = w->icf_fact_fresh = false;
            }
    }

    ConstraintSolveStats solve_constraints(const Linkage& model, const ContactParams& params,
                                   double dt, const MatrixXd& M, const VectorXd& qd_free,
                                   ConstraintWorkspace& cws, const ConstraintSolverOptions& opt)
    {
        ConstraintSolveStats st;
        cws.qd = qd_free;
        cws.qd_free = qd_free;
        if (cws.active().empty() && cws.n_model_rows == 0)
        {
            clear_warmstart(cws);
            st.converged = true;
            return st;
        }

        resolve_contact_params(params, cws); // per-contact material (before any projection)
        if (opt.method == ConstraintSolver::IcfLagged)
            for (ContactConstraint& cc : cws.active())
                cc.gamma_n0 = dt * normal_contact_force(cc.params, cc.depth0, cc.vn0).force;
        assemble_step_matrix(model, dt, M, cws); // cws.A = M + dt*D + dt^2*K
        cws.icf_scale = M.diagonal().cwiseInverse().cwiseSqrt(); // ICF convergence scale D

        const Linkage::DofPartition& idx = model.dof_partition;
        const int n_k = static_cast<int>(idx.driven_dofs.size());

        auto to_constraint_solve_stats = [](const NcpAdmmStats& nst) {
            ConstraintSolveStats out;
            out.newton_iterations = nst.iters;
            out.residual = std::max({nst.r_prim, nst.r_dual, nst.r_comp});
            out.converged = nst.converged;
            return out;
        };

        if (n_k == 0)
        {
            // No motion-controlled dof -- no projection needed.
            if (opt.method == ConstraintSolver::IcfLagged)
                return solve_constraints_icf(dt, cws.A, qd_free, cws, opt.icf);
            return to_constraint_solve_stats(solve_constraints_ncp_admm(params, dt, cws.A, qd_free, cws, opt.ncp));
        }

        // n_k > 0 -- project to the null space first (shared step), then
        // dispatch to whichever method was asked for.
        if (!cws.reduced)
            throw std::runtime_error(
                "solve_constraints: cws.reduced not sized for this model -- call cws.resize(model, ...) first");
        ConstraintWorkspace& cws_u = *cws.reduced;

        vector<Vector3d>& velocity_bias = cws.velocity_bias;
        vector<Vector3d>& omega_bias = cws.omega_bias;
        project_contact_system(idx, cws.A, qd_free, cws, cws_u, velocity_bias, omega_bias);

        if (opt.method == ConstraintSolver::IcfLagged)
            st = solve_constraints_icf(dt, cws_u.A, cws_u.qd_free, cws_u, opt.icf, &velocity_bias, &omega_bias);
        else
            st = to_constraint_solve_stats(
                solve_constraints_ncp_admm(params, dt, cws_u.A, cws_u.qd_free, cws_u, opt.ncp, &velocity_bias, &omega_bias));

        unproject_contact_system(idx, qd_free, cws, cws_u);
        return st;
    }

    // ==================== NCP-ADMM (Carpentier/Le Lidec/Montaut 2024) ======

} // namespace sorosimpp
