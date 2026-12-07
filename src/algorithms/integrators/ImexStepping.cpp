#include "sorosimpp/algorithms/integrators/ImexStepping.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include <stdexcept>
#include <vector>

#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/constraints/JointLimits.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"
#include "sorosimpp/algorithms/mechanics/PointWrench.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    // =====================================================================
    //  IMEX (IMplicit Explicit, semi-implicit Euler) 
    // =====================================================================

    void ImexWorkspace::resize(const Linkage& model)
    {
        const int n  = model.dof();
        const int n_u = static_cast<int>(model.dof_partition.free_dofs.size());
        A.resize(n, n);
        rhs.resize(n);
        qd_kp1.resize(n);
        A_uu.resize(n_u, n_u);
        C.setZero(n, n);
        c_dt = -1.0;
        rhs_u.resize(n_u);
        s_equil.resize(n_u);
        qd_u.resize(n_u);
        const int n_lambda = model.num_closure_rows() + model.num_bilateral_length_actuators(); // equality rows
        qd_free.resize(n);
        A_rows.resize(n_lambda, n_u);
        b_rows.resize(n_lambda);
        W.resize(n_u, n_lambda);
        S.resize(n_lambda, n_lambda);
        S_llt.compute(MatrixXd::Identity(n_lambda, n_lambda));
        mu.resize(n_lambda);
        constraint_rows.resize(n_lambda, n);
        const int n_k = static_cast<int>(model.dof_partition.driven_dofs.size());
        p_k.resize(n_k);
        du.resize(n_k);
        B_ku.resize(n_k, n_k);
        B_ku_lu = PartialPivLU<MatrixXd>(n_k);
    }

    void recover_imex_inputs(LinkageData& data, double dt,
                           const DAEKnownUnknown& idx, ImexWorkspace& ws)
    {
        const int n_k = static_cast<int>(idx.driven_dofs.size());
        if (n_k == 0)
            return;
        if (static_cast<int>(idx.solved_inputs.size()) < n_k || ws.B_ku.rows() != n_k)
            throw std::invalid_argument("recover_imex_inputs: call ws.resize(model)");
        // Possible optimization: skip the LU when B_ku is the identity
        // (Euclidean driven joints).
        const VectorXd& qd = data.qd;
        const MatrixXd& B = data.B;
        for (int r = 0; r < n_k; ++r)
        {
            const int k = idx.driven_dofs[r];
            ws.du(r) = (ws.A.row(k).dot(qd) - ws.rhs(k) - ws.p_k(r)) / dt;
            for (int c = 0; c < n_k; ++c)
                ws.B_ku(r, c) = B(k, idx.solved_inputs[c]);
        }
        ws.B_ku_lu.compute(ws.B_ku);
        ws.du = ws.B_ku_lu.solve(ws.du);
        for (int c = 0; c < n_k; ++c)
            data.u(idx.solved_inputs[c]) += ws.du(c);
    }

    void imex_free_velocity(const Linkage& model, LinkageData& data, double dt,
                          const DAEKnownUnknown& idx,
                          const VectorXd& q_n, const VectorXd& qd_n,
                          ImexWorkspace& ws,
                          const VectorXd* q_known,
                          const VectorXd* qd_known,
                          const VectorXd* displacement_command)
    {
        // --- explicit terms, all at the step-start state with qdd = 0 -------
        // inverse_dynamics_backward_mass then fills ID = M*0 - F = -F, and M.
        data.q   = q_n;
        data.qd  = qd_n;
        data.qdd.setZero();
        // Length-controlled u come from the constraint solve, not the predictor.
        for (int u : model.dof_partition.length_inputs)
            data.u(u) = 0.0;

        inverse_dynamics_forward_mass(model, data);  // kinematics + tip-mass subtree (needs global.J, not R/A/Y)
        compute_point_wrenches(model, data, /*jacobians=*/false);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/false);
        compute_actuation_force(model, data);     // tau_a = B(q_n) * u_{n+1}  (u = data.u,
                                                // set by the caller's inputs() at t_{n+1}; B frozen at q_n)
        if (model.num_length_actuators() > 0)
        {
            compute_actuator_lengths(model, data);
            set_displacement_command(model, data, displacement_command);
        }
        inverse_dynamics_backward_mass(model, data); // fills data.M and data.ID (= -F)

        const MatrixXd& M = data.M;
        const std::vector<int>& qu = idx.free_dofs;
        const int n_u = static_cast<int>(qu.size());

        // No prescribed dof (the unknowns are 0..n-1 in order): H and rhs are
        // built straight into the unknown-block buffers, no gather.
        bool all_unknown = idx.driven_dofs.empty() && n_u == model.dof();
        for (int a = 0; all_unknown && a < n_u; ++a)
            all_unknown = qu[a] == a;
        MatrixXd& H = all_unknown ? ws.A_uu : ws.A;
        VectorXd& rhs = all_unknown ? ws.rhs_u : ws.rhs;

        // H = M + dt D + dt^2 K; C = dt D + dt^2 K is constant for a fixed dt
        if (ws.c_dt != dt || ws.c_damped != model.is_damped || ws.C.rows() != model.dof())
        {
            ws.C.setZero(model.dof(), model.dof());
            if (model.is_damped)
                ws.C.noalias() += dt * model.D;
            ws.C.noalias() += (dt * dt) * model.K;
            ws.c_dt = dt;
            ws.c_damped = model.is_damped;
        }
        H = M;
        H += ws.C;
        // Elastic straight cables: their stiffness, semi-implicit like K (force in ID).
        if (!model.straight_actuators.empty())
            add_straight_cable_stiffness(model, data, dt * dt, H);
        if (all_unknown) ws.A = H; // ws.A: the full H, for the constraint solve and recovery

        // rhs = M qd_k + dt ( tau_a - K q_k + F ),   F = -ID
        rhs.noalias()  = M * qd_n;
        rhs.noalias() += dt * data.tau_a;
        rhs.noalias() -= dt * (model.K * q_n);
        rhs.noalias() -= dt * data.ID; // -dt*ID == +dt*F

        // --- prescribed velocity of the known dof at k+1 ------------------
        // Derive velocity from q_known when qd_known is unavailable, matching
        // implicit_euler_DAE_solve's position-primary convention.
        ws.qd_kp1 = qd_n;
        for (int k : idx.driven_dofs)
            ws.qd_kp1(k) = qd_known ? (*qd_known)(k)
                          : q_known  ? ((*q_known)(k) - q_n(k)) / dt
                                     : qd_n(k);

        // --- reduced SPD solve on the unknown block ----------------------
        //   A_uu qd_u^{k+1} = rhs_u - A_uk qd_k^{k+1}
        if (!all_unknown)
            for (int a = 0; a < n_u; ++a)
            {
                double r = ws.rhs(qu[a]);
                for (int k : idx.driven_dofs)
                    r -= ws.A(qu[a], k) * ws.qd_kp1(k);
                ws.rhs_u(a) = r;
                for (int b = 0; b < n_u; ++b)
                    ws.A_uu(a, b) = ws.A(qu[a], qu[b]);
            }

        if (ws.equilibrate)
        {
            ws.s_equil = ws.A_uu.diagonal().cwiseAbs().cwiseMax(1.0e-30).cwiseSqrt();
            ws.A_uu.array().colwise() /= ws.s_equil.array();
            ws.A_uu.array().rowwise() /= ws.s_equil.transpose().array();
            ws.rhs_u.array() /= ws.s_equil.array();
        }
        else
            ws.s_equil.setOnes(n_u);
        ws.llt.compute(ws.A_uu);
        if (ws.llt.info() != Eigen::Success)
            throw std::runtime_error("compute_imex_step: M + dt D + dt^2 K is not positive definite");
        ws.qd_u = ws.llt.solve(ws.rhs_u); // free solve, equilibrated variable y = s .* qd_u
        ws.rows_solved = false;

        ws.qd_free = ws.qd_kp1;
        for (int a = 0; a < n_u; ++a)
            ws.qd_free(qu[a]) = ws.qd_u(a) / ws.s_equil(a);
    }

    void imex_equality_rows(const Linkage& model, LinkageData& data, double dt,
                          const DAEKnownUnknown& idx, ImexWorkspace& ws)
    {
        const int n_cl = model.num_closure_rows();
        const int n_bi = model.num_bilateral_length_actuators();
        const int n_eq = n_cl + n_bi;
        if (n_eq == 0) return;
        if (ws.W.cols() != n_eq)
            throw std::invalid_argument("compute_imex_step: model has equality rows; call ws.resize(model)");
        const std::vector<int>& qu = idx.free_dofs;
        const int n_u = static_cast<int>(qu.size());

        // Rows [closures; bilateral cables] on the unknown block, in y = s .* qd_u:
        // A qd = -e / max(T_BS, dt) (Baumgarte), B^T qd = (l_cmd - l(q_n)) / dt.
        MatrixXd& A_full = ws.constraint_rows;
        if (n_cl > 0)
        {
            closure_velocity(model, data);
            A_full.topRows(n_cl) = data.constraint_jacobian;
            ws.b_rows.head(n_cl).noalias() = (-1.0 / std::max(model.T_BS, dt)) * data.constraint_residual;
        }
        for (int i = 0; i < n_bi; ++i)
        {
            const int u = model.dof_partition.length_inputs[i];
            A_full.row(n_cl + i) = data.B.col(u).transpose();
            ws.b_rows(n_cl + i) = (data.actuator_length_command(u) - data.actuator_lengths(u)) / dt;
        }
        for (int k : idx.driven_dofs)
            ws.b_rows.noalias() -= A_full.col(k) * ws.qd_kp1(k);
        for (int a = 0; a < n_u; ++a)
            ws.A_rows.col(a) = A_full.col(qu[a]) / ws.s_equil(a);

        ws.W = ws.A_rows.transpose();
        ws.llt.solveInPlace(ws.W);
        ws.S.noalias() = ws.A_rows * ws.W;
        ws.S_llt.compute(ws.S);
        if (ws.S_llt.info() != Eigen::Success)
            throw std::runtime_error("compute_imex_step: constraint rows are rank-deficient "
                                     "(constrain a minimal set of components)");
        ws.mu = ws.b_rows;
        ws.mu.noalias() -= ws.A_rows * ws.qd_u;
        ws.S_llt.solveInPlace(ws.mu);
        ws.qd_u.noalias() += ws.W * ws.mu;
        ws.rows_solved = true;
        data.lambda = ws.mu.head(n_cl);
        data.lambda *= (1.0 / dt);
        for (int i = 0; i < n_bi; ++i)
            data.u(model.dof_partition.length_inputs[i]) = ws.mu(n_cl + i) / dt;
    }

    void imex_commit(LinkageData& data, double dt, const DAEKnownUnknown& idx,
                    const VectorXd& q_n, const VectorXd& qd_n, ImexWorkspace& ws,
                    const VectorXd* q_known, const VectorXd* qdd_known)
    {
        const std::vector<int>& qu = idx.free_dofs;
        const int n_u = static_cast<int>(qu.size());
        ws.qd_u.array() /= ws.s_equil.array();

        VectorXd& q   = data.q;
        VectorXd& qd  = data.qd;
        VectorXd& qdd = data.qdd;

        qd = ws.qd_kp1;
        for (int a = 0; a < n_u; ++a)
            qd(qu[a]) = ws.qd_u(a);

        q = q_n;
        q.noalias() += dt * qd;               // unknown dof integrate
        if (q_known)                          // known dof pinned (no drift)
            for (int k : idx.driven_dofs)
                q(k) = (*q_known)(k);

        qdd = qd;
        qdd -= qd_n;
        qdd *= (1.0 / dt);
        if (qdd_known)
            for (int k : idx.driven_dofs)
                qdd(k) = (*qdd_known)(k);

        if (ws.recover_inputs && !idx.driven_dofs.empty())
        {
            // equality-row impulse A' (dt lambda) on the known rows
            for (int r = 0; r < static_cast<int>(idx.driven_dofs.size()); ++r)
                ws.p_k(r) = ws.rows_solved ? ws.constraint_rows.col(idx.driven_dofs[r]).dot(ws.mu) : 0.0;
            recover_imex_inputs(data, dt, idx, ws);
        }
    }

    void compute_imex_step(const Linkage& model, LinkageData& data, double dt,
                         const DAEKnownUnknown& idx,
                         const VectorXd& q_n, const VectorXd& qd_n,
                         ImexWorkspace& ws,
                         const VectorXd* q_known,
                         const VectorXd* qd_known,
                         const VectorXd* qdd_known, const VectorXd* displacement_command)
    {
        if (model.has_unilateral_length_control() || model.num_joint_limits() > 0)
            throw std::invalid_argument("compute_imex_step: unilateral cables and joint limits are inequality rows "
                                        "(imex_step)");
        imex_free_velocity(model, data, dt, idx, q_n, qd_n, ws, q_known, qd_known, displacement_command);
        imex_equality_rows(model, data, dt, idx, ws);
        imex_commit(data, dt, idx, q_n, qd_n, ws, q_known, qdd_known);
    }

    namespace
    {
        void record_frame_forces(const CollisionData& cd, const ConstraintWorkspace& cws, double dt,
                               std::vector<ContactForceSample>& out)
        {
            out.clear();
            out.reserve(cws.active().size()); // one allocation per logged frame
            for (const ContactConstraint& cc : cws.active())
            {
                const Matrix4d& ga = cd.world_g[cc.geometry_A];
                const Matrix3d Ra = ga.block<3, 3>(0, 0);
                ContactForceSample s;
                s.geometry_A = cc.geometry_A;
                s.geometry_B = cc.geometry_B;
                s.point = Ra * cc.witness + ga.block<3, 1>(0, 3);
                s.normal = Ra * cc.normal;
                // Impulses act on geometry B; rotate A's frame -> world and divide
                // by dt to report the force / couple on B.
                s.force  = Ra * (cc.impulse / dt);
                s.moment = Ra * (cc.moment_impulse / dt); // 0 unless mu_roll / mu_spin > 0
                s.depth  = cc.depth0;
                out.push_back(s);
            }
        }

        // Rows [closures | bilateral cables | joint limits | unilateral cables] at q_n,
        // J qd = b (one-sided rows J qd <= b); qd_free: the free velocity (limit restitution).
        void assemble_rows(const Linkage& model, LinkageData& data, double dt, const VectorXd& q_n,
                          const VectorXd& qd_free, ConstraintWorkspace& cws)
        {
            const int n_cl = model.num_closure_rows();
            const int n_bi = model.num_bilateral_length_actuators();
            const int n_limit = model.num_joint_limits();
            const std::vector<int>& lengths = model.dof_partition.length_inputs;
            auto cable_row = [&](int row, int u)
            {
                cws.row_J.row(row) = data.B.col(u).transpose();
                cws.row_b(row) = (data.actuator_length_command(u) - data.actuator_lengths(u)) / dt;
            };
            if (n_cl > 0)
            {
                closure_velocity(model, data);
                cws.row_J.topRows(n_cl) = data.constraint_jacobian;
                cws.row_b.head(n_cl) = data.constraint_residual;
                cws.row_b.head(n_cl) *= -1.0 / std::max(model.T_BS, dt);
            }
            for (int i = 0; i < n_bi; ++i)
                cable_row(n_cl + i, lengths[i]);
            if (n_limit > 0)
                joint_limit_rows(model, q_n, qd_free, dt, cws.row_J.middleRows(n_cl + n_bi, n_limit),
                               cws.row_b.segment(n_cl + n_bi, n_limit));
            for (int i = n_bi; i < model.num_length_actuators(); ++i)
                cable_row(n_cl + n_limit + i, lengths[i]);
        }

        // u, lambda and limit forces from the solved row impulses (same order as assemble_rows).
        void row_outputs(const Linkage& model, LinkageData& data, double dt, const ConstraintWorkspace& cws)
        {
            const int n_cl = model.num_closure_rows();
            const int n_bi = model.num_bilateral_length_actuators();
            const int n_limit = model.num_joint_limits();
            const std::vector<int>& lengths = model.dof_partition.length_inputs;
            if (n_cl > 0)
            {
                data.lambda = cws.row_impulse.head(n_cl);
                data.lambda *= 1.0 / dt;
            }
            for (int i = 0; i < model.num_length_actuators(); ++i)
                data.u(lengths[i]) = cws.row_impulse(n_cl + (i < n_bi ? i : n_limit + i)) / dt;
            if (n_limit > 0)
                joint_limit_forces(model, cws.row_J.middleRows(n_cl + n_bi, n_limit),
                                 cws.row_impulse.segment(n_cl + n_bi, n_limit), dt, data);
        }
    } // namespace

    bool imex_step(const Linkage& model, const CollisionModel* cm, LinkageData& data,
                  CollisionData& cd, ImexWorkspace& iws, ConstraintWorkspace& cws,
                  const DAEKnownUnknown& idx, double dt,
                  const VectorXd& q_n, const VectorXd& qd_n,
                  const VectorXd* q_known, const VectorXd* qd_known, const VectorXd* qdd_known,
                  const ImexStepOptions& opt,
                  ConstraintSolveStats* cstats,
                  std::vector<ContactForceSample>* frame_forces,
                  ImexStepTimings* timings, const VectorXd* displacement_command)
    {
        using Clock = std::chrono::steady_clock;
        Clock::time_point tic;
        if (timings) tic = Clock::now();
        const auto lap = [&](double& bucket) { // adds the time since the last lap
            const Clock::time_point now = Clock::now();
            bucket += std::chrono::duration<double>(now - tic).count();
            tic = now;
        };

        // --- 1. free velocity ------------------------------------------------
        // Its kinematics/mass pass is at q_n and it never re-runs FK, so the
        // geometry and data.M it leaves behind are q_n's.
        imex_free_velocity(model, data, dt, idx, q_n, qd_n, iws, q_known, qd_known, displacement_command);
        if (timings) lap(timings->free_solve);
        if (!iws.qd_free.allFinite())
            return false;

        // --- 2. contacts at q_n (none without contact pairs) -------------------
        if (cm && cm->pairs.empty()) cm = nullptr;
        // Admission uses a flat speculative margin so a pair that is close but
        // not yet overlapping at q_n is not missed; vn0 is at the start-of-step qd_n.
        if (cm)
        {
            cd.threads = opt.collision_threads;
            cd.warmstart = opt.collision_warmstart;
            compute_collision_update(*cm, data, cd, &q_n);
            compute_broadphase(*cm, cd, opt.broadphase_margin);
            NarrowphaseOptions npo;
            npo.manifold = true;
            npo.security_margin = opt.speculative_margin;
            compute_narrowphase(*cm, cd, npo);
            compute_frame_jacobians(*cm, data, cd);
            assemble_contact_constraints(model, data, *cm, cd, cws, &qd_n);
            if (timings) lap(timings->collision);
        }

        // --- 3. constraint solve ---------------------------------------------
        const bool limits = model.num_joint_limits() > 0
                         && joint_limits_near(model, q_n, qd_n, iws.qd_free, dt, opt.joint_limit_margin);
        const bool inequality = (cm && cws.n_active > 0) || model.has_unilateral_length_control() || limits;
        if (!inequality)
        {
            // Equality rows only: direct solve on H's factor.
            imex_equality_rows(model, data, dt, idx, iws);
            iws.recover_inputs = opt.recover_inputs;
            imex_commit(data, dt, idx, q_n, qd_n, iws, q_known, qdd_known);
            data.joint_limit_force.setZero();
            if (cws.n_dof == model.dof()) clear_warmstart(cws); // sized: inequality rows possible
            if (cstats) *cstats = ConstraintSolveStats{0, 0.0, true};
            if (frame_forces) frame_forces->clear();
            if (timings) lap(timings->solve);
            return data.q.allFinite() && data.qd.allFinite();
        }

        // Inequality rows: NCP or ICF over every row and contact, from the free velocity,
        // on the step's H and its factor.
        assemble_rows(model, data, dt, q_n, iws.qd_free, cws);
        cws.step_A = &iws.A;
        cws.step_llt = &iws.llt;
        cws.step_scale = &iws.s_equil;
        const ConstraintSolveStats st = solve_constraints(model, opt.contact, dt, data.M,
                                                         iws.qd_free, cws, opt.solver);
        cws.step_A = nullptr;
        cws.step_llt = nullptr;
        cws.step_scale = nullptr;
        if (timings) lap(timings->solve);
        if (cstats)
        {
            *cstats = st;
            cstats->iterative = true;
        }
        if (frame_forces && cm)
            record_frame_forces(cd, cws, dt, *frame_forces);

        // --- 4. commit (symplectic Euler with the constrained velocity) ------
        data.qd = cws.qd;
        data.qdd = (cws.qd - qd_n) / dt;
        data.q = q_n + dt * cws.qd;
        row_outputs(model, data, dt, cws);
        if (q_known)
            for (int k : idx.driven_dofs)
                data.q(k) = (*q_known)(k);

        // Holding inputs u_u: the contact and row impulses on the known rows.
        if (opt.recover_inputs && !idx.driven_dofs.empty())
        {
            for (int r = 0; r < static_cast<int>(idx.driven_dofs.size()); ++r)
            {
                const int k = idx.driven_dofs[r];
                double p = 0.0;
                for (const ContactConstraint& cc : cws.active())
                    p += cc.Jc.col(k).dot(cc.impulse) + cc.Jcw.col(k).dot(cc.moment_impulse);
                if (cws.n_model_rows > 0)
                    p += cws.row_J.col(k).dot(cws.row_impulse);
                iws.p_k(r) = p;
            }
            recover_imex_inputs(data, dt, idx, iws);
        }
        return data.q.allFinite() && data.qd.allFinite();
    }

} // namespace sorosimpp
