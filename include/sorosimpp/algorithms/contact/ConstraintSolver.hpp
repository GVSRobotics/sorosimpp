#pragma once

// Public here: ContactForceSample, net_contact_wrench, the solver options and stats.
// Internal: ContactConstraint, ConstraintWorkspace and the functions, used by imex_step.
//
// The iterative constraint solve of an IMEX step with inequality rows: the post-step
// velocity from the free velocity, over the model rows (closures, actuator lengths, joint
// limits) and the contact blocks. ConstraintSolver::IcfLagged: convex Newton (ICF lineage,
// Castro, Han & Masterjohn, T-RO 2025; Hunt-Crossley or Kelvin-Voigt normal law,
// lagged Coulomb friction). ConstraintSolver::NcpAdmm: SOC-NCP by proximal ADMM.
//
// Per contact, everything is in geometry A's frame (A = the pair's lower geometry
// index): n points A -> B; vc is B relative to A, so vn = vc.n > 0 == separating;
// depth0 > 0 == overlapping. Contact impulses/couples act on B.

#include "sorosimpp/math/types.hpp"
#include <memory>
#include <span>
#include <vector>

#include <Eigen/Dense>

#include "sorosimpp/math/ImplicitEulerDAE.hpp" // DAEKnownUnknown (cached in ConstraintWorkspace)
#include "sorosimpp/robot/CollisionData.hpp"
#include "sorosimpp/robot/ContactMaterial.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"

namespace sorosimpp
{
    // ContactParams (the contact material) lives in robot/ContactMaterial.hpp.

    struct ContactConstraint
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        int      pair     = -1;              // index into the full CollisionModel::pairs list
        int      geometry_A  = -1;              // the pair's lower-index geometry (contact frame = its frame)
        int      geometry_B  = -1;              // the pair's other geometry
        int      pair2    = -1;              // merged junction contact: its second pair (see junction_merge_tol); else -1
        // Contact material. Assembly points material_A / material_B at the two geometries'
        // materials and material_pair at a pair override (null = none; they point
        // into the CollisionModel). The solvers resolve `params` from them on
        // entry (pair override > combined geometry materials > the solver default).
        const ContactParams* material_A    = nullptr;
        const ContactParams* material_B    = nullptr;
        const ContactParams* material_pair = nullptr;
        ContactParams        params;             // this contact's resolved parameters
        Vector3d witness  = Vector3d::Zero(); // contact point x*, geometry A's frame
        Vector3d normal   = Vector3d::Zero(); // unit, A -> B, geometry A's frame
        double   depth0   = 0.0;             // penetration at q_n (> 0 == overlapping)
        double   vn0 = 0.0;                  // Jc*qd_n projected on normal, at the known start-of-step state
        double   gamma_n0 = 0.0;             // ICF: h*fn(depth0,vn0), frozen for this solve. Unused by NCP.
        Vector3d impulse        = Vector3d::Zero(); // converged linear contact impulse ON geometry B, A's frame
        Vector3d moment_impulse = Vector3d::Zero(); // converged rolling/spin angular impulse ON geometry B, A's frame
        // J_rel = Ad(g_A^-1 g_B) J_B - J_A, with body Jacobians ordered [omega; v].
        Matrix<double, 3, Dynamic> Jc;       // vc = Jc*qd : x* velocity, B rel A, A's frame = [-tilde(x*) | I] J_rel
        Matrix<double, 3, Dynamic> Jcw;       // omega = Jcw*qd : relative angular velocity B rel A, A's frame = J_rel[0:3]
    };

    // One contact point of a step, world axes, forces on geometry B (geometry A takes
    // the opposite). Filled only when requested (StepDiagnostics::forces).
    struct ContactForceSample
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        int      geometry_A = -1, geometry_B = -1; // indices into CollisionModel::geometries
        Vector3d point  = Vector3d::Zero(); // contact point (world)
        Vector3d normal = Vector3d::Zero(); // unit, geometry A's surface toward B (world)
        Vector3d force  = Vector3d::Zero(); // contact force on B (world), N
        Vector3d moment = Vector3d::Zero(); // contact couple on B (world), N*m
        double   depth  = 0.0;              // penetration (m), > 0 overlapping
    };

    // Net contact wrench [moment; force] (N m, N; world axes) on a set of geometries,
    // e.g. one link's (RobotInfo::link_geometries), the moment about the world point
    // `about`. Contacts between two of them cancel. A contact merged at the junction of
    // two geometries (ConstraintWorkspace::junction_merge_tol) counts on one of them.
    Vector6d net_contact_wrench(std::span<const ContactForceSample> samples, std::span<const int> geometries,
                              const Vector3d& about = Vector3d::Zero());

    // Solver warm starts + Newton scratch, reused across steps. Sized once.
    struct ConstraintWorkspace
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        // ===== Shared: contact assembly and both solvers =====
        int n_dof = 0;

        // Junction merge [m], default 1 mm, 0 = off. Shared rod end faces can
        // report a surface junction twice, creating near-identical rows that
        // make the Delassus near-singular and stall NCP-ADMM. Merge contacts
        // P (A,C) and Q (B,C) when they share C, A/B are parent/child joints,
        // and P/Q are within this world distance; average both rows in C's
        // frame. Rare 2x2 rod crossings are not handled: pairs share no body.
        double junction_merge_tol = 1.0e-3;

        // Fixed pool, sized once to max_contacts; each Jc/Jcw is preallocated 3 x n_dof.
        // Assembly fills the first n_active slots. The pool never resizes; use active().
        std::vector<ContactConstraint, aligned_allocator<ContactConstraint>> active_pool;
        std::size_t n_active = 0;
        // Contact points this step dropped because the pool was full (raise
        // ImexStepOptions::max_contacts if it is not 0).
        std::size_t n_dropped = 0;
        // This step's contacts.
        std::span<ContactConstraint>       active()       { return {active_pool.data(), n_active}; }
        std::span<const ContactConstraint> active() const { return {active_pool.data(), n_active}; }

        MatrixXd A;                // M + dt*D + dt^2*K (IMEX A, both solvers)
        // The step's own A and its factor (imex_step), for one solve: A = S L L^T S,
        // llt of S^-1 A S^-1 on the solved dof, S = diag(step_scale). Null: A from M, factored here.
        // TODO(tree-sparse factor): replace dense LLT with tree-sparse L^T D L.
        // It fills only along joint ancestors,
        // potentially reducing A^-1 J^T, Delassus, and free-solve costs from O(n^2)
        // to O(n) per row. Most useful for rigid branched trees; less so for one soft
        // rod with a dense block. A follows M's pattern (K and D are rod-block-
        // diagonal); inter-body cables add fill. Use Linkage::JointNode::col_end.
        const MatrixXd*      step_A = nullptr;
        const LLT<MatrixXd>* step_llt = nullptr;
        const VectorXd*      step_scale = nullptr;
        MatrixXd A_const;          // dt*D + dt^2*K -- constant for a fixed dt; A = M + A_const each step
        double   a_const_dt = -1.0; // dt that A_const was built for (rebuilt on change)
        bool     a_const_damped = false; // rebuild A_const when damping is toggled
        VectorXd qd, qd_free;      // n_dof: solver output (post-contact velocity) and its free-velocity input
        Matrix<double, 6, Dynamic> J_A, J_B, J_rel;   // assembly: geometry body Jacobians and their relative twist
        Matrix<double, 3, Dynamic> R_Jc;             // 3 x n_dof scratch (junction merge: rotated Jc/Jcw)

        // ===== Model rows (n_model_rows), stacked before the contact (cone) blocks =====
        // From the model: closures (<= 6 rows each), actuator lengths and limits (1 each), J_r qd = b at q_n:
        //   [closures | bilateral actuators | joint limits | unilateral tendons]
        //   closures b = -e / max(T_BS, dt);  lengths J = B^T, b = (l_cmd - l) / dt;  limits J = +-e_q^T, b = gap / dt
        // Box multipliers, row-wise: R (equality) or (-inf, 0] (one-sided, row_one_sided).
        int      n_model_rows = 0;
        MatrixXd row_J;          // n_model_rows x n_dof: J_r
        VectorXd row_b;          // n_model_rows
        VectorXd row_impulse;    // n_model_rows: converged row impulse (closure: dt * lambda; length/limit: dt * u)
        std::vector<int> row_one_sided; // per row: 1 = one-sided (unilateral tendon, joint limit: impulse <= 0)
        // ICF: near-rigid regularization of SAP (Castro et al., "An Unconstrained
        // Convex Formulation of Compliant Contact"): the closure
        // impulse is -R^-1 (J_r qd - b), R = beta^2/(4 pi^2) diag(J_r A^-1 J_r'), beta = 1 (0.1 one-sided).
        VectorXd row_Rinv;       // n_model_rows
        VectorXd row_residual;        // n_model_rows: J_r qd - b at the last gradient evaluation (cached)
        VectorXd row_scaled, row_direction; // n_model_rows scratch: R^-1 (J_r qd - b); J_r*Delta (line search)
        MatrixXd row_W;          // n_model_rows x n_dof: R^-1/2 J_r (Hessian term W'W)
        MatrixXd row_AinvJt;     // n_dof x n_model_rows: A^-1 J_r' (Delassus diagonal)
        LLT<MatrixXd> row_llt;   // Cholesky of A when no step factor is given (A^-1 solves).

        // ===== ICF (lagged-friction Newton) =====
        // Per-contact values of the last gradient evaluation (contact_residual),
        // at the current qd: reused by the Hessian, the line search's alpha = 0
        // terms and the final impulse export, so nothing is evaluated twice.
        std::vector<Vector3d> icf_vc, icf_gamma, icf_w, icf_m; // max_contacts: vc, impulse, omega, moment impulse
        std::vector<Matrix3d, aligned_allocator<Matrix3d>> icf_G, icf_Gw; // -d(gamma)/d(vc), -d(m)/d(omega)
        MatrixXd H;                // Newton matrix A + sum Jc^T G Jc + sum Jcw^T Gw Jcw
        VectorXd r, dqd, qd_trial, r_trial; // residual, Newton step, trial point (warm-start test)
        VectorXd qd_rel;       // n_dof scratch: qd - qd_free, for the A*(qd - qd_free) gemv in contact_residual
        VectorXd qd_prev;      // n_dof: last step's converged post-contact velocity (Newton warm start)
        bool     qd_prev_valid = false; // qd_prev holds a usable solve (cleared when contact lapses)
        LLT<MatrixXd> llt;          // Cholesky of the (equilibrated) Newton matrix H
        VectorXd icf_scale;         // D = diag(M)^-1/2, convergence scaling
        bool icf_fact_valid = false, icf_fact_fresh = false; // Hessian reuse state (IcfOptions::hessian_reuse)
        VectorXd s_equil, r_equil;  // n_dof: sqrt(diag H) and the scaled RHS S^-1 r
        // Jacobi (diagonal) equilibration of H before the Cholesky -- IcfOptions::equilibrate.
        // ICF exact line search scratch: A*Delta, and per contact vc, omega at
        // alpha = 0 and their rates Jc*Delta, Jcw*Delta. Each line-search step is
        // then O(n_active) instead of O(n_dof^2).
        VectorXd A_delta;
        std::vector<Vector3d> ls_vc0, ls_dvc, ls_w0, ls_dw; // max_contacts
        // Low-rank Newton step (IcfOptions::low_rank), A = S L L^T S: X = L^-1 S^-1 Jc^T /
        // Jcw^T per contact (n_dof x 6 max_contacts, computed on first use in a solve, flags
        // in icf_AinvJ_ready: 2 per contact), and the m <= n_dof active-block scratch
        // U = X G^1/2 (n_dof x m), S = I + U^T U, the half-solved residual y, t.
        MatrixXd icf_AinvJ, icf_U, icf_S, icf_XR; // icf_XR: n_dof x n_model_rows, L^-1 S^-1 J_r^T
        MatrixXd icf_Vd; // 6 max_contacts x n_dof: stacked G^1/2 Jc rows of the dense Hessian (contact_hessian)
        VectorXd icf_y, icf_t;
        std::vector<char> icf_AinvJ_ready;

        // ===== NCP-ADMM =====
        // NCP impulse warm start, per point: the previous solve's points
        // (pair, witness, impulse; geometry-A frame). Each current point takes the
        // impulse of the closest previous point of the same pair; a new pair
        // starts at zero. Cleared after a contact-free step.
        std::vector<int>      ncp_prev_pair;
        std::vector<char>     ncp_prev_used;       // scratch: previous points already used by this warm start
        std::vector<Vector3d> ncp_prev_witness, ncp_prev_impulse, ncp_prev_moment_impulse; // moment impulse: rolling/spin solves only
        int              ncp_n_prev = 0;

        // NCP penalty warm start (one value per solve, not per point): the ADMM
        // penalty rho and spectral exponent p the last solve ended with, reused as
        // the next solve's starting rho (NcpAdmmOptions::warmstart_rho).
        double ncp_rho_warm = -1.0; //-1.0 = uninitialized, > 0 = last saved rho
        double ncp_p_warm = 0.0;

        // solve_constraints_ncp_admm scratch: rows = block width * max_contacts + closure
        // rows, used through views sized to each solve. Blocks are 3 wide (t1, t2,
        // n), or 6 (r1, r2, s, t1, t2, n) for rolling/spin, set by resize().
        // LDLT/QR internal workspace still resizes as needed.
        int ncp_block_cap = 3;                              // block width the rows below are sized for
        MatrixXd ncp_J_local, ncp_AinvJ_t;                 // rows x n_dof, n_dof x rows
        VectorXd ncp_scratch_qd;                                // n_dof: A^-1 J^T y (velocity update)
        // Anderson history (NcpAdmmOptions::anderson_capacity): one column per
        // stored iterate. Resized only when the capacity changes.
        MatrixXd ncp_aa_F, ncp_aa_Z, ncp_aa_dZ, ncp_aa_M;
        VectorXd ncp_aa_w;
        MatrixXd ncp_aa_MtM; VectorXd ncp_aa_Mtz; LLT<MatrixXd> ncp_aa_llt; // normal equations of the fit
        MatrixXd ncp_G, ncp_G_R_eta, ncp_Ma;   // rows x rows
        LDLT<MatrixXd> ncp_Ma_ldlt; // fallback when the in-place Cholesky of Ma fails
        std::vector<Matrix3d, aligned_allocator<Matrix3d>> ncp_R_local; // one per contact, local->ambient
        VectorXd ncp_mu, ncp_mu_roll, ncp_mu_spin, ncp_Rdiag, ncp_gbias; // max_contacts / rows
        VectorXd ncp_roll_scale, ncp_spin_scale; // max_contacts: angular row scales (moment = scale * unknown)
        VectorXd ncp_f, ncp_y, ncp_z, ncp_f_prev, ncp_y_prev, ncp_z_prev;
        VectorXd ncp_s, ncp_rhs, ncp_r_comp, ncp_shifted, ncp_r_prim, ncp_r_dual;
        // Active-set polishing (NcpAdmmOptions::polish), rows x rows / rows: (G+R) on
        // the free rows, the Newton Jacobian and its normal matrix, the step and
        // residuals, the polished impulse / velocity / dual, the mode per contact and
        // model row, and the free rows of y.
        MatrixXd ncp_pol_GP, ncp_pol_A, ncp_pol_N;
        VectorXd ncp_pol_X, ncp_pol_B, ncp_pol_R, ncp_pol_Y, ncp_pol_sig, ncp_pol_Z, ncp_pol_gam, ncp_pol_Yu;
        std::vector<signed char> ncp_pol_mode;
        std::vector<int> ncp_pol_Eq;
        double ncp_polish_credit = 0.0; // polish cost budget carried across solves (flops)
        double ncp_polish_backoff = 1.0; // credit multiplier for the next attempt: x2 per failure (<= 8), 1 after a success

        // Lanczos scratch for L = lambda_max(S), S = G+R+eta*I:
        //   w_k = S v_k - beta_{k-1} v_{k-1} ,  alpha_k = v_k . w_k ,  w_k -= alpha_k v_k
        //   beta_k = |w_k| ,  v_{k+1} = w_k / beta_k
        // L = largest eigenvalue of the tridiag(alpha, beta) Lanczos built (Sturm bisection).
        // Vectors sized 3*max_contacts, alpha/beta sized NCP_LANCZOS_CAP.
        // m uses the closed-form bound min(diag(R)) + eta, no iteration.
        static constexpr int NCP_LANCZOS_CAP = 32;
        VectorXd ncp_lanczos_V, ncp_lanczos_W, ncp_lanczos_V_prev;
        VectorXd ncp_lanczos_alpha, ncp_lanczos_beta;

        // ===== Free predictor and reduced system =====
        // Known/unknown dof split, copied from model.dof_partition in resize().
        // On a reduced companion (resize_reduced()), always all-unknown --
        // its dof are already the post-projection free ones.
        DAEKnownUnknown  dae_index;

        // Companion "reduced" workspace for solve_constraints's null-space
        // projection. Built by resize() below whenever the model has
        // motion-controlled dof (null otherwise); managed transparently
        // by solve_constraints.
        std::unique_ptr<ConstraintWorkspace> reduced;
        // Projection scratch: the known dof's free velocity and, per contact, the
        // contact-point velocity they cause (capacity max_contacts).
        VectorXd qd_free_k;
        std::vector<Vector3d> velocity_bias, omega_bias;

        // max_contacts: fixed contact-pool capacity (see active_pool). Default
        // matches ImexStepOptions::max_contacts. ncp_block_width: 6 for NCP
        // rolling/spin resistance (NcpAdmmOptions::roll_spin_friction), else 3.
        void resize(const Linkage& model, int max_contacts = 256, int ncp_block_width = 3);

        // Sizes this workspace as a reduced companion: n_u free dof, no
        // Linkage needed, n_k always 0. Called automatically by resize()
        // above; only call directly for a standalone reduced workspace.
        void resize_reduced(int n_u, int max_contacts = 256, int n_model_rows = 0, int ncp_block_width = 3);
    };

    struct ConstraintSolveStats
    {
        int    newton_iterations = 0;
        double residual     = 0.0;
        bool   converged    = false;
        bool   iterative    = false; // the step ran the iterative solve (an inequality row)
    };

    // ---- NCP-ADMM options/stats ----
    // Proximal ADMM after Carpentier, Le Lidec & Montaut, RSS 2024 (proximal term eta,
    // optional Anderson acceleration).
    // rho update rule, applied when one residual dominates (P = primal, D = dual,
    // P > alpha*D or D > alpha*P):
    //   Osqp (default): rho *= sqrt(P / D)
    //   Spectral:       rho *= (L/m)^p_step if P dominates, /= if D dominates
    //                   (L, m = largest / smallest eigenvalue bound of G + R)
    //   Constant:       rho unchanged (tests/debugging)
    enum class NcpAdmmUpdateRule { Osqp, Spectral, Constant };

    struct NcpAdmmOptions
    {
        double eta        = 1.0e-6; // proximal regularization
        double rho0       = 0.0;    // initial rho; <= 0 = spectral init sqrt(m L) (L/m)^p0
        double alpha      = 10.0;   // primal/dual residual tube ratio (> 1)
        double p0         = 0.2;    // initial spectral exponent p
        double p_step     = 0.05;   // spectral exponent step per iteration
        double tau        = 0.5;    // rho relaxation: tau*rho used in the y/z updates and Ma's
                                    // diagonal, wherever rho is used (not how the spectral
                                    // estimate picks rho's value)
        int    max_iters  = 1000;   // max ADMM updates (0 if the warm start already solves the NCP)
        // Minimum updates keep impulses tracking small contact motion; 0 may
        // leave warm-start impulses stale and cause force chatter.
        int    min_iters  = 1;
        double eps_abs    = 1.0e-6; // absolute tolerance on primal, dual and complementarity residuals
        double eps_rel    = 1.0e-6; // relative tolerance: scales the primal/dual tolerance by the iterate
                                    // size, and enables the "iterates stopped changing" stop.
                                    // 0 = that stop needs exact stagnation.
        bool   rigid      = true;   // R = 0; false -> R_N = 1/(dt^2*k) per contact, k = that contact's
                                    // stiffness ContactParams::k (geometry/pair material or the default)
        int    power_iters = 32;    // Lanczos iterations for L = lambda_max(G), clamped to [1, 32]

        double restitution = 0.0;  // e in [0,1], Moreau-Jean impact law on the start-of-step velocity
                                   // TODO: per material, a ContactParams field resolved like k / mu
        double baumgarte    = 0.2; // penetration-correction fraction per step, (0,1]; gaps close in full

        double dual_momentum = 0.0; // z_k = momentum*z_{k-1} + (1-momentum)*z_k^raw

        // Anderson acceleration: extrapolate
        // the next iterate from the last `capacity` iterates; reject the step and
        // clear the history if primal feasibility gets worse. 0 or 1 = off.
        int anderson_capacity = 0;

        // Active-set polishing (OSQP-style): after every row mode (contact
        // open/sticking/sliding, one-sided active/inactive) stays unchanged for
        // `polish_stable` iterations, solve the reduced system directly and
        // accept it if the NCP meets ADMM tolerances. Sticking enforces zero
        // contact velocity; sliding enforces zero normal velocity with cone-edge
        // friction opposing slip; active rows become equalities. This bypasses
        // Delassus conditioning, which causes ADMM's slow tail.
        bool polish = true;
        int polish_stable = 3;

        // Default off. true = rolling/spin resistance inside the ADMM solve: each
        // contact with mu_roll or mu_spin > 0 makes every block 6 rows wide,
        // the relative twist in the contact frame, Ad(g_c^-1) J_rel = (r1, r2,
        // s, t1, t2, n), with the cone ||m_r|| <= mu_roll*y_N, |m_s| <= mu_spin*y_N next to the
        // Coulomb cone, and the De Saxce correction mu*||v_t|| +
        // mu_roll*||w_r|| + mu_spin*|w_s|. Off (or all mu_roll = mu_spin = 0):
        // 3-row blocks, exactly the Coulomb-only solve.
        bool roll_spin_friction = false;

        NcpAdmmUpdateRule update_rule = NcpAdmmUpdateRule::Osqp;
        double tau_prox = 1.0;       // scales eta in the linear solve and dual residual
        bool warmstart_rho = true;   // start from last step's rho (faster on the soft-rod drop)
        bool warmstart = true;       // start from last step's impulses (closest point of the same pair)
        double rho_min = 1.0e-6, rho_max = 1.0e6;
        int rho_min_update_frequency = 1;
        double rho_update_ratio = 0.0; // require this multiplicative change before refactoring
        double rho_momentum = 0.0;     // geometric relaxation of the penalty update
    };

    struct NcpAdmmStats
    {
        int    iters     = 0; // updates performed
        double r_dual    = 0.0;
        double r_comp    = 0.0;
        bool   converged = false;
        double r_prim    = 0.0;
        int    polish_attempts = 0;
        bool   polished  = false; // the returned solution is the polished one
    };

    // Options for ConstraintSolver::IcfLagged.
    struct IcfOptions
    {
        // Newton loop: Kurtz & Castro 2025 (CENIC).
        double newton_tol       = 1.0e-8; // relative eps: ||D g|| <= eps*max(1, ||D A qd_free||), D = diag(M)^-1/2
        int    newton_max_iters = 20;
        // Min Newton steps, even when the warm start already passes the
        // tolerance. 0 accepts it: the impulse is recomputed from the current
        // geometry anyway, so no stale impulse is returned (unlike NCP).
        int    newton_min_iters = 0;
        bool   equilibrate      = true;   // Jacobi-equilibrate H before the Cholesky; leave on for stiff contact
        // Low-rank Newton step: H = A + J^T G J, where A and J are fixed within the
        // solve and only the 3x3 blocks G (and the row gating) change. Woodbury,
        //   H^-1 r = y - U (I + V U)^-1 V y,  y = A^-1 r,  U = A^-1 J^T G^1/2,  V = G^1/2 J,
        // over the m blocks with G != 0: an m x m SPD solve (eigenvalues >= 1) and
        // cached A^-1 J^T blocks instead of assembling and factoring the n_dof x n_dof
        // H. Taken per iteration when its estimated cost is lower (m small against
        // n_dof); the same Newton step up to round-off. Ignored with hessian_reuse.
        bool   low_rank         = true;
        // Hessian reuse across iterations and steps (default off).
        bool   hessian_reuse    = false;
        int    hessian_reuse_target_iterations = 10;
        // Factorization is dense Cholesky. A block-sparse Cholesky over independent
        // kinematic trees gains only for scenes with many separate bodies (one
        // tree, a single robot or rod, is one dense block).
        // Exact line search: root of dl/dalpha on
        // [0, ls_alpha_max], Newton + bisection.
        double ls_alpha_max     = 1.0;    // largest step tried (accepted if the cost still decreases)
        int    ls_max_iters     = 100;
        double ls_rel_tol       = 1.0e-8; // stop when |dl/dalpha| <= tol * |dl/dalpha(0)|,
                                          // or the step in alpha <= tol * initial guess
    };

    // Which numerical method solve_constraints dispatches to: IcfLagged = lagged-friction
    // Newton, NcpAdmm = exact SOC-NCP via proximal ADMM.
    // By formulation: NcpAdmm is the complementarity solver (the rows'
    // complementarity conditions, hard or soft), IcfLagged the compliant one
    // (every row a force law, no complementarity condition).
    enum class ConstraintSolver { IcfLagged, NcpAdmm };

    // The solver choice and every solver's options (only the chosen one's are used).
    struct ConstraintSolverOptions
    {
        ConstraintSolver method = ConstraintSolver::IcfLagged;
        IcfOptions       icf;
        NcpAdmmOptions   ncp;
    };

    // ---- Contact-constraint assembly ---------------------------------------
    // Builds this step's contact constraints from the narrowphase results in
    // cd (pairs with in_contact only), into the first cws.n_active pool slots.
    // One constraint per contact point: the narrowphase witness, or each
    // manifold sample of a line/patch contact (all sharing the pair's normal
    // and depth). Each gets the point, normal and depth0 in geometry A's frame,
    // the material pointers, and the Jacobians Jc (point velocity of B rel A)
    // and Jcw (angular velocity of B rel A).
    //
    // Geometry is the step-start configuration q_n: data_q0 must hold its
    // kinematics (global.g / global.J). vn0 = n . Jc qd_n uses *qd_start when
    // given -- pass it when data_q0.qd already holds the free
    // predictor -- else data_q0.qd.
    //
    // Also merges contacts at a parent/child junction (junction_merge_tol > 0).
    // Contacts beyond the pool capacity are dropped (asserted in Debug only).
    void assemble_contact_constraints(const Linkage& model, const LinkageData& data_q0,
                                    const CollisionModel& cm, const CollisionData& cd,
                                    ConstraintWorkspace& cws, const VectorXd* qd_start = nullptr);

    // ---- Lagged compliant contact impulse --------------------------------
    // vc: velocity of B relative to A, in A's frame; vn = vc.n > 0 separates.
    // gamma: contact impulse ON geometry B, A's frame; generalized impulse Jc^T gamma.
    // The normal law (Hunt-Crossley or Kelvin-Voigt) is selected by p.normal_model;
    // delta_impl = depth0 - dt*vn
    // is the first-order predictive penetration. G_spsd (optional): SPSD
    // velocity-Hessian -d(gamma)/d(vc) for the solver. gamma_n_out (optional):
    // the >= 0 solved normal-impulse magnitude.
    void lagged_contact_impulse(const ContactParams& p, double dt, const Vector3d& vc,
                              const Vector3d& n, double depth0, double gamma_n0,
                              Vector3d& gamma, Matrix3d* G_spsd = nullptr, double* gamma_n_out = nullptr);

    // ---- Lagged rolling + spin resistance moment impulse ----------------
    // omega: relative angular velocity at the contact (B rel A, A's frame).
    // moment_impulse: rolling/spin angular impulse ON geometry B ([N*m*s]), applied
    // via Jcw; both magnitudes use the frozen start-state gamma_n0. Gw_spsd
    // (optional): SPSD -d(moment_impulse)/d(omega). No-op when p.mu_roll == p.mu_spin == 0.
    void lagged_contact_moment_impulse(const ContactParams& p, const Vector3d& omega, const Vector3d& n,
                                    double gamma_n0, Vector3d& moment_impulse,
                                    Matrix3d* Gw_spsd = nullptr);

    // ---- Constraint solve ------------------------------------------------
    //   min_qd  1/2 (qd - qd_free)^T A (qd - qd_free) + sum_i ell_i(Jc_i qd) + row terms,
    //   A = M + dt D + dt^2 K at q_n; rows J_r qd = b (one-sided: <= b), cws.row_J / row_b.
    // Writes cws.qd, cws.row_impulse and the per-contact impulses; qd = qd_free with no
    // contact and no row. ICF: SAP-regularized rows (one-sided: max(e, 0)), tuned by opt.icf;
    // NCP: MCP rows, tuned by opt.ncp. Prescribed dof (driven_dofs): solved on the free-dof
    // projection (cws.reduced, sized by resize()); vc = Jc_u qd_u + Jc_k qd_free_k.
    ConstraintSolveStats solve_constraints(const Linkage& model, const ContactParams& params,
                                   double dt, const MatrixXd& M, const VectorXd& qd_free,
                                   ConstraintWorkspace& cws,
                                   const ConstraintSolverOptions& opt = ConstraintSolverOptions());

    // Clears the warm starts (ICF velocity, NCP contact and row impulses), full and reduced:
    // after a step without inequality rows the next solve starts cold.
    void clear_warmstart(ConstraintWorkspace& cws);

    // clear_warmstart plus everything else a solve carries to the next one (the NCP
    // penalty warm start, the polish budget and backoff, the ICF Hessian-reuse
    // factor), full and reduced: the next solve behaves as on a fresh workspace.
    // For a run restarted from a new state; between steps of one run, use clear_warmstart.
    void reset_solver_history(ConstraintWorkspace& cws);

    // ---- NCP-ADMM (lower-level primitive; solve_constraints's NcpAdmm branch is
    // the usual entry point) -- exact SOC-NCP via proximal ADMM with a
    // spectral rho update. Local frame per contact: (t1, t2, n), n = normal.
    // Discrete Signorini slack: gap_next = -depth0 + dt*vn_sep >= 0, so
    //   sigma_N = vn_sep - bias_N ,  bias_N = max(beta*depth0/dt, e*v_approach0)
    // beta = baumgarte for penetration (depth0 > 0), else 1 (a gap closes in one
    // step); e*v_approach0 (v_approach0 = max(-vn0, 0)) only when the point
    // reaches the surface within the step, depth0 + dt*v_approach0 >= 0.
    // R = 0 (rigid) unless opt.rigid == false, else R_N = 1/(dt^2*k).
    // Model rows (cws.n_model_rows > 0): J_r qd = b before the contact blocks, multipliers
    // in R^m (one-sided rows: (-inf, 0]); impulse in cws.row_impulse.
    // Call directly only for a model with no motion-controlled dof (else
    // use solve_constraints).
    //
    // Writes cws.qd and, per active contact, cc.impulse / cc.moment_impulse.
    // Warm start: each point takes the previous impulse of the nearest point of
    // the same pair (see ConstraintWorkspace::ncp_prev_*), projected onto the current
    // cone; the dual is z = sigma + Gamma(sigma), sigma = (G+R)y + g
    // (impulse-only init). No guess: y = 0, z = g + Gamma(g).
    // Rolling/spin only if opt.roll_spin_friction.
    // `A` = M + dt*D + dt^2*K at q_free. No-op when cws.active() is empty.
    //
    // geometry_velocity_bias / geometry_angular_velocity_bias (optional, one per active
    // contact): ambient-frame contact-point velocity from dof not in
    // A/Jc/Jcw (Jc_k*qd_free[k] / Jcw_k*qd_free[k]), added before the
    // Signorini/friction conditions. nullptr = 0 bias.
    NcpAdmmStats solve_constraints_ncp_admm(const ContactParams& params, double dt, const MatrixXd& A,
                                     const VectorXd& qd_free, ConstraintWorkspace& cws,
                                     const NcpAdmmOptions& opt = NcpAdmmOptions(),
                                     const std::vector<Vector3d>* geometry_velocity_bias = nullptr,
                                     const std::vector<Vector3d>* geometry_angular_velocity_bias = nullptr);

} // namespace sorosimpp
