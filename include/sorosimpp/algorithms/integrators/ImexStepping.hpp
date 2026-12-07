#pragma once

// Internal, except ImexStepOptions and ImexStepTimings (StepOptions::imex): use step().
// Not part of the public API.
//
// IMEX (semi-implicit Euler) stepping, H = M + dt D + dt^2 K and F = -ID(qdd = 0) at q_n:
//   H qd_{n+1} = M qd_n + dt (tau_a - K q_n + F) + (row and contact impulses),  q_{n+1} = q_n + dt qd_{n+1}
//
//   constraint-free     imex_free_velocity   qd_free = H^-1 rhs (prescribed dof pinned)
//   equality only       imex_equality_rows   [closures | bilateral actuators], direct Schur solve (cheaper and accurate than iterative)
//   with inequality     imex_step           + [joint limits | unilateral tendons | contacts], NCP / ICF
//                                          over all rows (solve_constraints)
//
// compute_imex_step: the equality-only step. imex_step: any step, choosing the solve per step.

#include "sorosimpp/math/types.hpp"
#include "sorosimpp/algorithms/contact/ConstraintSolver.hpp"
#include "sorosimpp/algorithms/mechanics/DynamicsResidual.hpp"
#include "sorosimpp/math/ImplicitEulerDAE.hpp"

namespace sorosimpp
{
    // Equality rows A qd = b (closures b = -e / max(T_BS, dt), e = Phi' log(g_AB);
    // lengths A = B^T, b = (l_cmd - l) / dt), by a Schur complement on H's factor:
    //   W = H^-1 A',  S = A W,  dt lambda = S^-1 (b - A qd_free),  qd = qd_free + W dt lambda.
    // A must have full row rank (throws otherwise).
    struct ImexWorkspace
    {
        MatrixXd A;       // n x n     : M + dt D + dt^2 K (only with prescribed dof; else built in A_uu)
        VectorXd rhs;     // n         : M qd_k + dt (tau_a - K q_k + F)
        VectorXd qd_kp1;  // n         : prescribed qd at k+1 on the known dof (scratch)
        MatrixXd A_uu;    // n_u x n_u : unknown-block system (destroyed in-place each step)
        MatrixXd C;       // n x n     : dt D + dt^2 K, constant for a fixed dt (rebuilt when dt changes)
        double   c_dt = -1.0;  bool c_damped = false; // the dt and damping flag C was built for
        VectorXd rhs_u;   // n_u       : reduced RHS after eliminating the known block
        VectorXd s_equil; // n_u       : sqrt(diag A_uu), Jacobi equilibration
        VectorXd qd_u;    // n_u       : solved unknown-block velocity at k+1
        VectorXd qd_free; // n         : free velocity at k+1 (imex_free_velocity)
        LLT<MatrixXd> llt;   // H_uu is SPD (M SPD, D and K PSD)

        // Equality rows (closures, then bilateral actuators), unknown block (equilibrated):
        MatrixXd A_rows;  // n_lambda x n_u      : the rows' unknown columns
        VectorXd b_rows;  // n_lambda            : right-hand side after the known block
        MatrixXd W;       // n_u x n_lambda      : H_uu^-1 A_rows'
        MatrixXd S;       // n_lambda x n_lambda : A_rows W
        LLT<MatrixXd> S_llt;
        VectorXd mu;      // n_lambda            : dt * lambda
        MatrixXd constraint_rows; // [A; B_l^T]: closure rows, then bilateral length rows, full dof
        bool rows_solved = false; // imex_equality_rows ran this step (mu holds the row impulses)

        // Jacobi-equilibrate A_uu before the LDLT (SPD but can be ill-scaled). Default true; set false to disable.
        bool equilibrate = true;

        // Recover the holding inputs u_u of the motion-controlled dof at the
        // end of the step (recover_imex_inputs). Default false.
        bool recover_inputs = false;
        VectorXd p_k;     // n_k       : constraint impulse on the known rows
        VectorXd du;      // n_k       : correction to u_u (the holding inputs)
        MatrixXd B_ku;    // n_k x n_k : B(q_k) on the known rows, u_u columns
        PartialPivLU<MatrixXd> B_ku_lu;

        void resize(const Linkage& model); // sizes everything for the model
    };

    // Holding inputs of the motion-controlled dof: their rows are not solved, so
    //   B_ku du_u = ([H qd - rhs]_k - p_k) / dt,   p_k = row and contact impulse on them (ws.p_k),
    // added to data.u. Needs the step's ws.A, ws.rhs and data.B, qd.
    void recover_imex_inputs(LinkageData& data, double dt,
                           const DAEKnownUnknown& idx, ImexWorkspace& ws);

    // The stages, in order (imex_step replaces imex_equality_rows by the iterative solve
    // when the step has an inequality row).

    // Explicit terms, H factored, ws.qd_free.
    void imex_free_velocity(const Linkage& model, LinkageData& data, double dt,
                          const DAEKnownUnknown& idx,
                          const VectorXd& q_n, const VectorXd& qd_n,
                          ImexWorkspace& ws,
                          const VectorXd* q_known = nullptr,
                          const VectorXd* qd_known = nullptr,
                          const VectorXd* displacement_command = nullptr);
    // Schur solve of the equality rows on H's factor.
    void imex_equality_rows(const Linkage& model, LinkageData& data, double dt,
                          const DAEKnownUnknown& idx, ImexWorkspace& ws);
    // qd, q = q_n + dt qd (known q pinned), qdd, holding inputs.
    void imex_commit(LinkageData& data, double dt, const DAEKnownUnknown& idx,
                    const VectorXd& q_n, const VectorXd& qd_n, ImexWorkspace& ws,
                    const VectorXd* q_known = nullptr, const VectorXd* qdd_known = nullptr);

    // The equality-only step, in place on data from (q_n, qd_n).
    // q_known/qd_known/qdd_known: the prescribed dof (nullptr: solved). Throws for unilateral tendons and joint limits.
    void compute_imex_step(const Linkage& model, LinkageData& data, double dt,
                         const DAEKnownUnknown& idx,
                         const VectorXd& q_n, const VectorXd& qd_n,
                         ImexWorkspace& ws,
                         const VectorXd* q_known = nullptr,
                         const VectorXd* qd_known = nullptr,
                         const VectorXd* qdd_known = nullptr,
                         const VectorXd* displacement_command = nullptr); // actuator displacements

    struct ImexStepOptions
    {
        ContactParams contact;
        double broadphase_margin = 0.02;
        double speculative_margin = 0.005; // [m] a pair closer than this at q_n is admitted
        bool collision_warmstart = true;  // GJK guesses + sweep order from the previous step (speed only)
        int collision_threads = 1;         // OpenMP threads for collision poses + narrowphase (1 = serial)
        int max_contacts = 256;            // contact pool capacity per step; the excess is dropped, counted in ConstraintWorkspace::n_dropped

        ConstraintSolverOptions solver; // a step with inequality rows

        bool recover_inputs = false;      // holding inputs u_u of the prescribed dof (recover_imex_inputs)
        double joint_limit_margin = 0.02; // limit rows when gap <= this + 2 dt max(|qd_n|, |qd_free|)
    };

    // Wall time of one step's phases [s], accumulated (+=) by imex_step.
    struct ImexStepTimings
    {
        double free_solve = 0.0; // free velocity
        double collision  = 0.0; // collision update, broadphase, narrowphase, assembly
        double solve      = 0.0; // constraint solve (direct or iterative)
    };

    // One IMEX step, in place on data from (q_n, qd_n), inputs already
    // applied (step() does this). q_known/qd_known/qdd_known: the prescribed dof
    // (optional). cm: nullptr without contact geometry; cd sized for cm; cws sized
    // whenever the step can have an inequality row. Equality rows only: direct
    // solve; otherwise solve_constraints over all rows. Returns false if non-finite.
    bool imex_step(const Linkage& model, const CollisionModel* cm, LinkageData& data,
                  CollisionData& cd, ImexWorkspace& iws, ConstraintWorkspace& cws,
                  const DAEKnownUnknown& idx, double dt,
                  const VectorXd& q_n, const VectorXd& qd_n,
                  const VectorXd* q_known, const VectorXd* qd_known, const VectorXd* qdd_known,
                  const ImexStepOptions& opt,
                  ConstraintSolveStats* cstats = nullptr,
                  std::vector<ContactForceSample>* frame_forces = nullptr,
                  ImexStepTimings* timings = nullptr,
                  const VectorXd* displacement_command = nullptr);

} // namespace sorosimpp
