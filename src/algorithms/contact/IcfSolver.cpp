// The compliant solver (ICF): lagged-friction convex Newton. See ConstraintSolver.hpp.
#include "ConstraintSolverInternal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "sorosimpp/math/LieBrary.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    using namespace internal;

    // Implements (impulse ON geometry B, expressed in A's frame):
    //   gamma      = gamma_n n  -  mu*gamma_n0 * t_hat_s
    //   gamma_n    = dt * fn   (0 if fn <= 0)
    //   delta_impl = depth0 - dt*vn ,  vn = vc.n > 0 separating (predictive penetration)
    //   phi        = delta_impl           (n == 1)
    //              = max(delta_impl,0)^n  (n != 1, Hertzian; no pre-contact spring)
    //   fn = k*phi*(1 - d*vn)   [HuntCrossley]   or   k*phi - c*vn   [KelvinVoigt]
    //   vt = vc - vn n ,  t_hat_s = vt / sqrt(|vt|^2 + eps_s^2)
    //   G = -d(gamma)/d(vc)   (Symmetric Positive Semi-Definite (SPSD); used for the convex Newton step)
    // gamma_n_out (optional): gamma_n, the >= 0 solved normal-impulse magnitude.
    void lagged_contact_impulse(const ContactParams& p, double dt, const Vector3d& vc,
                              const Vector3d& n, double depth0, double gamma_n0,
                              Vector3d& gamma, Matrix3d* G_spsd, double* gamma_n_out)
    {
        const double vn = vc.dot(n);
        const Vector3d vt = vc - vn * n;
        const double vt_soft = std::sqrt(vt.squaredNorm() + p.eps_s * p.eps_s); // == ||vt||_s + eps_s
        const Vector3d t_hat_s = vt / vt_soft;

        const double delta_impl = depth0 - dt * vn; // first-order signed penetration

        const auto normal = normal_contact_force(p, delta_impl, vn);
        const double gamma_n = dt * normal.force;
        const double dgn_dvn = std::min(0.0, dt * (normal.dforce_dvn - dt * normal.dforce_ddepth));

        // impulse on B: normal follows n (n points A -> B), friction opposes slip,
        // magnitude frozen from the start-state normal law.
        gamma.noalias() = gamma_n * n;
        gamma.noalias() += (-(p.mu * gamma_n0)) * t_hat_s;
        if (gamma_n_out)
            *gamma_n_out = gamma_n;

        if (G_spsd)
        {
            const Matrix3d Pt = Matrix3d::Identity() - n * n.transpose();
            const Matrix3d Dt_hat = (Matrix3d::Identity() - t_hat_s * t_hat_s.transpose()) / vt_soft;
            // G = -d(gamma)/d(vc):
            //   normal:   -d/dvc(gamma_n n)         = -dgn_dvn n n^T
            //   friction: -d/dvc(-mu gn0 t_hat_s)   = mu gn0 Dt_hat Pt
            Matrix3d G = -dgn_dvn * (n * n.transpose());
            G.noalias() += (p.mu * gamma_n0) * (Dt_hat * Pt);
            *G_spsd = 0.5 * (G + G.transpose()); // guard fp asymmetry
        }
    }

    // Implements (moment impulse ON geometry B, expressed in A's frame):
    //   moment_impulse = -(mu_roll*gamma_n0) rt_hat  -  (mu_spin*gamma_n0)(wn/wn_soft) n
    //   wn = omega.n ,  wt = omega - wn n
    //   rt_hat = wt / sqrt(|wt|^2 + eps_w^2) ,  wn_soft = sqrt(wn^2 + eps_w^2)
    //   Gw = -d(moment_impulse)/d(omega)   (SPSD)
    void lagged_contact_moment_impulse(const ContactParams& p, const Vector3d& omega, const Vector3d& n,
                                    double gamma_n0, Vector3d& moment_impulse,
                                    Matrix3d* Gw_spsd)
    {
        moment_impulse.setZero();
        if (Gw_spsd)
            Gw_spsd->setZero();
        if (p.mu_roll <= 0.0 && p.mu_spin <= 0.0)
            return;

        const double   wn      = omega.dot(n);       // spin rate about the normal
        const Vector3d wt      = omega - wn * n;      // roll rate about tangent axes
        const double   wt_soft = std::sqrt(wt.squaredNorm() + p.eps_w * p.eps_w);
        const double   wn_soft = std::sqrt(wn * wn + p.eps_w * p.eps_w);
        const Vector3d rt_hat  = wt / wt_soft;

        const double mr = p.mu_roll * gamma_n0; // rolling-resistance angular impulse magnitude
        const double m_spin = p.mu_spin * gamma_n0; // spin-friction angular impulse magnitude

        // moment impulse on B opposes B's relative roll / spin wrt A.
        moment_impulse.noalias()  = (-mr) * rt_hat;
        moment_impulse.noalias() += (-(m_spin * (wn / wn_soft))) * n;

        if (Gw_spsd)
        {
            const Matrix3d Pt  = Matrix3d::Identity() - n * n.transpose();
            const Matrix3d Drt = (Matrix3d::Identity() - rt_hat * rt_hat.transpose()) / wt_soft;
            // Gw = -d(moment_impulse)/d(omega):
            //   rolling:  mr * Drt * Pt
            //   spin:     m_spin * d/dwn(wn/wn_soft) n n^T,  d/dwn(wn/wn_soft) = eps_w^2 / wn_soft^3
            Matrix3d Gw = mr * (Drt * Pt);
            Gw.noalias() += (m_spin * (p.eps_w * p.eps_w) / (wn_soft * wn_soft * wn_soft)) * (n * n.transpose());
            *Gw_spsd = 0.5 * (Gw + Gw.transpose());
        }
    }

    namespace
    {
        // r(qd) = A (qd - qd_free) - sum_k Jc_k^T gamma_k (+ the closure term); the
        // gradient of the ICF cost. Caches every per-contact value at qd (vc,
        // gamma, G, normal impulse; omega, m, Gw; J_r qd - b) for contact_hessian,
        // the line search and the final update, which use them at the same qd.
        // geometry_velocity_bias / geometry_angular_velocity_bias (optional for n_k>0):
        //  vc   = Jc_u*qd_u + Jc_k*qd_free[driven_dofs]   (geometry_velocity_bias term)
        void contact_residual(double dt, ConstraintWorkspace& cws,
                             const VectorXd& qd, VectorXd& r,
                             const vector<Vector3d>* geometry_velocity_bias = nullptr,
                             const vector<Vector3d>* geometry_angular_velocity_bias = nullptr)
        {
            cws.qd_rel = qd - cws.qd_free;         // into preallocated scratch (no temporary)
            r.noalias() = cws.A * cws.qd_rel;      // direct-access RHS -> plain gemv, no temp

            int idx = 0;
            for (const ContactConstraint& cc : cws.active())
            {
                Vector3d& vc = cws.icf_vc[static_cast<size_t>(idx)];
                vc.noalias() = cc.Jc * qd;
                if (geometry_velocity_bias)
                    vc += (*geometry_velocity_bias)[static_cast<size_t>(idx)];
                lagged_contact_impulse(cc.params, dt, vc, cc.normal, cc.depth0, cc.gamma_n0,
                                     cws.icf_gamma[static_cast<size_t>(idx)], &cws.icf_G[static_cast<size_t>(idx)]);
                r.noalias() -= cc.Jc.transpose() * cws.icf_gamma[static_cast<size_t>(idx)];

                if (cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0)
                {
                    Vector3d& omega = cws.icf_w[static_cast<size_t>(idx)];
                    omega.noalias() = cc.Jcw * qd;
                    if (geometry_angular_velocity_bias)
                        omega += (*geometry_angular_velocity_bias)[static_cast<size_t>(idx)];
                    lagged_contact_moment_impulse(cc.params, omega, cc.normal, cc.gamma_n0,
                                               cws.icf_m[static_cast<size_t>(idx)], &cws.icf_Gw[static_cast<size_t>(idx)]);
                    r.noalias() -= cc.Jcw.transpose() * cws.icf_m[static_cast<size_t>(idx)];
                }
                ++idx;
            }

            // Model rows: the impulse -R^-1 (J_r qd - b) enters as + J_r' R^-1 (J_r qd - b).
            if (cws.n_model_rows > 0)
            {
                cws.row_residual.noalias() = cws.row_J * qd;
                cws.row_residual -= cws.row_b;
                cws.row_scaled = cws.row_residual;
                for (int i = 0; i < cws.n_model_rows; ++i)
                {
                    const bool active = !cws.row_one_sided[i] || cws.row_residual(i) > 0.0;
                    if (!active) cws.row_scaled(i) = 0.0;
                    cws.row_W.row(i) = (active ? std::sqrt(cws.row_Rinv(i)) : 0.0) * cws.row_J.row(i);
                }
                cws.row_scaled.array() *= cws.row_Rinv.array();
                r.noalias() += cws.row_J.transpose() * cws.row_scaled;
            }
        }

        // G^1/2 of a 3x3 symmetric PSD block (closed-form eigen-decomposition).
        Matrix3d sqrt_psd(const Matrix3d& G)
        {
            SelfAdjointEigenSolver<Matrix3d> es;
            es.computeDirect(G);
            const Vector3d s = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
            return es.eigenvectors() * s.asDiagonal() * es.eigenvectors().transpose();
        }

        // H = A + sum Jc^T G Jc (+ Jcw^T Gw Jcw) (+ J_r' R^-1 J_r), lower triangle
        // only (all LLT reads), from the G/Gw contact_residual cached at the same qd.
        // The contact terms are one symmetric rank-k update H += V^T V with the
        // stacked V = [G^1/2 Jc; Gw^1/2 Jcw] of the contacts whose blocks are not
        // zero (a speculative contact carries no load and no lagged friction):
        // one level-3 product instead of a small rank-3 update per contact.
        void contact_hessian(ConstraintWorkspace& cws)
        {
            cws.H.triangularView<Lower>() = cws.A;
            int m = 0, idx = 0;
            for (const ContactConstraint& cc : cws.active())
            {
                const size_t i = static_cast<size_t>(idx);
                if (!cws.icf_G[i].isZero(0.0))
                {
                    cws.icf_Vd.middleRows(m, 3).noalias() = sqrt_psd(cws.icf_G[i]) * cc.Jc;
                    m += 3;
                }
                if ((cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0) && !cws.icf_Gw[i].isZero(0.0))
                {
                    cws.icf_Vd.middleRows(m, 3).noalias() = sqrt_psd(cws.icf_Gw[i]) * cc.Jcw;
                    m += 3;
                }
                ++idx;
            }
            if (m > 0)
                cws.H.selfadjointView<Lower>().rankUpdate(cws.icf_Vd.topRows(m).transpose());
            if (cws.n_model_rows > 0) // J_r' R^-1 J_r = W'W
                cws.H.selfadjointView<Lower>().rankUpdate(cws.row_W.transpose());
        }

        // ---- ICF exact line search ----
        // The residual r(qd) is the gradient of a convex cost l(qd), so along the
        // Newton direction Delta = -dqd the slope dl/dalpha = r(qd + alpha Delta).Delta
        // is increasing. Find its zero on [0, alpha_max] (Newton + bisection):
        //   dl/dalpha   = Delta^T A (qd - qd_free) + alpha Delta^T A Delta
        //                 - sum_i [ (Jc_i Delta).gamma_i + (Jcw_i Delta).m_i ]
        //   d2l/dalpha2 = Delta^T H Delta
        // A*Delta and Jc*Delta are computed once, so each evaluation is O(n_active).
        // The alpha = 0 values (vc, omega, J_r qd - b) come from contact_residual's
        // cache at the current qd.
        double icf_exact_line_search(double dt, ConstraintWorkspace& cws, const IcfOptions& icf_opt)
        {
            const size_t n_contacts = cws.active().size();

            // Delta = -dqd.
            cws.qd_rel = cws.qd - cws.qd_free;
            cws.A_delta.noalias() = cws.A * cws.dqd;               // = -A Delta
            double aa = cws.dqd.dot(cws.A_delta);                  // Delta^T A Delta
            double a0 = -cws.A_delta.dot(cws.qd_rel);              // Delta^T A (qd - qd_free)
            if (cws.n_model_rows > 0) // equality rows, quadratic: (J_r Delta)' R^-1 (J_r qd - b + alpha J_r Delta)
            {
                cws.row_direction.noalias() = cws.row_J * cws.dqd;         // = -J_r Delta
                for (int i = 0; i < cws.n_model_rows; ++i)
                {
                    if (cws.row_one_sided[i]) continue; // one-sided: per trial alpha, below
                    a0 -= cws.row_direction(i) * cws.row_Rinv(i) * cws.row_residual(i);
                    aa += cws.row_direction(i) * cws.row_Rinv(i) * cws.row_direction(i);
                }
            }
            for (size_t i = 0; i < n_contacts; ++i)
            {
                const ContactConstraint& cc = cws.active()[i];
                cws.ls_vc0[i] = cws.icf_vc[i];
                cws.ls_dvc[i].noalias() = -(cc.Jc * cws.dqd);
                if (cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0)
                {
                    cws.ls_w0[i] = cws.icf_w[i];
                    cws.ls_dw[i].noalias() = -(cc.Jcw * cws.dqd);
                }
            }

            // dl/dalpha and d2l/dalpha2 at alpha.
            auto eval = [&](double alpha, double& d1, double& d2) {
                d1 = a0 + alpha * aa;
                d2 = aa;
                for (int i = 0; i < cws.n_model_rows; ++i)
                    if (cws.row_one_sided[i])
                    {
                        const double e = cws.row_residual(i) - alpha * cws.row_direction(i);
                        if (e > 0.0)
                        {
                            d1 -= cws.row_direction(i) * cws.row_Rinv(i) * e;
                            d2 += cws.row_direction(i) * cws.row_Rinv(i) * cws.row_direction(i);
                        }
                    }
                Vector3d gamma, m;
                Matrix3d G, Gw;
                for (size_t i = 0; i < n_contacts; ++i)
                {
                    const ContactConstraint& cc = cws.active()[i];
                    const Vector3d vc = cws.ls_vc0[i] + alpha * cws.ls_dvc[i];
                    lagged_contact_impulse(cc.params, dt, vc, cc.normal, cc.depth0, cc.gamma_n0, gamma, &G, nullptr);
                    d1 -= cws.ls_dvc[i].dot(gamma);
                    d2 += cws.ls_dvc[i].dot(G * cws.ls_dvc[i]);
                    if (cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0)
                    {
                        const Vector3d w = cws.ls_w0[i] + alpha * cws.ls_dw[i];
                        lagged_contact_moment_impulse(cc.params, w, cc.normal, cc.gamma_n0, m, &Gw);
                        d1 -= cws.ls_dw[i].dot(m);
                        d2 += cws.ls_dw[i].dot(Gw * cws.ls_dw[i]);
                    }
                }
            };

            // dl/dalpha at 0 from the cached gradient: r . Delta.
            const double f0 = -cws.r.dot(cws.dqd);
            if (!(f0 < 0.0)) // round-off level near the solution
                return 1.0;
            const double tol = icf_opt.ls_rel_tol * (-f0);

            // Accept alpha_max if the cost still decreases there (usually the full step).
            const double alpha_max = icf_opt.ls_alpha_max;
            double f, fp;
            eval(alpha_max, f, fp);
            if (f <= std::numeric_limits<double>::epsilon())
                return alpha_max;

            // Initial guess: secant on dl/dalpha.
            double lo = 0.0, hi = alpha_max;             // f(lo) < 0 < f(hi)
            double alpha = alpha_max * (-f0) / (f - f0);
            if (!(alpha > lo && alpha < hi))
                alpha = 0.5 * (lo + hi);
            const double alpha_tol = icf_opt.ls_rel_tol * alpha;
            for (int it = 0; it < icf_opt.ls_max_iters; ++it)
            {
                eval(alpha, f, fp);
                if (std::abs(f) <= tol)
                    break;
                if (f < 0.0) lo = alpha; else hi = alpha;
                double next = fp > 0.0 ? alpha - f / fp : lo - 1.0;
                if (!(next > lo && next < hi))            // Newton left the bracket: bisect
                    next = 0.5 * (lo + hi);
                const double step = std::abs(next - alpha);
                alpha = next;
                if (step <= alpha_tol)
                    break;
            }
            return alpha;
        }
    } // namespace

    // ---- ICF core: lagged-friction Newton --
    ConstraintSolveStats internal::solve_constraints_icf(double dt, const MatrixXd& A,
                                          const VectorXd& qd_free, ConstraintWorkspace& cws,
                                          const IcfOptions& icf_opt,
                                          const vector<Vector3d>* geometry_velocity_bias,
                                          const vector<Vector3d>* geometry_angular_velocity_bias)
    {
        ConstraintSolveStats st;
        cws.qd = qd_free;
        cws.qd_free = qd_free;
        if (cws.active().empty() && cws.n_model_rows == 0)
        {
            cws.qd_prev_valid = false; // contact lapsed -> next step starts cold
            st.converged = true;
            return st;
        }

        cws.A = A;

        // A^-1 X with the step's factor, or a Cholesky of A computed once per solve.
        bool a_factored = false;
        auto solve_aonce = [&](auto&& X) {
            if (cws.step_llt)
            {
                X.array().colwise() /= cws.step_scale->array();
                cws.step_llt->solveInPlace(X);
                X.array().colwise() /= cws.step_scale->array();
                return;
            }
            if (!a_factored)
            {
                cws.row_llt.compute(cws.A);
                a_factored = true;
            }
            cws.row_llt.solveInPlace(X);
        };
        const int nc_all = static_cast<int>(cws.active().size());
        for (int i = 0; i < 2 * nc_all; ++i) cws.icf_AinvJ_ready[static_cast<size_t>(i)] = 0; // new A, J this step

        // Row regularization, SAP near-rigid: R_i = beta^2/(4 pi^2) w_i,
        // w_i = (J_r A^-1 J_r')_ii; beta = 1 (equality), 0.1 (one-sided: limits, unilateral cables).
        if (cws.n_model_rows > 0)
        {
            constexpr double NEAR_RIGID = 1.0 / (4.0 * M_PI * M_PI);
            constexpr double ONE_SIDED_BETA2 = 0.1 * 0.1;
            cws.row_AinvJt = cws.row_J.transpose();
            solve_aonce(cws.row_AinvJt);
            for (int i = 0; i < cws.n_model_rows; ++i)
            {
                const double w = cws.row_J.row(i).dot(cws.row_AinvJt.col(i));
                const double beta2 = cws.row_one_sided[i] ? ONE_SIDED_BETA2 : 1.0;
                cws.row_Rinv(i) = 1.0 / (beta2 * NEAR_RIGID * std::max(w, 1e-300));
                cws.row_W.row(i) = std::sqrt(cws.row_Rinv(i)) * cws.row_J.row(i);
            }
        }

        // Initial guess: last converged solution, else qd_free.
        if (cws.qd_prev_valid)
            cws.qd = cws.qd_prev;

        // Convergence, D = diag(M)^-1/2:
        //   ||D g|| <= eps*s  or  eta*||D^-1 dv|| <= eps*s,  s = max(1, ||D A qd_free||).
        const VectorXd& D = cws.icf_scale;
        cws.r_trial.noalias() = cws.A * cws.qd_free;
        const double scale = std::max(1.0, D.cwiseProduct(cws.r_trial).norm());
        const double tol_s = icf_opt.newton_tol * scale;

        // Low-rank Newton step (IcfOptions::low_rank): cws.dqd = H^-1 r without
        // forming H. Returns false (dense path) when it would cost more.
        const int n_dof = static_cast<int>(cws.A.rows());
        // With A = S L L^T S (the step's factor; S = I and L from a Cholesky of A
        // otherwise), A^-1 = S^-1 L^-T L^-1 S^-1, so with X = L^-1 S^-1 J^T (one
        // half-solve per column, cached for the step) and U = X G^1/2:
        //   H^-1 r = S^-1 L^-T (z - U (I + U^T U)^-1 U^T z),  z = L^-1 S^-1 r.
        auto half_solve = [&](auto&& X) { // X <- L^-1 S^-1 X
            if (cws.step_llt)
            {
                X.array().colwise() /= cws.step_scale->array();
                cws.step_llt->matrixL().solveInPlace(X);
                return;
            }
            if (!a_factored)
            {
                cws.row_llt.compute(cws.A);
                a_factored = true;
            }
            cws.row_llt.matrixL().solveInPlace(X);
        };
        auto back_solve = [&](auto&& X) { // X <- S^-1 L^-T X
            if (cws.step_llt)
            {
                cws.step_llt->matrixU().solveInPlace(X);
                X.array().colwise() /= cws.step_scale->array();
                return;
            }
            cws.row_llt.matrixU().solveInPlace(X);
        };
        bool rows_x_ready = false;
        auto low_rank_step = [&]() -> bool {
            int m = 0, n_new = 0, n_g = 0;
            int ci = 0;
            for (const ContactConstraint& cc : cws.active())
            {
                const size_t i = static_cast<size_t>(ci);
                if (!cws.icf_G[i].isZero(0.0)) { m += 3; ++n_g; n_new += cws.icf_AinvJ_ready[2 * i] ? 0 : 3; }
                if ((cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0) && !cws.icf_Gw[i].isZero(0.0))
                { m += 3; ++n_g; n_new += cws.icf_AinvJ_ready[2 * i + 1] ? 0 : 3; }
                ++ci;
            }
            int n_rows_active = 0;
            for (int i = 0; i < cws.n_model_rows; ++i)
                if (!cws.row_one_sided[i] || cws.row_residual(i) > 0.0) ++n_rows_active;
            if (n_rows_active > 0 && !rows_x_ready) n_new += cws.n_model_rows;
            m += n_rows_active;
            if (m > n_dof)
                return false;
            const double dof = n_dof, rank = m; // flop counts
            const double cost_low_rank = n_new * dof * dof + 2.0 * dof * dof + 3.0 * rank * dof + rank * rank * dof + rank * rank * rank / 3.0;
            const double cost_dense = n_g * 1.5 * dof * dof + n_rows_active * 0.5 * dof * dof + dof * dof * dof / 3.0 + 2.0 * dof * dof;
            if (cost_low_rank >= cost_dense)
                return false;

            // U = X G^1/2 over the active blocks
            auto U = cws.icf_U.leftCols(m);
            int c = 0;
            ci = 0;
            for (const ContactConstraint& cc : cws.active())
            {
                const size_t i = static_cast<size_t>(ci);
                if (!cws.icf_G[i].isZero(0.0))
                {
                    auto X = cws.icf_AinvJ.middleCols(6 * ci, 3);
                    if (!cws.icf_AinvJ_ready[2 * i])
                    {
                        X = cc.Jc.transpose();
                        half_solve(X);
                        cws.icf_AinvJ_ready[2 * i] = 1;
                    }
                    U.middleCols(c, 3).noalias() = X * sqrt_psd(cws.icf_G[i]);
                    c += 3;
                }
                if ((cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0) && !cws.icf_Gw[i].isZero(0.0))
                {
                    auto X = cws.icf_AinvJ.middleCols(6 * ci + 3, 3);
                    if (!cws.icf_AinvJ_ready[2 * i + 1])
                    {
                        X = cc.Jcw.transpose();
                        half_solve(X);
                        cws.icf_AinvJ_ready[2 * i + 1] = 1;
                    }
                    U.middleCols(c, 3).noalias() = X * sqrt_psd(cws.icf_Gw[i]);
                    c += 3;
                }
                ++ci;
            }
            if (n_rows_active > 0)
            {
                if (!rows_x_ready)
                {
                    cws.icf_XR = cws.row_J.transpose();
                    half_solve(cws.icf_XR);
                    rows_x_ready = true;
                }
                for (int i = 0; i < cws.n_model_rows; ++i)
                    if (!cws.row_one_sided[i] || cws.row_residual(i) > 0.0)
                        U.col(c++) = std::sqrt(cws.row_Rinv(i)) * cws.icf_XR.col(i);
            }

            VectorXd& z = cws.icf_y;
            z = cws.r;
            half_solve(z);
            if (m > 0)
            {
                auto S = cws.icf_S.topLeftCorner(m, m);
                S.setIdentity();
                S.selfadjointView<Lower>().rankUpdate(U.transpose());
                Ref<MatrixXd> s_ref(S);
                const LLT<Ref<MatrixXd>> llt(s_ref);
                if (llt.info() != Eigen::Success)
                    return false;
                auto t = cws.icf_t.head(m);
                t.noalias() = U.transpose() * z;
                S.template triangularView<Lower>().solveInPlace(t);
                S.template triangularView<Lower>().transpose().solveInPlace(t);
                z.noalias() -= U * t;
            }
            back_solve(z);
            cws.dqd = z;
            return true;
        };

        double gnorm = 0.0, eta = 1.0, step = 0.0, step_prev = 0.0;
        int k = 0;
        for (; k < icf_opt.newton_max_iters; ++k)
        {
            // Gradient first; the Hessian only if another step is needed.
            contact_residual(dt, cws, cws.qd, cws.r, geometry_velocity_bias, geometry_angular_velocity_bias);
            gnorm = D.cwiseProduct(cws.r).norm();
            if (k >= icf_opt.newton_min_iters && (gnorm < tol_s || (k > 0 && eta * step < tol_s)))
            {
                st.converged = true;
                break;
            }
            // Hessian reuse (Hairer & Wanner): theta = rate estimate;
            // refresh if linear convergence would miss the target iteration count.
            if (k > 1)
            {
                const double theta = std::clamp(step / step_prev, 0.0, 0.9999);
                eta = theta / (1.0 - theta);
                if (std::pow(theta, icf_opt.hessian_reuse_target_iterations - k) / (1.0 - theta) * step > tol_s)
                    cws.icf_fact_fresh = false;
            }
            if (icf_opt.low_rank && !icf_opt.hessian_reuse && low_rank_step())
            {
                cws.icf_fact_valid = false; // no dense factor this iteration
            }
            else
            {
                if (!(icf_opt.hessian_reuse && cws.icf_fact_valid && cws.icf_fact_fresh))
                {
                    contact_hessian(cws);
                    if (icf_opt.equilibrate) // S^-1 H S^-1, S = diag(sqrt(H_ii)): see contact_derivations 6.0
                    {
                        cws.s_equil = cws.H.diagonal().cwiseSqrt();
                        cws.H.array().colwise() /= cws.s_equil.array();
                        cws.H.array().rowwise() /= cws.s_equil.transpose().array();
                    }
                    cws.llt.compute(cws.H); // dense Cholesky (see IcfOptions)
                    cws.icf_fact_valid = cws.icf_fact_fresh = true;
                }
                if (icf_opt.equilibrate)
                {
                    cws.r_equil = cws.r.array() / cws.s_equil.array();
                    cws.dqd = cws.llt.solve(cws.r_equil);
                    cws.dqd.array() /= cws.s_equil.array();
                }
                else
                    cws.dqd = cws.llt.solve(cws.r);
            }

            const double alpha = icf_exact_line_search(dt, cws, icf_opt);
            cws.qd.noalias() -= alpha * cws.dqd;
            step_prev = step;
            step = alpha * cws.dqd.cwiseQuotient(D).norm(); // ||D^-1 dv||
        }
        // Limit reached: the last update may itself have converged.
        if (!st.converged)
        {
            contact_residual(dt, cws, cws.qd, cws.r, geometry_velocity_bias, geometry_angular_velocity_bias);
            gnorm = D.cwiseProduct(cws.r).norm();
            st.converged = gnorm < tol_s;
        }
        st.newton_iterations = k;            // Newton steps taken
        st.residual = gnorm / scale;    // relative: converged <=> residual < newton_tol

        // Store solved impulses; ICF carries no normal-load history.
        // The last contact_residual ran at the final qd: its cache holds the impulses.
        int idxg = 0;
        for (ContactConstraint& cc : cws.active())
        {
            const size_t i = static_cast<size_t>(idxg);
            cc.impulse = cws.icf_gamma[i];
            if (cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0)
                cc.moment_impulse = cws.icf_m[i];
            else
                cc.moment_impulse.setZero(); // no rolling/spin friction: skip the angular terms
            ++idxg;
        }

        if (cws.n_model_rows > 0) // row impulse -R^-1 (J_r qd - b)
        {
            cws.row_impulse = -cws.row_scaled;
        }

        cws.qd_prev = cws.qd;               // seed next step's warm start
        cws.qd_prev_valid = st.converged;   // only from a clean solve
        return st;
    }
} // namespace sorosimpp
