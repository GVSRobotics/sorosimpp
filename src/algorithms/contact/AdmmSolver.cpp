// The complementarity solver (NCP): proximal ADMM. See ConstraintSolver.hpp.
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



    namespace
    {
        // Half solves with A = S L L^T S (the step's factor, or S = I and a Cholesky
        // of A, computed by half_solve_step_matrix): half_solve_step_matrix X <- L^-1 S^-1 X, back_solve_step_matrix
        // X <- S^-1 L^-T X, so A^-1 = back_solve_step_matrix(half_solve_step_matrix(.)), and J A^-1 J^T =
        // X^T X with X = half_solve_step_matrix(J^T) -- half the solves of A^-1 J^T, and a
        // symmetric rank-k product instead of a general one.
        template <typename Derived>
        void half_solve_step_matrix(const MatrixXd& A, ConstraintWorkspace& cws, MatrixBase<Derived>& X)
        {
            if (cws.step_llt)
            {
                X.array().colwise() /= cws.step_scale->array();
                cws.step_llt->matrixL().solveInPlace(X);
            }
            else
            {
                cws.row_llt.compute(A);
                cws.row_llt.matrixL().solveInPlace(X);
            }
        }
        template <typename Derived>
        void back_solve_step_matrix(ConstraintWorkspace& cws, MatrixBase<Derived>& X) // after half_solve_step_matrix on the same A
        {
            if (cws.step_llt)
            {
                cws.step_llt->matrixU().solveInPlace(X);
                X.array().colwise() /= cws.step_scale->array();
            }
            else
                cws.row_llt.matrixU().solveInPlace(X);
        }

        // Orthonormal tangent frame for unit axis n: t1, t2 s.t. [t1 t2 n] is a
        // rotation. Robust pick of a reference axis not near-parallel to n.
        void tangent_frame(const Vector3d& n, Vector3d& t1, Vector3d& t2)
        {
            const Vector3d ref = (std::abs(n.x()) < 0.9) ? Vector3d::UnitX() : Vector3d::UnitY();
            t1 = (ref - n * ref.dot(n)).normalized();
            t2 = n.cross(t1);
        }

        // Euclidean projection onto the second-order (Lorentz/friction) cone
        // K_mu = { x in R^3 : ||x.head<2>()|| <= mu * x(2) } (Boyd &
        // Vandenberghe, "Convex Optimization").
        Vector3d soc_project(const Vector3d& x, double mu)
        {
            const double xn = x(2);
            const double xt_norm = x.head<2>().norm();
            // mu <= 0: cone degenerates to the ray {x_T=0, x_N>=0}. The
            // general formula's first branch (xt_norm <= mu*xn) reduces to
            // "0 <= 0" whenever xt_norm is 0 too, regardless of xn's sign, so
            // it must be special-cased or a tensile x_N slips through unprojected.
            if (mu <= 0.0)
                return Vector3d(0.0, 0.0, std::max(xn, 0.0));
            if (xt_norm <= mu * xn)
                return x; // already in the cone
            if (mu * xt_norm <= -xn)
                return Vector3d::Zero(); // in the negative polar cone
            const double scale = (mu * xt_norm + xn) / (mu * mu + 1.0);
            Vector3d p;
            p.head<2>() = (mu * scale / std::max(xt_norm, 1.0e-300)) * x.head<2>();
            p(2) = scale;
            return p;
        }

        using Vector6dLocal = Matrix<double, 6, 1>;

        // Euclidean projection onto the friction cone with rolling and spin
        // resistance (Acary & Bourrier 2021, "Coulomb friction with rolling
        // resistance as a cone complementarity problem"), block (r1, r2, s, t1,
        // t2, n) -- a contact-frame wrench impulse [moment; force]:
        //   K = { ||x_t|| <= mu x_n,  ||x_r|| <= mu_r x_n,  |x_s| <= mu_s x_n }.
        // For a fixed x_n = n each part is a clip (disk / disk / interval), so
        // the projection minimizes over n >= 0 the convex piecewise quadratic
        //   (n - x_n)^2 + sum_j max(d_j - k_j n, 0)^2,
        //   (k_j, d_j) = (mu, ||x_t||), (mu_r, ||x_r||), (mu_s, |x_s|),
        // whose derivative is increasing and linear between the breakpoints
        // d_j / k_j: n = (x_n + sum k_j d_j) / (1 + sum k_j^2) over the terms
        // still active at n, dropping the one with the lowest breakpoint while
        // n passes it. A part with k_j = 0 is clipped to zero.
        Vector6dLocal roll_cone_project(const Vector6dLocal& x, double mu, double mur, double mus)
        {
            const double k[3] = {mu, mur, mus};
            const double d[3] = {x.segment<2>(3).norm(), x.head<2>().norm(), std::abs(x(2))};
            bool active[3];
            for (int j = 0; j < 3; ++j)
                active[j] = k[j] > 0.0 && d[j] > 0.0;
            double n = 0.0;
            for (;;)
            {
                double num = x(5), den = 1.0;
                int lowest = -1;
                for (int j = 0; j < 3; ++j)
                {
                    if (!active[j]) continue;
                    num += k[j] * d[j];
                    den += k[j] * k[j];
                    if (lowest < 0 || d[j] / k[j] < d[lowest] / k[lowest]) lowest = j;
                }
                n = std::max(num / den, 0.0);
                if (lowest < 0 || n <= d[lowest] / k[lowest]) break;
                active[lowest] = false;
            }
            Vector6dLocal p;
            const double rt = mu * n, rr = mur * n, rs = mus * n;
            p.head<2>() = d[1] <= rr ? Vector2d(x.head<2>()) : Vector2d((rr / d[1]) * x.head<2>());
            p(2) = std::clamp(x(2), -rs, rs);
            p.segment<2>(3) = d[0] <= rt ? Vector2d(x.segment<2>(3)) : Vector2d((rt / d[0]) * x.segment<2>(3));
            p(5) = n;
            return p;
        }

        // Projection of block i (width bw: 3 = Coulomb, 6 = + rolling/spin).
        template <typename In, typename Out>
        void cone_project(const In& x, int bw, int i, double mu, double mur, double mus, Out&& out)
        {
            if (bw == 3)
                out.template segment<3>(3 * i) = soc_project(x.template segment<3>(3 * i), mu);
            else
                out.template segment<6>(6 * i) = roll_cone_project(x.template segment<6>(6 * i), mu, mur, mus);
        }

        // De Saxce correction, per contact block of width bw:
        //   Gamma(sigma)_i,n = mu_i ||sigma_i,t|| (+ mu_r,i ||sigma_i,r|| + mu_s,i |sigma_i,s| when bw = 6),
        // zero in every other row. mur/mus are read only when bw = 6.
        void de_saxce_correction(const Ref<const VectorXd>& sigma, const Ref<const VectorXd>& mu,
                               const Ref<const VectorXd>& mur, const Ref<const VectorXd>& mus,
                               int bw, Ref<VectorXd> out)
        {
            const int n_contacts = static_cast<int>(mu.size());
            out.setZero(); // out is already sized bw*n_contacts by the caller -- no resize here
            if (bw == 3)
                for (int i = 0; i < n_contacts; ++i)
                    out(3 * i + 2) = mu(i) * sigma.segment(3 * i, 2).norm();
            else
                for (int i = 0; i < n_contacts; ++i)
                    out(6 * i + 5) = mu(i) * sigma.segment(6 * i + 3, 2).norm()
                                     + mur(i) * sigma.segment(6 * i, 2).norm()
                                     + mus(i) * std::abs(sigma(6 * i + 2));
        }

        // Largest eigenvalue via Lanczos.
        // Caller provides scratch buffers and a reusable eigen-solver.
        template <typename Derived>
        double lanczos_max_eigenvalue(const MatrixBase<Derived>& S, int iters,
                                Ref<VectorXd> v_buf, Ref<VectorXd> w_buf, Ref<VectorXd> v_prev_buf,
                                Ref<VectorXd> alpha_buf, Ref<VectorXd> beta_buf)
        {
            const Index n = S.rows();
            const int m = std::min({std::max(iters, 1), static_cast<int>(n),
                                    static_cast<int>(alpha_buf.size()), static_cast<int>(beta_buf.size())});
            auto v = v_buf.head(n);
            auto w = w_buf.head(n);
            auto v_prev = v_prev_buf.head(n);
            auto alpha = alpha_buf.head(m);
            auto beta = beta_buf.head(m); // beta(k): off-diagonal between Krylov vectors k, k+1

            v.setConstant(1.0 / std::sqrt(static_cast<double>(n)));
            v_prev.setZero();
            double beta_prev = 0.0;
            int k_done = 0;
            for (int k = 0; k < m; ++k)
            {
                w.noalias() = S * v;
                if (k > 0)
                    w.noalias() -= beta_prev * v_prev;
                const double a = v.dot(w);
                alpha(k) = a;
                w.noalias() -= a * v;
                const double b = w.norm();
                k_done = k + 1;
                if (b < 1.0e-300)
                    break; // Krylov subspace exhausted -- invariant subspace found exactly
                beta(k) = b;
                v_prev = v;
                v.noalias() = w / b;
                beta_prev = b;
            }

            if (k_done == 1)
                return alpha(0);

            // Largest eigenvalue of tridiag(alpha, beta) by Sturm bisection: below(x) counts
            // the eigenvalues < x (negative pivots of T - x I), Gershgorin brackets them.
            auto below = [&](double x) {
                int count = 0;
                double d = 1.0;
                for (int i = 0; i < k_done; ++i)
                {
                    const double off = i > 0 ? beta(i - 1) * beta(i - 1) : 0.0;
                    d = alpha(i) - x - (i > 0 ? off / d : 0.0);
                    if (d == 0.0) d = -1.0e-300;
                    if (d < 0.0) ++count;
                }
                return count;
            };
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (int i = 0; i < k_done; ++i)
            {
                const double r = (i > 0 ? std::abs(beta(i - 1)) : 0.0) + (i + 1 < k_done ? std::abs(beta(i)) : 0.0);
                lo = std::min(lo, alpha(i) - r);
                hi = std::max(hi, alpha(i) + r);
            }
            for (int it = 0; it < 200 && hi - lo > 1.0e-15 * std::max(std::abs(lo), std::abs(hi)); ++it)
            {
                const double mid = 0.5 * (lo + hi);
                (below(mid) == k_done ? hi : lo) = mid;
            }
            return hi;
        }
    } // namespace

    NcpAdmmStats solve_constraints_ncp_admm(const ContactParams& params, double dt, const MatrixXd& A,
                                     const VectorXd& qd_free, ConstraintWorkspace& cws,
                                     const NcpAdmmOptions& opt,
                                     const vector<Vector3d>* geometry_velocity_bias,
                                     const vector<Vector3d>* geometry_angular_velocity_bias)
    {
        NcpAdmmStats st;
        // Check scalar domains before clamping/dividing or changing warm state.
        if (!(opt.eta >= 0.0 && opt.tau > 0.0 && opt.tau_prox >= 0.0 &&
              opt.rho_min > 0.0 && opt.rho_max >= opt.rho_min && opt.alpha > 1.0 &&
              opt.p_step >= 0.0 &&
              opt.rho_update_ratio >= 0.0 && opt.rho_min_update_frequency >= 0 &&
              opt.dual_momentum >= 0.0 && opt.dual_momentum < 1.0 &&
              opt.rho_momentum >= 0.0 && opt.rho_momentum < 1.0 &&
              opt.eps_abs >= 0.0 && opt.eps_rel >= 0.0 && opt.max_iters >= 0))
            throw std::invalid_argument("solve_constraints_ncp_admm: invalid ADMM option domain");
        cws.qd = qd_free;
        if (cws.active().empty() && cws.n_model_rows == 0)
        {
            cws.ncp_n_prev = 0;
            st.converged = true;
            return st;
        }

        resolve_contact_params(params, cws); // per-contact material
        const int n_contacts = static_cast<int>(cws.active().size());

        // Block width: 6 (r1, r2, s, t1, t2, n) when some contact resists
        // rolling or spin, else 3 -- the Coulomb-only solve, unchanged.
        int bw = 3;
        if (opt.roll_spin_friction)
            for (const ContactConstraint& cc : cws.active())
                if (cc.params.mu_roll > 0.0 || cc.params.mu_spin > 0.0)
                {
                    bw = 6;
                    break;
                }
        if (bw > cws.ncp_block_cap)
            throw std::runtime_error(
                "solve_constraints_ncp_admm: rolling/spin resistance needs the workspace sized for 6-row blocks "
                "-- resize(model, cm, max_contacts, 6) (StepWorkspace::resize does so when "
                "NcpAdmmOptions::roll_spin_friction is set)");

        // Rows of a block: [r1 r2 s] (bw = 6 only), then [t1 t2 n]. force_row is the
        // offset of the force rows, normal_row the normal row's.
        const int force_row = bw - 3, normal_row = bw - 1;
        // Stacked rows: [model rows (closures, cables, limits) | contact blocks].
        const int n_model_rows = cws.n_model_rows;
        const int c0 = n_model_rows;          // first contact row
        const int n_contact_rows = bw * n_contacts;
        const int n_total = n_model_rows + n_contact_rows;
        const int n_dof = static_cast<int>(A.rows());
        if (n_contacts > static_cast<int>(cws.ncp_R_local.size()) || n_total > static_cast<int>(cws.ncp_J_local.rows()))
            throw std::runtime_error("solve_constraints_ncp_admm: ConstraintWorkspace not sized for these rows "
                                     "-- resize after changing the model");

        // ---- assemble the per-contact local (t1, t2, n=normal) frame, the
        // stacked contact-frame Jacobian, and the position bias. A 6-row block
        // is the relative twist in the contact frame g_c = (R_loc, x*):
        // [R^T Jcw; R^T Jc] = Ad(g_c^-1) J_rel, [omega; v] as J_rel ---------
        auto J_local = cws.ncp_J_local.topRows(n_total);
        auto mu = cws.ncp_mu.head(n_contacts);
        auto mur = cws.ncp_mu_roll.head(n_contacts);
        auto mus = cws.ncp_mu_spin.head(n_contacts);
        vector<Matrix3d, aligned_allocator<Matrix3d>>& R_loc = cws.ncp_R_local; // columns [t1 t2 n], local -> ambient
        int idx = 0;
        for (const ContactConstraint& cc : cws.active())
        {
            const Vector3d n_s = cc.normal; // local +normal == separating direction
            Vector3d t1, t2;
            tangent_frame(n_s, t1, t2);
            R_loc[idx].col(0) = t1;
            R_loc[idx].col(1) = t2;
            R_loc[idx].col(2) = n_s;
            J_local.row(c0 + bw * idx + force_row + 0).noalias() = t1.transpose() * cc.Jc; // noalias: no 1 x n_dof temporary
            J_local.row(c0 + bw * idx + force_row + 1).noalias() = t2.transpose() * cc.Jc;
            J_local.row(c0 + bw * idx + force_row + 2).noalias() = n_s.transpose() * cc.Jc;
            mu(idx) = cc.params.mu;
            if (bw == 6)
            {
                // Angular rows: B rel A about t1, t2 (roll) and n (spin), unit directions
                // (scaled after the half-solve); a zero coefficient gives a zero row.
                const double kr = std::max(cc.params.mu_roll, 0.0), ks = std::max(cc.params.mu_spin, 0.0);
                J_local.row(c0 + 6 * idx + 0).noalias() = (kr > 0.0 ? t1 : Vector3d::Zero()).transpose() * cc.Jcw;
                J_local.row(c0 + 6 * idx + 1).noalias() = (kr > 0.0 ? t2 : Vector3d::Zero()).transpose() * cc.Jcw;
                J_local.row(c0 + 6 * idx + 2).noalias() = (ks > 0.0 ? n_s : Vector3d::Zero()).transpose() * cc.Jcw;
            }
            ++idx;
        }
        // Model rows J_r qd = b: multipliers in R^m, one-sided rows in (-inf, 0].
        if (n_model_rows > 0)
            J_local.topRows(n_model_rows) = cws.row_J;

        // X = L^-1 S^-1 J^T (A = S L L^T S), so G = J A^-1 J^T = X^T X
        auto X_half = cws.ncp_AinvJ_t.leftCols(n_total);
        X_half = J_local.transpose();
        half_solve_step_matrix(A, cws, X_half); // n_dof x n_total
        // Angular row scaling (bw = 6), so one ADMM penalty fits all rows:
        //   s_r = sqrt(G_nn / mean(G_r1r1, G_r2r2)),  s_s = sqrt(G_nn / G_ss),  G_jj = |X col j|^2
        //   unknowns m / s, J rows * s, apertures mu_roll / s_r, mu_spin / s_s (same problem)
        //   a vanishing diagonal: s = mu
        if (bw == 6)
        {
            auto sr = cws.ncp_roll_scale.head(n_contacts);
            auto ss = cws.ncp_spin_scale.head(n_contacts);
            idx = 0;
            for (const ContactConstraint& cc : cws.active())
            {
                const int r = c0 + 6 * idx;
                const double kr = std::max(cc.params.mu_roll, 0.0), ks = std::max(cc.params.mu_spin, 0.0);
                const double gn = X_half.col(r + normal_row).squaredNorm();
                const double gr = 0.5 * (X_half.col(r).squaredNorm() + X_half.col(r + 1).squaredNorm());
                const double gs = X_half.col(r + 2).squaredNorm();
                sr(idx) = kr > 0.0 ? (gn > 0.0 && gr > 0.0 ? std::sqrt(gn / gr) : kr) : 0.0;
                ss(idx) = ks > 0.0 ? (gn > 0.0 && gs > 0.0 ? std::sqrt(gn / gs) : ks) : 0.0;
                mur(idx) = kr > 0.0 ? kr / sr(idx) : 0.0; // cone apertures in the scaled unknowns
                mus(idx) = ks > 0.0 ? ks / ss(idx) : 0.0;
                for (int a = 0; a < 3; ++a)
                {
                    const double sc = a < 2 ? sr(idx) : ss(idx);
                    X_half.col(r + a) *= sc;
                    J_local.row(r + a) *= sc;
                }
                ++idx;
            }
        }
        auto G = cws.ncp_G.topLeftCorner(n_total, n_total);
        G.triangularView<Lower>().setZero();
        G.selfadjointView<Lower>().rankUpdate(X_half.transpose());  // n_total x n_total, Delassus (local frame)
        G.triangularView<StrictlyUpper>() = G.transpose();          // symmetric from the lower triangle

        auto g = cws.ncp_gbias.head(n_total);
        g.noalias() = J_local * qd_free;
        if (geometry_velocity_bias)
        {
            assert(static_cast<int>(geometry_velocity_bias->size()) == n_contacts &&
                  "geometry_velocity_bias must have one entry per active contact");
            for (int i = 0; i < n_contacts; ++i)
                g.segment<3>(c0 + bw * i + force_row).noalias() += R_loc[i].transpose() * (*geometry_velocity_bias)[i];
        }
        if (bw == 6 && geometry_angular_velocity_bias)
        {
            assert(static_cast<int>(geometry_angular_velocity_bias->size()) == n_contacts &&
                  "geometry_angular_velocity_bias must have one entry per active contact");
            // Angular velocity the prescribed joints give each contact (known columns
            // were removed from J), in the contact frame and scaled like its rows.
            for (int i = 0; i < n_contacts; ++i)
            {
                const Vector3d w = R_loc[i].transpose() * (*geometry_angular_velocity_bias)[i];
                g(c0 + 6 * i + 0) += cws.ncp_roll_scale(i) * w(0);
                g(c0 + 6 * i + 1) += cws.ncp_roll_scale(i) * w(1);
                g(c0 + 6 * i + 2) += cws.ncp_spin_scale(i) * w(2);
            }
        }
        if (n_model_rows > 0)
            g.head(n_model_rows) -= cws.row_b; // row "velocity" J_r qd - b
        auto Rdiag = cws.ncp_Rdiag.head(n_total);
        Rdiag.setZero();
        idx = 0;
        for (const ContactConstraint& cc : cws.active())
        {
            // gap_next = -depth0 + dt*vn_sep >= 0, so sigma_N = vn_sep - depth0/dt:
            // a gap (depth0 < 0) may close in one step; Baumgarte scales only
            // the penetration correction.
            double bias = (cc.depth0 > 0.0 ? opt.baumgarte : 1.0) * cc.depth0 / dt;
            // Restitution (Moreau-Jean): vn_sep >= e*v_approach, with the
            // start-of-step approach speed -vn0, for every point reaching the
            // surface within the step. A resting contact has vn0 ~ 0, so no target.
            const double v_approach0 = std::max(-cc.vn0, 0.0);
            if (cc.depth0 + dt * v_approach0 >= 0.0)
                bias = std::max(bias, opt.restitution * v_approach0);
            g(c0 + bw * idx + normal_row) -= bias;
            if (!opt.rigid && cc.params.k > 0.0)
                Rdiag(c0 + bw * idx + normal_row) = 1.0 / (dt * dt * cc.params.k); // R = 1/k, dt-scaled to impulse units
            ++idx;
        }

        // Proximal ADMM on normal + tangential (Coulomb) impulses, and with
        // bw = 6 the rolling/spin moment impulses in the same cone.
        //
        // Warm start: each point takes the impulse of the closest previous point
        // of the same pair; a new pair starts at 0. Then the impulse-only init:
        // f = guess, y = cone projection of f, dual z from the current contact velocity.
        // De Saxce correction on the contact blocks; zero on the constraint rows.
        auto de_saxce = [&](const auto& sigma, auto& out) {
            out.head(n_model_rows).setZero();
            de_saxce_correction(sigma.segment(c0, n_contact_rows), mu, mur, mus, bw, out.segment(c0, n_contact_rows));
        };
        auto f = cws.ncp_f.head(n_total);
        auto y = cws.ncp_y.head(n_total);
        auto z = cws.ncp_z.head(n_total);
        auto s = cws.ncp_s.head(n_total);
        idx = 0;
        // One-to-one: a previous point seeds at most one current point (a pair that
        // gains points, e.g. a line contact becoming a patch, must not count the same
        // impulse twice); a current point left without one starts at 0.
        for (int j = 0; j < cws.ncp_n_prev; ++j) cws.ncp_prev_used[j] = 0;
        for (const ContactConstraint& cc : cws.active())
        {
            int warm = -1;
            double closest = std::numeric_limits<double>::infinity();
            for (int j = 0; opt.warmstart && j < cws.ncp_n_prev; ++j)
                if (cws.ncp_prev_pair[j] == cc.pair && !cws.ncp_prev_used[j])
                {
                    const double d = (cc.witness - cws.ncp_prev_witness[j]).norm();
                    if (d < closest)
                    {
                        closest = d;
                        warm = j;
                    }
                }
            if (warm >= 0) cws.ncp_prev_used[warm] = 1;
            // Stored in geometry-A coordinates; R_loc^T maps it into this contact frame.
            if (warm >= 0)
                f.segment<3>(c0 + bw * idx + force_row) = R_loc[idx].transpose() * cws.ncp_prev_impulse[warm];
            else
                f.segment<3>(c0 + bw * idx + force_row).setZero();
            if (bw == 6)
            {
                f.segment<3>(c0 + 6 * idx).setZero();
                if (warm >= 0) // physical moment -> scaled unknowns (m_r / s_r, m_s / s_s)
                {
                    const Vector3d m_loc = R_loc[idx].transpose() * cws.ncp_prev_moment_impulse[warm];
                    if (cc.params.mu_roll > 0.0) f.segment<2>(c0 + 6 * idx) = m_loc.head<2>() / cws.ncp_roll_scale(idx);
                    if (cc.params.mu_spin > 0.0) f(c0 + 6 * idx + 2) = m_loc(2) / cws.ncp_spin_scale(idx);
                }
            }
            cone_project(f.segment(c0, n_contact_rows), bw, idx, mu(idx), bw == 6 ? mur(idx) : 0.0,
                        bw == 6 ? mus(idx) : 0.0, y.segment(c0, n_contact_rows));
            ++idx;
        }
        if (n_model_rows > 0) // row impulses: last solve's (one-sided rows clamped below)
        {
            f.head(n_model_rows) = cws.row_impulse;
            for (int i = 0; i < n_model_rows; ++i)
                if (cws.row_one_sided[i]) f(i) = std::min(0.0, f(i));
            y.head(n_model_rows) = f.head(n_model_rows);
        }

        // sigma = (G + R) y + g: physical compliance belongs here, but the
        // algorithmic proximal/ADMM terms eta and tau*rho do not. With no
        // cached impulse this also matches the cold seed z = g + Gamma(g).
        z.noalias() = G * y;
        z.array() += Rdiag.array() * y.array();
        z += g;
        de_saxce(z, s); // separate scratch: it clears its output
        z += s;

        auto f_prev = cws.ncp_f_prev.head(n_total); f_prev = f;
        auto y_prev = cws.ncp_y_prev.head(n_total); y_prev = y;
        auto z_prev = cws.ncp_z_prev.head(n_total); z_prev = z;
        auto rhs = cws.ncp_rhs.head(n_total);
        auto r_comp = cws.ncp_r_comp.head(n_contacts);

        // Reference: Pinocchio, ADMMConstraintSolverTpl::solveImpl.
        const bool reuse_rho = opt.warmstart_rho && cws.ncp_rho_warm > 0.0;
        double rho = reuse_rho ? cws.ncp_rho_warm : opt.rho0;
        double p = reuse_rho ? cws.ncp_p_warm : opt.p0;
        const double m = std::max(Rdiag.minCoeff() + opt.eta, 1.0e-300);
        bool have_L = false;
        double L = 0.0, kappa = 0.0;
        auto ensure_L = [&]() {
            if (have_L) return;
            auto G_R_eta = cws.ncp_G_R_eta.topLeftCorner(n_total, n_total);
            G_R_eta = G;
            G_R_eta.diagonal() += Rdiag;
            G_R_eta.diagonal().array() += opt.eta;
            L = std::max(lanczos_max_eigenvalue(G_R_eta, opt.power_iters, cws.ncp_lanczos_V, cws.ncp_lanczos_W,
                                          cws.ncp_lanczos_V_prev, cws.ncp_lanczos_alpha, cws.ncp_lanczos_beta),
                        1.0e-300);
            kappa = L / m;
            have_L = true;
        };
        if (rho <= 0.0)
        {
            ensure_L();
            rho = std::sqrt(m * L) * std::pow(kappa, p);
        }
        rho = std::clamp(rho, opt.rho_min, opt.rho_max);
        const double eta_prox = opt.tau_prox * opt.eta; // proximal weight

        // Test the physical NCP before any iterations. y already belongs to K;
        // z = (G+R)y+g+Gamma((G+R)y+g) must belong to its dual cone and be
        // complementary to y. Moreau: proj_{K*}(z)-z = proj_K(-z), including mu=0.
        auto r_prim = cws.ncp_r_prim.head(n_total);
        auto r_dual = cws.ncp_r_dual.head(n_total);
        r_prim.setZero();
        if (bw == 3)
            for (int i = 0; i < n_contacts; ++i)
            {
                r_dual.segment<3>(c0 + 3 * i) = soc_project(-z.segment<3>(c0 + 3 * i), mu(i));
                r_comp(i) = std::abs(y.segment<3>(c0 + 3 * i).dot(z.segment<3>(c0 + 3 * i)));
            }
        else
            for (int i = 0; i < n_contacts; ++i)
            {
                r_dual.segment<6>(c0 + 6 * i) = roll_cone_project(-z.segment<6>(c0 + 6 * i), mu(i), mur(i), mus(i));
                r_comp(i) = std::abs(y.segment<6>(c0 + 6 * i).dot(z.segment<6>(c0 + 6 * i)));
            }
        double one_sided_comp = 0.0;
        for (int i = 0; i < n_model_rows; ++i)
        {
            r_dual(i) = cws.row_one_sided[i] ? std::max(0.0, z(i)) : z(i);
            if (cws.row_one_sided[i]) one_sided_comp = std::max(one_sided_comp, std::abs(y(i) * z(i)));
        }
        double last_rprim = 0.0;
        double last_rdual = r_dual.lpNorm<Infinity>();
        double last_rcomp = std::max(one_sided_comp, n_contacts > 0 ? r_comp.lpNorm<Infinity>() : 0.0);
        bool converged = last_rdual <= opt.eps_abs && last_rcomp <= opt.eps_abs;
        if (opt.min_iters > 0 && opt.max_iters > 0) converged = false; // iterate at least min_iters times
        int iters_done = 0;

        // Ma = G + R + (eta + tau rho) I is SPD: Cholesky in place, its L in Ma's lower triangle.
        auto Ma = cws.ncp_Ma.topLeftCorner(n_total, n_total);
        bool ma_llt = true;
        auto factorize = [&]() {
            Ma = G;
            Ma.diagonal() += Rdiag;
            Ma.diagonal().array() += eta_prox + opt.tau * rho;
            Ref<MatrixXd> ma_ref(Ma);
            const LLT<Ref<MatrixXd>> llt(ma_ref);
            ma_llt = llt.info() == Eigen::Success;
            if (!ma_llt) // numerically indefinite: LDLT of the rebuilt matrix
            {
                Ma = G;
                Ma.diagonal() += Rdiag;
                Ma.diagonal().array() += eta_prox + opt.tau * rho;
                cws.ncp_Ma_ldlt.compute(Ma);
            }
        };
        auto solve_Ma = [&](auto& x) { // x <- Ma^-1 x
            if (ma_llt)
            {
                Ma.template triangularView<Lower>().solveInPlace(x);
                Ma.template triangularView<Lower>().transpose().solveInPlace(x);
            }
            else
                cws.ncp_Ma_ldlt.solveInPlace(x);
        };
        double spectral_factor = 1.0;
        if (!converged)
        {
            if (opt.update_rule == NcpAdmmUpdateRule::Spectral)
            {
                ensure_L();
                spectral_factor = std::pow(kappa, opt.p_step);
            }
            factorize();
        }

        const double g_norm_inf = g.lpNorm<Infinity>();
        double f_previous_norm = f.lpNorm<Infinity>();
        double y_previous_norm = y.lpNorm<Infinity>();
        double z_previous_norm = z.lpNorm<Infinity>();
        int since_rho_update = 0;
        auto shifted = cws.ncp_shifted.head(n_total);
        // y = projection of `shifted` onto the cones (contact rows) and R^m
        // (constraint rows; one-sided rows (-inf, 0]).
        auto project_shifted = [&]() {
            if (bw == 3)
                for (int i = 0; i < n_contacts; ++i)
                    y.segment<3>(c0 + 3 * i) = soc_project(shifted.segment<3>(c0 + 3 * i), mu(i));
            else
                for (int i = 0; i < n_contacts; ++i)
                    y.segment<6>(c0 + 6 * i) = roll_cone_project(shifted.segment<6>(c0 + 6 * i), mu(i), mur(i), mus(i));
            if (n_model_rows > 0)
                y.head(n_model_rows) = shifted.head(n_model_rows); // constraint rows: R^m, one-sided clamped below
            for (int i = 0; i < n_model_rows; ++i)
                if (cws.row_one_sided[i]) y(i) = std::min(0.0, y(i));
        };

        // Anderson history, a ring of the last `capacity` iterates (aa_idx: newest column;
        // i < aa_size <= aa_cap, so aa_idx + aa_cap - i - 1 never wraps below zero).
        const std::size_t aa_cap = static_cast<std::size_t>(std::max(opt.anderson_capacity, 0));
        if (aa_cap > 0 && cws.ncp_aa_F.cols() != static_cast<Index>(aa_cap))
        {
            const Index rows = cws.ncp_J_local.rows();
            const Index cols_m = static_cast<Index>(aa_cap > 1 ? aa_cap - 1 : 0);
            cws.ncp_aa_F.setZero(rows, static_cast<Index>(aa_cap));
            cws.ncp_aa_Z.setZero(rows, static_cast<Index>(aa_cap));
            cws.ncp_aa_dZ.setZero(rows, static_cast<Index>(aa_cap));
            cws.ncp_aa_M.setZero(rows, cols_m);
            cws.ncp_aa_w.setZero(cols_m);
            cws.ncp_aa_MtM.setZero(cols_m, cols_m);
            cws.ncp_aa_Mtz.setZero(cols_m);
            cws.ncp_aa_llt.compute(MatrixXd::Identity(cols_m, cols_m));
        }
        std::size_t aa_size = 0, aa_idx = 0;
        auto aa_push_back = [&]() { // store f, z and z - z_prev
            if (aa_size > 0)
                aa_idx = (aa_idx + 1) % aa_cap;
            const Index c = static_cast<Index>(aa_idx);
            cws.ncp_aa_F.col(c).head(n_total) = f;
            cws.ncp_aa_Z.col(c).head(n_total) = z;
            cws.ncp_aa_dZ.col(c).head(n_total) = z - z_prev;
            aa_size = std::min(aa_size + 1, aa_cap);
        };
        auto aa_fit_and_accelerate = [&]() { // least-squares weights w, then the accelerated f_prev, z_prev
            const Index c_idx = static_cast<Index>(aa_idx);
            if (aa_size >= 2 && aa_size >= aa_cap)
            {
                const Index m = static_cast<Index>(aa_size - 1);
                for (std::size_t i = 0; i < aa_size - 1; ++i)
                {
                    const Index i1 = static_cast<Index>((aa_idx + aa_cap - i) % aa_cap);
                    const Index i2 = static_cast<Index>((aa_idx + aa_cap - i - 1) % aa_cap);
                    cws.ncp_aa_M.col(static_cast<Index>(i)).head(n_total) =
                        cws.ncp_aa_dZ.col(i1).head(n_total) - cws.ncp_aa_dZ.col(i2).head(n_total);
                }
                // Least squares min |M w - dz| by its normal equations (m x m, fixed size),
                // with a ridge of 1e-12 trace / m against a rank-deficient history.
                const auto Mh = cws.ncp_aa_M.topLeftCorner(n_total, m);
                auto MtM = cws.ncp_aa_MtM.topLeftCorner(m, m);
                auto Mtz = cws.ncp_aa_Mtz.head(m);
                MtM.noalias() = Mh.transpose() * Mh;
                Mtz.noalias() = Mh.transpose() * cws.ncp_aa_dZ.col(c_idx).head(n_total);
                MtM.diagonal().array() += std::max(1.0e-12 * MtM.trace() / static_cast<double>(m), 1.0e-300);
                cws.ncp_aa_llt.compute(MtM);
                cws.ncp_aa_w.head(m) = Mtz;
                cws.ncp_aa_llt.solveInPlace(cws.ncp_aa_w.head(m));
            }
            f_prev = cws.ncp_aa_F.col(c_idx).head(n_total);
            z_prev = cws.ncp_aa_Z.col(c_idx).head(n_total);
            if (aa_size < 2 || aa_size < aa_cap)
                return;
            for (std::size_t i = 0; i < aa_size - 1; ++i)
            {
                const Index i1 = static_cast<Index>((aa_idx + aa_cap - i) % aa_cap);
                const Index i2 = static_cast<Index>((aa_idx + aa_cap - i - 1) % aa_cap);
                const double w = cws.ncp_aa_w(static_cast<Index>(i));
                f_prev.noalias() -= w * (cws.ncp_aa_F.col(i1).head(n_total) - cws.ncp_aa_F.col(i2).head(n_total));
                z_prev.noalias() -= w * (cws.ncp_aa_Z.col(i1).head(n_total) - cws.ncp_aa_Z.col(i2).head(n_total));
            }
        };
        double aa_prev_primal = std::numeric_limits<double>::max();

        // Active-set polishing (NcpAdmmOptions::polish). A contact block of width bw
        // has a normal row and friction parts, each a disk or interval of the cone
        // scaled by the normal impulse: bw = 3, the force (t1, t2) with aperture mu;
        // bw = 6, also the rolling moment (r1, r2) and the spin (s), in the scaled
        // units the solve uses (apertures 1, or 0 when the coefficient is zero).
        // Mode per contact: 0 open (y = 0); else 1 + one bit per part that slides.
        // A closed contact has sigma_N = 0; a sticking part sigma_part = 0; a sliding
        // part sits on its cone edge against its slip, y_part + k y_N sigma_part /
        // |sigma_part| = 0 (sign(sigma_s) for the spin); a part with k = 0 has
        // y_part = 0. Per model row: 1 equality (bilateral, or one-sided at y < 0),
        // 0 inactive (y = 0). Unknowns: y on the rows not fixed at zero, one equation
        // each, F(y) = 0, nonlinear only through the slip directions. Newton from the
        // ADMM iterate, each step by the ridge-regularized normal equations of J
        // (redundant contacts make J singular; the ridge picks the least-norm split)
        // with one refinement step and a backtracking line search on |F|. Accepted
        // only if the result passes the NCP residual tests (primal cone, dual cone,
        // complementarity) at the iteration's tolerances.
        struct PolishPart { int off, dim; };
        const int n_parts = bw == 3 ? 1 : 3;
        const PolishPart parts3[1] = {{0, 2}};
        const PolishPart parts6[3] = {{3, 2}, {0, 2}, {2, 1}}; // force, rolling, spin
        const PolishPart* parts = bw == 3 ? parts3 : parts6;
        auto aperture = [&](int i, int p) { return p == 0 ? mu(i) : (p == 1 ? mur(i) : mus(i)); };
        const bool can_polish = opt.polish && opt.polish_stable > 0;
        signed char* pmode = cws.ncp_pol_mode.data();
        for (int i = 0; i < n_contacts + n_model_rows; ++i) pmode[i] = -1;
        int stable = 0;
        // Polish budget in flops (machine-independent), carried across solves:
        //   credit += one ADMM iteration's cost (two triangular solves, 2 n^2), capped at 200 iterations
        //   attempt if credit >= backoff * the cost of ~6 Newton steps on the n_x free rows
        //   (1.4 n_x^3 each); credit -= the work actually done
        //   backoff: x2 per failure (<= 8), 1 after a success
        // So the polish costs at most about what ADMM does, and an attempt costing more
        // than 200 ADMM iterations (a large reduced system) is never made.
        double& polish_credit = cws.ncp_polish_credit; // persists across solves
        const double admm_iter_cost = 2.0 * double(n_total) * double(n_total);
        const double credit_cap = 200.0 * admm_iter_cost; // no unbounded banking
        double polish_work = 0.0; // flops the polish actually spent (charged to the budget)
        // the NCP residuals of one contact block (y, z): primal / dual cone, complementarity
        auto block_residuals = [&](const auto& Yv, const auto& Zv, int i, double& rp, double& rd, double& rc) {
            const int r = c0 + bw * i;
            if (bw == 3)
            {
                const Vector3d yc = Yv.template segment<3>(r), zc = Zv.template segment<3>(r);
                rp = std::max(rp, (yc - soc_project(yc, mu(i))).template lpNorm<Infinity>());
                rd = std::max(rd, soc_project(-zc, mu(i)).template lpNorm<Infinity>());
                rc = std::max(rc, std::abs(yc.dot(zc)));
            }
            else
            {
                const Vector6dLocal yc = Yv.template segment<6>(r), zc = Zv.template segment<6>(r);
                rp = std::max(rp, (yc - roll_cone_project(yc, mu(i), mur(i), mus(i))).template lpNorm<Infinity>());
                rd = std::max(rd, roll_cone_project(-zc, mu(i), mur(i), mus(i)).template lpNorm<Infinity>());
                rc = std::max(rc, std::abs(yc.dot(zc)));
            }
        };
        // One polish for the current modes pmode:
        //   unknowns y_u (rows not fixed at 0),  sigma = g + (G+R)(:,u) y_u
        //   F(y_u) = 0:  closed contact sigma_N = 0;  sticking sigma_p = 0;
        //                sliding y_p + k_p y_N sigma_p/|sigma_p| = 0;  k_p = 0: y_p = 0;
        //                active row sigma_i = 0
        //   Newton: (J^T J + eps I) dx = -J^T F, one refinement, backtracking on |F|_inf, <= 12 steps
        //   accept if y in K, sigma + Gamma(sigma) in K*, |y . (sigma + Gamma)| <= eps_abs
        // first: start from the ADMM y; else from the last round, zero on the rows now fixed.
        // TODO(step derivatives): this is the mode system the NCP step's implicit derivative
        // needs, J_F dy = -(dF/dtheta) dtheta at the solution (dtheta through g, G: dJ, dv_f,
        // dA). Split "classify modes + build J_F" out of here so it also runs when ADMM
        // converges without a polish; keep J_F's factor after the solve; report dv, not dy
        // (J_F is singular with redundant contacts); use the forward pass's modes.
        auto polish_once = [&](double prim_tol, double dual_tol, bool first) -> bool {
            int* u = cws.ncp_pol_Eq.data(); // the free rows of y; a contact's bw rows are consecutive
            int n_free = 0;
            for (int i = 0; i < n_model_rows; ++i)
                if (pmode[n_contacts + i] == 1) u[n_free++] = i;
            for (int i = 0; i < n_contacts; ++i)
                if (pmode[i] != 0)
                    for (int a = 0; a < bw; ++a) u[n_free++] = c0 + bw * i + a;
            auto Yp = cws.ncp_pol_Y.head(n_total);
            auto sig = cws.ncp_pol_sig.head(n_total);
            if (first) // start from the ADMM iterate
            {
                Yp.setZero();
                for (int j = 0; j < n_free; ++j) Yp(u[j]) = y(u[j]);
            }
            else // a corrected pattern: from the last round, zero on the rows now fixed
            {
                for (int i = 0; i < n_model_rows; ++i)
                    if (pmode[n_contacts + i] != 1) Yp(i) = 0.0;
                for (int i = 0; i < n_contacts; ++i)
                    if (pmode[i] == 0) Yp.segment(c0 + bw * i, bw).setZero();
            }
            // y is zero off the free rows, so sigma = (G+R) y + g = g + (G+R)(:, u) y_u
            auto GU = cws.ncp_pol_GP.topLeftCorner(n_total, n_free); // (G+R)(:, u)
            for (int j = 0; j < n_free; ++j)
            {
                GU.col(j) = G.col(u[j]);
                GU(u[j], j) += Rdiag(u[j]);
            }
            polish_work += 2.0 * double(n_total) * double(n_free);
            auto yu = cws.ncp_pol_Yu.head(n_free);
            auto eval_sig = [&]() {
                for (int j = 0; j < n_free; ++j) yu(j) = Yp(u[j]);
                sig = g;
                sig.noalias() += GU * yu;
            };
            eval_sig();
            if (n_free > 0)
            {
                auto Jm = cws.ncp_pol_A.topLeftCorner(n_free, n_free);
                auto F = cws.ncp_pol_B.head(n_free);
                auto N = cws.ncp_pol_N.topLeftCorner(n_free, n_free);
                auto dx = cws.ncp_pol_X.head(n_free);
                auto res = cws.ncp_pol_R.head(n_free);
                const double tiny_slip = 1.0e-14 * (1.0 + g_norm_inf);
                // F (and J when jac) at the current Yp / sig
                auto eval_F = [&](bool jac) {
                    int j = 0;
                    for (int i = 0; i < n_model_rows; ++i)
                        if (pmode[n_contacts + i] == 1)
                        {
                            F(j) = sig(i);
                            if (jac) Jm.row(j) = GU.row(i);
                            ++j;
                        }
                    for (int i = 0; i < n_contacts; ++i)
                    {
                        if (pmode[i] == 0) continue;
                        const int r = c0 + bw * i;
                        F(j + normal_row) = sig(r + normal_row); // normal row: closed
                        if (jac) Jm.row(j + normal_row) = GU.row(r + normal_row);
                        const double yn = Yp(r + normal_row);
                        const int bits = pmode[i] - 1;
                        for (int p = 0; p < n_parts; ++p)
                        {
                            const int o = parts[p].off, d = parts[p].dim;
                            const double k = aperture(i, p);
                            if (k == 0.0)
                            { // no resistance: y_part = 0
                                F.segment(j + o, d) = Yp.segment(r + o, d);
                                if (jac)
                                {
                                    Jm.middleRows(j + o, d).setZero();
                                    for (int a = 0; a < d; ++a) Jm(j + o + a, j + o + a) = 1.0;
                                }
                                continue;
                            }
                            const double s = sig.segment(r + o, d).norm();
                            if (!((bits >> p) & 1) || !(s > tiny_slip))
                            { // sticking (or a slip too small for its direction): sigma_part = 0
                                F.segment(j + o, d) = sig.segment(r + o, d);
                                if (jac) Jm.middleRows(j + o, d) = GU.middleRows(r + o, d);
                                continue;
                            }
                            if (d == 2)
                            { // y_part + k y_N t = 0, t = sigma_part / |sigma_part|
                                const Vector2d t = sig.segment<2>(r + o) / s;
                                F.segment<2>(j + o) = Yp.segment<2>(r + o) + k * yn * t;
                                if (jac)
                                {
                                    const Matrix2d Pt = (Matrix2d::Identity() - t * t.transpose()) * (k * yn / s);
                                    Jm.middleRows(j + o, 2).noalias() = Pt * GU.middleRows(r + o, 2);
                                    Jm(j + o, j + o) += 1.0;
                                    Jm(j + o + 1, j + o + 1) += 1.0;
                                    Jm(j + o, j + normal_row) += k * t(0);
                                    Jm(j + o + 1, j + normal_row) += k * t(1);
                                }
                            }
                            else
                            { // spin: y_s + k y_N sign(sigma_s) = 0
                                const double sg = sig(r + o) > 0.0 ? 1.0 : -1.0;
                                F(j + o) = Yp(r + o) + k * yn * sg;
                                if (jac)
                                {
                                    Jm.row(j + o).setZero();
                                    Jm(j + o, j + o) = 1.0;
                                    Jm(j + o, j + normal_row) = k * sg;
                                }
                            }
                        }
                        j += bw;
                    }
                };
                eval_F(true);
                double fn = F.lpNorm<Infinity>();
                const double f_tol = 1.0e-3 * std::min(opt.eps_abs, 1.0e-6) + 1.0e-14 * (1.0 + g_norm_inf);
                for (int it = 0; it < 12 && fn > f_tol; ++it)
                {
                    polish_work += 1.4 * double(n_free) * double(n_free) * double(n_free) + 8.0 * double(n_total) * double(n_free);
                    N.noalias() = Jm.transpose() * Jm;
                    N.diagonal().array() += std::max(1.0e-13 * N.trace() / n_free, 1.0e-300);
                    Ref<MatrixXd> n_ref(N);
                    const LLT<Ref<MatrixXd>> llt(n_ref);
                    if (llt.info() != Eigen::Success)
                        return false;
                    auto solve_N = [&](auto& v) {
                        N.template triangularView<Lower>().solveInPlace(v);
                        N.template triangularView<Lower>().transpose().solveInPlace(v);
                    };
                    // dx = -J^-1 F (least squares), one refinement step on J dx = -F
                    dx.noalias() = -(Jm.transpose() * F);
                    solve_N(dx);
                    res = -F;
                    res.noalias() -= Jm * dx;
                    auto ddx = cws.ncp_pol_Z.head(n_free);
                    ddx.noalias() = Jm.transpose() * res;
                    solve_N(ddx);
                    dx += ddx;
                    // backtracking on |F|
                    double alpha = 1.0, fn_new = fn;
                    for (int ls = 0; ls < 8; ++ls, alpha *= 0.5)
                    {
                        for (int j = 0; j < n_free; ++j) Yp(u[j]) += alpha * dx(j);
                        eval_sig();
                        eval_F(false);
                        fn_new = F.lpNorm<Infinity>();
                        if (fn_new < fn) break;
                        for (int j = 0; j < n_free; ++j) Yp(u[j]) -= alpha * dx(j);
                    }
                    if (!(fn_new < fn))
                    {
                        eval_sig();
                        break; // no progress: leave it to the acceptance test
                    }
                    fn = fn_new;
                    eval_F(true);
                }
            }
            // Acceptance: the NCP itself, as the pre-loop test.
            auto gam = cws.ncp_pol_gam.head(n_total);
            auto zp = cws.ncp_pol_Z.head(n_total);
            de_saxce(sig, gam);
            zp = sig + gam;
            double rp = 0.0, rd = 0.0, rc = 0.0;
            for (int i = 0; i < n_contacts; ++i)
                block_residuals(Yp, zp, i, rp, rd, rc);
            for (int i = 0; i < n_model_rows; ++i)
                if (cws.row_one_sided[i])
                {
                    rp = std::max(rp, std::max(0.0, Yp(i)));
                    rd = std::max(rd, std::max(0.0, sig(i)));
                    rc = std::max(rc, std::abs(Yp(i) * sig(i)));
                }
                else
                    rd = std::max(rd, std::abs(sig(i)));
            if (!(rp <= prim_tol && rd <= dual_tol && rc <= opt.eps_abs))
                return false;
            f = Yp;
            y = Yp;
            z = zp;
            last_rprim = rp;
            last_rdual = rd;
            last_rcomp = rc;
            return true;
        };
        // Primal-dual active-set correction: a rejected pattern names its own
        // violations (an open contact closing, a sticking part outside its cone, a
        // closed contact pulling, a one-sided row the wrong way); switch the worst
        // and solve again, a few rounds.
        auto polish_solve = [&](double prim_tol, double dual_tol) -> bool {
            const auto Yp = cws.ncp_pol_Y.head(n_total);
            const auto sig = cws.ncp_pol_sig.head(n_total);
            for (int round = 0; round < 10; ++round)
            {
                if (polish_once(prim_tol, dual_tol, round == 0))
                    return true;
                // the single worst violation (relative to its tolerance), one switch per round:
                // switching several at once cycles on redundant contacts (patch corners)
                int worst = -1;
                signed char to = 0;
                double score = 1.0;
                auto consider = [&](int idx, double s, signed char m) {
                    if (s > score) { score = s; worst = idx; to = m; }
                };
                for (int i = 0; i < n_contacts; ++i)
                {
                    const int r = c0 + bw * i;
                    const double yn = Yp(r + normal_row);
                    const signed char md = pmode[i];
                    if (md == 0)
                    {
                        consider(i, -sig(r + normal_row) / dual_tol, 1); // penetrates: close (sticking first)
                        continue;
                    }
                    const int bits = md - 1;
                    int stick_bits = 0; // parts with resistance that stick
                    for (int p = 0; p < n_parts; ++p)
                        if (aperture(i, p) > 0.0 && !((bits >> p) & 1)) stick_bits |= 1 << p;
                    if (stick_bits) // pulls while sticking: slide those parts first
                        consider(i, -yn / prim_tol, static_cast<signed char>(1 + (bits | stick_bits)));
                    else // pulls while sliding: open
                        consider(i, -yn / prim_tol, 0);
                    for (int p = 0; p < n_parts; ++p)
                        if ((stick_bits >> p) & 1) // a sticking part outside its cone: slide it
                            consider(i, (Yp.segment(r + parts[p].off, parts[p].dim).norm() - aperture(i, p) * yn) / prim_tol,
                                     static_cast<signed char>(1 + (bits | (1 << p))));
                }
                for (int i = 0; i < n_model_rows; ++i)
                    if (cws.row_one_sided[i])
                    {
                        if (pmode[n_contacts + i] == 1) consider(n_contacts + i, Yp(i) / prim_tol, 0);
                        else consider(n_contacts + i, sig(i) / dual_tol, 1);
                    }
                if (worst < 0) // no violation named: a sliding part whose slip vanished blocks the
                {              // pattern (its slip direction is undefined): stick the one with the least slip
                    for (int i = 0; i < n_contacts; ++i)
                    {
                        if (pmode[i] <= 0) continue;
                        const int r = c0 + bw * i, bits = pmode[i] - 1;
                        for (int p = 0; p < n_parts; ++p)
                            if (aperture(i, p) > 0.0 && ((bits >> p) & 1))
                            {
                                const double s = sig.segment(r + parts[p].off, parts[p].dim).norm();
                                consider(i, dual_tol / std::max(s, 1.0e-300), static_cast<signed char>(1 + (bits & ~(1 << p))));
                            }
                    }
                }
                if (worst < 0)
                    return false;
                pmode[worst] = to;
            }
            return false;
        };

        for (int k = 0; !converged && k < opt.max_iters; ++k, ++since_rho_update)
        {
            // f_prev/z_prev: the iterate the
            // next update starts from. As upstream, k=0 and k=1 both start from
            // the initial values; from k=2 it is the last result (or its Anderson
            // extrapolation once the history is full).
            if (k > 1)
            {
                if (aa_cap > 0)
                    aa_push_back();
                if (aa_cap == 0 || aa_size < aa_cap)
                {
                    f_prev = f;
                    z_prev = z;
                }
                else
                    aa_fit_and_accelerate();
            }
            y_prev = y;
            const double tau_rho = opt.tau * rho;
            // y first, using the previous raw impulse; f then uses the new y.
            shifted.noalias() = f_prev - z_prev / tau_rho;
            project_shifted();
            // Anderson step made primal feasibility worse: use the plain iterate
            // and clear the history.
            double aa_primal = (f_prev - y).lpNorm<Infinity>();
            if (aa_cap > 1 && k > 1 && aa_primal >= aa_prev_primal && aa_size == aa_cap)
            {
                f_prev = f;
                z_prev = z;
                shifted.noalias() = f_prev - z_prev / tau_rho;
                project_shifted();
                aa_size = 0;
                aa_idx = 0;
                aa_primal = (f_prev - y).lpNorm<Infinity>();
            }
            aa_prev_primal = aa_primal;
            de_saxce(z_prev, s);
            rhs.noalias() = -g - s + eta_prox * f_prev + tau_rho * y + z_prev;
            f = rhs;
            solve_Ma(f);

            z = z_prev - tau_rho * (f - y);
            if (opt.dual_momentum > 0.0)
                z = opt.dual_momentum * z_prev + (1.0 - opt.dual_momentum) * z;

            r_prim.noalias() = f - y;
            r_dual.noalias() = f - f_prev;
            const double df_inf = r_dual.lpNorm<Infinity>();
            shifted.noalias() = y - y_prev;
            const double dy_inf = shifted.lpNorm<Infinity>();
            shifted.noalias() = z - z_prev;
            const double dz_inf = shifted.lpNorm<Infinity>();
            r_dual *= std::max(eta_prox, tau_rho);
            if (bw == 3)
                for (int i = 0; i < n_contacts; ++i)
                    r_comp(i) = std::abs(y.segment<3>(c0 + 3 * i).dot(z.segment<3>(c0 + 3 * i)));
            else
                for (int i = 0; i < n_contacts; ++i)
                    r_comp(i) = std::abs(y.segment<6>(c0 + 6 * i).dot(z.segment<6>(c0 + 6 * i)));

            const double rp_inf = r_prim.lpNorm<Infinity>();
            const double rd_inf = std::max(eta_prox, tau_rho) * df_inf;
            double rc_inf = n_contacts > 0 ? r_comp.lpNorm<Infinity>() : 0.0;
            double one_sided_feas = 0.0;
            double unilateral_comp = 0.0;
            for (int i = 0; i < n_model_rows; ++i)
                if (cws.row_one_sided[i])
                {
                    const double slack = G.col(i).dot(y) + Rdiag(i) * y(i) + g(i); // G symmetric
                    one_sided_feas = std::max(one_sided_feas, std::max(0.0, slack));
                    unilateral_comp = std::max(unilateral_comp, std::abs(y(i) * slack));
                }
            rc_inf = std::max(rc_inf, unilateral_comp);
            iters_done = k + 1;
            last_rprim = rp_inf;
            last_rdual = std::max(rd_inf, one_sided_feas);
            last_rcomp = rc_inf;

            const double f_norm = f.lpNorm<Infinity>();
            const double y_norm = y.lpNorm<Infinity>();
            const double z_norm = z.lpNorm<Infinity>();
            const double prim_tol = opt.eps_abs + opt.eps_rel * std::max(f_norm, y_norm);
            const double dual_tol = opt.eps_abs + opt.eps_rel * std::max(g_norm_inf, z_norm);
            const bool abs_reached = rp_inf <= prim_tol && rd_inf <= dual_tol && rc_inf <= opt.eps_abs;
            const bool rel_reached =
                df_inf <= opt.eps_rel * std::max(f_norm, f_previous_norm) &&
                dy_inf <= opt.eps_rel * std::max(y_norm, y_previous_norm) &&
                dz_inf <= opt.eps_rel * std::max(z_norm, z_previous_norm);
            converged = (abs_reached || rel_reached) && one_sided_feas <= dual_tol
                        && unilateral_comp <= opt.eps_abs && iters_done >= opt.min_iters;
            if (converged)
                break;

            // ---- active-set polishing: ADMM identifies the modes fast; once they
            // stop changing, solve the reduced system they define directly.
            if (can_polish && iters_done >= opt.min_iters)
            {
                bool same = true;
                for (int i = 0; i < n_contacts; ++i)
                {
                    const int r = c0 + bw * i;
                    const double yn = y(r + normal_row);
                    signed char md = 0;
                    if (yn > 0.0)
                    {
                        int bits = 0;
                        for (int p = 0; p < n_parts; ++p)
                        {
                            const double k = aperture(i, p);
                            if (k > 0.0 && y.segment(r + parts[p].off, parts[p].dim).norm() >= (1.0 - 1.0e-9) * k * yn)
                                bits |= 1 << p;
                        }
                        md = static_cast<signed char>(1 + bits);
                    }
                    if (pmode[i] != md) { same = false; pmode[i] = md; }
                }
                for (int i = 0; i < n_model_rows; ++i)
                {
                    const signed char md = cws.row_one_sided[i] ? (y(i) < 0.0 ? 1 : 0) : 1;
                    if (pmode[n_contacts + i] != md) { same = false; pmode[n_contacts + i] = md; }
                }
                stable = same ? stable + 1 : 0;
                polish_credit = std::min(polish_credit + admm_iter_cost, credit_cap);
                int n_x = 0; // free rows of the reduced system this pattern defines
                for (int i = 0; i < n_contacts; ++i) n_x += pmode[i] != 0 ? bw : 0;
                for (int i = 0; i < n_model_rows; ++i) n_x += pmode[n_contacts + i] == 1 ? 1 : 0;
                // ~6 Newton steps over the correction rounds (as charged below)
                const double attempt_cost = 1.4 * 6.0 * double(n_x) * double(n_x) * double(n_x);
                if (stable >= opt.polish_stable && polish_credit >= cws.ncp_polish_backoff * attempt_cost)
                {
                    ++st.polish_attempts;
                    polish_work = 0.0;
                    const bool ok = polish_solve(prim_tol, dual_tol);
                    polish_credit -= polish_work; // charged what it actually cost
                    // back off after a failure (the next attempt needs twice the credit,
                    // up to 8x), reset after a success: where the patterns ADMM settles
                    // on keep failing, the polish stops paying for itself and is tried
                    // less; persistent across solves, deterministic
                    cws.ncp_polish_backoff = ok ? 1.0 : std::min(2.0 * cws.ncp_polish_backoff, 8.0);
                    if (ok)
                    {
                        st.polished = true;
                        converged = true;
                        break;
                    }
                }
            }

            if (since_rho_update >= opt.rho_min_update_frequency)
            {
                const bool primal_dominates = rp_inf > opt.alpha * rd_inf;
                const bool dual_dominates = rd_inf > opt.alpha * rp_inf;
                double rho_new = rho;
                switch (opt.update_rule)
                {
                case NcpAdmmUpdateRule::Osqp:
                    if (primal_dominates || dual_dominates)
                        rho_new *= std::sqrt(rp_inf / (rd_inf + 1.0e-8));
                    break;
                case NcpAdmmUpdateRule::Spectral:
                    if (primal_dominates) rho_new *= spectral_factor;
                    else if (dual_dominates) rho_new /= spectral_factor;
                    break;
                case NcpAdmmUpdateRule::Constant:
                    break;
                }
                rho_new = std::clamp(rho_new, opt.rho_min, opt.rho_max);
                rho_new = std::pow(rho, opt.rho_momentum) * std::pow(rho_new, 1.0 - opt.rho_momentum);
                rho_new = std::clamp(rho_new, opt.rho_min, opt.rho_max);
                if (rho_new != rho && (rho_new >= opt.rho_update_ratio * rho ||
                                      rho >= opt.rho_update_ratio * rho_new))
                {
                    const double old_damping = eta_prox + opt.tau * rho;
                    rho = rho_new;
                    since_rho_update = 0;
                    if (eta_prox + opt.tau * rho != old_damping)
                        factorize();
                }
            }
            f_previous_norm = f_norm;
            y_previous_norm = y_norm;
            z_previous_norm = z_norm;
        }

        if (opt.update_rule == NcpAdmmUpdateRule::Spectral && iters_done > 0 && kappa > 1.0)
            p = std::log(rho / std::sqrt(m * L)) / std::log(kappa);
        cws.ncp_rho_warm = rho; // seed the next call's rho/p warm start
        cws.ncp_p_warm = p;

        st.iters = iters_done;
        st.r_prim = last_rprim;
        st.r_dual = last_rdual;
        st.r_comp = last_rcomp;
        st.converged = converged;

        // Write back: post-contact velocity + per-contact ambient impulse.
        cws.qd = qd_free;
        cws.ncp_scratch_qd.noalias() = X_half * y;  // A^-1 J^T y = S^-1 L^-T (X y)
        back_solve_step_matrix(cws, cws.ncp_scratch_qd);
        cws.qd += cws.ncp_scratch_qd;
        if (n_model_rows > 0)
            cws.row_impulse = y.head(n_model_rows);
        // The ncp_prev_* points are only the next call's warm start.
        idx = 0;
        for (ContactConstraint& cc : cws.active())
        {
            cc.impulse = R_loc[idx] * y.segment<3>(c0 + bw * idx + force_row); // linear (t1,t2,n) -> ambient
            if (bw == 6) // scaled unknowns -> roll/spin moment impulse (t1,t2,n) -> ambient
            {
                const double kr = cws.ncp_roll_scale(idx), ks = cws.ncp_spin_scale(idx);
                const Vector3d m_loc(kr * y(c0 + 6 * idx + 0), kr * y(c0 + 6 * idx + 1), ks * y(c0 + 6 * idx + 2));
                cc.moment_impulse = R_loc[idx] * m_loc;
            }
            else
                cc.moment_impulse.setZero();
            cws.ncp_prev_pair[idx] = cc.pair;
            cws.ncp_prev_witness[idx] = cc.witness;
            cws.ncp_prev_impulse[idx] = cc.impulse;
            cws.ncp_prev_moment_impulse[idx] = cc.moment_impulse;
            ++idx;
        }
        cws.ncp_n_prev = n_contacts;

        return st;
    }

} // namespace sorosimpp
