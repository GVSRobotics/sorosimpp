#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"

#include "sorosimpp/math/LieBrary.hpp"

#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        template <bool derivatives>
        void acceleration_level(const Linkage& model, LinkageData& data, bool with_A)
        {
            const int total_ndof = model.dof();
            const double inv_T_BS = 1.0 / model.T_BS;
            auto& lcd = data.loop_closure;
            GeneralizedData& gen = data;

            data.check_applied_wrenches(model);
            Vector6d e_raw;

            int row = 0, wrench_index = model.num_point_wrenches(); // closures follow the point wrenches
            for (const auto& lc : model.loop_closures)
            {
                const auto& j_A = data.joints[lc.joint_A].global;
                const auto& j_B = data.joints[lc.joint_B].global;

                const Matrix4d g_AB = inverse_SE3(j_A.g * lc.g_A_cl) * (j_B.g * lc.g_B_cl);
                const Vector6d Omega_AB = log_SE3(g_AB);
                const Matrix6d Ad_g_AB = Adjoint_SE3(g_AB);
                const Matrix6d& Ad_g_A_cl_inv = lc.Ad_g_A_cl_inv; // constant, cached on the closure
                const Matrix6d& Ad_g_B_cl_inv = lc.Ad_g_B_cl_inv;
                const Matrix6d Ad_BA = Ad_g_AB * Ad_g_B_cl_inv; // B's tip quantities -> A's closure frame

                // joint_A/joint_B's own eta/etad, transported through g_A_cl/g_B_cl
                const Vector6d eta_A_cl = Ad_g_A_cl_inv * j_A.eta, eta_B_cl = Ad_g_B_cl_inv * j_B.eta;
                const Vector6d etad_A_cl = Ad_g_A_cl_inv * j_A.etad, etad_B_cl = Ad_g_B_cl_inv * j_B.etad;

                const Vector6d eta_B_A = Ad_g_AB * eta_B_cl;   // B's twist in A's closure frame
                const Vector6d etad_B_A = Ad_g_AB * etad_B_cl; // same for etad
                const Vector6d eta_rel = eta_B_A - eta_A_cl; // B's twist relative to A (= J_rel*qd)

                // The value needs only g/eta/etad; J enters only A and the Jacobians.
                e_raw.noalias() = etad_B_A;
                e_raw.noalias() -= etad_A_cl;
                e_raw.noalias() -= adjoint_se3(eta_A_cl) * eta_B_A;
                e_raw.noalias() += (2.0 * inv_T_BS) * eta_rel;
                e_raw.noalias() += (inv_T_BS * inv_T_BS) * Omega_AB;
                gen.constraint_residual.segment(row, lc.n_lambda).noalias() = lc.Phi_lambda.transpose() * e_raw;

                if (derivatives || with_A)
                {
                    lcd.J_A_cl.noalias() = Ad_g_A_cl_inv * j_A.J;
                    lcd.J_rel.noalias() = Ad_BA * j_B.J;
                    lcd.J_rel -= lcd.J_A_cl; // J_rel = Ad_g_AB J_B - J_A = d(eta_rel)/dqd
                    gen.constraint_jacobian.block(row, 0, lc.n_lambda, total_ndof).noalias()
                        = lc.Phi_lambda.transpose() * lcd.J_rel;
                }

                // Reaction -A'*lambda as two applied tip wrenches: lambda is the
                // closure wrench ON B in A's frame, so A'*lambda = J_B' F_B - J_A' F_A
                // with F_B = Ad_g_B_cl_inv' Ad_g_AB' F_lambda, F_A = Ad_g_A_cl_inv' F_lambda.
                const Vector6d F_lambda = lc.Phi_lambda * gen.lambda.segment(row, lc.n_lambda);
                auto& wrench_A = data.applied_wrenches[wrench_index];
                auto& wrench_B = data.applied_wrenches[wrench_index + 1];
                wrench_A.pending = wrench_B.pending = true;
                wrench_A.has_jacobian = wrench_B.has_jacobian = derivatives;
                wrench_A.F.noalias() = Ad_g_A_cl_inv.transpose() * F_lambda;
                wrench_B.F.noalias() = -(Ad_BA.transpose() * F_lambda);

                if constexpr (derivatives)
                {
                    // The header's X_rel form, with the transports and K's folded into
                    // fixed 6x6 coefficients on the endpoints' global J/R/A/Y (fixed-size
                    // kernels; a runtime n_lambda x 6 fold measured slower), then one
                    // Phi' projection.
                    const Matrix6d ad_eta_rel = adjoint_se3(eta_rel);
                    Matrix6d K_v = -adjoint_se3(eta_A_cl);
                    K_v.diagonal().array() += 2.0 * inv_T_BS;
                    // 6x6 inverse, then a product: solve() into a dynamic matrix would allocate.
                    const Matrix6d T_inv = Eigen::PartialPivLU<Matrix6d>(tangent_SE3(Omega_AB)).inverse();
                    const Matrix6d K_J = (inv_T_BS * inv_T_BS) * T_inv - adjoint_se3(etad_B_A)
                                       - K_v * adjoint_se3(eta_B_A);
                    // K_v R_rel + ad(eta_rel) R_A = (K_v Ad_g_AB) R_B + (ad(eta_rel) - K_v) R_A
                    const Matrix6d C_R_B = K_v * Ad_BA;
                    const Matrix6d C_R_A = (ad_eta_rel - K_v) * Ad_g_A_cl_inv;

                    // dqd: Y_rel + K_v J_rel + ad(eta_rel) J_A
                    lcd.de_dqd.noalias() = Ad_BA * j_B.Y;
                    lcd.de_dqd.noalias() -= Ad_g_A_cl_inv * j_A.Y;
                    lcd.de_dqd.noalias() += K_v * lcd.J_rel;
                    lcd.de_dqd.noalias() += ad_eta_rel * lcd.J_A_cl;
                    gen.d_constraint_residual_dqd.block(row, 0, lc.n_lambda, total_ndof).noalias()
                        = lc.Phi_lambda.transpose() * lcd.de_dqd;

                    // dq: A_rel + K_J J_rel + K_v R_rel + ad(eta_rel) R_A
                    lcd.de_dq.noalias() = Ad_BA * j_B.A;
                    lcd.de_dq.noalias() -= Ad_g_A_cl_inv * j_A.A;
                    lcd.de_dq.noalias() += K_J * lcd.J_rel;
                    lcd.de_dq.noalias() += C_R_B * j_B.R;
                    lcd.de_dq.noalias() += C_R_A * j_A.R;
                    gen.d_constraint_residual_dq.block(row, 0, lc.n_lambda, total_ndof).noalias()
                        = lc.Phi_lambda.transpose() * lcd.de_dq;

                    // F_A is q-independent (dF_dq stays zero from resize); F_B depends on q through Ad_g_AB:
                    // dF_B/dq = Ad_g_B_cl_inv' Ad_g_AB' coadj(J_rel) F_lambda
                    //         = Ad_g_B_cl_inv' Ad_g_AB' coadjbar(F_lambda) J_rel.
                    const Matrix6d dF_B = Ad_BA.transpose() * coadjointbar_se3(F_lambda);
                    wrench_B.dF_dq.noalias() = dF_B * lcd.J_rel;
                }

                row += lc.n_lambda;
                wrench_index += 2;
            }
        }
    }

    void closure_constraints(const Linkage& model, LinkageData& data, bool constraint_jacobian)
    {
        acceleration_level<false>(model, data, constraint_jacobian);
    }

    void closure_jacobians(const Linkage& model, LinkageData& data)
    {
        acceleration_level<true>(model, data, true);
    }

    // ===== Position-level closure rows (equilibrium, IMEX) =====

    namespace
    {
        // e = Phi' log(g_AB) always; A (with_A or derivatives); de_dq
        // (derivatives); queues the reaction -A' lambda (queue_reaction).
        void position_level(const Linkage& model, LinkageData& data,
                          bool with_A, bool derivatives, bool queue_reaction)
        {
            const int n = model.dof();
            if (model.num_closure_rows() == 0) return;
            GeneralizedData& gen = data;
            auto& lcd = data.loop_closure;
            if (lcd.J_rel.cols() != n || lcd.dOmega_AB_dq.cols() != n || lcd.J_A_cl.cols() != n)
                throw std::invalid_argument("Closure rows: call LinkageData::resize(model) first");
            if (queue_reaction)
                data.check_applied_wrenches(model);
            with_A = with_A || derivatives;
            int row = 0, wrench_index = model.num_point_wrenches(); // closures follow the point wrenches
            for (const auto& lc : model.loop_closures)
            {
                const auto& a = data.joints[lc.joint_A].global;
                const auto& b = data.joints[lc.joint_B].global;
                const Matrix4d g_AB = inverse_SE3(a.g * lc.g_A_cl) * (b.g * lc.g_B_cl); // B relative to A, in A
                const Vector6d Omega_AB = log_SE3(g_AB);
                const Matrix6d& Ad_g_A_cl_inv = lc.Ad_g_A_cl_inv; // constant, cached on the closure
                const Matrix6d Ad_BA = Adjoint_SE3(g_AB) * lc.Ad_g_B_cl_inv;
                // The value e = Phi' log(g_AB) needs only g; J enters only A and de_dq.
                gen.constraint_residual.segment(row, lc.n_lambda).noalias() = lc.Phi_lambda.transpose() * Omega_AB;
                if (with_A)
                {
                    // Split chained products: otherwise Eigen materializes heap-backed
                    // 6 x n_dof intermediates even with noalias().
                    lcd.J_rel.noalias() = Ad_BA * b.J;
                    lcd.J_A_cl.noalias() = Ad_g_A_cl_inv * a.J;
                    lcd.J_rel -= lcd.J_A_cl;
                    gen.constraint_jacobian.middleRows(row, lc.n_lambda).noalias()
                        = lc.Phi_lambda.transpose() * lcd.J_rel;
                }
                if (derivatives)
                {
                    // Exact derivative of e: de_dq = Phi' T(Omega_AB)^-1 J_rel
                    // (delta(g)*g^-1 = T*delta(Omega)).
                    const Matrix6d T_AB_inv = Eigen::PartialPivLU<Matrix6d>(tangent_SE3(Omega_AB)).inverse();
                    lcd.dOmega_AB_dq.noalias() = T_AB_inv * lcd.J_rel;
                    gen.d_constraint_residual_dq.middleRows(row, lc.n_lambda).noalias()
                        = lc.Phi_lambda.transpose() * lcd.dOmega_AB_dq;
                }

                if (queue_reaction)
                {
                    // F_lambda = Phi*lambda is the closure wrench on B in A's
                    // closure frame. Queued as -A^T lambda: two tip wrenches,
                    // as in the dynamics rows above.
                    const Vector6d F_lambda = lc.Phi_lambda * gen.lambda.segment(row, lc.n_lambda);
                    auto& wrench_A = data.applied_wrenches[wrench_index];
                    auto& wrench_B = data.applied_wrenches[wrench_index + 1];
                    wrench_A.pending = wrench_B.pending = true;
                    wrench_A.has_jacobian = wrench_B.has_jacobian = derivatives;
                    wrench_A.F.noalias() = Ad_g_A_cl_inv.transpose() * F_lambda;
                    wrench_B.F.noalias() = -(Ad_BA.transpose() * F_lambda);
                    if (derivatives)
                    {
                        // F_A is q-independent (dF_dq stays zero from resize); F_B depends on q through Ad_g_AB
                        // (coadj(x) F = coadjbar(F) x).
                        const Matrix6d dF_B = Ad_BA.transpose() * coadjointbar_se3(F_lambda);
                        wrench_B.dF_dq.noalias() = dF_B * lcd.J_rel;
                    }
                }
                row += lc.n_lambda;
                wrench_index += 2;
            }
        }
    }

    void closure_constraints_equilibrium(const Linkage& model, LinkageData& data)
    {
        position_level(model, data, false, false, true);
    }

    void closure_jacobians_equilibrium(const Linkage& model, LinkageData& data)
    {
        position_level(model, data, true, true, true);
    }

    void closure_velocity(const Linkage& model, LinkageData& data)
    {
        position_level(model, data, true, false, false);
    }

} // namespace sorosimpp
