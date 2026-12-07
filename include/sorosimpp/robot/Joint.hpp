#pragma once

// Joint: the basic unit of the kinematic recursion, either a rigid joint or the step
// along a soft rod from one integration point to the next.

#include "sorosimpp/math/types.hpp"
#include <Eigen/Eigen>
#include <Eigen/StdVector>
#include <vector>

#include "sorosimpp/math/LieBrary.hpp"

namespace sorosimpp
{


// TODO (Lie-group integration): rigid joints use exponential coordinates q
// (g = exp(q^)) integrated additively, q += h*qd. For non-Euclidean joints
// (EuclideanKind::None: non-commuting directions, e.g. spherical, free,
// universal, planar) the tangent map T(q) is singular at a finite q (rotation
// angle 2*pi), so a joint that keeps rotating eventually makes M singular.
// Store their configuration on the group (nq != nv), integrate
// g = g exp(h v), and take derivatives in the tangent space.
// Euclidean joints (translations, one rotation axis)
// and soft rods (strain coordinates) stay vector-space. Needed for trajectory
// optimization / MPC.
struct Joint
{
    private:
        // ===== Magnus/Zanna collocation ===== //

        // Omega only (Z-free: never forms the Jacobian).
        void twist(const VectorXd& q, Vector6d& Omega) const;
        // Same, also returning the collocation strains it used (see kinematics
        // with Omega / xi1 / xi2 below).
        void twist(const VectorXd& q, Vector6d& Omega, Vector6d& xi1, Vector6d& xi2) const;
        void twist(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad) const;
        void twist_bias(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad,
                        Vector6d& Omegadd_bias) const;
        void twist(const VectorXd& q, const VectorXd& qd, const VectorXd& qdd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd) const;

        // Omega and the Jacobian Z (and its time derivatives).
        void twist_with_jacobians(const VectorXd& q, Vector6d& Omega, Matrix6Xd& Z) const;
        void twist_with_jacobians(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad,
                        Matrix6Xd& Z, Matrix6Xd& Zd) const;
        void twist_with_jacobians(const VectorXd& q, const VectorXd& qd, const VectorXd& qdd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd,
                        Matrix6Xd& Z, Matrix6Xd& Zd, Matrix6Xd& Zdd) const;

        // Omega/Omegad/Omegadd via the same Z-free expansion as twist's
        // 3-arg overload (so Zd/Zdd are never formed), plus Z itself (needed
        // for S = T*Z)
        void twist_with_jacobian(const VectorXd& q, const VectorXd& qd, const VectorXd& qdd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd,
                        Matrix6Xd& Z) const;

        // Omega/Omegad/Omegadd_bias via the same Z-free expansion as
        // twist_bias (so Zd is never formed), plus Z itself (needed for
        // S = T*Z).
        void twist_bias_with_jacobian(const VectorXd& q, const VectorXd& qd,
                        Vector6d& Omega, Vector6d& Omegad, Vector6d& Omegadd_bias,
                        Matrix6Xd& Z) const;

        // ===== Exponential / tangent-operator helpers ===== //
        // Ideally should be part of LieBrary.
        // T: the tangent operator, eta = T(Omega)*Omegad, T == deta/dOmegad exactly.
        static void compute_g(const Vector6d& Omega, Matrix4d& g);
        // Closed-form g of a Euclidean joint, by euclidean_kind.
        void euclidean_g(const Vector6d& Omega, Matrix4d& g) const;
        static void compute_gT(const Vector6d& Omega,
                        Matrix4d& g, Matrix6d& T);
        // T alone (no g).
        static void compute_T(const Vector6d& Omega, Matrix6d& T);

        // Same as compute_gT(), plus ad_power/f/theta/T_theta_coeff
        // (needed for backward pass).
        static void compute_gT_cache(const Vector6d& Omega,
                        Matrix4d& g, Matrix6d& T, Matrix6d ad_power[5],
                        Vector4d& f, double& theta, Matrix6d& T_theta_coeff);

        static void compute_gTTd(const Vector6d& Omega, const Vector6d& Omegad,
                        Matrix4d& g, Matrix6d& T, Matrix6d& Td);

        // Same as compute_gT_cache(), plus deta_dOmega.
        static void compute_gT_jac(const Vector6d& Omega, const Vector6d& Omegad,
                        Matrix4d& g, Matrix6d& T, Matrix6d ad_power[5],
                        Vector4d& f, double& theta,
                        Matrix6d& T_theta_coeff, Matrix6d& deta_dOmega);

        // Same as compute_gT_jac(), plus Td/detad_dOmega/detad_dOmegad.
        static void compute_gTTd_jac(const Vector6d& Omega, const Vector6d& Omegad, const Vector6d& Omegadd,
                        Matrix4d& g, Matrix6d& T, Matrix6d& Td, Matrix6d ad_power[5],
                        Vector4d& f, double& theta, Matrix6d& T_theta_coeff,
                        Matrix6d& deta_dOmega, Matrix6d& detad_dOmega, Matrix6d& detad_dOmegad);

    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        bool is_rigid;

        // Euclidean rigid joint: its coordinates commute, so ad_Omega*Phi = 0
        // for every q and T(Omega)*Phi = Phi. Then
        //   S = Z = Phi (constant),  eta = Phi*qd,  etad = Phi*qdd,
        //   Sd = Zd = Zdd = 0,  deta_dq = detad_dq = 0,  d(S^T F_C)/dq = 0,
        // and g has a closed form (no exponential map). T/ad_power/f/theta/
        // T_theta_coeff are not filled. The kind is decided by the caller
        // (Rod::classify_euclidean, from active_strains) and passed to the constructor:
        //   Translation: no rotation (prismatic, 1-3 axes; fixed joint)
        //                Omega = [0; v]            ->  g = [I, v]
        //   Axis k:      rotation about e_k only, translation along e_k at most
        //                (revolute, cylindrical)
        //                Omega = [th*e_k; d*e_k]   ->  g = [R_k(th), d*e_k]
        //   None:        anything else (general SE(3) path).
        // Assumes xi_star = Phi*q_star (Rod enforces it).
        enum class EuclideanKind { None, Translation, Axis };

        bool is_euclidean_;          // euclidean_kind != None
        EuclideanKind euclidean_kind;
        int euclidean_axis;         // k for EuclideanKind::Axis, else -1

        Matrix6Xd Phi;
        Matrix6Xd Phi_Z;
        Matrix6Xd Phi_Z1;
        Matrix6Xd Phi_Z2;
        Vector6d xi_star;
        Vector6d xi_star_Z;
        Vector6d xi_star_Z1;
        Vector6d xi_star_Z2;

        double Delta_X; // Delta_X = 1 for rigid joints, X1 - X0 (m) for soft joints
        double half_Delta_X;
        double zanna_coeff; // zanna_coeff = sqrt(3)/12 * Delta_X^2

        int dof;

        int zanna_order;

        Joint(); // no coordinates

        // Soft/strain joint constructor - zanna_order 2
        Joint(bool is_rigid,
            double Delta_X,
            int dof,
            const Matrix6Xd& Phi_Z,
            const Vector6d& xi_star_Z
            );

        // Soft/strain joint constructor - zanna_order 4
        Joint(bool is_rigid,
            double Delta_X,
            int dof,
            const Matrix6Xd& Phi_Z1,
            const Matrix6Xd& Phi_Z2,
            const Vector6d& xi_star_Z1,
            const Vector6d& xi_star_Z2
            );

        // Rigid joint constructor. Zanna bases are not used for rigid joints.
        // euclidean_kind/euclidean_axis select the Euclidean fast path; the
        // default (None) is the general path.
        Joint(bool is_rigid,
            const Matrix6Xd& Phi,
            int dof,
            const Vector6d& xi_star = Vector6d::Zero(),
            EuclideanKind euclidean_kind = EuclideanKind::None,
            int euclidean_axis = -1);

        void set_length(double Delta_X); // the segment's length (m); 1 for a rigid joint

        // ===== Kinematics, differential kinematics ===== //
        // Stateless: every output is an out-parameter (caller-owned buffers,
        // no allocation here). Nothing is cached on `this`.

        // Pose only.
        void kinematics(const VectorXd& q, Matrix4d& g) const;
        // Pose only, also returning Omega and the collocation strains it was
        // built from (Z4: xi1, xi2 at the two Zanna points; Z2: xi1 at the
        // midpoint, xi2 unused; rigid: unused), so subspace() at the same q
        // recomputes neither.
        void kinematics(const VectorXd& q, Matrix4d& g,
                        Vector6d& Omega, Vector6d& xi1, Vector6d& xi2) const;
        // Motion subspace S = T(Omega) Z from that kinematics call's outputs
        // (same q): forms Z and T only -- no Omega, no exponential.
        void subspace(const Vector6d& Omega, const Vector6d& xi1, const Vector6d& xi2,
                      Matrix6Xd& Z, Matrix6Xd& S) const;
        // Pose + velocity twist.
        void kinematics(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta) const;
        // Pose + velocity twist + acceleration bias (no qdd terms).
        void kinematics(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad_bias) const;
        // Pose + velocity twist + acceleration twist (no S — cheaper than
        // kinematics_subspace below since it never forms Z).
        void kinematics(const VectorXd& q, const VectorXd& qd,
                            const VectorXd& qdd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad) const;
        // Position-only pose + motion subspace, without tangent derivative caches.
        void kinematics_subspace(const VectorXd& q, Matrix4d& g,
                            Matrix6Xd& Z, Matrix6Xd& S) const;
        // Same inputs as above, plus S.
        void kinematics_subspace(const VectorXd& q, const VectorXd& qd,
                            const VectorXd& qdd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad,
                            Matrix6Xd& Z, Matrix6Xd& S) const;
        // Same as above, but returns only the acceleration bias (no qdd
        // terms). Zd is never formed (see twist_bias_with_jacobian) since only Zd*qd is
        // needed, and that contraction has a cheaper closed form.
        void kinematics_subspace(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad_bias,
                            Matrix6Xd& Z, Matrix6Xd& S) const;

        // ===== kinematics_jacobians ===== //
        // Z/Zd/Zdd are out-params for the same reason as in
        // kinematics_subspace: they're needed internally (via
        // twist_with_jacobians) to build S/Sd/deta_dq/detad_dq, and passing
        // caller-owned buffers avoids allocating them fresh on every call.

        // Pose + joint motion subspace. Neither needs qd/qdd.
        void kinematics_jacobians(const VectorXd& q,
                            Matrix4d& g, Matrix6Xd& Z, Matrix6Xd& S) const;
        // Also the tangent caches (Omega, T, ad_power, f, theta, T_theta_coeff).
        void kinematics_jacobians(const VectorXd& q,
                            Matrix4d& g, Matrix6Xd& Z, Matrix6Xd& S,
                            Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                            Vector4d& f, double& theta,
                            Matrix6d& T_theta_coeff) const;
        // Pose + eta + S + deta_dq, no qdd (deta_dq doesn't depend on qdd).
        void kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta,
                            Matrix6Xd& Z, Matrix6Xd& Zd,
                            Matrix6Xd& S, Matrix6Xd& deta_dq) const;
        // Also the tangent caches.
        void kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta,
                            Matrix6Xd& Z, Matrix6Xd& Zd,
                            Matrix6Xd& S, Matrix6Xd& deta_dq,
                            Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                            Vector4d& f, double& theta,
                            Matrix6d& T_theta_coeff) const;
        // Pose + eta + acceleration bias + S + Sd + bias Jacobians.
        void kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad_bias,
                            Matrix6Xd& Z, Matrix6Xd& Zd,
                            Matrix6Xd& S, Matrix6Xd& Sd,
                            Matrix6Xd& deta_dq, Matrix6Xd& detad_bias_dq) const;
        // Also the tangent caches.
        void kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad_bias,
                            Matrix6Xd& Z, Matrix6Xd& Zd,
                            Matrix6Xd& S, Matrix6Xd& Sd,
                            Matrix6Xd& deta_dq, Matrix6Xd& detad_bias_dq,
                            Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                            Vector4d& f, double& theta,
                            Matrix6d& T_theta_coeff) const;
        // Pose + eta + etad + S + Sd + both Jacobians.
        // deta_dqd = detad_dqdd = S, detad_dqd = Sd+deta_dq.
        void kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                            const VectorXd& qdd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad,
                            Matrix6Xd& Z, Matrix6Xd& Zd, Matrix6Xd& Zdd,
                            Matrix6Xd& S, Matrix6Xd& Sd,
                            Matrix6Xd& deta_dq, Matrix6Xd& detad_dq) const;
        // Also the tangent caches.
        void kinematics_jacobians(const VectorXd& q, const VectorXd& qd,
                            const VectorXd& qdd,
                            Matrix4d& g, Vector6d& eta, Vector6d& etad,
                            Matrix6Xd& Z, Matrix6Xd& Zd, Matrix6Xd& Zdd,
                            Matrix6Xd& S, Matrix6Xd& Sd,
                            Matrix6Xd& deta_dq, Matrix6Xd& detad_dq,
                            Vector6d& Omega, Matrix6d& T, Matrix6d ad_power[5],
                            Vector4d& f, double& theta,
                            Matrix6d& T_theta_coeff) const;

        // out = d(S(q)^T F_C)/dq (dof x dof) at a fixed wrench F_C, from the tangent caches.
        void generalized_force_jacobian(const Vector6d& F_C,
                            const Vector6d& Omega, const Matrix6d& T,
                            const Matrix6d ad_power[5], const Vector4d& f,
                            double theta, const Matrix6d& T_theta_coeff,
                            const Matrix6Xd& Z,
                            MatrixXd& out,
                            Matrix6Xd& scratch) const;
};

typedef std::vector<Joint, Eigen::aligned_allocator<Joint>> JointVector;

} // namespace sorosimpp
