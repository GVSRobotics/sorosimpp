#pragma once

// Rod: the basic body of a Linkage, either a rigid joint or a soft (Cosserat) rod. Both
// are described the same way, by a strain along a length: a soft rod's strain varies
// along it, and a rigid joint is a rod of unit length with a constant strain (its joint
// coordinates). That is why one class covers both. A Rod holds its strain basis Phi(X),
// its reference strain, and for a soft rod the section inertia, stiffness and damping and
// the actuators routed along it. For the recursion it is split into Joints: one for a
// rigid joint, n - 1 for a soft rod with n integration points.
// Strains are ordered [twist bend_y bend_z stretch shear_y shear_z]; X in [0, 1].

#include "sorosimpp/math/types.hpp"
#include <array>
#include <functional>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "sorosimpp/math/LieBrary.hpp"
#include "sorosimpp/math/StrainBasis.hpp"
#include "sorosimpp/robot/Joint.hpp"
#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/robot/RoutedActuator.hpp"

namespace sorosimpp
{
    // How a rigid joint is driven: Passive (no input), Motion (its motion is prescribed,
    // the effort is solved) or Effort (the effort is given, the motion is solved).
    // TODO: a servo mode (target position/velocity with gains and an effort limit,
    // implicit in the IMEX matrix like K and D).
    enum class JointControl { Passive, Motion, Effort };

    // Reference strain of a stress-free straight rod: [0 0 0 | 1 0 0]
    const Vector6d ROD_DEFAULT_REST_STRAIN = Vector6d::Unit(3);

    // A rigid-joint Rod decomposes into exactly 1; an elastic Rod
    // decomposes into n_ip-1, one per consecutive pair of the rod's own
    // integration points (see Rod::build_joints).
    struct RodJoint
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        Joint    joint;
        Matrix6d M;   // Elastic segment: Mbar[k+1]*Ws[k+1], auto-derived --
                      // the rod knows its own mass. Rigid joint: always
                      // Zero() here -- a lumped rigid joint's inertia
                      // depends on whatever is physically attached to it
                      // next, which is topology (Linkage::RodNode::child_link),
                      // not something Rod itself knows. Linkage::
                      // precompute_joints() fills in JointNode::M for that case.
    };

    class Rod
    {
        public:
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW

            // Basis family: global (Monomial/Legendre, driven by xi_order) vs.
            // nodal / element-wise (FEM*, Hermite, driven by n_ele).
            enum class BasisClass { Global, Nodal };

            // Reference-strain handle: normalized abscissa X in [0,1] -> xi*(X)
            using RestStrainFn = std::function<Vector6d(double)>;

            struct ActuationResult
            {
                VectorXd tau_a;
                MatrixXd dtau_a_dq;
                MatrixXd B; // dtau_a/du.
            };

            // Two-point Zanna sub-collocation fractions 
            static constexpr double Z1 = 0.5 - 1.7320508075688772 / 6.0;
            static constexpr double Z2 = 0.5 + 1.7320508075688772 / 6.0;

            /*==============================================================
             *  PUBLIC PROPERTIES
             *============================================================*/

            // ---- Shared -------------------------------------------------
            bool         is_rigid_joint;   // fixed type tag (set in ctor)
            std::vector<int>  active_strains;     // (6) 1 = strain mode active, 0 = masked

            // ---- Valid for a rigid joint --------------------------------
            JointControl control = JointControl::Passive;
            MatrixXd     joint_stiffness; // (dof x dof) Kj
            MatrixXd     joint_damping;    // (dof x dof) Dj

            // ---- Valid for an elastic rod -------------------------------
            Link         link;           // Soft or rigid link definition.
            RestStrainFn     rest_strain_fn;      // reference strain as a function of X
            BasisType    basis_type;      // Monomial | Legendre | FEM* | Hermite
            int          n_ele;          // (nodal) number of elements
            std::vector<int>  xi_order;       // (global) per-mode polynomial order
            int          n_G_ele;        // (nodal) Gauss points per element
            int          n_G;            // (global) Gauss points over the rod
            std::vector<std::function<Vector3d(double)>> dc_fn;   // dc_fn[i](X): ith routed actuator position
            std::vector<std::function<Vector3d(double)>> dcp_fn;  // dcp_fn[i](X): its tangent dd/ds at s = X*L

            /*==============================================================
             *  CONSTRUCTORS
             *============================================================*/

            // A rigid joint: active strains, reference coordinates (rest pose), joint stiffness and
            // damping (dof x dof) and how it is driven.
            Rod(const std::vector<int>& active_strains,
                const Vector6d&    xi_star = Vector6d::Zero(),
                const MatrixXd&    joint_stiffness = MatrixXd(),
                const MatrixXd&    joint_damping = MatrixXd(),
                JointControl       control = JointControl::Passive);

            // A soft rod with the default basis: Legendre of order 2, straight, no actuators.
            Rod(const Link& link);

            // A soft rod on a global basis (Monomial, Legendre): one order per strain, n_G Gauss points.
            Rod(const Link& link,
                BasisType           basis_type,
                const std::vector<int>&  active_strains,
                const std::vector<int>&  xi_order,
                int                 n_G             = 5,
                const RestStrainFn&     rest_strain_fn       = default_rest_strain_fn(),
                const RoutedActuation&    routed_actuation      = RoutedActuation({}));

            // A soft rod on an element-wise basis (FEM, Hermite): n_ele elements, n_G_ele Gauss points
            // each (0: the basis default).
            Rod(const Link& link,
                BasisType           basis_type,
                const std::vector<int>&  active_strains,
                int                 n_ele,
                int                 n_G_ele         = 0,
                const RestStrainFn&     rest_strain_fn       = default_rest_strain_fn(),
                const RoutedActuation&    routed_actuation      = RoutedActuation({}));

            /*==============================================================
             *  METHODS
             *============================================================*/

            // A driven rigid joint, or an elastic rod with actuators.
            bool is_active() const { return is_rigid_joint ? control != JointControl::Passive : n_act > 0; }
            // A rigid joint whose motion is prescribed (its effort is solved).
            bool is_motion_controlled() const { return is_rigid_joint && control == JointControl::Motion; }

            // Strain basis Phi(X): (6 x dof), length-scaled, X in [0, 1].
            void     strain_basis(double X, Eigen::Ref<MatrixXd> Phi_out) const;
            MatrixXd strain_basis(double X) const; // allocates

            // Reference strain xi*(X), X in [0, 1].
            void     rest_strain(double X, Eigen::Ref<Vector6d> xi_out) const;
            Vector6d rest_strain(double X) const; // the same, returned

            // Generalized stiffness / damping matrices (dof x dof). Call rebuild()
            // after changing rod parameters that affect them.
            const MatrixXd& stiffness() const { return K; }
            const MatrixXd& damping()   const { return D; } // dof x dof
            void rebuild(); // recomputes everything derived from the public members

            // Actuation matrix Phi_a integrated into generalized coordinates:
            // (dof x n_act), tau_act = actuation_matrix(q) * u.
            void     actuation_matrix(const VectorXd& q, Eigen::Ref<MatrixXd> B) const;
            MatrixXd actuation_matrix(const VectorXd& q) const; // allocates
            // Routed actuator lengths (m) l_i = sum_k W_k |omega_k x d_i + v_k + d_i'| (n_act).
            void actuator_lengths(const VectorXd& q, Ref<VectorXd> lengths) const;
            // Without allocation (scratch: Phi_a 6 x n_act), also returning the routed lengths (m).
            void actuation_matrix(const VectorXd& q, Ref<MatrixXd> B, Ref<MatrixXd> Phi_a,
                                 Ref<VectorXd> lengths) const;
            // tau_a, its q-derivative, B and the lengths, without allocation (scratch: Phi_a
            // 6 x n_act, tmp 6 x dof, PHI_A n_act).
            void actuation_jacobian(const VectorXd& q, const VectorXd& u, Ref<VectorXd> tau_a,
                                   Ref<MatrixXd> dtau_a_dq, Ref<MatrixXd> B,
                                   Ref<MatrixXd> Phi_a, Ref<MatrixXd> tmp,
                                   std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& PHI_A,
                                   Ref<VectorXd> lengths) const;
            // A rigid joint's B, from its motion subspace S and Ad(g^-1).
            void     actuation_matrix(const Matrix6Xd& S,
                                      const Matrix6d& Adginv,
                                      Eigen::Ref<MatrixXd> B) const;
            MatrixXd actuation_matrix(const Matrix6Xd& S, const Matrix6d& Adginv) const; // allocates

            // d[ actuation_matrix(q) u ] / dq: (dof x dof), plus B = dtau_a/du
            void     actuation_jacobian(const VectorXd& q,
                                       const VectorXd& u,
                                       Eigen::Ref<MatrixXd> dtau_a_dq,
                                       Eigen::Ref<MatrixXd> B) const;
            // A rigid joint's d(B u)/dq and B, from its kinematics; F0 = Adginv^T Phi u.
            void     actuation_jacobian(const Matrix6Xd& S,
                                       const Matrix6d& Adginv,
                                       double theta,
                                       const Vector4d& f,
                                       const Vector4d& df_dtheta,
                                       const Matrix6d ad_power[5],
                                       const Matrix6d& T_theta_coeff,
                                       const Vector6d& F0,
                                       Eigen::Ref<MatrixXd> dtau_a_dq,
                                       Eigen::Ref<MatrixXd> B) const;

            // The actuators' generalized force, its q-derivative, and B = dtau_a/du.
            void             actuation_jacobian(const VectorXd& q,
                                               const VectorXd& u,
                                               Eigen::Ref<VectorXd> tau_a,
                                               Eigen::Ref<MatrixXd> dtau_a_dq,
                                               Eigen::Ref<MatrixXd> B) const;
            ActuationResult  actuation_jacobian(const VectorXd& q, const VectorXd& u) const; // allocates

            // ---- Getters (dimensions + Linkage-facing precomputed tensors) ----
            int  dof()    const { return n_dof; }   // generalized coordinates
            int  num_actuators() const { return n_act; } // inputs
            int  num_integration_points() const { return n_ip; } // integration points along X
            double length() const { return L; }     // m (1 for a rigid joint)

            // True only for a rigid joint whose active_strains selects coordinates that commute
            // (pure translation, or a single rotation axis with optional coaxial translation).
            // For such a joint, actuation_matrix(q) == Identity(dof), independent of q.
            bool is_euclidean() const { return is_euclidean_; }

            // The Euclidean rule on active_strains = [rot x,y,z | trans x,y,z]:
            // Translation if no rotation; Axis (axis = k) if rotation about
            // e_k only with translation along e_k at most; else None.
            // Passed to the rigid Joint (see Joint::EuclideanKind).
            static Joint::EuclideanKind classify_euclidean(const std::vector<int>& active_strains, int& axis);

            const std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& Mbar() const { return Mbar_; } // section inertia at Xs[k]
            const std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& Sigma() const { return Sigma_; } // section stiffness at Xs[k]
            const std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>>& Upsilon() const { return Upsilon_; } // section damping at Xs[k]
            const VectorXd& integration_points()  const { return Xs; } // integration points Xs in [0, 1]
            const VectorXd& integration_weights() const { return Ws; } // their weights Ws (m)
            const std::vector<MatrixXd>& Phi() const { return Phi_; } // Phi[k]: (6 x dof) basis at Xs[k] (elastic); Phi[0] for a rigid joint.
            const std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>>& xi_star() const { return xi_star_; } // xi_star[k]: reference twist at Xs[k] (elastic); xi_star[0] for a rigid joint.

            // Decomposes this rod into the chain of Joints it represents for
            // Linkage's recursive kinematics -- see RodJoint. Segment k spans [Xs[k], Xs[k+1]], with
            // h = (Xs[k+1]-Xs[k])*L and a fresh Zanna sub-collocation
            // strictly inside that interval. A rigid joint
            // always yields exactly 1 entry, Delta_X = 1, and ignores zanna_order entirely (no Zanna basis
            // used, hence the default -- pass nothing when building a rigid-only chain).
            std::vector<RodJoint, Eigen::aligned_allocator<RodJoint>> build_joints(int zanna_order = 4) const;

            // The strain Joint of an elastic rod's sub-interval [X0, X1] (normalized,
            // X0 < X1), h = (X1 - X0) * L, with its own Zanna collocation inside the
            // interval.
            Joint segment_joint(double X0, double X1, int zanna_order) const;

            // Default reference-strain handle: straight, stress-free rod.
            static RestStrainFn default_rest_strain_fn()
            {
                return [](double) -> Vector6d { return ROD_DEFAULT_REST_STRAIN; };
            }

        private:
            /*==============================================================
             *  PRIVATE PROPERTIES
             *============================================================*/

            // ---- Shared -------------------------------------------------
            int      n_dof;  // degrees of freedom of the rod
            int      n_act;  // number of actuators on this rod
            bool     is_euclidean_; // rigid-joint coordinates commute under the selected active_strains basis
            // Precomputed strain basis. Rigid joint: single-entry Phi[0] (6 x dof).
            // Elastic rod: Phi[k] is the (6 x dof) basis at Xs[k].
            std::vector<MatrixXd> Phi_;

            // ---- Elastic rod only ---------------------------------------
            BasisClass basis_class;      // Global or Nodal
            int        n_ip;            // number of integration points along X
            VectorXd   Xs;              // (np) integration abscissae in [0,1]
            VectorXd   Ws;              // (np) integration weights, length-scaled (L * w)
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> Mbar_;    // Inertia tensor at Xs[k].
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> Sigma_;   // Stiffness tensor at Xs[k].
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> Upsilon_; // Damping tensor at Xs[k].
            std::vector<std::vector<Vector3d>> dc;   // dc[k][i]: route i position at Xs[k] (physical s)
            std::vector<std::vector<Vector3d>> dcp;  // dcp[k][i]: route i tangent at Xs[k] (physical s)

            // ---- Cached derived quantities ------------------------------
            MatrixXd   K;               // (dof x dof) generalized stiffness
            MatrixXd   D;               // (dof x dof) generalized damping
            std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>> xi_star_; // xi_star[k]: reference twist at Xs[k] (elastic); xi_star[0] for a rigid joint.
            Matrix6d   length_scaler;   // diag(1/L,1/L,1/L,1,1,1)
            double     L;               // rod length (1 for a rigid joint)
            RoutedActuation  routed_actuation; // elastic routed actuator definitions for rebuild()

            // ---- Helpers ------------------------------------------------
            int  compute_dof() const;
            void rebuild_rigid();
            void rebuild_elastic();
            void build_quadrature();
            void precompute_basis();
            void precompute_elastic_damping();
            void evaluate_basis_raw(double Xnorm, Eigen::Ref<MatrixXd> Phi_out) const;
            void precompute_routing(const RoutedActuation& routed_actuation);
            static bool is_global_basis(BasisType basis_type);
            static int default_gauss_points_per_element(BasisType basis_type);
    };

} // namespace sorosimpp
