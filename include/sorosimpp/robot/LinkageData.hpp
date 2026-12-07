#pragma once

// LinkageData: the state (q, qd, qdd, u) of a Linkage and everything computed from it, all
// preallocated, so the algorithms allocate nothing. One per thread or rollout; the model
// itself is shared. Twists and Jacobians are in the joint's tip (body) frame.

#include "sorosimpp/math/types.hpp"
#include <cstdint>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "sorosimpp/robot/Linkage.hpp"

namespace sorosimpp
{
    // The generalized-coordinate quantities of a Linkage: state, inputs, forces and
    // their derivatives. A base of LinkageData, so they read data.q, data.u, data.M.
    struct GeneralizedData
    {
        VectorXd q;    // Generalized coordinates (joint: rad, m; soft rod: strain coefficients).
        VectorXd qd;   // Their velocities.
        VectorXd qdd;  // Their accelerations.
        VectorXd u;    // Inputs: effort (N m, N) or axial force (N; < 0 pulls, > 0 pushes).
        VectorXd point_wrench_values; // (6 * num_point_wrenches) [moment; force] per
                       // Linkage::point_wrenches entry, each in its own frame 
                       // (mapped by -J' in the backward pass). Initialized
                       // from its `wrench`; an inputs(t, gen) callback may update them.
        VectorXd lambda; // Closed-chain Lagrange multipliers, one per
                          // Linkage::LoopClosure constrained component
                          // (size == model.num_closure_rows()). See
                          // algorithms/constraints/LoopClosure.hpp.

        MatrixXd M;    // Generalized mass matrix.
        VectorXd F;    // Bias force in M*qdd = tau + F.
        VectorXd ID;   // Inverse dynamics result.

        VectorXd tau_a; // Pure actuation force: B(q)*u -- no K/D.
        VectorXd tau;   // Full generalized force: tau_a - K*q - D*qd.
        MatrixXd B;     // Full actuation matrix. Same as dtau_a/du and dtau/du -- K/D don't depend on u.

        // Loop-closure constraint block (algorithms/constraints/LoopClosure.hpp).
        // constraint_jacobian == A = Phi' J_rel (the reaction is A'*lambda).
        // constraint_residual is the Baumgarte-stabilized acceleration-
        // level value in the dynamics, and e = Phi' log(g_AB) in the
        // equilibrium (closure*Equilibrium); d_constraint_residual_dq follows.
        VectorXd constraint_residual;    // (n_lambda) constraint value
        MatrixXd constraint_jacobian;     // (n_lambda x total_ndof) == A
        MatrixXd d_constraint_residual_dq;  // (n_lambda x total_ndof)
        MatrixXd d_constraint_residual_dqd; // (n_lambda x total_ndof) == Ad + 2/T_BS * A

        MatrixXd dID_dq;   // ID derivative wrt q.
        MatrixXd dID_dqd;  // ID derivative wrt qd.
        MatrixXd dID_dqdd; // ID derivative wrt qdd.
        MatrixXd dFD_dq;   // FD derivative wrt q.
        MatrixXd dFD_dqd;  // FD derivative wrt qd.
        MatrixXd dFD_du;   // FD derivative wrt u.

        // No dtau_a_dqd field -- tau_a = B(q)*u has no qd dependence
        // on it. No dtau_dqd field either -- d(tau)/dqd is -D
        MatrixXd dtau_a_dq;  // d(tau_a)/dq -- actuation only, no K.
        MatrixXd dtau_dq;    // d(tau)/dq  = dtau_a_dq - K.

        void resize(int total_ndof, int total_nact, int total_nlambda = 0); // sizes and zeroes
        void clear(); // empties
    };

    class LinkageData : public GeneralizedData
    {
        public:
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW

            // The generalized quantities alone (q, qd, u, ...).
            GeneralizedData& generalized_data() { return *this; }
            const GeneralizedData& generalized_data() const { return *this; }

            struct RodData
            {
                MatrixXd B;          // Rod actuation basis.
                VectorXd tau_act;    // Rod actuation force B*u.
                MatrixXd dtau_act_dq; // Derivative of tau_act wrt rod q.

                // Pre-sized scratch for this rod's own q/u slice, gathered
                // from the global generalized q/u each call 
                VectorXd q_local; // (rod_node.n_dof)
                VectorXd u_local; // (rod_node.n_act)
                // Routed actuator lengths l(q_local).
                VectorXd routed_actuator_lengths;
                bool routed_actuator_lengths_valid = false;
                MatrixXd Phi_a, actuation_scratch;
                std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> PHI_A;

                // resize() sizes the members, set_zero() zeroes and clear() empties them; the
                // same in the structs below.
                void resize(const Linkage::RodNode& rod_node);
                void clear();
            };

            struct LocalKinematics
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                Matrix4d g;      // Relative transform from X = 0 to X = 1.
                Matrix6d Adginv; // Adjoint of inverse(g), used to propagate local twists.
                Vector6d eta;    // Relative velocity.
                Vector6d etad;   // Relative acceleration/bias.
                Matrix6Xd Z;     // Local motion basis.
                Matrix6Xd Zd;    // Local basis velocity derivative.
                Matrix6Xd Zdd;   // Local basis acceleration derivative.
                Matrix6Xd S;     // Local motion subspace.
                Matrix6Xd Sd;    // Local motion subspace derivative.
                Matrix6Xd deta_dq;  // d eta / d q for this joint.
                Matrix6Xd detad_dq; // d etad / d q for this joint.
                Vector6d Omega;  // Magnus/Zanna twist at this state.
                Matrix6d T;      // Tangent operator for Omega.
                Matrix6d ad_power[5]; // Powers of ad_Omega used by tangent derivatives.
                Vector4d f;      // Tangent-operator coefficients.
                double theta;    // Norm of rotational part of Omega.
                Matrix6d T_theta_coeff; // dT/dtheta coefficient.

                Matrix6Xd R_local; // feeds GlobalKinematics::R's own block after Adginv projection.
                Matrix6Xd A_local; // feeds GlobalKinematics::A's own block after Adginv projection.

                VectorXd q_local;   // (joint_node.n_dof)
                VectorXd qd_local;  // (joint_node.n_dof)
                VectorXd qdd_local; // (joint_node.n_dof)

                void resize(int joint_ndof);
                void set_zero();
                void clear();
            };

            struct GlobalKinematics
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                Matrix4d g;      // Absolute transform from reference frame.
                Vector6d eta;    // Absolute velocity.
                Vector6d etad;   // Absolute acceleration/bias.
                
                Matrix6Xd J;     // Tip-frame (X=1) full linkage velocity Jacobian. J= d eta / d qd = d etad/ d qdd.
                Matrix6Xd Jdot;  // Tip-frame time derivative of J.
                Matrix6Xd R;     // Tip-frame d eta / d q.
                Matrix6Xd A;     // Tip-frame d etad / d q.
                Matrix6Xd Y;     // Tip-frame d etad / d qd -- == Jdot + R.

                // Reusable (6 x total_ndof) workspace for forward-pass full-width matrix projections.
                Matrix6Xd scratch;

                void resize(int total_ndof);
                void set_zero();
                void clear();
            };

            struct BackwardPass
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                Vector6d  F_C; // Composite wrench term.

                Matrix6Xd dF_C_dq;
                Matrix6Xd dF_C_dqd;
                Matrix6Xd dF_C_dqdd;

                // d(S_alpha^T * F_C)/dq_alpha
                MatrixXd dSTFC_dq;

                // Reusable (6 x total_ndof) workspace.
                Matrix6Xd scratch;

                void resize(int total_ndof, int joint_ndof);
                void set_zero();
                void clear();
            };

            struct JointData
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                LocalKinematics local;   // Joint-level relative data.
                GlobalKinematics global; // Absolute linkage-level data.
                BackwardPass backward;   // RNEA/ID Jacobian back pass data.

                void resize(const Linkage::JointNode& joint_node, int total_ndof);
                void clear();
            };

            // Reusable (6 x total_ndof) closure scratch, shared by the dynamics
            // and equilibrium closure steps (both in algorithms/LoopClosure).
            struct LoopClosureData
            {
                Matrix6Xd J_A_cl;          // joint_A's J transported to its closure frame (Ad_g_A_cl_inv * J)
                Matrix6Xd J_rel;          // Ad_g_AB J_B - J_A; A = Phi' J_rel, eta_rel = J_rel*qd
                Matrix6Xd de_dqd, de_dq;  // d(e_raw)/dqd, d(e_raw)/dq, before the Phi' projection
                Matrix6Xd dOmega_AB_dq;   // d(log g_AB)/dq = T(Omega_AB)^-1 * J_rel (equilibrium)

                void resize(int total_ndof);
                void set_zero();
                void clear();
            };

            // Straight actuators: the
            // geometry of their routing points (world frame), the wrenches of their
            // forces at the stations, and their columns of B. Preallocated by
            // resize; empty when the model has none.
            struct StraightActuationData
            {
                // One per Linkage::routing_stations entry.
                struct Station
                {
                    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                    Matrix3d  R;        // world rotation of the station frame
                    Vector3d  p;        // world position
                    Matrix6Xd J;        // (6 x n) body Jacobian of the station frame (Jacobian tier)
                    Vector6d  W;        // wrench of the actuators' point forces, station frame
                    Matrix6Xd dW;       // (6 x n) its q-sensitivity (Jacobian tier)
                };

                std::vector<Station, Eigen::aligned_allocator<Station>> stations;
                std::vector<Vector3d> r;      // per routing point: world position
                std::vector<Matrix3Xd> Jr;    // per routing point: dr/dq (3 x n), Jacobian tier
                std::vector<Vector3d> e;      // per segment: unit direction r_{i+1} - r_i
                std::vector<double> len;      // per segment: length
                std::vector<Matrix3Xd> de;    // per segment: de/dq (3 x n), Jacobian tier
                VectorXd length;         // per actuator: total length l(q)
                // pose_stamp of the geometry above (R, p, r, e, len, length).
                std::uint64_t geometry_stamp = UINT64_MAX;
                VectorXd force;          // per actuator: axial force u + f_el (u < 0 is tension)
                std::vector<VectorXd> col;    // per actuator: its column (dl/dq)^T over its m columns
                // Scratch.
                std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>> C; // per joint: projection-sweep wrench
                VectorXd  b;             // (n) one actuator's full-width column
                VectorXd  dforce;        // (n) d(force)/dq
                Matrix3Xd dF;            // (3 x n) one point force's q-sensitivity
                Matrix3Xd tmp3;          // (3 x n)

                void resize(const Linkage& linkage);
                void clear();
            };

            // ++ per forward pass: keys pose-only caches (straight-actuator geometry).
            std::uint64_t pose_stamp = 0;
            // Length control, full-input vectors (only length-controlled slots used):
            //   actuator_lengths              l(q), compute_actuator_lengths
            //   actuator_reference_lengths     l(q0), the reference configuration q0 = 0 (on first use)
            //   actuator_displacement_command  y_cmd = l(q0) - l_cmd, the user's command (default 0)
            //   actuator_length_command        l_cmd = l(q0) - y_cmd, the solvers' constraint target
            VectorXd actuator_lengths, actuator_reference_lengths, actuator_displacement_command, actuator_length_command;
            bool actuator_reference_lengths_valid = false;
            VectorXd joint_limit_force; // per Linkage::joint_limits: generalized limit force on q, torque or force (0 when off the limit)
            StraightActuationData straight; // Straight-actuator workspace.
            LoopClosureData loop_closure; // Closure scratch.
            std::vector<RodData> rods; // Rod workspaces for tau and actuation.
            std::vector<JointData, Eigen::aligned_allocator<JointData>> joints; // Joint workspaces for kinematics and ID.

            // Applied wrenches: loads from outside the backward pass, one slot each,
            // laid out [1 per point wrench][2 per loop closure (A, B)][1 per
            // straight-actuator station off the ground][the external wrench, last]. Filled
            // between the forward and backward passes (closure step, compute_point_wrenches,
            // compute_straight_actuator_wrenches), stored as the equivalent wrench in the
            // joint's tip frame in ID's sign convention (ID += J^T F), and added by
            // the next backward pass, which clears each slot's pending flag.
            struct AppliedWrench
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                int       joint = -1;
                Vector6d  F = Vector6d::Zero();
                Matrix6Xd dF_dq;              // (6 x total_ndof) q-sensitivity of F
                bool      pending = false;     // filled for the next backward pass
                bool      has_jacobian = false; // dF_dq filled too (Jacobian tiers need it)
            };
            std::vector<AppliedWrench, Eigen::aligned_allocator<AppliedWrench>> applied_wrenches;

            // The external wrench: one world-frame point wrench set at run time, on
            // any joint. It stays applied until cleared; resize() clears it.
            struct ExternalWrench
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                bool     active = false;
                Matrix4d g_offset = Matrix4d::Identity();      // application frame in the joint's tip frame
                Matrix6d Ad_offset_inv = Matrix6d::Identity(); // Ad(g_offset^-1)
                Vector6d wrench = Vector6d::Zero();            // [moment; force], world axes
            };
            ExternalWrench external_wrench;

            // Applies wrench = [moment; force] (N m, N), in world axes, at the origin of
            // the frame g_offset fixed in the tip frame of `joint`, in every following
            // step or evaluation until it is set again or cleared. No allocation.
            void set_external_wrench(const Linkage& model, int joint, const Matrix4d& g_offset,
                                   const Vector6d& wrench);
            // Removes the external wrench.
            void clear_external_wrench() { external_wrench.active = false; }

            // Sizes the slots and sets each one's joint (fixed by the topology: each
            // point wrench's joint, then closure i's A/B endpoints). Called by resize;
            // allocates only when a count or the dof changed.
            void resize_applied_wrenches(const Linkage& linkage);
            // Throws if the slots don't match the model (closures/point wrenches added
            // after this LinkageData was sized -- call resize(model)). The hot-path
            // fillers call this instead of resizing, so they never allocate.
            void check_applied_wrenches(const Linkage& linkage) const;
            // Adds the pending slots (and, if jacobians, their dF_dq) into the
            // joints' backward accumulators and clears them. Called by the
            // backward passes right after their reset.
            void add_applied_wrenches(bool jacobians);

            LinkageData() = default;
            explicit LinkageData(const Linkage& linkage);

            // Sizes everything for the model and zeroes the state.
            void resize(const Linkage& linkage);
            void clear(); // empties everything
    };
}
