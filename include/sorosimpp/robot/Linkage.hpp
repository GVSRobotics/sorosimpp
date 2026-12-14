#pragma once

// Linkage: the robot model: its links, rods, joints, actuators and loop closures.
// Constant during simulation; the state lives in LinkageData. Built by load_robot /
// load_world, or by add_link / add_rod and precompute_joints. SI units; twists and wrenches
// are ordered [angular; linear]; a soft rod runs along its local x.

#include "sorosimpp/math/types.hpp"
#include <vector>
#include <Eigen/Dense>
#include <Eigen/StdVector>

#include "sorosimpp/math/LieBrary.hpp"
#include "sorosimpp/robot/Joint.hpp"
#include "sorosimpp/robot/Link.hpp"
#include "sorosimpp/robot/Rod.hpp"
#include "sorosimpp/robot/StraightActuator.hpp"

namespace sorosimpp
{
    // How a line actuator (routed or straight) is driven, per global input:
    // Force: u (axial force, u < 0 pulls, u > 0 pushes) is given. Length*: u is solved so that
    // y = l(q0) - l(q) follows y_cmd; Bilateral: u of either sign, Unilateral: u <= 0.
    enum class LineActuatorControl { Force, LengthBilateral, LengthUnilateral };

    class Linkage
    {
        public:
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW

            static constexpr int NO_PARENT = -1;
            static constexpr int NO_ROD = -1;
            static constexpr int NO_LINK = -1;

            struct RodNode
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                Rod rod;            // Local rod/joint definition.
                int parent_rod;      // Parent rod index, or NO_PARENT for root.
                Matrix4d g_offset;  // Fixed transform from parent frame to this rod.
                bool is_offset;      // True when g_offset should be applied.
                int q_start;         // First global q entry owned by this rod.
                int n_dof;          // Number of generalized coordinates.
                std::vector<int> input_indices; // Global input index of each local actuator (size n_act).
                int n_act;          // Number of rod actuators (== input_indices.size()).

                std::vector<int> child_links; // Indices of Linkage::links that are children of this rod.

                // child_links.size() > 1 means this rod branches.
                int n_children = 0;

                RodNode(const Rod& rod,
                        int parent_rod = NO_PARENT,
                        const Matrix4d& g_offset = Matrix4d::Identity(),
                        int q_start = 0,
                        const std::vector<int>& child_links = {});
            };

            // A weighted fluid sample, expressed through its offset from a joint tip.
            struct FluidSample
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW
                Matrix6d Ad_inv = Matrix6d::Identity();
                Vector3d position = Vector3d::Zero(); // sample origin in joint-tip axes, m
                double displaced_mass = 0.0;
                Vector3d drag = Vector3d::Zero(); // kg/m, including quadrature weight
            };

            struct JointNode
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                Joint joint;        // Kinematic joint derived from a rod.
                int source_rod;      // Rod index this joint was derived from, or NO_ROD.
                int parent_joint;    // Parent joint index, or NO_PARENT for root.
                Matrix4d g_offset;  // Fixed transform from parent frame to this joint.
                bool is_offset;      // True when g_offset should be applied.
                Matrix6d Adoffinv;  // Precomputed Adjoint_SE3(inverse_SE3(g_offset)).
                Matrix6d M;         // Structural inertia at X = 1.
                Matrix6d added_mass = Matrix6d::Zero();
                std::vector<FluidSample, Eigen::aligned_allocator<FluidSample>> fluid_samples;
                int q_start;         // First global q entry owned by this joint.
                int n_dof;          // Number of generalized coordinates.
                int col_end = 0;     // J nonzero only on [0, col_end): max q_start + n_dof over self and ancestors.
                // A massless frame: no inertia, no children.
                // The passes compute only its pose, S, J and tangent caches and
                // project the wrenches applied to it.
                bool is_frame = false;

                JointNode(const Joint& joint,
                          int source_rod = NO_ROD,
                          int parent_joint = NO_PARENT,
                          const Matrix4d& g_offset = Matrix4d::Identity(),
                          const Matrix6d& M = Matrix6d::Zero(),
                          int q_start = 0);
            };

            struct LoopClosure
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                // A is the reference; the constraint is B relative to A, in A's closure frame.
                // In a HURDF <loop>, A is the <predecessor> and B the <successor>.
                int joint_A;       // Reference constrained joint index.
                int joint_B;       // Moving constrained joint index.
                Matrix4d g_A_cl;      // Transform from joint_A frame to closure frame.
                Matrix4d g_B_cl;      // Transform from joint_B frame to closure frame.
                Matrix6d Ad_g_A_cl_inv, Ad_g_B_cl_inv; // Ad(g_A_cl^-1), Ad(g_B_cl^-1): constant, cached. 

                std::vector<int> active_strains; // (6) 1 = this relative-twist component (B rel A,
                                        // in A's closure frame) is free (unconstrained),
                                        // 0 = constrained. Same convention as Rod::active_strains.
                MatrixXd Phi_lambda;    // (6 x n_lambda) constant constraint basis Phi_perp:
                                        // spans the complement of active_strains. 
                int n_lambda;           // Number of constrained DOF/lagrange multipliers. n_lambda = 6 - sum(active_strains).


                // Default active_strains = [0 0 0 0 0 0] -> nothing free -> n_lambda = 6 ->
                // fully rigid (fixed-joint) closure.
                LoopClosure(int joint_A = -1,
                            int joint_B = -1,
                            const Matrix4d& g_A_cl = Matrix4d::Identity(),
                            const Matrix4d& g_B_cl = Matrix4d::Identity(),
                            const std::vector<int>& active_strains = std::vector<int>(6, 0));
            };

            struct PointWrench
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                // Applied point wrench, included by every ID and
                // equilibrium backward tier. Its current value lives in
                // LinkageData::point_wrench_values (initialized from `wrench`).
                int joint;        // Any joint (joints index); the wrench acts on its body.
                Matrix4d g_offset; // Wrench frame relative to that joint's tip frame.
                Matrix6d Ad_offset_inv; // Ad(g_offset^-1), constant, cached.
                Vector6d wrench;   // [moment; force], initial value.
                bool is_local_wrench; // true: follower, in the wrench frame; false: world axes at its origin.

                PointWrench(int joint = -1,
                            const Matrix4d& g_offset = Matrix4d::Identity(),
                            const Vector6d& wrench = Vector6d::Zero(),
                            bool is_local_wrench = false);
            };

            // DAE known/unknown split. A motion-controlled joint (JointControl::Motion) has known q
            // and unknown u; everything else has unknown q and known u.
            // Unknown inputs: coordinate multipliers first, then length-controlled actuators.
            struct DofPartition
            {
                int n_driven = 0; // Total known (motion-controlled) generalized coordinates.

                std::vector<int> free_dofs; // Global q-indices with unknown value (solved by dynamics). n_dof-n_driven entries.
                std::vector<int> driven_dofs; // Global q-indices with known value; size == n_driven.
                std::vector<int> given_inputs; // Global u-indices with known value (given input). n_act-n_driven-n_length entries.
                std::vector<int> solved_inputs; // n_driven coordinate multipliers.
                std::vector<int> length_inputs; // Length-controlled inputs: bilateral, then unilateral.
                int n_bilateral_length_inputs = 0; // The first n_bilateral_length_inputs of length_inputs.
            };

            std::vector<Link, Eigen::aligned_allocator<Link>> links; // Unique link definitions.
            std::vector<int> link_index; // Assembled link i uses links[link_index[i]].
            std::vector<RodNode, Eigen::aligned_allocator<RodNode>> rods; // Assembled rod graph.
            std::vector<JointNode, Eigen::aligned_allocator<JointNode>> joints; // Joint graph.

            // rod_first_joint[i]/rod_last_joint[i] are the
            // joints index of rod i's first/last derived joint (its tip,
            // i.e. what the next rod's first joint parents onto). Both
            // sized n_rods, populated by precompute_joints().
            std::vector<int> rod_first_joint;
            std::vector<int> rod_last_joint;
            std::vector<LoopClosure, Eigen::aligned_allocator<LoopClosure>> loop_closures; // Closed-chain constraints.
            std::vector<PointWrench, Eigen::aligned_allocator<PointWrench>> point_wrenches; // Applied point wrenches.

            // Straight actuators and the
            // stations carrying their routing points. Stations, frame joints (one per
            // disk between integration points, appended after the tree's own joints)
            // and each actuator's projection sweep are built once the joints exist.
            std::vector<StraightActuator> straight_actuators;
            std::vector<RoutingStation, Eigen::aligned_allocator<RoutingStation>> routing_stations;

            int zanna_order; // Zanna collocation order (2 or 4).

            double T_BS;   // Baumgarte stabilization time constant.

            // kg/m^3; zero disables fluid effects. Set before precompute_joints().
            double fluid_density = 0.0;
            // Rebuild fluid samples after changing density or per-link coefficients.
            // Does not change topology or invalidate LinkageData sizes.
            void precompute_hydrodynamics();

            bool has_gravity;  // True when gravity is enabled.
            Vector3d gravity_vector; // Linear gravity vector.

            bool has_point_wrench; // True when point wrenches are present.
            // TODO: user-defined external forces; reserved, always false and not read yet.
            bool has_custom_external_forces;

            bool is_actuated; // True when actuators are present.
            // TODO: user-defined actuation; reserved, always false and not read yet.
            bool has_custom_actuation;

            MatrixXd K;    // Generalized stiffness matrix.
            MatrixXd D;    // Generalized damping matrix.
            bool is_damped; // True when elastic damping is enabled.

            // Precomputed constant actuation-matrix columns contributed by actuated
            // Euclidean rigid joints
            MatrixXd B_euclidean;              // (n_dof x <=n_act)
            std::vector<int> B_euclidean_indices;    // size == B_euclidean.cols()

            DofPartition dof_partition; // See DofPartition doc above.
            std::vector<LineActuatorControl> line_actuator_control; // per global input (set_line_actuator_control, before sizing workspaces)

            // Length control: routed and active straight actuators (a shared input: summed lengths).
            // Sets how `input` is driven. Before sizing workspaces.
            void set_line_actuator_control(int input, LineActuatorControl control);
            // The number of length-controlled inputs; of them, bilateral and unilateral.
            int num_length_actuators() const { return static_cast<int>(dof_partition.length_inputs.size()); }
            int num_bilateral_length_actuators() const { return dof_partition.n_bilateral_length_inputs; }
            int num_unilateral_length_actuators() const { return num_length_actuators() - dof_partition.n_bilateral_length_inputs; }
            // Unilateral rows are inequalities: solved with the contact rows (IMEX).
            bool has_unilateral_length_control() const { return num_unilateral_length_actuators() > 0; }

            // Joint limits lower <= q <= upper on a 1-dof rigid joint (revolute: rad,
            // prismatic: m) whose q is unknown. Inequality rows, solved with the
            // contact rows (IMEX); equality-only steps and equilibrium ignore them.
            // restitution e in [0, 1]: rebound speed = e x impact speed (0: plastic stop).
            struct JointLimit
            {
                int rod = -1, q_index = -1; // the joint's rod and its global q index
                double lower = 0.0, upper = 0.0, restitution = 0.0;
            };
            std::vector<JointLimit> joint_limits;
            // lower <= q <= upper on the joint of `rod`.
            void add_joint_limit(int rod, double lower, double upper, double restitution = 0.0);
            // The number of joint limits.
            int num_joint_limits() const { return static_cast<int>(joint_limits.size()); }

            // OpenMP over each joint's Joint::kinematics_jacobians in the Jacobian
            // tiers (inverse_dynamics_forward_jacobian, forward_equilibrium_jacobian: implicit Euler and
            // the static solve; IMEX uses inverse_dynamics_forward_mass, which is serial). Default off:
            // it pays only for models with many rods (benchmarks/
            // bench_forward_pass_multithreading.cpp).
            bool is_joints_multithreaded;

            // Below this joint count the joints stay serial.
            int min_joints_to_multithread; //default is 6.

            // OpenMP worker cap for the Joint::kinematics_jacobians loop
            int n_joint_threads; // default is 8.

            Linkage(); // an empty model

            // Back to an empty model.
            void clear();

            // Adds link as a new unique links definition and immediately
            // declares one instance of it -- returns that instance's index.
            int add_link(const Link& link);

            // Same, but declares n_copies instances of the one new
            // definition in a single call -- returns all n_copies instance
            // indices, in order.
            std::vector<int> add_link(const Link& link, int n_copies);

            // Gravity acceleration (m/s^2, world axes).
            void set_gravity_vector(const Vector3d& gravity_vector);

            // Rods are assembled strictly in addition order: parent_rod must be
            // NO_PARENT (ground) or the index of a rod added by an earlier add_rod
            // call -- never itself or a rod not added yet (see validate_parent_index).
            //
            // Every declared link instance (add_link) must be attached exactly
            // once -- child_links. A soft link instance must also be embodied
            // exactly once (embodying_rod).
            int add_rod(const Rod& rod,
                       int parent_rod = NO_PARENT,
                       const Matrix4d& g_offset = Matrix4d::Identity(),
                       const std::vector<int>& child_links = {},
                       int link_instance = NO_LINK,
                       const std::vector<int>& input_indices = {});

            // True once every declared link instance (add_link) is
            // attached, and, if soft, also embodied -- see add_rod.
            bool is_fully_assembled() const;

            // Rod whose child_links attached link instance link_instance,
            // or NO_ROD if not yet attached.
            int consuming_rod(int link_instance) const;

            // The Rod that is declared soft instance link_instance, or NO_ROD if
            // not yet embodied. Always NO_ROD for a rigid instance.
            int embodying_rod(int link_instance) const;

            // Allocates and returns a fresh global actuator index, for pre-registering
            // a physical actuator that will be shared across multiple add_rod calls.
            int new_actuator_index();

            // Builds the joints from the assembled rods. Call it once after the last add_rod.
            void precompute_joints();

            // joint_A is the reference (put the ground/parent side here), joint_B the moving
            // side; see LoopClosure. active_strains: (6) 1 = this component of B's twist
            // relative to A (in A's closure frame) is left free, 0 = constrained by the
            // closure. Default [0 0 0 0 0 0] constrains all 6 -> a fixed-joint closure.
            int add_loop_closure(int joint_A,
                               int joint_B,
                               const Matrix4d& g_A_cl = Matrix4d::Identity(),
                               const Matrix4d& g_B_cl = Matrix4d::Identity(),
                               const std::vector<int>& active_strains = std::vector<int>(6, 0));

            // Changes closure `closure`'s frames g_A_cl/g_B_cl (and their cached adjoints).
            void set_loop_closure_frames(int closure, const Matrix4d& g_A_cl, const Matrix4d& g_B_cl);

            // A point wrench [moment; force] (N m, N) at g_offset on joint's tip frame: in that
            // frame (is_local_wrench) or in world axes. Returns its index in point_wrenches; its
            // value is LinkageData::point_wrench_values.
            int add_point_wrench(int joint,
                               const Matrix4d& g_offset,
                               const Vector6d& wrench,
                               bool is_local_wrench = false);

            // Straight actuator with all its points on one body, `rod`.
            //   points:  {X, d} each (their `rod` field is ignored). X: metres along
            //            an elastic rod, increasing; 0 or 1 on a rigid joint.
            //            d: the point's offset from the body's frame at X, in that frame.
            //   input_index: input to share; -1 = a new input.
            // Returns the input index. Callable before or after precompute_joints.
            int add_straight_actuator(int rod, const std::vector<RoutingPoint>& points, int input_index = -1);

            // Straight actuator through points on any bodies.
            //   points:  {X, d, rod} each, X and d as above on body `rod`;
            //            rod = -1 is the ground, with d the world position.
            //   input_index: input to share; -1 = a new input.
            // Returns the input index.
            int add_straight_actuator(const std::vector<RoutingPoint>& points, int input_index = -1);

            // Passive cable: no input, points as in the any-body add_straight_actuator.
            // Its only force is its spring, so set one with
            // set_straight_actuator_elasticity (stiffness and rest length).
            // Returns its index in straight_actuators.
            int add_passive_straight_actuator(const std::vector<RoutingPoint>& points);

            // Makes straight actuator `a` elastic: its axial force gains the
            // tension-only spring -max(0, stiffness (l - rest_length)), included (with
            // its Jacobian) in tau_a. stiffness >= 0, rest_length > 0.
            void set_straight_actuator_elasticity(int a, double stiffness, double rest_length);

            // Where something attaches to the linkage: the tip frame of `joint`
            // times the fixed `offset`
            // frame: `joint` is a massless frame joint added by attachment_at.
            struct Attachment
            {
                EIGEN_MAKE_ALIGNED_OPERATOR_NEW

                int      joint     = NO_PARENT;
                bool     has_offset = false;
                Matrix4d offset    = Matrix4d::Identity();
                Matrix6d Adoffinv  = Matrix6d::Identity(); // Ad(offset^-1)
                bool     frame     = false;
            };

            // The attachment at X on body `rod` (X as in RoutingPoint; rod -1 = ground),
            // after precompute_joints. Between two integration points it adds a frame
            // joint (once per place); elsewhere it uses an existing joint.
            // TODO: point wrenches and loop closures at any X along a rod can use it
            // too, as the routing points do (they sit on a joint tip plus a rigid
            // offset). Caveat: rebuild_routing_stations deletes all frame joints and
            // recreates only the routing points' ones, so a point wrench's frame joint would
            // be lost; the rebuild must then recreate the frames of every user.
            Attachment attachment_at(int rod, double X);


            int num_links() const { return n_links; }   // link instances
            int num_rods() const { return n_rods; }     // rigid joints and soft rods
            int num_joints() const { return n_joints; } // joints of the recursion, frame joints included
            int dof() const { return n_dof; }          // generalized coordinates
            int num_actuators() const { return n_act; } // inputs
            int num_loop_closures() const { return n_loop_closures; } // loop closures
            int num_closure_rows() const { return n_lambda; } // Total Lagrange multipliers over all loop closures.
            int num_point_wrenches() const { return n_point_wrenches; } // point wrenches
            int num_straight_actuators() const { return static_cast<int>(straight_actuators.size()); } // straight pieces
            int num_routing_points() const { return n_routing_points; }   // over all straight actuators
            int num_routing_segments() const { return n_routing_segments; } // over all straight actuators
            // Applied-wrench slots of the stations (all but the ground), after the
            // point wrenches and the closures' in LinkageData::applied_wrenches.
            int num_cable_wrenches() const { return n_cable_wrenches; }
            int num_tree_joints() const { return n_tree_joints; } // joints without the frame joints

            // [0; gravity] (m/s^2, world axes).
            const Vector6d& gravity_twist() const { return gravity_twist_; }

        private:
            int n_links;          // Number of assembled link instances.
            int n_rods;           // Number of rods.
            int n_joints;         // Number of joints.
            int n_dof;            // Total generalized coordinates.
            int n_act;            // Total actuator inputs.
            int n_loop_closures;  // Number of closed-chain constraints.
            int n_lambda;         // Total Lagrange multipliers over all loop closures.
            int n_point_wrenches; // Number of point external wrenches.
            int n_routing_points = 0;   // Straight-actuator routing points, all actuators.
            int n_routing_segments = 0; // Straight-actuator segments, all actuators.
            int n_cable_wrenches = 0;   // Stations taking a wrench (not the ground).
            int n_tree_joints = 0;      // joints before the frame joints.
            struct FrameJointAt { int rod, integration_point; double X; int joint; };
            std::vector<FrameJointAt> frame_joints; // frame joints added by attachment_at, by location

            Vector6d gravity_twist_; // Internal 6D gravity representation.

            // link_instance_consumed_by[i]: rod whose child_links attach to
            // declared instance i, or NO_ROD until one exists.
            // link_instance_embodied_by[i]: rod that declares instance i
            // (soft only), or NO_ROD until it exists.
            std::vector<int> link_instance_consumed_by;
            std::vector<int> link_instance_embodied_by;

            int add_joint(const Joint& joint,
                         int source_rod,
                         int parent_joint,
                         const Matrix4d& g_offset,
                         const Matrix6d& M,
                         int q_start);

            void update_gravity_twist();
            // (Re)builds routing_stations, their frame joints, the stations' wrench slots and each actuator's stations
            // and sweep; no-op until the joints exist.
            void rebuild_routing_stations();
            // Massless frame joint at normalized X on elastic rod `rod`: the strain
            // sub-segment [Xs[k], X] (Rod::segment_joint), hanging off `parent` through
            // `offset`, on the rod's coordinates. Returns its joints index.
            int add_rod_frame(int rod, int k, double X, int parent, const Matrix4d& offset);
            // Shared tail of both add_straight_actuator overloads and add_passive_straight_actuator.
            int append_straight_actuator(StraightActuator&& sa, int input_index, bool has_input = true);
            static void validate_parent_index(int parent_rod, int n_rods_total);

            // co_Adjoint_SE3(g_inertia)*child_link.M*Adjoint_SE3(g_inertia).inverse()
            // child_link must not be soft -- a soft Link's mass comes from its own
            // Rod's Mbar/Ws, which requires an actual Rod; that case is
            // handled entirely by children_tip_inertia() reading embodying_rod.
            static Matrix6d rigid_link_joint_inertia(const Link& child_link);

            // Net inertia of everything attached at rods[rod_index]'s own X=1, read
            // straight off its own child_links: a rigid entry's inertia comes from its
            // own Link data; a soft entry's comes from
            // its own embodying Rod's Mbar[0]*Ws[0], transformed by that
            // Rod's own g_offset.
            Matrix6d children_tip_inertia(int rod_index) const;

            // Cross-checks every soft link instance's declared attachment
            // (child_links, link_instance_consumed_by) against its own embodying
            // Rod (link_instance, link_instance_embodied_by). Run
            // once at the top of precompute_joints(), before children_tip_inertia()
            // relies on that agreement holding for every soft instance.
            void validate_embodied_rods() const;


            void rebuild_stiffness();
            void rebuild_damping();
            void rebuild_euclidean_actuation();
            void rebuild_dof_partition();
    };

}
