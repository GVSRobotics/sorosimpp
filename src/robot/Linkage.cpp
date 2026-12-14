#include "sorosimpp/robot/Linkage.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    Linkage::RodNode::RodNode(const Rod& rod,
                              int parent_rod,
                              const Matrix4d& g_offset,
                              int q_start,
                              const vector<int>& child_links)
        : rod(rod),
          parent_rod(parent_rod),
          g_offset(g_offset),
          is_offset(!g_offset.isApprox(Matrix4d::Identity())),
          q_start(q_start),
          n_dof(rod.dof()),
          n_act(rod.num_actuators()),
          child_links(child_links),
          n_children(static_cast<int>(child_links.size()))
    {
    }

    Linkage::JointNode::JointNode(const Joint& joint,
                                  int source_rod,
                                  int parent_joint,
                                  const Matrix4d& g_offset,
                                  const Matrix6d& M,
                                  int q_start)
        : joint(joint),
          source_rod(source_rod),
          parent_joint(parent_joint),
          g_offset(g_offset),
          is_offset(!g_offset.isApprox(Matrix4d::Identity())),
          Adoffinv(is_offset ? Adjoint_SE3(inverse_SE3(g_offset)) : Matrix6d::Identity()),
          M(M),
          q_start(q_start),
          n_dof(joint.dof)
    {
    }

    Linkage::LoopClosure::LoopClosure(int joint_A,
                                      int joint_B,
                                      const Matrix4d& g_A_cl,
                                      const Matrix4d& g_B_cl,
                                      const vector<int>& active_strains)
        : joint_A(joint_A),
          joint_B(joint_B),
          g_A_cl(g_A_cl),
          g_B_cl(g_B_cl),
          Ad_g_A_cl_inv(Adjoint_SE3(inverse_SE3(g_A_cl))),
          Ad_g_B_cl_inv(Adjoint_SE3(inverse_SE3(g_B_cl))),
          active_strains(active_strains)
    {
        // Phi_lambda spans the complement of active_strains: free (active_strains = 1) components
        // carry no Lagrange multiplier, only the constrained (active_strains = 0) ones do.
        vector<int> constrained_mask(6);
        for (int i = 0; i < 6; ++i)
            constrained_mask[i] = (this->active_strains[i] == 0) ? 1 : 0;

        n_lambda = 0;
        for (int i = 0; i < 6; ++i)
            n_lambda += constrained_mask[i];

        Phi_lambda = MatrixXd::Zero(6, n_lambda);
        StrainBasis::evaluate(constrained_mask, Phi_lambda);
    }

    Linkage::PointWrench::PointWrench(int joint,
                                      const Matrix4d& g_offset,
                                      const Vector6d& wrench,
                                      bool is_local_wrench)
        : joint(joint),
          g_offset(g_offset),
          Ad_offset_inv(Adjoint_SE3(inverse_SE3(g_offset))),
          wrench(wrench),
          is_local_wrench(is_local_wrench)
    {
    }

    Linkage::Linkage()
        : zanna_order(4),
          T_BS(0.01),
          has_gravity(false),
          gravity_vector(Vector3d::Zero()),
          has_point_wrench(false),
          has_custom_external_forces(false),
          is_actuated(false),
          has_custom_actuation(false),
          is_damped(true),
          is_joints_multithreaded(false),
          min_joints_to_multithread(6),
          n_joint_threads(8),
          n_links(0),
          n_rods(0),
          n_joints(0),
          n_dof(0),
          n_act(0),
          n_loop_closures(0),
          n_lambda(0),
          n_point_wrenches(0),
          gravity_twist_(Vector6d::Zero())
    {
    }

    void Linkage::clear()
    {
        links.clear();
        link_index.clear();
        link_instance_consumed_by.clear();
        link_instance_embodied_by.clear();
        rods.clear();
        joints.clear();
        rod_first_joint.clear();
        rod_last_joint.clear();
        loop_closures.clear();
        point_wrenches.clear();
        n_links = 0;
        n_rods = 0;
        n_joints = 0;
        n_dof = 0;
        n_act = 0;
        zanna_order = 4;
        n_loop_closures = 0;
        n_lambda = 0;
        T_BS = 0.01;
        fluid_density = 0.0;
        has_gravity = false;
        gravity_vector.setZero();
        update_gravity_twist();
        n_point_wrenches = 0;
        has_point_wrench = false;
        has_custom_external_forces = false;
        is_actuated = false;
        has_custom_actuation = false;
        K.resize(0, 0);
        D.resize(0, 0);
        B_euclidean.resize(0, 0);
        B_euclidean_indices.clear();
        dof_partition = DofPartition();
        straight_actuators.clear();
        line_actuator_control.clear();
        joint_limits.clear();
        routing_stations.clear();
        n_routing_points = 0;
        n_routing_segments = 0;
        n_cable_wrenches = 0;
        n_tree_joints = 0;
        frame_joints.clear();
        is_damped = true;
        is_joints_multithreaded = false;
        min_joints_to_multithread = 6;
        n_joint_threads = 8;
    }

    int Linkage::add_link(const Link& link)
    {
        return add_link(link, 1).front();
    }

    vector<int> Linkage::add_link(const Link& link, int n_copies)
    {
        if (n_copies < 1)
            throw std::invalid_argument("Linkage::add_link: n_copies must be >= 1.");

        links.push_back(link);
        const int new_link_index = static_cast<int>(links.size()) - 1;

        vector<int> instances;
        instances.reserve(n_copies);
        for (int i = 0; i < n_copies; ++i)
        {
            link_index.push_back(new_link_index);
            link_instance_consumed_by.push_back(NO_ROD);
            link_instance_embodied_by.push_back(NO_ROD);
            instances.push_back(static_cast<int>(link_index.size()) - 1);
        }
        n_links = static_cast<int>(link_index.size());
        return instances;
    }

    void Linkage::set_gravity_vector(const Vector3d& gravity_vector)
    {
        this->gravity_vector = gravity_vector;
        has_gravity = !gravity_vector.isZero();
        update_gravity_twist();
    }

    int Linkage::add_rod(const Rod& rod,
                        int parent_rod,
                        const Matrix4d& g_offset,
                        const vector<int>& child_links,
                        int link_instance,
                        const vector<int>& input_indices)
    {
        validate_parent_index(parent_rod, static_cast<int>(rods.size()));

        //if all links are already attached and embodied, then there is nothing left to attach to this rod. This is a legitimate error, because the user may have forgotten to add more links, or may have added too many rods. In either case, the linkage is not valid.
        if (is_fully_assembled())
            throw std::logic_error("Linkage::add_rod: every declared link instance (add_link) has "
                                   "already been consumed -- nothing legitimate is left to attach.");

        // link_instance: this elastic Rod itself embodies declared soft
        // instance link_instance.
        if (link_instance != NO_LINK)
        {
            if (link_instance < 0 || link_instance >= n_links)
                throw std::out_of_range("Linkage::add_rod: link_instance is out of range.");
            if (rod.is_rigid_joint)
                throw std::invalid_argument("Linkage::add_rod: a rigid-joint Rod has no physical Link of "
                                            "its own -- link_instance must be NO_LINK.");
            if (!links[link_index[link_instance]].is_soft)
                throw std::invalid_argument("Linkage::add_rod: link_instance must refer to a soft link "
                                            "instance -- rigid ones never get a Rod of their own.");
            if (link_instance_embodied_by[link_instance] != NO_ROD)
                throw std::logic_error("Linkage::add_rod: link instance is already embodied.");

            // rod.link (baked into the Rod at construction) and the declared
            // instance's own links entry should agree.
            if (rod.link != links[link_index[link_instance]])
                throw std::invalid_argument("Linkage::add_rod: rod's own Link disagrees with the "
                                            "declared link_instance's own Link -- pass add_link the "
                                            "same Link the Rod is built from.");
        }

        // child_links: declared instances (rigid or soft) attached at this
        // rod's own X=1; -- a soft entry's own Rod may not even exist yet.
        for (int idx : child_links)
        {
            if (idx < 0 || idx >= n_links)
                throw std::out_of_range("Linkage::add_rod: child_links entry is out of range.");
            if (link_instance_consumed_by[idx] != NO_ROD)
                throw std::logic_error("Linkage::add_rod: link instance is already attached.");
        }

        vector<int> resolved_indices;
        if (input_indices.empty())
        {
            // Common case: allocate a fresh contiguous block of global indices.
            resolved_indices.resize(rod.num_actuators());
            for (int i = 0; i < rod.num_actuators(); ++i)
                resolved_indices[i] = new_actuator_index();
        }
        else
        {
            if (static_cast<int>(input_indices.size()) != rod.num_actuators())
                throw std::invalid_argument("Linkage::add_rod: input_indices size must match rod actuator count.");
            for (int idx : input_indices)
            {
                if (idx < 0)
                    throw std::invalid_argument("Linkage::add_rod: input_indices entries must be non-negative.");
                n_act = std::max(n_act, idx + 1);   // caller may reuse an existing shared index
            }
            resolved_indices = input_indices;
        }

        const int q_start = n_dof;
        rods.emplace_back(rod, parent_rod, g_offset, q_start, child_links); // n_children set in the ctor
        rods.back().input_indices = resolved_indices;
        const int new_rod_index = static_cast<int>(rods.size()) - 1;
        n_rods = static_cast<int>(rods.size());
        n_dof += rod.dof();
        is_actuated = (n_act > 0);

        // Only mark attached/embodied once everything above has actually
        // succeeded -- a thrown exception leaves every instance untouched.
        if (link_instance != NO_LINK)
            link_instance_embodied_by[link_instance] = new_rod_index;
        for (int idx : child_links)
            link_instance_consumed_by[idx] = new_rod_index;

        rebuild_stiffness();
        rebuild_damping();
        rebuild_euclidean_actuation();
        rebuild_dof_partition();
        return new_rod_index;
    }

    bool Linkage::is_fully_assembled() const
    {
        if (n_links == 0)
            return false;
        for (int i = 0; i < n_links; ++i)
        {
            if (link_instance_consumed_by[i] == NO_ROD)
                return false;
            if (links[link_index[i]].is_soft && link_instance_embodied_by[i] == NO_ROD)
                return false;
        }
        return true;
    }

    int Linkage::consuming_rod(int link_instance) const
    {
        if (link_instance < 0 || link_instance >= n_links)
            throw std::out_of_range("Linkage::consuming_rod link_instance is out of range.");
        return link_instance_consumed_by[link_instance];
    }

    int Linkage::embodying_rod(int link_instance) const
    {
        if (link_instance < 0 || link_instance >= n_links)
            throw std::out_of_range("Linkage::embodying_rod link_instance is out of range.");
        return link_instance_embodied_by[link_instance];
    }

    void Linkage::rebuild_stiffness()
    {
        K = MatrixXd::Zero(n_dof, n_dof);
        for (const auto& node : rods)
            K.block(node.q_start, node.q_start, node.n_dof, node.n_dof) = node.rod.stiffness();
    }

    void Linkage::rebuild_damping()
    {
        D = MatrixXd::Zero(n_dof, n_dof);
        for (const auto& node : rods)
            D.block(node.q_start, node.q_start, node.n_dof, node.n_dof) = node.rod.damping();
    }

    void Linkage::rebuild_dof_partition()
    {
        line_actuator_control.resize(n_act, LineActuatorControl::Force);
        dof_partition = DofPartition();

        for (const auto& node : rods)
        {
            // Motion-controlled: q known (specified q_k(t)), u unknown
            // (Lagrange multiplier). Everything else (effort-controlled / inactive
            // rigid joints, all elastic rods): q unknown, u known.
            const bool motion_controlled =
                node.rod.is_motion_controlled();

            if (motion_controlled)
            {
                for (int i = 0; i < node.n_dof; ++i)
                    dof_partition.driven_dofs.push_back(node.q_start + i);
                for (int i = 0; i < node.n_act; ++i)
                    dof_partition.solved_inputs.push_back(node.input_indices[i]);
                dof_partition.n_driven += node.n_dof;
            }
            else
            {
                for (int i = 0; i < node.n_dof; ++i)
                    dof_partition.free_dofs.push_back(node.q_start + i);
                for (int u : node.input_indices) // a shared input is listed once
                    if (std::find(dof_partition.given_inputs.begin(), dof_partition.given_inputs.end(), u)
                        == dof_partition.given_inputs.end())
                        dof_partition.given_inputs.push_back(u);
            }
        }

        // Straight-actuator tensions are given inputs (a shared index is listed once).
        for (const auto& sa : straight_actuators)
            if (sa.input_index >= 0
                && std::find(dof_partition.given_inputs.begin(), dof_partition.given_inputs.end(), sa.input_index)
                == dof_partition.given_inputs.end())
                dof_partition.given_inputs.push_back(sa.input_index);

        for (LineActuatorControl mode : {LineActuatorControl::LengthBilateral, LineActuatorControl::LengthUnilateral})
            for (int u = 0; u < n_act; ++u)
                if (line_actuator_control[u] == mode)
                {
                    auto& known = dof_partition.given_inputs;
                    known.erase(std::remove(known.begin(), known.end(), u), known.end());
                    dof_partition.length_inputs.push_back(u);
                    dof_partition.solved_inputs.push_back(u);
                    if (mode == LineActuatorControl::LengthBilateral) ++dof_partition.n_bilateral_length_inputs;
                }
    }

    void Linkage::set_line_actuator_control(int input, LineActuatorControl control)
    {
        if (input < 0 || input >= n_act)
            throw std::out_of_range("Linkage::set_line_actuator_control: input out of range");
        if (control != LineActuatorControl::Force)
        {
            bool cable = false;
            for (const auto& node : rods)
                for (int u : node.input_indices)
                    if (u == input)
                    {
                        if (node.rod.is_rigid_joint)
                            throw std::invalid_argument("Linkage::set_line_actuator_control: rigid joint input has no cable length");
                        cable = true;
                    }
            for (const auto& sa : straight_actuators)
                cable = cable || sa.input_index == input;
            if (!cable)
                throw std::invalid_argument("Linkage::set_line_actuator_control: input has no cable");
        }
        line_actuator_control.resize(n_act, LineActuatorControl::Force);
        line_actuator_control[input] = control;
        rebuild_dof_partition();
    }

    void Linkage::add_joint_limit(int rod, double lower, double upper, double restitution)
    {
        if (rod < 0 || rod >= num_rods())
            throw std::out_of_range("Linkage::add_joint_limit: rod out of range");
        const RodNode& node = rods[static_cast<size_t>(rod)];
        if (!node.rod.is_rigid_joint || node.n_dof != 1 || !node.rod.is_euclidean())
            throw std::invalid_argument("Linkage::add_joint_limit: needs a 1-dof revolute or prismatic joint");
        if (node.rod.is_motion_controlled())
            throw std::invalid_argument("Linkage::add_joint_limit: a motion-controlled joint's q is prescribed");
        if (!(std::isfinite(lower) && std::isfinite(upper) && lower < upper))
            throw std::invalid_argument("Linkage::add_joint_limit: needs finite lower < upper");
        if (!(restitution >= 0.0 && restitution <= 1.0))
            throw std::invalid_argument("Linkage::add_joint_limit: restitution must be in [0, 1]");
        for (const JointLimit& l : joint_limits)
            if (l.rod == rod)
                throw std::invalid_argument("Linkage::add_joint_limit: joint already limited");
        joint_limits.push_back({rod, node.q_start, lower, upper, restitution});
    }

    void Linkage::rebuild_euclidean_actuation()
    {
        int n_act_euclidean = 0;
        for (const auto& node : rods)
            if (node.rod.is_rigid_joint && node.rod.is_active() && node.rod.is_euclidean())
                n_act_euclidean += node.n_act;

        B_euclidean = MatrixXd::Zero(n_dof, n_act_euclidean);
        B_euclidean_indices.clear();
        B_euclidean_indices.reserve(n_act_euclidean);

        int col = 0;
        for (const auto& node : rods)
        {
            if (!node.rod.is_rigid_joint || !node.rod.is_active() || !node.rod.is_euclidean())
                continue;

            // Euclidean rigid joint: actuation_matrix(q) == Identity(n_dof), constant.
            for (int i = 0; i < node.n_act; ++i, ++col)
            {
                B_euclidean(node.q_start + i, col) = 1.0;
                B_euclidean_indices.push_back(node.input_indices[i]);
            }
        }
    }

    int Linkage::new_actuator_index()
    {
        return n_act++;
    }

    // Validates that every soft link instance is either attached (child_links) or embodied (its own Rod), and that the two agree if both are true.
    void Linkage::validate_embodied_rods() const
    {
        for (int i = 0; i < n_links; ++i)
        {
            if (!links[link_index[i]].is_soft)
                continue;
            const bool attached = (link_instance_consumed_by[i] != NO_ROD);
            const bool embodied = (link_instance_embodied_by[i] != NO_ROD);
            if (!attached && !embodied)
                continue;
            if (attached != embodied)
                throw std::logic_error("Linkage::precompute_joints: soft link instance " + std::to_string(i) +
                                       (attached ? " is attached (child_links) but was never embodied as its own Rod."
                                                 : " is embodied as its own Rod but never declared attached (child_links)."));
            if (rods[link_instance_embodied_by[i]].parent_rod != link_instance_consumed_by[i])
                throw std::logic_error("Linkage::precompute_joints: link instance " + std::to_string(i) +
                                       "'s declared attachment (child_links) and its own Rod's parent_rod disagree.");
        }
    }

    void Linkage::precompute_joints()
    {
        validate_embodied_rods();

        joints.clear();
        frame_joints.clear();
        n_joints = 0;
        joints.reserve(rods.size());   // lower bound -- elastic rods add more

        const int n = static_cast<int>(rods.size());
        rod_first_joint.assign(n, NO_ROD);
        rod_last_joint.assign(n, NO_ROD);

        for(int i = 0; i < n; ++i)
        {
            const RodNode& node = rods[i];
            const auto segments = node.rod.build_joints(zanna_order);
            const Matrix6d child_sum = children_tip_inertia(i);

            int parent_joint = (node.parent_rod == NO_PARENT) ? NO_PARENT : rod_last_joint[node.parent_rod];

            for(size_t s = 0; s < segments.size(); ++s)
            {
                // Only the rod's own first derived joint carries its
                // g_offset; for later segments g_offset is identity.
                const Matrix4d g_offset = (s == 0) ? node.g_offset : Matrix4d::Identity();

                const bool is_last_segment = (s + 1 == segments.size());
                const Matrix6d M = is_last_segment ? (segments[s].M + child_sum) : segments[s].M;

                parent_joint = add_joint(segments[s].joint, i, parent_joint, g_offset, M, node.q_start);
                if(s == 0) rod_first_joint[i] = parent_joint;
            }

            rod_last_joint[i] = parent_joint;
        }
        precompute_hydrodynamics();
        n_tree_joints = n_joints;

        if (!straight_actuators.empty())
            rebuild_routing_stations();
    }

    int Linkage::add_loop_closure(int joint_A,
                                int joint_B,
                                const Matrix4d& g_A_cl,
                                const Matrix4d& g_B_cl,
                                const vector<int>& active_strains)
    {
        if(joint_A < 0 || joint_A >= n_joints)
            throw std::out_of_range("Linkage::add_loop_closure joint_A is out of range.");
        if(joint_B < 0 || joint_B >= n_joints)
            throw std::out_of_range("Linkage::add_loop_closure joint_B is out of range.");
        if(active_strains.size() != 6)
            throw std::invalid_argument("Linkage::add_loop_closure active_strains must have size 6.");

        loop_closures.emplace_back(joint_A, joint_B, g_A_cl, g_B_cl, active_strains);
        n_loop_closures = static_cast<int>(loop_closures.size());
        n_lambda += loop_closures.back().n_lambda;
        return n_loop_closures - 1;
    }

    void Linkage::set_loop_closure_frames(int closure, const Matrix4d& g_A_cl, const Matrix4d& g_B_cl)
    {
        if(closure < 0 || closure >= n_loop_closures)
            throw std::out_of_range("Linkage::set_loop_closure_frames closure is out of range.");
        LoopClosure& lc = loop_closures[closure];
        lc.g_A_cl = g_A_cl;
        lc.g_B_cl = g_B_cl;
        lc.Ad_g_A_cl_inv = Adjoint_SE3(inverse_SE3(g_A_cl));
        lc.Ad_g_B_cl_inv = Adjoint_SE3(inverse_SE3(g_B_cl));
    }

    int Linkage::add_point_wrench(int joint,
                                const Matrix4d& g_offset,
                                const Vector6d& wrench,
                                bool is_local_wrench)
    {
        if(joint < 0 || joint >= n_joints)
            throw std::out_of_range("Linkage::add_point_wrench joint is out of range.");

        point_wrenches.emplace_back(joint, g_offset, wrench, is_local_wrench);
        n_point_wrenches = static_cast<int>(point_wrenches.size());
        has_point_wrench = (n_point_wrenches > 0);
        return n_point_wrenches - 1;
    }

    // Straight-line cables: validation and the region/station layout are in
    // robot/StraightActuator.cpp; the linkage stores the result.
    int Linkage::add_straight_actuator(int rod, const vector<RoutingPoint>& points, int input_index)
    {
        return append_straight_actuator(
            straight_routing_on_rod(*this, rod, points, "Linkage::add_straight_actuator: "), input_index);
    }

    int Linkage::add_straight_actuator(const vector<RoutingPoint>& points, int input_index)
    {
        return append_straight_actuator(straight_routing(*this, points, "Linkage::add_straight_actuator: "), input_index);
    }

    int Linkage::add_passive_straight_actuator(const vector<RoutingPoint>& points)
    {
        append_straight_actuator(straight_routing(*this, points, "Linkage::add_passive_straight_actuator: "), -1,
                               /*has_input=*/false);
        return num_straight_actuators() - 1;
    }

    void Linkage::set_straight_actuator_elasticity(int a, double stiffness, double rest_length)
    {
        if (a < 0 || a >= num_straight_actuators())
            throw std::out_of_range("Linkage::set_straight_actuator_elasticity: actuator " + std::to_string(a) + " is out of range.");
        if (!(std::isfinite(stiffness) && stiffness >= 0.0) || !(std::isfinite(rest_length) && rest_length > 0.0))
            throw std::invalid_argument("Linkage::set_straight_actuator_elasticity: needs stiffness >= 0 and rest_length > 0.");
        straight_actuators[a].stiffness = stiffness;
        straight_actuators[a].rest_length = rest_length;
    }

    int Linkage::append_straight_actuator(StraightActuator&& sa, int input_index, bool has_input)
    {
        if (!has_input)
            sa.input_index = -1;
        else if (input_index < 0)
            sa.input_index = new_actuator_index();
        else
        {
            sa.input_index = input_index;
            n_act = std::max(n_act, input_index + 1);
        }
        sa.point_offset = n_routing_points;
        sa.segment_offset = n_routing_segments;
        n_routing_points += static_cast<int>(sa.points.size());
        n_routing_segments += static_cast<int>(sa.points.size()) - 1;
        straight_actuators.push_back(std::move(sa));
        if (has_input) is_actuated = true;
        try
        {
            rebuild_routing_stations();
        }
        catch (...)
        {
            const StraightActuator& last = straight_actuators.back();
            n_routing_points -= static_cast<int>(last.points.size());
            n_routing_segments -= static_cast<int>(last.points.size()) - 1;
            straight_actuators.pop_back();
            rebuild_routing_stations();
            throw;
        }
        rebuild_dof_partition();
        return straight_actuators.back().input_index;
    }

    void Linkage::rebuild_routing_stations()
    {
        routing_stations.clear();
        n_cable_wrenches = 0;
        if (n_joints > n_tree_joints) // drop the previous frame joints
        {
            joints.erase(joints.begin() + n_tree_joints, joints.end());
            n_joints = n_tree_joints;
        }
        frame_joints.clear();
        if (straight_actuators.empty() || n_joints == 0 || static_cast<int>(rod_first_joint.size()) != n_rods)
            return; // the joints don't exist yet: precompute_joints builds them

        // One station per frame, shared by every cable through it.
        for (size_t a = 0; a < straight_actuators.size(); ++a)
        {
            StraightActuator& sa = straight_actuators[a];
            sa.stations.clear();
            for (const RoutingPoint& p : sa.points)
            {
                const Attachment f = attachment_at(p.rod, p.X);
                int found = -1;
                for (size_t s = 0; s < routing_stations.size() && found < 0; ++s)
                {
                    const RoutingStation& o = routing_stations[s];
                    if (o.joint == f.joint && o.offset.isApprox(f.offset, 1e-12))
                        found = static_cast<int>(s);
                }
                if (found < 0)
                {
                    RoutingStation st;
                    st.frame = f.frame;
                    st.joint = f.joint;
                    st.has_offset = f.has_offset;
                    st.offset = f.offset;
                    st.Adoffinv = f.Adoffinv;
                    st.slot = st.joint >= 0 ? n_cable_wrenches++ : -1; // a fixed station takes no wrench
                    found = static_cast<int>(routing_stations.size());
                    routing_stations.push_back(st);
                }
                sa.stations.push_back(found);
            }
            plan_straight_sweep(*this, sa, static_cast<int>(a));
        }
    }

    Linkage::Attachment Linkage::attachment_at(int rod, double X)
    {
        constexpr double TOL = 1e-12;
        Attachment f;
        if (rod < 0) return f; // the ground
        const Rod& r = rods[rod].rod;
        const int j0 = rod_first_joint[rod];
        int k = 0;
        double Xn = 0.0; // normalized position
        if (r.is_rigid_joint)
        {
            Xn = X < 0.5 ? 0.0 : 1.0;
            k = Xn < 0.5 ? 0 : 1;
        }
        else
        {
            Xn = std::clamp(X / r.length(), 0.0, 1.0);
            const VectorXd& Xs = r.integration_points();
            while (k + 1 < Xs.size() && Xs(k + 1) <= Xn + TOL) ++k;
            f.frame = std::abs(Xn - Xs(k)) > TOL;
        }

        // The joint it hangs off: the rod's parent (through the rod's base
        // offset) at k = 0, else the rod's joint ending at Xs[k].
        const int parent = (k == 0) ? joints[j0].parent_joint : j0 + k - 1;
        const JointNode& first = joints[j0];
        if (!f.frame)
        {
            f.joint = parent;
            if (k == 0 && first.is_offset)
            {
                f.has_offset = true;
                f.offset = first.g_offset;
                f.Adoffinv = first.Adoffinv;
            }
            return f;
        }
        for (const FrameJointAt& o : frame_joints) // already added here
            if (o.rod == rod && o.integration_point == k && std::abs(o.X - Xn) <= TOL)
            {
                f.joint = o.joint;
                return f;
            }
        f.joint = add_rod_frame(rod, k, Xn, parent, k == 0 ? first.g_offset : Matrix4d::Identity());
        frame_joints.push_back({rod, k, Xn, f.joint});
        return f;
    }

    int Linkage::add_rod_frame(int rod, int k, double X, int parent, const Matrix4d& offset)
    {
        const Rod& r = rods[rod].rod;
        const double X0 = r.integration_points()(k);
        const int j = add_joint(r.segment_joint(X0, std::max(X, X0 + 1e-12), zanna_order), rod, parent, offset,
                               Matrix6d::Zero(), rods[rod].q_start);
        joints[j].is_frame = true;
        return j;
    }

    int Linkage::add_joint(const Joint& joint,
                          int source_rod,
                          int parent_joint,
                          const Matrix4d& g_offset,
                          const Matrix6d& M,
                          int q_start)
    {
        joints.emplace_back(joint, source_rod, parent_joint, g_offset, M, q_start);
        JointNode& added = joints.back();
        added.col_end = added.q_start + added.n_dof;
        if (parent_joint != NO_PARENT)
            added.col_end = std::max(added.col_end, joints[parent_joint].col_end);
        n_joints = static_cast<int>(joints.size());
        return n_joints - 1;
    }

    void Linkage::update_gravity_twist()
    {
        gravity_twist_.setZero();
        gravity_twist_.tail<3>() = gravity_vector;
    }

    void Linkage::validate_parent_index(int parent_rod, int n_rods_total)
    {
        if(parent_rod != NO_PARENT && (parent_rod < 0 || parent_rod >= n_rods_total))
            throw std::out_of_range("Linkage parent_rod is out of range.");
    }

    Matrix6d Linkage::rigid_link_joint_inertia(const Link& child_link)
    {
        const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(child_link.g_inertia));
        return co_Adjoint_SE3(child_link.g_inertia) * child_link.M * Adginv;
    }

    Matrix6d Linkage::children_tip_inertia(int rod_index) const
    {
        Matrix6d M = Matrix6d::Zero();

        for (int idx : rods[rod_index].child_links)
        {
            if (!links[link_index[idx]].is_soft)
            {
                M += rigid_link_joint_inertia(links[link_index[idx]]);
                continue;
            }

            // Soft -- computed from its own embodying Rod.
            // Mbar[0]*Ws[0] lives in that Rod's local X=0
            // frame; g_offset is the transform from this joint's frame
            // into that frame. Summed, not just the first -- any number of
            // rods can share the same parent_rod (branching).
            const RodNode& child = rods[link_instance_embodied_by[idx]];
            const Matrix6d Mbar0Ws0 = child.rod.Mbar()[0] * child.rod.integration_weights()[0];
            const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(child.g_offset));
            M += co_Adjoint_SE3(child.g_offset) * Mbar0Ws0 * Adginv;
        }

        return M;
    }

}
