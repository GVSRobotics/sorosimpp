#include "sorosimpp/robot/LinkageData.hpp"
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void LinkageData::RodData::resize(const Linkage::RodNode& rod_node)
    {
        B.setZero(rod_node.n_dof, rod_node.n_act);
        tau_act.setZero(rod_node.n_dof);
        dtau_act_dq.setZero(rod_node.n_dof, rod_node.n_dof);
        q_local.setZero(rod_node.n_dof);
        u_local.setZero(rod_node.n_act);
        routed_actuator_lengths.setZero(rod_node.n_act);
        routed_actuator_lengths_valid = false;
        Phi_a.resize(6, rod_node.n_act);
        actuation_scratch.resize(6, rod_node.n_dof);
        PHI_A.resize(rod_node.n_act);
    }

    void LinkageData::RodData::clear()
    {
        B.resize(0, 0);
        tau_act.resize(0);
        dtau_act_dq.resize(0, 0);
        q_local.resize(0);
        u_local.resize(0);
        routed_actuator_lengths.resize(0);
        routed_actuator_lengths_valid = false;
        Phi_a.resize(0, 0);
        actuation_scratch.resize(0, 0);
        PHI_A.clear();
    }

    void LinkageData::LocalKinematics::resize(int joint_ndof)
    {
        Z.resize(6, joint_ndof);
        Zd.resize(6, joint_ndof);
        Zdd.resize(6, joint_ndof);
        S.resize(6, joint_ndof);
        Sd.resize(6, joint_ndof);
        deta_dq.resize(6, joint_ndof);
        detad_dq.resize(6, joint_ndof);
        R_local.resize(6, joint_ndof);
        A_local.resize(6, joint_ndof);
        q_local.resize(joint_ndof);
        qd_local.resize(joint_ndof);
        qdd_local.resize(joint_ndof);
        set_zero();
    }

    void LinkageData::LocalKinematics::set_zero()
    {
        g.setIdentity();
        Adginv.setIdentity();
        eta.setZero();
        etad.setZero();
        Z.setZero();
        Zd.setZero();
        Zdd.setZero();
        S.setZero();
        Sd.setZero();
        deta_dq.setZero();
        detad_dq.setZero();
        R_local.setZero();
        A_local.setZero();
        q_local.setZero();
        qd_local.setZero();
        qdd_local.setZero();
        Omega.setZero();
        T.setZero();
        for(Matrix6d& ad : ad_power)
            ad.setZero();
        f.setZero();
        theta = 0.0;
        T_theta_coeff.setZero();
    }

    void LinkageData::LocalKinematics::clear()
    {
        g.setIdentity();
        Adginv.setIdentity();
        eta.setZero();
        etad.setZero();
        Z.resize(0, 0);
        Zd.resize(0, 0);
        Zdd.resize(0, 0);
        S.resize(0, 0);
        Sd.resize(0, 0);
        deta_dq.resize(0, 0);
        detad_dq.resize(0, 0);
        R_local.resize(0, 0);
        A_local.resize(0, 0);
        q_local.resize(0);
        qd_local.resize(0);
        qdd_local.resize(0);
        Omega.setZero();
        T.setZero();
        for(Matrix6d& ad : ad_power)
            ad.setZero();
        f.setZero();
        theta = 0.0;
        T_theta_coeff.setZero();
    }

    void LinkageData::GlobalKinematics::resize(int total_ndof)
    {
        J.resize(6, total_ndof);
        Jdot.resize(6, total_ndof);
        R.resize(6, total_ndof);
        A.resize(6, total_ndof);
        Y.resize(6, total_ndof);
        scratch.resize(6, total_ndof);
        set_zero();
    }

    void LinkageData::GlobalKinematics::set_zero()
    {
        g.setIdentity();
        eta.setZero();
        etad.setZero();
        J.setZero();
        Jdot.setZero();
        R.setZero();
        A.setZero();
        Y.setZero();
        scratch.setZero();
    }

    void LinkageData::GlobalKinematics::clear()
    {
        g.setIdentity();
        eta.setZero();
        etad.setZero();
        J.resize(0, 0);
        Jdot.resize(0, 0);
        R.resize(0, 0);
        A.resize(0, 0);
        Y.resize(0, 0);
        scratch.resize(0, 0);
    }

    void LinkageData::BackwardPass::resize(int total_ndof, int joint_ndof)
    {
        dF_C_dq.resize(6, total_ndof);
        dF_C_dqd.resize(6, total_ndof);
        dF_C_dqdd.resize(6, total_ndof);
        dSTFC_dq.resize(joint_ndof, joint_ndof);
        scratch.resize(6, total_ndof);
        set_zero();
    }

    void LinkageData::BackwardPass::set_zero()
    {
        F_C.setZero();
        dF_C_dq.setZero();
        dF_C_dqd.setZero();
        dF_C_dqdd.setZero();
        dSTFC_dq.setZero();
        scratch.setZero();
    }

    void LinkageData::BackwardPass::clear()
    {
        F_C.setZero();
        dF_C_dq.resize(6, 0);
        dF_C_dqd.resize(6, 0);
        dF_C_dqdd.resize(6, 0);
        dSTFC_dq.resize(0, 0);
        scratch.resize(6, 0);
    }

    void LinkageData::JointData::resize(const Linkage::JointNode& joint_node, int total_ndof)
    {
        local.resize(joint_node.n_dof);
        global.resize(total_ndof);
        backward.resize(total_ndof, joint_node.n_dof);
    }

    void LinkageData::JointData::clear()
    {
        local.clear();
        global.clear();
        backward.clear();
    }


    void GeneralizedData::resize(int total_ndof, int total_nact, int total_nlambda)
    {
        q.setZero(total_ndof);
        qd.setZero(total_ndof);
        qdd.setZero(total_ndof);
        u.setZero(total_nact);
        lambda.setZero(total_nlambda);

        M.setZero(total_ndof, total_ndof);
        F.setZero(total_ndof);
        ID.setZero(total_ndof);

        tau_a.setZero(total_ndof);
        tau.setZero(total_ndof);
        B.setZero(total_ndof, total_nact);

        constraint_residual.setZero(total_nlambda);
        constraint_jacobian.setZero(total_nlambda, total_ndof);
        d_constraint_residual_dq.setZero(total_nlambda, total_ndof);
        d_constraint_residual_dqd.setZero(total_nlambda, total_ndof);

        dID_dq.setZero(total_ndof, total_ndof);
        dID_dqd.setZero(total_ndof, total_ndof);
        dID_dqdd.setZero(total_ndof, total_ndof);
        dFD_dq.setZero(total_ndof, total_ndof);
        dFD_dqd.setZero(total_ndof, total_ndof);
        dFD_du.setZero(total_ndof, total_nact);

        dtau_a_dq.setZero(total_ndof, total_ndof);
        dtau_dq.setZero(total_ndof, total_ndof);
    }

    void GeneralizedData::clear()
    {
        q.resize(0);
        qd.resize(0);
        qdd.resize(0);
        u.resize(0);
        lambda.resize(0);
        point_wrench_values.resize(0);

        M.resize(0, 0);
        F.resize(0);
        ID.resize(0);

        tau_a.resize(0);
        tau.resize(0);
        B.resize(0, 0);

        constraint_residual.resize(0);
        constraint_jacobian.resize(0, 0);
        d_constraint_residual_dq.resize(0, 0);
        d_constraint_residual_dqd.resize(0, 0);

        dID_dq.resize(0, 0);
        dID_dqd.resize(0, 0);
        dID_dqdd.resize(0, 0);
        dFD_dq.resize(0, 0);
        dFD_dqd.resize(0, 0);
        dFD_du.resize(0, 0);

        dtau_a_dq.resize(0, 0);
        dtau_dq.resize(0, 0);
    }

    void LinkageData::LoopClosureData::resize(int total_ndof)
    {
        J_A_cl.resize(6, total_ndof);
        J_rel.resize(6, total_ndof);
        de_dqd.resize(6, total_ndof);
        de_dq.resize(6, total_ndof);
        dOmega_AB_dq.resize(6, total_ndof);
        set_zero();
    }

    void LinkageData::LoopClosureData::set_zero()
    {
        J_A_cl.setZero();
        J_rel.setZero();
        de_dqd.setZero();
        de_dq.setZero();
        dOmega_AB_dq.setZero();
    }

    void LinkageData::LoopClosureData::clear()
    {
        J_A_cl.resize(6, 0);
        J_rel.resize(6, 0);
        de_dqd.resize(6, 0);
        de_dq.resize(6, 0);
        dOmega_AB_dq.resize(6, 0);
    }

    LinkageData::LinkageData(const Linkage& linkage)
    {
        resize(linkage);
    }

    void LinkageData::resize(const Linkage& linkage)
    {
        GeneralizedData::resize(linkage.dof(), linkage.num_actuators(), linkage.num_closure_rows());
        actuator_lengths.setZero(linkage.num_actuators());
        actuator_reference_lengths.setZero(linkage.num_actuators());
        actuator_displacement_command.setZero(linkage.num_actuators());
        actuator_length_command.setZero(linkage.num_actuators());
        actuator_reference_lengths_valid = false;
        joint_limit_force.setZero(linkage.num_joint_limits());
        loop_closure.resize(linkage.dof());

        rods.resize(linkage.rods.size());
        for(size_t i = 0; i < rods.size(); ++i)
            rods[i].resize(linkage.rods[i]);

        joints.resize(linkage.joints.size());
        for(size_t i = 0; i < joints.size(); ++i)
            joints[i].resize(linkage.joints[i], linkage.dof());

        resize_applied_wrenches(linkage);
        straight.resize(linkage);

        point_wrench_values.resize(6 * linkage.num_point_wrenches());
        for (int i = 0; i < linkage.num_point_wrenches(); ++i)
            point_wrench_values.segment<6>(6 * i) = linkage.point_wrenches[i].wrench;
    }

    void LinkageData::StraightActuationData::resize(const Linkage& linkage)
    {
        const int n = linkage.dof();
        const bool any = !linkage.straight_actuators.empty();
        stations.resize(linkage.routing_stations.size());
        for (Station& st : stations)
        {
            st.R.setIdentity();
            st.p.setZero();
            st.J.setZero(6, n);
            st.W.setZero();
            st.dW.setZero(6, n);
        }
        r.assign(static_cast<size_t>(linkage.num_routing_points()), Vector3d::Zero());
        Jr.assign(static_cast<size_t>(linkage.num_routing_points()), Matrix3Xd::Zero(3, n));
        e.assign(static_cast<size_t>(linkage.num_routing_segments()), Vector3d::Zero());
        len.assign(static_cast<size_t>(linkage.num_routing_segments()), 0.0);
        de.assign(static_cast<size_t>(linkage.num_routing_segments()), Matrix3Xd::Zero(3, n));
        length.setZero(linkage.num_straight_actuators());
        geometry_stamp = UINT64_MAX;
        force.setZero(linkage.num_straight_actuators());
        col.clear();
        for (const auto& sa : linkage.straight_actuators)
            col.push_back(VectorXd::Zero(sa.m));
        C.assign(any ? static_cast<size_t>(linkage.num_joints()) : 0, Vector6d::Zero());
        b.setZero(any ? n : 0);
        dforce.setZero(any ? n : 0);
        dF.setZero(3, any ? n : 0);
        tmp3.setZero(3, any ? n : 0);
    }

    void LinkageData::StraightActuationData::clear()
    {
        stations.clear();
        r.clear();
        Jr.clear();
        e.clear();
        len.clear();
        de.clear();
        length.resize(0);
        geometry_stamp = UINT64_MAX;
        force.resize(0);
        col.clear();
        C.clear();
        b.resize(0);
        dforce.resize(0);
        dF.resize(3, 0);
        tmp3.resize(3, 0);
    }

    void LinkageData::resize_applied_wrenches(const Linkage& linkage)
    {
        const int total_ndof = linkage.dof();
        const int n = 2 * linkage.num_loop_closures() + linkage.num_point_wrenches() + linkage.num_cable_wrenches() + 1;
        if (static_cast<int>(applied_wrenches.size()) != n
            || (n > 0 && applied_wrenches[0].dF_dq.cols() != total_ndof))
        {
            applied_wrenches.resize(static_cast<size_t>(n));
            for (AppliedWrench& w : applied_wrenches)
            {
                w.F.setZero();
                w.dF_dq.setZero(6, total_ndof); // stays zero for closure A ends (q-independent)
                w.pending = w.has_jacobian = false;
            }
        }
        int i = 0;
        for (const auto& pw : linkage.point_wrenches)
            applied_wrenches[i++].joint = pw.joint;
        for (const auto& lc : linkage.loop_closures)
        {
            applied_wrenches[i++].joint = lc.joint_A;
            applied_wrenches[i++].joint = lc.joint_B;
        }
        for (const auto& st : linkage.routing_stations) // straight-cable stations
            if (st.slot >= 0)
                applied_wrenches[static_cast<size_t>(i + st.slot)].joint = st.joint;
        external_wrench.active = false; // its joint is set by set_external_wrench
    }

    void LinkageData::set_external_wrench(const Linkage& linkage, int joint, const Matrix4d& g_offset,
                                        const Vector6d& wrench)
    {
        check_applied_wrenches(linkage);
        if (joint < 0 || joint >= linkage.num_joints())
            throw std::invalid_argument("LinkageData::set_external_wrench: joint out of range");
        external_wrench.g_offset = g_offset;
        external_wrench.Ad_offset_inv = Adjoint_SE3(inverse_SE3(g_offset));
        external_wrench.wrench = wrench;
        external_wrench.active = true;
        applied_wrenches.back().joint = joint;
    }

    void LinkageData::check_applied_wrenches(const Linkage& linkage) const
    {
        if (static_cast<int>(applied_wrenches.size())
            != 2 * linkage.num_loop_closures() + linkage.num_point_wrenches() + linkage.num_cable_wrenches() + 1)
            throw std::invalid_argument("LinkageData not sized for the model's loop closures / point "
                                        "wrenches / straight cables -- call LinkageData::resize(model)");
    }

    void LinkageData::add_applied_wrenches(bool jacobians)
    {
        for (AppliedWrench& w : applied_wrenches)
        {
            if (!w.pending) continue;
            if (jacobians && !w.has_jacobian)
                throw std::logic_error("Backward pass: an applied wrench was filled without its Jacobian");
            BackwardPass& b = joints[w.joint].backward;
            b.F_C += w.F;
            if (jacobians)
                b.dF_C_dq += w.dF_dq;
            w.pending = false;
        }
    }

    void LinkageData::clear()
    {
        actuator_lengths.resize(0);
        actuator_reference_lengths.resize(0);
        actuator_displacement_command.resize(0);
        actuator_length_command.resize(0);
        actuator_reference_lengths_valid = false;
        joint_limit_force.resize(0);
        GeneralizedData::clear();
        loop_closure.clear();
        rods.clear();
        joints.clear();
        applied_wrenches.clear();
        external_wrench = ExternalWrench();
        straight.clear();
    }
}
