#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"

#include "HydrodynamicsInternal.hpp"

#include <stdexcept>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        void validate_sized(const Linkage& model, const LinkageData& data, const char* caller)
        {
            if (data.q.size() != model.dof() ||
                data.qd.size() != model.dof() ||
                data.qdd.size() != model.dof())
                throw std::invalid_argument(std::string(caller) + ": data is not sized for model -- "
                                            "call LinkageData::resize(model) (or construct with it) first.");
        }

        // Gravity twist in a body's frame: Ad(g^-1) [0; g_lin] = [0; R' g_lin]
        // (the gravity twist has no angular part), so only the rotation is needed.
        Vector6d local_gravity(const Matrix4d& g, const Vector6d& gravity_twist)
        {
            Vector6d G;
            G.head<3>().setZero();
            G.tail<3>().noalias() = g.topLeftCorner<3, 3>().transpose()*gravity_twist.tail<3>();
            return G;
        }

        // The joint body's own wrench: inertia + Coriolis - gravity.
        Vector6d body_wrench(const Matrix6d& M, const Matrix6d& structural_mass, const Vector6d& etad,
                             const Vector6d& Meta, const Matrix6d& coadj_eta, const Matrix4d& g,
                             const Vector6d& gravity_twist)
        {
            Vector6d F = M*etad;
            F.noalias() += coadj_eta*Meta;
            F.noalias() -= structural_mass * local_gravity(g, gravity_twist);
            return F;
        }

        void reset_ID(LinkageData& data)
        {
            data.ID.setZero();
            for (auto& joint_data : data.joints)
                joint_data.backward.F_C.setZero();
        }

        void accumulate_ID_projection(const Linkage::JointNode& node,
                                    const LinkageData::LocalKinematics& local,
                                    const Vector6d& F_base,
                                    GeneralizedData& gen)
        {
            gen.ID.segment(node.q_start, node.n_dof).noalias() += local.S.transpose()*F_base;
        }

        void to_parent_ID(const Linkage::JointNode& node,
                                 const Vector6d& F_base,
                                 LinkageData::BackwardPass& parent_backward)
        {
            parent_backward.F_C.noalias() += node.Adoffinv.transpose()*F_base;
        }

        // A frame joint (massless, no children): only its applied wrenches,
        // carried to its base and projected.
        void frame_joint(const Linkage::JointNode& node,
                        const LinkageData::LocalKinematics& local,
                        LinkageData::BackwardPass& backward,
                        GeneralizedData& gen)
        {
            backward.F_C = local.Adginv.transpose()*backward.F_C;
            accumulate_ID_projection(node, local, backward.F_C, gen);
        }

        // Same with dF_C/dq (Jacobian tiers): the own-columns correction and
        // the d(S^T F_C)/dq block, as for any joint; no dqd/dqdd terms.
        void frame_jacobian_joint(const Linkage::JointNode& node,
                                const LinkageData::LocalKinematics& local,
                                LinkageData::BackwardPass& backward,
                                GeneralizedData& gen,
                                int n_dof)
        {
            const Matrix6d co_adg = local.Adginv.transpose();
            backward.F_C = co_adg*backward.F_C;
            backward.scratch.noalias() = co_adg*backward.dF_C_dq; backward.dF_C_dq.swap(backward.scratch);
            backward.dF_C_dq.block(0, node.q_start, 6, node.n_dof).noalias() +=
                coadjointbar_se3(backward.F_C)*local.S;
            const bool euclidean = node.joint.is_euclidean_;
            if (!euclidean)
                node.joint.generalized_force_jacobian(backward.F_C, local.Omega, local.T, local.ad_power,
                                                    local.f, local.theta, local.T_theta_coeff,
                                                    local.Z, backward.dSTFC_dq, backward.scratch);
            gen.ID.segment(node.q_start, node.n_dof).noalias() += local.S.transpose()*backward.F_C;
            gen.dID_dq.block(node.q_start, 0, node.n_dof, n_dof).noalias() += local.S.transpose()*backward.dF_C_dq;
            if (!euclidean)
                gen.dID_dq.block(node.q_start, node.q_start, node.n_dof, node.n_dof).noalias() += backward.dSTFC_dq;
        }

        void to_parent_frame_jacobian(const Linkage::JointNode& node,
                                   const LinkageData::BackwardPass& backward,
                                   LinkageData::BackwardPass& parent_backward)
        {
            const Matrix6d co_adoff = node.Adoffinv.transpose();
            parent_backward.F_C.noalias() += co_adoff*backward.F_C;
            parent_backward.dF_C_dq.noalias() += co_adoff*backward.dF_C_dq;
        }

        void id_joint(const Linkage::JointNode& node,
                               const LinkageData::LocalKinematics& local,
                               const LinkageData::GlobalKinematics& global,
                               const Vector6d& gravity_twist,
                               LinkageData::BackwardPass& backward,
                               GeneralizedData& gen)
        {
            const Matrix6d inertia = node.M + node.added_mass;
            const Vector6d Meta = inertia * global.eta;
            const Matrix6d coadj_eta = coadjoint_se3(global.eta);
            const Vector6d G_local = local_gravity(global.g, gravity_twist);
            Vector6d F_k =
                body_wrench(inertia, node.M, global.etad, Meta, coadj_eta, global.g, gravity_twist);
            F_k += fluid_load(node, global.eta, G_local);
            // backward.F_C already holds the children's wrenches and this joint's applied wrenches (add_applied_wrenches).
            const Vector6d F_C = F_k + backward.F_C;
            backward.F_C.noalias() = local.Adginv.transpose()*F_C;
            accumulate_ID_projection(node, local, backward.F_C, gen);
        }

        // ===== inverse_dynamics_backward_jacobian: dF_C/dq,dqd,dqdd recursion =====
        //
        // Recurses the composite wrench's own Jacobians dF_C/dq, dF_C/dqd,
        // dF_C/dqdd directly the same way F_C itself is recursed 

        void reset_ID_jacobians(LinkageData& data)
        {
            data.ID.setZero();
            data.dID_dq.setZero();
            data.dID_dqd.setZero();
            data.dID_dqdd.setZero();

            for (auto& joint_data : data.joints)
            {
                LinkageData::BackwardPass& backward = joint_data.backward;
                backward.F_C.setZero();
                backward.dF_C_dq.setZero();
                backward.dF_C_dqd.setZero();
                backward.dF_C_dqdd.setZero();
                backward.dSTFC_dq.setZero();
            }
        }

        void id_jacobian_joint(const Linkage::JointNode& node,
                                       const LinkageData::LocalKinematics& local,
                                       const LinkageData::GlobalKinematics& global,
                                       const Vector6d& gravity_twist,
                                       LinkageData::BackwardPass& backward,
                                       GeneralizedData& gen,
                                       int n_dof)
        {
            const Matrix6d inertia = node.M + node.added_mass;
            const Vector6d Meta = inertia * global.eta;
            const Matrix6d coadj_eta = coadjoint_se3(global.eta);
            const Vector6d G_local = local_gravity(global.g, gravity_twist);
            Vector6d F_k =
                body_wrench(inertia, node.M, global.etad, Meta, coadj_eta, global.g, gravity_twist);
            F_k += fluid_load(node, global.eta, G_local);

            const Matrix6d N = coadj_eta * inertia + coadjointbar_se3(Meta);

            const Vector6d G = local_gravity(global.g, gravity_twist); //local gravity twist
            const Matrix6d MAdG = node.M*adjoint_se3(G);

            // Own-joint contribution to d(F_k)/d(q, qd, qdd), still at this
            // joint's own tip (X=1); added on top of whatever children
            // already pushed in there via to_parent_jacobian.
            backward.dF_C_dq.noalias() += inertia * global.A; // d(etad)/dq = A
            backward.dF_C_dq.noalias()  += N*global.R;        // d(eta)/dq = R
            backward.dF_C_dq.noalias()  -= MAdG*global.J;    // gravity's own g(q)-dependence

            backward.dF_C_dqd.noalias() += inertia * global.Y; // d(etad)/dqd = Y
            backward.dF_C_dqd.noalias() += N*global.J;        // d(eta)/dqd = J

            backward.dF_C_dqdd.noalias() += (node.M + node.added_mass) * global.J; // d(etad)/dqdd = J

            Matrix6d fluid_velocity, fluid_gravity;
            fluid_load(node, global.eta, G_local, &fluid_velocity, &fluid_gravity);
            backward.dF_C_dq.noalias() += fluid_velocity * global.R;
            const Matrix6d fluid_pose = fluid_gravity * adjoint_se3(G_local);
            backward.dF_C_dq.noalias() += fluid_pose * global.J;
            backward.dF_C_dqd.noalias() += fluid_velocity * global.J;

            // Own F_k, still tip frame. backward.F_C/dF_C_dq already hold the
            // children's wrenches and this joint's applied wrenches (add_applied_wrenches).
            backward.F_C.noalias() += F_k;

            // Transform this joint's own composite wrench and its
            // Jacobians from tip (X=1) to base (X=0).
            const Matrix6d co_adg = local.Adginv.transpose();
            backward.F_C = co_adg*backward.F_C;
            backward.scratch.noalias() = co_adg*backward.dF_C_dq;   backward.dF_C_dq.swap(backward.scratch);
            backward.scratch.noalias() = co_adg*backward.dF_C_dqd;  backward.dF_C_dqd.swap(backward.scratch);
            backward.scratch.noalias() = co_adg*backward.dF_C_dqdd; backward.dF_C_dqdd.swap(backward.scratch);

            // Own-columns correction from differentiating the transform
            // g_alpha(q_alpha) itself.
            backward.dF_C_dq.block(0, node.q_start, 6, node.n_dof).noalias() +=
                coadjointbar_se3(backward.F_C)*local.S;

            // Own-joint block of d(S^T F_C)/dq -- differentiating S_alpha itself.
            // Zero for a Euclidean joint (S = Phi, constant).
            const bool euclidean = node.joint.is_euclidean_;
            if (!euclidean)
                node.joint.generalized_force_jacobian(backward.F_C, local.Omega, local.T, local.ad_power,
                                                    local.f, local.theta, local.T_theta_coeff,
                                                    local.Z, backward.dSTFC_dq, backward.scratch);

            gen.ID.segment(node.q_start, node.n_dof).noalias() += local.S.transpose()*backward.F_C;

            auto dID_dq   = gen.dID_dq.block(node.q_start, 0, node.n_dof, n_dof);
            auto dID_dqd  = gen.dID_dqd.block(node.q_start, 0, node.n_dof, n_dof);
            auto dID_dqdd = gen.dID_dqdd.block(node.q_start, 0, node.n_dof, n_dof);

            dID_dq.noalias() += local.S.transpose()*backward.dF_C_dq;
            if (!euclidean)
                gen.dID_dq.block(node.q_start, node.q_start, node.n_dof, node.n_dof).noalias() += backward.dSTFC_dq;
            dID_dqd.noalias()  += local.S.transpose()*backward.dF_C_dqd;
            dID_dqdd.noalias() += local.S.transpose()*backward.dF_C_dqdd;
        }

        void to_parent_jacobian(const Linkage::JointNode& node,
                                        const LinkageData::BackwardPass& backward,
                                        LinkageData::BackwardPass& parent_backward)
        {
            const Matrix6d co_adoff = node.Adoffinv.transpose();
            parent_backward.F_C.noalias() += co_adoff*backward.F_C;
            parent_backward.dF_C_dq.noalias()   += co_adoff*backward.dF_C_dq;
            parent_backward.dF_C_dqd.noalias()  += co_adoff*backward.dF_C_dqd;
            parent_backward.dF_C_dqdd.noalias() += co_adoff*backward.dF_C_dqdd;
        }

        // ===== inverse_dynamics_backward_mass: ID + dF_C/dqdd only (== M) =====
        //
        // Same recursion shape as id_jacobian_joint, but drops
        // dF_C_dq/dqd and the dSTFC_dq (Joint::generalized_force_jacobian) call
        // entirely -- neither contributes to dID_dqdd. Requires global.J
        // (from inverse_dynamics_forward_mass), not R/A/Y.

        void reset_ID_mass(const Linkage& model, LinkageData& data)
        {
            data.ID.setZero();
            data.dID_dqdd.setZero();

            for (int j = 0; j < model.num_joints(); ++j)
            {
                LinkageData::BackwardPass& backward = data.joints[j].backward;
                backward.F_C.setZero();
                backward.dF_C_dqdd.leftCols(model.joints[j].col_end).setZero();
            }
        }

        // The recursion fills each joint's rows on [0, col_end): every lower-triangle
        // entry plus some upper ones. M is symmetric: copy the lower triangle up.
        void mirror_mass_lower(GeneralizedData& gen)
        {
            gen.dID_dqdd.triangularView<StrictlyUpper>() = gen.dID_dqdd.transpose();
            gen.M = gen.dID_dqdd;
        }

        void id_mass_joint(const Linkage::JointNode& node,
                                       const LinkageData::LocalKinematics& local,
                                       const LinkageData::GlobalKinematics& global,
                                       const Vector6d& gravity_twist,
                                       LinkageData::BackwardPass& backward,
                                       GeneralizedData& gen)
        {
            const Matrix6d inertia = node.M + node.added_mass;
            const Vector6d Meta = inertia * global.eta;
            const Matrix6d coadj_eta = coadjoint_se3(global.eta);
            const Vector6d G_local = local_gravity(global.g, gravity_twist);
            Vector6d F_k =
                body_wrench(inertia, node.M, global.etad, Meta, coadj_eta, global.g, gravity_twist);
            F_k += fluid_load(node, global.eta, G_local);

            // dF_C/dqdd on [0, col_end) only: covers M's lower triangle (mirrored after)
            const int c = node.col_end;
            auto dF = backward.dF_C_dqdd.leftCols(c);
            auto scratch = backward.scratch.leftCols(c);
            dF.noalias() += (node.M + node.added_mass) * global.J.leftCols(c); // d(etad)/dqdd = J
            // backward.F_C already holds the children's wrenches and this joint's applied wrenches
            // (add_applied_wrenches).
            backward.F_C.noalias() += F_k;

            const Matrix6d co_adg = local.Adginv.transpose();
            backward.F_C = co_adg*backward.F_C;
            scratch.noalias() = co_adg*dF;
            dF = scratch;

            gen.ID.segment(node.q_start, node.n_dof).noalias() += local.S.transpose()*backward.F_C;
            gen.dID_dqdd.block(node.q_start, 0, node.n_dof, c).noalias() += local.S.transpose()*dF;
        }

        void to_parent_ID_mass(const Linkage::JointNode& node,
                                           const LinkageData::BackwardPass& backward,
                                           LinkageData::BackwardPass& parent_backward,
                                           int parent_cols)
        {
            const Matrix6d co_adoff = node.Adoffinv.transpose();
            parent_backward.F_C.noalias() += co_adoff*backward.F_C;
            // the parent rows need its own and its ancestors columns only
            parent_backward.dF_C_dqdd.leftCols(parent_cols).noalias() +=
                co_adoff*backward.dF_C_dqdd.leftCols(parent_cols);
        }

        // ===== backward_mass: dID_dqdd (== M) only =====

        void reset_mass(LinkageData& data)
        {
            data.dID_dqdd.setZero();
            for (auto& joint_data : data.joints)
                joint_data.backward.dF_C_dqdd.setZero();
        }

        void mass_joint(const Linkage::JointNode& node,
                                      const LinkageData::LocalKinematics& local,
                                      const LinkageData::GlobalKinematics& global,
                                      LinkageData::BackwardPass& backward,
                                      GeneralizedData& gen)
        {
            const int c = node.col_end; // covers M's lower triangle, mirrored after
            auto dF = backward.dF_C_dqdd.leftCols(c);
            auto scratch = backward.scratch.leftCols(c);
            dF.noalias() += (node.M + node.added_mass) * global.J.leftCols(c); // d(etad)/dqdd = J

            const Matrix6d co_adg = local.Adginv.transpose();
            scratch.noalias() = co_adg*dF;
            dF = scratch;

            gen.dID_dqdd.block(node.q_start, 0, node.n_dof, c).noalias() += local.S.transpose()*dF;
        }

        void to_parent_mass(const Linkage::JointNode& node,
                                   const LinkageData::BackwardPass& backward,
                                   LinkageData::BackwardPass& parent_backward,
                                   int parent_cols)
        {
            parent_backward.dF_C_dqdd.leftCols(parent_cols).noalias() +=
                node.Adoffinv.transpose()*backward.dF_C_dqdd.leftCols(parent_cols);
        }
    }

    void inverse_dynamics_backward(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "inverse_dynamics_backward");
        const int n_joints = model.num_joints();
        const Vector6d& G = model.gravity_twist();

        reset_ID(data);
        data.add_applied_wrenches(false);

        for (int j = n_joints - 1; j >= 0; --j)
        {
            const Linkage::JointNode& node = model.joints[j];
            auto& joint_data = data.joints[j];
            if (node.is_frame)
                frame_joint(node, joint_data.local, joint_data.backward, data);
            else
                id_joint(node, joint_data.local, joint_data.global, G,
                                  joint_data.backward, data);

            if (node.parent_joint != Linkage::NO_PARENT)
                to_parent_ID(node, joint_data.backward.F_C, data.joints[node.parent_joint].backward);
        }
    }

    void inverse_dynamics_backward_jacobian(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "inverse_dynamics_backward_jacobian");
        const int n_joints = model.num_joints();
        const Vector6d& G = model.gravity_twist();

        reset_ID_jacobians(data);
        data.add_applied_wrenches(true);

        for (int j = n_joints - 1; j >= 0; --j)
        {
            const Linkage::JointNode& node = model.joints[j];
            auto& joint_data = data.joints[j];
            if (node.is_frame)
            {
                frame_jacobian_joint(node, joint_data.local, joint_data.backward, data, model.dof());
                if (node.parent_joint != Linkage::NO_PARENT)
                    to_parent_frame_jacobian(node, joint_data.backward, data.joints[node.parent_joint].backward);
                continue;
            }
            id_jacobian_joint(node, joint_data.local, joint_data.global, G,
                                      joint_data.backward, data, model.dof());

            if (node.parent_joint != Linkage::NO_PARENT)
                to_parent_jacobian(node, joint_data.backward, data.joints[node.parent_joint].backward);
        }

        data.M = data.dID_dqdd;
    }

    void inverse_dynamics_backward_mass(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "inverse_dynamics_backward_mass");
        const int n_joints = model.num_joints();
        const Vector6d& G = model.gravity_twist();

        reset_ID_mass(model, data);
        data.add_applied_wrenches(false);

        for (int j = n_joints - 1; j >= 0; --j)
        {
            const Linkage::JointNode& node = model.joints[j];
            auto& joint_data = data.joints[j];
            if (node.is_frame) // no inertia: no dF_C/dqdd
            {
                frame_joint(node, joint_data.local, joint_data.backward, data);
                if (node.parent_joint != Linkage::NO_PARENT)
                    to_parent_ID(node, joint_data.backward.F_C, data.joints[node.parent_joint].backward);
                continue;
            }
            id_mass_joint(node, joint_data.local, joint_data.global, G,
                                      joint_data.backward, data);

            if (node.parent_joint != Linkage::NO_PARENT)
                to_parent_ID_mass(node, joint_data.backward, data.joints[node.parent_joint].backward,
                               model.joints[node.parent_joint].col_end);
        }

        mirror_mass_lower(data);
    }

    void backward_mass(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "backward_mass");
        const int n_joints = model.num_joints();

        reset_mass(data);

        for (int j = n_joints - 1; j >= 0; --j)
        {
            const Linkage::JointNode& node = model.joints[j];
            if (node.is_frame) continue; // no inertia, nothing to carry
            auto& joint_data = data.joints[j];
            mass_joint(node, joint_data.local, joint_data.global,
                                     joint_data.backward, data);

            if (node.parent_joint != Linkage::NO_PARENT)
                to_parent_mass(node, joint_data.backward, data.joints[node.parent_joint].backward,
                             model.joints[node.parent_joint].col_end);
        }

        mirror_mass_lower(data);
    }

    // ===== Equilibrium (static) tiers: ID(q, 0, 0), loads only =====
    //
    // Same recursion as the ID tiers with qd = qdd = 0: each body's own wrench
    // is just -M*G (gravity in its frame).

    namespace
    {
        void reset_equilibrium(LinkageData& data, bool jacobians)
        {
            data.ID.setZero();
            if (jacobians)
                data.dID_dq.setZero();
            for (auto& joint_data : data.joints)
            {
                joint_data.backward.F_C.setZero();
                if (jacobians)
                    joint_data.backward.dF_C_dq.setZero();
            }
        }

        void equilibrium_joint(const Linkage::JointNode& node,
                                             const LinkageData::LocalKinematics& local,
                                             const LinkageData::GlobalKinematics& global,
                                             const Vector6d& gravity_twist,
                                             LinkageData::BackwardPass& backward,
                                             GeneralizedData& gen)
        {
            const Vector6d G = local_gravity(global.g, gravity_twist); // local gravity twist
            // backward.F_C already holds the children's wrenches and this joint's applied wrenches (add_applied_wrenches).
            backward.F_C.noalias() -= node.M*G;
            backward.F_C += fluid_load(node, Vector6d::Zero(), G);

            backward.F_C = local.Adginv.transpose()*backward.F_C;
            accumulate_ID_projection(node, local, backward.F_C, gen);
        }

        void equilibrium_jacobian_joint(const Linkage::JointNode& node,
                                                     const LinkageData::LocalKinematics& local,
                                                     const LinkageData::GlobalKinematics& global,
                                                     const Vector6d& gravity_twist,
                                                     LinkageData::BackwardPass& backward,
                                                     GeneralizedData& gen,
                                                     int n_dof)
        {
            const Vector6d G = local_gravity(global.g, gravity_twist); // local gravity twist
            const Matrix6d MAdG = node.M*adjoint_se3(G);

            // Own-joint wrench -M*G and its q-dependence through g(q), still at
            // this joint's tip. backward.F_C/dF_C_dq already hold the children's
            // wrenches and this joint's applied wrenches (add_applied_wrenches).
            backward.dF_C_dq.noalias() -= MAdG*global.J;
            Matrix6d fluid_gravity;
            fluid_load(node, Vector6d::Zero(), G, nullptr, &fluid_gravity);
            const Matrix6d fluid_pose = fluid_gravity * adjoint_se3(G);
            backward.dF_C_dq.noalias() += fluid_pose * global.J;
            backward.F_C.noalias() -= node.M*G;
            backward.F_C += fluid_load(node, Vector6d::Zero(), G);

            // Tip (X=1) -> base (X=0).
            const Matrix6d co_adg = local.Adginv.transpose();
            backward.F_C = co_adg*backward.F_C;
            backward.scratch.noalias() = co_adg*backward.dF_C_dq; backward.dF_C_dq.swap(backward.scratch);

            // Own-columns correction from differentiating the transform itself.
            backward.dF_C_dq.block(0, node.q_start, 6, node.n_dof).noalias() +=
                coadjointbar_se3(backward.F_C)*local.S;

            // Own-joint block of d(S^T F_C)/dq. Zero for a Euclidean joint.
            const bool euclidean = node.joint.is_euclidean_;
            if (!euclidean)
                node.joint.generalized_force_jacobian(backward.F_C, local.Omega, local.T, local.ad_power,
                                                    local.f, local.theta, local.T_theta_coeff,
                                                    local.Z, backward.dSTFC_dq, backward.scratch);

            gen.ID.segment(node.q_start, node.n_dof).noalias() += local.S.transpose()*backward.F_C;
            gen.dID_dq.block(node.q_start, 0, node.n_dof, n_dof).noalias() += local.S.transpose()*backward.dF_C_dq;
            if (!euclidean)
                gen.dID_dq.block(node.q_start, node.q_start, node.n_dof, node.n_dof).noalias() += backward.dSTFC_dq;
        }

        void to_parent_equilibrium_jacobian(const Linkage::JointNode& node,
                                                   const LinkageData::BackwardPass& backward,
                                                   LinkageData::BackwardPass& parent_backward)
        {
            const Matrix6d co_adoff = node.Adoffinv.transpose();
            parent_backward.F_C.noalias() += co_adoff*backward.F_C;
            parent_backward.dF_C_dq.noalias() += co_adoff*backward.dF_C_dq;
        }
    }

    void backward_equilibrium(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "backward_equilibrium");
        const Vector6d& G = model.gravity_twist();

        reset_equilibrium(data, /*jacobians=*/false);
        data.add_applied_wrenches(false);

        for (int j = model.num_joints() - 1; j >= 0; --j)
        {
            const Linkage::JointNode& node = model.joints[j];
            auto& joint_data = data.joints[j];
            if (node.is_frame)
                frame_joint(node, joint_data.local, joint_data.backward, data);
            else
                equilibrium_joint(node, joint_data.local, joint_data.global, G,
                                                joint_data.backward, data);

            if (node.parent_joint != Linkage::NO_PARENT)
                to_parent_ID(node, joint_data.backward.F_C, data.joints[node.parent_joint].backward);
        }
    }

    void backward_equilibrium_jacobian(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "backward_equilibrium_jacobian");
        const Vector6d& G = model.gravity_twist();

        reset_equilibrium(data, /*jacobians=*/true);
        data.add_applied_wrenches(true);

        for (int j = model.num_joints() - 1; j >= 0; --j)
        {
            const Linkage::JointNode& node = model.joints[j];
            auto& joint_data = data.joints[j];
            if (node.is_frame)
                frame_jacobian_joint(node, joint_data.local, joint_data.backward, data, model.dof());
            else
                equilibrium_jacobian_joint(node, joint_data.local, joint_data.global, G,
                                                        joint_data.backward, data, model.dof());

            if (node.parent_joint != Linkage::NO_PARENT)
                to_parent_equilibrium_jacobian(node, joint_data.backward,
                                                      data.joints[node.parent_joint].backward);
        }
    }

} // namespace sorosimpp
