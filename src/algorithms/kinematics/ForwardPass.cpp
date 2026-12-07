#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

#include <stdexcept>
#include <string>
#include <vector>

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

        // gen taken by const& -- only read here. A future edit adding a
        // write to gen inside the phase-1 #pragma omp parallel for loop
        // below would need to change this signature, which forces a look
        // at the loop's parallel-safety before it can compile silently.
        void gather_local(const Linkage::JointNode& node, const GeneralizedData& gen,
                         LinkageData::LocalKinematics& local)
        {
            local.q_local   = gen.q.segment(node.q_start, node.n_dof);
            local.qd_local  = gen.qd.segment(node.q_start, node.n_dof);
            local.qdd_local = gen.qdd.segment(node.q_start, node.n_dof);
        }

        // Phase 1 (kinematics tier): this joint's own local step --
        // independent of every other joint.
        void local_kinematics(const Linkage::JointNode& node,
                                     const GeneralizedData& gen,
                                     LinkageData::LocalKinematics& local)
        {
            gather_local(node, gen, local);
            node.joint.kinematics_subspace(local.q_local, local.qd_local, local.qdd_local,
                                           local.g, local.eta, local.etad, local.Z, local.S);
        }

        // Phase 1 (Jacobian tier).
        void local_kinematics_jacobian(const Linkage::JointNode& node,
                                              const GeneralizedData& gen,
                                              LinkageData::LocalKinematics& local)
        {
            gather_local(node, gen, local);
            node.joint.kinematics_jacobians(local.q_local, local.qd_local, local.qdd_local,
                local.g, local.eta, local.etad,
                local.Z, local.Zd, local.Zdd,
                local.S, local.Sd,
                local.deta_dq, local.detad_dq,
                local.Omega, local.T, local.ad_power,
                local.f, local.theta, local.T_theta_coeff);
        }

        // Phase 2: propagates this joint's own local g/eta/etad.
        void propagate_kinematics(const Linkage::JointNode& node,
                                  const LinkageData::GlobalKinematics* parent,
                                  LinkageData::LocalKinematics& local,
                                  LinkageData::GlobalKinematics& global,
                                  Vector6d& eta_base, Vector6d& etad_base,
                                  Vector6d& eta_plus, Vector6d& etad_plus,
                                  Matrix6d& Adoffinv)
        {
            local.Adginv = Adjoint_SE3(inverse_SE3(local.g));

            // Parent's own tip state (or ground).
            Matrix4d g_base = parent ? parent->g    : Matrix4d::Identity();
            eta_base         = parent ? parent->eta  : Vector6d::Zero();
            etad_base        = parent ? parent->etad : Vector6d::Zero();

            Adoffinv = node.Adoffinv; // precomputed once in Linkage::precompute_joints
            if (node.is_offset)
            {
                g_base = g_base * node.g_offset;
                eta_base = Adoffinv * eta_base;
                etad_base = Adoffinv * etad_base;
            }

            // twist at X=1 expressed in X=0 frame.
            eta_plus  = eta_base + local.eta;
            etad_plus = etad_base + local.etad + adjoint_se3(eta_base)*local.eta;

            global.g = g_base * local.g;
            global.eta.noalias()  = local.Adginv * eta_plus;
            global.etad.noalias() = local.Adginv * etad_plus;
        }

        // Phase 2 (Jacobian tier).
        void propagate_jacobian(const Linkage::JointNode& node,
                                           const LinkageData::JointData* parent_data,
                                           LinkageData::LocalKinematics& local,
                                           LinkageData::GlobalKinematics& global)
        {
            Vector6d eta_base, etad_base, eta_plus, etad_plus;
            Matrix6d Adoffinv;
            const LinkageData::GlobalKinematics* parent_global =
                parent_data ? &parent_data->global : nullptr;
            propagate_kinematics(node, parent_global, local, global,
                                eta_base, etad_base, eta_plus, etad_plus, Adoffinv);

            const bool has_parent = (parent_data != nullptr);

            const Matrix6d adj_eta_rel = adjoint_se3(local.eta);

            // Phase A: pure offset transform -- bring the parent's own
            // R/J/Jdot/A to this joint's base (X=0) frame. 
            if (has_parent)
            {
                const auto& parent = *parent_data;
                global.J.noalias()    = Adoffinv * parent.global.J;
                global.R.noalias()    = Adoffinv * parent.global.R;
                global.Jdot.noalias() = Adoffinv * parent.global.Jdot;
                global.A.noalias()    = Adoffinv * parent.global.A;
            }
            else
            {
                global.J.setZero();
                global.R.setZero();
                global.Jdot.setZero();
                global.A.setZero();
            }

            // Phase B: Add relative twist and transform to X=1.
            global.A.noalias()    -= adj_eta_rel * global.R;
            global.Jdot.noalias() -= adj_eta_rel * global.J; 

            // Euclidean joint: Sd = deta_dq = detad_dq = 0, those terms are skipped.
            const bool euclidean = node.joint.is_euclidean_;

            // R_local.
            local.R_local.noalias() = adjoint_se3(eta_plus) * local.S;
            if (!euclidean)
                local.R_local.noalias() += local.deta_dq;

            // A_local.
            local.A_local.noalias() = adjoint_se3(etad_plus) * local.S;
            if (!euclidean)
            {
                local.A_local.noalias() += adjoint_se3(eta_base) * local.deta_dq;
                local.A_local.noalias() += local.detad_dq;
            }

            // Self-inclusive tip quantities
            global.scratch = global.J;
            global.scratch.block(0, node.q_start, 6, node.n_dof).noalias() += local.S;
            global.J.noalias() = local.Adginv * global.scratch;

            global.scratch = global.R;
            global.scratch.block(0, node.q_start, 6, node.n_dof).noalias() += local.R_local;
            global.R.noalias() = local.Adginv * global.scratch;

            global.scratch = global.Jdot;
            if (!euclidean)
                global.scratch.block(0, node.q_start, 6, node.n_dof).noalias() += local.Sd;
            global.scratch.block(0, node.q_start, 6, node.n_dof).noalias() -= adj_eta_rel * local.S;
            global.Jdot.noalias() = local.Adginv * global.scratch;

            global.A.block(0, node.q_start, 6, node.n_dof).noalias() += local.A_local;
            global.scratch = global.A;
            global.A.noalias() = local.Adginv * global.scratch;

            // d etad/dqd -- Y = R + Jdot.
            global.Y.noalias() = global.Jdot;
            global.Y.noalias() += global.R;
        }

        // ----- Position-only tiers (equilibrium, FKJ): no qd/qdd -----

        // Phase 1: this joint's own local pose and motion subspace.
        void local_pose(const Linkage::JointNode& node,
                              const GeneralizedData& gen,
                              LinkageData::LocalKinematics& local)
        {
            local.q_local = gen.q.segment(node.q_start, node.n_dof);
            node.joint.kinematics_subspace(local.q_local, local.g, local.Z, local.S);
        }

        // Phase 1 (Jacobian tier): also the tangent caches the backward
        // pass's generalized_force_jacobian needs.
        void local_pose_jacobian(const Linkage::JointNode& node,
                                       const GeneralizedData& gen,
                                       LinkageData::LocalKinematics& local)
        {
            local.q_local = gen.q.segment(node.q_start, node.n_dof);
            node.joint.kinematics_jacobians(local.q_local, local.g, local.Z, local.S,
                                           local.Omega, local.T, local.ad_power,
                                           local.f, local.theta, local.T_theta_coeff);
        }

        // Phase 2: propagates g only.
        void propagate_pose(const Linkage::JointNode& node,
                           const LinkageData::GlobalKinematics* parent,
                           LinkageData::LocalKinematics& local,
                           LinkageData::GlobalKinematics& global)
        {
            local.Adginv = Adjoint_SE3(inverse_SE3(local.g));
            Matrix4d g_base = parent ? parent->g : Matrix4d::Identity();
            if (node.is_offset)
                g_base = g_base * node.g_offset;
            global.g = g_base * local.g;
        }

        // The parent's column bound (0 at the root): its J is nonzero only on [0, it).
        int parent_col_end(const Linkage& model, const Linkage::JointNode& node)
        {
            return node.parent_joint != Linkage::NO_PARENT ? model.joints[node.parent_joint].col_end : 0;
        }

        // Self-inclusive tip Jacobian J from the parent's J, S and Adginv
        // (shared by the ID+M, FKJ and equilibrium Jacobian tiers).
        // J is nonzero only on [0, node.col_end) (this joint's and its ancestors'
        // columns), so it is carried on that range; the columns beyond stay zero.
        void propagate_tip_jacobian(const Linkage::JointNode& node,
                                  const LinkageData::GlobalKinematics* parent,
                                  int parent_cols,
                                  const LinkageData::LocalKinematics& local,
                                  LinkageData::GlobalKinematics& global)
        {
            const int c = node.col_end;
            auto scratch = global.scratch.leftCols(c);
            if (parent)
            {
                scratch.leftCols(parent_cols).noalias() = node.Adoffinv * parent->J.leftCols(parent_cols);
                scratch.rightCols(c - parent_cols).setZero();
            }
            else
                scratch.setZero();
            scratch.block(0, node.q_start, 6, node.n_dof).noalias() += local.S;
            global.J.leftCols(c).noalias() = local.Adginv * scratch;
        }
    }

    void inverse_dynamics_forward(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "inverse_dynamics_forward");
        ++data.pose_stamp;

        // Phase 1: every joint's own local step, order-independent. A frame
        // joint (massless) needs its pose and S only.
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            if (node.is_frame) local_pose(node, data, data.joints[j].local);
            else               local_kinematics(node, data, data.joints[j].local);
        }

        // Phase 2: global propagation, parent-before-child.
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            const bool has_parent = (node.parent_joint != Linkage::NO_PARENT);
            const LinkageData::GlobalKinematics* parent =
                has_parent ? &data.joints[node.parent_joint].global : nullptr;

            if (node.is_frame)
            {
                propagate_pose(node, parent, data.joints[j].local, data.joints[j].global);
                continue;
            }
            Vector6d eta_base, etad_base, eta_plus, etad_plus;
            Matrix6d Adoffinv;
            propagate_kinematics(node, parent, data.joints[j].local, data.joints[j].global,
                                eta_base, etad_base, eta_plus, etad_plus, Adoffinv);
        }
    }

    // inverse_dynamics_forward plus the tip Jacobian J from S/Adginv: all inverse_dynamics_backward_mass needs for M(q).
    void inverse_dynamics_forward_mass(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "inverse_dynamics_forward_mass");
        ++data.pose_stamp;

        // Phase 1: every joint's own local step (cheap tier), order-independent.
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            if (node.is_frame) local_pose(node, data, data.joints[j].local);
            else               local_kinematics(node, data, data.joints[j].local);
        }

        // Phase 2: global propagation, parent-before-child. g/eta/etad exactly
        // as inverse_dynamics_forward; J propagated on top, using only S/Adginv.
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            const bool has_parent = (node.parent_joint != Linkage::NO_PARENT);
            const LinkageData::GlobalKinematics* parent =
                has_parent ? &data.joints[node.parent_joint].global : nullptr;

            LinkageData::LocalKinematics& local = data.joints[j].local;
            LinkageData::GlobalKinematics& global = data.joints[j].global;

            if (node.is_frame) // massless: no inertia, so no J needed for M
            {
                propagate_pose(node, parent, local, global);
                continue;
            }
            Vector6d eta_base, etad_base, eta_plus, etad_plus;
            Matrix6d Adoffinv;
            propagate_kinematics(node, parent, local, global,
                                eta_base, etad_base, eta_plus, etad_plus, Adoffinv);
            propagate_tip_jacobian(node, parent, parent_col_end(model, node), local, global);
        }
    }

    // Global g and self-inclusive tip J from q alone.
    void forward_pose_jacobian(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "forward_pose_jacobian");
        ++data.pose_stamp;

        // Phase 1: this joint's own local g / Z / S from q only.
        for (int j = 0; j < model.num_joints(); ++j)
            local_pose(model.joints[j], data, data.joints[j].local);

        // Phase 2: parent-before-child; propagate g and J only.
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            const LinkageData::GlobalKinematics* parent =
                node.parent_joint != Linkage::NO_PARENT ? &data.joints[node.parent_joint].global : nullptr;
            propagate_pose(node, parent, data.joints[j].local, data.joints[j].global);
            propagate_tip_jacobian(node, parent, parent_col_end(model, node), data.joints[j].local, data.joints[j].global);
        }
    }

    void inverse_dynamics_forward_jacobian(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "inverse_dynamics_forward_jacobian");
        ++data.pose_stamp;

        // Phase 1: every joint's own local step, order-independent --
        // optionally parallelized.
        const int n_joints = model.num_joints();
        const int n_threads = model.n_joint_threads > 0 ? model.n_joint_threads : 1;
        #pragma omp parallel for if(model.is_joints_multithreaded && n_joints >= model.min_joints_to_multithread) num_threads(n_threads)
        for (int j = 0; j < n_joints; ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            if (node.is_frame) local_pose_jacobian(node, data, data.joints[j].local);
            else               local_kinematics_jacobian(node, data, data.joints[j].local);
        }

        // Phase 2: global propagation, parent-before-child. A frame joint
        // (massless) needs g and J only: no velocity, R, Jdot, A or Y.
        for (int j = 0; j < n_joints; ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            const bool has_parent = (node.parent_joint != Linkage::NO_PARENT);
            const LinkageData::JointData* parent_data =
                has_parent ? &data.joints[node.parent_joint] : nullptr;

            if (node.is_frame)
            {
                const LinkageData::GlobalKinematics* parent = has_parent ? &parent_data->global : nullptr;
                propagate_pose(node, parent, data.joints[j].local, data.joints[j].global);
                propagate_tip_jacobian(node, parent, parent_col_end(model, node), data.joints[j].local, data.joints[j].global);
                continue;
            }
            propagate_jacobian(node, parent_data,
                                         data.joints[j].local, data.joints[j].global);
        }
    }

    // ===== Position-only tiers =====

    void forward_pose(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "forward_pose");
        ++data.pose_stamp;

        // Phase 1: every joint's own local pose, order-independent.
        for (int j = 0; j < model.num_joints(); ++j)
            local_pose(model.joints[j], data, data.joints[j].local);

        // Phase 2: g only, parent-before-child.
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            const LinkageData::GlobalKinematics* parent =
                node.parent_joint != Linkage::NO_PARENT ? &data.joints[node.parent_joint].global : nullptr;
            propagate_pose(node, parent, data.joints[j].local, data.joints[j].global);
        }
    }

    void forward_equilibrium_jacobian(const Linkage& model, LinkageData& data)
    {
        validate_sized(model, data, "forward_equilibrium_jacobian");
        ++data.pose_stamp;

        // Phase 1: every joint's own local pose + tangent caches,
        // order-independent -- optionally parallelized.
        const int n_joints = model.num_joints();
        const int n_threads = model.n_joint_threads > 0 ? model.n_joint_threads : 1;
        #pragma omp parallel for if(model.is_joints_multithreaded && n_joints >= model.min_joints_to_multithread) num_threads(n_threads)
        for (int j = 0; j < n_joints; ++j)
            local_pose_jacobian(model.joints[j], data, data.joints[j].local);

        // Phase 2: g and J, parent-before-child.
        for (int j = 0; j < n_joints; ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            const LinkageData::GlobalKinematics* parent =
                node.parent_joint != Linkage::NO_PARENT ? &data.joints[node.parent_joint].global : nullptr;
            propagate_pose(node, parent, data.joints[j].local, data.joints[j].global);
            propagate_tip_jacobian(node, parent, parent_col_end(model, node), data.joints[j].local, data.joints[j].global);
        }
    }

    void forward_kinematics(const Linkage& model,
                       const Eigen::VectorXd& q,
                       std::vector<Eigen::Matrix4d>& g)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("forward_kinematics: q size must equal model.dof().");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("forward_kinematics: call model.precompute_joints() first.");

        g.resize(model.num_joints());

        // joints is stored parent-before-child by precompute_joints(), so one
        // forward traversal is sufficient. This is the pose-only equivalent
        // of propagate_kinematics: g_global = g_parent * g_offset * g_local.
        for(int k = 0; k < model.num_joints(); ++k)
        {
            const Linkage::JointNode& node = model.joints[k];

            Eigen::Matrix4d g_base =
                node.parent_joint == Linkage::NO_PARENT
                    ? Eigen::Matrix4d::Identity()
                    : g[node.parent_joint];
            if(node.is_offset)
                g_base *= node.g_offset;

            Eigen::Matrix4d g_local;
            node.joint.kinematics(q.segment(node.q_start, node.n_dof),
                                  g_local);
            g[k] = g_base * g_local;
        }
    }

    void body_jacobian(const Linkage& model,
                           const Eigen::VectorXd& q,
                           std::vector<Eigen::MatrixXd>& J)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("body_jacobian: q size must equal model.dof().");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("body_jacobian: call model.precompute_joints() first.");

        const int n_dof = model.dof();
        J.resize(model.num_joints());
        for(Eigen::MatrixXd& Jk : J)
            Jk.setZero(6, n_dof);

        // Reused local and full-width buffers. joints is parent-before-child,
        // so the parent's tip-frame Jacobian is available at every step.
        Matrix4d g_local;
        Matrix6Xd Z(6, 0);
        Matrix6Xd S(6, 0);
        Matrix6Xd scratch(6, n_dof);

        for(int k = 0; k < model.num_joints(); ++k)
        {
            const Linkage::JointNode& node = model.joints[k];
            Z.resize(6, node.n_dof);
            S.resize(6, node.n_dof);
            node.joint.kinematics_jacobians(
                q.segment(node.q_start, node.n_dof), g_local, Z, S);

            if(node.parent_joint == Linkage::NO_PARENT)
                scratch.setZero();
            else
                scratch.noalias() = node.Adoffinv * J[node.parent_joint];

            scratch.block(0, node.q_start, 6, node.n_dof).noalias() += S;
            J[k].noalias() = Adjoint_SE3(inverse_SE3(g_local)) * scratch;
        }

    }

    void forward_kinematics_with_jacobian(const Linkage& model,
                        const Eigen::VectorXd& q,
                        std::vector<Eigen::Matrix4d>& g,
                        std::vector<Eigen::MatrixXd>& J)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("forward_kinematics_with_jacobian: q size must equal model.dof().");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("forward_kinematics_with_jacobian: call model.precompute_joints() first.");

        const int n_dof = model.dof();
        const int n_sig = model.num_joints();
        g.resize(n_sig);
        J.resize(n_sig);
        for(Eigen::MatrixXd& Jk : J)
            Jk.setZero(6, n_dof);

        Matrix4d g_local;
        Matrix6Xd Z(6, 0);
        Matrix6Xd S(6, 0);
        Matrix6Xd scratch(6, n_dof);

        for(int k = 0; k < n_sig; ++k)
        {
            const Linkage::JointNode& node = model.joints[k];
            Z.resize(6, node.n_dof);
            S.resize(6, node.n_dof);
            node.joint.kinematics_jacobians(
                q.segment(node.q_start, node.n_dof), g_local, Z, S);

            Matrix4d g_base = node.parent_joint == Linkage::NO_PARENT
                ? Matrix4d::Identity()
                : g[node.parent_joint];
            if(node.is_offset)
                g_base *= node.g_offset;
            g[k] = g_base * g_local;

            if(node.parent_joint == Linkage::NO_PARENT)
                scratch.setZero();
            else
                scratch.noalias() = node.Adoffinv * J[node.parent_joint];
            scratch.block(0, node.q_start, 6, node.n_dof).noalias() += S;
            J[k].noalias() = Adjoint_SE3(inverse_SE3(g_local)) * scratch;
        }

    }

    void body_velocity(const Linkage& model,
                       const Eigen::VectorXd& q,
                       const Eigen::VectorXd& qdot,
                       std::vector<Vector6d>& eta)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("body_velocity: q size must equal model.dof().");
        if (qdot.size() != model.dof())
            throw std::invalid_argument("body_velocity: qdot size must equal model.dof().");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("body_velocity: call model.precompute_joints() first.");

        eta.resize(model.num_joints());
        Matrix4d g_local;
        Vector6d eta_local;

        for(int k = 0; k < model.num_joints(); ++k)
        {
            const Linkage::JointNode& node = model.joints[k];
            node.joint.kinematics(
                q.segment(node.q_start, node.n_dof),
                qdot.segment(node.q_start, node.n_dof),
                g_local, eta_local);

            Vector6d eta_base = node.parent_joint == Linkage::NO_PARENT
                ? Vector6d::Zero()
                : eta[node.parent_joint];
            if(node.is_offset)
                eta_base = node.Adoffinv * eta_base;

            eta[k].noalias() =
                Adjoint_SE3(inverse_SE3(g_local)) * (eta_base + eta_local);
        }

    }

    void body_jacobian_dot(const Linkage& model,
                              const Eigen::VectorXd& q,
                              const Eigen::VectorXd& qdot,
                              std::vector<Eigen::MatrixXd>& Jdot)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("body_jacobian_dot: q size must equal model.dof().");
        if (qdot.size() != model.dof())
            throw std::invalid_argument("body_jacobian_dot: qdot size must equal model.dof().");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("body_jacobian_dot: call model.precompute_joints() first.");

        const int n_dof = model.dof();
        const int n_sig = model.num_joints();
        Jdot.resize(n_sig);
        for(Eigen::MatrixXd& Jdotk : Jdot)
            Jdotk.setZero(6, n_dof);
        std::vector<Eigen::MatrixXd> J(n_sig);
        for(Eigen::MatrixXd& Jk : J)
            Jk.setZero(6, n_dof);

        Matrix4d g_local;
        Vector6d eta_local;
        Vector6d etad_bias;
        Matrix6Xd Z(6, 0);
        Matrix6Xd Zd(6, 0);
        Matrix6Xd S(6, 0);
        Matrix6Xd Sd(6, 0);
        Matrix6Xd deta_dq(6, 0);
        Matrix6Xd detad_bias_dq(6, 0);
        Matrix6Xd Jbase(6, n_dof);
        Matrix6Xd scratch(6, n_dof);

        for(int k = 0; k < n_sig; ++k)
        {
            const Linkage::JointNode& node = model.joints[k];
            Z.resize(6, node.n_dof);
            Zd.resize(6, node.n_dof);
            S.resize(6, node.n_dof);
            Sd.resize(6, node.n_dof);
            deta_dq.resize(6, node.n_dof);
            detad_bias_dq.resize(6, node.n_dof);
            node.joint.kinematics_jacobians(
                q.segment(node.q_start, node.n_dof),
                qdot.segment(node.q_start, node.n_dof),
                g_local, eta_local, etad_bias,
                Z, Zd, S, Sd, deta_dq, detad_bias_dq);

            const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(g_local));
            const Matrix6d adj_eta_rel = adjoint_se3(eta_local);

            if(node.parent_joint == Linkage::NO_PARENT)
            {
                Jbase.setZero();
                scratch.setZero();
            }
            else
            {
                Jbase.noalias() = node.Adoffinv * J[node.parent_joint];
                scratch.noalias() = node.Adoffinv * Jdot[node.parent_joint];
            }
            Jbase.block(0, node.q_start, 6, node.n_dof).noalias() += S;
            scratch.block(0, node.q_start, 6, node.n_dof).noalias() += Sd;
            scratch.noalias() -= adj_eta_rel * Jbase;
            J[k].noalias() = Adginv * Jbase;
            Jdot[k].noalias() = Adginv * scratch;
        }

    }

    void body_velocity_with_derivatives(const Linkage& model,
                        const Eigen::VectorXd& q,
                        const Eigen::VectorXd& qdot,
                        std::vector<Vector6d>& eta,
                        std::vector<Eigen::MatrixXd>& R,
                        std::vector<Eigen::MatrixXd>& J)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("body_velocity_with_derivatives: q size must equal model.dof().");
        if (qdot.size() != model.dof())
            throw std::invalid_argument("body_velocity_with_derivatives: qdot size must equal model.dof().");
        if (&R == &J)
            throw std::invalid_argument("body_velocity_with_derivatives: output matrices must be distinct.");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("body_velocity_with_derivatives: call model.precompute_joints() first.");

        LinkageData data(model);
        data.q = q;
        data.qd = qdot;
        data.qdd.setZero();
        inverse_dynamics_forward_jacobian(model, data);

        const int n_sig = model.num_joints();
        eta.resize(n_sig);
        R.resize(n_sig);
        J.resize(n_sig);
        for(int k = 0; k < n_sig; ++k)
        {
            eta[k] = data.joints[k].global.eta;
            R[k] = data.joints[k].global.R;
            J[k] = data.joints[k].global.J;
        }
    }

    void body_acceleration(const Linkage& model,
                           const Eigen::VectorXd& q,
                           const Eigen::VectorXd& qdot,
                           const Eigen::VectorXd& qddot,
                           std::vector<Vector6d>& etad)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("body_acceleration: q size must equal model.dof().");
        if (qdot.size() != model.dof())
            throw std::invalid_argument("body_acceleration: qdot size must equal model.dof().");
        if (qddot.size() != model.dof())
            throw std::invalid_argument("body_acceleration: qddot size must equal model.dof().");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("body_acceleration: call model.precompute_joints() first.");

        const int n_sig = model.num_joints();
        etad.resize(n_sig);
        std::vector<Vector6d> eta(n_sig, Vector6d::Zero());
        Matrix4d g_local;
        Vector6d eta_local;
        Vector6d etad_local;

        for(int k = 0; k < n_sig; ++k)
        {
            const Linkage::JointNode& node = model.joints[k];
            node.joint.kinematics(
                q.segment(node.q_start, node.n_dof),
                qdot.segment(node.q_start, node.n_dof),
                qddot.segment(node.q_start, node.n_dof),
                g_local, eta_local, etad_local);

            Vector6d eta_base = node.parent_joint == Linkage::NO_PARENT
                ? Vector6d::Zero()
                : eta[node.parent_joint];
            Vector6d etad_base = node.parent_joint == Linkage::NO_PARENT
                ? Vector6d::Zero()
                : etad[node.parent_joint];
            if(node.is_offset)
            {
                eta_base = node.Adoffinv * eta_base;
                etad_base = node.Adoffinv * etad_base;
            }

            const Matrix6d Adginv = Adjoint_SE3(inverse_SE3(g_local));
            eta[k].noalias() = Adginv * (eta_base + eta_local);
            etad[k].noalias() = Adginv *
                (etad_base + etad_local +
                 adjoint_se3(eta_base) * eta_local);
        }
    }

    void body_acceleration_with_derivatives(const Linkage& model,
                            const Eigen::VectorXd& q,
                            const Eigen::VectorXd& qdot,
                            const Eigen::VectorXd& qddot,
                            std::vector<Vector6d>& etad,
                            std::vector<Eigen::MatrixXd>& A,
                            std::vector<Eigen::MatrixXd>& Y,
                            std::vector<Eigen::MatrixXd>& J)
    {
        if (q.size() != model.dof())
            throw std::invalid_argument("body_acceleration_with_derivatives: q size must equal model.dof().");
        if (qdot.size() != model.dof())
            throw std::invalid_argument("body_acceleration_with_derivatives: qdot size must equal model.dof().");
        if (qddot.size() != model.dof())
            throw std::invalid_argument("body_acceleration_with_derivatives: qddot size must equal model.dof().");
        if (!(&A != &Y && &A != &J && &Y != &J))
            throw std::invalid_argument("body_acceleration_with_derivatives: output matrices must be distinct.");
        if (model.num_rods() > 0 && model.num_joints() == 0)
            throw std::invalid_argument("body_acceleration_with_derivatives: call model.precompute_joints() first.");

        LinkageData data(model);
        data.q = q;
        data.qd = qdot;
        data.qdd = qddot;
        inverse_dynamics_forward_jacobian(model, data);

        const int n_sig = model.num_joints();
        etad.resize(n_sig);
        A.resize(n_sig);
        Y.resize(n_sig);
        J.resize(n_sig);
        for(int k = 0; k < n_sig; ++k)
        {
            etad[k] = data.joints[k].global.etad;
            A[k] = data.joints[k].global.A;
            Y[k] = data.joints[k].global.Y;
            J[k] = data.joints[k].global.J;
        }
    }

} // namespace sorosimpp
