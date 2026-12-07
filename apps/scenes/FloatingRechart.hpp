#pragma once

#include "sorosimpp/robot/LinkageData.hpp"

#include <vector>

namespace sorosimpp
{
    // Chart switching for every floating joint of a linkage: rolling bodies turn through many
    // radians and the exponential coordinates degrade near |theta| = 2 pi. A joint whose rotation
    // coordinates exceed `limit` is re-charted to log_SE3 of its pose, with the same twist and
    // acceleration. Buffers are allocated at setup.
    struct FloatingRechart
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        const Linkage& model;
        double limit;
        std::vector<int> floating; // joint indices of the identity-basis floating joints
        VectorXd q=VectorXd::Zero(6),v=VectorXd::Zero(6),a=VectorXd::Zero(6);
        VectorXd q_new=VectorXd::Zero(6),v_new=VectorXd::Zero(6),a_new=VectorXd::Zero(6);
        Matrix6Xd Z_old=Matrix6Xd::Zero(6,6),S_old=Matrix6Xd::Zero(6,6);
        Matrix6Xd Z_new=Matrix6Xd::Zero(6,6),S_new=Matrix6Xd::Zero(6,6);
        Matrix4d g_old,g_new;
        Vector6d eta_old,acc_old,eta_new,bias_new;

        explicit FloatingRechart(const Linkage& S,double limit=4.):model(S),limit(limit)
        {
            for(int j=0;j<S.num_joints();++j)
            {
                const auto& n=S.joints[j];
                if(n.joint.is_rigid && n.joint.dof==6 && n.joint.xi_star.norm()==0. &&
                   (n.joint.Phi-Matrix6d::Identity()).norm()<1e-12)
                    floating.push_back(j);
            }
            if(floating.empty()) throw std::runtime_error("FloatingRechart: no floating joint");
        }

        bool apply(double,LinkageData& data)
        {
            bool any=false;
            for(int j:floating)
            {
                const int s=model.joints[j].q_start;
                if(data.q.segment<3>(s).norm()<=limit) continue;
                const auto& joint=model.joints[j].joint;
                q=data.q.segment<6>(s);v=data.qd.segment<6>(s);a=data.qdd.segment<6>(s);
                joint.kinematics_subspace(q,v,a,g_old,eta_old,acc_old,Z_old,S_old);
                q_new=log_SE3(g_old);
                joint.kinematics_subspace(q_new,g_new,Z_new,S_new);
                const Eigen::FullPivLU<Matrix6d> lu{Matrix6d(S_new)};
                v_new=lu.solve(eta_old);
                joint.kinematics_subspace(q_new,v_new,g_new,eta_new,bias_new,Z_new,S_new);
                a_new=lu.solve(acc_old-bias_new);
                data.q.segment<6>(s)=q_new;
                data.qd.segment<6>(s)=v_new;
                data.qdd.segment<6>(s)=a_new;
                any=true;
            }
            return any;
        }
    };
}
