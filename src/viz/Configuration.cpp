#include "sorosimpp/viz/Configuration.hpp"

#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    ConfigurationFrames compute_configuration(const Linkage& S, const VectorXd& q, int samples_per_rod)
    {
        if (q.size() != S.dof())
            throw std::invalid_argument("compute_configuration: q size must equal Linkage::dof().");
        if (samples_per_rod < 1)
            throw std::invalid_argument("compute_configuration: samples_per_rod must be >= 1.");

        ConfigurationFrames out;
        out.rod_frames.resize(S.num_rods());
        out.tip_frames.assign(S.num_rods(), Matrix4d::Identity());

        for (int i = 0; i < S.num_rods(); ++i)
        {
            const Linkage::RodNode& node = S.rods[i];
            const Rod& rod = node.rod;
            const VectorXd q_local = q.segment(node.q_start, node.n_dof);

            Matrix4d g_base = (node.parent_rod == Linkage::NO_PARENT)
                                   ? Matrix4d::Identity()
                                   : out.tip_frames[node.parent_rod];
            if (node.is_offset)
                g_base = g_base * node.g_offset;

            auto& frames = out.rod_frames[i];
            frames.clear();

            if (rod.is_rigid_joint)
            {
                frames.push_back(g_base);
                Matrix4d g_joint = Matrix4d::Identity();
                if (rod.dof() > 0)
                {
                    const Vector6d xi = rod.rest_strain(0.0) + rod.strain_basis(0.0) * q_local;
                    g_joint = exp_SE3(xi);
                }
                frames.push_back(g_base * g_joint);
            }
            else
            {
                frames.push_back(g_base);
                Matrix4d g_here = g_base;
                const double L = rod.length();
                const double H = 1.0 / static_cast<double>(samples_per_rod);
                for (int k = 0; k < samples_per_rod; ++k)
                {
                    const double X_mid = (k + 0.5) * H;   // 2nd-order (midpoint) quadrature
                    const Vector6d xi_mid = rod.rest_strain(X_mid) + rod.strain_basis(X_mid) * q_local;
                    const Vector6d Gamma  = (H * L) * xi_mid; // physical abscissa increment
                    g_here = g_here * exp_SE3(Gamma);
                    frames.push_back(g_here);
                }
            }

            out.tip_frames[i] = frames.back();
        }

        return out;
    }

    vector<vector<Vector3d>> extrude_link(const Link& link,
                                         const vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>>& frames,
                                         int n_r)
    {
        vector<vector<Vector3d>> rings;
        rings.reserve(frames.size());

        const int n = static_cast<int>(frames.size());
        for (int k = 0; k < n; ++k)
        {
            const double X = (n == 1) ? 0.0 : static_cast<double>(k) / static_cast<double>(n - 1);
            const vector<Eigen::Vector2d> local = link.geometry.boundary_YZ(X, n_r);

            vector<Vector3d> ring;
            ring.reserve(local.size());
            for (const Eigen::Vector2d& yz : local)
            {
                const Vector4d p_local(0.0, yz.x(), yz.y(), 1.0);
                const Vector4d p_global = frames[k] * p_local;
                ring.emplace_back(p_global.x(), p_global.y(), p_global.z());
            }
            rings.push_back(std::move(ring));
        }

        return rings;
    }

}
