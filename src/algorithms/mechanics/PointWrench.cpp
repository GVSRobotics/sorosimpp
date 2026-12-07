#include "sorosimpp/algorithms/mechanics/PointWrench.hpp"

#include "sorosimpp/math/LieBrary.hpp"

#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        // One applied-wrench slot from F_o (in the frame g_joint * g_offset, or with
        // `local` false in world axes at its origin).
        void fill_slot(const LinkageData::GlobalKinematics& global, const Matrix4d& g_offset,
                      const Matrix6d& Ad_off_inv, Vector6d F_o, bool local, bool jacobians,
                      LinkageData::AppliedWrench& wrench)
        {
            if (!local)
            {
                const Matrix3d R_o = global.g.topLeftCorner<3, 3>() * g_offset.topLeftCorner<3, 3>();
                const Vector3d M = R_o.transpose() * F_o.head<3>();
                const Vector3d F = R_o.transpose() * F_o.tail<3>();
                F_o << M, F;
            }

            wrench.F.noalias() = -(Ad_off_inv.transpose() * F_o);
            if (jacobians)
            {
                if (local)
                    wrench.dF_dq.setZero(); // a follower wrench is q-independent in its own frame
                else
                {
                    // -(d F_tip/dq) = Ad_off_inv' coadjbar(F_o) I_theta Ad_off_inv J: written
                    // as the angular block selection instead of a 6x6 mask.
                    const Matrix6d C = Ad_off_inv.transpose() * coadjointbar_se3(F_o);
                    const Matrix6d K = C.leftCols<3>() * Ad_off_inv.topRows<3>();
                    wrench.dF_dq.noalias() = K * global.J;
                }
            }
            wrench.pending = true;
            wrench.has_jacobian = jacobians;
        }
    }

    void compute_point_wrenches(const Linkage& model, LinkageData& data, bool jacobians)
    {
        if (data.external_wrench.active)
        {
            data.check_applied_wrenches(model);
            auto& slot = data.applied_wrenches.back();
            const auto& ext = data.external_wrench;
            fill_slot(data.joints[slot.joint].global, ext.g_offset, ext.Ad_offset_inv, ext.wrench,
                     /*local=*/false, jacobians, slot);
        }

        const int n = model.num_point_wrenches();
        if (n == 0) return;
        const VectorXd& values = data.point_wrench_values;
        if (values.size() != 6 * n)
            throw std::invalid_argument("compute_point_wrenches: point wrenches added after LinkageData "
                                        "was sized -- call LinkageData::resize(model)");
        data.check_applied_wrenches(model);

        for (int i = 0; i < n; ++i)
        {
            const Linkage::PointWrench& pw = model.point_wrenches[i];
            fill_slot(data.joints[pw.joint].global, pw.g_offset, pw.Ad_offset_inv, values.segment<6>(6 * i),
                     pw.is_local_wrench, jacobians, data.applied_wrenches[i]);
        }
    }

} // namespace sorosimpp
