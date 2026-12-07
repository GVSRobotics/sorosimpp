#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"

#include <stdexcept>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        using StraightData = LinkageData::StraightActuationData;

        void check_sized(const Linkage& model, const LinkageData& data, const char* caller)
        {
            if (data.straight.stations.size() != model.routing_stations.size()
                || static_cast<int>(data.straight.r.size()) != model.num_routing_points()
                || data.straight.C.size() != (model.straight_actuators.empty() ? 0 : static_cast<size_t>(model.num_joints())))
                throw std::invalid_argument(std::string(caller) + ": LinkageData is not sized for the model's "
                                            "straight actuators -- call LinkageData::resize(model) after "
                                            "adding them.");
        }

        // The elastic part of a cable's axial force, f_el = -max(0, k (l - l0)).
        double elastic_force(const StraightActuator& sa, double l)
        {
            return sa.stiffness > 0.0 ? -std::max(0.0, sa.stiffness * (l - sa.rest_length)) : 0.0;
        }

        bool taut(const StraightActuator& sa, double l) { return sa.stiffness > 0.0 && l > sa.rest_length; }

        // f_i = e_{i-1} - e_i, e_{-1} = e_{n-1} = 0.
        Vector3d point_direction(const StraightData& sw, const StraightActuator& sa, int i)
        {
            const int n = static_cast<int>(sa.points.size());
            Vector3d f = Vector3d::Zero();
            if (i > 0)     f += sw.e[static_cast<size_t>(sa.segment_offset + i - 1)];
            if (i + 1 < n) f -= sw.e[static_cast<size_t>(sa.segment_offset + i)];
            return f;
        }
    }

    void compute_straight_actuator_geometry(const Linkage& model, LinkageData& data)
    {
        check_sized(model, data, "compute_straight_actuator_geometry");
        StraightData& sw = data.straight;
        // Depends on the poses only: once per forward pass.
        if (sw.geometry_stamp == data.pose_stamp) return;

        for (size_t s = 0; s < model.routing_stations.size(); ++s)
        {
            const RoutingStation& st = model.routing_stations[s];
            StraightData::Station& sd = sw.stations[s];
            if (st.joint < 0) // fixed: the ground, or a root rod's base frame (its offset)
            {
                sd.R = st.offset.topLeftCorner<3, 3>();
                sd.p = st.offset.topRightCorner<3, 1>();
                continue;
            }
            const Matrix4d& g = data.joints[static_cast<size_t>(st.joint)].global.g;
            if (st.has_offset)
            {
                const Matrix4d G = g * st.offset;
                sd.R = G.topLeftCorner<3, 3>();
                sd.p = G.topRightCorner<3, 1>();
            }
            else
            {
                sd.R = g.topLeftCorner<3, 3>();
                sd.p = g.topRightCorner<3, 1>();
            }
        }

        for (size_t a = 0; a < model.straight_actuators.size(); ++a)
        {
            const StraightActuator& sa = model.straight_actuators[a];
            const int n = static_cast<int>(sa.points.size());
            for (int i = 0; i < n; ++i)
            {
                const StraightData::Station& sd = sw.stations[static_cast<size_t>(sa.stations[static_cast<size_t>(i)])];
                sw.r[static_cast<size_t>(sa.point_offset + i)].noalias() = sd.p + sd.R * sa.points[static_cast<size_t>(i)].d;
            }
            double total = 0.0;
            for (int i = 0; i + 1 < n; ++i)
            {
                const size_t si = static_cast<size_t>(sa.segment_offset + i);
                const Vector3d dr = sw.r[static_cast<size_t>(sa.point_offset + i + 1)]
                                  - sw.r[static_cast<size_t>(sa.point_offset + i)];
                const double l = dr.norm();
                if (!(l > 1e-12))
                    throw std::runtime_error("Straight actuator " + std::to_string(a) + ": segment "
                                             + std::to_string(i) + " (routing points " + std::to_string(i)
                                             + " and " + std::to_string(i + 1)
                                             + ") has zero length -- the cable direction is undefined.");
                sw.len[si] = l;
                sw.e[si] = dr / l;
                total += l;
            }
            sw.length(static_cast<Index>(a)) = total;
        }
        sw.geometry_stamp = data.pose_stamp;
    }

    void compute_straight_actuator_wrenches(const Linkage& model, LinkageData& data, bool jacobians)
    {
        if (model.straight_actuators.empty()) return;
        data.check_applied_wrenches(model);
        compute_straight_actuator_geometry(model, data);
        StraightData& sw = data.straight;
        const VectorXd& u = data.u;

        for (size_t s = 0; s < model.routing_stations.size(); ++s)
        {
            const RoutingStation& st = model.routing_stations[s];
            StraightData::Station& sd = sw.stations[s];
            sd.W.setZero();
            if (!jacobians || st.joint < 0) continue;
            sd.dW.setZero();
            // The station frame's body Jacobian: the joint's tip Jacobian through the offset.
            const Matrix6Xd& J = data.joints[static_cast<size_t>(st.joint)].global.J;
            if (st.has_offset) sd.J.noalias() = st.Adoffinv * J;
            else              sd.J = J;
        }

        for (size_t a = 0; a < model.straight_actuators.size(); ++a)
        {
            const StraightActuator& sa = model.straight_actuators[a];
            const int n = static_cast<int>(sa.points.size());
            const double l = sw.length(static_cast<Index>(a));
            const double ua = (sa.input_index >= 0 ? u(sa.input_index) : 0.0) + elastic_force(sa, l);
            sw.force(static_cast<Index>(a)) = ua;
            const bool spring = jacobians && taut(sa, l);

            if (jacobians)
            {
                // Point Jacobians Jr_i = R_i (J_v - tilde(d_i) J_w) (zero on the ground).
                for (int i = 0; i < n; ++i)
                {
                    const int s = sa.stations[static_cast<size_t>(i)];
                    Matrix3Xd& Jr = sw.Jr[static_cast<size_t>(sa.point_offset + i)];
                    if (model.routing_stations[static_cast<size_t>(s)].joint < 0) { Jr.setZero(); continue; }
                    const StraightData::Station& sd = sw.stations[static_cast<size_t>(s)];
                    sw.tmp3 = sd.J.bottomRows<3>();
                    sw.tmp3.noalias() -= skew(sa.points[static_cast<size_t>(i)].d) * sd.J.topRows<3>();
                    Jr.noalias() = sd.R * sw.tmp3;
                }
                // Segment-direction sensitivities de_j/dq = (I - e e^T)/l (Jr_{j+1} - Jr_j).
                for (int i = 0; i + 1 < n; ++i)
                {
                    const size_t si = static_cast<size_t>(sa.segment_offset + i);
                    const Vector3d& e = sw.e[si];
                    const Matrix3d P = (Matrix3d::Identity() - e * e.transpose()) / sw.len[si];
                    sw.de[si].noalias() = P * sw.Jr[static_cast<size_t>(sa.point_offset + i + 1)];
                    sw.de[si].noalias() -= P * sw.Jr[static_cast<size_t>(sa.point_offset + i)];
                }
                // The spring: du_a/dq = -k b^T while taut, b = sum_i Jr_i^T f_i.
                if (spring)
                {
                    sw.b.setZero();
                    for (int i = 0; i < n; ++i)
                        sw.b.noalias() += sw.Jr[static_cast<size_t>(sa.point_offset + i)].transpose() * point_direction(sw, sa, i);
                    sw.dforce = -sa.stiffness * sw.b;
                }
            }

            // Point forces u_a f_i as body wrenches at their stations, and their sensitivities.
            for (int i = 0; i < n; ++i)
            {
                const int s = sa.stations[static_cast<size_t>(i)];
                if (model.routing_stations[static_cast<size_t>(s)].joint < 0) continue; // the ground
                StraightData::Station& sd = sw.stations[static_cast<size_t>(s)];
                const Vector3d& d = sa.points[static_cast<size_t>(i)].d;
                const Vector3d f = point_direction(sw, sa, i);
                const Vector3d fb = sd.R.transpose() * (ua * f);
                sd.W.head<3>() += d.cross(fb);
                sd.W.tail<3>() += fb;
                if (!jacobians) continue;

                // dF_i/dq = u_a (de_{i-1} - de_i) + f_i du_a/dq, then to the body frame,
                // plus the station frame's rotation under a fixed world force.
                sw.dF.setZero();
                if (i > 0)     sw.dF.noalias() += ua * sw.de[static_cast<size_t>(sa.segment_offset + i - 1)];
                if (i + 1 < n) sw.dF.noalias() -= ua * sw.de[static_cast<size_t>(sa.segment_offset + i)];
                if (spring)    sw.dF.noalias() += f * sw.dforce.transpose();
                sw.tmp3.noalias() = sd.R.transpose() * sw.dF;
                sw.tmp3.noalias() += skew(fb) * sd.J.topRows<3>();
                sd.dW.topRows<3>().noalias() += skew(d) * sw.tmp3;
                sd.dW.bottomRows<3>() += sw.tmp3;
            }
        }

        // Into the slots, in the joint's tip frame and ID's sign (minus the load).
        const size_t base = static_cast<size_t>(model.num_point_wrenches() + 2 * model.num_loop_closures());
        for (size_t s = 0; s < model.routing_stations.size(); ++s)
        {
            const RoutingStation& st = model.routing_stations[s];
            if (st.slot < 0) continue;
            const StraightData::Station& sd = sw.stations[s];
            LinkageData::AppliedWrench& w = data.applied_wrenches[base + static_cast<size_t>(st.slot)];
            if (st.has_offset) w.F.noalias() = -(st.Adoffinv.transpose() * sd.W);
            else              w.F = -sd.W;
            if (jacobians)
            {
                if (st.has_offset)
                {
                    const Matrix6d neg_co_Ad = -st.Adoffinv.transpose(); // fixed size: no temporary of dW's size
                    w.dF_dq.noalias() = neg_co_Ad * sd.dW;
                }
                else
                    w.dF_dq = -sd.dW;
            }
            w.pending = true;
            w.has_jacobian = jacobians;
        }
    }

    void add_straight_actuation_matrix(const Linkage& model, LinkageData& data)
    {
        if (model.straight_actuators.empty()) return;
        compute_straight_actuator_geometry(model, data);
        StraightData& sw = data.straight;
        auto& B = data.B;

        for (size_t a = 0; a < model.straight_actuators.size(); ++a)
        {
            const StraightActuator& sa = model.straight_actuators[a];
            for (int j : sa.joints) sw.C[static_cast<size_t>(j)].setZero();

            // Unit point forces f_i as wrenches at their stations' joints (tip frame);
            // a station on the ancestor (or the ground) moves with it: nothing to carry.
            for (int i = 0; i < static_cast<int>(sa.points.size()); ++i)
            {
                const RoutingStation& st = model.routing_stations[static_cast<size_t>(sa.stations[static_cast<size_t>(i)])];
                if (st.joint < 0 || st.joint == sa.ancestor) continue;
                const StraightData::Station& sd = sw.stations[static_cast<size_t>(sa.stations[static_cast<size_t>(i)])];
                const Vector3d fb = sd.R.transpose() * point_direction(sw, sa, i);
                Vector6d W;
                W << sa.points[static_cast<size_t>(i)].d.cross(fb), fb;
                if (st.has_offset) sw.C[static_cast<size_t>(st.joint)].noalias() += st.Adoffinv.transpose() * W;
                else              sw.C[static_cast<size_t>(st.joint)] += W;
            }

            // Projection, children first: tau_alpha = S_alpha^T Ad*_{g_alpha} C_alpha.
            VectorXd& col = sw.col[a];
            col.setZero();
            for (size_t k = 0; k < sa.joints.size(); ++k)
            {
                const int j = sa.joints[k];
                const Linkage::JointNode& jn = model.joints[static_cast<size_t>(j)];
                const LinkageData::LocalKinematics& loc = data.joints[static_cast<size_t>(j)].local;
                const Vector6d W = loc.Adginv.transpose() * sw.C[static_cast<size_t>(j)];
                if (sa.joint_col[k] >= 0)
                    col.segment(sa.joint_col[k], jn.n_dof).noalias() += loc.S.transpose() * W;
                if (jn.parent_joint != sa.ancestor && jn.parent_joint != Linkage::NO_PARENT)
                    sw.C[static_cast<size_t>(jn.parent_joint)].noalias() += jn.Adoffinv.transpose() * W;
            }

            if (sa.input_index >= 0)
                for (const auto& b : sa.blocks)
                    B.block(b.q_start, sa.input_index, b.n, 1) += col.segment(b.col, b.n);
        }
    }

    void add_straight_cable_stiffness(const Linkage& model, LinkageData& data, double scale, Ref<MatrixXd> H)
    {
        StraightData& sw = data.straight;
        for (size_t a = 0; a < model.straight_actuators.size(); ++a)
        {
            const StraightActuator& sa = model.straight_actuators[a];
            if (!taut(sa, sw.length(static_cast<Index>(a)))) continue;
            const VectorXd& col = sw.col[a];
            const double c = scale * sa.stiffness;
            for (const auto& bi : sa.blocks)
                for (const auto& bj : sa.blocks)
                    H.block(bi.q_start, bj.q_start, bi.n, bj.n).noalias() +=
                        c * (col.segment(bi.col, bi.n) * col.segment(bj.col, bj.n).transpose());
        }
    }

    void straight_actuator_world_points(const Linkage& model, const LinkageData& data, int a,
                                     std::vector<Vector3d>& out)
    {
        const StraightActuator& sa = model.straight_actuators[static_cast<size_t>(a)];
        out.resize(sa.points.size());
        for (size_t i = 0; i < sa.points.size(); ++i)
            out[i] = data.straight.r[static_cast<size_t>(sa.point_offset) + i];
    }
} // namespace sorosimpp
