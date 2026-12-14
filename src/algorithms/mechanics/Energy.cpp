#include "sorosimpp/algorithms/mechanics/Energy.hpp"

#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/math/LieBrary.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    Energy compute_energy(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward(model, data);
        Energy e;
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            if (node.is_frame) continue; // massless
            const LinkageData::GlobalKinematics& k = data.joints[j].global;
            const Vector6d h = (node.M + node.added_mass) * k.eta;
            e.kinetic += 0.5 * k.eta.dot(h);
            // M = [I, m c~; -m c~, m 1] at the tip frame: mass, and m c from the skew block.
            const double m = node.M.bottomRightCorner<3, 3>().trace() / 3.0;
            const Matrix3d mc = node.M.topRightCorner<3, 3>();
            const Vector3d mc_vec = 0.5 * Vector3d(mc(2, 1) - mc(1, 2), mc(0, 2) - mc(2, 0), mc(1, 0) - mc(0, 1));
            const Vector3d mp = m * k.g.topRightCorner<3, 1>() + k.g.topLeftCorner<3, 3>() * mc_vec;
            e.gravitational -= model.gravity_vector.dot(mp);
            for (const auto& sample : node.fluid_samples)
            {
                const Vector3d position =
                    k.g.topRightCorner<3, 1>() + k.g.topLeftCorner<3, 3>() * sample.position;
                e.gravitational += sample.displaced_mass * model.gravity_vector.dot(position);
            }
        }
        for (const Linkage::RodNode& rod : model.rods) // K is block diagonal over the rods
            for (int c = rod.q_start; c < rod.q_start + rod.n_dof; ++c)
                e.elastic += 0.5 * data.q(c) * model.K.col(c).segment(rod.q_start, rod.n_dof)
                                                   .dot(data.q.segment(rod.q_start, rod.n_dof));
        if (!model.straight_actuators.empty())
        {
            compute_straight_actuator_geometry(model, data);
            for (int a = 0; a < model.num_straight_actuators(); ++a)
            {
                const StraightActuator& sa = model.straight_actuators[a];
                const double stretch = data.straight.length(a) - sa.rest_length;
                if (sa.stiffness > 0.0 && stretch > 0.0)
                    e.elastic += 0.5 * sa.stiffness * stretch * stretch;
            }
        }
        return e;
    }

    Vector6d compute_momentum(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward(model, data);
        Vector6d h = Vector6d::Zero();
        for (int j = 0; j < model.num_joints(); ++j)
        {
            const Linkage::JointNode& node = model.joints[j];
            if (node.is_frame) continue;
            const LinkageData::GlobalKinematics& k = data.joints[j].global;
            const Vector6d body = node.M * k.eta;
            h.noalias() += co_Adjoint_SE3(k.g) * body;
        }
        return h;
    }
} // namespace sorosimpp
