#include "sorosimpp/algorithms/mechanics/InverseDynamics.hpp"

#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/constraints/LoopClosure.hpp"
#include "sorosimpp/algorithms/mechanics/PointWrench.hpp"
#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void inverse_dynamics(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward(model, data);
        compute_point_wrenches(model, data, /*jacobians=*/false);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/false);
        if (model.num_closure_rows() > 0)
            closure_constraints(model, data);
        inverse_dynamics_backward(model, data);
    }

    void inverse_dynamics_jacobian(const Linkage& model, LinkageData& data)
    {
        inverse_dynamics_forward_jacobian(model, data);
        compute_point_wrenches(model, data, /*jacobians=*/true);
        compute_straight_actuator_wrenches(model, data, /*jacobians=*/true);
        if (model.num_closure_rows() > 0)
            closure_jacobians(model, data);
        inverse_dynamics_backward_jacobian(model, data);
    }

    const MatrixXd& mass_matrix(const Linkage& model, LinkageData& data)
    {
        forward_pose_jacobian(model, data);
        backward_mass(model, data);
        return data.M;
    }

    const VectorXd& gravity_forces(const Linkage& model, LinkageData& data)
    {
        forward_pose(model, data);
        for (auto& wrench : data.applied_wrenches) wrench.pending = false; // none of them belongs to G
        backward_equilibrium(model, data);
        return data.ID;
    }
}
