// Analytical derivatives of the forward dynamics, against finite differences.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>

using namespace sorosimpp;

int main()
{
    LoadedRobot robot = load_robot(MODELS_DIR "robots/cable_arm/cable_arm.urdf");
    const Linkage& model = robot.linkage;
    const int n = model.dof(), m = model.num_actuators();
    LinkageData data(model);
    ForwardDynamicsWorkspace workspace;
    workspace.resize(model);

    const VectorXd q = VectorXd::LinSpaced(n, -0.3, 0.4);
    data.q = q;
    data.qd.setConstant(0.1);
    data.u.setConstant(-2.0);

    MatrixXd dqdd_dq(n, n), dqdd_dqd(n, n), dqdd_du(n, m);
    compute_forward_dynamics_jacobians(model, data, workspace, dqdd_dq, dqdd_dqd, dqdd_du);

    // Central differences of qdd(q).
    MatrixXd fd(n, n);
    const double h = 1.0e-6;
    for (int j = 0; j < n; ++j)
    {
        data.q = q;
        data.q(j) += h;
        fd.col(j) = forward_dynamics(model, data, workspace);
        data.q(j) -= 2.0 * h;
        fd.col(j) = (fd.col(j) - forward_dynamics(model, data, workspace)) / (2.0 * h);
    }
    const double error = (fd - dqdd_dq).norm() / dqdd_dq.norm();
    std::cout << "relative difference of dqdd/dq: " << error << "\n";
    return error < 1.0e-5 ? 0 : 1;
}
