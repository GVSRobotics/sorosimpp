// Inverse dynamics, mass matrix, gravity force and forward dynamics.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>

using namespace sorosimpp;

int main()
{
    // Two revolute joints and a soft tip.
    LoadedRobot robot = load_robot(MODELS_DIR "robots/limited_pendulum/limited_pendulum.urdf");
    const Linkage& model = robot.linkage;
    LinkageData data(model);

    data.q.setConstant(0.1);
    data.qd.setConstant(0.2);
    std::cout << "dof " << model.dof() << "\n";
    std::cout << "gravity force: " << gravity_forces(model, data).transpose() << "\n";
    std::cout << "mass matrix:\n" << mass_matrix(model, data) << "\n";

    // Equation of motion: ID(q, qd, qdd) = tau, with tau = B u - K q - D qd.
    forward_dynamics(model, data); // sets data.qdd and data.tau
    std::cout << "qdd: " << data.qdd.transpose() << "\n";

    const VectorXd tau = data.tau;
    inverse_dynamics(model, data); // sets data.ID from q, qd, qdd
    std::cout << "|ID - tau| = " << (data.ID - tau).norm() << "\n";
}
