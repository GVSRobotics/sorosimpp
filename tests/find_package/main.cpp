// consumer <robot file>: rolls the robot out for 0.1 s.
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <iostream>

int main(int argc, char** argv)
{
    if (argc < 2) return 2;
    sorosimpp::LoadedRobot robot = sorosimpp::load_robot(argv[1]);
    sorosimpp::LinkageData data(robot.linkage);
    sorosimpp::Trajectory trajectory;
    sorosimpp::StepOptions options;
    options.dt = 1.0e-3;
    sorosimpp::rollout(robot.linkage, nullptr, data, 0.1, sorosimpp::StepInputs(), options, trajectory);
    std::cout << "dof " << robot.linkage.dof() << ", |q| = " << data.q.norm() << "\n";
    return data.q.allFinite() ? 0 : 1;
}
