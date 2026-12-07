// Minimal example: load a robot file, pull its first actuator, simulate 2 s, write a CSV file.
//
//   simulation [robot.urdf] [trajectory.csv]      (default: the three-section cable_arm)

#include <fstream>
#include <iostream>
#include <string>

#include "ModelsDir.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"

using namespace sorosimpp;

int main(int argc, char** argv)
{
    try
    {
        const std::string robot_file = argc > 1 ? argv[1] : (models_dir() / "robots" / "cable_arm" / "cable_arm.urdf").string();
        const std::string csv_file = argc > 2 ? argv[2] : "trajectory.csv";
        const LoadedRobot robot = load_robot(robot_file);
        const Linkage& model = robot.linkage;

        LinkageData data(model); // the state: at rest, undeformed
        data.q.setZero();
        data.qd.setZero();

        StepInputs inputs; // ramps the first actuator to 5 N of tension (u < 0 pulls)
        inputs.inputs = [](double t, GeneralizedData& g)
        {
            g.u.setZero();
            if (g.u.size() > 0) g.u(0) = -5.0 * std::min(1.0, t);
        };

        StepOptions options;
        options.dt = 0.001;
        options.integrator = Integrator::Imex;
        Trajectory trajectory;
        rollout(model, /*cm=*/nullptr, data, /*T_total=*/2.0, inputs, options, trajectory);

        std::ofstream csv(csv_file);
        const Eigen::IOFormat row(Eigen::FullPrecision, Eigen::DontAlignCols, ",", ",");
        for (Eigen::Index k = 0; k < trajectory.T.size(); ++k) // t, q, qd per line
            csv << trajectory.T(k) << ',' << trajectory.Q.col(k).format(row) << ',' << trajectory.Qd.col(k).format(row) << '\n';
        if (!csv) throw std::runtime_error("cannot write " + csv_file);
        std::cout << model.dof() << " coordinates, " << model.num_actuators() << " actuators; wrote " << csv_file << '\n';
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "simulation: " << e.what() << '\n';
        return 1;
    }
}
