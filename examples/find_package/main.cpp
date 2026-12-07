// my_controller <world file>: closes the gripper of the tutorial robot around a ball with
// a controller that holds the jaw's contact force.
#include "sorosimpp/sorosimpp.hpp"

#include <algorithm>
#include <iostream>

using namespace sorosimpp;

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::cerr << "usage: my_controller <world file>\n";
        return 2;
    }
    Simulation sim(argv[1]);
    const int grip = sim.world().robot("finger").joint("grip").u; // the gripper's torque (N m)
    const double target = 2.0;                                    // contact force of the jaw (N)

    double command = 0.0; // the torque, and the state of the controller
    sim.inputs().inputs = [&](double, GeneralizedData& d)
    {
        d.u.setZero();
        d.u(grip) = command;
    };

    while (sim.time() < 1.0)
    {
        // Integral control of the contact force, from the last step's contacts.
        const double force = sim.contact_wrench("finger/jaw").tail<3>().norm();
        command = std::clamp(command + 0.2 * sim.options().dt * (target - force), 0.0, 0.2);
        sim.step();
    }

    std::cout << "gripper torque " << command << " N m, " << sim.contacts().size() << " contacts\n";
    for (const ContactForceSample& c : sim.contacts())
        std::cout << "  at " << c.point.transpose() << " m: " << c.force.norm() << " N\n";
    return 0;
}
