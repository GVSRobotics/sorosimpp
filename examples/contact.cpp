// Contact: a soft rod falls on a floor.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>

using namespace sorosimpp;

int main()
{
    // The world file gives the floor, the contact material and the time step.
    Simulation sim(MODELS_DIR "worlds/soft_rod_drop.world");
    sim.options().imex.solver.method = ConstraintSolver::NcpAdmm; // rigid contact

    for (int k = 0; k < 6; ++k)
    {
        sim.run(0.1);
        const Vector6d wrench = sim.contact_wrench("rod/rod"); // [moment; force], world axes
        std::cout << "t = " << sim.time() << " s, " << sim.contacts().size()
                  << " contact points, force on the rod (N): " << wrench.tail<3>().transpose() << "\n";
    }
    for (const ContactForceSample& c : sim.contacts())
        std::cout << "contact at " << c.point.transpose() << " m, force on body B " << c.force.transpose() << " N\n";
}
