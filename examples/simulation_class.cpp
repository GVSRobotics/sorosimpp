// The Simulation class: settings, reset, saved states, energy.
#include "sorosimpp/sorosimpp.hpp"

#include <iostream>

using namespace sorosimpp;

int main()
{
    Simulation sim(MODELS_DIR "worlds/cube_drop.world");
    std::cout << "dof " << sim.model().dof() << ", step " << sim.options().dt << " s\n";

    sim.run(0.3); // falling
    const Energy e = sim.energy();
    std::cout << "t = " << sim.time() << " s: kinetic " << e.kinetic << " J, potential " << e.potential() << " J\n";

    // Two runs from a saved state are identical (load it before each run: the solver's
    // warm starts are not part of it).
    const SimulationState saved = sim.save_state();
    sim.load_state(saved);
    sim.run(0.5);
    const VectorXd first = sim.q();
    sim.load_state(saved);
    sim.run(0.5);
    std::cout << "repeated run differs by " << (sim.q() - first).norm() << "\n";

    // Again from the start, thrown sideways at 1 m/s. The free joint's coordinates are
    // [rotation; translation].
    VectorXd qd = VectorXd::Zero(6);
    qd(3) = 1.0;
    sim.set_initial_state(VectorXd::Zero(6), qd);
    sim.run(2.0);
    std::cout << "thrown: rests at " << sim.link_pose("cube").topRightCorner<3, 1>().transpose() << " m\n";
}
