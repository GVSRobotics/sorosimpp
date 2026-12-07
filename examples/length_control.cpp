// Length control: the tendon follows a commanded displacement; its force is solved.
#include "sorosimpp/sorosimpp.hpp"
#include "sorosimpp/algorithms/mechanics/Actuation.hpp"

#include <algorithm>
#include <iostream>

using namespace sorosimpp;

int main()
{
    // The first tendon of this rod has control="length" unilateral="true" in the file.
    Simulation sim(MODELS_DIR "robots/length_tendon/length_tendon.urdf");
    const int u = sim.model().dof_partition.length_inputs[0];

    // Reel in 5 mm during the first second. The displacement is y = l(q = 0) - l(q).
    sim.inputs().displacement_command = [u](double t, VectorXd& y) { y(u) = 0.005 * std::min(t, 1.0); };

    for (int k = 0; k < 6; ++k)
    {
        sim.run(0.25);
        sim.update_kinematics();
        compute_actuator_lengths(sim.model(), sim.data());
        std::cout << "t = " << sim.time() << " s, displacement "
                  << sim.data().actuator_reference_lengths(u) - sim.data().actuator_lengths(u)
                  << " m, tendon force " << sim.u()(u) << " N\n";
    }
}
