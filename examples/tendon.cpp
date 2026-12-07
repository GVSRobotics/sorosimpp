// A tendon-driven arm in time: the tendon forces are a function of time.
#include "sorosimpp/sorosimpp.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

using namespace sorosimpp;

int main()
{
    Simulation sim(MODELS_DIR "robots/cable_arm/cable_arm.urdf");
    sim.options().dt = 0.002;

    // Called every step: three tendons per segment, u < 0 pulls (N).
    sim.inputs().inputs = [](double t, GeneralizedData& d)
    {
        for (int i = 0; i < 3; ++i)
        {
            const double phase = 2.0 * M_PI * (t + i / 3.0);
            d.u(i) = -20.0 * std::max(0.0, std::sin(phase));
        }
    };

    for (int k = 0; k < 10; ++k)
    {
        sim.run(0.1);
        std::cout << "t = " << sim.time() << " s, tip (m): "
                  << sim.link_pose("segment2", 0.5).topRightCorner<3, 1>().transpose() << "\n";
    }
}
