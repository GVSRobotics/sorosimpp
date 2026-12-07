// Timings of the inverse-dynamics passes on the demo linkage.
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "demo_linkage.hpp"

#include <chrono>
#include <iostream>

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    void time_forward(const Linkage& model)
    {
        LinkageData data(model);
        for(int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.02*(i + 1) - 0.05;
        for(int i = 0; i < data.qd.size(); ++i)
            data.qd(i) = 0.03*(i + 1);
        for(int i = 0; i < data.qdd.size(); ++i)
            data.qdd(i) = -0.01*(i + 1);

        constexpr int warmup = 1000;
        constexpr int repeats = 50000;

        for(int i = 0; i < warmup; ++i)
            inverse_dynamics_forward(model, data);
        auto start = std::chrono::steady_clock::now();
        for(int i = 0; i < repeats; ++i)
            inverse_dynamics_forward(model, data);
        auto end = std::chrono::steady_clock::now();
        const double kin_us =
            std::chrono::duration<double, std::micro>(end - start).count()/repeats;

        for(int i = 0; i < warmup; ++i)
            inverse_dynamics_forward_jacobian(model, data);
        start = std::chrono::steady_clock::now();
        for(int i = 0; i < repeats; ++i)
            inverse_dynamics_forward_jacobian(model, data);
        end = std::chrono::steady_clock::now();
        const double jac_us =
            std::chrono::duration<double, std::micro>(end - start).count()/repeats;

        std::cout << "[info] dof=" << model.dof() << " n_joints=" << model.num_joints()
                  << " n_rods=" << model.num_rods() << " n_act=" << model.num_actuators() << "\n";
        std::cout << "[time] inverse_dynamics_forward:          " << kin_us << " us/call (" << repeats << " calls)\n";
        std::cout << "[time] inverse_dynamics_forward_jacobian:  " << jac_us << " us/call (" << repeats << " calls)\n";
    }

    void time_backward(const Linkage& model)
    {
        LinkageData data(model);
        for(int i = 0; i < data.q.size(); ++i)
            data.q(i) = 0.02*(i + 1) - 0.05;
        for(int i = 0; i < data.qd.size(); ++i)
            data.qd(i) = 0.03*(i + 1);
        for(int i = 0; i < data.qdd.size(); ++i)
            data.qdd(i) = -0.01*(i + 1);

        constexpr int warmup = 1000;
        constexpr int repeats = 50000;

        inverse_dynamics_forward(model, data);
        for(int i = 0; i < warmup; ++i) inverse_dynamics_backward(model, data);
        auto start = std::chrono::steady_clock::now();
        for(int i = 0; i < repeats; ++i) inverse_dynamics_backward(model, data);
        auto end = std::chrono::steady_clock::now();
        const double id_us = std::chrono::duration<double, std::micro>(end - start).count()/repeats;

        inverse_dynamics_forward_jacobian(model, data);
        for(int i = 0; i < warmup; ++i) inverse_dynamics_backward_jacobian(model, data);
        start = std::chrono::steady_clock::now();
        for(int i = 0; i < repeats; ++i) inverse_dynamics_backward_jacobian(model, data);
        end = std::chrono::steady_clock::now();
        const double jac_us = std::chrono::duration<double, std::micro>(end - start).count()/repeats;

        std::cout << "[info] dof=" << model.dof() << " n_joints=" << model.num_joints() << "\n";
        std::cout << "[time] inverse_dynamics_backward:          " << id_us << " us/call (" << repeats << " calls)\n";
        std::cout << "[time] inverse_dynamics_backward_jacobian:  " << jac_us << " us/call (" << repeats << " calls)\n";
    }
}

int main()
{
    DemoLinkage demo = build_demo_linkage();
    time_forward(demo.S);
    time_backward(demo.S);
    return 0;
}
