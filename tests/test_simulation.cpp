// Simulation: a world file's settings, the same trajectory as step(), reset / save_state /
// load_state repeatability, contact results per link, and two threads on one const model.
#include "sorosimpp/sorosimpp.hpp"

#include "check.hpp"
#include <iostream>
#include <thread>

using namespace std;
using namespace Eigen;
using namespace sorosimpp;

namespace
{
    const string models = string(ROOT_DIR) + "/models/";

    // The same world through step(), as a user would write it without Simulation.
    VectorXd by_hand(const string& world, int steps)
    {
        LoadedWorld w = load_world(world);
        LinkageData data(w.linkage);
        const StepOptions opt = step_options(w);
        StepWorkspace ws(w.linkage, &w.collision, opt);
        double t = 0.0;
        for (int k = 0; k < steps; ++k, t += opt.dt)
            require(step(w.linkage, &w.collision, data, ws, t, {}, opt), "step failed");
        return data.q;
    }

    // q after `steps` steps from a state of its own, on a shared model.
    VectorXd trajectory(const LoadedWorld& w, double speed, int steps)
    {
        LinkageData data(w.linkage);
        data.qd = VectorXd::Constant(w.linkage.dof(), speed);
        const StepOptions opt = step_options(w);
        StepWorkspace ws(w.linkage, &w.collision, opt);
        double t = 0.0;
        for (int k = 0; k < steps; ++k, t += opt.dt)
            if (!step(w.linkage, &w.collision, data, ws, t, {}, opt)) return VectorXd();
        return data.q;
    }
}

int main()
{
    try
    {
        const string cube = models + "worlds/cube_drop.world";
        Simulation sim(cube);
        require(sim.options().dt == 0.0005 && sim.options().imex.broadphase_margin == 0.05
                    && sim.options().imex.contact.k == 6.0e5 && sim.options().integrator == Integrator::Imex
                    && sim.collision_model() != nullptr, "world settings applied");

        // Same steps as step(); repeatable after reset and from a saved state.
        sim.run(0.5); // past the first impact (0.75 m drop, 0.39 s)
        const VectorXd q1 = sim.q(), qd1 = sim.qd();
        require(q1 == by_hand(cube, 1000), "Simulation differs from step()");
        require(!sim.contacts().empty(), "the cube is on the floor");
        sim.reset();
        require(sim.time() == 0.0 && sim.q().isZero(0.0) && sim.contacts().empty(), "reset");
        sim.run(0.5);
        require(sim.q() == q1 && sim.qd() == qd1, "reset and rerun is not bit-identical");
        const SimulationState saved = sim.save_state();
        sim.run(0.1);
        sim.load_state(saved);
        sim.run(0.2);
        const VectorXd q2 = sim.q();
        sim.load_state(saved);
        sim.run(0.2);
        require(sim.q() == q2, "two runs from a saved state differ");

        // At rest the net contact force on the cube is its weight; the floor takes the opposite.
        sim.run(3.0);
        const double weight = -sim.model().gravity_vector.z() * [&] {
            double m = 0.0;
            for (const auto& j : sim.model().joints) m += j.M(3, 3);
            return m;
        }();
        const string link = sim.world().robots[0].root;
        const Vector6d net = sim.contact_wrench("cube/" + link);
        cout << "cube at rest: net force z " << net(5) << " N, weight " << weight << " N\n";
        require((net.tail<3>() - Vector3d(0, 0, weight)).norm() < 1e-3 * weight, "net contact force is the weight");
        require((net + sim.contact_wrench("floor")).norm() < 1e-9 * weight, "floor takes the opposite wrench");
        require(sim.contacts()[0].geometry_A >= 0 && sim.contacts()[0].geometry_B >= 0, "geometries recorded");
        const Matrix4d pose = sim.link_pose(link);
        expect_near(pose(2, 3), 0.05, "cube height at rest", 1e-2);
        require((sim.link_jacobian(link) * sim.qd() - sim.link_velocity(link)).norm() < 1e-12, "link Jacobian");

        // An upward external force above the weight lifts it, and clearing it drops it.
        sim.set_external_wrench(link, Vector3d(0, 0, 2 * weight));
        sim.run(0.3);
        require(sim.link_pose(link)(2, 3) > 0.2 && sim.link_velocity(link).norm() > 1.0, "external wrench lifts the cube");
        sim.clear_external_wrench();
        sim.run(1.0);
        require(sim.link_pose(link)(2, 3) < 0.2, "cleared external wrench");

        // A robot file: no contact, energy decreases or holds under damping.
        Simulation arm(models + "robots/cable_arm/cable_arm.urdf");
        require(arm.collision_model() == nullptr || arm.options().integrator == Integrator::Imex, "robot file");
        const double e0 = arm.energy().total();
        arm.run(0.2);
        require(arm.q().allFinite() && arm.energy().total() <= e0 + 1e-9, "damped arm gains no energy");

        // Two threads on one const model, separate data: the same as one thread.
        for (const string& world : {models + "worlds/soft_rod_drop.world", models + "worlds/parallel_platform.world"})
        {
            const LoadedWorld w = load_world(world);
            const VectorXd a = trajectory(w, 0.01, 60), b = trajectory(w, -0.02, 60);
            VectorXd ta, tb;
            thread one([&] { ta = trajectory(w, 0.01, 60); }), two([&] { tb = trajectory(w, -0.02, 60); });
            one.join();
            two.join();
            require(a.size() > 0 && a == ta && b == tb, "two threads differ from one: " + world);
        }

        cout << "[ok] Simulation\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
