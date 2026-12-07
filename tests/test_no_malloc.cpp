// The step is malloc-free: after warm-up steps, step() makes no heap allocation
// (global operator new counted) for every row kind -- closures, bilateral and
// unilateral cables, joint limits, contacts -- under each integrator and solver.

#include "sorosimpp/Simulation.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include "check.hpp"
#ifdef __linux__
#include <dlfcn.h>
#include <cstring>
#endif

using namespace std;

namespace
{
    std::atomic<bool> counting{false};
    std::atomic<long> allocations{0};

    // Only the engine's own allocations are counted. Shared libraries (Coal) share this
    // operator new on Linux, so the caller tells them apart; on Windows they have their own.
    void count([[maybe_unused]] void* caller)
    {
        if (!counting.load(std::memory_order_relaxed)) return;
#ifdef __linux__
        Dl_info info;
        if (dladdr(caller, &info) && info.dli_fname && std::strstr(info.dli_fname, "libcoal")) return;
#endif
        allocations.fetch_add(1, std::memory_order_relaxed);
    }

    void* allocate(std::size_t n, void* caller)
    {
        count(caller);
        if (void* p = std::malloc(n ? n : 1)) return p;
        throw std::bad_alloc();
    }
    void* allocate_aligned(std::size_t n, std::size_t a, void* caller)
    {
        count(caller);
#ifdef _MSC_VER
        if (void* p = _aligned_malloc(n ? n : 1, a)) return p;
#else
        if (void* p = std::aligned_alloc(a, ((n ? n : 1) + a - 1) / a * a)) return p;
#endif
        throw std::bad_alloc();
    }
    void release_aligned(void* p)
    {
#ifdef _MSC_VER
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
}

#ifdef __linux__
#define CALLER __builtin_return_address(0)
#else
#define CALLER nullptr
#endif

void* operator new(std::size_t n) { return allocate(n, CALLER); }
void* operator new[](std::size_t n) { return allocate(n, CALLER); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { try { return allocate(n, CALLER); } catch (...) { return nullptr; } }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { try { return allocate(n, CALLER); } catch (...) { return nullptr; } }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, static_cast<std::size_t>(a), CALLER); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, static_cast<std::size_t>(a), CALLER); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

using namespace sorosimpp;
using namespace Eigen;

namespace
{
    const std::string ROOT = ROOT_DIR;

    // Allocations in `measured` steps after `warmup` steps from the model's rest state.
    long count_steps(const Linkage& model, const CollisionModel* cm, const StepOptions& opt, const StepInputs& in,
                    int warmup, int measured, LinkageData& data, bool* rows_active = nullptr)
    {
        StepWorkspace ws(model, cm, opt);
        double t = 0.0;
        for (int k = 0; k < warmup; ++k, t += opt.dt)
            require(step(model, cm, data, ws, t, in, opt), "warm-up step");
        allocations = 0;
        counting = true;
        bool ok = true;
        for (int k = 0; k < measured && ok; ++k, t += opt.dt)
            ok = step(model, cm, data, ws, t, in, opt);
        counting = false;
        require(ok, "measured step");
        if (rows_active)
            *rows_active = ws.contact.n_active > 0
                       || (data.joint_limit_force.size() > 0 && data.joint_limit_force.cwiseAbs().maxCoeff() > 0.0);
        return allocations.load();
    }

    int failures = 0;
    void report(const std::string& name, long n)
    {
        std::cout << "  " << name << ": " << n << " allocations\n";
        if (n != 0) ++failures;
    }

    const char* name(Integrator i) { return i == Integrator::ImplicitEuler ? "implicit" : "IMEX"; }
    const char* name(ConstraintSolver m) { return m == ConstraintSolver::NcpAdmm ? "NCP" : "ICF"; }

    // Closures + a motion-controlled crank, contact-free.
    void closures()
    {
        LoadedWorld world = load_world(ROOT + "/tests/worlds/closed_chain_crank.world");
        const int crank = world.linkage.dof_partition.driven_dofs.front();
        StepInputs in;
        in.q_cmd = [crank](double t, VectorXd& q) { q(crank) = 0.5 * t; };
        for (Integrator integrator : {Integrator::ImplicitEuler, Integrator::Imex})
        {
            StepOptions opt;
            opt.integrator = integrator;
            LinkageData d(world.linkage);
            report(std::string("closures, ") + name(integrator), count_steps(world.linkage, nullptr, opt, in, 5, 50, d));
        }
    }

    // A length-controlled cable: bilateral (equality) and unilateral (inequality).
    void cables()
    {
        for (LineActuatorControl mode : {LineActuatorControl::LengthBilateral, LineActuatorControl::LengthUnilateral})
        {
            HurdfOptions no_gravity;
            no_gravity.gravity.setZero();
            auto loaded = load_robot(ROOT + "/models/robots/length_tendon/length_tendon.urdf", no_gravity);
            Linkage& m = loaded.linkage;
            const int u = m.dof_partition.length_inputs.front();
            m.set_line_actuator_control(u, mode);
            StepInputs in;
            in.displacement_command = [u](double t, VectorXd& y) { y(u) = 0.002 * t; };
            const bool bilateral = mode == LineActuatorControl::LengthBilateral;
            for (Integrator integrator : {Integrator::ImplicitEuler, Integrator::Imex})
                for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
                {
                    if (bilateral && method == ConstraintSolver::IcfLagged) continue; // no inequality row
                    if (!bilateral && integrator == Integrator::ImplicitEuler) continue; // IMEX + solve
                    StepOptions opt;
                    opt.integrator = integrator;
                    opt.imex.solver.method = method;
                    LinkageData d(m);
                    report(std::string(bilateral ? "bilateral cable, " : "unilateral cable, ") + name(integrator)
                               + (bilateral ? "" : std::string(", ") + name(method)),
                           count_steps(m, nullptr, opt, in, 5, 50, d));
                }
        }
    }

    // Joint limits: far (equality-only steps) and on the bound (inequality rows).
    void limits()
    {
        HurdfOptions limits;
        limits.joint_limits = true;
        auto loaded = load_robot(ROOT + "/models/robots/limited_pendulum/limited_pendulum.urdf", limits);
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
        {
            StepOptions opt;
            opt.integrator = Integrator::Imex;
            opt.imex.solver.method = method;
            LinkageData d(loaded.linkage);
            bool active = false;
            report(std::string("joint limits, ") + name(method),
                   count_steps(loaded.linkage, nullptr, opt, {}, 400, 300, d, &active));
            require(active, "a limit is loaded during the measured steps");
        }
    }

    // Contacts: a soft rod dropped on the floor, while in contact.
    void contacts()
    {
        LoadedWorld world = load_world(ROOT + "/models/worlds/soft_rod_drop.world");
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
        {
            StepOptions opt;
            opt.integrator = Integrator::Imex; // contact: IMEX only
            if (world.physics.timestep) opt.dt = *world.physics.timestep;
            opt.imex.contact = world.contact;
            opt.imex.solver.method = method;
            LinkageData d(world.linkage);
            bool active = false;
            report(std::string("contacts, ") + name(method),
                   count_steps(world.linkage, &world.collision, opt, {}, 600, 300, d, &active));
            require(active, "contacts are active during the measured steps");
        }
    }
}

namespace
{
    // Contacts with motion-controlled joints: the quadruped standing on its feet,
    // joints held at their start position.
    void prescribed_contacts()
    {
        WorldOptions wo;
        wo.package_dirs = {ROOT + "/models/robots"};
        LoadedWorld world = load_world(ROOT + "/models/worlds/a1_trot.world", wo);
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
        {
            StepOptions opt;
            opt.integrator = Integrator::Imex; // contact: IMEX only
            if (world.physics.timestep) opt.dt = *world.physics.timestep;
            opt.imex.contact = world.contact;
            opt.imex.solver.method = method;
            LinkageData d(world.linkage);
            const RobotInfo& a1 = world.robot("a1");
            for (const char* leg : {"FR", "FL", "RR", "RL"})
            {
                d.q(a1.joint(std::string(leg) + "_thigh_joint").q) = 0.8;
                d.q(a1.joint(std::string(leg) + "_calf_joint").q) = -1.6;
            }
            const VectorXd hold = d.q;
            const std::vector<int> known = world.linkage.dof_partition.driven_dofs;
            StepInputs in;
            in.q_cmd = [hold, known](double, VectorXd& q) { for (int k : known) q(k) = hold(k); };
            bool active = false;
            report(std::string("contacts + prescribed joints, ") + name(method),
                   count_steps(world.linkage, &world.collision, opt, in, 400, 200, d, &active));
            require(active, "feet in contact during the measured steps");
        }
    }
}

namespace
{
    // Contacts made and broken (the drop through its impact), NCP with Anderson
    // acceleration and the spectral penalty rule; ICF alongside. One warm-up solve
    // with contact sizes the Anderson history.
    void changing_contacts()
    {
        LoadedWorld world = load_world(ROOT + "/models/worlds/soft_rod_drop.world");
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
        {
            StepOptions opt;
            opt.integrator = Integrator::Imex; // contact: IMEX only
            if (world.physics.timestep) opt.dt = *world.physics.timestep;
            opt.imex.contact = world.contact;
            opt.imex.solver.method = method;
            opt.imex.solver.ncp.anderson_capacity = 8;
            opt.imex.solver.ncp.update_rule = NcpAdmmUpdateRule::Spectral;
            LinkageData d(world.linkage);
            d.q(1) = 0.5; // tilted: one end lands first
            StepWorkspace ws(world.linkage, &world.collision, opt);
            double t = 0.0;
            int warm = 0;
            for (; ws.contact.n_active == 0 && warm < 5000; ++warm, t += opt.dt)
                require(step(world.linkage, &world.collision, d, ws, t, {}, opt), "fall to the first contact");
            require(ws.contact.n_active > 0, "the rod reaches the floor");
            size_t lo = ws.contact.n_active, hi = lo;
            allocations = 0;
            counting = true;
            bool ok = true;
            for (int k = 0; k < 1500 && ok; ++k, t += opt.dt)
            {
                ok = step(world.linkage, &world.collision, d, ws, t, {}, opt);
                lo = std::min(lo, ws.contact.n_active);
                hi = std::max(hi, ws.contact.n_active);
            }
            counting = false;
            require(ok, "impact step");
            require(hi > lo, "the contact count changes during the measured steps");
            report(std::string("changing contacts (") + std::to_string(lo) + "-" + std::to_string(hi) + "), "
                       + name(method), allocations.load());
        }
    }
}

namespace
{
    // Simulation::step with contacts recorded and a moving external wrench.
    void simulation()
    {
        Simulation sim(ROOT + "/models/worlds/cube_drop.world");
        sim.run(0.5);
        const BodyFrame f = sim.world().frame("cube/" + sim.world().robots[0].root);
        allocations = 0;
        counting = true;
        for (int k = 0; k < 200; ++k)
        {
            sim.data().set_external_wrench(sim.model(), f.joint, f.offset, 0.001 * k * Vector6d::Ones());
            sim.step();
        }
        counting = false;
        require(!sim.contacts().empty(), "contacts recorded during the measured steps");
        report("Simulation, external wrench", allocations.load());
    }
}

int main()
{
    try
    {
        counting = true;
        ::operator delete(::operator new(1)); // a direct call: the compiler may drop a new expression
        counting = false;
        require(allocations == 1, "the allocation counter counts");
        closures();
        cables();
        limits();
        contacts();
        prescribed_contacts();
        changing_contacts();
        simulation();
        if (failures) throw std::runtime_error(std::to_string(failures) + " case(s) allocate inside step()");
        std::cout << "No-malloc tests passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
