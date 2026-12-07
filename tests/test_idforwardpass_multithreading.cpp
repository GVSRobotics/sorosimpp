// Multithreaded joint kinematics (Linkage::is_joints_multithreaded): the same result
// as the sequential pass, and no heap allocation. The timings are in
// benchmarks/bench_forward_pass_multithreading.cpp.
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "check.hpp"
#include "demo_chain.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>

// Counts the heap allocations made while g_counting_allocs is set (AllocGuard).
namespace
{
    std::atomic<bool> g_counting_allocs{false};
    std::atomic<long long> g_n_allocs{0};
}
void* operator new(std::size_t sz)
{
    if(g_counting_allocs.load(std::memory_order_relaxed))
        g_n_allocs.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz);
    if(!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return operator new(sz); }
void operator delete[](void* p) noexcept { operator delete(p); }
void operator delete[](void* p, std::size_t sz) noexcept { operator delete(p, sz); }

using namespace Eigen;
using namespace sorosimpp;

namespace
{
    constexpr double TOL = 1.0e-9; // no reduction across joints: the two must match exactly

    void require_near(const MatrixXd& actual, const MatrixXd& expected,
                     double tol, const std::string& message)
    {
        require(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
                message + " size mismatch");
        const double err = (actual - expected).cwiseAbs().maxCoeff();
        if(err > tol)
            throw std::runtime_error(message + " max error = " + std::to_string(err));
    }

    // Scoped allocation counter.
    struct AllocGuard
    {
        AllocGuard()  { g_n_allocs.store(0, std::memory_order_relaxed); g_counting_allocs.store(true, std::memory_order_relaxed); }
        ~AllocGuard() { g_counting_allocs.store(false, std::memory_order_relaxed); }
        long long count() const { return g_n_allocs.load(std::memory_order_relaxed); }
    };

    // No heap allocation in a steady-state call, sequential or multithreaded.
    void check_allocation_free()
    {
        Linkage chain = build_chain_linkage(10);
        LinkageData data(chain);
        set_chain_state(data);

        for(bool mt : {false, true})
        {
            chain.is_joints_multithreaded = mt;
            // One-time work (thread pool creation) happens here, not counted.
            for(int i = 0; i < 20; ++i)
                inverse_dynamics_forward_jacobian(chain, data);

            long long worst = 0;
            for(int i = 0; i < 10; ++i)
            {
                AllocGuard guard;
                inverse_dynamics_forward_jacobian(chain, data);
                worst = std::max(worst, guard.count());
            }
            std::cout << "[info] allocations across 10 steady-state calls (is_joints_multithreaded="
                      << (mt ? "true):" : "false):") << " worst-of-10 = " << worst << "\n";
            require(worst == 0, std::string("inverse_dynamics_forward_jacobian allocated memory on a "
                    "steady-state call (is_joints_multithreaded=") + (mt ? "true)" : "false)"));
        }
        std::cout << "[ok] inverse_dynamics_forward_jacobian allocates nothing once warmed up "
                     "(sequential and multithreaded)\n";
    }

    // Each thread writes only its own joints, so multithreaded and sequential
    // must match exactly.
    void check_multithreading()
    {
        for(int n_rods : {5, 30})
        {
            Linkage chain = build_chain_linkage(n_rods);
            LinkageData seq(chain);
            set_chain_state(seq);
            LinkageData par(chain);
            par.q = seq.q;
            par.qd = seq.qd;
            par.qdd = seq.qdd;

            chain.is_joints_multithreaded = false;
            inverse_dynamics_forward_jacobian(chain, seq);
            chain.is_joints_multithreaded = true;
            inverse_dynamics_forward_jacobian(chain, par);

            for(int j = 0; j < chain.num_joints(); ++j)
            {
                const std::string tag = "n_rods=" + std::to_string(n_rods) + " joint " + std::to_string(j);
                require_near(par.joints[j].global.J, seq.joints[j].global.J, TOL, tag + " J (multithreaded)");
                require_near(par.joints[j].global.R, seq.joints[j].global.R, TOL, tag + " R (multithreaded)");
                require_near(par.joints[j].global.A, seq.joints[j].global.A, TOL, tag + " A (multithreaded)");
            }
        }
        std::cout << "[ok] is_joints_multithreaded matches sequential exactly\n";
    }
}

int main()
try
{
    check_multithreading();
    check_allocation_free();
    std::cout << "test_idforwardpass_multithreading: all checks passed\n";
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << "test_idforwardpass_multithreading FAILED: " << e.what() << std::endl;
    return 1;
}
