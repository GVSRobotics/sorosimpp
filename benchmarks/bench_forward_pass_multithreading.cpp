// Timings of the multithreaded joint kinematics (Linkage::is_joints_multithreaded).
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "demo_chain.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <execution>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace Eigen;
using namespace sorosimpp;

namespace
{
    // Fixed-width table cells -- right-aligned numbers (so decimal points
    // line up column to column) and left-aligned headers of the SAME
    // width, instead of "\t"-separated fields (whose rendered width
    // depends on the terminal's tab stops and each number's digit count,
    // and drifts out of alignment the moment two rows differ in magnitude).
    std::string cell(double v, int width = 12, int prec = 3)
    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(prec) << v;
        std::string s = oss.str();
        if(static_cast<int>(s.size()) < width) s = std::string(width - s.size(), ' ') + s;
        return s;
    }
    std::string cell_int(long long v, int width = 8)
    {
        std::string s = std::to_string(v);
        if(static_cast<int>(s.size()) < width) s = std::string(width - s.size(), ' ') + s;
        return s;
    }
    std::string head(const std::string& s, int width)
    {
        return static_cast<int>(s.size()) < width ? s + std::string(width - s.size(), ' ') : s;
    }

    // A persistent thread pool shows up as one slow first call followed by
    // cheap, tightly clustered ones. Runs before any other parallel region.
    void time_thread_pool()
    {
#ifdef _OPENMP
        Linkage chain = build_chain_linkage(10);
        LinkageData data(chain);
        set_chain_state(data);
        chain.is_joints_multithreaded = true;

        auto t0 = std::chrono::steady_clock::now();
        inverse_dynamics_forward_jacobian(chain, data); // first-ever #pragma omp parallel region in this process
        auto t1 = std::chrono::steady_clock::now();
        const double first_call_us = std::chrono::duration<double, std::micro>(t1 - t0).count();

        constexpr int n = 200;
        std::vector<double> subsequent_us(n);
        for(int i = 0; i < n; ++i)
        {
            auto s = std::chrono::steady_clock::now();
            inverse_dynamics_forward_jacobian(chain, data);
            auto e = std::chrono::steady_clock::now();
            subsequent_us[i] = std::chrono::duration<double, std::micro>(e - s).count();
        }
        const double mean = std::accumulate(subsequent_us.begin(), subsequent_us.end(), 0.0)/n;
        double var = 0.0;
        for(double v : subsequent_us) var += (v - mean)*(v - mean);
        const double stddev = std::sqrt(var/n);

        std::cout << "[info] thread-pool persistence:\n"
                  << "[info]   first call        = " << cell(first_call_us, 10, 1) << " us\n"
                  << "[info]   steady-state mean  = " << cell(mean, 10, 1) << " us  (n=" << n << ")\n"
                  << "[info]   steady-state stddev= " << cell(stddev, 10, 1) << " us\n"
                  << "[info]   first / mean       = " << cell(first_call_us/mean, 10, 2) << "x\n"
                  << "[info]   stddev / mean      = " << cell(stddev/mean, 10, 2)
                  << "   (small => steady-state calls are NOT each independently paying\n"
                     "[info]                          thread-spawn cost, consistent with a pool created once and reused)\n";
#else
        std::cout << "[info] _OPENMP not defined -- skipping thread-pool persistence check\n";
#endif
    }

    // Sequential against multithreaded joint kinematics at a range of chain lengths.
    void time_multithreading()
    {
        // Isolate phase 1 (local step) from phase 2 (global propagation) by
        // replicating phase 1's own gather+kinematics_jacobians loop directly
        // here (ForwardPass.cpp's own loop is
        // file-local), sequential and OpenMP-parallel; phase 2's time is the
        // full pass minus phase 1. Per-joint output scratch, so parallel
        // iterations never write to the same memory.
        auto time_phase1 = [](const Linkage& chain, const LinkageData& data, bool parallel) -> double
        {
            const int n_joints = chain.num_joints();
            std::vector<VectorXd> q_local(n_joints), qd_local(n_joints), qdd_local(n_joints);
            std::vector<Matrix6Xd> Z(n_joints), Zd(n_joints), Zdd(n_joints),
                                   S(n_joints), Sd(n_joints), deta_dq(n_joints), detad_dq(n_joints);
            std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>> g(n_joints);
            std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>> eta(n_joints), etad(n_joints), Omega(n_joints);
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> T(n_joints), T_theta_coeff(n_joints);
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> ad_power_pool(5*n_joints);
            std::vector<Vector4d, Eigen::aligned_allocator<Vector4d>> f(n_joints);
            std::vector<double> theta(n_joints, 0.0);
            for(int j = 0; j < n_joints; ++j)
            {
                const int jdof = chain.joints[j].n_dof;
                q_local[j].resize(jdof); qd_local[j].resize(jdof); qdd_local[j].resize(jdof);
                Z[j].resize(DOF, jdof); Zd[j].resize(DOF, jdof); Zdd[j].resize(DOF, jdof);
                S[j].resize(DOF, jdof); Sd[j].resize(DOF, jdof);
                deta_dq[j].resize(DOF, jdof); detad_dq[j].resize(DOF, jdof);
            }

            auto step = [&](int j) {
                const Linkage::JointNode& node = chain.joints[j];
                q_local[j] = data.q.segment(node.q_start, node.n_dof);
                qd_local[j] = data.qd.segment(node.q_start, node.n_dof);
                qdd_local[j] = data.qdd.segment(node.q_start, node.n_dof);
                node.joint.kinematics_jacobians(q_local[j], qd_local[j], qdd_local[j],
                    g[j], eta[j], etad[j], Z[j], Zd[j], Zdd[j], S[j], Sd[j], deta_dq[j], detad_dq[j],
                    Omega[j], T[j], &ad_power_pool[5*j], f[j], theta[j], T_theta_coeff[j]);
            };

            constexpr int warmup = 10;
            constexpr int repeats = 50;

            if(parallel)
            {
                for(int i = 0; i < warmup; ++i)
                {
                    #pragma omp parallel for
                    for(int j = 0; j < n_joints; ++j) step(j);
                }
                auto start = std::chrono::steady_clock::now();
                for(int i = 0; i < repeats; ++i)
                {
                    #pragma omp parallel for
                    for(int j = 0; j < n_joints; ++j) step(j);
                }
                auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(end - start).count()/repeats;
            }
            else
            {
                for(int i = 0; i < warmup; ++i)
                    for(int j = 0; j < n_joints; ++j) step(j);
                auto start = std::chrono::steady_clock::now();
                for(int i = 0; i < repeats; ++i)
                    for(int j = 0; j < n_joints; ++j) step(j);
                auto end = std::chrono::steady_clock::now();
                return std::chrono::duration<double, std::micro>(end - start).count()/repeats;
            }
        };

#ifdef _OPENMP
        std::cout << "[info] omp_get_max_threads() = " << omp_get_max_threads()
                  << ", omp_get_num_procs() = " << omp_get_num_procs() << "\n";
#else
        std::cout << "[info] _OPENMP not defined -- #pragma omp is a no-op, this run is sequential regardless of is_joints_multithreaded\n";
#endif
        std::cout << "[info] " << head("n_rods", 8) << head("n_joints", 10) << head("dof", 8)
                  << head("phase1_seq", 12) << head("phase1_par", 12) << head("phase1x", 10)
                  << head("phase2(~)", 12) << head("total_seq", 12) << head("total_cap", 12)
                  << head("totalx", 10) << head("total_par28", 14) << head("totalx28", 10) << "\n";
        for(int n_rods = 1; n_rods <= 20; ++n_rods)
        {
            Linkage chain = build_chain_linkage(n_rods);
            LinkageData data(chain);
            set_chain_state(data);

            constexpr int warmup = 10;
            constexpr int repeats = 50;

            chain.is_joints_multithreaded = false;
            for(int i = 0; i < warmup; ++i) inverse_dynamics_forward_jacobian(chain, data);
            auto start = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i) inverse_dynamics_forward_jacobian(chain, data);
            auto end = std::chrono::steady_clock::now();
            const double total_seq = std::chrono::duration<double, std::micro>(end - start).count()/repeats;

            chain.is_joints_multithreaded = true;
            for(int i = 0; i < warmup; ++i) inverse_dynamics_forward_jacobian(chain, data);
            start = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i) inverse_dynamics_forward_jacobian(chain, data);
            end = std::chrono::steady_clock::now();
            const double total_par = std::chrono::duration<double, std::micro>(end - start).count()/repeats;

            // Same, with 28 threads.
            double total_par28 = total_par;
#ifdef _OPENMP
            const int saved_threads = chain.n_joint_threads;
            chain.n_joint_threads = 28;
            for(int i = 0; i < warmup; ++i) inverse_dynamics_forward_jacobian(chain, data);
            start = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i) inverse_dynamics_forward_jacobian(chain, data);
            end = std::chrono::steady_clock::now();
            total_par28 = std::chrono::duration<double, std::micro>(end - start).count()/repeats;
            chain.n_joint_threads = saved_threads;
#endif

            const double phase1_seq = time_phase1(chain, data, false);
            const double phase1_par = time_phase1(chain, data, true);
            const double phase2_approx = 0.5*((total_seq - phase1_seq) + (total_par - phase1_par));

            std::cout << "[info] " << cell_int(n_rods, 8) << cell_int(chain.num_joints(), 10) << cell_int(chain.dof(), 8)
                      << cell(phase1_seq, 12) << cell(phase1_par, 12) << cell(phase1_seq/phase1_par, 9) << "x "
                      << cell(phase2_approx, 12)
                      << cell(total_seq, 12) << cell(total_par, 12) << cell(total_seq/total_par, 9) << "x "
                      << cell(total_par28, 13) << cell(total_seq/total_par28, 9) << "x\n";
        }

        // Thread count sweep at a fixed large joint count.
#ifdef _OPENMP
        {
            Linkage chain = build_chain_linkage(30);
            LinkageData data(chain);
            set_chain_state(data);
            const double phase1_seq = time_phase1(chain, data, false);

            std::cout << "\n[info] thread-count sweep at n_rods=30 (" << chain.num_joints()
                      << " joints, " << chain.dof() << " dof), phase1_seq="
                      << cell(phase1_seq, 0, 1) << " us\n";
            std::cout << "[info] " << head("n_threads", 11) << head("phase1_par", 12) << head("phase1x", 10) << "\n";
            for(int k : {1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32})
            {
                omp_set_num_threads(k);
                const double phase1_par = time_phase1(chain, data, true);
                std::cout << "[info] " << cell_int(k, 11) << cell(phase1_par, 12) << cell(phase1_seq/phase1_par, 9) << "x\n";
            }
        }
#endif
    }

    // The joint count from which parallelizing phase 1 pays off, at fixed worker
    // counts: the default of Linkage::min_joints_to_multithread.
    void time_parallel_threshold()
    {
#ifdef _OPENMP
        static constexpr int WORKER_COUNTS[] = {2, 4, 8, 16};
        constexpr int warmup = 500;
        constexpr int repeats = 5000;

        std::cout << "\n[info] parallel-threshold sweep (serial vs fixed worker counts, "
                  << repeats << " repeats/" << warmup << " warmup)\n";
        std::cout << "[info] " << head("n_rods", 8) << head("n_joints", 10) << head("dof", 6)
                  << head("serial_us", 12) << head("w2_us", 10) << head("w4_us", 10)
                  << head("w8_us", 10) << head("w16_us", 10) << head("best_w", 8) << head("speedup", 10) << "\n";
        for(int n_rods : {1, 2, 3, 4, 5, 6, 8, 10})
        {
            Linkage chain = build_chain_linkage(n_rods);
            LinkageData data(chain);
            set_chain_state(data);

            chain.is_joints_multithreaded = false;
            for(int i = 0; i < warmup; ++i) inverse_dynamics_forward_jacobian(chain, data);
            auto t0 = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i) inverse_dynamics_forward_jacobian(chain, data);
            auto t1 = std::chrono::steady_clock::now();
            const double serial_us = std::chrono::duration<double, std::micro>(t1 - t0).count()/repeats;

            chain.is_joints_multithreaded = true;
            double worker_us[4];
            for(int wi = 0; wi < 4; ++wi)
            {
                chain.n_joint_threads = WORKER_COUNTS[wi];
                for(int i = 0; i < warmup; ++i) inverse_dynamics_forward_jacobian(chain, data);
                auto s = std::chrono::steady_clock::now();
                for(int i = 0; i < repeats; ++i) inverse_dynamics_forward_jacobian(chain, data);
                auto e = std::chrono::steady_clock::now();
                worker_us[wi] = std::chrono::duration<double, std::micro>(e - s).count()/repeats;
            }
            chain.n_joint_threads = 8;

            double best_us = serial_us;
            int best_workers = 1;
            for(int wi = 0; wi < 4; ++wi)
                if(worker_us[wi] < best_us) { best_us = worker_us[wi]; best_workers = WORKER_COUNTS[wi]; }

            std::cout << "[info] " << cell_int(n_rods, 8) << cell_int(chain.num_joints(), 10) << cell_int(chain.dof(), 6)
                      << cell(serial_us, 12) << cell(worker_us[0], 10) << cell(worker_us[1], 10)
                      << cell(worker_us[2], 10) << cell(worker_us[3], 10)
                      << cell_int(best_workers, 8) << cell(serial_us/best_us, 9) << "x\n";
        }
#else
        std::cout << "[info] _OPENMP not defined -- skipping parallel-threshold sweep\n";
#endif
    }

    // OpenMP against std::execution::par on the same phase-1 work. GCC and Clang
    // need TBB for the latter.
    void time_openmp_vs_parallel_stl()
    {
        constexpr int warmup = 500;
        constexpr int repeats = 5000;

        std::cout << "\n[info] OpenMP vs std::execution::par (phase 1 only, "
                  << repeats << " repeats/" << warmup << " warmup)\n";
        std::cout << "[info] " << head("n_rods", 8) << head("n_joints", 10)
                  << head("serial_us", 12) << head("omp_us", 10) << head("par_stl_us", 12)
                  << head("omp_x", 9) << head("par_stl_x", 9) << "\n";

        for(int n_rods : {2, 8, 30})
        {
            Linkage chain = build_chain_linkage(n_rods);
            LinkageData data(chain);
            set_chain_state(data);
            const int n_joints = chain.num_joints();

            // Preallocated scratch, same layout as time_phase1 above --
            // shared across all three variants (serial/OpenMP/parallel
            // STL) so none pays an allocation cost the others don't.
            std::vector<VectorXd> q_local(n_joints), qd_local(n_joints), qdd_local(n_joints);
            std::vector<Matrix6Xd> Z(n_joints), Zd(n_joints), Zdd(n_joints),
                                   S(n_joints), Sd(n_joints), deta_dq(n_joints), detad_dq(n_joints);
            std::vector<Matrix4d, Eigen::aligned_allocator<Matrix4d>> g(n_joints);
            std::vector<Vector6d, Eigen::aligned_allocator<Vector6d>> eta(n_joints), etad(n_joints), Omega(n_joints);
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> T(n_joints), T_theta_coeff(n_joints);
            std::vector<Matrix6d, Eigen::aligned_allocator<Matrix6d>> ad_power_pool(5*n_joints);
            std::vector<Vector4d, Eigen::aligned_allocator<Vector4d>> f(n_joints);
            std::vector<double> theta(n_joints, 0.0);
            for(int j = 0; j < n_joints; ++j)
            {
                const int jdof = chain.joints[j].n_dof;
                q_local[j].resize(jdof); qd_local[j].resize(jdof); qdd_local[j].resize(jdof);
                Z[j].resize(DOF, jdof); Zd[j].resize(DOF, jdof); Zdd[j].resize(DOF, jdof);
                S[j].resize(DOF, jdof); Sd[j].resize(DOF, jdof);
                deta_dq[j].resize(DOF, jdof); detad_dq[j].resize(DOF, jdof);
            }
            std::vector<int> idx(n_joints);
            std::iota(idx.begin(), idx.end(), 0);

            auto step = [&](int j) {
                const Linkage::JointNode& node = chain.joints[j];
                q_local[j] = data.q.segment(node.q_start, node.n_dof);
                qd_local[j] = data.qd.segment(node.q_start, node.n_dof);
                qdd_local[j] = data.qdd.segment(node.q_start, node.n_dof);
                node.joint.kinematics_jacobians(q_local[j], qd_local[j], qdd_local[j],
                    g[j], eta[j], etad[j], Z[j], Zd[j], Zdd[j], S[j], Sd[j], deta_dq[j], detad_dq[j],
                    Omega[j], T[j], &ad_power_pool[5*j], f[j], theta[j], T_theta_coeff[j]);
            };

            for(int i = 0; i < warmup; ++i)
                for(int j = 0; j < n_joints; ++j) step(j);
            auto t0 = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i)
                for(int j = 0; j < n_joints; ++j) step(j);
            auto t1 = std::chrono::steady_clock::now();
            const double serial_us = std::chrono::duration<double, std::micro>(t1 - t0).count()/repeats;

            double omp_us = 0.0;
#ifdef _OPENMP
            for(int i = 0; i < warmup; ++i)
            {
                #pragma omp parallel for
                for(int j = 0; j < n_joints; ++j) step(j);
            }
            t0 = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i)
            {
                #pragma omp parallel for
                for(int j = 0; j < n_joints; ++j) step(j);
            }
            t1 = std::chrono::steady_clock::now();
            omp_us = std::chrono::duration<double, std::micro>(t1 - t0).count()/repeats;
#endif

            for(int i = 0; i < warmup; ++i)
                std::for_each(std::execution::par, idx.begin(), idx.end(), step);
            t0 = std::chrono::steady_clock::now();
            for(int i = 0; i < repeats; ++i)
                std::for_each(std::execution::par, idx.begin(), idx.end(), step);
            t1 = std::chrono::steady_clock::now();
            const double par_stl_us = std::chrono::duration<double, std::micro>(t1 - t0).count()/repeats;

            std::cout << "[info] " << cell_int(n_rods, 8) << cell_int(n_joints, 10)
                      << cell(serial_us, 12) << cell(omp_us, 10) << cell(par_stl_us, 12)
                      << cell(serial_us/omp_us, 8) << "x" << cell(serial_us/par_stl_us, 8) << "x\n";
        }
    }
}

int main()
{
    time_thread_pool(); // first: before any other parallel region
    time_multithreading();
    time_parallel_threshold();
    time_openmp_vs_parallel_stl();
    return 0;
}
