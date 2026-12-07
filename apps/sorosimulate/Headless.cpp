#include "Headless.hpp"

#include <chrono>
#include <cstdio>
#include <iomanip>
#include <iostream>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "SceneRunner.hpp"

using namespace std;

namespace sorosimpp
{
    namespace
    {
        // y/N prompt; no, without asking, when stdin is not a terminal.
        bool ask_yes_no(const std::string& question)
        {
#ifdef _WIN32
            if (!_isatty(_fileno(stdin))) return false;
#else
            if (!isatty(fileno(stdin))) return false;
#endif
            std::cout << question << " [y/N] " << std::flush;
            std::string answer;
            std::getline(std::cin, answer);
            return !answer.empty() && (answer[0] == 'y' || answer[0] == 'Y');
        }
    }

    std::unique_ptr<Scene> build_scene(const SceneEntry& entry, const SceneArgs& args, bool visuals)
    {
        SceneArgs a = args;
        if (entry.skip_meshes) a["skip_meshes"] = "";
        std::unique_ptr<Scene> sc = entry.build(a, visuals);
        if (sc->cm && sc->cm->pairs.empty()) sc->cm = nullptr; // nothing to collide
        apply_overrides(*sc, args);
        if (sc->describe_controls) sc->describe_controls(*sc);
        return sc;
    }

    std::unique_ptr<Scene> build_scene_console(const SceneEntry& entry, SceneArgs args, bool visuals)
    {
        for (;;)
        {
            try { return build_scene(entry, args, visuals); }
            catch (const MissingPackage& e)
            {
                const RobotPackage& p = e.package;
                if (arg_flag(args, "fetch")
                    || ask_yes_no("Download " + p.title + " (" + p.repository + ", " + p.license
                                + (p.size.empty() ? "" : ", ~" + p.size) + ", needs git) into " + asset_cache_dir().string() + "?"))
                    robot_package(p, /*download=*/true);
                else if (e.required)
                    throw std::runtime_error(std::string(e.what()) + " (" + p.title + "); --fetch downloads it");
                else
                    args["skip_meshes"] = "";
            }
        }
    }

    int run_headless(const Scene& sc)
    {
        using Clock = std::chrono::steady_clock;
        print_header(sc);
        std::unique_ptr<SceneRunner> sim(new SceneRunner(sc));
        const long long n_steps = std::llround(sc.T / sc.dt);

        const Clock::time_point start = Clock::now();
        bool ok = true;
        for (long long i = 0; i < n_steps && ok; ++i) ok = sim->step();
        const double wall = std::chrono::duration<double>(Clock::now() - start).count();

        const RunStats& st = sim->stats;
        const double per_step = 1.0 / static_cast<double>(std::max(1LL, st.steps)), us = 1.0e6 * per_step;
        const double other = std::max(0.0, wall - st.timings.free_solve - st.timings.collision - st.timings.solve);
        std::cout << std::setprecision(9)
                  << "rollout " << (ok ? "done" : "FAILED") << ": " << st.steps << "/" << n_steps << " steps ("
                  << sim->t << " s sim), final |qd| = " << sim->data.qd.norm() << "\n"
                  << "wall time: " << wall * 1000.0 << " ms  (" << wall * 1000.0 * per_step << " ms/step, "
                  << (wall > 0.0 ? sim->t / wall : 0.0) << "x realtime speed)\n"
                  << "  free solve             " << st.timings.free_solve * us << " us/step\n";
        if (st.timings.solve > 0.0)
            std::cout << "  kinematics+collide+asm " << st.timings.collision * us << " us/step\n"
                      << "  constraint solve       " << st.timings.solve * us << " us/step\n"
                      << "  other                  " << other * us << " us/step\n";
        if (sc.cm)
            std::cout << "  broadphase pairs/step " << static_cast<double>(st.broadphase_pairs) * per_step
                      << ", contacts/step " << static_cast<double>(st.contacts) * per_step
                      << ", contact steps " << st.contact_steps << "/" << st.steps << "\n"
                      << "  peak_penetration_at_qn=" << st.peak_penetration << " m\n";
        if (st.solve_steps > 0)
            std::cout << "  iterative steps " << st.solve_steps << "/" << st.steps << ", iterations/step "
                      << static_cast<double>(st.iterations) / static_cast<double>(st.solve_steps)
                      << " max_iterations=" << st.max_iterations
                      << ", nonconverged " << st.nonconverged << "/" << st.solve_steps << "\n";
        if (sc.report) sc.report(std::cout, sim->data);
        if (!ok) std::cerr << "FAILED at t=" << sim->t + sim->dt << ": " << sim->error << "\n";
        return ok ? 0 : 1;
    }

    int run_equilibrium(const Scene& sc)
    {
        print_header(sc);
        bool ok = true;
        for (EquilibriumMethod method : {EquilibriumMethod::DampedNewton, EquilibriumMethod::TrustRegionDogleg})
        {
            std::unique_ptr<SceneRunner> sim(new SceneRunner(sc));
            double ms = 0.0;
            const EquilibriumResult r = sim->solve_static(method, ms);
            std::cout << (method == EquilibriumMethod::DampedNewton ? "damped Newton: " : "dogleg:        ")
                      << status_name(r.status) << ", iterations " << r.iterations << ", residual/Jacobian evals "
                      << r.residual_evaluations << "/" << r.jacobian_evaluations << ", " << ms << " ms, force "
                      << r.force_norm << ", constraints " << r.constraint_norm << "\n";
            ok = ok && r.converged;
        }
        return ok ? 0 : 1;
    }
}
