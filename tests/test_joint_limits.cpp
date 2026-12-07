// Joint limits as inequality rows (algorithms/JointLimits): HURDF opt-in,
// Linkage::add_joint_limit validation, the bound held with NCP and ICF from either
// side with a one-sided limit force, and the gate: far from every bound a
// limited model steps exactly like an unlimited one (equality-only step).

#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/constraints/JointLimits.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include "check.hpp"

using namespace std;

using namespace sorosimpp;
using namespace Eigen;

namespace
{
    const std::string PENDULUM = std::string(ROOT_DIR) + "/models/robots/limited_pendulum/limited_pendulum.urdf";

    LoadedRobot load(bool limits = true)
    {
        HurdfOptions options;
        options.joint_limits = limits;
        return load_robot(PENDULUM, options);
    }

    template <class F> bool throws(F f)
    {
        try { f(); } catch (const std::invalid_argument&) { return true; }
        return false;
    }

    void parsing()
    {
        auto on = load();
        require(on.linkage.num_joint_limits() == 2, "both limits");
        require(load_robot(PENDULUM).linkage.num_joint_limits() == 2, "URDF limits are enforced by default");
        const auto& l = on.linkage.joint_limits;
        require(l[0].lower == -0.6 && l[0].upper == 0.6 && l[1].lower == -0.8 && l[1].upper == 0.8, "limit values");
        require(l[0].q_index == on.joint("shoulder").q && l[1].q_index == on.joint("elbow").q, "limit q indices");
        require(load(false).linkage.num_joint_limits() == 0, "HurdfOptions::joint_limits = false overrides the file");

        Linkage& m = on.linkage;
        const int shoulder = on.joint("shoulder").rod;
        const int soft = on.rod("tip");
        require(throws([&] { m.add_joint_limit(shoulder, -1.0, 1.0); }), "a joint is limited once");
        require(throws([&] { m.add_joint_limit(soft, -1.0, 1.0); }), "soft rods cannot be limited");
        auto off = load(false);
        require(throws([&] { off.linkage.add_joint_limit(off.joint("elbow").rod, 0.5, 0.5); }), "lower < upper");
        require(throws([&] { off.linkage.add_joint_limit(off.joint("elbow").rod, -0.5, 0.5, 1.5); }), "restitution in [0, 1]");
        require(l[0].restitution == 0.0 && l[1].restitution == 0.0, "plastic by default");

        HurdfOptions coordinate;
        coordinate.joint_limits = false;
        coordinate.control["shoulder"] = JointControl::Motion;
        auto driven = load_robot(PENDULUM, coordinate);
        require(throws([&] { driven.linkage.add_joint_limit(driven.joint("shoulder").rod, -1.0, 1.0); }),
                "a motion-controlled joint's q is prescribed");
        coordinate.joint_limits = true;
        require(load_robot(PENDULUM, coordinate).linkage.num_joint_limits() == 1,
                "HURDF skips limits on motion-controlled joints");

        // The equality-only step functions reject a limited model (limits are inequality rows).
        auto limited = load();
        LinkageData d(limited.linkage);
        StepOptions opt;
        opt.integrator = Integrator::Imex;
        StepWorkspace ws(limited.linkage, nullptr, opt);
        const VectorXd q = d.q, qd = d.qd;
        require(throws([&] { compute_implicit_euler_step(limited.linkage, d, opt.dt, ws.idx, q, qd, ws.implicit); }),
                "compute_implicit_euler_step rejects joint limits");
        require(throws([&] { compute_imex_step(limited.linkage, d, opt.dt, ws.idx, q, qd, ws.imex); }),
                "compute_imex_step rejects joint limits");
        EquilibriumWorkspace eq(limited.linkage);
        require(throws([&] { solve_equilibrium(limited.linkage, d, eq); }), "the static solve rejects joint limits");
    }

    // Released from horizontal (upper side, by gravity) or flung toward the lower
    // bound: q never passes the bound, the limit force only pushes back, and the arm
    // comes to rest on the upper bounds.
    void holds_bound(ConstraintSolver method, bool lower_side)
    {
        auto loaded = load();
        Linkage& m = loaded.linkage;
        LinkageData d(m);
        StepOptions opt;
        opt.integrator = Integrator::ImplicitEuler;
        bool implicit_rejected = false;
        try { StepWorkspace w(m, nullptr, opt); }
        catch (const std::invalid_argument&) { implicit_rejected = true; }
        require(implicit_rejected, "implicit Euler rejected for a model with joint limits");
        opt.integrator = Integrator::Imex;
        opt.imex.solver.method = method;
        opt.imex.solver.ncp.eps_abs = opt.imex.solver.ncp.eps_rel = 1.0e-10;
        StepWorkspace ws(m, nullptr, opt);
        if (lower_side) d.qd(m.joint_limits[0].q_index) = -12.0;
        // ICF: near-rigid compliance (beta = 0.1). NCP: its proximal regularization (eta) leaves a
        // violation ~ eta x impulse, a few microradians at the 12 rad/s impact.
        const double tol = method == ConstraintSolver::NcpAdmm ? (lower_side ? 1.0e-5 : 1.0e-7) : 2.0e-5;
        double reached = 0.0, violation = 0.0;
        StepDiagnostics diag;
        for (int k = 0; k < 2500; ++k)
        {
            require(step(m, nullptr, d, ws, k * opt.dt, {}, opt, &diag), "limited step: " + diag.error);
            for (int i = 0; i < m.num_joint_limits(); ++i)
            {
                const Linkage::JointLimit& l = m.joint_limits[i];
                const double q = d.q(l.q_index), tau = d.joint_limit_force(i);
                require(q <= l.upper + tol && q >= l.lower - tol,
                        "q within its limits (limit " + std::to_string(i) + ", step " + std::to_string(k)
                        + ", q " + std::to_string(q) + ")");
                if (q > 0.5 * (l.lower + l.upper)) require(tau <= 1.0e-9, "upper bound only pushes q down");
                else                               require(tau >= -1.0e-9, "lower bound only pushes q up");
                if (i == 0) reached = std::min(reached, q - l.lower);
                violation = std::max({violation, q - l.upper, l.lower - q});
            }
        }
        if (lower_side) require(reached < tol + 1.0e-3, "flung arm reaches its lower bound");
        for (int i = 0; i < m.num_joint_limits(); ++i)
        {
            const Linkage::JointLimit& l = m.joint_limits[i];
            require(std::abs(d.q(l.q_index) - l.upper) < tol, "arm rests on its upper bounds");
            require(d.joint_limit_force(i) < -1.0e-3, "a resting arm loads its bounds");
        }
        std::cout << "  " << (method == ConstraintSolver::NcpAdmm ? "NCP" : "ICF") << (lower_side ? ", lower side" : "")
                  << ": limit forces " << d.joint_limit_force.transpose() << " N m, max violation " << violation << "\n";
    }

    // Flung at the shoulder's lower bound. At the impact step (the free step crosses,
    // h v > gap, v = -qd_free) the row is J qd_{n+1} = gap/h - e (v - gap/h); e = 0 lands
    // it on the bound and the next step stops it there. qd_free: the same IMEX step of
    // the unlimited model from the same state.
    void rebounds(ConstraintSolver method, double e)
    {
        auto loaded = load(), unlimited = load(false);
        Linkage& m = loaded.linkage;
        Linkage::JointLimit& shoulder = m.joint_limits[0];
        shoulder.restitution = e;
        LinkageData d(m), df(unlimited.linkage);
        StepOptions opt;
        opt.integrator = Integrator::Imex; // the free model's step = the limited step's predictor
        opt.imex.solver.method = method;
        opt.imex.solver.ncp.eps_abs = opt.imex.solver.ncp.eps_rel = 1.0e-10;
        StepWorkspace ws(m, nullptr, opt), wf(unlimited.linkage, nullptr, opt);
        const int i = shoulder.q_index;
        d.qd(i) = -12.0;
        for (int k = 0; k < 500; ++k)
        {
            df.q = d.q;
            df.qd = d.qd;
            require(step(unlimited.linkage, nullptr, df, wf, k * opt.dt, {}, opt), "free step");
            const double v = -df.qd(i), gap = d.q(i) - shoulder.lower;
            require(step(m, nullptr, d, ws, k * opt.dt, {}, opt), "rebound step");
            if (opt.dt * v > gap)
            {
                // NCP: its proximal error ~ eta x impulse (a few 1e-5 rad at this impact, / h in velocity).
                const double tol = method == ConstraintSolver::NcpAdmm ? 5.0e-3 * v : 1.0e-2 * v;
                const double crossing = v - gap / opt.dt;
                const double expected = -(gap / opt.dt - e * crossing); // qd = -J qd for the lower bound
                require(std::abs(d.qd(i) - expected) < tol,
                        "rebound speed (e " + std::to_string(e) + ", qd " + std::to_string(d.qd(i))
                        + ", expected " + std::to_string(expected) + ", v " + std::to_string(v) + ", gap "
                        + std::to_string(gap) + ", step " + std::to_string(k) + ")");
                std::cout << "  " << (method == ConstraintSolver::NcpAdmm ? "NCP" : "ICF") << ", e = " << e
                          << ": free approach " << v << " rad/s, gap " << gap << ", qd_{n+1} " << d.qd(i) << " rad/s\n";
                if (e == 0.0)
                {
                    require(std::abs(d.q(i) - shoulder.lower) < tol * opt.dt, "plastic: lands on the bound");
                    require(step(m, nullptr, d, ws, (k + 1) * opt.dt, {}, opt), "rebound step");
                    require(std::abs(d.qd(i)) < 1.0e-2 * v, "plastic: stops on the bound");
                }
                return;
            }
        }
        require(false, "the flung arm reaches its lower bound");
    }

    // Far from every bound no limit row exists: the same steps as the unlimited model.
    void gate()
    {
        auto a = load(), b = load(false);
        LinkageData da(a.linkage), db(b.linkage);
        StepOptions opt;
        opt.integrator = Integrator::Imex; // limits: IMEX only (the unlimited model too, to compare)
        StepWorkspace wa(a.linkage, nullptr, opt), wb(b.linkage, nullptr, opt);
        int steps = 0;
        while (!joint_limits_near(a.linkage, da.q, da.qd, da.qd, opt.dt,
                                opt.imex.joint_limit_margin))
        {
            require(step(a.linkage, nullptr, da, wa, steps * opt.dt, {}, opt), "gated step (limited)");
            require(step(b.linkage, nullptr, db, wb, steps * opt.dt, {}, opt), "gated step (free)");
            require(da.q == db.q && da.qd == db.qd,
                    "no limit rows far from the bounds");
            require(++steps < 5000, "the arm reaches a bound");
        }
        require(steps > 50, "the gate stays closed while the arm is far from its bounds");
        std::cout << "  gate: " << steps << " equality-only steps before a bound is near\n";
    }
}

int main()
{
    try
    {
        parsing();
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
            holds_bound(method, false);
        holds_bound(ConstraintSolver::NcpAdmm, true);
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
            for (double e : {0.0, 0.5, 1.0})
                rebounds(method, e);
        gate();
        std::cout << "Joint limit tests passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
