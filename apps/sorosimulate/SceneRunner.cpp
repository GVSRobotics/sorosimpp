#include "SceneRunner.hpp"

#include <chrono>
#include <iostream>

#include "ExternalWrench.hpp"

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    namespace
    {
        using Clock = std::chrono::steady_clock;
        double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

        constexpr double FOLLOW_RATE = 20.0; // [1/s] how fast lengths and motions follow their slider
    }

    SceneRunner::SceneRunner(const Scene& sc)
        : scene(sc), data(*sc.S), dt(sc.dt),
          integrator(can_have_inequality_rows(*sc.S, sc.cm) ? Integrator::Imex : sc.integrator), opt(sc.opt)
    {
        data.q = sc.q0;
        if (sc.qd0.size() == sc.S->dof()) data.qd = sc.qd0;
        else data.qd.setZero();
        data.qdd.setZero();
        data.u.setZero();

        ws_.resize(*sc.S, sc.cm, step_options());
        ws_.contact.junction_merge_tol = sc.junction_merge_tol;
        equilibrium_ws_.resize(*sc.S);
        inputs.assign(sc.controls.size(), 0.0);
        value_.assign(inputs.size(), 0.0);
        rate_.assign(inputs.size(), 0.0);
        manual = !sc.has_controller();
        clear_inputs();
        value_ = inputs;
        connect_inputs();
    }

    // With manual inputs the scene's controller still runs, for what they do not drive (point
    // wrenches); the manual values then replace its inputs.
    void SceneRunner::connect_inputs()
    {
        bool lengths = false, motions = false;
        for (const ControlInput& c : scene.controls)
        {
            lengths |= c.kind == ControlInput::Kind::Length;
            motions |= c.kind == ControlInput::Kind::Motion;
        }
        in_ = {};
        if (!manual)
        {
            in_.inputs = scene.inputs ? scene.inputs : [](double, GeneralizedData& g) { g.u.setZero(); };
            in_.known = scene.known;
            in_.q_cmd = scene.q_cmd;
            in_.displacement_command = scene.displacement_command;
            return;
        }
        in_.inputs = [this](double time, GeneralizedData& g)
        {
            if (scene.inputs) scene.inputs(time, g);
            else g.u.setZero();
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                const ControlInput& c = scene.controls[i];
                if (c.kind == ControlInput::Kind::Force) g.u(c.index) = inputs[i];
                if (c.kind == ControlInput::Kind::Motion) g.qd(c.index) = rate_[i];
            }
        };
        if (motions)
            in_.q_cmd = [this](double, VectorXd& q)
            {
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (scene.controls[i].kind == ControlInput::Kind::Motion) q(scene.controls[i].index) = value_[i];
            };
        if (lengths)
            in_.displacement_command = [this](double, VectorXd& y)
            {
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (scene.controls[i].kind == ControlInput::Kind::Length) y(scene.controls[i].index) = value_[i];
            };
    }

    double SceneRunner::current_input(int i) const
    {
        const ControlInput& c = scene.controls[static_cast<size_t>(i)];
        switch (c.kind)
        {
        case ControlInput::Kind::Force: return data.u(c.index);
        case ControlInput::Kind::Length:
            return c.index < data.actuator_displacement_command.size() ? data.actuator_displacement_command(c.index) : 0.0;
        case ControlInput::Kind::Motion: return data.q(c.index);
        }
        return 0.0;
    }

    void SceneRunner::set_manual(bool on)
    {
        manual = on || !scene.has_controller();
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            inputs[i] = value_[i] = current_input(static_cast<int>(i));
            rate_[i] = 0.0;
        }
        connect_inputs();
    }

    void SceneRunner::clear_inputs()
    {
        for (size_t i = 0; i < inputs.size(); ++i)
            inputs[i] = scene.controls[i].kind == ControlInput::Kind::Motion ? scene.q0(scene.controls[i].index) : 0.0;
    }

    // Critically damped second-order follower, integrated exactly over dt.
    void SceneRunner::advance_manual()
    {
        const double decay = std::exp(-FOLLOW_RATE * dt);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            const double e = value_[i] - inputs[i], c = rate_[i] + FOLLOW_RATE * e;
            value_[i] = inputs[i] + (e + c * dt) * decay;
            rate_[i] = (rate_[i] - FOLLOW_RATE * c * dt) * decay;
        }
    }

    void SceneRunner::set_pull(int joint, const Matrix4d& offset, const Vector3d& target, double strength)
    {
        pulling_ = true;
        pull_.attach(*scene.S, joint, offset);
        pull_.set_target(target);
        pull_.set_strength(strength);
    }

    void SceneRunner::clear_pull()
    {
        if (pulling_) clear_external_wrench(data);
        pulling_ = false;
        pull_force_ = 0.0;
        pull_.detach();
    }

    void SceneRunner::apply_pull()
    {
        if (!pulling_) return;
        const Vector6d w = pull_.wrench(*scene.S, data, dt);
        pull_force_ = w.tail<3>().norm();
        set_external_wrench(*scene.S, data, pull_.joint(), pull_.offset(), w);
    }

    void SceneRunner::match_workspace()
    {
        if (!can_have_inequality_rows(*scene.S, scene.cm) || (ws_.contact.ncp_block_cap == 6) == opt.solver.ncp.roll_spin_friction) return;
        ws_.resize(*scene.S, scene.cm, step_options());
        ws_.contact.junction_merge_tol = scene.junction_merge_tol;
    }

    void SceneRunner::set_pose(const VectorXd& q)
    {
        data.q = q;
        data.qd.setZero();
        data.qdd.setZero();
        for (size_t i = 0; i < inputs.size(); ++i)
            if (scene.controls[i].kind == ControlInput::Kind::Motion)
            {
                inputs[i] = value_[i] = q(scene.controls[i].index);
                rate_[i] = 0.0;
            }
        ws_.restart();
        forces.clear();
        error.clear();
    }

    StepOptions SceneRunner::step_options() const
    {
        StepOptions so;
        so.dt = dt;
        so.integrator = integrator;
        so.chord_tol = 1.0; // reuse the Newton Jacobian while the residual contracts
        so.imex = opt;
        return so;
    }

    bool SceneRunner::step()
    {
        const double t_next = t + dt;
        if (manual) advance_manual();
        StepDiagnostics diag;
        diag.forces = scene.cm ? &forces : nullptr;
        const Clock::time_point start = Clock::now();
        bool ok = false;
        try
        {
            apply_pull();
            ok = sorosimpp::step(*scene.S, scene.cm, data, ws_, t, in_, step_options(), &diag);
        }
        catch (const std::exception& e) { diag.error = e.what(); } // e.g. a diverged step
        if (diag.timings.free_solve + diag.timings.collision + diag.timings.solve > 0.0) // IMEX: its phases
        {
            stats.timings.free_solve += diag.timings.free_solve;
            stats.timings.collision += diag.timings.collision;
            stats.timings.solve += diag.timings.solve;
        }
        else // implicit Euler: the whole step
            stats.timings.free_solve += seconds_since(start);
        if (!ok)
        {
            error = diag.error;
            return false;
        }
        const ConstraintSolveStats& st = diag.solve;
        if (st.iterative)
        {
            ++stats.solve_steps;
            stats.iterations += st.newton_iterations;
            stats.max_iterations = std::max(stats.max_iterations, st.newton_iterations);
            if (!st.converged) ++stats.nonconverged;
        }
        if (scene.cm)
        {
            stats.broadphase_pairs += static_cast<long long>(ws_.collision.broadphase_active_pairs.size());
            stats.contacts += static_cast<long long>(ws_.contact.active().size());
            if (!ws_.contact.active().empty())
            {
                ++stats.contact_steps;
                for (const ContactConstraint& cc : ws_.contact.active())
                    stats.peak_penetration = std::max(stats.peak_penetration, cc.depth0);
            }
        }

        t = t_next;
        ++stats.steps;
        if (scene.rechart && scene.rechart(t, data)) ws_.contact.qd_prev_valid = false;
        if (scene.monitor) scene.monitor(data);
        return true;
    }

    EquilibriumResult SceneRunner::solve_static(EquilibriumMethod method, double& ms)
    {
        const VectorXd q0 = data.q, u0 = data.u;
        const VectorXd qd0 = data.qd, qdd0 = data.qdd;
        const VectorXd lambda0 = data.lambda;
        in_.inputs(t, data); // current u (and driven-dof velocity, zeroed by the solve)
        if (in_.known)
        {
            in_.known(t, ws_.q_known, ws_.qdd_known);
            for (int k : scene.S->dof_partition.driven_dofs) data.q(k) = ws_.q_known(k);
        }
        else if (in_.q_cmd) in_.q_cmd(t, data.q);
        const VectorXd* displacement_command = nullptr;
        if (in_.displacement_command)
        {
            displacement_command_ = data.actuator_displacement_command;
            in_.displacement_command(t, displacement_command_);
            displacement_command = &displacement_command_;
        }
        EquilibriumOptions eq_opt;
        eq_opt.method = method;
        eq_opt.max_iterations = 200;
        const auto restore = [&]()
        {
            data.q = q0;
            data.u = u0;
            data.qd = qd0;
            data.qdd = qdd0;
            data.lambda = lambda0;
        };
        const Clock::time_point start = Clock::now();
        EquilibriumResult result;
        try
        {
            result = solve_equilibrium(*scene.S, data, equilibrium_ws_, eq_opt, displacement_command);
        }
        catch (...)
        {
            restore();
            throw;
        }
        ms = 1.0e3 * seconds_since(start);
        if (result.converged) set_pose(data.q);
        else restore();
        return result;
    }

    const char* formulation_name(const ImexStepOptions& opt)
    {
        if (opt.solver.method == ConstraintSolver::IcfLagged) return "compliant (ICF)";
        return opt.solver.ncp.rigid ? "NCP, rigid (ADMM)" : "NCP, compliant (ADMM)";
    }

    const char* status_name(EquilibriumStatus status)
    {
        switch (status)
        {
        case EquilibriumStatus::Converged: return "converged";
        case EquilibriumStatus::MaxIterations: return "iteration limit";
        case EquilibriumStatus::SingularJacobian: return "singular Jacobian";
        case EquilibriumStatus::StepFailed: return "no acceptable step";
        case EquilibriumStatus::NonFinite: return "non-finite";
        }
        return "unknown";
    }

    void print_header(const Scene& sc)
    {
        const Linkage& S = *sc.S;
        std::cout << "sorosimulate [" << sc.name << "]: dof=" << S.dof() << "  joints=" << S.num_joints()
                  << "  rods=" << S.num_rods() << "  actuators=" << S.num_actuators();
        if (sc.cm)
            std::cout << "  geometries=" << sc.cm->geometries.size() << "  collision pairs=" << sc.cm->pairs.size();
        std::cout << "\n  ";
        const bool cables = S.has_unilateral_length_control(), limits = S.num_joint_limits() > 0;
        if (sc.cm)
            std::cout << "IMEX, contact: " << formulation_name(sc.opt) << "  k=" << sc.opt.contact.k << " mu=" << sc.opt.contact.mu
                      << " mu_roll=" << sc.opt.contact.mu_roll << " mu_spin=" << sc.opt.contact.mu_spin;
        else if (cables || limits)
            std::cout << "IMEX, inequality rows (" << (cables ? "unilateral cables" : "") << (cables && limits ? ", " : "")
                      << (limits ? std::to_string(S.num_joint_limits()) + " joint limits" : "") << "): " << formulation_name(sc.opt);
        else
            std::cout << (sc.integrator == Integrator::Imex ? "IMEX" : "implicit Euler") << ", no contact";
        std::cout << "  dt=" << sc.dt << "\n";
    }
}
