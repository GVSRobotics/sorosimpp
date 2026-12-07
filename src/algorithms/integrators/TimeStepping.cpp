#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
    void Trajectory::resize(int n_dof, int n_act, int n_steps, int n_lambda)
    {
        Q.resize(n_dof, n_steps + 1);
        Qd.resize(n_dof, n_steps + 1);
        Qdd.resize(n_dof, n_steps + 1);
        U.resize(n_act, n_steps + 1);
        Lambda.resize(n_lambda, n_steps + 1);
        T.resize(n_steps + 1);
    }

    bool can_have_inequality_rows(const Linkage& model, const CollisionModel* cm)
    {
        return cm || model.has_unilateral_length_control() || model.num_joint_limits() > 0;
    }

    namespace
    {
        void require_imex_for_inequality(const Linkage& model, const CollisionModel* cm, const StepOptions& opt)
        {
            if (opt.integrator == Integrator::ImplicitEuler && can_have_inequality_rows(model, cm))
                throw std::invalid_argument(
                    "implicit Euler handles equality rows only; this model can have inequality rows "
                    "(contacts, unilateral cables or joint limits): use Integrator::Imex");
        }
    }

    void StepWorkspace::resize(const Linkage& model, const CollisionModel* cm, const StepOptions& opt)
    {
        require_imex_for_inequality(model, cm, opt);
        const int n = model.dof();
        const Linkage::DofPartition& ku = model.dof_partition;
        idx.free_dofs = ku.free_dofs;
        idx.driven_dofs = ku.driven_dofs;
        idx.given_inputs = ku.given_inputs;
        idx.solved_inputs = ku.solved_inputs;
        idx.n_lambda = model.num_closure_rows();

        implicit.resize(n, model.num_actuators(), model.num_closure_rows(), model.num_length_actuators());
        displacement_command.resize(model.num_actuators());
        imex.resize(model);
        // Inequality rows possible: contacts, unilateral cables, joint limits.
        if (cm) collision.resize(*cm);
        if (can_have_inequality_rows(model, cm))
            // NCP rolling/spin rows preallocated whenever the option is on (the
            // solver can be switched to NCP later without a resize).
            contact.resize(model, opt.imex.max_contacts, opt.imex.solver.ncp.roll_spin_friction ? 6 : 3);
        q_n.resize(n);
        qd_n.resize(n);
        q_known.setZero(n);
        qd_known.setZero(n);
        qdd_known.setZero(n);
    }

    void StepWorkspace::restart()
    {
        implicit.jacobian_valid = false;
        implicit.last_residual_norm = std::numeric_limits<double>::infinity();
        collision.clear_warmstart();
        reset_solver_history(contact);
    }

    bool step(const Linkage& model, const CollisionModel* cm, LinkageData& data,
              StepWorkspace& ws, double t, const StepInputs& in, const StepOptions& opt,
              StepDiagnostics* diag)
    {
        static const InputFunction no_inputs = [](double, GeneralizedData&) {};
        const InputFunction& inputs = in.inputs ? in.inputs : no_inputs;
        const double dt = opt.dt;
        const double t_next = t + dt;
        GeneralizedData& gen = data;
        ws.q_n = gen.q;
        ws.qd_n = gen.qd;
        const VectorXd* displacement_command = nullptr;
        if (in.displacement_command)
        {
            ws.displacement_command = data.actuator_displacement_command; // unset slots keep their command
            in.displacement_command(t_next, ws.displacement_command);
            displacement_command = &ws.displacement_command;
        }

        auto fail = [&](const char* why)
        {
            if (diag) diag->error = why;
            return false;
        };
        require_imex_for_inequality(model, cm, opt);

        // The driven dof: u and their velocity from inputs(); with `known`, exact q
        // and qdd as well; with only q_cmd, qd and qdd follow from q.
        gen.qd = ws.qd_n;
        inputs(t_next, gen);
        const VectorXd* q_known = nullptr;
        const VectorXd* qd_known = nullptr;
        const VectorXd* qdd_known = nullptr;
        if (in.known)
        {
            ws.q_known = ws.q_n;
            in.known(t_next, ws.q_known, ws.qdd_known);
            q_known = &ws.q_known;
            qdd_known = &ws.qdd_known;
        }
        else if (in.q_cmd)
        {
            ws.q_known = ws.q_n;
            in.q_cmd(t_next, ws.q_known);
            q_known = &ws.q_known;
        }

        if (opt.integrator == Integrator::ImplicitEuler)
        {
            if (!compute_implicit_euler_step(model, data, dt, ws.idx, ws.q_n, ws.qd_n, ws.implicit,
                                          opt.newton_tol, opt.newton_max_iters, opt.chord_tol,
                                          diag ? &diag->newton : nullptr, qdd_known, q_known, displacement_command))
                return fail("the implicit-Euler Newton solve did not converge");
        }
        else
        {
            if (!q_known || in.known)
            {
                ws.qd_known = gen.qd;
                qd_known = &ws.qd_known;
            }
            if (!imex_step(model, cm, data, ws.collision, ws.imex, ws.contact, ws.idx, dt, ws.q_n, ws.qd_n,
                          q_known, qd_known, qdd_known, opt.imex, diag ? &diag->solve : nullptr,
                          diag ? diag->forces : nullptr, diag ? &diag->timings : nullptr, displacement_command))
                return fail("the IMEX step went non-finite");
        }

        if (!gen.q.allFinite() || !gen.qd.allFinite())
            return fail("the state went non-finite");
        return true;
    }

    void rollout(const Linkage& model, const CollisionModel* cm, LinkageData& data,
                 double T_total, const StepInputs& in, const StepOptions& opt, Trajectory& traj,
                 std::vector<std::vector<ContactForceSample>>* force_log, NewtonStats* newton)
    {
        const int n_steps = static_cast<int>(std::lround(T_total / opt.dt));
        traj.resize(model.dof(), model.num_actuators(), n_steps, model.num_closure_rows());
        if (force_log)
            force_log->assign(n_steps + 1, {});

        StepWorkspace ws(model, cm, opt);
        StepDiagnostics diag;
        const GeneralizedData& gen = data;
        auto record = [&](int k, double t)
        {
            traj.T(k) = t;
            traj.Q.col(k) = gen.q;
            traj.Qd.col(k) = gen.qd;
            traj.Qdd.col(k) = gen.qdd;
            traj.U.col(k) = gen.u;
            traj.Lambda.col(k) = gen.lambda;
        };
        record(0, 0.0);

        double t = 0.0;
        for (int k = 1; k <= n_steps; ++k)
        {
            diag.forces = force_log ? &(*force_log)[k] : nullptr;
            if (!step(model, cm, data, ws, t, in, opt, &diag))
                throw std::runtime_error("rollout: " + diag.error + " at t=" + std::to_string(t + opt.dt));
            t += opt.dt;
            record(k, t);
        }
        if (newton)
        {
            newton->n_steps += diag.newton.n_steps;
            newton->n_jacobian_refreshes += diag.newton.n_jacobian_refreshes;
            newton->n_chord_iters += diag.newton.n_chord_iters;
        }
    }

} // namespace sorosimpp
