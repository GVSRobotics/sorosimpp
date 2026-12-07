#include "sorosimpp/algorithms/mechanics/Actuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/EquilibriumSolver.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include "check.hpp"

using namespace std;

using namespace sorosimpp;
using namespace Eigen;

namespace
{
    std::string robot_path(const std::string& name)
    {
        return std::string(ROOT_DIR) + "/models/robots/" + name + "/" + name + ".urdf";
    }

    // length_tendon's tests are without gravity.
    LoadedRobot load_named(const std::string& name)
    {
        HurdfOptions options;
        if (name == "length_tendon") options.gravity.setZero();
        return load_robot(robot_path(name), options);
    }

    void length_FD(const std::string& name)
    {
        auto loaded = load_named(name);
        Linkage& m = loaded.linkage;
        LinkageData d(m);
        VectorXd q = VectorXd::LinSpaced(m.dof(), 0.01, 0.08);
        d.q = q;
        inverse_dynamics_forward_jacobian(m, d);
        compute_actuation_matrix(m, d);
        const MatrixXd B = d.B;
        const double h = 1.0e-6;
        for (int j = 0; j < m.dof(); ++j)
        {
            d.q = q;
            d.q(j) += h;
            inverse_dynamics_forward(m, d);
            compute_actuator_lengths(m, d);
            const VectorXd plus = d.actuator_lengths;
            d.q(j) -= 2.0 * h;
            inverse_dynamics_forward(m, d);
            compute_actuator_lengths(m, d);
            const VectorXd fd = (plus - d.actuator_lengths) / (2.0 * h);
            require((fd - B.row(j).transpose()).norm() < 2.0e-8, name + ": dl/dq = B'");
        }
        // l(q0), q0 = 0, from its own workspace: data's state is untouched.
        compute_length_reference(m, d);
        const VectorXd reference = d.actuator_reference_lengths;
        d.q.setZero();
        inverse_dynamics_forward(m, d);
        compute_actuator_lengths(m, d);
        require((reference - d.actuator_lengths).norm() < 1.0e-14, name + ": reference length is l(q = 0)");
    }

    void parser_and_defaults()
    {
        auto loaded = load_named("length_tendon");
        require(loaded.linkage.num_length_actuators() == 1, "routed control parsed");
        std::ifstream source(robot_path("length_tendon"));
        std::ostringstream contents;
        contents << source.rdbuf();
        std::string xml = contents.str();
        const std::string routed = "control=\"length\" unilateral=\"true\"";
        xml.replace(xml.find(routed), routed.size(), "control=\"force\"");
        const auto at = xml.find("type=\"straight\"");
        xml.insert(at, "control=\"length\" unilateral=\"true\" ");
        const auto path = std::filesystem::path(ROOT_DIR) / "build" / "length_control_parser.urdf";
        { std::ofstream out(path); out << xml; }
        HurdfOptions no_gravity;
        no_gravity.gravity.setZero();
        auto straight = load_robot(path.string(), no_gravity);
        std::filesystem::remove(path);
        Linkage& m = straight.linkage;
        const int u = m.straight_actuators.front().input_index;
        require(m.num_length_actuators() == 1 && m.dof_partition.length_inputs.front() == u,
                "straight control parsed");
        LinkageData d(m);
        StepOptions opt;
        opt.integrator = Integrator::Imex; // unilateral: IMEX only
        opt.imex.solver.method = ConstraintSolver::NcpAdmm;
        StepWorkspace ws(m, nullptr, opt);
        require(step(m, nullptr, d, ws, 0.0, {}, opt), "default displacement step");
        require(d.actuator_displacement_command(u) == 0.0 && std::abs(d.actuator_length_command(u) - 0.3) < 1.0e-12,
                "default displacement y = 0 holds the reference length");
        bool rejected = false;
        StepInputs bad;
        bad.displacement_command = [u](double, VectorXd& y) { y(u) = 1.0; }; // more than the 0.3 m cable
        try { step(m, nullptr, d, ws, 0.0, bad, opt); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "displacement beyond the cable length rejected");
    }

    void residual_FD(bool straight)
    {
        auto loaded = load_named(straight ? "spacer_disk_rod" : "cable_arm");
        Linkage& m = loaded.linkage;
        const int u = straight ? m.straight_actuators.front().input_index : m.rods.back().input_indices.front();
        m.set_line_actuator_control(u, LineActuatorControl::LengthBilateral);
        LinkageData d(m);
        d.q = VectorXd::LinSpaced(m.dof(), 0.005, 0.03);
        d.qd.setConstant(0.02);
        d.qdd.setConstant(0.01);
        d.u.setConstant(-0.1);
        d.actuator_length_command.setConstant(0.3);
        ImplicitEulerWorkspace ws;
        ws.resize(m.dof(), m.num_actuators(), m.num_closure_rows(), m.num_length_actuators());
        compute_dynamics_residual_jacobians(m, d, ws);
        const MatrixXd dq = ws.dR_dq, du = ws.dR_du;
        const VectorXd q = d.q, inputs = d.u;
        const double h = 1.0e-6;
        for (int j = 0; j < m.dof(); ++j)
        {
            d.q = q;
            d.q(j) += h;
            compute_dynamics_residual(m, d, ws);
            const VectorXd plus = ws.R;
            d.q(j) -= 2.0 * h;
            compute_dynamics_residual(m, d, ws);
            const VectorXd fd = (plus - ws.R) / (2.0 * h);
            require((fd - dq.col(j)).norm() / std::max(1.0, fd.norm()) < 2.0e-6, "length residual dq FD");
        }
        d.q = q;
        d.u(u) += h;
        compute_dynamics_residual(m, d, ws);
        const VectorXd plus = ws.R;
        d.u(u) -= 2.0 * h;
        compute_dynamics_residual(m, d, ws);
        require(((plus - ws.R) / (2.0 * h) - du.col(u)).norm() < 2.0e-7, "length residual du FD");
        d.u = inputs;
    }

    // A unilateral cable is an inequality row: step() then takes the equality +
    // inequality solve with or without a collision model (identical results),
    // whatever opt.integrator says. The equality-only step functions and the
    // static solve reject it rather than let a slack cable push.
    void unilateral_is_inequality()
    {
        auto loaded = load_named("length_tendon");
        Linkage& m = loaded.linkage;
        require(m.has_unilateral_length_control(), "fixture cable is unilateral");
        const int u = m.dof_partition.length_inputs.front();
        StepInputs in;
        in.displacement_command = [u](double t, VectorXd& y) { y(u) = 0.004 * std::sin(10.0 * t); };
        StepOptions opt;
        opt.integrator = Integrator::ImplicitEuler;
        bool implicit_rejected = false;
        try { StepWorkspace w(m, nullptr, opt); }
        catch (const std::invalid_argument&) { implicit_rejected = true; }
        require(implicit_rejected, "implicit Euler rejected for a model with inequality rows");
        opt.integrator = Integrator::Imex;
        opt.imex.solver.method = ConstraintSolver::NcpAdmm;
        CollisionModel empty;
        LinkageData a(m), b(m);
        StepWorkspace wa(m, nullptr, opt), wb(m, &empty, opt);
        for (int k = 0; k < 50; ++k)
        {
            require(step(m, nullptr, a, wa, k * opt.dt, in, opt), "unilateral step without a collision model");
            require(step(m, &empty, b, wb, k * opt.dt, in, opt), "unilateral step with an empty collision model");
        }
        require(a.q == b.q && a.u == b.u,
                "no collision model == empty collision model");

        LinkageData d(m);
        StepWorkspace ws(m, nullptr, opt);
        bool threw = false;
        try
        {
            compute_implicit_euler_step(m, d, opt.dt, ws.idx, d.q, d.qd, ws.implicit);
        }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "compute_implicit_euler_step rejects unilateral length control");
        threw = false;
        try { compute_imex_step(m, d, opt.dt, ws.idx, d.q, d.qd, ws.imex); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "compute_imex_step rejects unilateral length control");
        threw = false;
        EquilibriumWorkspace eq(m);
        try { solve_equilibrium(m, d, eq); }
        catch (const std::invalid_argument&) { threw = true; }
        require(threw, "static solve rejects unilateral length control");
    }

    // The axial fixture is deliberately linear in q, so velocity constraints
    // achieve the exact length too. ICF's compliant row has a bounded error.
    void stepping(bool straight, int method, LineActuatorControl mode)
    {
        auto loaded = load_named("length_tendon");
        Linkage& m = loaded.linkage;
        const int routed = m.dof_partition.length_inputs.front();
        m.set_line_actuator_control(routed, LineActuatorControl::Force);
        const int u = straight ? m.straight_actuators.front().input_index : routed;
        m.set_line_actuator_control(u, mode);
        require(m.dof_partition.solved_inputs.size() == 1 && m.dof_partition.length_inputs.size() == 1,
                "length input is unknown");
        LinkageData d(m);
        CollisionModel cm;
        const CollisionModel* collision = method >= 2 ? &cm : nullptr;
        StepOptions opt;
        opt.dt = 0.01;
        opt.integrator = method == 0 ? Integrator::ImplicitEuler : Integrator::Imex;
        opt.imex.solver.method = method == 2 ? ConstraintSolver::NcpAdmm : ConstraintSolver::IcfLagged;
        opt.imex.max_contacts = 4;
        opt.imex.solver.ncp.eps_abs = 1.0e-11;
        opt.imex.solver.ncp.eps_rel = 1.0e-11;
        opt.imex.solver.ncp.max_iters = 1000;
        StepWorkspace ws(m, collision, opt);
        StepDiagnostics diag;
        StepInputs in;
        double command = 0.3;
        in.displacement_command = [u, &command](double, VectorXd& y) { y(u) = 0.3 - command; }; // y = l(q0) - l

        // Smooth contraction/extension, then a long command which must slacken
        // the unilateral cable. Bilateral inputs must take both signs.
        bool positive = false, negative = false;
        for (int k = 0; k < 250; ++k)
        {
            const double t = k * opt.dt;
            command = 0.3 + 0.001 * std::sin(2.0 * M_PI * (t + opt.dt));
            require(step(m, collision, d, ws, t, in, opt, &diag), "length step: " + diag.error);
            require(method < 2 || diag.solve.converged, "length contact solve converged");
            inverse_dynamics_forward(m, d);
            compute_actuator_lengths(m, d);
            const double l = d.actuator_lengths(u);
            const double error = mode == LineActuatorControl::LengthUnilateral ? std::max(0.0, l - command) : std::abs(l - command);
            require(error < (method == 3 ? (mode == LineActuatorControl::LengthUnilateral ? 1.0e-7 : 1.0e-5) : 2.0e-8), "command tracking");
            if (mode == LineActuatorControl::LengthUnilateral)
                require(d.u(u) < 1.0e-8, "tendon cannot push");
            positive = positive || d.u(u) > 1.0e-4;
            negative = negative || d.u(u) < -1.0e-4;
        }
        if (mode == LineActuatorControl::LengthBilateral)
            require(positive && negative, "bilateral input takes both signs");
#ifdef EIGEN_RUNTIME_NO_MALLOC
        // Warm-sized workspaces must also handle a changing command without
        // Eigen allocating during Newton, the Schur solve, or contact solve.
        for (int k = 0; k < 3; ++k)
        {
            command -= 1.0e-7;
            Eigen::internal::set_is_malloc_allowed(false);
            const bool ok = step(m, collision, d, ws, k * opt.dt, in, opt);
            Eigen::internal::set_is_malloc_allowed(true);
            require(ok, "malloc-free length step");
        }
#endif

        // Start at rest on the command: holding input must equal K*q / B,
        // and driving the same pose by that input must leave it at rest.
        command = mode == LineActuatorControl::LengthUnilateral ? 0.32 : 0.294;
        d.q.setConstant(mode == LineActuatorControl::LengthUnilateral ? 0.0 : -0.02);
        d.qd.setZero();
        d.u.setZero();
        for (int k = 0; k < 20; ++k)
            require(step(m, collision, d, ws, k * opt.dt, in, opt, &diag), "hold step");
        if (mode == LineActuatorControl::LengthUnilateral)
            require(std::abs(d.u(u)) < 1.0e-9, "long command releases cable");
        else
        {
            const double expected = m.K(0, 0) * d.q(0) / 0.3;
            require(std::abs(d.u(u) - expected) < (method == 3 ? 2.0e-4 : 1.0e-7), "holding input consistency");
            m.set_line_actuator_control(u, LineActuatorControl::Force);
            StepWorkspace force_ws(m, nullptr, opt);
            StepInputs force_input;
            const double holding = d.u(u);
            force_input.inputs = [u, holding](double, GeneralizedData& g) { g.u(u) = holding; };
            const VectorXd q = d.q;
            d.qd.setZero();
            require(step(m, nullptr, d, force_ws, 0.0, force_input, opt, &diag), "force-mode consistency step");
            require((d.q - q).norm() < 2.0e-7, "same input holds same pose");
        }
        std::cout << "  " << (straight ? "straight" : "routed") << " method " << method
                  << " mode " << static_cast<int>(mode) << " passed\n";
    }

    double nonlinear_tracking(bool straight, int method, double dt = 0.001)
    {
        auto loaded = load_named(straight ? "spacer_disk_rod" : "cable_arm");
        Linkage& m = loaded.linkage;
        const int u = straight ? m.straight_actuators.front().input_index : m.rods.back().input_indices.front();
        m.set_line_actuator_control(u, LineActuatorControl::LengthBilateral);
        LinkageData d(m);
        d.q = VectorXd::LinSpaced(m.dof(), 0.005, 0.02);
        inverse_dynamics_forward(m, d);
        compute_actuator_lengths(m, d);
        const double initial = d.actuator_lengths(u);
        StepOptions opt;
        opt.dt = dt;
        opt.integrator = method == 0 ? Integrator::ImplicitEuler : Integrator::Imex;
        opt.imex.solver.method = method == 2 ? ConstraintSolver::NcpAdmm : ConstraintSolver::IcfLagged;
        opt.imex.solver.ncp.eps_abs = opt.imex.solver.ncp.eps_rel = 1.0e-10;
        CollisionModel empty;
        const CollisionModel* cm = method >= 2 ? &empty : nullptr;
        StepWorkspace ws(m, cm, opt);
        StepInputs in;
        const auto command = [initial](double t) { return initial - 0.001 * (1.0 - std::cos(10.0 * t)); };
        compute_length_reference(m, d);
        const double reference = d.actuator_reference_lengths(u);
        in.displacement_command = [u, command, reference](double t, VectorXd& y) { y(u) = reference - command(t); };
        StepDiagnostics diag;
        double worst = 0.0;
        const int steps = static_cast<int>(std::lround(0.03 / dt));
        for (int k = 0; k < steps; ++k)
        {
            inverse_dynamics_forward_jacobian(m, d);
            compute_actuation_matrix(m, d);
            compute_actuator_lengths(m, d);
            const VectorXd b = d.B.col(u);
            const double length_n = d.actuator_lengths(u);
            require(step(m, cm, d, ws, k * opt.dt, in, opt, &diag), "nonlinear tracking step");
            require(method < 2 || diag.solve.converged, "nonlinear tracking contact convergence");
            const double row_error = std::abs(length_n + dt * b.dot(d.qd) - command((k + 1) * dt));
            if (method == 1 || method == 2)
                require(row_error < 2.0e-9, "nonlinear velocity row solved to tolerance");
            inverse_dynamics_forward(m, d);
            compute_actuator_lengths(m, d);
            const double tol = method == 0 ? 1.0e-9 : 5.0e-5;
            const double error = std::abs(d.actuator_lengths(u) - command((k + 1) * opt.dt));
            worst = std::max(worst, error);
            if (error >= tol)
            {
                std::cerr << "nonlinear " << (straight ? "straight" : "routed") << " method " << method
                          << " step " << k << " error " << error << " tolerance " << tol << '\n';
                throw std::runtime_error("nonlinear path tracks within integration/compliance tolerance");
            }
        }
        std::cout << "  nonlinear " << (straight ? "straight" : "routed") << " method " << method
                  << " h " << dt << " max length error " << worst << '\n';
        return worst;
    }

    void static_residual_FD(bool straight)
    {
        auto loaded = load_named(straight ? "spacer_disk_rod" : "cable_arm");
        Linkage& m = loaded.linkage;
        const int u = straight ? m.straight_actuators.front().input_index : m.rods.back().input_indices.front();
        m.set_line_actuator_control(u, LineActuatorControl::LengthBilateral);
        LinkageData d(m);
        d.q = VectorXd::LinSpaced(m.dof(), 0.005, 0.03);
        d.u.setConstant(-0.1);
        d.qd.setConstant(2.0); // Static residual must ignore velocity.
        d.actuator_length_command.setConstant(0.3);
        EquilibriumWorkspace ws(m);
        compute_equilibrium_residual_jacobians(m, d, ws);
        const MatrixXd dq = ws.dR_dq, du = ws.dR_du;
        const VectorXd q = d.q;
        const double h = 1.0e-6;
        for (int j = 0; j < m.dof(); ++j)
        {
            d.q = q;
            d.q(j) += h;
            compute_equilibrium_residual(m, d, ws);
            const VectorXd plus = ws.R;
            d.q(j) -= 2.0 * h;
            compute_equilibrium_residual(m, d, ws);
            const VectorXd fd = (plus - ws.R) / (2.0 * h);
            require((fd - dq.col(j)).norm() / std::max(1.0, fd.norm()) < 2.0e-6, "static length residual dq FD");
        }
        d.q = q;
        d.u(u) += h;
        compute_equilibrium_residual(m, d, ws);
        const VectorXd plus = ws.R;
        d.u(u) -= 2.0 * h;
        compute_equilibrium_residual(m, d, ws);
        require(((plus - ws.R) / (2.0 * h) - du.col(u)).norm() < 2.0e-7, "static length residual du FD");
    }

    void static_length(bool straight, EquilibriumMethod method, double command)
    {
        auto loaded = load_named("length_tendon");
        Linkage& m = loaded.linkage;
        const int routed = m.dof_partition.length_inputs.front();
        m.set_line_actuator_control(routed, LineActuatorControl::Force);
        const int u = straight ? m.straight_actuators.front().input_index : routed;
        m.set_line_actuator_control(u, LineActuatorControl::LengthBilateral);
        LinkageData d(m);
        d.q.setConstant(0.01);
        d.qd.setConstant(2.0);
        VectorXd displacement = VectorXd::Constant(m.num_actuators(), 0.3 - command); // y = l(q0) - l
        EquilibriumWorkspace ws(m);
        EquilibriumOptions options;
        options.method = method;
        const auto result = solve_equilibrium(m, d, ws, options, &displacement);
        require(result.converged, "static length solve converges");
        const double expected = command / 0.3 - 1.0;
        require(std::abs(d.q(0) - expected) < 1.0e-9, "static pose tracks length");
        require(std::abs(d.u(u) - m.K(0, 0) * expected / 0.3) < 1.0e-8, "static holding force");
        require(d.qd.isZero(0.0) && d.qdd.isZero(0.0), "static solution is at rest");
    }

    void contact_rows(ConstraintSolver method, bool slack)
    {
        auto loaded = load_named("length_tendon");
        Linkage& m = loaded.linkage;
        const Rod rod = m.rods.back().rod;
        const int link = m.add_link(rod.link);
        const int base = m.add_rod(Rod(std::vector<int>(6, 0)), Linkage::NO_PARENT, Matrix4d::Identity(), {link});
        m.add_rod(rod, base, Matrix4d::Identity(), {}, link);
        m.precompute_joints();
        m.K.setZero();
        m.is_damped = false;
        ConstraintWorkspace ws;
        ws.resize(m, 1);
        ws.row_J.setZero(); ws.row_J(0, 0) = 0.3;
        ws.row_b(0) = slack ? 0.3 : -0.1;
        ws.n_active = 1;
        auto& cc = ws.active_pool[0];
        cc.normal = Vector3d::UnitZ();
        cc.Jc.setZero(); cc.Jc(2, 0) = 0.25; cc.Jc(2, 1) = 1.0;
        cc.Jcw.setZero();
        cc.depth0 = 0.001; cc.vn0 = -0.3;
        VectorXd free(2); free << 0.0, -0.3;
        ContactParams params;
        params.normal_model = ContactParams::NormalModel::KelvinVoigt;
        params.k = 1.0e5; params.c = 100.0; params.mu = 0.0;
        IcfOptions icf;
        icf.newton_tol = 1.0e-11;
        NcpAdmmOptions ncp;
        ncp.eps_abs = ncp.eps_rel = 1.0e-10;
        const auto stats = solve_constraints(m, params, 0.01, MatrixXd::Identity(2, 2), free, ws, {method, icf, ncp});
        require(stats.converged, "simultaneous cable/contact solve");
        require(cc.impulse(2) > 0.01 && ws.row_impulse(0) <= 0.0, "contact and cable impulse signs");
        const VectorXd balance = ws.qd - free - cc.Jc.transpose() * cc.impulse - ws.row_J.transpose() * ws.row_impulse;
        require(balance.norm() < 1.0e-7, "simultaneous cable/contact momentum balance");
        require(slack ? std::abs(ws.row_impulse(0)) < 1.0e-9 : ws.row_impulse(0) < -0.01,
                "contact solve releases or tensions cable");
    }

    void mixed_constraints(int method)
    {
        auto world = load_world(std::string(ROOT_DIR) + "/tests/worlds/closed_chain_crank.world");
        auto axial = load_named("length_tendon");
        Linkage& m = world.linkage;
        const Rod& rod = axial.linkage.rods.back().rod;
        const int link = m.add_link(rod.link);
        const int base = m.add_rod(Rod(std::vector<int>(6, 0)), Linkage::NO_PARENT, Matrix4d::Identity(), {link});
        const int body = m.add_rod(rod, base, Matrix4d::Identity(), {}, link);
        const int u = m.rods[body].input_indices.front();
        m.set_line_actuator_control(u, LineActuatorControl::LengthBilateral);
        m.precompute_joints();
        LinkageData d(m);
        StepOptions opt;
        opt.dt = 0.001;
        opt.integrator = method == 0 ? Integrator::ImplicitEuler : Integrator::Imex;
        opt.imex.recover_inputs = true;
        opt.imex.solver.method = method == 2 ? ConstraintSolver::NcpAdmm : ConstraintSolver::IcfLagged;
        opt.imex.solver.ncp.eps_abs = 1.0e-9;
        opt.imex.solver.ncp.eps_rel = 1.0e-9;
        CollisionModel empty;
        const CollisionModel* cm = method >= 2 ? &empty : nullptr;
        StepWorkspace ws(m, cm, opt);
        StepInputs in;
        const int crank = m.dof_partition.driven_dofs.front();
        in.q_cmd = [crank](double t, VectorXd& q) { q(crank) = 0.01 * t * t; };
        in.displacement_command = [u](double t, VectorXd& y) { y(u) = 0.001 * t; };
        StepDiagnostics diag;
        for (int k = 0; k < 12; ++k)
        {
            require(step(m, cm, d, ws, k * opt.dt, in, opt, &diag), "mixed closure/coordinate/length step");
            const double t = (k + 1) * opt.dt;
            require(std::abs(d.q(crank) - 0.01 * t * t) < 1.0e-12, "known q with length control");
            require(d.lambda.size() == m.num_closure_rows() && d.lambda.allFinite(), "closure multipliers retained");
            inverse_dynamics_forward(m, d);
            compute_actuator_lengths(m, d);
            require(std::abs(d.actuator_lengths(u) - (0.3 - 0.001 * t)) < (method == 3 ? 1.0e-6 : 1.0e-8), "mixed length tracking");
        }
        EquilibriumWorkspace static_ws(m);
        for (EquilibriumMethod static_method : {EquilibriumMethod::DampedNewton, EquilibriumMethod::TrustRegionDogleg})
        {
            EquilibriumOptions static_options;
            static_options.method = static_method;
            require(solve_equilibrium(m, d, static_ws, static_options).converged,
                    "static closure/coordinate/length constraints solve together");
        }
    }
}

int main()
{
    try
    {
        length_FD("cable_arm");
        length_FD("continuum_arm"); // tendons through two rods
        parser_and_defaults();
        length_FD("spacer_disk_rod");
        residual_FD(false);
        residual_FD(true);
        unilateral_is_inequality();
        // Methods: 0 implicit Euler, 1 IMEX, 2 NCP, 3 ICF (2, 3 with a collision model).
        // Unilateral: 2, 3 (an inequality row).
        for (bool straight : {false, true})
            for (int method = 0; method < 4; ++method)
                for (LineActuatorControl mode : {LineActuatorControl::LengthBilateral, LineActuatorControl::LengthUnilateral})
                    if (method >= 2 || mode == LineActuatorControl::LengthBilateral)
                        stepping(straight, method, mode);
        for (int method = 0; method < 4; ++method) mixed_constraints(method);
        for (bool straight : {false, true})
            for (int method = 0; method < 4; ++method)
            {
                const double coarse = nonlinear_tracking(straight, method);
                if (straight && (method == 1 || method == 2))
                    require(nonlinear_tracking(straight, method, 0.0005) < 0.7 * coarse + 1.0e-10,
                            "nonlinear length error decreases with timestep");
            }
        for (ConstraintSolver method : {ConstraintSolver::NcpAdmm, ConstraintSolver::IcfLagged})
            for (bool slack : {false, true}) contact_rows(method, slack);
        for (bool straight : {false, true})
        {
            static_residual_FD(straight);
            for (EquilibriumMethod method : {EquilibriumMethod::DampedNewton, EquilibriumMethod::TrustRegionDogleg})
                for (double command : {0.294, 0.306}) static_length(straight, method, command);
        }
        std::cout << "Length actuator tests passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
