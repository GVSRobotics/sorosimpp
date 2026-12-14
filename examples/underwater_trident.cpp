// Three-filament swimming benchmark. Arguments are key=value; view plays the result.
#include "underwater/Trident.hpp"
#include "sorosimpp/algorithms/mechanics/DynamicsResidual.hpp"
#include "sorosimpp/viz/Configuration.hpp"
#ifdef SOROSIMPP_EXAMPLE_VIEWER
#include "sorosimpp/viz/Viewer.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

using namespace std;
using namespace Eigen;
using namespace sorosimpp;

int main(int argc, char** argv)
{
    try
    {
        map<string, string> args;
        bool view = false;
        for (int i = 1; i < argc; ++i)
        {
            const string arg = argv[i];
            if (arg == "view")
            {
                view = true;
                continue;
            }
            const auto eq = arg.find('=');
            if (eq == string::npos) throw invalid_argument("Expected key=value: " + arg);
            args[arg.substr(0, eq)] = arg.substr(eq + 1);
        }
        const auto text = [&](const string& key, const string& fallback)
        {
            const auto it = args.find(key);
            if (it == args.end()) return fallback;
            const string value = it->second;
            args.erase(it);
            return value;
        };
        const auto number = [&](const string& key, double fallback)
        {
            const string value = text(key, to_string(fallback));
            size_t used = 0;
            const double parsed = stod(value, &used);
            if (used != value.size() || !isfinite(parsed)) throw invalid_argument("Invalid " + key);
            return parsed;
        };
        const double dt = number("dt", 0.001), T = number("T", 3.0), rpm = number("rpm", 60.0);
        TridentOptions options;
        options.fluid_density = number("rho", 1000.0);
        options.youngs_modulus = number("E", 661900.0);
        options.drag_scale = number("drag", 1.0);
        options.added_mass_scale = number("added", 1.0);
        const double buoyancy = number("buoyancy", 1.0), gauss = number("gauss", 3.0);
        if ((buoyancy != 0.0 && buoyancy != 1.0) || gauss != floor(gauss) || gauss < 1 || gauss > 20)
            throw invalid_argument("buoyancy must be 0 or 1; gauss an integer from 1 to 20");
        options.buoyancy = buoyancy != 0.0;
        options.gauss_points = static_cast<int>(gauss);
        const string csv = text("csv", "trident_motion.csv");
        const string frames = text("frames", "");
        const string reference = text("reference", "");
        if (!args.empty()) throw invalid_argument("Unknown setting: " + args.begin()->first);
        if (dt <= 0 || T <= 0 || T / dt > 1e8 || abs(round(T / dt) * dt - T) > 1e-9)
            throw invalid_argument("T and dt must be positive, with T an integer number of steps");
#ifndef SOROSIMPP_EXAMPLE_VIEWER
        if (view)
            throw invalid_argument(
                "This build has no OpenGL viewer; use the trident scene in a viewer build");
#endif
        auto swimmer = build_trident(options);
        const Linkage& model = swimmer.model;
        LinkageData data(model);
        data.q = swimmer.q0;
        const double omega = rpm * 2.0 * acos(-1.0) / 60.0;
        data.qd(swimmer.motor) = omega;
        ImplicitEulerWorkspace ws;
        ws.resize(model.dof(), model.num_actuators());
        DAEKnownUnknown idx;
        idx.free_dofs = model.dof_partition.free_dofs;
        idx.driven_dofs = model.dof_partition.driven_dofs;
        idx.given_inputs = model.dof_partition.given_inputs;
        idx.solved_inputs = model.dof_partition.solved_inputs;
        VectorXd command = data.q, acceleration = VectorXd::Zero(model.dof());
        const DAEResidualFn residual = [&](bool jacobian)
        {
            if (jacobian)
                compute_dynamics_residual_jacobians(model, data, ws);
            else
                compute_dynamics_residual(model, data, ws);
        };
        const int n_steps = static_cast<int>(llround(T / dt));
        const int stride = max(1, static_cast<int>(llround(0.01 / dt)));
        ofstream motion(csv);
        if (!motion) throw runtime_error("Cannot write " + csv);
        motion << setprecision(17) << "time_s,dx_m,vx_m_s\n";
        ofstream shape;
        if (!frames.empty())
        {
            shape.open(frames);
            if (!shape) throw runtime_error("Cannot write " + frames);
            shape << setprecision(10) << "time_s,rod,sample,x_m,y_m,z_m,radius_m\n";
        }
        MatrixXd Q;
        VectorXd times;
        if (view)
        {
            Q.resize(model.dof(), n_steps / stride + 2);
            times.resize(Q.cols());
        }
        int n_frames = 0;
        const auto record = [&](double t)
        {
            motion << t << ',' << -(data.q(swimmer.slide) - swimmer.q0(swimmer.slide)) << ','
                   << -data.qd(swimmer.slide) << '\n';
            if (view)
            {
                Q.col(n_frames) = data.q;
                times(n_frames) = t;
                ++n_frames;
            }
            if (shape.is_open())
            {
                const auto geometry = compute_configuration(model, data.q, 30);
                for (int i = 0; i < model.num_rods(); ++i)
                {
                    if (model.rods[i].rod.is_rigid_joint) continue;
                    const auto& points = geometry.rod_frames[i];
                    for (int j = 0; j < static_cast<int>(points.size()); ++j)
                    {
                        const auto p = points[j].topRightCorner<3, 1>();
                        const double X = static_cast<double>(j) / (points.size() - 1);
                        shape << t << ',' << i << ',' << j << ',' << p.x() << ',' << p.y() << ',' << p.z()
                              << ',' << model.rods[i].rod.link.geometry.radius(X) << '\n';
                    }
                }
                for (int i = 0; i < 3; ++i)
                {
                    const Link& link = model.links[model.link_index[swimmer.rigid_links[i]]];
                    for (int j = 0; j <= 1; ++j)
                    {
                        Vector4d local(j * link.length(), 0, 0, 1);
                        const Vector4d p = geometry.tip_frames[swimmer.rigid_rods[i]] * local;
                        shape << t << ',' << swimmer.rigid_rods[i] << ',' << j << ',' << p.x() << ',' << p.y()
                              << ',' << p.z() << ',' << link.geometry.radius(0) << '\n';
                    }
                }
            }
        };
        record(0.0);
        double solve_seconds = 0.0;
        ImplicitEulerStats stats;
        const auto start = chrono::steady_clock::now();
        for (int k = 1; k <= n_steps; ++k)
        {
            const double t = k * dt;
            ws.q_n = data.q;
            ws.qd_n = data.qd;
            data.qd(swimmer.motor) = omega;
            command(swimmer.motor) = omega * t;
            const auto before = chrono::steady_clock::now();
            const bool ok = implicit_euler_DAE_solve(idx, ws.q_n, ws.qd_n, dt, data.q, data.qd, data.qdd,
                                                     data.u, data.lambda, ws, residual, 1e-9, 30, 0.0, &stats,
                                                     &acceleration, &command);
            solve_seconds += chrono::duration<double>(chrono::steady_clock::now() - before).count();
            if (!ok || !data.q.allFinite() || !data.qd.allFinite())
                throw runtime_error("Step failed at t=" + to_string(t));
            if (k % stride == 0 || k == n_steps) record(t);
        }
        const double wall = chrono::duration<double>(chrono::steady_clock::now() - start).count();
        motion.close();
        if (shape.is_open()) shape.close();
        cout << setprecision(9) << "Trident: " << model.dof() << " dof, " << n_steps << " steps, dt=" << dt
             << " s, " << rpm << " rpm\nsolver_seconds=" << solve_seconds << " wall_seconds=" << wall
             << " realtime_factor=" << T / solve_seconds
             << " solver_ms_per_step=" << 1000 * solve_seconds / n_steps
             << "\nfinal_dx_m=" << -(data.q(swimmer.slide) - swimmer.q0(swimmer.slide))
             << " final_vx_m_s=" << -data.qd(swimmer.slide) << "\ntrajectory=" << csv << '\n';
        if (!reference.empty())
        {
            ifstream input(reference), output(csv);
            if (!input) throw runtime_error("Cannot read reference " + reference);
            string line;
            getline(input, line);
            getline(output, line);
            vector<std::array<double, 3>> samples;
            while (getline(output, line))
            {
                replace(line.begin(), line.end(), ',', ' ');
                istringstream row(line);
                std::array<double, 3> value{};
                if (row >> value[0] >> value[1] >> value[2]) samples.push_back(value);
            }
            double sum_x = 0, sum_v = 0;
            int count = 0;
            size_t cursor = 0;
            while (getline(input, line))
            {
                replace(line.begin(), line.end(), ',', ' ');
                istringstream row(line);
                double t, x, v;
                if (!(row >> t >> x >> v)) throw runtime_error("Invalid reference row");
                if (t < samples.front()[0] || t > samples.back()[0] + 1e-10) continue;
                while (cursor + 1 < samples.size() && samples[cursor + 1][0] < t) ++cursor;
                const auto& a = samples[cursor];
                const auto& b = samples[min(cursor + 1, samples.size() - 1)];
                const double f = b[0] > a[0] ? (t - a[0]) / (b[0] - a[0]) : 0;
                sum_x += pow(a[1] + f * (b[1] - a[1]) - x, 2);
                sum_v += pow(a[2] + f * (b[2] - a[2]) - v, 2);
                ++count;
            }
            if (count < 2) throw runtime_error("Reference must overlap at least two trajectory samples");
            cout << "reference_samples=" << count << " displacement_rmse_m=" << sqrt(sum_x / count)
                 << " velocity_rmse_m_s=" << sqrt(sum_v / count) << '\n';
        }
#ifdef SOROSIMPP_EXAMPLE_VIEWER
        if (view)
        {
            vector<RigidBodySegment> bodies{{swimmer.rigid_rods[0], swimmer.rigid_rods[1],
                                             &model.links[model.link_index[swimmer.rigid_links[0]]]},
                                            {swimmer.rigid_rods[1], swimmer.rigid_rods[2],
                                             &model.links[model.link_index[swimmer.rigid_links[1]]]},
                                            {swimmer.rigid_rods[2], swimmer.rigid_rods[2] + 1,
                                             &model.links[model.link_index[swimmer.rigid_links[2]]]}};
            play_trajectory(model, Q.leftCols(n_frames), times.head(n_frames), bodies);
        }
#endif
        return 0;
    }
    catch (const exception& error)
    {
        cerr << error.what() << '\n';
        return 1;
    }
}
