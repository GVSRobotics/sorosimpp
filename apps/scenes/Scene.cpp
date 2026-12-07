// Loading a scene file (see Scene.hpp), and the overrides every scene takes.

#include "Scene.hpp"

#include "sorosimpp/Simulation.hpp"

#include <fstream>
#include <regex>
#include <set>
#include <sstream>

#include <coal/shape/geometric_shapes.h>

#include "sorosimpp/algorithms/contact/CollisionKinematics.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/viz/Configuration.hpp"

using namespace std;
using namespace Eigen;
namespace fs = std::filesystem;

namespace sorosimpp
{
    double arg_num(const SceneArgs& a, const std::string& key, double fallback)
    {
        const auto it = a.find(key);
        if (it == a.end() || it->second.empty()) return fallback;
        size_t used = 0;
        double value = 0.0;
        try { value = std::stod(it->second, &used); } catch (const std::exception&) { used = 0; }
        if (used == 0 || used != it->second.size() || !std::isfinite(value))
            throw std::invalid_argument(key + ": not a number: " + it->second);
        return value;
    }

    std::vector<RobotPackage> robot_packages()
    {
        return load_robot_packages(models_dir() / "robots" / "packages.xml");
    }

    std::vector<fs::path> package_dirs() { return {models_dir() / "robots", asset_cache_dir()}; }

    namespace
    {
        bool is_robot_file(const fs::path& file) { return file.extension() != ".world" && file.extension() != ".sdf"; }

        std::string read_text(const fs::path& file)
        {
            std::ifstream in(file, std::ios::binary);
            if (!in) throw std::runtime_error("Cannot open " + file.string());
            std::ostringstream text;
            text << in.rdbuf();
            return text.str();
        }

        // Throws MissingPackage when a package:// file named in `file`, or in the robots it
        // includes, belongs to a listed package that is not installed. Meshes only with `meshes`.
        void require_packages(const fs::path& file, bool meshes)
        {
            static const std::regex uri_pattern(R"((package://[^"<\s]+))");
            static const std::regex include_pattern(R"(<uri>\s*([^<\s]+)\s*</uri>)");
            const std::string text = read_text(file);
            const auto dirs = package_dirs();
            for (std::sregex_iterator it(text.begin(), text.end(), uri_pattern), end; it != end; ++it)
            {
                const std::string uri = (*it)[1];
                const bool robot = fs::path(uri).extension() == ".urdf";
                if (!resolve_resource(uri, file.parent_path(), dirs).empty() || !(robot || meshes)) continue;
                const std::string name = uri.substr(10, uri.find('/', 10) - 10);
                for (const RobotPackage& p : robot_packages())
                    if (p.name == name && !has_robot_package(p)) throw MissingPackage(p, robot);
            }
            if (is_robot_file(file)) return;
            for (std::sregex_iterator it(text.begin(), text.end(), include_pattern), end; it != end; ++it)
            {
                const fs::path robot = resolve_resource((*it)[1], file.parent_path(), dirs);
                if (!robot.empty() && robot.extension() == ".urdf") require_packages(robot, meshes);
            }
        }

        // The lowest point of the robot at q = 0: its collision shapes and soft links.
        double lowest_point(const LoadedRobot& r)
        {
            double z = 0.0;
            const VectorXd q = VectorXd::Zero(r.linkage.dof());
            const ConfigurationFrames frames = compute_configuration(r.linkage, q);
            for (int i = 0; i < r.linkage.num_rods(); ++i)
                for (const Matrix4d& g : frames.rod_frames[static_cast<size_t>(i)])
                {
                    const Rod& rod = r.linkage.rods[static_cast<size_t>(i)].rod;
                    const bool circular = !rod.is_rigid_joint && rod.link.geometry.type == CrossSectionType::Circular;
                    z = std::min(z, g(2, 3) - (circular ? rod.link.geometry.radius(0.0) : 0.0));
                }
            if (!r.collision.geometries.empty())
            {
                LinkageData data(r.linkage);
                data.q = q;
                inverse_dynamics_forward(r.linkage, data);
                CollisionData cd(r.collision);
                compute_collision_update(r.collision, data, cd);
                for (size_t i = 0; i < cd.world_aabb.size(); ++i)
                    if (cd.has_aabb[i]) z = std::min(z, static_cast<double>(cd.world_aabb[i].lo[2]));
            }
            return z;
        }

        // A robot file on its own, as a world. Settings: floating (a free base), no_joint_limits (the
        // URDF limits not enforced), control=motion|effort (for the joints the file leaves passive) and
        // add_floor (the robot lifted so that it starts just above the floor).
        LoadedWorld load_robot_as_world(const fs::path& file, const SceneArgs& args, const WorldOptions& options)
        {
            HurdfOptions o;
            o.package_dirs = options.package_dirs;
            o.floating_base = arg_flag(args, "floating");
            o.joint_limits = !arg_flag(args, "no_joint_limits");
            LoadedRobot r = load_robot(file.string(), o);

            bool reload = false;
            if (const std::string control = arg_text(args, "control"); !control.empty() && control != "passive")
            {
                if (control != "motion" && control != "effort")
                    throw std::invalid_argument("control: motion, effort or passive, not " + control);
                for (const HurdfJoint& j : r.joints)
                    if (j.movable && j.control == JointControl::Passive
                        && (j.type == "revolute" || j.type == "continuous" || j.type == "prismatic"))
                    {
                        o.control[j.name] = control == "motion" ? JointControl::Motion : JointControl::Effort;
                        reload = true;
                    }
            }
            const bool floor = arg_flag(args, "add_floor");
            if (const double z = floor ? lowest_point(r) : 0.0; z < 0.0 || (floor && o.floating_base))
            {
                o.base_pose(2, 3) += 0.01 - z;
                reload = true;
            }
            if (reload) r = load_robot(file.string(), o);

            LoadedWorld w;
            w.name = file.stem().string();
            w.path = file.string();
            w.robots.push_back(static_cast<const RobotInfo&>(r));
            w.linkage = std::move(r.linkage);
            w.actuators = std::move(r.actuators);
            w.collision = std::move(r.collision);
            if (floor)
            {
                if (w.collision.geometries.empty())
                    std::cout << "note: " << w.name << " has no collision shapes: it will fall through the floor\n";
                w.environment_geometries["floor"] = {
                    w.collision.add_environment_primitive(coal::Halfspace(Vector3d::UnitZ(), 0.0))};
                build_contact_pairs(w.linkage, w.collision);
            }
            return w;
        }

        int missing_meshes(const LoadedWorld& w)
        {
            int n = 0;
            const auto dirs = package_dirs();
            const auto count = [&](const std::vector<HurdfVisualSpec>& visuals, const std::string& path)
            {
                for (const HurdfVisualSpec& v : visuals)
                    if (v.kind == HurdfVisualSpec::Kind::Mesh && resolve_resource(v.mesh, fs::path(path).parent_path(), dirs).empty()) ++n;
            };
            for (const RobotInfo& r : w.robots) count(r.visuals, r.path);
            count(w.visuals, w.path);
            return n;
        }
    } // namespace

    std::shared_ptr<WorldModel> load_scene(Scene& sc, const std::string& file, const SceneArgs& args, bool visuals,
                                          WorldOptions options)
    {
        fs::path path = arg_text(args, "world", file);
        if (path.extension().empty()) path = models_dir() / "worlds" / (path.string() + ".world");
        if (options.package_dirs.empty()) options.package_dirs = package_dirs();
        require_packages(path, visuals && !arg_flag(args, "skip_meshes"));

        std::shared_ptr<WorldModel> m(new WorldModel);
        m->world = is_robot_file(path) ? load_robot_as_world(path, args, options) : load_world(path.string(), options);
        const WorldPhysics& o = m->world.physics;
        sc.name = fs::path(file).stem().string();
        sc.S = &m->world.linkage;
        sc.cm = o.contact ? &m->world.collision : nullptr;
        contact_options(m->world, sc.opt);
        if (o.timestep) sc.dt = *o.timestep;
        if (o.integrator) sc.integrator = *o.integrator == "implicit" ? Integrator::ImplicitEuler : Integrator::Imex;
        sc.formulation_fixed = o.formulation.has_value();
        sc.q0 = VectorXd::Zero(m->world.linkage.dof());
        sc.owner = m;

        sc.rod_names.assign(static_cast<size_t>(sc.S->num_rods()), {});
        sc.q_lower = VectorXd::Zero(sc.S->dof());
        sc.q_upper = VectorXd::Zero(sc.S->dof());
        int moving = 0;
        for (const RobotInfo& r : m->world.robots) moving += r.rod_end > r.rod_begin;
        for (const RobotInfo& r : m->world.robots)
        {
            const std::string prefix = moving > 1 ? r.name + "/" : "";
            for (const HurdfJoint& j : r.joints)
                if (j.movable && j.rod >= 0)
                {
                    sc.rod_names[static_cast<size_t>(j.rod)] = prefix + j.name;
                    if (j.lower < j.upper && (j.type == "revolute" || j.type == "prismatic"))
                    {
                        sc.q_lower(j.q) = j.lower;
                        sc.q_upper(j.q) = j.upper;
                    }
                }
            for (const auto& [link, rod] : r.soft_link_rods) sc.rod_names[static_cast<size_t>(rod)] = prefix + link;
            for (int i = r.rod_begin; i < r.rod_end; ++i) // the floating base has no joint of the file
                if (sc.rod_names[static_cast<size_t>(i)].empty() && sc.S->rods[static_cast<size_t>(i)].n_dof > 0)
                    sc.rod_names[static_cast<size_t>(i)] = prefix + r.root + " (base)";
            for (const auto& [link, rod] : r.link_rods) sc.link_rods[link] = rod;
            for (const auto& [link, rod] : r.soft_link_rods) sc.link_rods[link] = rod;
        }

        // The inputs, once the builder is done with the model (it may change how a cable is driven).
        sc.describe_controls = [m](Scene& s)
        {
            const Linkage& S = *s.S;
            std::set<int> seen; // inputs, a shared one once
            for (const RobotInfo& r : m->world.robots)
            {
                const std::string prefix = m->world.robots.size() > 1 ? r.name + "/" : "";
                const auto line_input = [&](const std::string& name, int u)
                {
                    if (u < 0 || !seen.insert(u).second) return;
                    const bool length = static_cast<size_t>(u) < S.line_actuator_control.size()
                                        && S.line_actuator_control[static_cast<size_t>(u)] != LineActuatorControl::Force;
                    s.controls.push_back({prefix + name, length ? ControlInput::Kind::Length : ControlInput::Kind::Force, u});
                };
                for (const HurdfJoint& j : r.joints)
                {
                    if (!j.movable || j.rod < 0 || j.control == JointControl::Passive) continue;
                    const Linkage::RodNode& node = S.rods[static_cast<size_t>(j.rod)];
                    const std::vector<std::string> labels = categorize_rigid_dof(node.rod);
                    for (int i = 0; i < node.n_dof; ++i)
                    {
                        ControlInput c;
                        c.name = prefix + j.name + (node.n_dof > 1 ? " " + labels[static_cast<size_t>(i)] : "");
                        c.angular = labels[static_cast<size_t>(i)].rfind("rotation", 0) == 0;
                        if (j.control == JointControl::Motion)
                        {
                            c.kind = ControlInput::Kind::Motion;
                            c.index = node.q_start + i;
                            c.lower = s.q_lower(c.index);
                            c.upper = s.q_upper(c.index);
                        }
                        else if (j.u >= 0)
                            c.index = j.u + i;
                        if (c.index >= 0) s.controls.push_back(c);
                        if (j.u >= 0) seen.insert(j.u + i);
                    }
                }
                for (const auto& [link, rod] : r.soft_link_rods)
                {
                    const auto& inputs = S.rods[static_cast<size_t>(rod)].input_indices;
                    for (size_t i = 0; i < inputs.size(); ++i) line_input(link + " actuator" + (inputs.size() > 1 ? " " + std::to_string(i + 1) : ""), inputs[i]);
                }
                for (const HurdfStraightActuator& a : r.straight_actuators)
                    line_input(!a.input.empty() ? a.input : !a.name.empty() ? a.name : (a.joint.empty() ? a.link : a.joint) + " cable", a.u);
            }
        };

        if (visuals)
        {
            if (const int n = missing_meshes(m->world); n > 0)
                std::cout << "note: " << n << " visual mesh" << (n > 1 ? "es" : "") << " of " << sc.name << " not found\n";
            m->visuals = load_world_visuals(m->world, options.package_dirs, /*skip_missing_meshes=*/true);
            sc.visual_meshes = m->visuals.instances;
            sc.visual_owner = m;
        }
        return m;
    }

    SceneEntry file_scene(const std::string& path)
    {
        const fs::path full = fs::absolute(path);
        return {full.filename().string(), full.filename().string(), full.string(),
                [file = full.string()](const SceneArgs& args, bool visuals)
                {
                    auto sc = std::make_unique<Scene>();
                    load_scene(*sc, file, args, visuals);
                    return sc;
                }};
    }

    void apply_overrides(Scene& sc, const SceneArgs& a)
    {
        ImexStepOptions& opt = sc.opt;
        NcpAdmmOptions& ncp = opt.solver.ncp;
        IcfOptions& icf = opt.solver.icf;
        const auto number = [&](const char* key, double& value) { value = arg_num(a, key, value); };
        const auto integer = [&](const char* key, int& value) { value = static_cast<int>(arg_num(a, key, value)); };
        const auto on_off = [&](const char* key, bool& value) { value = arg_num(a, key, value ? 1.0 : 0.0) != 0.0; };

        if (const auto f = arg_text(a, "formulation"); !f.empty())
            opt.solver.method = f == "ncp" ? ConstraintSolver::NcpAdmm : ConstraintSolver::IcfLagged;
        if (const auto i = arg_text(a, "integrator"); !i.empty())
            sc.integrator = i == "implicit" ? Integrator::ImplicitEuler : Integrator::Imex;
        number("dt", sc.dt);
        number("T", sc.T);

        number("mu", opt.contact.mu);
        number("k", opt.contact.k);
        number("c", opt.contact.c);
        number("d", opt.contact.d);
        number("eps_s", opt.contact.eps_s);
        number("mu_roll", opt.contact.mu_roll);
        number("mu_spin", opt.contact.mu_spin);
        if (arg_flag(a, "noroll")) opt.contact.mu_roll = opt.contact.mu_spin = 0.0;
        number("merge", sc.junction_merge_tol);
        number("spec_margin", opt.speculative_margin);
        on_off("coll_warm", opt.collision_warmstart);
        integer("coll_threads", opt.collision_threads);

        integer("icf_miniter", icf.newton_min_iters);
        on_off("icf_lowrank", icf.low_rank);

        if (arg_flag(a, "rigid")) ncp.rigid = true;
        if (arg_flag(a, "soft")) ncp.rigid = false;
        if (arg_flag(a, "ncproll")) ncp.roll_spin_friction = true;
        integer("aa", ncp.anderson_capacity);
        number("restitution", ncp.restitution);
        number("ncp_eps", ncp.eps_abs);
        ncp.eps_rel = arg_num(a, "ncp_epsrel", arg_num(a, "ncp_eps", ncp.eps_rel));
        on_off("ncp_polish", ncp.polish);
        integer("polish_stable", ncp.polish_stable);
        number("ncp_rho_ratio", ncp.rho_update_ratio);
        number("ncp_rho0", ncp.rho0);
        integer("ncp_iters", ncp.max_iters);
        integer("ncp_miniter", ncp.min_iters);
        number("ncp_alpha", ncp.alpha);
        on_off("ncp_warmrho", ncp.warmstart_rho);
        on_off("ncp_warm", ncp.warmstart);
        if (const auto rule = arg_text(a, "ncp_rule"); !rule.empty())
            ncp.update_rule = rule == "spectral" ? NcpAdmmUpdateRule::Spectral
                            : rule == "constant" ? NcpAdmmUpdateRule::Constant
                                                 : NcpAdmmUpdateRule::Osqp;

        if (sc.S && (arg_flag(a, "mt") || arg_flag(a, "threads"))) // joint-kinematics threads
        {
            Linkage& L = const_cast<Linkage&>(*sc.S); // the builder owns it, mutable; set before any run
            on_off("mt", L.is_joints_multithreaded);
            integer("threads", L.n_joint_threads);
        }
    }
} // namespace sorosimpp
