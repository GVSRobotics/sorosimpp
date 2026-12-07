#include "HurdfInternal.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp
{
using namespace hurdf;

namespace
{
    // ---- World files: SDFormat elements, values as element text ----

    // <pose>x y z roll pitch yaw</pose>
    Matrix4d pose(const ptree& node)
    {
        const auto text = node.get_optional<std::string>("pose");
        if (!text) return Matrix4d::Identity();
        std::istringstream input(*text);
        Vector3d xyz, rpy;
        std::string extra;
        require(bool(input >> xyz.x() >> xyz.y() >> xyz.z() >> rpy.x() >> rpy.y() >> rpy.z())
                    && !(input >> extra) && xyz.allFinite() && rpy.allFinite(),
                "<pose> takes six numbers (x y z roll pitch yaw): " + *text);
        return transform(xyz, rpy);
    }

    // <physics>: simulation settings for the app that steps the world.
    WorldPhysics world_physics(const ptree& node)
    {
        only_children(node, {"max_step_size", "integrator", "formulation", "solver", "contact_margin", "speculative_margin", "contact",
                            "icf", "admm", "zanna"}, "<physics>");
        WorldPhysics option;
        if (const auto dt = optional<double>(node, "max_step_size"))
        {
            require(std::isfinite(*dt) && *dt > 0.0, "<max_step_size> must be positive");
            option.timestep = *dt;
        }
        option.integrator = optional<std::string>(node, "integrator");
        require(!option.integrator || *option.integrator == "imex" || *option.integrator == "implicit",
                "<integrator> must be imex or implicit");
        option.formulation = optional<std::string>(node, "formulation");
        require(!option.formulation || *option.formulation == "compliant" || *option.formulation == "ncp",
                "<formulation> must be compliant or ncp");
        option.solver = optional<std::string>(node, "solver");
        require(!option.solver || *option.solver == "icf" || *option.solver == "admm", "<solver> must be icf or admm");
        // Each formulation has one solver: either of the two elements implies the other.
        if (option.solver)
        {
            const std::string implied = *option.solver == "icf" ? "compliant" : "ncp";
            require(!option.formulation || *option.formulation == implied,
                    "<solver>" + *option.solver + "</solver> is for the " + implied + " formulation");
            option.formulation = implied;
        }
        else if (option.formulation)
            option.solver = *option.formulation == "compliant" ? "icf" : "admm";
        if (const auto margin = optional<double>(node, "contact_margin"))
        {
            require(std::isfinite(*margin) && *margin >= 0.0, "<contact_margin> must be non-negative");
            option.margin = *margin;
        }
        if (const auto margin = optional<double>(node, "speculative_margin"))
        {
            require(std::isfinite(*margin) && *margin >= 0.0, "<speculative_margin> must be non-negative");
            option.speculative_margin = *margin;
        }
        auto count = [&](const char* key) -> std::optional<int>
        {
            const auto value = optional<int>(node, key);
            require(!value || *value > 0, std::string(key) + " must be positive");
            return value;
        };
        if (const auto icf = node.get_child_optional("icf")) only_children(*icf, {"max_iterations"}, "<icf>");
        if (const auto admm = node.get_child_optional("admm"))
            only_children(*admm, {"max_iterations", "anderson", "tolerance", "restitution", "penetration_correction",
                                 "rolling_spinning_resistance", "warm_start_penalty"}, "<admm>");
        option.icf_iterations = count("icf.max_iterations");
        option.admm_iterations = count("admm.max_iterations");
        option.admm_anderson = count("admm.anderson");
        auto number = [&](const char* key, double low, double high) -> std::optional<double>
        {
            const auto value = optional<double>(node, key);
            require(!value || (std::isfinite(*value) && *value >= low && *value <= high), std::string(key) + " is out of range");
            return value;
        };
        option.admm_tolerance = number("admm.tolerance", 1e-15, 1.0);
        option.admm_restitution = number("admm.restitution", 0.0, 1.0);
        option.admm_penetration_correction = number("admm.penetration_correction", 1e-6, 1.0);
        option.admm_rolling_spinning = optional<bool>(node, "admm.rolling_spinning_resistance");
        option.admm_warmstart_rho = optional<bool>(node, "admm.warm_start_penalty");
        option.contact = node.get<bool>("contact", true);
        return option;
    }

    // <surface>: any subset of the contact material; the rest keep `params`.
    ContactParams surface(const ptree& node, ContactParams params = {})
    {
        only_children(node, {"contact", "friction"}, "<surface>");
        auto read = [](const ptree& part, const std::map<std::string, double*>& fields, const std::string& where)
        {
            for (const auto& [key, value] : part)
            {
                if (is_meta(key) || key == "model") continue;
                const auto field = fields.find(key);
                require(field != fields.end(), "Unknown element <" + key + "> in " + where);
                const double number = value.get_value<double>();
                require(std::isfinite(number) && number >= 0.0, "Invalid <" + key + "> in " + where);
                *field->second = number;
            }
        };
        if (const auto contact = node.get_child_optional("contact"))
        {
            if (const auto model = contact->get_optional<std::string>("model"))
            {
                require(*model == "hunt_crossley" || *model == "kelvin_voigt",
                        "Contact model must be hunt_crossley or kelvin_voigt");
                params.normal_model = *model == "hunt_crossley" ? ContactParams::NormalModel::HuntCrossley
                                                                : ContactParams::NormalModel::KelvinVoigt;
            }
            read(*contact, {{"stiffness", &params.k}, {"exponent", &params.n}, {"dissipation", &params.d},
                            {"damping", &params.c}}, "<surface><contact>");
        }
        if (const auto friction = node.get_child_optional("friction"))
            read(*friction, {{"coefficient", &params.mu}, {"rolling", &params.mu_roll}, {"spinning", &params.mu_spin},
                             {"stiction_velocity", &params.eps_s}, {"stiction_angular_velocity", &params.eps_w}},
                 "<surface><friction>");
        return params;
    }

    // An SDFormat <geometry> as the URDF one the shape and visual readers take, and
    // the rotation of a plane's <normal>.
    ptree urdf_geometry(const ptree& geometry, Matrix4d& plane_frame)
    {
        only_children(geometry, {"plane", "box", "cylinder", "sphere", "capsule", "ellipsoid", "cone", "mesh"}, "<geometry>");
        ptree out;
        auto copy = [&](const std::string& shape, const std::string& from, const std::string& to, bool required)
        {
            const auto value = geometry.get_optional<std::string>(shape + "." + from);
            require(value || !required, "<" + shape + "> needs <" + from + ">");
            if (value) out.put(shape + ".<xmlattr>." + to, *value);
        };
        if (const auto plane = geometry.get_child_optional("plane"))
        {
            only_children(*plane, {"normal", "size", "two_sided"}, "<plane>");
            out.put("plane.<xmlattr>.two_sided", plane->get<bool>("two_sided", false) ? "true" : "false");
            const Vector3d n = vector3(plane->get<std::string>("normal", "0 0 1"));
            require(n.norm() > 0.0, "Zero plane normal");
            plane_frame.topLeftCorner<3, 3>() = Quaterniond::FromTwoVectors(Vector3d::UnitZ(), n).toRotationMatrix();
        }
        if (geometry.get_child_optional("box")) copy("box", "size", "size", true);
        for (const char* shape : {"cylinder", "capsule", "cone"})
            if (geometry.get_child_optional(shape))
            {
                copy(shape, "radius", "radius", true);
                copy(shape, "length", "length", true);
            }
        if (geometry.get_child_optional("ellipsoid")) copy("ellipsoid", "radii", "radii", true);
        if (geometry.get_child_optional("sphere")) copy("sphere", "radius", "radius", true);
        if (geometry.get_child_optional("mesh"))
        {
            copy("mesh", "uri", "filename", true);
            copy("mesh", "scale", "scale", false);
        }
        return out;
    }
} // namespace

    const RobotInfo& LoadedWorld::robot(const std::string& robot_name) const
    {
        for (const auto& r : robots)
            if (r.name == robot_name) return r;
        throw std::runtime_error("Unknown robot: " + robot_name);
    }

    namespace
    {
        // "robot/link" -> {robot, link}; a bare "link" must belong to one robot only.
        std::pair<const RobotInfo*, std::string> find_link(const LoadedWorld& world, const std::string& name)
        {
            if (const auto slash = name.find('/'); slash != std::string::npos)
                return {&world.robot(name.substr(0, slash)), name.substr(slash + 1)};
            const RobotInfo* found = nullptr;
            for (const RobotInfo& r : world.robots)
                if (r.link_rods.count(name) || r.soft_link_rods.count(name))
                {
                    require(!found, "Link " + name + " is in several robots: use robot/link");
                    found = &r;
                }
            require(found, "Unknown link: " + name);
            return {found, name};
        }
    }

    const std::vector<int>& LoadedWorld::geometries(const std::string& name) const
    {
        if (const auto env = environment_geometries.find(name); env != environment_geometries.end())
            return env->second;
        const auto [robot, link] = find_link(*this, name);
        const auto it = robot->link_geometries.find(link);
        require(it != robot->link_geometries.end(), "Unknown link: " + name);
        return it->second;
    }

    BodyFrame LoadedWorld::frame(const std::string& name) const
    {
        const auto [robot, link] = find_link(*this, name);
        return robot->frame(linkage, link);
    }

    BodyFrame LoadedWorld::frame(const std::string& name, double X) const
    {
        const auto [robot, link] = find_link(*this, name);
        return robot->frame(linkage, link, X);
    }

    bool is_world_file(const std::string& path)
    {
        const ptree document = read_xml_file(path);
        if (document.get_child_optional("sdf")) return true;
        require(bool(document.get_child_optional("robot")), path + ": neither a robot (<robot>) nor a world (<sdf>) file");
        return false;
    }

    LoadedWorld load_world(const std::string& path, const WorldOptions& options)
    {
        const ptree document = read_xml_file(path);
        const auto& world = document.get_child("sdf.world");
        only_children(document.get_child("sdf"), {"world"}, "<sdf>");
        only_children(world, {"gravity", "physics", "surface", "include", "model", "joint_control",
                             "disable_collisions"}, "<world>");
        const std::filesystem::path base = std::filesystem::path(path).parent_path();
        LoadedWorld result;
        result.path = path;
        result.name = world.get<std::string>("<xmlattr>.name", "");
        if (const auto material = world.get_child_optional("surface"))
            result.contact = surface(*material);
        if (const auto physics = world.get_child_optional("physics"))
            result.physics = world_physics(*physics);

        // Joint control: the world's <joint_control> block, then the caller's overrides.
        std::map<std::string, JointControl> control;
        if (const auto actuators = world.get_child_optional("joint_control"))
            for (const auto& entry : *actuators)
                if (!is_meta(entry.first))
                    control[entry.second.get<std::string>("<xmlattr>.joint")] = joint_control(entry.first);
        for (const auto& [key, mode] : options.control) control[key] = mode;

        auto pose_of = [&](const std::string& name, const ptree& node)
        {
            const auto it = options.poses.find(name);
            return it != options.poses.end() ? it->second : pose(node);
        };

        // Robots, in file order, into one Linkage.
        std::vector<ptree> robot_documents;
        std::vector<HurdfOptions> robot_options;
        std::set<std::string> names;
        for (const auto& entry : world)
        {
            if (entry.first != "include") continue;
            const auto& node = entry.second;
            only_children(node, {"uri", "name", "pose", "base", "self_collide", "joint_limits", "mesh_colors"}, "<include>");
            const std::filesystem::path file =
                resource("Robot file", node.get<std::string>("uri"), base, options.package_dirs);
            robot_documents.push_back(read_xml_file(file.string()));
            RobotInfo robot;
            robot.path = file.string();
            robot.name = node.get<std::string>("name",
                robot_documents.back().get<std::string>("robot.<xmlattr>.name", ""));
            require(!robot.name.empty() && names.insert(robot.name).second,
                    "World robots need distinct names: " + robot.name);
            HurdfOptions opt;
            opt.base_pose = pose_of(robot.name, node);
            const auto base_type = node.get<std::string>("base", "fixed");
            require(base_type == "fixed" || base_type == "floating", "<base> must be fixed or floating");
            opt.floating_base = base_type == "floating";
            const std::string prefix = robot.name + "/";
            for (const auto& [key, mode] : control)
                if (key.rfind(prefix, 0) == 0) opt.control.emplace(key.substr(prefix.size()), mode);
            opt.self_collision = node.get<bool>("self_collide", true);
            opt.joint_limits = node.get<bool>("joint_limits", true);
            opt.mesh_colors = node.get<bool>("mesh_colors", false);
            assemble_robot(robot_documents.back().get_child("robot"), opt, result.linkage,
                          result.actuators, robot);
            robot_options.push_back(opt);
            result.robots.push_back(std::move(robot));
        }
        for (const auto& [key, unused] : control)
            require(names.count(key.substr(0, key.find('/'))), "Control override for unknown robot: " + key);

        result.linkage.set_gravity_vector(vector3(world.get<std::string>("gravity", "0 0 -9.81")));
        // One linkage, one Zanna order: the world's <physics><zanna>, else the
        // robots' (which must agree).
        std::optional<int> zanna = read_zanna_order(world, "physics.zanna");
        if (!zanna)
            for (const ptree& doc : robot_documents)
                if (const auto order = read_zanna_order(doc.get_child("robot"), "hurdf.zanna.<xmlattr>.order"))
                {
                    require(!zanna || *zanna == *order,
                            "World robots set different Zanna orders; set <physics><zanna> in the world");
                    zanna = order;
                }
        result.linkage.zanna_order = zanna.value_or(4);
        result.linkage.precompute_joints();
        for (size_t i = 0; i < robot_documents.size(); ++i)
            finish_robot(robot_documents[i].get_child("robot"), result.linkage, result.robots[i]);

        // Fixed models first, then each robot's shapes.
        for (const auto& entry : world)
        {
            if (entry.first != "model") continue;
            const auto& node = entry.second;
            const auto name = node.get<std::string>("<xmlattr>.name");
            only_children(node, {"static", "pose", "link"}, "model " + name);
            require(node.get<bool>("static", false),
                    "model " + name + ": only <static>true</static> models; a moving object is an <include>");
            require(!result.environment_geometries.count(name) && !names.count(name),
                    "Duplicate world name: " + name);
            const Matrix4d model_pose = pose_of(name, node);
            std::vector<int>& geometries = result.environment_geometries[name];
            for (const auto& link_entry : node)
            {
                if (link_entry.first != "link") continue;
                const ptree& link = link_entry.second;
                only_children(link, {"pose", "collision", "visual"}, "a link of model " + name);
                const Matrix4d link_pose = model_pose * pose(link);
                for (const auto& item : link)
                {
                    if (item.first == "collision")
                    {
                        only_children(item.second, {"pose", "geometry", "surface"}, "a collision of model " + name);
                        Matrix4d plane = Matrix4d::Identity();
                        const ptree geometry = urdf_geometry(item.second.get_child("geometry"), plane);
                        const int index = result.collision.add_environment_primitive(
                            collision_shape(geometry, {base, options.package_dirs}, true),
                            link_pose * pose(item.second) * plane);
                        if (const auto material = item.second.get_child_optional("surface"))
                            result.collision.set_geometry_contact_params(index, surface(*material, result.contact));
                        geometries.push_back(index);
                    }
                    else if (item.first == "visual")
                    {
                        only_children(item.second, {"pose", "geometry", "material"}, "a visual of model " + name);
                        Matrix4d plane = Matrix4d::Identity();
                        ptree visual;
                        visual.add_child("geometry", urdf_geometry(item.second.get_child("geometry"), plane));
                        if (const auto color = item.second.get_optional<std::string>("material.diffuse"))
                            visual.put("material.color.<xmlattr>.rgba", *color);
                        if (auto spec = visual_spec(visual, ""))
                        {
                            spec->origin = link_pose * pose(item.second);
                            result.visuals.push_back(*spec);
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < robot_documents.size(); ++i)
            robot_collisions(robot_documents[i].get_child("robot"),
                            {std::filesystem::path(result.robots[i].path).parent_path(), options.package_dirs}, result.linkage,
                            robot_options[i].self_collision, result.contact, result.collision, result.robots[i]);

        // "name" = a fixed model, "robot/link" = a robot link.
        auto geometries_of = [&](const std::string& name) -> const std::vector<int>&
        {
            if (const auto env = result.environment_geometries.find(name); env != result.environment_geometries.end())
                return env->second;
            const auto slash = name.find('/');
            require(slash != std::string::npos, "disable_collisions names an unknown item: " + name);
            const RobotInfo& robot = result.robot(name.substr(0, slash));
            const auto link = robot.link_geometries.find(name.substr(slash + 1));
            require(link != robot.link_geometries.end(), "disable_collisions names an unknown link: " + name);
            return link->second;
        };
        for (const auto& entry : world)
            if (entry.first == "disable_collisions")
                disable_pair(result.collision, geometries_of(entry.second.get<std::string>("<xmlattr>.a")),
                            geometries_of(entry.second.get<std::string>("<xmlattr>.b")));
        build_contact_pairs(result.linkage, result.collision);
        return result;
    }
} // namespace sorosimpp
