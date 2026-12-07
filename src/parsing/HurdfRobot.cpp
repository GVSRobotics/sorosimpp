#include "HurdfInternal.hpp"

#include "sorosimpp/algorithms/mechanics/StraightActuation.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"

#include <coal/shape/geometric_shapes.h>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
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
    Link rigid_link(const ptree& element)
    {
        Link link;
        link.is_soft = false;
        if (const auto rigid = element.get_child_optional("hurdf.rigid"))
        {
            // Inertia from geometry and density (Link::validate).
            require(!element.get_child_optional("inertial"),
                    "<hurdf><rigid> derives inertia from geometry/density; omit inertial");
            read_cross_section(rigid->get_child("geometry"), link);
            link.material.rho = positive(*rigid, "material.<xmlattr>.density");
            link.validate();
            return link;
        }
        link.geometry.type = CrossSectionType::Custom;
        if (const auto inertial = element.get_child_optional("inertial"))
        {
            const double mass = inertial->get<double>("mass.<xmlattr>.value");
            require(std::isfinite(mass) && mass >= 0.0, "Invalid link mass");
            const auto& inertia = inertial->get_child("inertia.<xmlattr>");
            Matrix3d I;
            I << inertia.get<double>("ixx"), inertia.get<double>("ixy"), inertia.get<double>("ixz"),
                 inertia.get<double>("ixy"), inertia.get<double>("iyy"), inertia.get<double>("iyz"),
                 inertia.get<double>("ixz"), inertia.get<double>("iyz"), inertia.get<double>("izz");
            require(I.allFinite(), "Invalid inertia tensor");
            // [angular; linear] spatial inertia at the COM. Linkage applies
            // g_inertia when attaching it, including the parallel-axis shift.
            link.M.topLeftCorner<3, 3>() = I;
            link.M.bottomRightCorner<3, 3>() = mass * Matrix3d::Identity();
            link.g_inertia = origin(*inertial);
        }
        // Links without an inertial element remain massless.
        link.validate();
        return link;
    }

    // <actuation><actuator type="constant|linear|helicoidal" .../></actuation>;
    // angle in degrees, linear y0/z0 (base) -> y1/z1 (tip) offsets. The
    // actuators are owned by `owner` (RoutedActuation keeps raw pointers).
    RoutedActuation deformable_actuation(const ptree& soft, double length,
                                        std::vector<std::unique_ptr<RoutedActuator>>& owner)
    {
        std::vector<RoutedActuator*> actuators;
        const auto actuation = soft.get_child_optional("actuation");
        if (!actuation) return RoutedActuation(actuators);
        for (const auto& entry : *actuation)
        {
            if (is_meta(entry.first)) continue;
            require(entry.first == "actuator", "Unexpected element in <actuation>: " + entry.first);
            const auto& node = entry.second;
            const auto type = node.get<std::string>("<xmlattr>.type");
            if (type == "straight") continue; // a Linkage straight actuator, added with its rod
            if (type == "linear")
            {
                const Vector3d d0(0.0, node.get<double>("<xmlattr>.y0"), node.get<double>("<xmlattr>.z0"));
                const Vector3d d1(0.0, node.get<double>("<xmlattr>.y1"), node.get<double>("<xmlattr>.z1"));
                require(d0.allFinite() && d1.allFinite(), "Invalid linear actuator offsets");
                owner.push_back(std::make_unique<LinearRoutedActuator>(d0, d1, length));
                actuators.push_back(owner.back().get());
                continue;
            }
            const double radius = node.get<double>("<xmlattr>.radius");
            const double phase = deg2rad(node.get<double>("<xmlattr>.angle", 0.0));
            require(std::isfinite(radius) && std::isfinite(phase), "Invalid actuator radius/angle");
            if (type == "constant")
                owner.push_back(std::make_unique<ConstantRoutedActuator>(radius, phase));
            else if (type == "helicoidal")
            {
                const double pitch = node.get<double>("<xmlattr>.pitch");
                const auto hand = node.get<std::string>("<xmlattr>.handedness");
                require(std::isfinite(pitch), "Invalid helicoidal actuator pitch");
                require(hand == "left" || hand == "right", "Helicoidal actuator handedness must be left or right");
                owner.push_back(std::make_unique<HelicoidalRoutedActuator>(radius, phase, pitch, hand));
            }
            else
                require(false, "Unsupported actuator type: " + type);
            actuators.push_back(owner.back().get());
        }
        return RoutedActuation(actuators);
    }

    // The <point> children of a straight cable: X (attribute x_name) and the
    // optional offset xyz (default 0).
    std::vector<RoutingPoint> routing_points(const ptree& cable, const std::string& x_name, const std::string& owner)
    {
        std::vector<RoutingPoint> points;
        for (const auto& entry : cable)
        {
            if (is_meta(entry.first)) continue;
            require(entry.first == "point", "Unexpected element in cable of " + owner + ": " + entry.first);
            RoutingPoint p;
            p.X = entry.second.get<double>("<xmlattr>." + x_name);
            p.d = vector3(entry.second.get<std::string>("<xmlattr>.xyz", "0 0 0"));
            require(std::isfinite(p.X) && p.d.allFinite(), "Invalid cable point in " + owner);
            points.push_back(p);
        }
        return points;
    }

    // The routing groups of a straight actuator: its <segment> children, each a
    // separate straight piece driven by the actuator's one input (the pieces need
    // not touch), or the actuator itself when it lists its <point>s directly.
    std::vector<const ptree*> straight_segments(const ptree& actuator, const std::string& owner)
    {
        std::vector<const ptree*> segments;
        bool points = false;
        for (const auto& entry : actuator)
        {
            if (is_meta(entry.first)) continue;
            if (entry.first == "segment")
                segments.push_back(&entry.second);
            else
                points = true; // a <point>, or an element the point parser reports
        }
        require(segments.empty() || !points, owner + ": put every <point> in a <segment>, or use no <segment>");
        if (segments.empty()) segments.push_back(&actuator);
        return segments;
    }

    // control="force|length" [unilateral="true|false"] on a cable <actuator>.
    LineActuatorControl line_actuator_control(const ptree& actuator)
    {
        const std::string mode = actuator.get<std::string>("<xmlattr>.control", "force");
        require(mode == "force" || mode == "length", "Line actuator control must be force or length");
        if (mode == "force") return LineActuatorControl::Force;
        return actuator.get<bool>("<xmlattr>.unilateral", false)
                   ? LineActuatorControl::LengthUnilateral : LineActuatorControl::LengthBilateral;
    }

    // A cable's optional elasticity attributes (applied by finish_robot).
    void straight_elasticity(const ptree& cable, HurdfStraightActuator& out, const std::string& owner)
    {
        out.control = line_actuator_control(cable);
        out.stiffness = cable.get<double>("<xmlattr>.spring_stiffness", 0.0);
        out.rest_length = cable.get<double>("<xmlattr>.rest_length", 0.0);
        out.prestrain = cable.get<double>("<xmlattr>.prestrain", 0.0);
        require(std::isfinite(out.stiffness) && out.stiffness >= 0.0, owner + ": spring_stiffness must be >= 0");
        require(!(out.rest_length > 0.0 && out.prestrain != 0.0), owner + ": give rest_length or prestrain, not both");
        require(out.stiffness == 0.0 || out.rest_length > 0.0 || cable.get_optional<double>("<xmlattr>.prestrain"),
                owner + ": an elastic cable needs rest_length or prestrain");
        require(out.prestrain < 1.0, owner + ": prestrain must be below 1");
        // A spring on a branched tendon would act on the summed length, which a
        // piece's own spring does not model.
        require(out.stiffness == 0.0 || straight_segments(cable, owner).size() == 1,
                owner + ": an elastic cable has a single segment");
    }

    Rod deformable_rod(const ptree& element, std::vector<std::unique_ptr<RoutedActuator>>& owner)
    {
        require(!element.get_child_optional("inertial"),
                "Deformable links derive inertia from geometry/density; omit inertial");
        const auto name = element.get<std::string>("<xmlattr>.name", "");
        const auto& soft = element.get_child("hurdf.deformable");
        only_children(soft, {"geometry", "material", "section", "discretization", "rest_strain", "actuation",
                            "collision", "spacer_disks"}, "<deformable> of link " + name);
        Link link;
        link.is_soft = true;
        read_cross_section(soft.get_child("geometry"), link);
        link.material.E = soft.get<double>("material.<xmlattr>.youngs_modulus");
        link.material.nu = soft.get<double>("material.<xmlattr>.poissons_ratio");
        link.material.rho = soft.get<double>("material.<xmlattr>.density");
        link.material.eta = soft.get<double>("material.<xmlattr>.damping");
        for (double value : {link.material.E, link.material.nu, link.material.rho, link.material.eta})
            require(std::isfinite(value), "Deformable material values must be finite");
        if (const auto section = soft.get_child_optional("section"))
        {
            only_children(*section, {"inertia", "stiffness", "damping"}, "<section> of link " + name);
            const auto read = [&](const char* key, std::optional<Matrix6d>& out)
            {
                if (const auto text = section->get_optional<std::string>(key))
                    out = section_tensor(*text, std::string("<") + key + "> of link " + name);
            };
            read("inertia", link.section_inertia);
            read("stiffness", link.section_stiffness);
            read("damping", link.section_damping);
        }
        link.validate();

        // Optional: how the strain is discretized, not what the rod is.
        static const ptree none;
        const ptree& disc = soft.get_child("discretization", none);
        only_children(disc, {"orders"}, "<discretization> of link " + name);
        require(disc.get<std::string>("<xmlattr>.method", "gvs") == "gvs",
                "link " + name + ": <discretization method> must be gvs");
        const std::map<std::string, BasisType> bases{
            {"monomial", BasisType::Monomial},
            {"legendre", BasisType::LegendrePolynomial},
            {"fem_linear", BasisType::FEMLinear},
            {"fem_quadratic", BasisType::FEMQuadratic},
            {"fem_cubic", BasisType::FEMCubic},
            {"hermite", BasisType::HermiteSpline}
        };
        const auto basis_name = disc.get<std::string>("<xmlattr>.basis", "legendre");
        require(bases.count(basis_name), "Unsupported deformable basis: " + basis_name);
        const BasisType basis = bases.at(basis_name);
        const bool global_basis = basis == BasisType::Monomial || basis == BasisType::LegendrePolynomial;
        const int n_ele = disc.get<int>("<xmlattr>.num_elements", 1);
        const std::array<std::string, 6> components{
            "twist", "bend_y", "bend_z", "stretch", "shear_y", "shear_z"
        };
        const std::array<int, 6> default_orders{2, 2, 2, 0, -1, -1};
        std::vector<int> orders(6), mask(6);
        // rest_strain: per component one value (constant) or a list "c0 c1 c2 ..." of polynomial
        // coefficients in the normalized abscissa X in [0,1]: xi_i(X) = sum_k c_k X^k.
        std::array<std::vector<double>, 6> rest_strain_coeffs;
        const auto reference = soft.get_child_optional("rest_strain");
        for (int i = 0; i < 6; ++i)
        {
            orders[i] = disc.get<int>("orders.<xmlattr>." + components[i], default_orders[i]);
            require(orders[i] >= -1, "Deformable orders must be -1 or nonnegative");
            mask[i] = orders[i] >= 0;
            rest_strain_coeffs[i] = {ROD_DEFAULT_REST_STRAIN(i)};
            if (reference)
            {
                const std::string text = reference->get<std::string>("<xmlattr>." + components[i]);
                std::istringstream in(text);
                std::vector<double> c;
                for (std::string token; in >> token;)
                {
                    std::size_t used = 0;
                    double value = 0.0;
                    try { value = std::stod(token, &used); } catch (const std::exception&) { used = 0; }
                    require(used == token.size() && std::isfinite(value),
                            "Invalid deformable reference strain " + components[i] + ": " + text);
                    c.push_back(value);
                }
                require(!c.empty(), "Empty deformable reference strain " + components[i]);
                rest_strain_coeffs[i] = std::move(c);
            }
        }
        require(std::any_of(mask.begin(), mask.end(), [](int value) { return value != 0; }),
                "Deformable links need at least one active strain component");
        // Gauss points: 2 p + 1 for the highest order p of a global basis (at least 2), the
        // basis default per element otherwise.
        const int default_points = global_basis ? std::max(2, 2 * *std::max_element(orders.begin(), orders.end()) + 1) : 0;
        const auto points = disc.get_optional<int>("<xmlattr>.quadrature_points");
        require(n_ele > 0 && (!points || *points > 0), "Deformable quadrature/element counts must be positive");
        const int n_G = points ? *points : default_points;
        const Rod::RestStrainFn reference_fn = [rest_strain_coeffs](double X) -> Vector6d
        {
            Vector6d xi;
            for (int i = 0; i < 6; ++i)
            {
                double v = 0.0; // Horner
                for (auto c = rest_strain_coeffs[i].rbegin(); c != rest_strain_coeffs[i].rend(); ++c) v = v * X + *c;
                xi(i) = v;
            }
            return xi;
        };
        const RoutedActuation actuation = deformable_actuation(soft, link.geometry.L, owner);
        if (global_basis)
            return Rod(link, basis, mask, orders, n_G, reference_fn, actuation);
        return Rod(link, basis, mask, n_ele, n_G, reference_fn, actuation);
    }

    std::vector<int> mask6(const std::string& text)
    {
        std::istringstream input(text);
        std::vector<int> mask(6);
        for (int& m : mask)
        {
            require(bool(input >> m) && (m == 0 || m == 1), "Expected six 0/1 values: " + text);
        }
        std::string extra;
        require(!(input >> extra), "Expected six 0/1 values: " + text);
        return mask;
    }

    // Index 0..2 of a coordinate axis, or -1 if `axis` is not +x, +y or +z.
    int coordinate_axis(const Vector3d& axis)
    {
        for (int i = 0; i < 3; ++i)
            if (axis.isApprox(Vector3d::Unit(i), 1e-12)) return i;
        return -1;
    }

    // A movable joint's strain mask and the rotation R that maps its local z
    // onto a general axis (identity for spherical/floating and +x/+y/+z axes):
    // the rod frame is the joint frame times R, and the child link frame is
    // the rod tip times R^-1.
    std::pair<std::vector<int>, Matrix4d> joint_motion(const HurdfJoint& joint)
    {
        std::vector<int> mask(6, 0);
        Matrix4d R = Matrix4d::Identity();
        if (joint.type == "spherical") { mask[0] = mask[1] = mask[2] = 1; return {mask, R}; }
        if (joint.type == "floating") { mask.assign(6, 1); return {mask, R}; }
        const int base = joint.type == "prismatic" ? 3 : 0;
        const int axis = coordinate_axis(joint.axis);
        if (axis >= 0) { mask[base + axis] = 1; return {mask, R}; }
        mask[base + 2] = 1;
        R.topLeftCorner<3, 3>() = Quaterniond::FromTwoVectors(Vector3d::UnitZ(), joint.axis).toRotationMatrix();
        return {mask, R};
    }

    Matrix4d inverse_frame(const Matrix4d& g)
    {
        Matrix4d inv = Matrix4d::Identity();
        inv.topLeftCorner<3, 3>() = g.topLeftCorner<3, 3>().transpose();
        inv.topRightCorner<3, 1>() = -inv.topLeftCorner<3, 3>() * g.topRightCorner<3, 1>();
        return inv;
    }
} // namespace

namespace hurdf
{
    // Assembles one robot's rods into `linkage` (no precompute_joints).
    void assemble_robot(const ptree& robot, const HurdfOptions& options, Linkage& linkage,
                       std::vector<std::unique_ptr<RoutedActuator>>& actuators, RobotInfo& result)
    {
        result.rod_begin = linkage.num_rods();
        const bool joint_limits = options.joint_limits;
        result.mesh_colors = options.mesh_colors;
        extension(robot, {"zanna", "point_wrench", "actuator", "disable_collisions"}, "the robot");
        std::map<std::string, int> links;
        std::map<std::string, Rod> soft_rods;
        std::map<std::string, const ptree*> soft_nodes; // for the straight cables, added after their rod
        std::map<std::string, int> cable_inputs;        // shared actuator input name -> input index
        std::set<int> seen_inputs;                      // inputs of the routed actuators so far
        // Adds a straight cable on body `rod`, sharing its named input if one
        // exists; a later segment of the same actuator (added right after the
        // previous one) takes the previous segment's input.
        auto add_cable = [&](HurdfStraightActuator cable, const std::vector<RoutingPoint>& points, const std::string& owner)
        {
            const auto shared = cable.input.empty() ? cable_inputs.end() : cable_inputs.find(cable.input);
            const int u = cable.segment > 0 ? result.straight_actuators.back().u
                          : shared != cable_inputs.end() ? shared->second : -1;
            try
            {
                cable.u = linkage.add_straight_actuator(cable.rod, points, u);
                linkage.set_line_actuator_control(cable.u, cable.control);
            }
            catch (const std::exception& e)
            {
                require(false, "Straight cable on " + owner + ": " + e.what());
            }
            if (!cable.input.empty()) cable_inputs.emplace(cable.input, cable.u);
            cable.index = linkage.num_straight_actuators() - 1;
            result.straight_actuators.push_back(cable);
        };
        std::map<std::string, std::vector<HurdfJoint>> children;
        std::set<std::string> child_links, joint_names;
        std::map<std::string, int> unused; // URDF features read by no part of the engine: joints using each
        for (const auto& entry : robot)
            if (entry.first == "link")
            {
                const auto name = entry.second.get<std::string>("<xmlattr>.name");
                require(!links.count(name), "Duplicate link: " + name);
                extension(entry.second, {"rigid", "deformable"}, "link " + name);
                if (entry.second.get_child_optional("hurdf.deformable"))
                {
                    const auto soft = soft_rods.emplace(name, deformable_rod(entry.second, actuators)).first;
                    soft_nodes.emplace(name, &entry.second);
                    links.emplace(name, linkage.add_link(soft->second.link));
                }
                else
                {
                    links.emplace(name, linkage.add_link(rigid_link(entry.second)));
                    // Elastic rods are drawn from their deformed backbone, not visuals.
                    visual_specs(entry.second, name, result.visuals);
                }
            }

        static const std::set<std::string> types{
            "fixed", "revolute", "continuous", "prismatic", "spherical", "floating"};
        for (const auto& entry : robot)
        {
            if (entry.first != "joint") continue;
            const auto& node = entry.second;
            HurdfJoint joint;
            joint.name = node.get<std::string>("<xmlattr>.name");
            joint.type = node.get<std::string>("<xmlattr>.type");
            require(types.count(joint.type), "Unsupported joint type " + joint.type + ": " + joint.name);
            require(!node.get_child_optional("mimic"), "Mimic joint not supported: " + joint.name);
            require(joint_names.insert(joint.name).second, "Duplicate joint: " + joint.name);
            joint.parent = node.get<std::string>("parent.<xmlattr>.link");
            joint.child = node.get<std::string>("child.<xmlattr>.link");
            require(links.count(joint.parent) && links.count(joint.child),
                    "Missing link in joint: " + joint.name);
            extension(node, {"limit", "actuator"}, "joint " + joint.name);
            require(child_links.insert(joint.child).second, "Multiple parents for " + joint.child);
            joint.offset = origin(node);
            joint.movable = joint.type != "fixed";
            if (joint.movable)
            {
                const bool axial = joint.type == "revolute" || joint.type == "continuous"
                                || joint.type == "prismatic";
                if (axial)
                {
                    joint.axis = vector3(node.get<std::string>("axis.<xmlattr>.xyz", "1 0 0"));
                    require(joint.axis.norm() > 0.0, "Zero joint axis: " + joint.name);
                    joint.axis.normalize();
                }
                joint.lower = node.get<double>("limit.<xmlattr>.lower", 0.0);
                joint.upper = node.get<double>("limit.<xmlattr>.upper", 0.0);
                joint.restitution = node.get<double>("hurdf.limit.<xmlattr>.restitution", 0.0);
                for (const char* feature : {"limit effort", "limit velocity", "dynamics friction"})
                {
                    const std::string name = feature;
                    const auto space = name.find(' ');
                    if (node.get<double>(name.substr(0, space) + ".<xmlattr>." + name.substr(space + 1), 0.0) != 0.0)
                        ++unused["<" + name.substr(0, space) + " " + name.substr(space + 1) + ">"];
                }
                joint.damping = node.get<double>("dynamics.<xmlattr>.damping", 0.0);
                require(std::isfinite(joint.damping) && joint.damping >= 0.0,
                        "Invalid damping: " + joint.name);
                if (const auto control = node.get_optional<std::string>("hurdf.<xmlattr>.control"))
                    joint.control = joint_control(*control);
                if (const auto it = options.control.find(joint.name); it != options.control.end())
                    joint.control = it->second;
            }
            if (const auto ext = node.get_child_optional("hurdf"))
                for (const auto& c : *ext)
                {
                    if (c.first != "actuator") continue;
                    require(c.second.get<std::string>("<xmlattr>.type", "") == "straight",
                            "Joint " + joint.name + ": only <actuator type=\"straight\"> is allowed");
                    require(joint.movable, "Cable on fixed joint " + joint.name + " has no effect");
                    HurdfStraightActuator spec;
                    spec.name = c.second.get<std::string>("<xmlattr>.name", "");
                    spec.input = c.second.get<std::string>("<xmlattr>.input", "");
                    straight_elasticity(c.second, spec, "cable on joint " + joint.name);
                    for (const ptree* segment : straight_segments(c.second, "cable on joint " + joint.name))
                    {
                        joint.straight_actuators.emplace_back(spec, routing_points(*segment, "x", "joint " + joint.name));
                        ++spec.segment;
                    }
                }
            children[joint.parent].push_back(joint);
        }
        // TODO: use them: an effort bound on driven joints, a velocity limit row, joint friction.
        if (!unused.empty())
        {
            std::cerr << "[HURDF] robot " << robot.get<std::string>("<xmlattr>.name", "") << ": present but not used:";
            for (const auto& [feature, count] : unused)
                std::cerr << ' ' << feature << " (" << count << (count == 1 ? " joint)" : " joints)");
            std::cerr << '\n';
        }
        // <loop>: a loop closure, the successor constrained relative to the predecessor.
        for (const auto& entry : robot)
        {
            if (entry.first != "loop") continue;
            const auto& node = entry.second;
            HurdfLoopClosure closure;
            closure.name = node.get<std::string>("<xmlattr>.name");
            const std::string where = "loop " + closure.name;
            only_children(node, {"predecessor", "successor", "axis"}, where);
            require(joint_names.insert(closure.name).second, "Duplicate joint: " + closure.name);
            const ptree& a = node.get_child("predecessor");
            const ptree& b = node.get_child("successor");
            closure.predecessor = a.get<std::string>("<xmlattr>.name");
            closure.successor = b.get<std::string>("<xmlattr>.name");
            closure.predecessor_offset = origin(a);
            closure.successor_offset = origin(b);
            require(links.count(closure.predecessor) && links.count(closure.successor), "Missing link in " + where);
            require(closure.predecessor != closure.successor, where + ": the two links must be different");
            const auto type = node.get<std::string>("<xmlattr>.type");
            const auto axis = node.get_optional<std::string>("axis.<xmlattr>.xyz");
            const auto free = node.get_optional<std::string>("<xmlattr>.free");
            const bool axial = type == "revolute" || type == "continuous" || type == "prismatic";
            require(axial || type == "fixed" || type == "spherical" || type == "custom",
                    "Unsupported loop type " + type + ": " + closure.name);
            require(axial || !axis, where + ": only a revolute, continuous or prismatic loop has an <axis>");
            require(bool(free) == (type == "custom"), where + ": free=\"..\" goes with type=\"custom\"");
            if (axial)
            {
                const int i = coordinate_axis(vector3(axis ? *axis : std::string("1 0 0")).cwiseAbs());
                require(i >= 0, where + ": the axis must be along x, y or z");
                closure.free[(type == "prismatic" ? 3 : 0) + i] = 1;
            }
            else if (type == "spherical")
                closure.free = {1, 1, 1, 0, 0, 0};
            else if (free)
                closure.free = mask6(*free);
            result.loop_closures.push_back(closure);
        }
        for (const auto& [name, mode] : options.control)
            require(joint_names.count(name), "Control override for unknown joint: " + name);
        for (const auto& [name, instance] : links)
            if (!child_links.count(name))
            {
                require(result.root.empty(), "URDF has multiple roots");
                result.root = name;
            }
        require(!result.root.empty(), "URDF has no root");
        require(!soft_rods.count(result.root), "Deformable links cannot be the URDF root");

        std::set<std::string> visited{result.root};
        // A joint and the offset from its owner rod's tip to the joint's parent link frame.
        using Queued = std::pair<HurdfJoint, Matrix4d>;

        // Fold the rigid fixed subtree of `parent` into its owner: attach the
        // rigid links (inertia in the owner's frame), record their frames,
        // and queue soft children and movable joints in XML order. A soft
        // link is attached to the owner too, and embodied by its own rod.
        std::function<void(const std::string&, const Matrix4d&, std::vector<int>&,
                           std::vector<Queued>&, std::vector<Queued>&)> gather_fixed =
            [&](const std::string& parent, const Matrix4d& offset_from_owner,
                std::vector<int>& attached, std::vector<Queued>& folded, std::vector<Queued>& queued)
        {
            for (const auto& joint : children[parent])
            {
                require(visited.insert(joint.child).second, "Cycle at " + joint.child);
                if (joint.movable)
                {
                    queued.emplace_back(joint, offset_from_owner);
                    continue;
                }
                const Matrix4d offset = offset_from_owner * joint.offset;
                const int instance = links.at(joint.child);
                if (soft_rods.count(joint.child))
                {
                    attached.push_back(instance);
                    queued.emplace_back(joint, offset_from_owner);
                    continue;
                }
                Link& link = linkage.links[linkage.link_index[instance]];
                link.g_inertia = offset * link.g_inertia;
                attached.push_back(instance);
                folded.emplace_back(joint, offset);
                gather_fixed(joint.child, offset, attached, folded, queued);
            }
        };

        // The original URDF frames of folded links, after their owner rod exists.
        auto record_folded = [&](int owner, const std::vector<Queued>& folded)
        {
            for (const auto& [joint, offset] : folded)
            {
                result.link_rods.emplace(joint.child, owner);
                result.link_offsets.emplace(joint.child, offset);
                result.joints.push_back(joint); // Fixed joints keep rod/q/u == -1.
            }
        };

        std::function<void(int, const std::vector<Queued>&)> process_queued;

        // The elastic rod of soft link `name`, based at `g_offset` on parent_rod.
        auto create_soft = [&](const std::string& name, int parent_rod, const Matrix4d& g_offset)
        {
            std::vector<int> tip_links;
            std::vector<Queued> tip_folded, tip_queued;
            gather_fixed(name, Matrix4d::Identity(), tip_links, tip_folded, tip_queued);
            // The inputs of the routed actuators: one of a named input already seen, or a new one.
            std::vector<int> inputs;
            std::vector<std::string> input_names;
            if (const auto actuation = soft_nodes.at(name)->get_child_optional("hurdf.deformable.actuation"))
                for (const auto& entry : *actuation)
                    if (!is_meta(entry.first) && entry.second.get<std::string>("<xmlattr>.type", "") != "straight")
                        input_names.push_back(entry.second.get<std::string>("<xmlattr>.input", ""));
            if (std::any_of(input_names.begin(), input_names.end(), [](const std::string& n) { return !n.empty(); }))
                for (size_t i = 0; i < input_names.size(); ++i)
                {
                    const std::string& input = input_names[i];
                    require(input.empty() || std::count(input_names.begin(), input_names.end(), input) == 1,
                            "link " + name + ": two actuators with input " + input);
                    const auto shared = input.empty() ? cable_inputs.end() : cable_inputs.find(input);
                    const int u = shared != cable_inputs.end() ? shared->second : linkage.new_actuator_index();
                    if (!input.empty()) cable_inputs.emplace(input, u);
                    inputs.push_back(u);
                }
            const int body = linkage.add_rod(soft_rods.at(name), parent_rod, g_offset, tip_links, links.at(name), inputs);
            if (const auto actuation = soft_nodes.at(name)->get_child_optional("hurdf.deformable.actuation"))
            {
                int k = 0;
                for (const auto& entry : *actuation)
                    if (!is_meta(entry.first) && entry.second.get<std::string>("<xmlattr>.type", "") != "straight")
                    {
                        const int u = linkage.rods[body].input_indices[k++];
                        const LineActuatorControl control = line_actuator_control(entry.second);
                        require(!seen_inputs.count(u) || linkage.line_actuator_control[u] == control,
                                "link " + name + ": the actuators of one input need the same control");
                        seen_inputs.insert(u);
                        linkage.set_line_actuator_control(u, control);
                    }
            }
            result.soft_link_rods.emplace(name, body);
            if (const auto disks = soft_nodes.at(name)->get_child_optional("hurdf.deformable.spacer_disks"))
            {
                const auto& geometry = linkage.rods[body].rod.link.geometry;
                require(geometry.type == CrossSectionType::Circular,
                        "link " + name + ": <spacer_disks> needs a circular cross-section");
                HurdfSpacerDisks d;
                d.link = name;
                d.rod = body;
                d.thickness = positive(*disks, "<xmlattr>.thickness");
                d.width = positive(*disks, "<xmlattr>.width");
                d.length = geometry.L;
                std::istringstream xs(disks->get<std::string>("<xmlattr>.X"));
                for (double x; xs >> x;)
                {
                    require(x >= 0.0 && x <= geometry.L + 1e-12, "link " + name + ": spacer disk X outside [0, L]");
                    require(d.X.empty() || x > d.X.back(), "link " + name + ": spacer disk X must increase");
                    d.X.push_back(x);
                    d.outer_radius.push_back(geometry.radius(x / geometry.L) + d.width);
                }
                require(!d.X.empty(), "link " + name + ": <spacer_disks> without X");
                if (const auto rgba = disks->get_optional<std::string>("<xmlattr>.rgba"))
                {
                    std::istringstream in(*rgba);
                    require(bool(in >> d.color[0] >> d.color[1] >> d.color[2]), "Invalid spacer disk rgba: " + *rgba);
                }
                result.spacer_disks.push_back(std::move(d));
            }
            if (const auto actuation = soft_nodes.at(name)->get_child_optional("hurdf.deformable.actuation"))
                for (const auto& entry : *actuation)
                {
                    if (is_meta(entry.first) || entry.second.get<std::string>("<xmlattr>.type", "") != "straight")
                        continue;
                    HurdfStraightActuator cable;
                    cable.name = entry.second.get<std::string>("<xmlattr>.name", "");
                    cable.input = entry.second.get<std::string>("<xmlattr>.input", "");
                    straight_elasticity(entry.second, cable, "straight cable on link " + name);
                    cable.link = name;
                    cable.rod = body;
                    for (const ptree* segment : straight_segments(entry.second, "straight cable on link " + name))
                    {
                        add_cable(cable, routing_points(*segment, "X", "link " + name), "link " + name);
                        ++cable.segment;
                    }
                }
            record_folded(body, tip_folded);
            process_queued(body, tip_queued);
        };

        auto assemble_movable = [&](HurdfJoint joint, int parent_rod, const Matrix4d& offset_from_owner)
        {
            const auto [mask, R] = joint_motion(joint);
            const Matrix4d Rinv = inverse_frame(R);
            const bool soft_child = soft_rods.count(joint.child) > 0;
            std::vector<int> attached{links.at(joint.child)};
            std::vector<Queued> folded, queued;
            if (!soft_child)
            {
                Link& link = linkage.links[linkage.link_index[links.at(joint.child)]];
                link.g_inertia = Rinv * link.g_inertia;
                gather_fixed(joint.child, Rinv, attached, folded, queued);
            }
            const int dof = static_cast<int>(std::count(mask.begin(), mask.end(), 1));
            const Rod rod(mask, Vector6d::Zero(), MatrixXd::Zero(dof, dof),
                          joint.damping * MatrixXd::Identity(dof, dof),
                          joint.control);
            joint.rod = linkage.add_rod(rod, parent_rod, offset_from_owner * joint.offset * R, attached);
            joint.q = linkage.rods[joint.rod].q_start;
            if (joint_limits && (joint.type == "revolute" || joint.type == "prismatic")
                && joint.control != JointControl::Motion && joint.upper > joint.lower)
                linkage.add_joint_limit(joint.rod, joint.lower, joint.upper, joint.restitution);
            const auto& inputs = linkage.rods[joint.rod].input_indices;
            joint.u = inputs.empty() ? -1 : inputs.front();
            // Cable offsets: x = 0 in the joint frame, x = 1 in the child frame; the
            // rod's frames are those times R (rotation only), so d_rod = R^T d.
            for (const auto& [spec, points] : joint.straight_actuators)
            {
                std::vector<RoutingPoint> rod_points = points;
                for (RoutingPoint& p : rod_points)
                    p.d = R.topLeftCorner<3, 3>().transpose() * p.d;
                HurdfStraightActuator cable = spec;
                cable.joint = joint.name;
                cable.rod = joint.rod;
                add_cable(cable, rod_points, "joint " + joint.name);
            }
            result.link_rods.emplace(joint.child, joint.rod);
            result.link_offsets.emplace(joint.child, Rinv);
            result.joints.push_back(joint);
            if (soft_child)
                create_soft(joint.child, joint.rod, Rinv);
            record_folded(joint.rod, folded);
            process_queued(joint.rod, queued);
        };

        process_queued = [&](int owner, const std::vector<Queued>& queued)
        {
            for (const auto& [joint, offset] : queued)
            {
                if (joint.movable)
                {
                    assemble_movable(joint, owner, offset);
                    continue;
                }
                // A soft link on a fixed joint: its base frame is that joint's.
                const Matrix4d base = offset * joint.offset;
                result.link_rods.emplace(joint.child, owner);
                result.link_offsets.emplace(joint.child, base);
                result.joints.push_back(joint);
                create_soft(joint.child, owner, base);
            }
        };

        std::vector<int> root_links{links.at(result.root)};
        std::vector<Queued> root_folded, root_queued;
        gather_fixed(result.root, Matrix4d::Identity(), root_links, root_folded, root_queued);
        const Rod base = options.floating_base
            ? Rod(std::vector<int>(6, 1), Vector6d::Zero(), MatrixXd::Zero(6, 6), MatrixXd::Zero(6, 6))
            : Rod(std::vector<int>(6, 0));
        const int root_rod = linkage.add_rod(base, Linkage::NO_PARENT, options.base_pose, root_links);
        result.link_rods.emplace(result.root, root_rod);
        result.link_offsets.emplace(result.root, Matrix4d::Identity());
        record_folded(root_rod, root_folded);
        process_queued(root_rod, root_queued);
        require(visited.size() == links.size(), "URDF contains disconnected links or a cycle");
        result.rod_end = linkage.num_rods();
    }

    // Closures and point wrenches name joints, so they follow precompute_joints.
    void finish_robot(const ptree& robot, Linkage& linkage, RobotInfo& result)
    {
        // link_rods maps a soft link to its base owner, so soft endpoints use
        // soft_link_rods (the deformed tip) instead.
        auto tip_frame = [&](const std::string& name) -> std::pair<int, Matrix4d>
        {
            if (const auto soft = result.soft_link_rods.find(name); soft != result.soft_link_rods.end())
                return {linkage.rod_last_joint.at(soft->second), Matrix4d::Identity()};
            require(result.link_rods.count(name), "Unknown link: " + name);
            return {linkage.rod_last_joint.at(result.link_rods.at(name)), result.link_offsets.at(name)};
        };
        for (auto& closure : result.loop_closures)
        {
            const auto [joint_A, offset_A] = tip_frame(closure.predecessor);
            const auto [joint_B, offset_B] = tip_frame(closure.successor);
            // The predecessor is the reference (A): successor relative to predecessor.
            closure.closure = linkage.add_loop_closure(joint_A, joint_B, offset_A * closure.predecessor_offset,
                                                     offset_B * closure.successor_offset, closure.free);
        }
        if (const auto extensions = robot.get_child_optional("hurdf"))
            for (const auto& entry : *extensions)
            {
                if (entry.first != "point_wrench") continue;
                HurdfPointWrench wrench;
                wrench.name = entry.second.get<std::string>("<xmlattr>.name", "");
                wrench.link = entry.second.get<std::string>("<xmlattr>.link");
                const auto frame = entry.second.get<std::string>("<xmlattr>.frame", "world");
                require(frame == "world" || frame == "local", "Point wrench frame must be world or local");
                wrench.local = frame == "local";
                wrench.origin = origin(entry.second);
                const auto [joint, offset] = tip_frame(wrench.link);
                wrench.index = linkage.add_point_wrench(joint, offset * wrench.origin, Vector6d::Zero(), wrench.local);
                result.point_wrenches.push_back(wrench);
            }

        // Robot-level straight cables between any links (or the ground): each
        // <point link=".." [X=".."] xyz=".."/>. A soft link takes X (m) along it;
        // a rigid link's point is its link frame offset xyz (on the owner's tip);
        // no link: the ground, xyz in world coordinates.
        if (const auto extensions = robot.get_child_optional("hurdf"))
        {
            std::map<std::string, int> inputs; // shared input names, from the joint/rod cables too
            for (const auto& c : result.straight_actuators)
                if (!c.input.empty()) inputs.emplace(c.input, c.u);
            for (const auto& entry : *extensions)
            {
                if (entry.first != "actuator") continue;
                require(entry.second.get<std::string>("<xmlattr>.type", "") == "straight",
                        "Robot <hurdf>: only <actuator type=\"straight\"> is allowed");
                HurdfStraightActuator cable;
                cable.name = entry.second.get<std::string>("<xmlattr>.name", "");
                cable.input = entry.second.get<std::string>("<xmlattr>.input", "");
                const std::string owner = "robot cable " + cable.name;
                cable.passive = entry.second.get<bool>("<xmlattr>.passive", false);
                straight_elasticity(entry.second, cable, owner);
                require(!cable.passive || cable.input.empty(), owner + ": a passive cable has no input");
                require(!cable.passive || cable.stiffness > 0.0, owner + ": a passive cable needs a spring_stiffness");
                for (const ptree* segment : straight_segments(entry.second, owner))
                {
                    std::vector<RoutingPoint> points;
                    for (const auto& p : *segment)
                    {
                        if (is_meta(p.first)) continue;
                        require(p.first == "point", "Unexpected element in " + owner + ": " + p.first);
                        RoutingPoint rp;
                        const Vector3d xyz = vector3(p.second.get<std::string>("<xmlattr>.xyz", "0 0 0"));
                        const auto link = p.second.get_optional<std::string>("<xmlattr>.link");
                        if (!link)
                            rp.d = xyz; // ground
                        else if (const auto soft = result.soft_link_rods.find(*link); soft != result.soft_link_rods.end())
                        {
                            rp.rod = soft->second;
                            rp.X = p.second.get<double>("<xmlattr>.X");
                            rp.d = xyz;
                        }
                        else
                        {
                            require(result.link_rods.count(*link), owner + ": unknown link " + *link);
                            rp.rod = result.link_rods.at(*link);
                            const Rod& rod = linkage.rods[static_cast<size_t>(rp.rod)].rod;
                            rp.X = rod.is_rigid_joint ? 1.0 : rod.length();
                            const Matrix4d& off = result.link_offsets.at(*link);
                            rp.d = off.topLeftCorner<3, 3>() * xyz + off.topRightCorner<3, 1>();
                        }
                        require(std::isfinite(rp.X) && rp.d.allFinite(), owner + ": invalid point");
                        points.push_back(rp);
                    }
                    const auto shared = cable.input.empty() ? inputs.end() : inputs.find(cable.input);
                    const int u = cable.segment > 0 ? cable.u : shared != inputs.end() ? shared->second : -1;
                    try
                    {
                        if (cable.passive)
                            linkage.add_passive_straight_actuator(points);
                        else
                        {
                            cable.u = linkage.add_straight_actuator(points, u);
                            linkage.set_line_actuator_control(cable.u, cable.control);
                        }
                        require(!cable.passive || cable.control == LineActuatorControl::Force,
                                owner + ": a passive cable cannot be length-controlled");
                    }
                    catch (const std::exception& e)
                    {
                        require(false, owner + ": " + e.what());
                    }
                    if (!cable.input.empty()) inputs.emplace(cable.input, cable.u);
                    cable.index = linkage.num_straight_actuators() - 1;
                    cable.rod = linkage.straight_actuators.back().rod;
                    result.straight_actuators.push_back(cable);
                    ++cable.segment;
                }
            }
        }

        // Elastic cables: rest lengths from the prestrain of the assembled lengths.
        bool prestrained = false;
        for (const auto& c : result.straight_actuators) prestrained = prestrained || (c.stiffness > 0.0 && c.rest_length <= 0.0);
        VectorXd assembled;
        if (prestrained)
        {
            LinkageData data(linkage);
            data.q.setZero();
            forward_pose(linkage, data);
            compute_straight_actuator_geometry(linkage, data);
            assembled = data.straight.length;
        }
        for (auto& c : result.straight_actuators)
        {
            if (c.stiffness <= 0.0) continue;
            if (c.rest_length <= 0.0) c.rest_length = (1.0 - c.prestrain) * assembled(c.index);
            linkage.set_straight_actuator_elasticity(c.index, c.stiffness, c.rest_length);
        }
    }

    // The robot's <collision> shapes and soft-rod geometries, its self-collision
    // and <disable_collisions> filters (pairs are built by the caller).
    void robot_collisions(const ptree& robot, const Paths& paths, const Linkage& linkage,
                         bool self_collision, const ContactParams& defaults,
                         CollisionModel& cm, RobotInfo& result)
    {
        for (const auto& entry : robot)
        {
            if (entry.first != "link") continue;
            const auto name = entry.second.get<std::string>("<xmlattr>.name");
            std::vector<int>& geometries = result.link_geometries[name];
            if (const auto soft = entry.second.get_child_optional("hurdf.deformable.collision"))
            {
                const int first = static_cast<int>(cm.geometries.size());
                const int rod = result.soft_link_rods.at(name);
                // points (dual discretization by default): absent or "auto" = 2 x
                // the computational points, or a count >= 2, equally spaced;
                // "computational" = the computational points themselves (off);
                // "disks" = the spacer disk centres.
                const std::string attr = soft->get<std::string>("<xmlattr>.points", "auto");
                const HurdfSpacerDisks* disks = nullptr;
                for (const HurdfSpacerDisks& d : result.spacer_disks)
                    if (d.link == name) disks = &d;
                if (attr == "disks")
                {
                    require(disks != nullptr, "link " + name + ": <collision points=\"disks\"> needs <spacer_disks>");
                    VectorXd X(static_cast<int>(disks->X.size()));
                    for (int i = 0; i < X.size(); ++i) X(i) = std::min(1.0, disks->X[i] / disks->length);
                    build_rod_collision_geometries(linkage, cm, rod, X);
                }
                else
                {
                    std::optional<int> points; // no value: the computational points
                    if (attr == "auto")
                        points = 2 * linkage.rods[rod].rod.num_integration_points();
                    else if (attr != "computational")
                    {
                        points = std::stoi(attr);
                        require(*points >= 2, "link " + name +
                                ": <collision points> must be \"auto\", \"computational\", \"disks\" or >= 2");
                    }
                    build_rod_collision_geometries(linkage, cm, rod, points);
                }
                // Spacer disks: one more geometry each, on the collision point at its X (axis along the rod).
                if (const HurdfSpacerDisks* d = disks)
                {
                    Matrix4d g_disk = Matrix4d::Identity();
                    g_disk.topLeftCorner<3, 3>() << 0, 0, 1, 0, 1, 0, -1, 0, 0; // Coal's cylinder axis z -> the rod's x
                    for (size_t i = 0; i < d->X.size(); ++i)
                    {
                        const double X = std::min(1.0, d->X[i] / d->length);
                        bool on_point = false;
                        for (int p = first; p < static_cast<int>(cm.geometries.size()) && !on_point; ++p)
                            on_point = cm.geometries[p].cell >= 0 && std::abs(cm.geometries[p].X - X) <= 1e-9;
                        require(on_point, "link " + name + ": spacer disk at X = " + std::to_string(d->X[i]) +
                                " m is not on a collision point (set <collision points>, e.g. \"disks\")");
                        add_rod_collision(linkage, cm, rod, X, g_disk,
                                        ShapePtr(new coal::Cylinder(d->outer_radius[i], d->thickness)));
                    }
                }
                const auto material = soft->get_child_optional("contact");
                for (int i = first; i < static_cast<int>(cm.geometries.size()); ++i)
                {
                    if (material) cm.set_geometry_contact_params(i, contact_params(*material, defaults));
                    geometries.push_back(i);
                }
                continue;
            }
            for (const auto& item : entry.second)
            {
                if (item.first != "collision") continue;
                const int joint = linkage.rod_last_joint.at(result.link_rods.at(name));
                const int geometry = cm.add_link_collision(joint, result.link_offsets.at(name) * origin(item.second),
                                                      collision_shape(item.second.get_child("geometry"), paths, false));
                extension(item.second, {"contact"}, "a collision shape of link " + name);
                if (const auto material = item.second.get_child_optional("hurdf.contact"))
                    cm.set_geometry_contact_params(geometry, contact_params(*material, defaults));
                geometries.push_back(geometry);
            }
        }
        if (!self_collision && result.rod_end > result.rod_begin)
        {
            const int first = linkage.rod_first_joint.at(result.rod_begin);
            const int last = linkage.rod_last_joint.at(result.rod_end - 1);
            // j == i too: collision cells of a soft rod hanging off the same
            // joint (dual discretization) are not filtered as one body.
            for (int i = first; i <= last; ++i)
                for (int j = i; j <= last; ++j)
                    cm.disable_joint_pair(i, j);
        }
        if (const auto extensions = robot.get_child_optional("hurdf"))
            for (const auto& entry : *extensions)
            {
                if (entry.first != "disable_collisions") continue;
                const auto a = entry.second.get<std::string>("<xmlattr>.link1");
                const auto b = entry.second.get<std::string>("<xmlattr>.link2");
                require(result.link_geometries.count(a) && result.link_geometries.count(b),
                        "disable_collisions names an unknown link: " + a + ", " + b);
                disable_pair(cm, result.link_geometries.at(a), result.link_geometries.at(b));
            }
    }
} // namespace hurdf

    const HurdfJoint& RobotInfo::joint(const std::string& name) const
    {
        for (const auto& j : joints)
            if (j.name == name) return j;
        throw std::runtime_error("Unknown joint: " + name);
    }

    int RobotInfo::rod(const std::string& link) const
    {
        if (const auto soft = soft_link_rods.find(link); soft != soft_link_rods.end()) return soft->second;
        const auto it = link_rods.find(link);
        require(it != link_rods.end(), "Unknown link: " + link);
        return it->second;
    }

    BodyFrame RobotInfo::frame(const Linkage& linkage, const std::string& link) const
    {
        if (soft_link_rods.count(link) && !link_rods.count(link)) return frame(linkage, link, 0.0);
        const auto it = link_rods.find(link);
        require(it != link_rods.end(), "Unknown link: " + link);
        return joint_frame(linkage, linkage.rod_last_joint.at(it->second), link_offsets.at(link));
    }

    BodyFrame RobotInfo::frame(const Linkage& linkage, const std::string& link, double X) const
    {
        const auto soft = soft_link_rods.find(link);
        require(soft != soft_link_rods.end(), "Not a soft link: " + link);
        return section_frame(linkage, soft->second, X);
    }

    LoadedRobot load_robot(const std::string& path, const HurdfOptions& options)
    {
        const ptree document = read_xml_file(path);
        const auto& robot = document.get_child("robot");
        LoadedRobot result;
        result.path = path;
        result.name = robot.get<std::string>("<xmlattr>.name", "");
        assemble_robot(robot, options, result.linkage, result.actuators, result);
        result.linkage.set_gravity_vector(options.gravity);
        result.linkage.zanna_order = read_zanna_order(robot, "hurdf.zanna.<xmlattr>.order").value_or(4);
        result.linkage.precompute_joints();
        finish_robot(robot, result.linkage, result);
        if (options.collision)
        {
            robot_collisions(robot, {std::filesystem::path(path).parent_path(), options.package_dirs}, result.linkage, options.self_collision,
                            ContactParams{}, result.collision, result);
            build_contact_pairs(result.linkage, result.collision);
        }
        return result;
    }
} // namespace sorosimpp
