#include "HurdfInternal.hpp"

#include <boost/property_tree/xml_parser.hpp>
#include <coal/BVH/BVH_model.h>
#include <coal/mesh_loader/loader.h>
#include <coal/shape/geometric_shapes.h>
#include <Eigen/Geometry>

#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace Eigen;

namespace sorosimpp::hurdf
{
    void require(bool condition, const std::string& message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    bool is_meta(const std::string& key) { return key == "<xmlattr>" || key == "<xmlcomment>"; }

    // Throws on a child element of `node` outside `names`, so a misspelt element is
    // reported instead of ignored.
    void only_children(const ptree& node, const std::set<std::string>& names, const std::string& where)
    {
        for (const auto& entry : node)
            if (!is_meta(entry.first))
                require(names.count(entry.first) > 0, "Unknown element <" + entry.first + "> in " + where);
    }

    // The <hurdf> element of a link, joint, collision shape or robot.
    boost::optional<const ptree&> extension(const ptree& node, const std::set<std::string>& names,
                                            const std::string& where)
    {
        const auto ext = node.get_child_optional("hurdf");
        if (ext)
        {
            only_children(*ext, names, "<hurdf> of " + where);
            const auto version = ext->get<std::string>("<xmlattr>.version", "1.0");
            require(version == "1.0", "Unsupported HURDF version " + version + " in " + where);
        }
        return ext;
    }

    Vector3d vector3(const std::string& text)
    {
        std::istringstream input(text);
        Vector3d result;
        require(bool(input >> result.x() >> result.y() >> result.z()),
                "Expected three numbers: " + text);
        std::string extra;
        require(!(input >> extra) && result.allFinite(), "Invalid vector: " + text);
        return result;
    }

    // A section tensor: 6 numbers (its diagonal) or 36 (the symmetric matrix, row by
    // row), in the order twist, bend_y, bend_z, stretch, shear_y, shear_z.
    Matrix6d section_tensor(const std::string& text, const std::string& what)
    {
        std::istringstream input(text);
        std::vector<double> v;
        for (std::string token; input >> token;)
        {
            std::size_t used = 0;
            double value = 0.0;
            try { value = std::stod(token, &used); } catch (const std::exception&) { used = 0; }
            require(used == token.size() && std::isfinite(value), what + ": not a number: " + token);
            v.push_back(value);
        }
        require(v.size() == 6 || v.size() == 36,
                what + ": expected 6 numbers (diagonal) or 36 (matrix), got " + std::to_string(v.size()));
        Matrix6d tensor = Matrix6d::Zero();
        if (v.size() == 6)
            for (int i = 0; i < 6; ++i) tensor(i, i) = v[static_cast<size_t>(i)];
        else
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j) tensor(i, j) = v[static_cast<size_t>(6 * i + j)];
        return tensor;
    }

    Matrix4d transform(const Vector3d& xyz, const Vector3d& rpy)
    {
        Matrix4d g = Matrix4d::Identity();
        // Fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll) (URDF and SDFormat).
        g.topLeftCorner<3, 3>() = (AngleAxisd(rpy.z(), Vector3d::UnitZ())
                               * AngleAxisd(rpy.y(), Vector3d::UnitY())
                               * AngleAxisd(rpy.x(), Vector3d::UnitX())).toRotationMatrix();
        g.topRightCorner<3, 1>() = xyz;
        return g;
    }

    Matrix4d origin(const ptree& element)
    {
        const Vector3d xyz = vector3(element.get<std::string>("origin.<xmlattr>.xyz", "0 0 0"));
        const Vector3d rpy = vector3(element.get<std::string>("origin.<xmlattr>.rpy", "0 0 0"));
        return transform(xyz, rpy);
    }

    double positive(const ptree& node, const std::string& key)
    {
        const double value = node.get<double>(key);
        require(std::isfinite(value) && value > 0.0, "Expected a positive value: " + key);
        return value;
    }

    // <geometry length=".." radius|width+height [.._tip] [samples_axial samples_radial]/>
    void read_cross_section(const ptree& geometry, Link& link)
    {
        const ptree& a = geometry.get_child("<xmlattr>");
        link.geometry.L = positive(a, "length");
        auto section = [&](const std::string& key)
        {
            const double base = positive(a, key);
            if (a.get_optional<double>(key + "_tip"))
                return linear(base, positive(a, key + "_tip"));
            return constant(base);
        };
        if (a.get_optional<std::string>("radius"))
        {
            link.geometry.type = CrossSectionType::Circular;
            link.geometry.r = section("radius");
        }
        else
        {
            require(a.get_optional<std::string>("width") && a.get_optional<std::string>("height"),
                    "Cross-section needs radius, or width and height");
            link.geometry.type = CrossSectionType::Rectangular;
            link.geometry.w = section("width");
            link.geometry.h = section("height");
        }
        link.n_l = a.get<int>("samples_axial", link.n_l);
        link.n_r = a.get<int>("samples_radial", link.n_r);
    }

    // Any subset of the ContactParams fields; the rest keep `params`.
    ContactParams contact_params(const ptree& node, ContactParams params)
    {
        const auto attributes = node.get_child_optional("<xmlattr>");
        if (!attributes) return params;
        for (const auto& [key, value] : *attributes)
        {
            const std::string text = value.data();
            if (key == "model")
            {
                require(text == "hunt_crossley" || text == "kelvin_voigt",
                        "Contact model must be hunt_crossley or kelvin_voigt");
                params.normal_model = text == "hunt_crossley" ? ContactParams::NormalModel::HuntCrossley
                                                              : ContactParams::NormalModel::KelvinVoigt;
                continue;
            }
            static const std::map<std::string, double ContactParams::*> fields{
                {"stiffness", &ContactParams::k}, {"exponent", &ContactParams::n},
                {"dissipation", &ContactParams::d}, {"damping", &ContactParams::c},
                {"friction", &ContactParams::mu}, {"rolling_friction", &ContactParams::mu_roll},
                {"spinning_friction", &ContactParams::mu_spin}, {"stiction_velocity", &ContactParams::eps_s},
                {"stiction_angular_velocity", &ContactParams::eps_w}};
            const auto field = fields.find(key);
            require(field != fields.end(), "Unknown contact parameter: " + key);
            const double number = value.get_value<double>();
            require(std::isfinite(number) && number >= 0.0, "Invalid contact parameter: " + key);
            params.*(field->second) = number;
        }
        return params;
    }

    // One <visual>: box/cylinder/sphere/mesh, origin and inline color.
    std::optional<HurdfVisualSpec> visual_spec(const ptree& visual, const std::string& link)
    {
        HurdfVisualSpec spec;
        spec.link = link;
        spec.origin = origin(visual);
        if (const auto mesh = visual.get_child_optional("geometry.mesh"))
        {
            spec.kind = HurdfVisualSpec::Kind::Mesh;
            spec.mesh = mesh->get<std::string>("<xmlattr>.filename");
            spec.scale = vector3(mesh->get<std::string>("<xmlattr>.scale", "1 1 1"));
            require((spec.scale.array() != 0.0).all(), "Zero mesh scale: " + spec.mesh);
        }
        else if (const auto cylinder = visual.get_child_optional("geometry.cylinder"))
        {
            spec.kind = HurdfVisualSpec::Kind::Cylinder;
            spec.radius = positive(*cylinder, "<xmlattr>.radius");
            spec.length = positive(*cylinder, "<xmlattr>.length");
        }
        else if (const auto box = visual.get_child_optional("geometry.box"))
        {
            spec.kind = HurdfVisualSpec::Kind::Box;
            spec.size = vector3(box->get<std::string>("<xmlattr>.size"));
            require((spec.size.array() > 0.0).all(), "Box sides must be positive on " + link);
        }
        else if (const auto sphere = visual.get_child_optional("geometry.sphere"))
        {
            spec.kind = HurdfVisualSpec::Kind::Sphere;
            spec.radius = positive(*sphere, "<xmlattr>.radius");
        }
        else
            return std::nullopt;
        if (const auto rgba = visual.get_optional<std::string>("material.color.<xmlattr>.rgba"))
        {
            double alpha;
            std::istringstream input(*rgba);
            require(bool(input >> spec.color[0] >> spec.color[1] >> spec.color[2] >> alpha),
                    "Invalid visual color: " + *rgba);
            spec.has_color = true;
        }
        return spec;
    }

    void visual_specs(const ptree& element, const std::string& name, std::vector<HurdfVisualSpec>& out)
    {
        for (const auto& entry : element)
            if (entry.first == "visual")
                if (auto spec = visual_spec(entry.second, name)) out.push_back(*spec);
    }

    // A mesh filename: relative to `base`, file://<path>, or package://<package>/<path>.
    // resolve_resource, or throws naming what was missing.
    std::filesystem::path resource(const std::string& what, const std::string& uri, const std::filesystem::path& base,
                                   const std::vector<std::filesystem::path>& package_dirs)
    {
        const auto file = resolve_resource(uri, base, package_dirs);
        require(!file.empty(), what + " not found: " + uri
                + (uri.rfind("package://", 0) == 0 ? " (searched package_dirs and the folders above the file)" : ""));
        return file;
    }

    // <geometry> box | cylinder | sphere | capsule | ellipsoid | cone | mesh (convex hull) |
    // plane (environment only: z <= 0 of the frame is solid).
    ShapePtr collision_shape(const ptree& geometry, const Paths& paths, bool allow_plane)
    {
        if (const auto box = geometry.get_child_optional("box"))
        {
            const Vector3d size = vector3(box->get<std::string>("<xmlattr>.size"));
            require((size.array() > 0.0).all(), "Box sides must be positive");
            return ShapePtr(new coal::Box(size.x(), size.y(), size.z()));
        }
        if (const auto cylinder = geometry.get_child_optional("cylinder"))
            return ShapePtr(new coal::Cylinder(positive(*cylinder, "<xmlattr>.radius"),
                                               positive(*cylinder, "<xmlattr>.length")));
        if (const auto sphere = geometry.get_child_optional("sphere"))
            return ShapePtr(new coal::Sphere(positive(*sphere, "<xmlattr>.radius")));
        if (const auto capsule = geometry.get_child_optional("capsule")) // axis z, length without the caps
            return ShapePtr(new coal::Capsule(positive(*capsule, "<xmlattr>.radius"),
                                              positive(*capsule, "<xmlattr>.length")));
        if (const auto ellipsoid = geometry.get_child_optional("ellipsoid"))
        {
            const Vector3d radii = vector3(ellipsoid->get<std::string>("<xmlattr>.radii"));
            require((radii.array() > 0.0).all(), "Ellipsoid radii must be positive");
            return ShapePtr(new coal::Ellipsoid(radii.x(), radii.y(), radii.z()));
        }
        if (const auto cone = geometry.get_child_optional("cone")) // base at -z, apex at +z, centred at mid-height
            return ShapePtr(new coal::Cone(positive(*cone, "<xmlattr>.radius"),
                                           positive(*cone, "<xmlattr>.length")));
        if (const auto mesh = geometry.get_child_optional("mesh"))
        {
            const auto file = resource("Collision mesh", mesh->get<std::string>("<xmlattr>.filename"),
                                       paths.base, paths.package_dirs);
            const coal::BVHModelPtr_t model = coal::MeshLoader().load(
                file.string(), vector3(mesh->get<std::string>("<xmlattr>.scale", "1 1 1")));
            require(model && model->vertices && model->num_vertices >= 4,
                    "Collision mesh needs at least 4 vertices: " + file.string());
            return ShapePtr(coal::ConvexBase::convexHull(model->vertices, model->num_vertices, false));
        }
        if (const auto plane = allow_plane ? geometry.get_child_optional("plane") : boost::none)
        {
            // z = 0 of its frame, normal +z: a solid floor (Halfspace, z <= 0 inside), or with
            // two_sided="true" a sheet that is touched from both sides (coal::Plane)
            if (plane->get<bool>("<xmlattr>.two_sided", false))
                return ShapePtr(new coal::Plane(Vector3d::UnitZ(), 0.0));
            return ShapePtr(new coal::Halfspace(Vector3d::UnitZ(), 0.0));
        }
        require(false, std::string("Unsupported collision geometry") + (allow_plane ? "" : " on a link"));
        return nullptr;
    }

    JointControl joint_control(const std::string& text)
    {
        if (text == "passive") return JointControl::Passive;
        if (text == "motion") return JointControl::Motion;
        require(text == "effort", "Joint control must be passive, motion or effort: " + text);
        return JointControl::Effort;
    }

    ptree read_xml_file(const std::string& path)
    {
        require(std::filesystem::is_regular_file(path), "File not found: " + path);
        ptree document;
        boost::property_tree::read_xml(path, document, boost::property_tree::xml_parser::trim_whitespace);
        return document;
    }

    void disable_pair(CollisionModel& cm, const std::vector<int>& a, const std::vector<int>& b)
    {
        for (int i : a)
            for (int j : b)
                if (i != j) cm.disable_geometry_pair(i, j);
    }

    // The Zanna collocation order (Linkage::zanna_order) of the rods' joints, disk
    // sub-segments and collision frames: <hurdf><zanna order="2|4"/>.
    std::optional<int> read_zanna_order(const ptree& node, const std::string& key)
    {
        const auto order = node.get_optional<int>(key);
        if (!order) return std::nullopt;
        require(*order == 2 || *order == 4, "Zanna order must be 2 or 4");
        return *order;
    }
} // namespace sorosimpp::hurdf
