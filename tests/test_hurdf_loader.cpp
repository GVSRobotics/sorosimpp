// HURDF loader (parsing/HurdfLoader): the cable-driven soft manipulator in
// models/robots/cable_arm/cable_arm.urdf must give exactly the dynamics of the same robot
// assembled by hand, the <hurdf> actuation extensions must parse and
// validate, every joint type must give the URDF's frames and inertia
// placement, and world files must assemble robots, environment and contact
// filters.
#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "sorosimpp/algorithms/mechanics/BackwardPass.hpp"
#include "sorosimpp/algorithms/kinematics/ForwardPass.hpp"
#include "sorosimpp/algorithms/mechanics/GeneralizedInternalForce.hpp"
#include "sorosimpp/viz/Configuration.hpp"

#include <coal/shape/convex.h>
#include <coal/shape/geometric_shapes.h>
#include <Eigen/Geometry>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.hpp"

using namespace std;

using namespace sorosimpp;
using namespace Eigen;

namespace
{

    double error(const MatrixXd& a, const MatrixXd& b)
    {
        return (a - b).cwiseAbs().maxCoeff() / std::max(1.0, b.cwiseAbs().maxCoeff());
    }

    // The same three-segment manipulator, built by hand.
    struct HandBuilt
    {
        Linkage linkage;
        std::vector<std::unique_ptr<RoutedActuator>> actuators;
    };

    HandBuilt hand_built()
    {
        HandBuilt out;
        const std::vector<int> orders{1, 2, 0, 0, -1, -1}, mask{1, 1, 1, 1, 0, 0};
        const Rod::RestStrainFn rest_strain = [](double) -> Vector6d { return (Vector6d() << 0, 0, 0, 1, 0, 0).finished(); };
        int parent = Linkage::NO_PARENT;
        for (int segment = 0; segment < 3; ++segment)
        {
            Link link;
            link.is_soft = true;
            link.geometry.type = CrossSectionType::Circular;
            link.geometry.L = 0.5;
            link.geometry.r = constant(0.05);
            link.material.E = 1.0e6;
            link.material.nu = 0.5;
            link.material.rho = 1.0e3;
            link.material.eta = 1.0e4;
            link.validate();
            std::vector<RoutedActuator*> cables;
            for (double phase : {0.0, 120.0, 240.0})
            {
                out.actuators.push_back(std::make_unique<ConstantRoutedActuator>(0.04, deg2rad(phase)));
                cables.push_back(out.actuators.back().get());
            }
            const Rod rod(link, BasisType::LegendrePolynomial, mask, orders, 5, rest_strain,
                          RoutedActuation(cables));
            Matrix4d offset = Matrix4d::Identity(); // the base points down (x -> -z), as the file's first joint
            if (segment == 0) offset.topLeftCorner<3, 3>() = AngleAxisd(M_PI / 2.0, Vector3d::UnitY()).toRotationMatrix();
            parent = out.linkage.add_rod(rod, parent, offset);
        }
        out.linkage.set_gravity_vector(Vector3d(0, 0, -9.81));
        out.linkage.precompute_joints();
        return out;
    }

    // M, ID, B and tau at the same (q, qd, qdd, u).
    struct Dynamics { MatrixXd M, B; VectorXd ID, tau; };

    Dynamics evaluate(const Linkage& model, const VectorXd& q, const VectorXd& qd,
                      const VectorXd& qdd, const VectorXd& u)
    {
        LinkageData data(model);
        data.q = q;
        data.qd = qd;
        data.qdd = qdd;
        data.u = u;
        inverse_dynamics_forward_jacobian(model, data);
        inverse_dynamics_backward_jacobian(model, data);
        compute_tau_jacobians(model, data);
        return {data.M, data.B, data.ID, data.tau};
    }

    struct TempFile
    {
        std::filesystem::path path = std::filesystem::temp_directory_path()
            / ("sorosimpp_hurdf_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()) + ".urdf");
        ~TempFile() { std::error_code ec; std::filesystem::remove(path, ec); }
        LoadedRobot load(const std::string& actuation, const std::string& robot_extra = "", const HurdfOptions& options = {})
        {
            std::ofstream(path) << "<robot name='t'>" << robot_extra << "<link name='base'/>"
                "<link name='rod'><hurdf><deformable>"
                "<geometry length='0.4' radius='0.02'/>"
                "<material youngs_modulus='1e6' poissons_ratio='0.5' density='1e3' damping='1e3'/>"
                "<discretization basis='fem_linear' num_elements='2' quadrature_points='2'>"
                "<orders twist='0' bend_y='0' bend_z='0' stretch='0' shear_y='-1' shear_z='-1'/>"
                "</discretization>" << actuation << "</deformable></hurdf></link>"
                "<joint name='mount' type='fixed'><parent link='base'/><child link='rod'/></joint></robot>";
            return load_robot(path.string(), options);
        }
    };

    void expect_rejected(TempFile& file, const std::string& actuation, const std::string& reason)
    {
        try { file.load(actuation); }
        catch (const std::exception& e)
        {
            require(std::string(e.what()).find(reason) != std::string::npos,
                    "Unexpected rejection: " + std::string(e.what()));
            return;
        }
        throw std::runtime_error("Expected rejection: " + reason);
    }

    void expect_throws(const std::function<void()>& load, const std::string& reason)
    {
        try { load(); }
        catch (const std::exception& e)
        {
            require(std::string(e.what()).find(reason) != std::string::npos,
                    "Unexpected rejection: " + std::string(e.what()));
            return;
        }
        throw std::runtime_error("Expected rejection: " + reason);
    }

    LoadedRobot load_xml(const std::string& xml, const HurdfOptions& options = {})
    {
        TempFile file;
        std::ofstream(file.path) << xml;
        return load_robot(file.path.string(), options);
    }

    Matrix4d frame(const Matrix3d& R, const Vector3d& p)
    {
        Matrix4d g = Matrix4d::Identity();
        g.topLeftCorner<3, 3>() = R;
        g.topRightCorner<3, 1>() = p;
        return g;
    }

    // revolute about a general axis, prismatic along -x (effort-controlled),
    // spherical, continuous about -z (passive), and a rigid link whose inertia
    // comes from its geometry: frames against an independent composition of
    // the URDF joints, and the static generalized force against a finite
    // difference of the potential energy (checks every inertia placement).
    void check_joint_types()
    {
        const std::string inertial =
            "<inertia ixx='0.01' ixy='0.001' ixz='0' iyy='0.02' iyz='0' izz='0.03'/></inertial></link>";
        const std::string xml = "<robot name='joints'><link name='base'/>"
            "<link name='a'><inertial><origin xyz='0.1 0.02 0' rpy='0 0 0.3'/><mass value='1.5'/>" + inertial +
            "<link name='b'><inertial><origin xyz='0 0.05 0.1'/><mass value='0.7'/>" + inertial +
            "<link name='c'><inertial><origin xyz='0.2 0 0'/><mass value='0.4'/>" + inertial +
            "<link name='d'><hurdf><rigid><geometry length='0.3' width='0.02' height='0.04'/>"
            "<material density='2000'/></rigid></hurdf></link>"
            "<joint name='tilted' type='revolute'><origin xyz='0.1 0 0.2' rpy='0.3 0 0'/>"
            "<parent link='base'/><child link='a'/><axis xyz='0 0.6 0.8'/></joint>"
            "<joint name='slide' type='prismatic'><origin xyz='0.3 0 0'/><parent link='a'/><child link='b'/>"
            "<axis xyz='-1 0 0'/><hurdf control='effort'/></joint>"
            "<joint name='ball' type='spherical'><origin xyz='0 0.1 0' rpy='0 0.4 0'/>"
            "<parent link='b'/><child link='c'/></joint>"
            "<joint name='pin' type='continuous'><origin xyz='0.2 0 0'/><parent link='c'/><child link='d'/>"
            "<axis xyz='0 0 -1'/><hurdf control='passive'/></joint></robot>";
        const LoadedRobot robot = load_xml(xml);
        const Linkage& model = robot.linkage;
        require(model.dof() == 6, "Expected 1 + 1 + 3 + 1 joint dof");
        require(model.dof_partition.driven_dofs.empty() && robot.joint("tilted").u < 0,
                "Joints default to passive");
        require(model.dof_partition.given_inputs.size() == 1 && robot.joint("slide").u >= 0
                    && robot.joint("ball").u < 0 && robot.joint("pin").u < 0,
                "<hurdf control> must set effort/passive joints");

        // Independent composition: frame(child) = frame(parent) * origin * motion(q).
        auto urdf_frames = [&](const VectorXd& q)
        {
            std::map<std::string, Matrix4d> frames{{"base", Matrix4d::Identity()}};
            for (const HurdfJoint& j : robot.joints)
            {
                Matrix4d motion = Matrix4d::Identity();
                if (j.type == "revolute" || j.type == "continuous")
                    motion = frame(AngleAxisd(q(j.q), j.axis).toRotationMatrix(), Vector3d::Zero());
                else if (j.type == "prismatic")
                    motion = frame(Matrix3d::Identity(), j.axis * q(j.q));
                else if (j.type == "spherical")
                {
                    const Vector3d w = q.segment<3>(j.q);
                    motion = frame(AngleAxisd(w.norm(), w.normalized()).toRotationMatrix(), Vector3d::Zero());
                }
                frames[j.child] = frames.at(j.parent) * j.offset * motion;
            }
            return frames;
        };
        auto link_frame = [&](const ConfigurationFrames& f, const std::string& link)
        {
            return Matrix4d(f.tip_frames[robot.link_rods.at(link)] * robot.link_offsets.at(link));
        };
        std::srand(11);
        const VectorXd q = 0.8 * VectorXd::Random(6);
        const ConfigurationFrames frames = compute_configuration(model, q);
        const auto reference = urdf_frames(q);
        for (const auto& [link, unused] : robot.link_rods)
            require(link_frame(frames, link).isApprox(reference.at(link), 1e-12), "Joint frame mismatch at " + link);

        // ID(q, 0, 0) = dV/dq, V = -sum m g . p_com, every COM from the URDF composition.
        const std::map<std::string, std::pair<double, Vector3d>> coms{
            {"a", {1.5, Vector3d(0.1, 0.02, 0)}}, {"b", {0.7, Vector3d(0, 0.05, 0.1)}},
            {"c", {0.4, Vector3d(0.2, 0, 0)}}, {"d", {2000 * 0.3 * 0.02 * 0.04, Vector3d(0.15, 0, 0)}}};
        auto potential = [&](const VectorXd& x)
        {
            const auto f = urdf_frames(x);
            double V = 0.0;
            for (const auto& [link, mc] : coms)
                V += mc.first * 9.81 * (f.at(link) * mc.second.homogeneous())(2);
            return V;
        };
        LinkageData data(model);
        data.q = q;
        data.qd.setZero();
        data.qdd.setZero();
        inverse_dynamics_forward(model, data);
        inverse_dynamics_backward(model, data);
        VectorXd dV(6);
        for (int k = 0; k < 6; ++k)
        {
            VectorXd plus = q, minus = q;
            plus(k) += 1e-6;
            minus(k) -= 1e-6;
            dV(k) = (potential(plus) - potential(minus)) / 2e-6;
        }
        const double gravity_err = (data.ID - dV).cwiseAbs().maxCoeff();
        std::cout << "Joint types: frames match the URDF composition; ID(q,0,0) vs dV/dq error = " << gravity_err << '\n';
        require(gravity_err < 1e-7, "Static generalized force differs from the potential-energy gradient");

        HurdfOptions nope;
        nope.control["nope"] = JointControl::Passive;
        expect_throws([&] { load_xml(xml, nope); },
                     "Control override for unknown joint");
        expect_throws([&] { load_xml("<robot name='x'><link name='b'><collision><geometry><plane/></geometry>"
                                   "</collision></link></robot>"); }, "Unsupported collision geometry on a link");
        expect_throws([&] { load_xml("<robot name='x'><link name='b'><collision><geometry>"
                                   "<mesh filename='package://p/m.dae'/></geometry></collision></link></robot>"); },
                     "searched package_dirs");
        std::cout << "[ok] HURDF joints: general axes, prismatic, spherical, control modes, geometry inertia\n";
    }

    // Every file in models/ uses URDF joint types only, except the listed ones, which use
    // the spherical extension.
    void check_model_joint_types()
    {
        const std::set<std::string> urdf_types{"fixed", "revolute", "continuous", "prismatic", "floating", "planar"};
        const std::set<std::string> spherical{"branched_manipulator.urdf", "parallel_platform.urdf"};
        const std::regex joint("<joint\\b[^>]*\\btype=\"([a-z_]+)\"");
        int files = 0;
        for (const auto& entry : std::filesystem::recursive_directory_iterator(std::string(ROOT_DIR) + "/models"))
        {
            if (entry.path().extension() != ".urdf") continue;
            ++files;
            std::ifstream in(entry.path());
            const std::string xml((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const std::string name = entry.path().filename().string();
            bool uses_extension = false;
            for (std::sregex_iterator it(xml.begin(), xml.end(), joint), end; it != end; ++it)
            {
                const std::string type = (*it)[1];
                uses_extension = uses_extension || type == "spherical";
                require(urdf_types.count(type) || (type == "spherical" && spherical.count(name)),
                        name + ": joint type " + type + " is not a URDF type");
            }
            require(uses_extension == (spherical.count(name) > 0), name + ": spherical-extension list out of date");
        }
        require(files > 20, "models/ not found");
        std::cout << "[ok] " << files << " model files use URDF joint types (" << spherical.size() << " the spherical extension)\n";
    }

    // A package:// collision mesh in a non-.obj format (ASCII STL, unit cube
    // scaled by 2 0.5 1) becomes the convex hull of its vertices.
    void check_collision_mesh()
    {
        TempFile package;
        package.path.replace_extension();
        const std::filesystem::path meshes = package.path / "pkg" / "meshes";
        std::filesystem::create_directories(meshes);
        {
            std::ofstream stl(meshes / "box.stl");
            stl << "solid box\n";
            const int faces[12][3] = {{0, 1, 3}, {0, 3, 2}, {4, 6, 7}, {4, 7, 5}, {0, 4, 5}, {0, 5, 1},
                                      {2, 3, 7}, {2, 7, 6}, {0, 2, 6}, {0, 6, 4}, {1, 5, 7}, {1, 7, 3}};
            for (const auto& f : faces)
            {
                stl << "facet normal 0 0 0\nouter loop\n";
                for (int v : f)
                    stl << "vertex " << ((v >> 2) & 1) - 0.5 << ' ' << ((v >> 1) & 1) - 0.5 << ' ' << (v & 1) - 0.5 << '\n';
                stl << "endloop\nendfacet\n";
            }
            stl << "endsolid box\n";
        }
        HurdfOptions options;
        options.package_dirs = {package.path};
        const LoadedRobot robot = load_xml(
            "<robot name='x'><link name='b'><inertial><mass value='1'/><inertia ixx='1' ixy='0' ixz='0' iyy='1' "
            "iyz='0' izz='1'/></inertial><collision><geometry><mesh filename='package://pkg/meshes/box.stl' "
            "scale='2 0.5 1'/></geometry></collision></link></robot>", options);
        std::filesystem::remove_all(package.path);
        require(robot.link_geometries.at("b").size() == 1, "Expected one collision geometry");
        const auto* hull = dynamic_cast<const coal::ConvexBase*>(
            robot.collision.geometries[robot.link_geometries.at("b")[0]].shape.get());
        require(hull && hull->num_points == 8, "Collision mesh must become an 8-point convex hull");
        Vector3d lo = Vector3d::Constant(1e9), hi = -lo;
        for (unsigned i = 0; i < hull->num_points; ++i)
        {
            lo = lo.cwiseMin((*hull->points)[i]);
            hi = hi.cwiseMax((*hull->points)[i]);
        }
        require(hi.isApprox(Vector3d(1.0, 0.25, 0.5), 1e-12) && lo.isApprox(-hi, 1e-12), "Mesh scale not applied");
        std::cout << "[ok] HURDF collision mesh: package:// STL -> convex hull\n";
    }

    // A world of two robots, an environment plane and disabled pairs; pose
    // and control overrides; <physics> and <joint_control>.
    void check_world()
    {
        const std::string worlds = std::string(ROOT_DIR) + "/models/worlds/";
        // <plane/> is a solid floor (coal::Halfspace), <plane two_sided="true"/> a sheet (coal::Plane).
        for (bool two_sided : {false, true})
        {
            TempFile file;
            std::ofstream(file.path)
                << "<sdf version='1.9'><world name='planes'><model name='floor'><static>true</static><link name='l'>"
                << "<collision name='c'><geometry><plane><normal>0 0 1</normal><two_sided>" << (two_sided ? "true" : "false")
                << "</two_sided></plane></geometry></collision></link></model>"
                << "<include><uri>" << ROOT_DIR << "/models/objects/box_100mm/box_100mm.urdf</uri><name>cube</name>"
                << "<base>floating</base></include></world></sdf>";
            const LoadedWorld pw = load_world(file.path.string());
            const auto& shape = *pw.collision.geometries.at(pw.environment_geometries.at("floor").front()).shape;
            require(shape.getNodeType() == (two_sided ? coal::GEOM_PLANE : coal::GEOM_HALFSPACE),
                    two_sided ? "<plane two_sided> is not a coal::Plane" : "<plane/> is not a coal::Halfspace");
        }

        // Capsule, ellipsoid and cone, on a URDF link and on a world model.
        {
            TempFile file, robot;
            robot.path.replace_filename("shapes_" + robot.path.filename().string());
            std::ofstream(robot.path) << "<robot name='shapes'><link name='l'><inertial><mass value='1'/>"
                "<inertia ixx='1' ixy='0' ixz='0' iyy='1' iyz='0' izz='1'/></inertial>"
                "<collision><geometry><capsule radius='0.1' length='0.4'/></geometry></collision>"
                "<collision><geometry><ellipsoid radii='0.1 0.2 0.3'/></geometry></collision>"
                "<collision><geometry><cone radius='0.1' length='0.4'/></geometry></collision></link></robot>";
            const std::string open = "<collision name='c'><geometry>", close = "</geometry></collision>";
            std::ofstream(file.path) << "<sdf version='1.9'><world name='shapes'><model name='m'><static>true</static><link name='l'>"
                << open << "<capsule><radius>0.1</radius><length>0.4</length></capsule>" << close
                << open << "<ellipsoid><radii>0.1 0.2 0.3</radii></ellipsoid>" << close
                << open << "<cone><radius>0.1</radius><length>0.4</length></cone>" << close
                << "</link></model><include><uri>" << robot.path.generic_string() << "</uri><name>shapes</name>"
                << "<base>floating</base></include></world></sdf>";
            const LoadedWorld sw = load_world(file.path.string());
            for (const std::vector<int>& shapes : {sw.geometries("m"), sw.geometries("shapes/l")})
            {
                require(shapes.size() == 3, "expected three shapes");
                const auto shape = [&](int i) { return sw.collision.geometries.at(shapes[i]).shape.get(); };
                const auto* capsule = dynamic_cast<const coal::Capsule*>(shape(0));
                const auto* ellipsoid = dynamic_cast<const coal::Ellipsoid*>(shape(1));
                const auto* cone = dynamic_cast<const coal::Cone*>(shape(2));
                require(capsule && capsule->radius == 0.1 && capsule->halfLength == 0.2, "capsule");
                require(ellipsoid && ellipsoid->radii.isApprox(Vector3d(0.1, 0.2, 0.3)), "ellipsoid");
                require(cone && cone->radius == 0.1 && cone->halfLength == 0.2, "cone");
            }
            expect_throws([&] { load_xml("<robot name='x'><link name='b'><collision><geometry><ellipsoid radii='1 0 1'/>"
                                       "</geometry></collision></link></robot>"); }, "Ellipsoid radii must be positive");
        }

        const LoadedWorld w = load_world(std::string(ROOT_DIR) + "/tests/worlds/platform_cube.world");
        require(w.robots.size() == 2 && w.linkage.dof() == 69 && w.linkage.num_closure_rows() == 10
                    && w.linkage.num_point_wrenches() == 1, "platform_cube: expected platform + cube, 2 closures, 1 wrench");
        require(w.contact.normal_model == ContactParams::NormalModel::KelvinVoigt && w.contact.k == 1.0e5
                    && w.contact.c == 20.0 && w.contact.mu == 0.5, "World <surface> not read");
        auto has_pair = [&](const std::vector<int>& a, const std::vector<int>& b)
        {
            for (const ContactPair& p : w.collision.pairs)
                for (int i : a)
                    for (int j : b)
                        if ((p.A == i && p.B == j) || (p.A == j && p.B == i)) return true;
            return false;
        };
        const std::vector<int>& floor = w.environment_geometries.at("floor");
        const RobotInfo& platform = w.robot("platform");
        const RobotInfo& cube = w.robot("cube");
        for (const char* pillar : {"pillar1", "pillar2", "pillar3"})
        {
            const std::vector<int>& geometries = platform.link_geometries.at(pillar);
            require(!geometries.empty() && !has_pair(floor, geometries) && !has_pair(platform.link_geometries.at("platform"), geometries)
                        && has_pair(cube.link_geometries.at("cube"), geometries),
                    std::string("Disabled/enabled pairs wrong for ") + pillar);
        }
        require(has_pair(floor, cube.link_geometries.at("cube")), "The cube must collide with the floor");

        WorldOptions options;
        const Matrix4d pose = frame(AngleAxisd(0.2, Vector3d::UnitZ()).toRotationMatrix(), Vector3d(0.1, 0.0, 0.5));
        options.poses["cube"] = pose;
        const LoadedWorld moved = load_world(std::string(ROOT_DIR) + "/tests/worlds/platform_cube.world", options);
        require(moved.linkage.rods[moved.robot("cube").rod_begin].g_offset.isApprox(pose), "Pose override not applied");

        WorldOptions drive;
        drive.control["chain/joint1"] = JointControl::Passive;
        const LoadedWorld crank = load_world(std::string(ROOT_DIR) + "/tests/worlds/closed_chain_crank.world");
        require(crank.linkage.dof_partition.driven_dofs.size() == 1
                    && crank.linkage.dof_partition.driven_dofs[0] == crank.robot("chain").joint("joint1").q,
                "World <joint_control> not applied");
        require(load_world(std::string(ROOT_DIR) + "/tests/worlds/closed_chain_crank.world", drive).linkage.dof_partition.driven_dofs.empty(),
                "Control override not applied");
        drive.control["arm/joint1"] = JointControl::Motion;
        expect_throws([&] { load_world(std::string(ROOT_DIR) + "/tests/worlds/closed_chain_crank.world", drive); }, "unknown robot");

        require(crank.physics.timestep == 0.001 && crank.physics.contact && !crank.physics.integrator,
                "closed_chain_crank <physics> not read");
        const WorldPhysics platform_option = load_world(worlds + "parallel_platform.world").physics;
        require(platform_option.timestep == 0.005 && platform_option.integrator == "imex" && !platform_option.contact,
                "parallel_platform <physics> not read");
        const WorldPhysics rod_option = load_world(worlds + "soft_rod_drop.world").physics;
        require(rod_option.timestep == 0.0005 && rod_option.margin == 0.05
                    && rod_option.icf_iterations == 40 && rod_option.admm_iterations == 1000
                    && rod_option.admm_anderson == 8, "soft_rod_drop <physics> not read");
        // Formulation and solver: either implies the other; a mismatch or an unknown element is an error.
        auto physics = [](const std::string& settings)
        {
            TempFile file;
            std::ofstream(file.path) << "<sdf><world name='w'><physics>" << settings << "</physics></world></sdf>";
            return load_world(file.path.string()).physics;
        };
        const WorldPhysics ncp = physics("<formulation>ncp</formulation>"), icf = physics("<solver>icf</solver>");
        require(ncp.solver == "admm" && icf.formulation == "compliant", "formulation and solver must imply each other");
        expect_throws([&] { physics("<formulation>compliant</formulation><solver>admm</solver>"); }, "is for the ncp formulation");
        expect_throws([&] { physics("<max_stepsize>0.001</max_stepsize>"); }, "Unknown element <max_stepsize> in <physics>");
        std::cout << "[ok] HURDF worlds: robots, environment, disabled pairs, pose and control overrides, options\n";
    }
}

int main()
{
    try
    {
        // ---- Actuators of one input name on two links: one input.
        {
            const LoadedRobot arm = load_robot(std::string(ROOT_DIR) + "/models/robots/continuum_arm/continuum_arm.urdf");
            const Linkage& m = arm.linkage;
            const auto& first = m.rods[arm.soft_link_rods.at("section_1")].input_indices;
            const auto& second = m.rods[arm.soft_link_rods.at("section_2")].input_indices;
            require(m.num_actuators() == 6 && first.size() == 6 && second.size() == 3, "six inputs");
            require(std::equal(second.begin(), second.end(), first.begin()), "tendons 1 to 3 run through both sections");
            require(m.dof_partition.given_inputs.size() == 6, "each input is given once");
        }

        // ---- Soft manipulator: HURDF == hand-built, at a random state.
        const LoadedRobot loaded = load_robot(std::string(ROOT_DIR) + "/models/robots/cable_arm/cable_arm.urdf");
        const HandBuilt reference = hand_built();
        const Linkage& model = loaded.linkage;
        require(model.dof() == 21 && reference.linkage.dof() == 21, "Expected 3 x 7 strain dof");
        require(model.num_actuators() == 9 && loaded.actuators.size() == 9, "Expected 3 cables per segment");
        require(model.gravity_twist().tail<3>().isApprox(Vector3d(0, 0, -9.81)), "Default gravity must be (0,0,-9.81)");
        require(loaded.soft_link_rods.size() == 3, "Expected three soft segments");

        std::srand(7);
        const VectorXd q = 0.3 * VectorXd::Random(21), qd = VectorXd::Random(21),
                       qdd = VectorXd::Random(21), u = VectorXd::Random(9);
        const Dynamics a = evaluate(model, q, qd, qdd, u);
        const Dynamics b = evaluate(reference.linkage, q, qd, qdd, u);
        const double err = std::max({error(a.M, b.M), error(a.B, b.B), error(a.ID, b.ID), error(a.tau, b.tau)});
        std::cout << "HURDF vs hand-built soft manipulator (M, B, ID, tau): max rel error = " << err << '\n';
        require(err < 1e-12, "HURDF soft manipulator differs from the hand-built model");
        require(b.B.norm() > 0.0, "Cables must produce a nonzero actuation matrix");

        // ---- Extensions: helicoidal cables, gravity, validation.
        TempFile file;
        HurdfOptions sideways;
        sideways.gravity = Vector3d(0, -9.81, 0);
        const LoadedRobot helix = file.load(
            "<actuation><actuator type='helicoidal' radius='0.015' angle='90' pitch='0.2' handedness='right'/>"
            "<actuator type='constant' radius='0.015' angle='0'/>"
            "<actuator type='linear' y0='0.015' z0='0' y1='0.005' z1='0'/></actuation>",
            "", sideways);
        require(helix.linkage.num_actuators() == 3, "Helicoidal + constant + linear cables not loaded");
        require(helix.actuators[2]->path_type() == RoutedActuatorPathType::LINEAR
                    && helix.actuators[2]->actuation_path(0.4).isApprox(Vector3d(0, 0.005, 0)),
                "Linear cable must end at (y1, z1) at the tip (s = length)");
        require(helix.linkage.gravity_twist().tail<3>().isApprox(Vector3d(0, -9.81, 0)), "Custom gravity not applied");
        require(file.load("").linkage.num_actuators() == 0, "No <actuation> must give a passive rod");
        require(file.load("").linkage.gravity_twist().tail<3>().isApprox(Vector3d(0, 0, -9.81)),
                "Default gravity must be (0,0,-9.81)");
        expect_rejected(file, "<actuation><actuator type='spline' radius='0.01' angle='0'/></actuation>",
                       "Unsupported actuator type");
        expect_rejected(file, "<actuation><actuator type='helicoidal' radius='0.01' angle='0' pitch='0.1' handedness='up'/></actuation>",
                       "handedness must be left or right");
        expect_rejected(file, "<actuation><cable radius='0.01'/></actuation>", "Unexpected element in <actuation>");

        expect_rejected(file, "<actuatoin/>", "Unknown element <actuatoin>");
        // <section>: 6 numbers are the diagonal, 36 the symmetric matrix.
        {
            const std::string twist_stretch = "0.8 0 0 5 0 0  0 1.2 0 0 0 0  0 0 1.2 0 0 0  5 0 0 300 0 0  0 0 0 0 100 0  0 0 0 0 0 100";
            const LoadedRobot coupled = file.load("<section><inertia>1 2 3 4 4 4</inertia><stiffness>" + twist_stretch + "</stiffness></section>");
            const Rod& rod = coupled.linkage.rods[static_cast<size_t>(coupled.soft_link_rods.at("rod"))].rod;
            for (size_t k = 0; k < rod.Sigma().size(); ++k)
                require(rod.Sigma()[k](0, 3) == 5.0 && rod.Sigma()[k](3, 0) == 5.0 && rod.Sigma()[k](3, 3) == 300.0
                            && rod.Mbar()[k](1, 1) == 2.0 && rod.Mbar()[k](0, 1) == 0.0, "<section> not applied");
            require((coupled.linkage.K - coupled.linkage.K.transpose()).norm() < 1e-12 * coupled.linkage.K.norm(),
                    "a coupled section must give a symmetric K");
            const std::string rest = "0 0 1 0 0 0  0 0 0 1 0 0  0 0 0 0 1 0  0 0 0 0 0 1</stiffness></section>";
            expect_rejected(file, "<section><stiffness>1 2 3</stiffness></section>", "expected 6 numbers (diagonal) or 36");
            expect_rejected(file, "<section><stiffness>1 9 0 0 0 0  0 1 0 0 0 0  " + rest, "symmetric");
            expect_rejected(file, "<section><stiffness>1 9 0 0 0 0  9 1 0 0 0 0  " + rest, "positive semi-definite");
        }

        // <discretization> is optional: Legendre, order 2 twist and bending, constant stretch,
        // no shear, 5 Gauss points. method="gvs" is the only method.
        {
            TempFile plain;
            auto rod_of = [&](const std::string& discretization)
            {
                std::ofstream(plain.path) << "<robot name='t'><link name='base'/><link name='rod'><hurdf><deformable>"
                    "<geometry length='0.4' radius='0.02'/>"
                    "<material youngs_modulus='1e6' poissons_ratio='0.5' density='1e3' damping='1e3'/>" << discretization
                    << "</deformable></hurdf></link>"
                    "<joint name='mount' type='fixed'><parent link='base'/><child link='rod'/></joint></robot>";
                return load_robot(plain.path.string()).linkage.rods.back().rod;
            };
            const Rod rod = rod_of("");
            require(rod.basis_type == BasisType::LegendrePolynomial && rod.dof() == 10 && rod.n_G == 5
                        && rod.active_strains == std::vector<int>({1, 1, 1, 1, 0, 0}), "default discretization");
            require(rod_of("<discretization method='gvs'><orders bend_y='4'/></discretization>").n_G == 9,
                    "quadrature points from the highest order");
            require(rod_of("<discretization basis='fem_linear' num_elements='2'/>").n_G_ele > 0, "nodal default");
            expect_throws([&] { rod_of("<discretization method='other'/>"); }, "must be gvs");
        }
        // Reference strain: a constant, or polynomial coefficients in X in [0,1].
        const LoadedRobot curved = file.load(
            "<rest_strain twist='0.5 0 2' bend_y='3' bend_z='0' stretch='1' shear_y='0' shear_z='0'/>");
        const Rod& curved_rod = curved.linkage.rods[static_cast<size_t>(curved.soft_link_rods.at("rod"))].rod;
        for (const double X : {0.0, 0.3, 1.0})
            require(curved_rod.rest_strain(X).isApprox((Vector6d() << 0.5 + 2.0 * X * X, 3, 0, 1, 0, 0).finished()),
                    "Polynomial rest_strain not evaluated as sum_k c_k X^k");
        expect_rejected(file, "<rest_strain twist='0 abc' bend_y='0' bend_z='0' stretch='1' shear_y='0' shear_z='0'/>",
                       "Invalid deformable reference strain");
        expect_rejected(file, "<rest_strain twist=' ' bend_y='0' bend_z='0' stretch='1' shear_y='0' shear_z='0'/>",
                       "Empty deformable reference strain");
        // Zanna order: 4 by default, 2 from <hurdf><zanna order="2"/>, built into the rod's joints.
        {
            const LoadedRobot z4 = file.load("");
            const LoadedRobot z2 = file.load("", "<hurdf><zanna order='2'/></hurdf>");
            require(z4.linkage.zanna_order == 4 && z2.linkage.zanna_order == 2, "Zanna order not applied");
            const int n = z4.linkage.dof();
            const VectorXd q = 0.5 * VectorXd::Random(n), zero = VectorXd::Zero(n);
            const Dynamics d4 = evaluate(z4.linkage, q, zero, zero, VectorXd()),
                           d2 = evaluate(z2.linkage, q, zero, zero, VectorXd());
            require((d4.ID - d2.ID).norm() > 1e-12 * d4.ID.norm(), "Zanna order 2 must change the rod's kinematics");
            expect_throws([&] { file.load("", "<hurdf><zanna order='3'/></hurdf>"); }, "Zanna order must be 2 or 4");
        }
        // Spacer disks: one more collision geometry each, on the collision point at its X.
        {
            const std::string disks = "<spacer_disks X='0 0.1 0.2 0.3 0.4' thickness='0.005' width='0.01'/>";
            const LoadedRobot with_disks = file.load(disks + "<collision points='5'/>");
            require(with_disks.spacer_disks.size() == 1 && with_disks.spacer_disks[0].X.size() == 5, "spacer disks not read");
            const auto& geometries = with_disks.collision.geometries;
            require(geometries.size() == 10, "5 rod cells + 5 disks expected");
            for (int i = 0; i < 5; ++i)
            {
                const auto* disk = dynamic_cast<const coal::Cylinder*>(geometries[5 + i].shape.get());
                require(disk && std::abs(disk->radius - 0.03) < 1e-12 && std::abs(2.0 * disk->halfLength - 0.005) < 1e-12,
                        "spacer disk shape");
                require(geometries[5 + i].cell == i && geometries[5 + i].frame == geometries[i].frame
                        && geometries[5 + i].parent_joint == geometries[i].parent_joint, "spacer disk on its collision point");
            }
            require(file.load(disks).collision.geometries.empty(), "spacer disks without <collision> are visual only");
            expect_rejected(file, "<spacer_disks X='0.15' thickness='0.005' width='0.01'/><collision points='5'/>",
                           "is not on a collision point");
            expect_rejected(file, "<collision points='disks'/>", "needs <spacer_disks>");

            // points="disks": the collision points are the disk centres, any spacing; the end cells run to the rod ends.
            const LoadedRobot uneven = file.load(
                "<spacer_disks X='0.03 0.1 0.18 0.3 0.37' thickness='0.005' width='0.01'/><collision points='disks'/>");
            const auto& up = uneven.collision.geometries;
            require(up.size() == 10, "5 rod cells + 5 disks expected (points=\"disks\")");
            const double Xd[5] = {0.03, 0.1, 0.18, 0.3, 0.37};
            double span = 0.0;
            for (int i = 0; i < 5; ++i)
            {
                require(std::abs(up[i].X - Xd[i] / 0.4) < 1e-12 && up[5 + i].cell == i
                        && up[5 + i].frame == up[i].frame && up[5 + i].parent_joint == up[i].parent_joint,
                        "points=\"disks\": rod cell and disk on each disk centre");
                const auto* cell = dynamic_cast<const coal::Cylinder*>(up[i].shape.get());
                require(cell != nullptr, "rod cell shape");
                span += 2.0 * cell->halfLength;
            }
            require(std::abs(span - 0.4) < 1e-12, "points=\"disks\": cells cover the rod end to end");
        }
        std::cout << "[ok] HURDF loader: soft manipulator, cable actuation, gravity, polynomial rest_strain, zanna order, spacer disks, validation\n";

        check_joint_types();
        check_model_joint_types();
        check_collision_mesh();
        check_world();
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "[FAIL] " << e.what() << '\n';
        return 1;
    }
}
