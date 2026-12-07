#pragma once

// HURDF loader: builds a Linkage (and its collision model) from a hybrid URDF (a URDF
// whose soft links and other additions sit in <hurdf> elements), and reads world files
// that place one or more robots among fixed objects. Every element and attribute is in
// docs/hurdf_spec.md. SI units, angles in radians unless stated.

#include "sorosimpp/algorithms/kinematics/BodyFrame.hpp"
#include "sorosimpp/parsing/PackageMap.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/RoutedActuator.hpp"

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sorosimpp
{
    // A straight actuator (Linkage::straight_actuators) across a joint or on a soft link.
    struct HurdfStraightActuator
    {
        LineActuatorControl control = LineActuatorControl::Force;
        std::string name;
        std::string input;       // shared-input name ("" = its own input)
        std::string joint, link; // the joint it crosses, or its soft link; the other empty
        int rod = -1;            // the body (Linkage::rods)
        int index = -1;          // Index in Linkage::straight_actuators.
        int u = -1;              // its input index (-1: passive)
        int segment = 0;         // its <segment> in the actuator (one entry per segment, all on u)
        // Elasticity (Linkage::set_straight_actuator_elasticity): stiffness, and the rest length
        // given directly or as a prestrain of the assembled (q = 0) length.
        double stiffness = 0.0, rest_length = 0.0, prestrain = 0.0;
        bool passive = false;    // robot level: no input, force from the spring only
    };

    // One joint of the robot file.
    struct HurdfJoint
    {
        std::string name, parent, child, type;
        Eigen::Matrix4d offset = Eigen::Matrix4d::Identity();
        Eigen::Vector3d axis = Eigen::Vector3d::UnitX();
        bool movable = false;
        double lower = 0.0, upper = 0.0, damping = 0.0, restitution = 0.0; // restitution: at a limit
        JointControl control = JointControl::Passive;
        int rod = -1, q = -1, u = -1; // u: first input index (-1 when passive)
        // <hurdf><actuator type="straight"> routings, offsets in the URDF frames (name, input
        // and points; joint/link/rod/index/u of the HurdfStraightActuator entries are set when
        // assembled).
        std::vector<std::pair<HurdfStraightActuator, std::vector<RoutingPoint>>> straight_actuators;
    };

    // One <loop>.
    struct HurdfLoopClosure
    {
        std::string name, predecessor, successor; // the successor is constrained relative to the predecessor
        Eigen::Matrix4d predecessor_offset = Eigen::Matrix4d::Identity(), successor_offset = Eigen::Matrix4d::Identity();
        std::vector<int> free = std::vector<int>(6, 0); // Linkage::add_loop_closure active_strains
        int closure = -1; // Index in Linkage::loop_closures.
    };

    // One <point_wrench>.
    struct HurdfPointWrench
    {
        std::string name, link;
        Eigen::Matrix4d origin = Eigen::Matrix4d::Identity(); // in the link frame
        bool local = false;
        int index = -1; // Index in Linkage::point_wrenches (point_wrench_values block).
    };

    // One <visual> (or environment visual), parsed by the loader; meshes are
    // loaded later by load_hurdf_visuals (viz/HurdfVisuals.hpp).
    struct HurdfVisualSpec
    {
        enum class Kind { Mesh, Cylinder, Box, Sphere };
        std::string link;                                   // owning URDF link; empty = world-fixed
        Kind kind = Kind::Mesh;
        std::string mesh;                                   // filename URI (Kind::Mesh)
        Eigen::Vector3d scale = Eigen::Vector3d::Ones();
        double radius = 0.0, length = 0.0;                  // cylinder; sphere radius
        Eigen::Vector3d size = Eigen::Vector3d::Zero();     // box side lengths
        Eigen::Matrix4d origin = Eigen::Matrix4d::Identity(); // in the link frame (world frame if no link)
        std::array<double, 3> color{0.7, 0.7, 0.7};
        bool has_color = false;                              // the URDF gave <material><color rgba>
    };

    // Spacer disks on one soft link (<spacer_disks>): rigid rings around the rod.
    struct HurdfSpacerDisks
    {
        std::string link;
        int rod = -1;                           // the soft link's rod (Linkage::rods)
        std::vector<double> X;                  // disk centres along the rod [m]
        std::vector<double> outer_radius;        // r(X) + width [m]
        double thickness = 0.0, width = 0.0;    // [m]
        double length = 0.0;                    // the rod length L [m]
        std::array<double, 3> color{0.95, 0.95, 0.95};
    };

    // One robot's name maps into the Linkage it was assembled into.
    struct RobotInfo
    {
        std::string name;
        std::string path;                       // source file (resolves relative mesh URIs)
        std::string root;
        std::vector<HurdfJoint> joints;         // Topological order, independent of XML order.
        std::vector<HurdfLoopClosure> loop_closures; // Constraints, not tree edges.
        std::vector<HurdfPointWrench> point_wrenches;
        std::vector<HurdfStraightActuator> straight_actuators; // in file order per body
        // Nearest movable/elastic ancestor (or root) owning each link's frame.
        // Fixed joints have no rod of their own; soft links map to their base owner.
        std::map<std::string, int> link_rods;
        // Transform from that owner's tip to the original URDF link frame.
        std::map<std::string, Eigen::Matrix4d> link_offsets;
        std::map<std::string, int> soft_link_rods; // Elastic bodies, separate from their base frames.
        std::map<std::string, std::vector<int>> link_geometries; // collision geometries per link
        std::vector<HurdfVisualSpec> visuals;   // rigid-link visuals, in file order
        std::vector<HurdfSpacerDisks> spacer_disks; // per soft link with <spacer_disks>
        bool mesh_colors = false;                // HurdfOptions::mesh_colors
        int rod_begin = 0, rod_end = 0;           // this robot's rods: [rod_begin, rod_end)

        const HurdfJoint& joint(const std::string& name) const; // by name; throws if unknown
        int joint_rod(const std::string& name) const { return joint(name).rod; } // Linkage::rods index, -1 if fixed
        int rod(const std::string& link) const; // soft link: its elastic rod; else link_rods
        // The frame of a link (a soft link's is its base, X = 0), for pose, velocity and
        // Jacobian. Throws on an unknown link.
        BodyFrame frame(const Linkage& linkage, const std::string& link) const;
        // The section frame of a soft link at abscissa X (m, in [0, L]).
        BodyFrame frame(const Linkage& linkage, const std::string& link, double X) const;
    };

    // Move-only: owns the RoutedActuator objects the linkage's Rods point to
    // (RoutedActuation stores raw pointers). Keep it alive while the Linkage,
    // or anything copied from its Rods, is in use.
    struct LoadedRobot : RobotInfo
    {
        Linkage linkage;
        std::vector<std::unique_ptr<RoutedActuator>> actuators;
        CollisionModel collision; // the robot's <collision> shapes; pairs built
    };

    // How a robot file is loaded.
    struct HurdfOptions
    {
        Eigen::Matrix4d base_pose = Eigen::Matrix4d::Identity(); // pose of the root link
        bool floating_base = false;                  // root on a passive 6-dof free joint
        std::map<std::string, JointControl> control; // per-joint override of <hurdf control>
        Eigen::Vector3d gravity{0.0, 0.0, -9.81};
        bool collision = true;      // load the <collision> shapes
        bool self_collision = true;  // contacts between the robot's own links
        bool joint_limits = true;    // enforce the URDF <limit lower upper> of revolute/prismatic joints
        bool mesh_colors = false;    // viewer: draw a mesh without its own <material><color> in the file's colours
        std::vector<std::filesystem::path> package_dirs; // searched in order for package:// packages
    };

    // Loads one HURDF robot. Calls precompute_joints(). Core library, no mesh
    // dependency; mesh visuals: viz/HurdfVisuals.hpp.
    LoadedRobot load_robot(const std::string& path, const HurdfOptions& options = {});

    // True for a world file (<sdf> root), false for a robot file (<robot>); throws on
    // anything else.
    bool is_world_file(const std::string& path);

    // A world's <physics>: simulation settings for the app that steps it (the
    // loader only reads them). Unset fields keep the app's defaults.
    struct WorldPhysics
    {
        std::optional<double> timestep;
        std::optional<std::string> integrator;  // "imex" | "implicit" (contact-free worlds)
        std::optional<std::string> formulation; // "compliant" | "ncp" (contact)
        std::optional<std::string> solver;      // "icf" (compliant) | "admm" (ncp); set with formulation
        std::optional<double> margin;           // broadphase margin [m]
        std::optional<int> icf_iterations, admm_iterations, admm_anderson;
        std::optional<double> speculative_margin; // [m]
        std::optional<double> admm_tolerance, admm_restitution, admm_penetration_correction;
        std::optional<bool> admm_rolling_spinning; // the rolling/spinning resistance cone
        std::optional<bool> admm_warmstart_rho;
        bool contact = true;                    // false: no contact solve
    };

    // A world file, loaded: its robots in one Linkage, and one CollisionModel.
    struct LoadedWorld
    {
        std::string name, path;
        Linkage linkage;
        std::vector<std::unique_ptr<RoutedActuator>> actuators;
        CollisionModel collision;
        WorldPhysics physics;
        ContactParams contact;            // world <surface>, else the defaults
        std::vector<RobotInfo> robots;   // in file order
        std::map<std::string, std::vector<int>> environment_geometries;
        std::vector<HurdfVisualSpec> visuals; // environment visuals (world-fixed)

        const RobotInfo& robot(const std::string& name) const; // by name; throws if unknown
        // The geometries of "robot/link" (or "link" when only one robot has it), or of a
        // fixed model by name.
        const std::vector<int>& geometries(const std::string& name) const;
        // A link's frame (RobotInfo::frame).
        BodyFrame frame(const std::string& link) const;
        // The section frame of a soft link at abscissa X (m).
        BodyFrame frame(const std::string& link, double X) const;
    };

    // How a world file is loaded.
    struct WorldOptions
    {
        // Pose override for a robot (its root link) or a fixed model, by name.
        std::map<std::string, Eigen::Matrix4d> poses;
        // Joint control override, keyed "robot/joint" (wins over the world's <joint_control>).
        std::map<std::string, JointControl> control;
        std::vector<std::filesystem::path> package_dirs; // searched in order for package:// packages
    };

    // Loads a world file: its robots into one Linkage (precompute_joints()
    // called), the environment and every robot's collision shapes into one
    // CollisionModel (pairs built).
    LoadedWorld load_world(const std::string& path, const WorldOptions& options = {});

} // namespace sorosimpp
