#pragma once

// Internal: what the robot and world readers (HurdfRobot.cpp, HurdfWorld.cpp) share.
// Not part of the public API.

#include "sorosimpp/parsing/HurdfLoader.hpp"

#include <boost/property_tree/ptree.hpp>

#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sorosimpp::hurdf
{
    using boost::property_tree::ptree;

    // ---- Shared readers (HurdfShared.cpp) ----

    // Throws std::runtime_error(message) unless condition.
    void require(bool condition, const std::string& message);
    // An attribute or comment node of the XML tree.
    bool is_meta(const std::string& key);
    // Throws on a child element of `node` outside `names`.
    void only_children(const ptree& node, const std::set<std::string>& names, const std::string& where);
    // The <hurdf> element of a link, joint, collision shape or robot (checked against `names`).
    boost::optional<const ptree&> extension(const ptree& node, const std::set<std::string>& names,
                                            const std::string& where);
    ptree read_xml_file(const std::string& path);

    Vector3d vector3(const std::string& text);
    Matrix6d section_tensor(const std::string& text, const std::string& what);
    Matrix4d transform(const Vector3d& xyz, const Vector3d& rpy);
    Matrix4d origin(const ptree& element);
    double positive(const ptree& node, const std::string& key);
    void read_cross_section(const ptree& geometry, Link& link);
    ContactParams contact_params(const ptree& node, ContactParams params = {});
    JointControl joint_control(const std::string& text);
    std::optional<int> read_zanna_order(const ptree& node, const std::string& key);

    template <typename T>
    std::optional<T> optional(const ptree& node, const std::string& key)
    {
        if (const auto value = node.get_optional<T>(key)) return *value;
        return std::nullopt;
    }

    std::optional<HurdfVisualSpec> visual_spec(const ptree& visual, const std::string& link);
    void visual_specs(const ptree& element, const std::string& name, std::vector<HurdfVisualSpec>& out);

    // Where mesh and robot filenames are looked up.
    struct Paths
    {
        std::filesystem::path base;                     // the robot/world file's directory
        std::vector<std::filesystem::path> package_dirs; // package:// search list
    };
    std::filesystem::path resource(const std::string& what, const std::string& uri, const std::filesystem::path& base,
                                   const std::vector<std::filesystem::path>& package_dirs);
    ShapePtr collision_shape(const ptree& geometry, const Paths& paths, bool allow_plane);
    void disable_pair(CollisionModel& cm, const std::vector<int>& a, const std::vector<int>& b);

    // ---- One robot (HurdfRobot.cpp) ----

    // Assembles one robot's rods into `linkage` (no precompute_joints).
    void assemble_robot(const ptree& robot, const HurdfOptions& options, Linkage& linkage,
                       std::vector<std::unique_ptr<RoutedActuator>>& actuators, RobotInfo& result);
    // Closures and point wrenches name joints, so they follow precompute_joints.
    void finish_robot(const ptree& robot, Linkage& linkage, RobotInfo& result);
    // The robot's collision shapes and filters (pairs are built by the caller).
    void robot_collisions(const ptree& robot, const Paths& paths, const Linkage& linkage, bool self_collision,
                         const ContactParams& defaults, CollisionModel& cm, RobotInfo& result);
}
