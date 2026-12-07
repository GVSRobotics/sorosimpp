#pragma once

// A simulation scene for apps/sorosimulate: the model, its collision geometry, the initial state,
// the controller, the solver options and the visuals. Scenes are plain data.
//
// Every scene is loaded from a file the same way (load_scene): a world file, or a robot file on its
// own. A built-in scene (one file per scene in this folder, listed in registry.cpp) is a world of
// models/worlds and a builder that adds the controller and the initial state.

#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ModelsDir.hpp"
#include "sorosimpp/algorithms/integrators/TimeStepping.hpp"
#include "sorosimpp/parsing/HurdfLoader.hpp"
#include "sorosimpp/parsing/PackageMap.hpp"
#include "sorosimpp/robot/CollisionModel.hpp"
#include "sorosimpp/robot/Linkage.hpp"
#include "sorosimpp/robot/LinkageData.hpp"
#include "sorosimpp/viz/HurdfVisuals.hpp"
#include "sorosimpp/viz/VisualTypes.hpp" // VisualMeshInstance

namespace sorosimpp
{
    // Command-line settings: key -> value, a flag -> "".
    using SceneArgs = std::map<std::string, std::string>;

    inline bool arg_flag(const SceneArgs& a, const std::string& key) { return a.count(key) > 0; }
    inline std::string arg_text(const SceneArgs& a, const std::string& key, const std::string& fallback = {})
    {
        const auto it = a.find(key);
        return it == a.end() ? fallback : it->second;
    }
    // Throws when the value is not a number.
    double arg_num(const SceneArgs& a, const std::string& key, double fallback);

    // One input of the model, for the viewer's Control section.
    struct ControlInput
    {
        enum class Kind
        {
            Force,  // u(index) is given [N or N m]
            Length, // length-controlled cable: displacement command of input `index` [m]
            Motion  // motion-controlled joint: the command of q(index) [rad or m]
        };
        std::string name;
        Kind kind = Kind::Force;
        int index = -1;
        double lower = 0.0, upper = 0.0; // Motion: the joint's range (lower >= upper: none)
        bool angular = false;            // rad or N m, else m or N
    };

    struct Scene
    {
        std::string name;

        // Model. Not owned here: `owner` keeps whatever the builder allocated
        // (Linkage, Links, meshes, controller state) alive.
        const Linkage*        S  = nullptr;
        const CollisionModel* cm = nullptr; // nullptr: nothing to collide
        std::shared_ptr<void> owner;

        // Initial state (qd0 empty = at rest) and stepping.
        VectorXd q0, qd0;
        VectorXd q_view;                    // pose the viewer's camera first frames (empty: q0)
        Integrator integrator = Integrator::Imex; // models without inequality rows (algorithms/integrators/TimeStepping)
        double   dt = 1.0e-3;
        double   T  = 5.0;                  // run length of a headless run or a recording
        ImexStepOptions opt;
        bool formulation_fixed = false; // the world file names its contact formulation: kept on a scene switch
        double   junction_merge_tol = 1.0e-3; // ConstraintWorkspace::junction_merge_tol

        // Controller, all optional: inputs sets u (and prescribed qd). For the motion-controlled
        // dof, q_cmd (position-primary) or `known` (exact q and qdd).
        InputFunction       inputs;
        PositionCommandFunction q_cmd;
        ActuatorDisplacementFunction displacement_command;
        KnownTrajectoryFunction  known;
        bool has_controller() const { return inputs || q_cmd || displacement_command || known; }

        // What the panels call things: the inputs, a name per rod, and each coordinate's range
        // (joint limits; lower >= upper: none).
        std::vector<ControlInput> controls;
        std::function<void(Scene&)> describe_controls; // fills controls; called after the builder
        std::vector<std::string>  rod_names;
        VectorXd q_lower, q_upper;

        // Visuals (soft rods are drawn from their backbone). visual_owner keeps the meshes alive.
        std::vector<VisualMeshInstance> visual_meshes;
        std::shared_ptr<void> visual_owner;
        int  samples_per_rod = 20;
        bool start_paused   = false;
        // Viewer: the light's direction of travel (empty: from the camera), the ground floor
        // (models that can touch something only), contact-force arrows shown from the start, and
        // their length scale.
        std::optional<Vector3d> light_dir;
        // Presentation defaults; command-line view settings take precedence.
        struct ViewSettings
        {
            // target xyz, distance, yaw/pitch/fov in degrees (same as cam=).
            std::optional<std::array<float, 7>> camera;
            std::optional<std::array<float, 3>> floor_color;
            std::optional<bool> light_theme, world_axes;
            std::optional<float> reflection;
        } view;
        bool   floor             = true;
        bool   show_contacts      = false;
        double contact_arrow_scale = 1.0;
        // Link name -> rod (the viewer's collision_links=<prefix> picks rods by it).
        std::map<std::string, int> link_rods;

        // Optional scene diagnostics: monitor runs after every step, report prints at the end of a
        // headless run.
        std::function<void(LinkageData&)>                monitor;
        // True after a coordinate change: the velocity warm starts are invalidated.
        std::function<bool(double,LinkageData&)> rechart;
        std::function<void(std::ostream&, LinkageData&)> report;

        bool has_contact() const { return cm != nullptr && !cm->pairs.empty(); }
    };

    // A setting of a scene, for the help.
    struct SceneSetting
    {
        enum class Kind { Flag, Number, Text };
        std::string key;
        Kind kind = Kind::Number;
        std::string fallback, help;
    };

    struct SceneEntry
    {
        std::string name;        // command-line name
        std::string title;       // shown in the viewer
        std::string description;
        // visuals = false skips anything only the viewer needs (mesh files).
        std::function<std::unique_ptr<Scene>(const SceneArgs&, bool visuals)> build;
        std::vector<SceneSetting> settings = {};
        bool skip_meshes = false; // open without missing visual meshes
    };

    const std::vector<SceneEntry>& scene_registry();

    // The entry of a robot or world file (a scene without controller).
    SceneEntry file_scene(const std::string& path);

    // Thrown by load_scene when a package of packages.xml is missing. `required`: the model cannot
    // load without it; else only meshes are missing (the key "skip_meshes" loads without them).
    struct MissingPackage : std::runtime_error
    {
        RobotPackage package;
        bool required;
        MissingPackage(const RobotPackage& p, bool required)
            : std::runtime_error("robot package " + p.name + " is not installed"), package(p), required(required) {}
    };

    // ---- shared builder helpers (Scene.cpp) ----

    inline Matrix4d translated(double x, double y, double z)
    {
        Matrix4d g = Matrix4d::Identity();
        g(0, 3) = x; g(1, 3) = y; g(2, 3) = z;
        return g;
    }

    // The package list (models/robots/packages.xml) and where package:// URIs are searched:
    // models/robots, then the user asset cache.
    std::vector<RobotPackage> robot_packages();
    std::vector<std::filesystem::path> package_dirs();

    // A loaded scene file and its visual meshes.
    struct WorldModel
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        LoadedWorld  world;
        HurdfVisuals visuals;
    };

    // Loads a file into sc: the Linkage, the collision model (none without collision pairs, or
    // with <contact>false), the contact material and <physics> settings, the names shown in the
    // panels, and with `visuals` the visual meshes. Sets sc.owner; the builder adds its controller
    // and initial state. file: a .world file, or a robot file on its own; a bare name is
    // models/worlds/<name>.world. Settings read from args: world (another file instead),
    // skip_meshes, and for a robot file add_floor, floating, no_joint_limits, control.
    std::shared_ptr<WorldModel> load_scene(Scene& sc, const std::string& file, const SceneArgs& args, bool visuals,
                                          WorldOptions options = {});

    // Command-line overrides, applied after the scene's own defaults.
    void apply_overrides(Scene& sc, const SceneArgs& a);


} // namespace sorosimpp
