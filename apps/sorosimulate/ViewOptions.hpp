#pragma once

// View settings of the command line, and the moving camera of unattended recordings.

#include <array>
#include <vector>

#include "scenes/Scene.hpp"
#include "sorosimpp/viz/Viewer.hpp"

namespace sorosimpp
{
    // The scene's own view settings. The display toggles only when `toggles` (a newly shown scene).
    void apply_scene_view(Viewer& viewer, const Scene& scene, bool toggles);

    // The command line's view settings, over the scene's.
    void apply_view_settings(Viewer& viewer, const SceneArgs& args, const Scene& scene);

    // Frames the camera on the scene's q_view (or q), then shows q.
    void frame_scene(Viewer& viewer, const Scene& scene, const VectorXd& q);

    // "1,2,3" -> numbers; throws on anything else.
    std::vector<double> number_list(const std::string& text);

    // Camera motion and timed views, functions of simulated time only.
    //   orbit, cam_vel (with cam): constant yaw rate and target velocity.
    //   cam_path: keyframes; a cubic Hermite curve per channel (Catmull-Rom tangents, zero at the
    //     ends), held before the first and after the last key. Wins over orbit and cam_vel.
    //   collision_at: the collision view in a time window.
    class CameraMotion
    {
    public:
        explicit CameraMotion(const SceneArgs& args);
        void apply(Viewer& viewer, double t) const;

    private:
        std::vector<std::array<double, 8>> keys_; // t, target xyz, distance, yaw, pitch, fov
        std::vector<double> camera_, velocity_, collision_window_;
        double orbit_ = 0.0;
        bool moving_ = false;
    };
}
