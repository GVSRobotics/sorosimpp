#pragma once

// Orbit camera. Pure math (Eigen-only, no glm) -- consumed by
// Viewer to build the view/projection uniforms handed to Shader.

#include "sorosimpp/math/types.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace sorosimpp
{
    class Camera
    {
    public:
        Vector3f target = Vector3f(0.0f, 0.0f, 0.2f);
        float distance  = 1.5f;
        float yaw       = -2.2f;   // radians, around world Z
        float pitch     = 0.45f;   // radians, elevation above the XY plane
        float fov_y      = 45.0f * static_cast<float>(M_PI) / 180.0f;
        float near_z     = 0.01f;
        float far_z      = 100.0f;

        // World is Z-up (matches Linkage::gravity_vector's usual (0,0,-g)).
        Vector3f eye() const
        {
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            const float cy = std::cos(yaw),   sy = std::sin(yaw);
            const Vector3f dir(cp * cy, cp * sy, sp);
            return target + distance * dir;
        }

        Matrix4f view() const { return look_at(eye(), target, Vector3f(0.0f, 0.0f, 1.0f)); }
        Matrix4f proj(float aspect) const { return perspective(fov_y, aspect, near_z, far_z); }

        // dx/dy in radians (already scaled by the caller from pixel deltas).
        void orbit(float dx, float dy)
        {
            yaw += dx;
            pitch = std::clamp(pitch + dy, -1.55f, 1.55f);
        }

        // dx/dy in the same units as distance (screen-space deltas pre-scaled
        // by the caller); moves the orbit target, not the eye directly.
        void pan(float dx, float dy)
        {
            const Vector3f fwd = (target - eye()).normalized();
            Vector3f right = fwd.cross(Vector3f(0.0f, 0.0f, 1.0f));
            if (right.squaredNorm() < 1e-10f) right = Vector3f(1.0f, 0.0f, 0.0f);
            right.normalize();
            const Vector3f up = right.cross(fwd).normalized();
            target += (-dx * right + dy * up);
        }

        void zoom(float notches) { distance = std::clamp(distance * std::pow(0.9f, notches), 0.02f, 100.0f); }

        static Matrix4f look_at(const Vector3f& eye_pos, const Vector3f& center, const Vector3f& up)
        {
            const Vector3f f = (center - eye_pos).normalized();
            const Vector3f s = f.cross(up).normalized();
            const Vector3f u = s.cross(f);

            Matrix4f m = Matrix4f::Identity();
            m(0, 0) = s.x(); m(0, 1) = s.y(); m(0, 2) = s.z();
            m(1, 0) = u.x(); m(1, 1) = u.y(); m(1, 2) = u.z();
            m(2, 0) = -f.x(); m(2, 1) = -f.y(); m(2, 2) = -f.z();
            m(0, 3) = -s.dot(eye_pos);
            m(1, 3) = -u.dot(eye_pos);
            m(2, 3) = f.dot(eye_pos);
            return m;
        }

        // Standard OpenGL (right-handed, [-1,1] clip-space Z) perspective.
        static Matrix4f perspective(float fov_yradians, float aspect, float z_near, float z_far)
        {
            const float t = std::tan(fov_yradians * 0.5f);
            Matrix4f m = Matrix4f::Zero();
            m(0, 0) = 1.0f / (aspect * t);
            m(1, 1) = 1.0f / t;
            m(2, 2) = -(z_far + z_near) / (z_far - z_near);
            m(2, 3) = -(2.0f * z_far * z_near) / (z_far - z_near);
            m(3, 2) = -1.0f;
            return m;
        }

        // Standard OpenGL (right-handed, [-1,1] clip-space Z) orthographic --
        // used for the directional-light shadow-map projection (Viewer's
        // compute_light_VP()), where a perspective projection wouldn't match a
        // light with parallel rays.
        static Matrix4f ortho(float l, float r, float b, float t, float z_near, float z_far)
        {
            Matrix4f m = Matrix4f::Identity();
            m(0, 0) = 2.0f / (r - l);
            m(1, 1) = 2.0f / (t - b);
            m(2, 2) = -2.0f / (z_far - z_near);
            m(0, 3) = -(r + l) / (r - l);
            m(1, 3) = -(t + b) / (t - b);
            m(2, 3) = -(z_far + z_near) / (z_far - z_near);
            return m;
        }
    };
}
