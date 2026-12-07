#pragma once

// Minimal GLSL program wrapper for the live viewer. Requires an active GL
// context (created by Viewer's GLFW window, glad already loaded) before
// construction.

#include <string>

namespace sorosimpp
{
    class Shader
    {
    public:
        Shader() = default;
        Shader(const std::string& vertex_src, const std::string& fragment_src);
        ~Shader();

        Shader(const Shader&) = delete;
        Shader& operator=(const Shader&) = delete;
        Shader(Shader&& other) noexcept;
        Shader& operator=(Shader&& other) noexcept;

        void use() const;

        // data16: 4x4 matrix, column-major (GL convention -- Eigen::Matrix4f
        // is column-major by default, so callers pass m.data() directly).
        void set_mat4(const char* name, const float* data16) const;
        void set_vec3(const char* name, float x, float y, float z) const;
        void set_float(const char* name, float v) const;
        void set_int(const char* name, int v) const;

    private:
        unsigned int program_ = 0;

        void release();
    };
}
