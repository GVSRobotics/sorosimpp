#include "sorosimpp/viz/Shader.hpp"

#include <glad/glad.h>

#include <stdexcept>
#include <vector>

using namespace std;

namespace sorosimpp
{
    namespace
    {
        unsigned int compile(unsigned int type, const string& src, const char* stage_name)
        {
            const unsigned int shader = glCreateShader(type);
            const char* src_ptr = src.c_str();
            glShaderSource(shader, 1, &src_ptr, nullptr);
            glCompileShader(shader);

            int ok = 0;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
            if (!ok)
            {
                int len = 0;
                glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
                vector<char> log(static_cast<size_t>(len) + 1, '\0');
                glGetShaderInfoLog(shader, len, nullptr, log.data());
                glDeleteShader(shader);
                throw runtime_error(string("Shader: ") + stage_name + " compile failed: " + log.data());
            }
            return shader;
        }
    }

    Shader::Shader(const string& vertex_src, const string& fragment_src)
    {
        const unsigned int vs = compile(GL_VERTEX_SHADER, vertex_src, "vertex");
        const unsigned int fs = compile(GL_FRAGMENT_SHADER, fragment_src, "fragment");

        program_ = glCreateProgram();
        glAttachShader(program_, vs);
        glAttachShader(program_, fs);
        glLinkProgram(program_);

        int ok = 0;
        glGetProgramiv(program_, GL_LINK_STATUS, &ok);
        if (!ok)
        {
            int len = 0;
            glGetProgramiv(program_, GL_INFO_LOG_LENGTH, &len);
            vector<char> log(static_cast<size_t>(len) + 1, '\0');
            glGetProgramInfoLog(program_, len, nullptr, log.data());
            glDeleteShader(vs);
            glDeleteShader(fs);
            glDeleteProgram(program_);
            program_ = 0;
            throw runtime_error(string("Shader: link failed: ") + log.data());
        }

        glDeleteShader(vs);
        glDeleteShader(fs);
    }

    void Shader::release()
    {
        if (program_ != 0)
        {
            glDeleteProgram(program_);
            program_ = 0;
        }
    }

    Shader::~Shader() { release(); }

    Shader::Shader(Shader&& other) noexcept : program_(other.program_) { other.program_ = 0; }

    Shader& Shader::operator=(Shader&& other) noexcept
    {
        if (this != &other)
        {
            release();
            program_ = other.program_;
            other.program_ = 0;
        }
        return *this;
    }

    void Shader::use() const { glUseProgram(program_); }

    void Shader::set_mat4(const char* name, const float* data16) const
    {
        const int loc = glGetUniformLocation(program_, name);
        glUniformMatrix4fv(loc, 1, GL_FALSE, data16);
    }

    void Shader::set_vec3(const char* name, float x, float y, float z) const
    {
        const int loc = glGetUniformLocation(program_, name);
        glUniform3f(loc, x, y, z);
    }

    void Shader::set_float(const char* name, float v) const
    {
        const int loc = glGetUniformLocation(program_, name);
        glUniform1f(loc, v);
    }

    void Shader::set_int(const char* name, int v) const
    {
        const int loc = glGetUniformLocation(program_, name);
        glUniform1i(loc, v);
    }
}
