#pragma once

// The viewer's GLSL programs.

#include <string>

namespace sorosimpp::viewer_detail
{
    // Bodies are lit by one directional light with a shadow map. flat_color: one color per draw
    // (uColor); otherwise a color per vertex.
    inline std::string body_vertex_shader(bool flat_color)
    {
        return std::string("#version 330 core\n")
            + (flat_color ? "" : "layout(location=2) in vec3 aColor;\nout vec3 vColor;\n")
            + R"GLSL(
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
uniform mat4 uMVP;
uniform mat4 uLightVP;
out vec3 vNormal;
out vec3 vWorldPos;
out vec4 vLightSpacePos;
void main() {
    vWorldPos = aPos;
    vNormal = aNormal;
    vLightSpacePos = uLightVP * vec4(aPos, 1.0);
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_ClipDistance[0] = aPos.z; // the floor-reflection pass keeps what is above z = 0
)GLSL" + (flat_color ? "" : "    vColor = aColor;\n") + "}\n";
    }

    inline std::string body_fragment_shader(bool flat_color)
    {
        return std::string("#version 330 core\n")
            + (flat_color ? "uniform vec3 uColor;\n#define BODY_COLOR uColor\n" : "in vec3 vColor;\n#define BODY_COLOR vColor\n")
            + R"GLSL(
in vec3 vNormal;
in vec3 vWorldPos;
in vec4 vLightSpacePos;
uniform vec3 uLightDir;
uniform vec3 uViewPos;
uniform float uAlpha;
uniform sampler2DShadow uShadowMap;
out vec4 FragColor;

// 1 = lit, 0 = in shadow: the average of 4 x 4 filtered depth comparisons one texel apart, which
// gives soft edges. Beyond the light's far plane everything is lit.
float shadowFactor() {
    vec3 proj = vLightSpacePos.xyz / vLightSpacePos.w * 0.5 + 0.5;
    if (proj.z > 1.0) return 1.0;
    float bias = 0.0008; // plus the slope-scaled polygon offset of the shadow pass
    float lit = 0.0;
    vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            lit += texture(uShadowMap, vec3(proj.xy + (vec2(i, j) - 1.5) * texel, proj.z - bias));
    return lit / 16.0;
}

void main() {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(-uLightDir);
    vec3 V = normalize(uViewPos - vWorldPos);
    vec3 H = normalize(L + V);
    float shadow = shadowFactor();
    float diff = max(dot(N, L), 0.0) * shadow;
    float spec = pow(max(dot(N, H), 0.0), 32.0) * shadow;
    FragColor = vec4(0.30 * BODY_COLOR + diff * BODY_COLOR + spec * vec3(0.3), uAlpha);
}
)GLSL";
    }

    inline const char* const LINE_VS = R"GLSL(
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main() { gl_Position = uMVP * vec4(aPos, 1.0); }
)GLSL";

    inline const char* const LINE_FS = R"GLSL(
#version 330 core
uniform vec3 uColor;
out vec4 FragColor;
void main() { FragColor = vec4(uColor, 1.0); }
)GLSL";

    // Shadow map: depth of the opaque bodies seen from the light.
    inline const char* const SHADOW_DEPTH_VS = R"GLSL(
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uLightVP;
void main() { gl_Position = uLightVP * vec4(aPos, 1.0); }
)GLSL";

    inline const char* const SHADOW_DEPTH_FS = R"GLSL(
#version 330 core
void main() { }
)GLSL";
}
