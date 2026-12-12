#version 430

layout(location=0) in vec3 vPosition;
layout(location=1) in vec4 vColor;

out vec4 fColor;

layout(std140, binding = 0) uniform SceneUBO
{
    mat4 uPV;
    mat4 uLightSpaceMatrix;
    vec4 uViewPosition;
    vec4 uSkyColor_LightNum;
    vec4 uLightVector[4];
    vec4 uLightColor[4];
    vec4 uLightAttenuation[4];
};

uniform mat4 uModel;
uniform float uPointSize;

void main()
{
    gl_Position = uPV * uModel * vec4(vPosition, 1.0f);
    gl_PointSize = uPointSize;
    fColor = vColor;
}
