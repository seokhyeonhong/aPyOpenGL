#version 430
#define MAX_JOINT_NUM 150
uniform mat4 uLbsJoints[MAX_JOINT_NUM];

// --------------------------------------------
// input vertex data
// --------------------------------------------
layout(location=0) in vec3  vPosition;
layout(location=6) in ivec4 vLbsJointIDs1;
layout(location=7) in vec4  vLbsWeights1;
layout(location=8) in ivec4 vLbsJointIDs2;
layout(location=9) in vec4  vLbsWeights2;

// --------------------------------------------
// uniform & buffer data
// --------------------------------------------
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

layout(std430, binding = 1) readonly buffer InstanceBuffer
{
    mat4 bInstanceModel[];
};

uniform mat4 uModel;
uniform bool uIsSkinned;
uniform int  uInstanceNum;

mat4 GetJointMatrix(ivec4 ids, vec4 weights)
{
    mat4 m = mat4(0.0f);
    for (int i = 0; i < 4; ++i)
    {
        if (0 <= ids[i] && ids[i] < MAX_JOINT_NUM)
        {
            m += uLbsJoints[ids[i]] * weights[i];
        }
        else
        {
            break;
        }
    }
    return m;
}

void main()
{
    mat4 M;
    if (uIsSkinned)
    {
        // LBS
        M = GetJointMatrix(vLbsJointIDs1, vLbsWeights1) + GetJointMatrix(vLbsJointIDs2, vLbsWeights2);
    }
    else if (uInstanceNum == 1)
    {
        M = uModel;
    }
    else
    {
        M = bInstanceModel[gl_InstanceID];
    }
    gl_Position = uLightSpaceMatrix * M * vec4(vPosition, 1.0f);
}