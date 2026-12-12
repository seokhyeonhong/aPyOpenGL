#version 430

in vec4 fColor;
out vec4 FragColor;

uniform vec4 uColorTint;
uniform bool uRoundPoints;

void main()
{
    vec4 col = fColor * uColorTint;
    if (uRoundPoints)
    {
        float d = length(gl_PointCoord - vec2(0.5f));
        if (d > 0.5f)
        {
            discard;
        }
        col.a *= 1.0f - smoothstep(0.35f, 0.5f, d);
    }
    FragColor = col;
}
