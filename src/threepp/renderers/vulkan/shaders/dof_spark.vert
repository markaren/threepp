#version 460
#extension GL_GOOGLE_include_directive : enable

// DoF pass 6/7: a bright point's disc (dof_sparks.comp), a square round it.

#include "dof_pc.glsl"
#include "dof_sparks.glsl"
layout(set = 0, binding = 0, std430) readonly buffer Sparks {
    uint  vertexCount, count, firstVertex, firstInstance;
    uint  area[kSparkBins];
    Spark sparks[];
};

layout(location = 0) flat out vec4 disc; // centre, radius (half-res px), near
layout(location = 1) flat out vec3 light;// over the disc's area

void main() {
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    disc  = vec4(0.0);
    light = vec3(0.0);
    if (gl_InstanceIndex >= sparks.length()) return;
    const Spark s      = sparks[gl_InstanceIndex];
    const vec2  corner = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1)) * 2.0 - 1.0;
    const vec2  p      = s.pos + corner * (s.radius + 1.0);
    gl_Position = vec4(p / vec2(float(pc.halfW), float(pc.halfH)) * 2.0 - 1.0, 0.0, 1.0);
    disc  = vec4(s.pos, s.radius, s.near);
    light = s.light.rgb / (3.14159265 * s.radius * s.radius);
}
