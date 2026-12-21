#version 460
#extension GL_GOOGLE_include_directive : enable

// The windscreen's glass, drawn from its shape (the same grid Windscreen
// builds for GLRenderer): kPaneCols x kPaneRows quads, six vertices each,
// no vertex buffer.

#include "windscreen_common.glsl"

layout(location = 0) out vec2 vLocal;

void main() {
    const Pane p    = panes[wp.pane];
    const int  quad = gl_VertexIndex / 6;
    const int  k    = gl_VertexIndex % 6;
    // a b d / a d c, as Windscreen::rebuildGeometry
    const ivec2 corner[6] = ivec2[6](ivec2(0, 0), ivec2(1, 0), ivec2(1, 1),
                                     ivec2(0, 0), ivec2(1, 1), ivec2(0, 1));
    const int   i = quad % kPaneCols + corner[k].x;
    const int   j = quad / kPaneCols + corner[k].y;
    const float v = float(j) / float(kPaneRows);
    const float u = float(i) / float(kPaneCols);
    const float y = (v - 0.5) * p.shape.z;
    const float x = (2.0 * u - 1.0) * 0.5 * mix(p.shape.x, p.shape.y, v);
    vLocal        = vec2(x, y);
    const vec3 world = (p.model * vec4(x, y, paneSurfaceZ(p, vec2(x, y)), 1.0)).xyz;
    gl_Position = paneClip(p, world);
}
