#version 460
#extension GL_GOOGLE_include_directive : enable

// One drop on the windscreen: a quad on the glass round its footprint (an
// ellipse, stretched along its run while it runs). A drop smaller than a
// pixel is drawn as a pixel-sized quad whose coverage is scaled down by the
// area it lacks, so the rain's finest spray shows as faint dots instead of
// flickering in and out between pixel centres.
//
// Under depth of field the glass is far nearer than the focus: a pixel's rays
// cross it spread over a disc nearly as wide as the aperture. vPupil maps that
// disc into the drop's own units, and the quad grows by it.

#include "windscreen_common.glsl"

layout(location = 0) out vec2 vUnit;      // in units of the footprint's semi-axes: the rim at |vUnit| = 1
layout(location = 1) out vec3 vWorld;
layout(location = 2) flat out vec3 vT;    // world: along the run
layout(location = 3) flat out vec3 vB;    // world: across it
layout(location = 4) flat out vec3 vN;    // world: the glass's normal toward the seat
layout(location = 5) flat out vec2 vAxes; // the semi-axes, metres
layout(location = 6) flat out float vCover;// coverage scale for sub-pixel drops
layout(location = 7) flat out float vPxRadius;// the drop's (minor) radius on the screen, pixels
layout(location = 8) flat out vec4 vPupil;   // mat2, columns first: the aperture's unit disc -> vUnit; 0 = in focus

void main() {
    const Pane p    = panes[wp.pane];
    const uint d    = wp.first + uint(gl_InstanceIndex);
    const vec4 d0   = drops[2u * d];
    const vec4 d1   = drops[2u * d + 1u];
    const vec2 xy   = d0.xy;
    const float r   = d0.z;
    const float e   = max(d0.w, 1.0);
    const vec2 axes = vec2(r * e, r / sqrt(e));

    // The tangent frame at the drop, pane-local, then world.
    const vec3 nL = paneNormalIn(p, xy);
    vec3       tL = vec3(d1.xy, 0.0);
    tL            = normalize(tL - dot(tL, nL) * nL);
    const vec3 bL = cross(nL, tL);
    const mat3 m3 = mat3(p.model);
    vT = normalize(m3 * tL);
    vB = normalize(m3 * bL);
    vN = normalize(transpose(inverse(m3)) * nL);

    const vec3 centre = (p.model * vec4(xy, paneSurfaceZ(p, xy), 1.0)).xyz;

    // Never smaller than ~1.6 pixels across.
    const float dist = max(length(centre - p.eye.xyz), 1e-3);
    const float rPx  = axes.y * p.misc.x / dist;
    vPxRadius = rPx;
    // Where the rays from the aperture to the point in focus cross the glass:
    // a disc across the eye's ray, carried along it onto the glass.
    const float blur = p.misc.y * abs(1.0 - dist / max(p.misc.z, 1e-3));
    vPupil = vec4(0.0);
    vec2 reach = vec2(0.0);
    const bool soft = blur * p.misc.x / dist > 0.75;
    if (soft) {
        const vec3  v  = (centre - p.eye.xyz) / dist;
        const vec3  x  = normalize(cross(v, abs(v.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
        const vec3  y  = cross(x, v);
        const float vn = dot(v, vN);
        const float k  = 1.0 / (abs(vn) > 0.05 ? vn : 0.05);
        const vec3  gx = blur * (x - v * dot(x, vN) * k);
        const vec3  gy = blur * (y - v * dot(y, vN) * k);
        vPupil = vec4(dot(gx, vT) / axes.x, dot(gx, vB) / axes.y, dot(gy, vT) / axes.x, dot(gy, vB) / axes.y);
        reach  = vec2(length(vPupil.xz), length(vPupil.yw));
    }
    const float grow = soft ? 1.0 : max(1.0, 0.8 / max(rPx, 1e-4));
    vCover = 1.0 / (grow * grow);
    vAxes  = axes;

    const vec2 corner[6] = vec2[6](vec2(-1, -1), vec2(1, -1), vec2(1, 1),
                                   vec2(-1, -1), vec2(1, 1), vec2(-1, 1));
    const vec2 c = corner[gl_VertexIndex % 6] * 1.2 * (grow + reach);// a margin for the rim's antialiasing
    vUnit  = c;
    vWorld = centre + vT * (c.x * axes.x) + vB * (c.y * axes.y);
    gl_Position = paneClip(p, vWorld);
}
