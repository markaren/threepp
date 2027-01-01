#version 460
#extension GL_GOOGLE_include_directive : enable

// DoF pass 6/7: a bright point's disc (vulkan/DofPass.hpp), as far as nothing
// nearer hides it.
//
// A pixel sees the point through one place on the lens alone: u below, from the
// point's place in its disc. Through that place a thing whose disc has radius c is
// seen from the pixel c * u away, towards the bright point behind the focus plane
// and away from it in front. So what hides the point is looked for there.
// What is in focus hides it in its own pixels, at full res (dof_combine).

layout(set = 0, binding = 1) uniform sampler2D tileTex;// dof_tile, bilinear
layout(set = 0, binding = 2) uniform sampler2D nearTex;// dof_setup's layers, level 0, bilinear
layout(set = 0, binding = 3) uniform sampler2D farTex;
layout(set = 0, binding = 4) uniform sampler2D nearThinTex;
layout(set = 0, binding = 5) uniform sampler2D farThinTex;

layout(location = 0) flat in vec4 disc;
layout(location = 1) flat in vec3 light;
layout(location = 0) out vec4 nearOut;
layout(location = 1) out vec4 farOut;

#include "dof_pc.glsl"
#include "dof_radius.glsl"

vec2 gPart;// the part of the images the picture fills: what is beyond its edge is as at the edge

// The share of a layer at p, and its radius there: behind the focus plane that of
// the nearer of two surfaces.
vec2 layerAt(bool near, vec2 p) {
    const vec2  uv = clamp(p, vec2(0.5), gPart - kEdge) / vec2(textureSize(nearTex, 0));
    const vec4  s  = near ? textureLod(nearTex, uv, 0.0) : textureLod(farTex, uv, 0.0);
    if (s.a <= 0.0) return vec2(0.0);
    if (near) return vec2(s.a, sqrt(dofRadii2(s, textureLod(nearThinTex, uv, 0.0)).x));
    const vec2 two = dofTwo2(s, textureLod(farThinTex, uv, 0.0), kLeastFar);
    return vec2(s.a, sqrt(min(two.x, two.y)));
}

// How much a thing of this layer hides along p + u * (its radius), looked for from
// radius c on. Only one in front of a bright point of radius `of` counts.
float hides(bool near, vec2 p, vec2 u, float c, float of) {
    vec2 s = layerAt(near, p + u * c);
    if (s.x <= 0.0) return 0.0;
    c = s.y;
    s = layerAt(near, p + u * c);
    if (s.x <= 0.0) return 0.0;
    const float there  = 1.0 - smoothstep(0.15, 0.4, abs(log2(s.y / c)));
    const float nearer = of <= 0.0 ? 1.0 : near ? smoothstep(1.1, 1.3, s.y / of) : 1.0 - smoothstep(0.75, 0.9, s.y / of);
    // Of a thing almost in focus the rest of its share hides as well (half a pixel
    // to 2 px of radius at full res: dofShare).
    return mix(1.0, s.x, smoothstep(1.0, 1.25, s.y)) * there * nearer;
}

void main() {
    const vec2  p = gl_FragCoord.xy;
    const float a = clamp(disc.z - distance(p, disc.xy) + 0.5, 0.0, 1.0);
    if (a <= 0.0) discard;
    gPart = vec2(float(pc.halfW), float(pc.halfH));
    const bool near  = disc.w > 0.5;
    const vec2 u     = (disc.xy - p) / disc.z;
    const vec4 radii = textureLod(tileTex, clamp(p / 8.0, vec2(0.5), ceil(gPart / 8.0) - 0.5) / vec2(textureSize(tileTex, 0)), 0.0);
    float hidden = 0.0;
    if (near) {
        if (radii.x > 1.1 * disc.z) hidden = hides(true, p, u, radii.x, disc.z);
    } else {
        if (radii.w < 0.9 * disc.z) {
            const float from = max(radii.w, 0.5);
            hidden = max(hides(false, p, u, from, disc.z), hides(false, p, u, sqrt(from * disc.z), disc.z));
        }
        if (radii.x > 0.0) {
            hidden = max(hidden, max(hides(true, p, -u, radii.x, 0.0), hides(true, p, -u, sqrt(radii.x * max(radii.z, 0.5)), 0.0)));
        }
    }
    const vec4 c = vec4(light * (a * (1.0 - hidden)), 0.0);
    nearOut = near ? c : vec4(0.0);
    farOut  = near ? vec4(0.0) : c;
}
