#version 460
#extension GL_GOOGLE_include_directive : enable

// The film of water on the windscreen (Windscreen::splash), drawn over the
// pane's grid after its tint and before the drops.
//
// The eye's ray crosses the glass, enters the film bent toward the glass's
// normal and leaves through the film's outer face bent by that face's slope:
// an even film shows the view as it is, a rippled one swims, and at its rim it
// shows a view from far off or, past the critical angle, the dark cabin. A
// sheet runs out over glass that is wet already, so it meets it at a far lower
// angle than a drop on dry glass does (kRim): its rim bends the view and is
// seldom black. What the bent ray sees is read from the finished picture, as
// the drops do (windscreen_drop.frag).
// Water full of air is white: it scatters the light from outside, and against
// a bright sky it is as bright as what it covers.
// From outside the glass there is no view to bend, and like the pane itself the
// film mirrors nothing: it lies clear in front of what it covers, white with air.
//
// The depth is read from Windscreen::film()'s grid through a cubic B-spline,
// so the slopes run smoothly from cell to cell.

#include "windscreen_common.glsl"
#include "windscreen_view.glsl"

// The same buffer as Water, as words: the film's cells lie after the drops.
layout(std430, set = 0, binding = 2) readonly buffer WaterWords {
    uint words[];
};

layout(location = 0) in vec2 vLocal;
layout(location = 0) out vec4 outColor;

const float kCell    = 4.0e-3;// Windscreen.cpp kFilmCell
const float kDeepest = 8.0e-3;// Windscreen::kFilmDeepest
const float kRim     = 0.45;  // rad: a sheet's contact angle on wet glass
const float kMilky   = 0.75e-3;// m of air in the water that scatter all but 1/e of the light

struct Film {
    float depth;// m
    vec2  slope;
    float air;  // metres of water times its share of air
};

Film filmAt(vec2 xy) {
    const ivec2 n = ivec2(int(wp.cells & 0xffffu), int(wp.cells >> 16u));
    const vec2  u = xy / kCell + 0.5 * vec2(n) - 0.5;
    const vec2  b = floor(u);
    const vec2  f = u - b;
    // cubic B-spline weights, and their slopes a cell
    vec2 w[4], d[4];
    w[0] = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
    w[1] = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0;
    w[2] = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0;
    w[3] = f * f * f / 6.0;
    d[0] = -0.5 * (1.0 - f) * (1.0 - f);
    d[1] = 1.5 * f * f - 2.0 * f;
    d[2] = -1.5 * f * f + f + 0.5;
    d[3] = 0.5 * f * f;
    Film r = Film(0.0, vec2(0.0), 0.0);
    for (int j = 0; j < 4; ++j) {
        const int y = clamp(int(b.y) + j - 1, 0, n.y - 1);
        for (int i = 0; i < 4; ++i) {
            const int   x    = clamp(int(b.x) + i - 1, 0, n.x - 1);
            const uint  word = words[wp.film + uint(y * n.x + x)];
            const float h    = float(word & 0xffffu) * (kDeepest / 65535.0);
            r.depth += w[i].x * w[j].y * h;
            r.slope += vec2(d[i].x * w[j].y, w[i].x * d[j].y) * h;
            r.air += w[i].x * w[j].y * h * float((word >> 16u) & 0xffu) * (1.0 / 255.0);
        }
    }
    r.slope /= kCell;
    return r;
}

vec3 readOut(Pane p, vec2 px, float lod) { return textureLod(backdrop, px * p.outSize.zw, lod).rgb; }

// The light outside, as a picture value, taken wide: what the upper part of the
// glass shows from the seat, the upper part of the picture from outside.
vec3 daylight(Pane p, bool inside) {
    vec3 sum = vec3(0.0);
    for (int k = 0; k < 3; ++k) {
        const float side = (float(k) - 1.0) * 0.27;
        vec2 at = vec2(0.5 + side, 0.12);
        if (inside) {
            const vec2 xy = vec2(side * p.shape.x, 0.20 * p.shape.z);
            const vec4 c  = paneClip(p, (p.model * vec4(xy, paneSurfaceZ(p, xy), 1.0)).xyz);
            at = clamp(c.xy / max(c.w, 1e-4) * 0.5 + 0.5, 0.0, 1.0);
        }
        sum += readOut(p, p.viewport.xy + at * p.viewport.zw, 6.0);
    }
    return sum / 3.0;
}

void main() {
    const Pane  p   = panes[wp.pane];
    const float sd  = paneOutline(p, vLocal);
    const float in_ = clamp(0.5 - sd / max(fwidth(sd), 1e-6), 0.0, 1.0);
    const vec2  gx  = dFdx(vLocal), gy = dFdy(vLocal);

    const vec3 zL     = paneNormalIn(p, vLocal);
    const mat3 m3     = mat3(p.model);
    const vec3 X      = normalize(m3 * vec3(zL.z, 0.0, -zL.x));
    const vec3 Y      = normalize(m3 * vec3(0.0, zL.z, -zL.y));
    const vec3 inward = normalize(transpose(mat3(p.invModel)) * zL);// toward the seat, also in a mirrored model
    const vec3 world  = (p.model * vec4(vLocal, paneSurfaceZ(p, vLocal), 1.0)).xyz;
    const vec3 v      = normalize(world - p.eye.xyz);
    const bool inside = dot(v, inward) < 0.0;// seen from the seat (else from outside: no view to bend)
    const vec3 vw     = refract(v, inside ? inward : -inward, 1.0 / kWater);

    const vec3 dark = mix(p.cabin.rgb, readOut(p, gl_FragCoord.xy, 5.0) * 0.5, 0.6);

    // Four rays a pixel, a little apart: the rims are thinner than one.
    const vec2 at[4] = vec2[4](vec2(-0.125, -0.375), vec2(0.375, -0.125), vec2(-0.375, 0.125), vec2(0.125, 0.375));
    vec3  colour = vec3(0.0);
    float cover = 0.0, white = 0.0;
    for (int k = 0; k < 4; ++k) {
        const Film  f   = filmAt(vLocal + at[k].x * gx + at[k].y * gy);
        const float wet = smoothstep(0.02e-3, 0.07e-3, f.depth);
        if (wet <= 0.0) continue;
        // The rim: water meets the glass at its contact angle, over less than a cell.
        const float steep = length(f.slope);
        const float rim   = tan(min(p.bend.z, kRim)) * exp(-f.depth / 0.05e-3);
        const vec2  s     = f.slope * (1.0 + (steep > 1e-5 ? rim * min(1.0, steep / 0.02) / steep : 0.0));
        const vec3  n     = normalize(-X * s.x - Y * s.y - inward);// the outer face's normal, outward
        const float air   = 1.0 - exp(-f.air / kMilky);
        vec3 seen;
        const vec3 d = inside ? refract(vw, -n, kWater) : v;
        if (dot(d, d) < 1e-6) {
            seen = dark;
        } else {
            const vec2  px   = lastSeen(p, gl_FragCoord.xy, pointsAt(p, world, d, gl_FragCoord.xy));
            const float cosT = clamp(dot(d, n), 0.0, 1.0);
            const float back = inside ? 0.0204 + 0.9796 * pow(1.0 - cosT, 5.0) : 0.0;
            // A lens this near is out of focus, the more the harder it bends; air blurs what is left.
            const float lod  = p.bend.w * clamp(steep / 0.05, 0.25, 1.0) + 2.5 * air;
            seen = mix(readOut(p, px, lod), dark, back);
        }
        colour += wet * seen;
        white += wet * air;
        cover += wet;
    }
    if (cover <= 0.0 || in_ <= 0.0) discard;
    colour /= cover;
    white /= cover;
    if (white > 0.004) {
        const vec3 behind = readOut(p, gl_FragCoord.xy, 5.0);
        vec3 lit = max(mix(daylight(p, inside), behind, 0.35) * 1.16 + 0.03, behind);
        lit = mix(vec3(dot(lit, vec3(0.2126, 0.7152, 0.0722))), lit, 0.4);
        colour = mix(colour, min(lit, vec3(1.0)), 0.72 * white);
    }
    outColor = vec4(colour * p.tint.rgb, 0.25 * cover * in_);
}
