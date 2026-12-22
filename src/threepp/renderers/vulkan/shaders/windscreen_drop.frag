#version 460
#extension GL_GOOGLE_include_directive : enable

// One drop on the windscreen, as the lens it is.
//
// A resting drop is a spherical cap meeting the glass at the contact angle.
// The eye's ray crosses the glass (its two flat faces only shift it), enters
// the water bent toward the glass's normal, and leaves through the drop's
// curved face bent away from that face's normal: near the middle hardly at
// all, toward the rim more and more, so the drop shows a small upside-down
// view of what lies out there (the sky at its bottom, the road at its top),
// and past the critical angle (48.6 degrees inside water) the face reflects
// the dark cabin instead: the dark rim real drops have.
//
// What lies out there is read from the finished picture (the backdrop, with
// mips, so a drop that shrinks a wide view reads it filtered). The bent ray
// is projected onto the screen; if that point is not seen THROUGH the glass
// (off the frame, on the roof lining, the dash or a mirror in front of the
// glass) the drop takes the last point that is, walking from its own pixel
// toward where the ray pointed: the edge of the view out in that direction.
//
// Under depth of field (the camera's aperture, setCameraExposure, and its
// focus) the drop is far inside the focus: a pixel's rays cross the glass
// spread over a disc nearly as wide as the aperture. Those that meet the drop
// carry what it bends them to, the rest the sharp picture behind it, so the
// drop is soft and seen through, as drops on a camera's front glass are.

#include "windscreen_common.glsl"

layout(set = 0, binding = 0) uniform sampler2D backdrop;
layout(set = 0, binding = 1) uniform sampler2D gbufDepth;// reverse-Z: 0 = far

layout(location = 0) in vec2 vUnit;
layout(location = 1) in vec3 vWorld;
layout(location = 2) flat in vec3 vT;
layout(location = 3) flat in vec3 vB;
layout(location = 4) flat in vec3 vN;
layout(location = 5) flat in vec2 vAxes;
layout(location = 6) flat in float vCover;
layout(location = 7) flat in float vPxRadius;
layout(location = 8) flat in vec4 vPupil;

layout(location = 0) out vec4 outColor;

const float kWater = 1.333;

// Is the screen point `px` (output pixels) a view out through this pane?
bool seenThroughGlass(Pane p, vec2 px) {
    if (any(lessThan(px, p.viewport.xy)) || any(greaterThanEqual(px, p.viewport.xy + p.viewport.zw)))
        return false;
    const vec2 ndc = (px - p.viewport.xy) / p.viewport.zw * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    // The eye's ray through the pixel (reverse-Z: 1 = near), into the pane's frame.
    const vec4 a  = p.invViewProj * vec4(ndc, 1.0, 1.0);
    const vec4 b  = p.invViewProj * vec4(ndc, 0.5, 1.0);
    const vec3 o  = (p.invModel * vec4(a.xyz / a.w, 1.0)).xyz;
    const vec3 dr = (p.invModel * vec4(b.xyz / b.w - a.xyz / a.w, 0.0)).xyz;
    if (abs(dr.z) < 1e-6) return false;
    // Two steps onto the curved glass: its tangent plane at the middle, then
    // the height it has where that landed.
    float t  = (0.0 - o.z) / dr.z;
    vec3  h  = o + dr * t;
    t        = (paneSurfaceZ(p, h.xy) - o.z) / dr.z;
    h        = o + dr * t;
    if (t <= 0.0 || paneOutline(p, h.xy) >= 0.0) return false;
    // Something in front of the glass there (a mirror, a bar of the cage)?
    const vec4  hc     = paneClip(p, (p.model * vec4(h, 1.0)).xyz);
    const float zGlass = hc.z / hc.w;
    const vec2  uvR    = (px - p.viewport.xy) / p.viewport.zw;
    const float zScene = textureLod(gbufDepth, uvR, 0.0).x;
    return zScene <= zGlass + 1e-5;
}

// One ray through the drop: from the eye into the water at `at` (a point of
// the footprint, in units of the contact radius, along T and B), out through
// the cap, and on to where it lands in the view out. Returns the screen
// point it reads (px) and how much of the cabin it carries instead (w: 1 for
// a path that comes back down onto the glass, the face's Fresnel share
// otherwise).
//
// The cap is the sphere of radius 1/sin(theta) whose centre lies
// cos(theta)/sin(theta) below the glass. The ray leaves where it meets the
// cap; past the critical angle the cap reflects it, and it crosses the bead
// to leave through the far side (out into the world) or comes back down onto
// the glass (into the cabin): the dark rim real drops have.
void dropRay(Pane p, vec2 at, vec3 vw, vec3 nOutGlass, out vec2 px, out float w) {
    const vec3  dl = vec3(dot(vw, vT), dot(vw, vB), dot(vw, nOutGlass));
    const float sT = max(sin(p.bend.z), 1e-3), cT = cos(p.bend.z);
    const float Rs = 1.0 / sT;
    const vec3  C  = vec3(0.0, 0.0, -cT / sT);
    const vec3  P  = vec3(at * min(1.0, 0.999 / max(length(at), 1e-6)), 0.0);
    vec3        o  = P - C;
    float       b  = dot(o, dl);
    const float t  = -b + sqrt(max(b * b - (dot(o, o) - Rs * Rs), 0.0));
    const vec3  H  = P + dl * t;
    vec3        n  = (H - C) / Rs;
    vec3        ol = refract(dl, -n, kWater);
    bool        tir = dot(ol, ol) < 1e-6;
    if (tir) {
        const vec3  r  = reflect(dl, n);
        const float tp = r.z < -1e-6 ? -H.z / r.z : 1e9;// back down onto the glass
        o              = H - C;
        b              = dot(o, r);
        const float t2 = max(-2.0 * b, 0.0);            // across the bead to the cap again
        if (t2 < tp) {
            n   = (H + r * t2 - C) / Rs;
            ol  = refract(r, -n, kWater);
            tir = dot(ol, ol) < 1e-6;
        }
    }
    const vec2 px0 = gl_FragCoord.xy;
    px             = px0;
    w              = 1.0;
    if (tir) return;
    const vec3 d    = vT * ol.x + vB * ol.y + nOutGlass * ol.z;// world
    const vec3 nOut = vT * n.x + vB * n.y + nOutGlass * n.z;
    // Where the bent ray points, on the screen.
    const vec4 c = paneClip(p, vWorld + d * 50.0);
    vec2       pxT;
    if (c.w > 1e-4) {
        pxT = p.viewport.xy + (c.xy / c.w * 0.5 + 0.5) * p.viewport.zw;
    } else {// behind the camera: far off the frame, in the direction it leans
        const vec4 c0  = paneClip(p, vWorld);
        const vec4 c1  = paneClip(p, vWorld + d * 0.01);
        const vec2 dir = c1.xy / max(c1.w, 1e-4) - c0.xy / c0.w;
        pxT = px0 + (dot(dir, dir) > 1e-12 ? normalize(dir) : vec2(0.0, -1.0)) * 4.0 * p.viewport.w;
    }
    px = pxT;
    if (!seenThroughGlass(p, pxT)) {
        // Not a view out (the roof lining, the dash, off the frame): the last
        // point that is, walking from the drop toward where the ray points.
        vec2 good = px0, bad = pxT;
        for (int k = 1; k <= 8; ++k) {
            const vec2 q = mix(px0, pxT, float(k) / 8.0);
            if (!seenThroughGlass(p, q)) {
                bad = q;
                break;
            }
            good = q;
        }
        for (int k = 0; k < 4; ++k) {
            const vec2 q = 0.5 * (good + bad);
            if (seenThroughGlass(p, q)) good = q;
            else bad = q;
        }
        px = good;
    }
    // The water/air face lets through all but its Fresnel share; that share
    // reflects back into the cabin.
    const float cosT = clamp(dot(d, nOut), 0.0, 1.0);
    w = 0.0204 + 0.9796 * pow(1.0 - cosT, 5.0);
}

vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 toPicture(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }

// The drop out of focus. The pixel's rays fill the ellipse vPupil maps the
// aperture to, about vUnit; the drop is the unit disc. The smaller of the two
// is what gets sampled (Vogel's spiral), so neither a drop far smaller than
// the aperture nor one far larger falls between the samples. A drop smaller
// than the aperture covers only its share of the pixel, and takes that share of
// the samples: their error is thinned as much as the drop is.
vec4 defocusedDrop(Pane p) {
    const mat2  m       = mat2(vPupil.xy, vPupil.zw);
    const float area    = max(abs(determinant(m)), 1e-6);// the ellipse's, in drops
    const int   rays    = clamp(int(ceil(48.0 / area)), 8, 48);
    const float spacing = 1.774 / sqrt(float(rays));// between neighbouring samples, in radii of the disc they fill
    const bool  byDrop  = area > 1.0;
    const mat2  mi      = inverse(m);
    const float scale   = sqrt(area);
    const float edge    = spacing * (byDrop ? 1.0 / scale : scale);

    const vec3 v         = normalize(vWorld - p.eye.xyz);
    const vec3 nOutGlass = -vN;
    const vec2 toRound   = vAxes / sqrt(vAxes.x * vAxes.y);
    const vec3 vw        = refract(v, vN, 1.0 / kWater);
    // The picture's mip whose texel is as wide as the samples land apart: a
    // cap bends by about (n - 1) sin(contact angle) a contact radius.
    const float apart = p.misc.x * (kWater - 1.0) * sin(p.bend.z) * spacing * (byDrop ? 1.0 : scale);
    const float lod   = clamp(log2(max(apart, 1.0)), 0.0, 5.0);

    vec3  acc = vec3(0.0);
    float sum = 0.0;
    for (int k = 0; k < rays; ++k) {
        const float ang = float(k) * 2.39996323;
        const vec2  s   = sqrt((float(k) + 0.5) / float(rays)) * vec2(cos(ang), sin(ang));
        const vec2  u   = byDrop ? s : vUnit + m * s;
        const float rho = byDrop ? length(mi * (s - vUnit)) : length(u);
        const float in_ = clamp((1.0 - rho) / edge + 0.5, 0.0, 1.0);
        if (in_ <= 0.0) continue;
        vec2  px;
        float w;
        dropRay(p, u * toRound, vw, nOutGlass, px, w);
        acc += in_ * toLinear(mix(textureLod(backdrop, px * p.outSize.zw, lod).rgb, p.cabin.rgb, w));
        sum += in_;
    }
    if (sum <= 0.0) return vec4(0.0);
    const float share = min(sum / float(rays) * (byDrop ? 1.0 / area : 1.0), 1.0);
    return vec4(toPicture(acc / sum) * p.tint.rgb, share);
}

void main() {
    const Pane  p    = panes[wp.pane];
    if (vPupil != vec4(0.0)) {
        outColor = defocusedDrop(p);
        if (outColor.a <= 0.0) discard;
        return;
    }
    const float grow = inversesqrt(max(vCover, 1e-6));
    const float rho  = length(vUnit) / grow;
    const float aa   = max(fwidth(rho), 1e-4);
    const float cov  = clamp((1.0 - rho) / aa + 0.5, 0.0, 1.0);
    // (No discard before the backdrop's filter footprint is taken below: the
    // derivatives need the whole quad.)

    const vec3 v         = normalize(vWorld - p.eye.xyz);
    const vec3 vw        = refract(v, vN, 1.0 / kWater);// into the water, through the glass
    const vec3 nOutGlass = -vN;
    const vec2 toRound   = vAxes / sqrt(vAxes.x * vAxes.y);// a stretched drop traced as the round one of its area
    const vec2 at        = (vUnit / grow) * toRound;
    // Drops a few pixels across or less show a wide view squeezed into each
    // pixel; a filtered read of it would take in the dark cabin round the
    // glass. They average eight rays through the drop instead, each reading
    // only a view out. A drop the size of the pixel takes the whole cap; a
    // larger one the pixel's own share of it.
    const float pxPerUnit = vPxRadius;// pixels across a contact radius (the same for the whole drop)
    vec3 colour;
    if (pxPerUnit < 6.0) {
        const float spread = clamp(1.0 / pxPerUnit, 0.0, 1.0);
        vec3        acc    = vec3(0.0);
        for (int k = 0; k < 8; ++k) {
            // Vogel's spiral over the pixel's share of the footprint
            const float r   = sqrt((float(k) + 0.5) / 8.0) * spread;
            const float ang = float(k) * 2.39996323;
            vec2  px;
            float w;
            dropRay(p, at + r * vec2(cos(ang), sin(ang)), vw, nOutGlass, px, w);
            const vec3 seen = textureLod(backdrop, px * p.outSize.zw, 2.0 + p.bend.w).rgb;
            acc += mix(seen, p.cabin.rgb, w);
        }
        colour = acc / 8.0;
    } else {
        vec2  px;
        float w;
        dropRay(p, at, vw, nOutGlass, px, w);
        // A drop shrinks a wide view: read the backdrop's mip that matches
        // how far apart neighbouring pixels' reads land (no coarser than a
        // 16-pixel box, past which it would take in the cabin round the
        // glass), plus the blur of a drop nearer than the focus.
        const vec2  gx   = dFdx(px), gy = dFdy(px);
        const float lod  = min(log2(max(max(length(gx), length(gy)), 1.0)), 4.0) + p.bend.w;
        const vec3  seen = textureLod(backdrop, px * p.outSize.zw, lod).rgb;
        colour = mix(seen, p.cabin.rgb, w);
    }
    if (cov <= 0.0) discard;
    outColor = vec4(colour * p.tint.rgb, cov * min(vCover, 1.0));
}
