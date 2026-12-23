// The windscreen's view out, for the shaders that bend it (windscreen_drop.frag,
// windscreen_film.frag): the finished picture, and which of its pixels show
// what lies beyond the glass.

layout(set = 0, binding = 0) uniform sampler2D backdrop;
layout(set = 0, binding = 1) uniform sampler2D gbufDepth;// reverse-Z: 0 = far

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

// Where a ray leaving the glass at `from` along `d` points, in output pixels.
vec2 pointsAt(Pane p, vec3 from, vec3 d, vec2 px0) {
    const vec4 c = paneClip(p, from + d * 50.0);
    if (c.w > 1e-4) return p.viewport.xy + (c.xy / c.w * 0.5 + 0.5) * p.viewport.zw;
    // Behind the camera: far off the frame, in the direction it leans.
    const vec4 c0  = paneClip(p, from);
    const vec4 c1  = paneClip(p, from + d * 0.01);
    const vec2 dir = c1.xy / max(c1.w, 1e-4) - c0.xy / c0.w;
    return px0 + (dot(dir, dir) > 1e-12 ? normalize(dir) : vec2(0.0, -1.0)) * 4.0 * p.viewport.w;
}

// pxT if it is a view out; else (the roof lining, the dash, off the frame) the
// last point that is, walking from the pixel toward where the ray points.
vec2 lastSeen(Pane p, vec2 px0, vec2 pxT) {
    if (seenThroughGlass(p, pxT)) return pxT;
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
    return good;
}
