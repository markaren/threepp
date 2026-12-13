
// The shapes of the interface (threepp/ui), one function for every primitive.
// Both renderers compile this file: GLUiPass.cpp, and ui.frag by including it.
// DrawList::rasterize says the same in C++; change them together.
//
// The includer defines, before this file:
//   UI_GLYPH(ivec2 texel)  the glyph atlas's coverage there
//   UI_IMAGE(vec2 uv)      the command's picture, display-referred, straight alpha

const float UI_PI = 3.14159265359;

// Distance to a rounded box about the origin, y down; r clockwise from the top left.
float uiRoundedBox(vec2 p, vec2 halfSize, vec4 r) {
    float rad = p.x < 0.0 ? (p.y < 0.0 ? r.x : r.w) : (p.y < 0.0 ? r.y : r.z);
    vec2 q = abs(p) - halfSize + rad;
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2(0.0))) - rad;
}

vec2 uiErf(vec2 x) {
    vec2 s = sign(x), a = abs(x);
    vec2 y = 1.0 + (0.278393 + (0.230389 + 0.078108 * (a * a)) * a) * a;
    y *= y;
    return s - s / (y * y);
}

// A rounded box under a Gaussian blur: exact across x, four samples along y
// (Evan Wallace, "Fast Rounded Rectangle Shadows").
float uiBlurredBox(vec2 p, vec2 halfSize, float sigma, float corner) {
    float low = p.y - halfSize.y, high = p.y + halfSize.y;
    float start = clamp(-3.0 * sigma, low, high), end = clamp(3.0 * sigma, low, high);
    float stride = (end - start) / 4.0;
    float y = start + stride * 0.5;
    float value = 0.0;
    for (int i = 0; i < 4; ++i) {
        float delta = min(halfSize.y - corner - abs(p.y - y), 0.0);
        float curved = halfSize.x - corner + sqrt(max(0.0, corner * corner - delta * delta));
        vec2 e = uiErf((p.x + vec2(curved, -curved)) * (sqrt(0.5) / sigma));
        value += 0.5 * (e.x - e.y) * exp(-(y * y) / (2.0 * sigma * sigma)) / (sqrt(2.0 * UI_PI) * sigma) * stride;
        y += stride;
    }
    return value;
}

// How far outside the line from a to b, with the inside at its right (y down).
float uiBeyond(vec2 p, vec2 a, vec2 b) {
    vec2 e = b - a;
    return dot(p - a, vec2(e.y, -e.x)) / max(length(e), 1.0e-6);
}

vec4 uiOver(vec4 top, vec4 under) {
    return top + under * (1.0 - top.a);
}

// `p` is the pixel's centre; colours in and out are premultiplied.
vec4 uiShade(vec2 p, vec4 rect, vec4 clip, vec4 radii, vec4 uv, vec4 params, vec4 fill, vec4 fill2, vec4 border) {

    int kind = int(params.x + 0.5);
    vec2 halfSize = rect.zw * 0.5;
    vec2 q = p - rect.xy - halfSize;
    vec4 c = vec4(0.0);

    if (kind == 0) {// box
        float d = uiRoundedBox(q, halfSize, radii);
        c = mix(fill, fill2, clamp(dot(q, uv.xy) + 0.5, 0.0, 1.0));
        if (params.y > 0.0) c = uiOver(border * clamp(0.5 + d + params.y, 0.0, 1.0), c);
        c *= clamp(0.5 - d, 0.0, 1.0);

    } else if (kind == 1) {// shadow
        float sigma = params.z * 0.5;
        float corner = min(max(max(radii.x, radii.y), max(radii.z, radii.w)), min(halfSize.x, halfSize.y));
        float cover = sigma > 0.01 ? uiBlurredBox(q, halfSize, sigma, corner) : clamp(0.5 - uiRoundedBox(q, halfSize, radii), 0.0, 1.0);
        vec2 holeHalf = (uv.zw - uv.xy) * 0.5;
        float hole = clamp(0.5 - uiRoundedBox(p - uv.xy - holeHalf, holeHalf, max(radii - params.y, vec4(0.0))), 0.0, 1.0);
        c = fill * (cover * (1.0 - hole));

    } else if (kind == 2) {// glyph
        vec2 t = floor(p - rect.xy);
        if (t.x >= 0.0 && t.y >= 0.0 && t.x < rect.z && t.y < rect.w) c = fill * UI_GLYPH(ivec2(uv.xy + t + 0.5));

    } else if (kind == 3) {// image
        vec4 s = UI_IMAGE(mix(uv.xy, uv.zw, q / rect.zw + 0.5));
        c = vec4(s.rgb * s.a, s.a) * vec4(fill.rgb, fill.a) * clamp(0.5 - uiRoundedBox(q, halfSize, radii), 0.0, 1.0);

    } else if (kind == 4) {// line
        vec2 b = uv.zw - uv.xy, a = p - uv.xy;
        float len2 = dot(b, b);
        float t = len2 > 0.0 ? clamp(dot(a, b) / len2, 0.0, 1.0) : 0.0;
        float w = max(radii.x, 1.0);
        c = fill * (clamp(0.5 + w * 0.5 - length(a - b * t), 0.0, 1.0) * min(radii.x, 1.0));

    } else if (kind == 5) {// arc
        float r = length(q);
        float ring = abs(r - halfSize.x + radii.x * 0.5) - radii.x * 0.5;
        float halfAngle = (uv.y - uv.x) * 0.5, mid = uv.x + halfAngle;
        vec2 m = vec2(cos(mid), sin(mid));
        float d = ring;
        if (halfAngle < UI_PI) d = max(ring, (abs(atan(q.y * m.x - q.x * m.y, dot(q, m))) - halfAngle) * r);
        c = fill * clamp(0.5 - d, 0.0, 1.0);

    } else if (kind == 7) {// triangle
        float d = max(uiBeyond(p, uv.xy, uv.zw), max(uiBeyond(p, uv.zw, radii.xy), uiBeyond(p, radii.xy, uv.xy)));
        c = fill * clamp(0.5 - d, 0.0, 1.0);

    } else {// area
        if (p.x >= rect.x && p.x < rect.x + rect.z && p.y <= rect.y + rect.w) {
            float slope = (uv.y - uv.x) / rect.z;
            float top = uv.x + slope * (p.x - rect.x);
            c = mix(fill, fill2, clamp((p.y - uv.z) / (uv.w - uv.z), 0.0, 1.0)) * clamp(0.5 + (p.y - top) / sqrt(1.0 + slope * slope), 0.0, 1.0);
        }
    }

    vec2 clipHalf = (clip.zw - clip.xy) * 0.5;
    return c * clamp(0.5 - uiRoundedBox(p - clip.xy - clipHalf, clipHalf, vec4(params.w)), 0.0, 1.0);
}

// The quad a primitive covers, with room for soft edges; `corner` in 0..1.
vec2 uiCorner(vec2 corner, vec4 rect, vec4 clip, vec4 params) {
    float pad = int(params.x + 0.5) == 1 ? 1.5 * params.z + 1.0 : 1.0;
    vec2 low = max(rect.xy - pad, clip.xy), high = min(rect.xy + rect.zw + pad, clip.zw);
    return mix(low, max(low, high), corner);
}

vec4 uiUnpack(uint c) {
    vec4 v = vec4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u), float(c >> 24)) / 255.0;
    return vec4(v.rgb * v.a, v.a);
}
