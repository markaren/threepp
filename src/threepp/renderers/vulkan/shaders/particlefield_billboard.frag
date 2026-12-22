#version 460
#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_scalar_block_layout  : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_buffer_reference : require

// ParticleField BILLBOARD fragment stage — the soft procedural sprite.
//
// NO TEXTURE ASSET IS REQUIRED and none is loaded by default: the sprite is a
// radial falloff evaluated here, so a field of embers or rain needs nothing on
// disk and a demo that ships in this repo carries no new binary. When
// BillboardRepr::texture IS set, the renderer binds it at set 0 and it
// MODULATES this shape (rgb tint x alpha coverage); the untextured case binds
// the 1x1 white default the legacy billboard path already owns, so the sampler
// is always valid and the multiply is an exact no-op.
//
// The falloff is two terms rather than one: a wide skirt that gives the sprite
// its glow, plus a tight core that keeps it from reading as a soft blob at
// small sizes. `softness` slides between the two. That shape is the difference
// between an EMBER and an ORB — a single smoothstep over the radius, drawn at
// 30 px, is exactly the "large regular blob" this phase set out to replace.
//
// VALUE DOMAIN: LINEAR radiance, always. Two builds of this file run. The
// BB_HDR_LAYER variant draws every field into BillboardHdrLayer's two targets
// (see below), whose sums are tone-mapped once, later. The plain build is the
// GLOW leg (BillboardGlowPass), whose target feeds a bright pass and a 13-tap
// downsample, both defined on linear radiance.

layout(set = 0, binding = 0) uniform sampler2D tex;

layout(location = 0) in vec2  vLocal;// [-1,1]^2 parametric square
layout(location = 1) in vec4  vColor;// rgb = linear HDR radiance, a = alive
layout(location = 2) in vec2  vSoft; // x = softness, y = core-term weight
// (Locations 3 and 4 carried the display transform until the sprites moved to
// the billboard HDR layer; nothing writes them now.)
// F5: > 0 draws an ANNULUS of this fractional width instead of the disc — the
// splash ring. Flat, so the branch is uniform over every fragment of the quad.
layout(location = 5) flat in float vRing;
// 4c: bit0 = composite premultiplied alpha-OVER instead of additive. Uniform
// over the draw (the pipeline's blend state is chosen to match), so the branch
// costs one compare.
layout(location = 6) flat in uint  vMode;
// 4c: the sprite's coverage scale — field opacity times fog transmittance and
// every other dimming factor, which in this mode make the sprite TRANSPARENT
// rather than dark. 1.0 in additive mode.
layout(location = 7) flat in float vCover;
// 4c: per-particle rotation of the texture lookup, as (cos, sin).
layout(location = 8) flat in vec2  vRot;
// BillboardRepr::softDistance: 1 / softDistance (0 = off), and this fragment's
// view depth in metres. See softFade().
layout(location = 9)  flat in float vSoftInv;
layout(location = 10) in float      vViewDepth;
layout(location = 11) flat in vec4 vSpray;   // x column, y and z the two rows (texture units), w the mix between them
layout(location = 12) flat in vec2 vSpraySun;// toward the sun across the picture, in half widths
const uint kModeAlphaOver = 1u;
const uint kModeSpray     = 2u;

layout(push_constant, scalar) uniform Pc {
    mat4     proj;
    vec4     mv[3];
    uint64_t paramsAddr;
    uint64_t viewAddr;
} pc;

layout(location = 0) out vec4 outColor;
#ifdef BB_HDR_LAYER
// The billboard HDR layer (BillboardHdrLayer.hpp). This variant draws into two
// rgba16f targets, LINEAR radiance pre-exposed like the scene:
//   location 0, the alpha-over sprites: premultiplied radiance + coverage,
//               blended (ONE, ONE_MINUS_SRC_ALPHA);
//   location 1, the additive sprites' radiance, blended (ONE, ONE); an
//               alpha-over sprite writes only its coverage here, which the
//               pipeline blends (ZERO, ONE_MINUS_SRC_ALPHA) so it dims the
//               additive light already behind it.
// A composite in the overlay pass tone-maps each layer ONCE, so a hundred
// overlapping sprites roll off through the curve instead of adding a hundred
// tone-mapped values and clipping at 1.0.
layout(location = 1) out vec4 outAdd;

// The frame's pre-exposure (BbView record, vulkan::kBbViewPreExposureOffset).
// The layer is stored PRE-EXPOSED, like sceneHdr: under a physical-units sun a
// lit sprite's raw radiance is ~1e5, past fp16's 65504, and the sum of many
// would be inf. Every composite reads the layer in this scale.
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer BbPreExposure { float v; };
const uint64_t kBbViewPreExposureOffset = 260ul;
float preExposure() { return BbPreExposure(pc.viewAddr + kBbViewPreExposureOffset).v; }
// One sprite never writes past fp16's range on its own; a sum can still
// saturate, which every composite treats as "very bright", never as inf.
vec3 layerValue(vec3 v) { return min(v * preExposure(), vec3(60000.0)); }
#endif

// ── Soft particles (BillboardRepr::softDistance) ────────────────────────────
// The tail of the BbView record, at vulkan::kBbViewSoftOffset: this view's
// linear scene depth, written by particlefield_soft_depth.comp from the depth
// these quads are tested against. A zero address means the view has none this
// frame (the field asked, the view could not provide), and the sprite keeps
// its hard edge.
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer BbSoft {
    uint64_t addr;  // row-major floats, positive view-depth metres
    uint     width;
    uint     height;
    float    scale; // fragment pixel -> buffer pixel (2 on the half-extent glow target)
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer SoftDepth { float v[]; };
const uint64_t kBbViewSoftOffset = 240ul;

// The coverage factor: 0 where the sprite meets the scene behind it, 1 from
// softDistance in front of it on. smoothstep rather than a linear ramp because
// the eye finds the KINK at the top of a linear ramp on a big flat sprite — a
// faint second line, parallel to the one this removes. 1.0 exactly once the
// gap is a full softDistance, and a multiply by 1.0 is exact, so a sprite with
// nothing near it renders the bits it did with the knob off.
float softFade() {
    BbSoft s = BbSoft(pc.viewAddr + kBbViewSoftOffset);// a reference cannot be `const`
    if (s.addr == 0ul) return 1.0;
    const ivec2 lim = ivec2(int(s.width) - 1, int(s.height) - 1);
    const ivec2 p   = clamp(ivec2(gl_FragCoord.xy * s.scale), ivec2(0), lim);
    const float scene = SoftDepth(s.addr).v[uint(p.y) * s.width + uint(p.x)];
    const float k = clamp((scene - vViewDepth) * vSoftInv, 0.0, 1.0);
    return k * k * (3.0 - 2.0 * k);
}

// A spray's picture (ParticleField::sprayAtlas) at p, in the parcel's radii, between the two rows its water lies
// between: x the mist's thickness, 1 in the mean, y the share its drops and sheets cover. `across` and `along` are the
// footprint it is averaged over, in the same units.
vec2 sprayWater(vec2 p, vec2 across, vec2 along) {
    const vec2 uv = clamp(p * 0.5 + 0.5, 0.004, 0.996) * 0.125, gx = across * 0.0625, gy = along * 0.0625;
    const vec2 a = textureGrad(tex, vec2(vSpray.x, vSpray.y) + uv, gx, gy).ra, b = textureGrad(tex, vec2(vSpray.x, vSpray.z) + uv, gx, gy).ra;
    return mix(a, b, vSpray.w) * vec2(4.0, 1.0);
}
vec2 sprayTurn(vec2 p) { return vec2(vRot.x * p.x - vRot.y * p.y, vRot.y * p.x + vRot.x * p.y); }

void main() {
    const bool alphaOver = (vMode & kModeAlphaOver) != 0u;
    if ((vMode & kModeSpray) != 0u) {
        // The shutter is open while the parcel goes 2 s of its own radii along the quad's long axis. A point of the
        // frame sees the part of the picture that passes over it in that time, from t0 to t1, and nothing for the rest:
        // the mean along a line of it, which is the sampler's own anisotropic footprint. So a drop is a streak and a
        // sheet a smear, as in any film of water.
        const vec2  at  = vec2(vLocal.x, vLocal.y / vRing);
        const float s   = 1.0 / vRing - 1.0;
        const float t0  = s > 1e-3 ? max((at.y - 1.0) / s, -1.0) : -1.0, t1 = s > 1e-3 ? min((at.y + 1.0) / s, 1.0) : 1.0;
        const float seen = 0.5 * (t1 - t0);
        // (at most six footprints side by side along it, three where the water is too thick to tell its drops apart: a
        // longer streak is a little softer across)
        const float way = 2.0 * seen * s;
        const float px  = max(max(max(abs(dFdx(at.x)) + abs(dFdy(at.x)), 1e-5), 0.7 * (abs(dFdx(at.y)) + abs(dFdy(at.y)))),
                              way / mix(6.0, 3.0, smoothstep(0.1, 0.5, vSoft.y)));
        if (!(seen > 0.0)) discard;
        const vec2  q   = sprayTurn(vec2(at.x, at.y - 0.5 * (t0 + t1) * s));
        const vec2  gx  = sprayTurn(vec2(px, 0.0)), gy = sprayTurn(vec2(0.0, max(px, way)));
        const vec2  w   = sprayWater(q, gx, gy) * seen;
        const float big = min(vSoft.x, 1.0), tau = vSoft.y;// heavy drops or mist; its water over its disc
        // What hides the scene behind: the mist by its thickness, the drops where they are.
        float cv = 1.0 - (1.0 - w.y * mix(0.85, 0.95, big)) * exp(-tau * w.x * mix(0.22, 0.10, big));
        // A few pixels wide it has no picture, only what it hides in the mean: a soft dot, or the streak of one. (The
        // picture's smallest copies run into their neighbours', and each was a little empty frame.)
        const float tiny = smoothstep(0.14, 0.30, max(abs(dFdx(vLocal.x)) + abs(dFdy(vLocal.x)), 1e-5));
        if (tiny > 0.0) {
            const float e = max(1.0 - dot(vLocal, vLocal), 0.0);
            cv = mix(cv, (1.0 - exp(-1.3 * tau)) * vRing * min(2.0 * e * e, 1.0), tiny);
        }
        cv *= vCover;
        if (vSoftInv > 0.0) cv *= softFade();
        if (!(cv > 1.0 / 1024.0)) discard;
        // The parcel's own shade: what of it stands between this point and the sun. (From a copy of the picture as coarse
        // as the pixels are: a finer one gave a parcel a few pixels wide a texel here and a texel there, a grain on it.)
        const float lod = clamp(log2(128.0 * px), 2.0, 8.0), rim = max(0.03, exp2(ceil(lod)) / 512.0);
        const vec2  l   = textureLod(tex, vec2(vSpray.x, vSpray.y) + clamp((q + vSpraySun) * 0.5 + 0.5, rim, 1.0 - rim) * 0.125, lod).ra * vec2(4.0, 1.0);
        const vec3  col = vColor.rgb * mix(1.0, exp(-0.5 * tau * l.x - 0.7 * l.y), mix(0.40, 0.60, big) * (1.0 - 0.72 * max(vSoft.x - 1.0, 0.0)));
#ifdef BB_HDR_LAYER
        outColor = vec4(layerValue(col) * cv, cv);
        outAdd   = vec4(0.0, 0.0, 0.0, cv);
#else
        outColor = vec4(col * cv, cv);
#endif
        return;
    }
    const float r = length(vLocal);
    // Outside the inscribed disc there is nothing to add. Discarding rather
    // than adding zero matters at 300k: this content is fill-bound, and the
    // corners of a quad are 21% of its area.
    //
    // 4c: a TEXTURED sprite is the exception — its alpha lives in the whole
    // square and a spray puff is not a disc, so the alpha-over path keeps the
    // corners and lets the texture decide what is covered.
    if ((r >= 1.0 && !alphaOver) || vColor.a <= 0.0) discard;

    const float t = 1.0 - r;
    // Skirt vs core. The exponent runs 4 (hard, a spark) to 1.2 (soft, a glow)
    // with softness, and the core term is what survives when the sprite is only
    // a few pixels across.
    const float skirt = pow(t, mix(4.0, 1.2, vSoft.x));
    const float core  = pow(t, 9.0);
    float a = skirt + vSoft.y * core;

    // ── F5: the splash ANNULUS ──────────────────────────────────────────────
    // A splash is a rim of water thrown outward, not a filled blob: the disc
    // above would read as a growing puddle. The peak sits half a width inside
    // the quad's edge and falls off both ways, squared so the rim is soft
    // rather than a hard band — and the whole branch is uniform over the draw,
    // so a field with no splash pays one compare per fragment.
    if (vRing > 0.0) {
        const float w = max(vRing, 0.02);
        const float d = abs(r - (1.0 - 0.5 * w)) / (0.5 * w);
        const float k = max(1.0 - d, 0.0);
        a = k * k;
    }

    // 4c: the lookup is ROTATED about the sprite centre by the per-particle
    // angle the vertex stage hashed. Four atlas variants drawn at one
    // orientation tile visibly across a few hundred sprites; the same four at a
    // hashed angle do not. (cos, sin) = (1, 0) in additive mode, which is the
    // identity rotation and leaves that path's lookup untouched.
    const vec2 luv = vec2(vRot.x * vLocal.x - vRot.y * vLocal.y,
                          vRot.y * vLocal.x + vRot.x * vLocal.y);
    const vec4 tx = texture(tex, luv * 0.5 + 0.5);

    if (alphaOver) {
        // ── The sprite slice ────────────────────────────────────────────────
        // The TEXTURE is the shape here, not the procedural falloff: a spray
        // puff is a torn sheet with a ragged edge and the radial skirt above
        // would just darken its rim. A soft box feather keeps an UNTEXTURED
        // alpha field (the 1x1 white default) from drawing hard squares, and
        // costs a textured one nothing it does not already have.
        const float e  = max(abs(luv.x), abs(luv.y));
        float cv = tx.a * vCover * (1.0 - smoothstep(0.82, 1.0, e));
        // The depth fade thins the sprite, like every other dimming factor in
        // this mode. A uniform branch: a field that did not ask never reads.
        if (vSoftInv > 0.0) cv *= softFade();
        if (cv <= 0.0) discard;
        // PREMULTIPLIED, in linear radiance: the composite divides the
        // coverage back out and tone-maps the mean colour once.
        const vec3 disp = vColor.rgb * tx.rgb;
#ifdef BB_HDR_LAYER
        // The same radiance and coverage, premultiplied in LINEAR: the
        // composite divides the coverage back out and tone-maps the
        // coverage-weighted mean colour once.
        outColor = vec4(layerValue(disp) * cv, cv);
        outAdd   = vec4(0.0, 0.0, 0.0, cv);
#else
        // The glow leg draws every field additively (no alpha pipeline), so
        // this branch is the layer's only; kept well-defined regardless.
        outColor = vec4(disp * cv, cv);
#endif
        return;
    }

    a *= tx.a;
    if (vSoftInv > 0.0) a *= softFade();
    if (a <= 0.0) discard;

    const vec3 hdr = vColor.rgb * tx.rgb * a;
    // Alpha is masked out of the write (see the pipelines' colorWriteMask): an
    // additive target has no business accumulating coverage.
#ifdef BB_HDR_LAYER
    // Linear, summed by the blend; the pipeline masks location 0 out entirely
    // for an additive sprite, so the alpha-over layer is left untouched.
    outColor = vec4(0.0);
    outAdd   = vec4(layerValue(hdr), 0.0);
#else
    outColor = vec4(hdr, 0.0);
#endif
}
