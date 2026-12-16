#ifndef THREEPP_CATMULL_ROM_GLSL
#define THREEPP_CATMULL_ROM_GLSL

// Catmull-Rom resample (5-tap, bilinear-fused). Users: taa_resolve.comp (its
// history, and the current frame's jitter) and rr_settle.comp (its history).
// In taa_resolve.comp:
//  · history reconstruction at the reprojected position — single-bilinear
//    sampling of history smears under camera translation (every frame's
//    prevUv lands at a sub-pixel position → bilinear blurs history by
//    ~0.5 px → blur compounds across frames with α=0.1 → visible smear,
//    worst on close objects where screen-space velocity per camera unit is
//    highest);
//  · CURRENT-frame jitter cancellation (see main) — the raster renders with
//    a jittered projection, so reconstructing the scene at the output
//    pixel's UNJITTERED center is a sub-texel resample every frame; a plain
//    bilinear there would both blur and (worse) let the composed output
//    translate with the jitter.
// Catmull-Rom is a sharp separable cubic, evaluated as 5 bilinear taps
// (Jorge Jimenez / Inside the renderer trick — drop the 4 corner weights,
// since they're small). The neighborhood AABB clamp / dering clamp catches
// any slight overshoot. Sampler stays LINEAR — required for the 4 sub-taps
// fused into each fetch.
// `uv` is in PHYSICAL texture space (the caller scales the region-UV by
// region/phys). texSize is the full texture size so the 5 fused-bilinear taps
// land on the correct texels.
vec3 sampleCR(sampler2D tex, vec2 uv, vec2 texSize) {
    const vec2 samplePos = uv * texSize;
    const vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
    const vec2 f = samplePos - texPos1;

    const vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    const vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    const vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    const vec2 w3 = f * f * (-0.5 + 0.5 * f);

    const vec2 w12 = w1 + w2;
    const vec2 offset12 = w2 / w12;

    const vec2 texPos0  = (texPos1 - 1.0)        / texSize;
    const vec2 texPos3  = (texPos1 + 2.0)        / texSize;
    const vec2 texPos12 = (texPos1 + offset12)   / texSize;

    // Cross of 5 fused-bilinear fetches (top, left, center, right, bottom).
    vec3 result = vec3(0.0);
    result += texture(tex, vec2(texPos12.x, texPos0.y )).rgb * (w12.x * w0.y );
    result += texture(tex, vec2(texPos0.x,  texPos12.y)).rgb * (w0.x  * w12.y);
    result += texture(tex, vec2(texPos12.x, texPos12.y)).rgb * (w12.x * w12.y);
    result += texture(tex, vec2(texPos3.x,  texPos12.y)).rgb * (w3.x  * w12.y);
    result += texture(tex, vec2(texPos12.x, texPos3.y )).rgb * (w12.x * w3.y );
    // Without the corners the weights sum to less than one, by up to 1.6 % and by how
    // far between texels the sample falls, so a picture read here darkened in step
    // with the jitter. On a soft gradient such as a sky that is more than the step to
    // the next texel: the clamps then caught it at one side of their 3x3 box, and the
    // sky shook while the camera turned.
    result /= 1.0 - (w0.x + w3.x) * (w0.y + w3.y);
    return max(result, vec3(0.0));// Catmull-Rom can ring slightly negative on hard edges.
}

#endif// THREEPP_CATMULL_ROM_GLSL
