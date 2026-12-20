// The cloud layer's density (VulkanRenderer::setClouds): one world-space field for
// the far march (cloud_march.comp), its shadow map (cloud_shadow.comp) and the
// path tracer. A value-noise fBm carved by the coverage, shaped by a height
// profile (rounded base, wispy top) and eroded at the edges by an inverted Worley
// fBm: the Decima/Horizon recipe. Wind scrolls the field, and evolveSpeed lifts it
// through itself so the clouds churn rather than merely drift.
//
// The noise is read from two tiling volumes baked once (common/CloudNoise.hpp).
// Their mips are the field's mean over a distance, which is what a sample that
// stands for a long stretch of ray should read.
//
// The includer declares `clouds` (cloud_ubo.glsl).

#ifndef CLOUD_LAYER_GLSL
#define CLOUD_LAYER_GLSL

layout(set = 0, binding = 101) uniform sampler3D cloudShapeTex; // r: two octaves of value noise, g: one of its own
layout(set = 0, binding = 102) uniform sampler3D cloudDetailTex;// three octaves of inverted Worley noise

const float kCloudNoiseSize  = 128.0;// texels an edge, CloudNoise::kSize
const float kCloudShapeCells = 16.0; // CloudNoise::kShapeCells
const float kCloudShapeFreq  = 0.00075 / kCloudShapeCells;// tiles per metre: cells of 1.3 km
const float kCloudDetailFreq = 0.008 / 8.0;               // cells of 125 m, kDetailCells of them

// σ (1/m) per unit cloud density. The field is 0.1 to 0.2 through most of a cloud, so
// this is 0.02 to 0.04 there: one to two hundred droplets of 10 µm in a cm³, a fair
// weather cumulus.
const float kCloudSigmaMul = 0.2;

// The far end of the layer (m), and how much of a cloud t metres away is still seen
// through the air in front of it. What the air takes away gives way to the sky
// behind, which already holds the light the whole length of air scatters, so far
// clouds sink into the horizon and the layer has no visible end.
const float kCloudFarEnd = 42000.0;
float cloudSeenThroughAir(float t) {
    return exp(-t * 2.2e-5) * (1.0 - smoothstep(0.25 * kCloudFarEnd, kCloudFarEnd, t));
}

// The mip whose texels are filterLen metres across, for a volume at freq tiles a metre.
float cloudNoiseLod(float freq, float filterLen) {
    return log2(max(filterLen * freq * kCloudNoiseSize, 1.0));
}

// Density at a world point (0 outside the shell). time drives wind + evolution.
// filterLen: the distance (m) one sample stands for. 0 = every octave in full.
// gap: how far the base noise is under the coverage threshold (0 = in a cloud, or
// held at 0 by the height profile); the march strides over clear air by it.
float cloudDensityFiltered(vec3 p, float time, float filterLen, out float gap) {
    gap = 0.0;
    const float h01 = (p.y - clouds.bottomY) / max(clouds.topY - clouds.bottomY, 1.0);
    if (h01 < -kCloudHeightDrift || h01 > 1.0 + kCloudHeightDrift) return 0.0;
    const vec3 wind = vec3(clouds.wind.x, 0.0, clouds.wind.z) * time;
    const vec3 evo  = vec3(0.0, clouds.evolveSpeed * time * 6.0, 0.0);
    // Base shape ~ 1.6 km features: a four-octave fBm, two octaves a tap. Coverage
    // carves the layer: higher coverage → more of the field survives. The second tap
    // can add no more than `fine`, so most clear air is known from the first.
    const float threshold = 1.0 - clamp(clouds.coverage, 0.0, 1.0);
    const vec3  q = (p + wind + evo) * kCloudShapeFreq;
    const float coarse = 0.75, fine = 0.1875, ratio = 4.08;
    float base = coarse * textureLod(cloudShapeTex, q, cloudNoiseLod(kCloudShapeFreq, filterLen)).r;
    if (base + fine > threshold) {
        base += fine * textureLod(cloudShapeTex, q * ratio + 0.37, cloudNoiseLod(kCloudShapeFreq * ratio, filterLen)).r;
    } else {
        base += 0.5 * fine;
    }
    if (base <= threshold) {
        gap = threshold - base;
        return 0.0;
    }
    // Height profile: rounded, puffy toward the base, tapering to wisps up top. The
    // base and the crown drift with two fields of their own, cells of 2.2 km.
    const vec2  ground = (p.xz + wind.xz) * (0.00045 / kCloudShapeCells);
    const vec2  relief = 2.0 * smoothstep(0.2, 0.8, textureLod(cloudShapeTex, vec3(ground.x, 0.61, ground.y), 0.0).gr) - 1.0;
    const float foot   = kCloudHeightDrift * relief.x;
    const float crown  = 1.0 + kCloudHeightDrift * relief.y;
    const float grad   = smoothstep(foot, foot + 0.12, h01) * (1.0 - smoothstep(crown - 0.45, crown, h01));
    const float shape  = clamp((base - threshold) / max(1.0 - threshold, 1e-5), 0.0, 1.0) * grad;
    if (shape <= 0.0) return 0.0;
    // A lone small peak of the noise hangs in clear air as a hard little ball. The
    // field's mean over 700 m is far under the threshold there, and over it wherever
    // a cloud of any size stands. (From a coverage of 0.65 on there is no clear air left
    // for one to hang in.)
    float around = 1.0;
    if (threshold > 0.35) {
        const float wide = coarse * textureLod(cloudShapeTex, q, max(cloudNoiseLod(kCloudShapeFreq, filterLen), 2.0)).r + 0.5 * fine;
        around = smoothstep(-0.02, 0.03, wide - threshold);
        if (around <= 0.0) return 0.0;
    }
    // Detail erosion at the edges (~120 m features), scrolling faster than the base.
    const vec3  d   = (p + wind * 2.0 + evo * 0.5) * kCloudDetailFreq;
    float det = 0.45 * textureLod(cloudDetailTex, d, cloudNoiseLod(kCloudDetailFreq, filterLen)).r;
    // Close by, the same noise again at cells of 29, 14 and 7 m, around its own mean.
    const float nearFreq = kCloudDetailFreq * 4.3;
    const float nearBy   = 1.0 - smoothstep(6.0, 16.0, filterLen);
    if (nearBy > 0.0 && shape > 0.5 * det) {
        det += 0.2 * nearBy * (textureLod(cloudDetailTex, d * 4.3 + 0.71, cloudNoiseLod(nearFreq, filterLen)).r - 0.48);
    }
    return clamp((shape - det) / max(1.0 - det, 1e-5), 0.0, 1.0) * around * clouds.density;
}
float cloudDensity(vec3 p, float time) {
    float gap;
    return cloudDensityFiltered(p, time, 0.0, gap);
}

#endif// CLOUD_LAYER_GLSL
