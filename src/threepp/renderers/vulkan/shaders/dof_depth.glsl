// The view depth under a colour pixel of the depth of field (dof_coc,
// dof_combine). The colour is the pass's "full res"; the depth has its own
// extent, the render extent, which is smaller when the pass runs on an
// upscaled picture.
//
// At equal extents and no shift (the pass before the upscalers and the TAA)
// it is the pixel's own depth.
//
// Otherwise the colour is the upscaled picture, which has no jitter, and the
// depth has this frame's: depthShift is where the jitter moved the depth's
// content, in depth texels (x right, y down), so p below is where the colour
// pixel's centre falls among this frame's depth samples. A single sample there
// is a different one from frame to frame within a texel of every silhouette,
// so the in-focus / defocused verdict along the edges of the subject flipped
// from frame to frame: a bright crawling outline round everything in focus
// (the temporal resolve used to average those flips; nothing does after it).
// So the depth is reconstructed: a Gaussian (sigma 0.55 texel) over the 4x4
// samples round p, which moves with the samples and barely depends on where
// the jitter put them (its ripple at the sample spacing is under 1 %). The
// weighted mean is taken of 1/depth: the CoC is linear in it
// (cocScale * (1 - S/d)), so the result's CoC is the weighted mean of the
// samples' CoC, and the sky (1/d = 0) needs no special case.
//
// Along the outline of a thing in front of the focus plane that mean is taken
// over two surfaces and is the CoC of neither. Before a background 14 px out of
// focus, it puts a thing 2.5 px out of focus behind the focus plane from 15 %
// of background on, and the near field misses a strip along the outline. So
// where at least half of the weight is in front of the plane, nearCoc is that
// part's share of the mean; elsewhere, and at equal extents, it is 1e30. Before
// a background in focus, whose CoC is 0, it equals the mean.
// Needs depthTex, camera_ubo.glsl's viewDepth() and the push constants fullW,
// fullH, depthW, depthH, depthShiftX, depthShiftY, cocScale, focusDist, maxCoc.
#ifndef DOF_DEPTH_GLSL
#define DOF_DEPTH_GLSL

float dofViewDepthAt(ivec2 px, out float nearCoc) {
    nearCoc = 1e30;
    if (pc.depthW == pc.fullW && pc.depthH == pc.fullH && pc.depthShiftX == 0.0 && pc.depthShiftY == 0.0) {
        return viewDepth(texelFetch(depthTex, px, 0).x);
    }
    const vec2  s  = vec2(float(pc.depthW), float(pc.depthH)) / vec2(float(pc.fullW), float(pc.fullH));
    const vec2  p  = (vec2(px) + 0.5) * s + vec2(pc.depthShiftX, pc.depthShiftY);
    const ivec2 b  = ivec2(floor(p - 0.5)) - 1;// the 4x4 texels whose centres surround p
    const ivec2 mx = ivec2(int(pc.depthW) - 1, int(pc.depthH) - 1);
    const float kInv2Sigma2 = 1.0 / (2.0 * 0.55 * 0.55);
    float wSum = 0.0, invSum = 0.0, wNear = 0.0, invNear = 0.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const ivec2 q = b + ivec2(i, j);
            const vec2  d = vec2(q) + 0.5 - p;
            const float w = exp(-dot(d, d) * kInv2Sigma2);
            const float z = viewDepth(texelFetch(depthTex, clamp(q, ivec2(0), mx), 0).x);
            invSum += w / z;
            wSum += w;
            if (z < pc.focusDist) {
                invNear += w / z;
                wNear += w;
            }
        }
    }
    if (wNear >= 0.5 * wSum) nearCoc = max(pc.cocScale * (wNear - pc.focusDist * invNear) / wSum, -pc.maxCoc);
    return wSum / invSum;
}

// The combine's far-field blend for a colour pixel (dof_combine.comp): how much
// of the defocused background replaces it, from its own CoC.
float dofFarBlend(float coc) {
    return smoothstep(0.5, 2.0, max(coc, 0.0));
}

// The far blend under a colour pixel. At equal extents and no shift the
// pixel's own; on the upscaled picture the weighted mean of the blends of the
// depth samples round p, not the blend of their mean CoC. At an edge between
// the subject in focus and the background behind it the samples' share on
// either side still moves with the jitter, and a blend of the mean CoC turned
// a tenth of background into the whole far field (2 px of CoC already blend
// it in full): the edge flipped between sharp and defocused. The mean of the
// blends moves only by the share, and the wider Gaussian here (sigma 0.8
// texel, 6x6 samples) keeps the share's swing small.
float dofFarBlendAt(ivec2 px, float cocScale, float focusDist, float maxCoc) {
    if (pc.depthW == pc.fullW && pc.depthH == pc.fullH && pc.depthShiftX == 0.0 && pc.depthShiftY == 0.0) {
        const float d = viewDepth(texelFetch(depthTex, px, 0).x);
        return dofFarBlend(clamp(cocScale * (d - focusDist) / max(d, 1e-4), -maxCoc, maxCoc));
    }
    const vec2  s  = vec2(float(pc.depthW), float(pc.depthH)) / vec2(float(pc.fullW), float(pc.fullH));
    const vec2  p  = (vec2(px) + 0.5) * s + vec2(pc.depthShiftX, pc.depthShiftY);
    const ivec2 b  = ivec2(floor(p - 0.5)) - 2;// the 6x6 texels whose centres surround p
    const ivec2 mx = ivec2(int(pc.depthW) - 1, int(pc.depthH) - 1);
    const float kInv2Sigma2 = 1.0 / (2.0 * 0.8 * 0.8);
    float wSum = 0.0, fbSum = 0.0;
    for (int j = 0; j < 6; ++j) {
        for (int i = 0; i < 6; ++i) {
            const ivec2 q = b + ivec2(i, j);
            const vec2  d = vec2(q) + 0.5 - p;
            const float w = exp(-dot(d, d) * kInv2Sigma2);
            // 1/depth: the sky (depth infinite) is CoC cocScale, as the
            // equal-extent path's clamp gets it.
            const float inv = 1.0 / viewDepth(texelFetch(depthTex, clamp(q, ivec2(0), mx), 0).x);
            fbSum += w * dofFarBlend(clamp(cocScale * (1.0 - focusDist * inv), -maxCoc, maxCoc));
            wSum += w;
        }
    }
    return fbSum / wSum;
}

#endif
