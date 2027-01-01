// What of a colour pixel lies out of focus in front of the focus plane, and
// what behind it (dof_setup). The colour is the pass's "full res"; the depth
// has its own extent, the render extent, which is smaller when the pass runs on
// an upscaled picture.
//
// At equal extents and no shift (the pass before the upscalers and the TAA)
// this is the pixel's own depth.
//
// Otherwise the colour is the upscaled picture, which has no jitter, and the
// depth has this frame's: depthShift is where the jitter moved the depth's
// content, in depth texels (x right, y down), so p below is where the colour
// pixel's centre falls among this frame's depth samples. A single sample there
// is a different one from frame to frame within a texel of every silhouette,
// so the in-focus / defocused verdict along the edges of the subject would
// flip from frame to frame: a bright crawling outline round everything in
// focus, which nothing averages after the upscaler. So the shares are the
// weighted mean over the 6x6 samples round p (a Gaussian, sigma 0.8 texel),
// each sample judged by its own depth: they move with the samples, and barely
// with where the jitter put them. The mean is taken of the shares and not of
// the depth: along an outline the mean depth is that of neither surface.
//
// Needs depthTex, camera_ubo.glsl's viewDepth() and the push constants fullW,
// fullH, depthW, depthH, depthShiftX, depthShiftY, cocScale, maxCoc, focusDist.
#ifndef DOF_LAYERS_GLSL
#define DOF_LAYERS_GLSL

#include "dof_radius.glsl"// dofShare

// The radius (full-res px) of the disc a point at view distance d is spread
// over: negative in front of the focus plane, positive behind it.
float dofCoc(float d) {
    return clamp(pc.cocScale * (1.0 - pc.focusDist / max(d, 1e-4)), -pc.maxCoc, pc.maxCoc);
}

struct DofLayers {
    float near, nearR;// share in front of the focus plane, its disc's radius (full-res px)
    float far, farR;  // the same behind it
};

DofLayers dofLayersAt(ivec2 px) {
    DofLayers l;
    if (pc.depthW == pc.fullW && pc.depthH == pc.fullH && pc.depthShiftX == 0.0 && pc.depthShiftY == 0.0) {
        const float c = dofCoc(viewDepth(texelFetch(depthTex, px, 0).x));
        l.nearR = max(-c, 0.0);
        l.farR  = max(c, 0.0);
        l.near  = dofShare(l.nearR);
        l.far   = dofShare(l.farR);
        return l;
    }
    const vec2  s    = vec2(float(pc.depthW), float(pc.depthH)) / vec2(float(pc.fullW), float(pc.fullH));
    const vec2  p    = (vec2(px) + 0.5) * s + vec2(pc.depthShiftX, pc.depthShiftY);
    const vec2  b    = floor(p - 0.5) - 1.0;// the 6x6 texels round p are the 2x2 round b, b + (2,0), ...
    const vec2  size = vec2(textureSize(depthTex, 0));
    const float kInv2Sigma2 = 1.0 / (2.0 * 0.8 * 0.8);
    float wSum = 0.0, nSum = 0.0, nR = 0.0, fSum = 0.0, fR = 0.0;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            const vec2 corner = b + 2.0 * vec2(float(i), float(j));// the corner the four texels share
            const vec4 z = textureGather(depthTex, corner / size, 0);// (0,1) (1,1) (1,0) (0,0)
            const vec2 d = corner - p;                               // to that corner
            const vec2 lo = (d - 0.5) * (d - 0.5), hi = (d + 0.5) * (d + 0.5);
            const vec4 w = exp(-vec4(lo.x + hi.y, hi.x + hi.y, hi.x + lo.y, lo.x + lo.y) * kInv2Sigma2);
            for (int k = 0; k < 4; ++k) {
                const float c  = dofCoc(viewDepth(z[k]));
                const float sh = w[k] * dofShare(abs(c));
                if (c < 0.0) { nSum += sh; nR -= sh * c; }
                else { fSum += sh; fR += sh * c; }
                wSum += w[k];
            }
        }
    }
    l.near  = nSum / wSum;
    l.far   = fSum / wSum;
    l.nearR = nSum > 0.0 ? nR / nSum : 0.0;
    l.farR  = fSum > 0.0 ? fR / fSum : 0.0;
    return l;
}

#endif
