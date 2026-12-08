// Skin (MaterialDesc.skin > 0): the profile of light under human skin, and
// what the G-buffer keeps of a skin pixel for it.
//
// Light that enters skin comes out again around the point it went in, red
// light furthest. d'Eon and Luebke (GPU Gems 3, ch. 14) fit the profile of
// that spread with six Gaussians (variances in mm^2, weights per channel).
// The deferred shade uses the profile three ways, each per Gaussian:
//  - the edge between light and shadow on a curved surface: Penner's (2011)
//    pre-integrated term, the clamped N.L of a ring of the surface's radius
//    blurred along the ring by the Gaussian (skinRing), so the edge widens
//    and reddens where the surface bends sharply;
//  - the normal map: each Gaussian sees the normal blurred about as wide as
//    it is, so pores and fine bumps leave the red light first and stay in
//    the blue;
//  - the edge of a cast shadow (under Ray Reconstruction): a skin pixel's
//    shadow rays start round the point, one as far as the red light comes
//    back and one as far as the green light does, and each channel takes its
//    own (analyticDirectSplit);
//  - light through thin parts lit from behind: the diffusion of skin's
//    measured scattering (Jensen et al. 2001) over the thickness a ray
//    measures (skinTransmittance).
// gbuffer.frag keeps the curvature beside the material occlusion in the uv
// attachment's .a, as one integer that rgba16f holds exactly.
#ifndef SKIN_PROFILE_GLSL
#define SKIN_PROFILE_GLSL

const float kSkinVar[6] = float[6](0.0064, 0.0484, 0.187, 0.567, 1.99, 7.41);// mm^2
const float kSkinStd[6] = float[6](0.08, 0.22, 0.4324, 0.753, 1.4107, 2.7221);// mm
const vec3  kSkinW[6]   = vec3[6](vec3(0.233, 0.455, 0.649), vec3(0.100, 0.336, 0.344),
                                  vec3(0.118, 0.198, 0.000), vec3(0.113, 0.007, 0.007),
                                  vec3(0.358, 0.004, 0.000), vec3(0.078, 0.000, 0.000));
// How much of the blurred normal (skinBlurNormal, a Gaussian of kSkinNormalBlurMm)
// each Gaussian takes in place of the G-buffer's. The two wide ones all of it;
// the narrow ones a share too: one 0.1-0.2 mm wide already takes a pore of a few
// tenths of a millimetre down to a third of its contrast.
const float kSkinNormalBlurMm = 1.2;
const float kSkinBlurShare[6] = float[6](0.3, 0.5, 0.7, 0.9, 1.0, 1.0);

// ── The G-buffer's code: occlusion (6 bits) and curvature (5 bits) ─────────
// The curvature, |dN|/|dP| of the vertex normal (1/m, scene units in metres),
// on a log scale from 2/m (a 0.5 m radius) to 500/m (2 mm: an ear's rim),
// 0 = flatter than that: steps of about 20 %.
const float kSkinKappaMin = 2.0;
const float kSkinKappaLog = 5.5215;// ln(500 / 2)

float skinPackOcclusionCurvature(float occlusion, float kappa) {
    const uint qo = uint(clamp(occlusion, 0.0, 1.0) * 63.0 + 0.5);
    const uint qk = kappa < kSkinKappaMin ? 0u
                  : 1u + uint(clamp(log(kappa / kSkinKappaMin) / kSkinKappaLog, 0.0, 1.0) * 30.0 + 0.5);
    return float(qo * 32u + qk);// 0..2047: an integer an rgba16f holds exactly
}

void skinUnpackOcclusionCurvature(float code, out float occlusion, out float kappa) {
    const uint v  = uint(clamp(code, 0.0, 2047.0) + 0.5);
    const uint qk = v & 31u;
    occlusion = float(v >> 5u) * (1.0 / 63.0);
    kappa     = qk == 0u ? 0.0 : kSkinKappaMin * exp(float(qk - 1u) * (kSkinKappaLog / 30.0));
}

// ── The profile ────────────────────────────────────────────────────────────
// The standard normal's cumulative distribution (Bowling et al. 2009's
// logistic fit, error under 1.4e-4).
float skinPhi(float x) {
    return 1.0 / (1.0 + exp(-x * (1.5976 + 0.070566 * x * x)));
}

// E[max(cos(t + x), 0)] for x ~ N(0, s^2), c = cos(t): a ring of the surface
// lit at angle t from its pole, the light it takes in spread along the ring
// by a Gaussian of s radians (the Gaussian's width over the radius). In
// closed form by giving cos(t + x) a Gaussian of its own mean and variance;
// exact as s -> 0 (Lambert, max(c, 0)), 0.28 for 1/pi as s -> infinity.
float skinRing(float c, float s) {
    if (s < 1e-3) return max(c, 0.0);
    const float e1  = exp(-0.5 * s * s);
    const float e4  = (e1 * e1) * (e1 * e1);
    const float mu  = c * e1;
    const float var = max(0.5 * (1.0 + (2.0 * c * c - 1.0) * e4) - mu * mu, 1e-8);
    const float t   = sqrt(var);
    const float z   = mu / t;
    return mu * skinPhi(z) + t * (0.3989422804 * exp(-0.5 * z * z));
}

// The skin's N.L for one light, per channel: the six Gaussians' rings, each
// on the normal blurred about as wide as it is. N: the G-buffer's normal; Nb:
// N blurred over kSkinNormalBlurMm; k: the curvature times the profile's
// scale, in radians per mm of the profile.
vec3 skinDiffuse(vec3 N, vec3 Nb, vec3 L, float k) {
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 6; ++i) {
        const vec3 n = normalize(mix(N, Nb, kSkinBlurShare[i]));
        sum += kSkinW[i] * skinRing(dot(n, L), min(kSkinStd[i] * k, 3.0));
    }
    return sum;
}

// How far below the blurred normal's horizon (as a cosine) a light still
// reaches the widest Gaussian: three of its widths.
float skinReachCos(float k) {
    return min(3.0 * kSkinStd[5] * k, 1.0);
}

// The share of the light that crosses d mm of skin: diffusion's fall-off,
// exp(-sigma_tr d), with sigma_tr = sqrt(3 sigma_a (sigma_a + sigma_s')) of
// Jensen et al.'s (2001) measured skin ("skin1": sigma_a 0.032, 0.17, 0.48 and
// sigma_s' 0.74, 0.88, 1.01 per mm), a diffusion length of 3.7, 1.4 and 0.7 mm.
// The six Gaussians fit the light that comes back out near where it went in;
// their tails fall far faster than this past 2 mm, which left a 4 mm ear dark.
// Of what crosses, about half leaves through the far face; the rest diffuses
// back the way it came.
const vec3 kSkinSigmaTr = vec3(0.2723, 0.7318, 1.4652);// per mm
vec3 skinTransmittance(float dMm) {
    return 0.5 * exp(-kSkinSigmaTr * dMm);
}

#endif
