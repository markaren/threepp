// The sea's waves as a pixel of the deferred water shade takes them: the spacing of the mesh under it, for the waves
// that mesh has dropped, and the slope the eye sees of the waves the normal carries.

#ifndef THREEPP_OCEAN_SEEN_GLSL
#define THREEPP_OCEAN_SEEN_GLSL

// The head of the patch mesh's table (VulkanRenderer::Impl::updateOceanLod; water_displace.comp's LodTable): the eye
// and the hulls this frame's patches were laid round.
layout(buffer_reference, scalar) readonly buffer OceanLodHead {
    vec4  eye;       // x, z, height over the rest plane, the finest spacing
    vec4  prevEye;
    vec4  domain;
    uvec2 prevVertex;
    uint  focusCount;
    uint  prevFocusCount;
    vec4  foci[8];   // x, z, radius, finest spacing
};

// The spacing of the level that reaches `reach` (a distance over the cells a level of unit spacing reaches), slid
// toward the next through the morph band: what water_displace.comp calls gSpacing (kMorphStart 0.9).
float oceanLevelSpacing(float reach, float finest) {
    const float s = max(exp2(ceil(log2(max(reach, 1e-6)))), finest);
    return s * (1.0 + clamp((reach / s - 0.9) * 10.0, 0.0, 1.0));
}

// The mesh's spacing (m) at the rest point q: the finest any focus asks for (water::lod::norm, kCameraK 128 and
// kFocusK 64). Before the first table the camera stands in.
float oceanMeshSpacing(uvec2 table, vec2 q, float eyeDistance) {
    if (table == uvec2(0u)) return oceanLevelSpacing(eyeDistance / 128.0, 0.5);
    OceanLodHead t = OceanLodHead(packUint2x32(table));
    float s = oceanLevelSpacing(length(vec3(q - t.eye.xy, t.eye.z)) / 128.0, t.eye.w);
    for (uint f = 0u; f < min(t.focusCount, 8u); ++f) {
        const vec4 fo = t.foci[f];
        s = min(s, oceanLevelSpacing(max(length(q - fo.xy) - fo.z, 0.0) / 64.0, fo.w));
    }
    return s;
}

// The slope the eye sees of the waves a normal carries. A slope drawn on the mesh is drawn as if the water were a flat
// sheet there: every ripple takes the room on the screen it takes on the water, where the real ripple's face toward the
// eye fills more of the view the lower the eye is, and its far face less, or none. Drawn flat, a far face is a near
// mirror of the horizon, so the sea a pixel resolves was up to three times as bright at a low view as the same sea from
// farther off, whose lobe (shadeWater) weighs its facets by the area the eye sees; traced on a height field with every
// bounce, the lobe is the one that is right (within a tenth).
// So the slope along the line of sight is moved to where the same share of the SEEN slopes lies: for a Gaussian slope
// of deviation sd and an eye at tan(elevation) = mu, with x = s / sd and m = mu / sd, y solves
//     m (Phi(y) - Phi(-m)) + phi(m) - phi(y) = (m Phi(m) + phi(m)) Phi(x),
// and the hyperbola below is that within a tenth of sd. Order is kept and no facet turns past the eye, so nothing goes
// dark or jumps; seen from well above (m large) the slope is its own. Mean light after it: within a quarter of the
// traced sea's from 4 to 45 degrees at 5 to 16 m/s.
// g: the slope (rise along the water's two axes). toEye: the unit direction to the eye on the water. c: the cosine of
// the line of sight to the surface the slope is drawn on. sd: its deviation, one axis.
vec2 oceanSlopeSeen(vec2 g, vec2 toEye, float c, float sd) {
    if (sd < 1e-4) return g;
    const float s  = dot(g, toEye);// > 0 rises toward the eye: the face leans away
    const float cc = clamp(c, 0.02, 1.0);
    const float m  = cc / (sd * sqrt(max(1.0 - cc * cc, 1e-6)));
    const float q  = m - s / sd;
    const float y  = 0.5 * (q + sqrt(q * q + 4.0 + 1.5 / (1.0 + 1.75 * m))) - m;
    return g - toEye * (s + sd * y);
}

// Of waves whose slope is spread evenly over ln k from k0 to k1, the share that a footprint banks: the mean over ln k of
// 1 - exp(-q k^2), at four values of q. That is (Ein(q k1^2) - Ein(q k0^2)) / (2 ln(k1 / k0)), Ein the entire exponential
// integral, taken as ln(1 + x (1 + 0.781 x / (2 + x))): x where x is small and ln x + 0.577 where it is large, as Ein, and
// within 0.02 of it between.
vec4 oceanBandBanked(vec4 q, float k0sq, float k1sq) {
    const vec4 a = q * k0sq, b = q * k1sq;
    return log((1.0 + b * (1.0 + 0.781072 * b / (2.0 + b))) / (1.0 + a * (1.0 + 0.781072 * a / (2.0 + a)))) / log(k1sq / k0sq);
}

#endif// THREEPP_OCEAN_SEEN_GLSL
