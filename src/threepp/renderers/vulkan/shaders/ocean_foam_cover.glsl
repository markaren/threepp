// A whitecap's foam as a LAYER, and how much of the water it covers
// (foam_crest.comp stores it, shadeWater draws it).
//
// Foam level F (0 .. kOceanCrestFoamMax) opens against a photograph of sea
// foam whose values n are rank-equalised (uniform in 0..1). Where n is past
// 1 - F there is foam, e = n - (1 - F) deep in the photo's own units, and it
// hides 1 - exp(-5 e^1.5) of the water: a thin veil at its edges, white where
// it is thick. Never a stencil: the opacity is the layer's thickness.
//
// foamLayerInt(x) is the integral of that opacity over e from 0 to x (a fit,
// within 7e-5). So the mean over any span of photo values has a closed form,
// and a pixel that holds many of the photo's holes is given the mean of what
// it would show close up:
//   the whole photo   foamCover(F) = Int(F) - Int(F - 1)
//   a span n0 .. n1   (Int(n1 - 1 + F) - Int(n0 - 1 + F)) / (n1 - n0).
// foam_crest.comp keeps foamCover(F) beside F, and the mip chain averages
// THAT: opacity is what averages over a footprint. The level is not: a cap
// half under a pixel is half as much white, and half its level is far less
// than half. foamLevel() turns the averaged cover back into the level that has
// it (a fit of the inverse, within 6e-5), which is F itself up close.

#ifndef THREEPP_OCEAN_FOAM_COVER_GLSL
#define THREEPP_OCEAN_FOAM_COVER_GLSL

float foamLayerInt(float x) {
    x = clamp(x, 0.0, 1.25);
    return x * x * sqrt(x) * (2.0 + x * (-0.48883933 - 0.27229276 * x)) /
           (1.0 + x * (0.11914307 + x * (1.71814525 - 1.04736019 * x)));
}

float foamCover(float F) {
    return foamLayerInt(F) - foamLayerInt(F - 1.0);
}

float foamLevel(float cover) {
    const float c1 = 0.69211526;// foamCover(1)
    if (cover > c1) {
        const float v = min(cover, 0.8601) - c1;
        return 1.0 + v * (1.00101470 + v * (0.45844295 + v * (1.59887519 + v * 14.0566582)));
    }
    const float u = pow(max(cover, 0.0), 0.4);
    return u * (0.75759371 + u * (0.05153944 + u * (0.57598719 + u * (-0.63623718 + u * (0.89578036 - 0.33529251 * u)))));
}

// Two uniform photo values mixed, a (1 - w) + b w, put back to uniform (the
// mixture's own distribution function), so a mix of two placements covers
// what one does.
float foamUniformMix(float a, float b, float w) {
    const float x  = mix(a, b, w);
    const float lo = min(w, 1.0 - w);
    const float hi = 1.0 - lo;
    if (lo < 1e-3) return x;
    if (x < lo) return x * x / (2.0 * lo * hi);
    if (x > hi) return 1.0 - (1.0 - x) * (1.0 - x) / (2.0 * lo * hi);
    return (x - 0.5 * lo) / hi;
}

#endif// THREEPP_OCEAN_FOAM_COVER_GLSL
