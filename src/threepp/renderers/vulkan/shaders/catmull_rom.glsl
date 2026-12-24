#ifndef THREEPP_CATMULL_ROM_GLSL
#define THREEPP_CATMULL_ROM_GLSL

// A sharp cubic resample (5-tap, bilinear-fused). Users: taa_resolve.comp and
// rr_settle.comp, both for their history at the reprojected position. That
// position lies between texels almost every frame the camera moves; one bilinear
// tap there blurs by up to half a pixel, and the blur adds up over the frames the
// history keeps, worst on close objects, which move fastest across the screen.
//
// Evaluated as 5 bilinear taps (Jorge Jimenez / Inside the renderer trick: the 4
// corners are dropped, their weights being small). The sampler must be LINEAR:
// each tap fuses texels. `uv` is in PHYSICAL texture space (the caller scales the
// region-UV by region/phys). texSize is the full texture size so the 5
// fused-bilinear taps land on the correct texels.
// `sharp`: the cubic's (negative) slope at one texel's distance. 0.5 is
// Catmull-Rom. A read between the texels still takes 6 % off detail that repeats
// every four of them, on average; at 0.7 it is 2 %, for up to 2 % too much contrast
// in what is coarser.
// `alpha`: the middle tap's, which lies between the same four texels as `uv`.
vec3 sampleCubic(sampler2D tex, vec2 uv, vec2 texSize, float sharp, out float alpha) {
    const vec2 samplePos = uv * texSize;
    const vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
    const vec2 f = samplePos - texPos1;

    const vec2 w0 = f * (-sharp + f * (2.0 * sharp - sharp * f));
    const vec2 w1 = 1.0 + f * f * (sharp - 3.0 + (2.0 - sharp) * f);
    const vec2 w2 = f * (sharp + f * (3.0 - 2.0 * sharp - (2.0 - sharp) * f));
    const vec2 w3 = f * f * (-sharp + sharp * f);

    const vec2 w12 = w1 + w2;
    const vec2 offset12 = w2 / w12;

    const vec2 texPos0  = (texPos1 - 1.0)        / texSize;
    const vec2 texPos3  = (texPos1 + 2.0)        / texSize;
    const vec2 texPos12 = (texPos1 + offset12)   / texSize;

    // Cross of 5 fused-bilinear fetches (top, left, center, right, bottom).
    vec3 result = vec3(0.0);
    result += texture(tex, vec2(texPos12.x, texPos0.y )).rgb * (w12.x * w0.y );
    result += texture(tex, vec2(texPos0.x,  texPos12.y)).rgb * (w0.x  * w12.y);
    const vec4 middle = texture(tex, vec2(texPos12.x, texPos12.y));
    alpha = middle.a;
    result += middle.rgb * (w12.x * w12.y);
    result += texture(tex, vec2(texPos3.x,  texPos12.y)).rgb * (w3.x  * w12.y);
    result += texture(tex, vec2(texPos12.x, texPos3.y )).rgb * (w12.x * w3.y );
    // Without the corners the weights sum to less than one, by up to 1.6 % (3 % at a
    // `sharp` of 0.7) and by how far between texels the place falls: a history read
    // here would darken, and by a different amount each frame.
    result /= 1.0 - (w0.x + w3.x) * (w0.y + w3.y);
    return max(result, vec3(0.0));// It can ring slightly negative on hard edges.
}

vec3 sampleCR(sampler2D tex, vec2 uv, vec2 texSize) {
    float alpha;
    return sampleCubic(tex, uv, texSize, 0.5, alpha);
}

#endif// THREEPP_CATMULL_ROM_GLSL
