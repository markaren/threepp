// The sea as an INDIRECT ray meets it: the gather's bounce rays (giRadiance in
// deferred_shade_40_reflections), the same gather with the denoiser off
// (gatherEnv in _30) and the probes' rays (probe_update.comp). One copy, so the
// probe grid and the per-pixel gather see the same water.
//
// The ocean stands in the opaque ray mask and its material is glass's: white,
// its colour the attenuation. Taken as any other hit, a bounce ray shaded it as
// a WHITE MATTE FLOOR: the under side of a white plate 4 m over deep water read
// 0.86 where the path tracer has 0.013 (a white floor: 0.95), and every hull
// side, quay and bridge deck was lit from below by it. From under the water the
// same sheet was a lid: no sky for what lies below but what that white lid
// passed on through the probes.
//
// So here a ray that comes from the AIR does what light does there: the Fresnel
// share goes on along the mirror direction, the rest goes down, where it finds
// the bed through the water or, where no bed is in reach, the colour of the
// column (the numbers the water itself is drawn with, shadeWater). One ray
// follows one of the two, drawn by its share. A ray that comes from UNDER the
// water passes straight up and out: the whole sky lights what lies there, as it
// does with no sea in the scene; what the column takes of it is murkAmbient's.
//
// Left out: the foam and the wakes (no traced ray sees them), and the sun's own
// mirror image thrown on a hull (a lone bright ray in a diffuse gather).
//
// Needs from the includer: geoms[], entryMat(), lights, hit_fetch.glsl, probe_common.glsl, PI.

#ifndef SEA_BOUNCE_GLSL
#define SEA_BOUNCE_GLSL

// An ocean's sheet (GeometryDesc::foamAddress) with a material that lets light in.
bool seaSheet(int entry) { return geoms[entry].foamAddress != 0ul && entryMat(entry).transmission > 0.0; }

// Which side of the sheet a ray (direction d) met: the triangle's own, up being
// the side its smooth normal n says. Not the hit's front face: the ocean's patches
// are wound with that side down. Nor n alone: on a pinched crest it leans past a
// ray that meets the triangle from the air.
bool seaFromAir(int entry, int primId, mat4x3 worldToObj, vec3 d, vec3 n) {
    const vec3 f = fetchFacetNormal(entry, primId, worldToObj);
    return dot(d, f) * dot(f, n) < 0.0;
}

// How many times a ray may meet the sheet before it ends there.
const int kSeaLegs = 3;
// What the sea did with the ray so far.
const int kSeaNone = 0, kSeaMirror = 1, kSeaDown = 2;
// How far past the sheet, met at distance t, the ray goes on.
float seaStep(float t) { return max(1e-3, t * 1e-4); }

// The share of a ray from the air (direction d) the sheet mirrors. On a crest the
// smooth normal n can lean past the ray though the triangle faces it: it is bent
// back to the ray's horizon first.
float seaMirrorShare(float ior, vec3 d, inout vec3 n) {
    const float c = dot(n, -d);
    if (c < 0.02) n = normalize(n + d * (c - 0.02));
    const float i  = max(ior, 1.0);
    const float f0 = (1.0 - i) / (1.0 + i);
    return f0 * f0 + (1.0 - f0 * f0) * pow(1.0 - max(dot(n, -d), 1e-4), 5.0);
}
vec3 seaMirrorDir(vec3 d, vec3 n) {// never below the sheet's own plane
    const vec3  r  = reflect(d, n);
    const float up = dot(r, n);
    return up < 0.02 ? normalize(r + n * (0.02 - up)) : r;
}
vec3 seaDownDir(vec3 d, vec3 n, float ior) {
    const vec3 r = refract(d, n, 1.0 / max(ior, 1.0));
    return dot(r, r) > 1e-6 ? normalize(r) : -n;
}

// The colour of a deep column seen along V (toward the viewer): shadeWater's
// deepBody, the attenuation tint over two crossings of the material's proxy
// thickness, darker looking down. skyLight = the light on the water as
// seaSkyLight gives it.
vec3 seaBody(MaterialDesc wm, vec3 V, vec3 skyLight) {
    vec3 tint = vec3(1.0);
    if (wm.attenuationDistance > 0.0)
        tint = pow(max(wm.attenuationColor, vec3(1e-6)), vec3(2.0 * wm.thickness / wm.attenuationDistance));
    return tint * skyLight * mix(1.0, 0.4, clamp(V.y, 0.0, 1.0));
}
// How much of the sky reaches the sheet at P (the water in a boat shed is not lit
// by the whole of it): what a probe of the layer over P gets from above, against
// openSky, the luminance of an open sky; 1 where no probe measured it. ONE probe,
// drawn by xi among the four round P by how near each is, so the mean over the
// rays blends them. The usual lookup (eight probes with their depth maps, in two
// cascades) cost more than the rest of the bounce: up to 2 ms of a harbour's 12 at 1080p.
float seaOpenSky(vec3 P, float openSky, vec2 xi) {
    if (PROBE_GRID_OFF) return 1.0;
    const int  c = probeWindowAt(P);
    const vec3 g = (P - probeGrid.cOrigin[c].xyz) / probeGrid.cSpacing[c].xyz;
    if (any(lessThan(g, vec3(-1.0))) || any(greaterThan(g, vec3(probeGrid.dims)))) return 1.0;
    const ivec3 w = clamp(ivec3(floor(vec3(g.x + xi.x, ceil(g.y + 0.1), g.z + xi.y))), ivec3(0), probeGrid.dims - 1);
    const uint  p = probeSlotIndex(c, probeGrid.cBase[c].xyz + w);
    if (probeSh[p * kProbeShVecs].a < 0.5) return 1.0;
    const float got = dot(probeShIrradiance(p, vec3(0.0, 1.0, 0.0)), vec3(0.2126, 0.7152, 0.0722)) * (1.0 / PI);
    return clamp(got / max(openSky, 1e-5), 0.0, 1.0);
}
vec3 seaSkyLight(vec3 zenith) { return vec3(dot(zenith, vec3(0.2126, 0.7152, 0.0722)) * 0.35) + lights.ambient; }

// The water under the sheet, for a ray on its way down: shadeWater's numbers.
struct SeaColumn {
    vec3  light;  // the light on it (seaSkyLight)
    vec3  body;   // what it shows where no bed is in reach
    vec3  veil;   // how fast that builds up in front of a bed, per metre
    vec3  sigma;  // what it takes of the bed's light, per metre
    float sunWay; // 1: the way down through it counts as well as the way up
    float reach;  // m, past which no bed is looked for (0: at no depth)
    vec3  scatter;// of the light that comes in, the share the water turns back (0: clear water)
};
// Where the water has taken all but a twentieth of a bed's light in its clearest
// channel. The eye's ray looks for the bed further down (shadeWater); in a bounce
// the rest is not worth the ray.
float seaReach(vec3 sigma, float sunWay) {
    return 3.0 / ((1.0 + sunWay) * max(min(min(sigma.r, sigma.g), sigma.b), 1e-4));
}
SeaColumn seaColumn(MaterialDesc wm, vec3 V, vec3 skyLight) {
    SeaColumn c;
    c.light   = skyLight;
    c.body    = seaBody(wm, V, skyLight);
    const float ad = wm.attenuationDistance;
    c.veil    = vec3(ad > 0.0 ? 2.0 / ad : 0.0);
    c.sigma   = ad > 0.0 ? -log(max(wm.attenuationColor, vec3(1e-6))) / ad : vec3(0.0);
    c.sunWay  = 1.0;
    c.scatter = vec3(0.0);
    if (wm.scatterDistance > 0.0) {
        const vec3 s = wm.scatterColor / wm.scatterDistance;
        c.sigma   = max(c.sigma + s, vec3(1e-4));
        c.scatter = s / c.sigma;
    }
    c.reach = ad > 0.0 ? min(seaReach(c.sigma, 1.0), 6.0 * ad) : 0.0;
    return c;
}
// A bed `way` metres down the ray d: its light is dimmed by the return value, and
// `veil` is the column's own in front of it. It fades out over the last of the
// reach, as shadeWater's does.
vec3 seaBedSeen(SeaColumn c, vec3 d, float way, out vec3 veil) {
    veil = c.body * (vec3(1.0) - exp(-c.veil * way));
    return exp(-c.sigma * (way * (1.0 + c.sunWay * clamp(-d.y, 0.0, 1.0))))
         * (1.0 - smoothstep(0.7 * c.reach, c.reach, way));
}
// Milky water (a glacial fjord) lights up by itself: of the rays that go down,
// the share returned here ends in the water, which is then shaded as a diffuse
// body of `diff` at the surface (the sun's and the lamps' light, shadowed, and
// c.light). The rest go on to the bed. shadeWater peaks the sun's part along its
// beam; the mean over all the ways out, which is what a bounce wants, is the
// even one.
float seaScatterShare(SeaColumn c) { return clamp(dot(c.scatter, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0); }
vec3 seaScatterDiff(SeaColumn c, float share, float mirror, float way) {
    return c.scatter * (vec3(1.0) - exp(-c.sigma * way)) * ((1.0 - mirror) / max(share, 1e-4));
}

#endif// SEA_BOUNCE_GLSL
