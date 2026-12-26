#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : enable

// Path-traced LIDAR — closest-hit shader.
//
// Evaluates the LIDAR equation in back-scatter form using a proper
// Cook-Torrance microfacet BRDF evaluated at the back-scatter geometry
// (sensor = transmitter = receiver, so L = V):
//
//     I = P_tx · f_back · cos θ · η(r) / r²
//
//     f_back = albedo·(1-metal)/π  +  F·D·V_smith   (V = height-correlated
//              Smith GGX visibility at NoV = NoL = cos θ; see below)
//
// where
//   P_tx     = `laserPower` push constant (transmitter power, arbitrary unit)
//   D        = GGX normal distribution evaluated at H=N (the back-scatter
//              direction puts the half-vector parallel to the surface normal
//              when the beam strikes head-on, and ~off-axis as θ grows)
//   F        = Schlick Fresnel at cos θ (metals use albedo as F0)
//   cos θ    = beam · surface-normal (also N·H here, since H ≡ surface
//              tangent of the back-scatter geometry)
//   η(r)     = exp(-2σ_ext r)  Beer-Lambert round-trip atmospheric extinction
//   r        = slant range from sensor to hit point
//
// Then divided by `invReferenceIntensity` so a perpendicular 1.0-albedo
// surface at the reference range reads as 1.0 in the output.
//
// Why this matters for chrome:
//   roughness 0.05 → α² ≈ 6e-6 → D peak ≈ 5e4 at θ=0 and crashes to
//   ~0 by θ ≈ 5°. Real chrome saturates a LIDAR detector at perpendicular
//   incidence and returns essentially nothing elsewhere — that's the
//   "specular flash + huge dropout" signature automotive LIDAR engineers
//   spend years compensating for. Matte concrete (roughness 0.95) has a
//   flat D term, contributes almost entirely through the diffuse lobe,
//   and returns a smooth moderate-intensity surface — the bright stable
//   floor every LIDAR loves.
//
// Transmission (glass) reduces back-scatter proportionally — the fraction
// that transmits through escapes to the next surface. Multi-return handling
// for translucent layers is a future extension; this version reports the
// strongest single return.

#include "vulkan_shared.h"
#include "lidar_shared.h"

#include "geometry_fetch.glsl"// GeometryDesc, gfetch*, the buffer references

layout(set = 0, binding = 1, scalar) readonly buffer GeomDescBuf {
    GeometryDesc geoms[];
};
layout(set = 0, binding = 2, scalar) readonly buffer MatDescBuf {
    MaterialDesc mats[];
};
layout(set = 0, binding = 7) uniform sampler2D albedoMaps[kMaxMaterialTextures];
#include "hit_fetch.glsl"// fetchUvAt, fetchVertexColor, hitTex

layout(push_constant) uniform Pc {
    uint  numBeams;
    float maxRange;
    float laserPower;
    float invReferenceIntensity;
    float atmosphericExtinction;
    float detectorThreshold;
    uint  rngSeed;
    uint  maxReturns;
    uint  _pad0;
    uint  _pad1;
} pc;

struct Payload {
    vec3  hitPos;
    vec3  hitNormal;
    float distance;// in: the beam's range up to this leg; out: this leg's length
    float intensity;
    int   instanceId;
    // Fraction of incoming power that continues past this hit.
    // 0 → opaque (rgen stops); > 0 → rgen multiplies throughput by this
    // and re-traces from just past the hit point.
    float continueFraction;
};
layout(location = 0) rayPayloadInEXT Payload pl;

hitAttributeEXT vec2 bary;

void main() {
    const uint instId = uint(gl_InstanceCustomIndexEXT);
    const float rangeBefore = pl.distance;
    const GeometryDesc geom = geoms[instId];
    // The material's table record with the entry's instance colour on the
    // albedo (deferred_shade_00_common's entryMat).
    MaterialDesc mat = mats[geom.flags >> kGeomFlagMaterialShift];
    precise vec3 tinted = mat.albedo * geom.instanceColor;

    // The maps and the vertex colours, at the finest mip: roughness in green,
    // metalness in blue, transmission in red. glTF sets the metalness factor
    // to 1 and says in the map what is not metal.
    const vec2 uv = fetchUvAt(int(instId), gl_PrimitiveID, bary);
    mat.albedo       = hitTex(mat.albedoTexIndex, mat.uvTransform, uv, tinted) *
                       fetchVertexColor(int(instId), gl_PrimitiveID, bary);
    mat.roughness    = hitTex(mat.roughnessTexIndex, mat.uvTransformRoughMetal, uv, vec3(mat.roughness)).g;
    mat.metalness    = hitTex(mat.metalnessTexIndex, mat.uvTransformRoughMetal, uv, vec3(mat.metalness)).b;
    mat.transmission = hitTex(mat.transmissionTexIndex, mat.uvTransformTransmission, uv, vec3(mat.transmission)).r;

    const uint primId = uint(gl_PrimitiveID);

    // Resolve the three vertex indices of the hit triangle. kGeomFlagPackedIndex16:
    // packed static geometry stores uint16 indices, two per word.
    uint i0, i1, i2;
    if ((geom.flags & kGeomFlagIndexed) == 0u) {
        i0 = primId * 3 + 0;
        i1 = primId * 3 + 1;
        i2 = primId * 3 + 2;
    } else if ((geom.flags & kGeomFlagPackedIndex16) != 0u) {
        IndexBuf ib = IndexBuf(geom.indexAddress);
        const uint base = primId * 3;
        i0 = (ib.i[(base + 0) >> 1] >> (((base + 0) & 1) << 4)) & 0xFFFFu;
        i1 = (ib.i[(base + 1) >> 1] >> (((base + 1) & 1) << 4)) & 0xFFFFu;
        i2 = (ib.i[(base + 2) >> 1] >> (((base + 2) & 1) << 4)) & 0xFFFFu;
    } else {
        IndexBuf ib = IndexBuf(geom.indexAddress);
        i0 = ib.i[primId * 3 + 0];
        i1 = ib.i[primId * 3 + 1];
        i2 = ib.i[primId * 3 + 2];
    }

    // Fetch object-space positions and derive the face normal. A LIDAR
    // bounces off the actual surface plane — we deliberately do NOT use
    // smooth-shading per-vertex normals here; using face normals matches
    // real-sensor behaviour and avoids the "fake interpolated detail"
    // that smooth normals would inject into the intensity term.
    PosBuf vb = PosBuf(geom.vertexAddress);
    const vec3 p0 = vec3(vb.p[i0 * 3 + 0], vb.p[i0 * 3 + 1], vb.p[i0 * 3 + 2]);
    const vec3 p1 = vec3(vb.p[i1 * 3 + 0], vb.p[i1 * 3 + 1], vb.p[i1 * 3 + 2]);
    const vec3 p2 = vec3(vb.p[i2 * 3 + 0], vb.p[i2 * 3 + 1], vb.p[i2 * 3 + 2]);

    const vec3 nObj = cross(p1 - p0, p2 - p0);
    // Degenerate triangles (collinear verts) produce a zero cross. Bail
    // with a no-hit signal — the rgen treats negative distance / negative
    // instanceId as a miss.
    if (dot(nObj, nObj) < 1e-20) {
        pl.instanceId = -1;
        pl.distance   = 0.0;
        pl.intensity  = 0.0;
        return;
    }

    // The normal from the edges as they stand in the world, so a mesh stretched
    // along one axis has the normal of the surface it shows (turning the
    // object's own by the matrix is right for a uniform scale only).
    const mat3 objToWorld = mat3(gl_ObjectToWorldEXT);
    vec3 nWorld = normalize(cross(objToWorld * (p1 - p0), objToWorld * (p2 - p0)));

    // Two-sided: flip the normal so it points toward the incoming ray.
    // sideMode 1 (Back-only) or 2 (Double) lets the sensor see back-faces
    // (e.g. the inside of a thin wall) and still get a valid intensity.
    const vec3 dWorld = gl_WorldRayDirectionEXT;
    float cosTheta = -dot(dWorld, nWorld);
    if (cosTheta < 0.0) {
        nWorld   = -nWorld;
        cosTheta = -cosTheta;
    }
    cosTheta = clamp(cosTheta, 0.0, 1.0);

    // Behind glass the beam comes in legs. What comes back to the sensor
    // spreads, and is attenuated, over the whole range, not over the last leg.
    const float r        = rangeBefore + gl_HitTEXT;
    const vec3  hitWorld = gl_WorldRayOriginEXT + gl_HitTEXT * gl_WorldRayDirectionEXT;

    // ── Back-scatter BRDF (Cook-Torrance @ L = V) ─────────────────────
    // Diffuse lobe: Lambert, view-independent. Albedo damped by metalness
    // (metals route their energy through the specular F·D term) AND by
    // transmission — diffuse return comes from sub-surface scattering,
    // which doesn't happen on clear glass / water, so transmissive
    // materials lose the diffuse path entirely.
    const vec3 diffuse = mat.albedo
                       * (1.0 - mat.metalness)
                       * (1.0 - mat.transmission)
                       * (1.0 / 3.14159265);

    // Specular lobe via GGX D evaluated at the back-scatter half-vector,
    // which equals the surface tangent of the incident beam (so N·H = cos θ).
    // α is clamped above zero so perfect mirrors don't explode to inf, but
    // the floor is *much* higher for transmissive surfaces. Visual rendering
    // intentionally sets water-like materials to very low roughness (e.g.
    // ocean uses 0.04) to keep the specular highlight crisp; LIDAR back-
    // scatter at that roughness would only fire on near-perfect perpendicular
    // hits and miss every wave surface that isn't aimed exactly at the sensor.
    // Real water has sub-mesh capillary-chop micro-roughness (~0.15-0.2 eff)
    // that the visual material doesn't model, so we approximate it here
    // with a heavier α floor for transmissive surfaces.
    const float baseAlpha = mat.roughness * mat.roughness;
    const float floorAlpha = (mat.transmission > 0.5) ? 0.04 : 2.0e-4;
    const float alpha    = max(baseAlpha, floorAlpha);
    const float a2       = alpha * alpha;
    const float NoH      = cosTheta;
    const float denomTr  = NoH * NoH * (a2 - 1.0) + 1.0;
    const float D        = a2 / (3.14159265 * denomTr * denomTr);

    // Schlick Fresnel; F0 = 0.04 for dielectrics, albedo for metals.
    const vec3  F0       = mix(vec3(0.04), mat.albedo, mat.metalness);
    const float fOneM   = pow(1.0 - cosTheta, 5.0);
    const vec3  F        = F0 + (vec3(1.0) - F0) * fOneM;

    // Microfacet specular at back-scatter: D · F · V with V the
    // height-correlated Smith GGX visibility (G2 folded together with the
    // 1/(4·NoV·NoL) denominator). At back-scatter NoV = NoL = cos θ, so
    //
    //     V = 0.25 / (cos θ · sqrt(cos²θ·(1-α²) + α²))
    //
    // For α → 0 this is exactly the old un-shadowed 1/(4cos²θ), so smooth
    // chrome behaves as before. The term earns its keep at grazing: without
    // shadowing-masking the returned intensity CLIMBS back up past ~80°
    // incidence (measured 0.017 at 55° but > 0.16 at 85° on a flat panel),
    // handing every closed body a bright silhouette rim no shaping can
    // remove — an artifact, not physics. With V the full lidar equation
    // I ∝ D·F·V·cosθ decays monotonically to zero at grazing, as a real
    // detector sees.
    //
    // IMPORTANT: the specular term is NOT damped by (1 - transmission).
    // Fresnel reflection IS the fraction that doesn't transmit, by
    // definition — so for water at near-perpendicular incidence we still
    // return ~2-4% to the detector, and that fraction grows toward 100%
    // at grazing incidence (Schlick's pow(1-cosθ, 5) term). Damping
    // specular by (1 - T) on top of Fresnel would double-discount and
    // make every water surface invisible to the LIDAR.
    const float vDen     = cosTheta * sqrt(cosTheta * cosTheta * (1.0 - a2) + a2);
    const float Vis      = 0.25 / max(vDen, 1e-6);
    const vec3  specular = D * F * Vis;

    const vec3  fBack    = diffuse + specular;

    // Near-IR LIDAR detectors don't resolve colour — use Rec. 709 luminance.
    const float rho      = 0.2126 * fBack.r + 0.7152 * fBack.g + 0.0722 * fBack.b;

    // Beer-Lambert round-trip atmospheric extinction.
    const float atm = exp(-2.0 * max(0.0, pc.atmosphericExtinction) * r);

    // LIDAR equation, normalised by the reference intensity. The cos θ
    // here is the projected-area term (irradiance on the surface); the
    // BRDF f_back already encodes the directional reflectance.
    float I = pc.laserPower * rho * cosTheta * atm / max(r * r, 1e-6);
    I *= pc.invReferenceIntensity;
    I = clamp(I, 0.0, 1.0);

    // Throughput continuing past this surface for multi-return walks.
    // For an opaque hit (transmission = 0) the beam terminates here.
    // For transmissive media (clear glass / water) the fraction that
    // didn't reflect at the Fresnel boundary keeps going; we approximate
    // that as transmission · (1 - F_lum) where F_lum is the luminance of
    // the Schlick Fresnel vector. The rgen will multiply this into its
    // running throughput before recording subsequent returns.
    const float F_lum     = 0.2126 * F.r + 0.7152 * F.g + 0.0722 * F.b;
    const float continueT = mat.transmission * max(0.0, 1.0 - F_lum);

    pl.hitPos           = hitWorld;
    pl.hitNormal        = nWorld;
    pl.distance         = gl_HitTEXT;
    pl.intensity        = I;
    pl.instanceId       = int(instId);
    pl.continueFraction = continueT;
}
