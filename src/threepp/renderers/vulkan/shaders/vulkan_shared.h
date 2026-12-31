// Single source of truth for Vulkan renderer constants and the MaterialDesc
// layout. Included by VulkanRenderer.cpp (host) and by the Vulkan shaders
// (deferred_shade.comp, event_shade.comp, probe_update.comp, …) via glslang's
// `#extension GL_GOOGLE_include_directive`. Cross-language: the C++ compiler
// defines __cplusplus and sees the C++ branch; the GLSL preprocessor doesn't,
// so it sees the GLSL branch.
//
// Adding or removing a MaterialDesc field requires editing only this file —
// every consumer picks up the change through a clean rebuild. The
// static_assert in the C++ branch catches drift between the two structs.

#ifndef THREEPP_VULKAN_SHARED_H
#define THREEPP_VULKAN_SHARED_H

// Bindless material-texture array size. Must match descriptor pool size and
// `albedoMaps[kMaxMaterialTextures]` in every shader. Bumping requires a
// clean rebuild so every translation unit picks up the new size.
#define kMaxMaterialTextures 2048

// Emitter COVERAGE mode (emissive_lights.glsl): scenes with at most this many
// emissive INSTANCES get a per-light table behind the EmTri records and
// every light is sampled every time; above it the coherent NEE falls back to
// the global power-CDF pick. Host (buildAndUploadEmissiveTris) writes the
// table only under this cap; the shaders read it only under this cap.
#define kEmissiveCoverMaxLights 8
// Emitter RANGE gate (emissive_lights.glsl, emGateBound): the per-light table is
// written up to this many emissive instances, and a shaded point that no light
// can reach with a visible amount of light skips the emitter NEE altogether.
// Above it (Bistro's hundreds of lamps) there is no table and no gate.
#define kEmissiveGateMaxLights 64
// The LIGHT POINTS such a list has instead under Ray Reconstruction, and one of the
// coverage mode too (emissive_lights.glsl): the sets drawn a frame, and the points in one.
#define kEmPointSets 1024
#define kEmSetPoints 64
// A point's place is counted in this many steps an axis, 23 bits.
#define kEmPointSteps 8388607
// A light with fewer triangles than this is never shaded as a point proxy
// (emissive_lights.glsl; the host marks a coarse mesh under a map).
#define kEmProxyMinTris 32

// Shadow maps (VulkanRenderer::setShadowMode, ShadowMapPass): compile-time
// ceilings of the GpuShadowMapsUbo arrays. The sun takes up to four cascades;
// the lamp counts in use come from setShadowedLamps and stay under these.
#define kMaxShadowCascades 4
#define kMaxShadowSpots    8
#define kMaxShadowPoints   16

// Froxel volumetrics grid (froxel_grid.glsl): screen tiles across and down,
// then exponential view-distance slices. The host sizes the froxel scatter
// and LUT 3D images and the inject/integrate dispatches from these, and the
// shaders' kFroxelX/Y/Z are initialised from them. Each stays a multiple of
// the passes' local sizes (4x4x4 inject, 8x8 integrate), which the dispatches
// divide by. deferred_shade_10_lighting_utils.glsl and particle_light.comp
// write kFroxelZ out as the literal 64.0 in their half-texel shift.
#define kFroxelGridX 128u
#define kFroxelGridY 72u
#define kFroxelGridZ 64u

// How far a ray looks for something in the way of the sky (world units): what is
// farther off is a sky dome or a horizon, and the ambient lights pass it. One
// distance for the surfaces seen directly (rtao.comp) and for the probes, which
// answer for what is seen through glass and in mirrors.
#define kSkyReach 1.0e4

// TLAS instance visibility groups (VkAccelerationStructureInstanceKHR.mask).
// Opaque + alpha-CUTOUT instances carry kRayMaskOpaque; alpha-BLEND and
// transmissive instances (text decals, alpha quads, glass — anything whose
// MaterialDesc has alphaCutoff < 0 or transmission > 0, except water) carry
// kRayMaskAlpha INSTEAD. Pure-visibility occlusion queries (env/sky gather,
// GI bounces) trace with cullMask = kRayMaskOpaque and the shadow rays toward
// the lights, the emissive ones too, with kRayMaskShadow, so a decal's
// transparent quad never blocks light — the HW skips those instances entirely,
// no per-candidate alpha test needed. Every radiance/primary trace uses
// kRayMaskAll and sees every group that is drawn.
//
// kRayMaskNoShadow is the same idea for OPAQUE geometry that must not occlude:
// a first-person viewmodel (MeshEntry::camAttached — anything parented under
// the camera). It rasterizes, shades and reflects normally, but since no
// occlusion cullMask includes 0x04 it casts no shadow and blocks no sky/GI
// light — otherwise the sun paints a pair of floating hands and a gun on the
// ground beside the player.
// kRayMaskSensorOnly is geometry that exists FOR THE SENSORS and for nothing
// else: a surface baked out of a Gaussian-splat scan (threepp::splats::
// bakeSurface), which must return lidar ranges without appearing in the
// picture the splat rasterizer already draws there. No radiance trace includes
// it — that is what kRayMaskAll is for, the "everything the camera may see"
// mask that the primary/reflection/refraction traces use where they used to
// pass 0xFF. The LIDAR pass's cull mask holds it (0xEF) and is therefore the only
// consumer that sees the group. Instances carry mask 0 (hit by nothing) until
// VulkanRenderer::setSensorOnlySurfaces(true) opts the scene in.
// kRayMaskStandIn is an opaque caster that is not drawn: a level of detail that
// has faded out and goes on casting for what is drawn in its place, a flat
// picture that casts nothing (Object3D::rayShadowStandIn). The shadow rays toward
// the lights see it (kRayMaskShadow), and nothing else does: a mirror and a
// lidar have the picture alone. It has the bit from where it begins to fade
// out, beside kRayMaskOpaque for as long as it is the side the rays see.
// kRayMaskPlain stands beside kRayMaskOpaque on every other opaque instance: all
// that casts but the stand-ins, which is what the shadow ray of a flat picture
// takes, for it lies inside its own model (stand_in.glsl).
#define kRayMaskOpaque     0x01u
#define kRayMaskAlpha      0x02u
#define kRayMaskNoShadow   0x04u
#define kRayMaskSensorOnly 0x08u
#define kRayMaskStandIn    0x10u
#define kRayMaskPlain      0x20u
#define kRayMaskShadow     0x11u// what stops a light's shadow ray: opaque | stand-in
#define kRayMaskAll        0x07u

// Per-instance flag word — packed host-side (VulkanCoreIndirect.cpp) into
// DrawInfo.flags, carried through gbuffer_indirect.vert into the gbuffer IDs
// attachment's .z channel (rgba32ui; flags live in bits 0..7 and the
// semantic CLASS id in bits 8..15, bits 16..31 are zero). THE canonical bit
// layout; shader consumers go through the instance_flags.glsl accessors
// instead of raw masks. (Bit 2 was reserved for transmissive / thin-walled
// in an earlier design and never packed; it is virtualized geometry's now.)
#define kInstFlagWater       0x01u// DisplacedMesh (FFT water / displaced surface)
#define kInstFlagSplat       0x02u// Gaussian-splat pixel (composited by SplatPass,
                                  // not rasterized — its motion vector comes from
                                  // an alpha-weighted EXPECTED depth, so it is
                                  // exact for an opaque cloud and approximate
                                  // wherever several depths mix)
#define kInstFlagClusters    0x04u// drawn from a cluster cut this frame (virtualized geometry): its raster
                                  // surface may sit off the mesh the rays trace, which the shade's ray origins
                                  // allow for (deferred_shade_06_prologue_surface.glsl)
#define kInstFlagSkinned     0x08u// GPU-skinned mesh
#define kInstFlagDoubleSided 0x10u// Side::Double material (±N = same surface)
#define kInstFlagDeformer    0x20u// persistent per-frame deformer (tet soft body)
#define kInstFlagTexAnim     0x40u// per-frame texture animation (Material::textureAnimatedHint)
#define kInstFlagMoving      0x80u// moved-sticky (mirrors kGeomFlagMoved at draw
                                  // time). Makes the PREV ids texel self-describing for the
                                  // moving-mesh trailing-edge guards: prev ids .x indexes the
                                  // prev frame's draw list, so geoms[pid-1] reads the WRONG
                                  // entry after any topology renumber (tile streaming).

// Dithered LOD crossfade (Mesh::setFade, InstancedMesh::setFadeAt), packed
// host-side (VulkanRenderer::Impl::packLodFade) into the HIGH half of
// DrawInfo.flags, which the kInstFlag* byte and the class byte leave zero.
// gbuffer.frag reads it there and masks it off before the flags reach the IDs
// attachment, so ids .z keeps bits 16..31 zero. A zero half means no fade.
//   bit 31       the entry fades
//   bit 30       complement: drawn where the pixel's hash is AT OR ABOVE the
//                cut (plain: below it). A plain fade f and a complement fade
//                1 - f get the same cut, so the pair covers each pixel once.
//   bits 16..29  the cut, in kLodFadeSteps steps of the hash's range
#define kLodFadeActive     0x80000000u
#define kLodFadeComplement 0x40000000u
#define kLodFadeCutShift   16u
#define kLodFadeCutMask    0x3FFF0000u
#define kLodFadeSteps      16383u// odd: a pair's cut is never exactly half, so one side casts

// The visibility pass's picture of the triangles (gbuffer_vis.frag): the first number of a pixel is a draw record + 1, or
// with this bit a place in the visible clusters' list + 1.
#define kVisCluster        0x80000000u

// The deferred shade's ray-query categories (setCountRays; frame_timings
// rays_sun ... rays_other, in this order). Sun: the surface's direct light;
// soft sun: sunShadowVis's penumbra probe and refinement; GI: the gather, its
// bounces and their shadow rays; refl: reflections, refraction and their hits.
#define kRayCatSun     0u
#define kRayCatSoftSun 1u
#define kRayCatTrans   2u
#define kRayCatFog     3u
#define kRayCatGi      4u
#define kRayCatRefl    5u
#define kRayCatOther   6u
#define kRayCatCount   7u
// One more counter after the categories: the alpha-cutout texture tests the
// shadow rays' candidate hits paid (shadowOccludes), whatever the ray.
#define kRayCountAlphaTests 7u

// INDIRECT RAYS AND CUTOUTS: the GI bounce, the probe sweep and the AO rays
// can alpha-test a pure cutout's texels (VulkanRenderer::setIndirectOpaqueCutouts
// off; the shade's pc.flags bit 31, probe_update's bit 3). Such a ray passes at
// most this many transparent texels; the next one is taken as the hit, as a
// ray that deep in foliage is nearly always blocked further on (the shadow
// ray's cap reasons the same way).
#define kIndirectCutoutPassMax 8u
#define kRayCountSlots      8u
// The shade's ray-budget features, one bit each of the kRayBudget
// specialization constant (deferred_shade_00_common.glsl, constant_id 4):
// DeferredShade builds the permutation with only the bits of the knobs that
// are on, so with all of them at their defaults the driver drops their code
// and the kernel is the one these features were added to. The shade is at the
// register cap, where code it never runs still costs spills.
#define kRayBudgetCount   1u// setCountRays: rayCountSlot's atomics
#define kRayBudgetFog     2u// setFogMarchSteps != kFogMarchSteps or setFogMarchRtRange > 0: the UBO-driven march and its tail
#define kRayBudgetFogHalf 4u// the half-res march this frame (pc.flags bit 30): fogDirPrimary's taps
#define kRayBudgetSoftSun 8u// setSunSoftDistance > 0: sunShadowVis's coarse probe
#define kRayBudgetAll     15u
// setFogMarchSteps' default: the most shadow-traced steps of the sun's fog march.
#define kFogMarchSteps    12u

// THE SHADE BY PIXEL CLASS. shade_sort.comp puts every pixel of the frame into one of these classes and writes each
// class a list: the 8x8 tiles that are all its own, and its pixels in the others, 64 together. The deferred shade then
// draws list by list, each with a kernel of its own: the same source built with the class as a constant
// (src/CMakeLists.txt), so that it holds only what its class needs. A smaller kernel compiles in a fraction of the time
// and takes fewer registers from the rays in flight. The rules are in shade_sort.comp (classOf), and the host's, for
// which kernels a scene needs, in VulkanCoreImpl.hpp (noteShadeClass).
#define kShadeClassAll     0u// no class: the kernel that shades any pixel. Its list is kShadeKernelWaterHits'
#define kShadeClassSky     1u// the sky and unlit surfaces
#define kShadeClassMatte   2u// opaque and plain, too rough for a traced reflection
#define kShadeClassGlossy  3u// opaque and plain, with one. In the fast mode only what mirrors; the rest is matte there
#define kShadeClassWater   4u// a DisplacedMesh that transmits
#define kShadeClassSpecial 5u// the rest: glass, blends, coats, sheen, thin films, skin, hair. Its kernel shades matte
                             // and glossy pixels as well
#define kShadeKernelTrace  6u// not a class: the kernel that traces the plain pixels' bounce ray ahead of theirs (gi_trace.comp)
#define kShadeKernelWaterHits 7u// nor this: the fast mode's second water kernel, for the pixels the first leaves (WATER_FEELERS)
#define kShadeKernelCount  8u
// The lists the sort writes: one for each class, by its number, and in the fast mode two more for its metals, whose reflection has a
// ray of its own at every pixel (fast_metal.comp). The matte kernel draws the first, and the glossy one the second: the metals that
// are smooth enough to mirror.
#define kShadeListMetal       6u
#define kShadeListMetalMirror 7u
#define kShadeListCount       8u
#define kShadeListColumns  64u// workgroups side by side in the dispatch that draws a list, which is as deep as the list is
                              // long: a side has at most 65535 of them, and a 4K view twice as many tiles
#define kShadeListPacked   0x80000000u// on a list's entry: 64 pixels packed together, not a tile
#define kShadePackBlock    64u// a side of the blocks of the view, in pixels, that the pixels packed together come from
#define kShadePackGroups   71u// a block's room, in packs of 64: all its pixels, and a part-filled pack for each list
// A material with a map that says how much of the surface is there: its map (the alpha) or its alphaMap (the green).
// What alphaCutoff tests or blends by; without one the surface is whole.
#define MATERIAL_HAS_ALPHA(m) (m.albedoTexIndex >= 0 || m.alphaTexIndex >= 0)
// A material with something only the special class's kernel has. `m`: a MaterialDesc, here or on the host.
#define SHADE_SPECIAL_MATERIAL(m) (m.transmission > 0.0 || m.clearcoat > 0.0 || m.skin > 0.0 || m.hair > 0.0 || m.iridescence > 0.0 || m.sheenColor[0] != 0.0 || m.sheenColor[1] != 0.0 || m.sheenColor[2] != 0.0)

// Packed vertex data — BlasRecord::packedMask. Static geometry narrows its
// attribute and index buffers when its BLAS is built, and this word says
// which. It reaches the shaders twice: as DrawInfo.packedAttrs (the raster's
// fetches, vertex_fetch.glsl) and, shifted up by kGeomFlagPackedShift, inside
// GeometryDesc.flags (the ray hits' fetches, geometry_fetch.glsl and
// lidar.rchit).
#define kPackedNormal  0x1u// normals are oct-snorm16x2, one word a vertex
#define kPackedUv      0x2u// uvs are unorm16x2, one word a vertex
#define kPackedColor   0x4u// colours are unorm8x4, one word a vertex
#define kPackedIndex16 0x8u// the index buffer is uint16, two indices to a word
#define kPackedAll     0xFu
// DrawInfo.packedAttrs only: the uvs are an ocean's two offsets, four half floats to a vertex (water_displace.comp):
// the displacement it is drawn with and, past its rest point, the parcel of water that lies there (gFoamShift).
#define kDrawRestUv    0x10u

// DrawInfo.indexed: whether the draw goes through an index buffer, and which
// corner of a triangle its first vertex counts as (a drawRange may start
// anywhere), so that the vertex stage can tell a triangle's corners apart.
#define kDrawIndexed    0x1u
#define kDrawPhaseShift 1u// firstVertex % 3, two bits

// GeometryDesc.flags — one word per BLAS entry, written host-side (the scene
// build in VulkanCoreScene.cpp and the in-place republishes) and read by the
// ray-hit shaders. THE canonical bit layout: neither side writes a literal.
// A new bit is named here and added to the static_assert below, which fails
// the build when two names share a bit. Until 2026-10-09 "glow only" sat on
// the uint16-index bit, and the hits fetched vertices far out of bounds (a
// device loss, with no validation message).
#define kGeomFlagMoved         0x01u// sticky "recently moved", stamped per frame (the history
                                    // gates read it; a bare `!= 0` test on the word is wrong)
#define kGeomFlagPackedShift   1u   // bits 1..4 are packedMask, moved up past the bit above
#define kGeomFlagPackedNormal  (kPackedNormal  << kGeomFlagPackedShift)
#define kGeomFlagPackedUv      (kPackedUv      << kGeomFlagPackedShift)
#define kGeomFlagPackedColor   (kPackedColor   << kGeomFlagPackedShift)
#define kGeomFlagPackedIndex16 (kPackedIndex16 << kGeomFlagPackedShift)
#define kGeomFlagPackedAll     (kPackedAll     << kGeomFlagPackedShift)
#define kGeomFlagRtProxy       0x20u// the rays see a coarser proxy of this mesh (BlasRecord::
                                    // rtIndex, DisplacedMesh::rtProxyCells); shadeWater moves
                                    // its surface point onto the proxy before launching rays
#define kGeomFlagGlowOnly      0x40u// the emissive glows but is not a light
                                    // (setEmissiveCastsLight): it is not in the emitter list,
                                    // so a ray hit on it keeps its own emission
#define kGeomFlagIndexed       0x80u// the selected level has an index buffer (indexAddress);
                                    // else its vertices are a triangle soup
#define kGeomFlagVertexColor   0x100u// the material asked for vertex colours and the geometry
                                    // has them: the raster's DrawInfo and the ray hits
                                    // (fetchVertexColor) multiply the albedo by them
#define kGeomFlagMaterialShift 9u   // bits 9..31: the entry's record in the material table,
#define kGeomFlagMaterialMask  0xFFFFFE00u// mats[flags >> kGeomFlagMaterialShift], one record
                                    // per material (23 bits)

// GeometryDesc as 32-bit words, for the shaders that read nothing of it but
// the entry's material index and instance colour (gbuffer.frag,
// shadow_depth.frag, event_shade.comp, the deferred filters) and so declare
// the buffer as a plain uint array rather than pull in the 64-bit addresses.
// VulkanCoreImpl.hpp pins these numbers to the host struct.
#define kGeomDescWords         16u// sizeof(GeometryDesc) / 4
#define kGeomDescColorWord     10u// offsetof(GeometryDesc, instanceColor) / 4, three floats
#define kGeomDescFlagsWord     13u// offsetof(GeometryDesc, flags) / 4

#ifdef __cplusplus
// Disjoint names sum to their union; a shared bit makes the sum larger.
static_assert((kPackedNormal + kPackedUv + kPackedColor + kPackedIndex16) == kPackedAll &&
              (kPackedNormal | kPackedUv | kPackedColor | kPackedIndex16) == kPackedAll,
              "kPacked*: two names share a bit, or kPackedAll does not cover them.");
static_assert(((kLodFadeActive | kLodFadeComplement | kLodFadeCutMask) & 0xFFFFu) == 0u &&
              (kLodFadeCutMask >> kLodFadeCutShift) == kLodFadeSteps &&
              (kLodFadeCutMask & (kLodFadeActive | kLodFadeComplement)) == 0u,
              "kLodFade*: the fade must sit above the flag and class bytes, and the cut field hold kLodFadeSteps.");
static_assert((kGeomFlagMoved + kGeomFlagPackedAll + kGeomFlagRtProxy + kGeomFlagGlowOnly + kGeomFlagIndexed +
               kGeomFlagVertexColor) ==
              (kGeomFlagMoved | kGeomFlagPackedAll | kGeomFlagRtProxy | kGeomFlagGlowOnly | kGeomFlagIndexed |
               kGeomFlagVertexColor),
              "GeometryDesc.flags: two kGeomFlag* names share a bit.");
static_assert(((kGeomFlagMoved | kGeomFlagPackedAll | kGeomFlagRtProxy | kGeomFlagGlowOnly | kGeomFlagIndexed |
                kGeomFlagVertexColor) &
               kGeomFlagMaterialMask) == 0u &&
              (kGeomFlagMaterialMask >> kGeomFlagMaterialShift) == 0x007FFFFFu,
              "GeometryDesc.flags: a kGeomFlag* bit reaches into the material index.");
#endif

// Ocean cascade-1 sample-domain rotation. The mid cascade carries only a few
// dozen Fourier modes per axis (band-passed to λ ∈ [tileSize2, tileSize1 / 6]),
// so its tile repeats as a visible axis-aligned plaid across the ocean.
// Rotating WHERE cascade 1 is sampled (domain q = R·worldXZ) turns its
// repeat lattice diagonal — decorrelated from cascade 0's wind-aligned
// pattern and from its own crest direction — which breaks the periodicity
// perception without changing the wave statistics. The spectrum's windTheta
// is compensated host-side (+kOceanCascade1RotTheta) so the waves still
// PROPAGATE along the world wind direction; only the lattice rotates.
//
// Consumers that sample cascade 1 must all agree: water_displace.comp,
// foam_crest.comp (via ocean_cascade.glsl) and the CPU mirror
// DisplacedMesh::sampleHeight. Height is a scalar (rotate the sample point
// only); horizontal displacement is a vector (rotate the sampled (dx,dz)
// BACK into world by the inverse rotation).
//
// θ = atan(1/2) ≈ 26.565°; sin = 1/√5, cos = 2/√5 — kept as literals so the
// C++ and GLSL sides fold identical values.
#define kOceanCascade1RotTheta 0.4636476090008061f
#define kOceanCascade1RotSin   0.4472135954999579f
#define kOceanCascade1RotCos   0.8944271909999159f

// Crest foam (foam_crest.comp). A texel of
// the foam texture is a water parcel, named by its rest position q. Each frame
//   F = max(F * exp(-dt / tau), max * clamp((threshold - J) / ramp, 0, 1))
// with J the Jacobian of the drawn map, from the exact derivative fields of
// cascades 0 and 1 (no stencil); threshold, ramp and the shortest wave that
// counts are DisplacedMesh::kFoldFoam*. F is the level of a layer of foam
// (ocean_foam_cover.glsl).
//  - max: the level on a breaking crest. Above 1 no hole in the foam is open
//    to the water; 1.2 hides 86 % of it. Higher keeps a cap a closed white
//    slab for as long as tau * ln(max), tens of metres behind a fast crest.
//  - tau: the e-folding time of the foam a breaker leaves. Field studies
//    give a whitecap's foam area a few seconds (Callaghan, Deane, Stokes
//    and Ward 2012, JGR 117); 2.5 s is inside that.
#define kOceanCrestFoamMax       1.2f
#define kOceanCrestFoamTau       2.5f

#ifdef __cplusplus

#include <cstdint>

namespace threepp::vulkan_pt {

    struct MaterialDesc {
        float albedo[3];
        float roughness;
        float metalness;
        float emissive[3];
        float emissiveIntensity;
        int32_t albedoTexIndex;
        int32_t roughnessTexIndex;
        int32_t metalnessTexIndex;
        int32_t normalTexIndex;
        float normalScale[2];
        float alphaCutoff;
        float transmission;
        float ior;
        int32_t transmissionTexIndex;
        float clearcoat;
        float clearcoatRoughness;
        int32_t clearcoatTexIndex;
        int32_t clearcoatRoughnessTexIndex;
        float attenuationColor[3];
        float attenuationDistance;
        int32_t emissiveTexIndex;
        float specularIntensity;
        float specularColor[3];
        float sheenColor[3];
        float sheenRoughness;
        // Side enum (matches threepp::Side): 0 = Front, 1 = Back, 2 = Double.
        // Drives the ray-hit pass-through gate in lidar.rchit / probe_update.comp
        // (wrong-side hits skip the surface)
        // and the raster gbuffer cull mode (BACK / FRONT / NONE respectively).
        int32_t sideMode;
        float uvTransform[9];
        int32_t occlusionTexIndex;
        float uvTransformNormal[9];
        float uvTransformRoughMetal[9];
        float uvTransformEmissive[9];
        float uvTransformOcclusion[9];
        float uvTransformClearcoat[9];
        float uvTransformClearcoatRough[9];
        float uvTransformTransmission[9];
        float iridescence;
        float iridescenceIOR;
        float iridescenceThicknessNm;
        float thickness;
        int32_t thinWalled;// 1 when thickness is 0 (set on the host, never by the user)
        // Tiled world-anchored detail albedo (MaterialWithDetailMap):
        // LINEAR-space texture, 0.5 = neutral; gbuffer.frag modulates the
        // base albedo by mix(1, 2*detail, strength*fade). -1 = none.
        // Raster primary visibility only — ray-hit shading skips it.
        int32_t detailTexIndex;
        float detailRepeat;  // repeats per world meter (worldPos.xz anchored)
        float detailStrength;// 0..1
        // Detail NORMAL + ROUGHNESS layer (shares detailTexIndex's world-XZ
        // stochastic projection). -1 = none. Raster G-buffer only.
        int32_t detailNormalTexIndex;
        float detailNormalScale;  // tangent xy perturbation scale
        float detailRoughStrength;// 0..1 roughness modulation strength
        // MeshStandardMaterial::ripples: > 0 = the rotor downwash's rings on
        // this surface's G-buffer normal, scaled by it (gbuffer.frag,
        // downwash.glsl). 0 = off. Took the old pad word: no layout change.
        float ripples;
        // Foliage translucency / two-sided subsurface (MaterialWithTranslucency):
        // strength 0..1 + tint. Where the leaf is seen, deferred_shade adds a
        // wrap back-light + forward-scatter sun term (leafGlow) and the gather
        // the light from behind it (gLeafSides); a GI, probe or path tracer's ray
        // that ends on it takes the light it passes on (leaf_light.glsl). The lidar
        // skips it.
        // translucency == 0 → bit-exact no-op for all existing content.
        float translucencyColor[3];
        float translucency;
        // Terrain splat shading (MaterialWithTerrainMaps). Raster G-buffer
        // only. terrainWeightTexIndex >= 0 marks a terrain material:
        //   • terrainNormalTexIndex — WORLD-space normal map (mesh UVs);
        //     replaces the interpolated vertex normal so tiles of different
        //     LOD shade identically at shared borders (mips band-limit it).
        //   • weight map (mesh UVs) selects up to four repeating band sets
        //     (albedo overlay w/ height in A + normal/roughness), world-XZ
        //     anchored, stochastic-tiled + triplanar, height-blended. Band
        //     base roughness REPLACES material roughness where bands cover.
        int32_t terrainWeightTexIndex; // -1 = not a terrain material
        int32_t terrainNormalTexIndex; // -1 = keep vertex normals
        float terrainBandStrength;     // 0..1 albedo-overlay modulation
        float terrainNormalScale;      // band tangent perturbation scale
        float terrainRoughStrength;    // 0..1 band roughness modulation
        float terrainHeightBlend;      // height-blend sharpness (0 = linear)
        // MaterialWithEnvMap::envMapIntensity (MeshStandardMaterial's
        // env_map_intensity in Python). Scales the ENVIRONMENT-lit terms of
        // this material where it is the PRIMARY surface: the reflection ray's
        // env-miss radiance, the split-sum env specular, and the diffuse
        // env-ambient gather. Direct lights, probe GI and geometry hits are
        // NOT scaled — this is an IBL knob, not an exposure. 1.0 = unscaled,
        // which is what every material that never sets it carries.
        float envMapIntensity;
        // MaterialWithAoMap::aoMapIntensity (glTF occlusionTexture.strength),
        // read with occlusionTexIndex: gbuffer.frag stores (1 - ao.r) x this
        // in the G-buffer, and the deferred shade takes it off the indirect
        // light of the PRIMARY surface. 1 for a material without an aoMap.
        float aoMapIntensity;
        int32_t terrainBandAlbedoTex[4]; // -1 = band inert
        int32_t terrainBandNormalTex[4]; // -1 = no relief for that band
        float terrainBandRepeat[4];      // repeats per world metre
        float terrainBandRough[4];       // base roughness per band
        // Volume IN-SCATTER (MaterialWithAttenuation::scatterColor/Distance).
        // scatterDistance is the mean free path in metres, 1/sigma_s;
        // 0 = OFF and the shader keeps the pure-absorption arithmetic
        // bit-for-bit. Read by the deferred WATER body only.
        float scatterColor[3];
        float scatterDistance;
        // The ground's far tint (MaterialWithTerrainMaps::terrainBandFarTint,
        // terrainFarStart / terrainFarEnd): rgb per band, the multiply that
        // band's share of the albedo takes with distance from the eye, from
        // terrainFarStart metres on, in full at start + 1 / terrainFarInvRange.
        // terrainFarInvRange 0 = off (the terrainFarTint function below
        // returns 1). gbuffer.frag and the path tracer's surface.
        float terrainBandFarTint[12];
        float terrainFarStart;
        float terrainFarInvRange;
        // MeshStandardMaterial::flow: running water whose mesh carries its
        // velocity in uv2 and its foam in uv.x. gbuffer.frag carries the
        // normal map along the velocity (two phases of flowPeriod s at
        // flowTile m a tile, clock flowTime) and whitens the foam toward
        // flowFoamAlbedo; deferred_shade takes flowFoam x the foam (left in
        // the G-buffer's uv .x) off the transmission. flow 0 = off.
        float flow;
        float flowTile;
        float flowPeriod;
        float flowTime;
        float flowFoam;
        float flowFoamAlbedo;
        // Hair cards (MaterialWithHair): 0 = not hair; 0..1 the share of the hair
        // shading (gbuffer.frag stores the strand's direction, deferred_shade's
        // evalLight, shadowVis and the GI gather read it).
        float hair;
        // Skin (MaterialWithSkin): 0 = not skin; 0..1 the share of the skin
        // shading (gbuffer.frag stores the curvature in the albedo's .a, where
        // the metalness was; deferred_shade's evalLight and the back-lit term
        // read it). skinScatter scales the profile's distances (1 = human skin).
        float skin;
        float skinScatter;
        // Material::fog false: 1 = the air medium (scene.fog, scene.heightFog) and
        // the underwater murk leave this surface's own light alone (three.js's
        // material.fog = false: a sky dome, a backdrop), 0 = fogged, as every
        // record that never sets it is. What an additive or alpha blend lets
        // through keeps its fog, and ParticleField volumes and the cloud layer
        // in front still apply. The host leaves it 0 on real glass, whose shade
        // cannot tell its own light from what it transmits (deferred_shade.comp,
        // the surface fog).
        float unfogged;
        // MaterialWithAlphaMap: its green (the channel three.js reads) times
        // the map's alpha is the coverage the alpha tests and the blends go by
        // (MATERIAL_HAS_ALPHA, hit_fetch.glsl materialAlphaAt). -1 = none.
        int32_t alphaTexIndex;
        float uvTransformAlpha[9];
    };

    // Catches silent layout drift: if any field is added/removed/reordered
    // above, the size changes and this fires. Update the GLSL `MaterialDesc`
    // mirror below to match before bumping the expected size.
    static_assert(sizeof(MaterialDesc) == 752,
                  "MaterialDesc size changed - update the GLSL mirror in this file too.");
}

#else  // GLSL

struct MaterialDesc {
    vec3  albedo;
    float roughness;
    float metalness;
    vec3  emissive;
    float emissiveIntensity;
    int   albedoTexIndex;
    int   roughnessTexIndex;
    int   metalnessTexIndex;
    int   normalTexIndex;
    vec2  normalScale;
    float alphaCutoff;
    float transmission;
    float ior;
    int   transmissionTexIndex;
    float clearcoat;
    float clearcoatRoughness;
    int   clearcoatTexIndex;
    int   clearcoatRoughnessTexIndex;
    vec3  attenuationColor;
    float attenuationDistance;
    int   emissiveTexIndex;
    float specularIntensity;
    vec3  specularColor;
    vec3  sheenColor;
    float sheenRoughness;
    // 0 = Front (cull back), 1 = Back (cull front), 2 = Double (no cull).
    int   sideMode;
    mat3  uvTransform;
    int   occlusionTexIndex;
    mat3  uvTransformNormal;
    mat3  uvTransformRoughMetal;
    mat3  uvTransformEmissive;
    mat3  uvTransformOcclusion;
    mat3  uvTransformClearcoat;
    mat3  uvTransformClearcoatRough;
    mat3  uvTransformTransmission;
    float iridescence;
    float iridescenceIOR;
    float iridescenceThicknessNm;
    float thickness;
    int   thinWalled;// 1 when thickness is 0 (set on the host, never by the user)
    int   detailTexIndex;// tiled world-anchored detail albedo; -1 = none
    float detailRepeat;  // repeats per world meter (worldPos.xz anchored)
    float detailStrength;// 0..1
    int   detailNormalTexIndex;// detail normal+roughness; -1 = none
    float detailNormalScale;   // tangent xy perturbation scale
    float detailRoughStrength; // 0..1 roughness modulation strength
    float ripples;             // downwash rings on the G-buffer normal; 0 = off
    vec3  translucencyColor;// foliage two-sided subsurface tint
    float translucency;     // 0 = off
    int   terrainWeightTexIndex;// terrain band-weight map; -1 = not terrain
    int   terrainNormalTexIndex;// world-space normal map; -1 = vertex normals
    float terrainBandStrength;  // 0..1 albedo-overlay modulation
    float terrainNormalScale;   // band tangent perturbation scale
    float terrainRoughStrength; // 0..1 band roughness modulation
    float terrainHeightBlend;   // height-blend sharpness (0 = linear)
    float envMapIntensity;      // IBL scale for this material as PRIMARY surface; 1 = unscaled
    float aoMapIntensity;       // occlusionTexIndex's strength (glTF occlusion strength)
    ivec4 terrainBandAlbedoTex; // per-band overlay (A = height); -1 = inert
    ivec4 terrainBandNormalTex; // per-band normal/roughness; -1 = none
    vec4  terrainBandRepeat;    // repeats per world metre
    vec4  terrainBandRough;     // base roughness per band
    vec3  scatterColor;         // single-scattering albedo weight per channel
    float scatterDistance;      // mean free path (m), 1/sigma_s; 0 = no in-scatter
    vec3  terrainBandFarTint[4];// per band: the albedo multiply the ground takes far from the eye
    float terrainFarStart;      // metres from the eye where the tint begins
    float terrainFarInvRange;   // 1 / (end - start); 0 = no far tint
    float flow;                 // running water (velocity in uv2, foam in uv.x); 0 = off
    float flowTile;             // metres per normal-map tile
    float flowPeriod;           // seconds per phase
    float flowTime;             // the clock (s)
    float flowFoam;             // share of the transmission full foam takes
    float flowFoamAlbedo;       // the foam's albedo (linear grey)
    float hair;                 // hair cards: 0 = not hair, 0..1 the hair shading's share
    float skin;                 // skin: 0 = not skin, 0..1 the skin shading's share
    float skinScatter;          // skin: the profile's distances x this (1 = human skin)
    float unfogged;             // Material::fog false: 1 = the air and murk leave its own light alone, 0 = fogged
    int   alphaTexIndex;        // alphaMap: its green is coverage; -1 = none
    mat3  uvTransformAlpha;
};

// The ground's far tint: the multiply on a terrain material's albedo `dist`
// metres from the eye, where its band weights are w4. Each band's share goes
// to its own tint and the share no band covers (roads: weights baked to
// zero) keeps the macro colour; smoothstep over the range. 1 when off.
vec3 terrainFarTint(vec3 tint[4], float start, float invRange, vec4 w4, float dist) {
    const float t = clamp((dist - start) * invRange, 0.0, 1.0);
    if (t <= 0.0) return vec3(1.0);
    const float sum  = w4.x + w4.y + w4.z + w4.w;
    const vec3  full = (w4.x * tint[0] + w4.y * tint[1] + w4.z * tint[2] + w4.w * tint[3]
                        + vec3(max(1.0 - sum, 0.0))) / max(sum, 1.0);
    return mix(vec3(1.0), full, t * t * (3.0 - 2.0 * t));
}

#endif  // __cplusplus

// ── ShadePush ───────────────────────────────────────────────────────────────
// The ONE push-constant block for the deferred-shade pipeline family
// (deferred_shade, cluster_build, froxel_inject, froxel_integrate,
// cloud_march, cloud_shadow — all created against the same 84-byte push
// range in DeferredShade::createPipeline). Each pass reads the fields it
// needs and leaves the rest zero; the host fills the struct by NAME
// (DeferredShade.cpp), so there is no positional index to drift between
// C++ and GLSL. Every member is a 4-byte scalar, so the C++ layout, std430
// and scalar block layout agree byte-for-byte (static_assert below).
//
// flags bits (DeferredShade::shadePush):
//     0  shadows
//     1  RT env-visibility (AO/GI)
//     2  denoise
//     3  ReSTIR DI
//     4  a lighting view other than Final is shown (setLightingView)
//   5-6  G-buffer MSAA code (0 = 1x, 1 = 2x, 2 = 4x)
//     7  dispatch B runs this frame
//     8  froxel LUT valid this frame
//     9  the fast mode (setFastMode), for shade_sort.comp; the kernels have kFastMode
//    10  solid display-referred background (sky store skips the pre-exposure)
//    11  a ParticleField density volume is live
//    12  a baked splat reflection volume is live (PRIMARY view only, see
//        DeferredShade::DispatchParams::splatVolume)
//    13  histories cleared (the froxel passes get this bit too)
//    14  free
//    15  ray-free sky term beyond the coarsest probe cascade
//        (THREEPP_VK_PROBE_FAR)
// 16-19  cutout ray cap (0 = off; see shadowVis)
// 20-27  the distance from the eye the cap holds from, in 4 m steps
//    28  unlit surfaces take the volumetric in-scatter (setUnlitFogScatter)
//    29  the sun march's shadow rays take cutouts as opaque
//        (setFogShadowOpaqueCutouts)
//    30  the sun's fog march ran at half resolution (setFogMarchHalfRes)
//    31  the GI bounce and the AO rays alpha-test cutouts (set while
//        setIndirectOpaqueCutouts is off; rtao.comp is pushed this bit alone)
// cloud_sky.comp takes the whole word as its count of history frames.
//
// NO default member initializers on the C++ side: `ShadePush p{};` must
// zero-fill, exactly like the positional `uint32_t pc[19] = {}` blocks it
// replaced, so passes that leave a field unset push the same bytes.

#ifdef __cplusplus
namespace threepp::vulkan {
    struct ShadePush {
        uint32_t envMipCount;      // PMREM mip levels (>= 1); shade + cloud ambient LOD
        uint32_t width;            // deferred render extent (== G-buffer extent)
        uint32_t height;
        uint32_t flags;            // bit table above
        uint32_t frame;            // frame/sample index — temporal jitter seeds
        uint32_t emissiveCount;    // # emissive triangles (0 = none)
        float emissiveTotalPower;  // emissive power-CDF total (denominator)
        float fireflyClamp;        // luminance cap for emissive NEE (large = disabled)
        float oceanFineTileSize;   // FFT fine-cascade tile (m); 0 = no ocean fine normal
        float oceanFoamTileSize;   // the crest foam texture's extent (m); 0 = no ocean
        float volDensity;          // spot-beam scattering σ (1/m); 0 = beams off
        float volAniso;            // Henyey-Greenstein g for the beam phase
        float starIntensity;       // procedural sky star field; 0 = off
        float camDelta;            // camera WORLD translation this frame (m)
        float camRot;              // camera forward-direction change this frame (rad)
        float timeSec;             // wall-clock seconds (fps-independent drift)
        float sunTanHalfAngle;     // tan(sun angular RADIUS); 0 = hard 1-ray shadow
        uint32_t clusterLightCount;// # lights in the cluster buffer (0 = none)
        uint32_t shadeMode;        // 0 = dispatch A; 1 = MSAA per-sample dispatch B
        uint32_t preExpBits;       // float-bits pre-exposure baked into sceneHdr stores
        float lodTolPx;            // pixels the raster surface of a virtualized mesh may sit off the traced one; 0 = none
        float oceanWindTheta;      // DisplacedMesh::Params::windTheta: the whitecaps' foam is drawn out along it
        float oceanPlume;          // the share of the deep water a fresh breaker's bubbles hide
        float historyCap;          // temporal histories no longer than this (frames) while the environment moves; 0 = no cap
        uint32_t sortAddr[2];      // shade_sort.comp's buffer; 0 = one thread a pixel over the whole view
        uint32_t riverNetAddr[2];  // river_net.comp's map of the light under running water; 0 = none this frame
        uint32_t sortClass;        // the kShadeClass* whose list this dispatch draws; shade_sort.comp: its step, 0 or 1
    };
    static_assert(sizeof(ShadePush) == 116,
                  "ShadePush size changed - update the GLSL mirror in this file "
                  "(the push range in DeferredShade::createPipeline is its size).");
}

#else  // GLSL

struct ShadePush {
    uint  envMipCount;
    uint  width;
    uint  height;
    uint  flags;
    uint  frame;
    uint  emissiveCount;
    float emissiveTotalPower;
    float fireflyClamp;
    float oceanFineTileSize;
    float oceanFoamTileSize;
    float volDensity;
    float volAniso;
    float starIntensity;
    float camDelta;
    float camRot;
    float timeSec;
    float sunTanHalfAngle;
    uint  clusterLightCount;
    uint  shadeMode;
    uint  preExpBits;
    float lodTolPx;
    float oceanWindTheta;
    float oceanPlume;
    float historyCap;
    uvec2 sortAddr;
    uvec2 riverNetAddr;
    uint  sortClass;
};
// Every consumer declares:
//   layout(push_constant) uniform Pc { ShadePush pc; };
// so field access stays `pc.<field>`, unchanged from the old inline blocks.

#endif  // __cplusplus

#endif  // THREEPP_VULKAN_SHARED_H
