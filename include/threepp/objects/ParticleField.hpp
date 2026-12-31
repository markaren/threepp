// ParticleField — a scene object whose particle count the CPU never walks.
//
// The thesis, one level above GrassMesh: the renderer recognises the type, so
// a field of 300k particles is exactly ONE MeshEntry and ONE EntrySpan. Every
// per-frame CPU loop in the Vulkan backend (lean matrix refresh, frustum cull,
// motion matrices, indirect build, TLAS instance fill) is O(entries), so a
// field costs O(1) per frame whatever its capacity — which is the entire point.
// An InstancedMesh of the same 300k grains pays ~0.2-0.5 µs of entry
// bookkeeping per instance per frame plus ~22 MB/frame of DrawInfo / motion /
// TLAS-instance uploads; a ParticleField pays neither.
//
// The positions live on the device. The CPU knows the CAPACITY and nothing
// else: liveness, radius and (later) orientation all ride in the position
// buffer or in optional device-side side buffers, and the per-particle work is
// done by shaders that dispatch over a CPU-constant domain.
//
// ── ON GL ────────────────────────────────────────────────────────────────────
// GLRenderer draws two things of this type, and they divide by ownership:
//
//   • The BILLBOARDS of an Ownership::Renderer field. That emitter is closed form,
//     so the vertex shader evaluates it per slot and the particles are where the
//     Vulkan backend has them, with the same streaks, colours, fades, lighting and
//     camera follow.
//   • The DENSITY of an Ownership::HostRing field: a flame, smoke, dust. The CPU
//     has the positions, so the CPU splats them (on the thread pool, whenever a
//     submit() changed them), and a full-resolution pass marches the grids of all
//     such fields together: emission, lamps, the sun with its shadow map and the
//     medium's own shadow, the sky's light, up to the depth of the scene. A
//     resolution-96 field of 50k particles takes about 2 ms of the CPU per submit.
//
// Not on GL:
//
//   • MeshRepr, and the density of an Ownership::Renderer field. A field that hands
//     over from proxies to quads with distance (BillboardRepr::lodNear) draws quads
//     all the way in.
//   • EmitterParams::surface. Particles fall through what they would land on.
//   • glow, softDistance, the volume terms, Downwash; Config::attributes on sprites.
//   • A medium's shadow on the surfaces round it, and its image through glass.
//   • Interop fields, GridSmoke and GridLiquid. Grains a simulation owns are an
//     InstancedMesh there, measured at 500k moving ones.
//
// The sprites' `fog` applies to Scene::fog. Into a linear render target (an EffectComposer) the
// sprites join the scene's light as they do on Vulkan. Drawn straight to the screen
// each is tone-mapped on its own and blended as a picture: a dense, bright cloud
// burns to white sooner, and thin alpha-over sprites show less over dark ground.
//
// ── OWNERSHIP: WHO WRITES THE POSITIONS ──────────────────────────────────────
// Two modes are implemented, and they divide the API cleanly in half. Calling
// one mode's half on the other mode's field THROWS rather than silently doing
// nothing — a field whose positions never arrive renders an empty scene, and
// that is a bug worth an exception at the call site instead of a debugging
// session at the capture.
//
//   Ownership::HostRing  — the CPU owns the positions. submit() memcpys them
//     into a ring of kFramesInFlight + 1 host-visible buffers (the ring exists
//     because a HOST write races an in-flight read). Its half of the API is
//     submit() / setLiveCount(); setEmitter() and setEmitterTime() throw.
//
//   Ownership::Renderer  — the GPU owns the positions. A threepp compute pass
//     (particle_emit.comp) writes ONE device-local position buffer and its
//     prevPositions sibling at the head of every frame, from the closed-form
//     trajectory EmitterParams describes. Nothing crosses the bus per frame and
//     the CPU never walks a particle. Its half of the API is setEmitter() /
//     setEmitterTime(); submit() throws.
//
//   Ownership::Interop   — a FOREIGN DEVICE API owns the positions. The
//     renderer allocates the field's positions as an EXPORTABLE dedicated
//     allocation and hands the OS handle to the application
//     (VulkanRenderer::enableParticleFieldInterop), which imports it into CUDA
//     and does one cuMemcpyDtoD per frame straight out of its sim — for PhysX
//     PBD that is PxParticleBuffer::getPositionInvMasses(), and ParticlePos is
//     byte-identical to PxVec4 by design, so the copy is a memcpy with no
//     repack and no host round trip. Its half of the API is setLiveCount() plus
//     the renderer-side enable; submit() and setEmitter() throw.
//
//     ── THE ACCEPTED TRADE: AN INTEROP FIELD IS NOT REPRODUCIBLE ────────────
//     GPU PhysX is not bit-deterministic — its solver's atomics and its
//     work partitioning both reorder run to run — so a field whose positions
//     come out of one FORFEITS the byte-reproducibility contract every other
//     mode holds. Two runs of the same scene with the same seed will differ,
//     and no amount of care in this class can prevent it, because the bytes
//     are authored on the other side of the import.
//
//     Use it for SIM-COUPLED CONTENT ONLY — grains on a belt, debris, a
//     fluid — where the sim IS the truth being rendered. Weather (snow, rain,
//     embers, dust) stays on Ownership::Renderer's analytic emitter for
//     exactly this reason: it is a closed form, it is reproducible, and it
//     costs nothing on the bus either. Sensor goldens over an Interop field
//     must be tolerance gates, never byte compares.
//
//     Everything derived from the emitter's closed form is also unavailable
//     here — age fade, size taper, colour ramp, surface landing — because
//     there is no closed form to evaluate. An Interop field is positions, a
//     radius and an orientation set, and that is the whole model.
//
// setOrientations() belongs to NEITHER half: an orientation set is authored
// once with the field and is orthogonal to who advances the positions, so a
// Renderer field may still carry one.
//
// ── PHASE STATE ──────────────────────────────────────────────────────────────
// MeshRepr (one indirect draw of a proxy per particle), DensityRepr (a
// world-anchored sigma_t volume, with an optional blackbody emission ramp) and
// BillboardRepr (one indirect draw of a vertex-less camera-facing quad per
// particle, ADDITIVE and unlit — see the struct) are live. TracedRepr is
// stored and consumed by nothing.
//
// ── CHURN CONTRACT (read before calling create) ──────────────────────────────
// A field is created ONCE at its final capacity and is never resized: there is
// no setCapacity, and there never will be. Creating or destroying a field is a
// STRUCTURAL scene change — full entry re-expansion, a vkDeviceWaitIdle, and a
// cleared TAA history — so a field that is spawned and dropped per burst costs
// far more than the particles it draws. Park instead: a field with
// liveCount == 0 stays in the scene and costs one entry. If a field must grow,
// it is a new field and the application pays the rebuild knowingly. (Same cost
// model, and the same reason for stating it here, as
// SplatCloud::setSubmitRanges.)

#ifndef THREEPP_PARTICLEFIELD_HPP
#define THREEPP_PARTICLEFIELD_HPP

#include "threepp/constants.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace threepp {

    class DisplacedMesh;
    class Texture;

    // Byte-identical to physx::PxVec4 and to GLSL `vec4` under scalar layout.
    // This identity is the whole point: the CUDA device-to-device copy from
    // PxParticleBuffer::getPositionInvMasses() is a straight memcpy with no
    // repack, and the host path below is a single memcpy for the same reason.
    struct ParticlePos {
        float x, y, z;
        // PhysX writes invMass here. ParticleField REINTERPRETS it per
        // Config::wSemantic:
        //   WSemantic::InvMass (default) → radius comes from uniformRadius
        //   WSemantic::Radius            → w IS the world radius
        // A slot with w < 0 is DEAD under either semantic. There is no separate
        // liveness buffer: one buffer, one rule, and every consumer (expansion,
        // AABB write, density scatter, billboard) tests the same predicate.
        float w;
    };
    static_assert(sizeof(ParticlePos) == 16, "ParticlePos must be 16 B / stride 16");

    class ParticleField: public Mesh {

    public:
        enum class WSemantic : std::uint32_t { InvMass = 0, Radius = 1 };
        enum class Ownership : std::uint32_t { Interop, HostRing, Renderer };

        struct Config {
            std::uint32_t capacity      = 0;    // fixed for life; see the churn contract
            Ownership     ownership     = Ownership::HostRing;
            WSemantic     wSemantic     = WSemantic::InvMass;
            // The world radius the MeshRepr proxy geometry is authored at.
            // Under WSemantic::InvMass, w is PhysX's inverse mass and says
            // nothing about size, so the proxy draws at scale 1 and this value
            // is what the later representations (AABB dilation, billboard size,
            // density kernel) use. Under WSemantic::Radius, w IS the world
            // radius and the proxy scales by w / uniformRadius.
            float         uniformRadius = 0.01f;
            bool          orientations  = false;// allocate the snorm16x4 buffer
            // ── PER-PARTICLE APPEARANCE (plans/particle-volumetric-sprites R2) ─
            // Allocate ONE device buffer of capacity * 16 B holding a vec4 per
            // particle: rgb = linear HDR radiance, a = the parcel's MEDIUM
            // WEIGHT — the share of DensityRepr::sigmaPerParticle it deposits
            // into the density volume (1 = the old every-slot-equal body; the
            // phase-2 alpha-over coverage reads the same number). It rides the
            // POSITIONS' path exactly — same exportable
            // flags under Ownership::Interop, same export call, same per-frame
            // snapshot — so a mode where positions are safe and attributes are
            // not cannot exist by construction.
            //
            // Under HostRing / Renderer the v1 contract is WRITE-ONCE
            // (setAttributes, mirroring setOrientations): a per-frame host ring
            // for colours is scope this slice does not carry, and the demo that
            // needs colours every frame is on the interop leg.
            //
            // BillboardRepr reads it INSTEAD of the colorHot/colorCool ramp
            // when it is present (R3) — one scheme or the other, never a blend.
            bool          attributes    = false;
            // ── Ownership::HostRing: the STABLE SLOT promise ────────────────
            // The host declares that index i names the SAME particle in every
            // submit — a fixed pool written in place, dead slots left in the
            // buffer with w < 0, no compaction between frames. It costs the
            // host nothing to say so when it is already true, and it buys the
            // one thing a host-driven field otherwise cannot have: the previous
            // ring slot becomes a genuine prevPositions buffer, so
            // BillboardRepr::stretchSeconds (the velocity streak) works here
            // exactly as it does for a Renderer field. Without it (pos -
            // prevPos) would be the difference between two UNRELATED particles
            // and the field would streak in every direction at once.
            //
            // A newly spawned slot has one frame of stale prevPos, because the
            // slot's previous occupant is what the previous submit left there;
            // the streak is bounded by BillboardRepr::stretchMax and is meant
            // to be spent under a spawn fade-in. The renderer also drops the
            // stretch for any frame whose two ring slots are not CONSECUTIVE
            // submits (a frame the host skipped, a field just created) rather
            // than smearing over a two-frame or backwards displacement — the
            // sprite is simply round that frame.
            //
            // Ignored under Ownership::Renderer (which has real prevPositions)
            // and under Ownership::Interop (whose slots are snapshots of a
            // foreign buffer this class cannot make promises about).
            bool          hostStableSlots = false;
        };

        // Representations. Each is opt-in, each is independently costed, and
        // each exists because a sensor can see it. MeshRepr, DensityRepr and
        // BillboardRepr are live; TracedRepr is stored and consumed by nothing
        // — see the PHASE STATE block at the top of this header.
        struct MeshRepr {// granular
            std::shared_ptr<BufferGeometry> geometry;// the per-particle proxy
            std::shared_ptr<Material>       material;// ONE material for the field
            // ── F4: distance LOD, the FAR half of the split ─────────────────
            // Beyond this many metres from the camera the proxy collapses onto
            // its own centre (zero area, no fragments, no deferred shade) and
            // the BILLBOARD representation is expected to take over — see
            // BillboardRepr::lodNear, which is the complementary gate on the
            // same field. 0 = no LOD, every live particle rasterises, which is
            // exactly the pre-F4 behaviour.
            //
            // The collapse is a per-vertex predicate rather than a compaction:
            // a field is ONE indirect draw of `liveCount` instances and there
            // is no free list to compact against, so what LOD buys is the
            // fragment and deferred-shade cost of distant proxies (the 5M snow
            // bench put 11 of 16.8 ms exactly there) and not their vertex cost.
            float lodFar = 0.f;
            // Metres of soft ramp below lodFar, over which the proxy shrinks to
            // nothing instead of vanishing on one frame. A hard cut pops; a
            // shrink under a billboard that is fading IN over the same band is
            // invisible.
            float lodFade = 0.f;
            // ── F4: the NEAR cull ───────────────────────────────────────────
            // Particles closer to the camera than this shrink away. A 1.6 cm
            // flake 40 cm from the lens covers ~100 px and reads as a floating
            // crystal — the "scale outlier" of the F3 snow capture, which is a
            // PROXIMITY artefact and not (as first suspected) an emitter size
            // hash that can overshoot: `size * (1 + sizeJitter * rndS)` is
            // bounded by construction. A real camera cannot resolve a flake
            // inside its near focus either, so shrinking it out is the honest
            // fix. 0 = off.
            float nearCull = 0.f;
            bool enabled = false;
        };
        // Sparse emissive spray: embers, sparks, rain streaks, fireflies.
        //
        // ── F3 SCOPE: ADDITIVE AND UNLIT ────────────────────────────────────
        // One indirect draw of (4 vertices x liveCount) per field, composited
        // in the post-upscaler overlay slot. Two things are deliberately NOT
        // done and are not oversights:
        //
        //   • NO PER-QUAD LIGHTING. The ParticleSprites billboards run
        //     particle_light.comp, which casts an RT shadow ray and walks the
        //     cluster list per particle. For emissive content that is µs-class
        //     work to answer a question whose answer does not matter — an
        //     ember IS a light source, and the light an emitter casts on the
        //     world is its own PointLight (FireEffect's), through the ordinary
        //     deferred path. Normal-blend billboards, which DO want it, are a
        //     later slice.
        //   • NO SORT. Addition commutes, so the frame buffer holds the same
        //     sum whatever order the quads arrive in. `blending` is therefore
        //     ignored in this phase and every field billboard draws additive;
        //     when normal blend lands it must reuse SplatPass's deterministic
        //     radix sort rather than grow a second one.
        struct BillboardRepr {
            // Optional. MODULATES the procedural sprite (rgb tint x alpha
            // coverage); null binds a 1x1 white default, so the untextured
            // look is the shipped one and needs no asset.
            std::shared_ptr<Texture> texture;
            Blending blending  = Blending::Normal;// ignored in the additive slice
            float    sizeScale = 1.f;             // multiplies the particle radius

            // Linear HDR radiance at age 0 and at end of life. The default is
            // the blackbody arc a cooling ember actually walks — white-hot
            // yellow into deep red — so an ember field with no colour authoring
            // still reads as fire rather than as orange dots.
            Color colorHot{1.00f, 0.72f, 0.34f};
            Color colorCool{1.00f, 0.16f, 0.02f};
            float intensity = 1.f;// HDR scale on both colours

            // 0 = a tight spark, 1 = a broad glow. Shapes the radial falloff.
            float softness = 0.45f;
            // Weight of the fixed tight core term (t^9) the falloff adds under
            // the softness-shaped skirt. The core is what keeps a few-pixel
            // ember from reading as a soft blob — but it plants a 1-2 px hard
            // dot at every sprite's centre REGARDLESS of drawn radius, and in
            // a dense field of big soft smoke sprites those dots are speckle
            // that only averages away at particle counts fill-rate cannot
            // afford (measured: the prop-wash far wake mottles at 2M and needs
            // 5M to smooth with the core on). Softness deliberately does not
            // reach this term, so a field of large parcels turns it down here.
            // 0.85 is the pre-knob constant: the default is byte-identical to
            // every field authored before the knob existed.
            float coreWeight = 0.85f;
            // Brightness over life: (1 - ageFrac)^fadePower. > 1 holds the
            // spark bright and drops it late, which is what a burning ember
            // does; the age is re-derived from the emitter's closed form, so
            // this only does anything on an Ownership::Renderer field.
            float fadePower = 1.6f;
            // Per-particle brightness spread, hashed. Real embers are not N
            // identical lamps, and this is the whole cost of saying so.
            float brightJitter = 0.45f;
            // Radius over life: r *= (1 - sizeTaper * ageFrac). A cooling ember
            // gets smaller, not bigger.
            float sizeTaper = 0.55f;

            // ── Velocity stretch (rain) ─────────────────────────────────────
            // Seconds of travel to smear the quad over, along the particle's
            // own screen-projected velocity. The velocity is FREE and exact: a
            // Renderer field's emit dispatch already wrote f(t) and f(t - dt),
            // so (pos - prevPos)/dt is the analytic answer with no extra state.
            // 0 = a round sprite. A 9 m/s raindrop crosses ~20 px per frame and
            // reads as HAIL without this.
            float stretchSeconds = 0.f;
            // Cap, in multiples of the radius. A fast particle near the near
            // plane projects to an arbitrarily long segment, and one 2000-px
            // streak across the frame is a bug the eye reads instantly.
            float stretchMax = 24.f;
            // ── F4: the SCREEN-SPACE streak cap ─────────────────────────────
            // stretchMax is expressed in radii, i.e. in WORLD units, so it caps
            // a streak's length in metres and says nothing about how many
            // PIXELS that becomes. The nearest drop in a field the camera
            // stands inside is metres closer than the rest, so it projects its
            // (correctly capped) 12 cm to a bright bar across a quarter of the
            // frame — the "one anomalously bright near streak per frame" the F3
            // sequence shows. This is the cap in the domain the defect lives
            // in: a fraction of the frame HEIGHT, applied in NDC. 0 = off.
            float stretchMaxScreen = 0.f;

            // ── F4: near fade ───────────────────────────────────────────────
            // Fade the sprite out below this camera distance, in metres, over
            // the whole [0, nearFade] band. Additive quads compound with
            // proximity in two ways at once — coverage grows as 1/d^2 and the
            // streak grows as 1/d — so the closest particle in a field the
            // camera stands inside is the brightest thing on screen by a wide
            // margin, whatever the authored intensity is. 0 = off.
            float nearFade = 0.f;
            // ── Soft particles: the depth fade ──────────────────────────────
            // A quad that passes through the scene is cut by the depth test
            // along a straight line, and a big soft sprite (a dust puff, a
            // smoke parcel) shows it as a ruler edge where it meets the
            // ground. With this > 0 the sprite's coverage ramps to zero as it
            // approaches what is behind it, over this many metres of VIEW-SPACE
            // depth: coverage *= smoothstep(0, 1, (scene - sprite) /
            // softDistance), so the intersection is a gradient and the host no
            // longer has to lift its sprites clear of the surface. Both
            // compositing modes, and the glow leg too, so a halo never lights
            // the part of a sprite the fade removed.
            //
            // The scene depth is the one the quads are tested against (the
            // overlay prepass at the display extent; a secondary view's own
            // G-buffer depth), so render scale and upscaling do not move the
            // ramp. Gaussian splats are not in it: a sprite fades against
            // meshes only. 0 (the default) is off and the exact pre-knob
            // output: no depth pass runs and the fragment branch is not taken.
            float softDistance = 0.f;
            // ── Fog on the sprites ──────────────────────────────────────────
            // The share of the camera leg's medium (scene.fog and scene.heightFog,
            // and the underwater murk) that dims this field's sprites: their
            // light is taken down by exp(-fog x the leg's optical depth). 1 (the
            // default) is the physical answer and the exact pre-knob output; 0
            // leaves them unfogged, as Material::fog = false leaves a mesh. In
            // between is for sky-scale sprites (a flash lighting a cloud base
            // kilometres away): the sky behind them is fogged as a sky, by a
            // horizon band and not by its distance, while a sprite 3 km out in
            // a haze of 0.002 1/m keeps exp(-6) of its light at fog 1, and
            // about half of it at fog 0.1.
            float fog = 1.f;
            // ── F4: distance LOD, the NEAR half of the split ────────────────
            // Quads CLOSER than this many metres collapse to zero area, on the
            // understanding that MeshRepr is drawing that particle as a solid
            // proxy there (MeshRepr::lodFar is the complementary gate). Both
            // read the same position buffer in the same frame, so the split
            // costs no CPU, no second field and no compaction. 0 = off, i.e.
            // the quad is drawn at every distance.
            float lodNear = 0.f;
            // Metres of ramp above lodNear over which the quad fades IN, so it
            // arrives as the mesh proxy is shrinking out over the same band.
            float lodFade = 0.f;

            // ── F4: bloom, without re-entering the upscaler domain ──────────
            // > 0 renders this field a SECOND time into a small offscreen HDR
            // target, runs the shared bloom_down/up pyramid on that target
            // alone and composites the result additively in the same overlay
            // slot the quads land in. The value scales the radiance written to
            // the glow target, so a field can bloom harder or softer than its
            // own sprite is bright.
            //
            // 0 (the default) skips the whole chain — no target is allocated,
            // no pass is recorded, no pixel changes. Weather fields want that:
            // 300k rain streaks have nothing to bloom and the chain is a pure
            // cost. Sparks want the opposite.
            float glow = 0.f;
            // Bright-pass knee for this field's own pyramid, in the same linear
            // HDR domain the sprite writes.
            //
            // 0 (the default) means NO bright pass and no firefly suppression,
            // and that is the right default here rather than a lazy one: the
            // glow target contains only this field's emissive quads, so every
            // pixel in it is already "the highlight". Switching the scene
            // pyramid's first-level behaviour on instead Karis-suppresses a
            // 3-px spark — it is a firefly by construction — and then
            // thresholds what is left to nothing. Raise it only when a field
            // wants its DIM particles left out of its own halo.
            float glowThreshold = 0.f;

            // ── F5: the splash ring ─────────────────────────────────────────
            // When EmitterParams::Surface::splashSeconds is on, a landed
            // particle's quad stops facing the camera and lies FLAT in the
            // world XZ plane, drawn as an expanding annulus. This is the
            // annulus width as a fraction of the ring's own radius: 1 is a
            // filled disc, 0.3 is a rim. Nothing here turns the splash on —
            // that is the emitter's business, and this shader only draws what
            // the emitter wrote into w.
            float splashRingWidth = 0.30f;

            // ── 4c: the SPRITE slice — alpha-over, and lit ──────────────────
            // Two opt-in flags that together turn this representation from
            // "emissive dot" into "a parcel of water/dust the sun shines on".
            // Both default OFF and the additive path is byte-identical when
            // they are: the pipeline, the vertex maths and the fragment output
            // all branch on them and nothing else changes.
            //
            // alphaOver: composite premultiplied SRC_ALPHA-over instead of
            // ONE/ONE. An additive sprite can only ever ADD light, so a white
            // puff over a bright sky is invisible and the same puff over a dark
            // hull is a lamp — the two failures that make additive dots read as
            // a snow flurry rather than as water. Alpha-over OCCLUDES, which is
            // what a chunk of aerated water does.
            //
            // ORDER. This pass sorts nothing (that is still true): draws are
            // issued in field order and, within a field, instances in SLOT
            // order, which Vulkan's primitive-order guarantee makes the blend
            // order too. So a host that wants correct alpha-over submits its
            // particles back-to-front — which for a few hundred sprites is one
            // argsort. Documented rather than solved, deliberately: a device
            // radix sort (SplatPass's) is the answer at 10^5 sprites, and this
            // slice is for 10^2.
            bool alphaOver = false;
            // lit: per-vertex radiance = colour x (ambient + sun x phase(V.L))
            // from the SCENE's sun and ambient, filled engine-side (the same
            // one-sun policy the deferred path follows). Still not a lighting
            // path — no shadow ray, no cluster walk, no per-fragment work: one
            // Henyey-Greenstein lobe per particle, which is what makes a sheet
            // of spray FLARE when the lens looks through it into the sun and go
            // grey when the sun is behind the camera.
            bool lit = false;
            // HG asymmetry for that lobe. ~0.3-0.4 is the forward-ish, still
            // half-isotropic scattering of a water parcel; 0 is isotropic.
            float litPhaseG = 0.35f;
            // An ambient radiance FLOOR, added to the scene's own summed
            // AmbientLights in the same linear units. Not a scale on them: an
            // IBL-lit scene usually carries no AmbientLight at all (the env map
            // is the ambience, and this pass cannot sample it), so scaling zero
            // would leave the shaded side of every sprite black. This is the
            // one number that says how dark that side is allowed to get.
            float litAmbient = 0.2f;
            // Master coverage scale in alphaOver mode: the sprite's own alpha,
            // before the procedural/texture falloff. Ignored when additive
            // (there `intensity` is the only knob and coverage is folded into
            // the radiance).
            float opacity = 1.0f;
            // Read the attribute buffer's ALPHA as each sprite's own coverage,
            // multiplying opacity, in alphaOver mode: the use the attribute
            // layout reserved its a for. A simulation can then thin a parcel
            // out as it ages or spreads without one field per age band. OFF by
            // default, so a field whose a carries only a medium weight keeps the
            // coverage it had. Needs Config::attributes; ignored when additive.
            bool attributeCoverage = false;

            // ── VOLUMETRIC TRANSPORT (plans/particle-volumetric-sprites R4/R5) ─
            // The sprite carries the IMAGE; the field's own DensityRepr volume
            // carries the LIGHT TRANSPORT. Two short fixed-step marches of that
            // volume per sprite — one toward the camera, one toward the sun —
            // turn a flat additive projection into something with dust lanes and
            // a lit rim, and cost no sort, because both factors depend only on
            // the sprite's OWN position and so leave the blend commutative.
            //
            //   rgb = attr.rgb * intensity
            //       * pow(T_cam, volumeExtinction)
            //       * mix(1, T_sun * (volumeAmbient + volumeSunGain * HG(V.L)),
            //             volumeShadow)
            //
            // BOTH DEFAULT TO 0 AND 0 IS AN EXACT NO-OP: the shader takes a
            // uniform branch around both marches, and a field that leaves them
            // alone renders the bits it did before this existed — the same
            // discipline as DensityRepr::emissiveIntensity. When either is on
            // and the field has no DensityRepr, a 1x1x1 dummy volume binds and
            // the factor is exactly 1; nothing crashes and nothing asks.
            //
            // volumeExtinction is an EXPONENT on the transmittance rather than a
            // linear mix, so 1 is the physically honest answer and >1 is the
            // "more dust" grade a shot usually wants without re-authoring
            // DensityRepr::sigmaPerParticle (which the deferred fog march also
            // reads, and which therefore cannot be pushed for the sprites alone).
            float volumeExtinction = 0.f;
            // 0 = unshadowed (the pre-change look), 1 = fully replace the
            // sprite's own radiance with the sun term. A mix rather than a
            // multiply because an emissive nebula is not only reflecting the key.
            float volumeShadow = 0.f;
            // Let the SCENE shadow the sprites, not only the field's own dust.
            // One ray query per particle toward the sun against the scene's
            // acceleration structure, folded into the same T_sun the volume
            // march produces: a wake under a ship's counter goes dark, a wake
            // in open water does not change at all.
            //
            // OFF by default and read only when volumeShadow > 0, so no field
            // that existed before this flag renders one bit differently. Needs
            // VK_KHR_ray_query; on a device without it the sun term is silently
            // the volume-only one it always was.
            //
            // WATER IS NOT AN OCCLUDER here. The renderer's acceleration
            // structure carries water on the opaque visibility mask (its light
            // transport is volumetric, not a pass-through surface), so a naive
            // query would shadow every submerged particle with the sea above
            // it; the ray steps past water hits and stops at the first thing
            // that is not one. Glass and blended geometry are culled outright,
            // exactly as they are for every other occlusion query here.
            bool sunGeometryShadow = false;
            // What the shadowed side sits at, so nothing in the volume goes
            // black — the litAmbient argument applied to the 3D transport.
            float volumeAmbient = 0.25f;
            // Scale on the sun's own contribution through T_sun. Unitless: it
            // multiplies the HG lobe, not a radiance, because the sprite's
            // colour IS its radiance here.
            float volumeSunGain = 1.0f;

            bool enabled = false;
        };
        // Dense dust / smoke. The field is scattered ONCE per frame into a
        // world-anchored 3D density volume that every view's froxel pass then
        // samples (plan §3.3): the per-particle cost is one splat, independent
        // of screen coverage and independent of how many cameras look at it.
        //
        // ── PHASE 2 API ADDITION (the plan's struct has no bounds member) ────
        // The volume needs a world box and a voxel count, so §3.3's "sized per
        // field from its configured world bounds" is spelled out here:
        //
        //   center/halfExtent — the WORLD-space axis-aligned box the volume
        //     covers, i.e. [center - halfExtent, center + halfExtent]. World,
        //     not field-local, because the volume is shared across views and
        //     across fields; the field's own matrixWorld is applied to the
        //     PARTICLES on the way in (exactly as the mesh representation
        //     applies it), so a parented field still lands in the right box.
        //     Both may be changed per frame — the volume is re-scattered from
        //     scratch every frame, so moving the box is free.
        //   resolution — voxels per axis. LATCHED at the first frame the
        //     representation is enabled and never changed afterwards: the
        //     image is allocated once and never resized (the same fixed-size
        //     contract as the position ring). Clamped to [8, 256]; 128 is
        //     8 MB of r32ui.
        //
        // Density is quantised: a voxel accumulates fixed-point sigma_t with
        // 12 fractional bits (quantum 1/4096 per metre) so the accumulation is
        // an INTEGER add and therefore associative — which is what makes two
        // renders of the same scene byte-identical. See particle_density.glsl.
        struct DensityRepr {// dense dust / smoke
            float sigmaPerParticle = 1.f;// sigma_t contributed by one particle
            Color albedo{1.f, 1.f, 1.f};
            float anisotropy = 0.f;      // HG g for THIS medium
            Vector3       center{0.f, 0.f, 0.f};   // world centre of the volume
            Vector3       halfExtent{5.f, 5.f, 5.f};// world half-size per axis
            std::uint32_t resolution = 128;        // voxels/axis; latched at first enable
            bool          enabled    = false;

            // ── EMISSION (fire) — plans/particle-atmosphere.md F-A ───────────
            // A flame is emission-dominated, and emission at a sample point is
            // sigma(x) * L_e(x). sigma is ALREADY marched by the dust path, so
            // fire needs NO second volume: make L_e an analytic function of the
            // normalised HEIGHT inside this field's box — a blackbody ramp,
            // hot at the bottom, cooling into the smoke line — and the flame's
            // SHAPE comes from the particle distribution while its COLOUR
            // structure comes from the ramp. (A per-particle temperature
            // channel, for real combustion sims, is deliberately v2: the
            // analytic ramp covers authored fire and costs one vec4.)
            //
            // emissiveIntensity == 0 is the exact no-op: the shader takes a
            // uniform branch around the whole emissive path, so a pure dust
            // field renders the same bits it did before emission existed.
            //
            // A SOLVED field (GridSmoke) has that v2 channel and takes no ramp:
            // its temperature is the solver's own, voxel by voxel, turned into
            // kelvin by GridSmoke::temperatureScale, so its soot glows where
            // the fire made it hot and goes dark as it cools (from 1000 K down
            // to 700 K, around the Draper point, its glow fades out:
            // particle_density.glsl). tempBottomK, tempTopK and tempFalloff are
            // not read for it.
            float emissiveIntensity = 0.f;  // HDR radiance scale of a 2000 K flame;
                                            // ACES/AgX wants tens, not ones.
            float tempBottomK       = 1900.f;// blackbody T at the box BOTTOM (core)
            float tempTopK          = 800.f; // blackbody T at the box TOP (sooty tips)
            // Exponent of the bottom->top temperature ramp over normalised box
            // height: T = mix(bottom, top, pow(heightFraction, tempFalloff)).
            // > 1 holds the core temperature through the lower flame and drops
            // it late, which is what a real diffusion flame does.
            float tempFalloff       = 1.6f;
        };
        // ── GRID SMOKE ──────────────────────────────────────────────────────
        // A field whose density volume is not splatted from particles but SOLVED:
        // an Eulerian smoke simulation on the device (stable fluids on a
        // staggered grid, the velocity on the cells' faces, with a MacCormack
        // advection, vorticity confinement and a Jacobi pressure projection)
        // over the DensityRepr's own world box. The smoke, with its heat, fuel
        // and oxygen, has one cell per voxel of the volume; the air that
        // carries it (velocity, pressure, the solids) is solved on half as many
        // cells per axis, which is where the cost of a solve is.
        // Everything downstream of the volume is unchanged and shared with a
        // particle dust cloud — the froxel passes, the shade's march, the
        // LIDAR's majorant — so a solved plume is lit, shadowed, fogged and
        // sensed exactly as a splatted one is. Its glow is the one difference:
        // it takes the solver's own temperature, not the height ramp (FIRE,
        // below).
        //
        // Make one with ParticleField::createGridSmoke. It carries a single dead
        // placeholder particle (the field machinery wants a capacity) and no
        // particle representation; `densityRepr()` still owns the box, the
        // resolution (latched at the first frame), the albedo, the phase
        // function and the glow's intensity (emissiveIntensity).
        //
        // THE CLOCK. The application sets `time` (seconds) every frame; the
        // renderer runs the whole fixed steps owed since the last frame, at most
        // `maxStepsPerFrame` of them (beyond that the plume runs slow rather than
        // stalling the frame). The first frame and a field that was reset only
        // start the clock. A headless capture warms the solve up by advancing
        // `time` over a few frames, exactly as a live run does.
        //
        // AN EMPTY FIELD SLEEPS. A field that holds no smoke, has no source and
        // whose air cannot move by itself costs nothing: no steps, no volume, no
        // march. Its air cannot move when there are no eddies (`turbulence` 0),
        // the wind is within `maxSpeed`, and nothing solid meets a wind (no
        // collider, box or solid floor while `wind` is not zero: the floor's
        // boundary layer grows in empty air too), nor moves. The clock runs on
        // while it sleeps, so it wakes on its first source exactly as it would
        // have: the same steps from the same (empty) state. A field whose empty
        // air moves keeps stepping it, as its smoke will meet that air; set
        // `paused` until the smoke starts to skip that (the smoke then starts in
        // the plain wind). `paused` holds any field: no steps, the time it holds is
        // not owed afterwards, and what it holds stays drawn, frozen. Smoke that
        // has thinned away is not known to be gone, so a field that has held
        // smoke stays awake until it is reset (resetGridSmoke).
        //
        // COLLIDERS stir the air: a capsule moving through the box carries the
        // smoke with it and leaves a wake, the same way a character does in a
        // game-FX fluid. BOXES are walls (a labyrinth's walls are boxes). No air
        // flows into either, and the smoke stays on its own side of a wall.
        // The air sees a solid in its own cells (two voxels): anything thinner
        // is taken as one such cell thick, so a thin part stirs and blocks as a
        // slightly fatter one. SOURCES
        // emit. All three are in WORLD space; the first 16 sources, 64 colliders
        // and 128 boxes are used (more are said once in the log, then dropped).
        // A collider's `velocity` is what it carries the air with: set it to the
        // body's own motion, or it stands still for the smoke.
        //
        // A SOURCE adds smoke, heat and fuel at its rates and moves the air two
        // ways. `velocity` is a PULL: the air in the ball is drawn toward it at
        // `velocityBlend` per second (an emission's own speed, a chimney's
        // draught, the slow breath through a bed of coals). Air that crosses the
        // ball in less than about 1 / velocityBlend keeps most of its own speed,
        // so a pull is not a fan: a jet fed by one leaves with a fraction of the
        // momentum its velocity names, and the faster the jet the smaller the
        // fraction. `force` is a PUSH: newtons on the air in the ball (of
        // kAirDensity), spread by the same weight as the rates, so the air leaves
        // with that momentum however fast it crosses. A fan, a rotor (thrust T
        // pushes the air with -T along the rotor's axis: the wake, its speed and
        // its contraction are then the solver's), a nozzle. The weight is
        // heaviest at the centre, so a ball drives its air like a disc about 0.6
        // of its radius: for a rotor of radius R give it about 1.7 R, and the
        // wake leaves at momentum theory's far-wake speed, 2 sqrt(T / (2 rho pi
        // R^2)) (smaller, the jet is narrower and faster for the same momentum).
        // Give the ball a few air cells of radius (at two it delivers the force
        // to 2 %, at four to 0.2 %); what lands inside a collider or a wall is
        // lost, since the solid holds its air at its own velocity.
        //
        // FIRE. Besides smoke and heat the air carries FUEL (unburnt gas, which
        // a source's `fuel` adds and nothing renders) and how much of its OXYGEN
        // is used up. Every step, after the sources, each cell burns: where the
        // air is hotter than `ignitionTemperature` and holds fuel and oxygen,
        // the share `burnRate` per second of the fuel that can burn there does
        // so, and each unit of fuel burned heats the cell by `heatRelease`,
        // leaves `sootYield` of smoke, uses `oxygenPerFuel` of the cell's
        // oxygen (a cell of fresh air burns 1 / oxygenPerFuel of fuel) and
        // releases `expansion` of the cell's volume of gas, which the pressure
        // projection pushes out of the cell. Air that comes in through an open
        // face of the box is fresh; air in a closed room runs out, and the fire
        // goes out with fuel left over. A fuel source hot enough of its own
        // lights itself; a cold one waits for a spark, any hot source, and from
        // then on its flame keeps its own fuel alight. The heat is the same
        // temperature buoyancy lifts and `cooling` takes away, and with
        // DensityRepr::emissiveIntensity > 0 the soot glows at it.
        //
        // THE FIRE'S LIGHT. A glowing field lights its surroundings by itself:
        // the walls, the floor and the smoke round the flames, with no light in
        // the scene. Each frame the renderer sums the glow it draws (the soot's
        // emission, emissiveIntensity included) over each eighth of the box (two
        // halves per axis) on the device: each cell radiates its emission times
        // its volume, the same in every direction, so seen from a distance an
        // eighth that glows is a point light of that summed intensity at the
        // centre of its glow, falling off as the inverse square, from a source
        // as wide as the glow is spread (soft shadows) but never reaching into
        // the walls the solver knows (its boxes, colliders and solid floor; a
        // centre that falls inside one moves out to the nearest free air), so
        // the shadow rays cannot find it through a wall. Each eighth that glows
        // becomes such a light, so a fire that spills out of a door lights the
        // wall from outside while the room behind it is lit from within, and the
        // light flickers with the flames because it follows the solved emission
        // frame by frame. The sum comes back a couple of frames late, which on a
        // fire does not show. `lightScale` scales it: 1 is that physical
        // stand-in, 0 a fire that lights nothing (which also skips the sum).
        // The lights are the renderer's, never in the scene graph; they take the
        // path a PointLight does (the surfaces, the smoke's in-scatter, the
        // clustered culling, the shadows). `lightCastShadow` is their castShadow:
        // as for any PointLight, where the device traces rays every lamp's
        // shadow is traced, and where it uses shadow maps a lamp gets a map only
        // when it casts shadows, so a fire in a shed does not light the ground
        // outside through the walls. The path tracer adds none of them: its paths
        // pick the fire's emission up themselves.
        struct GridSmoke {
            struct Source {
                Vector3 position{0.f, 0.f, 0.f};
                float   radius         = 0.3f;// m
                float   density        = 4.f; // density added per second at the centre
                float   temperature    = 3.f; // temperature added per second at the centre
                float   fuel           = 0.f; // fuel added per second at the centre (0: a smoke source)
                Vector3 velocity{0.f, 1.5f, 0.f};// m/s the air is pulled toward (a pull, not a fan: A SOURCE above)
                float   velocityBlend  = 4.f; // 1/s: how hard it is pulled
                float   noise          = 0.6f;// 0..1 raggedness of the emission
                Vector3 force{0.f, 0.f, 0.f};   // N pushed into the air in the ball: a fan, a rotor (A SOURCE above)
            };
            struct Collider {// a capsule; a = b is a sphere
                Vector3 a{0.f, 0.f, 0.f};
                Vector3 b{0.f, 0.f, 0.f};
                float   radius = 0.3f;
                Vector3 velocity{0.f, 0.f, 0.f};// m/s of its surface
            };

            struct Box {// an axis-aligned block: a wall, a floor slab, a crate
                Vector3 min{0.f, 0.f, 0.f};
                Vector3 max{0.f, 0.f, 0.f};
                Vector3 velocity{0.f, 0.f, 0.f};// m/s of its surface
            };

            bool          enabled = false;
            double        time    = 0.0;      // the solver's clock, seconds
            float         stepDt  = 1.f / 60.f;
            std::uint32_t maxStepsPerFrame = 8;
            bool          paused  = false;    // hold the solver (THE CLOCK above): no steps, nothing owed for the hold
            std::uint32_t pressureIterations = 24;
            float buoyancy    = 3.f;   // m/s^2 per unit temperature
            float weight      = 0.f;   // m/s^2 per unit density (sinks)
            float dissipation = 0.12f; // 1/s, density decay
            float cooling     = 0.9f;  // 1/s, temperature decay
            float vorticity   = 4.f;   // 1/s, confinement strength (0 = off)
            float damping     = 0.05f; // 1/s, drag pulling the air toward the wind
            float maxSpeed    = 20.f;  // m/s cap on each component of the air's velocity
            float sigma       = 8.f;   // extinction (1/m) of density 1
            // The share of the box, from each open face inward, over which smoke fades away instead of being cut
            // flat at the box (0 = off). The solid floor does not fade.
            float boundaryFade = 0.10f;
            // m/s, the air outside the box. The box starts with it, air coming in through an open side brings it,
            // the drag pulls toward it, and inside it is air like any other: walls and colliders turn it.
            Vector3 wind{0.f, 0.f, 0.f};
            // The air the wind brings is never smooth: over the sea or a field it arrives full of eddies. They ride
            // the wind (frozen into the air, Taylor's hypothesis), have no divergence of their own (the curl of a
            // smooth potential), and the air in the box is drawn toward them at their own turnover rate
            // (turbulence / turbulenceScale), so a plume in a strong wind is torn instead of laid out as a smooth
            // tube. `turbulence` is the eddies' speed (m/s, rms per axis; near the ground about a tenth of the wind),
            // `turbulenceScale` their size (m). 0 = smooth air.
            float turbulence      = 0.f;
            float turbulenceScale = 1.5f;
            // ── fire (see FIRE above) ───────────────────────────────────────
            // The defaults are an open hydrocarbon flame. A cell of fresh air burns 0.4 of fuel and is heated 3 units
            // by it: 1800 K at the default scale, near a real flame's adiabatic rise, and at the default buoyancy
            // 9 m/s^2, about what gas that hot gets from the air around it (g dT/T). Its gas grows almost six-fold
            // (an ideal gas heated to 2100 K, seven), and that push is also what spreads a flame: nothing else
            // carries its heat sideways into the fuel beside it (more flattens the flame into a sheet, less leaves
            // a thin jet over whatever lit it). A fuel-rich core starves and burns at its edges, where air comes in.
            // A fire wants `cooling` near 2 (1/s): radiation and the air a flame draws in take its heat in a fraction
            // of a second, which is where real flames end and their smoke goes dark; a smoke plume's 0.9 keeps the
            // soot glowing for a couple of metres.
            float ignitionTemperature = 0.5f; // temperature units: fuel burns only where the air is hotter (590 K)
            float burnRate            = 8.f;  // 1/s: the share of the fuel that can burn that burns each second
            float heatRelease         = 7.5f; // temperature units per unit of fuel burned
            float sootYield           = 1.f;  // smoke density per unit of fuel burned
            float oxygenPerFuel       = 2.5f; // share of a cell's oxygen one unit of fuel uses (0 < it)
            // Gas released per unit of fuel burned, as a share of the cell's volume: the flame pushes the air out
            // of itself. It needs somewhere to go: in a box closed on every side, leave it 0.
            float expansion           = 12.f;
            // Kelvin per temperature unit, above the fixed ambient: what the glow sees (blackbody, DensityRepr).
            float temperatureScale    = 600.f;
            static constexpr float kAmbientKelvin = 293.f;
            static constexpr float kAirDensity    = 1.2f;// kg/m^3: the air a source's force pushes
            // ── the fire's light (see THE FIRE'S LIGHT above) ───────────────
            float lightScale      = 1.f; // share of the glow's physical light the fire throws (0: none)
            bool  lightCastShadow = true;// the fire's lights cast shadows (their castShadow)
            bool  solidFloor  = false; // the bottom face of the box is a wall
            std::vector<Source>   sources;
            std::vector<Collider> colliders;
            std::vector<Box>      boxes;// up to 128; static walls are the usual use
        };

        // ── GRID LIQUID ─────────────────────────────────────────────────────
        // A field that is a body of WATER solved on the device: particles carry
        // the water (APIC: each holds its velocity and that velocity's gradient
        // across it, so a vortex keeps turning), and a staggered grid over a
        // world box does the pressure, with the cells no particle is in as air
        // at zero pressure (the free surface). Gravity, the box's six walls (a
        // closed tank) and the solids act on it; it moves the bodies given a
        // mass, and says how hard it pushes on each body (BODIES below).
        //
        // Make one with ParticleField::createGridLiquid. The grid's cells are
        // cubes: the resolution given is the cells along the box's longest axis,
        // and the box grows to a whole number of cells along the others. It
        // carries no particle representation of its own: each frame the solver
        // also makes the SURFACE, a signed distance to the water on the cell
        // centres (Zhu and Bridson: the distance to the particles' local mean,
        // less `particleRadius`; negative inside; smoothed `surfaceSmoothing`
        // rounds), and createGridLiquidSurface gives the mesh the renderer
        // meshes it into on the device every frame (marching cubes, closed
        // against the box's walls), drawn and traced like any mesh. Still water
        // is LEVELLED: where the water's top is level, with water under it, its
        // height is a mean over the columns a few cells round (only those
        // within a fraction of a cell of it, so a wave or a ripple keeps its
        // shape), since heights under a cell are the particles' arrangement,
        // not the solver's (in a box open to
        // the sea the surface is the sea's, and is not levelled). Against a
        // solid the mesh is the water's surface carried across to it, and runs
        // a quarter of a cell into it, as a liquid is modelled to touch its
        // vessel (the path tracer finds the glass's face between glass and
        // water). VulkanRenderer::readGridLiquid hands the distance (and the
        // particles) to the host instead, draining the device.
        //
        // THE CLOCK is GridSmoke's: set `time` every frame and the renderer runs
        // the whole steps owed since the last frame, at most `maxStepsPerFrame`
        // of them. A step must not move the water more than about a cell: at
        // 1 cm cells and the default step that is 2.4 m/s, so a fast splash
        // wants a smaller step (or bigger cells). A body that turns shortens
        // the step itself (BODIES below).
        //
        // FILLS are the water at the start, and again after resetGridLiquid():
        // each seeds the cells whose centres it holds, 8 particles a cell, with
        // its velocity. SOURCES pour while their rate is above zero. COLLIDERS
        // and BOXES are GridSmoke's shapes in world space, moving or not: the
        // water flows round them and is carried by their surface velocity, and
        // what lands inside one is dead. The first 16 fills, 16 sources, 64
        // colliders and 128 boxes are used.
        //
        // BODIES are solids of any shape: each a closed mesh of triangles in
        // world space, posed for every frame's `time` (a soft body's skin, a
        // character, a hull). The water meets the body's own surface, not a
        // stand-in for it: the solver builds the body's signed distance on
        // a lattice of voxels half a cell across round it (the
        // distance to its nearest triangle out to three cells from its skin;
        // in or out by how many times its surface winds round the voxel, counted
        // down each column of voxels), and its surface carries the water at the
        // speed each vertex moves at. A body posed somewhere new is carried from
        // the last frame's pose to this one through the frame's steps, every
        // vertex in a straight line, so a fast fall moves it a step at a time,
        // not a frame. A body that TURNS (a propeller, a paddle) gives its
        // `angularVelocity` and a point on its axis, `pivot`, at the frame's
        // time: every vertex is then carried round that axis instead, back
        // along its arc from where the frame poses it, and by whatever else
        // moved it since the last frame (the axis carried by a hull, a bend)
        // in a straight line. Its turn moves the water along its surface's
        // normal, as water that slips along a smooth surface: a blade drives
        // the water it meets face on, and a hub turning about its own axis
        // stirs none (the grid's cells would grip it like a gear). Where any
        // body pushes the water it drags it along as well, by up to Body::grip
        // times the push (4 unless set; felt by the body too): a blade coming
        // out of the water lifts some. In
        // straight lines alone a propeller turned a third of a turn a frame
        // would cut across its own circle, its blades half as long midway. A
        // turning body holds the step to one in which its fastest point moves
        // a cell, and a blade must be a cell thick or more, as any wall: the
        // grid takes a cell as the solid's only where no water is in it, so a
        // thinner blade turns through the water without driving it. A body
        // that moved rigidly since the last frame (all of it turned round its
        // axis by one angle and moved by one offset: a propeller, a hull
        // carried along) is built once a frame, in its own frame, and carried
        // through the steps by the turn and the move its two poses show; one
        // that bends (a soft body, a character) is built again every step,
        // where it stands in it. THE
        // WATER'S PUSH on each body is taken where the water receives it, so
        // that what the water gains the body loses: what the grid's faces
        // within a cell of it give up (the pressure there and beyond, the
        // velocity the body puts on them) and what the particles it turns
        // back give up, its grip included. It is summed every step and given
        // as means over the frame by VulkanRenderer::readGridLiquid
        // (GridLiquidState::bodyForce and bodyTorque about its `pivot`, and
        // for the box's walls and the other solids wallForce): a still body's
        // buoyancy (within 1.5 % for a ball 13 cells across and plates 2 and
        // 3 cells thick, the weight of the water beside a solid taken by the
        // space it fills), a propeller's thrust and the torque against its
        // turn. Along the level a closed tank's momentum balances against
        // these sums but for the water's own errors, at its free surface and
        // within half a cell of the walls. A body may be CARRIED by one the
        // water moves (Body::carrier: a paddle in a kayak's hands): the host
        // poses it in the carrier's frame each frame, rigidly, it rides on the
        // carrier every step, and the water's push on it moves the carrier in
        // the same step. A body with a
        // MASS is the water's to move: from where its positions put it at its
        // start (a reset, its first frame, a frame whose vertex count
        // changed), its centre of mass at `pivot` and at rest, the solver
        // carries it every step by that push and its weight (a stand-in for
        // the water it drags, given its own recent acceleration back, steadies
        // a light one), keeps it a cell inside the box's walls, and reads no
        // more of its positions; readGridLiquid says where it is and how it
        // moves (GridLiquidState::bodyPosition, bodyQuaternion: its turn from
        // the start). Moved a step at a time, it floats at any frame rate:
        // the host moving it a frame at a time by the push read a frame late,
        // a light board rolled over at 30 frames a second. Its distance is
        // built once a frame, in its own frame. Give the
        // same triangles every frame and move only the
        // positions: a frame whose vertex count changed, and the first after a
        // reset, start it still. The mesh must be closed (every edge in two
        // triangles) and wound counter-clockwise seen from outside, or a hole
        // lets the inside out along the voxels' columns through it. A part
        // thinner than a voxel (a fin) is a wall to the water with no inside,
        // and the water meets it on both sides. The first 4 bodies are used,
        // each with at most 1048576 triangles. The first frame with a body
        // makes room for twice its vertices, triangles and voxels: a later
        // frame with more vertices or triangles leaves its last bodies out, and
        // one whose lattices would hold more voxels takes coarser ones.
        //
        // VESSELS are round solids: a drinking glass, a bowl, a vase. Each is a
        // solid of revolution about its axis, its wall a `profile` up the
        // middle of the wall (radius, height), from the axis at the bottom out
        // and up to the rim, swept round the axis and thickened to `thickness`
        // with round ends (the rim is round). The axis is upright unless the
        // vessel is turned (`quaternion`, about its foot). Pose it for each
        // frame's `time` and the solver carries it from the last frame's pose
        // to the new one through the frame's steps, its wall pushing the water
        // at that speed: a carafe tipped pours the water in it over its lip.
        // The water stands in one, pours over its rim
        // and runs down its outside. A fill with `vessel` set seeds only inside
        // that vessel (below its rim, inside its wall), as it stands at the
        // reset. The first 4 vessels and 64 profile points in all are used. A
        // wall should be at least a cell thick, or the grid lets water through
        // it.
        //
        // SURFACE TENSION (`surfaceTension`, water's 0.0728 N/m by default)
        // pulls the surface toward less area: the pressure just inside it is
        // sigma times its curvature (a drop's 2 / radius) instead of the air's
        // zero, from the surface the particles make each step. It is what keeps
        // a thin stream whole and rounds a drop. Over the tank above (1.5 cm
        // cells) it is a few percent of the pressures at a cell's scale; in a
        // glass at 1.5 mm cells it outweighs gravity there. It limits the
        // step, below sqrt(rho h^3 / (2 pi sigma)) for cells of size h (2.7 ms
        // at 1.5 mm): the solver takes the smaller of that and `stepDt`, and
        // more steps a frame. The water meets a solid square on (no wetting
        // either way).
        //
        // WHITEWATER. Water that breaks traps air, and what a splash throws up
        // is white: spray in the air, foam on the surface, bubbles under it
        // (Ihmsen et al. 2012). Each frame every particle near the surface makes
        // whitewater at a rate that grows with its speed and with either its own
        // vorticity (air trapped where the water folds over itself) or the
        // surface's curvature where the water moves outward (a crest), and each
        // whitewater particle is spray, foam or a bubble by where it is: above
        // the surface it flies (gravity, a little air drag), on it it rides the
        // water and fades out over `foamLifetime`, under it it rises toward the
        // surface, pushed toward lower pressure as the water is but twice as
        // hard (it weighs next to nothing and moves the water round it as if
        // half its own volume of water): into the core of a vortex, where the
        // water's spin lowers the pressure, as bubbles in real water show a
        // propeller's tip vortices. An air stone (`bubbler`) lets bubbles out
        // deep in the water. The whitewater is THE FIELD'S OWN PARTICLES: the solver
        // writes them into the field's positions (w the radius, < 0 a free
        // slot), so the field's BillboardRepr draws them (createGridLiquid turns
        // on white, lit, alpha-over sprites) and its DensityRepr, when enabled,
        // splats them into a volume. With `bubblesInSurface` the bubbles are
        // instead spheres of air in the surface's mesh, refracted and traced
        // like the water's own surface (a bubble within its radius of the
        // surface has burst, one against a solid is left out). The capacity is createGridLiquid's
        // `whitewater`; new particles take the oldest slots when it is full. The
        // field must stay at the world origin (the solver works in world space).
        //
        // THE OCEAN. Sides of the box can be OPEN to a sea round it (`ocean`):
        // the box is then a piece of that sea, and the water in it is the sea's
        // until something in the box (a rock, a hull) makes its own: a splash, a
        // bow wave, the spray. The host describes the sea every frame by its
        // surface over the box (heights on a grid over the box's x-z footprint:
        // an FFT ocean's sampleHeights, a wave train, a still level) and its
        // motion (the dominant wave's direction, frequency and wavenumber, whose
        // orbit is the water's velocity, and a current). An open side's faces
        // move with the sea, a particle that leaves through one is gone, and in
        // a band along each open side the water is drawn to the sea: its
        // velocity toward the sea's, what lies above the sea's surface removed,
        // what is missing below it topped up. Waves the sea brings come in that
        // way, and waves the box makes leave without coming back. With any side
        // open the box fills itself below the sea's surface (the fills and the
        // sources are not used), and every particle slot is in play, so keep
        // maxParticles near 8 a cell of the water the box holds, with room for
        // the splash.
        struct GridLiquid {
            struct Whitewater {
                bool  enabled     = true;
                float trappedAir  = 20.f;// particles a second a water particle makes at full trapped-air potential
                float waveCrest   = 40.f;// the same at a full crest
                std::uint32_t maxPerParticle = 4;// at most this many new ones from one water particle a frame
                // The potentials' windows: below the first number nothing is made, above the second all of it.
                float vorticityMin = 8.f, vorticityMax = 60.f;   // 1/s, the water's own spin
                float curvatureMin = 20.f, curvatureMax = 120.f; // 1/m, the surface's curvature (2 / radius)
                float speedMin     = 0.8f, speedMax = 3.f;       // m/s: slow water makes none
                float foamLifetime = 2.5f;// s, a foam particle's mean life on the surface
                float sprayRadius = 0.003f, foamRadius = 0.006f, bubbleRadius = 0.003f;// m, as drawn
                float bubbleBuoyancy = 0.5f;// times gravity, upward
                float bubbleDrag     = 15.f;// 1/s toward the water's velocity (rise speed ~ buoyancy g / drag)
                float sprayDrag      = 0.3f;// 1/s, the air's
                // The bubbles as spheres of air in the surface's mesh (createGridLiquidSurface) instead of sprites:
                // for water seen close, a glass poured, where a bubble is seen as one (its radius bubbleRadius times
                // 0.5 to 1.5). The sprites are for water seen whole, a tank or the sea, whose bubbles read as a cloud.
                bool bubblesInSurface = false;
                // An air stone, as in an aquarium: bubbles let out at `rate` a second from the water in a ball of
                // `radius` round `position` (world), however deep. 0: none.
                struct Bubbler {
                    Vector3 position{0.f, 0.f, 0.f};
                    float   radius = 0.005f;// m
                    float   rate   = 0.f;   // bubbles a second
                } bubbler;
            };

            struct Fill {// a block of water at the start
                Vector3 min{0.f, 0.f, 0.f};
                Vector3 max{0.f, 0.f, 0.f};
                Vector3 velocity{0.f, 0.f, 0.f};
                int     vessel = -1;// >= 0: only what lies inside that vessel (below its rim, inside its wall)
            };
            struct Source {// a ball that pours
                Vector3 position{0.f, 0.f, 0.f};
                float   radius = 0.05f;// m
                Vector3 velocity{0.f, 0.f, 0.f};
                float   rate = 0.f;// m^3/s of water (0: off)
            };
            // A round vessel (VESSELS above). A tumbler 8 cm across and 10 cm tall with 3 mm walls: profile
            // {(0, 0.0015), (0.04, 0.0015), (0.04, 0.1)}, thickness 0.003.
            struct Vessel {
                Vector3              position{0.f, 0.f, 0.f};// world: the foot of its axis
                std::vector<Vector2> profile;   // (radius, height above `position`) along the middle of the wall, m
                float                thickness = 0.003f;// m
                Quaternion           quaternion;// its turn from upright, about its foot: a carafe tipped to pour
            };
            // A solid of any shape (BODIES above): a fish dropped in a tank, a hand in a basin, a propeller.
            struct Body {
                std::vector<Vector3>       positions;// world: each vertex where it is at the frame's `time`
                std::vector<std::uint32_t> indices;  // three a triangle into `positions`, counter-clockwise from outside
                // A body that turns (BODIES above): its angular velocity (rad/s, world; zero: it does not) and a point
                // on its axis at the frame's `time`.
                Vector3 angularVelocity{0.f, 0.f, 0.f};
                Vector3 pivot{0.f, 0.f, 0.f};
                // A body carried by one the water moves (BODIES above): that body's index in `bodies`, or -1. Its
                // positions, pivot and angularVelocity are then in that body's own frame (from its centre of mass,
                // along the axes its positions were given in). `addedMass` estimates (kg) the water it drags, which
                // steadies its carrier (cancelling once the motion is steady); its own mass belongs in the carrier's.
                int   carrier   = -1;
                float addedMass = 0.f;
                // How hard the body drags along it the water it pushes (BODIES above), times the push; 0: not at all.
                float grip = 4.f;
                // For one the water moves: a box (world) its bounds stay in besides the tank, a guard it bumps against as
                // against a wall (empty: none). The water does not feel it.
                Box3 keepWithin;
                // A body the water moves (BODIES above): its mass (kg; 0, the host poses it), and its moments of
                // inertia about its centre of mass (`pivot`) along the axes its positions are given in (kg m^2).
                float   mass = 0.f;
                Vector3 inertia{0.f, 0.f, 0.f};
            };
            bool          enabled = false;
            double        time    = 0.0;// the solver's clock, seconds
            float         stepDt  = 1.f / 240.f;
            std::uint32_t maxStepsPerFrame   = 8;
            std::uint32_t pressureIterations = 60;// red-black sweeps of the pressure solve per step of stepDt (a shorter step, fewer)
            float         overRelaxation     = 1.7f;// of the pressure solve (1 = plain Gauss-Seidel, < 2)
            Vector3       gravity{0.f, -9.81f, 0.f};
            float         maxSpeed = 30.f;// m/s cap on a particle's speed
            // The share of a cell's excess particle density (over 8 a cell) a step of 1/240 s undoes (a shorter step,
            // as much a second), and of a submerged cell's shortfall: the particles' positions are moved down the
            // gradient of a potential solved for it (an implicit density projection), their velocities kept. What
            // keeps the water's volume (0 = off, and the particles slowly pack tighter: a tank loses a fifth of its
            // water in a few seconds of sloshing, a jet poured into a glass half).
            float         densityCorrection = 0.3f;
            float         surfaceTension    = 0.0728f;// N/m (SURFACE TENSION above): water against air; 0 for none
            // The surface: the kernel's radius and the particle radius it keeps, in cells.
            float surfaceRadius  = 1.5f;
            float particleRadius = 0.4f;
            // Rounds of smoothing of the drawn surface near the water's edge (rounded up to even, at most 16): still
            // water reads flat, a sharp crest a little softer. Small cells want more (a glass at 1.5 mm cells: 8). The
            // solver's own surface (each step, for surface tension) takes two whatever this is.
            std::uint32_t surfaceSmoothing = 2;
            // The box (world) and its cells: set by createGridLiquid and latched at the first frame.
            Vector3       center{0.f, 0.f, 0.f};
            Vector3       halfExtent{0.5f, 0.5f, 0.5f};
            float         cellSize     = 1.f / 64.f;
            std::uint32_t maxParticles = 4'000'000;
            // A rate (1/s) at which the water's motion is taken away: each step every velocity it holds is scaled
            // by exp(-damping dt) before gravity's step (0.9 takes about 59 % a second). Water left to itself rocks
            // a tank for a minute after a splash; a scene that wants it at rest sooner raises this, from 0, the
            // default: none. It draws toward zero velocity, so it works against an Ocean's inflow and moving
            // solids, and air caught in the water stays where it is. Read every frame, unlike the box above.
            float damping = 0.f;
            std::vector<Fill>                  fills;
            std::vector<Source>                sources;
            std::vector<GridSmoke::Collider>   colliders;
            std::vector<GridSmoke::Box>        boxes;
            std::vector<Vessel>                vessels;
            std::vector<Body>                  bodies;
            Whitewater                         whitewater;

            // The sea round the box (THE OCEAN above). Nothing is open by default: a closed tank.
            struct Ocean {
                std::uint32_t openSides  = 0;   // bits: 1 x-, 2 x+, 4 z-, 8 z+, 16 the bottom
                float         band       = 6.f; // cells: the band along each open side drawn to the sea
                float         stillLevel = 0.f; // world y of the still water (the orbit's zero)
                // The sea's surface, gx x gz world heights (x fastest) on a grid whose corners are the box's x-z
                // corners; at most 8192 points. Set it every frame, for the frame's `time`.
                std::uint32_t      gx = 0, gz = 0;
                std::vector<float> height;
                // The water's motion: the dominant wave's direction of travel (x, z; unit), angular frequency (rad/s)
                // and wavenumber (rad/m), and a steady current (m/s; a box riding a vessel through still water sees
                // the sea come at it at her speed).
                float   dirX = 1.f, dirZ = 0.f;
                float   omega      = 0.f;
                float   wavenumber = 0.f;
                Vector3 current{0.f, 0.f, 0.f};
            };
            Ocean ocean;

            // The surface as a mesh (createGridLiquidSurface): the renderer meshes the water into this mesh's
            // geometry on the device every frame, the triangles it does not make written as NaN (nothing draws them
            // and no ray meets them), so the geometry is the renderer's (its contents on the host are never read:
            // leave its draw range whole). Null: no mesh, nothing meshed.
            std::shared_ptr<Mesh> surface;
        };
        // ── SPRAY: water thrown into the air ─────────────────────────────────
        // Make one with ParticleField::createSpray. The field is a pool of
        // parcels of drops that lives on the device: the renderer throws them,
        // moves them, lights them and draws them far to near, and the host
        // names only what throws and the wind. One field serves a whole scene:
        // the crests of its sea, a bow, a propeller, a fall, all at once.
        //
        // WHAT THROWS. `sources` are lines in the world, given afresh every
        // frame (clear them, add them): a stretch of a bow with the velocity
        // the water leaves it at, the rim of a wheel, the foot of a fall. Each
        // parcel leaves at its own place along the line and its own instant in
        // the frame (`prevA`, `prevB` say where the line was a frame ago), and
        // the throw is ragged in patches `jetWidth` wide, so a sheet comes off
        // in jets and tears into strands. With an `ocean`, its breaking crests
        // throw too (`crests`): the ones its whitecaps are on, along their lips,
        // the way they run, and more the harder it blows (nothing under about
        // 9 m/s, where the sea's own crests stop smoking).
        //
        // WHERE IT GOES. The air drags a parcel by the size of its drops. It
        // leaves as sheets and lumps (`sheetSize`), which keep the throw, and is
        // torn into drops (log-normal about `dropSize`) in `breakup` seconds;
        // those the wind takes, the heavy ones falling out of it, the fine ones
        // carried. A dense sheet shelters itself (`shelter`). The wind (`wind`,
        // at 10 m; left at zero, the ocean's own) has the logarithmic profile
        // over the water, gusts and turbulence that swirl along with it. A
        // parcel that falls back on the sea, or on `waterLevel` where there is
        // none, is gone. It does not meet the scene's meshes (the depth test
        // hides what is behind them), only the flat `panels` it is told of: a
        // sail, a deck, a wall.
        //
        // HOW IT LOOKS. The water a parcel carries is the area its drops hide
        // (`Source::water`, m^2), so a sheet is white and thins by itself to a
        // veil as it spreads: there is no opacity to tune. The pool's light
        // grid (`lightExtent` round `focus`, `lightResolution` voxels along x
        // and z) carries the sun through it: spray shades itself, blazes
        // against the sun and greys with it behind you, and the scene's meshes
        // shadow it (ray queries). The sky's light is the environment map's.
        // Point and spot lights, the sixteen strongest at the grid, light it the
        // same way through the spray between, but no mesh shadows it from them.
        // The field's BillboardRepr draws it and createSpray sets that up.
        //
        // THE CLOCK is the renderer's frame clock (VulkanRenderer::setSimTime,
        // else the wall's), which the ocean runs by. A run on a pinned clock
        // is the same every time. Ground speed, sizes and rates are SI.
        //
        // Vulkan only, like the field. The ocean may stand anywhere but not
        // turned; its crests need the chop's derivative fields, which every
        // Ocean has, and it must be in the scene.
        struct Spray {
            struct Source {
                Vector3 a{0.f, 0.f, 0.f};// the line's ends, world
                Vector3 b{0.f, 0.f, 0.f};
                std::optional<Vector3> prevA, prevB;// ... and a frame ago; none: the same
                Vector3 velocity{0.f, 0.f, 0.f}; // m/s, world: the throw at a
                Vector3 velocityB{0.f, 0.f, 0.f};// ... and at b
                float   rate      = 0.f;   // parcels a second, the whole line's (a hard throw off a metre: 10'000)
                float   water     = 0.004f;// m^2: the area one parcel's drops hide (about 1 ml in half-millimetre drops)
                float   thickness = 0.05f; // m: how far from the line they start
                float   spread    = 0.10f; // a share of the speed, thrown any way
                float   ragged    = 1.f;  // 0 an even sheet .. 1 jets and strands
                float   jetWidth  = 0.35f;// m
                float   drops     = 1.f;  // a scale on dropSize
                float   life      = 1.f;  // a scale on lifetime
            };
            // Something flat that stands in the water's way. What comes against it stays on the side it came from and
            // runs off. (A curved thing: several.)
            struct Panel {
                Vector3 centre{0.f, 0.f, 0.f};  // world
                Vector3 u{1.f, 0.f, 0.f};       // from the centre to the middle of one edge,
                Vector3 v{0.f, 1.f, 0.f};       // and to the middle of the next
                Vector3 velocity{0.f, 0.f, 0.f};// m/s
            };
            struct Crests {
                bool  enabled = true;
                float rate    = 3000.f;// parcels a second from a square metre that breaks in full, in a gale (20 m/s)
                float water   = 0.00016f;// m^2 each (many and thin: few and thick are puffs of smoke)
                float lift    = 4.f;   // m/s, up off the lip of a high crest (three metres over the mean); its spurts go twice as fast
                float drops   = 3.2f;  // a scale on dropSize (torn off as drops that streak down the wind; as mist it is a bank of fog)
                float extent  = 360.f; // m: the side of the square round the view it looks for them in
                float detail  = 26.f;  // m: past this it is drawn finer and thinner, until it is gone
                std::uint32_t maxPerFrame = 10000;
            };
            // What the sea throws up where a wave runs into steep rock, a wall or a pile that stands in it (an ocean's
            // shore: ray queries): along the line where the drawn water meets the rock, as a crest lands there, and by how
            // high it stands. Harder in a gully. A beach throws none.
            struct Shore {
                bool  enabled = true;
                float rate    = 9000.f;// parcels a second from a metre of rock struck by water that stands 1 m (with the square of that)
                float water   = 0.030f;// m^2 each: many and small, a white mass together
                float radius  = 0.095f;// m, a parcel as it leaves
                float reach   = 1.4f;  // how many times as high as it stands the water is thrown
                float drops   = 4.5f;  // a scale on dropSize: thrown as lumps, not as spume
                float detail  = 45.f;  // m: past this it is drawn by fewer, larger parcels
                std::uint32_t maxPerFrame = 24000;// from the rocks near the view, and again from those beyond
            };
            bool enabled = false;
            std::vector<Source> sources;// this frame's
            std::vector<Panel>  panels; // ... and what stands in their way: the first 16 count
            Crests crests;
            Shore  shore;
            std::shared_ptr<DisplacedMesh> ocean;// the sea it leaves and falls back on; null: waterLevel
            float   waterLevel = -1e9f;// m, where there is no ocean

            Vector3 wind{0.f, 0.f, 0.f};// m/s at 10 m; zero: the ocean's
            float   gusts            = 0.22f;// a share of the wind
            float   turbulence       = 0.17f;// a share of the wind
            float   turbulenceLength = 5.f;  // m, the larger swirls
            float   gravity          = 9.81f;// m/s^2
            float   sheetSize = 9.f;  // mm: what it leaves as
            float   dropSize  = 0.60f;// mm, the median once torn up
            float   dropSpread = 0.80f;// of its logarithm
            float   breakup   = 0.22f;// s
            float   shelter   = 1.6f; // drag / (1 + shelter x the spray's extinction, 1/m)

            float   lifetime       = 2.6f;// s
            float   lifetimeJitter = 0.35f;
            float   radius         = 0.04f;// m, a parcel as it leaves
            float   mistGrowth     = 0.22f;// m/s, the fine ones spreading
            float   dropGrowth     = 0.28f;// m/s, the heavy ones drawing apart
            float   shutter        = 1.f / 250.f;// s a drop is drawn out over along its way (a long one makes smoke of it)
            float   drawnOut       = 0.3f;// how far the wind draws fine spray out: radii added to each end by half its life
            float   minPixels      = 1.6f;// the least a sprite is drawn across

            std::optional<Vector3> focus;// the middle of the light grid, world; none: where the sources are, else ahead of the view
            Vector3 lightExtent{44.f, 20.f, 44.f};// m, its sides (seen from further off than they are long: as many times more)
            std::uint32_t lightResolution = 112;  // voxels along the longest side (latched)
        };

        struct TracedRepr {// procedural-AABB BLAS
            float radiusScale = 1.f;// AABB dilation vs the render radius
            bool  enabled     = false;
        };

        // ── EMITTER (Ownership::Renderer) — plans/particle-atmosphere.md F-C ──
        //
        // The device emitter is STATELESS and CLOSED FORM: a slot's position is
        // f(seed, slot, t), evaluated from scratch every frame by one compute
        // thread. There is no integration, no ping-pong pair of buffers and no
        // per-frame state anywhere, which is not an implementation detail but
        // the reason the mode is worth having:
        //
        //   • DETERMINISM. The same params and the same t give the same bytes,
        //     in this process and in the next one. An integrator's state is a
        //     function of every frame that came before it; a closed form is a
        //     function of nothing but its arguments.
        //   • EXACT MOTION VECTORS. The same dispatch writes f(t) and f(t - dt)
        //     into positions and prevPositions, so the two can never disagree
        //     about which frame they describe — the whole staleness bug class
        //     that copy-the-previous-buffer schemes carry (see the prevVertex
        //     notes in the deforming-geometry path) simply does not exist.
        //   • FREE SEEKING. setEmitterTime(8.f, dt) is valid with no warm-up, so
        //     a headless capture can jump straight to t = 8 s.
        //
        // ARCHETYPES ARE PARAMETERS, NOT SHADER VARIANTS. Snow, rain, embers and
        // dust motes are four points in this struct, not four shaders — which is
        // what keeps the dispatch count at one per field however many kinds of
        // weather a scene has.
        //
        //   snow  velocity {0,-1.1,0}, accel 0, driftAmplitude ~0.35,
        //         driftFrequency ~0.12, lifetime = fall height / speed
        //   rain  velocity {0,-9,0}, driftAmplitude ~0.02, short lifetime
        //   ember velocity {0,+1.4,0}, accel {0,+0.4,0}, speedSpread ~0.5,
        //         driftGrowth 1 (the tips wander, the base is steady), duty < 1
        //   mote  velocity ~0, driftAmplitude ~0.15, driftFrequency ~0.05,
        //         spawnHalfExtent = the whole room
        //
        // WHERE THE PARTICLES ARE. Positions are written in the FIELD'S LOCAL
        // space; the field's matrixWorld is applied downstream by every consumer
        // (the raster proxy's model matrix, the density splat's world matrix),
        // exactly as it is for a HostRing field. So a Renderer field can be
        // parented and moved and its emitter parameters do not change.
        //
        // THE STEADY-STATE CLOUD IS THE SPAWN BOX SWEPT ALONG THE TRAJECTORY.
        // Slots are born uniformly in [spawnCenter ± spawnHalfExtent] with
        // uniformly distributed ages, so at constant velocity the visible volume
        // is that box smeared over velocity * lifetime. Author a SNOW field as a
        // thin slab at the TOP of the volume with lifetime = height / speed —
        // not as a box the size of the volume, which gives a triangular density
        // ramp instead of an even snowfall.
        struct EmitterParams {
            // Birth region, field-local. A thin slab is an emission plane.
            Vector3 spawnCenter{0.f, 0.f, 0.f};
            Vector3 spawnHalfExtent{5.f, 0.1f, 5.f};

            // Initial velocity (m/s) and its per-particle spread. speedSpread is
            // an ISOTROPIC perturbation in m/s added to the vector, so it reads
            // as a cone on a directional emitter and as a puff on a still one —
            // one knob instead of a cone angle plus a speed jitter.
            Vector3 velocity{0.f, -1.f, 0.f};
            float   speedSpread = 0.f;
            // Constant acceleration (m/s^2): gravity is -Y, buoyancy is +Y.
            // Falling snow and rain use ZERO — they are at terminal velocity,
            // which is a constant, and an accelerating flake is a bug you have
            // to author around.
            Vector3 accel{0.f, 0.f, 0.f};
            // Uniform horizontal drift (m/s). Kept separate from `velocity`
            // because it is a property of the SCENE (and is usually animated)
            // rather than of the emitter; the two are summed on the way to the
            // shader, so `velocity + wind` is what a particle actually flies.
            Vector3 wind{0.f, 0.f, 0.f};

            // ── Curl-style drift ────────────────────────────────────────────
            // Sums of phase-shifted sines with incommensurate frequencies: a
            // wandering, non-repeating displacement that is a PURE FUNCTION of
            // t (no noise texture, no integrated turbulence, nothing to seek
            // past). driftScale couples the phase to the particle's own
            // position, which turns a field of independently wobbling flakes
            // into gusts travelling through the volume.
            float driftAmplitude = 0.f;// metres
            float driftFrequency = 0.f;// Hz of the slowest term
            float driftGrowth    = 0.f;// 0 = constant, 1 = ramps in over the life
            float driftScale     = 0.f;// metres of spatial wavelength; 0 = per-slot phase only

            // ── Life cycle ──────────────────────────────────────────────────
            // A slot repeats with period `lifetime` (jittered per slot) and is
            // ALIVE for the first `dutyCycle` of it. Outside that window it
            // writes the w < 0 dead sentinel — the one liveness rule every
            // consumer already tests — so duty < 1 gives a field whose mass
            // breathes rather than sitting at a constant particle count.
            float lifetime       = 4.f;
            float lifetimeJitter = 0.f;// +/- fraction of lifetime, [0,1]
            float dutyCycle      = 1.f;// alive fraction of the period, (0,1]

            // Per-particle radius, written into w. Under
            // WSemantic::Radius the mesh proxy scales by w / uniformRadius, so
            // sizeJitter is where flake-size variety comes from; under
            // WSemantic::InvMass w is only ever tested for the sentinel and the
            // value is inert.
            float size       = 0.02f;
            float sizeJitter = 0.f;// +/- fraction of size, [0,1]

            // ── CAMERA FOLLOW: the field as a TORUS around a moving centre ──
            // A weather field is a patch of world by default, which is right for
            // a snow flurry over one shore and wrong for weather — walk out of
            // the patch and the snow stops, and F4 shipped exactly that ("a
            // fixed grid that does nothing for the overall scene").
            //
            // With `follow` on, the trajectory is evaluated in world space
            // EXACTLY as before and the result is then WRAPPED TOROIDALLY into
            // a lateral box centred on followCenter():
            //
            //     xz = boxMin.xz + mod(xz - boxMin.xz, boxSize.xz)
            //
            // The wrap PERIOD is the spawn slab's own lateral size
            // (2·spawnHalfExtent.xz) and that is not a convenience — a uniform
            // distribution over exactly one period folds to a uniform
            // distribution, so the wrap is measure preserving and the snowfall
            // stays even. Any other period would bunch the flakes.
            //
            // Y IS NEVER WRAPPED. The fall is what makes snow snow; only the
            // lateral extent is a tiling of the same weather.
            //
            // Nothing about the trajectory changes, so determinism, seeking and
            // exact motion vectors all survive: the wrap is a pure function of
            // the position and the centre, applied identically to f(t) and
            // f(t − dt).
            bool follow = false;
            // The centre is SNAPPED to this lattice (metres, 0 = no snapping)
            // before it reaches the shader. Between snaps the field is exactly
            // world anchored — a slow pan shows real parallax rather than a
            // volume sliding with the eye — and the wrap seam sits still
            // instead of churning with every camera jiggle.
            //
            // CHOOSE IT AS AN INTEGER NUMBER OF DENSITY VOXELS when the field
            // also carries a DensityRepr that follows the same centre: a snap
            // of half a voxel re-phases the whole volume against its own
            // lattice and the haze visibly swims. (Same class of error as a
            // per-frame-fitted density box, which is why FireEffect's boxes are
            // fixed.)
            float followSnap = 4.f;

            // ── F5: ANALYTIC SURFACE INTERACTION (rest + splatter) ──────────
            // Snow that RESTS on what is under it and rain that SPLASHES where
            // it lands, without giving up the closed form.
            //
            // A compute pass bakes a top-down HEIGHT MAP of the scene over this
            // field's lateral footprint (particle_height_bake.comp — one ray
            // query straight down per texel, the cloud-shadow map's structure
            // with a TLAS trace where its cloud march is). The emitter then
            // SOLVES, inside f(seed, t), for the age at which the trajectory's
            // own height meets the baked height under its own drifted xz, and
            // clamps the particle there. Landing, resting, fading and (for
            // rain) splashing are all still pure functions of (seed, t), so
            // every property the mode exists for survives intact:
            //
            //   • DETERMINISM and SEEKING — nothing accumulates; setEmitterTime
            //     to any t reproduces the resting flakes exactly as well as the
            //     falling ones.
            //   • EXACT MOTION VECTORS — a resting particle writes pos ==
            //     prevPos bit-identically, i.e. zero motion, which is the
            //     truth about a flake lying on a roof.
            //   • ZERO PER-PARTICLE CPU — the host writes one 64 B record.
            //
            // ── LIMITS, stated up front rather than discovered ──────────────
            //   • Flakes rest and FADE. They do not accumulate into a snowpack:
            //     a snowpack is a change to the SURFACE (geometry, albedo,
            //     material), not to the particles, and it is a separate
            //     project.
            //   • The bake sees the scene AS IT WAS AT BAKE TIME. Dynamic
            //     objects do not carve flake shadows unless something re-bakes;
            //     the renderer re-bakes on a structural scene change (the same
            //     trigger as an entry-list rebuild) and whenever the follow
            //     centre snaps, and that is all.
            //   • A top-down height map has no overhangs. A flake rests on the
            //     FIRST surface below the cloud, which is what snow does; it
            //     will not settle on a shelf under a table.
            struct Surface {
                bool enabled = false;

                // Half-size of the SQUARE bake footprint, field-local metres.
                // 0 = use spawnHalfExtent.xz — which is also the toroidal wrap
                // period, so a FOLLOWING field's bake covers exactly the box
                // its flakes are folded into, no more and no less.
                float extent = 0.f;
                // Texels per axis. Clamped to [16, 1024]; 256 over a 48 m box
                // is 19 cm per texel and 256 KB per ring slot.
                //
                // The map is sampled NEAREST, deliberately. Bilinear across a
                // roof edge interpolates between the roof and the ground three
                // metres below it and rests flakes in mid-air on the ramp
                // between them; nearest quantises the LANDING POINT in xz to a
                // texel and puts every flake on a real surface.
                std::uint32_t resolution = 256;

                // The vertical search band, FIELD-LOCAL. Rays start at
                // `searchTop` and run down `searchTop - searchBottom` metres.
                // searchTop == searchBottom (the default pair) means "derive
                // it": the top is the spawn slab's own ceiling and the bottom
                // is one lifetime of fall below it, which is the band the
                // trajectory can actually occupy.
                float searchTop    = 0.f;
                float searchBottom = 0.f;

                // Metres above the baked surface the particle's CENTRE rests.
                // A flake proxy is a solid with a radius, so 0 buries half of
                // it; the sensible value is around the particle's own size.
                float bias = 0.f;

                // How long a landed particle holds its position before it
                // starts to fade, seconds, and the hashed +/- fraction of that
                // per slot. A field whose flakes all vanish together reads as a
                // blink; the jitter is the whole cost of avoiding it.
                float restSeconds = 3.f;
                float restJitter  = 0.6f;
                // Seconds of shrink-to-nothing after the rest. The fade is a
                // RADIUS ramp — w is the radius under WSemantic::Radius, so the
                // mesh proxy and the billboard both take it for free and no
                // alpha channel is needed anywhere.
                float fadeSeconds = 1.2f;

                // ── Rain: the splash ────────────────────────────────────────
                // > 0 makes a landed particle spend this long as an expanding,
                // flattened RING at its landing point instead of resting as a
                // drop. The ring is drawn by the billboard representation,
                // which recovers the splash's phase from the radius the emitter
                // wrote into w (see BillboardRepr and the vertex shader): a
                // scale ABOVE 1 can only mean a splash, because nothing else in
                // the lifecycle ever grows a particle.
                float splashSeconds = 0.f;
                // Ring radius at the end of the splash, in multiples of the
                // particle's own radius. Also the decode divisor, so the
                // renderer keeps it in step with the billboard record.
                float splashGrow = 7.f;
            };
            Surface surface;

            std::uint32_t seed = 20260812u;
        };

        // Throws std::invalid_argument on capacity == 0. See the churn contract
        // in the file header before choosing a capacity — and, for
        // Ownership::Interop, the reproducibility forfeit stated there.
        static std::shared_ptr<ParticleField> create(const Config& config);

        [[nodiscard]] const Config& config() const { return config_; }
        [[nodiscard]] std::uint32_t capacity() const { return config_.capacity; }

        // Turn the mesh representation on: every live particle draws `proxy`
        // once, with `material`, as ONE indirect draw (Vulkan only).
        //
        // Use this rather than mutating meshRepr() by hand. `material` must ALSO
        // be the field's Mesh material — the G-buffer shades a particle through
        // the field entry's MaterialDesc slot, which is derived from
        // Object3D::material() like every other mesh — and this is what keeps
        // the two in step. The field's own Mesh GEOMETRY is deliberately left
        // as the zero-area placeholder (see the file header): the proxy is
        // pulled bindlessly by the particle vertex stage, never rasterised at
        // the field origin, and never put in the field's BLAS.
        void setMeshRepr(std::shared_ptr<BufferGeometry> proxy,
                         std::shared_ptr<Material>       material);

        // Turn the density representation on: every live particle adds
        // `sigmaPerParticle` (1/m) of extinction to the world box
        // [center - halfExtent, center + halfExtent], sampled by the froxel
        // volumetrics of EVERY view (on GL: see the file header). Objects behind the box are
        // attenuated, clustered lights inside it glow, and the ambient/sky
        // in-scatter fills it — with no per-view particle work.
        //
        // Use this rather than mutating densityRepr() by hand for the first
        // enable: `resolution` is latched the frame the volume is allocated,
        // and this is the call that makes that moment explicit. center /
        // halfExtent / sigmaPerParticle stay live-editable afterwards.
        void setDensityRepr(const Vector3& center, const Vector3& halfExtent,
                            float sigmaPerParticle, std::uint32_t resolution = 128);

        // Turn the billboard representation on: every live particle draws one
        // camera-facing additive quad, sized from its own radius times
        // `sizeScale`, composited after the upscalers on Vulkan.
        //
        // Use this rather than setting billboardRepr().enabled by hand — it is
        // the call that makes the two colours explicit, and they are what the
        // look is. Everything else on BillboardRepr stays live-editable.
        void setBillboardRepr(const Color& colorHot, const Color& colorCool,
                              float intensity = 1.f, float sizeScale = 1.f);

        [[nodiscard]] MeshRepr&      meshRepr() { return meshRepr_; }
        [[nodiscard]] const MeshRepr& meshRepr() const { return meshRepr_; }
        [[nodiscard]] BillboardRepr& billboardRepr() { return billboardRepr_; }
        [[nodiscard]] const BillboardRepr& billboardRepr() const { return billboardRepr_; }
        [[nodiscard]] DensityRepr&   densityRepr() { return densityRepr_; }
        [[nodiscard]] const DensityRepr& densityRepr() const { return densityRepr_; }
        // A field whose density is a solved smoke (see GridSmoke). `resolution`
        // is the smoke's cells per axis of the world box (the air has half as
        // many) and is latched at the first frame; 192 is a good plume, 256 a
        // hero shot.
        static std::shared_ptr<ParticleField> createGridSmoke(const Vector3& center, const Vector3& halfExtent,
                                                              std::uint32_t resolution = 192);
        [[nodiscard]] GridSmoke&       gridSmoke() { return gridSmoke_; }
        [[nodiscard]] const GridSmoke& gridSmoke() const { return gridSmoke_; }
        // Throw the solved state away (zero density, velocity and pressure) and restart the clock at gridSmoke().time.
        void resetGridSmoke() { ++gridSmokeResets_; }
        [[nodiscard]] std::uint64_t gridSmokeResets() const { return gridSmokeResets_; }
        // A field that is solved water (see GridLiquid) in the world box `center` +- `halfExtent`, with
        // `resolution` cubic cells along its longest axis; the box grows to whole cells along the others.
        // `whitewater` is how many spray, foam and bubble particles it can hold (its capacity; 0 = none).
        static std::shared_ptr<ParticleField> createGridLiquid(const Vector3& center, const Vector3& halfExtent,
                                                               std::uint32_t resolution = 96,
                                                               std::uint32_t whitewater = 1'000'000);
        [[nodiscard]] GridLiquid&       gridLiquid() { return gridLiquid_; }
        [[nodiscard]] const GridLiquid& gridLiquid() const { return gridLiquid_; }
        // The water's surface as a mesh the renderer fills on the device every frame (GridLiquid::surface): drawn
        // with `material`, closed (the water is inside it, for a transmissive material's refraction), holding at
        // most `maxTriangles` (3 vertices each, 24 bytes a vertex on the host and again on the device; a surface
        // that needs more is cut). All of it is drawn and built into the ray-tracing structure every frame, the
        // unused part at a small cost, so size it to the water. Add it to the scene. Made once: a second call
        // returns the same mesh.
        std::shared_ptr<Mesh> createGridLiquidSurface(std::shared_ptr<Material> material,
                                                      std::uint32_t maxTriangles = 1'000'000);
        // Throw the water away, seed the fills again and restart the clock at gridLiquid().time.
        void resetGridLiquid() { ++gridLiquidResets_; }
        [[nodiscard]] std::uint64_t gridLiquidResets() const { return gridLiquidResets_; }

        // A field that is spray (see Spray) of at most `capacity` parcels (clamped to 1'048'575), its sprites set up:
        // alpha-over, the atlas below, soft where they meet the scene.
        static std::shared_ptr<ParticleField> createSpray(std::uint32_t capacity = 400'000);
        [[nodiscard]] Spray&       spray() { return spray_; }
        [[nodiscard]] const Spray& spray() const { return spray_; }
        // Every parcel gone, and the pool's random streams from the start.
        void resetSpray() { ++sprayResets_; }
        [[nodiscard]] std::uint64_t sprayResets() const { return sprayResets_; }
        // The pictures a parcel is drawn with, 8 x 8: four columns of drops and four of mist, a row an optical depth
        // (4 .. 0.01: a torn sheet, filaments, separate drops). Red is the mist's thickness / 4, 1 in the mean over the
        // disc; alpha the share the drops cover.
        static std::shared_ptr<Texture> sprayAtlas();

        [[nodiscard]] TracedRepr&    tracedRepr() { return tracedRepr_; }
        [[nodiscard]] const TracedRepr& tracedRepr() const { return tracedRepr_; }

        // ── Ownership::HostRing ─────────────────────────────────────────────
        // Point the field at n host positions laid out as ParticlePos (== 16 B
        // PxVec4). The ONLY per-particle CPU cost in the whole design, and it
        // is one memcpy, not a loop. n > capacity() is clamped to capacity.
        // Also sets the live count to n.
        //
        // THROWS on an Ownership::Renderer field: its positions live in device
        // memory the host cannot map, and a silent no-op here would render an
        // empty field with no diagnostic anywhere.
        //
        // THROWS on an Ownership::Interop field for the same reason — its
        // positions are written by the foreign device API, and host data
        // submitted here would go nowhere — with ONE exception:
        // hostFallback() below.
        //
        // `dtSec` is the interval this submit ADVANCED the pool over — the same
        // role setEmitterTime's dt plays for a Renderer field, and used for the
        // same one thing: turning BillboardRepr::stretchSeconds into a streak
        // length under Config::hostStableSlots. Leave it 0 (the default) and
        // the field assumes 1/60 s; it is only read when the stretch is on.
        void submit(const void* pxVec4Array, std::uint32_t n, float dtSec = 0.f);
        // Seconds the last submit advanced the pool over. See submit().
        [[nodiscard]] float hostDt() const { return hostDt_; }

        // ── Ownership::Interop: the fallback leg ────────────────────────────
        // Set by the RENDERER, once, when it discovers that this device cannot
        // export memory to a foreign API at all (no VK_KHR_external_memory_*),
        // so no import and no device-to-device copy is possible. The renderer
        // then allocates the field exactly as it would a HostRing one and says
        // so on stderr; submit() becomes legal, and an application that kept
        // its pull-to-host path (it should — it is the A/B leg) feeds the field
        // through it with no other change. A field that silently rendered
        // nothing on such a device would be the worst of the three outcomes,
        // which is why this exists rather than a throw at create().
        //
        // An APPLICATION may set it too, for the mirror-image failure: the
        // export succeeded but the foreign API refused to IMPORT it, so again
        // nothing will ever write the device buffer and the host path is the
        // only one left. It is a one-way switch either way.
        [[nodiscard]] bool hostFallback() const { return hostFallback_; }
        // The staging block is allocated HERE rather than at construction, so
        // an Interop field that works costs the host not one byte for the
        // ability to fall back.
        void setHostFallback() {
            hostFallback_ = true;
            host_.resize(config_.capacity);
        }

        // ── Ownership::Renderer ─────────────────────────────────────────────
        // Install the closed-form trajectory the device emitter evaluates. Free
        // to call every frame — the parameters are O(1) bytes and are published
        // to the GPU as push constants, so animating the wind costs nothing.
        //
        // THROWS on a HostRing / Interop field: there is no emitter there, and
        // parameters that nothing reads are worse than an exception.
        void setEmitter(const EmitterParams& params);
        [[nodiscard]] const EmitterParams& emitter() const { return emitter_; }

        // Advance the emitter to ABSOLUTE time `timeSec`. Not a delta: the
        // trajectory is closed form in t, so any t is valid in any order and a
        // capture may seek.
        //
        // `dtSec` is the interval the MOTION VECTORS are taken over — the same
        // dispatch writes f(t) and f(t - dtSec) — so pass the frame's own delta.
        // Pass 0 to freeze the field: every particle then reprojects onto itself
        // and TAA converges completely, which is what a still capture wants.
        //
        // NEVER a wall clock: the caller owns the clock, so a headless capture
        // is a function of its frame index and nothing else. THROWS on a
        // non-Renderer field.
        void setEmitterTime(float timeSec, float dtSec);
        [[nodiscard]] float emitterTime() const { return emitTime_; }
        [[nodiscard]] float emitterDt() const { return emitDt_; }

        // Move the centre of the toroidal follow box (EmitterParams::follow).
        // Pass the CAMERA's world position — snowfall that follows anything
        // else is not weather. WORLD space; the backend converts to the field's
        // own space with the field's world matrix.
        //
        // The value is snapped to EmitterParams::followSnap here, and
        // followCenter() reads back the SNAPPED point, which is the number a
        // caller must use to place anything that has to agree with the wrap box
        // — above all the field's own DensityRepr::center. Reading the camera
        // position twice and snapping it twice would work until someone changed
        // one of the two expressions.
        //
        // Free to call every frame (it writes two floats) and DETERMINISTIC by
        // construction: under a scripted camera the snapped centre is a pure
        // function of the frame index, so a --shot/--seq capture is still a
        // function of its frame index and nothing else. THROWS on a
        // non-Renderer field.
        void setFollowCenter(const Vector3& worldCenter);
        [[nodiscard]] const Vector3& followCenter() const { return followCenter_; }

        // Per-particle orientation, as n quaternions in (x, y, z, w) order.
        // Requires Config::orientations. WRITE-ONCE by contract: the device
        // buffer is a single instance (not ringed), because the plan's model is
        // "written once, at slot claim" — an orientation set is authored with
        // the field, not animated. Rewriting it while frames are in flight is
        // a host write to a buffer the GPU may be reading; if a sim ever needs
        // per-frame orientation it needs a ring, exactly like positions.
        // Encoded to snorm16x4 (8 B/particle on the device, versus the 36 B of
        // host floats per instance the InstancedMesh path carried).
        void setOrientations(const float* quatXyzw, std::uint32_t n);

        // Per-particle appearance, as n vec4s in (r, g, b, a) order: rgb is
        // LINEAR HDR radiance (the same domain BillboardRepr::colorHot is in)
        // and a is reserved for the phase-2 alpha-over opacity. Requires
        // Config::attributes.
        //
        // WRITE-ONCE by contract, for exactly the reason setOrientations is:
        // the device buffer is a single instance, not a ring, so rewriting it
        // while frames are in flight is a host write to memory the GPU may be
        // reading. A sim that needs per-frame colours wants the INTEROP leg,
        // where the attribute buffer is exported alongside the positions and
        // the foreign API writes it device-to-device — which is the mode this
        // feature exists for.
        //
        // THROWS on an Ownership::Interop field that is not in hostFallback():
        // its attributes are written by the foreign API, and host bytes here
        // would go nowhere — the same rule, and the same one exception, as
        // submit().
        void setAttributes(const float* rgba, std::uint32_t n);

        // For HostRing, submit() sets it; this setter exists to park a field
        // (setLiveCount(0)) without re-submitting positions.
        //
        // For Ownership::Renderer the count is CAPACITY, set at construction and
        // written to the device once: a stateless emitter has no compaction and
        // no free list, so every slot is dispatched every frame and the ones
        // outside their lifetime window identify themselves with the w < 0
        // sentinel. Nothing is gained by tracking a second, redundant number
        // that would have to be recomputed on the host from the same closed form
        // the GPU is already evaluating. setLiveCount(0) still parks the field —
        // that is the one legitimate use of this setter in Renderer mode, and it
        // skips the emit dispatch entirely.
        void setLiveCount(std::uint32_t n);
        [[nodiscard]] std::uint32_t liveCount() const { return liveCount_; }

        [[nodiscard]] const std::string& type() const override {
            static const std::string typeName = "ParticleField";
            return typeName;
        }

        // ── Renderer-internal ───────────────────────────────────────────────
        // What GLRenderer draws in the field's place (gl/GLParticleField).
        struct StandIn {
            virtual ~StandIn() = default;
        };
        std::shared_ptr<StandIn> standIn;

        // The staging block submit() writes. Sized to capacity once, at create,
        // and never reallocated. The Vulkan backend copies the live prefix into
        // the current ring slot inside its post-fence window; the serial is what
        // lets a slot skip a copy it already has.
        [[nodiscard]] const std::vector<ParticlePos>& hostPositions() const { return host_; }
        [[nodiscard]] std::uint64_t dataSerial() const { return dataSerial_; }

        // snorm16x4 quaternions, 4 shorts per particle, sized to capacity when
        // Config::orientations is set and empty otherwise. The serial is 0
        // until setOrientations() is first called, which is what lets the
        // backend skip allocating the buffer for a field that never uses one.
        [[nodiscard]] const std::vector<std::int16_t>& hostOrientations() const { return ori_; }
        [[nodiscard]] std::uint64_t orientationSerial() const { return oriSerial_; }

        // rgba floats, 4 per particle, sized to capacity once setAttributes has
        // been called and empty otherwise. The serial is 0 until then, which is
        // what lets the backend skip the upload for an interop field whose
        // attributes only ever arrive on the device.
        [[nodiscard]] const std::vector<float>& hostAttributes() const { return attr_; }
        [[nodiscard]] std::uint64_t attributeSerial() const { return attrSerial_; }

        explicit ParticleField(const Config& config);
        ~ParticleField() override = default;

    private:
        Config        config_;
        std::uint32_t liveCount_  = 0;
        std::uint64_t dataSerial_ = 1;// bumped by submit/setLiveCount
        bool          hostFallback_ = false;// Interop on a device that cannot export

        std::vector<ParticlePos> host_;
        // Ownership::HostRing: what the last submit says its own step was.
        float                     hostDt_ = 1.f / 60.f;
        std::vector<std::int16_t> ori_;// snorm16x4, 4 per particle
        std::uint64_t             oriSerial_ = 0;
        std::vector<float>        attr_;// rgba, 4 per particle
        std::uint64_t             attrSerial_ = 0;

        MeshRepr      meshRepr_;
        BillboardRepr billboardRepr_;
        DensityRepr   densityRepr_;
        TracedRepr    tracedRepr_;
        GridSmoke     gridSmoke_;
        std::uint64_t gridSmokeResets_ = 0;
        GridLiquid    gridLiquid_;
        std::uint64_t gridLiquidResets_ = 0;
        Spray         spray_;
        std::uint64_t sprayResets_ = 0;

        // Ownership::Renderer only. Deliberately NOT behind dataSerial_: the
        // emitter's whole state is O(1) bytes that ride in a push constant, so
        // there is nothing to version-gate and no upload to skip.
        EmitterParams emitter_;
        float         emitTime_ = 0.f;
        float         emitDt_   = 1.f / 60.f;
        // SNAPPED world centre of the follow box. Its default of the origin is
        // the honest one: a follow field nobody drives is a patch centred on
        // the world origin, i.e. exactly the pre-follow behaviour of a field
        // sitting at its own position.
        Vector3       followCenter_{0.f, 0.f, 0.f};
    };

}// namespace threepp

#endif//THREEPP_PARTICLEFIELD_HPP
