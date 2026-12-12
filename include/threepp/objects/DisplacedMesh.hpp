// A mesh whose vertex positions are GPU-displaced every frame from
// height/displacement textures. Designed for use with the Vulkan path
// tracer: the renderer recognises the type, runs the displacement
// compute pass, and rebuilds the BLAS in-place every frame.
//
// Typical usage (see examples/projects/Ocean):
//
//   auto plane = PlaneGeometry::create(40.f, 40.f, 255, 255);
//   plane->rotateX(-math::PI / 2.f);
//   auto mat   = MeshPhysicalMaterial::create();
//   mat->setIor(1.33f);
//   mat->transmission = 1.f;
//   mat->roughness    = 0.05f;
//   auto ocean = DisplacedMesh::create(plane, mat);
//   scene->add(ocean);
//
// The renderer looks up the FFT cascade textures by (currently) a single
// known channel — this header exposes only the public-facing knobs;
// renderer-side state lives in VulkanRenderer.cpp's DisplacedMeshState.

#ifndef THREEPP_DISPLACEDMESH_HPP
#define THREEPP_DISPLACEDMESH_HPP

#include "threepp/objects/Mesh.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class DisplacedMesh : public Mesh {

    public:
        struct Params {
            // World-space tile sizes for each cascade (the FFT texture wraps
            // once per tile). 0 disables that cascade; cascade 0 must be > 0.
            float tileSize0 = 40.0f;
            float tileSize1 =  0.0f;
            float tileSize2 =  0.0f;

            // Wind direction and strength (m/s). windTheta is the direction
            // the wind blows TOWARD, in radians in the world XZ plane:
            // (cos windTheta, sin windTheta), 0 = toward +X, pi/2 = toward +Z.
            // The waves run that way: the spectrum's directional spreading is
            // the measured one (see "What every ocean is" below), so windTheta
            // is the direction the sea is seen to travel. Speed sets the
            // overall amplitude via the Phillips spectrum.
            float windTheta = 0.0f;
            float windSpeed = 12.0f;

            // Fetch: metres of open water the wind has blown across. 0 (the
            // default) = a FULLY DEVELOPED sea — the plain Phillips /
            // Pierson-Moskowitz spectrum, whose peak sits at ~8 V²/g (80 m
            // at 9.5 m/s, 260 m at 17) with most of the height in that
            // swell. A finite fetch gives the JONSWAP young sea a coastal
            // vessel actually sails in: the peak moves to shorter waves
            // (∝ fetch^(2/3)), the short-wave tail gains energy
            // (∝ fetch^-0.22) and the peak sharpens (γ → 3.3). 20–40 km
            // puts a 9.5 m/s sea's peak at 20–35 m with ~1 m significant
            // height instead of 80 m / 2 m — the same wind, a far busier
            // surface at the scale of a 10 m hull. Saturates at the fully
            // developed fetch (~1600 V² m, i.e. 145 km at 9.5 m/s). Live-
            // tunable like windSpeed: the renderer regenerates the spectra.
            float fetch = 0.0f;

            // What every ocean is, with no switch (each was one once): the
            // spectrum at Pierson and Moskowitz's own constants, so the
            // significant height is 0.21 U^2 / g, from 4.5 m/s up; below that
            // the wind has not grown it all: under 0.4 m/s a mirror, at a
            // light air (to 2.5 m/s) slow, low ripples at the spectrum's
            // peak and none of its short, quick waves, and up to 4.5 m/s the
            // short waves last, each wave from the wind that beats its
            // viscous damping (phillips_spectrum.comp, windGrowth); its energy spread over
            // directions as Donelan, Hamilton and Hui (1985) and Banner (1990)
            // measured it, a narrow fan downwind at the spectral peak that
            // widens for the short waves, so the sea travels with the wind
            // (the symmetric cos^2 it replaced sent as much energy upwind and
            // drew a standing slosh); normals of the surface the
            // choppy displacement draws, the finest cascade's slope from its
            // moment chain; the 3 to 9 m waves as geometry; whitecaps
            // that are crest foam: laid where the drawn surface nears a fold,
            // along the crest, kept on the water it was laid on and aged
            // there (foam_crest.comp; foamAmount scales it); and the foam the
            // sea makes where it meets something still and solid, a pile, a
            // rock, a quay or a beach: laid where the drawn water drives into
            // it, so a collar comes with each wave and grows with the sea, and
            // carried off, torn into lace and aged by the wake field's shore
            // windows (see WakeField; nothing on a calm sea, and nothing round
            // a vessel or anything else that moves); and over shallow water a
            // sea that feels the bed: each cascade shoaled a little and held
            // under the breaking limit (the significant height at most 0.42 of
            // the depth, the shore windows' sounding of the bed), so a flat or
            // a cove calms and no trough shows the bottom, and where a crest
            // there nears the limit it breaks, its foam running in toward the
            // shore and up and back on a beach (shore_source.comp; nothing in
            // a calm, nothing where the water is deep).

            // Choppy Wave Model (default ON; off is the historical chop,
            // `choppiness` of the horizontal displacement and no limiter).
            // It draws the surface as the first-order Lagrangian sea of
            // Nouguier, Guerin and Chapron (2009), x = q + D(q) with the full
            // horizontal displacement D, i.e. choppiness 1 whatever the field
            // below says, so crests are as peaked and troughs as broad as
            // linear Lagrangian theory makes them. A per-vertex limiter keeps
            // the Jacobian of the drawn map at or above kCwmMinJacobian by
            // taking the largest choppiness <= 1 that satisfies it there, so
            // the mesh never loops; vertex normals are the displaced
            // surface's own. The environment variable THREEPP_OCEAN_CWM =
            // 1 / 0 forces it on / off for every ocean. Live-tunable.
            bool cwm = true;

            // Second-order bound waves (default ON). They add the narrow-band
            // second-order harmonic of Longuet-Higgins (1963) and Tayfun
            // (1980), eta2 = (k_m / 2)(eta^2 - |R[eta]|^2), to cascades 0 and
            // 1, k_m the band's mean wavenumber and R the Riesz transform,
            // the Hilbert transform's 2D form (Felsberg and Sommer 2001),
            // which is minus the unit-choppiness horizontal displacement the
            // cascade already carries: crests higher and sharper, troughs
            // flatter, height skewness 3 sigma k_m, for waves from any
            // direction. Normals follow. With crestSharpness on, a steep
            // band's harmonic is exaggerated (see there). Held at
            // kStokesHarmonicCap of the band's local amplitude. A cascade
            // the host supplies (externalCascades) gets none: k_m is its
            // spectrum's, and the supplied field replaced that sea.
            // THREEPP_OCEAN_BOUND_WAVES = 1 / 0 forces it. Live-tunable.
            bool boundWaves = true;

            // Wave reflections (default OFF, the historical mirror). The
            // water's mirror ray passes THROUGH any other part of the water
            // it meets and shades whatever lies beyond, usually the seabed:
            // wherever a wave's face cannot see the sky past its neighbour,
            // the reflection is the bottom's, a black spot or a dark slit
            // along a crest, and more of them the steeper the sea. ON shades
            // the wave the ray meets as water: its Fresnel share mirrors on
            // to the sky above it, the rest is the deep body colour, the way
            // every other ray in the renderer already sees water.
            // THREEPP_OCEAN_WAVE_REFLECTIONS = 1 / 0 forces it. Live-tunable.
            bool waveReflections = false;

            // The measured short-wave spectrum (default OFF, the historical
            // Phillips tail alone). The k^-3 tail carries a constant slope
            // variance per octave and no dependence on the wind, while the
            // real short waves get steeper as the wind rises: at 16 m/s the
            // drawn sea had a quarter of Cox and Munk's (1954) mean square
            // slope. ON adds the short-wave curvature spectrum of Elfouhaily,
            // Chapron, Katsaros and Vandemark (1997), "A unified directional
            // spectrum for long and short wind-driven waves", J. Geophys. Res.
            // 102(C7), eq. 40-44: B_h = (alpha_m / 2)(c_m / c) F_m, its
            // saturation level alpha_m set by the friction velocity, its
            // gravity-capillary peak at k_m = 370 rad/m, c_m = 0.23 m/s. It is
            // faded in from twice to sixteen times the spectral peak's
            // wavenumber, so the long waves and Hs keep their spectrum, and
            // what lies beyond the fine cascade's roll-off and Nyquist (the
            // capillary peak) is not dropped: its slope variance goes to the
            // shade's roughness through the fine cascade's moment chain
            // (needs chopNormals for that part). Read when the renderer first
            // sees the mesh. THREEPP_OCEAN_SHORT_WAVE_SPECTRUM = 1 / 0 forces it.
            bool shortWaveSpectrum = false;

            // Hull contact (default off): the sea meets a vessel's side
            // instead of easing onto her waterline plane over a margin of up
            // to 2 m around her footprint. The blend to the plane keeps to a
            // narrow band (0.2 x her half beam, 0.15 to 0.6 m), so the waves
            // and the wake field's own bow wave (WakeField::rippleHeights)
            // stand at full height against her; inside the footprint the
            // water is still her waterline plane, so none comes up through
            // her. THREEPP_OCEAN_HULL_CONTACT = 1 / 0 forces it.
            bool hullContact = false;

            // Crest sharpness (default 2; 0 = the plain Choppy Wave Model). A
            // LOOK CONTROL, not physics: a sum of linear waves, even drawn as
            // the Lagrangian sea of the Choppy Wave Model, keeps every crest
            // as round as its neighbours, where a real wind sea's crests
            // steepen where a group of waves piles up, sharpen, break and go
            // round again as the crest runs on out of the group. So where a
            // band's envelope steepness k_m a passes kCrestGateLow (fully by
            // kCrestGateHigh), the horizontal displacement of cascades 0 and
            // 1 is drawn with a choppiness rising to 1 + s and the bound
            // harmonic (boundWaves) to kSteepBoundGain of Tayfun's, under the
            // CWM limiter (needs cwm): where the Jacobian of the drawn map
            // would fall under kCwmMinJacobian the vertex takes the largest
            // choppiness that keeps it there, so a crest becomes a ridge and
            // never loops. The crest foam measures the drawn surface (its
            // own threshold, kSteepFoldFoamJacobian), so the sharpened crests
            // are the ones that break. The vertex normals, the crest foam's
            // rest points and sampleHeight all follow the drawn surface; the
            // fine cascade keeps choppiness 1.
            // THREEPP_OCEAN_CREST_SHARPNESS = <s> forces it for every ocean.
            // Live-tunable.
            float crestSharpness = 2.f;

            // Optional swell: a second, narrow wave system from a distant
            // storm, added to the wind sea with its own height, period and
            // direction (a JONSWAP peak with gamma = 6 and cos^(2s)(theta/2)
            // spreading; sources in phillips_spectrum.comp). swellHeight is
            // its significant height in metres; 0 (the default) = no swell.
            // It lives on cascade 0 only, so its peak wavelength g Tp^2 / 2 pi
            // must lie between the cascade 0 -> 1 hand-off (longWaveHandoff,
            // a sixth of tileSize1) and tileSize0 / 2 (4 to 18 s on the
            // default 1 km ocean; an open Ocean made with a swell grows its
            // cascade-0 tile to six swell wavelengths); outside that
            // it is not drawn and the renderer says so once. swellTheta is
            // the direction it travels toward (radians, as windTheta).
            // swellSpread is s: ~25 for swell from a nearby storm, ~75 from a
            // far one (Goda 2000); values below 1 are taken as 1. Live-
            // tunable: the renderer regenerates the spectra.
            float swellHeight = 0.0f;
            float swellPeriod = 12.0f;
            float swellTheta  = 0.0f;
            float swellSpread = 50.0f;

            // Global Y-displacement multiplier. 1.0 is physical; higher values
            // exaggerate wave height.
            float waveScale = 1.0f;

            // Horizontal-displacement multiplier ("choppiness") of the
            // historical chop, read only with cwm off (the Choppy Wave Model
            // draws choppiness 1 under its limiter). 0 is a pure height-field,
            // 1 is full Tessendorf horizontal pull (sharp crests). Real ocean
            // falls around 0.4 — anything ≥ 0.8 starts producing
            // wave-folding artefacts (white spike crests).
            float choppiness = 0.45f;

            // How much of the sea's own whitecaps (the crest foam) is laid
            // down, live-tunable: 1 = all of it, 0 = none. The wake field's
            // foam is NOT scaled by this. Ocean::create derives ~size/300
            // (capped at 1), so small water stays calm.
            float foamAmount = 1.0f;

            // FFT texture resolution per cascade (must be power of two).
            // Band-passed cascades need only enough texels to resolve their
            // own wavelength band (~10 samples per shortest wavelength) — the
            // renderer's band-pass caps cascade 0 at λ ≥ longWaveHandoff (a
            // sixth of tileSize1, never under 8 of its own texels) and
            // cascade 1 at λ ≥ tileSize2, so running them at cascade-2-like
            // resolutions is pure waste. Typical trio for 1 km / 127 m /
            // 9.3 m tiles: {512, 256, 512} (Ocean::create derives exactly
            // this from its tile sizes).
            uint32_t textureSize0 = 256;
            uint32_t textureSize1 = 256;
            uint32_t textureSize2 = 256;
        };

        Params params;

        // The wave-model switches as the renderer applies them: the Params
        // field, unless its environment variable (THREEPP_OCEAN_<SWITCH> =
        // 1 / 0, read once, named with the field) forces it for every ocean.
        [[nodiscard]] bool cwmOn() const;
        [[nodiscard]] bool boundWavesOn() const;
        [[nodiscard]] bool waveReflectionsOn() const;
        [[nodiscard]] bool shortWaveSpectrumOn() const;
        [[nodiscard]] bool hullContactOn() const;
        // The horizontal-displacement scale the surface is drawn with: 1 under
        // the Choppy Wave Model, else params.choppiness.
        [[nodiscard]] float effectiveChoppiness() const;
        // Params::crestSharpness as drawn: its environment override, else the
        // field, held to [0, 4]; 0 without the Choppy Wave Model (whose
        // limiter it needs).
        [[nodiscard]] float effectiveCrestSharpness() const;
        // The largest second harmonic a band's wave is drawn with, as a share
        // of its local amplitude: Stokes' limiting wave (ka = 0.44) has
        // a2 / a = ka / 2 = 0.22. water_displace.comp's boundHeight holds it.
        static constexpr float kStokesHarmonicCap = 0.22f;
        // The steep-crest mode (effectiveCrestSharpness() > 0): where a band's
        // envelope steepness k_m a passes kCrestGateLow the crest begins to
        // sharpen, by kCrestGateHigh fully: the drawn choppiness rises to
        // 1 + sharpness and the bound harmonic to kSteepBoundGain of Tayfun's
        // (held at kStokesHarmonicCap). water_displace.comp's crestGate.
        static constexpr float kSteepBoundGain = 4.f;
        // Per cascade: cascade 0's band (the spectral peak and longer) is so
        // broad that its k_m reads its crests about half as steep as cascade
        // 1 reads its chop, so its range is about half (measured 2026-11-24).
        static constexpr float kCrestGateLow[2]  = {0.055f, 0.10f};
        static constexpr float kCrestGateHigh[2] = {0.11f, 0.20f};
        // The steep-crest mode's crest-foam threshold. Its measure is the
        // Jacobian of the drawn, sharpened surface (choppiness up to 1 + s
        // on a steep crest), so the same 0.76 that starts foam on a crest of
        // steepness 0.24 at choppiness 1 would start it at 0.14: the frame
        // went white. At 0.45 foam starts at a steepness near 0.18 (12 m/s on
        // 30 km of fetch: the steepest tenth or so of the crests break, about
        // eight caps where the plain sea showed one). A look constant, chosen
        // by eye on 2026-11-24; THREEPP_OCEAN_FOLD_FOAM_J still moves it.
        static constexpr float kSteepFoldFoamJacobian = 0.45f;
        // The crest foam's look constants (THREEPP_OCEAN_FOLD_FOAM_J / _RAMP /
        // _LENGTH and THREEPP_OCEAN_CREST_LINE_FOAM_REACH move them). Foam
        // starts where the drawn map's Jacobian falls under kFoldFoamJacobian
        // and is full kFoldFoamRamp below it; only waves longer than
        // kFoldFoamLength count; a cap reaches kCrestLineFoamReach of that
        // length along its crest, either way. 0.76 puts 4.7 % cover on the
        // open sea at 16 m/s and none at 10 m/s over 1.5 km of fetch, crest
        // sharpness 0 (ocean_metrics).
        static constexpr float kFoldFoamJacobian = 0.76f;
        static constexpr float kFoldFoamRamp     = 0.2f;
        static constexpr float kFoldFoamLength   = 3.0f;// metres
        static constexpr float kCrestLineFoamReach = 1.0f;
        // How much water (m a side) the crest foam's texture stands for: a
        // bounded water's own extent (cascade 0's tile); on an open sea a
        // window round the camera, at least kCrestFoamWindow whatever the
        // tiles are, past which caps lie where the window's lie and not on
        // the crests there.
        static constexpr float kCrestFoamWindow = 1000.f;
        [[nodiscard]] bool  openSea() const { return lod.slots > 0u && !(lod.halfX > 0.f && lod.halfZ > 0.f); }
        [[nodiscard]] float crestFoamExtent() const {
            return openSea() && params.tileSize0 < kCrestFoamWindow ? kCrestFoamWindow : params.tileSize0;
        }

        // The CWM limiter's floor on the Jacobian of the drawn map.
        static constexpr float kCwmMinJacobian = 0.1f;
        // The short waves are geometry: the cascade 1 -> 2 hand-off wavelength as a
        // fraction of the middle cascade's tile (3 m of 127 m), never under
        // five of its texels.
        static constexpr float kShortWaveHandoff = 3.0f / 127.0f;
        // The cascade 0 -> 1 hand-off wavelength (m): a sixth of the middle
        // cascade's tile (21 m of 127 m), never under eight of cascade 0's
        // texels. Every cascade then holds several repeats of its longest
        // wave, and the spectral peak lies on many modes of the large tile
        // (a short-crested, irregular sea) instead of on one or two of the
        // middle tile (long, evenly ruled crests that repeat every tile).
        // 0 when either tile is off.
        static float longWaveHandoff(float tileSize0, uint32_t textureSize0, float tileSize1);
        // The spectral peak's wavelength (m) of the wind sea the renderer
        // draws for this wind speed and fetch (phillips_spectrum.comp's
        // length scale; 0 = fully developed).
        static float peakWavelength(float windSpeed, float fetch);
        // An open sea's large tile for its sea state: tileSize0, or, when the
        // peak (the wind sea's, or the swell's if swellHeight > 0) is longer
        // than a sixth of it, the next multiple of 250 m at or above six peak
        // wavelengths, so the dominant waves lie on many modes and repeat no
        // sooner than six of them.
        static float openSeaTile(float tileSize0, float windSpeed, float fetch,
                                 float swellHeight, float swellPeriod);

        // Hull exclusion zone: suppresses wave displacement inside a
        // world-space oriented rectangle so the ocean doesn't clip through
        // a vessel's deck. Set each frame before render().
        //
        // Inside the (plan-form tapered) footprint the surface is pulled onto
        // the VESSEL'S WATERLINE PLANE and fades back into the wave field over
        // ~2 m outside the hull edge — i.e. the hull really displaces the
        // water instead of the sea passing through it. The plane is
        //
        //     y(localX, localZ) = centerY + tan(pitch)·localZ + tan(roll)·localX
        //
        // with localZ the length axis (positive toward the BOW, along
        // (sinYaw, cosYaw)) and localX the beam axis (positive to STARBOARD,
        // along (cosYaw, -sinYaw)). So:
        //   centerY  world height of the hull's own design-waterline plane at
        //            (centerX, centerZ); the height the water should meet the
        //            hull at, NOT the deck.
        //   pitch    radians, POSITIVE = bow up   (the plane rises toward +localZ)
        //   roll     radians, POSITIVE = starboard up (rises toward +localX)
        // Both angles are clamped to ±1 rad in the shader.
        //
        // Defaults (centerY = pitch = roll = 0) reproduce the historical
        // behaviour exactly: the patch flattens onto the ocean rest plane.
        struct HullExclusion {
            float centerX    = 0.f;
            float centerZ    = 0.f;
            float halfLength = 0.f;   // 0 = disabled
            float halfBeam   = 0.f;
            float sinYaw     = 0.f;
            float cosYaw     = 1.f;
            float centerY    = 0.f;   // world y of the hull's waterline plane
            float pitch      = 0.f;   // rad, +bow up
            float roll       = 0.f;   // rad, +starboard up
            // The share of her beam the footprint keeps at her stern: it
            // narrows from full beam amidships to this at the transom (her
            // bow always runs to a point). 0.75 suits a hull that draws in
            // aft; a square transom as wide as she is wants about 0.95, or
            // the sea comes in over her quarters where the footprint is
            // narrower than her deck.
            float sternBeam  = 0.75f;
            // How her bow runs out: her half breadth there is
            // halfBeam (1 - (z / halfLength)^2) ^ bowPower. 0.6 is a full
            // bow; 1, with sternBeam 0, the two sharp ends of a longship.
            float bowPower   = 0.6f;
            // An open boat: her inside is in sight, and no deck or hold hides
            // the sea in it. She does not press the sea flat round her then:
            // it comes to her planking as high as it stands, and is kept out
            // of her whatever carries it there (the chop moves water sideways,
            // her own waves stand against her side): inside her plan no part
            // of it is over her waterline. `flare` is how much wider she is, a
            // side, for each metre over that waterline where she leaves the water
            // (her side stands up above it, as a ship's does: two thirds of that
            // for the first metre), and `freeboard` how
            // high her rail is over it amidships (it sweeps up to her ends):
            // beside her no crest stands higher, as it would come down on deck
            // in a curtain; what would have is spray by then. 0 = no limit.
            // She pushes the sea aside: the surface parts at her stem, slides aft
            // along her planking and closes behind her, and its foam goes with it.
            bool  open       = false;
            float flare      = 0.f;
            float freeboard  = 0.f;
        };
        HullExclusion hullExclusion;

        // Adaptive resolution: instead of laying vertices on a uniform
        // grid, the compute shader remaps each (u,v) ∈ [-1,1]² through
        // a cubic blend before scaling so density packs toward the
        // `center`. Topology stays fixed (same triangle indices, same
        // vertex count, same BLAS shape) — only positions move, so the
        // ocean's BLAS-rebuild + per-vertex history paths are unchanged.
        //
        // Mapping per axis: `x = halfRange * (coefA·u + (1-coefA)·u³)`
        //   - coefA = 1: uniform (no warp).
        //   - coefA = 0: pure cubic; vertices cluster tightly at the
        //     centre but the edge spacing balloons by 3× the average.
        //   - coefA ≈ 0.1: ~10 cm centre / ~2.7 m edge at 512² verts
        //     over a 1 km tile, with a ~28× density ratio.
        //
        // Set `halfRange = 0` to disable the warp (default).
        struct MeshWarp {
            float centerX   = 0.f;
            float centerZ   = 0.f;
            float halfRange = 0.f;   // 0 = disabled (uniform grid)
            float coefA     = 1.f;   // 1 = linear (no warp); lower = denser centre
        };
        MeshWarp warp;

        // The ocean's own mesh (Ocean::create builds it; the grid and the warp
        // above are then not read): `slots` patches of kLodCells x kLodCells
        // cells, laid each frame by the renderer on a quadtree whose lattice is
        // fixed in the mesh's frame (CDLOD). The finest cells lie round the
        // frame's camera, every level twice the spacing of the one inside it,
        // so a cell spans about the same angle wherever it lies; at each
        // level's outer border its odd vertices slide onto the coarser
        // lattice, so neighbouring levels meet without cracks. A vertex keeps
        // its world point while the camera moves, save in those morph bands.
        // Each patch carries only the waves its spacing can draw (the cascades
        // are read at the mip whose texel is the spacing); the per-pixel
        // shading runs everywhere as before. Each posed hull exclusion is a
        // second focus, so a hull far from the camera keeps cells fine enough
        // for its cut.
        //   halfX / halfZ: the water's half extents round the mesh's origin
        //   (vertices past them are held to the edge); 0 = no edge, the patches
        //   reach out to the horizon (2^17 m from the camera). With a warp set
        //   (halfRange > 0) a bounded water lies where the warped grid did:
        //   halfRange round the warp's centre.
        struct Lod {
            uint32_t slots = 0;// 0 = the mesh is a grid (gridWidth, gridDepth, warp)
            float    halfX = 0.f;
            float    halfZ = 0.f;
        };
        static constexpr uint32_t kLodCells = 16;    // cells a patch side (17 x 17 vertices)
        static constexpr uint32_t kLodSlots = 4096;  // the most patches a frame lays (1.18 M vertices)
        static constexpr float    kLodFinest = 0.5f; // m, the finest cell, round the camera
        // The finest cell of a water with these cascade tiles: kLodFinest,
        // or, when the fine cascade's tile (the short end of cascade 1, the
        // last band the mesh draws) is under twice that, the power of two at
        // or under half that tile, so a small water's mesh still draws
        // cascade 1 (a 7 m pond's 6.5 cm tile: 3.1 cm cells). Without
        // cascades 1 and 2 both, the finest cascade is the shade's and every
        // water keeps kLodFinest, as does every water with a fine tile of a
        // metre or more.
        static float lodFinest(float tileSize1, float tileSize2) {
            if (!(tileSize1 > 0.f && tileSize2 > 0.f) || 0.5f * tileSize2 >= kLodFinest) return kLodFinest;
            return std::exp2(std::floor(std::log2(0.5f * tileSize2)));
        }
        Lod lod;

        // Holes: world x-z rectangles (min, max) the surface is not drawn over,
        // for a piece of the sea something else draws there, such as a
        // ParticleField::GridLiquid box open to it. The triangles over a hole
        // are dropped. A hole that is given the SURFACE drawn in it (`heights`:
        // world heights on an nx x nz grid of points `cell` apart from x0, z0,
        // x fastest, which should reach past the hole by `margin`) ends exactly
        // at its rectangle instead, the mesh's vertices within a cell of the
        // edge put on it at that surface's height; and over `margin` outside it
        // the surface blends from that surface (its height and slope, and no
        // horizontal displacement) at the edge to its own at the margin's end,
        // so this mesh draws the way from the water in the hole to the sea
        // round it, and the two meet along the rectangle at one height. The
        // edge reaches a twentieth of a cell into the hole, a fiftieth of a
        // cell under that surface: under the mesh drawn there, so no crack
        // opens where the two edges, sampled at different spacings, meet. Give
        // the surface for the frame it is drawn with (the heights the mesh in
        // the hole was built from). A hole whose max is not past its min is
        // off. Like the hulls, holes assume the mesh has no transform of its
        // own. Set each frame before render().
        struct Hole {
            float minX = 0.f, minZ = 0.f, maxX = 0.f, maxZ = 0.f;
            float margin = 0.8f;
            // The surface drawn in the hole (none while `heights` holds fewer than nx * nz values, or nx or nz < 2).
            std::vector<float> heights;
            uint32_t           nx = 0, nz = 0;
            float              x0 = 0.f, z0 = 0.f, cell = 0.f;
        };
        static constexpr uint32_t kMaxHoles = 3;
        std::array<Hole, kMaxHoles> holes{};

        // Several vessels on one ocean. Vessel 0 is `hullExclusion` above, the
        // footprint every single-vessel scene sets; vessels 1..kMaxVessels-1
        // live in `extraHulls`. Each is a footprint on its own waterline plane
        // and takes part while its halfLength > 0. vesselHull(i) addresses them
        // all by index. What a vessel leaves on the water, her waves and her
        // wash, is the wake field's (below; marine::VesselWash).
        static constexpr uint32_t kMaxVessels = 8;
        std::array<HullExclusion, kMaxVessels - 1> extraHulls;

        HullExclusion& vesselHull(uint32_t i) {
            return i == 0 ? hullExclusion : extraHulls.at(i - 1);
        }
        [[nodiscard]] const HullExclusion& vesselHull(uint32_t i) const {
            return i == 0 ? hullExclusion : extraHulls.at(i - 1);
        }

        // ── Wake field ────────────────────────────────────────────────────
        // What something moving through the water leaves ON it: a propeller's
        // race, a waterjet's wash, a bow thruster, a paddle's puddle, a
        // hull's stern, and the waves a vessel makes.
        //
        // The wake field is a set of PATCHES: square windows of simulated
        // water surface, each `resolution` texels a side, placed in the world
        // by the application (usually trailing one vessel) and moved as it
        // likes. A patch is world-anchored and does not repeat: what is
        // deposited stays where it was put while the patch slides over it
        // (the origin snaps to whole texels, so nothing is resampled), and
        // what the patch leaves behind is dropped. Each texel carries
        //
        //   foam        the white film on the surface                 (0..1)
        //   aeration    bubbles under the surface, the pale water     (0..1)
        //   turbulence  rms turbulent speed of the water (m/s): it stirs
        //               everything here and ruffles the surface
        //   lane        the time the calm where the short wind waves are
        //               taken away has left, as a share of laneLife (0..1)
        //   velocity    the water's own mean flow (m/s, world x/z)
        //
        // and every frame the field is carried by its own velocity plus a
        // turbulent flow scaled by `turbulence` (so a deposit is drawn out
        // into streaks and eddies by motion; no structure is painted), spread
        // by an eddy diffusivity, and decayed at each quantity's own rate.
        //
        // What makes a mark is a SOURCE: a capsule on the surface (where the
        // producer was last frame to where it is now, so a coarse time step
        // leaves no gaps), a radius, the water velocity it imparts and how
        // much of each quantity it puts in. Nothing here knows what a
        // propeller is: the caller turns thrust, depth and speed into these
        // numbers (python/examples/rigs/usv_rig.py does, per kind of producer).
        // Clear and repopulate the sources each frame before render().
        //
        // RIPPLES. A patch can also carry the waves its producers make: the
        // fan a hull throws, the rings round a paddle. They are not painted
        // and not an analytic V: each patch holds the spectrum of a small
        // linear sea (`rippleResolution` squared wavenumbers over the patch's
        // side), every wavenumber turning at its own deep-water rate
        // (omega^2 = g k), so short waves travel slower than long ones and a
        // moving source leaves the Kelvin pattern for its speed, whatever
        // that is, bent where it turned. What forces it is a source's `push`:
        // the force (N) it bears down on the water with, over its radius (a
        // floating hull bears down with its weight; a blade with its pull),
        // or its `flux`: a ship's thickness, the water her hull pushes aside
        // (WakeSource::flux). Of a push only the waves are shown: the still
        // dent under a weight at rest is taken out. A flux leaves none, and
        // the water it raises at a bow is shown with its waves. The shade adds their slope to the water's normal, and
        // what a pixel is too coarse to hold goes to the roughness.
        // The small sea is periodic over its side, so it is shown through a
        // window of that side and its waves are made to die before they have
        // come round: at least 1.5 x speed / side a second for the fastest of
        // the patch's pushing sources. That side need not be the patch's: a
        // patch can name a smaller window for its ripples (WakePatch::
        // rippleSize), which is a finer sea for the same resolution, as a
        // small slow boat's short waves need.
        //
        // THE SHORE. Every ocean's field also holds two windows of its own
        // that follow the camera (a near one at a quarter metre a texel, 256 m
        // across at resolution 1024, and a far one at two metres, 2 km), in
        // which the sea lays the foam it makes on what it meets: a slice of
        // the still scene at the water's rest level, taken with the renderer's
        // ray queries when a window moves or the scene changes, says where the
        // solid is, and every step, where the drawn water drives into it, foam
        // and air go into the field, which carries, tears and ages them as it
        // does a wake's. The water, vessels' footprints and whatever has moved
        // of late are not solid. They take this field's resolution (1024 when
        // `resolution` is 0) and its foam, air and flow lives; nothing else
        // here reaches them. A device without ray queries has no shore.
        //
        // The producers' patches are off by default (resolution 0): then the
        // field holds the shore's windows alone. `resolution` and `patches`
        // are LATCHED when the renderer first sees the mesh; the other knobs
        // are live.
        static constexpr uint32_t kMaxWakePatches = 8;
        static constexpr uint32_t kMaxWakeSources = 256;
        // THREEPP_WAKE_HEIGHTS from the environment, read once: "0" = false,
        // anything else or unset = true.
        static bool defaultRippleHeights();
        // THREEPP_WAKE_BREAKING, the same way, for WakeField::rippleBreaking.
        static bool defaultRippleBreaking();
        struct WakeField {
            uint32_t resolution = 0;              // texels a side per patch; 0 = off (latched)
            uint32_t patches    = kMaxWakePatches;// layers allocated (latched)
            // e-folding times (s). Foam's is for a thick film; a thin one
            // goes `foamThinning` times faster, so a patch dies from its
            // edges and breaks up instead of dimming as a whole.
            float foamLife       = 5.0f;
            float foamThinning   = 3.0f;
            // Bubbles a propeller takes down are back at the surface in
            // seconds; the few that are small enough to stay are not seen.
            float aerationLife   = 4.5f;
            float turbulenceLife = 5.0f;
            // The calm lane behind a producer 10 m wide (a source of radius
            // 5 m) lasts this long in a calm; a narrower one's is shorter in
            // proportion (a 1 m hull's about 4 s), as the turbulent wake that
            // took the short waves away dies over a time that scales with her
            // breadth. The wind grows the short waves back: it shortens the
            // lane (by 1 + (U/5)^2: 16 s at 6 m/s) and makes it shallower, so
            // a blow leaves no mirror astern. Churned water is calmed while
            // the churn lasts, as far as the wind allows.
            float laneLife       = 40.0f;
            float velocityLife   = 2.5f;
            // Large eddies of the turbulent flow, in texels, for a patch that
            // does not name its own size (WakePatch::eddy).
            float eddyTexels     = 12.0f;
            // Eddy diffusivity K = spread * turbulence * eddy size (m2/s).
            float spread         = 0.03f;
            // Ripples: wavenumbers a side of each patch's small sea (a power
            // of two, 128..1024); 0 = none (latched with resolution).
            uint32_t rippleResolution = 0;
            float rippleLife      = 14.0f;// e-folding time (s) of a wave, where the patch's side allows it
            float rippleViscosity = 2e-4f;// m2/s: a wave of wavenumber k also dies at 2 nu k^2 (the shortest first)
            float rippleGain      = 1.0f; // on the slope the shade reads; 1 = what linear theory gives
            // The ripples' HEIGHT is part of the ocean's geometry (water_displace
            // adds it, so the ray-traced surface, lidar and radar see the waves
            // the shade draws), and the waves that reach the edge of a ripple
            // window are taken up by an absorbing layer there instead of every
            // wave being made to die before it can wrap round the window, so a
            // wake keeps its transverse waves. false = slopes only, every wave
            // decaying at the window's crossing rate (the model before
            // 2026-11). That decay leaves about a fifth of a wave to come
            // back in at the opposite edge, so a fast vessel meets her own
            // wake ahead of her and on both sides. On by default; the
            // environment's THREEPP_WAKE_HEIGHTS=0 (read once) or this field
            // turns it off. Live.
            bool  rippleHeights   = defaultRippleHeights();
            // The ripples' own waves BREAK where they are steep, and the
            // broken water is foam and air in the field, which then carries,
            // tears and thins it like any other: so a hull's bow wave is white
            // on its crest where it is steep enough and nowhere else, and the
            // white leaves her along the crest it broke on. A crest of slope
            // |grad eta| starts to spill at rippleBreakSlope[0] and is fully
            // broken at [1] (a Stokes wave's limit is about 0.44; ship bow
            // waves are seen to break from about 0.3). Off by default until it
            // is judged: THREEPP_WAKE_BREAKING=1 or this field turns it on.
            // The amounts are LOOK constants, held under a closed film so the
            // water shows through.
            bool  rippleBreaking      = defaultRippleBreaking();
            float rippleBreakSlope[2] = {0.25f, 0.45f};
            float rippleBreakFoam     = 0.30f;
            float rippleBreakAir      = 0.20f;
            // Scales the light the film and the bubbles turn back (their albedo);
            // 1 = as the water shade has them. A scene whose camera opens wide
            // at night turns it down: under a moon, or the night sky's own light,
            // a race is otherwise a pale band on a sea that mirrors a dark sky.
            float albedo          = 1.0f;
            // The foam that water full of air carries. A race or a boil is
            // not a milky cloud under a clean surface: the bubbles keep
            // coming up and each leaves foam where it bursts, so the water
            // wears a lace of white for as long as there is air in it. This
            // is the foam level (the share of the surface covered, as the
            // film's) that fully aerated water reads as; the air under it is
            // then drawn in plumes under the foam rather than as an even
            // haze. 0 = the film alone, and an even haze. A LOOK constant.
            float lace            = 0.5f;
        };
        WakeField wakeField;

        struct WakePatch {
            float centerX = 0.f;
            float centerZ = 0.f;
            float size    = 0.f;// side (m); 0 = this patch is off
            // Size (m) of the large eddies of the turbulent flow in this patch:
            // about the width of what stirs it (a race, a hull). 0 = the
            // field's eddyTexels texels.
            float eddy    = 0.f;
            // Its ripples' own window: side (m) and centre. 0 = the patch's.
            float rippleSize    = 0.f;
            float rippleCenterX = 0.f;
            float rippleCenterZ = 0.f;
        };
        std::array<WakePatch, kMaxWakePatches> wakePatches;

        // 72 bytes, memcpy'd to the GPU (mirrors WakeSource in ocean_wake.glsl).
        struct WakeSource {
            float x0 = 0.f, z0 = 0.f;// where the producer was at the last frame (world)
            float x1 = 0.f, z1 = 0.f;// where it is now
            float vx = 0.f, vz = 0.f;// water velocity it imparts (m/s, world, over the ground)
            float radius     = 0.3f; // m, gaussian
            float foam       = 0.f;
            float aeration   = 0.f;
            float turbulence = 0.f;  // m/s
            float lane       = 0.f;
            // Ripples: the force (N) it bears down on the water with, spread
            // as a gaussian of `radius` drawn out to a line that reaches
            // (ax, az) to either side of the point (a hull's half length along
            // her heading; 0, 0 = round). A source with only a push leaves no
            // foam, air, turbulence or lane.
            float push       = 0.f;
            float ax = 0.f, az = 0.f;
            // The patch whose ripples it forces; -1 = the first that holds it.
            // (The other quantities go into every patch the source lies in.)
            int32_t patch    = -1;
            // The push's line ends gently: it is the line above (half length
            // a) convolved with one of half length t = taper x a along it, a
            // trapezoid, full where |s| < a - t and nothing past a + t.
            // 0 = the line ends as a step, rounded only by the gaussian.
            float taper      = 0.f;
            // The push's depth: a hull carries her weight on the water down
            // to her draft, not on its surface, and a load at depth z makes
            // waves of wavenumber k weaker by e^(-kz) (Havelock). Taken as
            // spread evenly over 0..draft, the push's waves are weakened by
            // (1 - e^(-k draft)) / (k draft). 0 = a load on the surface (the
            // waves of a pressure patch). A flux (below) is spread the same way.
            float draft      = 0.f;
            // Ripples: a hull's THICKNESS, as the volume (m3/s) the source puts
            // into the water each second (negative: a sink). A ship under way
            // pushes the water aside at her bow and lets it close in along her
            // run: the stretch of her sectional area curve A(x) between two
            // stations is a source of -U dA (thin-ship theory, Michell 1898),
            // spread like a push (radius, axis, taper, draft). Moving at V (its
            // move over the step) it forces the small sea with the pressure its
            // double-body flow phi puts on the surface, -rho V . grad(phi), so
            // the water stands up at her bow and sinks along her shoulders, and
            // her waves are those of her shape. Unlike a push it leaves no still
            // dent: at rest it is nothing, and all it raises under way is shown,
            // the rise at her bow with it. A source with only a flux leaves no
            // foam, air, turbulence or lane.
            float flux       = 0.f;
        };
        std::vector<WakeSource> wakeSources;

        void clearWakeSources() { wakeSources.clear(); }
        void addWakeSource(const WakeSource& s) { wakeSources.push_back(s); }

        DisplacedMesh(const std::shared_ptr<BufferGeometry>& geometry,
                      const std::shared_ptr<Material>& material);

        [[nodiscard]] const std::string& type() const override;

        static std::shared_ptr<DisplacedMesh> create(
                const std::shared_ptr<BufferGeometry>& geometry,
                const std::shared_ptr<Material>& material) {
            return std::make_shared<DisplacedMesh>(geometry, material);
        }

        // Bumped each render() so the renderer's dirty-detect always treats
        // this mesh as moved (it is — FFT textures advance every frame).
        // Internal; do not mutate from user code.
        uint64_t frameTick = 0;

        // Grid topology hint for the renderer's displacement pass, which
        // reconstructs rest positions from vertex index (the displaced buffer
        // is rewritten in place, so rest can't be read back). 0 = derive a
        // SQUARE grid from sqrt(vertexCount) — the historical default.
        // Ocean::create always fills these; hand-built rectangular grids
        // (gridWidth ≠ gridDepth) must set them or state creation fails.
        uint32_t gridWidth = 0;// vertices along local X
        uint32_t gridDepth = 0;// vertices along local Z

        // The surface the RAYS see: the renderer builds and refits the mesh's
        // acceleration structure over every s-th grid line, s chosen so the
        // traced grid has at most this many cells a side (the raster always
        // draws the full grid; the per-vertex normals are shared). Reflection
        // and refraction rays, GI and shadow tests then meet the water at that
        // coarser spacing. 0 = trace the full grid. Read when the renderer
        // first sees the mesh. The patch mesh (lod, Ocean::create) does not
        // read it: its traced triangles are fixed. The per-frame refit of a
        // 1024 x 1024 grid (2.09 M triangles) cost 5.0 ms on an RTX 4070
        // against 0.36 ms for 512 x 512: the cost is not linear in the
        // triangle count.
        uint32_t rtProxyCells = 512;

        // Sticky opt-in for the CPU height mirror. Set by sampleHeight() on
        // first use; the Vulkan renderer skips the per-frame GPU→host cascade
        // copies (and the mirror memcpy) entirely until then, so scenes that
        // never query wave height pay nothing for it. Internal; do not mutate
        // from user code.
        mutable bool wantsHeightReadback = false;

        // What a renderer that does not displace this mesh draws in its place
        // (GLRenderer, for an Ocean). It holds the wave field then drawn, so
        // sampleHeight asks it (all cascades, whatever the mask). Internal.
        struct StandIn {
            virtual ~StandIn() = default;
            virtual void sampleHeights(const float* x, const float* z, float* out, size_t count) const = 0;
        };
        std::shared_ptr<StandIn> standIn;

        // Renderer-filled spatial-domain wave fields, one per cascade,
        // copied back from GPU each frame after the IFFT pass (only while
        // wantsHeightReadback is set). Both are row-major RG32F with cell
        // (ix, iz) at index `(iz*dim + ix)*2`:
        //   data — R = vertical displacement, G = unused
        //   disp — R = horizontal displacement x, G = horizontal displacement z
        //          (in the cascade's sample domain; cascade 1 is rotated)
        // Values are unnormalized IFFT output: scale by 1/tileSize.
        // mutable so const-method `sampleHeight` can be called on a const
        // DisplacedMesh while the renderer keeps the data fresh.
        struct CascadeField {
            std::vector<float> data;
            std::vector<float> disp;
            uint32_t dim      = 0;
            float    tileSize = 0.f;
            // The band's mean wavenumber (rad/m) the bound harmonic uses;
            // 0 = no bound harmonic on this cascade.
            float    boundKm  = 0.f;
            // Params::shortWaveSpectrum, the finest cascade only: the slope
            // variance (both axes) of the short-wave spectrum this grid does
            // not hold, which the shade adds to its roughness. 0 otherwise.
            float    bankedMss = 0.f;
        };
        mutable CascadeField heightFields[3];

        // The water's depth over the shore's windows and the sea's statistics
        // as the renderer last read them back (Vulkan, while the height
        // mirror is wanted): over shallow water the drawn cascades are scaled
        // to the depth (shoaled, and held under the breaking limit), and
        // sampleHeight scales them alike (shoreGain). The GPU buffer's words
        // (ocean_shore_depth.glsl's OceanShoreDepth): two windows' placements
        // (origin x, z, texel, live), each cascade's significant height and
        // wavenumber, the windows' side in texels (a uint), the bend's side in
        // cells (a uint), two spare words, then each window's depths, row by
        // row, then the bend's table (OceanShoreBendTable: the two windows'
        // placements, the heading, its side, a spare word, then 4 floats a
        // cell of each window).
        // Empty = none (every gain 1, no bend). Internal; the renderer fills it.
        struct ShoreDepth {
            std::vector<float> data;
        };
        mutable ShoreDepth shoreDepth;
        // The three cascades' gains over the depth at a rest point (1, 1, 1
        // off the shallows and without a depth), the long cascades'
        // refraction factors in them: ocean_shore_depth.glsl's
        // oceanShoreGain, line for line.
        [[nodiscard]] std::array<float, 3> shoreGain(float x, float z) const;
        // The cascades' turn over the bed at a rest point
        // (ocean_shore_depth.glsl's oceanShoreBend): long cascade c is read at
        // x + d[2c], d[2c + 1] and its displacement turned by (turn[2c],
        // turn[2c + 1]) (cos, sin), the chop at x + d2 turned by turn2; amp
        // the three factors. on / on2 false: the open sea (W = x).
        struct ShoreBend {
            std::array<float, 4> d{};
            std::array<float, 4> turn{1.f, 0.f, 1.f, 0.f};
            std::array<float, 3> amp{1.f, 1.f, 1.f};
            bool                 on = false;
            // The chop (cascade 2), bent over the near window alone.
            std::array<float, 2> d2{};
            std::array<float, 2> turn2{1.f, 0.f};
            bool                 on2 = false;
        };
        [[nodiscard]] ShoreBend shoreBend(float x, float z) const;
        // shoreGain with the long cascades' refraction factors given (a bend
        // already taken).
        [[nodiscard]] std::array<float, 3> shoreGainWith(float x, float z, const std::array<float, 3>& bendAmp) const;
        // The water's depth over the shore's windows at a world xz (m; 0 on
        // land, -1 where no window has one), the near window's where it has it.
        [[nodiscard]] float shoreDepthAt(float x, float z) const;

        // The site's wave climate (default none: one sea everywhere, as
        // before). A small world-anchored map, baked by the caller from the
        // site's land, seabed and wind, whose channel c (0, 1, 2) scales
        // cascade c's height and horizontal displacement at a water parcel's
        // rest point; channel 3 is the caller's own (e.g. the depth) and is
        // not read. So the lee of land can be calm while the open reach keeps
        // its sea, and waves can die out on a beach: water_displace.comp
        // scales the cascades' fields per vertex, the shade the fine
        // cascade's per-pixel slope (by s, its variance by s^2), the crest
        // foam forms at the scaled sea, and sampleHeight follows the drawn
        // surface. The map varies slowly, so its own gradient is left out of
        // the normals. Texel (i, j) is the value at the centre of the cell
        // [originX + i sizeX / width, ...) x [originZ + j sizeZ / height, ...),
        // in the ocean's own XZ (the frame of its rest points); read
        // bilinearly between centres, clamped to the edge texels outside.
        // Row-major, x fastest: data[(j * width + i) * 4 + c].
        // The renderer uploads it when the map changes; the crest foam's
        // levels (water::CrestFoam) are made when the crest foam is first
        // made, so a map set after that scales the sea but not the foam.
        struct WaveClimate {
            std::vector<float> data;
            uint32_t width   = 0;
            uint32_t height  = 0;
            float    originX = 0.f;
            float    originZ = 0.f;
            float    sizeX   = 0.f;
            float    sizeZ   = 0.f;
            // Bumped by every set / clear: the renderer re-uploads on a change.
            uint64_t version = 0;
        };
        // Set the map (width x height texels of 4 floats, as WaveClimate
        // describes; width at least 2). Throws std::invalid_argument on a
        // size mismatch or an empty extent.
        void setWaveClimate(std::vector<float> data, uint32_t width, uint32_t height,
                            float originX, float originZ, float sizeX, float sizeZ);
        // Back to one sea everywhere.
        void clearWaveClimate();
        [[nodiscard]] const WaveClimate& waveClimate() const { return waveClimate_; }
        [[nodiscard]] bool hasWaveClimate() const { return waveClimate_.width > 0u; }
        // The map's three cascade gains at a rest point (1, 1, 1 without a
        // map): the same bilinear read the shaders make.
        [[nodiscard]] std::array<float, 3> waveClimateGain(float x, float z) const;

        // A cascade's spatial fields supplied by the host instead of its
        // spectrum and inverse FFT (default none): a sea made of given wave
        // components that also move a vessel, a field computed elsewhere, the
        // waves round a pile. When `dim` equals the cascade's texture size
        // (Params::textureSize0..2) and both vectors hold dim * dim pairs, the
        // renderer uploads them every frame in place of the chain's output,
        // in the convention the inverse FFT leaves:
        //  - row-major, x fastest: texel (ix, iz) at index (iz * dim + ix) * 2, its
        //    centre over the ocean's XZ at (ix + 0.5, iz + 0.5) * tileSize / dim (cascade 1
        //    in its rotated domain), periodic over the tile;
        //  - `height` holds the vertical displacement in its first value of
        //    each pair (the second is not read), `disp` the horizontal (x, z);
        //  - the values are metres times the cascade's tile size: the shaders
        //    divide by the tile size, then scale the height by waveScale and
        //    the displacement by the choppiness.
        // The height is drawn as given: a supplied cascade gets no bound
        // harmonic (Params::boundWaves) and its steepness opens no crest
        // sharpening, since both read k_m from the spectrum it replaces.
        // Everything that reads the cascade then sees the supplied field: the
        // displacement, the normals, the crest foam, the traced surface and
        // sampleHeight. With the chop normals on the renderer makes the
        // derivative fields they need from the supplied ones by central
        // differences (the chain makes its own exactly), which costs host
        // time on a large cascade. Anything else (dim 0, a size that does not
        // match) leaves the cascade to its chain.
        struct ExternalField {
            std::vector<float> height;
            std::vector<float> disp;
            uint32_t dim = 0;
        };
        ExternalField externalCascades[3];

        // Combined wave height of the rendered surface over (worldX, worldZ).
        // Mirrors water_displace.comp's sampleDisplacement(): cascades 0 and 1
        // are B-spline filtered, cascade 2 bilinear, and each contributes
        // height * (1/tileSize) * waveScale.
        //
        // The wave field is defined over rest (undisplaced) positions: a
        // surface point with rest position q is drawn at q + D(q), where D is
        // the horizontal displacement scaled by `choppiness`. The height over
        // a world XZ is therefore H(q) for the q whose displaced image is that
        // XZ, not H(worldXZ). sampleHeight solves x = q + D(q) by fixed-point
        // iteration. Without it the
        // result is off by the local chop displacement, up to metres in a
        // steep sea. `cascadeMask` applies to both D and H, so a masked query
        // returns the height of the surface built from those cascades alone.
        //
        // `cascadeMask` is a bitmask (bit i selects cascade i); the default
        // 0b111 sums all three. Use a narrower mask for hull-scale buoyancy
        // queries on long vessels — sampling the fine cascade at the bow
        // and stern of a 28 m hull picks up 4-8 m chop that wouldn't
        // physically induce pitch on a hull that long ("car on rocks"
        // feel). Masking out cascade 2 for the buoyancy sample (visual
        // remains unchanged — GPU still renders all cascades) restores
        // the integrating behaviour of a long hull.
        //
        // Latency and determinism (Vulkan): the value comes from a CPU
        // mirror of the GPU height field, refreshed inside render() right
        // after the frame's fence wait from a per-frame-in-flight readback
        // ring — so it is the field as of a FIXED number of renderer frames
        // ago (kFramesInFlight = 2; the synchronous first build of a new
        // mesh is current), never "whatever the GPU had finished copying
        // when the host looked". The same pinned renderer sim-time sequence
        // therefore gives the same heights flat out and with sleeps between
        // frames. (Until 2026-08 it was a memcpy out of one buffer the
        // in-flight frames were still copying into: 1-2 frames old and
        // torn, depending on GPU pacing.)
        float sampleHeight(float worldX, float worldZ,
                           uint32_t cascadeMask = 0b111u) const;

        // sampleHeight at `count` points at once: out[i] = sampleHeight(x[i],
        // z[i], cascadeMask), bit for bit. The points are independent, so
        // they are shared out over threepp::ThreadPool::shared(), and one call
        // in place of `count` saves a binding's per-call cost (Python:
        // sample_heights). Not concurrently with the renderer's update of the
        // mirror, as sampleHeight.
        void sampleHeights(const float* x, const float* z, float* out, size_t count,
                           uint32_t cascadeMask = 0b111u) const;

        // Where the waves have carried the water that lies at rest at
        // (restX, restZ): out[3 i ..] its displacement (dx, height, dz), m, so
        // it is now at (restX + dx, height, restZ + dz). The other way round
        // from sampleHeights, which asks what is at a place: here one follows
        // the same water. Foam lies on it, so what drifts (a raft, a hull that
        // is let go) keeps its place among the foam when it is moved as the
        // water at its own rest point is. Same mirror, same latency. Where a
        // stand-in draws the sea (GL) the displacement is 0 and the height is
        // the height there.
        void sampleDisplacements(const float* restX, const float* restZ, float* out, size_t count,
                                 uint32_t cascadeMask = 0b111u) const;

    private:
        WaveClimate waveClimate_;

        // sampleHeight's work at one point, without its opt-in write, so
        // that sampleHeights can run it from several threads at once. With
        // `carried` the point is a rest point: no search, and the
        // displacement there (x, z) goes into it.
        [[nodiscard]] float heightAt(float worldX, float worldZ, uint32_t cascadeMask, float* carried = nullptr) const;
    };

}// namespace threepp

#endif//THREEPP_DISPLACEDMESH_HPP
