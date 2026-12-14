// Procedural terrain heightfield generator (CPU).
//
// Pipeline:
//   1. buildField()  — evaluate the shape (fBm / ridged / hybrid / ranges noise, domain
//                      warp, falloff) into a dense [0,1] heightfield, one cell per vertex.
//   2. erode()       — optional: rivers carve it (stream-power incision against uplift)
//                      and rock stands no steeper than it can, hard beds as cliffs and
//                      soft ones as scree. Solved on a coarse grid and refined, so a
//                      landscape is the same at every resolution. Deterministic.
//   3. makeGeometry()/displaceTo() — bake the field into a horizontal PlaneGeometry
//                      (Y = field*amplitude − rim sink) and recompute normals.
//   4. bakeSurfaceMaps() — rock beds, scree, turf, forest floor, river gravel and snow
//                      as an albedo map, with a normal map of the broken ground.
//
// Dependency-free beyond threepp core. erode(), the surface bake and the JSON round trip
// are compiled into the library; the rest is here.
//
// Coordinate convention: the geometry lies in the XZ plane (rotated flat, +Y
// up), centred on the origin, spanning [-worldSize/2, +worldSize/2] per axis.

#ifndef THREEPP_EXTRAS_TERRAIN_TERRAINGENERATOR_HPP
#define THREEPP_EXTRAS_TERRAIN_TERRAINGENERATOR_HPP

#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/core/NoiseUtils.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/utils/Parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace threepp::terrain {

    enum class NoiseType { fBm = 0,
                           Ridged = 1,
                           Hybrid = 2,
                           Ranges = 3, // long mountain ranges round a low basin, laid out by the seed
                           Mesas = 4 };// flat-topped tables in two tiers on a flat floor

    enum class Falloff { None = 0,
                         Radial = 1,// radial fade to base: grounds the massif on a plain
                                    // (high falloffStart = gentle round base; low = tight cone)
                         Cone = 2 };// a stratovolcano's flank with a crater; falloffStart = how broad

    enum class ErosionType { None = 0,
                             Hydraulic = 1,// rivers: valleys, drainage networks, sharp divides
                             Thermal = 2,  // rock fails to the slope it can stand at: cliffs and scree
                             Both = 3 };

    // Configurator-facing knobs. Mapped 1:1 onto ImGui controls in the example.
    struct TerrainParams {
        unsigned int seed = 1337;

        float worldSize = 1200.f;// metres — full mesh extent on X and Z
        int resolution = 256;    // grid segments per side (verts = resolution+1 squared)

        NoiseType noiseType = NoiseType::Ridged;
        float featureScale = 420.f;// metres per base-noise period (Ranges: peak spacing)
        int octaves = 7;
        float lacunarity = 2.0f;// frequency multiplier per octave
        float gain = 0.5f;      // amplitude persistence per octave
        float amplitude = 350.f;// metres — peak elevation
        float warp = 0.4f;      // 0..1 domain-warp strength (breaks grid-aligned ridges)

        float ridgeSharpness = 0.7f;// 0..1 — crest contrast for Ridged/Hybrid
        float heightExponent = 1.3f;// >1 deepens valleys, <1 lifts plateaus
        int terraces = 0;           // 0 = off; >1 = strata steps (mesa look)

        Falloff falloff = Falloff::None;
        float falloffStart = 0.55f;// radial: full height inside this normalised radius

        // ── Erosion ──────────────────────────────────────────────────────────
        ErosionType erosion = ErosionType::None;
        // Rivers.
        float riverStrength = 1.f;// how hard they cut against the uplift
        int erosionAge = 150;     // iterations on the coarsest grid: young and massive → dissected
        float carve = 0.f;        // 0 = relief grows with the field as uplift (mountains);
                                  // 1 = rivers cut into the field as it stands (mesas, cones)
        float soilCreep = 0.f;    // 0..1 — rounds hills; low ground is always smoothed
        float valleyFill = 1.f;   // 0..1 — sediment flattens the lowest ground
        // Rock.
        float talusAngle = 33.f;      // degrees: the steepest soft rock and scree stands
        float cliffAngle = 54.f;      // degrees: the steepest a hard bed stands
        float cliffAmount = 1.f;      // 0..1 — how much of the rock is hard enough for that
        float cliffFloor = 0.11f;     // altitude fraction where cliffs begin
        float strataThickness = 0.128f;// one hard-soft cycle, as a fraction of amplitude
        float strataTilt = 1.f;       // dip and folding of the beds (0 = flat lying)

        // ── Texturing (altitudes are fractions of amplitude, slopes degrees) ──
        float snowLine = 0.5f;       // where snow begins; 1.5 and above = none
        float snowNoiseAmp = 0.074f; // snowline wiggle
        float snowSlope = 47.f;      // steeper faces shed their snow
        float forestLine = 0.f;      // forest grows below; 0 = none
        float forestCover = 0.825f;  // 0..1: scattered clumps to unbroken forest
        float turfLine = 2.f;        // soil and turf lie below, on gentle ground
        float turfSlope = 40.f;      // steepest ground that holds soil
        float screeSlope = 41.f;     // steepest ground that holds loose rock
        // Darkening of broad hollows; 0 = off (the renderer's own occlusion is
        // usually enough).
        float aoStrength = 0.f;
        float aoMax = 0.30f;// maximum darkening fraction (0..1)
        // sRGB.
        std::array<float, 3> rockColor = {0.39f, 0.36f, 0.33f};    // darker beds
        std::array<float, 3> rockBandColor = {0.47f, 0.44f, 0.40f};// lighter beds
        std::array<float, 3> stainColor = {0.45f, 0.374f, 0.30f};  // weathered patches
        std::array<float, 3> screeColor = {0.49f, 0.46f, 0.42f};
        std::array<float, 3> grassColor = {0.29f, 0.33f, 0.19f};   // turf (sand or ash in other presets)
        std::array<float, 3> dryColor = {0.45f, 0.396f, 0.275f};   // its drier patches
        std::array<float, 3> forestColor = {0.14f, 0.193f, 0.134f};
        std::array<float, 3> gravelColor = {0.484f, 0.468f, 0.437f};// river beds and beaches
        std::array<float, 3> snowColor = {0.90f, 0.91f, 0.93f};

        // Value semantics: an editor holding a before/after pair of these needs
        // to know whether an edit actually changed anything.
        bool operator==(const TerrainParams&) const = default;
    };

    // Albedo (sRGB) and tangent-space normal maps, size×size RGBA8, laid out for the
    // UVs of makeGeometry()'s plane. `normal` is empty unless it was asked for.
    struct TerrainSurfaceMaps {
        int size = 0;
        std::vector<unsigned char> albedo;
        std::vector<unsigned char> normal;
    };

    class TerrainGenerator {

    public:
        explicit TerrainGenerator(unsigned int seed = 1337) { reseed(seed); }

        void reseed(unsigned int seed) {
            std::array<int, 256> p{};
            std::iota(p.begin(), p.end(), 0);
            math::Rng rng(seed ? seed : 1u);
            for (int i = 255; i > 0; --i) {
                std::swap(p[i], p[rng.nextInt(0, i)]);
            }
            for (int i = 0; i < 512; ++i) perm_[i] = p[i & 255];
            seed_ = seed;
            layOutRanges();
        }

        [[nodiscard]] unsigned int seed() const { return seed_; }
        [[nodiscard]] int dim() const { return dim_; }

        // ── Step 1: evaluate the noise stack into the dense field grid ───────
        // One cell per mesh vertex (dim = resolution+1), in PlaneGeometry vertex
        // order, storing the faded [0,1] base height (no amplitude / rim sink).
        void buildField(const TerrainParams& tp) {
            dim_ = std::max(tp.resolution, 1) + 1;
            field_.assign(static_cast<size_t>(dim_) * dim_, 0.f);
            const float half = tp.worldSize * 0.5f;
            const float step = tp.worldSize / static_cast<float>(dim_ - 1);

            std::vector<int> rows(static_cast<size_t>(dim_));
            std::iota(rows.begin(), rows.end(), 0);
            parallelForEach(rows.begin(), rows.end(), [&](int iz) {
                const float z = -half + static_cast<float>(iz) * step;
                for (int ix = 0; ix < dim_; ++ix) {
                    const float x = -half + static_cast<float>(ix) * step;
                    field_[static_cast<size_t>(iz) * dim_ + ix] = shape01(x, z, tp) * falloffMul(x, z, tp);
                }
            });
        }

        // ── Step 2: erode the current field in place ─────────────────────────
        // The field is the uplift (and, by tp.carve, the starting surface); the
        // result keeps its peak height. Seconds at 1024.
        void erode(const TerrainParams& tp);

        // ── Step 3: bake the field into geometry ─────────────────────────────
        [[nodiscard]] std::shared_ptr<BufferGeometry> makeGeometry(const TerrainParams& tp) const {
            auto geo = PlaneGeometry::create(tp.worldSize, tp.worldSize,
                                             static_cast<unsigned int>(std::max(tp.resolution, 1)),
                                             static_cast<unsigned int>(std::max(tp.resolution, 1)));
            geo->rotateX(-kHalfPi);// lie flat, +Y up
            displaceTo(*geo, tp);
            return geo;
        }

        // Displace an existing (matching-resolution) geometry from the current
        // field. Bumps position/normal versions so the renderer rebuilds the
        // BLAS (the plain dynamic-geometry path — no special mesh type).
        void displaceTo(BufferGeometry& geo, const TerrainParams& tp) const {
            auto* pos = geo.getAttribute<float>("position");
            if (!pos) return;
            auto& a = pos->array();
            const int vcount = pos->count();
            const bool haveField = (static_cast<size_t>(vcount) == field_.size());

            // The vertices in the pool's own chunks. One vertex is a few
            // operations: taken an item at a time (parallelForEach), every one
            // of them went through the pool's shared counter.
            ThreadPool::shared().parallelFor(0, vcount, [&](int i) {
                const float x = a[i * 3 + 0];
                const float z = a[i * 3 + 2];
                // field cell index == vertex index (built in the same order).
                const float base01 = haveField ? field_[static_cast<size_t>(i)]
                                                : shape01(x, z, tp) * falloffMul(x, z, tp);
                a[i * 3 + 1] = base01 * tp.amplitude - baseSink(x, z, tp);
            });
            pos->needsUpdate();

            geo.computeVertexNormals();
            if (auto* nrm = geo.getAttribute<float>("normal")) nrm->needsUpdate();
            geo.computeBoundingBox();
            geo.computeBoundingSphere();
        }

        // Convenience: noise (+ optional erosion) → fresh geometry.
        [[nodiscard]] std::shared_ptr<BufferGeometry> createGeometry(const TerrainParams& tp, bool withErosion) {
            buildField(tp);
            if (withErosion) erode(tp);
            return makeGeometry(tp);
        }

        // Raw [0,1] height field (dim×dim, row-major). Empty until buildField().
        [[nodiscard]] const std::vector<float>& getField() const { return field_; }

        // Adopt a field from outside — the editor's sculpt layer, mainly: after a
        // brush stroke the mesh's heights are no longer what buildField() would
        // produce, and bakeSplatColors reads THIS field, so the albedo has to be
        // re-baked from the sculpted surface or the snowline stays on the old
        // ridge. Ignored unless the buffer is a square grid of at least 2×2.
        void setField(std::vector<float> field) {
            const auto n = static_cast<int>(std::lround(std::sqrt(static_cast<double>(field.size()))));
            if (n < 2 || static_cast<size_t>(n) * n != field.size()) return;
            field_ = std::move(field);
            dim_ = n;
        }

        // Single-sample procedural elevation in metres (no erosion). Useful for
        // physics/placement queries; the mesh path uses the eroded field.
        [[nodiscard]] float heightAt(float wx, float wz, const TerrainParams& tp) const {
            return shape01(wx, wz, tp) * falloffMul(wx, wz, tp) * tp.amplitude - baseSink(wx, wz, tp);
        }

        // ── Step 4: surface maps from the CURRENT (eroded) field ─────────────
        // `size` texels per side (0 = one per vertex). `waterLevel` (metres) lays a
        // beach round a lake or sea the caller adds there; NaN = no water.
        [[nodiscard]] TerrainSurfaceMaps bakeSurfaceMaps(const TerrainParams& tp, int size = 0, bool withNormal = true,
                                                         float waterLevel = std::numeric_limits<float>::quiet_NaN()) const;

        // The albedo alone, one texel per vertex.
        [[nodiscard]] std::vector<unsigned char> bakeSplatColors(const TerrainParams& tp) const {
            return bakeSurfaceMaps(tp, 0, false).albedo;
        }

        // Where trees stand: [0,1] per field cell (dim×dim, row = z). Below the forest
        // line, on slopes soil holds, off exposed crests and avalanche chutes.
        [[nodiscard]] std::vector<float> forestDensity(const TerrainParams& tp) const;

        // ── field ↔ world-height mapping ─────────────────────────────────────
        // Y = field·amplitude − baseSink(x,z), so a caller holding displaced
        // heights (the editor's sculpt layer) can invert back to field units and
        // re-bake the splat from the surface it actually has. Public because that
        // inversion has to agree with displaceTo exactly — a second copy of the
        // rim-sink constant is a slow drift waiting to happen.

        // Radial fade multiplier (1 = full height, 0 = base plane). 1 if None.
        [[nodiscard]] static float falloffMul(float wx, float wz, const TerrainParams& tp) {
            if (tp.falloff == Falloff::None) return 1.f;
            const float half = tp.worldSize * 0.5f;
            const float r = std::sqrt(wx * wx + wz * wz) / std::max(half, 1e-3f);
            if (tp.falloff == Falloff::Radial) return math::smoothstep(1.0f, std::min(tp.falloffStart, 0.999f), r);

            // Cone: concave flanks (steepening upward), a crater inside the rim.
            const float k = std::max(tp.falloffStart, 0.1f);
            const float edge = std::exp(-1.f / k);
            const auto flank = [&](float q) { return std::max(0.f, std::exp(-q / k) - edge) / (1.f - edge); };
            constexpr float rim = 0.07f;
            if (r >= rim) return flank(r) / flank(rim);
            const float in = r / rim;
            return 1.f - 0.16f * (1.f - in * in * in * in);
        }

        // Rim sink: drops the faded border below the surrounding ground plane so
        // the finite square patch tucks under it instead of forming a lip.
        [[nodiscard]] static float baseSink(float wx, float wz, const TerrainParams& tp) {
            if (tp.falloff != Falloff::Radial) return 0.f;
            return kRimSink * tp.amplitude * (1.f - falloffMul(wx, wz, tp));
        }

    private:
        static constexpr float kHalfPi = 1.57079632679489661923f;
        static constexpr float kRimSink = 0.12f;// fraction of amplitude the faded rim tucks below 0

        // ── shaping ──────────────────────────────────────────────────────────
        // [0,1] noise shape (no falloff, no amplitude).
        [[nodiscard]] float shape01(float wx, float wz, const TerrainParams& tp) const {
            if (tp.noiseType == NoiseType::Ranges) return shaped(ranges(wx, wz, tp), tp);
            float nx = wx / tp.featureScale;
            float nz = wz / tp.featureScale;
            if (tp.warp > 0.f) {
                const float w = tp.warp * 1.5f;
                const float qx = fbm(nx, nz, 4, 2.f, 0.5f);
                const float qz = fbm(nx + 5.2f, nz + 1.3f, 4, 2.f, 0.5f);
                nx += w * qx;
                nz += w * qz;
            }
            float h;
            if (tp.noiseType == NoiseType::Mesas) {
                const float n = fbm(nx, nz, tp.octaves, tp.lacunarity, tp.gain) * 0.5f + 0.5f;
                h = 0.08f + 0.07f * math::smoothstep(0.40f, 0.52f, n) +
                    0.50f * math::smoothstep(0.527f, 0.537f, n) + 0.35f * math::smoothstep(0.572f, 0.580f, n);
                return shaped(h, tp);
            }
            switch (tp.noiseType) {
                case NoiseType::Ridged: h = ridged(nx, nz, tp.octaves, tp.lacunarity, tp.gain, tp.ridgeSharpness); break;
                case NoiseType::Hybrid: h = hybrid(nx, nz, tp.octaves, tp.lacunarity, tp.gain, tp.ridgeSharpness); break;
                case NoiseType::fBm:
                default: h = fbm(nx, nz, tp.octaves, tp.lacunarity, tp.gain) * 0.5f + 0.5f; break;
            }
            return shaped(h, tp);
        }

        [[nodiscard]] static float shaped(float h, const TerrainParams& tp) {
            h = std::clamp(h, 0.f, 1.f);
            if (tp.terraces > 1) {
                const float steps = static_cast<float>(tp.terraces);
                h = std::round(h * steps) / steps;
            }
            if (tp.heightExponent != 1.f) h = std::pow(h, tp.heightExponent);
            return h;
        }

        // ── mountain ranges ──────────────────────────────────────────────────
        // Crooked spines in tile units (u, v in [-0.5, 0.5]): a main range across
        // the middle, spurs and foothills coming down toward +v, a back range, and
        // a low basin between them and the +v edge.
        struct Spine {
            float au, av, bu, bv, width, strength;
        };

        void layOutRanges() {
            math::Rng rng = math::Rng(seed_ ? seed_ : 1u).fork(2);
            const auto j = [&](float x, float spread) { return x + rng.nextFloat(-spread, spread); };
            const float v1 = j(-0.12f, 0.05f), v2 = j(-0.20f, 0.05f), v3 = j(-0.13f, 0.05f), v4 = j(-0.25f, 0.05f);
            const float u2 = j(-0.14f, 0.05f), u3 = j(0.12f, 0.05f);
            spines_ = {
                    {-0.46f, v1, u2, v2, 0.100f, j(0.95f, 0.07f)},
                    {u2, v2, u3, v3, 0.085f, j(1.00f, 0.07f)},
                    {u3, v3, 0.46f, v4, 0.110f, j(0.85f, 0.07f)},
                    {u2, v2, j(-0.22f, 0.05f), j(0.04f, 0.04f), 0.060f, j(0.60f, 0.08f)},
                    {u3, v3, j(0.29f, 0.05f), j(0.10f, 0.04f), 0.065f, j(0.60f, 0.08f)},
                    {-0.40f, j(-0.39f, 0.04f), 0.30f, j(-0.41f, 0.04f), 0.090f, j(0.80f, 0.08f)},
                    {j(-0.44f, 0.03f), 0.18f, -0.30f, j(0.34f, 0.04f), 0.055f, j(0.38f, 0.07f)},
                    {j(0.34f, 0.03f), 0.24f, 0.46f, j(0.05f, 0.04f), 0.060f, j(0.42f, 0.07f)},
                    {j(-0.25f, 0.03f), -0.02f, j(-0.10f, 0.03f), j(0.11f, 0.03f), 0.045f, j(0.55f, 0.07f)},
                    {j(0.12f, 0.03f), 0.00f, j(0.22f, 0.03f), j(0.13f, 0.03f), 0.042f, j(0.48f, 0.07f)},
            };
            if (rng.nextInt(0, 1) == 1 && seed_ != 1337u) {// the other way round
                for (auto& s : spines_) {
                    s.au = -s.au;
                    s.bu = -s.bu;
                }
            }
        }

        [[nodiscard]] float ranges(float wx, float wz, const TerrainParams& tp) const {
            const float u = wx / tp.worldSize, v = wz / tp.worldSize;
            const float bend = 0.45f * tp.warp;
            const float wu = u + bend * fbm(u * 3.1f, v * 3.1f, 4, 2.f, 0.5f);
            const float wv = v + bend * fbm(u * 3.1f + 9.2f, v * 3.1f, 4, 2.f, 0.5f);
            float m = 0.f;
            for (const auto& s : spines_) {
                const float du = s.bu - s.au, dv = s.bv - s.av;
                const float t = std::clamp(((wu - s.au) * du + (wv - s.av) * dv) / std::max(du * du + dv * dv, 1e-6f), 0.f, 1.f);
                const float d = std::hypot(wu - s.au - du * t, wv - s.av - dv * t) / s.width;
                m = std::max(m, s.strength * std::exp(-d * d));
            }
            // peaks and saddles along the spines
            const float knot = 0.5f + fbm(wx / tp.featureScale, wz / tp.featureScale, std::max(tp.octaves - 1, 1), tp.lacunarity, tp.gain);
            m *= 0.22f + 1.30f * std::clamp(knot, 0.f, 1.2f);
            const float floor = 0.002f + 0.012f * std::max(0.f, fbm(u * 6.f + 4.7f, v * 6.f, 4, 2.f, 0.5f));
            return std::max(m, floor * (1.f - 0.6f * math::smoothstep(0.1f, 0.45f, v))) / 1.5f;
        }

        // ── noise primitives ─────────────────────────────────────────────────
        static float grad2(int h, float x, float y) {
            switch (h & 7) {
                case 0: return x + y;
                case 1: return -x + y;
                case 2: return x - y;
                case 3: return -x - y;
                case 4: return x;
                case 5: return -x;
                case 6: return y;
                default: return -y;
            }
        }

        // 2D Perlin gradient noise, output ~[-1, 1].
        float noise2(float x, float y) const {
            const int X = static_cast<int>(std::floor(x)) & 255;
            const int Y = static_cast<int>(std::floor(y)) & 255;
            x -= std::floor(x);
            y -= std::floor(y);
            const float u = noise::fade(x), v = noise::fade(y);
            const int aa = perm_[perm_[X] + Y];
            const int ab = perm_[perm_[X] + Y + 1];
            const int ba = perm_[perm_[X + 1] + Y];
            const int bb = perm_[perm_[X + 1] + Y + 1];
            const float x1 = noise::lerp(grad2(aa, x, y), grad2(ba, x - 1.f, y), u);
            const float x2 = noise::lerp(grad2(ab, x, y - 1.f), grad2(bb, x - 1.f, y - 1.f), u);
            return noise::lerp(x1, x2, v);
        }

        float fbm(float x, float y, int oct, float lac, float gain) const {
            return noise::fbmOf([this](float u, float v) { return noise2(u, v); }, x, y, oct, lac, gain);
        }

        float ridged(float x, float y, int oct, float lac, float gain, float sharp) const {
            const float offset = 1.0f;
            const float exp = 1.f + sharp * 2.f;
            float freq = 1.f, amp = 1.f, sum = 0.f, norm = 0.f, prev = 1.f;
            for (int i = 0; i < oct; ++i) {
                const float n = noise2(x * freq, y * freq);
                float signal = offset - std::abs(n);
                signal = std::pow(std::clamp(signal, 0.f, 1.f), exp);
                signal *= std::clamp(prev * 2.f, 0.f, 1.f);
                sum += amp * signal;
                norm += amp;
                prev = signal;
                freq *= lac;
                amp *= gain;
            }
            return norm > 0.f ? std::clamp(sum / norm, 0.f, 1.f) : 0.f;
        }

        float hybrid(float x, float y, int oct, float lac, float gain, float sharp) const {
            const float fb = fbm(x, y, oct, lac, gain) * 0.5f + 0.5f;
            const float rg = ridged(x, y, oct, lac, gain, sharp);
            const float t = std::clamp(fb, 0.f, 1.f);
            return std::clamp(noise::lerp(fb, rg, 0.5f * t + 0.25f * sharp), 0.f, 1.f);
        }

        std::array<int, 512> perm_{};
        unsigned int seed_ = 0;
        std::vector<Spine> spines_;
        std::vector<float> field_;// [0,1] faded base height per vertex (eroded in place)
        int dim_ = 0;
    };

    // ── Named presets (implemented in TerrainGenerator.cpp) ──────────────────
    // preset: 0=Alpine, 1=Rolling Hills, 2=Desert Mesa, 3=Volcanic.
    // Fills p with the complete parameter set for that landscape type.
    void applyPreset(int preset, TerrainParams& p);

    // ── Config (de)serialisation (implemented in TerrainGenerator.cpp) ────────
    // Round-trip the full TerrainParams to/from JSON. Generation is deterministic,
    // so a loaded config reproduces the EXACT terrain (erosion + texturing
    // included). Unknown/missing keys keep their current value, so a config stays
    // forward/backward compatible as params are added.
    [[nodiscard]] std::string toJson(const TerrainParams& params);
    [[nodiscard]] bool fromJson(const std::string& json, TerrainParams& out);

    // File convenience wrappers. saveConfig creates missing parent directories.
    // Both return false on I/O (or, for load, JSON parse) failure.
    [[nodiscard]] bool saveConfig(const std::string& filePath, const TerrainParams& params);
    [[nodiscard]] bool loadConfig(const std::string& filePath, TerrainParams& out);

}// namespace threepp::terrain

#endif//THREEPP_EXTRAS_TERRAIN_TERRAINGENERATOR_HPP
