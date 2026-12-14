// The waves of threepp::Water: Tessendorf's (2001) FFT ocean, run in fragment
// passes so that it works wherever the GL renderer does, WebGL 2 included.
// Private to Water.cpp.
//
// Three grids of waves, each tiling the plane, split the wavelengths between
// them. All three are transformed at once, side by side in one atlas: a frame
// is one pass that turns the initial spectrum to the time asked for, one per
// butterfly stage, and two per grid to lay the result out as repeating,
// mipmapped maps. A copy of the spectrum's strongest waves stays on the CPU, so
// that the height of the drawn water can be asked for.

#ifndef THREEPP_WATERWAVES_HPP
#define THREEPP_WATERWAVES_HPP

#include "WaterPass.hpp"

#include "threepp/math/MathUtils.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace threepp {

    class WaterWaves {

    public:
        static constexpr int kSize = 256;// grid points a side
        static constexpr int kStages = 8;// log2(kSize)
        static constexpr int kCascades = 3;

        // The sea to raise. Water sets the wind alone; the rest is what
        // threepp::Ocean also describes (DisplacedMesh::Params), by the formulas
        // of the Vulkan renderer's phillips_spectrum.comp, so that
        // Weather::significantWaveHeight holds for both.
        struct Sea {
            // m/s, and the direction the waves run, radians in the world XZ
            // plane. Pierson-Moskowitz: significant height 0.21 U^2 / g.
            float windSpeed = 6.f, windDirection = 0.f;
            // Metres of open water upwind (JONSWAP); 0 is a fully developed sea.
            float fetch = 0.f;
            // A second wave system from a distant storm: significant height
            // (m), peak period (s), direction and the s of cos^2s(theta/2).
            float swellHeight = 0.f, swellPeriod = 12.f, swellDirection = 0.f, swellSpread = 50.f;
            // Multiplies every height.
            float waveScale = 1.f;
            // The longest wave the water holds, m; 0 is no limit.
            float longestWave = 0.f;
            // A wind under 4.5 m/s has not grown all of its sea.
            bool lightAir = false;

            [[nodiscard]] auto values() const {
                return std::tie(windSpeed, windDirection, fetch, swellHeight, swellPeriod, swellDirection,
                                swellSpread, waveScale, longestWave, lightAir);
            }
        };

        // Free when the sea is the one already set.
        void setSea(Sea sea) {

            sea.windSpeed = std::max(sea.windSpeed, 0.f);
            if (generated_ && sea.values() == sea_.values()) return;
            sea_ = sea;
            generated_ = true;
            generate();
        }

        // Moves the maps to `time`. The renderer's target and autoClear come
        // back as they were. With `squeezeOnly` the squeeze() maps alone are
        // moved, for a look at the sea as it was: simulate() again after it.
        void simulate(Renderer& renderer, float time, float choppiness, bool squeezeOnly = false) {

            if (!spectrum_) createPasses();
            if (!squeezeOnly) {
                if (time == time_ && choppiness == choppiness_ && !spectrumChanged_) return;
                time_ = time;
                choppiness_ = choppiness;
            }
            spectrumChanged_ = squeezeOnly;
            WaterPass::run(renderer, [&] { transform(renderer, time, choppiness, squeezeOnly); });
        }

        // (x, height, z) displacement in metres, and in alpha the squared slope.
        [[nodiscard]] Texture* displacement(int cascade) {

            if (!spectrum_) createPasses();
            return displacement_[cascade]->texture.get();
        }

        // The surface's slope along x and z, and how far it is squeezed along each.
        [[nodiscard]] Texture* derivatives(int cascade) {

            if (!spectrum_) createPasses();
            return derivatives_[cascade]->texture.get();
        }

        // How the sideways displacement D of the two longer grids changes over
        // the water, at a choppiness of 1 whatever is drawn: dDx/dx, dDz/dz, dDx/dz.
        [[nodiscard]] Texture* squeeze(int cascade) {

            if (!spectrum_) createPasses();
            return squeeze_[cascade]->texture.get();
        }

        // The root mean square slope of the waves longer than 3 m, the ones that break.
        [[nodiscard]] float steepness() const { return steepness_; }

        // The standard deviation of the height, m.
        [[nodiscard]] float deviation() const { return deviation_; }

        // The length in metres each grid repeats after.
        [[nodiscard]] const Vector3& tiles() const { return tiles_; }

        // Turns the waves height() sums to `time`. After it, height() at that
        // time writes nothing, so several threads may ask at once.
        void prepare(float time) const {

            if (time == nowTime_ && now_.size() == modes_.size()) return;
            nowTime_ = time;
            now_.resize(modes_.size());
            for (size_t i = 0; i < modes_.size(); ++i) {
                const auto turn = std::polar(1.f, modes_[i].omega * time);
                now_[i] = modes_[i].forward * std::conj(turn) + modes_[i].backward * turn;
            }
        }

        // The water's height above its rest level over a world x, z.
        [[nodiscard]] float height(float x, float z, float time, float choppiness) const {

            prepare(time);

            // The surface point over (x, z) started somewhere else: waves drag
            // the water sideways. Walk back to where.
            float restX = x, restZ = z;
            Sample sample = evaluate(restX, restZ);
            for (int i = 0; i < 4; ++i) {
                restX = x - choppiness * sample.x;
                restZ = z - choppiness * sample.z;
                sample = evaluate(restX, restZ);
            }
            return sample.height;
        }

    private:
        static constexpr float kGravity = 9.81f;
        static constexpr int kModes = 1024;// how many waves height() sums: 96% of the height or more

        struct Mode {
            float kx, kz, omega;
            std::complex<float> forward, backward;
        };

        struct Sample {
            float height = 0, x = 0, z = 0;
        };

        Sea sea_;
        bool generated_ = false;
        // The swell's shape times this holds its variance.
        float swellLevel_ = 0.f;
        float steepness_ = 0.f, deviation_ = 0.f;
        float time_ = 0.f;
        float choppiness_ = 0.f;
        bool spectrumChanged_ = true;
        Vector3 tiles_{250.f, 37.f, 5.5f};
        std::vector<Mode> modes_;
        // Each mode's amplitude at the time last asked about.
        mutable std::vector<std::complex<float>> now_;
        mutable float nowTime_ = 0.f;

        std::shared_ptr<DataTexture> initial_ = DataTexture::create<float>(4, kSize * kCascades, kSize);

        WaterPass pass_;
        std::shared_ptr<ShaderMaterial> spectrum_, butterfly_, resolve_;
        std::shared_ptr<RenderTarget> ping_, pong_;
        std::array<std::shared_ptr<RenderTarget>, kCascades> displacement_, derivatives_;
        std::array<std::shared_ptr<RenderTarget>, 2> squeeze_;

        [[nodiscard]] Sample evaluate(float x, float z) const {

            Sample sample;
            for (size_t i = 0; i < modes_.size(); ++i) {
                const auto& mode = modes_[i];
                const auto value = now_[i] * std::polar(1.f, mode.kx * x + mode.kz * z);
                const float k = std::hypot(mode.kx, mode.kz);
                // Each stands for itself and its mirror image at -k.
                sample.height += 2.f * value.real();
                sample.x -= 2.f * mode.kx / k * value.imag();
                sample.z -= 2.f * mode.kz / k * value.imag();
            }
            return sample;
        }

        // How much of a fully developed sea's fetch this one has had.
        [[nodiscard]] float fetchRatio() const {

            if (sea_.fetch <= 0.f || sea_.windSpeed <= 0.f) return 1.f;
            return std::clamp(sea_.fetch / (1609.f * sea_.windSpeed * sea_.windSpeed), 0.005f, 1.f);
        }

        // Whether the water is long enough to hold a wave of wavenumber k.
        [[nodiscard]] bool holds(float k) const {

            return sea_.longestWave <= 0.f || k >= math::TWO_PI / sea_.longestWave * 0.999f;
        }

        // Variance of height per unit area of the wavenumber plane, from the wind.
        [[nodiscard]] float windDensity(float kx, float kz) const {

            const float speed = sea_.windSpeed;
            if (speed < 0.1f) return 0.f;

            const float k = std::hypot(kx, kz);
            const float omega = std::sqrt(kGravity * k);
            // A short fetch moves the peak up and lifts and sharpens it.
            const float r = fetchRatio();
            const float peak = 0.877f * kGravity / speed * std::pow(r, -1.f / 3.f);
            const float ratio = peak / omega;
            float frequency = 0.0081f * std::pow(r, -0.22f) * kGravity * kGravity / std::pow(omega, 5.f) *
                              std::exp(-1.25f * ratio * ratio * ratio * ratio);
            if (r < 1.f) {
                const float gamma = 1.f + 2.3f * std::sqrt(1.f - r);
                const float d = (omega - peak) / ((omega <= peak ? 0.07f : 0.09f) * peak);
                frequency *= std::pow(gamma, std::exp(-0.5f * d * d));
            }
            if (sea_.lightAir) frequency *= windGrowth(k, peak * peak / kGravity);

            // cos^2s spreading about the wind (Mitsuyasu), narrowest at the peak.
            const float s = std::max(12.f * std::pow(omega / peak, omega < peak ? 5.f : -2.5f), 0.5f);
            const float norm = std::exp(std::lgamma(s + 1.f) - std::lgamma(s + 0.5f)) / (2.f * std::sqrt(math::PI));
            const float half = 0.5f * (std::atan2(kz, kx) - sea_.windDirection);
            const float spread = norm * std::pow(std::abs(std::cos(half)), 2.f * s);

            // S(omega) -> S(k): d omega / dk, over k for the polar area.
            return frequency * spread * kGravity / (2.f * omega) / k;
        }

        // phillips_spectrum.comp's windGrowth, kp the wavenumber of the peak.
        [[nodiscard]] float windGrowth(float k, float kp) const {

            const auto smooth = [](float from, float to, float x) {
                const float t = std::clamp((x - from) / (to - from), 0.f, 1.f);
                return t * t * (3.f - 2.f * t);
            };
            const float speed = sea_.windSpeed;
            const float onset = std::clamp(0.36f * std::sqrt(std::sqrt(kGravity * k)), 1.f, 3.4f);
            const float grown = smooth(onset, 4.5f, speed);
            const float air = 0.25f * smooth(0.4f, 0.8f, speed) * (1.f - smooth(1.f, 2.5f, speed));
            const float nearPeak = 1.f - smooth(std::log(1.5f), std::log(3.f), std::log(k / kp));
            return std::max(grown, air * nearPeak);
        }

        // The swell's shape, to a constant (phillips_spectrum.comp's swellShape).
        [[nodiscard]] float swellShape(float kx, float kz) const {

            const float k = std::hypot(kx, kz);
            const float omega = std::sqrt(kGravity * k);
            const float x = sea_.swellPeriod * omega / math::TWO_PI;// f / fp
            const float d = (x - 1.f) / (x <= 1.f ? 0.07f : 0.09f);
            const float x4 = x * x * x * x;
            const float frequency = std::exp(-1.25f / x4) * std::pow(6.f, std::exp(-0.5f * d * d)) / (x4 * x);
            const float half = 0.5f * (std::atan2(kz, kx) - sea_.swellDirection);
            const float halfCos = std::max(std::abs(std::cos(half)), 1e-4f);
            return frequency * std::pow(halfCos, 2.f * std::max(sea_.swellSpread, 1.f)) / (omega * k);
        }

        [[nodiscard]] float density(float kx, float kz) const {

            const float k = std::hypot(kx, kz);
            if (!holds(k)) return 0.f;
            float variance = windDensity(kx, kz);
            if (swellLevel_ > 0.f) variance += swellLevel_ * swellShape(kx, kz);
            return variance * sea_.waveScale * sea_.waveScale * std::exp(-k * k * 1e-4f);
        }

        void generate() {

            // The longest waves need a tile long enough to repeat in.
            const float speed = sea_.windSpeed;
            float peakWavelength = math::TWO_PI * speed * speed / (0.877f * 0.877f * kGravity) * std::pow(fetchRatio(), 2.f / 3.f);
            const bool swell = sea_.swellHeight > 0.f && sea_.swellPeriod > 0.f;
            if (swell) peakWavelength = std::max(peakWavelength, kGravity * sea_.swellPeriod * sea_.swellPeriod / math::TWO_PI);
            tiles_.x = 250.f * std::max(1.f, std::ceil(6.f * peakWavelength / 250.f));

            // The wavelengths, in metres, where one grid hands over to the next.
            const std::array<float, kCascades + 1> bands{0.f, math::TWO_PI / 12.f, math::TWO_PI / 1.8f, 1e9f};
            const std::array<float, kCascades> tiles{tiles_.x, tiles_.y, tiles_.z};

            // The swell lives on the longest grid: scale its shape to the height asked for.
            swellLevel_ = 0.f;
            if (swell) {
                const float dk = math::TWO_PI / tiles_.x;
                double sum = 0;
                for (int j = -kSize / 2 + 1; j < kSize / 2; ++j) {
                    for (int i = -kSize / 2 + 1; i < kSize / 2; ++i) {
                        const float kx = dk * static_cast<float>(i), kz = dk * static_cast<float>(j);
                        const float k = std::hypot(kx, kz);
                        if (k > 0.f && k < bands[1] && holds(k)) sum += swellShape(kx, kz) * std::exp(-k * k * 1e-4f);
                    }
                }
                const double variance = sea_.swellHeight * sea_.swellHeight / 16.0;
                if (sum > 0) swellLevel_ = static_cast<float>(variance / (sum * dk * dk));
            }

            auto& data = initial_->image().data<float>();
            std::vector<Mode> modes;
            std::vector<std::complex<float>> amplitude(kSize * kSize);

            // The same noise for every wind: a change of wind morphs the sea
            // rather than swapping it for another.
            std::mt19937 random(7);
            std::normal_distribution<float> normal;
            double slopeVariance = 0, heightVariance = 0;

            for (int cascade = 0; cascade < kCascades; ++cascade) {

                const float dk = math::TWO_PI / tiles[cascade];
                const auto wavenumber = [&](int i) { return dk * static_cast<float>(i < kSize / 2 ? i : i - kSize); };

                for (int j = 0; j < kSize; ++j) {
                    for (int i = 0; i < kSize; ++i) {

                        const float re = normal(random);
                        const float im = normal(random);
                        const float kx = wavenumber(i), kz = wavenumber(j);
                        const float k = std::hypot(kx, kz);

                        // The Nyquist row and column have no mirror image.
                        const bool inBand = k > 0.f && k >= bands[cascade] && k < bands[cascade + 1] &&
                                            i != kSize / 2 && j != kSize / 2;
                        const float variance = inBand ? density(kx, kz) * dk * dk : 0.f;
                        amplitude[j * kSize + i] = std::complex<float>(re, im) * std::sqrt(variance * 0.25f);
                        heightVariance += variance;
                        if (k < math::TWO_PI / 3.f) slopeVariance += k * k * variance;
                    }
                }

                for (int j = 0; j < kSize; ++j) {
                    for (int i = 0; i < kSize; ++i) {

                        const auto forward = amplitude[j * kSize + i];
                        const auto backward = std::conj(amplitude[(kSize - j) % kSize * kSize + (kSize - i) % kSize]);

                        const auto at = (static_cast<size_t>(j) * kSize * kCascades + cascade * kSize + i) * 4;
                        data[at] = forward.real();
                        data[at + 1] = forward.imag();
                        data[at + 2] = backward.real();
                        data[at + 3] = backward.imag();

                        // One of each +k / -k pair, of the two longer grids.
                        const bool half = (j > 0 && j < kSize / 2) || (j == 0 && i > 0 && i < kSize / 2);
                        if (cascade < 2 && half && std::norm(forward) + std::norm(backward) > 0.f) {
                            const float kx = wavenumber(i), kz = wavenumber(j);
                            modes.push_back({kx, kz, std::sqrt(kGravity * std::hypot(kx, kz)), forward, backward});
                        }
                    }
                }
            }

            steepness_ = static_cast<float>(std::sqrt(slopeVariance));
            deviation_ = static_cast<float>(std::sqrt(heightVariance));

            const auto strength = [](const Mode& m) { return std::norm(m.forward) + std::norm(m.backward); };
            const auto kept = std::min<size_t>(kModes, modes.size());
            std::partial_sort(modes.begin(), modes.begin() + static_cast<std::ptrdiff_t>(kept), modes.end(),
                              [&](const Mode& a, const Mode& b) { return strength(a) > strength(b); });
            modes.resize(kept);
            modes_ = std::move(modes);
            now_.clear();

            initial_->needsUpdate();
            spectrumChanged_ = true;
        }

        void transform(Renderer& renderer, float time, float choppiness, bool squeezeOnly) {

            spectrum_->uniforms["time"].setValue(time);
            spectrum_->uniforms["tiles"].setValue(tiles_);
            pass_.draw(renderer, spectrum_, ping_.get());

            RenderTarget* source = ping_.get();
            RenderTarget* destination = pong_.get();
            for (int vertical = 0; vertical < 2; ++vertical) {
                for (int stage = 2; stage <= kSize; stage *= 2) {
                    butterfly_->uniforms["source"].setValue(source->texture.get());
                    butterfly_->uniforms["stage"].setValue(stage);
                    butterfly_->uniforms["vertical"].setValue(vertical);
                    pass_.draw(renderer, butterfly_, destination);
                    std::swap(source, destination);
                }
            }

            resolve_->uniforms["source"].setValue(source->texture.get());
            resolve_->uniforms["choppiness"].setValue(choppiness);
            const auto resolve = [&](int cascade, int map, RenderTarget* target) {
                resolve_->uniforms["cascade"].setValue(cascade);
                resolve_->uniforms["map"].setValue(map);
                pass_.draw(renderer, resolve_, target);
            };
            for (int cascade = 0; cascade < kCascades && !squeezeOnly; ++cascade) {
                resolve(cascade, 0, displacement_[cascade].get());
                resolve(cascade, 1, derivatives_[cascade].get());
            }
            for (int cascade = 0; cascade < 2; ++cascade) resolve(cascade, 2, squeeze_[cascade].get());
        }

        void createPasses() {

            initial_->format = Format::RGBA;
            initial_->type = Type::Float;

            RenderTarget::Options work;
            work.minFilter = Filter::Nearest;
            work.magFilter = Filter::Nearest;
            work.format = Format::RGBA;
            work.type = Type::Float;
            work.depthBuffer = false;
            ping_ = RenderTarget::create(kSize * kCascades, kSize * 2, work);
            pong_ = RenderTarget::create(kSize * kCascades, kSize * 2, work);

            RenderTarget::Options map;
            map.minFilter = Filter::LinearMipmapLinear;
            map.magFilter = Filter::Linear;
            map.wrapS = TextureWrapping::Repeat;
            map.wrapT = TextureWrapping::Repeat;
            map.format = Format::RGBA;
            map.type = Type::HalfFloat;
            map.anisotropy = 8;
            map.generateMipmaps = true;
            map.depthBuffer = false;
            for (int cascade = 0; cascade < kCascades; ++cascade) {
                displacement_[cascade] = RenderTarget::create(kSize, kSize, map);
                derivatives_[cascade] = RenderTarget::create(kSize, kSize, map);
            }
            for (auto& target : squeeze_) target = RenderTarget::create(kSize, kSize, map);

            // h(k, t) from h0, and from it everything to be transformed. Two
            // real fields share one complex transform, as its real and
            // imaginary parts. The lower half of the atlas holds height, the
            // sideways displacement and its dDx/dz, the upper half the other
            // derivatives.
            spectrum_ = WaterPass::shader(R"(
                uniform highp sampler2D initial;
                uniform vec3 tiles;
                uniform float time;
                const int N = 256;
                vec2 times( vec2 a, vec2 b ) { return vec2( a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x ); }
                void main() {
                    ivec2 at = ivec2( gl_FragCoord.xy );
                    ivec2 i = ivec2( at.x % N, at.y % N );
                    ivec2 n = i - N * ( i / ( N / 2 ) );
                    float tile = at.x < N ? tiles.x : ( at.x < 2 * N ? tiles.y : tiles.z );
                    vec2 k = vec2( n ) * 6.28318530718 / tile;
                    float len = max( length( k ), 1e-6 );
                    vec4 h0 = texelFetch( initial, ivec2( at.x, i.y ), 0 );
                    float phase = sqrt( 9.81 * len ) * time;
                    vec2 turn = vec2( cos( phase ), sin( phase ) );
                    vec2 h = times( h0.xy, vec2( turn.x, - turn.y ) ) + times( h0.zw, turn );
                    vec2 ih = vec2( - h.y, h.x );
                    if ( at.y < N ) {
                        gl_FragColor = vec4( h * ( 1.0 - k.x / len ), ih * ( k.y / len ) * ( 1.0 - k.x ) );
                    } else {
                        gl_FragColor = vec4( ih * k.x - h * k.y, - ( h * ( k.x * k.x / len ) + ih * ( k.y * k.y / len ) ) );
                    }
                })");
            spectrum_->uniforms["initial"].setValue(static_cast<Texture*>(initial_.get()));
            spectrum_->uniforms["tiles"].setValue(tiles_);
            spectrum_->uniforms["time"].setValue(0.f);

            // One Stockham stage of the inverse transform, along x or y.
            butterfly_ = WaterPass::shader(R"(
                uniform highp sampler2D source;
                uniform int stage;
                uniform int vertical;
                const int N = 256;
                vec2 times( vec2 a, vec2 b ) { return vec2( a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x ); }
                void main() {
                    ivec2 at = ivec2( gl_FragCoord.xy );
                    ivec2 origin = ( at / N ) * N;
                    ivec2 local = at - origin;
                    int i = vertical == 1 ? local.y : local.x;
                    int even = ( i / stage ) * ( stage / 2 ) + i % ( stage / 2 );
                    ivec2 a = vertical == 1 ? ivec2( local.x, even ) : ivec2( even, local.y );
                    ivec2 b = a + ( vertical == 1 ? ivec2( 0, N / 2 ) : ivec2( N / 2, 0 ) );
                    vec4 x = texelFetch( source, origin + a, 0 );
                    vec4 y = texelFetch( source, origin + b, 0 );
                    float angle = 6.28318530718 * float( i % stage ) / float( stage );
                    vec2 w = vec2( cos( angle ), sin( angle ) );
                    gl_FragColor = x + vec4( times( w, y.xy ), times( w, y.zw ) );
                })");
            butterfly_->uniforms["source"].setValue(ping_->texture.get());
            butterfly_->uniforms["stage"].setValue(2);
            butterfly_->uniforms["vertical"].setValue(0);

            resolve_ = WaterPass::shader(R"(
                uniform highp sampler2D source;
                uniform int cascade;
                uniform int map;
                uniform float choppiness;
                const int N = 256;
                void main() {
                    ivec2 at = ivec2( gl_FragCoord.xy ) + ivec2( cascade * N, 0 );
                    vec4 field = texelFetch( source, at, 0 );
                    vec4 slope = texelFetch( source, at + ivec2( 0, N ), 0 );
                    gl_FragColor = map == 0
                        ? vec4( choppiness * field.y, field.x, choppiness * field.z, dot( slope.xy, slope.xy ) )
                        : ( map == 1 ? vec4( slope.xy, choppiness * slope.zw ) : vec4( slope.zw, field.w, 0.0 ) );
                })");
            resolve_->uniforms["source"].setValue(ping_->texture.get());
            resolve_->uniforms["cascade"].setValue(0);
            resolve_->uniforms["map"].setValue(0);
            resolve_->uniforms["choppiness"].setValue(1.f);
        }
    };

}// namespace threepp

#endif//THREEPP_WATERWAVES_HPP
