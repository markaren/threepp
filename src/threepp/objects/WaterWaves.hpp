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

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ScopeExit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <random>
#include <string>
#include <vector>

namespace threepp {

    class WaterWaves {

    public:
        static constexpr int kSize = 256;// grid points a side
        static constexpr int kStages = 8;// log2(kSize)
        static constexpr int kCascades = 3;

        // The sea a wind raises (Pierson-Moskowitz: significant height
        // 0.21 U^2 / g), running toward `direction` radians in the world XZ
        // plane. Free when the wind is the one already set.
        void setWind(float speed, float direction) {

            speed = std::max(speed, 0.f);
            if (speed == speed_ && direction == direction_) return;
            speed_ = speed;
            direction_ = direction;
            generate();
        }

        // Moves the maps to `time`. The renderer's target and autoClear come
        // back as they were.
        void simulate(Renderer& renderer, float time, float choppiness) {

            if (!scene_) createPasses();
            if (time == time_ && choppiness == choppiness_ && !spectrumChanged_) return;
            time_ = time;
            choppiness_ = choppiness;
            spectrumChanged_ = false;

            const auto previousTarget = renderer.getRenderTarget();
            const auto previousAutoClear = renderer.autoClear;
            utils::ScopeExit restore([&] {
                renderer.autoClear = previousAutoClear;
                renderer.setRenderTarget(previousTarget);
            });
            renderer.autoClear = false;// every pass writes every texel

            spectrum_->uniforms["time"].setValue(time);
            spectrum_->uniforms["tiles"].setValue(tiles_);
            draw(renderer, spectrum_, ping_.get());

            RenderTarget* source = ping_.get();
            RenderTarget* destination = pong_.get();
            for (int vertical = 0; vertical < 2; ++vertical) {
                for (int stage = 2; stage <= kSize; stage *= 2) {
                    butterfly_->uniforms["source"].setValue(source->texture.get());
                    butterfly_->uniforms["stage"].setValue(stage);
                    butterfly_->uniforms["vertical"].setValue(vertical);
                    draw(renderer, butterfly_, destination);
                    std::swap(source, destination);
                }
            }

            resolve_->uniforms["source"].setValue(source->texture.get());
            resolve_->uniforms["choppiness"].setValue(choppiness);
            for (int cascade = 0; cascade < kCascades; ++cascade) {
                resolve_->uniforms["cascade"].setValue(cascade);
                resolve_->uniforms["derivatives"].setValue(0);
                draw(renderer, resolve_, displacement_[cascade].get());
                resolve_->uniforms["derivatives"].setValue(1);
                draw(renderer, resolve_, derivatives_[cascade].get());
            }
        }

        // (x, height, z) displacement in metres, and in alpha the squared slope.
        [[nodiscard]] Texture* displacement(int cascade) {

            if (!scene_) createPasses();
            return displacement_[cascade]->texture.get();
        }

        // The surface's slope along x and z, and how far it is squeezed along each.
        [[nodiscard]] Texture* derivatives(int cascade) {

            if (!scene_) createPasses();
            return derivatives_[cascade]->texture.get();
        }

        // The length in metres each grid repeats after.
        [[nodiscard]] const Vector3& tiles() const { return tiles_; }

        // The water's height above its rest level over a world x, z.
        [[nodiscard]] float height(float x, float z, float time, float choppiness) const {

            if (time != nowTime_ || now_.size() != modes_.size()) {
                nowTime_ = time;
                now_.resize(modes_.size());
                for (size_t i = 0; i < modes_.size(); ++i) {
                    const auto turn = std::polar(1.f, modes_[i].omega * time);
                    now_[i] = modes_[i].forward * std::conj(turn) + modes_[i].backward * turn;
                }
            }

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

        float speed_ = -1.f;
        float direction_ = 0.f;
        float time_ = 0.f;
        float choppiness_ = 0.f;
        bool spectrumChanged_ = true;
        Vector3 tiles_{250.f, 37.f, 5.5f};
        std::vector<Mode> modes_;
        // Each mode's amplitude at the time last asked about.
        mutable std::vector<std::complex<float>> now_;
        mutable float nowTime_ = 0.f;

        std::shared_ptr<DataTexture> initial_ = DataTexture::create<float>(4, kSize * kCascades, kSize);

        std::shared_ptr<Scene> scene_;
        std::shared_ptr<OrthographicCamera> camera_;
        std::shared_ptr<Mesh> quad_;
        std::shared_ptr<ShaderMaterial> spectrum_, butterfly_, resolve_;
        std::shared_ptr<RenderTarget> ping_, pong_;
        std::array<std::shared_ptr<RenderTarget>, kCascades> displacement_, derivatives_;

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

        // Variance of height per unit area of the wavenumber plane.
        [[nodiscard]] float density(float kx, float kz) const {

            if (speed_ < 0.1f) return 0.f;

            const float k = std::hypot(kx, kz);
            const float omega = std::sqrt(kGravity * k);
            const float peak = 0.877f * kGravity / speed_;
            const float ratio = peak / omega;
            const float frequency = 0.0081f * kGravity * kGravity / std::pow(omega, 5.f) *
                                    std::exp(-1.25f * ratio * ratio * ratio * ratio);

            // cos^2s spreading about the wind (Mitsuyasu), narrowest at the peak.
            const float s = std::max(12.f * std::pow(omega / peak, omega < peak ? 5.f : -2.5f), 0.5f);
            const float norm = std::exp(std::lgamma(s + 1.f) - std::lgamma(s + 0.5f)) / (2.f * std::sqrt(math::PI));
            const float half = 0.5f * (std::atan2(kz, kx) - direction_);
            const float spread = norm * std::pow(std::abs(std::cos(half)), 2.f * s);

            // S(omega) -> S(k): d omega / dk, over k for the polar area.
            return frequency * spread * kGravity / (2.f * omega) / k * std::exp(-k * k * 1e-4f);
        }

        void generate() {

            // A strong wind's long waves need a longer tile to repeat in.
            const float peakWavelength = math::TWO_PI * speed_ * speed_ / (0.877f * 0.877f * kGravity);
            tiles_.x = 250.f * std::max(1.f, std::ceil(6.f * peakWavelength / 250.f));

            // The wavelengths, in metres, where one grid hands over to the next.
            const std::array<float, kCascades + 1> bands{0.f, math::TWO_PI / 12.f, math::TWO_PI / 1.8f, 1e9f};
            const std::array<float, kCascades> tiles{tiles_.x, tiles_.y, tiles_.z};

            auto& data = initial_->image().data<float>();
            std::vector<Mode> modes;
            std::vector<std::complex<float>> amplitude(kSize * kSize);

            // The same noise for every wind: a change of wind morphs the sea
            // rather than swapping it for another.
            std::mt19937 random(7);
            std::normal_distribution<float> normal;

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
                        amplitude[j * kSize + i] = inBand
                                                           ? std::complex<float>(re, im) * std::sqrt(density(kx, kz) * dk * dk * 0.25f)
                                                           : std::complex<float>{};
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

        void draw(Renderer& renderer, const std::shared_ptr<ShaderMaterial>& material, RenderTarget* target) {

            material->uniformsNeedUpdate = true;
            quad_->setMaterial(material);
            renderer.setRenderTarget(target);
            renderer.render(*scene_, *camera_);
        }

        static std::shared_ptr<ShaderMaterial> pass(const std::string& fragmentShader) {

            auto material = ShaderMaterial::create();
            material->vertexShader = "void main() { gl_Position = vec4( position.xy, 0.0, 1.0 ); }";
            material->fragmentShader = fragmentShader;
            material->blending = Blending::None;
            material->depthTest = false;
            material->depthWrite = false;
            return material;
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

            // h(k, t) from h0, and from it everything to be transformed. Two
            // real fields share one complex transform, as its real and
            // imaginary parts. The lower half of the atlas holds height and the
            // sideways displacement, the upper half the derivatives.
            spectrum_ = pass(R"(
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
                        gl_FragColor = vec4( h * ( 1.0 - k.x / len ), ih * ( k.y / len ) );
                    } else {
                        gl_FragColor = vec4( ih * k.x - h * k.y, - ( h * ( k.x * k.x / len ) + ih * ( k.y * k.y / len ) ) );
                    }
                })");
            spectrum_->uniforms["initial"].setValue(static_cast<Texture*>(initial_.get()));
            spectrum_->uniforms["tiles"].setValue(tiles_);
            spectrum_->uniforms["time"].setValue(0.f);

            // One Stockham stage of the inverse transform, along x or y.
            butterfly_ = pass(R"(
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

            resolve_ = pass(R"(
                uniform highp sampler2D source;
                uniform int cascade;
                uniform int derivatives;
                uniform float choppiness;
                const int N = 256;
                void main() {
                    ivec2 at = ivec2( gl_FragCoord.xy ) + ivec2( cascade * N, 0 );
                    vec4 field = texelFetch( source, at, 0 );
                    vec4 slope = texelFetch( source, at + ivec2( 0, N ), 0 );
                    gl_FragColor = derivatives == 0
                        ? vec4( choppiness * field.y, field.x, choppiness * field.z, dot( slope.xy, slope.xy ) )
                        : vec4( slope.xy, choppiness * slope.zw );
                })");
            resolve_->uniforms["source"].setValue(ping_->texture.get());
            resolve_->uniforms["cascade"].setValue(0);
            resolve_->uniforms["derivatives"].setValue(0);
            resolve_->uniforms["choppiness"].setValue(1.f);

            scene_ = Scene::create();
            camera_ = OrthographicCamera::create();
            quad_ = Mesh::create(PlaneGeometry::create(2, 2), spectrum_);
            quad_->frustumCulled = false;
            scene_->add(quad_);
        }
    };

}// namespace threepp

#endif//THREEPP_WATERWAVES_HPP
