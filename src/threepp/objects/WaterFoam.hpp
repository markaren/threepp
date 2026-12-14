// The whitecaps of threepp::Water: foam laid where the waves are about to
// fold (Tessendorf 2001, section 4.5), which stays on its water, thins and is
// gone in a few seconds. The model of the Vulkan renderer's foam_crest.comp
// and of the whitecaps in its water shade, in fragment passes, with the same
// constants. KEEP IN SYNC. Private to Water.cpp.
//
// The foam is kept in a texture over the water's REST coordinates: a texel is a
// water parcel, named by where it lies in still water, and the waves carry it
// about without the texture having to know. It covers a window round the
// camera and repeats beyond.

#ifndef THREEPP_WATERFOAM_HPP
#define THREEPP_WATERFOAM_HPP

#include "WaterWaves.hpp"

#include "threepp/math/Vector2.hpp"
#include "threepp/renderers/common/OceanFoamTile.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>

namespace threepp {

    class WaterFoam {

    public:
        static constexpr float kLargest = 1024.f;// m, the widest window

        struct Settings {
            // 1 is all of the foam the waves make, 0 none.
            float amount = 1.f;
            float windSpeed = 0.f, windDirection = 0.f;
            // The middle of the window (world x, z), and how much water it has to hold, m; 0 is all it can.
            Vector2 centre;
            float longest = 0.f;
        };

        // Moves the waves, and the foam with them, to `time`.
        void simulate(Renderer& renderer, WaterWaves& waves, float time, float choppiness, const Settings& settings) {

            lies_ = settings.amount > 0.f && waves.steepness() > kCalm;
            if (!lies_) {
                running_ = false;
                waves.simulate(renderer, time, choppiness);
                return;
            }

            fit(settings.longest);
            float step = time - time_;
            if (running_ && step == 0.f) {
                waves.simulate(renderer, time, choppiness);
                return;
            }

            // A sea first seen, or seen at another time, has not just begun: run up
            // to it. A long step that the frame itself took that long over is no
            // jump: running up would make the next one as slow.
            const auto now = std::chrono::steady_clock::now();
            const float passed = std::chrono::duration<float>(now - seen_).count();
            seen_ = now;
            if (!running_ || step < 0.f || (step > kGap && step > 2.f * passed)) {
                for (int i = kRunUp; i > 0; --i) {
                    const float then = time - static_cast<float>(i) * kRunUpStep;
                    waves.simulate(renderer, then, choppiness, true);
                    advance(renderer, waves, then, i == kRunUp ? 0.f : std::exp(-kRunUpStep / kLife), settings);
                }
                step = kRunUpStep;
            }

            waves.simulate(renderer, time, choppiness);
            advance(renderer, waves, time, std::exp(-std::min(step, 0.25f) / kLife), settings);
            time_ = time;
            running_ = true;
        }

        // The foam: in red how thick it lies, in green the share of the water it hides. It repeats every extent() metres
        // of rest position.
        [[nodiscard]] Texture* levels() const { return levels_[0] ? levels_[0]->texture.get() : nullptr; }

        // 0 when there is no foam to draw.
        [[nodiscard]] float extent() const { return lies_ ? extent_ : 0.f; }

        // What foam looks like, from 0 to 1 with as much of it under any value as that value says.
        [[nodiscard]] Texture* photo() {

            if (!photo_) loadPhoto();
            return photo_.get();
        }

        // How much of the deep water the bubbles under a fresh whitecap hide: bigger breakers drive more air down.
        [[nodiscard]] static float plume(const Settings& settings) {

            return 0.52f * settings.amount * std::pow(std::clamp((settings.windSpeed - 10.f) / 10.f, 0.f, 1.f), 1.3f);
        }

        // How much of the water a layer of level F hides, and back (the fits of ocean_foam_cover.glsl).
        static constexpr auto coverSource = R"(
                float foamLayerInt( float x ) {
                    x = clamp( x, 0.0, 1.25 );
                    return x * x * sqrt( x ) * ( 2.0 + x * ( - 0.48883933 - 0.27229276 * x ) )
                        / ( 1.0 + x * ( 0.11914307 + x * ( 1.71814525 - 1.04736019 * x ) ) );
                }
                float foamCover( float F ) { return foamLayerInt( F ) - foamLayerInt( F - 1.0 ); }
                float foamLevel( float cover ) {
                    float c1 = 0.69211526;
                    if ( cover > c1 ) {
                        float v = min( cover, 0.8601 ) - c1;
                        return 1.0 + v * ( 1.00101470 + v * ( 0.45844295 + v * ( 1.59887519 + v * 14.0566582 ) ) );
                    }
                    float u = pow( max( cover, 0.0 ), 0.4 );
                    return u * ( 0.75759371 + u * ( 0.05153944 + u * ( 0.57598719 + u * ( - 0.63623718 + u * ( 0.89578036 - 0.33529251 * u ) ) ) ) );
                }
)";

        // A B-spline read, smooth where a bilinear one has a kink at every texel edge.
        static constexpr auto splineSource = R"(
                vec4 splineRead( highp sampler2D map, vec2 uv, int level ) {
                    vec2 size = vec2( textureSize( map, level ) );
                    vec2 at = uv * size - 0.5;
                    vec2 i = floor( at );
                    vec2 f = at - i;
                    vec2 f2 = f * f;
                    vec2 f3 = f2 * f;
                    vec2 w0 = ( - f3 + 3.0 * f2 - 3.0 * f + 1.0 ) / 6.0;
                    vec2 w1 = ( 3.0 * f3 - 6.0 * f2 + 4.0 ) / 6.0;
                    vec2 w3 = f3 / 6.0;
                    vec2 g0 = w0 + w1;
                    vec2 g1 = 1.0 - g0;
                    vec2 a = ( i - 0.5 + w1 / g0 ) / size;
                    vec2 b = ( i + 1.5 + w3 / g1 ) / size;
                    float l = float( level );
                    return g0.y * ( g0.x * textureLod( map, a, l ) + g1.x * textureLod( map, vec2( b.x, a.y ), l ) )
                        + g1.y * ( g0.x * textureLod( map, vec2( a.x, b.y ), l ) + g1.x * textureLod( map, b, l ) );
                }
)";

    private:
        static constexpr float kLife = 2.5f;       // s, the e-folding time of a whitecap
        static constexpr float kThickest = 1.2f;   // the level on a breaking crest: past 1 no hole is open
        static constexpr float kFoldJacobian = 0.45f;// foam starts where the drawn surface is squeezed to this share of its area
        static constexpr float kFoldRamp = 0.2f;   // and is at its thickest this much further
        static constexpr float kShortest = 3.f;    // m, the shortest wave that breaks, and how far a cap reaches along its crest
        static constexpr float kCalm = 0.04f;      // the steepness under which nothing breaks
        static constexpr float kTexel = 0.5f;      // m
        static constexpr float kGap = 1.f;         // s: a longer step is a jump
        static constexpr int kRunUp = 40;
        static constexpr float kRunUpStep = 0.1f;

        bool lies_ = false, running_ = false;
        float time_ = 0.f, extent_ = 0.f;
        std::chrono::steady_clock::time_point seen_;// when the last step was taken
        std::shared_ptr<ShaderMaterial> crest_;
        WaterPass pass_;
        std::array<std::shared_ptr<RenderTarget>, 2> levels_;// [0] is the newest
        std::shared_ptr<DataTexture> photo_;

        void fit(float longest) {

            if (!crest_) createPass();
            const float extent = longest > 0.f ? std::exp2(std::ceil(std::log2(std::clamp(longest, 128.f, kLargest)))) : kLargest;
            if (extent == extent_) return;
            extent_ = extent;
            running_ = false;

            RenderTarget::Options options;
            options.minFilter = Filter::LinearMipmapLinear;
            options.magFilter = Filter::Linear;
            options.wrapS = options.wrapT = TextureWrapping::Repeat;
            options.format = Format::RG;
            options.type = Type::HalfFloat;
            options.anisotropy = 8;
            options.generateMipmaps = true;
            options.depthBuffer = false;
            const auto size = static_cast<unsigned int>(extent / kTexel);
            for (auto& target : levels_) target = RenderTarget::create(size, size, options);
        }

        void advance(Renderer& renderer, WaterWaves& waves, float time, float decay, const Settings& settings) {

            auto& uniforms = crest_->uniforms;
            // The first step of a run carries nothing over, and the texture may not have been drawn yet.
            uniforms["before"].setValue(decay > 0.f ? levels_[0]->texture.get() : nullptr);
            uniforms["squeeze0"].setValue(waves.squeeze(0));
            uniforms["squeeze1"].setValue(waves.squeeze(1));
            uniforms["tiles"].setValue(Vector2(waves.tiles().x, waves.tiles().y));
            // The mip whose shortest wave, two texels, is the shortest that counts.
            const float texel = waves.tiles().y / WaterWaves::kSize;
            uniforms["level1"].setValue(static_cast<int>(std::lround(std::max(std::log2(kShortest / (2.f * texel)), 0.f))));
            uniforms["extent"].setValue(extent_);
            uniforms["centre"].setValue(settings.centre);
            uniforms["decay"].setValue(decay);
            uniforms["thickest"].setValue(kThickest * std::min(settings.amount, 1.f));
            uniforms["wind"].setValue(Vector2(std::cos(settings.windDirection), std::sin(settings.windDirection)));
            const float gale = std::clamp((settings.windSpeed - 12.f) / 8.f, 0.f, 1.f);
            uniforms["lines"].setValue(gale * gale * (3.f - 2.f * gale));
            uniforms["time"].setValue(time);

            WaterPass::run(renderer, [&] { pass_.draw(renderer, crest_, levels_[1].get()); });
            std::swap(levels_[0], levels_[1]);
        }

        void loadPhoto() {

            photo_ = DataTexture::create<unsigned char>(1, oceanfoam::kTileSize, oceanfoam::kTileSize);
            auto& texels = photo_->image().data<unsigned char>();
            std::copy_n(oceanfoam::tile(), texels.size(), texels.begin());
            photo_->format = Format::Red;
            photo_->wrapS = photo_->wrapT = TextureWrapping::Repeat;
            photo_->minFilter = Filter::LinearMipmapLinear;
            photo_->magFilter = Filter::Linear;
            photo_->anisotropy = 8;
            photo_->generateMipmaps = true;
            photo_->needsUpdate();
        }

        void createPass() {

            crest_ = WaterPass::shader(std::string(R"(
                uniform highp sampler2D before;
                uniform highp sampler2D squeeze0;
                uniform highp sampler2D squeeze1;
                uniform vec2 tiles;
                uniform int level1;
                uniform float extent;
                uniform vec2 centre;
                uniform float decay;
                uniform float thickest;
                uniform vec2 wind;
                uniform float lines;
                uniform float time;
)") + coverSource + splineSource + WaterPass::halfRoundSource + R"(
                const float THRESHOLD = )" + literal(kFoldJacobian) + R"(;
                const float RAMP = )" + literal(kFoldRamp) + R"(;
                const float REACH = )" + literal(kShortest) + R"(;
                const float texel = )" + literal(kTexel) + R"(;

                // dDx/dx, dDz/dz and dDx/dz of the water's sideways displacement at
                // the rest point q, without the waves too short to break.
                vec3 squeezeAt( vec2 q ) {
                    return splineRead( squeeze0, q / tiles.x + 0.5 / 256.0, 0 ).xyz
                        + splineRead( squeeze1, q / tiles.y + 0.5 / 256.0, level1 ).xyz;
                }

                // The largest choppiness up to most that keeps the surface from
                // folding over: det( I + l A ) stays at 0.1 or more.
                float unfolded( float trace, float det, float most ) {
                    float c = 0.9;
                    float root = 1e30;
                    if ( abs( det ) < 1e-8 ) {
                        if ( trace < 0.0 ) root = - c / trace;
                    } else {
                        float disc = trace * trace - 4.0 * det * c;
                        if ( disc >= 0.0 ) {
                            float h = - 0.5 * ( trace + ( trace >= 0.0 ? 1.0 : - 1.0 ) * sqrt( disc ) );
                            float r1 = h / det;
                            float r2 = h != 0.0 ? c / h : 1e30;
                            if ( r1 > 0.0 ) root = min( root, r1 );
                            if ( r2 > 0.0 ) root = min( root, r2 );
                        }
                    }
                    return min( most, root );
                }

                // How far past the threshold the crest is squeezed. A steep crest
                // is sharper than a sum of linear waves draws it, up to threefold.
                float folded( vec3 s ) {
                    float trace = s.x + s.y;
                    float det = s.x * s.y - s.z * s.z;
                    float steep = max( sqrt( max( 0.25 * trace * trace - det, 0.0 ) ) - 0.5 * trace, 0.0 );
                    float l = unfolded( trace, det, 1.0 + 2.0 * smoothstep( 0.055, 0.11, steep ) );
                    return THRESHOLD - ( 1.0 + l * trace + l * l * det );
                }

                // The way the crest runs, and how one-sided the squeeze is: 0.5 for
                // one long crest, 0 where two cross.
                vec2 alongCrest( vec3 s, out float oneSided ) {
                    float middle = 0.5 * ( s.x + s.y );
                    float radius = sqrt( 0.25 * ( s.x - s.y ) * ( s.x - s.y ) + s.z * s.z );
                    float least = middle - radius;
                    oneSided = least < 0.0 ? radius / - least : 0.0;
                    vec2 across = abs( s.z ) > 1e-6 * ( abs( s.x ) + abs( s.y ) ) + 1e-12
                        ? normalize( vec2( s.z, least - s.x ) )
                        : ( s.x < s.y ? vec2( 1.0, 0.0 ) : vec2( 0.0, 1.0 ) );
                    return vec2( - across.y, across.x );
                }

                float foldedOnCrest( vec2 q, vec2 along ) {
                    vec3 s = squeezeAt( q );
                    float oneSided;
                    vec2 here = alongCrest( s, oneSided );
                    return oneSided < 0.3 || abs( dot( here, along ) ) < 0.94 ? - 1e30 : folded( s );
                }

                float noise( vec3 p ) {
                    vec3 i = floor( p ), f = p - i, u = f * f * ( 3.0 - 2.0 * f );
                    ivec3 c = ivec3( i );
                    float v[ 8 ];
                    for ( int k = 0; k < 8; ++ k ) {
                        uvec3 o = uvec3( c + ivec3( k & 1, ( k >> 1 ) & 1, k >> 2 ) );
                        uint h = o.x * 374761393u + o.y * 668265263u + o.z * 2147483647u;
                        h = ( h ^ ( h >> 13 ) ) * 1274126177u;
                        h = ( h ^ ( h >> 15 ) ) * 2246822519u;
                        v[ k ] = float( ( h >> 8 ) & 0xffffu ) * ( 2.0 / 65535.0 ) - 1.0;
                    }
                    return mix( mix( mix( v[ 0 ], v[ 1 ], u.x ), mix( v[ 2 ], v[ 3 ], u.x ), u.y ),
                                mix( mix( v[ 4 ], v[ 5 ], u.x ), mix( v[ 6 ], v[ 7 ], u.x ), u.y ), u.z );
                }

                // From a near gale on, foam gathers in lines along the wind: it lasts
                // on them and goes sooner between. How much faster it fades at q.
                float lineFade( vec2 q ) {
                    vec2 p = vec2( dot( q, wind ), dot( q, vec2( - wind.y, wind.x ) ) );
                    float y = p.y + 4.5 * noise( vec3( p.x / 41.0, p.y / 33.0, time / 21.0 ) );
                    float a = 1.0 - smoothstep( 0.04, 0.34, abs( noise( vec3( p.x / 66.0, y / 9.0, time / 17.0 ) ) ) );
                    float b = 1.0 - smoothstep( 0.04, 0.36, abs( noise( vec3( p.x / 29.0 + 9.0, y / 3.7, time / 11.0 + 5.0 ) ) ) );
                    return mix( 1.0, mix( 1.35, 0.26, max( a, 0.72 * b ) ), lines );
                }

                void main() {
                    // Of all the parcels this texel could stand for, the one in the window.
                    vec2 from = gl_FragCoord.xy * texel - centre;
                    vec2 q = centre + from - extent * floor( from / extent + 0.5 );

                    vec3 s = squeezeAt( q );
                    float own = folded( s );
                    float fold = own;

                    // A crest breaks along a length of itself: take the most folded
                    // point of it near by, where this one is nearly there too.
                    float oneSided;
                    vec2 along = alongCrest( s, oneSided );
                    if ( oneSided >= 0.3 && own + 0.5 * RAMP > 0.0 ) {
                        for ( int i = 1; i <= 4; ++ i ) {
                            vec2 off = along * ( REACH * float( i ) / 4.0 );
                            fold = max( fold, min( max( foldedOnCrest( q + off, along ), foldedOnCrest( q - off, along ) ), own + 0.5 * RAMP ) );
                        }
                    }

                    float old = decay > 0.0 ? texelFetch( before, ivec2( gl_FragCoord.xy ), 0 ).r : 0.0;
                    float kept = old > 0.0 && lines > 0.0 ? pow( decay, lineFade( q ) ) : decay;
                    float level = max( old * kept, thickest * clamp( fold / RAMP, 0.0, 1.0 ) );
                    if ( level < 1.0 / 1024.0 ) level = 0.0;
                    level = halfRound( vec4( level ), halfRoundNoise( uvec4( uvec2( gl_FragCoord.xy ), floatBitsToUint( time ), 0u ) ) ).x;
                    gl_FragColor = vec4( level, foamCover( level ), 0.0, 1.0 );
                })");
        }

        static std::string literal(float value) {

            auto text = std::to_string(value);
            std::replace(text.begin(), text.end(), ',', '.');
            return text;
        }
    };

}// namespace threepp

#endif//THREEPP_WATERFOAM_HPP
