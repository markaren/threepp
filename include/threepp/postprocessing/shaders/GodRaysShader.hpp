#ifndef THREEPP_POSTPROCESSING_GODRAYSSHADER_HPP
#define THREEPP_POSTPROCESSING_GODRAYSSHADER_HPP

#include "threepp/core/Shader.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

namespace threepp::shaders {

    // The march: rgb = the light scattered toward the camera, a = what gets
    // through of the light from behind. HEIGHT_FOG 1: the air is the scene's own
    // fog, drawn already and lit evenly, so rgb is the difference and a is 1.
    //
    // SHADOW_KIND: 0 raw depth (ShadowMap::Basic), 1 a comparing sampler (PCF),
    // 2 moments (VSM).
    inline Shader godRaysShader() {

        return Shader{
                UniformMap{
                        {"tDepth", Uniform()},
                        {"tShadow", Uniform()},
                        {"shadowMatrix", Uniform(Matrix4())},
                        {"inverseProjection", Uniform(Matrix4())},
                        {"cameraWorld", Uniform(Matrix4())},
                        {"toLight", Uniform(Vector3(0, 1, 0))},
                        {"lightColor", Uniform(Vector3(1, 1, 1))},
                        {"gain", Uniform(1.f)},
                        {"density", Uniform(0.f)},
                        {"maxDistance", Uniform(1.f)},
                        {"anisotropy", Uniform(0.f)},
                        {"baseHeight", Uniform(0.f)},
                        {"heightFalloff", Uniform(0.f)},
                        {"evenAir", Uniform(0.f)},
                        {"topNoise", Uniform(Vector2())},
                        {"topOffset", Uniform(Vector3())},
                        {"shadowIntensity", Uniform(1.f)},
                        {"steps", Uniform(48)}},

                R"(
                varying vec2 vUv;

                void main() {
                    vUv = uv;
                    gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
                })",

                R"(
                #include <common>
                #include <packing>

                varying vec2 vUv;

                uniform sampler2D tDepth;
                #if SHADOW_KIND == 1
                uniform sampler2DShadow tShadow;
                #else
                uniform sampler2D tShadow;
                #endif
                uniform mat4 shadowMatrix;
                uniform mat4 inverseProjection;
                uniform mat4 cameraWorld;
                uniform vec3 toLight;
                uniform vec3 lightColor;
                uniform float gain;
                uniform float density;
                uniform float maxDistance;
                uniform float anisotropy;
                uniform float baseHeight;
                uniform float heightFalloff;
                uniform float shadowIntensity;
                uniform int steps;

                #if HEIGHT_FOG == 1
                uniform float evenAir;
                uniform vec2 topNoise;
                uniform vec3 topOffset;
                #include <height_fog>
                #endif

                float lit( vec3 p ) {
                    vec4 q = shadowMatrix * vec4( p, 1.0 );
                    vec3 c = q.xyz / q.w;
                    if ( any( lessThan( c, vec3( 0.0 ) ) ) || any( greaterThan( c, vec3( 1.0 ) ) ) ) return 1.0;
                    #if SHADOW_KIND == 1
                    float l = texture( tShadow, c );
                    #else
                    float l = step( c.z, texture2D( tShadow, c.xy ).r );
                    #endif
                    return mix( 1.0, l, shadowIntensity );
                }

                vec3 worldAt( float ndcZ ) {
                    vec4 v = inverseProjection * vec4( vUv * 2.0 - 1.0, ndcZ, 1.0 );
                    return ( cameraWorld * vec4( v.xyz / v.w, 1.0 ) ).xyz;
                }

                void main() {

                    vec3 from = worldAt( -1.0 );
                    float depth = unpackRGBAToDepth( texture2D( tDepth, vUv ) );
                    vec3 to = worldAt( depth * 2.0 - 1.0 );
                    float reach = min( distance( from, to ), maxDistance );
                    vec3 dir = normalize( to - from );

                    float g = anisotropy;
                    float phase = ( 1.0 - g * g ) / ( 4.0 * PI * pow( max( 1.0 + g * g - 2.0 * g * dot( dir, toLight ), 1e-4 ), 1.5 ) );

                    // Ordered offsets: any 4 x 4 block holds each sixteenth of a
                    // step once, so the composite's mean over such a block has no
                    // grain left in it, wherever the block lies.
                    ivec2 cell = ivec2( gl_FragCoord.xy ) & 3;
                    int a = cell.x ^ cell.y;
                    int rank = ( ( a & 1 ) << 3 ) | ( ( cell.y & 1 ) << 2 ) | ( a & 2 ) | ( ( cell.y & 2 ) >> 1 );
                    float jitter = ( float( rank ) + 0.5 ) / 16.0;

                    float base = baseHeight;
                    #if HEIGHT_FOG == 1
                    // as fogClear() has it; the haze before the sky is level
                    bool sky = depth > 0.9999995;// cleared to 1, which unpacks to a few ulps less
                    if ( sky ) dir = heightFogSkyLeg( dir );
                    else if ( topNoise.x > 0.0 ) base = heightFogDisplacedBaseY( to, base, topNoise.x, topNoise.y, topOffset );
                    #endif

                    float ds = reach / float( steps );
                    float through = 1.0;
                    float gathered = 0.0;
                    for ( int i = 0; i < steps; i ++ ) {
                        vec3 p = from + dir * ( ( float( i ) + jitter ) * ds );
                        float sigma = density;
                        if ( heightFalloff > 0.0 ) sigma *= exp( - max( p.y - base, 0.0 ) / heightFalloff );
                        #if HEIGHT_FOG == 1
                        sigma += evenAir;
                        #endif
                        float pass = exp( - sigma * ds );
                        gathered += through * ( 1.0 - pass ) * lit( p );
                        through *= pass;
                    }

                    #if HEIGHT_FOG == 1
                    // The part of the way's light that is not in shadow, of as much as the fog has drawn
                    float drawn = 1.0 - exp( - heightFogAirLegOpticalDepth( from.y, from.y + dir.y * reach, reach, density, heightFalloff, base, evenAir ) );
                    if ( sky ) {
                        // The haze before it is less than the way holds (GLFogLight's hazeBackground)
                        bool layered = heightFalloff < 4000.0;
                        float haze = ( 1.0 - exp( - 45.0 * ( layered ? evenAir : density ) ) ) * exp( - 2.5 * clamp( dir.y, 0.0, 1.0 ) );
                        if ( layered ) haze = 1.0 - ( 1.0 - haze ) * exp( - min( heightFogSkyOpticalDepth( dir.y, from.y, density, heightFalloff, base ), 80.0 ) );
                        drawn = min( drawn, haze );
                    }
                    float seen = gathered / max( 1.0 - through, 1e-6 );
                    gl_FragColor = vec4( lightColor * ( drawn * ( gain * seen * phase - 1.0 / ( 4.0 * PI ) ) ), 1.0 );
                    #else
                    gl_FragColor = vec4( lightColor * ( gain * gathered * phase ), through );
                    #endif
                })"};
    }

    // The half-resolution rays over the picture: the mean of the 4 x 4 texels
    // about a pixel, those at another depth left out, so that the light of
    // the sky does not bleed over the edge of what stands before it.
    inline Shader godRaysCompositeShader() {

        return Shader{
                UniformMap{
                        {"tColor", Uniform()},
                        {"tRays", Uniform()},
                        {"tDepth", Uniform()},
                        {"raysSize", Uniform(Vector2(1, 1))},
                        {"nearClip", Uniform(0.1f)},
                        {"farClip", Uniform(1000.f)}},

                R"(
                varying vec2 vUv;

                void main() {
                    vUv = uv;
                    gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
                })",

                R"(
                #include <common>
                #include <packing>

                varying vec2 vUv;

                uniform sampler2D tColor;
                uniform sampler2D tRays;
                uniform sampler2D tDepth;
                uniform vec2 raysSize;
                uniform float nearClip;
                uniform float farClip;

                float viewDistance( vec2 at ) {
                    float d = unpackRGBAToDepth( texture2D( tDepth, at ) );
                    #if PERSPECTIVE_CAMERA == 1
                    return - perspectiveDepthToViewZ( d, nearClip, farClip );
                    #else
                    return - orthographicDepthToViewZ( d, nearClip, farClip );
                    #endif
                }

                void main() {

                    float here = viewDistance( vUv );
                    ivec2 corner = ivec2( floor( vUv * raysSize - 1.5 ) );
                    ivec2 last = ivec2( raysSize ) - 1;
                    vec4 sum = vec4( 0.0 );
                    float weight = 0.0;
                    for ( int y = 0; y < 4; y ++ ) {
                        for ( int x = 0; x < 4; x ++ ) {
                            ivec2 t = clamp( corner + ivec2( x, y ), ivec2( 0 ), last );
                            float there = viewDistance( ( vec2( t ) + 0.5 ) / raysSize );
                            float w = 1e-4 + exp( - abs( there - here ) / ( 0.15 * here + 0.1 ) );
                            sum += w * texelFetch( tRays, t, 0 );
                            weight += w;
                        }
                    }
                    vec4 rays = sum / weight;
                    vec4 color = texture2D( tColor, vUv );
                    gl_FragColor = vec4( max( color.rgb * rays.a + rays.rgb, vec3( 0.0 ) ), color.a );

                    #include <encodings_fragment>
                })"};
    }

}// namespace threepp::shaders

#endif//THREEPP_POSTPROCESSING_GODRAYSSHADER_HPP
