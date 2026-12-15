#ifndef THREEPP_POSTPROCESSING_GODRAYSSHADER_HPP
#define THREEPP_POSTPROCESSING_GODRAYSSHADER_HPP

#include "threepp/core/Shader.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"

namespace threepp::shaders {

    // The march: rgb = the light scattered toward the camera, a = what gets
    // through of the light from behind.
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
                        {"density", Uniform(0.f)},
                        {"maxDistance", Uniform(1.f)},
                        {"anisotropy", Uniform(0.f)},
                        {"baseHeight", Uniform(0.f)},
                        {"heightFalloff", Uniform(0.f)},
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
                uniform float density;
                uniform float maxDistance;
                uniform float anisotropy;
                uniform float baseHeight;
                uniform float heightFalloff;
                uniform float shadowIntensity;
                uniform int steps;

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
                    vec3 to = worldAt( unpackRGBAToDepth( texture2D( tDepth, vUv ) ) * 2.0 - 1.0 );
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

                    float ds = reach / float( steps );
                    float through = 1.0;
                    float gathered = 0.0;
                    for ( int i = 0; i < steps; i ++ ) {
                        vec3 p = from + dir * ( ( float( i ) + jitter ) * ds );
                        float sigma = density;
                        if ( heightFalloff > 0.0 ) sigma *= exp( - max( p.y - baseHeight, 0.0 ) / heightFalloff );
                        float pass = exp( - sigma * ds );
                        gathered += through * ( 1.0 - pass ) * lit( p );
                        through *= pass;
                    }

                    gl_FragColor = vec4( lightColor * ( gathered * phase ), through );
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
                    gl_FragColor = vec4( color.rgb * rays.a + rays.rgb, color.a );

                    #include <encodings_fragment>
                })"};
    }

}// namespace threepp::shaders

#endif//THREEPP_POSTPROCESSING_GODRAYSSHADER_HPP
