
#include "WaterWake.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;

namespace {

    // Value noise over (x, y, time): its value in -1..1 and its slope along x and y.
    const std::string& noiseSource() {

        static const std::string source = R"(
        float wakeHash( ivec3 p ) {
            uint h = uint( p.x ) * 0x8da6b343u ^ uint( p.y ) * 0xd8163841u ^ uint( p.z ) * 0xcb1ab31fu;
            h ^= h >> 15; h *= 0x2c1b3c6du;
            h ^= h >> 12; h *= 0x297a2d39u;
            h ^= h >> 15;
            return float( h ) * ( 1.0 / 4294967296.0 );
        }
        vec3 wakeNoised( vec3 p ) {
            ivec3 i = ivec3( floor( p ) );
            vec3 f = p - vec3( i );
            vec3 u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
            vec2 du = 30.0 * f.xy * f.xy * ( f.xy * ( f.xy - 2.0 ) + 1.0 );
            float a = mix( wakeHash( i ), wakeHash( i + ivec3( 0, 0, 1 ) ), u.z );
            float b = mix( wakeHash( i + ivec3( 1, 0, 0 ) ), wakeHash( i + ivec3( 1, 0, 1 ) ), u.z );
            float c = mix( wakeHash( i + ivec3( 0, 1, 0 ) ), wakeHash( i + ivec3( 0, 1, 1 ) ), u.z );
            float d = mix( wakeHash( i + ivec3( 1, 1, 0 ) ), wakeHash( i + ivec3( 1, 1, 1 ) ), u.z );
            float k1 = b - a, k2 = c - a, k4 = a - b - c + d;
            float v = a + k1 * u.x + k2 * u.y + k4 * u.x * u.y;
            return vec3( 2.0 * v - 1.0, 2.0 * du * vec2( k1 + k4 * u.y, k2 + k4 * u.x ) );
        }
)";
        return source;
    }

    // The patches, side by side in the target.
    constexpr auto patchSource = R"(
        uniform int side;         // texels along a patch
        uniform vec4 place[ 8 ];  // the corner's x and z, the side in metres, the size of its eddies
        uniform vec4 before[ 8 ]; // the corner's x and z at the last step, and 0 off, 1 from still water, 2 running
        uniform float dt;
        uniform float time;
)";

    // DisplacedMesh::WakeSource, five texels each.
    constexpr auto sourceSource = R"(
        uniform highp sampler2D sources;
        uniform int sourceCount;
        struct Source {
            vec2 from; vec2 to; vec2 velocity;
            float radius; float foam; float air; float churn; float calm; float push;
            vec2 axis; float owner; float taper; float draft; float flux;
        };
        Source sourceAt( int i ) {
            vec4 a = texelFetch( sources, ivec2( 0, i ), 0 );
            vec4 b = texelFetch( sources, ivec2( 1, i ), 0 );
            vec4 c = texelFetch( sources, ivec2( 2, i ), 0 );
            vec4 d = texelFetch( sources, ivec2( 3, i ), 0 );
            vec4 e = texelFetch( sources, ivec2( 4, i ), 0 );
            return Source( a.xy, a.zw, b.xy, b.z, b.w, c.x, c.y, c.z, c.w, d.xy, d.z, d.w, e.x, e.y );
        }
)";

    // How the water moves at x: its mean flow, the eddies of its turbulence (the
    // curl of a potential, so it shears and winds up what it carries and makes
    // none), and what a ship's thickness pushes aside.
    constexpr auto flowSource = R"(
        uniform highp sampler2D state;
        uniform highp sampler2D flow;
        uniform bool thick;     // whether a source has a flux
        // Texel q of patch p in the last step's images: a patch moves by whole texels.
        ivec2 lastOf( ivec2 q, int p ) {
            return q + ivec2( round( ( place[ p ].xy - before[ p ].xy ) * float( side ) / place[ p ].z ) );
        }
        vec4 texelOf( highp sampler2D map, ivec2 q, int p ) {
            return q.x < 0 || q.y < 0 || q.x >= side || q.y >= side ? vec4( 0.0 ) : texelFetch( map, q + ivec2( p * side, 0 ), 0 );
        }
        // What lies `shift` texels from texel q, between the four round it. Not
        // the sampler's read: that tells 1/256 of a texel apart, and water that
        // moves less in a step would stand still.
        vec4 readPatch( highp sampler2D map, ivec2 q, vec2 shift, int p ) {
            vec2 whole = floor( shift );
            vec2 f = shift - whole;
            ivec2 i = q + ivec2( whole );
            vec2 at = vec2( i ) + f;
            float end = float( side ) - 0.5;
            if ( at.x < - 0.5 || at.y < - 0.5 || at.x > end || at.y > end ) return vec4( 0.0 );
            ivec2 a = clamp( i, ivec2( 0 ), ivec2( side - 1 ) );
            ivec2 b = clamp( i + 1, ivec2( 0 ), ivec2( side - 1 ) );
            return mix( mix( texelOf( map, a, p ), texelOf( map, ivec2( b.x, a.y ), p ), f.x ),
                mix( texelOf( map, ivec2( a.x, b.y ), p ), texelOf( map, b, p ), f.x ), f.y );
        }
        vec2 eddies( vec2 x, float T, float eddy ) {
            if ( T <= 1e-4 ) return vec2( 0.0 );
            vec2 g1 = wakeNoised( vec3( x / eddy, 0.30 * time ) ).yz;
            vec2 turned = vec2( 0.8 * x.x + 0.6 * x.y, - 0.6 * x.x + 0.8 * x.y );
            vec2 g = wakeNoised( vec3( turned / ( 0.38 * eddy ) + 31.7, 0.75 * time + 5.0 ) ).yz;
            vec2 g2 = vec2( 0.8 * g.x - 0.6 * g.y, 0.6 * g.x + 0.8 * g.y );
            vec2 sum = 0.75 * g1 + 0.55 * g2;
            return T * vec2( sum.y, - sum.x );
        }
        vec2 roundHull( vec2 x, int p ) {
            vec2 u = vec2( 0.0 );
            if ( ! thick ) return u;
            for ( int i = 0; i < sourceCount; ++ i ) {
                Source s = sourceAt( i );
                if ( s.flux == 0.0 || int( s.owner ) != p ) continue;
                float a = length( s.axis );
                vec2 e = a > 1e-4 ? s.axis / a : vec2( 1.0, 0.0 );
                vec2 d = x - s.to;
                float t = dot( d, e );
                float across = e.x * d.y - e.y * d.x;
                float T = max( s.draft, 0.1 );
                float off = max( abs( t ) - a, 0.0 );
                float rho2 = off * off + across * across;
                float reach = a + 12.0 * T;
                if ( rho2 > reach * reach ) continue;
                float r = max( s.radius, 0.1 );
                float h = sqrt( across * across + r * r );
                float aa = max( a, 0.05 );
                float strength = s.flux / ( 2.0 * aa * T );
                float ut = strength * 0.0795774715 * log( ( ( t + aa ) * ( t + aa ) + h * h ) / ( ( t - aa ) * ( t - aa ) + h * h ) );
                float un = strength * 0.159154943 * ( atan( ( t + aa ) / h ) - atan( ( t - aa ) / h ) ) * sign( across );
                float deep = 0.636619772 * atan( T / max( sqrt( rho2 ), 1e-3 ) );
                u += deep * ( ut * e + un * vec2( - e.y, e.x ) );
            }
            return u;
        }
        // How many texels the water at x goes in a step; was is x's texel at the last one.
        vec2 movingAt( vec2 x, ivec2 was, int p ) {
            vec2 v = texelOf( flow, was, p ).xy + eddies( x, texelOf( state, was, p ).b, place[ p ].w ) + roundHull( x, p );
            return v * dt * float( side ) / place[ p ].z;
        }
)";

    // Semi-Lagrangian: what is here now came from upstream.
    constexpr auto carrySource = R"(
        uniform bool ofFlow;
        uniform float flowLife;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            gl_FragColor = vec4( 0.0 );
            if ( before[ p ].z < 1.5 ) return;
            vec2 x = place[ p ].xy + ( vec2( at.x - p * side, at.y ) + 0.5 ) * place[ p ].z / float( side );
            ivec2 was = lastOf( ivec2( at.x - p * side, at.y ), p );
            vec2 back = - movingAt( x, was, p );
            vec4 held = ofFlow ? readPatch( flow, was, back, p ) * exp( - dt / flowLife ) : readPatch( state, was, back, p );
            gl_FragColor = halfRound( held, halfRoundNoise( uvec4( uvec2( at ), floatBitsToUint( time ), ofFlow ? 1u : 0u ) ) );
        })";

    // MacCormack: carry it back again and return half of what that lost, so
    // that a filament stays one. No new maximum comes of it.
    constexpr auto correctSource = R"(
        uniform highp sampler2D carried;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            gl_FragColor = vec4( 0.0 );
            if ( before[ p ].z < 1.5 ) return;
            vec2 x = place[ p ].xy + ( vec2( at.x - p * side, at.y ) + 0.5 ) * place[ p ].z / float( side );
            ivec2 q = ivec2( at.x - p * side, at.y );
            ivec2 was = lastOf( q, p );
            vec2 way = movingAt( x, was, p );
            vec4 here = texelFetch( carried, at, 0 ) + 0.5 * ( texelOf( state, was, p ) - readPatch( carried, q, way, p ) );
            ivec2 i = was + ivec2( floor( - way ) );
            vec4 a = texelOf( state, i, p ), b = texelOf( state, i + ivec2( 1, 0 ), p );
            vec4 c = texelOf( state, i + ivec2( 0, 1 ), p ), d = texelOf( state, i + ivec2( 1, 1 ), p );
            here = clamp( here, min( min( a, b ), min( c, d ) ), max( max( a, b ), max( c, d ) ) );
            gl_FragColor = halfRound( here, halfRoundNoise( uvec4( uvec2( at ), floatBitsToUint( time ), 2u ) ) );
        })";

    // Mixing, decay, and what the producers lay down this step.
    constexpr auto settleSource = R"(
        uniform highp sampler2D state;
        uniform highp sampler2D flow;
        uniform highp sampler2D ripples;
        uniform bool ofFlow;
        uniform vec4 lives;     // of foam, air, churn and calm, s
        uniform float thinning;
        uniform float spread;
        uniform float rippleGain;
        uniform vec4 ripplePlace[ 8 ]; // the corner's x and z, the side, whether it has waves
        uniform vec4 breaking[ 8 ];    // the slopes a wake's wave breaks from and fully at, the foam and the air of it
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            gl_FragColor = vec4( 0.0 );
            if ( before[ p ].z < 0.5 ) return;
            vec2 x = place[ p ].xy + ( vec2( at.x - p * side, at.y ) + 0.5 ) * place[ p ].z / float( side );
            float texel = place[ p ].z / float( side );
            vec2 v = texelFetch( flow, at, 0 ).xy;
            vec4 s = texelFetch( state, at, 0 );

            if ( ! ofFlow ) {
                ivec2 low = ivec2( p * side, 0 );
                ivec2 high = low + ivec2( side - 1 );
                vec4 near = texelFetch( state, clamp( at + ivec2( 1, 0 ), low, high ), 0 ) + texelFetch( state, clamp( at - ivec2( 1, 0 ), low, high ), 0 )
                    + texelFetch( state, clamp( at + ivec2( 0, 1 ), low, high ), 0 ) + texelFetch( state, clamp( at - ivec2( 0, 1 ), low, high ), 0 );
                // The film on top is torn rather than mixed.
                s += min( spread * s.b * place[ p ].w * dt / ( texel * texel ), 0.2 ) * vec4( 0.15, 1.0, 1.0, 1.0 ) * ( near - 4.0 * s );
                // A thin film goes faster than a thick one: a patch dies from its edges in.
                s.r *= exp( - dt * mix( thinning, 1.0, clamp( s.r, 0.0, 1.0 ) ) / lives.x );
                s.g *= exp( - dt * mix( 2.0, 1.0, clamp( s.g, 0.0, 1.0 ) ) / lives.y );
                s.b *= exp( - dt / lives.z );
                // The calm counts down the time it has left.
                s.a = max( s.a - dt / lives.w, 0.0 );
                // A stream through still water is turbulent at about a quarter of its speed.
                s.b = max( s.b, 0.25 * length( v ) );

                if ( breaking[ p ].y > 0.0 && ripplePlace[ p ].w > 0.5 ) {
                    vec2 uv = ( x - ripplePlace[ p ].xy ) / ripplePlace[ p ].z;
                    vec2 e = min( uv, 1.0 - uv );
                    float inside = min( e.x, e.y );
                    if ( inside > 0.0 ) {
                        vec2 size = vec2( textureSize( ripples, 0 ) );
                        vec2 slope = textureLod( ripples, vec2( ( float( p ) + uv.x ) * size.y / size.x, uv.y ), 0.0 ).xy;
                        float broken = smoothstep( 0.0, 0.10, inside ) * smoothstep( breaking[ p ].x, breaking[ p ].y, length( slope ) / max( rippleGain, 1e-3 ) );
                        if ( broken > 0.0 ) {
                            float gulp = 0.5 + 0.5 * wakeNoised( vec3( x / 0.6 + 3.7, 2.1 * time ) ).x;
                            s.r = max( s.r, breaking[ p ].z * broken * smoothstep( 0.25, 0.75, gulp ) );
                            s.g = max( s.g, breaking[ p ].w * broken );
                            s.b = max( s.b, 0.15 * broken );
                        }
                    }
                }
            }

            for ( int i = 0; i < sourceCount; ++ i ) {
                Source c = sourceAt( i );
                // One that only makes waves leaves nothing here, and does not still the flow.
                if ( ( c.push != 0.0 || c.flux != 0.0 ) && c.foam <= 0.0 && c.air <= 0.0 && c.churn <= 0.0 && c.calm <= 0.0 ) continue;
                vec2 way = c.to - c.from;
                float way2 = dot( way, way );
                vec2 off = x - ( c.from + ( way2 > 1e-10 ? clamp( dot( x - c.from, way ) / way2, 0.0, 1.0 ) : 1.0 ) * way );
                float d2 = dot( off, off );
                float r2 = c.radius * c.radius;
                if ( d2 > 24.0 * r2 ) continue;
                float w = exp( - d2 / r2 );
                if ( ofFlow ) {
                    v = mix( v, c.velocity, min( w, 1.0 ) );
                    continue;
                }
                // Air is taken down in gulps and a race comes in puffs, not as a ribbon.
                float gulp = 0.5 + 0.5 * wakeNoised( vec3( x / ( 1.3 * c.radius ) + 7.1, 2.3 * time ) ).x;
                float puff = 0.5 + 0.5 * wakeNoised( vec3( x / ( 2.1 * c.radius ) - 3.3, 1.4 * time + 9.0 ) ).x;
                s.r = max( s.r, c.foam * w * smoothstep( 0.32, 0.68, gulp ) );
                s.g = max( s.g, c.air * w * mix( 0.15, 1.0, smoothstep( 0.30, 0.70, gulp ) ) );
                s.b = max( s.b, c.churn * w * mix( 0.6, 1.0, puff ) );
                // The life of a lane goes with the breadth of what made it: all of it behind 10 m.
                s.a = max( s.a, c.calm * exp( - d2 / ( 2.56 * r2 ) ) * clamp( c.radius / 5.0, 0.04, 1.0 ) );
            }

            s = ofFlow ? vec4( v, 0.0, 0.0 ) : max( s, vec4( 0.0 ) );
            gl_FragColor = halfRound( s, halfRoundNoise( uvec4( uvec2( at ), floatBitsToUint( time ), ofFlow ? 4u : 3u ) ) );
        })";

    // The waves of a patch: a small linear sea, periodic over its window, held
    // by wavenumber as a = eta + i (omega / g) phi and turned a step at a time,
    // so that a hull that moves raises, of all the waves there are, those that
    // keep up with it: the Kelvin wake of its speed.
    constexpr auto seaSource = R"(
        uniform int side;
        uniform float dt;
        uniform vec4 rippled[ 8 ];  // the corner's x and z, the side, 0 none, 1 from still water, 2 running
        const float G = 9.81;
        // A texel's wavenumber and its length; w is 0 for those that carry nothing.
        vec4 wavenumber( ivec2 id, float size ) {
            ivec2 n = id - side * ( id / ( side / 2 ) );
            vec2 k = vec2( n ) * 6.28318530718 / size;
            float l = length( k );
            return vec4( k, l, l < 1e-6 || id.x == side / 2 || id.y == side / 2 ? 0.0 : 1.0 );
        }
        vec2 polar( float angle ) { return vec2( cos( angle ), sin( angle ) ); }
        vec2 times( vec2 a, vec2 b ) { return vec2( a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x ); }
)";

    constexpr auto turnSource = R"(
        uniform highp sampler2D sea;
        uniform float fade[ 8 ];    // 1/s
        uniform float viscosity;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            vec4 w = rippled[ p ];
            vec4 k = wavenumber( ivec2( at.x - p * side, at.y ), max( w.z, 1e-3 ) );
            gl_FragColor = vec4( 0.0 );
            if ( w.w < 0.5 || k.w < 0.5 ) return;
            float omega = sqrt( G * k.z );
            vec2 a = w.w > 1.5 ? times( texelFetch( sea, at, 0 ).xy, polar( - omega * dt ) ) : vec2( 0.0 );
            vec2 dent = vec2( 0.0 );
            for ( int i = 0; i < sourceCount; ++ i ) {
                Source s = sourceAt( i );
                if ( ( s.push == 0.0 && s.flux == 0.0 ) || int( s.owner ) != p ) continue;
                // Nothing narrower than a texel and a half: the spectrum has to be gone at its end.
                float r = max( s.radius, 1.5 * w.z / float( side ) );
                float shape = exp( - 0.25 * k.z * k.z * r * r );
                float along = dot( k.xy, s.axis );
                if ( abs( along ) > 1e-3 ) shape *= sin( along ) / along;
                float taper = along * s.taper;
                if ( abs( taper ) > 1e-3 ) shape *= sin( taper ) / taper;
                float deep = k.z * s.draft;
                if ( deep > 1e-4 ) shape *= ( 1.0 - exp( - deep ) ) / deep;
                float c = s.push * shape / ( 1025.0 * G * w.z * w.z );
                float aside = s.flux != 0.0 && dt > 0.0 ? s.flux * dot( k.xy, ( s.to - s.from ) / dt ) * shape / ( G * k.z * w.z * w.z ) : 0.0;
                if ( abs( c ) < 1e-12 && abs( aside ) < 1e-12 ) continue;
                dent += c * polar( - dot( k.xy, s.to ) );
                if ( dt > 0.0 && w.w > 1.5 ) {
                    float lag = 0.5 * ( omega * dt - dot( k.xy, s.to - s.from ) );
                    float blur = abs( lag ) > 1e-3 ? sin( lag ) / lag : 1.0;
                    vec2 phase = polar( - ( 0.5 * omega * dt + dot( k.xy, 0.5 * ( s.from + s.to ) ) ) );
                    a += omega * dt * blur * ( c * vec2( phase.y, - phase.x ) + aside * phase );
                }
            }
            // What dies is the waves, not the dent a weight at rest lies in.
            a = w.w > 1.5 ? ( a + dent ) * exp( - dt * ( fade[ p ] + 2.0 * viscosity * k.z * k.z ) ) - dent : - dent;
            gl_FragColor = vec4( a, dent );
        })";

    // For the transform: slope x + i slope z, and beside it the free waves.
    constexpr auto packSource = R"(
        uniform highp sampler2D sea;
        uniform float gain;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            ivec2 id = ivec2( at.x - p * side, at.y );
            vec4 k = wavenumber( id, max( rippled[ p ].z, 1e-3 ) );
            gl_FragColor = vec4( 0.0 );
            if ( rippled[ p ].w < 0.5 || k.w < 0.5 ) return;
            vec4 a = texelFetch( sea, at, 0 );
            vec4 b = texelFetch( sea, ivec2( ( side - id.x ) % side + p * side, ( side - id.y ) % side ), 0 );
            vec2 eta = 0.5 * ( a.xy + vec2( b.x, - b.y ) ) + a.zw;
            gl_FragColor = vec4( gain * ( k.x * vec2( - eta.y, eta.x ) - k.y * eta ), a.xy + a.zw );
        })";

    // One Stockham stage of the inverse transform, along x or y.
    constexpr auto butterflySource = R"(
        uniform highp sampler2D source;
        uniform int side;
        uniform int stage;
        uniform bool vertical;
        vec2 times( vec2 a, vec2 b ) { return vec2( a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x ); }
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            ivec2 origin = ( at / side ) * side;
            ivec2 local = at - origin;
            int i = vertical ? local.y : local.x;
            int even = ( i / stage ) * ( stage / 2 ) + i % ( stage / 2 );
            ivec2 a = vertical ? ivec2( local.x, even ) : ivec2( even, local.y );
            ivec2 b = a + ( vertical ? ivec2( 0, side / 2 ) : ivec2( side / 2, 0 ) );
            vec4 x = texelFetch( source, origin + a, 0 );
            vec4 y = texelFetch( source, origin + b, 0 );
            float angle = 6.28318530718 * float( i % stage ) / float( stage );
            vec2 w = vec2( cos( angle ), sin( angle ) );
            gl_FragColor = x + vec4( times( w, y.xy ), times( w, y.zw ) );
        })";

    // The transform's texel i lies at i / side of the period, wherever the
    // window is. Laid out from the window's corner, it has no seam inside.
    constexpr auto showSource = R"(
        uniform highp sampler2D source;
        uniform vec4 corner[ 8 ];   // of the window, in texels
        uniform bool heights;
        uniform float gain;
        int wrapped( float texels ) { return int( mod( texels + 0.25, float( side ) ) ); }
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            gl_FragColor = vec4( 0.0 );
            if ( rippled[ p ].w < 0.5 ) return;
            vec4 f = texelFetch( source, ivec2( p * side + wrapped( corner[ p ].x + float( at.x - p * side ) ), wrapped( corner[ p ].y + float( at.y ) ) ), 0 );
            vec2 slope = clamp( f.xy, - 4.0, 4.0 );
            gl_FragColor = vec4( slope, dot( slope, slope ), heights ? clamp( f.z * gain, - 16.0, 16.0 ) : 0.0 );
        })";

    // The window is a whole period, so a wave that reaches its edge would come
    // in on the other side: a layer round the edge takes it up.
    constexpr auto spongeSource = R"(
        uniform highp sampler2D source;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            gl_FragColor = vec4( 0.0 );
            if ( rippled[ p ].w < 0.5 ) return;
            float n = float( side );
            vec2 u = fract( ( vec2( at.x - p * side, at.y ) * rippled[ p ].z / n - rippled[ p ].xy ) / rippled[ p ].z );
            vec2 e = min( u, 1.0 - u ) * n;
            float band = min( max( 22.0, 0.08 * n ), 0.1 * n );
            float s = 1.0 - smoothstep( 0.0, band, min( e.x, e.y ) );
            vec2 f = texelFetch( source, at, 0 ).zw * exp( - 6.0 * s * s * dt );
            gl_FragColor = vec4( f.x, - f.y, 0.0, 0.0 );
        })";

    constexpr auto backSource = R"(
        uniform highp sampler2D source;
        uniform highp sampler2D sea;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            int p = at.x / side;
            vec4 k = wavenumber( ivec2( at.x - p * side, at.y ), 1.0 );
            gl_FragColor = vec4( 0.0 );
            if ( rippled[ p ].w < 0.5 || k.w < 0.5 ) return;
            vec2 b = texelFetch( source, at, 0 ).xy / float( side * side );
            vec2 dent = texelFetch( sea, at, 0 ).zw;
            gl_FragColor = vec4( vec2( b.x, - b.y ) - dent, dent );
        })";

    // Nothing, or what an earlier, narrower texture held.
    constexpr auto copySource = R"(
        uniform highp sampler2D source;
        uniform bool held;
        void main() {
            ivec2 at = ivec2( gl_FragCoord.xy );
            gl_FragColor = held && at.x < textureSize( source, 0 ).x ? texelFetch( source, at, 0 ) : vec4( 0.0 );
        })";

    // For vessel i, an open boat: how far inside her planking a point of the water lies (m; negative outside), and how
    // high over her waterline.
    constexpr auto openSource = R"(
                uniform int hullCount;
                uniform vec4 hulls[ 32 ];       // four each, as setHulls lays them
                vec2 inBoat( int i, vec3 at ) {
                    vec4 a = hulls[ i * 4 ], b = hulls[ i * 4 + 1 ], c = hulls[ i * 4 + 2 ];
                    float flare = hulls[ i * 4 + 3 ].x;
                    vec2 d = at.xz - a.xy;
                    float x = b.y * d.x - b.x * d.y;
                    float z = b.x * d.x + b.y * d.y;
                    float roll = tan( clamp( c.x, - 1.0, 1.0 ) );
                    float over = at.y - ( b.z + tan( clamp( b.w, - 1.0, 1.0 ) ) * z + roll * x );
                    float u = min( abs( z / a.z ), 1.0 );
                    float beam = a.w * ( z >= 0.0 ? pow( 1.0 - u * u, c.z ) : 1.0 - ( 1.0 - c.y ) * u * u );
                    return vec2( min( beam + flare * over / ( 1.0 + 0.5 * max( over, 0.0 ) ) - abs( x + roll * over ), a.z - abs( z ) ), over );
                }
)";

    int powerOfTwo(uint32_t value, int low, int high) {

        int result = low;
        while (result < high && static_cast<uint32_t>(result) < value) result *= 2;
        return result;
    }

    void put(std::vector<float>& values, int i, float x, float y, float z, float w) {

        values[i * 4] = x;
        values[i * 4 + 1] = y;
        values[i * 4 + 2] = z;
        values[i * 4 + 3] = w;
    }

}// namespace

const std::string& WaterWake::vertexSource() {

    static const std::string source = std::string(openSource) + R"(
                uniform int wakeCount;
                uniform vec4 ripplePlace[ 8 ];  // the corner's x and z, the side, 0 none, 1 waves, 2 waves that touch her side
                uniform highp sampler2D wakeRipples;
                varying float openSea;

                // A rest point in a vessel's frame: to starboard, ahead, and how far outside her footprint it lies.
                vec3 inHull( int i, vec2 p ) {
                    vec4 a = hulls[ i * 4 ], b = hulls[ i * 4 + 1 ], c = hulls[ i * 4 + 2 ];
                    vec2 d = p - a.xy;
                    float x = b.y * d.x - b.x * d.y;
                    float z = b.x * d.x + b.y * d.y;
                    float u = clamp( - z / a.z, - 1.0, 1.0 );
                    float beam = a.w * ( u <= 0.0 ? pow( max( 1.0 - u * u, 0.0 ), c.z ) : 1.0 - ( 1.0 - c.y ) * u * u );
                    return vec3( x, z, max( abs( x ) - beam, abs( z ) - a.z ) );
                }

                // Draws the vertices round a vessel in toward her: the mesh alone is too coarse to part for a small one.
                vec2 gathered( vec2 p, inout float spacing ) {
                    for ( int i = 0; i < hullCount; ++ i ) {
                        vec4 e = hulls[ i * 4 + 3 ];
                        vec2 d = p - hulls[ i * 4 ].xy;
                        float s = dot( d, d ) / ( e.y * e.y );
                        if ( s >= 1.0 ) continue;
                        p = hulls[ i * 4 ].xy + d * ( e.z + ( 1.0 - e.z ) * s );
                        spacing *= e.z + 3.0 * ( 1.0 - e.z ) * s;
                    }
                    return p;
                }

                // The height of the waves the vessels have made, without those too short for the mesh: a weight's, then a
                // ship's thickness's.
                vec2 wakeHeight( vec2 p, float spacing ) {
                    vec2 height = vec2( 0.0 );
                    vec2 size = vec2( textureSize( wakeRipples, 0 ) );
                    for ( int i = 0; i < wakeCount; ++ i ) {
                        vec4 w = ripplePlace[ i ];
                        if ( w.w < 0.5 ) continue;
                        vec2 uv = ( p - w.xy ) / w.z;
                        vec2 e = min( uv, 1.0 - uv );
                        float inside = min( e.x, e.y );
                        if ( inside <= 0.0 ) continue;
                        float level = max( log2( spacing * size.y / w.z ), 0.0 );
                        vec2 at = vec2( ( float( i ) + uv.x ) * size.y / size.x, uv.y );
                        float a = level < 1.0 ? mix( splineRead( wakeRipples, at, 0 ).a, textureLod( wakeRipples, at, 1.0 ).a, level )
                                              : textureLod( wakeRipples, at, level ).a;
                        height += smoothstep( 0.0, 0.10, inside ) * a * ( w.w > 1.5 ? vec2( 0.0, 1.0 ) : vec2( 1.0, 0.0 ) );
                    }
                    return height;
                }

                // A hull presses the sea down to her own waterline and never lifts it, and the waves she makes stand round her.
                // An open boat's sea comes to her side as it is, and lies under her boards inside it.
                void meetHulls( vec2 p, float spacing, inout vec3 at ) {
                    openSea = 1.0;
                    float clear = 1.0, touch = 1.0;
                    for ( int i = 0; i < hullCount; ++ i ) {
                        vec4 a = hulls[ i * 4 ], b = hulls[ i * 4 + 1 ], c = hulls[ i * 4 + 2 ];
                        vec3 h = inHull( i, p );
                        float margin = clamp( 0.6 * a.w, 0.3, 2.0 );
                        float away = smoothstep( 0.0, margin, h.z );
                        clear *= away;
                        touch *= smoothstep( - margin, 0.0, h.z );
                        if ( hulls[ i * 4 + 3 ].x >= 0.0 ) continue;
                        float plane = b.z + tan( clamp( b.w, - 1.0, 1.0 ) ) * h.y + tan( clamp( c.x, - 1.0, 1.0 ) ) * h.x;
                        at.y = mix( min( plane, at.y ), at.y, away );
                        at.xz = mix( p, at.xz, away );
                        openSea *= away;
                    }
                    if ( wakeCount > 0 && ( clear > 0.0 || touch > 0.0 ) ) at.y += dot( vec2( clear, touch ), wakeHeight( p, spacing ) );
                    for ( int i = 0; i < hullCount; ++ i ) {
                        if ( hulls[ i * 4 + 3 ].x < 0.0 ) continue;
                        vec2 in_ = inBoat( i, at );
                        at.y -= max( in_.y + 0.12 * hulls[ i * 4 ].w, 0.0 ) * smoothstep( - 0.02, 0.08, in_.x );
                    }
                }
)";
    return source;
}

const std::string& WaterWake::fragmentSource() {

    static const std::string source = noiseSource() + openSource + R"(
                uniform int wakeCount;
                uniform vec4 wakePlace[ 8 ];    // the corner's x and z, the side, whether it is on
                uniform vec4 ripplePlace[ 8 ];
                uniform highp sampler2D wakeField;
                uniform highp sampler2D wakeRipples;
                uniform vec4 wakeLook;          // lace, albedo, how much the wind shallows a lane, time
                varying float openSea;

                // Whether a point of the water's surface lies in an open boat: on the fall to the water lowered in her.
                bool aboard( vec3 at ) {
                    for ( int i = 0; i < hullCount; ++ i ) {
                        if ( hulls[ i * 4 + 3 ].x < 0.0 ) continue;
                        vec2 in_ = inBoat( i, at );
                        if ( in_.x > 0.04 && in_.y > - 0.11 * hulls[ i * 4 ].w ) return true;
                    }
                    return false;
                }

                // Of what the field holds, what is drawn: the foam's level, which stops short of a closed sheet and
                // wears a lace for as long as there is air under it, and the share of the deep water that air hides.
                vec2 wakeDrawn( vec4 s ) {
                    return vec2( max( clamp( ( s.r - 0.05 ) / 0.35, 0.0, 0.9 ), wakeLook.x * smoothstep( 0.03, 0.30, s.g ) ),
                        1.0 - exp( - 2.5 * max( s.g, 0.0 ) ) );
                }

                // Foam, air, churn and calm at a rest point, over a footprint in metres. What is drawn of them is taken at
                // every tap, so that a wake keeps from afar the white it has close up.
                vec4 wakeAt( vec2 p, float footprint, out vec2 drawn ) {
                    vec4 all_ = vec4( 0.0 );
                    drawn = vec2( 0.0 );
                    vec2 size = vec2( textureSize( wakeField, 0 ) );
                    vec2 scale = vec2( size.y / size.x, 1.0 );
                    for ( int i = 0; i < wakeCount; ++ i ) {
                        vec4 w = wakePlace[ i ];
                        if ( w.w < 0.5 ) continue;
                        vec2 uv = ( p - w.xy ) / w.z;
                        vec2 e = min( uv, 1.0 - uv );
                        float inside = min( e.x, e.y );
                        if ( inside <= 0.0 ) continue;
                        float edge = smoothstep( 0.0, 0.06, inside );
                        float texel = w.z / size.y;
                        vec2 at = ( vec2( float( i ), 0.0 ) + uv ) * scale;
                        vec4 s = vec4( 0.0 );
                        vec2 d = vec2( 0.0 );
                        if ( footprint <= texel ) {
                            s = splineRead( wakeField, at, 0 ) * edge;
                            d = wakeDrawn( s );
                        } else {
                            int m = int( clamp( ceil( 0.5 * footprint / texel ), 1.0, 4.0 ) );
                            float apart = footprint / ( float( m ) * w.z );
                            for ( int a = 0; a < m; ++ a ) {
                                for ( int b = 0; b < m; ++ b ) {
                                    vec4 tap = edge * textureLod( wakeField, at + ( vec2( float( a ), float( b ) ) - 0.5 * float( m - 1 ) ) * apart * scale, 0.0 );
                                    s += tap;
                                    d += wakeDrawn( tap );
                                }
                            }
                            s /= float( m * m );
                            d /= float( m * m );
                        }
                        all_ = max( all_, s );
                        drawn = max( drawn, d );
                    }
                    return all_;
                }

                // The slope of the waves the vessels have made, and the variance of what the pixel is too coarse for.
                vec3 wakeSlopes( vec2 p, vec2 a, vec2 b ) {
                    vec3 sum = vec3( 0.0 );
                    vec2 size = vec2( textureSize( wakeRipples, 0 ) );
                    vec2 scale = vec2( size.y / size.x, 1.0 );
                    for ( int i = 0; i < wakeCount; ++ i ) {
                        vec4 w = ripplePlace[ i ];
                        if ( w.w < 0.5 ) continue;
                        vec2 uv = ( p - w.xy ) / w.z;
                        vec2 e = min( uv, 1.0 - uv );
                        float inside = min( e.x, e.y );
                        if ( inside <= 0.0 ) continue;
                        float edge = smoothstep( 0.0, 0.10, inside );
                        vec4 t = textureGrad( wakeRipples, ( vec2( float( i ), 0.0 ) + uv ) * scale, a * scale / w.z, b * scale / w.z );
                        sum.xy += edge * t.xy;
                        sum.z += edge * edge * max( t.z - dot( t.xy, t.xy ), 0.0 );
                    }
                    return sum;
                }

                // A slope as the eye sees it: one that leans away near the line of sight's own hides behind its crest.
                vec2 slopeSeen( vec2 slope, vec2 toEye, float cosine ) {
                    float s = dot( slope, toEye );
                    if ( s <= 0.0 ) return slope;
                    float most = 0.5 * max( cosine, 0.02 ) / sqrt( max( 1.0 - cosine * cosine, 1e-4 ) );
                    return slope - toEye * ( s * s / ( s + most ) );
                }
)";
    return source;
}

bool WaterWake::wanted(const DisplacedMesh& ocean) {

    for (uint32_t i = 0; i < DisplacedMesh::kMaxVessels; ++i) {
        if (ocean.vesselHull(i).halfLength > 0.f) return true;
    }
    return ocean.wakeField.resolution > 0 &&
           std::any_of(ocean.wakePatches.begin(), ocean.wakePatches.end(), [](const auto& patch) { return patch.size > 0.f; });
}

void WaterWake::setHulls(const DisplacedMesh& ocean, UniformMap& uniforms, const std::function<float(float, float)>& spacing) {

    int count = 0;
    std::vector<float> values(DisplacedMesh::kMaxVessels * 16);
    for (uint32_t i = 0; i < DisplacedMesh::kMaxVessels; ++i) {
        const auto& hull = ocean.vesselHull(i);
        if (!(hull.halfLength > 0.f)) continue;
        // Ten vertices to her half beam, drawn in from twice her length round her or more.
        const float apart = spacing(hull.centerX, hull.centerZ);
        const float reach = std::max(4.f * hull.halfLength, 24.f * apart);
        const float gather = std::clamp(hull.halfBeam / (10.f * apart), 0.15f, 1.f);
        put(values, count * 4, hull.centerX, hull.centerZ, hull.halfLength, hull.halfBeam);
        put(values, count * 4 + 1, hull.sinYaw, hull.cosYaw, hull.centerY, hull.pitch);
        put(values, count * 4 + 2, hull.roll, hull.sternBeam, hull.bowPower, 0.f);
        put(values, count * 4 + 3, hull.open ? std::max(hull.flare, 0.f) : -1.f, reach, gather, 0.f);
        ++count;
    }
    uniforms["hullCount"].setValue(count);
    uniforms["hulls"].setValue(std::move(values));
}

void WaterWake::createPasses() {

    const std::string patches = patchSource, sources = sourceSource, sea = seaSource;
    const std::string moving = patches + sources + noiseSource() + WaterPass::halfRoundSource + flowSource;
    copy_ = WaterPass::shader(copySource);
    carry_ = WaterPass::shader(moving + carrySource);
    correct_ = WaterPass::shader(moving + correctSource);
    settle_ = WaterPass::shader(patches + sources + noiseSource() + WaterPass::halfRoundSource + settleSource);
    turn_ = WaterPass::shader(sea + sources + turnSource);
    pack_ = WaterPass::shader(sea + packSource);
    butterfly_ = WaterPass::shader(butterflySource);
    show_ = WaterPass::shader(sea + showSource);
    sponge_ = WaterPass::shader(sea + spongeSource);
    back_ = WaterPass::shader(sea + backSource);

    sources_ = DataTexture::create<float>(4, 5, kSources);
    sources_->format = Format::RGBA;
    sources_->type = Type::Float;
}

// Makes room for `columns` patches. What the ones already there hold is kept.
void WaterWake::fit(Renderer& renderer, int columns) {

    if (columns <= columns_) return;
    columns_ = columns;

    const auto make = [&](std::shared_ptr<RenderTarget>& target, int side, const RenderTarget::Options& options) {
        const auto old = target;
        target = RenderTarget::create(static_cast<unsigned int>(side * columns), static_cast<unsigned int>(side), options);
        copy_->uniforms["held"].setValue(old != nullptr);
        copy_->uniforms["source"].setValue(old ? old->texture.get() : nullptr);
        pass_.draw(renderer, copy_, target.get());
    };

    RenderTarget::Options field;
    field.minFilter = field.magFilter = Filter::Linear;
    field.format = Format::RGBA;
    field.type = Type::HalfFloat;
    field.depthBuffer = false;
    for (auto& target : state_) make(target, resolution_, field);
    for (auto& target : flow_) make(target, resolution_, field);

    // With no waves the shaders still have something to read.
    const int side = std::max(rippleResolution_, 1);
    RenderTarget::Options spectrum;
    spectrum.minFilter = spectrum.magFilter = Filter::Nearest;
    spectrum.format = Format::RGBA;
    spectrum.type = Type::Float;
    spectrum.depthBuffer = false;
    for (auto& target : sea_) make(target, side, spectrum);
    for (auto& target : work_) make(target, side, spectrum);

    auto shown = field;
    shown.minFilter = Filter::LinearMipmapLinear;
    shown.generateMipmaps = true;
    shown.anisotropy = 8;
    make(ripples_, side, shown);
}

// The inverse transform of work_[0], which ends up there.
void WaterWake::transform(Renderer& renderer) {

    butterfly_->uniforms["side"].setValue(rippleResolution_);
    for (const bool vertical : {false, true}) {
        for (int stage = 2; stage <= rippleResolution_; stage *= 2) {
            butterfly_->uniforms["source"].setValue(work_[0]->texture.get());
            butterfly_->uniforms["stage"].setValue(stage);
            butterfly_->uniforms["vertical"].setValue(vertical);
            pass_.draw(renderer, butterfly_, work_[1].get());
            std::swap(work_[0], work_[1]);
        }
    }
}

void WaterWake::simulate(Renderer& renderer, const DisplacedMesh& ocean, float time, UniformMap& uniforms) {

    const auto& field = ocean.wakeField;
    int columns = 0;
    if (field.resolution > 0) {
        for (int i = 0; i < kPatches && i < static_cast<int>(field.patches); ++i) {
            if (ocean.wakePatches[i].size > 0.f) columns = i + 1;
        }
    }
    uniforms["wakeCount"].setValue(columns);
    for (int i = columns; i < kPatches; ++i) patches_[i] = {};
    if (columns == 0) return;

    // The same instant changes nothing; one before the last starts over
    // without time passing.
    const float since = time - time_;
    const bool restart = !running_ || since < 0.f;
    if (!restart && since == 0.f) {
        bind(uniforms);
        return;
    }
    const float dt = restart ? 0.f : std::min(since, 0.25f);
    running_ = true;
    time_ = time;

    if (!copy_) {
        createPasses();
        // Latched, as on Vulkan.
        resolution_ = powerOfTwo(field.resolution, 64, 2048);
        rippleResolution_ = field.rippleResolution > 0 ? powerOfTwo(field.rippleResolution, 64, 1024) : 0;
    }
    WaterPass::run(renderer, [&] { fit(renderer, columns); });

    const float clock = std::fmod(time, 4096.f);
    // The wind grows the short waves back: it shortens a lane and makes it shallower.
    const float wind = std::max(ocean.params.windSpeed, 0.f);
    const float laneLife = std::max(field.laneLife / (1.f + wind * wind / 25.f), 1e-3f);

    constexpr int kVectors = kPatches * 4;
    std::vector<float> place(kVectors), before(kVectors), rippled(kVectors), breaking(kVectors), corner(kVectors), fade(kPatches);
    wakePlace_.assign(kVectors, 0.f);
    for (int i = 0; i < columns; ++i) {
        const auto& from = ocean.wakePatches[i];
        auto& patch = patches_[i];
        if (!(from.size > 0.f)) {
            patch = {};
            continue;
        }
        const float texel = from.size / static_cast<float>(resolution_);
        const float x = std::floor((from.centerX - 0.5f * from.size) / texel) * texel;
        const float z = std::floor((from.centerZ - 0.5f * from.size) / texel) * texel;
        const bool held = patch.size == from.size;
        const float eddy = std::max(from.eddy > 0.f ? from.eddy : std::max(field.eddyTexels, 3.f) * texel, 3.f * texel);
        put(place, i, x, z, from.size, eddy);
        put(before, i, held ? patch.x : x, held ? patch.z : z, held ? 2.f : 1.f, 0.f);
        put(wakePlace_, i, x, z, from.size, 1.f);
        patch.size = from.size;
        patch.x = x;
        patch.z = z;
        const bool own = from.rippleSize > 0.f;
        const float side = own ? from.rippleSize : from.size;
        if (patch.rippleSize != side) patch.rippling = false;// another period is another sea
        patch.rippleSize = side;
        put(rippled, i, own ? from.rippleCenterX - 0.5f * side : x, own ? from.rippleCenterZ - 0.5f * side : z, side, 0.f);
    }

    // The sources, each that makes waves given to one patch that holds it.
    auto& texels = sources_->image().data<float>();
    std::array<bool, kPatches> pushed{};
    std::array<float, kPatches> fastest{};
    bool thick = false;
    int count = 0;
    for (auto s : ocean.wakeSources) {
        if (count == kSources) break;
        int owner = -1;
        if (s.push != 0.f || s.flux != 0.f) {
            const auto holds = [&](int i) {
                if (i >= columns || !(patches_[i].size > 0.f)) return false;
                const float u = (s.x1 - rippled[i * 4]) / rippled[i * 4 + 2], v = (s.z1 - rippled[i * 4 + 1]) / rippled[i * 4 + 2];
                return u >= 0.f && u <= 1.f && v >= 0.f && v <= 1.f;
            };
            if (s.patch >= 0) {
                if (holds(s.patch)) owner = s.patch;
            } else {
                for (int i = 0; i < columns && owner < 0; ++i) {
                    if (holds(i)) owner = i;
                }
            }
            if (owner < 0 || rippleResolution_ == 0) s.push = s.flux = 0.f;
        }
        const std::array<float, 20> values{
                s.x0, s.z0, s.x1, s.z1,
                s.vx, s.vz, s.radius, s.foam,
                s.aeration, s.turbulence, s.lane, s.push,
                s.ax, s.az, static_cast<float>(owner), s.taper,
                s.draft, s.flux, 0.f, 0.f};
        // One that is not a number would be laid over the whole patch, and stay.
        if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) continue;
        std::copy(values.begin(), values.end(), texels.begin() + count * 20);
        ++count;
        if (s.push != 0.f || s.flux != 0.f) {
            pushed[owner] = true;
            if (s.flux != 0.f) thick = patches_[owner].touching = true;
            if (dt > 0.f) fastest[owner] = std::max(fastest[owner], std::hypot(s.x1 - s.x0, s.z1 - s.z0) / dt);
        }
    }
    sources_->needsUpdate();

    bool rippling = false;
    for (int i = 0; i < columns && rippleResolution_ > 0; ++i) {
        auto& patch = patches_[i];
        if (!(patch.size > 0.f)) continue;
        const float slowest = 1.f / std::max(field.rippleLife, 0.1f);
        // With nothing to take the waves up at the window's edge, they have to
        // be gone before they come round.
        patch.speed = std::max(fastest[i], patch.speed * std::exp(-dt / 10.f));
        fade[i] = field.rippleHeights ? slowest : std::max(slowest, 1.5f * patch.speed / patch.rippleSize);
        patch.quiet = pushed[i] ? 0.f : patch.quiet + dt;
        const bool on = pushed[i] || (patch.rippling && patch.quiet * fade[i] < 7.f);
        rippled[i * 4 + 3] = !on ? 0.f : (patch.rippling ? 2.f : 1.f);
        patch.rippling = on;
        patch.touching = patch.touching && on;
        rippling = rippling || on;
        const float texel = patch.rippleSize / static_cast<float>(rippleResolution_);
        put(corner, i, std::floor(rippled[i * 4] / texel + 0.5f), std::floor(rippled[i * 4 + 1] / texel + 0.5f), 0.f, 0.f);
        if (field.rippleBreaking) {
            put(breaking, i, field.rippleBreakSlope[0], std::max(field.rippleBreakSlope[1], field.rippleBreakSlope[0] + 1e-3f),
                field.rippleBreakFoam, field.rippleBreakAir);
        }
    }

    WaterPass::run(renderer, [&] {
        for (const auto& material : {carry_, correct_, settle_}) {
            auto& u = material->uniforms;
            u["side"].setValue(resolution_);
            u["place"].setValue(place);
            u["before"].setValue(before);
            u["dt"].setValue(dt);
            u["time"].setValue(clock);
            u["sources"].setValue(static_cast<Texture*>(sources_.get()));
            u["sourceCount"].setValue(count);
            u["thick"].setValue(thick);
        }

        auto& carry = carry_->uniforms;
        carry["state"].setValue(state_[0]->texture.get());
        carry["flow"].setValue(flow_[0]->texture.get());
        carry["flowLife"].setValue(std::max(field.velocityLife, 1e-3f));
        carry["ofFlow"].setValue(false);
        pass_.draw(renderer, carry_, state_[1].get());
        carry["ofFlow"].setValue(true);
        pass_.draw(renderer, carry_, flow_[1].get());

        auto& correct = correct_->uniforms;
        correct["state"].setValue(state_[0]->texture.get());
        correct["flow"].setValue(flow_[0]->texture.get());
        correct["carried"].setValue(state_[1]->texture.get());
        pass_.draw(renderer, correct_, state_[2].get());

        auto& settle = settle_->uniforms;
        settle["state"].setValue(state_[2]->texture.get());
        settle["flow"].setValue(flow_[1]->texture.get());
        settle["ripples"].setValue(ripples_->texture.get());
        settle["ripplePlace"].setValue(ripplePlace_);
        settle["lives"].setValue(Vector4(std::max(field.foamLife, 1e-3f), std::max(field.aerationLife, 1e-3f),
                                         std::max(field.turbulenceLife, 1e-3f), laneLife));
        settle["thinning"].setValue(std::max(field.foamThinning, 1.f));
        settle["spread"].setValue(std::max(field.spread, 0.f));
        settle["rippleGain"].setValue(field.rippleGain);
        settle["breaking"].setValue(breaking);
        settle["ofFlow"].setValue(false);
        pass_.draw(renderer, settle_, state_[0].get());
        settle["ofFlow"].setValue(true);
        pass_.draw(renderer, settle_, flow_[0].get());

        if (!rippling) return;

        for (const auto& material : {turn_, pack_, show_, sponge_, back_}) {
            auto& u = material->uniforms;
            u["side"].setValue(rippleResolution_);
            u["rippled"].setValue(rippled);
            u["dt"].setValue(dt);
            u["gain"].setValue(field.rippleGain);
        }
        auto& turn = turn_->uniforms;
        turn["sources"].setValue(static_cast<Texture*>(sources_.get()));
        turn["sourceCount"].setValue(count);
        turn["sea"].setValue(sea_[0]->texture.get());
        turn["fade"].setValue(fade);
        turn["viscosity"].setValue(std::max(field.rippleViscosity, 0.f));
        pass_.draw(renderer, turn_, sea_[1].get());
        std::swap(sea_[0], sea_[1]);

        pack_->uniforms["sea"].setValue(sea_[0]->texture.get());
        pass_.draw(renderer, pack_, work_[0].get());
        transform(renderer);

        show_->uniforms["source"].setValue(work_[0]->texture.get());
        show_->uniforms["corner"].setValue(corner);
        show_->uniforms["heights"].setValue(field.rippleHeights);
        pass_.draw(renderer, show_, ripples_.get());

        if (!field.rippleHeights) return;
        sponge_->uniforms["source"].setValue(work_[0]->texture.get());
        pass_.draw(renderer, sponge_, work_[1].get());
        std::swap(work_[0], work_[1]);
        transform(renderer);
        back_->uniforms["source"].setValue(work_[0]->texture.get());
        back_->uniforms["sea"].setValue(sea_[0]->texture.get());
        pass_.draw(renderer, back_, sea_[1].get());
        std::swap(sea_[0], sea_[1]);
    });

    // Where the laid-out waves lie: a texel's value is its corner's, not its middle's.
    for (int i = 0; i < kPatches; ++i) {
        const auto& patch = patches_[i];
        if (!(patch.rippling && patch.size > 0.f)) {
            put(ripplePlace_, i, 0.f, 0.f, 1.f, 0.f);
            continue;
        }
        const float texel = patch.rippleSize / static_cast<float>(rippleResolution_);
        put(ripplePlace_, i, (corner[i * 4] - 0.5f) * texel, (corner[i * 4 + 1] - 0.5f) * texel, patch.rippleSize, patch.touching ? 2.f : 1.f);
    }
    look_.set(std::clamp(field.lace, 0.f, 0.9f), std::max(field.albedo, 0.f), 1.f + wind * wind / 64.f, clock);
    bind(uniforms);
}

void WaterWake::bind(UniformMap& uniforms) const {

    uniforms["wakePlace"].setValue(wakePlace_);
    uniforms["ripplePlace"].setValue(ripplePlace_);
    uniforms["wakeField"].setValue(state_[0]->texture.get());
    uniforms["wakeRipples"].setValue(ripples_->texture.get());
    uniforms["wakeLook"].setValue(look_);
}
