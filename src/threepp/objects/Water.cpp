
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "threepp/objects/Water.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/core/Shader.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/renderers/shaders/UniformsLib.hpp"
#include "threepp/renderers/shaders/UniformsUtil.hpp"
#include "threepp/utils/ScopeExit.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include "WaterFoam.hpp"
#include "WaterWake.hpp"
#include "WaterWaves.hpp"

using namespace threepp;

namespace {

    // seaGeometry: vertices round a ring, the closest rings (m), and the rings' spacing as a share of their radius.
    constexpr unsigned int kSeaSegments = 384;
    constexpr float kSeaFinest = 0.4f;
    constexpr float kSeaStep = math::TWO_PI / kSeaSegments;

    // How much wider than the view the mirror's is.
    constexpr float kMirrorMargin = 1.3f;

    // The mean length of the edges at each vertex: how short a wave the mesh can
    // carry there.
    void addVertexSpacing(BufferGeometry& geometry) {

        if (geometry.hasAttribute("waveSpacing")) return;
        const auto position = geometry.getAttribute<float>("position");
        if (!position) return;

        const auto index = geometry.getIndex();
        const auto vertices = static_cast<size_t>(position->count());
        const auto corners = index ? static_cast<size_t>(index->count()) : vertices;

        std::vector<float> spacing(vertices, 0.f), edges(vertices, 0.f);
        Vector3 a, b;
        for (size_t face = 0; face + 2 < corners; face += 3) {
            for (size_t edge = 0; edge < 3; ++edge) {
                const size_t i = face + edge, j = face + (edge + 1) % 3;
                const size_t from = index ? index->getX(i) : i;
                const size_t to = index ? index->getX(j) : j;
                position->setFromBufferAttribute(a, from);
                position->setFromBufferAttribute(b, to);
                const float length = a.distanceTo(b);
                for (const size_t v : {from, to}) {
                    spacing[v] += length;
                    edges[v] += 1.f;
                }
            }
        }
        for (size_t v = 0; v < vertices; ++v) spacing[v] /= std::max(edges[v], 1.f);

        geometry.setAttribute("waveSpacing", FloatBufferAttribute::create(std::move(spacing), 1));
    }

    Shader waterShader() {

        auto& uniformsLib = shaders::UniformsLib::instance();

        static Shader waterShader{

                shaders::mergeUniforms({uniformsLib.fog, uniformsLib.lights,
                                        UniformMap{
                                                {"displacementMap0", Uniform()},
                                                {"displacementMap1", Uniform()},
                                                {"displacementMap2", Uniform()},
                                                {"derivativeMap0", Uniform()},
                                                {"derivativeMap1", Uniform()},
                                                {"derivativeMap2", Uniform()},
                                                {"waveTiles", Uniform(Vector3(250.f, 37.f, 5.5f))},
                                                {"windSpeed", Uniform(6.f)},
                                                {"windDirection", Uniform(0.f)},
                                                {"choppiness", Uniform(0.8f)},
                                                // The rest of WaterWaves::Sea, which only an Ocean's stand-in sets.
                                                {"fetch", Uniform(0.f)},
                                                {"swellHeight", Uniform(0.f)},
                                                {"swellPeriod", Uniform(12.f)},
                                                {"swellDirection", Uniform(0.f)},
                                                {"swellSpread", Uniform(50.f)},
                                                {"waveScale", Uniform(1.f)},
                                                {"longestWave", Uniform(0.f)},
                                                {"lightAir", Uniform(0.f)},
                                                // Half the water's x and z in the frame boundsInverse leads
                                                // into; zero or less is water without an edge.
                                                {"boundsHalf", Uniform(Vector2(0.f, 0.f))},
                                                {"boundsInverse", Uniform(Matrix4())},
                                                // Per channel, how fast light dies in the water over "visibility".
                                                {"absorption", Uniform(Vector3(2.4f, 0.9f, 0.7f))},
                                                // How much of the deep colour is lost looking straight down.
                                                {"bodyFade", Uniform(0.f)},
                                                // How much of the whitecaps is drawn (Options::foam).
                                                {"foam", Uniform(1.f)},
                                                {"foamLevels", Uniform()},
                                                {"foamPhoto", Uniform()},
                                                {"foamExtent", Uniform(0.f)},
                                                {"foamPlume", Uniform(0.f)},
                                                // The light the sky sheds on the foam, as radiance: a share
                                                // of the sun's, until something that knows the sky says.
                                                {"airLight", Uniform(Color(0, 0, 0))},
                                                {"airOfSun", Uniform(0.35f)},
                                                {"airMap", Uniform()},
                                                {"airToMap", Uniform(Matrix3())},
                                                {"airIntensity", Uniform(1.f)},
                                                {"mirrorSampler", Uniform()},
                                                {"mirrorDepth", Uniform()},
                                                {"mirrorProjectionInverse", Uniform(Matrix4())},
                                                {"refractionSampler", Uniform()},
                                                {"refractionDepth", Uniform()},
                                                {"refractionProjection", Uniform(Matrix4())},
                                                {"refractionProjectionInverse", Uniform(Matrix4())},
                                                {"visibility", Uniform(6.f)},
                                                {"alpha", Uniform(1.f)},
                                                {"time", Uniform(0.f)},
                                                {"distortionScale", Uniform(3.7f)},
                                                {"textureMatrix", Uniform(Matrix4())},
                                                {"sunColor", Uniform(Color{0x7F7F7F})},
                                                {"sunDirection", Uniform(Vector3{0.70707f, 0.70707f, 0})},
                                                {"eye", Uniform(Vector3())},
                                                {"waterColor", Uniform(Color{0x555555})},
                                        }}),

                R"(
                attribute float waveSpacing;
                uniform highp sampler2D displacementMap0;
                uniform highp sampler2D displacementMap1;
                uniform highp sampler2D displacementMap2;
                uniform vec3 waveTiles;
                uniform vec3 sunColor;
                uniform vec3 airLight;
                uniform float airOfSun;
                varying vec4 worldPosition;
                varying vec2 restPosition;
                varying vec4 clipPosition;
                varying vec3 surfaceViewPosition;
                varying vec3 skyLight;
                #include <common>
                #ifdef AIR_MAP
                    #include <cube_uv_reflection_fragment>
                    uniform sampler2D airMap;
                    uniform mat3 airToMap;
                    uniform float airIntensity;
                #endif
                #include <fog_pars_vertex>
                #include <shadowmap_pars_vertex>
                #include <logdepthbuf_pars_vertex>
)" + std::string(WaterFoam::splineSource) + R"(
                #ifdef VESSELS
)" + WaterWake::vertexSource() + R"(
                #endif

                // One grid's displacement, from the mip whose texel is as wide as
                // the vertices are apart: the mesh is only given waves it can draw.
                vec3 displacementFrom( highp sampler2D map, float tile, float spacing ) {
                    float level = log2( max( spacing * 256.0 / tile, 1.0 ) );
                    return textureLod( map, restPosition / tile + 0.5 / 256.0, level ).xyz;
                }

                void main() {
                    worldPosition = modelMatrix * vec4( position, 1.0 );
                    // No spacing (a geometry put on the water later) draws it flat.
                    float spacing = waveSpacing > 0.0 ? waveSpacing * length( modelMatrix[ 0 ].xyz ) : 1e9;
                    #ifdef VESSELS
                        worldPosition.xz = gathered( worldPosition.xz, spacing );
                    #endif
                    restPosition = worldPosition.xz;
                    worldPosition.xyz += displacementFrom( displacementMap0, waveTiles.x, spacing )
                        + displacementFrom( displacementMap1, waveTiles.y, spacing )
                        + displacementFrom( displacementMap2, waveTiles.z, spacing );
                    #ifdef VESSELS
                        vec3 surface = worldPosition.xyz;
                        meetHulls( restPosition, spacing, surface );
                        worldPosition.xyz = surface;
                    #endif
                    vec4 mvPosition = viewMatrix * worldPosition;
                    surfaceViewPosition = mvPosition.xyz;
                    gl_Position = projectionMatrix * mvPosition;
                    clipPosition = gl_Position;
                    skyLight = airLight + airOfSun * sunColor;
                    #ifdef AIR_MAP
                        skyLight += textureCubeUV( airMap, airToMap * vec3( 0.0, 1.0, 0.0 ), 1.0 ).rgb * airIntensity;
                    #endif
                    #include <beginnormal_vertex>
                    #include <defaultnormal_vertex>
                    #include <logdepthbuf_vertex>
                    #include <fog_vertex>
                    #include <shadowmap_vertex>
                })",

                R"(
                uniform sampler2D mirrorSampler;
                uniform highp sampler2D mirrorDepth;
                uniform mat4 mirrorProjectionInverse;
                uniform sampler2D refractionSampler;
                uniform highp sampler2D refractionDepth;
                uniform mat4 refractionProjection;
                uniform mat4 refractionProjectionInverse;
                uniform mat4 textureMatrix;
                uniform float visibility;
                uniform vec3 absorption;
                uniform float bodyFade;
                uniform vec2 boundsHalf;
                uniform mat4 boundsInverse;
                uniform float alpha;
                uniform float distortionScale;
                uniform highp sampler2D displacementMap0;
                uniform highp sampler2D displacementMap1;
                uniform highp sampler2D displacementMap2;
                uniform highp sampler2D derivativeMap0;
                uniform highp sampler2D derivativeMap1;
                uniform highp sampler2D derivativeMap2;
                uniform vec3 waveTiles;
                uniform float windSpeed;
                uniform vec3 sunColor;
                uniform vec3 sunDirection;
                uniform vec3 eye;
                uniform vec3 waterColor;
                uniform float windDirection;
                uniform highp sampler2D foamLevels;
                uniform sampler2D foamPhoto;
                uniform float foamExtent;
                uniform float foamPlume;
                varying vec4 worldPosition;
                varying vec2 restPosition;
                varying vec4 clipPosition;
                varying vec3 surfaceViewPosition;
                varying vec3 skyLight;
                #include <common>
                #include <packing>
                #include <bsdfs>
                #include <fog_pars_fragment>
                #include <logdepthbuf_pars_fragment>
                #include <lights_pars_begin>
                #include <shadowmap_pars_fragment>
                #include <shadowmask_pars_fragment>

                // What one of the two passes saw at uv, in its camera's view space.
                vec3 viewPositionAt( highp sampler2D depthMap, mat4 projectionInverse, vec2 uv ) {
                    float depth = texture2D( depthMap, uv ).x;
                    vec4 p = projectionInverse * vec4( vec3( uv, depth ) * 2.0 - 1.0, 1.0 );
                    return p.xyz / p.w;
                }

                // Where the mirror's camera sees a point, in its picture, and how far
                // ahead of it.
                vec3 inMirror( vec4 p ) {
                    vec4 seen = textureMatrix * p;
                    return vec3( seen.xy / seen.w, seen.w );
                }

                // (the sky, which is no nearer than anything, has the depth of the far plane)
                float mirrorDistance( vec2 uv ) {
                    return texture2D( mirrorDepth, uv ).x >= 1.0 ? 1e30 : - viewPositionAt( mirrorDepth, mirrorProjectionInverse, uv ).z;
                }

                // Where in the mirror's picture the ray from this point of the water
                // along r ends: at the first thing it passes behind there, or at the
                // sky. What only stands before the ray in that picture is not in the
                // ray's way, and does not show.
                vec2 mirrorWhere( vec3 r, float viewDistance ) {

                    vec3 level = inMirror( worldPosition );
                    vec3 away = inMirror( vec4( r, 0.0 ) );
                    // A parallel view, or a ray back past the mirror's camera.
                    if ( mirrorProjectionInverse[ 2 ][ 3 ] == 0.0 || away.z <= 0.0 ) return level.xy;

                    vec2 open = level.xy;
                    // Water beyond a hull is hidden from the mirror's camera, and its ray
                    // until it has risen over her.
                    bool clear = mirrorDistance( level.xy ) >= 0.98 * level.z;
                    float last = 0.0;
                    float far = max( 0.02 * viewDistance, 0.05 );
                    for ( int i = 0; i < 10; ++ i ) {
                        vec3 at = inMirror( vec4( worldPosition.xyz + r * far, 1.0 ) );
                        if ( at.z <= 0.0 || any( lessThan( at.xy, vec2( 0.0 ) ) ) || any( greaterThan( at.xy, vec2( 1.0 ) ) ) ) break;
                        if ( mirrorDistance( at.xy ) >= at.z ) {
                            open = at.xy;
                            clear = true;
                        } else if ( clear ) {
                            float near = last, beyond = far;
                            for ( int k = 0; k < 5; ++ k ) {
                                float middle = 0.5 * ( near + beyond );
                                at = inMirror( vec4( worldPosition.xyz + r * middle, 1.0 ) );
                                if ( mirrorDistance( at.xy ) < at.z ) beyond = middle;
                                else near = middle;
                            }
                            at = inMirror( vec4( worldPosition.xyz + r * beyond, 1.0 ) );
                            if ( at.z - mirrorDistance( at.xy ) < 0.25 * beyond + 0.01 * viewDistance + 0.1 ) return at.xy;
                        }
                        last = far;
                        far *= 1.75;
                    }
                    // Nothing in its way: the sky, or what stands far off in front of it.
                    // Where something near covers that, the sky over it has to do.
                    float reach = level.z + last;
                    if ( mirrorDistance( clamp( away.xy, 0.0, 1.0 ) ) > reach ) return away.xy;
                    if ( clear ) return open;
                    for ( int i = 1; i <= 6; ++ i ) {
                        vec2 over = clamp( inMirror( vec4( normalize( r + vec3( 0.0, 0.08 * float( i * i ), 0.0 ) ), 0.0 ) ).xy, 0.0, 1.0 );
                        if ( mirrorDistance( over ) > reach ) return over;
                    }
                    return away.xy;
                }

                // One mirror sample: not of something nearer than this point of the
                // water, which cannot show in it. The sun comes from the glint; its
                // disk here would only add fireflies.
                vec3 mirrorSample( vec2 uv, vec2 middle, float nearest ) {
                    return min( texture2D( mirrorSampler, mirrorDistance( uv ) < nearest ? middle : uv ).rgb, vec3( 6.0 ) );
                }

                vec3 sceneViewPosition( vec2 uv ) {
                    return viewPositionAt( refractionDepth, refractionProjectionInverse, uv );
                }

                // How far a point in view space lies under the water surface.
                float depthUnderSurface( vec3 viewPoint ) {
                    return worldPosition.y - ( cameraPosition.y + dot( viewMatrix[ 1 ].xyz, viewPoint ) );
                }

                // Adds one grid's slopes and squeeze, and the slope variance its
                // mip has averaged away under this pixel (LEAN mapping).
                void addWaves( highp sampler2D derivatives, highp sampler2D displacement, float tile,
                               inout vec4 field, inout float variance ) {
                    vec2 uv = restPosition / tile + 0.5 / 256.0;
                    vec4 here = texture2D( derivatives, uv );
                    field += here;
                    variance += max( texture2D( displacement, uv ).a - dot( here.xy, here.xy ), 0.0 );
                }

)" + std::string(WaterFoam::coverSource) + WaterFoam::splineSource + R"(
                #ifdef VESSELS
)" + WaterWake::fragmentSource() + R"(
                #endif

                // Metres across one tile of each placement of the foam's photo.
                const float TILE_A = 6.0;
                const float TILE_B = 8.3;
                const float TILE_C = 24.0;
                const float TILE_D = 1.1;

                // What is drawn of the foam under a pixel: how much of the water it
                // hides, how white it is, how milky the water under it is, and how
                // its lumps lean.
                struct Foam { float cover; float white; float plume; vec2 lean; };

                vec2 turned( float c, float s, vec2 v ) { return vec2( c * v.x - s * v.y, s * v.x + c * v.y ); }

                // The photo at p over the footprint a, b: its fine pattern, one of two
                // placements by pick (the mean of two foams is neither), and the same
                // photo much larger.
                vec2 photoAt( vec2 p, vec2 a, vec2 b, float pick ) {
                    const vec2 B = vec2( 0.6216100, 0.7833269 );
                    const vec2 C = vec2( 0.8253356, 0.5646425 );
                    float nA = textureGrad( foamPhoto, p / TILE_A, a / TILE_A, b / TILE_A ).r;
                    float nB = textureGrad( foamPhoto, ( turned( B.x, B.y, p ) + vec2( 3.1, - 1.7 ) ) / TILE_B,
                        turned( B.x, B.y, a ) / TILE_B, turned( B.x, B.y, b ) / TILE_B ).r;
                    float nC = textureGrad( foamPhoto, turned( C.x, C.y, p ) / TILE_C + vec2( 0.31, 0.77 ),
                        turned( C.x, C.y, a ) / TILE_C, turned( C.x, C.y, b ) / TILE_C ).r;
                    return vec2( mix( nA, nB, pick ), nC );
                }

                // The contrast a footprint, across x along, leaves in the photo laid at tile metres.
                float photoKept( float tile, vec2 footprint ) {
                    vec3 sizes = vec3( 1.0 / 8.0, 1.0 / 20.0, 1.0 / 50.0 ) * tile;
                    vec3 x = footprint.x / sizes, y = footprint.y / sizes;
                    return dot( vec3( 0.4, 0.35, 0.25 ), inversesqrt( 1.0 + x * x ) * inversesqrt( 1.0 + y * y ) );
                }

                // Two evenly spread values mixed, spread evenly again.
                float evenMix( float a, float b, float w ) {
                    float x = mix( a, b, w );
                    float lo = min( w, 1.0 - w );
                    float hi = 1.0 - lo;
                    if ( lo < 1e-3 ) return x;
                    if ( x < lo ) return x * x / ( 2.0 * lo * hi );
                    if ( x > hi ) return 1.0 - ( 1.0 - x ) * ( 1.0 - x ) / ( 2.0 * lo * hi );
                    return ( x - 0.5 * lo ) / hi;
                }

                // The foam at the rest position q, whose change over a pixel is a, b: the
                // sea's whitecaps, and a wash of level wash that vessels have left.
                // The foam's opacity is a curved function of its thickness and of the
                // photo, so it is the opacity that is averaged over the pixel: the same
                // foam from every distance.
                Foam foamAt( vec2 q, vec2 a, vec2 b, float wash ) {

                    Foam foam = Foam( 0.0, 0.85, 0.0, vec2( 0.0 ) );
                    float level = foamExtent > 0.0 ? foamLevel( textureGrad( foamLevels, q / foamExtent, a / foamExtent, b / foamExtent ).g ) : 0.0;
                    vec2 footprint = vec2( min( length( a ), length( b ) ), max( length( a ), length( b ) ) );

                    // Drawn out along the wind, as the breaker that ran over it left it.
                    const float DRAWN_OUT = 1.8;
                    vec2 wind = vec2( cos( windDirection ), sin( windDirection ) );
                    mat2 toWind = mat2( wind.x / DRAWN_OUT, - wind.y, wind.y / DRAWN_OUT, wind.x );
                    float pick = smoothstep( - 0.3, 0.3, sin( dot( q, vec2( 0.17, 0.09 ) ) + 1.7 * sin( dot( q, vec2( - 0.07, 0.12 ) ) ) ) );
                    float masses = 0.5;
                    const float W = 0.55;

                    // Near the camera the same photo once more, at the size of its bubbles.
                    const vec2 D = vec2( 0.2674988, 0.9635582 );
                    float nearKept = photoKept( TILE_D, footprint );
                    float nearShare = 0.38 * smoothstep( 0.55, 0.9, nearKept );
                    float nearFoam = 0.5;
                    vec2 nearLean = vec2( 0.0 );
                    if ( nearShare > 0.0 && max( level, wash ) > 1.0 / 512.0 ) {
                        vec2 p = turned( D.x, D.y, q ) / TILE_D + vec2( 0.19, 0.53 );
                        vec2 pa = turned( D.x, D.y, a ) / TILE_D, pb = turned( D.x, D.y, b ) / TILE_D;
                        const float e = 0.012;
                        nearFoam = textureGrad( foamPhoto, p, pa, pb ).r;
                        nearLean.x = textureGrad( foamPhoto, p + turned( D.x, D.y, vec2( e, 0.0 ) ) / TILE_D, pa, pb ).r - nearFoam;
                        nearLean.y = textureGrad( foamPhoto, p + turned( D.x, D.y, vec2( 0.0, e ) ) / TILE_D, pa, pb ).r - nearFoam;
                    }

                    if ( level > 1.0 / 512.0 ) {

                        vec2 n = photoAt( toWind * q, toWind * a, toWind * b, pick );
                        masses = n.y;
                        float value = evenMix( evenMix( n.x, n.y, W ), nearFoam, nearShare );

                        // The span of photo values under the pixel, never less than a thin edge.
                        float fine = ( 1.0 - W ) * photoKept( mix( TILE_A, TILE_B, pick ) * sqrt( DRAWN_OUT ), footprint );
                        float coarse = W * photoKept( TILE_C * sqrt( DRAWN_OUT ), footprint );
                        float kept = sqrt( ( fine * fine + coarse * coarse ) / ( W * W + ( 1.0 - W ) * ( 1.0 - W ) ) );
                        kept = length( vec2( ( 1.0 - nearShare ) * kept, nearShare * nearKept ) ) / length( vec2( 1.0 - nearShare, nearShare ) );
                        float span = clamp( 1.0 - kept, 0.06, 1.0 );
                        float middle = clamp( value, 0.5 * span, 1.0 - 0.5 * span ) - 1.0 + level;
                        foam.cover = ( foamLayerInt( middle + 0.5 * span ) - foamLayerInt( middle - 0.5 * span ) ) / span;

                        // A heap of bubbles, not a coat of paint: it leans with its lumps.
                        float lumps = 0.45 * foam.cover * ( 1.0 - span );
                        if ( lumps > 0.02 ) {
                            const float e = 0.2;
                            vec2 pa = toWind * a / TILE_A, pb = toWind * b / TILE_A;
                            float here = textureGrad( foamPhoto, toWind * q / TILE_A, pa, pb ).r;
                            foam.lean = lumps * vec2( textureGrad( foamPhoto, toWind * ( q + vec2( e, 0.0 ) ) / TILE_A, pa, pb ).r - here,
                                textureGrad( foamPhoto, toWind * ( q + vec2( 0.0, e ) ) / TILE_A, pa, pb ).r - here );
                        }
                    }

                    // A wash has foam of every thickness: white where the air comes up,
                    // and round that a veil thin enough to see the water through.
                    if ( wash > 1.0 / 512.0 ) {

                        vec2 n = photoAt( q, a, b, pick );
                        float spreadBack = inversesqrt( W * W + ( 1.0 - W ) * ( 1.0 - W ) );
                        float value = 0.5 + mix( ( mix( n.x, n.y, W ) - 0.5 ) * spreadBack, nearFoam - 0.5, nearShare ) / length( vec2( 1.0 - nearShare, nearShare ) );
                        float fine = ( 1.0 - W ) * photoKept( mix( TILE_A, TILE_B, pick ), footprint );
                        float coarse = W * photoKept( TILE_C, footprint );
                        float span = 1.0 - sqrt( fine * fine + coarse * coarse ) * spreadBack;
                        float cover = 0.0, white = 0.0;
                        for ( int i = 0; i < 4; ++ i ) {
                            float here = value + span * ( 0.25 * float( i ) - 0.375 );
                            float inside = clamp( ( here - ( 1.0 - wash ) ) / 0.44 + 0.5, 0.0, 1.0 );
                            float thick = smoothstep( 0.35, 1.0, inside );
                            float layer = 0.25 * inside * mix( 0.55, 0.95, thick );
                            cover += layer;
                            white += layer * 0.85 * mix( 0.45, 1.0, thick );
                        }
                        white /= max( cover, 1e-4 );
                        foam.white = mix( white, 0.85, foam.cover / max( foam.cover + cover, 1e-4 ) );
                        foam.cover = 1.0 - ( 1.0 - foam.cover ) * ( 1.0 - cover );
                    }
                    foam.lean += 1.2 * nearShare * foam.cover * nearLean;

                    // A breaking crest drives air down, and the bubbles are longer coming
                    // up than the foam is going: a pale cloud in the water, without an edge.
                    if ( foamPlume > 0.0 && foamExtent > 0.0 ) {
                        float texels = float( textureSize( foamLevels, 0 ).x ) / foamExtent;
                        float lod = max( log2( max( 1.5, sqrt( footprint.x * footprint.y ) ) * texels ), 0.0 );
                        int low = int( lod );
                        vec2 cloud = mix( splineRead( foamLevels, q / foamExtent, low ).rg,
                            splineRead( foamLevels, q / foamExtent, low + 1 ).rg, lod - float( low ) );
                        float patches = smoothstep( 1.5, 9.0, footprint.y );
                        float one = ( 1.0 - exp( - 2.4 * cloud.x ) ) * mix( 0.72, 1.08, smoothstep( 0.1, 0.9, masses ) );
                        foam.plume = foamPlume * mix( one, min( 2.9 * cloud.y, 1.0 ), patches );
                    }
                    return foam;
                }

)" R"(
                void main() {
                    vec2 restDx = dFdx( restPosition );
                    vec2 restDy = dFdy( restPosition );
                    #ifdef VESSELS
                        if ( aboard( worldPosition.xyz ) ) discard;
                    #endif

                    // Water with an edge ends where its rest position does.
                    if ( boundsHalf.x > 0.0 ) {
                        vec3 local = ( boundsInverse * vec4( restPosition.x, 0.0, restPosition.y, 1.0 ) ).xyz;
                        if ( abs( local.x ) > boundsHalf.x || abs( local.z ) > boundsHalf.y ) discard;
                    }
                    #include <logdepthbuf_fragment>

                    vec3 worldToEye = eye - worldPosition.xyz;
                    float viewDistance = length( worldToEye );
                    vec3 eyeDirection = worldToEye / viewDistance;

                    // Slope along x and z, then squeeze along each. The variance
                    // starts at that of the capillaries no grid holds.
                    vec4 field = vec4( 0.0 );
                    float slopeVariance = 0.0008 + 0.0002 * windSpeed;
                    #ifdef VESSELS
                        // Churned water has lost its short waves, the smooth lane astern
                        // of a boat, and has a quick, fine ruffle of its own instead.
                        vec2 footprint = vec2( min( length( restDx ), length( restDy ) ), max( length( restDx ), length( restDy ) ) );
                        vec2 wash;
                        vec4 wake = wakeAt( restPosition, clamp( sqrt( footprint.x * footprint.y ), footprint.x, 8.0 * footprint.x ), wash );
                        float calm = 1.0 - 0.9 * clamp( max( wake.a, smoothstep( 0.01, 0.12, wake.b ) ) / wakeLook.z, 0.0, 1.0 );
                        vec4 chop = vec4( 0.0 );
                        addWaves( derivativeMap1, displacementMap1, waveTiles.y, chop, slopeVariance );
                        addWaves( derivativeMap2, displacementMap2, waveTiles.z, chop, slopeVariance );
                        slopeVariance *= calm * calm;
                        addWaves( derivativeMap0, displacementMap0, waveTiles.x, field, slopeVariance );
                        field = openSea * ( field + calm * chop );
                        vec2 ruffle = vec2( 0.0 );
                        if ( wake.b > 2e-3 ) {
                            float boil = min( 1.1 * wake.b, 0.24 );
                            float k1 = 1.0 - smoothstep( 0.10, 0.35, footprint.y );
                            float k2 = 1.0 - smoothstep( 0.035, 0.12, footprint.y );
                            ruffle = boil * ( 0.6 * k1 * wakeNoised( vec3( restPosition * 3.1, wakeLook.w * 1.7 ) ).yz
                                + 0.4 * k2 * wakeNoised( vec3( restPosition * 8.3 + 11.0, wakeLook.w * 2.9 ) ).yz );
                            slopeVariance += boil * boil * ( 0.36 * ( 1.0 - k1 * k1 ) + 0.16 * ( 1.0 - k2 * k2 ) );
                        }
                        vec3 made = wakeSlopes( restPosition, restDx, restDy );
                        slopeVariance += made.z;
                        ruffle += slopeSeen( made.xy, normalize( eyeDirection.xz + vec2( 1e-6, 0.0 ) ), abs( eyeDirection.y ) );
                    #else
                        addWaves( derivativeMap0, displacementMap0, waveTiles.x, field, slopeVariance );
                        addWaves( derivativeMap1, displacementMap1, waveTiles.y, field, slopeVariance );
                        addWaves( derivativeMap2, displacementMap2, waveTiles.z, field, slopeVariance );
                    #endif
                    vec3 surfaceNormal = normalize( vec3( - field.x / max( 1.0 + field.z, 0.2 ), 1.0, - field.y / max( 1.0 + field.w, 0.2 ) ) );
                    #ifdef VESSELS
                        surfaceNormal = normalize( surfaceNormal - vec3( ruffle.x, 0.0, ruffle.y ) );
                    #endif
                    float slopeDeviation = sqrt( slopeVariance );

                    float NdotV = max( dot( surfaceNormal, eyeDirection ), 0.0 );

                    // Fresnel of water (F0 = 0.02), flattened at grazing angles by
                    // the roughness (Bruneton et al. 2010).
                    float reflectance = 0.02 + 0.98 * pow( 1.0 - NdotV, 5.0 * exp( -2.69 * slopeDeviation ) )
                        / ( 1.0 + 22.7 * pow( slopeDeviation, 1.5 ) );

                    // Mirror: look along the ray this wave actually reflects. It
                    // cannot go down into the sea.
                    vec3 facet = normalize( vec3( surfaceNormal.xz * ( distortionScale / 3.7 ), surfaceNormal.y ).xzy );
                    vec3 reflected = reflect( - eyeDirection, facet );
                    reflected.y = max( reflected.y, 0.02 );
                    vec2 mirrorUv = mirrorWhere( normalize( reflected ), viewDistance );
                    float mirrorNearest = 0.98 * ( textureMatrix * worldPosition ).w;
                    // The waves within a pixel stretch the image up and down.
                    float stretch = slopeDeviation * 0.2;
                    vec3 reflection = vec3( 0.0 );
                    for ( int i = -2; i <= 2; i ++ ) {
                        vec2 offset = vec2( 0.0, float( i ) * 0.5 * stretch );
                        reflection += mirrorSample( mirrorUv + offset, mirrorUv, mirrorNearest ) * ( 3.0 - abs( float( i ) ) ) / 9.0;
                    }

                    float shadow = getShadowMask();
                    vec3 body = waterColor * sunColor * ( 0.35 + 0.65 * max( sunDirection.y, 0.0 ) * shadow )
                        * ( 1.0 - bodyFade * clamp( eyeDirection.y, 0.0, 1.0 ) );

                    // What is seen through the surface.
                    vec3 transmitted = body;
                    float coverage = 1.0;

                    if ( visibility > 0.0 ) {

                        vec2 uv = clipPosition.xy / clipPosition.w * 0.5 + 0.5;
                        vec3 scene = sceneViewPosition( uv );
                        float depthBelow = depthUnderSurface( scene );
                        float shore = visibility * 0.02;

                        // A sample well above the water is the silhouette of
                        // something standing in it: keep the deep colour there.
                        if ( depthBelow > - shore ) {

                            coverage = smoothstep( 0.0, shore, abs( depthBelow ) );

                            // Bend the view ray by the wave, less in the shallows.
                            vec3 bend = vec3( - surfaceNormal.x, 0.0, - surfaceNormal.z ) * 0.25 * clamp( depthBelow, 0.0, visibility * 0.5 );
                            vec4 bent = refractionProjection * vec4( scene + mat3( viewMatrix ) * bend, 1.0 );
                            vec2 bentUv = bent.xy / bent.w * 0.5 + 0.5;
                            vec3 bentScene = sceneViewPosition( bentUv );
                            float bentDepth = depthUnderSurface( bentScene );

                            if ( bentDepth > 0.0 ) {
                                uv = bentUv;
                                scene = bentScene;
                                depthBelow = bentDepth;
                            }

                            // Beer-Lambert along the way down and back to the eye,
                            // red first.
                            float path = max( length( scene ) - length( surfaceViewPosition ), 0.0 ) + max( depthBelow, 0.0 );
                            vec3 transmittance = exp( - path / visibility * absorption );
                            transmitted = mix( body, texture2D( refractionSampler, uv ).rgb, transmittance );
                        }
                    }

                    Foam foam = Foam( 0.0, 0.85, 0.0, vec2( 0.0 ) );
                    float air = 0.0;
                    #ifdef VESSELS
                        foam = foamAt( restPosition, restDx, restDy, wash.x );
                        air = wash.y;
                        foam.white *= wakeLook.y;
                    #else
                        if ( foamExtent > 0.0 ) foam = foamAt( restPosition, restDx, restDy, 0.0 );
                    #endif
                    vec3 foamLight = vec3( 0.0 );
                    if ( foam.cover > 0.0 || foam.plume > 0.0 || air > 0.0 ) {

                        vec3 foamNormal = normalize( surfaceNormal - vec3( foam.lean.x, 0.0, foam.lean.y ) );
                        vec3 ambient = ambientLightColor;
                        #if NUM_HEMI_LIGHTS > 0
                            for ( int i = 0; i < NUM_HEMI_LIGHTS; i ++ ) ambient += hemisphereLights[ i ].skyColor;
                        #endif
                        #ifndef USE_LEGACY_LIGHTS
                            ambient *= RECIPROCAL_PI;
                        #endif
                        ambient += skyLight;
                        foamLight = ambient + sunColor * max( dot( foamNormal, sunDirection ), 0.0 ) * shadow;

                        // Bubbles in the water send light back in its own hue.
                        vec3 through = absorption - min( absorption.r, min( absorption.g, absorption.b ) );
                        #ifdef VESSELS
                            // What a propeller has taken down comes up in plumes, with
                            // clear water between.
                            if ( air > 0.0 ) {
                                float lod = log2( max( footprint.y * 512.0 / 13.0, 1.0 ) ) + 1.5;
                                float plumes = wakeLook.x > 0.0 ? mix( 0.33, 1.0, smoothstep( 0.15, 0.85, textureLod( foamPhoto, restPosition / 13.0 + 0.37, lod ).r ) ) : 1.0;
                                vec3 milk = 0.5 * wakeLook.y * mix( vec3( 1.0 ), exp( - 1.15 * through ), 0.9 )
                                    * ( ambient + sunColor * max( sunDirection.y, 0.0 ) * shadow );
                                transmitted = mix( transmitted, milk, 1.0 - pow( max( 1.0 - air, 1e-4 ), plumes ) );
                            }
                        #endif
                        transmitted = mix( transmitted, 0.3 * exp( - 0.6 * through ) * foamLight, foam.plume );
                    }

                    // Sun glitter: GGX over the same slopes.
                    vec3 halfway = normalize( sunDirection + eyeDirection );
                    float NdotH = max( dot( surfaceNormal, halfway ), 0.0 );
                    float d = NdotH * NdotH * ( slopeVariance - 1.0 ) + 1.0;
                    float distribution = slopeVariance / ( PI * d * d );
                    float sunFresnel = 0.02 + 0.98 * pow( 1.0 - max( dot( eyeDirection, halfway ), 0.0 ), 5.0 );
                    float glint = min( distribution * sunFresnel / ( 4.0 * max( NdotV, 0.15 ) ), 12.0 )
                        * smoothstep( 0.0, 0.05, dot( surfaceNormal, sunDirection ) )
                        * smoothstep( -0.01, 0.03, sunDirection.y );

                    vec3 outgoingLight = mix( transmitted, reflection, reflectance ) + sunColor * glint * 3.0 * shadow;
                    outgoingLight = mix( outgoingLight, foam.white * foamLight, foam.cover );

                    gl_FragColor = vec4( outgoingLight, alpha * coverage );
                    #include <tonemapping_fragment>
                    #include <encodings_fragment>
                    #include <fog_fragment>
                })"

        };

        return waterShader;
    }

}// namespace

struct Water::Impl {

    Impl(Water& water, const Water::Options& options)
        : water_(water),
          clipBias(options.clipBias.value_or(0.f)),
          eye(options.eye.value_or(Vector3{0, 0, 0})) {

        options_ = options;

        unsigned int textureWidth = options.textureWidth.value_or(512);
        unsigned int textureHeight = options.textureHeight.value_or(512);

        float alpha = options.alpha.value_or(1.f);
        float time = options.time.value_or(0.f);
        float distortionScale = options.distortionScale.value_or(3.7f);

        Vector3 sunDirection = options.sunDirection.value_or(Vector3{0.70707f, 0.70707f, 0.f});
        float windSpeed = options.windSpeed.value_or(6.f);
        float windDirection = options.windDirection.value_or(0.f);
        float choppiness = options.choppiness.value_or(0.8f);
        float visibility = options.visibility.value_or(6.f);

        Color sunColor{options.sunColor.value_or(0xffffff)};
        Color waterColor{options.waterColor.value_or(0x06303a)};

        Shader shader = waterShader();

        RenderTarget::Options parameters;
        parameters.minFilter = Filter::Linear;
        parameters.magFilter = Filter::Linear;
        // The mirror holds scene-linear HDR, un-tone-mapped (three.js r154+):
        // half float, as three.js r186, so a bright sky or sun glint survives
        // into the reflection and is tone-mapped once, by the water shader.
        parameters.format = Format::RGBA;
        parameters.type = Type::HalfFloat;

        parameters.depthTexture = DepthTexture::create(Type::UnsignedInt);

        renderTarget = RenderTarget::create(textureWidth, textureHeight, parameters);

        if (!math::isPowerOfTwo(static_cast<int>(textureWidth)) || !math::isPowerOfTwo(static_cast<int>(textureHeight))) {

            renderTarget->texture->generateMipmaps = false;
        }

        // What lies under the water, with its depth.
        RenderTarget::Options refractionParameters;
        refractionParameters.minFilter = Filter::Linear;
        refractionParameters.magFilter = Filter::Linear;
        refractionParameters.format = Format::RGBA;
        refractionParameters.type = Type::HalfFloat;
        refractionParameters.depthTexture = DepthTexture::create(Type::UnsignedInt);

        // Sized to the viewport on first use.
        refractionTarget = RenderTarget::create(1, 1, refractionParameters);

        auto material = ShaderMaterial::create();
        material->uniforms = shader.uniforms;
        material->fragmentShader = shader.fragmentShader;
        material->vertexShader = shader.vertexShader;
        material->lights = true;
        material->transparent = true;
        material->side = options.side.value_or(Side::Front);
        material->fog = options.fog.value_or(false);

        bindOwn(*material);
        material->uniforms["visibility"].setValue(visibility);
        material->uniforms["foam"].setValue(std::clamp(options.foam.value_or(1.f), 0.f, 1.f));
        material->uniforms["windSpeed"].setValue(windSpeed);
        material->uniforms["windDirection"].setValue(windDirection);
        material->uniforms["choppiness"].setValue(choppiness);
        material->uniforms["alpha"].setValue(alpha);
        material->uniforms["time"].setValue(time);
        material->uniforms["sunColor"].setValue(sunColor);
        material->uniforms["waterColor"].setValue(waterColor);
        material->uniforms["sunDirection"].setValue(sunDirection);
        material->uniforms["distortionScale"].setValue(distortionScale);

        water_.onBeforeRender = RenderCallback([this, material](void* renderer, auto scene, auto camera, auto, auto, auto) {
            auto _renderer = static_cast<Renderer*>(renderer);
            const auto own = std::dynamic_pointer_cast<ShaderMaterial>(water_.material());
            // The waves move even when the mirror below has nothing to show.
            if (own) {
                updateWaves(*own);
                simulate(*_renderer, *own, *camera);
            }

            mirrorWorldPosition.setFromMatrixPosition(*water_.matrixWorld);
            cameraWorldPosition.setFromMatrixPosition(*camera->matrixWorld);
            rotationMatrix.extractRotation(*water_.matrixWorld);
            normal.set(0, 0, 1);
            normal.applyMatrix4(rotationMatrix);
            view.subVectors(mirrorWorldPosition, cameraWorldPosition);// Avoid rendering when mirror is facing away

            if (view.dot(normal) > 0) return;
            view.reflect(normal).negate();
            view.add(mirrorWorldPosition);
            rotationMatrix.extractRotation(*camera->matrixWorld);
            lookAtPosition.set(0, 0, -1);
            lookAtPosition.applyMatrix4(rotationMatrix);
            lookAtPosition.add(cameraWorldPosition);
            target.subVectors(mirrorWorldPosition, lookAtPosition);
            target.reflect(normal).negate();
            target.add(mirrorWorldPosition);
            mirrorCamera->position.copy(view);
            mirrorCamera->up.set(0, 1, 0);
            mirrorCamera->up.applyMatrix4(rotationMatrix);
            mirrorCamera->up.reflect(normal);
            mirrorCamera->lookAt(target);
            mirrorCamera->farPlane = camera->farPlane;// Used in WebGLBackground

            mirrorCamera->updateMatrixWorld();
            // Update the texture matrix. The mirror sees a little past the view's
            // edges, where the waves' reflections reach.
            mirrorCamera->projectionMatrix.copy(camera->projectionMatrix);
            for (const int element : {0, 5, 8, 9, 12, 13}) mirrorCamera->projectionMatrix.elements[element] /= kMirrorMargin;

            // Zero visibility is opaque water: nothing to draw beneath it.
            const bool seeThrough = own && own->uniforms.at("visibility").value<float>() > 0.f;
            Vector4 viewport;
            _renderer->getCurrentViewport(viewport);

            textureMatrix.set(0.5f, 0.f, 0.f, 0.5f,
                              0.f, 0.5f, 0.f, 0.5f,
                              0.f, 0.f, 0.5f, 0.5f,
                              0.f, 0.f, 0.f, 1.f);
            textureMatrix.multiply(mirrorCamera->projectionMatrix);
            textureMatrix.multiply(mirrorCamera->matrixWorldInverse);

            // GL render targets have UV (0,0) at bottom-left, so no flip is needed
            // there and this branch is inert today. Kept for a backend whose
            // render targets are top-left-origin: flip the Y row of the
            // textureMatrix (new_row1 = row3 - row1) so UV.y' / w = 1 - UV.y / w.
            if (_renderer->renderTargetFlipY()) {
                auto& e = textureMatrix.elements;
                e[1]  = e[3]  - e[1];
                e[5]  = e[7]  - e[5];
                e[9]  = e[11] - e[9];
                e[13] = e[15] - e[13];
            }

            // Now update projection matrix with new clip plane, implementing code from: http://www.terathon.com/code/oblique.html
            // Paper explaining this technique: http://www.terathon.com/lengyel/Lengyel-Oblique.pdf

            // Where a wave or a hull's own trough lies under the water's level, the
            // side that stands in it shows below that level too.
            const float trough = own ? 2.5f * waves_.deviation() + (own->defines.count("VESSELS") > 0 ? 0.5f : 0.f) : 0.f;
            mirrorPlane.setFromNormalAndCoplanarPoint(normal, Vector3().copy(mirrorWorldPosition).addScaledVector(normal, -trough));
            mirrorPlane.applyMatrix4(mirrorCamera->matrixWorldInverse);
            clipPlane.set(mirrorPlane.normal.x, mirrorPlane.normal.y, mirrorPlane.normal.z, mirrorPlane.constant);
            auto& projectionMatrix = mirrorCamera->projectionMatrix;
            q.x = (static_cast<float>(math::sgn(clipPlane.x)) + projectionMatrix.elements[8]) / projectionMatrix.elements[0];
            q.y = (static_cast<float>(math::sgn(clipPlane.y)) + projectionMatrix.elements[9]) / projectionMatrix.elements[5];
            q.z = -1.0;
            q.w = (1.f + projectionMatrix.elements[10]) / projectionMatrix.elements[14];// Calculate the scaled plane vector

            clipPlane.multiplyScalar(2.f / clipPlane.dot(q));// Replacing the third row of the projection matrix

            projectionMatrix.elements[2] = clipPlane.x;
            projectionMatrix.elements[6] = clipPlane.y;
            projectionMatrix.elements[10] = clipPlane.z + 1.f - clipBias;
            projectionMatrix.elements[14] = clipPlane.w;
            mirrorProjectionInverse.copy(projectionMatrix).invert();
            eye.setFromMatrixPosition(*camera->matrixWorld);// Render

            const auto currentRenderTarget = _renderer->getRenderTarget();
            const auto currentShadowAutoUpdate = _renderer->shadowMap().autoUpdate;
            water_.visible = false;
            // Put back on every way out of the mirror's render, a throw included.
            utils::ScopeExit restore([&] {
                water_.visible = true;
                _renderer->shadowMap().autoUpdate = currentShadowAutoUpdate;
                _renderer->setRenderTarget(currentRenderTarget);// Restore viewport
            });

            _renderer->shadowMap().autoUpdate = false;// Avoid re-computing shadows

            _renderer->setRenderTarget(renderTarget.get());
            _renderer->setDepthMask(true);// make sure the depth buffer is writable so it can be properly cleared, see #18897

            if (!_renderer->autoClear) _renderer->clear();
            _renderer->render(*scene, *mirrorCamera);

            if (!seeThrough) return;

            const auto width = static_cast<unsigned int>(std::max(viewport.z, 1.f));
            const auto height = static_cast<unsigned int>(std::max(viewport.w, 1.f));
            if (width != refractionTarget->width || height != refractionTarget->height) {
                refractionTarget->setSize(width, height);
            }
            refractionProjection.copy(camera->projectionMatrix);
            refractionProjectionInverse.copy(camera->projectionMatrix).invert();

            _renderer->setRenderTarget(refractionTarget.get());
            if (!_renderer->autoClear) _renderer->clear();
            _renderer->render(*scene, *camera);
        });

        water_.materials_[0] = material;
    }

    // The spectrum of the sea the uniforms ask for.
    void updateWaves(ShaderMaterial& material) {

        const auto value = [&](const char* name) { return material.uniforms.at(name).value<float>(); };
        WaterWaves::Sea sea;
        sea.windSpeed = value("windSpeed");
        sea.windDirection = value("windDirection");
        sea.fetch = value("fetch");
        sea.swellHeight = value("swellHeight");
        sea.swellPeriod = value("swellPeriod");
        sea.swellDirection = value("swellDirection");
        sea.swellSpread = value("swellSpread");
        sea.waveScale = value("waveScale");
        sea.longestWave = value("longestWave");
        sea.lightAir = value("lightAir") > 0.f;
        waves_.setSea(sea);
        material.uniforms.at("waveTiles").setValue(waves_.tiles());
    }

    // Moves the waves and their foam to the time the uniforms say.
    void simulate(Renderer& renderer, ShaderMaterial& material, const Camera& camera) {

        auto& uniforms = material.uniforms;
        WaterFoam::Settings settings;
        settings.amount = uniforms.at("foam").value<float>();
        settings.windSpeed = uniforms.at("windSpeed").value<float>();
        settings.windDirection = uniforms.at("windDirection").value<float>();
        settings.longest = uniforms.at("longestWave").value<float>();

        // Round the camera, or the water's own middle where all of it fits in.
        Vector3 middle;
        if (settings.longest > 0.f && settings.longest <= WaterFoam::kLargest) {
            middle.setFromMatrixPosition(Matrix4().copy(uniforms.at("boundsInverse").value<Matrix4>()).invert());
        } else {
            middle.setFromMatrixPosition(*camera.matrixWorld);
        }
        settings.centre.set(middle.x, middle.z);

        foam_.simulate(renderer, waves_, uniforms.at("time").value<float>(), uniforms.at("choppiness").value<float>(), settings);
        uniforms.at("foamExtent").setValue(foam_.extent());
        if (foam_.extent() > 0.f) uniforms.at("foamLevels").setValue(foam_.levels());
        if (foam_.extent() > 0.f || material.defines.count("VESSELS") > 0) uniforms.at("foamPhoto").setValue(foam_.photo());
        uniforms.at("foamPlume").setValue(WaterFoam::plume(settings));
        material.uniformsNeedUpdate = true;
    }

    void sampleHeights(const float* x, const float* z, float* out, size_t count) {

        const auto material = std::dynamic_pointer_cast<ShaderMaterial>(water_.material());
        if (!material) {
            std::fill(out, out + count, 0.f);
            return;
        }

        updateWaves(*material);
        Vector3 level;
        water_.getWorldPosition(level);
        const float time = material->uniforms.at("time").value<float>();
        const float choppiness = material->uniforms.at("choppiness").value<float>();
        const auto at = [&](size_t i) { out[i] = level.y + waves_.height(x[i], z[i], time, choppiness); };

        // Each point sums a thousand waves: a hull's worth goes to the pool.
        waves_.prepare(time);
        if (count < 4) {
            for (size_t i = 0; i < count; ++i) at(i);
        } else {
            ThreadPool::shared().parallelFor(0, static_cast<int>(count), [&](int i) { at(static_cast<size_t>(i)); });
        }
    }

    // The uniforms that read this water's own render targets and cameras.
    void bindOwn(ShaderMaterial& material) {

        material.uniforms["mirrorSampler"].setValue(renderTarget->texture.get());
        material.uniforms["mirrorDepth"].setValue(static_cast<Texture*>(renderTarget->depthTexture.get()));
        material.uniforms["mirrorProjectionInverse"].setValue(&mirrorProjectionInverse);
        material.uniforms["refractionSampler"].setValue(refractionTarget->texture.get());
        material.uniforms["refractionDepth"].setValue(static_cast<Texture*>(refractionTarget->depthTexture.get()));
        material.uniforms["refractionProjection"].setValue(&refractionProjection);
        material.uniforms["refractionProjectionInverse"].setValue(&refractionProjectionInverse);
        material.uniforms["textureMatrix"].setValue(&textureMatrix);
        material.uniforms["eye"].setValue(&eye);
        for (int cascade = 0; cascade < WaterWaves::kCascades; ++cascade) {
            const auto number = std::to_string(cascade);
            material.uniforms["displacementMap" + number].setValue(waves_.displacement(cascade));
            material.uniforms["derivativeMap" + number].setValue(waves_.derivatives(cascade));
        }
    }

    // Runs after Mesh::copy, which left the water drawing the source's material.
    void copyFrom(const Impl& source) {

        options_ = source.options_;
        clipBias = source.clipBias;
        renderTarget->setSize(source.renderTarget->width, source.renderTarget->height);
        renderTarget->texture->generateMipmaps = source.renderTarget->texture->generateMipmaps;

        if (const auto shared = std::dynamic_pointer_cast<ShaderMaterial>(water_.material())) {

            const auto own = shared->clone<ShaderMaterial>();
            bindOwn(*own);
            water_.setMaterial(own);
        }
    }

    Water::Options options_;

    ~Impl() = default;

private:
    Water& water_;

    float clipBias;
    Vector3 eye;

    Plane mirrorPlane;
    Vector3 normal;
    Vector3 mirrorWorldPosition;
    Vector3 cameraWorldPosition;
    Matrix4 rotationMatrix;
    Vector3 lookAtPosition{0, 0, -1};
    Vector4 clipPlane;
    Vector3 view;
    Vector3 target;
    Vector4 q;
    Matrix4 textureMatrix;
    Matrix4 refractionProjection;
    Matrix4 refractionProjectionInverse;
    Matrix4 mirrorProjectionInverse;
    WaterWaves waves_;
    WaterFoam foam_;

    std::shared_ptr<PerspectiveCamera> mirrorCamera = PerspectiveCamera::create();
    std::shared_ptr<RenderTarget> renderTarget;
    std::shared_ptr<RenderTarget> refractionTarget;
};

Water::Water(const std::shared_ptr<BufferGeometry>& geometry, const Water::Options& options)
    : Mesh(geometry, nullptr), pimpl_(std::make_unique<Impl>(*this, options)) {

    addVertexSpacing(*geometry);
}

float Water::sampleHeight(float x, float z) const {

    float height = 0.f;
    pimpl_->sampleHeights(&x, &z, &height, 1);
    return height;
}

void Water::sampleHeights(const float* x, const float* z, float* out, size_t count) const {

    pimpl_->sampleHeights(x, z, out, count);
}

float Water::seaSpacing(float distance) {

    return std::max(kSeaFinest, distance * kSeaStep);
}

std::shared_ptr<BufferGeometry> Water::seaGeometry(float radius) {

    constexpr auto segments = kSeaSegments;
    constexpr float step = kSeaStep;

    std::vector<float> positions{0.f, 0.f, 0.f};
    std::vector<unsigned int> indices;

    // Rings of vertices, as far apart as the vertices along them, every other
    // one turned half a step so that the triangles stay even.
    float r = 0.f;
    for (unsigned int ring = 0; r < radius; ++ring) {

        r = std::min(r + seaSpacing(r), radius);
        const float turn = ring % 2 ? 0.5f : 0.f;
        for (unsigned int s = 0; s < segments; ++s) {
            const float angle = (static_cast<float>(s) + turn) * step;
            positions.insert(positions.end(), {r * std::cos(angle), r * std::sin(angle), 0.f});
        }

        const unsigned int outer = 1 + ring * segments;
        for (unsigned int s = 0; s < segments; ++s) {

            const unsigned int next = (s + 1) % segments;
            if (ring == 0) {
                indices.insert(indices.end(), {0u, outer + s, outer + next});
                continue;
            }
            const unsigned int inner = outer - segments;
            if (ring % 2) {
                indices.insert(indices.end(), {inner + s, outer + s, inner + next, inner + next, outer + s, outer + next});
            } else {
                indices.insert(indices.end(), {inner + s, outer + s, outer + next, inner + s, outer + next, inner + next});
            }
        }
    }

    std::vector<float> normals(positions.size(), 0.f);
    for (size_t i = 2; i < normals.size(); i += 3) normals[i] = 1.f;

    auto geometry = BufferGeometry::create();
    geometry->setIndex(std::move(indices));
    geometry->setAttribute("position", FloatBufferAttribute::create(std::move(positions), 3));
    geometry->setAttribute("normal", FloatBufferAttribute::create(std::move(normals), 3));
    return geometry;
}

const std::string& threepp::Water::type() const {

    static const std::string typeName = "Water";
    return typeName;
}

std::shared_ptr<Water> threepp::Water::create(
        const std::shared_ptr<BufferGeometry>& geometry,
        const Water::Options& options) {

    return std::make_shared<Water>(geometry, options);
}

void Water::copy(const Object3D& source, bool recursive) {

    Mesh::copy(source, recursive);

    if (const auto water = dynamic_cast<const Water*>(&source)) pimpl_->copyFrom(*water->pimpl_);
}

std::shared_ptr<Object3D> Water::createDefault() {

    return create(geometry_, pimpl_->options_);
}

threepp::Water::~Water() = default;
