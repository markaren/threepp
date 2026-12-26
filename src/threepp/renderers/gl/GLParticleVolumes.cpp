
#include "GLParticleVolumes.hpp"

#include "threepp/renderers/gl/GLLog.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/renderers/shaders/UniformsLib.hpp"
#include "threepp/utils/StringUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <bit>
#include <cmath>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // What the march and the two quads that lay it down share: the boxes of the
    // media and where a pixel's ray crosses them.
    constexpr auto boxesSource = R"(

        #ifdef GL_ES
            precision highp sampler3D;
        #endif

        #include <common>

        uniform int volumeCount;
        uniform vec4 boxMin[ SLOTS ];   // world corner; voxels per axis
        uniform vec3 boxSize[ SLOTS ];
        uniform mat4 cameraWorld;
        uniform mat4 projectionInverse;

        #ifdef USE_LOGDEPTHBUF
            uniform float logDepthBufFC;
        #endif

        varying vec2 vNdc;

        // The pixel's ray in view space: from the eye, or from the near plane of a parallel projection.
        void viewRay(out vec3 from, out vec3 dir) {
            vec4 a = projectionInverse * vec4(vNdc, -1.0, 1.0);
            vec4 b = projectionInverse * vec4(vNdc, 0.5, 1.0);
            a.xyz /= a.w;
            from = isOrthographic ? a.xyz : vec3(0.0);
            dir = normalize(b.xyz / b.w - a.xyz);
        }

        // Where the ray is in box v; leave < enter when it misses.
        vec2 boxOnRay(int v, vec3 from, vec3 inv) {
            vec3 a = (boxMin[v].xyz - from) * inv;
            vec3 b = (boxMin[v].xyz + boxSize[v] - from) * inv;
            vec3 low = min(a, b);
            vec3 high = max(a, b);
            return vec2(max(max(low.x, low.y), max(low.z, 0.0)), min(min(high.x, high.y), high.z));
        }

        // 1 / dir, without a division by zero.
        vec3 inverseOf(vec3 dir) {
            return 1.0 / mix(vec3(1e-9), dir, greaterThan(abs(dir), vec3(1e-9)));
        }
)";

    // deferred_shade_60_fog_volumetrics.glsl's applyParticleFog, with the
    // blackbody, feather and phase it includes: the same medium, lights and
    // emission. KEEP IN SYNC. It differs where there is no temporal filter to
    // lean on: the steps are finer and are not dithered.
    constexpr auto marchSource = R"(

        #ifdef AIR_MAP
            #include <cube_uv_reflection_fragment>
            uniform sampler2D airMap;
            uniform mat3 airToMap;
            uniform float airIntensity;
        #endif
        #include <shadowmap_pars_fragment>

        uniform sampler3D volumes[ SLOTS ];
        uniform vec4 medium[ SLOTS ];   // albedo, anisotropy
        uniform vec4 emission[ SLOTS ]; // intensity, kelvin at the bottom and the top, falloff
        uniform sampler2D sceneDepth;
        uniform bool hasDepth;
        uniform vec3 ambientLightColor;
        uniform vec3 airLight;

        #if NUM_DIR_LIGHTS > 0
            struct DirectionalLight { vec3 direction; vec3 color; };
            uniform DirectionalLight directionalLights[ NUM_DIR_LIGHTS ];
        #endif
        #if NUM_POINT_LIGHTS > 0
            struct PointLight { vec3 position; vec3 color; float distance; float decay; };
            uniform PointLight pointLights[ NUM_POINT_LIGHTS ];
        #endif
        #if NUM_HEMI_LIGHTS > 0
            struct HemisphereLight { vec3 direction; vec3 skyColor; vec3 groundColor; };
            uniform HemisphereLight hemisphereLights[ NUM_HEMI_LIGHTS ];
        #endif
        #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
            #define SUN_SHADOWS
            uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
        #endif

        // The steps along one ray: at most this many in one box, and in all.
        const int BOX_STEPS = 256;
        const int ALL_STEPS = 640;
        // The sun is taken at this many places along the ray.
        const int SUN_DEPTHS = 8;
        const int SUN_TAPS = 16;

        // Henyey-Greenstein, 1 / (4 pi) for an even scatter.
        float phaseOf(float mu, float g) {
            float g2 = g * g;
            return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
        }

        // A black body in linear Rec. 709, 1 at 2000 K.
        vec3 blackbody(float kelvin) {
            float s = clamp(kelvin, 500.0, 12000.0) * 0.001;
            float u = max(s - 2.09, 0.0);
            vec3 tint = vec3(1.0, clamp(0.22394 * s - 0.18818, 0.0, 1.0), clamp(u * (0.17759 + 0.01179 * u), 0.0, 1.0));
            float h = s * 0.5;
            return tint * (h * h * h * h);
        }

        // Fades a medium out at the faces of its box, which would show as a slab otherwise.
        float feather(vec3 at) {
            vec3 w = smoothstep(vec3(0.0), vec3(0.045), at) * smoothstep(vec3(0.0), vec3(0.045), 1.0 - at);
            return w.x * w.y * w.z;
        }

        // How much of a light far along `dir` reaches p through the media.
        float throughMedia(vec3 p, vec3 dir) {
            vec3 inv = inverseOf(dir);
            float depth = 0.0;
            #pragma unroll_loop_start
            for ( int i = 0; i < SLOTS; i ++ ) {
                if (UNROLLED_LOOP_INDEX < volumeCount) {
                    vec2 span = boxOnRay(UNROLLED_LOOP_INDEX, p, inv);
                    if (span.y > span.x) {
                        float dl = (span.y - span.x) / float(SUN_TAPS);
                        for (int s = 0; s < SUN_TAPS; ++s) {
                            vec3 q = p + dir * (span.x + (float(s) + 0.5) * dl);
                            vec3 at = clamp((q - boxMin[ i ].xyz) / boxSize[ i ], 0.0, 1.0);
                            depth += textureLod(volumes[ i ], at, 0.0).r * feather(at) * dl;
                        }
                    }
                }
            }
            #pragma unroll_loop_end
            return exp(- depth);
        }

        #ifdef SUN_SHADOWS
            float sunSeen(vec3 p) {
                return getShadow(directionalShadowMap[ 0 ], directionalLightShadows[ 0 ].shadowMapSize,
                                 directionalLightShadows[ 0 ].shadowIntensity, directionalLightShadows[ 0 ].shadowBias,
                                 directionalLightShadows[ 0 ].shadowRadius, directionalShadowMatrix[ 0 ] * vec4(p, 1.0));
            }
        #endif

        void main() {

            // Clear air: nothing added, nothing taken.
            gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);

            vec3 fromView, dirView;
            viewRay(fromView, dirView);
            vec3 from = (cameraWorld * vec4(fromView, 1.0)).xyz;
            vec3 dir = normalize((cameraWorld * vec4(dirView, 0.0)).xyz);
            vec3 inv = inverseOf(dir);

            // How far the ray goes before the scene stops it.
            float reach = 1e30;
            if (hasDepth) {
                float d = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
                if (d < 1.0) {
                    vec4 hit = projectionInverse * vec4(vNdc, 2.0 * d - 1.0, 1.0);
                    float z = hit.z / hit.w;
                    #ifdef USE_LOGDEPTHBUF
                        if (!isOrthographic) z = 1.0 - exp2(2.0 * d / logDepthBufFC);
                    #endif
                    reach = (z - fromView.z) / dirView.z;
                }
            }

            // Each box asks its own step, below its voxel. The boxes alone set
            // the steps, not what the ray hits: the rays on both sides of an
            // edge cut the same medium in the same way.
            float enter[ SLOTS ];
            float leave[ SLOTS ];
            float asks[ SLOTS ];
            float start = 1e30;
            float end = 0.0;
            float total = 0.0;
            for (int v = 0; v < SLOTS; ++v) {
                enter[v] = 1e30;
                leave[v] = -1.0;
                asks[v] = 1e30;
                if (v >= volumeCount) continue;
                vec2 span = boxOnRay(v, from, inv);
                if (!(span.y > span.x)) continue;
                vec3 voxel = boxSize[v] / boxMin[v].w;
                float want = min(STEP_VOXELS * min(min(voxel.x, voxel.y), voxel.z), 1.0);
                float steps = clamp(ceil((span.y - span.x) / want), 24.0, float(BOX_STEPS));
                enter[v] = span.x;
                leave[v] = span.y;
                asks[v] = (span.y - span.x) / steps;
                total += steps;
                start = min(start, span.x);
                end = max(end, span.y);
            }
            if (end <= start || reach <= start) return;
            float longer = max(total / float(ALL_STEPS), 1.0);

            float depth = 0.0;    // optical, so far
            float weight = 0.0;   // what the media scatter to the eye, in all
            vec3 albedo = vec3(0.0);
            float g = 0.0;
            vec3 glow = vec3(0.0);// emitted
            vec3 lamps = vec3(0.0);

            #if NUM_DIR_LIGHTS > 0
                // The sun is not taken at every step but per stretch of the
                // ray, at the middle of what scatters there; its shadow map is
                // read more often, so a canopy's light becomes shafts.
                float stretchWeight[ SUN_DEPTHS ];
                vec3 stretchAt[ SUN_DEPTHS ];
                float stretchSeen[ SUN_DEPTHS ];
                for (int k = 0; k < SUN_DEPTHS; ++k) {
                    stretchWeight[k] = 0.0;
                    stretchAt[k] = vec3(0.0);
                    stretchSeen[k] = 0.0;
                }
                float perStretch = float(SUN_DEPTHS) / (end - start);
                float seen = 1.0;
                int stride = max(int(total / longer) / 24, 1);
                int sinceSeen = stride;
            #endif

            float next = start;
            float face = start;
            float here = 1e30;
            float hair = 1e-5 * (end - start);
            for (int s = 0; s < ALL_STEPS + 64; ++s) {

                // Box by box: from one face to the next, at the finest step of the boxes it is in.
                if (next >= face - hair) {
                    if (next >= end - hair) break;
                    face = end;
                    here = 1e30;
                    for (int v = 0; v < SLOTS; ++v) {
                        bool ahead = enter[v] > next + hair;
                        bool inside = !ahead && leave[v] > next + hair;
                        if (ahead) face = min(face, enter[v]);
                        if (inside) {
                            face = min(face, leave[v]);
                            here = min(here, asks[v]);
                        }
                    }
                    if (here >= 1e30) {// between two boxes
                        next = face;
                        continue;
                    }
                    here *= longer;
                }
                float slab = next;
                float dt = min(here, face - slab);
                next = slab + dt;
                float ds = min(dt, reach - slab);
                if (ds <= 0.0) break;
                float t = slab + 0.5 * ds;
                vec3 x = from + dir * t;

                float sigma = 0.0;
                vec3 tinted = vec3(0.0);
                float lobes = 0.0;
                vec3 emitted = vec3(0.0);
                #pragma unroll_loop_start
                for ( int i = 0; i < SLOTS; i ++ ) {
                    if (UNROLLED_LOOP_INDEX < volumeCount) {
                        vec3 at = (x - boxMin[ i ].xyz) / boxSize[ i ];
                        if (all(greaterThanEqual(at, vec3(0.0))) && all(lessThanEqual(at, vec3(1.0)))) {
                            float part = textureLod(volumes[ i ], at, 0.0).r * feather(at);
                            sigma += part;
                            tinted += medium[ i ].rgb * part;
                            lobes += medium[ i ].a * part;
                            if (emission[ i ].x > 0.0) {
                                float kelvin = mix(emission[ i ].y, emission[ i ].z, pow(at.y, emission[ i ].w));
                                emitted += emission[ i ].x * part * blackbody(kelvin);
                            }
                        }
                    }
                }
                #pragma unroll_loop_end
                if (sigma <= 0.0) continue;

                // The step's length as its own extinction leaves it, so the
                // light does not depend on how the ray was cut.
                float clear = exp(- depth);
                float od = sigma * ds;
                float lit = clear * (od > 1e-4 ? (1.0 - exp(- od)) / sigma : ds);
                float w = sigma * lit;
                depth += od;
                weight += w;
                albedo += tinted * lit;
                g += lobes * lit;
                glow += emitted * lit;

                #if NUM_DIR_LIGHTS > 0
                    int k = clamp(int((slab - start) * perStretch), 0, SUN_DEPTHS - 1);
                    #ifdef SUN_SHADOWS
                        if (sinceSeen >= stride) {
                            seen = sunSeen(x);
                            sinceSeen = 0;
                        }
                        ++sinceSeen;
                    #endif
                    stretchWeight[k] += w;
                    stretchAt[k] += w * x;
                    stretchSeen[k] += w * seen;
                #endif

                #if NUM_POINT_LIGHTS > 0
                    // A lamp's direction and falloff turn along the ray: at every step.
                    vec3 atView = fromView + dirView * t;
                    vec3 sum = vec3(0.0);
                    for (int l = 0; l < NUM_POINT_LIGHTS; ++l) {
                        vec3 to = pointLights[l].position - atView;
                        float d = length(to);
                        if (d < 1e-3) continue;
                        float share = d / (pointLights[l].distance > 0.0 ? pointLights[l].distance : 200.0);
                        float window = max(1.0 - share * share * share * share, 0.0);
                        float reaches = window * window / max(d * d, 1.0) * exp(- sigma * d);
                        sum += pointLights[l].color * (reaches * phaseOf(dot(to / d, dirView), lobes / sigma));
                    }
                    lamps += sum * tinted * lit;
                #endif

                if (depth > 8.0) break;
            }
            if (weight <= 0.0) return;
            albedo /= weight;
            g /= weight;

            vec3 air = ambientLightColor;
            #if NUM_HEMI_LIGHTS > 0
                for (int h = 0; h < NUM_HEMI_LIGHTS; ++h) {
                    air += 0.5 * (hemisphereLights[h].skyColor + hemisphereLights[h].groundColor);
                }
            #endif
            #ifndef USE_LEGACY_LIGHTS
                air *= RECIPROCAL_PI;// from irradiance
            #endif
            air += airLight;
            #ifdef AIR_MAP
                air += textureCubeUV(airMap, airToMap * vec3(0.0, 1.0, 0.0), 1.0).rgb * airIntensity;
            #endif

            vec3 sun = vec3(0.0);
            #if NUM_DIR_LIGHTS > 0
                // What is scattered out of the sun's way comes back by other
                // roads in a white medium: a second octave, dying slower.
                float a = dot(albedo, vec3(1.0 / 3.0));
                float many = 0.7 * a * a * a * a / (4.0 * PI);
                for (int l = 0; l < NUM_DIR_LIGHTS; ++l) {
                    vec3 toSun = inverseTransformDirection(directionalLights[l].direction, viewMatrix);
                    float once = phaseOf(dot(toSun, dir), g);
                    float sum = 0.0;
                    for (int k = 0; k < SUN_DEPTHS; ++k) {
                        if (stretchWeight[k] <= 0.0) continue;
                        float through = throughMedia(stretchAt[k] / stretchWeight[k], toSun);
                        float shown = l == 0 ? stretchSeen[k] : stretchWeight[k];
                        sum += shown * max(once * through, many * pow(through, 0.25));
                    }
                    sun += directionalLights[l].color * (sum / weight);
                }
            #endif

            gl_FragColor = vec4(albedo * (air + sun) * weight + glow + lamps, exp(- depth));
        }
)";

    // The march over the picture. In linear light a pixel becomes
    //     behind * T + light,
    // which the veil and the glow do as a product and a sum. A picture is
    // tone-mapped and encoded, and what it shows of that line is a curve: the
    // two take the straight line that meets it at black and at the colour that
    // is behind.
    constexpr auto overSource = R"(

        uniform sampler2D marched;
        uniform vec2 corner;// the view's, in the frame
        uniform bool picture;
        uniform sampler2D behind;

        #ifdef USE_FOG
            uniform vec3 fogColor;
            #ifdef FOG_EXP2
                uniform float fogDensity;
            #else
                uniform float fogNear;
                uniform float fogFar;
            #endif
        #endif

        vec3 shown(vec3 light) {
            vec4 c = vec4(light, 1.0);
            #if defined( TONE_MAPPING )
                c.rgb = toneMapping(c.rgb);
            #endif
            c = linearToOutputTexel(c);
            return picture ? clamp(c.rgb, 0.0, 1.0) : c.rgb;
        }

        vec3 decoded(vec3 c) {
            bool encoded = linearToOutputTexel(vec4(0.25)).r > 0.3;
            return max(encoded ? sRGBToLinear(vec4(c, 1.0)).rgb : c, 0.002);
        }

        // The light a colour of the picture stands for. No tone mapping has its
        // inverse at hand, so it is walked to; white is a light of any strength.
        vec3 lightOf(vec3 c) {
            vec3 wanted = decoded(c);
            vec3 light = wanted;
            #if defined( TONE_MAPPING )
                for (int i = 0; i < 4; ++i) light = clamp(light * wanted / decoded(shown(light)), 0.002, 16.0);
            #endif
            return light;
        }

        void main() {

            ivec2 texel = ivec2(gl_FragCoord.xy - corner);
            vec4 air = texelFetch(marched, texel, 0);
            if (air.a >= 1.0 && max(air.r, max(air.g, air.b)) <= 0.0) discard;

            vec3 from, dir;
            viewRay(from, dir);
            vec3 worldFrom = (cameraWorld * vec4(from, 1.0)).xyz;
            vec3 inv = inverseOf(normalize((cameraWorld * vec4(dir, 0.0)).xyz));
            float start = 1e30;
            float end = 0.0;
            for (int v = 0; v < SLOTS; ++v) {
                if (v >= volumeCount) continue;
                vec2 span = boxOnRay(v, worldFrom, inv);
                if (!(span.y > span.x)) continue;
                start = min(start, span.x);
                end = max(end, span.y);
            }

            // At the depth where the media begin: what stands before them keeps
            // its own edge, sample by sample.
            float z = from.z + dir.z * start;
            vec4 clip = projectionMatrix * vec4(from + dir * start, 1.0);
            float deep = clip.w > 0.0 ? 0.5 * clip.z / clip.w + 0.5 : 0.0;
            #ifdef USE_LOGDEPTHBUF
                if (!isOrthographic) deep = 0.5 * log2(max(1.0 - z, 1e-6)) * logDepthBufFC;
            #endif
            gl_FragDepth = clamp(deep, 0.0, 1.0);

            // The scene's fog lies before the media too.
            vec3 haze = vec3(0.0);
            float clear = 1.0;
            #ifdef USE_FOG
                // fogClear() of fog_pars_fragment
                float way = length(dir) * 0.5 * (start + end);
                #ifdef FOG_EXP2
                    clear = exp(- min(fogDensity * way, 80.0));
                #else
                    clear = exp(- min(way / max(fogFar - fogNear, 1e-4), 80.0));
                #endif
                haze = fogColor * (1.0 - clear);
            #endif

            vec3 light = air.rgb * clear;
            vec3 backdrop = picture ? lightOf(texelFetch(behind, texel, 0).rgb) : vec3(1.0);
            vec3 whole = shown(backdrop);
            vec3 black = shown(vec3(0.0));
            // A curve with a toe (ACES) shows a nearly black channel as black: 0 / 0.
            const float tiny = 1e-4;
            #ifdef GLOW
                vec3 dimmed = (shown(backdrop * air.a) - black + tiny * air.a) / (whole - black + tiny);
                gl_FragColor = vec4(shown(light) - black + (1.0 - dimmed) * haze, 1.0 - air.a);
            #else
                gl_FragColor = vec4(max((shown(light + backdrop * air.a) - shown(light) + tiny * air.a) / (whole - black + tiny), 0.0), 1.0);
            #endif
        }
)";

    // One quad over the part of the view the media cover. Its vertices lie in
    // one point and the shader spreads them, so that a pass which draws the
    // scene in another material draws nothing.
    constexpr auto vertexSource = R"(

        uniform vec4 extent;// left, bottom, right, top, in normalised device coordinates

        varying vec2 vNdc;

        void main() {
            vNdc = vec2((gl_VertexID & 1) != 0 ? extent.z : extent.x, (gl_VertexID & 2) != 0 ? extent.w : extent.y);
            gl_Position = vec4(vNdc, 0.0, 1.0);
        }
)";

    // A float as the 16 bits of a half; a density is neither negative nor anywhere near a half's end.
    std::uint16_t half(float v) {

        constexpr float smallest = 6.2e-5f;// below it a half is subnormal: no medium at all
        const auto bits = std::bit_cast<std::uint32_t>(std::min(v, 65000.f));
        return v < smallest ? std::uint16_t{0} : static_cast<std::uint16_t>((bits - (112u << 23u) + 0x1000u) >> 13u);
    }

    std::shared_ptr<BufferGeometry> quad() {

        auto geometry = BufferGeometry::create();
        geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 2, 1, 3});
        geometry->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(12, 0.f), 3));
        return geometry;
    }

    std::shared_ptr<Mesh> layer(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<ShaderMaterial>& material) {

        material->depthWrite = false;
        material->side = Side::Double;
        material->forceSinglePass = true;
        material->vertexShader = vertexSource;
        auto mesh = Mesh::create(geometry, material);
        mesh->frustumCulled = false;
        mesh->matrixAutoUpdate = false;
        return mesh;
    }

    Vector3 rgb(const Color& c) { return {c.r, c.g, c.b}; }

    void push(std::vector<float>& to, const Vector3& v, float w) {

        to.insert(to.end(), {v.x, v.y, v.z, w});
    }

    Vector3 halfExtentOf(const ParticleField::DensityRepr& density) {

        const auto& h = density.halfExtent;
        return {std::max(h.x, 1e-4f), std::max(h.y, 1e-4f), std::max(h.z, 1e-4f)};
    }

}// namespace

bool GLParticleDensity::draws(const ParticleField& field) {

    const auto ownership = field.config().ownership;
    const bool onHost = ownership == ParticleField::Ownership::HostRing ||
                        (ownership == ParticleField::Ownership::Interop && field.hostFallback());
    return onHost && field.densityRepr().enabled && field.liveCount() > 0 &&
           !field.gridSmoke().enabled && !field.gridLiquid().enabled;
}

GLParticleDensity& GLParticleDensity::of(ParticleField& field) {

    if (const auto mine = dynamic_cast<GLParticleDensity*>(field.standIn.get())) return *mine;

    auto made = std::make_shared<GLParticleDensity>();
    auto& result = *made;
    field.standIn = std::move(made);
    return result;
}

void GLParticleDensity::update(const ParticleField& field) {

    const auto& density = field.densityRepr();
    if (!texture_) {

        resolution_ = std::clamp(density.resolution, 8u, 256u);
        const auto voxels = static_cast<std::size_t>(resolution_) * resolution_ * resolution_;
        grid_.assign(voxels, 0.f);
        texture_ = DataTexture3D::create({}, resolution_, resolution_, resolution_);
        texture_->image().setData(std::vector<std::uint16_t>(voxels, 0));
        texture_->format = Format::Red;
        texture_->type = Type::HalfFloat;
        texture_->magFilter = texture_->minFilter = Filter::Linear;
    }

    Source now;
    now.particles = field.dataSerial();
    now.attributes = field.attributeSerial();
    now.live = field.liveCount();
    now.world = *field.matrixWorld;
    now.center = density.center;
    now.halfExtent = halfExtentOf(density);
    now.sigma = density.sigmaPerParticle;
    if (now == source_) return;
    source_ = now;

    const int n = static_cast<int>(resolution_);
    const auto slice = static_cast<std::ptrdiff_t>(n) * n;
    auto& pool = ThreadPool::shared();
    pool.parallelFor(0, n, [&](int z) { std::fill_n(grid_.begin() + z * slice, slice, 0.f); });
    splat(field);
    auto& texels = texture_->image().data<std::uint16_t>();
    pool.parallelFor(0, n, [&](int z) {
        const float* from = grid_.data() + z * slice;
        std::uint16_t* to = texels.data() + z * slice;
        for (std::ptrdiff_t i = 0; i < slice; ++i) to[i] = half(from[i]);
    });
    texture_->needsUpdate();
}

void GLParticleDensity::splat(const ParticleField& field) {

    const int n = static_cast<int>(resolution_);
    const auto& e = source_.world.elements;
    const Vector3 corner = source_.center - source_.halfExtent;
    const float low[3]{corner.x, corner.y, corner.z};
    const float scale[3]{0.5f / source_.halfExtent.x, 0.5f / source_.halfExtent.y, 0.5f / source_.halfExtent.z};
    const auto& particles = field.hostPositions();
    const auto& attributes = field.hostAttributes();
    const int live = static_cast<int>(std::min<std::size_t>(source_.live, particles.size()));

    // Where each particle goes: trilinear between the voxels' centres, then the
    // 1-2-1 blur that takes the grain out of a finite number of particles.
    // Together that is four voxels along each axis.
    stamps_.resize(static_cast<std::size_t>(live));
    constexpr int chunk = 4096;
    ThreadPool::shared().parallelFor(0, (live + chunk - 1) / chunk, [&](int c) {
        for (int i = c * chunk; i < std::min((c + 1) * chunk, live); ++i) {

            auto& stamp = stamps_[static_cast<std::size_t>(i)];
            stamp.first[2] = -4;// nowhere
            const auto& p = particles[static_cast<std::size_t>(i)];
            if (!(p.w >= 0.f)) continue;// dead

            float sigma = source_.sigma;
            if (!attributes.empty()) {
                // A parcel's share of the extinction.
                const float share = attributes[static_cast<std::size_t>(i) * 4 + 3];
                if (!(share > 0.f)) continue;
                sigma *= std::min(share, 16.f);
            }

            int first[3];
            bool inside = true;
            for (int k = 0; k < 3; ++k) {
                const float world = e[k] * p.x + e[4 + k] * p.y + e[8 + k] * p.z + e[12 + k];
                const float at = (world - low[k]) * scale[k];
                inside = inside && at >= 0.f && at <= 1.f;
                if (!inside) break;
                const float g = at * static_cast<float>(n) - 0.5f;
                const float whole = std::floor(g);
                const float f = g - whole;
                first[k] = static_cast<int>(whole) - 1;
                stamp.share[k][0] = 0.25f * (1.f - f);
                stamp.share[k][1] = 0.5f - 0.25f * f;
                stamp.share[k][2] = 0.25f + 0.25f * f;
                stamp.share[k][3] = 0.25f * f;
            }
            if (!inside) continue;
            for (float& share : stamp.share[2]) share *= sigma;
            std::copy_n(first, 3, stamp.first);
        }
    });

    // Every task owns some slices of the grid and writes the part of each stamp
    // that lies in them, in the particles' order: the sums do not depend on the
    // threads.
    const int tasks = std::min(n / 8, 16);
    ThreadPool::shared().parallelFor(0, tasks, [&](int task) {
        const int from = n * task / tasks, to = n * (task + 1) / tasks;
        for (const auto& stamp : stamps_) {
            const int x0 = stamp.first[0], y0 = stamp.first[1], z0 = stamp.first[2];
            if (z0 >= to || z0 + 3 < from || z0 < -3) continue;
            const bool whole = x0 >= 0 && x0 + 3 < n;
            for (int z = std::max(z0, from); z < std::min(z0 + 4, to); ++z) {
                for (int y = std::max(y0, 0); y < std::min(y0 + 4, n); ++y) {
                    const float share = stamp.share[2][z - z0] * stamp.share[1][y - y0];
                    float* row = grid_.data() + (static_cast<std::ptrdiff_t>(z) * n + y) * n + x0;
                    if (whole) {
                        for (int x = 0; x < 4; ++x) row[x] += share * stamp.share[0][x];
                    } else {
                        for (int x = std::max(-x0, 0); x < std::min(4, n - x0); ++x) row[x] += share * stamp.share[0][x];
                    }
                }
            }
        }
    });
}

GLParticleVolumes::GLParticleVolumes() {

    const auto geometry = quad();

    auto march = ShaderMaterial::create();
    march->name = "ParticleVolumeMarch";
    march->lights = true;
    march->uniforms = shaders::UniformsLib::instance().lights;
    march->fog = false;
    march->toneMapped = false;
    march->blending = Blending::None;
    march->depthTest = false;
    march_ = layer(geometry, march);

    const auto over = [&](const char* name) {
        auto material = ShaderMaterial::create();
        material->name = name;
        material->fog = true;
        material->transparent = true;
        material->blending = Blending::Custom;
        for (const auto uniform : {"fogNear", "fogFar", "fogDensity"}) material->uniforms[uniform].setValue(0.f);
        material->uniforms["fogColor"].setValue(Color());
        return material;
    };

    auto veil = over("ParticleVolumeVeil");
    veil->blendSrc = BlendFactor::Zero;
    veil->blendDst = BlendFactor::SrcColor;
    veil->blendSrcAlpha = BlendFactor::Zero;
    veil->blendDstAlpha = BlendFactor::One;
    veil_ = layer(geometry, veil);

    auto glow = over("ParticleVolumeGlow");
    glow->defines["GLOW"] = "";
    glow->blendSrc = BlendFactor::One;
    glow->blendDst = BlendFactor::One;
    glow->blendSrcAlpha = BlendFactor::OneMinusDstAlpha;
    glow->blendDstAlpha = BlendFactor::One;
    glow_ = layer(geometry, glow);

    setAll("volumeCount", 0);
    setAll("extent", Vector4());
    setAll("boxMin", std::vector<float>{});
    setAll("boxSize", std::vector<Vector3>{});
    setAll("cameraWorld", Matrix4());
    setAll("projectionInverse", Matrix4());

    auto& marching = march->uniforms;
    marching["volumes"].setValue(std::vector<Texture*>{});
    marching["medium"].setValue(std::vector<float>{});
    marching["emission"].setValue(std::vector<float>{});
    marching["sceneDepth"].setValue(static_cast<Texture*>(nullptr));
    marching["hasDepth"].setValue(false);
    marching["airMap"].setValue(static_cast<Texture*>(nullptr));
    marching["airLight"].setValue(Color(0, 0, 0));
    marching["airToMap"].setValue(Matrix3());
    marching["airIntensity"].setValue(1.f);

    for (const auto& mesh : {veil_, glow_}) {
        auto& uniforms = mesh->materialAs<ShaderMaterial>()->uniforms;
        uniforms["marched"].setValue(static_cast<Texture*>(nullptr));
        uniforms["corner"].setValue(Vector2());
        uniforms["picture"].setValue(false);
        uniforms["behind"].setValue(static_cast<Texture*>(nullptr));
    }
}

GLParticleVolumes::~GLParticleVolumes() = default;

void GLParticleVolumes::setAll(const char* name, const UniformValue& value) const {

    for (const auto& mesh : {march_, veil_, glow_}) mesh->materialAs<ShaderMaterial>()->uniforms[name].setValue(value);
}

void GLParticleVolumes::build(int slots) {

    if (slots_ == slots) return;
    slots_ = slots;

    const auto sized = [slots](std::string source) {
        utils::replaceAll(source, "SLOTS", std::to_string(slots));
        utils::replaceAll(source, "STEP_VOXELS", "0.75");
        return source;
    };
    march_->materialAs<ShaderMaterial>()->fragmentShader = sized(std::string(boxesSource) + marchSource);
    for (const auto& mesh : {veil_, glow_}) {
        mesh->materialAs<ShaderMaterial>()->fragmentShader = sized(std::string(boxesSource) + "uniform mat4 projectionMatrix;\n" + overSource);
    }
    for (const auto& mesh : {march_, veil_, glow_}) mesh->material()->needsUpdate();
}

void GLParticleVolumes::clear() {

    fields_.clear();
}

void GLParticleVolumes::add(ParticleField& field, int groupOrder) {

    if (fields_.size() == static_cast<std::size_t>(maxVolumes)) {
        THREEPP_LOG_ONCE(kLogRenderer, Warn) << "More than " << maxVolumes << " density volumes in the scene; the rest are not drawn";
        return;
    }
    if (fields_.empty()) {
        groupOrder_ = groupOrder;
        veil_->renderOrder = glow_->renderOrder = field.renderOrder;
    }
    fields_.push_back(&field);
}

bool GLParticleVolumes::prepare(const Camera& camera) {

    if (fields_.empty()) return false;

    Matrix4 toClip;
    toClip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);

    // The part of the view the boxes cover; all of it when one of them reaches behind the camera.
    Vector4 extent(1.f, 1.f, -1.f, -1.f);
    Vector3 low(1e30f, 1e30f, 1e30f), high(-1e30f, -1e30f, -1e30f);
    bool around = false, ahead = false;
    const auto& m = toClip.elements;
    for (const auto field : fields_) {
        const Vector3 half = halfExtentOf(field->densityRepr());
        const Vector3& centre = field->densityRepr().center;
        for (int k = 0; k < 8; ++k) {
            const Vector3 p(centre.x + (k & 1 ? half.x : -half.x), centre.y + (k & 2 ? half.y : -half.y), centre.z + (k & 4 ? half.z : -half.z));
            low.min(p);
            high.max(p);
            const float w = m[3] * p.x + m[7] * p.y + m[11] * p.z + m[15];
            if (w <= 1e-4f) {
                around = true;
                continue;
            }
            ahead = true;
            const float x = (m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12]) / w;
            const float y = (m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13]) / w;
            extent.set(std::min(extent.x, x), std::min(extent.y, y),
                       std::max(extent.z, x), std::max(extent.w, y));
        }
    }
    if (!ahead) return false;
    if (around) extent.set(-1.f, -1.f, 1.f, 1.f);
    extent.set(std::max(extent.x, -1.f), std::max(extent.y, -1.f),
               std::min(extent.z, 1.f), std::min(extent.w, 1.f));
    if (extent.z <= extent.x || extent.w <= extent.y) return false;

    Vector3 middle;
    middle.addVectors(low, high).multiplyScalar(0.5f).applyMatrix4(toClip);
    z_ = std::isfinite(middle.z) ? middle.z : 0.f;

    const int count = static_cast<int>(fields_.size());
    build(count <= 2 ? 2 : count <= 4 ? 4 : maxVolumes);

    std::vector<float> boxMin, medium, emission;
    std::vector<Vector3> boxSize;
    std::vector<Texture*> volumes;
    for (const auto field : fields_) {
        auto& grid = GLParticleDensity::of(*field);
        grid.update(*field);
        const auto& density = field->densityRepr();
        const Vector3 half = halfExtentOf(density);
        push(boxMin, density.center - half, static_cast<float>(grid.resolution()));
        boxSize.push_back(half * 2.f);
        push(medium, rgb(density.albedo), std::clamp(density.anisotropy, -0.95f, 0.95f));
        emission.insert(emission.end(), {std::max(density.emissiveIntensity, 0.f), density.tempBottomK, density.tempTopK, std::max(density.tempFalloff, 1e-3f)});
        volumes.push_back(grid.texture());
    }
    volumes.resize(static_cast<std::size_t>(slots_), nullptr);

    setAll("volumeCount", count);
    setAll("extent", extent);
    setAll("boxMin", boxMin);
    setAll("boxSize", boxSize);
    setAll("cameraWorld", *camera.matrixWorld);
    setAll("projectionInverse", camera.projectionMatrixInverse);
    auto& uniforms = march_->materialAs<ShaderMaterial>()->uniforms;
    uniforms["medium"].setValue(medium);
    uniforms["emission"].setValue(emission);
    uniforms["volumes"].setValue(volumes);
    return true;
}

void GLParticleVolumes::air(const Air& air) {

    const auto material = march_->materialAs<ShaderMaterial>();
    const bool mapped = air.map != nullptr;
    if (mapped != airMap_) {
        airMap_ = mapped;
        if (mapped) {
            material->defines["AIR_MAP"] = "";
            material->defines["ENVMAP_TYPE_CUBE_UV"] = "";
        } else {
            material->defines.clear();
        }
        material->needsUpdate();
    }
    material->uniforms["airLight"].setValue(air.light);
    material->uniforms["airMap"].setValue(air.map);
    material->uniforms["airToMap"].setValue(air.toMap);
    material->uniforms["airIntensity"].setValue(air.intensity);
}

RenderTarget& GLParticleVolumes::target(int x, int y, int width, int height) {

    const auto w = static_cast<unsigned int>(width), h = static_cast<unsigned int>(height);
    if (!target_) {

        RenderTarget::Options options;
        options.type = Type::HalfFloat;
        options.minFilter = options.magFilter = Filter::Nearest;
        options.depthBuffer = false;
        target_ = RenderTarget::create(w, h, options);
    } else if (target_->width != w || target_->height != h) {

        target_->setSize(w, h);
    }
    for (const auto& mesh : {veil_, glow_}) {
        auto& uniforms = mesh->materialAs<ShaderMaterial>()->uniforms;
        uniforms["marched"].setValue(target_->texture.get());
        uniforms["corner"].setValue(Vector2(static_cast<float>(x), static_cast<float>(y)));
    }
    return *target_;
}

void GLParticleVolumes::depth(Texture* texture) {

    auto& uniforms = march_->materialAs<ShaderMaterial>()->uniforms;
    uniforms["sceneDepth"].setValue(texture);
    uniforms["hasDepth"].setValue(texture != nullptr);
}

void GLParticleVolumes::picture(Texture* texture) {

    for (const auto& mesh : {veil_, glow_}) {
        auto& uniforms = mesh->materialAs<ShaderMaterial>()->uniforms;
        uniforms["picture"].setValue(texture != nullptr);
        uniforms["behind"].setValue(texture);
    }
}
