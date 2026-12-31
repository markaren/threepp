
#include "GLParticleField.hpp"

#include "threepp/core/InstancedBufferGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // The trajectory is particle_emit.comp's and the quad is
    // particlefield_billboard.vert's, expression by expression: one field is at
    // the same places on both backends. KEEP IN SYNC, the hash streams above all.
    constexpr auto vertexSource = R"(

        #include <common>
        #include <logdepthbuf_pars_vertex>

        uniform vec3 spawnCenter;
        uniform vec3 spawnHalf;
        uniform vec3 velocity;
        uniform vec3 accel;
        uniform float speedSpread;
        uniform float lifetime;
        uniform float lifetimeJitter;
        uniform float duty;
        uniform float driftAmp;
        uniform float driftFreq;
        uniform float driftGrowth;
        uniform float driftScale;
        uniform float size;
        uniform float sizeJitter;
        uniform float time;
        uniform float dt;
        uniform int seed;
        uniform bool follow;
        uniform vec2 followCentre;

        uniform vec3 colorHot;
        uniform vec3 colorCool;
        uniform float intensity;
        uniform float fadePower;
        uniform float brightJitter;
        uniform float sizeTaper;
        uniform float stretchOverDt;
        uniform float stretchMax;
        uniform float stretchMaxScreen;
        uniform float nearFade;
        uniform float nearCull;
        uniform bool alphaOver;
        uniform float opacity;

        uniform bool lit;
        uniform float litPhaseG;
        uniform float litAmbient;
        uniform vec3 sunDirection;
        uniform vec3 sunRadiance;
        uniform vec3 ambient;

        #ifdef USE_FOG
            uniform float fogShare;
            #if defined(FOG_LAYER)
                uniform vec4 fogLayer;
                #include <height_fog>
            #elif defined(FOG_EXP2)
                uniform float fogDensity;
            #else
                uniform float fogNear;
                uniform float fogFar;
            #endif
        #endif

        varying vec2 vLocal;
        flat varying vec3 vRadiance;
        flat varying float vCover;
        flat varying vec2 vRot;

        uint hashU(uint x) {
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            x ^= x >> 16;
            return x;
        }

        // [0,1) and [-1,1), one number per slot and stream.
        float rnd01(uint stream) {
            uint slot = uint(gl_InstanceID);
            return float(hashU(slot * 0x9e3779b9u + stream * 0x85ebca6bu + uint(seed)) >> 8) * (1.0 / 16777216.0);
        }
        float rndS(uint stream) { return rnd01(stream) * 2.0 - 1.0; }

        // What a slot keeps through its life.
        vec3 spawn;
        vec3 launch;
        float period;
        float life;
        float birth;
        vec3 phase;
        float driftRate;

        void drawSlot() {
            spawn = spawnCenter + spawnHalf * vec3(rndS(1u), rndS(2u), rndS(3u));
            period = max(lifetime * (1.0 + lifetimeJitter * rndS(4u)), 1e-4);
            life = period * duty;
            launch = velocity + speedSpread * vec3(rndS(5u), rndS(6u), rndS(7u));
            birth = rnd01(0u);
            phase = vec3(rnd01(8u), rnd01(9u), rnd01(10u)) * PI2;
            driftRate = PI2 * driftFreq * (0.75 + 0.5 * rnd01(11u));
        }

        // Where the slot is at time t. `cycle` counts its lives, so two times
        // in different ones are two particles.
        vec3 positionAt(float t, out float cycle, out float age) {
            float u = t / period + birth;
            cycle = floor(u);
            age = (u - cycle) * period;

            vec3 p = spawn + launch * age + (0.5 * age * age) * accel;
            float w = driftRate;
            vec3 q = driftScale > 0.0 ? p * (PI2 / driftScale) : vec3(0.0);
            float grown = mix(1.0, clamp(age / max(life, 1e-4), 0.0, 1.0), driftGrowth);
            vec3 d;
            d.x = 0.62 * sin(w * t + phase.x + q.z) + 0.38 * sin(1.73 * w * t + phase.y - q.x);
            d.y = 0.30 * sin(1.21 * w * t + phase.z + q.x);
            d.z = 0.62 * cos(0.91 * w * t + phase.y + q.x) + 0.38 * sin(1.37 * w * t + phase.z - q.z);
            p += (driftAmp * grown) * d;

            if (follow) {
                vec2 tile = max(2.0 * spawnHalf.xz, vec2(1e-3));
                vec2 low = followCentre - 0.5 * tile;
                p.xz = low + mod(p.xz - low, tile);
            }
            return p;
        }

        void main() {

            drawSlot();

            float cycle, age;
            vec3 local = positionAt(time, cycle, age);
            float ageFrac = clamp(age / max(life, 1e-4), 0.0, 1.0);
            vec3 centre = (modelViewMatrix * vec4(local, 1.0)).xyz;
            float camDist = length(centre);

            float radius = max(size * (1.0 + sizeJitter * rndS(12u)), 0.0);
            radius *= max(1.0 - sizeTaper * ageFrac, 0.0);
            if (nearCull > 0.0) radius *= clamp(camDist / nearCull, 0.0, 1.0);

            // The quad's axes in the view plane: round, or drawn out along the
            // way the particle moved since t - dt.
            vec2 major = vec2(0.0, 1.0);
            float halfMajor = radius;
            if (stretchOverDt > 0.0) {
                float cycleBefore, ageBefore;
                vec3 before = positionAt(time - dt, cycleBefore, ageBefore);
                if (cycleBefore == cycle) {
                    vec2 d = (centre.xy - (modelViewMatrix * vec4(before, 1.0)).xy) * stretchOverDt;
                    float len = length(d);
                    if (len > 1e-7) {
                        major = d / len;
                        halfMajor = radius + min(len, radius * stretchMax);
                    }
                }
            }
            // The streak's cap on screen, a share of the frame's height.
            if (stretchMaxScreen > 0.0 && halfMajor > radius) {
                vec4 c0 = projectionMatrix * vec4(centre, 1.0);
                vec4 c1 = projectionMatrix * vec4(centre + vec3(major * halfMajor, 0.0), 1.0);
                if (c0.w > 1e-4 && c1.w > 1e-4) {
                    vec2 dn = c1.xy / c1.w - c0.xy / c0.w;
                    dn.x *= projectionMatrix[1][1] / max(abs(projectionMatrix[0][0]), 1e-6);
                    float span = length(dn);
                    if (span > stretchMaxScreen) halfMajor = max(radius, halfMajor * (stretchMaxScreen / span));
                }
            }

            float seen = 1.0;
            if (nearFade > 0.0) seen *= clamp(camDist / nearFade, 0.0, 1.0);
            #ifdef USE_FOG
                // fogClear() of fog_pars_fragment, the layer level
                float way = projectionMatrix[2][3] != 0.0 ? length(centre.xyz) : - centre.z;
                #if defined(FOG_LAYER)
                    vec3 eye = projectionMatrix[2][3] != 0.0 ? vec3(0.0) : vec3(centre.xy, 0.0);
                    float fromY = cameraPosition.y + (vec4(eye, 0.0) * viewMatrix).y;
                    float toY = cameraPosition.y + (vec4(centre.xyz, 0.0) * viewMatrix).y;
                    float clear = exp(- heightFogAirLegOpticalDepth(fromY, toY, way, fogLayer.x, fogLayer.y, fogLayer.z, fogLayer.w));
                #elif defined(FOG_EXP2)
                    float clear = exp(- min(fogDensity * way, 80.0));
                #else
                    float clear = exp(- min(way / max(fogFar - fogNear, 1e-4), 80.0));
                #endif
                // pow(0, 0) is undefined
                if (fogShare > 0.0) seen *= pow(max(clear, 1e-30), fogShare);
            #endif

            // A slot between two lives is a quad of no size.
            vLocal = vec2((gl_VertexID & 1) != 0 ? 1.0 : -1.0, (gl_VertexID & 2) != 0 ? 1.0 : -1.0);
            vec3 corner = centre;
            if (age < life && seen > 0.0) {
                vec2 minor = vec2(- major.y, major.x);
                corner.xy += vLocal.x * radius * minor + vLocal.y * halfMajor * major;
            }
            gl_Position = projectionMatrix * vec4(corner, 1.0);
            #include <logdepthbuf_vertex>

            vec3 light = vec3(1.0);
            if (lit) {
                // One Henyey-Greenstein lobe about the sun: spray flares when
                // looked through toward it.
                vec3 ray = camDist > 1e-6 ? centre / camDist : vec3(0.0, 0.0, -1.0);
                float towardSun = clamp(dot(ray, (viewMatrix * vec4(sunDirection, 0.0)).xyz), -1.0, 1.0);
                float g = litPhaseG;
                float lobe = (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * towardSun, 1e-4), 1.5);
                light = ambient + vec3(litAmbient) + sunRadiance * lobe;
            }

            float cooled = clamp(ageFrac + 0.40 * (rnd01(24u) - 0.5), 0.0, 1.0);
            float fade = fadePower > 0.0 ? pow(max(1.0 - ageFrac, 0.0), fadePower) : 1.0;
            float bright = intensity * max(1.0 + brightJitter * rndS(23u), 0.0);
            vRadiance = mix(colorHot, colorCool, cooled) * light * bright;

            // A sprite that covers fades by letting more through, one that adds by adding less.
            vRot = vec2(1.0, 0.0);
            if (alphaOver) {
                vCover = opacity * fade * seen;
                float turn = rnd01(31u) * PI2;
                vRot = vec2(cos(turn), sin(turn));
            } else {
                vCover = 1.0;
                vRadiance *= fade * seen;
            }
        }
)";

    // particlefield_billboard.frag's sprite, tone-mapped and encoded where it is drawn.
    constexpr auto fragmentSource = R"(

        #include <common>
        #include <logdepthbuf_pars_fragment>

        uniform sampler2D map;
        uniform bool mapIsSrgb;
        uniform float softness;
        uniform float coreWeight;
        uniform bool alphaOver;

        varying vec2 vLocal;
        flat varying vec3 vRadiance;
        flat varying float vCover;
        flat varying vec2 vRot;

        void main() {

            #include <logdepthbuf_fragment>

            float r = length(vLocal);
            vec2 turned = vec2(vRot.x * vLocal.x - vRot.y * vLocal.y, vRot.y * vLocal.x + vRot.x * vLocal.y);
            vec4 texel = texture2D(map, turned * 0.5 + 0.5);
            if (mapIsSrgb) texel = sRGBToLinear(texel);

            float cover = 1.0;
            vec3 radiance = vRadiance * texel.rgb;
            if (alphaOver) {
                // The texture is the shape; the feather keeps one without from being a square.
                float edge = max(abs(turned.x), abs(turned.y));
                cover = texel.a * vCover * (1.0 - smoothstep(0.82, 1.0, edge));
                if (cover <= 0.0) discard;
            } else {
                if (r >= 1.0) discard;
                float t = 1.0 - r;
                radiance *= (pow(t, mix(4.0, 1.2, softness)) + coreWeight * pow(t, 9.0)) * texel.a;
            }

            gl_FragColor = vec4(radiance, 1.0);
            #include <tonemapping_fragment>
            #include <encodings_fragment>
            gl_FragColor = vec4(gl_FragColor.rgb * cover, cover);
        }
)";

    std::shared_ptr<Texture> plainWhite() {

        auto texture = DataTexture::create(std::vector<unsigned char>{255, 255, 255, 255}, 1, 1);
        texture->needsUpdate();
        return texture;
    }

    // Four corners in one point: the shader spreads them by their index, and a
    // pass that draws the scene in another material draws nothing.
    std::shared_ptr<InstancedBufferGeometry> quad() {

        auto geometry = InstancedBufferGeometry::create();
        geometry->setIndex(std::vector<unsigned int>{0, 1, 2, 2, 1, 3});
        geometry->setAttribute("position", FloatBufferAttribute::create(std::vector<float>(12, 0.f), 3));
        return geometry;
    }

    Vector3 rgb(const Color& c) { return {c.r, c.g, c.b}; }

    float unit(float v) { return std::clamp(v, 0.f, 1.f); }

    void set(UniformMap& uniforms, const std::string& name, UniformValue value) {

        uniforms[name].setValue(std::move(value));
    }

}// namespace

bool GLParticleField::draws(const ParticleField& field) {

    return field.config().ownership == ParticleField::Ownership::Renderer && !field.gridLiquid().enabled &&
           field.billboardRepr().enabled && field.liveCount() > 0;
}

GLParticleField& GLParticleField::of(ParticleField& field) {

    if (const auto mine = dynamic_cast<GLParticleField*>(field.standIn.get())) return *mine;

    auto made = std::make_shared<GLParticleField>();
    auto& result = *made;
    field.standIn = std::move(made);
    return result;
}

void GLParticleField::update(const ParticleField& field) {

    if (!sprites_) {

        auto material = ShaderMaterial::create();
        material->vertexShader = vertexSource;
        material->fragmentShader = fragmentSource;
        material->fog = true;
        material->transparent = true;
        material->depthWrite = false;
        material->side = Side::Double;
        material->forceSinglePass = true;
        material->blending = Blending::Custom;
        material->blendSrc = BlendFactor::One;
        auto& uniforms = material->uniforms;
        for (const auto name : {"fogNear", "fogFar", "fogDensity"}) set(uniforms, name, 0.f);
        set(uniforms, "fogColor", Color());
        set(uniforms, "sunDirection", Vector3(0.f, 1.f, 0.f));
        set(uniforms, "sunRadiance", Vector3());
        set(uniforms, "ambient", Vector3());

        sprites_ = Mesh::create(quad(), material);
        sprites_->frustumCulled = false;
        sprites_->matrixAutoUpdate = false;
        sprites_->onBeforeRender = [](void* renderer, Object3D*, Camera*, BufferGeometry*, Material* material, std::optional<GeometryGroup>) {
            const bool over = material->blendDst == BlendFactor::OneMinusSrcAlpha;
            // Additive sprites sum in a linear target. In a picture, whose
            // values are tone-mapped and encoded, plain addition overshoots:
            // there they screen, as the Vulkan renderer lays its sprites in.
            const auto target = static_cast<GLRenderer*>(renderer)->getRenderTarget();
            const bool picture = !target || target->displayTarget;
            if (!over) material->blendDst = picture ? BlendFactor::OneMinusSrcColor : BlendFactor::One;
        };
    }

    const auto& emitter = field.emitter();
    const auto& look = field.billboardRepr();
    const auto& proxy = field.meshRepr();
    const Matrix4& world = *field.matrixWorld;

    sprites_->matrixWorld->copy(world);
    sprites_->renderOrder = field.renderOrder;
    static_cast<InstancedBufferGeometry&>(*sprites_->geometry()).instanceCount = field.liveCount();

    const auto material = sprites_->materialAs<ShaderMaterial>();
    if (look.alphaOver) {
        material->blendDst = BlendFactor::OneMinusSrcAlpha;
        material->blendSrcAlpha = BlendFactor::One;
    } else {
        if (material->blendDst == BlendFactor::OneMinusSrcAlpha) material->blendDst = BlendFactor::One;
        material->blendSrcAlpha = BlendFactor::Zero;
    }
    material->blendDstAlpha = look.alphaOver ? BlendFactor::OneMinusSrcAlpha : BlendFactor::One;

    auto& uniforms = material->uniforms;
    set(uniforms, "spawnCenter", emitter.spawnCenter);
    set(uniforms, "spawnHalf", emitter.spawnHalfExtent);
    set(uniforms, "velocity", emitter.velocity + emitter.wind);
    set(uniforms, "accel", emitter.accel);
    set(uniforms, "speedSpread", std::max(emitter.speedSpread, 0.f));
    set(uniforms, "lifetime", std::max(emitter.lifetime, 1e-3f));
    set(uniforms, "lifetimeJitter", unit(emitter.lifetimeJitter));
    set(uniforms, "duty", std::clamp(emitter.dutyCycle, 1e-3f, 1.f));
    set(uniforms, "driftAmp", emitter.driftAmplitude);
    set(uniforms, "driftFreq", emitter.driftFrequency);
    set(uniforms, "driftGrowth", unit(emitter.driftGrowth));
    set(uniforms, "driftScale", emitter.driftScale);
    set(uniforms, "time", field.emitterTime());
    set(uniforms, "dt", field.emitterDt());
    // The bits are the seed; the shader reads them unsigned.
    set(uniforms, "seed", static_cast<int>(emitter.seed));
    set(uniforms, "follow", emitter.follow);
    const Vector3& centre = field.followCenter();
    set(uniforms, "followCentre", Vector2(centre.x - world.elements[12], centre.z - world.elements[14]));

    const bool ownRadius = field.config().wSemantic == ParticleField::WSemantic::Radius;
    const float scale = std::max(look.sizeScale, 0.f);
    set(uniforms, "size", scale * (ownRadius ? std::max(emitter.size, 0.f) : field.config().uniformRadius));
    set(uniforms, "sizeJitter", ownRadius ? unit(emitter.sizeJitter) : 0.f);
    set(uniforms, "sizeTaper", unit(look.sizeTaper));
    // The quads are drawn at every distance, near ones in place of the proxies
    // and shrunk toward the lens as those would be.
    set(uniforms, "nearCull", proxy.enabled ? proxy.nearCull : 0.f);

    set(uniforms, "colorHot", rgb(look.colorHot));
    set(uniforms, "colorCool", rgb(look.colorCool));
    set(uniforms, "intensity", std::max(look.intensity, 0.f));
    set(uniforms, "softness", unit(look.softness));
    set(uniforms, "coreWeight", std::max(look.coreWeight, 0.f));
    set(uniforms, "fadePower", std::max(look.fadePower, 0.f));
    set(uniforms, "brightJitter", unit(look.brightJitter));
    set(uniforms, "nearFade", look.nearFade);
    set(uniforms, "fogShare", std::max(look.fog, 0.f));
    const float dt = field.emitterDt();
    set(uniforms, "stretchOverDt", look.stretchSeconds > 0.f && dt > 1e-6f ? look.stretchSeconds / dt : 0.f);
    set(uniforms, "stretchMax", std::max(look.stretchMax, 0.f));
    set(uniforms, "stretchMaxScreen", look.stretchMaxScreen);

    set(uniforms, "alphaOver", look.alphaOver);
    set(uniforms, "opacity", unit(look.opacity));
    set(uniforms, "lit", look.lit);
    set(uniforms, "litPhaseG", std::clamp(look.litPhaseG, -0.95f, 0.95f));
    set(uniforms, "litAmbient", std::max(look.litAmbient, 0.f));

    if (!look.texture && !white_) white_ = plainWhite();
    Texture* map = look.texture ? look.texture.get() : white_.get();
    set(uniforms, "map", map);
    set(uniforms, "mapIsSrgb", map->colorSpace == ColorSpace::sRGB);
}

void GLParticleField::light(const std::vector<Light*>& lights, bool legacyLights) {

    if (!sprites_) return;

    DirectionalLight* sun = nullptr;
    float strongest = 0.f;
    Vector3 ambient;
    for (const auto light : lights) {
        const Vector3 radiance = rgb(light->color) * light->intensity;
        if (const auto directional = light->as<DirectionalLight>()) {
            const float strength = std::max({radiance.x, radiance.y, radiance.z});
            if (strength > strongest) {
                strongest = strength;
                sun = directional;
            }
        } else if (light->is<AmbientLight>()) {
            ambient += radiance;
        } else if (const auto hemisphere = light->as<HemisphereLight>()) {
            ambient += (radiance + rgb(hemisphere->groundColor) * light->intensity) * 0.5f;
        }
    }
    // These are irradiance, and a sprite takes radiance.
    if (!legacyLights) ambient.multiplyScalar(1.f / math::PI);

    auto& uniforms = sprites_->materialAs<ShaderMaterial>()->uniforms;
    set(uniforms, "ambient", ambient);
    set(uniforms, "sunRadiance", sun ? rgb(sun->color) * sun->intensity : Vector3());
    if (sun) {
        Vector3 from, to;
        from.setFromMatrixPosition(*sun->matrixWorld);
        to.setFromMatrixPosition(*sun->target().matrixWorld);
        set(uniforms, "sunDirection", Vector3().subVectors(from, to).normalize());
    }
}
