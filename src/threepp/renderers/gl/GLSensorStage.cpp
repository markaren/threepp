
#include "threepp/renderers/gl/GLSensorStage.hpp"

#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector4.hpp"
#include "threepp/postprocessing/Pass.hpp"
#include "threepp/textures/FramebufferTexture.hpp"

using namespace threepp;
using namespace threepp::gl;

namespace {

    // A port of src/threepp/renderers/vulkan/shaders/sensor_image.comp (and
    // its lens_distortion.glsl / sensor_noise.glsl), without the rolling
    // shutter and the fisheye side-view rig. KEEP IN STEP with those: the same
    // constants, the same order and the same hash streams, so the two backends
    // turn the same finished frame into the same sensor image.
    //
    // ORDER, per output (sensor) pixel: chromatic aberration (red / blue at a
    // magnified position about the principal point), the lens map (sensor
    // position -> ideal pinhole uv, then into the overscanned source), sample,
    // vignetting in linear light, noise on that reduced signal.
    //
    // All the maths runs in TOP-LEFT image coordinates, as on Vulkan: pixel
    // (x, y) has y counted from the top, uv = (pixel + 0.5) / size. The GL
    // framebuffer and the snapshot texture are bottom-row-first, so the pixel
    // is flipped on the way in (gl_FragCoord) and the uv on the way out
    // (sampleTop); without that, tangential distortion, an off-centre sensor
    // and the noise pattern would come out mirrored.
    const char* kFragment = R"(
        uniform sampler2D tSnapshot;
        uniform vec4  sViewport;     // sensor rect: x, y (bottom-left), width, height, framebuffer pixels
        uniform int   sFlags;
        uniform int   sLensModel;
        uniform vec4  sNormK;        // (fx/W, fy/H, cx/W, cy/H), top-left edge origin
        uniform vec4  sRadial;       // k1..k4
        uniform vec2  sTangential;   // p1, p2
        uniform float sOverscan;
        uniform int   sFrameSeed;    // uint bits
        uniform float sFullWell;
        uniform float sReadNoise;
        uniform float sDarkElectrons;
        uniform float sPrnu;
        uniform float sIsoGain;
        uniform float sVigNatural;
        uniform float sVigMechanical;
        uniform float sVigRadius;
        uniform float sCaRed;
        uniform float sCaBlue;

        #define SENSOR_FLAG_DISTORT  1u
        #define SENSOR_FLAG_NOISE    2u
        #define SENSOR_FLAG_VIGNETTE 8u
        #define SENSOR_FLAG_CHROMA   16u

        // ── lens_distortion.glsl ──────────────────────────────────────────
        #define LENS_MODEL_BROWNCONRADY  1
        #define LENS_MODEL_FISHEYE       2
        #define LENS_INVERSE_ITERATIONS  20

        vec2 lensUndistort(int model, vec4 radial, vec2 tangential, vec2 pd) {
            if (model == LENS_MODEL_BROWNCONRADY) {
                vec2 p = pd;
                for (int i = 0; i < LENS_INVERSE_ITERATIONS; ++i) {
                    float r2  = dot(p, p);
                    float rad = 1.0 + r2 * (radial.x + r2 * (radial.y + r2 * radial.z));
                    float inv = abs(rad) > 1e-6 ? 1.0 / rad : 1.0;
                    vec2  d   = vec2(
                        2.0 * tangential.x * p.x * p.y + tangential.y * (r2 + 2.0 * p.x * p.x),
                        tangential.x * (r2 + 2.0 * p.y * p.y) + 2.0 * tangential.y * p.x * p.y);
                    p = (pd - d) * inv;
                }
                return p;
            } else if (model == LENS_MODEL_FISHEYE) {
                float rd = length(pd);
                if (rd < 1e-8) return pd;
                float th = rd;
                for (int i = 0; i < LENS_INVERSE_ITERATIONS; ++i) {
                    float t2   = th * th;
                    float poly = 1.0 + t2 * (radial.x + t2 * (radial.y + t2 * (radial.z + t2 * radial.w)));
                    float f    = th * poly - rd;
                    float df   = 1.0 + t2 * (3.0 * radial.x + t2 * (5.0 * radial.y +
                                         t2 * (7.0 * radial.z + t2 * 9.0 * radial.w)));
                    if (abs(df) < 1e-6) break;
                    th -= f / df;
                }
                const float kMaxTheta = 1.55334;// ~89 degrees
                th = clamp(th, -kMaxTheta, kMaxTheta);
                return pd * (tan(th) / rd);
            }
            return pd;
        }

        // ── sensor_noise.glsl ─────────────────────────────────────────────
        uint sensorHash(uint v) {
            v = v * 747796405u + 2891336453u;
            uint w = ((v >> ((v >> 28) + 4u)) ^ v) * 277803737u;
            return (w >> 22) ^ w;
        }

        uint sensorHash3(uvec2 px, uint seed) {
            return sensorHash(px.x ^ sensorHash(px.y ^ sensorHash(seed)));
        }

        float sensorUnit(uint h) {
            return (float(h & 0x00FFFFFFu) + 0.5) * (1.0 / 16777216.0);
        }

        vec2 sensorGauss2(uint h0, uint h1) {
            float u1 = sensorUnit(h0);
            float u2 = sensorUnit(h1);
            float r  = sqrt(-2.0 * log(u1));
            float th = 6.28318530718 * u2;
            return vec2(r * cos(th), r * sin(th));
        }

        // The finished frame is display-referred: sRGB-encoded unless the
        // renderer's outputColorSpace is linear, where it already is linear.
        float srgbToLinear1(float c) {
        #ifdef SENSOR_LINEAR_OUTPUT
            return c;
        #else
            return c <= 0.04045 ? c * (1.0 / 12.92) : pow((c + 0.055) * (1.0 / 1.055), 2.4);
        #endif
        }
        float linearToSrgb1(float c) {
        #ifdef SENSOR_LINEAR_OUTPUT
            return c;
        #else
            return c <= 0.0031308 ? c * 12.92 : 1.055 * pow(c, 1.0 / 2.4) - 0.055;
        #endif
        }

        vec3 applySensorNoise(vec3 color, uvec2 px, uint frameSeed,
                              float fullWell, float readNoise, float darkElectrons,
                              float prnu, float isoGain) {
            fullWell = max(fullWell, 1.0);
            isoGain  = max(isoGain, 1e-3);

            float prnuGain = 1.0;
            if (prnu > 0.0) {
                vec2 gf = sensorGauss2(sensorHash3(px, 0x9E3779B9u), sensorHash3(px, 0x85EBCA6Bu));
                prnuGain = max(0.0, 1.0 + prnu * gf.x);
            }

            vec3 outColor;
            for (int ch = 0; ch < 3; ++ch) {
                float lin = srgbToLinear1(clamp(color[ch], 0.0, 1.0));

                float e = lin * fullWell / isoGain;
                e *= prnuGain;

                uint  s  = frameSeed * 3u + uint(ch);
                vec2  g0 = sensorGauss2(sensorHash3(px, s), sensorHash3(px, s ^ 0xC2B2AE35u));
                vec2  g1 = sensorGauss2(sensorHash3(px, s ^ 0x27D4EB2Fu), sensorHash3(px, s ^ 0x165667B1u));

                e += sqrt(max(e, 0.0)) * g0.x;
                e += sqrt(max(darkElectrons, 0.0)) * g0.y;
                e += readNoise * g1.x;
                e = max(e, 0.0);

                outColor[ch] = linearToSrgb1(clamp(e * isoGain / fullWell, 0.0, 1.0));
            }
            return outColor;
        }

        // ── sensor_image.comp ─────────────────────────────────────────────
        // The snapshot at a top-left-origin uv, clamped to the frame (a ray
        // outside what was rendered reads the nearest edge).
        vec4 sampleTop(vec2 uv) {
            vec2 c = clamp(uv, vec2(0.0), vec2(1.0));
            return textureLod(tSnapshot, vec2(c.x, 1.0 - c.y), 0.0);
        }

        vec2 idealUv(vec2 uv) {
            vec2 srcUv = uv;
            if ((uint(sFlags) & SENSOR_FLAG_DISTORT) != 0u) {
                vec2 pd = (uv - sNormK.zw) / sNormK.xy;
                vec2 p  = lensUndistort(sLensModel, sRadial, sTangential, pd);
                srcUv = p * sNormK.xy + sNormK.zw;
                if (sOverscan != 1.0) {
                    srcUv = sNormK.zw + (srcUv - sNormK.zw) / sOverscan;
                }
            }
            return srcUv;
        }

        vec3 applyVignette(vec3 color, vec2 uv) {
            vec2  size = sViewport.zw;
            vec2  t    = (uv - sNormK.zw) / sNormK.xy;
            float c2   = 1.0 / (1.0 + dot(t, t));
            vec2  dpx  = (uv - sNormK.zw) * size;
            vec2  far  = max(sNormK.zw, vec2(1.0) - sNormK.zw) * size;
            float rho  = length(dpx) / max(length(far), 1e-6);
            float v    = mix(1.0, c2 * c2, sVigNatural) *
                         (1.0 - sVigMechanical * smoothstep(sVigRadius, 1.0, rho));
            vec3 o;
            for (int ch = 0; ch < 3; ++ch) {
                o[ch] = linearToSrgb1(srgbToLinear1(clamp(color[ch], 0.0, 1.0)) * v);
            }
            return o;
        }

        void main() {
            uint flags = uint(sFlags);
            ivec2 local = ivec2(floor(gl_FragCoord.xy - sViewport.xy));
            int   W = int(sViewport.z), H = int(sViewport.w);
            // The pixel in image coordinates: rows counted from the TOP.
            uvec2 px = uvec2(uint(clamp(local.x, 0, W - 1)), uint(clamp(H - 1 - local.y, 0, H - 1)));

            vec2 texel = 1.0 / vec2(float(W), float(H));
            vec2 uv    = (vec2(px) + 0.5) * texel;
            bool chroma = (flags & SENSOR_FLAG_CHROMA) != 0u;
            vec2 uvR = sNormK.zw + (uv - sNormK.zw) / (1.0 + sCaRed);
            vec2 uvB = sNormK.zw + (uv - sNormK.zw) / (1.0 + sCaBlue);

            vec4 g   = sampleTop(idealUv(uv));
            vec3 res = g.rgb;
            if (chroma) {
                res.r = sampleTop(idealUv(uvR)).r;
                res.b = sampleTop(idealUv(uvB)).b;
            }

            if ((flags & SENSOR_FLAG_VIGNETTE) != 0u) res = applyVignette(res, uv);

            if ((flags & SENSOR_FLAG_NOISE) != 0u) {
                res = applySensorNoise(res, px, uint(sFrameSeed), sFullWell, sReadNoise,
                                       sDarkElectrons, sPrnu, sIsoGain);
            }

            gl_FragColor = vec4(clamp(res, 0.0, 1.0), g.a);
        })";

    const char* kVertex = R"(
        void main() {
            gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
        })";

    constexpr int kFlagDistort = 1;
    constexpr int kFlagNoise = 2;
    constexpr int kFlagVignette = 8;
    constexpr int kFlagChroma = 16;

    // Vulkan's default exposure (ExposureState: 1/125 s, ISO 100). GL has no
    // physical camera, so dark current integrates over this shutter and the
    // ISO gain is 1, which is what a default Vulkan renderer uses too.
    constexpr float kShutterSeconds = 1.f / 125.f;
    constexpr float kIsoGain = 1.f;

}// namespace

GLSensorStage::GLSensorStage() = default;

GLSensorStage::~GLSensorStage() {

    if (snapshot_) snapshot_->dispose();
}

void GLSensorStage::ensureMaterial() {

    if (material_) return;

    material_ = ShaderMaterial::create();
    material_->name = "SensorStage";
    material_->uniforms = UniformMap{
            {"tSnapshot", Uniform()},
            {"sViewport", Uniform(Vector4())},
            {"sFlags", Uniform(0)},
            {"sLensModel", Uniform(0)},
            {"sNormK", Uniform(Vector4())},
            {"sRadial", Uniform(Vector4())},
            {"sTangential", Uniform(Vector2())},
            {"sOverscan", Uniform(1.f)},
            {"sFrameSeed", Uniform(0)},
            {"sFullWell", Uniform(1.f)},
            {"sReadNoise", Uniform(0.f)},
            {"sDarkElectrons", Uniform(0.f)},
            {"sPrnu", Uniform(0.f)},
            {"sIsoGain", Uniform(1.f)},
            {"sVigNatural", Uniform(0.f)},
            {"sVigMechanical", Uniform(0.f)},
            {"sVigRadius", Uniform(0.f)},
            {"sCaRed", Uniform(0.f)},
            {"sCaBlue", Uniform(0.f)}};
    material_->vertexShader = kVertex;
    material_->fragmentShader = kFragment;
    // Writes every pixel of the sensor rect as it is: no blending, no depth,
    // no tone map, no output encode (the snapshot already carries both).
    material_->toneMapped = false;
    material_->depthTest = false;
    material_->depthWrite = false;
    material_->blending = Blending::None;
    material_->transparent = false;
    material_->fog = false;

    quad_ = std::make_unique<FullScreenQuad>(material_);
}

Texture& GLSensorStage::snapshot(int width, int height, bool& resized) {

    resized = false;
    if (!snapshot_ || snapW_ != width || snapH_ != height) {

        if (snapshot_) snapshot_->dispose();
        auto tex = FramebufferTexture::create(static_cast<unsigned int>(width), static_cast<unsigned int>(height));
        // Raw display-referred bytes, sampled bilinearly as on Vulkan (an
        // UNORM snapshot of the swapchain): the shader decodes them itself.
        tex->colorSpace = ColorSpace::NoColorSpace;
        tex->magFilter = Filter::Linear;
        tex->minFilter = Filter::Linear;
        tex->wrapS = TextureWrapping::ClampToEdge;
        tex->wrapT = TextureWrapping::ClampToEdge;
        snapshot_ = tex;
        snapW_ = width;
        snapH_ = height;
        resized = true;
    }
    return *snapshot_;
}

FullScreenQuad& GLSensorStage::prepare(const Frame& frame) {

    ensureMaterial();

    const bool linear = frame.outputColorSpace != ColorSpace::sRGB;
    if (linear != builtLinear_) {
        builtLinear_ = linear;
        if (linear) material_->defines["SENSOR_LINEAR_OUTPUT"] = "";
        else material_->defines.erase("SENSOR_LINEAR_OUTPUT");
        material_->needsUpdate();
    }

    auto& u = material_->uniforms;
    int flags = 0;
    if (frame.perspective && lens.active()) flags |= kFlagDistort;
    if (frame.perspective && vignetting.enabled) flags |= kFlagVignette;
    if (frame.perspective && aberration.enabled) flags |= kFlagChroma;
    if (noise.enabled) flags |= kFlagNoise;

    u.at("tSnapshot").setValue(snapshot_.get());
    u.at("sViewport").value<Vector4>().set(static_cast<float>(frame.viewportX), static_cast<float>(frame.viewportY),
                                           static_cast<float>(frame.width), static_cast<float>(frame.height));
    u.at("sFlags").setValue(flags);
    u.at("sNormK").value<Vector4>().set(frame.normK[0], frame.normK[1], frame.normK[2], frame.normK[3]);

    if (flags & kFlagDistort) {
        u.at("sLensModel").setValue(static_cast<int>(lens.model));
        u.at("sRadial").value<Vector4>().set(lens.k1, lens.k2, lens.k3, lens.k4);
        u.at("sTangential").value<Vector2>().set(lens.p1, lens.p2);
        u.at("sOverscan").setValue(effectiveOverscan(frame.perspective));
    }
    if (flags & kFlagVignette) {
        u.at("sVigNatural").setValue(vignetting.natural);
        u.at("sVigMechanical").setValue(vignetting.mechanical);
        u.at("sVigRadius").setValue(vignetting.radius);
    }
    u.at("sCaRed").setValue((flags & kFlagChroma) ? aberration.red : 0.f);
    u.at("sCaBlue").setValue((flags & kFlagChroma) ? aberration.blue : 0.f);

    if (flags & kFlagNoise) {
        const uint32_t seed = sensormodel::frameSeed(noise.seed, noiseFrame);
        u.at("sFrameSeed").setValue(static_cast<int>(seed));
        u.at("sFullWell").setValue(noise.fullWellElectrons);
        u.at("sReadNoise").setValue(noise.readNoiseElectrons);
        u.at("sDarkElectrons").setValue(noise.darkCurrentElectronsPerSec * kShutterSeconds);
        u.at("sPrnu").setValue(noise.prnuPercent * 0.01f);
        u.at("sIsoGain").setValue(kIsoGain);
        ++noiseFrame;
    }

    return *quad_;
}
