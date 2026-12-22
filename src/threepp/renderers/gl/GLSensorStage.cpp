
#include "threepp/renderers/gl/GLSensorStage.hpp"

#include "threepp/renderers/gl/GLLog.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/materials/ShaderMaterial.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector4.hpp"
#include "threepp/postprocessing/Pass.hpp"
#include "threepp/renderers/RenderTarget.hpp"
#include "threepp/textures/FramebufferTexture.hpp"

#include <algorithm>

using namespace threepp;
using namespace threepp::gl;

namespace {

    // A port of src/threepp/renderers/vulkan/shaders/sensor_image.comp (and
    // its lens_distortion.glsl / sensor_noise.glsl), fisheye rig included,
    // without the rolling shutter. KEEP IN STEP with those: the same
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
    // (sampleTop, tapTop); without that, tangential distortion, an
    // off-centre sensor and the noise pattern would come out mirrored. The
    // fisheye rig's face targets are bottom-row-first too: the Catmull-Rom
    // weights are worked out in top-left uv, exactly as Vulkan's, and only
    // each bilinear tap is flipped.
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
        uniform float sSoftSigma;

        // The fisheye rig (LensRig.hpp): up to four side views for the
        // directions the primary's frame does not hold. A face that is not in
        // sFaceMask is bound to the snapshot and never read.
        uniform sampler2D tFace0;
        uniform sampler2D tFace1;
        uniform sampler2D tFace2;
        uniform sampler2D tFace3;
        uniform int   sFaceMask;
        uniform vec2  sRigMargin;    // the primary's margin in uv
        uniform vec4  sFaceRect0;    // (u0, v0, 1/(u1-u0), 1/(v1-v0)) in the face's tan units
        uniform vec4  sFaceRect1;
        uniform vec4  sFaceRect2;
        uniform vec4  sFaceRect3;

        #define SENSOR_FLAG_DISTORT  1u
        #define SENSOR_FLAG_NOISE    2u
        #define SENSOR_FLAG_RIG      4u
        #define SENSOR_FLAG_VIGNETTE 8u
        #define SENSOR_FLAG_CHROMA   16u
        #define SENSOR_FLAG_SOFT     64u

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

        // Fisheye pixel (normalized, distorted) -> unit ray direction in image
        // coordinates (x right, y down, z forward). Twin of
        // lensrig::fisheyeDirection: not bound to theta < 90 degrees.
        #define LENS_RIG_MAX_THETA 2.96706

        vec3 fisheyeDirection(vec4 radial, vec2 pd) {
            float rd = length(pd);
            if (rd < 1e-8) return vec3(0.0, 0.0, 1.0);
            float th = rd;
            for (int i = 0; i < LENS_INVERSE_ITERATIONS; ++i) {
                float t2   = th * th;
                float poly = 1.0 + t2 * (radial.x + t2 * (radial.y + t2 * (radial.z + t2 * radial.w)));
                float f    = th * poly - rd;
                if (abs(f) <= 1e-7 * rd) break;// converged (3-4 steps)
                float df   = 1.0 + t2 * (3.0 * radial.x + t2 * (5.0 * radial.y +
                                         t2 * (7.0 * radial.z + t2 * 9.0 * radial.w)));
                if (abs(df) < 1e-6) break;
                th -= f / df;
            }
            th = clamp(th, 0.0, LENS_RIG_MAX_THETA);
            return vec3(pd * (sin(th) / rd), cos(th));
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

        // ── The fisheye rig (sensor_image.comp's rigSample) ───────────────
        // Must match lensrig::kBasis.
        const vec3 kFaceR[4]  = vec3[4](vec3(0, 0, -1), vec3(0, 0, 1), vec3(1, 0, 0), vec3(1, 0, 0));
        const vec3 kFaceDn[4] = vec3[4](vec3(0, 1, 0), vec3(0, 1, 0), vec3(0, 0, -1), vec3(0, 0, 1));
        const vec3 kFaceF[4]  = vec3[4](vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0));

        // One bilinear tap at a TOP-LEFT uv of a bottom-row-first texture.
        vec3 tapTop(sampler2D tex, vec2 uv) {
            return textureLod(tex, vec2(uv.x, 1.0 - uv.y), 0.0).rgb;
        }

        // Catmull-Rom bicubic in 9 bilinear taps, at a top-left uv: Vulkan's
        // sampleCatmullRom with the flip inside each tap, so the weights and
        // tap positions are Vulkan's own. Its lobes can overshoot; the caller
        // clamps.
        vec3 sampleCatmullRom(sampler2D tex, vec2 uv) {
            vec2 size = vec2(textureSize(tex, 0));
            vec2 pos  = uv * size;
            vec2 t1   = floor(pos - 0.5) + 0.5;
            vec2 f    = pos - t1;
            vec2 w0   = f * (-0.5 + f * (1.0 - 0.5 * f));
            vec2 w1   = 1.0 + f * f * (-2.5 + 1.5 * f);
            vec2 w2   = f * (0.5 + f * (2.0 - 1.5 * f));
            vec2 w3   = f * f * (-0.5 + 0.5 * f);
            vec2 w12  = w1 + w2;
            vec2 p0   = (t1 - 1.0) / size;
            vec2 p3   = (t1 + 2.0) / size;
            vec2 p12  = (t1 + w2 / w12) / size;
            vec3 r = vec3(0.0);
            r += tapTop(tex, vec2(p0.x, p0.y)) * (w0.x * w0.y);
            r += tapTop(tex, vec2(p12.x, p0.y)) * (w12.x * w0.y);
            r += tapTop(tex, vec2(p3.x, p0.y)) * (w3.x * w0.y);
            r += tapTop(tex, vec2(p0.x, p12.y)) * (w0.x * w12.y);
            r += tapTop(tex, vec2(p12.x, p12.y)) * (w12.x * w12.y);
            r += tapTop(tex, vec2(p3.x, p12.y)) * (w3.x * w12.y);
            r += tapTop(tex, vec2(p0.x, p3.y)) * (w0.x * w3.y);
            r += tapTop(tex, vec2(p12.x, p3.y)) * (w12.x * w3.y);
            r += tapTop(tex, vec2(p3.x, p3.y)) * (w3.x * w3.y);
            return r;
        }

        // Constant sampler indices only (GLSL 330): an if-chain, as Vulkan's.
        vec3 sampleFace(int f, vec2 uv) {
            if (f == 0) return sampleCatmullRom(tFace0, uv);
            if (f == 1) return sampleCatmullRom(tFace1, uv);
            if (f == 2) return sampleCatmullRom(tFace2, uv);
            return sampleCatmullRom(tFace3, uv);
        }

        vec4 faceRect(int f) {
            if (f == 0) return sFaceRect0;
            if (f == 1) return sFaceRect1;
            if (f == 2) return sFaceRect2;
            return sFaceRect3;
        }

        // The rig's colour for one output uv: the pixel's ray, then the view
        // that holds it, the primary while the ray lands inside its frame,
        // else the side face whose side of the primary frustum it leaves
        // through. Twin of lensrig::owner.
        vec3 rigSample(vec2 uv) {
            vec2 pd  = (uv - sNormK.zw) / sNormK.xy;
            vec3 d   = fisheyeDirection(sRadial, pd);
            vec2 fxy = sNormK.xy, cxy = sNormK.zw;
            vec2 srcUv = uv;
            if (d.z > 1e-6) {
                srcUv = d.xy / d.z * fxy + cxy;
            }
            bool inPrimary = d.z > 1e-6 && all(greaterThanEqual(srcUv, sRigMargin)) &&
                             all(lessThanEqual(srcUv, vec2(1.0) - sRigMargin));
            vec3 res;
            if (inPrimary) {
                res = sampleCatmullRom(tSnapshot, srcUv);
            } else {
                float tanX = d.x > 0.0 ? (1.0 - cxy.x) / fxy.x : cxy.x / fxy.x;
                float tanY = d.y > 0.0 ? (1.0 - cxy.y) / fxy.y : cxy.y / fxy.y;
                int   f    = abs(d.x) * tanY >= abs(d.y) * tanX ? (d.x > 0.0 ? 0 : 1) : (d.y > 0.0 ? 2 : 3);
                if ((uint(sFaceMask) & (1u << uint(f))) != 0u) {
                    float dz = max(dot(d, kFaceF[f]), 1e-6);
                    vec2  t  = vec2(dot(d, kFaceR[f]), dot(d, kFaceDn[f])) / dz;
                    vec4  r  = faceRect(f);
                    res = sampleFace(f, (t - r.xy) * r.zw);
                } else {
                    // No face there this frame: the primary's nearest edge.
                    if (d.z <= 1e-6) srcUv = vec2(d.x > 0.0 ? 1.0 : 0.0, d.y > 0.0 ? 1.0 : 0.0);
                    res = sampleTop(srcUv).rgb;
                }
            }
            return res;
        }

)"
                            // (in two pieces: MSVC takes no string literal over 16 KB)
                            R"(
        // ── The lens's point spread, as sensor_image.comp lays it out ─────
        #define SOFT_REACH 8
        vec2 softTap[SOFT_REACH + 1];
        int  softTaps = 0;

        void layOutSoftness() {
            float s = sSoftSigma * sViewport.w;
            if ((uint(sFlags) & SENSOR_FLAG_SOFT) == 0u || s < 0.05) return;
            if (s < 0.6) {
                softTap[0] = vec2(-1.0, 0.5 * s * s);
                softTap[1] = vec2(0.0, 1.0 - s * s);
                softTap[2] = vec2(1.0, 0.5 * s * s);
                softTaps   = 3;
                return;
            }
            int R = clamp(int(ceil(2.6 * s)), 1, SOFT_REACH);
            bool each = 2 * R <= SOFT_REACH;
            softTaps = each ? 2 * R + 1 : R + 1;
            float total = 0.0;
            for (int k = 0; k < softTaps; ++k) {
                float a  = float(each ? k - R : 2 * k - R);
                float wa = exp(-0.5 * a * a / (s * s));
                float wb = !each && k < R ? exp(-0.5 * (a + 1.0) * (a + 1.0) / (s * s)) : 0.0;
                softTap[k] = vec2(a + wb / (wa + wb + 1e-30), wa + wb);
                total += wa + wb;
            }
            for (int k = 0; k < softTaps; ++k) softTap[k].y /= total;
        }

        vec3 toLinear(vec3 c) { return vec3(srgbToLinear1(c.r), srgbToLinear1(c.g), srgbToLinear1(c.b)); }
        vec3 toSrgb(vec3 c) { return vec3(linearToSrgb1(c.r), linearToSrgb1(c.g), linearToSrgb1(c.b)); }

        vec4 pictureAt(vec2 srcUv) {
            vec4 mid = sampleTop(srcUv);
            if (softTaps == 0) return mid;
            vec2 px = 1.0 / (sViewport.zw * sOverscan);
            vec3 sum = vec3(0.0);
            for (int j = 0; j < softTaps; ++j) {
                for (int i = 0; i < softTaps; ++i) {
                    sum += softTap[i].y * softTap[j].y *
                           toLinear(sampleTop(srcUv + vec2(softTap[i].x, softTap[j].x) * px).rgb);
                }
            }
            return vec4(toSrgb(sum), mid.a);
        }

        vec3 rigPictureAt(vec2 uv) {
            if (softTaps == 0) return rigSample(uv);
            vec2 px = 1.0 / sViewport.zw;
            vec3 sum = vec3(0.0);
            for (int j = 0; j < softTaps; ++j) {
                for (int i = 0; i < softTaps; ++i) {
                    sum += softTap[i].y * softTap[j].y *
                           toLinear(clamp(rigSample(uv + vec2(softTap[i].x, softTap[j].x) * px), vec3(0.0), vec3(1.0)));
                }
            }
            return toSrgb(sum);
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

            layOutSoftness();

            vec3  res;
            float alpha;
            if ((flags & SENSOR_FLAG_RIG) != 0u) {
                // Fisheye: each channel's ray through the rig.
                res   = rigPictureAt(uv);
                alpha = 1.0;
                if (chroma) {
                    res.r = rigPictureAt(uvR).r;
                    res.b = rigPictureAt(uvB).b;
                }
            } else {
                vec4 g = pictureAt(idealUv(uv));
                res   = g.rgb;
                alpha = g.a;
                if (chroma) {
                    res.r = pictureAt(idealUv(uvR)).r;
                    res.b = pictureAt(idealUv(uvB)).b;
                }
            }

            if ((flags & SENSOR_FLAG_VIGNETTE) != 0u) res = applyVignette(res, uv);

            if ((flags & SENSOR_FLAG_NOISE) != 0u) {
                res = applySensorNoise(res, px, uint(sFrameSeed), sFullWell, sReadNoise,
                                       sDarkElectrons, sPrnu, sIsoGain);
            }

            gl_FragColor = vec4(clamp(res, 0.0, 1.0), alpha);
        })";

    const char* kVertex = R"(
        void main() {
            gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
        })";

    constexpr int kFlagDistort = 1;
    constexpr int kFlagNoise = 2;
    constexpr int kFlagRig = 4;
    constexpr int kFlagVignette = 8;
    constexpr int kFlagChroma = 16;
    constexpr int kFlagSoft = 64;

    // Vulkan's default exposure (ExposureState: 1/125 s, ISO 100). GL has no
    // physical camera, so dark current integrates over this shutter and the
    // ISO gain is 1, which is what a default Vulkan renderer uses too.
    constexpr float kShutterSeconds = 1.f / 125.f;
    constexpr float kIsoGain = 1.f;

}// namespace

GLSensorStage::GLSensorStage() = default;

GLSensorStage::~GLSensorStage() {

    if (snapshot_) snapshot_->dispose();
    disposeRig();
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
            {"sCaBlue", Uniform(0.f)},
            {"sSoftSigma", Uniform(0.f)},
            {"tFace0", Uniform()},
            {"tFace1", Uniform()},
            {"tFace2", Uniform()},
            {"tFace3", Uniform()},
            {"sFaceMask", Uniform(0)},
            {"sRigMargin", Uniform(Vector2())},
            {"sFaceRect0", Uniform(Vector4())},
            {"sFaceRect1", Uniform(Vector4())},
            {"sFaceRect2", Uniform(Vector4())},
            {"sFaceRect3", Uniform(Vector4())}};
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
    if (frame.perspective && softness.enabled) flags |= kFlagSoft;
    if (noise.enabled) flags |= kFlagNoise;

    u.at("tSnapshot").setValue(snapshot_.get());
    // The faces: a face the rig did not render this frame is bound to the
    // snapshot (a valid texture) and never read.
    const bool rig = frame.rig && frame.perspective && lens.model == LensModel::Fisheye;
    if (rig) flags |= kFlagRig;
    const char* faceNames[lensrig::kFaceCount] = {"tFace0", "tFace1", "tFace2", "tFace3"};
    const char* rectNames[lensrig::kFaceCount] = {"sFaceRect0", "sFaceRect1", "sFaceRect2", "sFaceRect3"};
    for (int f = 0; f < lensrig::kFaceCount; ++f) {
        const bool live = rig && (rigMask_ & (1u << f)) != 0u && rigTargets_[f];
        u.at(faceNames[f]).setValue(live ? rigTargets_[f]->texture.get() : snapshot_.get());
        if (live) {
            const lensrig::FaceRect& r = rigLayout_.faces[f];
            u.at(rectNames[f]).value<Vector4>().set(r.u0, r.v0, 1.f / (r.u1 - r.u0), 1.f / (r.v1 - r.v0));
        }
    }
    u.at("sFaceMask").setValue(rig ? static_cast<int>(rigMask_) : 0);
    u.at("sRigMargin").value<Vector2>().set(rigLayout_.marginU, rigLayout_.marginV);
    u.at("sViewport").value<Vector4>().set(static_cast<float>(frame.viewportX), static_cast<float>(frame.viewportY),
                                           static_cast<float>(frame.width), static_cast<float>(frame.height));
    u.at("sFlags").setValue(flags);
    u.at("sNormK").value<Vector4>().set(frame.normK[0], frame.normK[1], frame.normK[2], frame.normK[3]);

    if (flags & kFlagDistort) {
        u.at("sLensModel").setValue(static_cast<int>(lens.model));
        u.at("sRadial").value<Vector4>().set(lens.k1, lens.k2, lens.k3, lens.k4);
        u.at("sTangential").value<Vector2>().set(lens.p1, lens.p2);
    }
    u.at("sOverscan").setValue(effectiveOverscan(frame.perspective));
    if (flags & kFlagVignette) {
        u.at("sVigNatural").setValue(vignetting.natural);
        u.at("sVigMechanical").setValue(vignetting.mechanical);
        u.at("sVigRadius").setValue(vignetting.radius);
    }
    u.at("sCaRed").setValue((flags & kFlagChroma) ? aberration.red : 0.f);
    u.at("sCaBlue").setValue((flags & kFlagChroma) ? aberration.blue : 0.f);
    u.at("sSoftSigma").setValue((flags & kFlagSoft) ? softness.sigma : 0.f);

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

bool GLSensorStage::rigWanted(const Camera& camera) const {

    // Vulkan's rule (updateLensRig): a fisheye on a PerspectiveCamera whose
    // projection is a perspective one.
    return lens.model == LensModel::Fisheye && camera.is<PerspectiveCamera>() &&
           camera.projectionMatrix.elements[11] != 0.f;
}

lensrig::Frame GLSensorStage::rigLayout() const {

    auto layout = rigLayout_;
    layout.faceMask = rigMask_;
    return layout;
}

std::vector<GLSensorStage::RigFace> GLSensorStage::prepareRig(Camera& camera, const float normK[4], int width, int height) {

    std::vector<RigFace> out;
    rigMask_ = 0u;
    if (width <= 0 || height <= 0) return out;

    // The layout, cached while the lens, the size and normK are unchanged.
    const bool same = rigLaidOut_ && rigLens_ == lens && rigW_ == width && rigH_ == height &&
                      rigNormK_[0] == normK[0] && rigNormK_[1] == normK[1] &&
                      rigNormK_[2] == normK[2] && rigNormK_[3] == normK[3];
    if (!same) {
        rigLayout_ = lensrig::layout(lens, normK, static_cast<uint32_t>(width), static_cast<uint32_t>(height));
        rigLens_ = lens;
        rigW_ = width;
        rigH_ = height;
        for (int i = 0; i < 4; ++i) rigNormK_[i] = normK[i];
        rigLaidOut_ = true;
    }

    // The camera's world pose as it stands now, parents included, so the side
    // views look from exactly where the primary does this frame.
    camera.updateWorldMatrix(true, false);
    // Near and far from the projection itself: P10 = -(f+n)/(f-n),
    // P14 = -2fn/(f-n).
    const auto& pm = camera.projectionMatrix.elements;
    const float nearP = pm[14] / (pm[10] - 1.f);
    const float farP = pm[14] / (pm[10] + 1.f);

    for (int f = 0; f < lensrig::kFaceCount; ++f) {
        const bool needed = (rigLayout_.faceMask & (1u << f)) != 0u;
        const lensrig::FaceRect& r = rigLayout_.faces[f];
        auto& target = rigTargets_[f];
        if (target) {
            // Keep a target whose size is still close enough (Vulkan's
            // hysteresis): re-create it when too small or more than a third
            // too large, so a creeping field does not re-allocate every frame.
            const uint32_t hw = target->width, hh = target->height;
            const bool fits = needed && hw >= r.width && hh >= r.height &&
                              hw * 3u <= r.width * 4u + 8u && hh * 3u <= r.height * 4u + 8u;
            if (!fits) target.reset();// ~RenderTarget disposes its GL resources
        }
        if (!needed) continue;

        if (!target) {
            RenderTarget::Options options;
            options.format = Format::RGBA;
            options.generateMipmaps = false;
            options.depthBuffer = true;
            options.stencilBuffer = false;
            options.minFilter = Filter::Linear;
            options.magFilter = Filter::Linear;
            options.wrapS = TextureWrapping::ClampToEdge;
            options.wrapT = TextureWrapping::ClampToEdge;
            // Display-referred, as the screen the primary is snapshotted from:
            // tone-mapped inline (displayTarget) and sRGB-encoded by the
            // fragment shaders. The texture's GL storage is plain RGBA8 (the
            // texture manager never picks an SRGB8 format), so sampling
            // returns the encoded bytes, exactly as the snapshot does.
            options.encoding = ColorSpace::sRGB;
            options.samples = 4;
            target = RenderTarget::create(r.width, r.height, options);
            target->displayTarget = true;
        }
        // A kept, larger target holds the layout's frustum over all its
        // pixels (as Vulkan's kept view): the resample maps the rect onto its
        // whole [0, 1] uv, so the extra pixels only oversample.
        const lensrig::FaceRect& rr = r;

        auto& cam = rigCams_[f];
        if (!cam) cam = PerspectiveCamera::create();
        // Pose: the camera's, turned onto the face's axis. The face's image
        // basis (x right, y down, z forward) maps to a camera frame (x right,
        // y up, looking down -z) by flipping y and z.
        const lensrig::Basis& b = lensrig::kBasis[f];
        Matrix4 rot;
        rot.makeBasis(Vector3(b.r[0], -b.r[1], -b.r[2]),
                      Vector3(-b.dn[0], b.dn[1], b.dn[2]),
                      Vector3(-b.f[0], b.f[1], b.f[2]));
        Matrix4 world = *camera.matrixWorld;
        world.multiply(rot);
        world.decompose(cam->position, cam->quaternion, cam->scale);
        cam->layers = camera.layers;// sees what the camera sees
        cam->nearPlane = nearP;
        cam->farPlane = farP;
        cam->projectionMatrix.makePerspective(rr.u0 * nearP, rr.u1 * nearP, -rr.v0 * nearP, -rr.v1 * nearP, nearP, farP);
        cam->projectionMatrixInverse.copy(cam->projectionMatrix).invert();
        cam->updateMatrixWorld();

        rigMask_ |= 1u << f;
        out.push_back({f, target.get(), cam.get()});
    }
    return out;
}

void GLSensorStage::rigFaceFailed(int face, const char* why) {

    rigMask_ &= ~(1u << face);
    rigTargets_[face].reset();
    THREEPP_LOG_ONCE(kLogRenderer, Warn)
            << "fisheye lens: a side view could not be rendered (" << why
            << "); its directions read the primary's nearest edge";
}

void GLSensorStage::disposeRig() {

    for (auto& t : rigTargets_) t.reset();
    rigMask_ = 0u;
    rigLaidOut_ = false;
}
