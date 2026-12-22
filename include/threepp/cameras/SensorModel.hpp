// SensorModel — the image-space camera model both renderers share.
//
// VulkanRenderer and GLRenderer apply the same final "sensor" stage to the
// finished, display-referred frame: lens distortion (cameras/LensDistortion.hpp),
// lateral chromatic aberration, vignetting and sensor noise. The settings, the
// rules that sanitise them and the projection -> intrinsics formula live here,
// once, so a script written for one backend runs on the other and both report
// the same camera. The doc comments on VulkanRenderer's setters are the spec;
// GLRenderer.hpp lists what GL does differently.

#ifndef THREEPP_SENSORMODEL_HPP
#define THREEPP_SENSORMODEL_HPP

#include "threepp/cameras/LensDistortion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace threepp {

    // Pinhole intrinsics in pixels, OpenCV convention: origin top-left, pixel
    // CENTRES on integers (the top-left pixel covers [-0.5, 0.5]), so a centred
    // camera has cx = (width - 1) / 2 and cy = (height - 1) / 2.
    struct CameraIntrinsics {
        float fx = 0.f, fy = 0.f;// focal length in pixels
        float cx = 0.f, cy = 0.f;// principal point in pixels, OpenCV: pixel centres on integers
        uint32_t width = 0, height = 0;
    };

    // The intrinsics of a GL-convention projection matrix (threepp's), seen
    // through an image of width x height pixels. p0, p5, p8, p9 are
    // projectionMatrix.elements[0], [5], [8], [9] of the OUTPUT camera (the
    // unjittered one the user configured, before any overscan).
    //
    // Pixel mapping of that projection:
    //   x_ndc = p0·(X/−Z) − p8      u = (x_ndc·0.5 + 0.5)·W
    //   y_ndc = p5·(Y/−Z) − p9      v = (0.5 − y_ndc·0.5)·H   (top-left origin)
    // Rewriting in OpenCV's frame (+Z forward, +Y down) gives
    //   u = fx·(X/Z) + cx,  v = fy·(Y/Z) + cy
    // with the terms below. A symmetric frustum (p8 = p9 = 0) lands the
    // principal point exactly at the centre; filmOffset / setViewOffset shift
    // it, which is why the skew terms are carried through.
    //
    // The u, v above count from the image's top-left EDGE (pixel i spans
    // [i, i + 1]). OpenCV puts pixel CENTRES on integers (pixel i is centred
    // on i, the image spans [-0.5, W - 0.5]), so the principal point it wants
    // is half a pixel less: (W - 1) / 2 for a centred camera, not W / 2. fx and
    // fy do not care where the origin is.
    [[nodiscard]] inline CameraIntrinsics intrinsicsFromProjection(float p0, float p5, float p8, float p9,
                                                                   uint32_t width, uint32_t height) {
        if (width == 0u || height == 0u) return {};
        const float w = static_cast<float>(width);
        const float h = static_cast<float>(height);
        CameraIntrinsics k;
        k.fx = 0.5f * w * p0;
        k.fy = 0.5f * h * p5;
        k.cx = 0.5f * w * (1.f - p8) - 0.5f;
        k.cy = 0.5f * h * (1.f + p9) - 0.5f;
        k.width = width;
        k.height = height;
        return k;
    }

    // Photon and electronic sensor noise, in electrons (see
    // VulkanRenderer::setSensorNoise for the model).
    struct SensorNoise {
        bool enabled = false;
        float fullWellElectrons = 20000.f;      // saturation capacity
        float readNoiseElectrons = 3.0f;        // RMS floor
        float darkCurrentElectronsPerSec = 5.0f;// × the exposure time
        float prnuPercent = 0.5f;               // fixed-pattern gain sigma, %
        uint32_t seed = 1u;
    };

    // Natural (cos^4) and mechanical vignetting (see VulkanRenderer::setVignetting).
    struct Vignetting {
        bool enabled = false;
        float natural = 1.f;   // weight of the cos^4 law, 0..1 (1 = physical)
        float mechanical = 0.f;// fraction of the light lost at the corner, 0..1
        float radius = 0.5f;   // normalised radius where that loss begins, 0..1
    };

    // Lateral chromatic aberration (see VulkanRenderer::setChromaticAberration).
    struct ChromaticAberration {
        bool enabled = false;
        float red = 0.f; // red magnification relative to green, minus 1
        float blue = 0.f;// blue magnification relative to green, minus 1
    };

    // The lens's blur over the whole picture (see VulkanRenderer::setLensSoftness).
    struct LensSoftness {
        bool enabled = false;
        float sigma = 0.001f;// standard deviation of the blur, as a fraction of the image height
    };

    // ── The rules the setters apply ─────────────────────────────────────────
    // Each takes the requested settings and the ones standing, and returns what
    // the renderer keeps. A value that is not finite (NaN, infinity) leaves that
    // member as it stood and sets `nonFinite`, so the caller can warn once.
    namespace sensormodel {

        inline float finiteOr(float value, float fallback, bool& nonFinite) {
            if (std::isfinite(value)) return value;
            nonFinite = true;
            return fallback;
        }

        [[nodiscard]] inline LensDistortion sanitized(const LensDistortion& requested, const LensDistortion& current,
                                                      bool& nonFinite) {
            LensDistortion d = requested;
            d.k1 = finiteOr(d.k1, current.k1, nonFinite);
            d.k2 = finiteOr(d.k2, current.k2, nonFinite);
            d.k3 = finiteOr(d.k3, current.k3, nonFinite);
            d.k4 = finiteOr(d.k4, current.k4, nonFinite);
            d.p1 = finiteOr(d.p1, current.p1, nonFinite);
            d.p2 = finiteOr(d.p2, current.p2, nonFinite);
            return d;
        }

        // Below 1 would CROP the rendered field, which no lens does and which
        // would silently discard geometry the user asked to see.
        [[nodiscard]] inline float sanitizedOverscan(float requested, float current, bool& nonFinite) {
            return std::clamp(finiteOr(requested, current, nonFinite), 1.f, 4.f);
        }

        [[nodiscard]] inline SensorNoise sanitized(const SensorNoise& requested, const SensorNoise& current,
                                                   bool& nonFinite) {
            SensorNoise n = requested;
            n.fullWellElectrons = finiteOr(n.fullWellElectrons, current.fullWellElectrons, nonFinite);
            n.readNoiseElectrons = finiteOr(n.readNoiseElectrons, current.readNoiseElectrons, nonFinite);
            n.darkCurrentElectronsPerSec = finiteOr(n.darkCurrentElectronsPerSec, current.darkCurrentElectronsPerSec, nonFinite);
            n.prnuPercent = finiteOr(n.prnuPercent, current.prnuPercent, nonFinite);
            return n;
        }

        // Re-seeding restarts the noise sequence; changing the sigmas alone
        // must NOT (an interactive slider would otherwise replay frame 0
        // forever). Same convention as VisionSensor's RangeNoiseModel.
        [[nodiscard]] inline bool restartsNoise(const SensorNoise& next, const SensorNoise& current) {
            return next.seed != current.seed;
        }

        // Each is a fraction: outside 0..1 the law stops describing a lens (a
        // negative loss would brighten the corners).
        [[nodiscard]] inline Vignetting sanitized(const Vignetting& requested, const Vignetting& current,
                                                  bool& nonFinite) {
            Vignetting v = requested;
            v.natural = std::clamp(finiteOr(v.natural, current.natural, nonFinite), 0.f, 1.f);
            v.mechanical = std::clamp(finiteOr(v.mechanical, current.mechanical, nonFinite), 0.f, 1.f);
            v.radius = std::clamp(finiteOr(v.radius, current.radius, nonFinite), 0.f, 1.f);
            return v;
        }

        // |k| < 0.5: a channel magnified by 1/(1 + k) with k near -1 would
        // sample from infinity. Real lenses sit three orders of magnitude
        // inside that.
        [[nodiscard]] inline ChromaticAberration sanitized(const ChromaticAberration& requested,
                                                           const ChromaticAberration& current, bool& nonFinite) {
            ChromaticAberration a = requested;
            a.red = std::clamp(finiteOr(a.red, current.red, nonFinite), -0.5f, 0.5f);
            a.blue = std::clamp(finiteOr(a.blue, current.blue, nonFinite), -0.5f, 0.5f);
            return a;
        }

        // Above 0.003 (3 px of a 1080 px picture) it is no longer a lens's
        // softness but a defocus, and the kernel would be cut off.
        [[nodiscard]] inline LensSoftness sanitized(const LensSoftness& requested, const LensSoftness& current,
                                                    bool& nonFinite) {
            LensSoftness s = requested;
            s.sigma = std::clamp(finiteOr(s.sigma, current.sigma, nonFinite), 0.f, 0.003f);
            return s;
        }

        // The noise stream's seed for one processed frame: the configured seed
        // spread over the 32 bits, plus the frames processed since the last
        // (re)start.
        [[nodiscard]] inline uint32_t frameSeed(uint32_t seed, uint32_t frame) {
            return seed * 2654435761u + frame;
        }

    }// namespace sensormodel

}// namespace threepp

#endif//THREEPP_SENSORMODEL_HPP
