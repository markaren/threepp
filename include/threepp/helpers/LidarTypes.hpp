// Renderer-agnostic types shared by both LIDAR implementations:
//
//   - LidarSensor          (GL backend, cube-face depth raster, positions only)
//   - PathTracedLidarSensor (Vulkan backend, GPU ray tracing, full BRDF intensity)
//
// Both produce LidarReturn so downstream code (point-cloud visualisation,
// perception pipelines, recording) can consume either source uniformly.
// PathTracedLidarSensor populates every field; the raster LidarSensor fills
// only `position` / `distance` and leaves the rest at sentinel defaults
// (intensity = 0, normal = 0, hitInstanceId = -1) because the cube-face
// depth path doesn't have access to the underlying material / geometry
// data that the ray-traced path can read from the TLAS.

#ifndef THREEPP_LIDARTYPES_HPP
#define THREEPP_LIDARTYPES_HPP

#include "threepp/math/Vector3.hpp"

#include <cstdint>

namespace threepp {

    /**
     * One world-space beam. The direction must be unit length; callers in
     * possession of a sensor pose typically derive this from a LidarModel
     * beam pattern transformed through the sensor's world matrix.
     */
    struct LidarBeam {
        Vector3 origin;
        Vector3 direction;
    };

    /**
     * One LIDAR return. Sentinel values in `hitInstanceId`:
     *    >= 0   surface hit; the STABLE per-object instance id — the same
     *           number `VulkanRenderer::setObjectInstanceId` assigns and the
     *           same one the raster Ids AOV writes, so a return can be joined
     *           against a segmentation image. It is NOT the TLAS instance
     *           index: that renumbers whenever the entry list churns (adding
     *           or removing an object shifts every entry behind it), and
     *           returns used to carry it, which made ids unusable across a
     *           scene edit. 0 = no id assigned (sky / unlabelled), matching
     *           the AOV's convention
     *    -1     miss / sub-threshold / source can't tell
     *    -2     volume scatter event (fog / haze / participating media);
     *           `position` is the scatter location, `normal` points
     *           back toward the sensor, `hitInstanceId == -2` lets the
     *           consumer distinguish a soft fog return from a real
     *           surface hit
     *
     * `returnNo > 0` is the simplest "is this a real return?" predicate.
     */
    struct LidarReturn {
        Vector3 position;       // world-space hit point / scatter point
        Vector3 normal;         // world surface normal; back-toward-sensor for fog; 0 on miss
        float   distance;       // slant range from sensor (m); 0 on miss
        float   intensity;      // normalised return strength [0, 1]; 0 on miss
        int32_t hitInstanceId;  // see above for sentinel meanings
        int32_t returnNo;       // 1 = first return; 0 = miss
        // 0 = surface return, 1 = volume scatter. Redundant with
        // `hitInstanceId == -2` today and deliberately so: the sentinel is the
        // documented compatibility contract and does not move, while this is
        // the field a consumer switches on without knowing the sentinel table.
        // The raster LidarSensor leaves it 0.
        int32_t returnKind = 0;
    };

    /** `LidarReturn::returnKind` values. */
    enum class LidarReturnKind : std::int32_t {
        Surface = 0,
        VolumeScatter = 1,//!< fog, haze, or a ParticleField density volume
    };

    /**
     * Live-tweakable parameters of the LIDAR equation. Used by the path-
     * traced sensor; the raster sensor only honours `maxRange`.
     */
    struct LidarParams {
        // Maximum slant range. Beams that hit no surface within this
        // distance produce miss results.
        float maxRange = 100.f;

        // Minimum slant range — the sensor's blind zone. Surfaces closer
        // than this are traced *through* rather than detected, which is what
        // keeps a sensor authored on (or inside) a housing mesh from
        // returning its own geometry — the same job the raster sensors'
        // near plane does, and a property real scanners share (a VLP-16
        // cannot report inside ~0.4 m). 0 = epsilon only.
        float minRange = 0.f;

        // Reference transmit power. The product
        //     laserPower · f_back(material) · cos θ · η(r) / r²
        // is multiplied by π·referenceRange² so that, at laserPower = 1,
        // a perpendicular 1.0-albedo Lambertian surface at `referenceRange`
        // reads as 1.0. Raising laserPower scales every return linearly.
        float laserPower = 1.f;
        float referenceRange = 5.f;

        // Beer-Lambert atmospheric extinction (1/m), applied over the
        // round trip. 0 = vacuum; 0.01 ≈ light haze; 0.1 ≈ heavy fog.
        float atmosphericExtinction = 0.f;

        // Returns with normalised intensity below this are dropped
        // (hitInstanceId = -1).
        float detectorThreshold = 0.005f;

        // Maximum returns emitted per beam. When > 1, the path-traced
        // backend continues the beam through transmissive surfaces
        // (water, glass, foliage) and may record subsequent hits —
        // closes the sim-to-real gap on the "second return from the
        // seafloor" / "see-through-glass" signals real LIDAR sensors
        // output. The raster cube-face LidarSensor always reports 1.
        // The result vector can be up to numBeams * maxReturns long;
        // callers filter entries with hitInstanceId < 0.
        // Where a medium (fog, water, smoke) takes the beam, it ends: an echo
        // from the medium and one from a wall behind it need samplesPerBeam > 1.
        uint32_t maxReturns = 1;

        // Stochastic samples fired per logical beam. Each sample jitters
        // the direction within a `beamDivergenceMrad`-wide cone and runs
        // an independent multi-return + delta-tracking chain, with its
        // own RNG state for the fog scatter free-flight sample. Raising
        // `samplesPerBeam` averages out the variance from fog scattering
        // and reveals the beam's true angular footprint on small
        // features. Default 1 reproduces the deterministic legacy
        // behaviour bit-for-bit (sample 0 with zero divergence).
        //
        // Result layout grows to
        //     numBeams × samplesPerBeam × maxReturns
        // indexed as `(beam * samplesPerBeam + sample) * maxReturns + slot`.
        uint32_t samplesPerBeam = 1;

        // Full-cone beam divergence in milliradians (real Velodyne /
        // Ouster sensors run 1.5–3 mrad). Only sampled when
        // `samplesPerBeam > 1`; at 1 sample/beam the direction is the
        // unjittered beam direction regardless of this value.
        float    beamDivergenceMrad = 0.f;

        // ── Dedicated LIDAR medium (water column / dust layer / …) ────
        // Independent of the renderer's visual fog state. When
        // `mediumExtinction > 0`, the LIDAR applies its own volumetric
        // back-scatter + Beer-Lambert attenuation along the segment of
        // each beam that lies below `mediumSurfaceY`. The renderer's
        // visual fog is still rendered separately based on camera
        // position; this is purely the LIDAR's sensor-side model so the
        // physics is correct regardless of where the camera is.
        //
        // Default `mediumSurfaceY = +∞` and `mediumExtinction = 0`
        // disables this path entirely; the rgen falls back to the
        // renderer's shared FogUbo (the legacy step-1 behaviour).
        float mediumSurfaceY   = 1.0e30f;
        float mediumExtinction = 0.f;     // 1/m, isotropic
        float mediumAlbedo     = 0.f;     // [0, 1] single-scattering albedo
        float mediumAnisotropy = 0.f;     // Henyey-Greenstein g, [-0.95, 0.95]

        // ── PAIRED CLEAN/DEGRADED TRACE (ground-truth degradation) ─────────
        // Fire the beam set TWICE in one dispatch: once through the scene as
        // it is, and once with the ParticleField density medium switched off.
        // Both legs use the same beams and the same RNG keys, so the per-beam
        // difference between them is not an estimate of the degradation dust
        // causes — it IS the degradation, exactly, with no second frame, no
        // scene edit and no re-simulation.
        //
        // Costs one extra launch per beam and nothing else. The clean leg is
        // delivered through the optional `cleanResults` out-parameter of
        // VulkanRenderer::scanLidar / scanLidarCollect; without that argument
        // the flag only wastes trace time. Only the PARTICLE medium is
        // suppressed — scene fog and the LidarParams medium above are physics
        // the sensor is configured with, not the thing being measured.
        //
        // Vulkan (path-traced) backend only; the raster LidarSensor ignores it.
        bool pairedCleanTrace = false;

        // ── WHAT KIND OF WAVE THE RAY STANDS FOR ───────────────────────────
        // True for light (a lidar, a depth camera): the trace goes through
        // the media the camera sees, i.e. the scene's fog and the renderer's
        // height fog (when no dedicated medium above is set) and every
        // ParticleField density volume.
        //
        // False for a sensor that only borrows the ray tracer for geometry (a
        // radar, a sonar): haze, smoke and visual rain are optical and are
        // not in its trace at all. Its own medium, when it has one, is the
        // dedicated medium above or the sensor's own model.
        bool opticalMedia = true;
    };

    /**
     * Per-beam degradation label, derived from a paired clean/degraded scan.
     * `lidarDegradation()` below builds one; the three fields are the three
     * things dust does to a beam.
     */
    struct LidarDegradation {
        // clean range - degraded range, in metres. Positive = the beam
        // returned SHORT (a scatter event or a nearer spurious return);
        // 0 when neither leg returned, or when the range is unchanged.
        float rangeError = 0.f;
        // The clean leg had a return and the degraded leg has none: the
        // surface was extinguished below the detector threshold.
        bool dropped = false;
        // The degraded leg's first return is a volume scatter (returnKind == 1)
        // where the clean leg's was a surface — the "spurious near return" a
        // real scanner reports from inside a dust cloud.
        bool spurious = false;
    };

    /**
     * Label one beam by comparing its degraded and clean first returns.
     *
     * Both arguments are the FIRST return slot of the same beam in the two
     * legs of a `pairedCleanTrace` scan. A miss on either side is a valid
     * input: `returnNo == 0` means "no return", which is exactly the signal
     * `dropped` is built from.
     */
    [[nodiscard]] inline LidarDegradation lidarDegradation(const LidarReturn& degraded,
                                                           const LidarReturn& clean) {
        LidarDegradation d;
        const bool haveD = degraded.returnNo > 0;
        const bool haveC = clean.returnNo > 0;
        d.dropped  = haveC && !haveD;
        d.spurious = haveD && haveC &&
                     degraded.returnKind == 1 && clean.returnKind == 0;
        if (haveD && haveC) d.rangeError = clean.distance - degraded.distance;
        return d;
    }

}// namespace threepp

#endif//THREEPP_LIDARTYPES_HPP
