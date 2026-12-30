// The rendering layer: Canvas (window / headless surface), GLRenderer (draws a
// scene and reads pixels back as numpy), OrbitControls, and TransformControls.
#include "bindings.hpp"
#include "bind_sensor_camera.hpp"

#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "threepp/cameras/Camera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/canvas/EglContext.hpp"
#include "threepp/constants.hpp"
#include "threepp/controls/OrbitControls.hpp"
#include "threepp/controls/TransformControls.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/helpers/DepthSensor.hpp"
#include "threepp/input/KeyFromName.hpp"
#include "threepp/helpers/LidarModel.hpp"
#include "threepp/helpers/LidarTypes.hpp"
#include "threepp/helpers/SonarModel.hpp"
#include "threepp/helpers/ImagingSonarModel.hpp"
#include "threepp/helpers/MarineRadarModel.hpp"
#include "threepp/textures/Texture.hpp"
#include "threepp/input/KeyListener.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/renderers/PlanarReflection.hpp"
#include "threepp/scenes/Scene.hpp"

#include <array>
#include <cctype>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace threepp;

namespace threepp_py {

    // Tightly packed bottom-up RGB (what the renderer reads back) as an (H, W, 3)
    // numpy array; flip=True puts the top row first, the usual image orientation.
    static py::array_t<uint8_t> rgb_to_array(const std::vector<unsigned char>& buf, int w, int h, bool flip) {
        const size_t rowBytes = static_cast<size_t>(w) * 3;
        // A short readback would otherwise come back as a black frame that looks like
        // a real one.
        if (buf.size() < rowBytes * static_cast<size_t>(h)) {
            throw std::runtime_error("GLRenderer.read_pixels: the readback returned " + std::to_string(buf.size()) +
                                     " bytes for a " + std::to_string(w) + "x" + std::to_string(h) + " frame (" +
                                     std::to_string(rowBytes * static_cast<size_t>(h)) + " expected)");
        }
        py::array_t<uint8_t> arr({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w), static_cast<py::ssize_t>(3)});
        auto* dst = arr.mutable_data();
        for (int row = 0; row < h; ++row) {
            const auto srcRow = static_cast<size_t>(flip ? (h - 1 - row) : row);
            std::memcpy(dst + static_cast<size_t>(row) * rowBytes, buf.data() + srcRow * rowBytes, rowBytes);
        }
        return arr;
    }

    // Renderer::readLabels as two (H, W) uint32 arrays, rows from the top.
    struct LabelArrays {
        py::array_t<uint32_t> instances, classes;
    };
    static LabelArrays gl_labels(GLRenderer& r, Object3D& scene, Camera& camera, int width, int height) {
        Renderer::LabelImage labels;
        {
            py::gil_scoped_release release;
            if (width > 0 || height > 0) {
                r.readLabels(scene, camera, width, height, labels);
            } else {
                r.readLabels(scene, camera, labels);
            }
        }
        const auto array = [&](const std::vector<uint32_t>& from) {
            py::array_t<uint32_t> to({static_cast<py::ssize_t>(labels.height), static_cast<py::ssize_t>(labels.width)});
            std::memcpy(to.mutable_data(), from.data(), from.size() * sizeof(uint32_t));
            return to;
        };
        return {array(labels.instanceIds), array(labels.classIds)};
    }

    // read_pixels()/flush_pixels(): an (H, W, 3) uint8 array, or None when a deferred
    // read has nothing queued yet.
    using PyPixels = py::typing::Optional<py::array_t<uint8_t>>;

    // Resolve a Python renderer object to the backend-neutral threepp::Renderer&.
    // Accepts the GLRenderer binding or the Vulkan facade (whose underlying native
    // renderer is recovered via py_vulkan_native_renderer); raises a clear TypeError
    // for anything else. Lets renderer-taking helpers (DepthSensor) be backend-neutral.
    static Renderer& as_renderer(const py::handle& h) {
        if (Renderer* vk = py_vulkan_native_renderer(h)) return *vk;
        return h.cast<GLRenderer&>();
    }

    // keyFromName lives in the library (threepp/input/KeyFromName.hpp) - one
    // mapping shared with the player's keyboard provider, so the names a script
    // was written against mean the same key on every surface.

    // Runs `call`, a call into a Python callback, for a Canvas event, with the GIL
    // held for the whole of it, the catch included. The callable from the
    // functional caster takes the GIL only for the call itself, and
    // discard_as_unraisable, which restores and writes the error, needs it too.
    // Canvas::animateOnce polls the window events, and the Vulkan renderer's frame
    // drive calls it with the GIL released. An error is reported as unraisable and
    // dispatch continues: it must never unwind through GLFW's C callback stack.
    template<class F>
    static void call_canvas_callback(const char* what, F&& call) {
        py::gil_scoped_acquire gil;
        try {
            call();
        } catch (py::error_already_set& err) {
            err.discard_as_unraisable(what);
        }
    }

    // A Canvas keeps its resize listeners for its whole life, so a Python one sits in a slot
    // its listener reads, by the id on_window_resize returned: removing it empties the slot and
    // lets go of the callable (often a closure over a renderer, which keeps the canvas alive).
    // Read and written with the GIL held only.
    using ResizeCallback = std::function<void(int, int)>;
    struct ResizeSlot {
        const Canvas* canvas;
        std::weak_ptr<ResizeCallback> callback;
    };
    static std::unordered_map<int, ResizeSlot>& resizeSlots() {
        static std::unordered_map<int, ResizeSlot> slots;
        return slots;
    }

    void init_render(py::module_& m) {

        // Tone-mapping operator (maps HDR/linear radiance to displayable range).
        // Default is NoToneMapping (clips >1); ACESFilmic/Neutral give a filmic
        // roll-off that keeps HDR highlights and IBL reflections from blowing out.
        py::enum_<ToneMapping>(m, "ToneMapping")
                .value("NoToneMapping", ToneMapping::None)
                .value("Linear", ToneMapping::Linear)
                .value("Reinhard", ToneMapping::Reinhard)
                .value("Cineon", ToneMapping::Cineon)
                .value("ACESFilmic", ToneMapping::ACESFilmic)
                .value("Neutral", ToneMapping::Neutral)
                // AgX (Sobotka / three.js AgXToneMapping): the gentlest
                // highlight roll-off of the set. Vulkan renderers only.
                .value("AgX", ToneMapping::AgX);

        // ---- LIDAR value types (helpers/LidarTypes.hpp + LidarModel.hpp) -----
        // Pure data structs shared by the GL LidarSensor and the Vulkan
        // PathTracedLidarSensor. Bound here (always-compiled, GL-safe) as plain
        // value types; the scan itself is a separate, renderer-side step.
        py::class_<LidarBeam>(m, "LidarBeam")
                .def(py::init([](const Vector3& origin, const Vector3& direction) {
                    return LidarBeam{origin, direction};
                }), py::arg("origin") = Vector3(), py::arg("direction") = Vector3())
                .def_readwrite("origin", &LidarBeam::origin)
                .def_readwrite("direction", &LidarBeam::direction);

        py::class_<LidarReturn>(m, "LidarReturn")
                .def(py::init<>())
                .def_readwrite("position", &LidarReturn::position)
                .def_readwrite("normal", &LidarReturn::normal)
                .def_readwrite("distance", &LidarReturn::distance)
                .def_readwrite("intensity", &LidarReturn::intensity)
                .def_readwrite("hit_instance_id", &LidarReturn::hitInstanceId)
                .def_readwrite("return_no", &LidarReturn::returnNo)
                // 0 = surface, 1 = volume scatter (fog / dust / snow).
                .def_readwrite("return_kind", &LidarReturn::returnKind)
                .def("__repr__", [](const LidarReturn& r) {
                    std::ostringstream o;
                    o << "LidarReturn(distance=" << r.distance << ", intensity=" << r.intensity
                      << ", hit_instance_id=" << r.hitInstanceId << ", return_no=" << r.returnNo << ")";
                    return o.str();
                });

        py::class_<LidarParams>(m, "LidarParams")
                .def(py::init<>())
                .def_readwrite("max_range", &LidarParams::maxRange)
                .def_readwrite("min_range", &LidarParams::minRange)
                .def_readwrite("laser_power", &LidarParams::laserPower)
                .def_readwrite("reference_range", &LidarParams::referenceRange)
                .def_readwrite("atmospheric_extinction", &LidarParams::atmosphericExtinction)
                .def_readwrite("detector_threshold", &LidarParams::detectorThreshold)
                .def_readwrite("max_returns", &LidarParams::maxReturns)
                .def_readwrite("samples_per_beam", &LidarParams::samplesPerBeam)
                .def_readwrite("beam_divergence_mrad", &LidarParams::beamDivergenceMrad)
                .def_readwrite("medium_surface_y", &LidarParams::mediumSurfaceY)
                .def_readwrite("medium_extinction", &LidarParams::mediumExtinction)
                .def_readwrite("medium_albedo", &LidarParams::mediumAlbedo)
                .def_readwrite("medium_anisotropy", &LidarParams::mediumAnisotropy)
                .def_readwrite("paired_clean_trace", &LidarParams::pairedCleanTrace,
                               "Trace every beam twice in one dispatch -- as-is, and with the "
                               "ParticleField density medium off, same beams and RNG keys. The "
                               "difference IS the degradation. PathTracedLidarSensor.scan() "
                               "returns the clean leg under the 'clean' key.")
                .def_readwrite("optical_media", &LidarParams::opticalMedia,
                               "True (default) for light: the trace goes through the scene's fog and every "
                               "ParticleField density volume. False for rays that are not light (a radar, a "
                               "sonar): those media are skipped; the dedicated medium still applies.");

        py::class_<LidarModel>(m, "LidarModel",
                               "A spinning LIDAR's beam pattern: the beams' elevations and the azimuth sweep, for PathTracedLidarSensor(model) and LidarSensor. "
                               "Conventions: azimuth 0 is the sensor's local -Z (forward) and positive azimuth turns toward local +X, i.e. clockwise seen from above; "
                               "elevation > 0 is upward. The sweep is HALF-OPEN, [azimuth_min, azimuth_max): see azimuth_max. "
                               "Presets: vlp16(), hdl32e(), os1_64(), os0_128().")
                .def(py::init<>())
                .def_readwrite("elevation_angles", &LidarModel::elevationAngles,
                               "Beam elevations in degrees. A list COPY in both directions: assign the property to change it; appending to, or indexing into, what the getter returned changes nothing.")
                .def_readwrite("azimuth_resolution", &LidarModel::azimuthResolution,
                               "Step between azimuth columns, degrees. The scan has round((azimuth_max - azimuth_min) / azimuth_resolution) columns.")
                .def_readwrite("azimuth_min", &LidarModel::azimuthMin,
                               "Where the sweep starts, degrees: 0 = local -Z (forward), positive toward local +X (clockwise seen from above). Default -180.")
                .def_readwrite("azimuth_max", &LidarModel::azimuthMax,
                               "Where the sweep ends, degrees, EXCLUDED: columns run from azimuth_min in steps of azimuth_resolution up to but not including azimuth_max, "
                               "so -180..180 at 0.5 deg is 720 columns with no doubled seam. For a grid that includes both ends (Gazebo's N samples over a sweep) "
                               "use azimuth_resolution = sweep / (N - 1) and azimuth_max = azimuth_min + N * azimuth_resolution. Default 180.")
                .def_static("vlp16", &LidarModel::VLP16, "Velodyne VLP-16: 16 beams, +/-15deg elevation.")
                .def_static("hdl32e", &LidarModel::HDL32E, "Velodyne HDL-32E: 32 beams, -30.67..+10.67deg.")
                .def_static("os1_64", &LidarModel::OS1_64, "Ouster OS1-64: 64 beams, +/-22.5deg elevation, 1024 columns/rev.")
                .def_static("os0_128", &LidarModel::OS0_128, "Ouster OS0-128: 128 beams, +/-45deg elevation, 1024 columns/rev.")
                .def("__repr__", [](const LidarModel& lm) {
                    std::ostringstream o;
                    o << "LidarModel(beams=" << lm.elevationAngles.size()
                      << ", azimuth_resolution=" << lm.azimuthResolution << ")";
                    return o.str();
                });

        // ---- Imaging sonar value types (helpers/SonarModel.hpp) --------------
        // The renderer-free half of SonarSensor: fan geometry, the echogram,
        // and per-target reflectivity. The sensor itself is Vulkan-side.
        py::class_<SonarModel>(m, "SonarModel",
                               "Fan geometry + echo model of an imaging sonar. Angles in the LIDAR frame "
                               "(azimuth 0 = local -Z, positive toward +X, elevation up). Presets carry "
                               "swath / beams / aperture / range from the datasheet; no beam pattern.")
                .def(py::init<>())
                .def_readwrite("horizontal_fov", &SonarModel::horizontalFov, "Full swath, degrees.")
                .def_readwrite("beams", &SonarModel::beams, "Azimuth beams across the swath.")
                .def_readwrite("vertical_aperture", &SonarModel::verticalAperture, "Full vertical aperture, degrees.")
                .def_readwrite("vertical_samples", &SonarModel::verticalSamples, "Rays per beam through the aperture.")
                .def_readwrite("max_range", &SonarModel::maxRange)
                .def_readwrite("min_range", &SonarModel::minRange, "Blind zone: closer surfaces are traced through.")
                .def_readwrite("range_bins", &SonarModel::rangeBins)
                .def_readwrite("attenuation", &SonarModel::attenuation,
                               "One-way amplitude attenuation, 1/m, applied over the two-way path.")
                .def_readwrite("incidence_floor", &SonarModel::incidenceFloor,
                               "strength *= floor + (1 - floor) * |n.d|; 0 = Lambertian.")
                .def_property_readonly("ray_count", &SonarModel::rayCount)
                .def_property_readonly("bin_width", &SonarModel::binWidth)
                .def_static("wide130", &SonarModel::Wide130, "130 x 20 deg, 256 beams, 20 m (the default).")
                .def_static("oculus_m750d", &SonarModel::OculusM750d, "Blueprint Oculus M750d, 750 kHz: 130 x 20 deg, 512 beams, 120 m.")
                .def_static("blueview_m900", &SonarModel::BlueViewM900, "Teledyne BlueView M900-130: 130 x 20 deg, 768 beams, 100 m.")
                .def_static("gemini_720is", &SonarModel::Gemini720is, "Tritech Gemini 720is: 120 x 20 deg, 512 beams, 120 m.")
                .def("__repr__", [](const SonarModel& s) {
                    std::ostringstream o;
                    o << "SonarModel(fov=" << s.horizontalFov << ", beams=" << s.beams
                      << ", aperture=" << s.verticalAperture << ", samples=" << s.verticalSamples
                      << ", max_range=" << s.maxRange << ", bins=" << s.rangeBins << ")";
                    return o.str();
                });

        py::class_<SonarImage>(m, "SonarImage",
                               "One sonar frame: echo strength in [0, 1] per (beam, range bin).")
                .def(py::init<>())
                .def_readonly("beams", &SonarImage::beams)
                .def_readonly("bins", &SonarImage::bins)
                .def_readonly("max_range", &SonarImage::maxRange)
                .def_readonly("time", &SonarImage::time, "Sim time the rays were fired at.")
                .def_property_readonly("intensity", [](const SonarImage& img) {
                    // A (beams, bins) float32 copy: the image is rewritten by the
                    // next scan, and a view into it would change under the caller.
                    py::array_t<float> a({static_cast<py::ssize_t>(img.beams), static_cast<py::ssize_t>(img.bins)});
                    if (!img.intensity.empty())
                        std::memcpy(a.mutable_data(), img.intensity.data(), img.intensity.size() * sizeof(float));
                    return a;
                }, "Echo strength as a (beams, bins) float32 array, beam 0 = left-most.")
                .def("range_of_bin", &SonarImage::rangeOfBin, py::arg("bin"));

        py::class_<SonarReflectivity>(m, "SonarReflectivity",
                                      "Echo strength per target, keyed on the stable instance id "
                                      "(renderer.set_object_instance_id). Unlisted surfaces echo at "
                                      "default_value; volume-scatter returns at volume.")
                .def(py::init<>())
                .def_readwrite("default_value", &SonarReflectivity::defaultValue)
                .def_readwrite("volume", &SonarReflectivity::volume)
                .def("set", &SonarReflectivity::set, py::arg("instance_id"), py::arg("reflectivity"))
                .def("get", [](const SonarReflectivity& r, std::int32_t id) {
                    const auto it = r.byInstance.find(id);
                    return it == r.byInstance.end() ? r.defaultValue : it->second;
                }, py::arg("instance_id"))
                .def("clear", [](SonarReflectivity& r) { r.byInstance.clear(); });

        m.def("sonar_ray_directions", [](const SonarModel& model) {
            const auto dirs = sonarRayDirections(model);
            py::array_t<float> a({static_cast<py::ssize_t>(dirs.size()), static_cast<py::ssize_t>(3)});
            auto* p = a.mutable_data();
            for (std::size_t i = 0; i < dirs.size(); ++i) {
                p[3 * i + 0] = dirs[i].x;
                p[3 * i + 1] = dirs[i].y;
                p[3 * i + 2] = dirs[i].z;
            }
            return a;
        }, py::arg("model"),
           "Sensor-local unit ray directions, (beams * vertical_samples, 3), beam-major. The table "
           "a SonarSensor traces; also what to feed renderer.scan_lidar for a hand-rolled fan.");

        // ---- Imaging sonar + marine radar physics (helpers/ImagingSonarModel.hpp,
        //      helpers/MarineRadarModel.hpp) ------------------------------------
        // The renderer-free halves of ImagingSonar and MarineRadar: the models,
        // their materials, the frames they produce and the displays that draw them.
        auto f32 = [](const std::vector<float>& v, py::ssize_t rows, py::ssize_t cols) {
            py::array_t<float> a({rows, cols});
            if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(float));
            return a;
        };
        auto i32 = [](const std::vector<std::int32_t>& v, py::ssize_t rows, py::ssize_t cols) {
            py::array_t<std::int32_t> a({rows, cols});
            if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(std::int32_t));
            return a;
        };
        // A display's RGBA (top row first) into a uint8 texture of the same size,
        // flipped to the texture's bottom-up rows, marked dirty.
        auto uploadRgba = [](const std::vector<std::uint8_t>& src, unsigned w, unsigned h, Texture& t) {
            if (t.images().empty() || t.image().isFloat() || t.image().isHalfFloat())
                throw std::runtime_error("upload: not a uint8 texture (see tp.data_texture)");
            auto& img = t.image();
            if (img.width() != w || img.height() != h)
                throw std::runtime_error("upload: the texture must be the display's size");
            auto& dst = img.data<unsigned char>();
            dst.resize(static_cast<std::size_t>(w) * h * 4);
            const std::size_t row = static_cast<std::size_t>(w) * 4;
            for (unsigned y = 0; y < h; ++y) std::memcpy(&dst[(h - 1 - y) * row], &src[y * row], row);
            t.needsUpdate();
        };
        auto rgbaArray = [](const std::vector<std::uint8_t>& v, unsigned w, unsigned h) {
            py::array_t<std::uint8_t> a({static_cast<py::ssize_t>(h), static_cast<py::ssize_t>(w), static_cast<py::ssize_t>(4)});
            if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size());
            return a;
        };

        py::enum_<echo::Taper>(m, "ArrayTaper", "Aperture taper of a line array: the sidelobe level / beamwidth trade.")
                .value("Uniform", echo::Taper::Uniform)
                .value("Hann", echo::Taper::Hann)
                .value("Hamming", echo::Taper::Hamming)
                .value("Taylor25", echo::Taper::Taylor25);
        py::enum_<echo::PulseKind>(m, "PulseKind", "Transmitted pulse: CW (triangle range response) or a Hann-weighted chirp.")
                .value("CW", echo::PulseKind::CW)
                .value("Chirp", echo::PulseKind::Chirp);
        py::enum_<RadarPolarization>(m, "RadarPolarization")
                .value("HH", RadarPolarization::HH)
                .value("VV", RadarPolarization::VV);
        py::enum_<SonarEchoKind>(m, "SonarEchoKind")
                .value("NoEcho", SonarEchoKind::None)
                .value("Direct", SonarEchoKind::Direct)
                .value("Multipath", SonarEchoKind::Multipath)
                .value("Volume", SonarEchoKind::Volume);

        py::class_<WaterProperties>(m, "WaterProperties",
                                    "Iso-velocity water: Mackenzie (1981) sound speed, Francois & Garrison (1982) absorption.")
                .def(py::init<>())
                .def_readwrite("temperature", &WaterProperties::temperature, "deg C")
                .def_readwrite("salinity", &WaterProperties::salinity, "PSU")
                .def_readwrite("depth", &WaterProperties::depth, "m")
                .def_readwrite("ph", &WaterProperties::pH)
                .def("sound_speed", &WaterProperties::soundSpeed, "m/s")
                .def("absorption_db_per_km", &WaterProperties::absorptionDbPerKm, py::arg("frequency_hz"));

        py::class_<AcousticMaterial>(m, "AcousticMaterial",
                                     "Backscatter per unit area: Lambert mu cos^2 plus a Kirchhoff facet glint.")
                .def(py::init<>())
                .def(py::init([](float lambert, float reflection, float slope) {
                         return AcousticMaterial{lambert, reflection, slope};
                     }),
                     py::arg("lambert_db"), py::arg("reflection_loss_db") = -10.f, py::arg("rms_slope") = 0.15f)
                .def_readwrite("lambert_db", &AcousticMaterial::lambertDb)
                .def_readwrite("reflection_loss_db", &AcousticMaterial::reflectionLossDb)
                .def_readwrite("rms_slope", &AcousticMaterial::rmsSlope)
                .def("sigma0", &AcousticMaterial::sigma0, py::arg("cos_theta"))
                .def_static("mud", &AcousticMaterial::Mud)
                .def_static("sand", &AcousticMaterial::Sand)
                .def_static("gravel", &AcousticMaterial::Gravel)
                .def_static("rock", &AcousticMaterial::Rock)
                .def_static("concrete", &AcousticMaterial::Concrete)
                .def_static("steel", &AcousticMaterial::Steel)
                .def_static("fish", &AcousticMaterial::Fish)
                .def_static("net", &AcousticMaterial::Net)
                .def_static("sea_surface", &AcousticMaterial::SeaSurface);

        py::class_<AcousticMaterials>(m, "AcousticMaterials", "Acoustic material per stable instance id.")
                .def(py::init<>())
                .def_readwrite("default_material", &AcousticMaterials::defaultMaterial)
                .def("set", &AcousticMaterials::set, py::arg("instance_id"), py::arg("material"))
                .def("get", [](const AcousticMaterials& a, std::int32_t id) { return a.of(id); }, py::arg("instance_id"))
                .def("clear", [](AcousticMaterials& a) { a.byInstance.clear(); });

        py::class_<ImagingSonarModel>(m, "ImagingSonarModel",
                                      "A forward-looking multibeam imaging sonar: transducer, fan geometry (baked "
                                      "at rebuild), range, water, noise, surface multipath and display controls.")
                .def(py::init<>())
                .def_readwrite("frequency", &ImagingSonarModel::frequency, "Hz")
                .def_readwrite("source_level_db", &ImagingSonarModel::sourceLevelDb, "dB re 1 uPa at 1 m")
                .def_readwrite("horizontal_fov", &ImagingSonarModel::horizontalFov)
                .def_readwrite("beams", &ImagingSonarModel::beams)
                .def_readwrite("horizontal_beamwidth", &ImagingSonarModel::horizontalBeamwidth)
                .def_readwrite("horizontal_taper", &ImagingSonarModel::horizontalTaper)
                .def_readwrite("vertical_beamwidth", &ImagingSonarModel::verticalBeamwidth)
                .def_readwrite("azimuth_oversample", &ImagingSonarModel::azimuthOversample)
                .def_readwrite("vertical_samples", &ImagingSonarModel::verticalSamples)
                .def_readwrite("pattern_span_beamwidths", &ImagingSonarModel::patternSpanBeamwidths)
                .def_readwrite("seed", &ImagingSonarModel::seed)
                .def_readwrite("min_range", &ImagingSonarModel::minRange)
                .def_readwrite("housing_range", &ImagingSonarModel::housingRange,
                               "Where the trace starts (the transducer's face); the blind zone still occludes.")
                .def_readwrite("max_range", &ImagingSonarModel::maxRange)
                .def_readwrite("range_bins", &ImagingSonarModel::rangeBins)
                .def_readwrite("range_resolution", &ImagingSonarModel::rangeResolution)
                .def_readwrite("pulse", &ImagingSonarModel::pulse)
                .def_readwrite("water", &ImagingSonarModel::water)
                .def_readwrite("volume_backscatter_db", &ImagingSonarModel::volumeBackscatterDb)
                .def_readwrite("noise_spectrum_level_db", &ImagingSonarModel::noiseSpectrumLevelDb)
                .def_readwrite("surface_multipath", &ImagingSonarModel::surfaceMultipath)
                .def_readwrite("surface_y", &ImagingSonarModel::surfaceY)
                .def_readwrite("surface_rms_height", &ImagingSonarModel::surfaceRmsHeight)
                .def_readwrite("incoherent_surface_loss_db", &ImagingSonarModel::incoherentSurfaceLossDb)
                .def_readwrite("tvg_spreading", &ImagingSonarModel::tvgSpreading)
                .def_readwrite("gain_db", &ImagingSonarModel::gainDb)
                .def_readwrite("dynamic_range_db", &ImagingSonarModel::dynamicRangeDb)
                .def_property_readonly("wavelength", &ImagingSonarModel::wavelength)
                .def_property_readonly("bin_width", &ImagingSonarModel::binWidth)
                .def("beam_bearing_deg", &ImagingSonarModel::beamBearingDeg, py::arg("beam"))
                .def_static("oculus_m750d", &ImagingSonarModel::OculusM750d, "750 kHz: 130 x 20 deg, 512 beams, 1 deg.")
                .def_static("oculus_m750d_high", &ImagingSonarModel::OculusM750dHigh, "1.2 MHz: 70 x 12 deg, 512 beams, 0.6 deg.")
                .def_static("gemini_720is", &ImagingSonarModel::Gemini720is, "720 kHz: 120 x 20 deg, 512 beams, 0.5 deg.")
                .def_static("blueview_m900", &ImagingSonarModel::BlueViewM900, "900 kHz: 130 x 20 deg, 768 beams, 1 deg.");

        py::class_<SonarFrame>(m, "SonarFrame", "One ping: echo level, display value and ground-truth label per (beam, bin).")
                .def(py::init<>())
                .def_readonly("beams", &SonarFrame::beams)
                .def_readonly("bins", &SonarFrame::bins)
                .def_readonly("min_range", &SonarFrame::minRange)
                .def_readonly("max_range", &SonarFrame::maxRange)
                .def_readonly("time", &SonarFrame::time)
                .def_readonly("noise_level_db", &SonarFrame::noiseLevelDb)
                .def_property_readonly("bearings_deg", [](const SonarFrame& f) {
                    py::array_t<float> a(static_cast<py::ssize_t>(f.bearingsDeg.size()));
                    if (!f.bearingsDeg.empty()) std::memcpy(a.mutable_data(), f.bearingsDeg.data(), f.bearingsDeg.size() * sizeof(float));
                    return a;
                })
                .def_property_readonly("level_db", [f32](const SonarFrame& f) { return f32(f.levelDb, f.beams, f.bins); },
                                       "(beams, bins) float32, dB re 1 uPa.")
                .def_property_readonly("display", [f32](const SonarFrame& f) { return f32(f.display, f.beams, f.bins); },
                                       "(beams, bins) float32 in [0, 1] after TVG, gain and log compression.")
                .def_property_readonly("label", [i32](const SonarFrame& f) { return i32(f.label, f.beams, f.bins); },
                                       "(beams, bins) int32: instance id of the strongest echo, -1 none, -2 volume.")
                .def_property_readonly("label_kind", [](const SonarFrame& f) {
                    py::array_t<std::uint8_t> a({static_cast<py::ssize_t>(f.beams), static_cast<py::ssize_t>(f.bins)});
                    if (!f.labelKind.empty()) std::memcpy(a.mutable_data(), f.labelKind.data(), f.labelKind.size());
                    return a;
                }, "(beams, bins) uint8 SonarEchoKind of the strongest echo.")
                .def("range_of_bin", &SonarFrame::rangeOfBin, py::arg("bin"));

        py::class_<SonarFanDisplay>(m, "SonarFanDisplay", "Draws a SonarFrame as the operator's fan (RGBA, top row first).")
                .def(py::init<unsigned, unsigned>(), py::arg("width") = 640, py::arg("height") = 400)
                .def_readwrite("show_labels", &SonarFanDisplay::showLabels)
                .def_readwrite("ring_step", &SonarFanDisplay::ringStep)
                .def("draw", &SonarFanDisplay::draw, py::arg("frame"), py::arg("fov_deg"))
                .def_property_readonly("width", &SonarFanDisplay::width)
                .def_property_readonly("height", &SonarFanDisplay::height)
                .def("rgba", [rgbaArray](const SonarFanDisplay& d) { return rgbaArray(d.rgba(), d.width(), d.height()); },
                     "(height, width, 4) uint8 copy.")
                .def("upload", [uploadRgba](const SonarFanDisplay& d, Texture& t) { uploadRgba(d.rgba(), d.width(), d.height(), t); },
                     py::arg("texture"), "Write the fan into a same-sized tp.data_texture (rows flipped) and mark it dirty.");

        m.def("nrl_sea_clutter_db", &nrlSeaClutterDb, py::arg("grazing_deg"), py::arg("frequency_ghz"),
              py::arg("sea_state"), py::arg("polarization") = RadarPolarization::HH,
              "NRL sea clutter reflectivity sigma0 (dB m^2/m^2), Gregers-Hansen & Mital 2012.");
        m.def("douglas_wave_height", &douglasWaveHeight, py::arg("sea_state"),
              "Mid-band significant wave height (m) of a Douglas sea state.");
        m.def("sea_state_from_wave_height", &seaStateFromWaveHeight, py::arg("hs"),
              "Douglas sea state of a significant wave height (m): the inverse of douglas_wave_height "
              "(0 at 0 m, 6 at 5 m and above).");
        m.def("rain_volume_reflectivity", &rainVolumeReflectivity, py::arg("rain_rate"), py::arg("wavelength"),
              "Rain's radar volume reflectivity eta (1/m) at rain_rate mm/h and wavelength m "
              "(Marshall-Palmer Z = 200 R^1.6, |K|^2 = 0.93).");
        m.def("rain_specific_attenuation", &rainSpecificAttenuation, py::arg("rain_rate"),
              "Rain's one-way specific attenuation (dB/km) at rain_rate mm/h near 9.4 GHz: 0.0101 R^1.276.");

        py::class_<RadarMaterial>(m, "RadarMaterial",
                                  "Radar backscatter per unit area: Lambert + Kirchhoff glint + an isotropic term, or the NRL sea.")
                .def(py::init<>())
                .def_readwrite("lambert_db", &RadarMaterial::lambertDb)
                .def_readwrite("reflection_loss_db", &RadarMaterial::reflectionLossDb)
                .def_readwrite("rms_slope", &RadarMaterial::rmsSlope)
                .def_readwrite("isotropic_db", &RadarMaterial::isotropicDb)
                .def_readwrite("sea", &RadarMaterial::sea)
                .def("sigma0", &RadarMaterial::sigma0, py::arg("cos_theta"))
                .def_static("sea_surface", &RadarMaterial::Sea)
                .def_static("metal", &RadarMaterial::Metal)
                .def_static("fibreglass", &RadarMaterial::Fibreglass)
                .def_static("rock", &RadarMaterial::Rock)
                .def_static("vegetation", &RadarMaterial::Vegetation)
                .def_static("concrete", &RadarMaterial::Concrete)
                .def_static("radar_reflector", &RadarMaterial::RadarReflector);

        py::class_<RadarMaterials>(m, "RadarMaterials", "Radar material per stable instance id.")
                .def(py::init<>())
                .def_readwrite("default_material", &RadarMaterials::defaultMaterial)
                .def("set", &RadarMaterials::set, py::arg("instance_id"), py::arg("material"))
                .def("get", [](const RadarMaterials& a, std::int32_t id) { return a.of(id); }, py::arg("instance_id"))
                .def("clear", [](RadarMaterials& a) { a.byInstance.clear(); });

        py::class_<MarineRadarModel>(m, "MarineRadarModel",
                                     "A rotating marine radar: transmitter, antenna (geometry baked at rebuild), "
                                     "receiver and the operator's controls. The sea state and the rain come from "
                                     "MarineRadar.weather.")
                .def(py::init<>())
                .def_readwrite("frequency", &MarineRadarModel::frequency)
                .def_readwrite("peak_power_w", &MarineRadarModel::peakPowerW)
                .def_readwrite("polarization", &MarineRadarModel::polarization)
                .def_readwrite("horizontal_beamwidth", &MarineRadarModel::horizontalBeamwidth)
                .def_readwrite("horizontal_taper", &MarineRadarModel::horizontalTaper)
                .def_readwrite("vertical_beamwidth", &MarineRadarModel::verticalBeamwidth)
                .def_readwrite("antenna_efficiency", &MarineRadarModel::antennaEfficiency)
                .def_readwrite("rpm", &MarineRadarModel::rpm)
                .def_readwrite("spokes", &MarineRadarModel::spokes)
                .def_readwrite("min_range", &MarineRadarModel::minRange,
                               "(geometry) The blind zone, m; a new value rebuilds at the next update().")
                .def_readwrite("housing_range", &MarineRadarModel::housingRange,
                               "Where the trace starts (the radome); the blind zone still occludes.")
                .def_readwrite("max_range", &MarineRadarModel::maxRange,
                               "(geometry) m; a new value rebuilds at the next update().")
                .def_readwrite("range_bins", &MarineRadarModel::rangeBins,
                               "(geometry) A new value rebuilds at the next update().")
                .def_readwrite("pulse_length", &MarineRadarModel::pulseLength, "s")
                .def_readwrite("noise_figure_db", &MarineRadarModel::noiseFigureDb)
                .def_readwrite("system_loss_db", &MarineRadarModel::systemLossDb)
                .def_readwrite("azimuth_samples", &MarineRadarModel::azimuthSamples)
                .def_readwrite("elevation_samples", &MarineRadarModel::elevationSamples)
                .def_readwrite("horizon_share", &MarineRadarModel::horizonShare)
                .def_readwrite("above_horizon_share", &MarineRadarModel::aboveHorizonShare,
                               "Share of the elevation samples just above the horizon (masts, reflectors).")
                .def_readwrite("pattern_span_beamwidths", &MarineRadarModel::patternSpanBeamwidths)
                .def_readwrite("seed", &MarineRadarModel::seed)
                .def_readwrite("sea_level", &MarineRadarModel::seaLevel)
                .def_readwrite("multipath", &MarineRadarModel::multipath)
                .def_readwrite("gain_db", &MarineRadarModel::gainDb)
                .def_readwrite("threshold_db", &MarineRadarModel::thresholdDb)
                .def_readwrite("dynamic_range_db", &MarineRadarModel::dynamicRangeDb)
                .def_readwrite("sea_clutter_db", &MarineRadarModel::seaClutterDb, "STC depth at min range")
                .def_readwrite("stc_range", &MarineRadarModel::stcRange)
                .def_readwrite("rain_clutter", &MarineRadarModel::rainClutter, "FTC 0..1")
                .def_property_readonly("wavelength", &MarineRadarModel::wavelength)
                .def_property_readonly("antenna_gain", &MarineRadarModel::antennaGain)
                .def_property_readonly("revolution_period", &MarineRadarModel::revolutionPeriod)
                .def_static("open_array_4ft", &MarineRadarModel::OpenArray4ft, "4 ft open array, 4 kW: 1.8 x 22 deg.")
                .def_static("open_array_6ft", &MarineRadarModel::OpenArray6ft, "6 ft open array, 12 kW: 1.2 x 22 deg.")
                .def_static("radome_24in", &MarineRadarModel::Radome24in, "24 in radome, 4 kW: 3.9 x 25 deg.");

        py::class_<RadarPolarImage>(m, "RadarPolarImage", "The last revolution, spoke by spoke (relative bearing).")
                .def_readonly("spokes", &RadarPolarImage::spokes)
                .def_readonly("bins", &RadarPolarImage::bins)
                .def_readonly("min_range", &RadarPolarImage::minRange)
                .def_readonly("max_range", &RadarPolarImage::maxRange)
                .def_property_readonly("display", [f32](const RadarPolarImage& p) { return f32(p.display, p.spokes, p.bins); })
                .def_property_readonly("snr_db", [f32](const RadarPolarImage& p) { return f32(p.snrDb, p.spokes, p.bins); })
                .def_property_readonly("label", [i32](const RadarPolarImage& p) { return i32(p.label, p.spokes, p.bins); },
                                       "(spokes, bins) int32: instance id of the strongest contributor, -1 none, -3 rain.")
                .def_property_readonly("time", [](const RadarPolarImage& p) {
                    py::array_t<double> a(static_cast<py::ssize_t>(p.time.size()));
                    if (!p.time.empty()) std::memcpy(a.mutable_data(), p.time.data(), p.time.size() * sizeof(double));
                    return a;
                })
                .def_property_readonly("world_bearing_deg", [](const RadarPolarImage& p) {
                    py::array_t<float> a(static_cast<py::ssize_t>(p.worldBearingDeg.size()));
                    if (!p.worldBearingDeg.empty()) std::memcpy(a.mutable_data(), p.worldBearingDeg.data(), p.worldBearingDeg.size() * sizeof(float));
                    return a;
                });

        py::class_<RadarPpiDisplay::Style>(m, "RadarPpiStyle")
                .def(py::init<>())
                .def_readwrite("afterglow_seconds", &RadarPpiDisplay::Style::afterglowSeconds)
                .def_readwrite("trail_seconds", &RadarPpiDisplay::Style::trailSeconds)
                .def_readwrite("ring_step", &RadarPpiDisplay::Style::ringStep)
                .def_readwrite("show_labels", &RadarPpiDisplay::Style::showLabels);
        py::class_<RadarPpiDisplay>(m, "RadarPpiDisplay", "Draws a RadarPolarImage as a PPI scope (RGBA square, top row first).")
                .def(py::init<unsigned>(), py::arg("size") = 512)
                .def_readwrite("style", &RadarPpiDisplay::style)
                .def("draw", &RadarPpiDisplay::draw, py::arg("image"), py::arg("now"), py::arg("heading_deg"),
                     py::arg("sweep_deg"), py::arg("north_up"), py::arg("range_shown"))
                .def_property_readonly("size", &RadarPpiDisplay::size)
                .def("rgba", [rgbaArray](const RadarPpiDisplay& d) { return rgbaArray(d.rgba(), d.size(), d.size()); },
                     "(size, size, 4) uint8 copy.")
                .def("upload", [uploadRgba](const RadarPpiDisplay& d, Texture& t) { uploadRgba(d.rgba(), d.size(), d.size(), t); },
                     py::arg("texture"), "Write the scope into a same-sized tp.data_texture (rows flipped) and mark it dirty.");

        // ---- EglContext ------------------------------------------------------
        // Registered BEFORE GLRenderer on purpose: pybind11 bakes a signature at
        // def() time, so a GLRenderer overload taking a context that is not yet
        // known would render the argument as "threepp::EglContext" — which
        // gen_stubs.py's IGNORE_INVALID_EXPRESSIONS regex then quietly degrades
        // to "..." in the stub, with no build error.
        py::class_<EglContext>(m, "EglContext")
                .def(py::init([](int width, int height, int device, bool require_hardware, bool surfaceless) {
                         EglContext::Parameters p;
                         p.width = width;
                         p.height = height;
                         p.device = device;
                         p.requireHardware = require_hardware;
                         p.surfaceless = surfaceless;
                         return std::make_unique<EglContext>(p);
                     }),
                     py::arg("width") = 1, py::arg("height") = 1, py::arg("device") = -1,
                     py::arg("require_hardware") = true, py::arg("surfaceless") = false,
                     "A hardware OpenGL context with no window system: no X server, no Wayland, no "
                     "display of any kind. This is how a compute node renders.\n\n"
                     "SIZE IT: with no render target bound the renderer draws into, and reads back "
                     "from, framebuffer 0 - which here is the pbuffer. width/height must be at "
                     "least the renderer's size, or readback returns undefined bytes silently. "
                     "GLRenderer(context, w, h) checks this for you.\n\n"
                     "require_hardware=True (the default) refuses a context whose renderer is a "
                     "software rasteriser, because a job that renders on llvmpipe succeeds, looks "
                     "correct, and wastes the whole GPU allocation.\n\n"
                     "One context per process: GLAD's function pointers are process-wide.")
                .def_property_readonly("renderer", &EglContext::renderer,
                                       "GL_RENDERER - e.g. 'NVIDIA H100 80GB HBM3/PCIe/SSE2'")
                .def_property_readonly("vendor", &EglContext::vendor)
                .def_property_readonly("version", &EglContext::version)
                .def_property_readonly("egl_vendor", &EglContext::eglVendor)
                .def_property_readonly("egl_version", &EglContext::eglVersion)
                .def_property_readonly("platform", &EglContext::platform,
                                       "'device' or 'surfaceless'")
                .def_property_readonly("device_index", &EglContext::deviceIndex)
                .def_property_readonly("cuda_device_index", &EglContext::cudaDeviceIndex,
                                       "CUDA ordinal of the bound GPU, or -1. EGL and CUDA device "
                                       "order are different enumerations - on a multi-GPU node this "
                                       "is how a render is matched to the GPU a tensor lives on.")
                .def_property_readonly("drawable_width", &EglContext::drawableWidth)
                .def_property_readonly("drawable_height", &EglContext::drawableHeight)
                .def_property_readonly("hardware_accelerated", &EglContext::hardwareAccelerated)
                .def("make_current", &EglContext::makeCurrent,
                     "Rebind to the calling thread (and re-bind desktop GL, which is per-thread).")
                .def_static("available", &EglContext::available,
                            "True when libEGL loaded and reports at least one device.")
                .def_static("device_count", &EglContext::deviceCount,
                            "How many devices eglQueryDevicesEXT reports; 0 if EGL is unusable.");

        // ---- Canvas ----------------------------------------------------------
        // A GLFW window (or a hidden surface when headless=True). Construction is
        // exposed as keyword arguments rather than the fluent Parameters builder.
        py::class_<Canvas>(m, "Canvas")
                .def(py::init([](const std::string& title, int width, int height, int antialiasing,
                                 bool vsync, bool resizable, bool headless, bool fullscreen,
                                 std::optional<std::pair<int, int>> position, bool fast_exit, bool exit_on_escape) {
                    Canvas::Parameters p;
                    p.title(title);
                    if (width > 0 && height > 0) p.size(width, height);
                    if (position) p.position(position->first, position->second);
                    p.antialiasing(antialiasing).vsync(vsync).resizable(resizable).headless(headless).fullscreen(fullscreen).fastExit(fast_exit);
                    p.exitOnKeyEscape(exit_on_escape);
                    return std::make_unique<Canvas>(p);
                }),
                     py::arg("title") = "threepp", py::arg("width") = -1, py::arg("height") = -1,
                     py::arg("antialiasing") = 4, py::arg("vsync") = true,
                     py::arg("resizable") = true, py::arg("headless") = false,
                     py::arg("fullscreen") = false, py::arg("position") = py::none(),
                     // False here where C++ defaults to true: a Python process
                     // that dies with its renderer is covered by finalization
                     // (~PyVulkanRenderer), and the ones that are not, the test
                     // suite and notebooks, recreate renderers all process long.
                     py::arg("fast_exit") = false,
                     py::arg("exit_on_escape") = true,
                     "A window (or a hidden surface when headless=True). width/height default to half "
                     "the primary monitor. fullscreen=True gives BORDERLESS windowed fullscreen: an "
                     "undecorated, non-resizable window covering the primary monitor, which ignores "
                     "width/height and resizable. It never changes the display mode, so alt-tab behaves "
                     "like any other window. headless=True wins over it (there is no window to show). "
                     "position=(x, y) places the window in screen coordinates instead of letting the OS "
                     "choose (ignored with fullscreen=True; no-op on Wayland). vsync=True shows each frame "
                     "at a refresh of the monitor and begins the next one right after it; False draws as "
                     "many as it can, to time a scene. fast_exit=True makes a "
                     "VulkanRenderer on this canvas leave its device to process exit even when it is "
                     "deleted mid-script; a renderer that dies with the interpreter does so anyway. "
                     "exit_on_escape=False stops ESC from closing the window, for apps that use ESC "
                     "themselves (a game's back / pause key); the key still reaches on_key_pressed.")
                .def("set_exit_on_escape", &Canvas::exitOnKeyEscape, py::arg("value"),
                     "Switch whether ESC closes the window (default True; see the exit_on_escape argument).")
                // Without the GIL: a frame ends with a wait for the screen, and the
                // program's other threads run in it. The callback takes it back.
                .def("animate", &Canvas::animate, py::arg("callback"), py::call_guard<py::gil_scoped_release>(),
                     "Run the render loop, calling callback() every frame until the window closes.")
                .def("animate_once", &Canvas::animateOnce, py::arg("callback"), py::call_guard<py::gil_scoped_release>(),
                     "Render a single frame; returns False when the app should quit.")
                .def("size", [](const Canvas& c) {
                    auto s = c.size();
                    return py::make_tuple(s.width(), s.height());
                })
                .def("aspect", &Canvas::aspect)
                .def_property_readonly("graphics_api", [](const Canvas& c) {
                    switch (c.graphicsApi()) {
                        case GraphicsAPI::Vulkan: return "Vulkan";
                        default: return "OpenGL";
                    }
                })
                .def("set_size", [](Canvas& c, int w, int h) { c.setSize({w, h}); }, py::arg("width"), py::arg("height"))
                .def("set_position", [](Canvas& c, int x, int y) { c.setPosition({x, y}); }, py::arg("x"), py::arg("y"),
                     "Move the window's outer top-left corner (title bar included) to (x, y) in screen "
                     "coordinates — (0, 0) keeps the whole window on screen. No-op on Wayland.")
                .def("position", [](const Canvas& c) {
                    auto p = c.position();
                    return py::make_tuple(p.first, p.second);
                })
                .def_property("fullscreen", &Canvas::isFullscreen, &Canvas::setFullscreen,
                              "Borderless windowed fullscreen, switchable at run time: True drops the "
                              "decorations and covers the monitor under the window; False brings back the "
                              "decorations, size and position it had. The display mode never changes, and "
                              "on_window_resize callbacks fire as for any resize. On a headless canvas the "
                              "request is recorded and nothing is shown.")
                .def("on_window_resize", [](Canvas& c, const ResizeCallback& cb) {
                    static int nextId = 0;
                    auto slot = std::make_shared<ResizeCallback>(cb);
                    std::erase_if(resizeSlots(), [](const auto& e) { return e.second.callback.expired(); });
                    const int id = ++nextId;
                    resizeSlots()[id] = {&c, slot};
                    c.onWindowResize([slot](WindowSize s) {
                        call_canvas_callback("Canvas.on_window_resize callback", [&] {
                            const auto callback = *slot;// a copy: the callback may remove itself
                            if (callback) callback(s.width(), s.height());
                        });
                    });
                    return id;
                }, py::arg("callback"),
                   "Register callback(width, height), called when the window is resized. Use it to "
                   "update the camera aspect (+ update_projection_matrix) and the renderer size. "
                   "Returns an id for remove_window_resize_listener.")
                .def("remove_window_resize_listener", [](Canvas& c, int id) {
                    const auto it = resizeSlots().find(id);
                    if (it == resizeSlots().end() || it->second.canvas != &c) return;
                    const auto slot = it->second.callback.lock();
                    resizeSlots().erase(it);
                    if (slot) *slot = nullptr;
                }, py::arg("id"),
                   "Remove a resize callback by the id on_window_resize returned; an unknown id is ignored.")
                .def("is_key_down", [](const Canvas& c, const std::string& key) { return c.isKeyDown(keyFromName(key)); },
                     py::arg("key"),
                     "Poll whether a key is currently held — e.g. 'W','A','S','D','SPACE','UP','LEFT'. "
                     "Query per-frame for continuous controls (WASD driving). False while a tp.ui field, menu or dialog has the keyboard; never sticks.")
                // ---- input events --------------------------------------------
                // Callbacks run inside animate/animate_once, which the Vulkan renderer's
                // frame drive calls with the GIL released: each takes it itself, for its
                // whole body (call_canvas_callback). An exception raised in one is
                // reported as unraisable and dispatch continues: it must never unwind
                // through GLFW's C callback stack.
                .def("on_key_pressed", [](Canvas& c, const std::function<void(std::string, int)>& cb) {
                    return c.onKeyPressed([cb](KeyEvent e) {
                        call_canvas_callback("Canvas.on_key_pressed callback",
                                             [&] { cb(keyName(e.key), e.mods); });
                    });
                }, py::arg("callback"),
                   "Register callback(key, mods), called once when a key goes down. key is the name "
                   "is_key_down takes ('W', 'SPACE', 'UP', 'KP8', 'SHIFT', 'F1', ...); mods is the "
                   "modifier bitmask (1 shift, 2 ctrl, 4 alt, 8 super). Returns an id for "
                   "remove_key_listener.")
                .def("on_key_released", [](Canvas& c, const std::function<void(std::string, int)>& cb) {
                    return c.onKeyReleased([cb](KeyEvent e) {
                        call_canvas_callback("Canvas.on_key_released callback",
                                             [&] { cb(keyName(e.key), e.mods); });
                    });
                }, py::arg("callback"),
                   "Register callback(key, mods), called when a key is released. Same key names and "
                   "mods bitmask as on_key_pressed. Returns an id for remove_key_listener.")
                .def("on_key_repeat", [](Canvas& c, const std::function<void(std::string, int)>& cb) {
                    return c.onKeyRepeat([cb](KeyEvent e) {
                        call_canvas_callback("Canvas.on_key_repeat callback",
                                             [&] { cb(keyName(e.key), e.mods); });
                    });
                }, py::arg("callback"),
                   "Register callback(key, mods), called on the OS key auto-repeat while a key is held. "
                   "Same key names and mods bitmask as on_key_pressed. Returns an id for "
                   "remove_key_listener.")
                .def("remove_key_listener", [](Canvas& c, int id) { c.removeKeyListener(id); }, py::arg("id"),
                     "Remove a key callback by the id its on_key_* call returned; an unknown id is ignored.")
                .def("on_mouse_down", [](Canvas& c, const std::function<void(int, float, float)>& cb) {
                    return c.onMouseDown([cb](int button, Vector2 p) {
                        call_canvas_callback("Canvas.on_mouse_down callback",
                                             [&] { cb(button, p.x, p.y); });
                    });
                }, py::arg("callback"),
                   "Register callback(button, x, y), called when a mouse button goes down (0 left, "
                   "1 right, 2 middle). x, y are window pixels, origin top-left, matching size(); "
                   "NDC for Raycaster.set_from_camera is nx = 2*x/w - 1, ny = 1 - 2*y/h. Returns an "
                   "id for remove_mouse_listener.")
                .def("on_mouse_up", [](Canvas& c, const std::function<void(int, float, float)>& cb) {
                    return c.onMouseUp([cb](int button, Vector2 p) {
                        call_canvas_callback("Canvas.on_mouse_up callback",
                                             [&] { cb(button, p.x, p.y); });
                    });
                }, py::arg("callback"),
                   "Register callback(button, x, y), called when a mouse button is released. Same "
                   "buttons and window-pixel coordinates as on_mouse_down. Returns an id for "
                   "remove_mouse_listener.")
                .def("on_mouse_move", [](Canvas& c, const std::function<void(float, float)>& cb) {
                    return c.onMouseMove([cb](Vector2 p) {
                        call_canvas_callback("Canvas.on_mouse_move callback", [&] { cb(p.x, p.y); });
                    });
                }, py::arg("callback"),
                   "Register callback(x, y), called when the cursor moves over the window. x, y are "
                   "window pixels, origin top-left; NDC is nx = 2*x/w - 1, ny = 1 - 2*y/h. Returns "
                   "an id for remove_mouse_listener.")
                .def("on_mouse_wheel", [](Canvas& c, const std::function<void(float, float)>& cb) {
                    return c.onMouseWheel([cb](Vector2 d) {
                        call_canvas_callback("Canvas.on_mouse_wheel callback", [&] { cb(d.x, d.y); });
                    });
                }, py::arg("callback"),
                   "Register callback(dx, dy), called on scroll; dy > 0 scrolls up/away, in wheel "
                   "notches (fractional on touchpads). Returns an id for remove_mouse_listener.")
                .def("remove_mouse_listener", [](Canvas& c, int id) { c.removeMouseListener(id); }, py::arg("id"),
                     "Remove a mouse callback by the id its on_mouse_* call returned; an unknown id is ignored.")
                .def("mouse_position", [](const Canvas& c) {
                    const auto p = c.mousePosition();
                    return py::make_tuple(p.x, p.y);
                }, "The last cursor position over the window as (x, y) window pixels, origin top-left; "
                   "(0.0, 0.0) until the cursor first moves over the window. Tracked even while a UI "
                   "captures the mouse.")
                .def("set_cursor_mode", [](Canvas& c, const std::string& mode) {
                    if (mode == "normal") c.setCursorMode(Canvas::CursorMode::Normal);
                    else if (mode == "hidden") c.setCursorMode(Canvas::CursorMode::Hidden);
                    else if (mode == "disabled") c.setCursorMode(Canvas::CursorMode::Disabled);
                    else throw py::value_error("cursor mode: 'normal', 'hidden' or 'disabled'");
                }, py::arg("mode"),
                   "What the cursor does over the window: 'normal'; 'hidden' (invisible over the window); "
                   "'disabled' (hidden and grabbed, for mouse look: mouse_position and on_mouse_move then "
                   "report unbounded virtual positions, so a frame's look is the difference of two; raw "
                   "motion where the platform has it). No-op headless.")
                .def("cursor_mode", [](const Canvas& c) {
                    switch (c.cursorMode()) {
                        case Canvas::CursorMode::Hidden: return std::string("hidden");
                        case Canvas::CursorMode::Disabled: return std::string("disabled");
                        default: return std::string("normal");
                    }
                }, "The cursor mode set_cursor_mode last set: 'normal', 'hidden' or 'disabled'.")
                .def("is_open", &Canvas::isOpen)
                .def("close", &Canvas::close);

        // ---- GLRenderer ------------------------------------------------------
        py::class_<GLRenderer>(m, "GLRenderer")
                .def(py::init([](Canvas& canvas) { return std::make_unique<GLRenderer>(canvas); }),
                     py::arg("canvas"), py::keep_alive<1, 2>())
                // Headless on a compute node: the context comes from EglContext
                // rather than a window. keep_alive<1,2> is what guarantees the
                // context outlives the renderer — pybind11 releases an
                // instance's patients only after the C++ destructor has run, so
                // ~GLRenderer's GL deletes still have a current context.
                .def(py::init([](EglContext& context, int width, int height) {
                         if (context.drawableWidth() > 0 &&
                             (context.drawableWidth() < width || context.drawableHeight() < height)) {
                             throw std::invalid_argument(
                                     "GLRenderer: the EglContext drawable is " +
                                     std::to_string(context.drawableWidth()) + "x" +
                                     std::to_string(context.drawableHeight()) +
                                     ", smaller than the requested renderer size " +
                                     std::to_string(width) + "x" + std::to_string(height) +
                                     ". Without a render target the renderer draws into framebuffer 0 "
                                     "-- the pbuffer -- so the draw would be clipped and read_pixels "
                                     "would return undefined bytes with no error. Construct the "
                                     "context as EglContext(" +
                                     std::to_string(width) + ", " + std::to_string(height) + ").");
                         }
                         context.makeCurrent();
                         return std::make_unique<GLRenderer>(std::pair<int, int>{width, height});
                     }),
                     py::arg("context"), py::arg("width"), py::arg("height"), py::keep_alive<1, 2>(),
                     "Render with no window, against a hardware EGL context.\n\n"
                     "    ctx = tp.EglContext(1920, 1080)\n"
                     "    renderer = tp.GLRenderer(ctx, 1920, 1080)\n\n"
                     "Raises ValueError if the context's drawable is smaller than the renderer, "
                     "which would otherwise corrupt readback silently.")
                .def("render", &GLRenderer::render, py::arg("scene"), py::arg("camera"))
                .def("set_size", [](GLRenderer& r, int w, int h) { r.setSize({w, h}); }, py::arg("width"), py::arg("height"))
                .def("set_pixel_ratio", &GLRenderer::setPixelRatio, py::arg("value"))
                .def("set_clear_color", &GLRenderer::setClearColor, py::arg("color"), py::arg("alpha") = 1.f)
                .def("set_viewport", [](GLRenderer& r, int x, int y, int width, int height) { r.setViewport(x, y, width, height); },
                     py::arg("x"), py::arg("y"), py::arg("width"), py::arg("height"))
                .def("set_scissor", [](GLRenderer& r, int x, int y, int width, int height) { r.setScissor(x, y, width, height); },
                     py::arg("x"), py::arg("y"), py::arg("width"), py::arg("height"))
                .def("set_scissor_test", &GLRenderer::setScissorTest, py::arg("enabled"))
                .def("clear", &GLRenderer::clear, py::arg("color") = true, py::arg("depth") = true, py::arg("stencil") = true)
                .def_readwrite("auto_clear", &GLRenderer::autoClear)
                .def_readwrite("sort_objects", &GLRenderer::sortObjects)
                .def_readwrite("check_shader_errors", &GLRenderer::checkShaderErrors)
                .def_readwrite("tone_mapping", &GLRenderer::toneMapping)
                .def_readwrite("tone_mapping_exposure", &GLRenderer::toneMappingExposure)
                .def_property("shadow_map_enabled",
                              [](GLRenderer& r) { return r.shadowMap().enabled; },
                              [](GLRenderer& r, bool v) { r.shadowMap().enabled = v; })
                // ONE-SUN POLICY, same names and semantics as VulkanRenderer's:
                // 'auto' (default) injects the extracted HDRI sun only while the
                // scene has no visible DirectionalLight of its own (an explicit
                // scene light claims the sun role — otherwise the scene is lit by
                // two suns); 'always' injects regardless; 'off' disables
                // extraction entirely (raw env in every PMREM strip).
                .def_property("env_sun_policy",
                              [](GLRenderer& r) -> std::string {
                                  switch (r.envSunPolicy()) {
                                      case Renderer::EnvSunPolicy::Always: return "always";
                                      case Renderer::EnvSunPolicy::Off: return "off";
                                      default: return "auto";
                                  }
                              },
                              [](GLRenderer& r, const std::string& v) {
                                  if (v == "auto") r.setEnvSunPolicy(Renderer::EnvSunPolicy::Auto);
                                  else if (v == "always") r.setEnvSunPolicy(Renderer::EnvSunPolicy::Always);
                                  else if (v == "off") r.setEnvSunPolicy(Renderer::EnvSunPolicy::Off);
                                  else throw std::invalid_argument("env_sun_policy: expected 'auto', 'always' or 'off'");
                              },
                              "'auto' (a scene DirectionalLight claims the sun role), 'always', or 'off'.")
                .def_property_readonly("env_sun_found",
                                       [](GLRenderer& r) { return r.envSunFound(); },
                                       "True when the current environment has a detected sun disc.")
                .def_property_readonly("env_sun_direction",
                                       [](GLRenderer& r) {
                                           const auto d = r.envSunDirection();
                                           return std::array<float, 3>{d.x, d.y, d.z};
                                       },
                                       "Unit direction TOWARD the detected env sun (valid when env_sun_found). "
                                       "Use to align an explicit DirectionalLight with the HDRI.")
                .def_property_readonly("env_sun_color",
                                       [](GLRenderer& r) {
                                           const auto c = r.envSunColor();
                                           return std::array<float, 3>{c.x, c.y, c.z};
                                       },
                                       "Integrated sun-disc energy (linear RGB irradiance, valid when env_sun_found).")
                .def("size", [](const GLRenderer& r) {
                    auto s = r.size();
                    return py::make_tuple(s.width(), s.height());
                })
                // As VulkanRenderer.sim_time: None stands for C++'s negative
                // "on the wall clock", and a negative time is an error.
                .def_property("sim_time",
                              [](const GLRenderer& r) -> std::optional<double> {
                                  const double t = r.simTime();
                                  if (t < 0.0) return std::nullopt;
                                  return t;
                              },
                              [](GLRenderer& r, const std::optional<double>& v) {
                                  if (v && *v < 0.0) {
                                      throw py::value_error("sim_time: " + std::to_string(*v) + " is negative; start the clock at 0 or later (None returns to the wall clock)");
                                  }
                                  r.setSimTime(v.value_or(-1.0));
                              },
                              "Simulation time in seconds that the renderer's own animated things run by (an "
                              "Ocean's waves, foam and wakes, wind, particles), or None while they run on the "
                              "wall clock (the default). Set it each frame before render() for a stepped or "
                              "filmed scene. None returns to the wall clock; a negative time raises.")
                // Read the current framebuffer as a (H, W, 3) uint8 numpy array.
                // OpenGL reads bottom-up; flip=True (default) returns the usual
                // top-down image orientation.
                .def("read_pixels", [](GLRenderer& r, bool flip, bool deferred) {
                    if (deferred) {
                        GLRenderer::Pixels px;
                        {
                            py::gil_scoped_release release;
                            px = r.readRGBPixelsDeferred();
                        }
                        if (px.rgb.empty()) return PyPixels(py::none());
                        return PyPixels(rgb_to_array(px.rgb, px.width, px.height, flip));
                    }
                    auto s = r.size();
                    const int w = s.width(), h = s.height();
                    std::vector<unsigned char> buf;
                    {
                        // glReadPixels drains the GL pipeline — GIL released
                        // for the stall (numpy below is built with it held).
                        py::gil_scoped_release release;
                        buf = r.readRGBPixels();
                    }
                    return PyPixels(rgb_to_array(buf, w, h, flip));
                }, py::arg("flip") = true, py::arg("deferred") = false,
                   "The current framebuffer as an (H, W, 3) uint8 array. deferred=True queues the "
                   "read and returns the frame the previous deferred call queued (None the first "
                   "time), so the GPU keeps drawing while Python works on the frame before; "
                   "flush_pixels() returns the one still queued after the last render.")
                .def("flush_pixels", [](GLRenderer& r, bool flip) {
                    GLRenderer::Pixels px;
                    {
                        py::gil_scoped_release release;
                        px = r.flushDeferredRGBPixels();
                    }
                    if (px.rgb.empty()) return PyPixels(py::none());
                    return PyPixels(rgb_to_array(px.rgb, px.width, px.height, flip));
                }, py::arg("flip") = true,
                   "The frame a deferred read_pixels() still has queued, or None.")
                // Labels, under the names VulkanRenderer has for them, so a dataset
                // script runs on either (GLRenderer::readLabels).
                .def("set_instance_id", [](GLRenderer& r, const Object3D& o, uint32_t id) { r.setObjectInstanceId(o, id); },
                     py::arg("object"), py::arg("instance_id"),
                     "Give an object an instance id of your choosing, up to 2**31 - 1, in place of "
                     "the one it gets by itself. Those start at 2**20, so ids from 1 to 2**20 - 1 "
                     "are free to choose from. Objects given the same id are one instance.")
                .def("set_class_id", [](GLRenderer& r, const Object3D& o, uint32_t id) { r.setObjectClassId(o, id); },
                     py::arg("object"), py::arg("class_id"),
                     "Tag an object with a semantic class id (0..255) for read_class_ids(). "
                     "Objects sharing a class id share a semantic label.")
                .def("read_instance_ids", [](GLRenderer& r, Object3D& scene, Camera& camera, int width, int height) {
                         return gl_labels(r, scene, camera, width, height).instances;
                     }, py::arg("scene"), py::arg("camera"), py::arg("width") = 0, py::arg("height") = 0,
                     "Per-pixel instance ids as (H, W) uint32, the top row first: the id of the mesh "
                     "a pixel shows, 0 = sky / nothing there. An object keeps its id across frames; "
                     "override it with set_instance_id(). Draws the scene once for it, by the objects' "
                     "own shaders, so cutouts, skinning, wind and clipping are as in the picture, and "
                     "leaves the picture on screen as it is. Lines, points, sprites, particles and "
                     "splats have no ids: a pixel of theirs has that of what is behind. The size is "
                     "the viewport's, seen through the renderer's lens; with width and height it is "
                     "theirs, a plain pinhole (for a CameraSensor's image, say).")
                .def("read_class_ids", [](GLRenderer& r, Object3D& scene, Camera& camera, int width, int height) {
                         return gl_labels(r, scene, camera, width, height).classes;
                     }, py::arg("scene"), py::arg("camera"), py::arg("width") = 0, py::arg("height") = 0,
                     "Semantic class ids as (H, W) uint32 (0..255; 0 = unset), drawn as "
                     "read_instance_ids() draws those. Both at once: read_aovs_typed().")
                .def("read_aovs_typed", [](GLRenderer& r, Object3D& scene, Camera& camera, const std::vector<std::string>& aovs) {
                         const auto isInstances = [](const std::string& n) { return n == "instance_ids" || n == "ids" || n == "segmentation"; };
                         const auto isClasses = [](const std::string& n) { return n == "class_ids" || n == "class" || n == "semantic"; };
                         const auto isPicture = [](const std::string& n) { return n == "rgb" || n == "shaded" || n == "color"; };
                         for (const auto& n : aovs) {
                             if (!isInstances(n) && !isClasses(n) && !isPicture(n)) {
                                 throw std::invalid_argument("GLRenderer has no AOV '" + n + "': it has rgb, instance_ids and class_ids. "
                                                             "Depth, normals, motion and albedo come from VulkanRenderer, and depth from "
                                                             "a DepthSensor on either.");
                             }
                         }
                         {
                             py::gil_scoped_release release;
                             r.render(scene, camera);
                         }
                         std::optional<LabelArrays> labels;
                         py::dict out;
                         for (const auto& n : aovs) {
                             if (isPicture(n)) {
                                 std::vector<unsigned char> buf;
                                 {
                                     py::gil_scoped_release release;
                                     buf = r.readRGBPixels();
                                 }
                                 out[py::str(n)] = rgb_to_array(buf, r.size().width(), r.size().height(), true);
                             } else {
                                 if (!labels) labels = gl_labels(r, scene, camera, 0, 0);
                                 out[py::str(n)] = isInstances(n) ? labels->instances : labels->classes;
                             }
                         }
                         return out;
                     }, py::arg("scene"), py::arg("camera"),
                     py::arg("aovs") = std::vector<std::string>{"rgb", "instance_ids", "class_ids"},
                     "Render once and read the picture and its labels: rgb (H, W, 3) uint8, "
                     "instance_ids and class_ids (H, W) uint32, the top row first. The labels "
                     "share one extra pass. As VulkanRenderer.read_aovs_typed(), which also has "
                     "depth, normals, motion and albedo.")
                .def("save_frame", [](GLRenderer& r, const std::filesystem::path& path) { r.writeFramebuffer(path); }, py::arg("path"))
                // GL buffer object id (GLuint) backing a geometry attribute, or None
                // until the first render uploads it. Exists for zero-copy CUDA/GL
                // interop: an external GPU simulation (e.g. NVIDIA Warp) registers
                // the VBO and writes vertex data in place. The attribute's CPU-side
                // array goes stale by design — don't mix with update_attribute on
                // the same attribute.
                .def("gl_buffer_id", [](GLRenderer& r, BufferGeometry& g, const std::string& name) -> py::object {
                    auto* attr = g.getAttribute(name);
                    if (!attr) return py::none();
                    try {
                        const auto id = r.getGlBufferId(*attr);
                        if (!id || *id == 0) return py::none();
                        return py::int_(*id);
                    } catch (const std::out_of_range&) {
                        return py::none();
                    }
                }, py::arg("geometry"), py::arg("attribute"));

        // ---- GLRenderer: the image-space camera model ------------------------
        // The same API as tp.VulkanRenderer's (bind_sensor_camera.hpp), so a
        // vision script runs on either backend; the docstrings say where GL
        // differs (no rolling shutter, of the AOVs only labels, the default framebuffer only).
        static const threepp::pybind::SensorCameraDocs kGLSensorDocs{
                /*cameraIntrinsics*/
                "Pinhole intrinsics of the last camera rendered to the screen, in drawing-buffer "
                "pixels of the viewport it was rendered into (top-left origin, OpenCV "
                "convention), as a dict fx/fy/cx/cy/width/height. Pixel CENTRES are on "
                "integers, as in OpenCV and in read_pixels() arrays (array[v][u]): a centred "
                "camera has cx = (width - 1) / 2, cy = (height - 1) / 2. COLMAP / nerfstudio / "
                "3D Gaussian splatting count from the pixel EDGE and want cx + 0.5, cy + 0.5. "
                "Derived from the camera's own film gauge and focal length -- set a real camera "
                "with `cam.film_gauge = 6.3; cam.set_focal_length(4.8)`. Valid after the first "
                "render.",
                /*setLensDistortion*/
                "OpenCV-compatible lens distortion. 'brown_conrady' takes cv2's "
                "(k1, k2, p1, p2, k3); 'fisheye' takes cv2.fisheye's (k1..k4). Applied to "
                "renders into the screen (the default framebuffer), as the last step of the "
                "frame; render targets are untouched. 'fisheye' on a PerspectiveCamera renders "
                "the camera's own pinhole plus up to four side views (as on Vulkan), so the "
                "lens sees past 90 degrees off axis at full resolution; each side view in use "
                "is one more scene render (1.7x to 2.5x the pixels of a plain frame). Default "
                "'none' (pinhole, zero cost).",
                /*lensDistortion*/
                "Current lens distortion as a dict (see set_lens_distortion).",
                /*lensOverscan*/
                "Render the scene with the frustum widened by this factor so the "
                "lens warp has real geometry for the output corners instead of a "
                "clamped, smeared border. Barrel distortion (k1 < 0) and a wide "
                "Brown-Conrady lens need it; 1.15-1.3 covers typical wide lenses. Costs effective "
                "resolution (the same pixels cover a wider field). camera_intrinsics still "
                "reports the OUTPUT camera. Ignored for 'fisheye', which renders side views "
                "instead, as on Vulkan. Default 1 (off).",
                /*setSensorNoise*/
                "Shot/read/dark-current/PRNU sensor noise, in ELECTRONS, applied to the "
                "finished frame. GL has no physical camera: the ISO gain is 1 and the dark "
                "current integrates over 1/125 s, a default Vulkan renderer's exposure. "
                "Deterministic: the same seed replays the same frames, and the same pixels "
                "and frame count draw the same numbers as on Vulkan. Default off.",
                /*resetSensorNoise*/
                "Restart the noise sequence -- call on episode reset so two episodes with "
                "the same seed produce the same frames.",
                /*sensorNoise*/
                "Current sensor-noise settings as a dict.",
                /*setVignetting*/
                "Lens vignetting, applied in linear light before the sensor noise (a dimmer "
                "corner carries relatively more shot noise, as on a real sensor). natural: "
                "0..1 weight of the cos^4 law (1 = physical); mechanical: 0..1 fraction of "
                "the light the lens barrel clips at the farthest corner; radius: 0..1 "
                "normalised radius where that loss begins (1 = corner). Moves no pixel. "
                "Default off.",
                /*vignetting*/
                "Current vignetting settings as a dict.",
                /*setChromaticAberration*/
                "Lateral (transverse) chromatic aberration: the red / blue image is magnified "
                "about the principal point by (1 + red) / (1 + blue) relative to green; typical "
                "lenses sit around +-0.001..0.004. Composes with the lens distortion. Green is "
                "untouched (bit-identical). Default off.",
                /*chromaticAberration*/
                "Current chromatic-aberration settings as a dict.",
                /*setLensSoftness*/
                "The lens's blur over the whole picture, near and far alike: a Gaussian of standard "
                "deviation sigma, a fraction of the image height (0.001 = 1.1 px of 1080), so it looks "
                "the same at any resolution. 0.0005 is a sharp lens, 0.001 a small action camera's, "
                "0.002 an old or wet one; at most 0.003. In linear light and before the sensor noise, "
                "whose grain stays as fine as the pixels. Default off.",
                /*lensSoftness*/
                "Current lens-softness settings as a dict."};
        auto glCls = py::reinterpret_borrow<py::class_<GLRenderer>>(m.attr("GLRenderer"));
        threepp::pybind::bindSensorCamera(glCls, [](GLRenderer& r) -> GLRenderer& { return r; }, kGLSensorDocs);

        // ---- PlanarReflection (renderers/PlanarReflection.hpp) ---------------
        // A planar mirror of the near scene for MeshPhysicalMaterial.planar_reflection:
        // the scene rendered mirrored about a plane into a half-size target with
        // an oblique near plane (objects/Reflector's construction), alpha 0
        // where nothing was drawn so the material keeps its env map there.
        //
        //     mirror = tp.PlanarReflection(far_distance=400.0)
        //     mirror.hide(water)                 # the mesh that reads it
        //     ...each frame, before renderer.render():
        //     if mirror.render(renderer, scene, camera):
        //         mirror.apply(water.material)   # texture + matrix
        py::class_<PlanarReflection>(m, "PlanarReflection")
                .def(py::init([](float resolution_scale, float far_distance, float clip_bias, bool background) {
                         PlanarReflection::Options o;
                         o.resolutionScale = resolution_scale;
                         o.farDistance = far_distance;
                         o.clipBias = clip_bias;
                         o.background = background;
                         return std::make_unique<PlanarReflection>(o);
                     }),
                     py::arg("resolution_scale") = 0.5f, py::arg("far_distance") = 400.f,
                     py::arg("clip_bias") = 0.f, py::arg("background") = false,
                     "resolution_scale: the target's size as a share of the frame (0.5 = half).\n"
                     "far_distance: the mirrored camera's far plane in metres; what stands further "
                     "off stays in the environment map (0 = the camera's own far plane).\n"
                     "clip_bias: pushes the oblique near plane off the mirror plane (hides seams).\n"
                     "background: draw scene.background into the mirror (default False: the env map shows there).")
                .def("set_plane", &PlanarReflection::setPlane, py::arg("point"), py::arg("normal"),
                     "The mirror plane: a point on it and its normal, world space. Default y = 0, +y.")
                .def("hide", [](PlanarReflection& p, const std::shared_ptr<Object3D>& object) {
                         p.hidden.push_back(object.get());
                     }, py::arg("object"), py::keep_alive<1, 2>(),
                     "Set this object invisible for the mirrored render (the water itself, first of all).")
                .def("render", [](PlanarReflection& p, GLRenderer& renderer, Object3D& scene, Camera& camera) {
                         return p.render(renderer, scene, camera);
                     }, py::arg("renderer"), py::arg("scene"), py::arg("camera"),
                     "Render the mirror for this camera. False when the camera is behind the plane "
                     "(nothing rendered). Call before the frame's own render.")
                .def("apply", [](const PlanarReflection& p, MeshPhysicalMaterial& material) { p.apply(material); },
                     py::arg("material"),
                     "Set the material's planar_reflection and planar_reflection_matrix. The first time (and when the "
                     "texture is set back to None) call material.needs_update(): the shader is keyed on the texture, as for any map.")
                .def_property_readonly("culled_by_far", &PlanarReflection::culledByFar,
                                       "How many objects the far limit left out of the last render.")
                .def_property_readonly("texture", &PlanarReflection::texture,
                                       "The mirror (scene-linear RGBA, alpha 0 where nothing was drawn), or None before the first render.")
                .def_property_readonly("texture_matrix", [](const PlanarReflection& p) { return Matrix4().copy(p.textureMatrix()); },
                                       "World position -> the mirror's texture coordinates, as of the last render.")
                .def_property("resolution_scale",
                              [](const PlanarReflection& p) { return p.options.resolutionScale; },
                              [](PlanarReflection& p, float v) { p.options.resolutionScale = v; })
                .def_property("far_distance",
                              [](const PlanarReflection& p) { return p.options.farDistance; },
                              [](PlanarReflection& p, float v) { p.options.farDistance = v; })
                .def_property("clip_bias",
                              [](const PlanarReflection& p) { return p.options.clipBias; },
                              [](PlanarReflection& p, float v) { p.options.clipBias = v; })
                .def_property("background",
                              [](const PlanarReflection& p) { return p.options.background; },
                              [](PlanarReflection& p, bool v) { p.options.background = v; });

        // ---- DepthSensor (helpers/DepthSensor.hpp) ---------------------------
        // A GPU depth-render sensor: renders the scene from its own viewpoint, linearizes
        // depth, reads it back, and reprojects to a world-space point cloud (optionally with
        // per-point sRGB color). It is an Object3D — aim it with position/rotation/quaternion
        // (NOT look_at: beams go down local -Z but the non-camera look_at convention points
        // +Z at the target, so look_at aims it exactly backwards — see the class docstring),
        // then scan() with a GLRenderer. scan() refreshes the sensor's world matrix first,
        // so it works whether or not the sensor was added to the scene.
        auto pts_to_numpy = [](const std::vector<Vector3>& cloud) {
            py::array_t<float> pts({static_cast<py::ssize_t>(cloud.size()), static_cast<py::ssize_t>(3)});
            auto* d = pts.mutable_data();
            for (size_t i = 0; i < cloud.size(); ++i) {
                d[i * 3 + 0] = cloud[i].x; d[i * 3 + 1] = cloud[i].y; d[i * 3 + 2] = cloud[i].z;
            }
            return pts;
        };
        // The cloud a scan_begin() fires into and a later scan_collect() takes
        // delivery of. It has to be ONE vector across the two calls: on a
        // raster backend scan_begin does the whole scan and fills it there and
        // then, and scan_collect merely hands it over — a fresh vector per call
        // would silently return nothing on GL. Python has nowhere to park it
        // (DepthSensor is bound with an existing shared_ptr holder, so
        // py::dynamic_attr is not available), so the binding keeps it here,
        // keyed by sensor. Bounded: at most one vector per sensor with an
        // uncollected scan_begin outstanding, since scan_collect erases the
        // entry — a sensor that is always collected holds nothing between
        // frames, and one that is fired and abandoned holds exactly one cloud
        // until its next collect. The mutex is belt-and-braces (the GIL already
        // serializes these calls) and is never held across a call into Python.
        struct PendingClouds {
            std::mutex mtx;
            std::unordered_map<const DepthSensor*, std::vector<Vector3>> clouds;
        };
        static PendingClouds pending;
        py::class_<DepthSensor, Object3D, Sensor, std::shared_ptr<DepthSensor>>(
                m, "DepthSensor",
                "GPU depth sensor: scans the scene from its own pose and returns a world-space "
                "point cloud.\n\n"
                "Beam convention: beams are cast down the sensor's LOCAL -Z axis (camera "
                "convention), and look_at() honours it -- look_at(target) turns the beams "
                "toward the target, exactly as it would for a camera. (Older releases gave "
                "the sensor the plain-Object3D convention instead, turning local +Z toward "
                "the target -- beams aimed exactly backwards, every scan an empty (0, 3) "
                "cloud -- and callers compensated by aiming at the mirror point "
                "2*position - target. Such call sites now aim backwards: pass the target "
                "itself.)\n")
                .def(py::init([](float fov_y, unsigned int width, unsigned int height, float near, float far) {
                    return std::make_shared<DepthSensor>(fov_y, width, height, near, far);
                }), py::arg("fov_y"), py::arg("width"), py::arg("height"),
                    py::arg("near") = 0.1f, py::arg("far") = 100.f,
                    "Depth sensor with a vertical FOV (deg), output resolution, and the near/far "
                    "RANGE bounds (m) it reports in -- a blind sphere of radius near out to a max "
                    "range of far, inclusive at both ends and identical on GL and Vulkan. These are "
                    "ranges, not view-space clip planes: an off-axis surface is judged by its "
                    "distance, not by its depth along the view axis.")
                // `range_noise` stays a float — the sigma is the knob every
                // caller actually turns (sliders, episode randomization) — with
                // the full seeded model beside it as `noise`.
                .def_property(
                        "range_noise",
                        [](const DepthSensor& s) { return s.rangeNoise.stddev; },
                        [](DepthSensor& s, float v) { s.rangeNoise.stddev = v; },
                        "Gaussian range-noise std-dev in metres (0 = perfect sensor). "
                        "Shorthand for noise.stddev.")
                .def_readwrite("noise", &DepthSensor::rangeNoise,
                               "The full RangeNoiseModel (stddev, stddev_per_metre, bias, seed). "
                               "Set `seed` to make a captured dataset replayable; the stream re-seeds "
                               "on the next scan when the seed changes.")
                .def_property_readonly("last_scan_time", &DepthSensor::lastScanTime,
                                       "Sim time (s) stamped on the most recent scan — the timestamp to "
                                       "record alongside the cloud. Register the sensor with a PhysxWorld "
                                       "or drive `sim_time` yourself; see threepp.Sensor.")
                .def_property_readonly("scan_due", &DepthSensor::scanDue,
                                       "True when the rate gate says a scan is due (always true unless "
                                       "rate_hz is set and the sensor is registered with a PhysxWorld).")
                .def("reset_noise", &DepthSensor::resetNoise,
                     "Re-seed the noise stream from noise.seed and clear last_scan_time — call between "
                     "episodes so two runs with the same seed produce the same clouds.")
                .def_property_readonly("width", &DepthSensor::width)
                .def_property_readonly("height", &DepthSensor::height)
                .def_property_readonly("fov", &DepthSensor::fov)
                .def_property_readonly("near", &DepthSensor::near)
                .def_property_readonly("far", &DepthSensor::far)
                .def("scan", [pts_to_numpy](DepthSensor& self, const py::object& renderer, Scene& scene) {
                    self.updateWorldMatrix(true, true);            // sync sensor + child camera pose
                    Renderer& r = as_renderer(renderer);           // resolve the py handle with the GIL held
                    std::vector<Vector3> cloud;
                    {
                        py::gil_scoped_release release;// blocks on the depth render + readback
                        self.scan(r, scene, cloud);
                    }
                    return pts_to_numpy(cloud);
                }, py::arg("renderer"), py::arg("scene"),
                   "Depth scan -> (N,3) float32 world-space hit points (N = points that hit within far). "
                   "Works with a GLRenderer (raster depth) or a VulkanRenderer (path-traced through the "
                   "renderer's acceleration structure -- render() the scene at least once first). "
                   "Beams go down the sensor's local -Z; aim them with look_at(target) "
                   "(see the class docstring).")
                // ---- pipelined scan: fire on one frame, collect on a later one ----
                .def("scan_begin", [](DepthSensor& self, const py::object& renderer, Scene& scene) {
                    self.updateWorldMatrix(true, true);            // sync sensor + child camera pose
                    Renderer& r = as_renderer(renderer);
                    // The raster backend does the ENTIRE scan inside scanBegin,
                    // so the GIL is released for it — into a LOCAL cloud first:
                    // pending.mtx must only ever be held with the GIL held, or
                    // a second thread blocking on the mutex while holding the
                    // GIL deadlocks against our re-acquire.
                    std::vector<Vector3> cloud;
                    bool immediate;
                    {
                        py::gil_scoped_release release;
                        immediate = self.scanBegin(r, scene, cloud);
                    }
                    std::lock_guard<std::mutex> lock(pending.mtx);
                    pending.clouds[&self] = std::move(cloud);
                    return immediate;
                }, py::arg("renderer"), py::arg("scene"),
                   "Fire a scan without waiting for it. Call it AFTER render() on the frame you want "
                   "sampled: the beams snapshot the sensor's pose (and stamp last_scan_time) here, not "
                   "at scan_collect. Take delivery with scan_collect on a later frame — on Vulkan a "
                   "collect with at least one intervening render() is essentially free, whereas scan() "
                   "blocks on the readback and so pays for every frame already queued behind the fence.\n\n"
                   "    if sensor.scan_due and not sensor.scan_pending:\n"
                   "        sensor.scan_begin(renderer, scene)\n"
                   "    if sensor.scan_ready(renderer):\n"
                   "        pts = sensor.scan_collect(renderer)\n\n"
                   "Returns True when the cloud is ALREADY complete — the raster (GLRenderer) path has "
                   "nothing to pipeline, so it does the whole scan here. On Vulkan it returns False and "
                   "the cloud arrives at a later scan_collect. Either way scan_collect is what hands the "
                   "points over, so the loop above is correct on both backends; only the frame the cloud "
                   "lands on differs.")
                .def("scan_ready", [](const DepthSensor& self, const py::object& renderer) {
                    return self.scanReady(as_renderer(renderer));
                }, py::arg("renderer"),
                   "True when a fired scan can be collected without waiting. A poll, never a wait. "
                   "False when no scan is outstanding. Raster: True as soon as scan_begin has run.")
                .def_property_readonly("scan_pending", &DepthSensor::scanPending,
                                       "True between scan_begin and its scan_collect. Firing again while "
                                       "one is outstanding throws the earlier scan away, so a driver on a "
                                       "rate gate should skip a due scan while this is True.")
                .def("scan_collect", [pts_to_numpy](DepthSensor& self, const py::object& renderer) {
                    Renderer& r = as_renderer(renderer);
                    // Take the entry out under the lock (held with the GIL, see
                    // scan_begin), then collect with the GIL released. No entry
                    // means no scan_begin was ever fired on this sensor;
                    // scanCollect then reports nothing outstanding and the
                    // local cloud stays empty.
                    std::vector<Vector3> cloud;
                    {
                        std::lock_guard<std::mutex> lock(pending.mtx);
                        const auto it = pending.clouds.find(&self);
                        if (it != pending.clouds.end()) {
                            cloud = std::move(it->second);
                            pending.clouds.erase(it);
                        }
                    }
                    bool delivered;
                    {
                        py::gil_scoped_release release;// fence wait + readback
                        delivered = self.scanCollect(r, cloud);
                    }
                    return delivered ? pts_to_numpy(cloud) : pts_to_numpy(std::vector<Vector3>{});
                }, py::arg("renderer"),
                   "Take delivery of a scan_begin -> (N,3) float32 world-space hit points, exactly like "
                   "scan(). Returns an EMPTY (0,3) array when there was nothing to deliver: no scan "
                   "outstanding, or a scan_begin the backend refused because too many traces were "
                   "already in flight. Check scan_ready first (or accept the empty array as 'not yet').")
                .def("scan_rgbd", [pts_to_numpy](DepthSensor& self, const py::object& renderer, Scene& scene) {
                    self.updateWorldMatrix(true, true);
                    Renderer& r = as_renderer(renderer);
                    std::vector<Vector3> cloud;
                    std::vector<Color> colors;
                    {
                        py::gil_scoped_release release;// blocks on depth + colour readbacks
                        self.scan(r, scene, cloud, colors);
                    }
                    py::array_t<float> col({static_cast<py::ssize_t>(colors.size()), static_cast<py::ssize_t>(3)});
                    auto* c = col.mutable_data();
                    for (size_t i = 0; i < colors.size(); ++i) {
                        c[i * 3 + 0] = colors[i].r; c[i * 3 + 1] = colors[i].g; c[i * 3 + 2] = colors[i].b;
                    }
                    return py::make_tuple(pts_to_numpy(cloud), col);
                }, py::arg("renderer"), py::arg("scene"),
                   "RGB-D scan -> (points (N,3) float32 world-space, colors (N,3) float32 in [0,1]). On GL the "
                   "colors are sampled sRGB; on Vulkan they are LIDAR intensity as greyscale.");

        // ---- TransformControls -----------------------------------------------
        py::class_<TransformControls, Object3D, std::shared_ptr<TransformControls>>(m, "TransformControls")
                .def(py::init([](Camera& camera, Canvas& canvas) {
                         return std::make_shared<TransformControls>(camera, canvas);
                     }),
                     py::arg("camera"), py::arg("canvas"),
                     py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
                .def_readwrite("enabled", &TransformControls::enabled)
                .def_readwrite("show_x", &TransformControls::showX)
                .def_readwrite("show_y", &TransformControls::showY)
                .def_readwrite("show_z", &TransformControls::showZ)
                .def("set_mode", &TransformControls::setMode, py::arg("mode"),
                     "Mode: 'translate' | 'rotate' | 'scale'")
                .def("set_space", &TransformControls::setSpace, py::arg("space"),
                     "Space: 'world' | 'local'")
                .def("get_space", &TransformControls::getSpace)
                .def("set_size", &TransformControls::setSize, py::arg("size"))
                .def("set_translation_snap", &TransformControls::setTranslationSnap, py::arg("snap"))
                .def("set_rotation_snap", &TransformControls::setRotationSnap, py::arg("snap"))
                .def("set_scale_snap", &TransformControls::setScaleSnap, py::arg("snap"))
                .def_property_readonly("dragging", &TransformControls::isDragging,
                     "True while the user is actively dragging the gizmo.")
                .def("attach", [](TransformControls& self, const py::handle& obj) -> TransformControls& {
                         return self.attach(*as_object3d(obj));
                     }, py::arg("object"), py::return_value_policy::reference,
                     "Attach the gizmo to an Object3D. Add the TransformControls itself to the scene.")
                .def("detach", &TransformControls::detach, py::return_value_policy::reference);

        // ---- OrbitControls ---------------------------------------------------
        py::class_<OrbitControls>(m, "OrbitControls")
                .def(py::init([](Camera& camera, Canvas& canvas) {
                    return std::make_unique<OrbitControls>(camera, canvas);
                }),
                     py::arg("camera"), py::arg("canvas"), py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
                .def_readwrite("enabled", &OrbitControls::enabled)
                .def_readwrite("target", &OrbitControls::target)
                .def_readwrite("min_distance", &OrbitControls::minDistance)
                .def_readwrite("max_distance", &OrbitControls::maxDistance)
                .def_readwrite("enable_damping", &OrbitControls::enableDamping)
                .def_readwrite("damping_factor", &OrbitControls::dampingFactor)
                .def_readwrite("enable_zoom", &OrbitControls::enableZoom)
                .def_readwrite("zoom_speed", &OrbitControls::zoomSpeed)
                .def_readwrite("enable_rotate", &OrbitControls::enableRotate)
                .def_readwrite("rotate_speed", &OrbitControls::rotateSpeed)
                .def_readwrite("enable_pan", &OrbitControls::enablePan)
                .def_readwrite("auto_rotate", &OrbitControls::autoRotate)
                .def_readwrite("auto_rotate_speed", &OrbitControls::autoRotateSpeed)
                .def("update", &OrbitControls::update);

        // Mirrors HAS_VULKAN / vulkan_available in bind_vulkan.cpp. Compile-time
        // and runtime are genuinely different questions here: the class is
        // always present, but only Linux can make a context, and only a node
        // with an EGL-capable driver has a device to bind.
#if defined(__linux__)
        m.attr("HAS_EGL") = true;
#else
        m.attr("HAS_EGL") = false;
#endif
        m.def("egl_available", &EglContext::available,
              "True when a display-less hardware GL context can be made here: libEGL loaded and "
              "at least one device reported. Use it to choose between EglContext and a Canvas.");
    }

}// namespace threepp_py
