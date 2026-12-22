// The image-space camera model's Python API, shared by tp.VulkanRenderer and
// tp.GLRenderer: the same names, signatures, defaults and dict properties on
// both, so a script written for one backend runs on the other. The C++ side
// shares its structs and rules too (threepp/cameras/SensorModel.hpp). Only
// the docstrings differ, where the backends do.

#ifndef THREEPP_PY_BIND_SENSOR_CAMERA_HPP
#define THREEPP_PY_BIND_SENSOR_CAMERA_HPP

#include <pybind11/pybind11.h>

#include "threepp/cameras/SensorModel.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace threepp::pybind {

    struct SensorCameraDocs {
        const char* cameraIntrinsics;
        const char* setLensDistortion;
        const char* lensDistortion;
        const char* lensOverscan;
        const char* setSensorNoise;
        const char* resetSensorNoise;
        const char* sensorNoise;
        const char* setVignetting;
        const char* vignetting;
        const char* setChromaticAberration;
        const char* chromaticAberration;
        const char* setLensSoftness;
        const char* lensSoftness;
    };

    // `native(self)` returns the C++ renderer (VulkanRenderer or GLRenderer).
    template<class Self, class Native>
    void bindSensorCamera(pybind11::class_<Self>& cls, Native native, const SensorCameraDocs& docs) {

        namespace py = pybind11;

        cls.def_property_readonly(
                   "camera_intrinsics",
                   [native](Self& r) {
                       const auto k = native(r).cameraIntrinsics();
                       py::dict d;
                       d["fx"] = k.fx;
                       d["fy"] = k.fy;
                       d["cx"] = k.cx;
                       d["cy"] = k.cy;
                       d["width"] = k.width;
                       d["height"] = k.height;
                       return d;
                   },
                   docs.cameraIntrinsics)
                .def(
                        "set_lens_distortion",
                        [native](Self& r, const std::string& model, float k1, float k2,
                                 float k3, float k4, float p1, float p2) {
                            LensDistortion d;
                            if (model == "none") {
                                d.model = LensModel::None;
                            } else if (model == "brown_conrady") {
                                d.model = LensModel::BrownConrady;
                            } else if (model == "fisheye") {
                                d.model = LensModel::Fisheye;
                            } else {
                                throw std::invalid_argument(
                                        "set_lens_distortion: model must be 'none', "
                                        "'brown_conrady' or 'fisheye'");
                            }
                            d.k1 = k1;
                            d.k2 = k2;
                            d.k3 = k3;
                            d.k4 = k4;
                            d.p1 = p1;
                            d.p2 = p2;
                            native(r).setLensDistortion(d);
                        },
                        py::arg("model") = "none", py::arg("k1") = 0.f, py::arg("k2") = 0.f,
                        py::arg("k3") = 0.f, py::arg("k4") = 0.f, py::arg("p1") = 0.f,
                        py::arg("p2") = 0.f, docs.setLensDistortion)
                .def_property_readonly(
                        "lens_distortion",
                        [native](Self& r) {
                            const auto d = native(r).lensDistortion();
                            py::dict o;
                            o["model"] = d.model == LensModel::BrownConrady
                                                 ? "brown_conrady"
                                                 : (d.model == LensModel::Fisheye ? "fisheye" : "none");
                            o["k1"] = d.k1;
                            o["k2"] = d.k2;
                            o["k3"] = d.k3;
                            o["k4"] = d.k4;
                            o["p1"] = d.p1;
                            o["p2"] = d.p2;
                            return o;
                        },
                        docs.lensDistortion)
                .def_property(
                        "lens_overscan",
                        [native](Self& r) { return native(r).lensOverscan(); },
                        [native](Self& r, float v) { native(r).setLensOverscan(v); },
                        docs.lensOverscan)
                .def(
                        "set_sensor_noise",
                        [native](Self& r, bool enabled, float full_well, float read_noise,
                                 float dark_current, float prnu_percent, uint32_t seed) {
                            SensorNoise n;
                            n.enabled = enabled;
                            n.fullWellElectrons = full_well;
                            n.readNoiseElectrons = read_noise;
                            n.darkCurrentElectronsPerSec = dark_current;
                            n.prnuPercent = prnu_percent;
                            n.seed = seed;
                            native(r).setSensorNoise(n);
                        },
                        py::arg("enabled") = true, py::arg("full_well") = 20000.f,
                        py::arg("read_noise") = 3.f, py::arg("dark_current") = 5.f,
                        py::arg("prnu_percent") = 0.5f, py::arg("seed") = 1u, docs.setSensorNoise)
                .def(
                        "reset_sensor_noise",
                        [native](Self& r) { native(r).resetSensorNoise(); },
                        docs.resetSensorNoise)
                .def_property_readonly(
                        "sensor_noise",
                        [native](Self& r) {
                            const auto n = native(r).sensorNoise();
                            py::dict o;
                            o["enabled"] = n.enabled;
                            o["full_well"] = n.fullWellElectrons;
                            o["read_noise"] = n.readNoiseElectrons;
                            o["dark_current"] = n.darkCurrentElectronsPerSec;
                            o["prnu_percent"] = n.prnuPercent;
                            o["seed"] = n.seed;
                            return o;
                        },
                        docs.sensorNoise)
                .def(
                        "set_vignetting",
                        [native](Self& r, bool enabled, float natural, float mechanical, float radius) {
                            Vignetting v;
                            v.enabled = enabled;
                            v.natural = natural;
                            v.mechanical = mechanical;
                            v.radius = radius;
                            native(r).setVignetting(v);
                        },
                        py::arg("enabled") = true, py::arg("natural") = 1.f, py::arg("mechanical") = 0.f,
                        py::arg("radius") = 0.5f, docs.setVignetting)
                .def_property_readonly(
                        "vignetting",
                        [native](Self& r) {
                            const auto v = native(r).vignetting();
                            py::dict o;
                            o["enabled"] = v.enabled;
                            o["natural"] = v.natural;
                            o["mechanical"] = v.mechanical;
                            o["radius"] = v.radius;
                            return o;
                        },
                        docs.vignetting)
                .def(
                        "set_chromatic_aberration",
                        [native](Self& r, bool enabled, float red, float blue) {
                            ChromaticAberration a;
                            a.enabled = enabled;
                            a.red = red;
                            a.blue = blue;
                            native(r).setChromaticAberration(a);
                        },
                        py::arg("enabled") = true, py::arg("red") = 0.f, py::arg("blue") = 0.f,
                        docs.setChromaticAberration)
                .def_property_readonly(
                        "chromatic_aberration",
                        [native](Self& r) {
                            const auto a = native(r).chromaticAberration();
                            py::dict o;
                            o["enabled"] = a.enabled;
                            o["red"] = a.red;
                            o["blue"] = a.blue;
                            return o;
                        },
                        docs.chromaticAberration)
                .def(
                        "set_lens_softness",
                        [native](Self& r, bool enabled, float sigma) {
                            LensSoftness s;
                            s.enabled = enabled;
                            s.sigma = sigma;
                            native(r).setLensSoftness(s);
                        },
                        py::arg("enabled") = true, py::arg("sigma") = 0.001f, docs.setLensSoftness)
                .def_property_readonly(
                        "lens_softness",
                        [native](Self& r) {
                            const auto s = native(r).lensSoftness();
                            py::dict o;
                            o["enabled"] = s.enabled;
                            o["sigma"] = s.sigma;
                            return o;
                        },
                        docs.lensSoftness);
    }

}// namespace threepp::pybind

#endif//THREEPP_PY_BIND_SENSOR_CAMERA_HPP
