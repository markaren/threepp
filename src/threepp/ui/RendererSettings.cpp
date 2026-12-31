#include "threepp/ui/RendererSettings.hpp"

#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/scenes/Scene.hpp"

#ifdef THREEPP_WITH_VULKAN
#include "threepp/renderers/VulkanRenderer.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>

using namespace threepp;
using namespace threepp::ui;

namespace {

    // The row a control stands in, which comes and goes with it.
    Element& rowOf(Element& control) {
        for (Element* e = &control; e; e = e->parent()) {
            if (e->type() == "row") return *e;
        }
        return control;
    }

    template<class... Args>
    std::string print(const char* format, Args... args) {
        std::array<char, 160> text{};
        std::snprintf(text.data(), text.size(), format, args...);
        return text.data();
    }

    Checkbox& addToggle(Fields& in, const std::string& name, std::function<bool()> read, std::function<void(bool)> write) {
        auto control = std::make_shared<Checkbox>("", read());
        control->bind({std::move(read), [write = std::move(write)](const bool& on) { write(on); }});
        in.row(name, control);
        return *control;
    }

    Slider& addSlider(Fields& in, const std::string& name, float min, float max, std::function<float()> read, std::function<void(float)> write, bool logarithmic = false, float step = 0.f) {
        auto& control = in.slider(name, Binding<float>{std::move(read), [write = std::move(write)](const float& v) { write(v); }}, min, max, step);
        control.setLogarithmic(logarithmic);
        return control;
    }

    Select& addChoice(Fields& in, const std::string& name, std::vector<std::string> options, std::function<int()> read, std::function<void(int)> write) {
        auto control = std::make_shared<Select>(std::move(options), read());
        control->bind({std::move(read), [write = std::move(write)](const int& i) { write(i); }});
        in.row(name, control);
        return *control;
    }

    constexpr std::array<std::pair<const char*, ToneMapping>, 7> kToneMaps{{
            {"None", ToneMapping::None},
            {"Linear", ToneMapping::Linear},
            {"Reinhard", ToneMapping::Reinhard},
            {"Cineon", ToneMapping::Cineon},
            {"ACES Filmic", ToneMapping::ACESFilmic},
            {"Neutral (PBR)", ToneMapping::Neutral},
            {"AgX", ToneMapping::AgX},
    }};

}// namespace

RendererSettings::RendererSettings(Renderer& renderer, std::string title, bool open)
    : RendererSettings(renderer, nullptr, std::move(title), open) {}

RendererSettings::RendererSettings(Renderer& renderer, Scene& scene, std::string title, bool open)
    : RendererSettings(renderer, &scene, std::move(title), open) {}

RendererSettings::RendererSettings(Renderer& renderer, Scene* scene, std::string title, bool open)
    : Fields("settings"), renderer_(renderer), scene_(scene) {
    value("Frame", [this] { return rate_ > 0.f ? print("%.1f ms  %.0f fps", 1000.f / rate_, rate_) : std::string("-"); });
    section_ = &Fields::section(title, open);
    build(*section_);
}

void RendererSettings::when(Element& control, std::function<bool()> shown) {
    Element& row = rowOf(control);
    watch_.push_back([&row, shown = std::move(shown)] { row.setVisible(shown()); });
}

void RendererSettings::update(float dt) {
    Fields::update(dt);
    // Over half a second, so that it can be read.
    seconds_ += dt;
    frames_ += 1.f;
    if (seconds_ >= 0.5f || (rate_ == 0.f && frames_ >= 10.f && seconds_ > 0.f)) {
        rate_ = frames_ / seconds_;
        seconds_ = frames_ = 0.f;
    }
    for (const auto& w : watch_) w();
}

void RendererSettings::toneMap(Fields& into, std::function<bool()> automatic) {
    std::vector<std::string> names;
    for (const auto& [name, value] : kToneMaps) names.emplace_back(name);
    names.emplace_back("Custom");
    addChoice(into, "Tone map", std::move(names), [this] {
               const auto it = std::ranges::find(kToneMaps, renderer_.toneMapping, &std::pair<const char*, ToneMapping>::second);
               return static_cast<int>(it - kToneMaps.begin());
           },
           [this](int i) {
               if (i < static_cast<int>(kToneMaps.size())) renderer_.toneMapping = kToneMaps[static_cast<size_t>(i)].second;
           });
    auto& exposure = addSlider(into, "Exposure", 0.05f, 4.f, [this] { return renderer_.toneMappingExposure; }, [this](float v) { renderer_.toneMappingExposure = v; }, true);
    // What the camera or the scene's brightness decides is shown, and not set by hand.
    if (automatic) watch_.push_back([&exposure, automatic = std::move(automatic)] { exposure.setDisabled(automatic()); });
}

void RendererSettings::heightFog(Fields& into, bool glow) {

    if (!scene_) return;
    auto& layer = scene_->heightFog;
    // A density here is the layer's own; near zero there is no layer, and scene.fog has the air to itself.
    addSlider(into, "Height fog density", 0.f, 0.2f, [&layer] { return layer ? layer->density : 0.f; }, [&layer, kept = HeightFog()](float v) mutable {
        if (v > 1e-6f) {
            if (!layer) layer = kept;
            layer->density = v;
        } else if (layer) {
            kept = *layer;
            layer.reset();
        }
    }, true);
    const auto profile = [&](const char* name, float min, float max, float HeightFog::*field, bool logarithmic, bool ofTop = false) {
        when(addSlider(into, name, min, max, [&layer, field] { return layer ? *layer.*field : 0.f; }, [&layer, field](float v) {
            if (layer) (*layer).*field = v;
        }, logarithmic), [&layer, ofTop] { return layer && (!ofTop || layer->topNoise > 0.f); });
    };
    profile("Base Y (m)", -100.f, 500.f, &HeightFog::baseY, false);
    profile("Falloff (m)", 1.f, 2000.f, &HeightFog::falloff, true);
    if (glow) profile("Noise", 0.f, 1.f, &HeightFog::noiseAmount, false);
    profile("Top noise (m)", 0.f, 100.f, &HeightFog::topNoise, false);
    profile("Top noise scale (m)", 5.f, 2000.f, &HeightFog::topNoiseScale, true, true);
    profile("Top noise speed (m/s)", 0.f, 50.f, &HeightFog::topNoiseSpeed, false, true);
    auto& none = into.label("No layer: raise the density to shape one.");
    none.addClass("muted");
    watch_.push_back([&none, &layer] { none.setVisible(!layer); });
}

void RendererSettings::build(Fields& into) {
#ifdef THREEPP_WITH_VULKAN
    if (dynamic_cast<VulkanRenderer*>(&renderer_)) return buildVulkan(into);
#endif
    if (dynamic_cast<GLRenderer*>(&renderer_)) return buildGL(into);
    toneMap(into, {});
}

void RendererSettings::buildGL(Fields& into) {
    toneMap(into, {});
    auto& shadows = into.section("Shadows", false);
    auto& map = renderer_.shadowMap();
    addToggle(shadows, "Enabled", [&map] { return map.enabled; }, [&map](bool on) { map.enabled = on; map.needsUpdate = true; });
    addChoice(shadows, "Type", {"Basic", "PCF", "PCF soft", "VSM"}, [&map] { return static_cast<int>(map.type); },
           [&map](int i) { map.type = static_cast<ShadowMap>(i); map.needsUpdate = true; });
    addToggle(shadows, "Auto update", [&map] { return map.autoUpdate; }, [&map](bool on) { map.autoUpdate = on; });
    if (scene_) {
        auto& fog = into.section("Height fog", false);
        heightFog(fog, false);
    }
}

#ifdef THREEPP_WITH_VULKAN

namespace {

    // Kept for when a setting is switched back on.
    struct Remembered {
        VulkanRenderer::CloudSettings clouds;
        float scale{1.f};
        bool scaling{false};// the render scale is being dragged: it costs a reallocation, so at the end
    };

}// namespace

void RendererSettings::buildVulkan(Fields& into) {

    auto& vk = static_cast<VulkanRenderer&>(renderer_);
    const auto kept = std::make_shared<Remembered>();

    // Without ray tracing it changes nothing.
    if (vk.rayTracingSupported()) {
        addToggle(into, "Fast mode", [&vk] { return vk.fastMode(); }, [&vk](bool on) { vk.setFastMode(on); })
                .setTooltip("For high frame rates: a ray or two a pixel, and no denoiser");
        auto& compiling = into.label("Compiling shaders. The picture changes when they are ready.");
        compiling.addClass("muted");
        // Built ones are taken up by the next frame, which is not worth a line that comes and goes.
        watch_.push_back([&compiling, &vk, waited = 0]() mutable {
            waited = vk.fastMode() == vk.fastModeActive() ? 0 : std::min(waited + 1, 10);
            compiling.setVisible(waited == 10);
        });
    }

    // ---- Display --------------------------------------------------------------------------------

    auto& display = into.section("Display", true);
    toneMap(display, [&vk] { return vk.autoExposure() || vk.physicalCamera(); });
    addToggle(display, "Auto exposure", [&vk] { return vk.autoExposure(); }, [&vk](bool on) { vk.setAutoExposure(on); });
    when(addSlider(display, "Adaptation (EV/s)", 0.25f, 8.f, [&vk] { return vk.autoExposureSpeed(); }, [&vk](float v) { vk.setAutoExposureSpeed(v); }, true),
         [&vk] { return vk.autoExposure(); });
    addSlider(display, "White balance (K)", 1667.f, 25000.f, [&vk] { return vk.whiteBalance().first; }, [&vk](float k) { vk.setWhiteBalance(k, vk.whiteBalance().second); }, true, 1.f);
    addSlider(display, "Tint", -1.f, 1.f, [&vk] { return vk.whiteBalance().second; }, [&vk](float t) { vk.setWhiteBalance(vk.whiteBalance().first, t); });
    addSlider(display, "Sharpen (RCAS)", 0.f, 1.f, [&vk] { return vk.sharpenStrength(); }, [&vk](float v) { vk.setSharpenStrength(v); });

    // ---- Resolution and anti-aliasing -------------------------------------------------------------

    auto& resolution = into.section("Resolution & AA", true);
    auto& scale = addSlider(resolution, "Render scale", 0.25f, 1.f, [&vk, kept] { return kept->scaling ? kept->scale : vk.renderScale(); }, [kept](float v) { kept->scale = v; }, false, 0.01f);
    // It reallocates every target behind a wait for the GPU: once, when it is let go of.
    scale.onEdit([&vk, kept] { kept->scale = vk.renderScale(); kept->scaling = true; },
                 [&vk, kept] {
                     kept->scaling = false;
                     if (kept->scale != vk.renderScale()) vk.setRenderScale(kept->scale);
                 });
    if (vk.fsrAvailable() || vk.dlssAvailable()) {
        std::vector<std::string> names{"TAA (built-in)"};
        const int fsr = vk.fsrAvailable() ? static_cast<int>(names.size()) : -1;
        if (fsr >= 0) names.emplace_back("FSR 3.1");
        const int dlss = vk.dlssAvailable() ? static_cast<int>(names.size()) : -1;
        if (dlss >= 0) names.emplace_back("DLSS");
        addChoice(resolution, "Upscaler", std::move(names), [&vk, fsr, dlss] { return vk.dlss() ? dlss : vk.fsr() ? fsr : 0; },
               [&vk, fsr, dlss](int i) {
                   vk.setDlss(i == dlss);
                   vk.setFsr(i == fsr);
               });
    }
    addChoice(resolution, "G-buffer MSAA", {"1x (off)", "2x", "4x"}, [&vk] { return vk.gbufferMsaa() >= 4 ? 2 : vk.gbufferMsaa() == 2 ? 1 : 0; },
           [&vk](int i) { vk.setGbufferMsaa(i == 2 ? 4u : i == 1 ? 2u : 1u); });
    static constexpr std::array<float, 6> kAniso{0.f, 1.f, 2.f, 4.f, 8.f, 16.f};
    addChoice(resolution, "Texture aniso", {"Auto (16x)", "1x (iso)", "2x", "4x", "8x", "16x"}, [&vk] {
               int at = 0;
               for (size_t i = 1; i < kAniso.size(); ++i) {
                   if (vk.textureAnisotropy() >= kAniso[i]) at = static_cast<int>(i);
               }
               return at;
           },
           [&vk](int i) { vk.setTextureAnisotropy(kAniso[static_cast<size_t>(i)]); });

    // ---- Lighting -------------------------------------------------------------------------------

    auto& lighting = into.section("Lighting & GI", false);
    addToggle(lighting, "RT AO / GI", [&vk] { return vk.deferredAO(); }, [&vk](bool on) { vk.setDeferredAO(on); });
    addToggle(lighting, "Probe GI", [&vk] { return vk.probeGI(); }, [&vk](bool on) { vk.setProbeGI(on); });
    auto& denoiser = addToggle(lighting, "Denoiser", [&vk] { return vk.denoise(); }, [&vk](bool on) { vk.setDenoise(on); });
    auto& restir = addToggle(lighting, "ReSTIR DI", [&vk] { return vk.restirDIEnabled(); }, [&vk](bool on) { vk.setRestirDIEnabled(on); });
    // The fast mode runs neither, and leaves them as they were set.
    watch_.push_back([&denoiser, &restir, &vk] {
        denoiser.setDisabled(vk.fastModeActive());
        restir.setDisabled(vk.fastModeActive());
    });
    addSlider(lighting, "Sun softness (deg)", 0.f, 3.f, [&vk] { return vk.sunAngularRadius(); }, [&vk](float v) { vk.setSunAngularRadius(v); });
    addChoice(lighting, "Sun from the sky", {"Auto", "Always", "Off"}, [&vk] { return static_cast<int>(vk.envSunPolicy()); },
           [&vk](int i) { vk.setEnvSunPolicy(static_cast<VulkanRenderer::EnvSunPolicy>(i)); });
    // Very large is off.
    addSlider(lighting, "Firefly clamp", 0.f, 64.f, [&vk] { return vk.fireflyClamp() > 1.e6f ? 0.f : vk.fireflyClamp(); }, [&vk](float v) { vk.setFireflyClamp(v); }, false, 1.f).setTooltip("0: off");

    // ---- Camera ---------------------------------------------------------------------------------

    auto& camera = into.section("Camera", false);
    // The exposure of the triplet before compensation: log2(N^2 / t * 100 / ISO).
    const auto evBase = [&vk] {
        const auto ce = vk.cameraExposure();
        return std::log2(ce.aperture * ce.aperture / ce.shutterSeconds * 100.f / ce.iso);
    };
    addToggle(camera, "Physical camera", [&vk] { return vk.physicalCamera(); }, [this, &vk, evBase](bool on) {
        // Sunny 16 is right only for light in real units; anything else would go black. So the
        // compensation is chosen that keeps what is on the screen, and the triplet stays where it is.
        if (on) vk.setExposureCompensation(evBase() + std::log2(1.2f * std::max(renderer_.toneMappingExposure, 1e-6f)));
        vk.setPhysicalCamera(on);
    });
    auto& calibrated = camera.label("The compensation keeps the exposure there was. With physical light units and photometric intensities "
                                    "the triplet decides alone.");
    calibrated.addClass("muted");
    watch_.push_back([&calibrated, &vk] { calibrated.setVisible(vk.physicalCamera() && !vk.physicalLightUnits()); });
    addToggle(camera, "Physical light units", [&vk] { return vk.physicalLightUnits(); }, [&vk](bool on) { vk.setPhysicalLightUnits(on); });
    const auto exposure = [&vk](float aperture, float shutter, float iso) { vk.setCameraExposure(aperture, shutter, iso); };
    addSlider(camera, "Aperture (f/)", 1.f, 22.f, [&vk] { return vk.cameraExposure().aperture; }, [&vk, exposure](float v) {
        const auto ce = vk.cameraExposure();
        exposure(v, ce.shutterSeconds, ce.iso);
    }, true);
    addSlider(camera, "Shutter (1/s)", 1.f, 8000.f, [&vk] { return std::round(1.f / std::max(vk.cameraExposure().shutterSeconds, 1.f / 8000.f)); }, [&vk, exposure](float v) {
        const auto ce = vk.cameraExposure();
        exposure(ce.aperture, 1.f / std::max(v, 1.f), ce.iso);
    }, true, 1.f);
    addSlider(camera, "ISO", 25.f, 25600.f, [&vk] { return vk.cameraExposure().iso; }, [&vk, exposure](float v) {
        const auto ce = vk.cameraExposure();
        exposure(ce.aperture, ce.shutterSeconds, v);
    }, true, 1.f);
    addSlider(camera, "EV compensation", -20.f, 20.f, [&vk] { return vk.exposureCompensation(); }, [&vk](float v) { vk.setExposureCompensation(v); }, false, 0.1f);
    addToggle(camera, "Depth of field", [&vk] { return vk.depthOfField(); }, [&vk](bool on) { vk.setDepthOfField(on); });
    when(addSlider(camera, "Focus distance (m)", 0.1f, 500.f, [&vk] { return vk.focusDistance(); }, [&vk](float v) { vk.setFocusDistance(v); }, true),
         [&vk] { return vk.depthOfField(); });
    addSlider(camera, "Motion blur", 0.f, 1.f, [&vk] { return vk.motionBlur(); }, [&vk](float v) { vk.setMotionBlur(v); }).setTooltip("The share of the frame time the shutter is open");

    // The lens: OpenCV's convention, so that the numbers of a calibration can be typed in.
    auto& lens = camera.section("Lens", false);
    lens.value("Intrinsics", [&vk] {
        const auto k = vk.cameraIntrinsics();
        return k.width > 0u ? print("fx %.1f fy %.1f  cx %.1f cy %.1f", k.fx, k.fy, k.cx, k.cy) : std::string("after the first frame");
    });
    const auto distortion = [&vk](auto change) {
        auto d = vk.lensDistortion();
        change(d);
        vk.setLensDistortion(d);
    };
    addChoice(lens, "Model", {"None (pinhole)", "Brown-Conrady", "Fisheye (Kannala-Brandt)"}, [&vk] { return static_cast<int>(vk.lensDistortion().model); },
           [distortion](int i) { distortion([i](LensDistortion& d) { d.model = static_cast<LensModel>(i); }); });
    const auto coefficient = [&](const char* name, float LensDistortion::*field, float range, std::function<bool(LensModel)> applies) {
        when(addSlider(lens, name, -range, range, [&vk, field] { return vk.lensDistortion().*field; },
                    [distortion, field](float v) { distortion([field, v](LensDistortion& d) { d.*field = v; }); }),
             [&vk, applies = std::move(applies)] { return applies(vk.lensDistortion().model); });
    };
    const auto any = [](LensModel m) { return m != LensModel::None; };
    coefficient("k1", &LensDistortion::k1, 0.6f, any);
    coefficient("k2", &LensDistortion::k2, 0.3f, any);
    coefficient("k3", &LensDistortion::k3, 0.1f, any);
    coefficient("k4", &LensDistortion::k4, 0.05f, [](LensModel m) { return m == LensModel::Fisheye; });
    // Decentring: Brown-Conrady only.
    coefficient("p1", &LensDistortion::p1, 0.01f, [](LensModel m) { return m == LensModel::BrownConrady; });
    coefficient("p2", &LensDistortion::p2, 0.01f, [](LensModel m) { return m == LensModel::BrownConrady; });
    // Barrel pulls the corners in, and they need what lies outside the frame.
    when(addSlider(lens, "Overscan", 1.f, 2.f, [&vk] { return vk.lensOverscan(); }, [&vk](float v) { vk.setLensOverscan(v); }), [&vk] { return vk.lensDistortion().model != LensModel::None; });
    lens.button("GoPro-ish barrel", [&vk] {
        LensDistortion d;
        d.model = LensModel::BrownConrady;
        d.k1 = -0.28f;
        d.k2 = 0.09f;
        vk.setLensDistortion(d);
    });

    // Sensor noise, in electrons, so that a datasheet is enough.
    auto& noise = camera.section("Sensor noise", false);
    const auto sensor = [&vk](auto change) {
        auto s = vk.sensorNoise();
        change(s);
        vk.setSensorNoise(s);
    };
    addToggle(noise, "Enabled", [&vk] { return vk.sensorNoise().enabled; }, [sensor](bool on) { sensor([on](auto& s) { s.enabled = on; }); });
    const auto noiseSlider = [&](const char* name, float min, float max, float SensorNoise::*field, bool logarithmic) {
        when(addSlider(noise, name, min, max, [&vk, field] { return vk.sensorNoise().*field; }, [sensor, field](float v) { sensor([field, v](SensorNoise& s) { s.*field = v; }); }, logarithmic),
             [&vk] { return vk.sensorNoise().enabled; });
    };
    noiseSlider("Full well (e-)", 200.f, 100000.f, &SensorNoise::fullWellElectrons, true);
    noiseSlider("Read noise (e-)", 0.f, 50.f, &SensorNoise::readNoiseElectrons, false);
    noiseSlider("Dark current (e-/s)", 0.f, 500.f, &SensorNoise::darkCurrentElectronsPerSec, false);
    noiseSlider("PRNU (%)", 0.f, 5.f, &SensorNoise::prnuPercent, false);
    when(noise.value("Shot noise", [&vk] {
        const float iso = vk.cameraExposure().iso;
        return print("%.1fx that of ISO 100", std::sqrt(iso / 100.f));
    }), [&vk] { return vk.sensorNoise().enabled; });
    when(noise.button("Begin the sequence again", [&vk] { vk.resetSensorNoise(); }), [&vk] { return vk.sensorNoise().enabled; });

    // ---- Effects --------------------------------------------------------------------------------

    auto& effects = into.section("Effects", false);
    addSlider(effects, "Bloom", 0.f, 1.f, [&vk] { return vk.bloomIntensity(); }, [&vk](float v) { vk.setBloomIntensity(v); }, true);
    when(addSlider(effects, "Bloom threshold", 0.f, 8.f, [&vk] { return vk.bloomThreshold(); }, [&vk](float v) { vk.setBloomThreshold(v); }),
         [&vk] { return vk.bloomIntensity() > 0.f; });
    auto& fog = effects.section("Fog", false);
    addSlider(fog, "Anisotropy", -0.95f, 0.95f, [&vk] { return vk.getFogAnisotropy(); }, [&vk](float v) { vk.setFogAnisotropy(v); });
    heightFog(fog, true);
    addSlider(effects, "Spot beams (1/m)", 0.f, 0.2f, [&vk] { return vk.deferredVolumetrics().first; }, [&vk](float v) { vk.setDeferredVolumetrics(v, vk.deferredVolumetrics().second); }, true);
    addSlider(effects, "Beam anisotropy", -0.9f, 0.9f, [&vk] { return vk.deferredVolumetrics().second; }, [&vk](float v) { vk.setDeferredVolumetrics(vk.deferredVolumetrics().first, v); });
    addToggle(effects, "Volumetric clouds", [&vk] { return vk.clouds().has_value(); }, [&vk, kept](bool on) {
        if (on) vk.setClouds(kept->clouds);
        else {
            if (const auto now = vk.clouds()) kept->clouds = *now;
            vk.setClouds(std::nullopt);
        }
    });
    using Clouds = VulkanRenderer::CloudSettings;
    const auto cloud = [&](const char* name, float min, float max, float Clouds::*field) {
        when(addSlider(effects, name, min, max, [&vk, field] { return vk.clouds() ? *vk.clouds().*field : 0.f; }, [&vk, field](float v) {
            if (auto c = vk.clouds()) {
                (*c).*field = v;
                c->topY = std::max(c->topY, c->bottomY + 50.f);
                vk.setClouds(*c);
            }
        }), [&vk] { return vk.clouds().has_value(); });
    };
    cloud("Cloud coverage", 0.f, 1.f, &Clouds::coverage);
    cloud("Cloud density", 0.f, 4.f, &Clouds::density);
    cloud("Cloud bottom (m)", 0.f, 4000.f, &Clouds::bottomY);
    cloud("Cloud top (m)", 200.f, 8000.f, &Clouds::topY);

    // ---- Performance and what is drawn for debugging ----------------------------------------------

    auto& performance = into.section("Performance", false);
    addToggle(performance, "Occlusion culling", [&vk] { return vk.occlusionCulling(); }, [&vk](bool on) { vk.setOcclusionCulling(on); });
    auto& timings = performance.section("Frame timings (ms)", false);
    timings.value("GPU", [&vk] {
        const auto t = vk.lastFrameTimings();
        return print("frame %.2f\nshade %.2f  denoise %.2f\ntaa %.2f  raster %.2f\nresolve %.2f  edges %.2f\noverlay %.2f  dof %.2f",
                     t.gpuTotalMs, t.pathTraceMs, t.denoiseMs, t.taaMs, t.rasterGbufMs, t.gbufResolveMs, t.shadeBMs, t.overlayMs, t.dofMs);
    });
    timings.value("CPU", [&vk] {
        const auto t = vk.lastFrameTimings();
        return print("frame %.2f\nscene %.2f  record %.2f", t.cpuFrameMs, t.cpuEnsureSceneMs, t.cpuRecordMs);
    });
    // The render graph's passes, a line for each.
    auto& passes = timings.label("");
    passes.setSource([&vk] {
        std::string out;
        for (const auto& p : vk.lastFrameTimings().passes) out += print("%-22s v%u  %.3f\n", p.name.c_str(), p.view, p.gpuMs);
        if (!out.empty()) out.pop_back();
        return out;
    });
    passes.setStyle("font-family: monospace; font-size: 11px");

    auto& debug = into.section("Debug", false);
    addChoice(debug, "G-buffer view", {"Off", "Normals", "Motion", "Instance ids", "Albedo"}, [&vk] { return std::clamp(vk.hybridDebugView(), 0, 4); },
           [&vk](int i) { vk.setHybridDebugView(i); });
    auto layer = std::make_shared<NumberField>(vk.overlayLayer(), 1.0);
    layer->bind(Binding<double>{[&vk] { return static_cast<double>(vk.overlayLayer()); }, [&vk](const double& v) { vk.setOverlayLayer(std::max(-1, static_cast<int>(v))); }});
    layer->setRange(-1, 31);
    debug.row("Overlay layer", layer).setTooltip("-1: none");
}

#else

void RendererSettings::buildVulkan(Fields&) {}

#endif
