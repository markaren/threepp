/// YOLOv8n Vulkan Object Detection Inference Example
///
/// Usage: vulkan_yolov8_inference <image> <weights> [--fp32] [--shot out.png | --bench N]
///   image_path   – JPEG/PNG input image
///   weights_path – .bin file exported by scripts/export_yolov8n_weights.py
///   --fp32       – every product in fp32, also where the GPU has fp16 tensor cores
///   --shot and --bench run in a hidden window.
///
/// Runs the full
/// YOLOv8n forward pass on the Vulkan compute pipeline, then displays the
/// input image with detection bounding-box overlays.

#include "threepp/threepp.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/loaders/ImageLoader.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/materials/SpriteMaterial.hpp"

#include "utility/DetectionOverlay.hpp"
#include "yolov8/YoloV8nVk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace threepp;

static const char* kCocoNames[80] = {
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "sofa","pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
};

int main(int argc, char** argv) {
    std::string imgPath, weightsPath, shotPath;
    int benchRuns = 0;
    std::vector<std::string> args(argv + 1, argv + argc);
    const bool fp32 = std::erase(args, "--fp32") > 0;
    // --shot <png>: headless capture — render a few viewer frames, save, exit.
    // --bench <N>:  time N inferences after the warm-up, print them, exit (no viewer).
    for (size_t i = 0; i + 1 < args.size();) {
        if (args[i] == "--shot") {
            shotPath = args[i + 1];
            args.erase(args.begin() + i, args.begin() + i + 2);
        } else if (args[i] == "--bench") {
            benchRuns = std::max(1, std::atoi(args[i + 1].c_str()));
            args.erase(args.begin() + i, args.begin() + i + 2);
        } else {
            ++i;
        }
    }
    if (args.size() > 0) imgPath     = args[0];
    if (args.size() > 1) weightsPath = args[1];
    if (imgPath.empty() || weightsPath.empty()) {
        std::cerr << "Usage: " << argv[0] << " imgPath weightsPath [--fp32] [--shot out.png | --bench N]\n";
        return 1;
    }

    ImageLoader imgLoader;
    auto imgOpt = imgLoader.load(imgPath, 4, false);// RGBA, no flip
    if (!imgOpt) {
        std::cerr << "ERROR: Could not load image '" << imgPath << "'\n";
        return 1;
    }
    auto& img = *imgOpt;
    std::cout << "Loaded image: " << img.width() << "x" << img.height() << "\n";

    constexpr int WIN = 900;
    Canvas::Parameters params;
    params.title("YOLOv8n Vulkan Inference").size(WIN, WIN);
    params.headless(benchRuns > 0 || !shotPath.empty());

    Canvas canvas(params);
    VulkanRenderer renderer(canvas);
    renderer.setClearColor(Color(0x1a1a2e));

    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };

    std::vector<yolo::Detection> detections;
    {
        yolo::YoloV8nVk model(renderer, !fp32);
        std::cout << "Loading weights from '" << weightsPath << "' ...\n";
        model.loadWeights(weightsPath);

        auto& rgba = img.data<unsigned char>();
        auto infer = [&] {
            return model.infer(rgba.data(), static_cast<int>(img.width()), static_cast<int>(img.height()));
        };

        // Sustained warm-up: short bursty runs leave the GPU idle-clocked, which
        // understates throughput. Drive load for ~2 s so the boost clock settles.
        const auto warmupStart = clk::now();
        do { detections = infer(); }
        while (ms(clk::now() - warmupStart) < 2000.0);

        const int runs = benchRuns > 0 ? benchRuns : 50;
        std::vector<double> times(static_cast<size_t>(runs));
        for (auto& t : times) {
            const auto start = clk::now();
            detections = infer();
            t = ms(clk::now() - start);
        }

        // The distribution, not just the mean: one slow outlier (a driver hiccup)
        // moves a mean of short runs but not the median.
        auto sorted = times;
        std::ranges::sort(sorted);
        auto at = [&](double q) { return sorted[static_cast<size_t>(q * double(sorted.size() - 1) + 0.5)]; };
        const double mean = std::accumulate(times.begin(), times.end(), 0.0) / runs;
        std::cout << std::fixed << std::setprecision(2)
                  << "bench: " << runs << " runs  median " << at(0.5) << " ms  mean " << mean
                  << "  p10 " << at(0.1) << "  p90 " << at(0.9) << "  min " << sorted.front() << "\n";
        for (auto& d : detections) {
            const char* name = (d.cls_id >= 0 && d.cls_id < 80) ? kCocoNames[d.cls_id] : "unknown";
            std::cout << "  " << std::left << std::setw(16) << name << std::right
                      << "  conf " << std::setprecision(4) << d.conf
                      << "  [" << std::setprecision(1) << d.x1 << ", " << d.y1 << ", " << d.x2 << ", " << d.y2 << "]\n";
        }
    }
    if (benchRuns > 0) return 0;

    // ---- Scene: image Sprite + detection-box LineSegments under an ortho camera ----
    // VulkanRenderer draws this through its ortho HUD overlay: the Sprite samples
    // its texture map, and the boxes render on top as LineSegments (the ortho line
    // overlay wired into the renderer for exactly this). Both the sprite and the
    // boxes live in the same 640x640 world space, so they align.
    auto scene = Scene::create();
    auto camera = OrthographicCamera::create(0, 640, 640, 0, -1, 1);

    TextureLoader texLoader;
    auto displayTex = texLoader.load(imgPath, ColorSpace::Linear, true);

    auto spriteMat = SpriteMaterial::create();
    spriteMat->map = displayTex;
    auto imageSprite = Sprite::create(spriteMat);
    imageSprite->scale.set(640.f, 640.f, 1.f);   // fill the 640x640 ortho view
    imageSprite->position.set(320.f, 320.f, 0.f);// centered -> spans [0,640]
    scene->add(imageSprite);

    FontLoader fontLoader;
    const Font font = fontLoader.defaultFont();

    const float sx = 640.f / static_cast<float>(img.width());
    const float sy = 640.f / static_cast<float>(img.height());
    for (auto& d : detections) {
        float x1 = std::max(0.f, d.x1 * sx), y1 = std::max(0.f, d.y1 * sy);
        float x2 = std::min(640.f, d.x2 * sx), y2 = std::min(640.f, d.y2 * sy);
        float sy1 = 640.f - y2;
        float sy2 = 640.f - y1;
        const Color& col = detviz::kPalette[d.cls_id % 6];
        scene->add(detviz::makeBoxLines(x1, sy1, x2, sy2, col));
        const char* name = (d.cls_id >= 0 && d.cls_id < 80) ? kCocoNames[d.cls_id] : "unknown";
        scene->add(detviz::makeLabel(font, detviz::labelText(name, d.conf), col, x1, sy2));
    }

    int shotFrame = 0;
    canvas.animate([&] {
        renderer.render(*scene, *camera);
        if (!shotPath.empty() && ++shotFrame >= 5) {
            renderer.writeFramebuffer(shotPath);
            std::cout << "wrote " << shotPath << "\n";
            std::exit(0);
        }
    });

    return 0;
}
