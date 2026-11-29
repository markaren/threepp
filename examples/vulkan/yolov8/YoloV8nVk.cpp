#include "YoloV8nVk.hpp"

#include "rfdetr/WeightLoader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

// SPIR-V blobs generated from the .comp sources by compile_vulkan_shader.
#include "threepp/renderers/vulkan/shaders/preprocess.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/maxpool.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/upsample.comp.spv.h"
#include "threepp/renderers/vulkan/shaders/detect.comp.spv.h"

using threepp::VulkanRenderer;

namespace yolo {

namespace {

    // Push-constant param structs — byte layout matches the GLSL push_constant
    // blocks (all 4-byte scalars, tightly packed under std430).
    struct PoolParams { uint32_t channels, height, width, inOff, outOff; };
    struct UpParams { uint32_t channels, inH, inW, inOff, outOff; };
    struct DetectParams {
        uint32_t grid_h, grid_w, reg_max, num_classes;
        float stride, conf_thresh, _p1, _p2;
        uint32_t in_c_box, in_c_cls, max_dets, _p4;
    };
    struct PrepParams {
        uint32_t src_w, src_h, dst_w, dst_h;
        float inv_scale, pad_x, pad_y;
        uint32_t _p2;
    };

    // The aspect-preserving resize into the square model input, centred.
    struct Letterbox {
        float scale, padX, padY;
    };
    Letterbox letterbox(int width, int height, int size) {
        const float scale = std::min(float(size) / float(width), float(size) / float(height));
        return {scale, (float(size) - float(width) * scale) * 0.5f, (float(size) - float(height) * scale) * 0.5f};
    }

    uint32_t divCeil(uint32_t n, uint32_t d) { return (n + d - 1) / d; }

    // Ultralytics sets every BatchNorm2d's eps to 1e-3 (initialize_weights in
    // ultralytics/utils/torch_utils.py), not PyTorch's 1e-5. Folded with 1e-5,
    // 3,498 of yolov8n.pt's 5,296 channels get a scale more than 1 % too large,
    // up to 38 % in model.0.
    constexpr float kBnEps = 1e-3f;

    // Room for the matrix kernels' split-K partial planes [splitK, M, N].
    constexpr uint64_t kSplitKFloats = 4ull * 1024ull * 1024ull;

}// namespace

// ============================================================
//  Construction
// ============================================================
YoloV8nVk::YoloV8nVk(VulkanRenderer& r, bool tensorCores)
    : vk_(static_cast<VkInstance>(r.nativeInstance()),
          static_cast<VkDevice>(r.nativeDevice()),
          static_cast<VkPhysicalDevice>(r.nativePhysicalDevice()),
          static_cast<VkQueue>(r.nativeGraphicsQueue()),
          r.graphicsQueueFamily()),
      tensorCores_(tensorCores && vk_.coopMatF16()),
      gemms_(vk_, tensorCores_, kSplitKFloats, /*narrowConvTiles=*/true) {

    preprocessPipe_ = vk_.createPipe(kPreprocessSpv, sizeof(kPreprocessSpv), 2, sizeof(PrepParams), "preprocess");
    maxpoolPipe_    = vk_.createPipe(kMaxpoolSpv, sizeof(kMaxpoolSpv), 2, sizeof(PoolParams), "maxpool");
    upsamplePipe_   = vk_.createPipe(kUpsampleSpv, sizeof(kUpsampleSpv), 2, sizeof(UpParams), "upsample");
    detectPipe_     = vk_.createPipe(kDetectSpv, sizeof(kDetectSpv), 4, sizeof(DetectParams), "detect");

    detCounter_ = vk_.createOwnedRaw(sizeof(uint32_t));
    detDets_    = vk_.createOwnedRaw(MAX_DETS * 6 * sizeof(float));
    std::cout << "YoloV8nVk: convolutions "
              << (tensorCores_ ? "on tensor cores (fp16 products, fp32 sums)" : "in fp32") << "\n";
}

YoloV8nVk::~YoloV8nVk() {
    vk_.destroyPipe(preprocessPipe_);
    vk_.destroyPipe(maxpoolPipe_);
    vk_.destroyPipe(upsamplePipe_);
    vk_.destroyPipe(detectPipe_);
}

// ============================================================
//  Weight loading (offline BN-fold)
// ============================================================
void YoloV8nVk::loadWeights(const std::string& path) {
    const auto w = rfdetr::parseWeightBinary(path);
    vk_.resetDescriptorCache();// cached sets reference the previous weight buffers
    convs_.clear();

    auto upload = [&](const std::vector<float>& data) {
        rfdetr::VkTensor t = vk_.createOwned({uint32_t(data.size())});
        vk_.upload(t.buffer, data.data(), data.size() * sizeof(float));
        return t;
    };

    for (const auto& [key, source] : w.data) {
        // Every 4-D weight is a convolution: "<name>.conv.weight" with its
        // BatchNorm, or "<name>.weight" with a bias of its own (the head's last
        // layers). The head's DFL conv has neither: detect.comp computes it.
        const auto& sh = w.shapes.at(key);
        if (sh.size() != 4 || !key.ends_with(".weight")) continue;
        std::string name = key.substr(0, key.size() - std::string(".weight").size());
        const bool hasBn = name.ends_with(".conv") &&
                           w.data.count(name.substr(0, name.size() - 5) + ".bn.running_var");
        if (hasBn) name.resize(name.size() - 5);
        else if (!w.data.count(name + ".bias"))
            continue;
        if (sh[2] != sh[3])
            throw std::runtime_error("yolo::loadWeights: '" + key + "' has a non-square kernel");

        Conv c;
        c.outC = sh[0];
        c.inC = sh[1];
        c.k = sh[2];
        const uint32_t K = c.inC * c.k * c.k;
        c.lda = (K + 3u) & ~3u;

        // The BatchNorm's vectors and the bias are indexed to outC below, so each must hold that many values.
        auto perChannel = [&](const std::string& tensor) -> const std::vector<float>& {
            const auto& v = w.data.at(tensor);
            if (v.size() != c.outC)
                throw std::runtime_error("yolo::loadWeights: '" + tensor + "' has " + std::to_string(v.size()) +
                                         " values, '" + key + "' has " + std::to_string(c.outC) + " output channels");
            return v;
        };

        std::vector<float> weight = source, bias;
        if (hasBn) {
            const auto& gamma = perChannel(name + ".bn.weight");
            const auto& beta = perChannel(name + ".bn.bias");
            const auto& mean = perChannel(name + ".bn.running_mean");
            const auto& var = perChannel(name + ".bn.running_var");
            // The BatchNorm's own eps when the exporter wrote it, else Ultralytics'.
            const auto epsIt = w.data.find(name + ".bn.eps");
            const float eps = (epsIt != w.data.end() && !epsIt->second.empty()) ? epsIt->second[0] : kBnEps;
            bias.resize(c.outC);
            for (uint32_t o = 0; o < c.outC; ++o) {
                const float s = gamma[o] / std::sqrt(var[o] + eps);
                bias[o] = beta[o] - mean[o] * s;
                for (uint32_t i = 0; i < K; ++i) weight[o * K + i] *= s;
            }
            c.act = rfdetr::kGemmSilu;
        } else {
            bias = perChannel(name + ".bias");
        }

        std::vector<float> rows(size_t(c.outC) * c.lda, 0.f);
        for (uint32_t o = 0; o < c.outC; ++o)
            std::copy_n(weight.begin() + size_t(o) * K, K, rows.begin() + size_t(o) * c.lda);
        c.weight = upload(rows);
        c.bias = upload(bias);
        if (tensorCores_) {
            std::vector<uint16_t> half(rows.size());
            std::transform(rows.begin(), rows.end(), half.begin(), rfdetr::toHalf);
            c.weight16 = vk_.createOwnedRaw(half.size() * sizeof(uint16_t));
            vk_.upload(c.weight16.buffer, half.data(), half.size() * sizeof(uint16_t));
        }
        convs_.emplace(std::move(name), std::move(c));
    }
    std::cout << "YoloV8nVk::loadWeights: " << convs_.size() << " convolutions\n";
}

const YoloV8nVk::Conv& YoloV8nVk::conv(const std::string& name) const {
    const auto it = convs_.find(name);
    if (it == convs_.end())
        throw std::runtime_error("yolo: the loaded weights have no convolution '" + name + "'");
    return it->second;
}

// ============================================================
//  Low-level GPU ops
// ============================================================
YoloV8nVk::Feature YoloV8nVk::newFeature_(uint32_t C, uint32_t H, uint32_t W) {
    const rfdetr::Tensor t = vk_.createTensorV({C, H, W});
    return {t.buffer, 0u, C, H, W};
}

// One GEMM: Y[oc, pos] = act(W[oc, :] · im2col(x)[:, pos] + bias[oc]), plus the
// residual. A 1x1 conv reads x as it is ([C, HW] is the B operand); a 3x3 is
// gathered in the GEMM's B fetch.
YoloV8nVk::Feature YoloV8nVk::conv_(const Feature& x, const std::string& name, uint32_t stride,
                                    const Feature* out, const Feature* residual) {
    const Conv& c = conv(name);
    const uint32_t pad = c.k / 2;
    const uint32_t outH = (x.H + 2u * pad - c.k) / stride + 1u;
    const uint32_t outW = (x.W + 2u * pad - c.k) / stride + 1u;
    auto fits = [&](const Feature* f) { return !f || (f->C == c.outC && f->H == outH && f->W == outW); };
    if (x.C != c.inC || !fits(out) || !fits(residual))
        throw std::runtime_error("yolo: '" + name + "' does not fit its input, output or residual");
    const Feature y = out ? *out : newFeature_(c.outC, outH, outW);

    rfdetr::Gemm g;
    g.a = c.weight.buffer;
    g.a16 = c.weight16.buffer;// null without tensor cores
    g.b = x.buffer;
    g.y = y.buffer;
    g.M = c.outC;
    g.N = outH * outW;
    g.K = c.inC * c.k * c.k;
    g.lda = c.lda;
    g.ldc = g.N;
    g.bOff = x.offset();
    g.cOff = y.offset();
    g.bias = c.bias.buffer;
    g.biasPerRow = true;// one per output channel
    g.act = c.act;
    if (residual) {
        g.res = residual->buffer;
        g.ldr = g.N;
        g.rOff = residual->offset();
    }
    if (c.k == 1 && stride == 1) {
        g.layout = rfdetr::GemmB::KN;
        g.ldb = x.H * x.W;
    } else {
        g.layout = rfdetr::GemmB::Conv;
        g.inH = x.H;
        g.inW = x.W;
        g.outW = outW;
        g.kh = c.k;
        g.kw = c.k;
        g.stride = stride;
        g.pad = pad;
    }
    gemms_.record(g);
    return y;
}

void YoloV8nVk::maxpool5_(const Feature& x, const Feature& out) {
    PoolParams pp{x.C, x.H, x.W, x.offset(), out.offset()};
    vk_.dispatch(maxpoolPipe_, {x.buffer, out.buffer}, &pp, sizeof(pp),
                 divCeil(x.W, 8), divCeil(x.H, 8), divCeil(x.C, 4));
}

void YoloV8nVk::upsample2x_(const Feature& x, const Feature& out) {
    UpParams up{x.C, x.H, x.W, x.offset(), out.offset()};
    vk_.dispatch(upsamplePipe_, {x.buffer, out.buffer}, &up, sizeof(up),
                 divCeil(out.W, 8), divCeil(out.H, 8), divCeil(x.C, 4));
}

// ============================================================
//  Compound blocks
// ============================================================
YoloV8nVk::Feature YoloV8nVk::c2f_(const Feature& x, const std::string& name, uint32_t n, bool shortcut,
                                   const Feature* out) {
    // cv2 reads [cv1's two halves, every bottleneck's output]: each is written
    // straight into its channels.
    const uint32_t half = conv(name + ".cv1").outC / 2;
    const Feature cat = newFeature_((2u + n) * half, x.H, x.W);
    const Feature split = cat.channels(0, 2u * half);
    conv_(x, name + ".cv1", 1, &split);

    Feature cur = cat.channels(half, half);// the second half feeds the bottleneck chain
    for (uint32_t i = 0; i < n; ++i) {
        const std::string m = name + ".m." + std::to_string(i);
        const Feature mid = conv_(cur, m + ".cv1");
        const Feature next = cat.channels((2u + i) * half, half);
        conv_(mid, m + ".cv2", 1, &next, shortcut ? &cur : nullptr);
        cur = next;
    }
    return conv_(cat, name + ".cv2", 1, out);
}

YoloV8nVk::Feature YoloV8nVk::sppf_(const Feature& x, const std::string& name, const Feature* out) {
    const uint32_t c = conv(name + ".cv1").outC;
    const Feature cat = newFeature_(4u * c, x.H, x.W);
    Feature prev = cat.channels(0, c);
    conv_(x, name + ".cv1", 1, &prev);
    for (uint32_t i = 1; i < 4; ++i) {
        const Feature next = cat.channels(i * c, c);
        maxpool5_(prev, next);
        prev = next;
    }
    return conv_(cat, name + ".cv2", 1, out);
}

// ============================================================
//  Detect head + NMS
// ============================================================
void YoloV8nVk::decodeScale_(const Feature& feat, int scale, float stride, float confThresh) {
    const std::string idx = std::to_string(scale);
    auto branch = [&](const std::string& name) {
        Feature x = conv_(feat, name + ".0");
        x = conv_(x, name + ".1");
        return conv_(x, name + ".2");
    };
    const Feature box = branch("model.22.cv2." + idx);
    const Feature cls = branch("model.22.cv3." + idx);
    if (box.C != 4u * REG_MAX || cls.C != uint32_t(NUM_CLASSES))
        throw std::runtime_error("yolo: the detect head is not YOLOv8's with 80 classes");

    DetectParams dp{feat.H, feat.W, uint32_t(REG_MAX), uint32_t(NUM_CLASSES),
                    stride, confThresh, 0.f, 0.f, 0u, 0u, MAX_DETS, 0u};
    vk_.dispatch(detectPipe_, {box.buffer, cls.buffer, detCounter_.buffer, detDets_.buffer}, &dp, sizeof(dp),
                 divCeil(feat.W, 8), divCeil(feat.H, 8), 1);
}

// Within a class only, as Ultralytics does by default: a box never suppresses one of another class (a person
// and the horse they sit on both stay).
std::vector<Detection> YoloV8nVk::nms_(std::vector<Detection>& dets, float iouThresh) {
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.conf > b.conf; });
    std::vector<bool> suppressed(dets.size(), false);
    std::vector<Detection> out;
    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        out.push_back(dets[i]);
        const auto& di = dets[i];
        float area_i = (di.x2 - di.x1) * (di.y2 - di.y1);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j] || dets[j].cls_id != di.cls_id) continue;
            const auto& dj = dets[j];
            float ix1 = std::max(di.x1, dj.x1), iy1 = std::max(di.y1, dj.y1);
            float ix2 = std::min(di.x2, dj.x2), iy2 = std::min(di.y2, dj.y2);
            float iw = std::max(0.f, ix2 - ix1), ih = std::max(0.f, iy2 - iy1);
            float inter = iw * ih;
            float area_j = (dj.x2 - dj.x1) * (dj.y2 - dj.y1);
            float iou = inter / (area_i + area_j - inter + 1e-6f);
            if (iou > iouThresh) suppressed[j] = true;
        }
    }
    return out;
}

// ============================================================
//  One inference = one frame
// ============================================================
void YoloV8nVk::recordFrame_(const unsigned char* rgba, int width, int height, float confThresh) {
    constexpr uint32_t S = INPUT_SIZE;

    // ---- Preprocess: letterbox on the GPU ----
    uploadOff_ = vk_.recordUpload(rgbaInput_.buffer, rgba, VkDeviceSize(width) * VkDeviceSize(height) * 4);
    const Feature input = newFeature_(3, S, S);
    const Letterbox lb = letterbox(width, height, INPUT_SIZE);
    PrepParams pp{uint32_t(width), uint32_t(height), S, S, 1.0f / lb.scale, lb.padX, lb.padY, 0u};
    vk_.dispatch(preprocessPipe_, {rgbaInput_.buffer, input.buffer}, &pp, sizeof(pp),
                 divCeil(S, 16), divCeil(S, 16), 1);
    vk_.markTimestamp("preprocess");

    // The neck's four concatenations, allocated up front so that whatever feeds
    // them writes its part in place.
    const uint32_t c4 = conv("model.4.cv2").outC, c6 = conv("model.6.cv2").outC;
    const uint32_t c9 = conv("model.9.cv2").outC, c12 = conv("model.12.cv2").outC;
    const uint32_t c16 = conv("model.16").outC, c19 = conv("model.19").outC;
    const Feature cat12 = newFeature_(c9 + c6, S / 16, S / 16);  // [up(feat5), feat4]
    const Feature cat15 = newFeature_(c12 + c4, S / 8, S / 8);   // [up(n4), feat3]
    const Feature cat18 = newFeature_(c16 + c12, S / 16, S / 16);// [down(h3), n4]
    const Feature cat21 = newFeature_(c19 + c9, S / 32, S / 32); // [down(h4), feat5]
    const Feature feat3 = cat15.channels(c12, c4), feat4 = cat12.channels(c9, c6);
    const Feature n4 = cat18.channels(c16, c12), feat5 = cat21.channels(c19, c9);

    // ---- Backbone ----
    Feature x = conv_(input, "model.0", 2);// [16,320,320]
    x = conv_(x, "model.1", 2);            // [32,160,160]
    x = c2f_(x, "model.2", 1, true);
    x = conv_(x, "model.3", 2);// [64,80,80]
    c2f_(x, "model.4", 2, true, &feat3);
    x = conv_(feat3, "model.5", 2);// [128,40,40]
    c2f_(x, "model.6", 2, true, &feat4);
    x = conv_(feat4, "model.7", 2);// [256,20,20]
    x = c2f_(x, "model.8", 1, true);
    sppf_(x, "model.9", &feat5);// [256,20,20]
    vk_.markTimestamp("backbone");

    // ---- Neck (PAN-FPN) — shortcut=false for all head C2f ----
    upsample2x_(feat5, cat12.channels(0, c9));
    c2f_(cat12, "model.12", 1, false, &n4);
    upsample2x_(n4, cat15.channels(0, c12));
    const Feature h3 = c2f_(cat15, "model.15", 1, false);
    const Feature down3 = cat18.channels(0, c16);
    conv_(h3, "model.16", 2, &down3);
    const Feature h4 = c2f_(cat18, "model.18", 1, false);
    const Feature down4 = cat21.channels(0, c19);
    conv_(h4, "model.19", 2, &down4);
    const Feature h5 = c2f_(cat21, "model.21", 1, false);
    vk_.markTimestamp("neck");

    // ---- Detect head (model.22): GPU pre-filter ----
    vk_.recordFill(detCounter_.buffer, sizeof(uint32_t));// reset shared atomic counter (in-frame)
    decodeScale_(h3, 0, 8.f, confThresh);
    decodeScale_(h4, 1, 16.f, confThresh);
    decodeScale_(h5, 2, 32.f, confThresh);
    vk_.markTimestamp("head");

    counterOff_ = vk_.recordReadback(detCounter_.buffer, sizeof(uint32_t));
    detsOff_ = vk_.recordReadback(detDets_.buffer, MAX_DETS * 6 * sizeof(float));
}

std::vector<Detection> YoloV8nVk::infer(const unsigned char* rgba, int width, int height,
                                        float confThresh, float iouThresh) {
    const VkDeviceSize rgbaBytes = VkDeviceSize(width) * VkDeviceSize(height) * 4;
    if (rgbaInput_.capacity < rgbaBytes) {
        // A new buffer handle: the descriptor sets cached for the old one go stale.
        rgbaInput_ = vk_.createOwnedRaw(rgbaBytes);
        vk_.resetDescriptorCache();
    }
    vk_.reserveFrameIO(rgbaBytes, sizeof(uint32_t) + MAX_DETS * 6 * sizeof(float));

    // The frame is the same for every image of this size at this threshold: record
    // it once, then only refill the image's staging and submit it again.
    if (width == recorded_.width && height == recorded_.height && confThresh == recorded_.confThresh &&
        vk_.replayable(recorded_.key)) {
        std::memcpy(vk_.frameUploadData(uploadOff_), rgba, size_t(rgbaBytes));
        vk_.replayFrame();
    } else {
        recorded_ = {width, height, confThresh, recorded_.key + 1};
        vk_.beginFrame(recorded_.key);
        recordFrame_(rgba, width, height, confThresh);
        vk_.endFrame();// single submit + wait
    }

    // ---- Readback + CPU NMS ----
    uint32_t count = 0;
    std::memcpy(&count, vk_.frameReadback(counterOff_), sizeof(count));
    count = std::min(count, MAX_DETS);
    const auto* raw = static_cast<const float*>(vk_.frameReadback(detsOff_));

    std::vector<Detection> all;
    all.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        Detection d;
        d.x1 = raw[i * 6 + 0]; d.y1 = raw[i * 6 + 1];
        d.x2 = raw[i * 6 + 2]; d.y2 = raw[i * 6 + 3];
        d.conf = raw[i * 6 + 4];
        d.cls_id = static_cast<int>(raw[i * 6 + 5]);
        if (d.x2 > d.x1 && d.y2 > d.y1) all.push_back(d);
    }
    auto out = nms_(all, iouThresh);

    const Letterbox lb = letterbox(width, height, INPUT_SIZE);
    const float invS = 1.0f / lb.scale;
    for (auto& d : out) {
        d.x1 = (d.x1 - lb.padX) * invS;
        d.y1 = (d.y1 - lb.padY) * invS;
        d.x2 = (d.x2 - lb.padX) * invS;
        d.y2 = (d.y2 - lb.padY) * invS;
    }

    vk_.resetArena();// free this inference's intermediate activations
    return out;
}

}// namespace yolo
