#pragma once

// Runs on the RF-DETR port's Vulkan harness and matrix kernels.
#include "rfdetr/Gemm.hpp"
#include "rfdetr/VkInfer.hpp"

#include "threepp/renderers/VulkanRenderer.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace yolo {

    struct Detection {
        float x1, y1, x2, y2;///< Box in image pixels (un-letterboxed by infer)
        float conf;          ///< Object confidence (sigmoid of best class logit)
        int   cls_id;        ///< COCO class index (0-based)
    };

    /// YOLOv8n object detector running on the Vulkan compute pipeline. A direct
    /// YOLOv8n implementation: same weight format (export_yolov8n_weights.py),
    /// same offline BN-folding and forward pass. Every convolution is one GEMM
    /// (bias, SiLU and a bottleneck's residual in its epilogue) and every
    /// concatenation is written in place by its producers. A frame, preprocess to
    /// detection readback, is recorded once per image size and threshold and then
    /// submitted again.
    class YoloV8nVk {
    public:
        static constexpr int INPUT_SIZE  = 640;
        static constexpr int NUM_CLASSES = 80;
        static constexpr int REG_MAX     = 16;

        // tensorCores: where the device has fp16 tensor cores (VkInfer::coopMatF16()),
        // the convolutions take their products in fp16 with fp32 sums. false keeps
        // everything in fp32.
        explicit YoloV8nVk(threepp::VulkanRenderer& renderer, bool tensorCores = true);
        ~YoloV8nVk();

        YoloV8nVk(const YoloV8nVk&) = delete;
        YoloV8nVk& operator=(const YoloV8nVk&) = delete;

        void loadWeights(const std::string& path);

        std::vector<Detection> infer(const unsigned char* rgba,
                                     int width, int height,
                                     float confThresh = 0.25f,
                                     float iouThresh  = 0.45f);

        // Whether the convolutions run on fp16 tensor cores (see the constructor).
        [[nodiscard]] bool tensorCores() const { return tensorCores_; }

    private:
        // A [C, H, W] block of channels from channel offC of a buffer: a whole
        // tensor, or one branch of a concatenation.
        struct Feature {
            VkBuffer buffer = VK_NULL_HANDLE;
            uint32_t offC = 0, C = 0, H = 0, W = 0;
            [[nodiscard]] Feature channels(uint32_t first, uint32_t count) const {
                return {buffer, offC + first, count, H, W};
            }
            [[nodiscard]] uint32_t offset() const { return offC * H * W; }// in floats
        };

        // A convolution (square kernel, "same" padding), its BatchNorm folded in.
        struct Conv {
            uint32_t inC = 0, outC = 0, k = 0;
            uint32_t lda = 0;// floats per weight row [inC*k*k], padded to 4
            uint32_t act = 0;// Gemm::act
            rfdetr::VkTensor weight, weight16, bias;
        };

        rfdetr::VkInfer vk_;
        bool tensorCores_ = false;
        rfdetr::GemmKernels gemms_;

        rfdetr::VkPipe preprocessPipe_, maxpoolPipe_, upsamplePipe_, detectPipe_;

        std::unordered_map<std::string, Conv> convs_;

        // GPU detection pre-filter: shared counter + dets across all 3 scales.
        static constexpr uint32_t MAX_DETS = 1024;
        rfdetr::VkTensor detCounter_;// 1 x uint32 atomic
        rfdetr::VkTensor detDets_;   // MAX_DETS x 6 floats
        // The RGBA image infer() uploads; grows with the largest image seen.
        rfdetr::VkTensor rgbaInput_;
        // The recorded frame (replayed while these and every buffer it was recorded
        // against stay the same), and where it takes the image from and leaves the
        // detections.
        struct Recorded {
            int width = 0, height = 0;
            float confThresh = 0.f;
            uint64_t key = 0;
        };
        Recorded recorded_;
        VkDeviceSize uploadOff_ = 0, counterOff_ = 0, detsOff_ = 0;

        [[nodiscard]] const Conv& conv(const std::string& name) const;
        Feature newFeature_(uint32_t C, uint32_t H, uint32_t W);

        // ── ops (into *out when given, else into a new tensor) ──────────────
        Feature conv_(const Feature& x, const std::string& name, uint32_t stride = 1,
                      const Feature* out = nullptr, const Feature* residual = nullptr);
        void maxpool5_(const Feature& x, const Feature& out);// 5x5, stride 1
        void upsample2x_(const Feature& x, const Feature& out);

        // ── compound blocks ─────────────────────────────────────────────────
        Feature c2f_(const Feature& x, const std::string& name, uint32_t n, bool shortcut,
                     const Feature* out = nullptr);
        Feature sppf_(const Feature& x, const std::string& name, const Feature* out = nullptr);
        void decodeScale_(const Feature& feat, int scale, float stride, float confThresh);

        // Preprocess to detection readback, into the open frame.
        void recordFrame_(const unsigned char* rgba, int width, int height, float confThresh);
        static std::vector<Detection> nms_(std::vector<Detection>& dets, float iouThresh);
    };

}// namespace yolo
