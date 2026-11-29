#pragma once

// The matrix kernels shared by the detector ports (RF-DETR, YOLOv8n): one GEMM
// for every linear layer and convolution (gemm.comp in fp32, gemm_cm.comp on
// tensor cores, gemm_reduce.comp for a split K), and the per-shape choice between
// their builds.

#include "VkInfer.hpp"

#include <array>
#include <cstdint>

namespace rfdetr {

    // gemm.comp's B operand: an nn.Linear weight [N,K], a 1x1 conv's CHW input
    // [K,N], or a kxk conv's implicit im2col.
    enum class GemmB { NK = 0, KN = 1, Conv = 2 };

    // Gemm::act.
    constexpr uint32_t kGemmGelu = 1u, kGemmRelu = 2u, kGemmSilu = 3u;

    // Y = epi(A·B): A [M,K] row-major; epi = act(· + bias), then res + gamma ⊙ that
    // when res is set (gamma optional). Strides and offsets are in floats, and
    // multiples of 4; K is too, except that a Conv's may be any size when A's rows
    // are zero-padded to a multiple of 4 (lda).
    struct Gemm {
        GemmB layout = GemmB::NK;
        VkBuffer a = VK_NULL_HANDLE, b = VK_NULL_HANDLE, y = VK_NULL_HANDLE;
        VkBuffer b16 = VK_NULL_HANDLE;// fp16 copy of an NK weight: allows the tensor-core GEMM
        VkBuffer a16 = VK_NULL_HANDLE;// fp16 copy of a conv weight (A of KN / Conv): the same
        uint32_t M = 0, N = 0, K = 0;
        uint32_t lda = 0, ldb = 0, ldc = 0;
        uint32_t aOff = 0, bOff = 0, cOff = 0;
        VkBuffer bias = VK_NULL_HANDLE;
        uint32_t biasOff = 0;
        bool biasPerRow = false;// bias[m] (a conv's output channel) instead of bias[n]
        uint32_t act = 0;       // 0 = none, or kGemmGelu / kGemmRelu / kGemmSilu
        VkBuffer res = VK_NULL_HANDLE, gamma = VK_NULL_HANDLE;
        uint32_t ldr = 0, rOff = 0;
        uint32_t inH = 0, inW = 0, outW = 0, kh = 1, kw = 1, stride = 1, pad = 0;// GemmB::Conv
    };

    class GemmKernels {
    public:
        // tensorCores: GEMMs that come with an fp16 weight copy take their products on
        // tensor cores (the device must have them: VkInfer::coopMatF16()).
        // splitKFloats: room for a split GEMM's partial planes [splitK, M, N]; no
        // split that would not fit is chosen.
        // narrowConvTiles: convolutions on tensor cores take 64x32 tiles instead of
        // 64x64. Faster on YOLOv8n's convolutions, a little slower on RF-DETR's.
        GemmKernels(VkInfer& vk, bool tensorCores, uint64_t splitKFloats, bool narrowConvTiles = false);
        ~GemmKernels();
        GemmKernels(const GemmKernels&) = delete;
        GemmKernels& operator=(const GemmKernels&) = delete;

        // Records g into the open frame, choosing the tile and the K split for its shape.
        void record(const Gemm& g);

    private:
        VkInfer& vk_;
        bool tensorCores_;
        uint32_t cmConvN_;// output columns per tensor-core tile of a convolution
        // gemm.comp's builds, [B layout (GemmB)][tile: 128x64, 64x64], and its split-K
        // reduction.
        std::array<std::array<VkPipe, 2>, 3> gemmPipe_{};
        // gemm_cm.comp's tensor-core builds, [B layout (GemmB)] (created with tensorCores).
        std::array<VkPipe, 3> gemmCmPipe_{};
        VkPipe gemmReducePipe_;
        // Scratch for split-K partial sums [splitK, M, N], reused by every split
        // GEMM (serialized by VkInfer's per-dispatch barriers).
        VkTensor splitKPartials_;
        uint64_t splitKPartialFloats_;// capacity of splitKPartials_ in floats
    };

    // IEEE binary16, round to nearest even: for the fp16 weight copies.
    uint16_t toHalf(float f);

}// namespace rfdetr
