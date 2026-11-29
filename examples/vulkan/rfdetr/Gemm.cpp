#include "Gemm.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

// gemm.comp's builds: B layout (nn.Linear weight, 1x1 conv input, implicit im2col) x tile.
#include "threepp/renderers/vulkan/shaders/gemm.comp.rfdetr_nk128x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm.comp.rfdetr_nk64x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm.comp.rfdetr_kn128x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm.comp.rfdetr_kn64x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm.comp.rfdetr_conv128x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm.comp.rfdetr_conv64x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm_reduce.comp.rfdetr.spv.h"
// gemm_cm.comp: the tensor-core GEMM (fp16 products, fp32 sums), per B layout; the
// convolution layouts also as 64x32 tiles.
#include "threepp/renderers/vulkan/shaders/gemm_cm.comp.rfdetr_cm64x64.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm_cm.comp.rfdetr_cmkn.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm_cm.comp.rfdetr_cmconv.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm_cm.comp.rfdetr_cmkn64x32.spv.h"
#include "threepp/renderers/vulkan/shaders/gemm_cm.comp.rfdetr_cmconv64x32.spv.h"

namespace rfdetr {

namespace {
    struct GemmParams {
        uint32_t M, N, K, kChunk;
        uint32_t lda, ldb, ldc, ldr;
        uint32_t aOff, bOff, cOff, rOff;
        uint32_t biasOff, flags, _p0, _p1;
        uint32_t inH, inW, outW, kh;
        uint32_t kw, stride, pad, _p2;
    };
    struct GemmReduceParams {
        uint32_t M, N, splitK, flags;
        uint32_t ldc, ldr, cOff, rOff;
        uint32_t biasOff, _p0, _p1, _p2;
    };
    // gemm.comp / gemm_reduce.comp flags; the activation sits in bits 8..11.
    constexpr uint32_t kGemmBias = 1u, kGemmRes = 2u, kGemmGamma = 4u, kGemmPartial = 8u, kGemmBiasRow = 16u;

    uint32_t divCeil(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
}// namespace

uint16_t toHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u, mant = x & 0x7FFFFFu;
    const int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    if (((x >> 23) & 0xFFu) == 0xFFu) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));// inf, nan
    if (exp >= 31) return uint16_t(sign | 0x7C00u);                                          // overflow
    if (exp <= 0) {                                                                          // subnormal
        if (exp < -10) return uint16_t(sign);
        const uint32_t m = mant | 0x800000u, shift = uint32_t(14 - exp);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = (uint32_t(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;// a carry rounds up into the exponent
    return uint16_t(sign | h);
}

GemmKernels::GemmKernels(VkInfer& vk, bool tensorCores, uint64_t splitKFloats, bool narrowConvTiles)
    : vk_(vk), tensorCores_(tensorCores), cmConvN_(narrowConvTiles ? 32u : 64u),
      splitKPartialFloats_(splitKFloats) {
    // gemm.comp: [B layout][tile] (kTiles in record()).
    gemmPipe_[0][0] = vk_.createPipe(kRfGemmNK128x64Spv, sizeof(kRfGemmNK128x64Spv), 6, sizeof(GemmParams), "gemm_nk_128x64");
    gemmPipe_[0][1] = vk_.createPipe(kRfGemmNK64x64Spv, sizeof(kRfGemmNK64x64Spv), 6, sizeof(GemmParams), "gemm_nk_64x64");
    gemmPipe_[1][0] = vk_.createPipe(kRfGemmKN128x64Spv, sizeof(kRfGemmKN128x64Spv), 6, sizeof(GemmParams), "gemm_kn_128x64");
    gemmPipe_[1][1] = vk_.createPipe(kRfGemmKN64x64Spv, sizeof(kRfGemmKN64x64Spv), 6, sizeof(GemmParams), "gemm_kn_64x64");
    gemmPipe_[2][0] = vk_.createPipe(kRfGemmCONV128x64Spv, sizeof(kRfGemmCONV128x64Spv), 6, sizeof(GemmParams), "gemm_conv_128x64");
    gemmPipe_[2][1] = vk_.createPipe(kRfGemmCONV64x64Spv, sizeof(kRfGemmCONV64x64Spv), 6, sizeof(GemmParams), "gemm_conv_64x64");
    if (tensorCores_) {// gemm_cm.comp: [B layout]
        gemmCmPipe_[0] = vk_.createPipe(kRfGemmCm64x64Spv, sizeof(kRfGemmCm64x64Spv), 6, sizeof(GemmParams), "gemm_cm_nk");
        gemmCmPipe_[1] = narrowConvTiles
                ? vk_.createPipe(kRfGemmCmKn64x32Spv, sizeof(kRfGemmCmKn64x32Spv), 6, sizeof(GemmParams), "gemm_cm_kn_64x32")
                : vk_.createPipe(kRfGemmCmKnSpv, sizeof(kRfGemmCmKnSpv), 6, sizeof(GemmParams), "gemm_cm_kn");
        gemmCmPipe_[2] = narrowConvTiles
                ? vk_.createPipe(kRfGemmCmConv64x32Spv, sizeof(kRfGemmCmConv64x32Spv), 6, sizeof(GemmParams), "gemm_cm_conv_64x32")
                : vk_.createPipe(kRfGemmCmConvSpv, sizeof(kRfGemmCmConvSpv), 6, sizeof(GemmParams), "gemm_cm_conv");
    }
    gemmReducePipe_ = vk_.createPipe(kRfGemmReduceSpv, sizeof(kRfGemmReduceSpv), 5, sizeof(GemmReduceParams), "gemm_reduce");
    splitKPartials_ = vk_.createOwnedRaw(VkDeviceSize(splitKPartialFloats_) * sizeof(float));
}

GemmKernels::~GemmKernels() {
    for (auto& row : gemmPipe_)
        for (auto& pipe : row) vk_.destroyPipe(pipe);
    for (auto& pipe : gemmCmPipe_) vk_.destroyPipe(pipe);
    vk_.destroyPipe(gemmReducePipe_);
}

// Records g with the tile and K split whose estimated time is least, among those
// that give every SM at least ~2 workgroups to switch between (few resident
// workgroups leave the SM waiting on memory: an unsplit 2308x384x1536 runs at half
// the rate of the same GEMM split in two). The estimate is the busiest SM's whole
// workgroups at the tile's rate, a launch, and for a split the reduction's traffic;
// the rates and costs were timed on an RTX 5080 (PORTING_NOTES §10).
void GemmKernels::record(const Gemm& g) {
    const bool kOk = (g.K & 3u) == 0u || (g.layout == GemmB::Conv && g.lda >= ((g.K + 3u) & ~3u));
    if (!kOk || ((g.lda | g.aOff) & 3u) || (g.layout != GemmB::Conv && ((g.ldb | g.bOff) & 3u)) ||
        (g.layout == GemmB::KN && (g.N & 3u)))
        throw std::runtime_error("rfdetr::GemmKernels: an operand is not float4-aligned");

    // 128x64: 8x8 per invocation, 32 k per tile, no register prefetch (the most FMAs
    // per shared read); 64x64: 4x4, 16 k, prefetch (small footprint, many per SM).
    struct TileCfg { uint32_t bm, bn, bk; float fmaPerNs; };
    static constexpr TileCfg kTiles[2] = {{128u, 64u, 32u, 215.f}, {64u, 64u, 16u, 170.f}};
    const float sms = float(vk_.smCount());
    // GEMMs with an fp16 copy of their weight (B of a linear layer, A of a conv) go to
    // gemm_cm.comp's tiles when the device has tensor cores: 64x64, or 64x32 for
    // convolutions where asked. Those workgroups are short and want ~3 per SM to hide
    // their loads (timed per shape on an RTX 5080, PORTING_NOTES §11): the smallest
    // split that gets there.
    const bool cm = tensorCores_ && (g.layout == GemmB::NK ? g.b16 != VK_NULL_HANDLE : g.a16 != VK_NULL_HANDLE);
    const uint32_t cmN = g.layout == GemmB::NK ? 64u : cmConvN_;
    int tile = 0;
    uint32_t splits = 1, chunk = g.K;
    if (cm) {
        for (uint32_t s : {1u, 2u, 4u, 8u}) {
            const uint32_t c = divCeil(divCeil(g.K, s), 32u) * 32u;
            const uint32_t n = divCeil(g.K, c);
            if (n != s || (n > 1 && uint64_t(n) * g.M * g.N > splitKPartialFloats_)) continue;
            splits = n;
            chunk = c;
            if (float(divCeil(g.M, 64u) * divCeil(g.N, cmN) * n) >= 3.f * sms) break;
        }
    } else {
        float best = std::numeric_limits<float>::max(), mostGroups = 0.f;
        bool enough = false;// some candidate reaches the workgroup floor
        for (int t = 0; t < 2; ++t) {
            const TileCfg& tc = kTiles[t];
            for (uint32_t s : {1u, 2u, 4u, 8u}) {
                const uint32_t c = divCeil(divCeil(g.K, s), tc.bk) * tc.bk;// k per split, whole k-tiles
                const uint32_t n = divCeil(g.K, c);
                if (n != s || (n > 1 && uint64_t(n) * g.M * g.N > splitKPartialFloats_)) continue;
                const float groups = float(divCeil(g.M, tc.bm) * divCeil(g.N, tc.bn) * n);
                float ns = std::ceil(groups / sms) * float(tc.bm * tc.bn) * float(c + 64u) / tc.fmaPerNs + 1000.f;
                if (n > 1) ns += 1000.f + float(n + 1) * float(g.M) * float(g.N) * 4.f / 1.5f;// ~1.5 B/ns
                const bool ok = groups >= 1.7f * sms;
                // Past the floor the estimate decides; below it (tiny GEMMs) the most workgroups.
                if (ok ? (!enough || ns < best) : (!enough && groups > mostGroups)) {
                    best = ok ? ns : best;
                    mostGroups = groups;
                    enough = enough || ok;
                    tile = t;
                    splits = n;
                    chunk = c;
                }
            }
        }
    }
    const uint32_t epi = (g.bias ? (g.biasPerRow ? kGemmBiasRow : kGemmBias) : 0u) | (g.res ? kGemmRes : 0u) |
                         (g.gamma ? kGemmGamma : 0u) | (g.act << 8u);
    const VkBuffer none = vk_.dummy();
    const VkBuffer bias = g.bias ? g.bias : none, res = g.res ? g.res : none, gamma = g.gamma ? g.gamma : none;
    GemmParams gp{g.M, g.N, g.K, chunk,
                  g.lda, g.ldb, g.ldc, g.ldr,
                  g.aOff, g.bOff, g.cOff, g.rOff,
                  g.biasOff, splits > 1 ? kGemmPartial : epi, 0u, 0u,
                  g.inH, g.inW, g.outW, g.kh,
                  g.kw, g.stride, g.pad, 0u};
    const uint32_t bm = cm ? 64u : kTiles[tile].bm, bn = cm ? cmN : kTiles[tile].bn;
    const VkPipe& pipe = cm ? gemmCmPipe_[int(g.layout)] : gemmPipe_[int(g.layout)][tile];
    // The tensor-core GEMM reads the fp16 copy of the weight operand.
    const VkBuffer opA = cm && g.layout != GemmB::NK ? g.a16 : g.a;
    const VkBuffer opB = cm && g.layout == GemmB::NK ? g.b16 : g.b;
    vk_.dispatch(pipe, {opA, opB, bias, splits > 1 ? splitKPartials_.buffer : g.y, res, gamma},
                 &gp, sizeof(gp), divCeil(g.N, bn), divCeil(g.M, bm), splits);
    if (splits > 1) {
        GemmReduceParams rp{g.M, g.N, splits, epi, g.ldc, g.ldr, g.cOff, g.rOff, g.biasOff, 0u, 0u, 0u};
        vk_.dispatch(gemmReducePipe_, {splitKPartials_.buffer, bias, g.y, res, gamma}, &rp, sizeof(rp),
                     divCeil(g.M * g.N, 256u), 1, 1);
    }
}

}// namespace rfdetr
