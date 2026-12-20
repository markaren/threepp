// SpraySolver — the device-side pool of thrown water behind ParticleField::Spray.
//
// One SpraySolver is one field's spray: the ring its parcels live in, the map of where the sea breaks, the light
// grid, and the order they are drawn in. All of it is plain buffers reached by device address, but for the sea's
// textures and the environment map, which one small descriptor set a frame in flight names. SprayPipelines is the
// part that does not depend on a field.
//
// A frame is `plan()` (host: the sources' parcels counted, the globals block, all by value) and `record()` (device:
// shaders/spray_*.comp, in the order shaders/spray_common.glsl lists). It runs after the water's deform pass, whose
// cascades it reads, and before anything that draws the field.

#ifndef THREEPP_VULKAN_SPRAYSOLVER_HPP
#define THREEPP_VULKAN_SPRAYSOLVER_HPP

#include "VulkanImplCommon.hpp"
#include "VulkanResources.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {
    class ParticleField;
}

namespace threepp::vulkan {

    class VulkanContext;

    inline constexpr std::uint32_t kSprayMaxSources = 512;// one vkCmdUpdateBuffer (64 KB) holds them
    inline constexpr std::uint32_t kSprayMaxHulls   = 8;
    inline constexpr std::uint32_t kSprayMaxPanels  = 16;
    inline constexpr std::uint32_t kSprayMaxLamps   = 16;

    // Mirrors `SprayPc` in shaders/spray_common.glsl.
    struct SprayPc {
        std::uint64_t globals;
        std::uint32_t mode, shift, flip, n;
    };
    static_assert(sizeof(SprayPc) == 24, "SprayPc layout drift");

    // Mirrors `SpraySource` in shaders/spray_globals.glsl.
    struct SprayGpuSource {
        float a0[4], a1[4], b0[4], b1[4], va[4], vb[4], jets[4];
    };
    static_assert(sizeof(SprayGpuSource) == 112 && sizeof(SprayGpuSource) * kSprayMaxSources <= 65536,
                  "SprayGpuSource layout drift");

    // Mirrors `SprayPanel` there. The panels lie in the sources' buffer, after the last source there can be.
    struct SprayGpuPanel {
        float centre[4], u[4], v[4], velocity[4];
    };
    static_assert(sizeof(SprayGpuPanel) == 64, "SprayGpuPanel layout drift");
    static_assert(sizeof(SprayGpuSource) * kSprayMaxSources == 512 * 112, "spray_globals.glsl's kSprayPanelsAt");

    // Mirrors `SprayLamp` there. The lamps lie after the last panel there can be.
    struct SprayGpuLamp {
        float at[4], colour[4], toward[4], cone[4];
    };
    static_assert(sizeof(SprayGpuLamp) == 64, "SprayGpuLamp layout drift");

    // Mirrors `SprayGlobals` in shaders/spray_globals.glsl, field for field.
    struct SprayGpuGlobals {
        float         clock[4];
        std::uint32_t pool[4];
        float         wind[4], air[4], drops[4], puff[4], life[4], gridLo[4], gridWas[4];
        std::uint32_t gridN[4];
        float         eye[4], fwd[4], sun[4], crest[4], window[4], seaAt[4], sea0[4], sea1[4], sea2[4];
        std::uint32_t sea3[4];
        float         hull[3 * kSprayMaxHulls][4];
        float         envRow[3][4];
        float         sky[2][4];// the device's own: the update stops before it
        std::uint64_t state, sources, weights, density, sigma, light, keysA, keysB, hist, ring, fieldPos, fieldPrev, attrs,
                lampGrid, lampLight, shoreSea;
        float shore[4], shoreMore[4];
    };
    static_assert(offsetof(SprayGpuGlobals, hull) == 320 && offsetof(SprayGpuGlobals, sky) == 320 + 16 * 24 + 48 &&
                          offsetof(SprayGpuGlobals, state) == 784,
                  "SprayGpuGlobals layout drift");

    // What the renderer knows of the ocean a spray is thrown from: its cascades' images, as the whitecaps read them.
    struct SpraySea {
        bool        on = false;
        VkImageView view[6]{};// height, displacement, gradient of cascade 0, then of cascade 1
        VkSampler   sampler[2]{};
        float       tile[2]{1.f, 1.f}, boundKm[2]{0.f, 0.f};
        float       at[3]{0.f, 0.f, 0.f};
        float       waveScale = 1.f, sharpness = 0.f, foldLevel = 0.f, foldJ = 0.45f, foldInvRamp = 5.f;
        float       peakSpeed = 8.f, highest = 6.f, wind[3]{0.f, 0.f, 0.f};
        std::uint32_t mask = 0, hulls = 0;
        float       hull[3 * kSprayMaxHulls][4]{};
        std::uint64_t shore = 0;// WakeFieldPipeline::State::shoreDepthAddress()
    };

    // The view the parcels are ordered for, the sun and the environment map, this frame.
    struct SprayView {
        float       eye[3]{0.f, 0.f, 0.f}, forward[3]{0.f, 0.f, -1.f}, sun[3]{0.f, 1.f, 0.f};
        float       pixelsPerRadian = 1000.f;
        float       worldToEnv[9]{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};// rows
        float       envIntensity = 0.f;
        VkImageView env        = VK_NULL_HANDLE;
        VkSampler   envSampler = VK_NULL_HANDLE;
        std::uint32_t envMips  = 1;
        double      now = 0.0;// the frame clock (s)
    };

    struct SprayPlan {
        bool                        reset = false;
        std::uint32_t               frame = 0;// the frame in flight, whose descriptor set it binds
        std::uint32_t               crests = 0;// candidates at most; 0: no sea, or none asked for
        std::uint32_t               shore = 0; // ... of each of the shore's windows
        std::vector<SprayGpuSource> sources;
        std::vector<SprayGpuPanel>  panels;
        std::vector<SprayGpuLamp>   lamps;// light()
        float                       phase = 0.35f;// the field's BillboardRepr::litPhaseG
        SprayGpuGlobals             globals{};
    };

    class SprayPipelines {

    public:
        explicit SprayPipelines(VulkanContext& ctx);
        ~SprayPipelines();
        SprayPipelines(const SprayPipelines&)            = delete;
        SprayPipelines& operator=(const SprayPipelines&) = delete;

        [[nodiscard]] bool ok() const;

        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout      layout    = VK_NULL_HANDLE;
        VkPipeline breaks = VK_NULL_HANDLE, spawn = VK_NULL_HANDLE, update = VK_NULL_HANDLE, light = VK_NULL_HANDLE,
                   hist = VK_NULL_HANDLE, scan = VK_NULL_HANDLE, scatter = VK_NULL_HANDLE, publish = VK_NULL_HANDLE;

    private:
        VulkanContext& ctx_;
    };

    class SpraySolver {

    public:
        // Null when the buffers could not be made.
        static std::unique_ptr<SpraySolver> create(VulkanContext& ctx, const SprayPipelines& pipes, std::uint32_t capacity,
                                                   const std::uint32_t grid[3]);
        ~SpraySolver();
        SpraySolver(const SpraySolver&)            = delete;
        SpraySolver& operator=(const SpraySolver&) = delete;

        // Once a frame, in its post-fence window: what the frame throws.
        SprayPlan plan(const ParticleField& field, const SprayView& view, const SpraySea& sea, std::uint64_t fieldPos,
                       std::uint64_t fieldPrev, std::uint32_t frame);
        // Right before record(), when the frame's lights are known: the point and spot lights that reach the spray, the
        // strongest at its grid first (`lamps` in world coordinates; cone.z is filled in here). None: none of it runs.
        void light(SprayPlan& plan, const std::vector<SprayGpuLamp>& lamps);
        // Right before record(): the images this frame reads, as they are by then (an environment map or a sea that came
        // with this very frame is made after the plan, in the place of one that is gone). Writes that frame's
        // descriptor set.
        void bind(const SprayPlan& plan, const SprayView& view, const SpraySea& sea);
        void record(VkCommandBuffer cb, const SprayPipelines& pipes, const SprayPlan& plan);

        [[nodiscard]] VkDeviceAddress attributes() const { return attrs_.address; }
        [[nodiscard]] VkDeviceAddress globals() const { return globals_.address; }
        // Seconds between the last two frames planned: what the field's positions and previous positions are apart.
        [[nodiscard]] float frameDt() const { return dt_; }
        // Parcels alive in the last frame that came back (two frames ago).
        [[nodiscard]] std::uint32_t alive() const { return alive_; }

    private:
        explicit SpraySolver(VulkanContext& ctx): ctx_(ctx) {}

        VulkanContext& ctx_;
        std::uint32_t  capacity_ = 0, grid_[3]{0, 0, 0};
        Buffer globals_, sources_, state_, weights_, density_, sigma_, light_, keys_[2], hist_, ring_, attrs_, readback_;
        Buffer lampGrid_, lampLight_;// made with the first lamp
        std::uint32_t* readbackPtr_ = nullptr;

        VkDescriptorPool                              pool_ = VK_NULL_HANDLE;
        std::array<VkDescriptorSet, impl::kFramesInFlight>  sets_{};
        std::array<std::array<std::uint64_t, 7>, impl::kFramesInFlight> setSerials_{};// the views each set names

        double        last_   = -1.0;
        double        start_  = 0.0;
        float         dt_     = 1.f / 60.f;
        std::uint64_t resets_ = 0;
        std::uint32_t serial_ = 0, alive_ = 0;
        bool          started_ = false, held_ = false;
        float         gridLo_[3]{0.f, 0.f, 0.f}, focus_[3]{0.f, 0.f, 0.f};
        bool          focused_ = false;
        std::vector<float> owed_;// the fraction of a parcel each source is owed
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_SPRAYSOLVER_HPP
