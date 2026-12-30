#include "VulkanCoreImpl.hpp"
#include "threepp/renderers/common/CloudNoise.hpp"
#include "threepp/renderers/common/OceanFoamTile.hpp"
#include "VulkanCpuPhaseProf.hpp"

#include "threepp/math/Rng.hpp"

namespace threepp {

void VulkanRenderer::Impl::ensureParticleWhiteTexture() {
            if (particleWhiteTex_.view != VK_NULL_HANDLE) return;
            const uint8_t white[4] = {255, 255, 255, 255};
            particleWhiteTex_ = createSampledImage2D(
                    1, 1, VK_FORMAT_R8G8B8A8_UNORM, white, sizeof(white),
                    VK_FILTER_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    "particleWhiteDefault");
        }

void VulkanRenderer::Impl::destroyParticleGeomRec(ParticleGeomRec& rec) {
            auto destroy = [&](Buffer& b) {
                if (b.handle != VK_NULL_HANDLE) destroyBuffer(ctx->allocator(), b);
            };
            for (auto& a : rec.anim) {
                destroy(a.position);
                destroy(a.normal);
                destroy(a.color);
            }
            destroy(rec.uv);
            destroy(rec.index);
        }

void VulkanRenderer::Impl::createDefaultEnvImage() {
            const float pixels[4] = {0.f, 0.f, 0.f, 1.f};
            envImage = createSampledImage2D(
                    1, 1, VK_FORMAT_R32G32B32A32_SFLOAT,
                    pixels, sizeof(pixels),
                    VK_FILTER_NEAREST,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    "envImage(default 1x1 black)");
            envIsDefault = true;
            envIsBgColor = false;
            envTextureIdUploaded = 0xFFFFFFFFu;
        }

// Shared boilerplate for the material policy samplers: linear/trilinear,
// aniso as requested (1 = isotropic), REPEAT or CLAMP_TO_EDGE wrap.
static VkSampler createMaterialSamplerWithAniso(VkDevice device, float aniso,
                                                VkSamplerAddressMode addr = VK_SAMPLER_ADDRESS_MODE_REPEAT) {
            VkSamplerCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter = VK_FILTER_LINEAR;
            sci.minFilter = VK_FILTER_LINEAR;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            sci.addressModeU = addr;
            sci.addressModeV = addr;
            sci.addressModeW = addr;
            sci.anisotropyEnable = aniso > 1.0f ? VK_TRUE : VK_FALSE;
            sci.maxAnisotropy = std::max(aniso, 1.0f);
            sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
            sci.unnormalizedCoordinates = VK_FALSE;
            sci.compareEnable = VK_FALSE;
            sci.minLod = 0.0f;
            sci.maxLod = VK_LOD_CLAMP_NONE;
            VkSampler out = VK_NULL_HANDLE;
            check(vkCreateSampler(device, &sci, nullptr, &out),
                  "vkCreateSampler(material)");
            return out;
        }

void VulkanRenderer::Impl::createTextureSampler() {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx->physicalDevice(), &props);
            const float maxAniso = std::min(16.0f, props.limits.maxSamplerAnisotropy);
            // The material-sampler set (see the member comment): the 16×
            // pair AUTO always hands out, and the isotropic pair that only a
            // forced setTextureAnisotropy(1) reaches — each in a REPEAT and a
            // CLAMP_TO_EDGE flavour.
            textureSampler_    = createMaterialSamplerWithAniso(ctx->device(), maxAniso);
            textureSamplerIso_ = createMaterialSamplerWithAniso(ctx->device(), 1.0f);
            textureSamplerClamp_    = createMaterialSamplerWithAniso(ctx->device(), maxAniso,
                                                                     VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
            textureSamplerIsoClamp_ = createMaterialSamplerWithAniso(ctx->device(), 1.0f,
                                                                     VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
            // THREEPP_VK_ANISO=<n>: startup override (same semantics as
            // setTextureAnisotropy — 0 = auto policy, 1..16 forces a level).
            if (const auto a = vulkan::env::number("THREEPP_VK_ANISO")) {
                textureAnisoOverride_ = std::clamp(static_cast<float>(*a), 0.0f, maxAniso);
            }
        }

VkSampler VulkanRenderer::Impl::materialSampler(bool clampUV) {
            // AUTO policy: 16x anisotropic, jittered or not. An earlier policy
            // dropped to isotropic under a jittered raster (TAA/DLSS/FSR) on
            // the theory that aniso re-sharpened grazing-angle content into
            // temporal shimmer — later triage attributed that shimmer to other
            // sources, and the isotropic fallback just mip-blurred every
            // ground/facade texture at distance for no stability gain.
            // setTextureAnisotropy / THREEPP_VK_ANISO remain as explicit
            // overrides (1 forces the old isotropic behaviour).
            const float want = (textureAnisoOverride_ >= 1.0f)
                                       ? textureAnisoOverride_
                                       : 16.0f;
            if (want <= 1.0f) return clampUV ? textureSamplerIsoClamp_ : textureSamplerIso_;
            if (want >= 16.0f) return clampUV ? textureSamplerClamp_ : textureSampler_;
            if (textureSamplerCustom_ != VK_NULL_HANDLE && textureSamplerCustomAniso_ == want)
                return clampUV ? textureSamplerCustomClamp_ : textureSamplerCustom_;
            // Forced intermediate level: build the wrap pair lazily; PARK the
            // previous customs (in-flight frames / bound sets may still
            // reference them — samplers are tiny, teardown reclaims them).
            if (textureSamplerCustom_ != VK_NULL_HANDLE)
                parkedSamplers_.push_back(textureSamplerCustom_);
            if (textureSamplerCustomClamp_ != VK_NULL_HANDLE)
                parkedSamplers_.push_back(textureSamplerCustomClamp_);
            textureSamplerCustom_ = createMaterialSamplerWithAniso(ctx->device(), want);
            textureSamplerCustomClamp_ = createMaterialSamplerWithAniso(
                    ctx->device(), want, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
            textureSamplerCustomAniso_ = want;
            return clampUV ? textureSamplerCustomClamp_ : textureSamplerCustom_;
        }

void VulkanRenderer::Impl::setTextureAnisotropy(float aniso) {
            const float clamped = aniso <= 0.f ? 0.f : std::clamp(aniso, 1.0f, 16.0f);
            if (clamped == textureAnisoOverride_) return;
            textureAnisoOverride_ = clamped;
            markMaterialTextureSetsDirty();
        }

void VulkanRenderer::Impl::createDefaultMaterialTexture() {
            const uint8_t white[4] = {255, 255, 255, 255};
            Image2D tex = createSampledImage2D(
                    1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                    white, sizeof(white),
                    VK_FILTER_NEAREST,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    "materialTexture[0] (default white)");
            // The Image2D's own sampler is unused (we share textureSampler_),
            // but kept alive so destroyImage2D's clean-up still works.
            materialTextures.push_back(tex);
        }

int32_t VulkanRenderer::Impl::ensureMaterialTexture(const std::shared_ptr<Texture>& texSp, bool uv2Ok) {
            if (!texSp) return -1;
            const Texture* tex = texSp.get();
            if (auto it = textureCache.find(tex); it != textureCache.end()) {
                // ADDRESS-RECYCLING guard: the key is a raw Texture*, so a
                // brand-new Texture allocated at a dead one's address hits the
                // dead entry. The fingerprint's held shared_ptrs prevent this
                // for its map slots, but not for textures that died after the
                // last prune. Only a LIVE original returns its cached slot;
                // a stale hit retires the entry (deferred reclaim — see
                // retiredTextureSlots_) and falls through to a fresh upload.
                if (auto sp = it->second.ref.lock(); sp && sp.get() == tex) {
                    return static_cast<int32_t>(it->second.slot);
                }
                retiredTextureSlots_.push_back(it->second.slot);
                textureCache.erase(it);
            }
            if (tex->channel != 0 && !(uv2Ok && tex->channel == 1)) {
                // The G-buffer carries a second UV set ("uv2") for the aoMap
                // only; any other map's Texture.channel (glTF TEXCOORD_1) is
                // not honoured here.
                THREEPP_LOG_ONCE(vulkan::kLogTexture, Warn) << "a material map has Texture.channel = " << tex->channel
                                                            << "; the Vulkan renderer samples every map but the aoMap "
                                                               "with UV set 0";
            }
            if (freeTextureSlots.empty() && materialTextures.size() >= kMaxMaterialTextures) {
                ++tlasStats_.textureSlotFallbacks;
                THREEPP_LOG_ONCE(vulkan::kLogTexture, Warn) << "all " << kMaxMaterialTextures
                                                            << " material texture slots are in use; further maps are not bound";
                return -1;
            }
            Image2D out{};
            if (auto pit = preparingTextures_.find(tex); pit != preparingTextures_.end()) {
                // Its CPU half ran on a worker for a hidden admission: take it
                // (waiting for it if it has not finished: never encode twice),
                // unless the texture was edited since.
                THREEPP_CPUPROF_NAMED(texWait, "scene.T1_texPreparedWait");
                PreparedMaterialImage prepared = pit->second.job.get();
                texWait.stop();
                const bool current = pit->second.given == TextureGiven::of(*tex);
                preparingTextures_.erase(pit);
                THREEPP_CPUPROF("scene.T2_texCreate");
                out = current ? createPreparedImage(prepared) : buildMaterialImage2D(tex);
            } else {
                THREEPP_CPUPROF("scene.T3_texBuildInline");
                out = buildMaterialImage2D(tex);
            }
            if (!out.view) return -1;
            // Clamp-to-edge on BOTH axes selects the clamp policy sampler for
            // this slot (edge-inclusive atlases: terrain splats, UI sheets).
            // Mixed / mirrored wraps keep the REPEAT policy sampler.
            const uint8_t clampUV = (tex->wrapS == TextureWrapping::ClampToEdge &&
                                     tex->wrapT == TextureWrapping::ClampToEdge)
                                            ? 1u
                                            : 0u;
            uint32_t slot;
            if (!freeTextureSlots.empty()) {
                slot = freeTextureSlots.back();
                freeTextureSlots.pop_back();
                materialTextures[slot] = out;
            } else {
                slot = static_cast<uint32_t>(materialTextures.size());
                materialTextures.push_back(out);
            }
            if (materialTexClampUV_.size() <= slot) materialTexClampUV_.resize(slot + 1, 0u);
            materialTexClampUV_[slot] = clampUV;
            textureCache.emplace(tex, CachedTexture{std::weak_ptr<Texture>(texSp), slot, tex->version()});
            // Published here, for whichever path asked: the descriptor sets
            // still hold the white default (or a freed view) at this slot, and
            // a material-values update rewrites none of its own.
            markMaterialTextureSetsDirty();
            return static_cast<int32_t>(slot);
        }

void VulkanRenderer::Impl::refreshDirtyMaterialTextures() {
            repaintedMaps_.clear();
            const uint64_t edits = Texture::edits();
            if (edits == textureEditsSeen_) return;// each was cached at the version it had
            bool any = false;
            for (auto& kv : textureCache) {
                const auto sp = kv.second.ref.lock();
                if (sp && sp->version() != kv.second.version) { any = true; break; }
            }
            if (!any) {
                textureEditsSeen_ = edits;
                return;
            }
            // No device drain: prior in-flight frames may still sample the OLD
            // images, so we RETIRE them (they stay alive until their referencing
            // frames provably complete — VulkanRetireQueue.hpp) and swap the
            // freshly-built image into the same bindless slot. Was a
            // vkDeviceWaitIdle stall on every live DataTexture edit.
            // The uploads go in one batch submitted without a host wait (each on its
            // own was a submit and a queue wait): the frame recorded next is submitted
            // after it on the same queue, as the slot path's uploads are.
            const bool ownBatch = !oneShotBatch_;
            if (ownBatch) beginOneShotBatch();
            const OneShotBatchScope batch(*this);
            for (auto& kv : textureCache) {
                const auto sp = kv.second.ref.lock();
                if (!sp || sp->version() == kv.second.version) continue;
                if (kv.second.slot >= materialTextures.size()) continue;
                // An edited texture is a live one (a DataTexture redrawn as a scene runs)
                // and will most likely be edited again: upload it as RGBA8, mipmapped on
                // the GPU, rather than through the load-time BC7 transcode, which builds
                // and encodes every level on the CPU (milliseconds for each 256x512 map,
                // paid on every edit) to save VRAM a texture that changes cannot keep.
                Image2D rebuilt = createPreparedImage(prepareMaterialImage(kv.first, /*bc7Ok=*/false));
                if (!rebuilt.view) continue;// keep the old image on failure
                retire(std::move(materialTextures[kv.second.slot]));
                materialTextures[kv.second.slot] = rebuilt;// same slot index, new view
                repaintedMaps_.push_back(kv.first);
                if (materialTexClampUV_.size() <= kv.second.slot)
                    materialTexClampUV_.resize(kv.second.slot + 1, 0u);
                materialTexClampUV_[kv.second.slot] =
                        (sp->wrapS == TextureWrapping::ClampToEdge &&
                         sp->wrapT == TextureWrapping::ClampToEdge)
                                ? 1u
                                : 0u;
                kv.second.version = sp->version();
            }
            if (ownBatch) flushOneShotBatchAsync();
            // The bindless material array is referenced by the deferred-compute
            // set (binding 11) and the gbuffer raster set (binding 3). Neither
            // can be rewritten in place while in flight (no update-after-bind on
            // this device), so DEFER both: mark all FIF deferred sets dirty (the
            // frame-begin path rewrites only the current, fence-idle slot), and
            // invalidate the per-frame raster-set validity so binding 3 re-writes
            // on each slot's next uploadRasterCameraUbo. Both are already
            // per-frame-lazy, so the new views land the frame each slot renders.
            deferredDescDirty_.fill(true);
            // Every view — the flag guards per-view raster sets, and a
            // secondary skipped here keeps sampling the retired images.
            for (auto& v : views_) { v->rasterMatTexValid_.fill(0); v->shadowMatTexValid_.fill(0); }
        }

std::vector<uint8_t> VulkanRenderer::Impl::generateBlueNoiseTile_() {
            constexpr int N = 64;
            constexpr int M = N * N;
            constexpr float kSigma = 1.5f;
            constexpr int kRadius = 4;
            constexpr int kKernelSide = 2 * kRadius + 1;

            auto wrap = [](int v, int n) { return ((v % n) + n) % n; };

            // Precomputed Gaussian kernel for void/cluster filter.
            std::array<float, kKernelSide * kKernelSide> kernel{};
            for (int dy = -kRadius; dy <= kRadius; ++dy) {
                for (int dx = -kRadius; dx <= kRadius; ++dx) {
                    const int ki = (dy + kRadius) * kKernelSide + (dx + kRadius);
                    kernel[ki] = std::exp(-(dx * dx + dy * dy) /
                                          (2.0f * kSigma * kSigma));
                }
            }

            std::vector<uint8_t> binary(M, 0u);// 0 / 1 instead of bool for vec speed
            std::vector<float>   density(M, 0.0f);

            // Toggle a cell and incrementally update the density field over
            // the Gaussian kernel footprint (toroidal wrap for tileable noise).
            auto toggle = [&](int idx, bool toOn) {
                binary[idx] = toOn ? 1u : 0u;
                const int x = idx % N;
                const int y = idx / N;
                const float sign = toOn ? +1.0f : -1.0f;
                for (int dy = -kRadius; dy <= kRadius; ++dy) {
                    const int yy = wrap(y + dy, N);
                    for (int dx = -kRadius; dx <= kRadius; ++dx) {
                        const int xx = wrap(x + dx, N);
                        const int ki = (dy + kRadius) * kKernelSide + (dx + kRadius);
                        density[yy * N + xx] += sign * kernel[ki];
                    }
                }
            };

            // Find the tightest cluster: the "1" pixel with max density.
            auto findTightest = [&]() {
                int best = -1;
                float bestD = -1.0f;
                for (int i = 0; i < M; ++i) {
                    if (binary[i] && density[i] > bestD) {
                        bestD = density[i];
                        best = i;
                    }
                }
                return best;
            };
            // Find the largest void: the "0" pixel with min density.
            auto findLargestVoid = [&]() {
                int best = -1;
                float bestD = std::numeric_limits<float>::infinity();
                for (int i = 0; i < M; ++i) {
                    if (!binary[i] && density[i] < bestD) {
                        bestD = density[i];
                        best = i;
                    }
                }
                return best;
            };

            // Initial random pattern (~10% set). Deterministic seed for
            // reproducible tiles.
            constexpr int kInitOnes = M / 10;
            {
                math::Rng rng(0x12345678u);
                int placed = 0;
                while (placed < kInitOnes) {
                    const int idx = rng.nextInt(0, M - 1);
                    if (!binary[idx]) {
                        toggle(idx, true);
                        ++placed;
                    }
                }
            }

            // Phase 1: stabilize via swap (tightest → void). Up to 200 iters;
            // typically converges in <100 for 64×64.
            for (int iter = 0; iter < 200; ++iter) {
                const int tight = findTightest();
                const int voidIdx = findLargestVoid();
                if (tight < 0 || voidIdx < 0 || tight == voidIdx) break;
                toggle(tight, false);
                toggle(voidIdx, true);
            }

            // Snapshot the stabilized prototype for phases 2 + 3.
            const std::vector<uint8_t> proto    = binary;
            const std::vector<float>   protoDen = density;

            std::vector<int> rank(M, 0);

            // Phase 2: rank prototype "ones" by progressive removal of the
            // tightest cluster. Lowest rank = first removed = most isolated.
            for (int r = kInitOnes - 1; r >= 0; --r) {
                const int tight = findTightest();
                if (tight < 0) break;
                rank[tight] = r;
                toggle(tight, false);
            }

            // Restore the prototype for phase 3.
            binary = proto;
            density = protoDen;

            // Phase 3: rank prototype "zeros" by progressive addition into the
            // largest void. Higher rank = added later = more clustered.
            for (int r = kInitOnes; r < M; ++r) {
                const int voidIdx = findLargestVoid();
                if (voidIdx < 0) break;
                rank[voidIdx] = r;
                toggle(voidIdx, true);
            }

            // Map rank ∈ [0, M-1] → uint8 ∈ [0, 255].
            std::vector<uint8_t> tile(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) {
                tile[i] = static_cast<uint8_t>((rank[i] * 255) / (M - 1));
            }
            return tile;
        }

void VulkanRenderer::Impl::createBlueNoiseImage_() {
            const auto tile = generateBlueNoiseTile_();
            blueNoiseImage = createSampledImage2D(
                    /*w*/ 64u, /*h*/ 64u,
                    VK_FORMAT_R8_UNORM,
                    tile.data(), tile.size(),
                    VK_FILTER_NEAREST,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    "blueNoiseImage (64x64 void-and-cluster tile)");
        }

Image2D VulkanRenderer::Impl::createSampledVolume(uint32_t size, VkFormat format,
                                                 const std::vector<std::vector<std::uint8_t>>& levels,
                                                 const char* debugName) {
            const auto mips = static_cast<uint32_t>(levels.size());
            Image2D out{};
            out.width     = size;
            out.height    = size;
            out.format    = format;
            out.mipLevels = mips;

            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_3D;
            ici.format        = format;
            ici.extent        = {size, size, size};
            ici.mipLevels     = mips;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx->allocator(), &ici, &aci, &out.image, &out.alloc, nullptr), "vmaCreateImage(volume)");

            VkDeviceSize total = 0;
            for (const auto& l : levels) total += static_cast<VkDeviceSize>(l.size());
            Buffer staging = createBuffer(ctx->allocator(), ctx->device(), total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                          VMA_MEMORY_USAGE_AUTO,
                                          VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                                  VMA_ALLOCATION_CREATE_MAPPED_BIT);
            void* mapped = nullptr;
            check(vmaMapMemory(ctx->allocator(), staging.alloc, &mapped), "vmaMapMemory(volume staging)");
            std::vector<VkBufferImageCopy> regions(mips);
            VkDeviceSize offset = 0;
            for (uint32_t i = 0; i < mips; ++i) {
                std::memcpy(static_cast<std::uint8_t*>(mapped) + offset, levels[i].data(), levels[i].size());
                const uint32_t n = std::max(1u, size >> i);
                regions[i].bufferOffset                = offset;
                regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                regions[i].imageSubresource.mipLevel   = i;
                regions[i].imageSubresource.layerCount = 1;
                regions[i].imageExtent                 = {n, n, n};
                offset += static_cast<VkDeviceSize>(levels[i].size());
            }
            flushHostWrites(ctx->allocator(), staging.alloc, 0, total);
            vmaUnmapMemory(ctx->allocator(), staging.alloc);

            VkCommandBuffer cb = beginOneShot();
            VkImageMemoryBarrier b{};
            b.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image               = out.image;
            b.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
            b.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                                 nullptr, 1, &b);
            vkCmdCopyBufferToImage(cb, staging.handle, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mips, regions.data());
            b.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                                 nullptr, 1, &b);
            endAndSubmitOneShot(cb);
            destroyBufferMaybeBatched(staging);

            VkImageViewCreateInfo vci{};
            vci.sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image            = out.image;
            vci.viewType         = VK_IMAGE_VIEW_TYPE_3D;
            vci.format           = format;
            vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
            check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view), "vulkan::createImageView(volume)");

            VkSamplerCreateInfo sci{};
            sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter    = VK_FILTER_LINEAR;
            sci.minFilter    = VK_FILTER_LINEAR;
            sci.mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sci.maxLod       = static_cast<float>(mips);
            check(vkCreateSampler(ctx->device(), &sci, nullptr, &out.sampler), "vkCreateSampler(volume)");
            if (debugName) {
                ctx->setObjectName(out.image, debugName);
                ctx->setObjectName(out.view, debugName);
            }
            return out;
        }

void VulkanRenderer::Impl::ensureCloudNoise() {
            if (cloudShapeNoise_.view != VK_NULL_HANDLE) return;
            const CloudNoise noise = CloudNoise::bake();
            cloudShapeNoise_  = createSampledVolume(CloudNoise::kSize, VK_FORMAT_R16G16_SFLOAT, noise.shape,
                                                    "cloudShapeNoise (128^3 rg16f value noise, mipped)");
            cloudDetailNoise_ = createSampledVolume(CloudNoise::kSize, VK_FORMAT_R8_UNORM, noise.detail,
                                                    "cloudDetailNoise (128^3 r8 Worley noise, mipped)");
            deferredDescDirty_.fill(true);
        }

std::vector<unsigned char> VulkanRenderer::Impl::generateFoamDetailTile_(int res) {
            auto hashf = [](int x, int y) {
                uint32_t h = static_cast<uint32_t>(x) * 374761393u +
                             static_cast<uint32_t>(y) * 668265263u;
                h = (h ^ (h >> 13)) * 1274126177u;
                h ^= h >> 16;
                return static_cast<float>(h) * (1.0f / 4294967296.0f);
            };
            // Tileable value noise: `cells` lattice points per tile edge,
            // wrapped; `seed` decorrelates octaves sharing a frequency.
            auto vnoiseT = [&](float u, float v, int cells, int seed) {
                const float x = u * static_cast<float>(cells);
                const float y = v * static_cast<float>(cells);
                const int xi = static_cast<int>(std::floor(x));
                const int yi = static_cast<int>(std::floor(y));
                float tx = x - static_cast<float>(xi);
                float ty = y - static_cast<float>(yi);
                tx = tx * tx * (3.f - 2.f * tx);
                ty = ty * ty * (3.f - 2.f * ty);
                auto at = [&](int ix, int iy) {
                    return hashf(((ix % cells) + cells) % cells + seed * 7919,
                                 ((iy % cells) + cells) % cells);
                };
                const float a = at(xi, yi), b = at(xi + 1, yi);
                const float c = at(xi, yi + 1), d = at(xi + 1, yi + 1);
                return a + (b - a) * tx + (c - a) * ty + (a - b - c + d) * tx * ty;
            };
            std::vector<unsigned char> px(static_cast<size_t>(res) * res * 2);
            for (int y = 0; y < res; ++y) {
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(res);
                for (int x = 0; x < res; ++x) {
                    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(res);
                    const float micro = 0.55f * vnoiseT(u, v, 26, 1) +
                                        0.30f * vnoiseT(u, v, 60, 2) +
                                        0.15f * vnoiseT(u, v, 132, 3);
                    const float nf = 0.62f * vnoiseT(u, v, 10, 4) +
                                     0.38f * vnoiseT(u, v, 23, 5);
                    const float lace = 1.f - std::fabs(nf - 0.5f) * 2.f;
                    const size_t i = (static_cast<size_t>(y) * res + x) * 2;
                    px[i + 0] = static_cast<unsigned char>(std::lround(std::clamp(micro, 0.f, 1.f) * 255.f));
                    px[i + 1] = static_cast<unsigned char>(std::lround(std::clamp(lace, 0.f, 1.f) * 255.f));
                }
            }
            return px;
        }

void VulkanRenderer::Impl::createFoamDetailImage_() {
            constexpr int kRes = 512;
            const auto tile = generateFoamDetailTile_(kRes);
            // LINEAR + size>1 → createSampledImage2D builds the full mip
            // chain (blit cascade) and a trilinear/aniso REPEAT sampler.
            foamDetailImage = createSampledImage2D(
                    /*w*/ kRes, /*h*/ kRes,
                    VK_FORMAT_R8G8_UNORM,
                    tile.data(), tile.size(),
                    VK_FILTER_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    "foamDetail (512x512 RG8 bubbles+lace, mipped)");
        }

void VulkanRenderer::Impl::createCrestFoamPattern_() {
            // LINEAR + size > 1: the full mip chain and a trilinear,
            // anisotropic REPEAT sampler, as the foam detail tile gets.
            crestFoamPatternImage = createSampledImage2D(
                    /*w*/ oceanfoam::kTileSize, /*h*/ oceanfoam::kTileSize,
                    VK_FORMAT_R8_UNORM,
                    oceanfoam::tile(), size_t{oceanfoam::kTileSize} * oceanfoam::kTileSize,
                    VK_FILTER_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    "crestFoamPattern (512x512 R8 sea-foam photograph, mipped)");
        }

void VulkanRenderer::Impl::createOceanFineDummy_() {
            const float zero = 0.0f;
            oceanFineHeightDummy = createSampledImage2D(
                    /*w*/ 1u, /*h*/ 1u,
                    VK_FORMAT_R32_SFLOAT,
                    &zero, sizeof(zero),
                    VK_FILTER_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    "oceanFineHeightDummy (1x1, binding 32 placeholder)");
            // Transition to GENERAL so the descriptor layout matches the
            // cascade-2 storage image's layout (also GENERAL after IFFT). One
            // declared layout simplifies the descriptor rewrite.
            {
                VkCommandBuffer cb = beginOneShot();
                VkImageMemoryBarrier imb{};
                imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                imb.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
                imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                imb.image = oceanFineHeightDummy.image;
                imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vkCmdPipelineBarrier(cb,
                        ctx->rtShaderStage(),
                        ctx->rtShaderStage(),
                        0, 0, nullptr, 0, nullptr, 1, &imb);
                endAndSubmitOneShot(cb);
            }
            oceanFineHeightView    = oceanFineHeightDummy.view;
            oceanFineHeightSampler = oceanFineHeightDummy.sampler;
            oceanMidMomentsView    = oceanFineHeightDummy.view;
            oceanMidMomentsSampler = oceanFineHeightDummy.sampler;
            oceanFineTileSize      = 0.0f;
        }

void VulkanRenderer::Impl::createOceanFoamDummy_() {
            const float zero = 0.0f;
            oceanFoamDummy = createSampledImage2D(
                    /*w*/ 1u, /*h*/ 1u,
                    VK_FORMAT_R32_SFLOAT,
                    &zero, sizeof(zero),
                    VK_FILTER_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    VK_SAMPLER_ADDRESS_MODE_REPEAT,
                    "oceanFoamDummy (1x1, binding 44 placeholder)");
            // Transition to GENERAL so the binding matches the foam image's
            // layout (compute leaves it in GENERAL; the deferred shade samples it there).
            {
                VkCommandBuffer cb = beginOneShot();
                VkImageMemoryBarrier imb{};
                imb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                imb.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                imb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
                imb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                imb.image = oceanFoamDummy.image;
                imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                vkCmdPipelineBarrier(cb,
                        ctx->rtShaderStage(),
                        ctx->rtShaderStage(),
                        0, 0, nullptr, 0, nullptr, 1, &imb);
                endAndSubmitOneShot(cb);
            }
            oceanFoamTileSize = 0.0f;
            // Crest foam's texture (deferred binding 91) starts on the same dummy.
            oceanCrestFoamView    = oceanFoamDummy.view;
            oceanCrestFoamSampler = oceanFoamDummy.sampler;
            // The wave climate's map (binding 93) too.
            oceanClimateView    = oceanFoamDummy.view;
            oceanClimateSampler = oceanFoamDummy.sampler;
            oceanClimateLayout  = VK_IMAGE_LAYOUT_GENERAL;
            // The wake field's stand-in (binding 78), same contract.
            {
                VkCommandBuffer cb = beginOneShot();
                wakeField_->initDummy(cb);
                endAndSubmitOneShot(cb);
            }
            oceanWakeView   = wakeField_->dummyView();
            oceanRippleView = wakeField_->dummyView();
        }

bool VulkanRenderer::Impl::refreshEnvTextureFromScene(Object3D& scene) {
            auto* sc = dynamic_cast<Scene*>(&scene);
            bgSolid_ = sc && !sc->background.isTexture() && !skySeen_;
            bgSolidColor_ = (sc && sc->background.isColor()) ? sc->background.color() : clearColor;
            // Nothing can bring back an environment whose texture is gone.
            if (envKept_.image.image != VK_NULL_HANDLE && envKept_.texture.expired()) {
                retire(std::move(envKept_.image));
                envKept_ = {};
            }
            std::shared_ptr<Texture> tex;
            if (sc) tex = sc->environment;
            if (!tex && skySeen_) {
                // A visible threepp::Sky and no scene.environment: the Sky is
                // the environment AND the background, baked from its uniforms
                // (vulkan/SkyBake) — on GL the dome is what you see behind the
                // scene, and here the one env image is also what lights it. A
                // scene.environment outranks it, as it outranks a background
                // texture; a background texture or colour yields to it.
                // Re-read every frame: a change in the uniforms (a sun that
                // moves) marks a bake, done in place inside the frame — no
                // drain, no history wipe, which a new env costs.
                const bool takesOver = !envIsSky;
                if (takesOver) {
                    dropEnvImage();// with its own sun, so before the Sky's is taken; caller drains + flushes + rewrites
                    skyBakedValid_ = false;// (re)activation bakes afresh
                }
                const PreethamSkyParams params = preethamParamsFromSky(*skySeen_);
                if (!skyBakedValid_ || params != skyBaked_) {
                    skyBaked_       = params;
                    skyBakedValid_  = true;
                    skyBakePending_ = true;
                    // The model's sun, for the one-sun policy, exactly as an
                    // HDRI's detected disc; nothing to inject when extraction
                    // is off (the disc then stays in the mips).
                    envSun_ = envSunExtractionWanted() ? preethamSun(params) : EnvSunExtract{};
                }
                if (!takesOver) return false;
                envImage      = skyBake_->image();// non-owning: see dropEnvImage
                envIsSky      = true;
                envIsDefault  = false;
                envIsBgColor  = false;
                envTextureIdUploaded = 0xFFFFFFFFu;
                return true;
            }
            if (sc && !tex && sc->background.isTexture()) {
                tex = sc->background.texture();
            }
            if (!tex) {
                // No environment and no background texture: a background COLOR
                // takes over, and with no background at all the renderer's
                // clearColor is the background — GL parity (glClearColor shows
                // wherever nothing is drawn). Default clearColor is black, so
                // scenes that set neither look exactly as before.
                if (sc) {
                    const Color& c = sc->background.isColor() ? sc->background.color()
                                                              : clearColor;
                    if (envIsBgColor && envBgColor.r == c.r && envBgColor.g == c.g && envBgColor.b == c.b)
                        return false;
                    // A fade: the same 1x1 image takes the new colour in this
                    // frame's commands (recordEnvColour), with no new image to
                    // drain for and no history to restart.
                    if (envIsBgColor && !vulkan::envColourJumped(envBgColor, c)) {
                        envHistoryCap_        = vulkan::envHistoryCap(vulkan::envColourRate(envBgColor, c));
                        envBgColor            = c;
                        envColourPending_     = true;
                        probeFastBlendFrames_ = kProbeFastBlendFrames;
                        return false;
                    }
                    // Retire the old env image (in-flight frames' descriptor
                    // sets may still sample it); the sole caller
                    // (beginDeferredFrame) drains + flushes + rewrites right after.
                    dropEnvImage();
                    const float px[4] = {c.r, c.g, c.b, 1.f};
                    envImage = createSampledImage2D(
                            1, 1, VK_FORMAT_R32G32B32A32_SFLOAT,
                            px, sizeof(px),
                            VK_FILTER_NEAREST,
                            VK_SAMPLER_ADDRESS_MODE_REPEAT,
                            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                            "envImage(scene.background color)");
                    envIsDefault  = false;
                    envIsBgColor  = true;
                    envBgColor    = c;
                    envTextureIdUploaded = 0xFFFFFFFFu;
                    envSun_ = {};
                    return true;
                }
                if (envIsDefault) return false;
                dropEnvImage();// caller drains + flushes + rewrites
                createDefaultEnvImage();
                envIsBgColor = false;
                envSun_ = {};
                return true;
            }
            envIsBgColor = false;
            if (!envIsDefault && tex->id == envTextureIdUploaded) return false;

            // Only HDR float equirects (RGBELoader output) are supported.
            // LDR backgrounds are not handled — fall through to default.
            const auto& image = tex->image();
            if (tex->type != Type::Float) {
                THREEPP_LOG(vulkan::kLogTexture, Warn) << "the environment texture is not float HDR and is ignored "
                                                          "(only HDR equirect maps are supported)";
                return false;
            }
            // The one before the last, still filtered (KeptEnv): it takes its place back.
            if (envKept_.id == tex->id && envKept_.version == tex->version() &&
                envKept_.image.image != VK_NULL_HANDLE && envKept_.sunExtracted == envSunExtractionWanted()) {
                KeptEnv back = std::move(envKept_);
                envKept_ = {};
                dropEnvImage();// caller drains + flushes + rewrites
                envImage = back.image;
                envSun_ = back.sun;
                envSunExtracted_ = back.sunExtracted;
                envTextureVersion_ = back.version;
                envTextureRef_ = tex;
                envIsDefault = false;
                envTextureIdUploaded = tex->id;
                return true;
            }
            const auto& src = image.data<float>();
            const uint32_t w = image.width();
            const uint32_t h = image.height();
            if (w == 0 || h == 0 || src.size() < 4u * w * h) {
                THREEPP_LOG(vulkan::kLogTexture, Warn) << "the environment texture is " << w << "x" << h << " with "
                                                       << src.size() << " floats, too few for RGBA; it is ignored";
                return false;
            }

            dropEnvImage();// caller drains + flushes + rewrites

            // GGX-prefilter the env into a mip chain so the closest_hit
            // shader can sample at a roughness-derived LOD instead of the cheap
            // (1-r)² fade. Mip 0 is the source mirror, mip k is convolved with
            // GGX(α=(k/(N-1))²). closest_hit fades from mirror to fully diffuse
            // by walking the chain via textureLod.
            // Deferred leaf: extract the HDRI sun (mips 1+ sun-free; the disc's
            // energy returns via updateLightsUbo as an analytic dir light).
            ++tlasStats_.environmentsFiltered;
            envImage = envPrefilter_->buildPmrem(
                    w, h, src.data(), 4u * w * h * sizeof(float),
                    envSunExtractionWanted(), &envSun_);
            envSunExtracted_ = envSunExtractionWanted();
            envTextureVersion_ = tex->version();
            envTextureRef_ = tex;
            envIsDefault = false;
            envTextureIdUploaded = tex->id;
            return true;
        }

void VulkanRenderer::Impl::recordEnvColour(VkCommandBuffer cb) {
            // Earlier frames on this queue may still be sampling the image: the
            // barriers order the write after them and before this frame's reads.
            VkImageMemoryBarrier2 barrier{};
            barrier.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            barrier.srcStageMask        = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.srcAccessMask       = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.dstStageMask        = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.dstAccessMask       = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.oldLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image               = envImage.image;
            barrier.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo dep{};
            dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers    = &barrier;
            vkCmdPipelineBarrier2(cb, &dep);

            const VkClearColorValue colour{{envBgColor.r, envBgColor.g, envBgColor.b, 1.f}};
            vkCmdClearColorImage(cb, envImage.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &colour, 1,
                                 &barrier.subresourceRange);

            barrier.srcStageMask  = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier2(cb, &dep);
        }


const Image2D* VulkanRenderer::Impl::ensureParticleTexture(const Texture* tex) {
            if (!tex) return nullptr;
            Image& img = const_cast<Texture*>(tex)->image();
            const uint32_t w = img.width();
            const uint32_t h = img.height();
            if (w == 0 || h == 0) return nullptr;

            const unsigned int curVersion = tex->version();
            auto it = particleTexCache_.find(tex);
            if (it != particleTexCache_.end()) {
                ParticleTexRec& rec = it->second;
                // A dead entry under a live pointer is a new Texture that the
                // allocator put where the disposed one was.
                const bool stale = rec.dead->load(std::memory_order_acquire) || rec.version != curVersion ||
                                   rec.width != w || rec.height != h;
                if (!stale) return &rec.image;
                // Retire the old image instead of a full device drain: in-flight
                // frames may still sample it (particle descriptors are allocated
                // per-frame from reset pools, so there's no descriptor-set hazard
                // — image lifetime is the only concern). VulkanRetireQueue.hpp.
                retire(std::move(rec.image));
                particleTexCache_.erase(it);
            }

            std::vector<unsigned char> rgba;
            const size_t pixels = static_cast<size_t>(w) * h;
            try {
                auto& src = img.data<unsigned char>();
                if (src.size() == pixels * 4) {
                    rgba.assign(src.begin(), src.end());
                } else if (src.size() == pixels * 3) {
                    rgba.resize(pixels * 4);
                    for (size_t i = 0; i < pixels; ++i) {
                        rgba[i * 4 + 0] = src[i * 3 + 0];
                        rgba[i * 4 + 1] = src[i * 3 + 1];
                        rgba[i * 4 + 2] = src[i * 3 + 2];
                        rgba[i * 4 + 3] = 255u;
                    }
                } else {
                    return nullptr;
                }
            } catch (const std::bad_variant_access&) {
                return nullptr;
            }

            // Same colorSpace→format rule as the sprite/bindless paths: only an
            // explicitly sRGB-tagged texture gets hardware sRGB decode on sample;
            // particle.frag re-encodes the linear product for the UNORM swapchain.
            const VkFormat fmt = (tex->colorSpace == ColorSpace::sRGB)
                                         ? VK_FORMAT_R8G8B8A8_SRGB
                                         : VK_FORMAT_R8G8B8A8_UNORM;
            char name[64];
            std::snprintf(name, sizeof(name), "particleTex[%p]",
                          static_cast<const void*>(tex));
            Image2D up = createSampledImage2D(
                    w, h, fmt, rgba.data(), rgba.size(),
                    VK_FILTER_LINEAR,
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                    name);
            ParticleTexRec rec{};
            rec.image   = up;
            rec.version = curVersion;
            rec.width   = w;
            rec.height  = h;
            rec.dead    = std::make_shared<std::atomic<bool>>(false);
            // Only an atomic store: the event can come from whichever thread
            // drops the last reference to the texture.
            rec.onDispose = const_cast<Texture*>(tex)->subscribe(
                    "dispose", [dead = rec.dead](threepp::Event&) { dead->store(true, std::memory_order_release); });
            auto [ins, _] = particleTexCache_.emplace(tex, std::move(rec));
            return &ins->second.image;
        }

void VulkanRenderer::Impl::sweepParticleTextures() {
            for (auto it = particleTexCache_.begin(); it != particleTexCache_.end();) {
                if (it->second.dead->load(std::memory_order_acquire)) {
                    retire(std::move(it->second.image));
                    it = particleTexCache_.erase(it);
                } else {
                    ++it;
                }
            }
        }

// The CPU half of a material texture's upload (everything up to the device:
// RGBA8 normalisation, the mip chain, the BC7 encode), so a texture can be
// prepared on a worker thread and uploaded later on the render thread
// (createPreparedImage). Reads only the Texture's image; no device state.
VulkanRenderer::Impl::PreparedMaterialImage VulkanRenderer::Impl::preparedLevels(uint32_t w, uint32_t h, VkFormat fmt,
                                                                std::vector<std::vector<std::uint8_t>>&& levels,
                                                                VkSamplerAddressMode u, VkSamplerAddressMode v,
                                                                const char* name) {
        VulkanRenderer::Impl::PreparedMaterialImage p;
        p.ok = !levels.empty();
        p.levelsPath = true;
        p.w = w;
        p.h = h;
        p.format = fmt;
        p.levels = std::move(levels);
        p.addrU = u;
        p.addrV = v;
        p.name = name;
        return p;
    }
VulkanRenderer::Impl::PreparedMaterialImage VulkanRenderer::Impl::preparedRgba(uint32_t w, uint32_t h, VkFormat fmt,
                                                              std::vector<unsigned char>&& rgba,
                                                              VkSamplerAddressMode u, VkSamplerAddressMode v,
                                                              const char* name) {
        VulkanRenderer::Impl::PreparedMaterialImage p;
        p.ok = !rgba.empty();
        p.levelsPath = false;
        p.w = w;
        p.h = h;
        p.format = fmt;
        p.rgba = std::move(rgba);
        p.addrU = u;
        p.addrV = v;
        p.name = name;
        return p;
    }

Image2D VulkanRenderer::Impl::buildMaterialImage2D(const Texture* tex) {
            return createPreparedImage(prepareMaterialImage(tex, bc7SampledSupported()));
        }

Image2D VulkanRenderer::Impl::createPreparedImage(const PreparedMaterialImage& p) {
            if (!p.ok) return {};
            if (p.levelsPath)
                return createSampledImageBC(p.w, p.h, p.format, p.levels, VK_FILTER_LINEAR, p.addrU, p.addrV,
                                            p.name.c_str());
            return createSampledImage2D(p.w, p.h, p.format, p.rgba.data(), p.rgba.size(), VK_FILTER_LINEAR, p.addrU,
                                        p.addrV, p.name.c_str());
        }

VulkanRenderer::Impl::PreparedMaterialImage VulkanRenderer::Impl::prepareMaterialImage(
        const Texture* tex, bool bc7Ok) const {
            Image& img = const_cast<Texture*>(tex)->image();
            const uint32_t w = img.width();
            const uint32_t h = img.height();
            if (w == 0 || h == 0) return {};

            // Half-float CPU pixel data (ImageData's uint16 alternative) has no
            // path here yet: everything below normalises to RGBA8 and the two
            // decoders it knows are u8 and f32. Say so and return the null
            // image, which the callers already treat as "no texture" -- the
            // alternative is std::bad_variant_access out of img.data<float>()
            // several branches down, which is a worse way to learn the same
            // thing. SplatCloud, the only half-float DataTexture in the tree,
            // is GL-only.
            if (img.isHalfFloat()) {
                THREEPP_LOG(vulkan::kLogTexture, Warn) << "a half-float DataTexture (" << w << "x" << h
                                                       << ") is not supported yet; it is ignored";
                return {};
            }

            // Normalise everything to tightly-packed RGBA8. The pipeline
            // treats the bindless array as a uniform u8x4 sampler set, so
            // BCn blocks decompress, mono/dual-channel maps replicate or
            // pad, and float defaults clamp+quantize.
            const size_t pixels = static_cast<size_t>(w) * h;
            std::vector<unsigned char> rgba;
            std::vector<std::uint8_t> bcnRgba;
            const std::uint8_t* srcPtr = nullptr;
            int channels = 0;

            if (img.compressedFormat.has_value()) {
                // Pass-through: if the file already ships BC blocks (DDS) AND a
                // complete mip chain, upload them VERBATIM — no decode, no
                // re-encode, no generation loss, and BC1 sources stay at their
                // native 0.5 B/px (half of what a BC7 transcode would use).
                // Anything short of that (partial chain, unmapped format,
                // THREEPP_NO_BC) falls through to the decode path below, which
                // re-encodes to BC7 with CPU-built mips.
                static const bool noBcPass = vulkan::env::flag("THREEPP_NO_BC");
                if (!noBcPass && bc7Ok) {
                    const VkFormat vkFmt = glCompressedToVk(
                            *img.compressedFormat, tex->colorSpace == ColorSpace::sRGB);
                    const uint32_t fullLevels =
                            1u + static_cast<uint32_t>(std::floor(std::log2(
                                         static_cast<float>(std::max(w, h)))));
                    if (vkFmt != VK_FORMAT_UNDEFINED &&
                        tex->mipmaps().size() + 1 == fullLevels) {
                        std::vector<std::vector<std::uint8_t>> levels;
                        levels.reserve(fullLevels);
                        bool ok = true;
                        try {
                            levels.push_back(img.data<unsigned char>());
                            uint32_t lw = w, lh = h;
                            for (auto& mip : const_cast<Texture*>(tex)->mipmaps()) {
                                lw = std::max(1u, lw >> 1);
                                lh = std::max(1u, lh >> 1);
                                if (mip.width() != lw || mip.height() != lh ||
                                    !mip.compressedFormat.has_value() ||
                                    *mip.compressedFormat != *img.compressedFormat) {
                                    ok = false;
                                    break;
                                }
                                levels.push_back(mip.data<unsigned char>());
                            }
                        } catch (const std::bad_variant_access&) {
                            ok = false;
                        }
                        if (ok) {
                            char bcName[80];
                            std::snprintf(bcName, sizeof(bcName),
                                          "materialTexture BC-passthrough (%ux%u, tex=%p)",
                                          w, h, static_cast<const void*>(tex));
                            return preparedLevels(w, h, vkFmt, std::move(levels), wrapToVk(tex->wrapS), wrapToVk(tex->wrapT), bcName);
                        }
                    }
                }

                const auto& blocks = img.data<unsigned char>();
                bcnRgba = bcn::bcnDecompress(
                        blocks.data(),
                        static_cast<int>(w),
                        static_cast<int>(h),
                        *img.compressedFormat);
                if (bcnRgba.empty()) {
                    THREEPP_LOG(vulkan::kLogTexture, Warn) << "material texture skipped: unsupported compressed format 0x"
                              << std::hex << *img.compressedFormat << std::dec
                              << " for material tex (" << w << "x" << h << ")";
                    return {};
                }
                srcPtr = bcnRgba.data();
                channels = 4;
            } else {
                bool isU8 = true;
                try {
                    auto& src = img.data<unsigned char>();
                    if (src.size() % pixels != 0) {
                        THREEPP_LOG(vulkan::kLogTexture, Warn) << "material texture skipped: unsupported pixel layout ("
                                  << src.size() << " bytes for " << w << "x" << h << ")";
                        return {};
                    }
                    channels = static_cast<int>(src.size() / pixels);
                    if (channels < 1 || channels > 4) {
                        THREEPP_LOG(vulkan::kLogTexture, Warn) << "material texture skipped: unsupported channel count " << channels
                                  << " (" << w << "x" << h << ")";
                        return {};
                    }
                    srcPtr = src.data();
                } catch (const std::bad_variant_access&) {
                    isU8 = false;
                }
                if (!isU8) {
                    // Float-pixel default (e.g. Bistro's 1×1 RGBA32F constants).
                    // Quantise to u8 with sRGB-agnostic clamp; tiny default
                    // textures only need the linear value, and HDR ranges are
                    // expressed via material scalars instead.
                    auto& srcF = img.data<float>();
                    if (srcF.size() % pixels != 0) {
                        THREEPP_LOG(vulkan::kLogTexture, Warn) << "material texture skipped: unsupported float pixel layout ("
                                  << srcF.size() * sizeof(float) << " bytes for "
                                  << w << "x" << h << ")";
                        return {};
                    }
                    const int fch = static_cast<int>(srcF.size() / pixels);
                    if (fch < 1 || fch > 4) {
                        THREEPP_LOG(vulkan::kLogTexture, Warn) << "material texture skipped: unsupported float channel count " << fch;
                        return {};
                    }
                    rgba.resize(pixels * 4);
                    for (size_t i = 0; i < pixels; ++i) {
                        float r = srcF[i * fch + 0];
                        float g = (fch >= 2) ? srcF[i * fch + 1] : r;
                        float b = (fch >= 3) ? srcF[i * fch + 2] : ((fch == 1) ? r : 0.f);
                        float a = (fch >= 4) ? srcF[i * fch + 3] : 1.f;
                        auto q = [](float v) {
                            if (!(v == v)) v = 0.f;// NaN→0
                            v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                            return static_cast<unsigned char>(v * 255.f + 0.5f);
                        };
                        rgba[i * 4 + 0] = q(r);
                        rgba[i * 4 + 1] = q(g);
                        rgba[i * 4 + 2] = q(b);
                        rgba[i * 4 + 3] = q(a);
                    }
                }
            }

            // Expand srcPtr (BCn or u8) into rgba; float branch already filled it.
            if (rgba.empty()) {
                rgba.resize(pixels * 4);
                if (channels == 4) {
                    std::memcpy(rgba.data(), srcPtr, pixels * 4);
                } else {
                    for (size_t i = 0; i < pixels; ++i) {
                        const unsigned char r = srcPtr[i * channels + 0];
                        const unsigned char g = (channels >= 2) ? srcPtr[i * channels + 1] : r;
                        const unsigned char b = (channels >= 3) ? srcPtr[i * channels + 2]
                                                                : ((channels == 1) ? r : 0);
                        const unsigned char a = (channels >= 4) ? srcPtr[i * channels + 3] : 255u;
                        rgba[i * 4 + 0] = r;
                        rgba[i * 4 + 1] = g;
                        rgba[i * 4 + 2] = b;
                        rgba[i * 4 + 3] = a;
                    }
                }
            }

            // sRGB tag → hardware decode at sample time. Loaders should mark
            // albedo maps as SRGBColorSpace; legacy (untagged) textures fall
            // through as UNORM so the shader sees raw channel values.
            const bool srgb = tex->colorSpace == ColorSpace::sRGB;
            char texName[80];
            std::snprintf(texName, sizeof(texName),
                          "materialTexture (%ux%u, tex=%p)",
                          w, h, static_cast<const void*>(tex));

            // BC7 transcode: 4x less VRAM and 4x less bandwidth per sample.
            // Everything above was normalised to RGBA8 — including BCn (DDS)
            // sources, which the old path decompressed and uploaded FAT at 4x
            // their on-disk size. Mips are built + encoded on the CPU (BC
            // images cannot blit-downsample); tiny images (LUT-like defaults,
            // 1x1 constants) stay uncompressed, as does everything when the
            // device lacks BC7 or THREEPP_NO_BC=1 (same-binary A/B hatch).
            // The chain is area-weighted: a size that is not a power of two
            // has an odd level somewhere down it, and pairing texels up there
            // leaves the last row and column out and stretches the rest over
            // them (a 1 px frame is gone, a tile no longer meets itself).
            static const bool noBc = vulkan::env::flag("THREEPP_NO_BC");
            if (!noBc && w >= 8u && h >= 8u && bc7Ok) {
                auto mips = bcn::buildMipChainRGBA8Area(rgba.data(), static_cast<int>(w),
                                                        static_cast<int>(h), srgb);
                std::vector<std::vector<std::uint8_t>> blocks;
                blocks.reserve(mips.size() + 1);
                blocks.push_back(bcn::bc7EncodeMode6(rgba.data(), static_cast<int>(w),
                                                     static_cast<int>(h)));
                int mw = static_cast<int>(w), mh = static_cast<int>(h);
                for (const auto& lvl : mips) {
                    mw = std::max(1, mw >> 1);
                    mh = std::max(1, mh >> 1);
                    blocks.push_back(bcn::bc7EncodeMode6(lvl.data(), mw, mh));
                }
                return preparedLevels(w, h, srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK, std::move(blocks), wrapToVk(tex->wrapS), wrapToVk(tex->wrapT), texName);
            }

            const VkFormat fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB
                                      : VK_FORMAT_R8G8B8A8_UNORM;

            // createSampledImage2D builds its chain by blitting level to
            // level, which is exact while every level is even: 2x2 boxes. At
            // an odd level the two bilinear taps of a blit cover two texels of
            // every 2 + 1/floor(n/2), weighted anywhere between a box and a
            // point sample across the image, so one-texel lines come and go
            // with where they lie and fine patterns alias. A size that is not
            // a power of two has such a level, and gets the BC7 branch's
            // area-weighted chain instead, uploaded as it is.
            const auto isPow2 = [](uint32_t n) { return (n & (n - 1u)) == 0u; };
            if (!isPow2(w) || !isPow2(h)) {
                auto levels = bcn::buildMipChainRGBA8Area(rgba.data(), static_cast<int>(w),
                                                          static_cast<int>(h), srgb);
                levels.insert(levels.begin(), std::move(rgba));
                return preparedLevels(w, h, fmt, std::move(levels), wrapToVk(tex->wrapS), wrapToVk(tex->wrapT), texName);
            }
            return preparedRgba(w, h, fmt, std::move(rgba), wrapToVk(tex->wrapS), wrapToVk(tex->wrapT), texName);
        }

VkFormat VulkanRenderer::Impl::glCompressedToVk(unsigned int glFmt, bool srgb) {
            switch (glFmt) {
                case 0x83F0u:// DXT1 RGB
                    return srgb ? VK_FORMAT_BC1_RGB_SRGB_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
                case 0x83F1u:// DXT1 RGBA
                case 0x8C4Cu:// DXT1 sRGB
                case 0x8C4Du:// DXT1 sRGB+A
                    return srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
                case 0x83F2u:// DXT3
                    return srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK;
                case 0x83F3u:// DXT5
                case 0x8C4Fu:// DXT5 sRGB
                    return srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
                case 0x8DBBu:// RGTC1 / BC4
                    return VK_FORMAT_BC4_UNORM_BLOCK;
                case 0x8DBDu:// RGTC2 / BC5
                    return VK_FORMAT_BC5_UNORM_BLOCK;
                case 0x8E8Cu:// BPTC / BC7
                case 0x8E8Du:// BPTC sRGB
                    return srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
                default:
                    return VK_FORMAT_UNDEFINED;
            }
        }

Image2D VulkanRenderer::Impl::createSampledImageBC(uint32_t w, uint32_t h, VkFormat format,
                                     const std::vector<std::vector<std::uint8_t>>& levels,
                                     VkFilter filter, VkSamplerAddressMode addrU,
                                     VkSamplerAddressMode addrV,
                                     const char* debugName) {
            if (levels.empty()) return {};
            VkCommandBuffer cb = beginOneShot();
            Buffer staging{};
            Image2D out = buildSampledImageLevels(cb, w, h, format, levels,
                                                  filter, filter, VK_SAMPLER_MIPMAP_MODE_LINEAR,
                                                  addrU, addrV, debugName, staging);
            endAndSubmitOneShot(cb);
            destroyBufferMaybeBatched(staging);
            return out;
        }

Image2D VulkanRenderer::Impl::buildSampledImageLevels(VkCommandBuffer cb,
                                     uint32_t w, uint32_t h, VkFormat format,
                                     const std::vector<std::vector<std::uint8_t>>& levels,
                                     VkFilter magFilter, VkFilter minFilter,
                                     VkSamplerMipmapMode mipmapMode,
                                     VkSamplerAddressMode addrU,
                                     VkSamplerAddressMode addrV,
                                     const char* debugName,
                                     Buffer& stagingOut) {
            Image2D out{};
            if (levels.empty()) return out;
            out.width  = w;
            out.height = h;
            out.format = format;
            const auto mipLevels = static_cast<uint32_t>(levels.size());
            out.mipLevels = mipLevels;

            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = format;
            ici.extent        = {w, h, 1};
            ici.mipLevels     = mipLevels;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx->allocator(), &ici, &aci, &out.image, &out.alloc, nullptr),
                  "vmaCreateImage(levels)");

            VkDeviceSize total = 0;
            for (const auto& l : levels) total += static_cast<VkDeviceSize>(l.size());
            stagingOut = createBuffer(
                    ctx->allocator(), ctx->device(), total,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
            {
                void* mapped = nullptr;
                check(vmaMapMemory(ctx->allocator(), stagingOut.alloc, &mapped), "vmaMapMemory(texture staging)");
                auto* dst = static_cast<std::uint8_t*>(mapped);
                for (const auto& l : levels) {
                    std::memcpy(dst, l.data(), l.size());
                    dst += l.size();
                }
                flushHostWrites(ctx->allocator(), stagingOut.alloc, 0, total);
                vmaUnmapMemory(ctx->allocator(), stagingOut.alloc);
            }

            VkImageMemoryBarrier toDst{};
            toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toDst.image = out.image;
            toDst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            toDst.subresourceRange.levelCount = mipLevels;
            toDst.subresourceRange.layerCount = 1;
            toDst.srcAccessMask = 0;
            toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &toDst);

            std::vector<VkBufferImageCopy> regions(mipLevels);
            VkDeviceSize offset = 0;
            for (uint32_t i = 0; i < mipLevels; ++i) {
                regions[i] = {};
                regions[i].bufferOffset = offset;// multiples of the texel (block) size
                regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                regions[i].imageSubresource.mipLevel = i;
                regions[i].imageSubresource.layerCount = 1;
                regions[i].imageExtent = {std::max(1u, w >> i), std::max(1u, h >> i), 1};
                offset += static_cast<VkDeviceSize>(levels[i].size());
            }
            vkCmdCopyBufferToImage(cb, stagingOut.handle, out.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   mipLevels, regions.data());

            VkImageMemoryBarrier toRead = toDst;
            toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            toRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         ctx->rtShaderStage(),
                                 0, 0, nullptr, 0, nullptr, 1, &toRead);

            VkImageViewCreateInfo vci{};
            vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = out.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = format;
            vci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                              VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vci.subresourceRange.levelCount = mipLevels;
            vci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view),
                  "vulkan::createImageView(levels)");

            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx->physicalDevice(), &props);
            const float maxAniso = std::min(16.0f, props.limits.maxSamplerAnisotropy);
            // Anisotropy widens a linear, mipped footprint; a nearest filter
            // asked for the texels themselves.
            const bool aniso = mipLevels > 1u && magFilter == VK_FILTER_LINEAR &&
                               minFilter == VK_FILTER_LINEAR;

            VkSamplerCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter = magFilter;
            sci.minFilter = minFilter;
            sci.mipmapMode = (mipLevels > 1u) ? mipmapMode
                                              : VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = addrU;
            sci.addressModeV = addrV;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
            sci.maxAnisotropy = aniso ? maxAniso : 1.0f;
            sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
            sci.unnormalizedCoordinates = VK_FALSE;
            sci.compareEnable = VK_FALSE;
            sci.minLod = 0.0f;
            sci.maxLod = (mipLevels > 1u) ? VK_LOD_CLAMP_NONE : 0.0f;
            check(vkCreateSampler(ctx->device(), &sci, nullptr, &out.sampler),
                  "vkCreateSampler(levels)");

            if (debugName) {
                ctx->setObjectName(out.image, debugName);
                ctx->setObjectName(out.view,  debugName);
            }
            return out;
        }

Image2D VulkanRenderer::Impl::buildSampledImage2D(VkCommandBuffer cb,
                                    uint32_t w, uint32_t h, VkFormat format,
                                    const void* pixels, VkDeviceSize byteSize,
                                    VkFilter filter, VkSamplerAddressMode addrU,
                                    VkSamplerAddressMode addrV,
                                    const char* debugName,
                                    Buffer& stagingOut) {
            Image2D out{};
            out.width  = w;
            out.height = h;
            out.format = format;

            // Mip chain only for linear-filtered, multi-pixel images. The 1×1
            // env default and the 1D env CDF/marg LUTs use NEAREST + dim==1 so
            // they keep mipLevels=1 and never hit the blit path below.
            const bool wantMips = (filter == VK_FILTER_LINEAR) && (w > 1u || h > 1u);
            const uint32_t mipLevels = wantMips
                    ? (1u + static_cast<uint32_t>(std::floor(std::log2(static_cast<float>(std::max(w, h))))))
                    : 1u;
            out.mipLevels = mipLevels;

            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = format;
            ici.extent        = {w, h, 1};
            ici.mipLevels     = mipLevels;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                              | (mipLevels > 1u ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx->allocator(), &ici, &aci, &out.image, &out.alloc, nullptr),
                  "vmaCreateImage(env)");

            // Staging buffer with the source pixels.
            stagingOut = createBuffer(
                    ctx->allocator(), ctx->device(), byteSize,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
            uploadHostVisible(ctx->allocator(), stagingOut, pixels, byteSize);

            // Transition mip 0 → TRANSFER_DST for the buffer copy.
            VkImageMemoryBarrier toDst{};
            toDst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            toDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            toDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            toDst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toDst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            toDst.image = out.image;
            toDst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            toDst.subresourceRange.baseMipLevel = 0;
            toDst.subresourceRange.levelCount = 1;
            toDst.subresourceRange.layerCount = 1;
            toDst.srcAccessMask = 0;
            toDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &toDst);

            VkBufferImageCopy region{};
            region.bufferOffset = 0;
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.mipLevel = 0;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {w, h, 1};
            vkCmdCopyBufferToImage(cb, stagingOut.handle, out.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            if (mipLevels > 1u) {
                // Mip-chain build via vkCmdBlitImage. Each mip i transitions
                // from TRANSFER_DST → TRANSFER_SRC after being written, then
                // serves as the source for the i+1 blit. Final pass moves
                // every level to SHADER_READ_ONLY_OPTIMAL in one barrier.
                int32_t mipW = static_cast<int32_t>(w);
                int32_t mipH = static_cast<int32_t>(h);

                for (uint32_t i = 1; i < mipLevels; ++i) {
                    // Mip (i-1): TRANSFER_DST → TRANSFER_SRC.
                    VkImageMemoryBarrier b{};
                    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    b.image = out.image;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    b.subresourceRange.baseMipLevel = i - 1;
                    b.subresourceRange.levelCount = 1;
                    b.subresourceRange.layerCount = 1;
                    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    vkCmdPipelineBarrier(cb,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &b);

                    // Mip i starts UNDEFINED → TRANSFER_DST (we just allocated it).
                    VkImageMemoryBarrier bDst = b;
                    bDst.subresourceRange.baseMipLevel = i;
                    bDst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    bDst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    bDst.srcAccessMask = 0;
                    bDst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    vkCmdPipelineBarrier(cb,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &bDst);

                    const int32_t dstW = std::max(mipW >> 1, 1);
                    const int32_t dstH = std::max(mipH >> 1, 1);

                    VkImageBlit blit{};
                    blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    blit.srcSubresource.mipLevel = i - 1;
                    blit.srcSubresource.layerCount = 1;
                    blit.srcOffsets[1] = {mipW, mipH, 1};
                    blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    blit.dstSubresource.mipLevel = i;
                    blit.dstSubresource.layerCount = 1;
                    blit.dstOffsets[1] = {dstW, dstH, 1};

                    vkCmdBlitImage(cb,
                                   out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &blit, VK_FILTER_LINEAR);

                    mipW = dstW;
                    mipH = dstH;
                }

                // Whole chain → SHADER_READ_ONLY_OPTIMAL. Levels 0..N-2 are
                // currently TRANSFER_SRC, level N-1 is TRANSFER_DST.
                VkImageMemoryBarrier brs[2]{};
                brs[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                brs[0].image = out.image;
                brs[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                brs[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                brs[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                brs[0].subresourceRange.baseMipLevel = 0;
                brs[0].subresourceRange.levelCount = mipLevels - 1;
                brs[0].subresourceRange.layerCount = 1;
                brs[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                brs[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                brs[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                brs[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

                brs[1] = brs[0];
                brs[1].subresourceRange.baseMipLevel = mipLevels - 1;
                brs[1].subresourceRange.levelCount = 1;
                brs[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                brs[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

                vkCmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             ctx->rtShaderStage(),
                                     0, 0, nullptr, 0, nullptr, 2, brs);
            } else {
                VkImageMemoryBarrier toRead = toDst;
                toRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                toRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                toRead.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                toRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             ctx->rtShaderStage(),
                                     0, 0, nullptr, 0, nullptr, 1, &toRead);
            }

            VkImageViewCreateInfo vci{};
            vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = out.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = format;
            vci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                              VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vci.subresourceRange.levelCount = mipLevels;
            vci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view),
                  "vulkan::createImageView(env)");

            // Anisotropic filtering is paired with the mip chain — they only
            // help together. Aniso without mips snaps to mip 0 (no benefit at
            // distance); mips without aniso blur at glancing angles. This
            // per-image sampler serves the passes that bind the image with its
            // own sampler (the particle textures, for one); material textures
            // are bound with the policy samplers instead (textureSampler_,
            // fillMaterialTextureInfos), so it does not set their quality.
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(ctx->physicalDevice(), &props);
            const float maxAniso = std::min(16.0f, props.limits.maxSamplerAnisotropy);

            VkSamplerCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter = filter;
            sci.minFilter = filter;
            sci.mipmapMode = (mipLevels > 1u)
                                     ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                     : VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = addrU;
            sci.addressModeV = addrV;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.anisotropyEnable = (mipLevels > 1u) ? VK_TRUE : VK_FALSE;
            sci.maxAnisotropy = (mipLevels > 1u) ? maxAniso : 1.0f;
            sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
            sci.unnormalizedCoordinates = VK_FALSE;
            sci.compareEnable = VK_FALSE;
            sci.minLod = 0.0f;
            sci.maxLod = (mipLevels > 1u) ? VK_LOD_CLAMP_NONE : 0.0f;
            check(vkCreateSampler(ctx->device(), &sci, nullptr, &out.sampler),
                  "vkCreateSampler(env)");

            if (debugName) {
                ctx->setObjectName(out.image, debugName);
                ctx->setObjectName(out.view,  debugName);
            }
            return out;
        }

Image2D VulkanRenderer::Impl::createStorageImage2D(uint32_t w, uint32_t h, VkFormat format,
                                     VkImageUsageFlags extraUsage,
                                     const char* debugName) {
            Image2D out{};
            out.width  = w;
            out.height = h;
            out.format = format;

            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = format;
            ici.extent        = {w, h, 1};
            ici.mipLevels     = 1;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            // TRANSFER_DST so render-extent re-allocation can vkCmdClearColorImage
            // (and any other transfer-dst clears) without spec violation.
            ici.usage         = VK_IMAGE_USAGE_STORAGE_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT | extraUsage;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VmaAllocationCreateInfo aci{};
            aci.usage = VMA_MEMORY_USAGE_AUTO;
            check(vmaCreateImage(ctx->allocator(), &ici, &aci, &out.image, &out.alloc, nullptr),
                  "vmaCreateImage(accum)");

            VkCommandBuffer cb = beginOneShot();
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = out.image;
            b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            b.subresourceRange.levelCount = 1;
            b.subresourceRange.layerCount = 1;
            b.srcAccessMask = 0;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 ctx->rtShaderStage(),
                                 0, 0, nullptr, 0, nullptr, 1, &b);
            endAndSubmitOneShot(cb);

            VkImageViewCreateInfo vci{};
            vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image = out.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format = format;
            vci.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                              VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vci.subresourceRange.levelCount = 1;
            vci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view),
                  "vulkan::createImageView(accum)");

            if (debugName) {
                ctx->setObjectName(out.image, debugName);
                ctx->setObjectName(out.view,  debugName);
            }
            return out;
        }

Image2D VulkanRenderer::Impl::createAttachmentImage2D(uint32_t w, uint32_t h, VkFormat format,
                                        VkImageUsageFlags usage,
                                        VkImageAspectFlags aspect,
                                        const char* debugName,
                                        VkSampleCountFlagBits samples,
                                        vulkan::TransientPool* pool, vulkan::TransientSpan poolSpan, uint32_t poolSlots) {
            Image2D out{};
            out.width  = w;
            out.height = h;
            out.format = format;

            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_2D;
            ici.format        = format;
            ici.extent        = {w, h, 1};
            ici.mipLevels     = 1;
            ici.arrayLayers   = 1;
            ici.samples       = samples;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = usage;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            check(vulkan::createImageMaybePooled(ctx->allocator(), pool, poolSpan, poolSlots, ici, &out.image,
                                                 &out.alloc),
                  "vmaCreateImage(rasterGbuf attachment)");

            VkImageViewCreateInfo vci{};
            vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image    = out.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vci.format   = format;
            vci.subresourceRange.aspectMask = aspect;
            vci.subresourceRange.levelCount = 1;
            vci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view),
                  "vulkan::createImageView(rasterGbuf attachment)");
            if (debugName) {
                ctx->setObjectName(out.image, debugName);
                ctx->setObjectName(out.view,  debugName);
            }
            return out;
        }

Image2D VulkanRenderer::Impl::createImage3D(uint32_t w, uint32_t h, uint32_t depth, VkFormat format,
                              VkImageUsageFlags usage, const char* debugName,
                              vulkan::TransientPool* pool, vulkan::TransientSpan poolSpan, uint32_t poolSlots) {
            Image2D out{};
            out.width  = w;
            out.height = h;
            out.format = format;

            VkImageCreateInfo ici{};
            ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.imageType     = VK_IMAGE_TYPE_3D;
            ici.format        = format;
            ici.extent        = {w, h, depth};
            ici.mipLevels     = 1;
            ici.arrayLayers   = 1;
            ici.samples       = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
            ici.usage         = usage;
            ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            check(vulkan::createImageMaybePooled(ctx->allocator(), pool, poolSpan, poolSlots, ici, &out.image,
                                                 &out.alloc),
                  "vmaCreateImage(3D)");

            VkImageViewCreateInfo vci{};
            vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vci.image    = out.image;
            vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
            vci.format   = format;
            vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            vci.subresourceRange.levelCount = 1;
            vci.subresourceRange.layerCount = 1;
            check(vulkan::createImageView(ctx->device(), &vci, nullptr, &out.view),
                  "vulkan::createImageView(3D)");
            if (debugName) {
                ctx->setObjectName(out.image, debugName);
                ctx->setObjectName(out.view,  debugName);
            }
            return out;
        }
}// namespace threepp
