#include "threepp/renderers/vulkan/OverlayPass.hpp"
#include "threepp/renderers/vulkan/VulkanLog.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/renderers/vulkan/VulkanResources.hpp"
#include "threepp/renderers/vulkan/SceneEnvKnobs.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/AttributeView.hpp"
#include "threepp/core/InterleavedBufferAttribute.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshLambertMaterial.hpp"
#include "threepp/materials/MeshPhongMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/MeshToonMaterial.hpp"
#include "threepp/materials/interfaces.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/renderers/common/BC7Encode.hpp"

// SPIR-V blobs shared with createOverlayPipeline (3D hybrid overlay) and
// createOrthoLinePipelines. const arrays have internal linkage in C++ so
// including in two TUs is safe.
#include "threepp/renderers/vulkan/shaders/overlay.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_color.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_color.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_fullscreen.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_mesh_lit.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_mesh_lit.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_pane_sky.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_point.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_point.vert.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_sprite.frag.spv.h"
#include "threepp/renderers/vulkan/shaders/overlay_sprite.vert.spv.h"

#include <algorithm>
#include <cstring>
#include <iostream>

namespace threepp::vulkan {

// Draw lists gathered per record() call. Kept in one owned struct (reached via
// OverlayPass::scratch_) so the four vectors' heap storage is cleared and
// refilled each frame instead of allocated and freed. Nested so the types stay
// file-local without namespace-scope name collisions.
struct OverlayRecordScratch {
    struct SpriteDraw {
        Sprite* sprite = nullptr;
        std::shared_ptr<Texture> atlas;
        float color[4]{1.f, 1.f, 1.f, 1.f};
        float rotation = 0.f;
        Matrix4 effWorld;
    };
    struct OrthoLineDraw {
        Line* line = nullptr;
        bool  isSegments = false;
        Matrix4 world;
    };
    struct OrthoMeshDraw {
        Mesh*   mesh = nullptr;
        Matrix4 world;
        Color   color{1.f, 1.f, 1.f};
        float   opacity = 1.f;
        bool    transparent = false;
        // Lit split-screen pane: true when the geometry carries a float
        // normal attribute, so the mesh can take the lit depth-tested
        // pipeline. Meshes without one (HUD art, narrowed geometry) keep
        // the flat unlit path even inside a pane.
        bool    lit = false;
        // The material's wireframe flag: the lit pane's line-mode pipelines.
        bool    wireframe = false;
        // The material takes light (materialTakesLight); the lit pane draws
        // any other (MeshBasicMaterial, ...) in its plain colour, as GL does.
        bool    shaded = false;
    };
    struct OrthoPointDraw {
        Points* points = nullptr;
        Matrix4 world;
        Color   color{1.f, 1.f, 1.f};
        // World units when `attenuate`, pixels otherwise — PointsMaterial's own
        // two-meaning contract, resolved into a pixel scale at record time.
        float   size      = 3.f;
        bool    attenuate = false;
    };
    // One flat fill or sprite of the 2D pass, in draw order: an index into
    // `meshes` or `sprites` plus GLRenderer's painter keys (see the sort in
    // record()).
    struct FlatDraw {
        // 0 opaque, 1 transparent, 2 screen-space sprite — GL's two render
        // lists, then its screen-space sprite drain.
        int      list = 0;
        int      groupOrder = 0;
        int      renderOrder = 0;
        bool     sprite = false;
        uint32_t index = 0;
    };
    std::vector<SpriteDraw>     sprites;
    std::vector<OrthoLineDraw>  lines;
    std::vector<OrthoMeshDraw>  meshes;
    std::vector<OrthoPointDraw> points;
    std::vector<FlatDraw>       flat;
};

// GLRenderer's groupOrder for an object under `root`: the renderOrder of the
// nearest Group above it (projectObject hands it down the subtree), 0 outside
// any Group.
static int groupOrderOf(const Object3D& o, const Object3D& root) {
    if (&o == &root) return 0;
    for (const Object3D* p = o.parent; p; p = p->parent) {
        if (dynamic_cast<const Group*>(p)) return p->renderOrder;
        if (p == &root) break;
    }
    return 0;
}

// Draws what the geometry's drawRange names, as GLRenderer does: the range
// counts indices where the geometry has them and vertices where it has not.
static void drawRanged(VkCommandBuffer cb, const LineRec& rec, const BufferGeometry& geometry) {
    const bool     indexed  = rec.index.handle != VK_NULL_HANDLE;
    const uint32_t elements = indexed ? rec.indexCount : rec.vertexCount;
    const auto&    range    = geometry.drawRange;
    const uint32_t first    = static_cast<uint32_t>(std::max(0, range.start));
    if (first >= elements) return;
    const uint32_t count = std::min(elements - first, static_cast<uint32_t>(std::max(0, range.count)));
    if (count == 0) return;
    if (indexed) {
        vkCmdBindIndexBuffer(cb, rec.index.handle, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, count, 1, first, 0, 0);
    } else {
        vkCmdDraw(cb, count, 1, first, 0);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Construction / destruction
// ─────────────────────────────────────────────────────────────────────────────

OverlayPass::OverlayPass(VulkanContext& ctx, uint32_t framesInFlight,
                         SampledImageCreator uploadFn, RetireImageFn retireFn,
                         RetireBufferFn retireBufferFn)
    : ctx_(ctx), framesInFlight_(framesInFlight), uploadFn_(std::move(uploadFn)),
      retireFn_(std::move(retireFn)), retireBufferFn_(std::move(retireBufferFn)),
      scratch_(std::make_unique<OverlayRecordScratch>()) {
    spriteDescPools_.resize(framesInFlight_, VK_NULL_HANDLE);
}

void OverlayPass::retireBuffer(Buffer& b) {
    if (b.handle == VK_NULL_HANDLE) return;
    retireBufferFn_(std::move(b));// zeroes b (RetireQueue::retire)
    b = {};
}

OverlayPass::~OverlayPass() {
    VkDevice d = ctx_.device();
    if (overlaySpritePipeline_)     vkDestroyPipeline(d, overlaySpritePipeline_, nullptr);
    if (spritePipelineLayout_)      vkDestroyPipelineLayout(d, spritePipelineLayout_, nullptr);
    if (orthoLineListPipeline_)     vkDestroyPipeline(d, orthoLineListPipeline_, nullptr);
    if (orthoLineStripPipeline_)    vkDestroyPipeline(d, orthoLineStripPipeline_, nullptr);
    if (orthoLineListColoredPipeline_)  vkDestroyPipeline(d, orthoLineListColoredPipeline_, nullptr);
    if (orthoLineStripColoredPipeline_) vkDestroyPipeline(d, orthoLineStripColoredPipeline_, nullptr);
    if (orthoMeshPipeline_)         vkDestroyPipeline(d, orthoMeshPipeline_, nullptr);
    if (orthoMeshTransparentPipeline_) vkDestroyPipeline(d, orthoMeshTransparentPipeline_, nullptr);
    if (orthoPointListPipeline_)    vkDestroyPipeline(d, orthoPointListPipeline_, nullptr);
    if (orthoLinePipelineLayout_)   vkDestroyPipelineLayout(d, orthoLinePipelineLayout_, nullptr);
    if (litMeshPipeline_)            vkDestroyPipeline(d, litMeshPipeline_, nullptr);
    if (litMeshTransparentPipeline_) vkDestroyPipeline(d, litMeshTransparentPipeline_, nullptr);
    if (litWirePipeline_)            vkDestroyPipeline(d, litWirePipeline_, nullptr);
    if (litWireTransparentPipeline_) vkDestroyPipeline(d, litWireTransparentPipeline_, nullptr);
    if (litMeshPipelineLayout_)      vkDestroyPipelineLayout(d, litMeshPipelineLayout_, nullptr);
    if (paneLightSetLayout_)         vkDestroyDescriptorSetLayout(d, paneLightSetLayout_, nullptr);
    if (paneLightDescPool_)          vkDestroyDescriptorPool(d, paneLightDescPool_, nullptr);
    if (paneSkyPipeline_)            vkDestroyPipeline(d, paneSkyPipeline_, nullptr);
    if (paneSkyPipelineLayout_)      vkDestroyPipelineLayout(d, paneSkyPipelineLayout_, nullptr);
    if (paneSkySetLayout_)           vkDestroyDescriptorSetLayout(d, paneSkySetLayout_, nullptr);
    if (paneSkyDescPool_)            vkDestroyDescriptorPool(d, paneSkyDescPool_, nullptr);
    if (spriteDescSetLayout_)       vkDestroyDescriptorSetLayout(d, spriteDescSetLayout_, nullptr);
    for (auto& pool : spriteDescPools_) {
        if (pool) vkDestroyDescriptorPool(d, pool, nullptr);
    }
    for (auto& [t, rec] : spriteAtlasCache_) {
        destroyImage2D(ctx_.allocator(), d, rec.image);
    }
    spriteAtlasCache_.clear();
    for (auto& [g, rec] : spriteGeomCache_) {
        destroyBuffer(ctx_.allocator(), rec.vertex);
        if (rec.index.handle != VK_NULL_HANDLE) destroyBuffer(ctx_.allocator(), rec.index);
    }
    spriteGeomCache_.clear();
    for (auto& [g, entry] : lineGeomCache_) {
        for (auto& rec : entry.slots) {
            if (rec.vertex.handle != VK_NULL_HANDLE) destroyBuffer(ctx_.allocator(), rec.vertex);
            if (rec.index.handle != VK_NULL_HANDLE) destroyBuffer(ctx_.allocator(), rec.index);
            if (rec.color.handle != VK_NULL_HANDLE) destroyBuffer(ctx_.allocator(), rec.color);
            if (rec.normal.handle != VK_NULL_HANDLE) destroyBuffer(ctx_.allocator(), rec.normal);
        }
    }
    lineGeomCache_.clear();
    for (auto& b : paneLightUbos_) destroyBuffer(ctx_.allocator(), b);
    destroyImage2D(ctx_.allocator(), d, paneDepth_);
}

// ─────────────────────────────────────────────────────────────────────────────
// Lazy pipeline setup
// ─────────────────────────────────────────────────────────────────────────────

void OverlayPass::createOrthoLinePipelines() {
    VkShaderModule vertModule = createShaderModule(ctx_.device(), kOverlayVertSpv, sizeof(kOverlayVertSpv), "vkCreateShaderModule(ortho overlay.vert)");
    VkShaderModule fragModule = createShaderModule(ctx_.device(), kOverlayFragSpv, sizeof(kOverlayFragSpv), "vkCreateShaderModule(ortho overlay.frag)");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName  = "main";

    VkVertexInputBindingDescription vib{};
    vib.binding   = 0;
    vib.stride    = 3 * sizeof(float);
    vib.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription via{};
    via.location = 0;
    via.binding  = 0;
    via.format   = VK_FORMAT_R32G32B32_SFLOAT;
    via.offset   = 0;
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = 1;
    vi.pVertexBindingDescriptions      = &vib;
    vi.vertexAttributeDescriptionCount = 1;
    vi.pVertexAttributeDescriptions    = &via;

    VkPipelineInputAssemblyStateCreateInfo iaList{};
    iaList.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iaList.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    VkPipelineInputAssemblyStateCreateInfo iaStrip = iaList;
    iaStrip.topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // No depth attachment in the ortho overlay pass → depth test off.
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cbas{};
    cbas.blendEnable    = VK_FALSE;
    cbas.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments    = &cbas;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates    = dynStates;

    if (orthoLinePipelineLayout_ == VK_NULL_HANDLE) {
        // mat4 mvp (64) + vec4 color (16) + vec4 params (16) = 96, under the
        // 128B guarantee. Only overlay_point.vert declares the params tail (see
        // its header for what .x means); the line and wireframe shaders sharing
        // this layout stop at 80 and push 80, which is a legal sub-range.
        VkPushConstantRange pcRange{};
        pcRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pcRange.offset     = 0;
        pcRange.size       = 96;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcRange;
        check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &orthoLinePipelineLayout_),
              "vkCreatePipelineLayout(orthoLine)");
    }

    const VkFormat colorFmt = ctx_.swapchainFormat();
    VkPipelineRenderingCreateInfo prci{};
    prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount    = 1;
    prci.pColorAttachmentFormats = &colorFmt;
    prci.depthAttachmentFormat   = VK_FORMAT_UNDEFINED;// color-only pass

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext               = &prci;
    gpci.stageCount          = 2;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &iaList;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &ds;
    gpci.pColorBlendState    = &cb;
    gpci.pDynamicState       = &dyn;
    gpci.layout              = orthoLinePipelineLayout_;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpci, nullptr,
                                    &orthoLineListPipeline_),
          "vkCreateGraphicsPipelines(orthoLineList)");

    VkGraphicsPipelineCreateInfo gpciStrip = gpci;
    gpciStrip.pInputAssemblyState = &iaStrip;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciStrip, nullptr,
                                    &orthoLineStripPipeline_),
          "vkCreateGraphicsPipelines(orthoLineStrip)");

    // ── Vertex-colored line variants ────────────────────────────────
    // Same state, but the overlay_color shader pair and a second vertex
    // binding for the per-vertex color — mirrors the primary scene's
    // colored overlay pipelines so a GridHelper/AxesHelper looks the
    // same in a composed pane as in the main view (and as on GL).
    {
        VkShaderModule cvert = createShaderModule(ctx_.device(), kOverlayColorVertSpv, sizeof(kOverlayColorVertSpv), "vkCreateShaderModule(ortho overlay_color.vert)");
        VkShaderModule cfrag = createShaderModule(ctx_.device(), kOverlayColorFragSpv, sizeof(kOverlayColorFragSpv), "vkCreateShaderModule(ortho overlay_color.frag)");

        VkPipelineShaderStageCreateInfo cStages[2] = {stages[0], stages[1]};
        cStages[0].module = cvert;
        cStages[1].module = cfrag;

        VkVertexInputBindingDescription cvibs[2] = {vib, vib};
        cvibs[1].binding = 1;
        VkVertexInputAttributeDescription cvias[2] = {via, via};
        cvias[1].location = 1;
        cvias[1].binding  = 1;
        VkPipelineVertexInputStateCreateInfo cvi = vi;
        cvi.vertexBindingDescriptionCount   = 2;
        cvi.pVertexBindingDescriptions      = cvibs;
        cvi.vertexAttributeDescriptionCount = 2;
        cvi.pVertexAttributeDescriptions    = cvias;

        VkGraphicsPipelineCreateInfo gpciColored = gpci;
        gpciColored.pStages           = cStages;
        gpciColored.pVertexInputState = &cvi;
        check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciColored, nullptr,
                                        &orthoLineListColoredPipeline_),
              "vkCreateGraphicsPipelines(orthoLineListColored)");

        VkGraphicsPipelineCreateInfo gpciColoredStrip = gpciColored;
        gpciColoredStrip.pInputAssemblyState = &iaStrip;
        check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciColoredStrip, nullptr,
                                        &orthoLineStripColoredPipeline_),
              "vkCreateGraphicsPipelines(orthoLineStripColored)");

        vkDestroyShaderModule(ctx_.device(), cvert, nullptr);
        vkDestroyShaderModule(ctx_.device(), cfrag, nullptr);
    }

    // Identical state to the line pipelines (position-only input,
    // depth off, CULL_NONE, same layout) but TRIANGLE_LIST topology;
    // the transparent variant adds standard src-alpha blending.
    VkPipelineInputAssemblyStateCreateInfo iaTri = iaList;
    iaTri.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkGraphicsPipelineCreateInfo gpciMesh = gpci;
    gpciMesh.pInputAssemblyState = &iaTri;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciMesh, nullptr,
                                    &orthoMeshPipeline_),
          "vkCreateGraphicsPipelines(orthoMesh)");

    VkPipelineColorBlendAttachmentState cbasT = cbas;
    cbasT.blendEnable         = VK_TRUE;
    cbasT.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cbasT.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbasT.colorBlendOp        = VK_BLEND_OP_ADD;
    cbasT.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cbasT.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbasT.alphaBlendOp        = VK_BLEND_OP_ADD;
    VkPipelineColorBlendStateCreateInfo cbT = cb;
    cbT.pAttachments = &cbasT;
    VkGraphicsPipelineCreateInfo gpciMeshT = gpciMesh;
    gpciMeshT.pColorBlendState = &cbT;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciMeshT, nullptr,
                                    &orthoMeshTransparentPipeline_),
          "vkCreateGraphicsPipelines(orthoMeshTransparent)");

    vkDestroyShaderModule(ctx_.device(), vertModule, nullptr);
    vkDestroyShaderModule(ctx_.device(), fragModule, nullptr);
}

void OverlayPass::createOrthoPointPipeline() {
    if (orthoPointListPipeline_ != VK_NULL_HANDLE) return;
    // Needs the shared layout (mat4 mvp + vec4 color) created by the line
    // pipelines; build those first if this is the first overlay primitive.
    if (orthoLinePipelineLayout_ == VK_NULL_HANDLE) createOrthoLinePipelines();

    VkShaderModule vertModule = createShaderModule(ctx_.device(), kOverlayPointVertSpv, sizeof(kOverlayPointVertSpv), "vkCreateShaderModule(overlay_point.vert)");
    VkShaderModule fragModule = createShaderModule(ctx_.device(), kOverlayPointFragSpv, sizeof(kOverlayPointFragSpv), "vkCreateShaderModule(overlay_point.frag)");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName  = "main";

    // Two bindings: position (loc 0) + per-vertex color (loc 1) — the point
    // shader requires both, mirroring the colored line variants.
    VkVertexInputBindingDescription vibs[2]{};
    vibs[0].binding = 0; vibs[0].stride = 3 * sizeof(float); vibs[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    vibs[1].binding = 1; vibs[1].stride = 3 * sizeof(float); vibs[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription vias[2]{};
    vias[0].location = 0; vias[0].binding = 0; vias[0].format = VK_FORMAT_R32G32B32_SFLOAT; vias[0].offset = 0;
    vias[1].location = 1; vias[1].binding = 1; vias[1].format = VK_FORMAT_R32G32B32_SFLOAT; vias[1].offset = 0;
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = 2;
    vi.pVertexBindingDescriptions      = vibs;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions    = vias;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cbas{};
    cbas.blendEnable    = VK_FALSE;
    cbas.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments    = &cbas;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates    = dynStates;

    const VkFormat colorFmt = ctx_.swapchainFormat();
    VkPipelineRenderingCreateInfo prci{};
    prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount    = 1;
    prci.pColorAttachmentFormats = &colorFmt;
    prci.depthAttachmentFormat   = VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext               = &prci;
    gpci.stageCount          = 2;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &ds;
    gpci.pColorBlendState    = &cb;
    gpci.pDynamicState       = &dyn;
    gpci.layout              = orthoLinePipelineLayout_;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpci, nullptr,
                                    &orthoPointListPipeline_),
          "vkCreateGraphicsPipelines(orthoPointList)");

    vkDestroyShaderModule(ctx_.device(), vertModule, nullptr);
    vkDestroyShaderModule(ctx_.device(), fragModule, nullptr);
}

void OverlayPass::createLitMeshPipelines() {
    if (litMeshPipeline_ != VK_NULL_HANDLE) return;

    // ── Per-FIF light UBO + descriptor set ──────────────────────────
    // One 96-byte UBO per frame-in-flight slot: sun direction+intensity,
    // sun color, summed ambient, hemisphere sky, ground and up. Written each
    // pane record (the frame's fence wait guarantees the slot is free),
    // bound once here.
    {
        VkDescriptorSetLayoutBinding b{};
        b.binding         = 0;
        b.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1;
        dslci.pBindings    = &b;
        check(vkCreateDescriptorSetLayout(ctx_.device(), &dslci, nullptr, &paneLightSetLayout_),
              "vkCreateDescriptorSetLayout(paneLight)");

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, framesInFlight_};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight_;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &ps;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &paneLightDescPool_),
              "vkCreateDescriptorPool(paneLight)");

        paneLightUbos_.resize(framesInFlight_);
        paneLightSets_.resize(framesInFlight_, VK_NULL_HANDLE);
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            paneLightUbos_[f] = createBuffer(
                    ctx_.allocator(), ctx_.device(), 6 * 4 * sizeof(float),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    VMA_MEMORY_USAGE_AUTO,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);

            VkDescriptorSetAllocateInfo asi{};
            asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            asi.descriptorPool     = paneLightDescPool_;
            asi.descriptorSetCount = 1;
            asi.pSetLayouts        = &paneLightSetLayout_;
            check(vkAllocateDescriptorSets(ctx_.device(), &asi, &paneLightSets_[f]),
                  "vkAllocateDescriptorSets(paneLight)");

            VkDescriptorBufferInfo bi{paneLightUbos_[f].handle, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{};
            w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet          = paneLightSets_[f];
            w.dstBinding      = 0;
            w.descriptorCount = 1;
            w.descriptorType  = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo     = &bi;
            vulkan::updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
        }
    }

    // ── Pipeline layout: 128-byte PC + the light set ────────────────
    {
        VkPushConstantRange pcRange{};// mvp(64) + 3 normal-matrix vec4 (48) + color(16)
        pcRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pcRange.offset     = 0;
        pcRange.size       = 128;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &paneLightSetLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcRange;
        check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &litMeshPipelineLayout_),
              "vkCreatePipelineLayout(litMesh)");
    }

    VkShaderModule vertModule = createShaderModule(ctx_.device(), kOverlayMeshLitVertSpv, sizeof(kOverlayMeshLitVertSpv), "vkCreateShaderModule(overlay_mesh_lit.vert)");
    VkShaderModule fragModule = createShaderModule(ctx_.device(), kOverlayMeshLitFragSpv, sizeof(kOverlayMeshLitFragSpv), "vkCreateShaderModule(overlay_mesh_lit.frag)");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName  = "main";

    // position (loc 0, binding 0) + normal (loc 1, binding 1).
    VkVertexInputBindingDescription vibs[2]{};
    vibs[0].binding = 0; vibs[0].stride = 3 * sizeof(float); vibs[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    vibs[1].binding = 1; vibs[1].stride = 3 * sizeof(float); vibs[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription vias[2]{};
    vias[0].location = 0; vias[0].binding = 0; vias[0].format = VK_FORMAT_R32G32B32_SFLOAT; vias[0].offset = 0;
    vias[1].location = 1; vias[1].binding = 1; vias[1].format = VK_FORMAT_R32G32B32_SFLOAT; vias[1].offset = 0;
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = 2;
    vi.pVertexBindingDescriptions      = vibs;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions    = vias;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    // CULL_NONE like the flat mesh path — Side::Double materials (the ground
    // plane) are the norm in preview content; the shader flips N on back faces.
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Real depth, unlike every other overlay pipeline: the pane clears its
    // own D32 rect and the meshes occlude each other with the PREVIEW
    // camera's depth — the flat path's painter's order shows the wrong
    // object in front whenever the scene isn't drawn back-to-front, which
    // a scene graph walk never guarantees. Plain forward Z (clear 1.0,
    // LESS_OR_EQUAL): the pane is self-contained, so reverse-Z buys nothing
    // and the zfix remap already lands GL clip z in [0,1].
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp   = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cbas{};
    cbas.blendEnable    = VK_FALSE;
    cbas.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments    = &cbas;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates    = dynStates;

    const VkFormat colorFmt = ctx_.swapchainFormat();
    VkPipelineRenderingCreateInfo prci{};
    prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount    = 1;
    prci.pColorAttachmentFormats = &colorFmt;
    prci.depthAttachmentFormat   = VK_FORMAT_D32_SFLOAT;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext               = &prci;
    gpci.stageCount          = 2;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &ds;
    gpci.pColorBlendState    = &cb;
    gpci.pDynamicState       = &dyn;
    gpci.layout              = litMeshPipelineLayout_;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpci, nullptr,
                                    &litMeshPipeline_),
          "vkCreateGraphicsPipelines(litMesh)");

    // Transparent variant: standard src-alpha blend, depth-test on but
    // write OFF so overlapping transparent surfaces don't punch holes in
    // each other (they draw after every opaque, in scene order).
    VkPipelineDepthStencilStateCreateInfo dsT = ds;
    dsT.depthWriteEnable = VK_FALSE;
    VkPipelineColorBlendAttachmentState cbasT = cbas;
    cbasT.blendEnable         = VK_TRUE;
    cbasT.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cbasT.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbasT.colorBlendOp        = VK_BLEND_OP_ADD;
    cbasT.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cbasT.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbasT.alphaBlendOp        = VK_BLEND_OP_ADD;
    VkPipelineColorBlendStateCreateInfo cbT = cb;
    cbT.pAttachments = &cbasT;
    VkGraphicsPipelineCreateInfo gpciT = gpci;
    gpciT.pDepthStencilState = &dsT;
    gpciT.pColorBlendState   = &cbT;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciT, nullptr,
                                    &litMeshTransparentPipeline_),
          "vkCreateGraphicsPipelines(litMeshTransparent)");

    // Wireframe variants: the same two, rasterizing triangle edges. Every
    // edge, front and back (CULL_NONE), as GL draws a wireframe: as lines,
    // which nothing culls. The deferred path's wireframe overlay does too.
    VkPipelineRasterizationStateCreateInfo rsW = rs;
    rsW.polygonMode = VK_POLYGON_MODE_LINE;
    VkGraphicsPipelineCreateInfo gpciW = gpci;
    gpciW.pRasterizationState = &rsW;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciW, nullptr,
                                    &litWirePipeline_),
          "vkCreateGraphicsPipelines(litWire)");
    VkGraphicsPipelineCreateInfo gpciWT = gpciT;
    gpciWT.pRasterizationState = &rsW;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpciWT, nullptr,
                                    &litWireTransparentPipeline_),
          "vkCreateGraphicsPipelines(litWireTransparent)");

    vkDestroyShaderModule(ctx_.device(), vertModule, nullptr);
    vkDestroyShaderModule(ctx_.device(), fragModule, nullptr);
}

void OverlayPass::setPaneEnvironment(VkImageView view, VkSampler sampler, float exposure) {
    paneEnvView_     = view;
    paneEnvSampler_  = sampler;
    paneEnvExposure_ = exposure;
}

void OverlayPass::setPaneShading(uint32_t toneMapMode, float lightScale) {
    paneToneMapMode_ = toneMapMode;
    paneLightScale_  = lightScale;
}

namespace {
    // The materials GL lights; any other draws in its own colour.
    bool materialTakesLight(const Material* mat) {
        return dynamic_cast<const MeshStandardMaterial*>(mat) ||
               dynamic_cast<const MeshPhongMaterial*>(mat) ||
               dynamic_cast<const MeshLambertMaterial*>(mat) ||
               dynamic_cast<const MeshToonMaterial*>(mat);
    }
}// namespace

const Mesh* OverlayPass::litMeshInLastRecord() const {
    for (const auto& md : scratch_->meshes) {
        if (materialTakesLight(md.mesh->material().get())) return md.mesh;
    }
    return nullptr;
}

void OverlayPass::createPaneSkyPipeline() {
    if (paneSkyPipeline_ != VK_NULL_HANDLE) return;

    {
        VkDescriptorSetLayoutBinding b{};
        b.binding         = 0;
        b.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.descriptorCount = 1;
        b.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1;
        dslci.pBindings    = &b;
        check(vkCreateDescriptorSetLayout(ctx_.device(), &dslci, nullptr, &paneSkySetLayout_),
              "vkCreateDescriptorSetLayout(paneSky)");

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, framesInFlight_};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = framesInFlight_;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &ps;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &paneSkyDescPool_),
              "vkCreateDescriptorPool(paneSky)");

        paneSkySets_.resize(framesInFlight_, VK_NULL_HANDLE);
        paneSkyWrittenSerial_.resize(framesInFlight_, 0);
        for (uint32_t f = 0; f < framesInFlight_; ++f) {
            VkDescriptorSetAllocateInfo asi{};
            asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            asi.descriptorPool     = paneSkyDescPool_;
            asi.descriptorSetCount = 1;
            asi.pSetLayouts        = &paneSkySetLayout_;
            check(vkAllocateDescriptorSets(ctx_.device(), &asi, &paneSkySets_[f]),
                  "vkAllocateDescriptorSets(paneSky)");
        }
    }

    {
        VkPushConstantRange pcRange{};// invVP(64) + rect(16) + params(16)
        pcRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        pcRange.offset     = 0;
        pcRange.size       = 96;
        VkPipelineLayoutCreateInfo plci{};
        plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount         = 1;
        plci.pSetLayouts            = &paneSkySetLayout_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges    = &pcRange;
        check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &paneSkyPipelineLayout_),
              "vkCreatePipelineLayout(paneSky)");
    }

    VkShaderModule vertModule = createShaderModule(ctx_.device(), kOverlayFullscreenVertSpv, sizeof(kOverlayFullscreenVertSpv), "vkCreateShaderModule(overlay_fullscreen.vert for overlay_pane_sky)");
    VkShaderModule fragModule = createShaderModule(ctx_.device(), kOverlayPaneSkyFragSpv, sizeof(kOverlayPaneSkyFragSpv), "vkCreateShaderModule(overlay_pane_sky.frag)");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName  = "main";

    VkPipelineVertexInputStateCreateInfo vi{};// fullscreen triangle: no buffers
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Runs inside the lit pane's scope, so the depth format must be declared
    // — but the sky neither tests nor writes it (meshes overdraw the sky by
    // depth-testing against the cleared far plane, not the other way round).
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cbas{};
    cbas.blendEnable    = VK_FALSE;
    cbas.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments    = &cbas;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates    = dynStates;

    const VkFormat colorFmt = ctx_.swapchainFormat();
    VkPipelineRenderingCreateInfo prci{};
    prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount    = 1;
    prci.pColorAttachmentFormats = &colorFmt;
    prci.depthAttachmentFormat   = VK_FORMAT_D32_SFLOAT;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext               = &prci;
    gpci.stageCount          = 2;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &ds;
    gpci.pColorBlendState    = &cb;
    gpci.pDynamicState       = &dyn;
    gpci.layout              = paneSkyPipelineLayout_;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpci, nullptr,
                                    &paneSkyPipeline_),
          "vkCreateGraphicsPipelines(paneSky)");

    vkDestroyShaderModule(ctx_.device(), vertModule, nullptr);
    vkDestroyShaderModule(ctx_.device(), fragModule, nullptr);
}

void OverlayPass::ensurePaneDepth(VkCommandBuffer cb) {
    const VkExtent2D ext = ctx_.swapchainExtent();
    if (paneDepth_.image != VK_NULL_HANDLE &&
        paneDepth_.width == ext.width && paneDepth_.height == ext.height) {
        // Same image as last pane record — the previous frame's depth writes
        // may still be executing (frames overlap), so fence this frame's
        // loadOp CLEAR behind them. Pure execution+memory dependency, no
        // layout change.
        VkImageMemoryBarrier2 bar{};
        bar.sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        bar.srcStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        bar.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        bar.dstStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        bar.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        bar.oldLayout     = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        bar.newLayout     = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        bar.image         = paneDepth_.image;
        bar.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        bar.subresourceRange.levelCount = 1;
        bar.subresourceRange.layerCount = 1;
        VkDependencyInfo dep{};
        dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers    = &bar;
        vkCmdPipelineBarrier2(cb, &dep);
        return;
    }

    // Extent changed (or first use). The old image may be referenced by
    // in-flight command buffers — retire it on the frame-serial queue.
    if (paneDepth_.image != VK_NULL_HANDLE) {
        retireFn_(std::move(paneDepth_));
        paneDepth_ = {};
    }

    paneDepth_.width  = ext.width;
    paneDepth_.height = ext.height;
    paneDepth_.format = VK_FORMAT_D32_SFLOAT;
    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = VK_FORMAT_D32_SFLOAT;
    ici.extent        = {ext.width, ext.height, 1};
    ici.mipLevels     = 1;
    ici.arrayLayers   = 1;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    check(vmaCreateImage(ctx_.allocator(), &ici, &aci, &paneDepth_.image, &paneDepth_.alloc, nullptr),
          "vmaCreateImage(paneDepth)");

    VkImageViewCreateInfo vci{};
    vci.sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image    = paneDepth_.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format   = VK_FORMAT_D32_SFLOAT;
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    vci.subresourceRange.levelCount = 1;
    vci.subresourceRange.layerCount = 1;
    check(vulkan::createImageView(ctx_.device(), &vci, nullptr, &paneDepth_.view),
          "vulkan::createImageView(paneDepth)");
    ctx_.setObjectName(paneDepth_.image, "overlay pane depth");

    VkImageMemoryBarrier2 toDepth{};
    toDepth.sType         = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    toDepth.srcStageMask  = VK_PIPELINE_STAGE_2_NONE;
    toDepth.dstStageMask  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    toDepth.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    toDepth.oldLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    toDepth.newLayout     = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    toDepth.image         = paneDepth_.image;
    toDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toDepth.subresourceRange.levelCount = 1;
    toDepth.subresourceRange.layerCount = 1;
    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers    = &toDepth;
    vkCmdPipelineBarrier2(cb, &dep);
}

void OverlayPass::createSpriteOverlayPipeline() {
    if (overlaySpritePipeline_ != VK_NULL_HANDLE) return;

    VkDescriptorSetLayoutBinding b{};
    b.binding         = 0;
    b.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    b.descriptorCount = 1;
    b.stageFlags      = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings    = &b;
    check(vkCreateDescriptorSetLayout(ctx_.device(), &dslci, nullptr, &spriteDescSetLayout_),
          "vkCreateDescriptorSetLayout(spriteOverlay)");

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pcRange.offset     = 0;
    pcRange.size       = 128;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 1;
    plci.pSetLayouts            = &spriteDescSetLayout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges    = &pcRange;
    check(vkCreatePipelineLayout(ctx_.device(), &plci, nullptr, &spritePipelineLayout_),
          "vkCreatePipelineLayout(spriteOverlay)");

    // Per-frame-in-flight descriptor pool. Reset before each ortho
    // overlay record so the prior frame's allocations return to the
    // pool without per-set vkFreeDescriptorSets calls.
    for (uint32_t f = 0; f < framesInFlight_; ++f) {
        VkDescriptorPoolSize ps{};
        ps.type            = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        ps.descriptorCount = kMaxSpritesPerFrame;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = kMaxSpritesPerFrame;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes    = &ps;
        check(vkCreateDescriptorPool(ctx_.device(), &dpci, nullptr, &spriteDescPools_[f]),
              "vkCreateDescriptorPool(spriteOverlay)");
    }

    VkShaderModule vert = createShaderModule(ctx_.device(), kOverlaySpriteVertSpv, sizeof(kOverlaySpriteVertSpv), "vkCreateShaderModule(overlay_sprite.vert)");
    VkShaderModule frag = createShaderModule(ctx_.device(), kOverlaySpriteFragSpv, sizeof(kOverlaySpriteFragSpv), "vkCreateShaderModule(overlay_sprite.frag)");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage  = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName  = "main";
    stages[1].sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage  = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName  = "main";

    // Sprite's InterleavedBuffer: 5 floats per vertex (pos.xyz at 0..2,
    // uv.xy at 3..4). One binding, two attributes.
    VkVertexInputBindingDescription vib{};
    vib.binding   = 0;
    vib.stride    = 5 * sizeof(float);
    vib.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription vias[2]{};
    vias[0].location = 0; vias[0].binding = 0;
    vias[0].format   = VK_FORMAT_R32G32B32_SFLOAT;
    vias[0].offset   = 0;
    vias[1].location = 1; vias[1].binding = 0;
    vias[1].format   = VK_FORMAT_R32G32_SFLOAT;
    vias[1].offset   = 3 * sizeof(float);
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType                           = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount   = 1;
    vi.pVertexBindingDescriptions      = &vib;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions    = vias;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType    = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount  = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType       = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode    = VK_CULL_MODE_NONE;
    rs.frontFace   = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth   = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType                = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType            = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable  = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;

    // Standard non-premultiplied alpha.
    VkPipelineColorBlendAttachmentState cbas{};
    cbas.blendEnable         = VK_TRUE;
    cbas.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cbas.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbas.colorBlendOp        = VK_BLEND_OP_ADD;
    cbas.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cbas.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cbas.alphaBlendOp        = VK_BLEND_OP_ADD;
    cbas.colorWriteMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments    = &cbas;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                   VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates    = dynStates;

    // Dynamic rendering — color attachment only, no depth attachment.
    // HUD draws after the existing overlay pass so the swapchain has
    // already been transitioned through COLOR_ATTACHMENT_OPTIMAL.
    const VkFormat colorFmt = ctx_.swapchainFormat();
    VkPipelineRenderingCreateInfo prci{};
    prci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount    = 1;
    prci.pColorAttachmentFormats = &colorFmt;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext               = &prci;
    gpci.stageCount          = 2;
    gpci.pStages             = stages;
    gpci.pVertexInputState   = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState      = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState   = &ms;
    gpci.pDepthStencilState  = &ds;
    gpci.pColorBlendState    = &cb;
    gpci.pDynamicState       = &dyn;
    gpci.layout              = spritePipelineLayout_;
    check(vkCreateGraphicsPipelines(ctx_.device(), ctx_.pipelineCache(), 1, &gpci, nullptr,
                                    &overlaySpritePipeline_),
          "vkCreateGraphicsPipelines(overlaySprite)");

    vkDestroyShaderModule(ctx_.device(), vert, nullptr);
    vkDestroyShaderModule(ctx_.device(), frag, nullptr);
}

// ─────────────────────────────────────────────────────────────────────────────
// Atlas / geometry cache helpers
// ─────────────────────────────────────────────────────────────────────────────

const OverlayPass::SpriteAtlasRec*
OverlayPass::ensureSpriteAtlasTexture(const std::shared_ptr<Texture>& texSp,
                                      VkCommandBuffer cb) {
    if (!texSp) return nullptr;
    const Texture* tex = texSp.get();
    Image& img = const_cast<Texture*>(tex)->image();
    const uint32_t w = img.width();
    const uint32_t h = img.height();
    if (w == 0 || h == 0) return nullptr;

    const unsigned int curVersion = tex->version();
    auto it = spriteAtlasCache_.find(tex);
    if (it != spriteAtlasCache_.end()) {
        SpriteAtlasRec& rec = it->second;
        const bool stale = rec.liveCheck.expired() ||
                           rec.liveCheck.lock().get() != tex ||
                           rec.textureVersion != curVersion ||
                           rec.width != w || rec.height != h;
        if (!stale) return &rec;
        // Lookup-only mode (inside the render-pass instance): an upload
        // can't be recorded here. record()'s pre-pass hoist has already
        // ensured every atlas in this frame's draw list.
        if (cb == VK_NULL_HANDLE) return nullptr;
        // Stale (e.g. a TextSprite re-rasterized — ammo counters etc., the
        // hottest UI churn path). Retire the old atlas image to the renderer's
        // frame-serial queue rather than draining the whole device: sprite
        // descriptor sets are allocated per-frame from reset pools, so the only
        // hazard is the image being sampled by an in-flight frame, which the
        // retire delay covers.
        retireFn_(std::move(rec.image));
        spriteAtlasCache_.erase(it);
    } else if (cb == VK_NULL_HANDLE) {
        return nullptr;// lookup-only, never uploaded
    }

    // TextSprite / Font::rasterize emits RGBA8. Other sprite atlases
    // (image-file loaded textures) usually do too. Anything else
    // we don't bother supporting here — the user can manually
    // upload via the bindless texture path before render().
    std::vector<std::uint8_t> rgba;
    const size_t pixels = static_cast<size_t>(w) * h;
    try {
        auto& src = img.data<unsigned char>();
        if (src.size() == pixels * 4) {
            rgba.assign(src.begin(), src.end());
        } else if (src.size() == pixels * 3) {
            rgba.resize(pixels * 4);
            for (size_t i = 0; i < pixels; ++i) {
                rgba[i*4+0] = src[i*3+0];
                rgba[i*4+1] = src[i*3+1];
                rgba[i*4+2] = src[i*3+2];
                rgba[i*4+3] = 255u;
            }
        } else {
            return nullptr;
        }
    } catch (const std::bad_variant_access&) {
        return nullptr;
    }

    // Match GL's colorSpace→format rule (`isSrgb = colorSpace
    // == sRGB`): ONLY an explicitly sRGB-tagged texture gets hardware
    // sRGB decode on sample. Linear AND NoColorSpace are sampled raw.
    // The TextSprite glyph atlas is NoColorSpace but Font::rasterize
    // bakes LINEAR bytes (color.r*255) into it — so it must be sampled
    // raw (UNORM), and overlay_sprite.frag applies the linear→sRGB
    // output encode for the UNORM swapchain. (Was: NoColorSpace fell
    // to SRGB here → double sRGB decode → dark non-white text.)
    const bool srgb = tex->colorSpace == ColorSpace::sRGB;
    const VkFormat fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB
                              : VK_FORMAT_R8G8B8A8_UNORM;

    // The texture's own filters and wrap modes, and a mip chain under GL's
    // rule (GLTextures: generateMipmaps and a mipmap min filter), so a sprite
    // is sampled as GLRenderer samples it: a Nearest checker stays crisp, and
    // a glyph atlas (64 px a line) drawn as 8 px HUD text is trilinear.
    //
    // The chain is built here, area-weighted, not blitted on the GPU. A glyph
    // atlas is odd-sized (594 x 87, say), and halving 87 -> 43 -> 21 -> 10 with
    // a bilinear blit takes two texels of every 2.02 to 2.1: it skips rows, a
    // few more per level, and small text lost its horizontal strokes ("HDG"
    // read "I IDG"). Channels are averaged apart, as glGenerateMipmap and the
    // blit both do; the glyph atlas has one colour in every texel and its
    // coverage in alpha, so its RGB is the same at every level.
    const Filter minF = tex->minFilter;
    const bool mipped = tex->generateMipmaps && minF != Filter::Nearest && minF != Filter::Linear;
    std::vector<std::vector<std::uint8_t>> levels;
    if (mipped) {
        levels = bcn::buildMipChainRGBA8Area(rgba.data(), static_cast<int>(w),
                                             static_cast<int>(h), srgb);
    }
    levels.insert(levels.begin(), std::move(rgba));
    const VkFilter magFilter = tex->magFilter == Filter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    const VkFilter minFilter = (minF == Filter::Nearest || minF == Filter::NearestMipmapNearest ||
                                minF == Filter::NearestMipmapLinear)
                                       ? VK_FILTER_NEAREST
                                       : VK_FILTER_LINEAR;
    const VkSamplerMipmapMode mipmapMode =
            (minF == Filter::NearestMipmapLinear || minF == Filter::LinearMipmapLinear)
                    ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                    : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    auto wrap = [](TextureWrapping t) {
        switch (t) {
            case TextureWrapping::ClampToEdge:
                return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            case TextureWrapping::MirroredRepeat:
                return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            default:
                return VK_SAMPLER_ADDRESS_MODE_REPEAT;
        }
    };

    char spriteName[64];
    std::snprintf(spriteName, sizeof(spriteName),
                  "spriteAtlas[%p]", static_cast<const void*>(tex));
    Image2D up = uploadFn_(
            cb,
            w, h, fmt,
            levels,
            magFilter, minFilter, mipmapMode,
            wrap(tex->wrapS),
            wrap(tex->wrapT),
            spriteName);

    SpriteAtlasRec rec{};
    rec.image          = up;
    rec.textureVersion = curVersion;
    rec.width          = w;
    rec.height         = h;
    rec.liveCheck      = std::weak_ptr<Texture>(texSp);
    auto [ins, _] = spriteAtlasCache_.emplace(tex, std::move(rec));
    return &ins->second;
}

const OverlayPass::SpriteGeomRec*
OverlayPass::ensureSpriteGeometryUploaded(const BufferGeometry* geom) {
    if (!geom) return nullptr;
    // Sprite's geometry uses one InterleavedBuffer (5 floats /
    // vertex: pos.xyz at 0..2, uv.xy at 3..4). Pull the underlying
    // shared array via the interleaved attribute, not the position
    // attribute's stride-aware accessor, so we upload the full
    // interleaved 5-float layout the pipeline's vertex input
    // expects.
    auto* posAttr = geom->getAttribute<float>("position");
    const auto* idxAttr = geom->getIndex();
    const auto* posIB = posAttr ? dynamic_cast<const InterleavedBufferAttribute*>(posAttr) : nullptr;
    // What an edit moves: the shared buffer's version, or the position's, the uv's or the index's own
    // (a uv animation calls needsUpdate() on whichever of them it wrote through).
    unsigned int version = 0;
    if (posIB && idxAttr) {
        version = posIB->revision() + posIB->data->revision() + idxAttr->revision();
        if (const auto* uvAttr = geom->getAttribute<float>("uv")) version += uvAttr->revision();
    }
    auto it = spriteGeomCache_.find(geom);
    if (it != spriteGeomCache_.end() && (it->second.geomId != geom->id || it->second.version != version)) {
        // Recycled pointer: this address was a DIFFERENT geometry whose
        // buffers we still hold (same hazard the line cache guards against).
        // Or the same geometry, edited since it was uploaded: its frames in
        // flight still read these buffers, so they are retired and the
        // geometry uploaded again below.
        retireBuffer(it->second.vertex);
        retireBuffer(it->second.index);
        spriteGeomCache_.erase(it);
        it = spriteGeomCache_.end();
    }
    if (it != spriteGeomCache_.end()) {
        it->second.lastTouch = overlayFrameCounter_;
        return &it->second;
    }

    if (!posIB || !idxAttr) return nullptr;
    const auto& packed = posIB->data->array();
    if (packed.empty()) return nullptr;

    SpriteGeomRec rec{};
    const VkDeviceSize vbSize = packed.size() * sizeof(float);
    rec.vertex = createBuffer(
            ctx_.allocator(), ctx_.device(), vbSize,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    uploadHostVisible(ctx_.allocator(), rec.vertex, packed.data(), vbSize);

    const auto& indices = idxAttr->array();
    std::vector<uint32_t> idx32(indices.size());
    for (size_t i = 0; i < indices.size(); ++i) {
        idx32[i] = static_cast<uint32_t>(indices[i]);
    }
    const VkDeviceSize ibSize = idx32.size() * sizeof(uint32_t);
    rec.index = createBuffer(
            ctx_.allocator(), ctx_.device(), ibSize,
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    uploadHostVisible(ctx_.allocator(), rec.index, idx32.data(), ibSize);
    rec.indexCount = static_cast<uint32_t>(idx32.size());
    rec.geomId     = geom->id;
    rec.version    = version;
    rec.lastTouch  = overlayFrameCounter_;

    auto [ins, _] = spriteGeomCache_.emplace(geom, std::move(rec));
    return &ins->second;
}

const LineRec*
OverlayPass::ensureLineGeometryUploaded(const BufferGeometry* geom) {
    if (!geom) return nullptr;
    auto posAttr = geom->getAttribute<float>("position");
    if (!posAttr || posAttr->count() == 0) return nullptr;
    auto* idxAttr = geom->getIndex();
    // Optional per-vertex color, used by AxesHelper-style overlays.
    // Untyped so a narrowed (compressAttributes) color still counts; the
    // uploads below widen it through a FloatAttributeView.
    const auto* colAttr = geom->getAttribute("color");
    // Optional normal, bound only by the lit split-screen pane's mesh path.
    // Typed float on purpose: a compressAttributes-narrowed normal is
    // oct-snorm16x2 — two components an unaware widen would hand the shader
    // as a broken vec3 — so a narrowed geometry simply falls back to the flat
    // unlit pipeline instead of shading with garbage normals.
    const auto* nrmAttr = geom->getAttribute<float>("normal");

    const uint32_t posVer = posAttr->revision();
    const uint32_t idxVer = (idxAttr && idxAttr->count() > 0) ? idxAttr->revision() : 0u;
    const uint32_t colVer = (colAttr && colAttr->count() > 0) ? colAttr->revision() : 0u;
    const uint32_t nrmVer = (nrmAttr && nrmAttr->count() > 0) ? nrmAttr->revision() : 0u;

    auto upToDate = [&](const LineRec& rec) {
        return rec.vertex.handle != VK_NULL_HANDLE &&
               rec.positionVersion == posVer &&
               rec.indexVersion    == idxVer &&
               rec.colorVersion    == colVer &&
               rec.normalVersion   == nrmVer;
    };
    auto retireRec = [&](LineRec& rec) {
        retireBuffer(rec.vertex);
        retireBuffer(rec.index);
        retireBuffer(rec.color);
        retireBuffer(rec.normal);
    };
    // Host-visible buffer of at least `bytes`, reused when it fits.
    auto fit = [&](Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage) {
        if (b.handle != VK_NULL_HANDLE && bytes <= b.size) return;
        retireBuffer(b);
        b = createBuffer(ctx_.allocator(), ctx_.device(), bytes, usage,
                         VMA_MEMORY_USAGE_AUTO,
                         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
    };
    // Writes every attribute into `rec`, whose buffers no in-flight frame
    // reads (a fresh record, or this frame slot's own).
    auto write = [&](LineRec& rec) {
        const auto& posArr = posAttr->array();
        const VkDeviceSize vbBytes = posArr.size() * sizeof(float);
        fit(rec.vertex, vbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
        uploadHostVisible(ctx_.allocator(), rec.vertex, posArr.data(), vbBytes);
        rec.vertexCount     = static_cast<uint32_t>(posAttr->count());
        rec.positionVersion = posVer;

        if (idxAttr && idxAttr->count() > 0) {
            const auto& indices = idxAttr->array();
            const VkDeviceSize ibBytes = indices.size() * sizeof(unsigned int);
            fit(rec.index, ibBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
            uploadHostVisible(ctx_.allocator(), rec.index, indices.data(), ibBytes);
            rec.indexCount = static_cast<uint32_t>(indices.size());
        } else {
            retireBuffer(rec.index);
            rec.indexCount = 0;
        }
        rec.indexVersion = idxVer;

        if (colAttr && colAttr->count() > 0) {
            FloatAttributeView colView(colAttr);
            const VkDeviceSize cbBytes = colView.size() * sizeof(float);
            fit(rec.color, cbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            uploadHostVisible(ctx_.allocator(), rec.color, colView.data(), cbBytes);
        } else {
            retireBuffer(rec.color);
        }
        rec.colorVersion = colVer;

        if (nrmAttr && nrmAttr->count() > 0) {
            const auto& nrmArr = nrmAttr->array();
            const VkDeviceSize nbBytes = nrmArr.size() * sizeof(float);
            fit(rec.normal, nbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
            uploadHostVisible(ctx_.allocator(), rec.normal, nrmArr.data(), nbBytes);
        } else {
            retireBuffer(rec.normal);
        }
        rec.normalVersion = nrmVer;
    };

    auto it = lineGeomCache_.find(geom);
    if (it != lineGeomCache_.end() && it->second.geomId != geom->id) {
        // Recycled pointer: this address was a DIFFERENT geometry whose
        // buffers we still hold. Retire them and re-upload from scratch
        // (the version fields would otherwise alias — both at 0).
        for (auto& rec : it->second.slots) retireRec(rec);
        lineGeomCache_.erase(it);
        it = lineGeomCache_.end();
    }
    if (it == lineGeomCache_.end()) {
        LineCacheEntry entry;
        entry.geomId = geom->id;
        entry.slots.resize(1);
        write(entry.slots[0]);
        entry.lastTouch = overlayFrameCounter_;
        return &lineGeomCache_.emplace(geom, std::move(entry)).first->second.slots[0];
    }

    auto& entry = it->second;
    entry.lastTouch = overlayFrameCounter_;
    if (entry.slots.size() == 1) {
        if (upToDate(entry.slots[0])) return &entry.slots[0];
        // First change since the first upload: every frame in flight may be
        // reading the shared set, so it is retired and the geometry gets a
        // set per frame slot.
        retireRec(entry.slots[0]);
        entry.slots.assign(framesInFlight_, {});
    }
    auto& rec = entry.slots[recordFrame_ % entry.slots.size()];
    if (!upToDate(rec)) write(rec);
    return &rec;
}

// ─────────────────────────────────────────────────────────────────────────────
// Main record entry point
// ─────────────────────────────────────────────────────────────────────────────

void OverlayPass::beginFrame(uint32_t frame) {
    spriteSetsUsed_ = 0;
    // Nothing to free before the first overlay of the program made the pools.
    if (frame >= spriteDescPools_.size() || spriteDescPools_[frame] == VK_NULL_HANDLE) return;
    // Safe because the caller has waited on this slot's fence: the sets of
    // the slot's last frame are bound on no command buffer in flight.
    check(vkResetDescriptorPool(ctx_.device(), spriteDescPools_[frame], 0),
          "vkResetDescriptorPool(sprite)");
}

void OverlayPass::record(VkCommandBuffer cb, uint32_t frame, uint32_t imageIndex,
                          Object3D& scene, const std::vector<Sprite*>& sprites,
                          Camera& camera, bool screenSpaceOnly,
                          uint32_t regionX, uint32_t regionY,
                          uint32_t regionW, uint32_t regionH) {
    // Lazy pipeline setup on first HUD overlay of the program.
    if (overlaySpritePipeline_ == VK_NULL_HANDLE) {
        createSpriteOverlayPipeline();
    }
    // Ensure scene + camera matrices are current — the user's HUD
    // class typically only updates the camera's projection on
    // resize and the sprite positions per-frame; matrixWorld
    // computation here keeps us self-contained (no implicit
    // requirement that the user call updateMatrixWorld).
    //
    // Not for the screen-space auto-overlay (screenSpaceOnly, from
    // VulkanCoreFrame.cpp): it ends the deferred frame, on the scene
    // ensureSceneBuilt brought current earlier in the same render(), and a walk
    // visits every node even when nothing moved. Not forced elsewhere: change
    // detection keeps the graph just as current. The camera stays forced — it
    // is one node, and a HUD camera is commonly mutated after the main render
    // without its dirty flag being set.
    // (tests/core/MatrixWorldForceEquivalence_test.cpp pins the equivalence.)
    if (!screenSpaceOnly) scene.updateMatrixWorld();
    camera.updateMatrixWorld(true);

    // Draw-list types live on the reused scratch (see OverlayRecordScratch);
    // alias them so the collection code below reads unchanged.
    using SpriteDraw    = OverlayRecordScratch::SpriteDraw;
    using OrthoLineDraw = OverlayRecordScratch::OrthoLineDraw;
    using OrthoMeshDraw = OverlayRecordScratch::OrthoMeshDraw;
    using OrthoPointDraw = OverlayRecordScratch::OrthoPointDraw;

    recordFrame_ = frame;

    // Advance the overlay-frame clock and evict line/mesh geometry
    // buffers untouched for longer than the in-flight window. Overlays
    // that rebuild transient geometry every frame (e.g. a detection
    // box overlay calling makeBoxLines per detection) would otherwise
    // leave a dead cache entry per geometry forever. The margin (>
    // frames-in-flight) guarantees no evicted buffer is still
    // referenced by an in-flight command buffer.
    ++overlayFrameCounter_;
    if (overlayFrameCounter_ > 8) {
        const uint64_t cutoff = overlayFrameCounter_ - 8;
        for (auto it = lineGeomCache_.begin(); it != lineGeomCache_.end();) {
            if (it->second.lastTouch < cutoff) {
                for (auto& rec : it->second.slots) {
                    retireBuffer(rec.vertex);
                    retireBuffer(rec.index);
                    retireBuffer(rec.color);
                    retireBuffer(rec.normal);
                }
                it = lineGeomCache_.erase(it);
            } else {
                ++it;
            }
        }
        // Same sweep, same cutoff, for the Sprite quad cache — a HUD that
        // creates and drops TextSprites (or any Sprite) otherwise accumulates
        // two VMA allocations per sprite for the lifetime of the renderer.
        for (auto it = spriteGeomCache_.begin(); it != spriteGeomCache_.end();) {
            if (it->second.lastTouch < cutoff) {
                retireBuffer(it->second.vertex);
                retireBuffer(it->second.index);
                it = spriteGeomCache_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // An atlas whose Texture has died is never looked up again (a new Texture
    // at the same address fails liveCheck and uploads its own), so without
    // this its image would live until the renderer is destroyed.
    for (auto it = spriteAtlasCache_.begin(); it != spriteAtlasCache_.end();) {
        if (it->second.liveCheck.expired()) {
            retireFn_(std::move(it->second.image));
            it = spriteAtlasCache_.erase(it);
        } else {
            ++it;
        }
    }

    // Collect visible sprites, from the renderer's census of the scene: hidden
    // subtrees are out the same way the deferred scene walk leaves them out,
    // and a scene with no sprite pays nothing here. effWorld captures the
    // world matrix used for the draw — for screenSpace sprites we
    // synthesise this from screenAnchor + viewport + position
    // instead of using sp->matrixWorld (which carries the user's
    // 3D placement, irrelevant in screen-space mode).
    const VkExtent2D extEarly = ctx_.swapchainExtent();
    auto& draws = scratch_->sprites;
    draws.clear();
    for (Sprite* sp : sprites) {
        if (screenSpaceOnly && !sp->screenSpace) continue;
        if (!sp->layers.test(camera.layers)) continue;
        auto mat = sp->material();
        if (!mat || !mat->visible) continue;
        auto* mm = dynamic_cast<MaterialWithMap*>(mat.get());
        if (!mm || !mm->map) continue;
        SpriteDraw d;
        d.sprite = sp;
        d.atlas  = mm->map;
        if (auto* mc = dynamic_cast<MaterialWithColor*>(mat.get())) {
            d.color[0] = mc->color.r;
            d.color[1] = mc->color.g;
            d.color[2] = mc->color.b;
        }
        d.color[3] = mat->opacity;
        if (auto* mr = dynamic_cast<MaterialWithRotation*>(mat.get())) {
            d.rotation = mr->rotation;
        }
        if (sp->screenSpace) {
            // Pixel position = anchor·viewport + position.xy, the viewport
            // being the pane in a split-screen call.
            // Negative offsets read as "from the opposite edge".
            const bool  pane = regionW > 0u && regionH > 0u;
            const float viewW = static_cast<float>(pane ? regionW : extEarly.width);
            const float viewH = static_cast<float>(pane ? regionH : extEarly.height);
            const float pxX = sp->screenAnchor.x * viewW + static_cast<float>(sp->position.x);
            const float pxY = sp->screenAnchor.y * viewH + static_cast<float>(sp->position.y);
            // Compose: T(pxX,pxY,0) * R(quaternion) * S(scale). Reuse
            // the sprite's own quaternion + scale (TextSprite::applyScale
            // packs glyph-atlas pixel dimensions into scale.xy).
            d.effWorld.compose(Vector3(pxX, pxY, 0.f),
                               sp->quaternion,
                               sp->scale);
        } else {
            std::memcpy(d.effWorld.elements.data(),
                        sp->matrixWorld->elements.data(), 64);
        }
        draws.push_back(std::move(d));
    }

    // Collect Line / LineSegments for the ortho overlay (the deferred
    // "Mesh / Line HUD overlay" follow-up). ensureSceneBuilt is skipped
    // for ortho cameras, so lastVisibleLines_ isn't populated — gather
    // straight from the scene here.
    //
    // ONLY in the true ortho/HUD path (screenSpaceOnly == false). The
    // screenSpaceOnly == true call comes from the perspective path
    // (beginDeferredFrame, compositing screen-space Sprites over the
    // deferred-shaded image): a perspective scene's Lines are already drawn
    // correctly by the 3D hybrid overlay, so collecting them here would
    // double-draw them through the internal screen-space camera at wrong
    // positions.
    auto& lineDraws = scratch_->lines;
    lineDraws.clear();
    if (!screenSpaceOnly) {
        scene.traverseVisible([&](Object3D& o) {
            auto* ln = o.layers.test(camera.layers) ? dynamic_cast<Line*>(&o) : nullptr;
            if (!ln) return;
            if (auto mat = ln->material(); mat && !mat->visible) return;
            auto g = ln->geometry();
            if (!g || !g->hasAttribute("position")) return;
            OrthoLineDraw ld;
            ld.line = ln;
            ld.isSegments = (dynamic_cast<LineSegments*>(ln) != nullptr);
            std::memcpy(ld.world.elements.data(), ln->matrixWorld->elements.data(), 64);
            lineDraws.push_back(ld);
        });
    }

    // Collect filled Mesh overlays (flat MeshBasicMaterial-style fills,
    // e.g. SVG ShapeGeometry HUD art). Same gating as lines: only the
    // explicit ortho/HUD render, never the perspective screen-space
    // auto-pass (which would wrongly flatten the rendered 3D scene's meshes).
    auto& meshDraws = scratch_->meshes;
    meshDraws.clear();
    if (!screenSpaceOnly) {
        scene.traverseVisible([&](Object3D& o) {
            auto* m = o.layers.test(camera.layers) ? dynamic_cast<Mesh*>(&o) : nullptr;
            if (!m) return;// Sprites/Lines aren't Meshes — handled above
            auto g = m->geometry();
            if (!g || !g->hasAttribute("position")) return;
            auto mat = m->material();
            if (!mat || !mat->visible) return;
            OrthoMeshDraw md;
            md.mesh = m;
            std::memcpy(md.world.elements.data(), m->matrixWorld->elements.data(), 64);
            if (auto* mc = dynamic_cast<MaterialWithColor*>(mat.get())) md.color = mc->color;
            md.opacity     = mat->opacity;
            md.transparent = mat->transparent;
            md.lit         = g->getAttribute<float>("normal") != nullptr;
            if (auto* wf = dynamic_cast<const MaterialWithWireframe*>(mat.get())) md.wireframe = wf->wireframe;
            md.shaded = materialTakesLight(mat.get());
            meshDraws.push_back(md);
        });
    }

    // Collect Points objects (point clouds). POINT_LIST topology; the push
    // constant's color.w carries PointsMaterial::size, in world units or in
    // pixels depending on the material's sizeAttenuation (see
    // overlay_point.vert). Without a per-vertex "color" attribute the points
    // take the material color (params.y).
    // Same ortho/HUD gating as lines/meshes (never the perspective
    // screen-space auto-pass).
    auto& pointDraws = scratch_->points;
    pointDraws.clear();
    if (!screenSpaceOnly) {
        scene.traverseVisible([&](Object3D& o) {
            auto* p = o.layers.test(camera.layers) ? dynamic_cast<Points*>(&o) : nullptr;
            if (!p) return;
            if (auto mat = p->material(); mat && !mat->visible) return;
            auto g = p->geometry();
            if (!g || !g->hasAttribute("position")) return;
            OrthoPointDraw pd;
            pd.points = p;
            std::memcpy(pd.world.elements.data(), p->matrixWorld->elements.data(), 64);
            if (auto mat = p->material()) {
                if (auto* mc = dynamic_cast<MaterialWithColor*>(mat.get())) pd.color = mc->color;
                if (auto* ms = dynamic_cast<MaterialWithSize*>(mat.get())) {
                    // No floor here: an attenuated size is in METRES, and
                    // clamping it to 1 turned every world-space cloud into
                    // 1px specks. The shader clamps the resolved PIXEL size.
                    pd.size      = ms->size;
                    pd.attenuate = ms->sizeAttenuation;
                }
            }
            pointDraws.push_back(pd);
        });
    }

    // Lit split-screen pane: a REGIONED secondary render() is a view of a 3D
    // scene, not a HUD layer — its rect gets cleared to the scene background
    // and its meshes draw depth-tested and sun-lit (GL clears and lights the
    // scissored region the same way, so this is parity, not a new look).
    // The un-regioned calls — standalone 2D scenes, the HUD-append pattern,
    // the screen-space sprite auto-pass — keep the paint-over path untouched.
    const bool litPane = regionW > 0u && regionH > 0u && !screenSpaceOnly;

    // A lit pane with nothing to draw still clears its rect — an empty scene
    // pane must show background, not whatever the frame put there before.
    if (!litPane &&
        draws.empty() && lineDraws.empty() && meshDraws.empty() && pointDraws.empty()) return;
    // The frame's record() calls share the slot's pool (see beginFrame).
    const uint32_t spriteSetsLeft = kMaxSpritesPerFrame - spriteSetsUsed_;
    if (draws.size() > spriteSetsLeft) {
        THREEPP_LOG_ONCE(kLogOverlay, Warn) << "HUD sprite count " << (spriteSetsUsed_ + draws.size())
                                            << " exceeds kMaxSpritesPerFrame=" << kMaxSpritesPerFrame
                                            << "; the rest are not drawn";
        draws.resize(spriteSetsLeft);
    }
    spriteSetsUsed_ += static_cast<uint32_t>(draws.size());

    // Draw order of the flat fills and the sprites, as GLRenderer orders the
    // same scene: its opaque list, then its transparent one (where a Sprite
    // lands, SpriteMaterial being transparent), each sorted by the enclosing
    // Group's renderOrder and then the object's own. The pass has no depth
    // buffer, so GL's z keys have no counterpart; the tie-break is the order
    // this pass always drew in — meshes in traversal order, then sprites —
    // which is what an SVG's layers and a label over its panel rely on.
    // Screen-space sprites come last, sorted by their own renderOrder only,
    // like GL's drain of them.
    auto& flatDraws = scratch_->flat;
    flatDraws.clear();
    {
        const Object3D* siblingsOf = nullptr;
        int             siblingsOrder = 0;
        const auto groupOrder = [&](const Object3D& o) {
            if (o.parent != siblingsOf || !siblingsOf) {
                siblingsOf    = o.parent;
                siblingsOrder = groupOrderOf(o, scene);
            }
            return siblingsOrder;
        };
        for (uint32_t i = 0; i < meshDraws.size(); ++i) {
            const Mesh& m = *meshDraws[i].mesh;
            flatDraws.push_back({meshDraws[i].transparent ? 1 : 0, groupOrder(m), m.renderOrder, false, i});
        }
        for (uint32_t i = 0; i < draws.size(); ++i) {
            Sprite& sp = *draws[i].sprite;
            if (sp.screenSpace) {
                flatDraws.push_back({2, 0, sp.renderOrder, true, i});
            } else {
                flatDraws.push_back({sp.material()->transparent ? 1 : 0, groupOrder(sp), sp.renderOrder, true, i});
            }
        }
        std::stable_sort(flatDraws.begin(), flatDraws.end(),
                         [](const auto& a, const auto& b) {
                             if (a.list != b.list) return a.list < b.list;
                             if (a.groupOrder != b.groupOrder) return a.groupOrder < b.groupOrder;
                             return a.renderOrder < b.renderOrder;
                         });
    }

    // Hoist atlas (re)uploads OUT of the render-pass instance: they record
    // transfer commands into this frame's cb (illegal inside
    // vkCmdBeginRendering), and recording them here — instead of a one-shot
    // submit + queue drain — is what keeps per-frame TextSprite
    // re-rasterization (ammo counters, score) hitch-free. The draw loop
    // below then calls ensureSpriteAtlasTexture in lookup-only mode.
    for (const auto& d : draws) ensureSpriteAtlasTexture(d.atlas, cb);

    const VkExtent2D ext = ctx_.swapchainExtent();

    // Open a fresh dynamic render pass on the swapchain so we can
    // emit draw commands. What recorded before this (the frame graph,
    // or the ortho-only frame's clear) leaves the swapchain in GENERAL; we
    // transition GENERAL → COLOR_ATTACHMENT_OPTIMAL, draw, then
    // transition back to GENERAL so endFrame's overlay/present
    // logic sees the layout it expects.
    const VkImage img = ctx_.swapchainImages()[imageIndex];
    {
        VkImageMemoryBarrier2 toColor{};
        toColor.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        toColor.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        toColor.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        toColor.dstStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        toColor.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        toColor.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        toColor.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        toColor.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toColor.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toColor.image = img;
        toColor.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        toColor.subresourceRange.levelCount = 1;
        toColor.subresourceRange.layerCount = 1;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &toColor;
        vkCmdPipelineBarrier2(cb, &dep);
    }

    // Shared by the lit pane scope and the flat mesh loop below: GL clip z
    // ∈ [-1,1] → Vulkan [0,1], composed in front of proj·view once.
    Matrix4 paneCvp;
    {
        Matrix4 zfix;
        zfix.set(1.f, 0.f, 0.f, 0.f,
                 0.f, 1.f, 0.f, 0.f,
                 0.f, 0.f, 0.5f, 0.5f,
                 0.f, 0.f, 0.f, 1.f);
        Matrix4 vpMat;
        vpMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        paneCvp.multiplyMatrices(zfix, vpMat);
    }

    // ── Lit pane scope ──────────────────────────────────────────────
    // Its own rendering scope because the depth attachment changes the
    // rendering info: every flat overlay pipeline was built color-only and
    // cannot record inside a scope that binds a depth image. renderArea is
    // the pane rect itself, so the loadOp CLEARs touch exactly the pane —
    // color to the scene background (the editor-view-as-backdrop bug), depth
    // to the far plane.
    if (litPane) {
        createLitMeshPipelines();
        ensurePaneDepth(cb);

        // Scene light rig, reduced to what a Lambert preview can carry: the
        // first visible sun, the first hemisphere light (sky and ground
        // colours along its direction, as GL lights it) + the summed ambient,
        // which also takes the average of any further hemisphere lights.
        // Deliberately an approximation — the pane says "same scene, same
        // sun", not "final pixels" (that is the multi-view roadmap's job) —
        // but in GL's units (paneLightScale_) and through the main view's
        // tone map (the .w slots), so a surface reads as bright as there.
        float lightData[24];
        {
            Vector3 sunDir(0.577f, 0.577f, 0.577f);
            Color   sunColor(0xffffff);
            float   sunIntensity = 0.f;
            Color   ambient(0x000000);
            bool    haveSun = false;
            Vector3 hemiUp(0.f, 1.f, 0.f);
            Color   hemiSky(0x000000);
            Color   hemiGround(0x000000);
            bool    haveHemi = false;
            scene.traverseVisible([&](Object3D& o) {
                if (!o.layers.test(camera.layers)) return;
                if (auto* hl = o.as<HemisphereLight>()) {
                    if (!haveHemi) {
                        // Toward the sky: the light's world position from the
                        // origin (its default position is straight up).
                        Vector3 up;
                        up.setFromMatrixPosition(*hl->matrixWorld);
                        if (up.lengthSq() > 1e-12f) hemiUp = up.normalize();
                        hemiSky.setRGB(hl->color.r * hl->intensity, hl->color.g * hl->intensity, hl->color.b * hl->intensity);
                        hemiGround.setRGB(hl->groundColor.r * hl->intensity, hl->groundColor.g * hl->intensity,
                                          hl->groundColor.b * hl->intensity);
                        haveHemi = true;
                    } else {
                        ambient.r += 0.5f * (hl->color.r + hl->groundColor.r) * hl->intensity;
                        ambient.g += 0.5f * (hl->color.g + hl->groundColor.g) * hl->intensity;
                        ambient.b += 0.5f * (hl->color.b + hl->groundColor.b) * hl->intensity;
                    }
                    return;
                }
                if (!haveSun) {
                    if (auto* dl = o.as<DirectionalLight>()) {
                        Vector3 lp, tp;
                        lp.setFromMatrixPosition(*dl->matrixWorld);
                        tp.setFromMatrixPosition(*dl->target().matrixWorld);
                        Vector3 d = lp;
                        d.sub(tp);
                        if (d.lengthSq() > 1e-12f) {
                            sunDir       = d.normalize();
                            sunColor     = dl->color;
                            sunIntensity = dl->intensity;
                            haveSun      = true;
                        }
                        return;
                    }
                }
                if (auto* al = o.as<AmbientLight>()) {
                    ambient.r += al->color.r * al->intensity;
                    ambient.g += al->color.g * al->intensity;
                    ambient.b += al->color.b * al->intensity;
                }
            });
            const float k = paneLightScale_;
            lightData[0]  = sunDir.x;
            lightData[1]  = sunDir.y;
            lightData[2]  = sunDir.z;
            lightData[3]  = sunIntensity * k;
            lightData[4]  = sunColor.r;
            lightData[5]  = sunColor.g;
            lightData[6]  = sunColor.b;
            lightData[7]  = static_cast<float>(paneToneMapMode_);
            lightData[8]  = ambient.r * k;
            lightData[9]  = ambient.g * k;
            lightData[10] = ambient.b * k;
            lightData[11] = paneEnvExposure_;
            lightData[12] = hemiSky.r * k;
            lightData[13] = hemiSky.g * k;
            lightData[14] = hemiSky.b * k;
            lightData[15] = 0.f;
            lightData[16] = hemiGround.r * k;
            lightData[17] = hemiGround.g * k;
            lightData[18] = hemiGround.b * k;
            lightData[19] = 0.f;
            lightData[20] = hemiUp.x;
            lightData[21] = hemiUp.y;
            lightData[22] = hemiUp.z;
            lightData[23] = 0.f;
        }
        uploadHostVisible(ctx_.allocator(), paneLightUbos_[frame], lightData, sizeof(lightData));

        // Background = the scene's solid color, written display-referred like
        // the deferred path's own solid-bg bypass (the clear color is restored
        // verbatim there, so the two views agree on what "empty" looks like).
        // The colour is linear (working space) and the swapchain UNORM, so it
        // is encoded to sRGB here, as the shaders do for what they write.
        VkClearValue bgClear{};
        bgClear.color = {{0.f, 0.f, 0.f, 1.f}};
        if (auto* sc3 = dynamic_cast<Scene*>(&scene)) {
            if (!sc3->background.empty() && sc3->background.isColor()) {
                Color bg = sc3->background.color();
                ColorManagement::workingToColorSpace(bg, SRGBColorSpace);
                bgClear.color = {{bg.r, bg.g, bg.b, 1.f}};
            }
        }

        VkRenderingAttachmentInfo paneColor{};
        paneColor.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        paneColor.imageView   = ctx_.swapchainImageViews()[imageIndex];
        paneColor.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        paneColor.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
        paneColor.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
        paneColor.clearValue  = bgClear;
        VkRenderingAttachmentInfo paneDepthAtt{};
        paneDepthAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        paneDepthAtt.imageView   = paneDepth_.view;
        paneDepthAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        paneDepthAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
        paneDepthAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
        paneDepthAtt.clearValue.depthStencil = {1.f, 0};
        VkRenderingInfo pri{};
        pri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        pri.renderArea.offset = {static_cast<int32_t>(regionX), static_cast<int32_t>(regionY)};
        pri.renderArea.extent = {regionW, regionH};
        pri.layerCount = 1;
        pri.colorAttachmentCount = 1;
        pri.pColorAttachments = &paneColor;
        pri.pDepthAttachment = &paneDepthAtt;
        vkCmdBeginRendering(cb, &pri);

        VkViewport pvp{static_cast<float>(regionX), static_cast<float>(regionY),
                       static_cast<float>(regionW), static_cast<float>(regionH), 0.f, 1.f};
        vkCmdSetViewport(cb, 0, 1, &pvp);
        VkRect2D psc{{static_cast<int32_t>(regionX), static_cast<int32_t>(regionY)},
                     {regionW, regionH}};
        vkCmdSetScissor(cb, 0, 1, &psc);

        // ── Sky: the scene's equirect environment behind everything ────
        // Only when the renderer handed one over (setPaneEnvironment) — a
        // solid background colour stays the loadOp clear above. Depth is
        // untouched, so the meshes below simply overdraw it.
        if (paneEnvView_ != VK_NULL_HANDLE) {
            createPaneSkyPipeline();
            // By serial: a rebuilt environment can keep its view's value.
            const uint64_t envSerial = imageViewSerial(paneEnvView_);
            if (paneSkyWrittenSerial_[frame] != envSerial) {
                // This slot's fence has passed (frame-start wait), so its set
                // is not referenced by any in-flight command buffer.
                VkDescriptorImageInfo ii{};
                ii.sampler     = paneEnvSampler_;
                ii.imageView   = paneEnvView_;
                ii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkWriteDescriptorSet w{};
                w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet          = paneSkySets_[frame];
                w.dstBinding      = 0;
                w.descriptorCount = 1;
                w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo      = &ii;
                vulkan::updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
                paneSkyWrittenSerial_[frame] = envSerial;
            }

            struct SkyPC {
                float invVP[16];
                float rect[4];
                float params[4];
            };
            static_assert(sizeof(SkyPC) == 96, "SkyPC must match the pane-sky PC range");
            Matrix4 vpM;
            vpM.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
            Matrix4 invVP;
            invVP.copy(vpM).invert();
            // scene.backgroundRotation / Intensity / Blurriness, as the deferred
            // sky applies them (sampleBackground). The rotation is linear in
            // the unprojected points, so world -> env folds into invVP.
            const auto knobs = SceneEnvKnobs::fromScene(scene);
            if (knobs.bgRotActive) {
                const float* r = knobs.bgToWorld;// column-major env -> world
                Matrix4 worldToEnv;
                worldToEnv.set(r[0], r[1], r[2], 0,
                               r[3], r[4], r[5], 0,
                               r[6], r[7], r[8], 0,
                               0, 0, 0, 1);// set() is row-major: rows of R^T = columns of R
                invVP.premultiply(worldToEnv);
            }
            SkyPC spc{};
            std::memcpy(spc.invVP, invVP.elements.data(), 64);
            spc.rect[0]   = static_cast<float>(regionX);
            spc.rect[1]   = static_cast<float>(regionY);
            spc.rect[2]   = static_cast<float>(regionW);
            spc.rect[3]   = static_cast<float>(regionH);
            spc.params[0] = paneEnvExposure_;
            spc.params[1] = knobs.bgIntensity;
            spc.params[2] = knobs.bgBlurriness;
            spc.params[3] = static_cast<float>(paneToneMapMode_);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, paneSkyPipeline_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, paneSkyPipelineLayout_,
                                    0, 1, &paneSkySets_[frame], 0, nullptr);
            vkCmdPushConstants(cb, paneSkyPipelineLayout_, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(spc), &spc);
            vkCmdDraw(cb, 3, 1, 0, 0);
        }

        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, litMeshPipelineLayout_,
                                0, 1, &paneLightSets_[frame], 0, nullptr);

        struct LitMeshPC {
            float mvp[16];
            float nrm[12];// world normal matrix, three vec4 columns
            float color[4];
        };
        static_assert(sizeof(LitMeshPC) == 128, "LitMeshPC must fill the 128-byte PC");

        // Opaque first, transparent after (blend needs everything opaque
        // already in the depth buffer; within transparent, scene order).
        for (const int wantTransparent : {0, 1}) {
            VkPipeline bound = VK_NULL_HANDLE;
            for (const auto& md : meshDraws) {
                if (!md.lit || static_cast<int>(md.transparent) != wantTransparent) continue;
                const LineRec* rec = ensureLineGeometryUploaded(md.mesh->geometry().get());
                if (!rec || rec->vertex.handle == VK_NULL_HANDLE ||
                    rec->normal.handle == VK_NULL_HANDLE) continue;
                const VkPipeline pipeline =
                        md.wireframe ? (wantTransparent ? litWireTransparentPipeline_ : litWirePipeline_)
                                     : (wantTransparent ? litMeshTransparentPipeline_ : litMeshPipeline_);
                if (pipeline != bound) {
                    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                    bound = pipeline;
                }

                Matrix4 mvp;
                mvp.multiplyMatrices(paneCvp, md.world);
                Matrix3 nrm;
                nrm.getNormalMatrix(md.world);
                LitMeshPC pc{};
                std::memcpy(pc.mvp, mvp.elements.data(), 64);
                for (int c = 0; c < 3; ++c) {
                    pc.nrm[c * 4 + 0] = nrm.elements[c * 3 + 0];
                    pc.nrm[c * 4 + 1] = nrm.elements[c * 3 + 1];
                    pc.nrm[c * 4 + 2] = nrm.elements[c * 3 + 2];
                    pc.nrm[c * 4 + 3] = 0.f;
                }
                pc.nrm[3] = md.world.determinant() < 0.f ? -1.f : 0.f;// mirrored: the winding is turned round
                // A wireframe keeps its normals as they are: GL lights its lines
                // unflipped (a line is always front-facing), so the back edges
                // read darker than the front ones.
                pc.nrm[7] = md.wireframe ? 1.f : 0.f;
                pc.nrm[11] = md.shaded ? 0.f : 1.f;// unlit: the plain colour
                pc.color[0] = md.color.r;
                pc.color[1] = md.color.g;
                pc.color[2] = md.color.b;
                pc.color[3] = md.opacity;
                vkCmdPushConstants(cb, litMeshPipelineLayout_,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(pc), &pc);

                VkBuffer     vb[2] = {rec->vertex.handle, rec->normal.handle};
                VkDeviceSize vo[2] = {0, 0};
                vkCmdBindVertexBuffers(cb, 0, 2, vb, vo);
                drawRanged(cb, *rec, *md.mesh->geometry());
            }
        }
        vkCmdEndRendering(cb);

        // Everything else the pane holds (lines, points, sprites, meshes
        // without normals) still draws — through the color-only scope below,
        // over the cleared, lit pane.
    }

    VkRenderingAttachmentInfo colorAtt{};
    colorAtt.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAtt.imageView   = ctx_.swapchainImageViews()[imageIndex];
    colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD;
    colorAtt.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea.offset = {0, 0};
    ri.renderArea.extent = ext;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &colorAtt;
    vkCmdBeginRendering(cb, &ri);

    // Split-screen: clip to the region sub-rect (regionW == 0 → full frame).
    const bool   regionActive = regionW > 0u && regionH > 0u;
    const float  rgx = regionActive ? static_cast<float>(regionX) : 0.f;
    const float  rgy = regionActive ? static_cast<float>(regionY) : 0.f;
    const float  rgw = regionActive ? static_cast<float>(regionW) : static_cast<float>(ext.width);
    const float  rgh = regionActive ? static_cast<float>(regionH) : static_cast<float>(ext.height);
    VkViewport vp{rgx, rgy, rgw, rgh, 0.f, 1.f};
    vkCmdSetViewport(cb, 0, 1, &vp);
    VkRect2D sc{{static_cast<int32_t>(rgx), static_cast<int32_t>(rgy)}, {static_cast<uint32_t>(rgw), static_cast<uint32_t>(rgh)}};
    vkCmdSetScissor(cb, 0, 1, &sc);

    // ── Filled Mesh + Sprite overlays ───────────────────────────────
    // One loop over flatDraws (sorted above), so a mesh and a sprite layer
    // by renderOrder and, on a tie, the mesh goes first: Sprites/TextSprites
    // composite on top of the vector art (panels behind labels). The meshes
    // use the same flat-color overlay shader + ortho MVP (with GL→Vulkan
    // clip-z remap) as the lines. In a lit pane this loop only picks up what
    // the lit scope could not (meshes without a float normal attribute).
    if (!meshDraws.empty() && orthoMeshPipeline_ == VK_NULL_HANDLE) createOrthoLinePipelines();

    struct MeshPC {
        float mvp[16];
        float color[4];
    };

    // Per-frame projection (ortho) extracted from the camera. matrixWorldInverse
    // is the view matrix; we precompute modelView for each sprite below.
    Matrix4 projMat;
    std::memcpy(projMat.elements.data(),
                camera.projectionMatrix.elements.data(), 64);

    // A screenSpace sprite's effWorld is in the viewport's pixels (collected
    // above), so it projects through a pixel-space ortho camera — left 0,
    // right width, top height, bottom 0, at z = 1 — whatever `camera` is.
    // The screen-space auto-overlay already passes that camera
    // (Impl::screenSpaceCam_), but a standalone ortho render() and a HUD
    // render() pass the caller's camera, whose units are world units: through
    // it a label at pixel (5, 48) would fall far outside the frustum. Same
    // camera as GLRenderer's renderScreenSpaceSprites.
    Matrix4 pixelProj;
    pixelProj.makeOrthographic(0.f, rgw, rgh, 0.f, 0.1f, 10.f);
    Matrix4 pixelView;
    pixelView.makeTranslation(0.f, 0.f, -1.f);

    // 128-byte push constant layout, matches overlay_sprite.vert/frag.
    struct SpritePC {
        float projection[16];   // 64
        float mvPos[4];         // 16
        float scale[2];         // 8
        float center[2];        // 8
        float color[4];         // 16
        float rotation;         // 4
        float _pad[3];          // 12
    };
    static_assert(sizeof(SpritePC) == 128,
                  "SpritePC must match push-constant layout");

    VkPipeline curFlat = VK_NULL_HANDLE;
    for (const auto& fd : flatDraws) {
        if (!fd.sprite) {
            const auto& md = meshDraws[fd.index];
            if (litPane && md.lit) continue;// already drawn, depth-tested and lit
            const LineRec* rec = ensureLineGeometryUploaded(md.mesh->geometry().get());
            if (!rec || rec->vertex.handle == VK_NULL_HANDLE) continue;

            VkPipeline want = md.transparent ? orthoMeshTransparentPipeline_ : orthoMeshPipeline_;
            if (want != curFlat) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                curFlat = want;
            }

            Matrix4 mvp;
            mvp.multiplyMatrices(paneCvp, md.world);
            MeshPC pc{};
            std::memcpy(pc.mvp, mvp.elements.data(), 64);
            pc.color[0] = md.color.r;
            pc.color[1] = md.color.g;
            pc.color[2] = md.color.b;
            pc.color[3] = md.opacity;
            vkCmdPushConstants(cb, orthoLinePipelineLayout_,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pc), &pc);

            VkBuffer     vb[1] = {rec->vertex.handle};
            VkDeviceSize vo[1] = {0};
            vkCmdBindVertexBuffers(cb, 0, 1, vb, vo);
            drawRanged(cb, *rec, *md.mesh->geometry());
            continue;
        }

        const auto& d = draws[fd.index];
        const auto* atlas = ensureSpriteAtlasTexture(d.atlas, VK_NULL_HANDLE);// lookup-only (in-pass)
        if (!atlas) continue;

        if (curFlat != overlaySpritePipeline_) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, overlaySpritePipeline_);
            curFlat = overlaySpritePipeline_;
        }

        // Per-sprite descriptor set bound to the atlas texture.
        VkDescriptorSetAllocateInfo asi{};
        asi.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        asi.descriptorPool     = spriteDescPools_[frame];
        asi.descriptorSetCount = 1;
        asi.pSetLayouts        = &spriteDescSetLayout_;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(ctx_.device(), &asi, &set) != VK_SUCCESS) continue;
        VkDescriptorImageInfo dii{};
        dii.imageView   = atlas->image.view;
        dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        dii.sampler     = atlas->image.sampler;
        VkWriteDescriptorSet w{};
        w.sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet          = set;
        w.dstBinding      = 0;
        w.descriptorCount = 1;
        w.descriptorType  = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo      = &dii;
        vulkan::updateDescriptorSets(ctx_.device(), 1, &w, 0, nullptr);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                spritePipelineLayout_, 0, 1, &set, 0, nullptr);

        Sprite* sp = d.sprite;
        // modelView = viewInverse * effWorld. effWorld is either
        // sp->matrixWorld (3D) or a screen-space composite built
        // from screenAnchor + viewport + position (screen-space).
        Matrix4 modelView;
        modelView.multiplyMatrices(sp->screenSpace ? pixelView : camera.matrixWorldInverse, d.effWorld);
        Vector3 worldScale;
        worldScale.setFromMatrixScale(d.effWorld);
        Vector3 mvPos;
        mvPos.setFromMatrixPosition(modelView);

        SpritePC pc{};
        std::memcpy(pc.projection, (sp->screenSpace ? pixelProj : projMat).elements.data(), 64);
        pc.mvPos[0] = static_cast<float>(mvPos.x);
        pc.mvPos[1] = static_cast<float>(mvPos.y);
        pc.mvPos[2] = static_cast<float>(mvPos.z);
        pc.mvPos[3] = 1.f;
        pc.scale[0] = static_cast<float>(worldScale.x);
        pc.scale[1] = static_cast<float>(worldScale.y);
        pc.center[0] = sp->center.x;
        pc.center[1] = sp->center.y;
        pc.color[0] = d.color[0];
        pc.color[1] = d.color[1];
        pc.color[2] = d.color[2];
        pc.color[3] = d.color[3];
        pc.rotation = d.rotation;

        vkCmdPushConstants(cb, spritePipelineLayout_,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pc), &pc);

        // Sprite geometry: shared 4-vertex interleaved quad + 6-index
        // buffer. Upload through the existing line-geometry helper —
        // it doesn't know about Lines specifically, it just stages
        // a position+optional-color vertex buffer. We need a slightly
        // different uploader for the 5-float interleaved layout.
        const BufferGeometry* geom = sp->geometry().get();
        const SpriteGeomRec* gr = ensureSpriteGeometryUploaded(geom);
        if (!gr || gr->vertex.handle == VK_NULL_HANDLE) continue;

        VkBuffer     vbufs[1] = {gr->vertex.handle};
        VkDeviceSize voffs[1] = {0};
        vkCmdBindVertexBuffers(cb, 0, 1, vbufs, voffs);
        vkCmdBindIndexBuffer(cb, gr->index.handle, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cb, gr->indexCount, 1, 0, 0, 0);
    }

    // ── Line / LineSegments overlay ─────────────────────────────────
    // Drawn after the sprites in the same color-only pass, so boxes /
    // gizmos land on top of any image sprite.
    if (!lineDraws.empty()) {
        if (orthoLineListPipeline_ == VK_NULL_HANDLE) createOrthoLinePipelines();

        // overlay.vert flips Y but does NOT remap GL clip-z to Vulkan's
        // [0,w] range; bake that remap (z' = 0.5z + 0.5w) into the MVP so
        // the shader's standard MVP multiply is correct.
        Matrix4 zfix;
        zfix.set(1.f, 0.f, 0.f, 0.f,
                 0.f, 1.f, 0.f, 0.f,
                 0.f, 0.f, 0.5f, 0.5f,
                 0.f, 0.f, 0.f, 1.f);
        Matrix4 vpMat;
        vpMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        Matrix4 cvp;
        cvp.multiplyMatrices(zfix, vpMat);

        struct LinePC {
            float mvp[16];
            float color[4];
        };
        VkPipeline curLine = VK_NULL_HANDLE;
        for (const auto& ld : lineDraws) {
            auto g = ld.line->geometry();
            const LineRec* lrec = ensureLineGeometryUploaded(g.get());
            if (!lrec || lrec->vertex.handle == VK_NULL_HANDLE) continue;

            Color color(1.f, 1.f, 1.f);
            float opacity = 1.f;
            bool useVertexColors = false;
            if (auto m = ld.line->material()) {
                if (auto* mc = dynamic_cast<MaterialWithColor*>(m.get())) color = mc->color;
                opacity = m->opacity;
                // three.js semantics: vertexColors modulates the material color.
                // Requires the geometry to actually have an uploaded color buffer.
                useVertexColors = m->vertexColors && lrec->color.handle != VK_NULL_HANDLE;
            }

            VkPipeline want;
            if (useVertexColors) {
                want = ld.isSegments ? orthoLineListColoredPipeline_ : orthoLineStripColoredPipeline_;
            } else {
                want = ld.isSegments ? orthoLineListPipeline_ : orthoLineStripPipeline_;
            }
            if (want != curLine) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want);
                curLine = want;
            }

            Matrix4 mvp;
            mvp.multiplyMatrices(cvp, ld.world);
            LinePC pc{};
            std::memcpy(pc.mvp, mvp.elements.data(), 64);
            pc.color[0] = color.r;
            pc.color[1] = color.g;
            pc.color[2] = color.b;
            pc.color[3] = opacity;
            vkCmdPushConstants(cb, orthoLinePipelineLayout_,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pc), &pc);

            if (useVertexColors) {
                VkBuffer     vb[2] = {lrec->vertex.handle, lrec->color.handle};
                VkDeviceSize vo[2] = {0, 0};
                vkCmdBindVertexBuffers(cb, 0, 2, vb, vo);
            } else {
                VkBuffer     vb[1] = {lrec->vertex.handle};
                VkDeviceSize vo[1] = {0};
                vkCmdBindVertexBuffers(cb, 0, 1, vb, vo);
            }

            drawRanged(cb, *lrec, *g);
        }
    }

    // ── Points overlay (point clouds) ───────────────────────────────
    // Drawn last so dense scan/map clouds composite over grid + gizmos.
    // Mirrors the inline primary-scene point path: POINT_LIST pipeline,
    // pos (binding 0) + color (binding 1), color.w = point size, params.x =
    // the attenuation scale that turns a world-space size into pixels.
    if (!pointDraws.empty()) {
        if (orthoPointListPipeline_ == VK_NULL_HANDLE) createOrthoPointPipeline();

        Matrix4 zfix;
        zfix.set(1.f, 0.f, 0.f, 0.f,
                 0.f, 1.f, 0.f, 0.f,
                 0.f, 0.f, 0.5f, 0.5f,
                 0.f, 0.f, 0.f, 1.f);
        Matrix4 vpMat;
        vpMat.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        Matrix4 cvp;
        cvp.multiplyMatrices(zfix, vpMat);

        // GL's points_vert.glsl scales an attenuated size by
        // (0.5 * drawingBufferHeight) / -viewZ; `rgh` is that height in the
        // same pixels the viewport was just set to, so a regioned pane
        // attenuates against its own rect rather than the whole swapchain.
        // Perspective-ness is read off the view-projection instead of the
        // camera type: for an ortho projection the w row of VP is exactly
        // (0,0,0,1), so a non-zero xyz there is the same answer
        // isPerspectiveMatrix() gives, and it holds for hand-built matrices.
        const bool perspective = cvp.elements[3] != 0.f ||
                                 cvp.elements[7] != 0.f ||
                                 cvp.elements[11] != 0.f;
        const float attenScale = perspective ? 0.5f * rgh : 0.f;

        struct PointPC {
            float mvp[16];
            float color[4]; // .rgb = tint, .w = point size (world units or px)
            float params[4];// .x = attenuation scale, 0 = .w is already px
        };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, orthoPointListPipeline_);
        for (const auto& pd : pointDraws) {
            auto g = pd.points->geometry();
            const LineRec* prec = ensureLineGeometryUploaded(g.get());
            if (!prec || prec->vertex.handle == VK_NULL_HANDLE) continue;
            const bool hasColor = prec->color.handle != VK_NULL_HANDLE;

            Matrix4 mvp;
            mvp.multiplyMatrices(cvp, pd.world);
            PointPC pc{};
            std::memcpy(pc.mvp, mvp.elements.data(), 64);
            pc.color[0]  = pd.color.r;
            pc.color[1]  = pd.color.g;
            pc.color[2]  = pd.color.b;
            pc.color[3]  = pd.size;
            pc.params[0] = pd.attenuate ? attenScale : 0.f;
            pc.params[1] = hasColor ? 1.f : 0.f;
            vkCmdPushConstants(cb, orthoLinePipelineLayout_,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pc), &pc);

            // Colorless: the positions again as binding 1, ignored per params.y.
            VkBuffer     vb[2] = {prec->vertex.handle, hasColor ? prec->color.handle : prec->vertex.handle};
            VkDeviceSize vo[2] = {0, 0};
            vkCmdBindVertexBuffers(cb, 0, 2, vb, vo);

            drawRanged(cb, *prec, *g);
        }
    }

    vkCmdEndRendering(cb);

    // Back to GENERAL for endFrame's overlay/present transition.
    {
        VkImageMemoryBarrier2 toGeneral{};
        toGeneral.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        toGeneral.srcStageMask  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        toGeneral.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        toGeneral.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                  VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        toGeneral.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                  VK_ACCESS_2_TRANSFER_READ_BIT |
                                  VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                  VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                  VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        toGeneral.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        toGeneral.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        toGeneral.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toGeneral.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        toGeneral.image = img;
        toGeneral.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        toGeneral.subresourceRange.levelCount = 1;
        toGeneral.subresourceRange.layerCount = 1;
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &toGeneral;
        vkCmdPipelineBarrier2(cb, &dep);
    }
}

}// namespace threepp::vulkan
