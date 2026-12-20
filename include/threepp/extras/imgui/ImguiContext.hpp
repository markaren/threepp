
// Dear ImGui on a threepp canvas, on OpenGL or Vulkan.
//
// Deprecated: threepp::ui (threepp/ui/ui.hpp) draws panels on either renderer without
// Dear ImGui, and the examples use it; ui::RendererSettings is the settings panel. These
// classes stay for code written for ImGui and go in a later release. Defining
// THREEPP_IMGUI_NO_DEPRECATION keeps the compiler quiet about them meanwhile.
#ifndef THREEPP_IMGUI_HELPER_HPP
#define THREEPP_IMGUI_HELPER_HPP

#ifdef THREEPP_IMGUI_NO_DEPRECATION
#define THREEPP_IMGUI_DEPRECATED(message)
#else
#define THREEPP_IMGUI_DEPRECATED(message) [[deprecated(message)]]
#endif

// The classes here are built on each other: what they use of each other is no use of
// the user's to warn about.
#if defined(_MSC_VER)
#define THREEPP_IMGUI_QUIET_BEGIN __pragma(warning(push)) __pragma(warning(disable : 4996))
#define THREEPP_IMGUI_QUIET_END __pragma(warning(pop))
#else
#define THREEPP_IMGUI_QUIET_BEGIN _Pragma("GCC diagnostic push") _Pragma("GCC diagnostic ignored \"-Wdeprecated-declarations\"")
#define THREEPP_IMGUI_QUIET_END _Pragma("GCC diagnostic pop")
#endif

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#ifdef THREEPP_WITH_VULKAN
#include <imgui_impl_vulkan.h>
#include <threepp/renderers/VulkanRenderer.hpp>
#endif

#include <functional>

#include <threepp/canvas/Canvas.hpp>
#include <threepp/renderers/Renderer.hpp>

class THREEPP_IMGUI_DEPRECATED("Dear ImGui helpers are deprecated: use threepp::ui (threepp/ui/ui.hpp)") ImguiContext {

public:
    explicit ImguiContext(void* window, bool useOpenGL = true) {
        ImGui::CreateContext();
        if (useOpenGL) {
            ImGui_ImplGlfw_InitForOpenGL(static_cast<GLFWwindow*>(window), true);
#ifdef __EMSCRIPTEN__
            ImGui_ImplOpenGL3_Init("#version 300 es");
#else
            ImGui_ImplOpenGL3_Init("#version 330 core");
#endif
            glInitialized_ = true;
        } else {
            ImGui_ImplGlfw_InitForOther(static_cast<GLFWwindow*>(window), true);
        }

        // Retina uses framebuffer scaling; only scale logical UI coordinates
        // on platforms where the GLFW backend requires it.
        setFontScale(ImGui_ImplGlfw_GetContentScaleForWindow(static_cast<GLFWwindow*>(window)));
    }

    explicit ImguiContext(const threepp::Canvas& canvas)
        : ImguiContext(canvas.windowPtr(), canvas.graphicsApi() == threepp::GraphicsAPI::OpenGL) {
        canvas.onMonitorChange([this, window = static_cast<GLFWwindow*>(canvas.windowPtr())](int) {
            setFontScale(ImGui_ImplGlfw_GetContentScaleForWindow(window));
        });
    }

    ImguiContext(const threepp::Canvas& canvas, threepp::Renderer& renderer)
        : ImguiContext(canvas.windowPtr(), false) {

#ifdef THREEPP_WITH_VULKAN
        if (canvas.graphicsApi() == threepp::GraphicsAPI::Vulkan) {
            vulkanRenderer_ = dynamic_cast<threepp::VulkanRenderer*>(&renderer);
            if (vulkanRenderer_) {
                auto device = static_cast<VkDevice>(vulkanRenderer_->nativeDevice());

                // Small dedicated pool: a single combined-image-sampler is
                // enough for the font atlas; ImGui_ImplVulkan_AddTexture grows
                // it lazily for user textures.
                VkDescriptorPoolSize poolSize{};
                poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                poolSize.descriptorCount = 16;

                VkDescriptorPoolCreateInfo poolInfo{};
                poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                poolInfo.maxSets = 16;
                poolInfo.poolSizeCount = 1;
                poolInfo.pPoolSizes = &poolSize;
                vkCreateDescriptorPool(device, &poolInfo, nullptr, &vulkanDescriptorPool_);

                VkFormat colorFormat = static_cast<VkFormat>(
                        vulkanRenderer_->nativeSwapchainFormat());

                VkPipelineRenderingCreateInfoKHR prCi{};
                prCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
                prCi.colorAttachmentCount = 1;
                prCi.pColorAttachmentFormats = &colorFormat;

                ImGui_ImplVulkan_InitInfo initInfo{};
                initInfo.ApiVersion = VK_API_VERSION_1_3;
                initInfo.Instance = static_cast<VkInstance>(vulkanRenderer_->nativeInstance());
                initInfo.PhysicalDevice = static_cast<VkPhysicalDevice>(vulkanRenderer_->nativePhysicalDevice());
                initInfo.Device = device;
                initInfo.QueueFamily = vulkanRenderer_->graphicsQueueFamily();
                initInfo.Queue = static_cast<VkQueue>(vulkanRenderer_->nativeGraphicsQueue());
                initInfo.DescriptorPool = vulkanDescriptorPool_;
                initInfo.MinImageCount = 2;
                initInfo.ImageCount = vulkanRenderer_->imageCount();
                initInfo.UseDynamicRendering = true;
                initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
                initInfo.PipelineInfoMain.PipelineRenderingCreateInfo = prCi;

                ImGui_ImplVulkan_Init(&initInfo);

                vulkanRenderer_->setOverlayCallback([this](void* commandBuffer) {
                    if (pendingDrawData_) {
                        ImGui_ImplVulkan_RenderDrawData(
                                pendingDrawData_,
                                static_cast<VkCommandBuffer>(commandBuffer));
                    }
                });

                vulkanInitialized_ = true;
            }
        } else
#endif
        {
            // GL path — reinitialize for OpenGL (undo the InitForOther from delegated ctor)
            ImGui_ImplGlfw_Shutdown();
            ImGui_ImplGlfw_InitForOpenGL(static_cast<GLFWwindow*>(canvas.windowPtr()), true);
#ifdef __EMSCRIPTEN__
            ImGui_ImplOpenGL3_Init("#version 300 es");
#else
            ImGui_ImplOpenGL3_Init("#version 330 core");
#endif
            glInitialized_ = true;
        }

        canvas.onMonitorChange([this, window = static_cast<GLFWwindow*>(canvas.windowPtr())](int) {
            setFontScale(ImGui_ImplGlfw_GetContentScaleForWindow(window));
        });
    }

    ImguiContext(ImguiContext&&) = delete;
    ImguiContext(const ImguiContext&) = delete;
    ImguiContext& operator=(const ImguiContext&) = delete;

    void render() {
        if (!glInitialized_ && !vulkanInitialized_) return;

        if (!dpiAwareIsConfigured_) {

            ImGuiStyle& style = ImGui::GetStyle();
            style = ImGuiStyle();
            style.FontScaleDpi = dpiScale_;
            style.ScaleAllSizes(dpiScale_);

            dpiAwareIsConfigured_ = true;
        }

        if (glInitialized_) ImGui_ImplOpenGL3_NewFrame();
#ifdef THREEPP_WITH_VULKAN
        if (vulkanInitialized_) ImGui_ImplVulkan_NewFrame();
#endif
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        try {
            onRender();
        } catch (...) {
            // The UI code threw partway through the frame. Close the frame without drawing it, so
            // the next render() opens a clean one, and leave nothing for the Vulkan overlay to
            // replay. ImGui closes a window the throw left open; with its asserts off, because
            // this is an exception passing through, not a call it should flag.
            ImGuiIO& io = ImGui::GetIO();
            const bool assertOnError = io.ConfigErrorRecoveryEnableAssert;
            io.ConfigErrorRecoveryEnableAssert = false;
            ImGui::EndFrame();
            io.ConfigErrorRecoveryEnableAssert = assertOnError;
            pendingDrawData_ = nullptr;
            throw;
        }

        ImGui::Render();

        if (glInitialized_) {
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        }
#ifdef THREEPP_WITH_VULKAN
        if (vulkanInitialized_) {
            pendingDrawData_ = ImGui::GetDrawData();
        }
#endif
    }

    virtual ~ImguiContext() {
        if (glInitialized_) ImGui_ImplOpenGL3_Shutdown();
#ifdef THREEPP_WITH_VULKAN
        if (vulkanInitialized_) {
            if (vulkanRenderer_) vulkanRenderer_->setOverlayCallback(nullptr);
            // Drain any pending GPU work before tearing down ImGui's
            // descriptor sets / pipelines.
            vkDeviceWaitIdle(static_cast<VkDevice>(vulkanRenderer_->nativeDevice()));
            ImGui_ImplVulkan_Shutdown();
            if (vulkanDescriptorPool_) {
                vkDestroyDescriptorPool(
                        static_cast<VkDevice>(vulkanRenderer_->nativeDevice()),
                        vulkanDescriptorPool_, nullptr);
            }
        }
#endif
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }

    void setFontScale(float scale) {
        dpiAwareIsConfigured_ = false;
        dpiScale_ = scale;
    }

    [[nodiscard]] float dpiScale() const {
        return dpiScale_;
    }

protected:
    virtual void onRender() = 0;

private:
    bool glInitialized_ = false;
    bool vulkanInitialized_ = false;
    bool dpiAwareIsConfigured_ = true;
    float dpiScale_ = 1.f;
    ImDrawData* pendingDrawData_ = nullptr;
#ifdef THREEPP_WITH_VULKAN
    threepp::VulkanRenderer* vulkanRenderer_ = nullptr;
    VkDescriptorPool vulkanDescriptorPool_ = VK_NULL_HANDLE;
#endif
};

THREEPP_IMGUI_QUIET_BEGIN
class THREEPP_IMGUI_DEPRECATED("Dear ImGui helpers are deprecated: use threepp::ui (threepp/ui/ui.hpp)") ImguiFunctionalContext: public ImguiContext {

public:
    explicit ImguiFunctionalContext(void* window, std::function<void()> f)
        : ImguiContext(window),
          f_(std::move(f)) {}

    explicit ImguiFunctionalContext(const threepp::Canvas& canvas, std::function<void()> f)
        : ImguiContext(canvas),
          f_(std::move(f)) {}

    ImguiFunctionalContext(const threepp::Canvas& canvas, threepp::Renderer& renderer, std::function<void()> f)
        : ImguiContext(canvas, renderer),
          f_(std::move(f)) {}

protected:
    void onRender() override {
        f_();
    }

private:
    std::function<void()> f_;
};
THREEPP_IMGUI_QUIET_END

#endif//THREEPP_IMGUI_HELPER_HPP
