// VulkanPipelineCacheShare_test: programs that run at the same time keep each
// other's compiled pipelines in the cache file they share.
//
// Each program loads the file at its start and writes it when it has compiled
// something. It used to write what it held itself, so of two programs that ran
// at once the last to save removed what the other had compiled since. For a
// deferred-shade variant that is one to four minutes, paid again at the next
// start.
//
// A program is a VulkanContext here, with a cheap compute pipeline of its own
// per number. The files are in a folder made for the test, never the
// machine's own ones. Same exit codes as the other Vulkan tests: 0 pass, 1
// fail, 42 (CTest "Skipped") without a Vulkan device.

#include "threepp/canvas/Canvas.hpp"
#include "threepp/renderers/vulkan/VulkanContext.hpp"
#include "threepp/utils/FileLock.hpp"
#include "vulkan_test_util.hpp"

#include <GLFW/glfw3.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace threepp;
using vktest::check;
namespace fs = std::filesystem;

namespace {

    // layout(local_size_x = 1) in;
    // layout(constant_id = 0) const uint kValue = 0u;
    // layout(set = 0, binding = 0) buffer Values { uint value[]; };
    // void main() {
    //     value[gl_GlobalInvocationID.x] = value[gl_GlobalInvocationID.x] * kValue + 7u;
    // }
    constexpr uint32_t kSpv[] = {
            0x07230203, 0x00010600, 0x0008000b, 0x00000020, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
            0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
            0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000a, 0x0000000f, 0x00060010,
            0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x00000007, 0x00000006,
            0x00000004, 0x00030047, 0x00000008, 0x00000002, 0x00050048, 0x00000008, 0x00000000, 0x00000023,
            0x00000000, 0x00040047, 0x0000000a, 0x00000021, 0x00000000, 0x00040047, 0x0000000a, 0x00000022,
            0x00000000, 0x00040047, 0x0000000f, 0x0000000b, 0x0000001c, 0x00040047, 0x00000019, 0x00000001,
            0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
            0x00000020, 0x00000000, 0x0003001d, 0x00000007, 0x00000006, 0x0003001e, 0x00000008, 0x00000007,
            0x00040020, 0x00000009, 0x0000000c, 0x00000008, 0x0004003b, 0x00000009, 0x0000000a, 0x0000000c,
            0x00040015, 0x0000000b, 0x00000020, 0x00000001, 0x0004002b, 0x0000000b, 0x0000000c, 0x00000000,
            0x00040017, 0x0000000d, 0x00000006, 0x00000003, 0x00040020, 0x0000000e, 0x00000001, 0x0000000d,
            0x0004003b, 0x0000000e, 0x0000000f, 0x00000001, 0x0004002b, 0x00000006, 0x00000010, 0x00000000,
            0x00040020, 0x00000011, 0x00000001, 0x00000006, 0x00040020, 0x00000016, 0x0000000c, 0x00000006,
            0x00040032, 0x00000006, 0x00000019, 0x00000000, 0x0004002b, 0x00000006, 0x0000001b, 0x00000007,
            0x0004002b, 0x00000006, 0x0000001e, 0x00000001, 0x0006002c, 0x0000000d, 0x0000001f, 0x0000001e,
            0x0000001e, 0x0000001e, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
            0x00000005, 0x00050041, 0x00000011, 0x00000012, 0x0000000f, 0x00000010, 0x0004003d, 0x00000006,
            0x00000013, 0x00000012, 0x00050041, 0x00000011, 0x00000014, 0x0000000f, 0x00000010, 0x0004003d,
            0x00000006, 0x00000015, 0x00000014, 0x00060041, 0x00000016, 0x00000017, 0x0000000a, 0x0000000c,
            0x00000015, 0x0004003d, 0x00000006, 0x00000018, 0x00000017, 0x00050084, 0x00000006, 0x0000001a,
            0x00000018, 0x00000019, 0x00050080, 0x00000006, 0x0000001c, 0x0000001a, 0x0000001b, 0x00060041,
            0x00000016, 0x0000001d, 0x0000000a, 0x0000000c, 0x00000013, 0x0003003e, 0x0000001d, 0x0000001c,
            0x000100fd, 0x00010038
    };

    GLFWwindow* window = nullptr;

    struct Program {

        // The device is left to the exit of the test: destroying one waits for
        // the driver for seconds.
        vulkan::VulkanContext ctx{window, /*enableRayTracing*/ false, /*vsync*/ false, /*preferHeadlessSurface*/ true,
                                  /*leaveDeviceAtExit*/ true};
        VkDescriptorSetLayout set = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkShaderModule module = VK_NULL_HANDLE;

        Program() {
            VkDescriptorSetLayoutBinding binding{};
            binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            VkDescriptorSetLayoutCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            sci.bindingCount = 1;
            sci.pBindings = &binding;
            require(vkCreateDescriptorSetLayout(ctx.device(), &sci, nullptr, &set));
            VkPipelineLayoutCreateInfo lci{};
            lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            lci.setLayoutCount = 1;
            lci.pSetLayouts = &set;
            require(vkCreatePipelineLayout(ctx.device(), &lci, nullptr, &layout));
            VkShaderModuleCreateInfo mci{};
            mci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            mci.codeSize = sizeof(kSpv);
            mci.pCode = kSpv;
            require(vkCreateShaderModule(ctx.device(), &mci, nullptr, &module));
        }

        ~Program() {
            vkDestroyShaderModule(ctx.device(), module, nullptr);
            vkDestroyPipelineLayout(ctx.device(), layout, nullptr);
            vkDestroyDescriptorSetLayout(ctx.device(), set, nullptr);
        }

        static void require(VkResult r) {
            if (r != VK_SUCCESS) throw std::runtime_error("a Vulkan call failed: " + std::to_string(r));
        }

        void compile(uint32_t number, VkPipelineCache cache) const {
            const VkSpecializationMapEntry entry{0, 0, sizeof(uint32_t)};
            const VkSpecializationInfo si{1, &entry, sizeof(uint32_t), &number};
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = module;
            ci.stage.pName = "main";
            ci.stage.pSpecializationInfo = &si;
            ci.layout = layout;
            VkPipeline pipeline = VK_NULL_HANDLE;
            require(vkCreateComputePipelines(ctx.device(), cache, 1, &ci, nullptr, &pipeline));
            vkDestroyPipeline(ctx.device(), pipeline, nullptr);
        }

        [[nodiscard]] size_t bytes(VkPipelineCache cache) const {
            size_t n = 0;
            require(vkGetPipelineCacheData(ctx.device(), cache, &n, nullptr));
            return n;
        }

        // How many of `numbers` the file has. Creating a pipeline makes a cache
        // grow unless it has that pipeline. Asking the driver for one without
        // compiling (as the deferred shade does) would not tell: it also finds
        // what this process compiled before, whatever the file holds.
        [[nodiscard]] int inFile(const fs::path& path, const std::vector<uint32_t>& numbers) const {
            std::ifstream f(path, std::ios::binary);
            const std::vector<char> data{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
            VkPipelineCacheCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
            ci.initialDataSize = data.size();
            ci.pInitialData = data.data();
            VkPipelineCache cache = VK_NULL_HANDLE;
            require(vkCreatePipelineCache(ctx.device(), &ci, nullptr, &cache));
            int found = 0;
            for (const uint32_t number : numbers) {
                const size_t before = bytes(cache);
                compile(number, cache);
                if (bytes(cache) == before) ++found;
            }
            vkDestroyPipelineCache(ctx.device(), cache, nullptr);
            return found;
        }
    };

    fs::path file, second, lockFile;

    void removeFiles() {
        std::error_code ec;
        for (const auto& p : {file, second}) fs::remove(p, ec);
    }

    double msSince(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

}// namespace

int main() {
    // A folder of the test's own for the cache files, set before the first
    // context looks for them. That one makes it.
    // Its name has letters that no Windows code page has all of.
    const fs::path folder = fs::temp_directory_path() / fs::path(u8"threepp_cache_\u043a\u044d\u0448_\u0141_" + [] {
                                const std::string n = std::to_string(std::random_device{}());
                                return std::u8string(n.begin(), n.end());
                            }());
#ifdef _WIN32
    _wputenv_s(L"THREEPP_VK_PIPELINE_CACHE_DIR", folder.c_str());
#else
    vktest::setEnv("THREEPP_VK_PIPELINE_CACHE_DIR", folder.c_str());
#endif

    std::unique_ptr<Canvas> canvas;
    try {
        canvas = std::make_unique<Canvas>(
                Canvas::Parameters().title("VulkanPipelineCacheShare_test").size(64, 64).headless(true));
        glfwDefaultWindowHints();
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window = glfwCreateWindow(64, 64, "VulkanPipelineCacheShare_test", nullptr, nullptr);
        if (!window) throw std::runtime_error("glfwCreateWindow failed");
        const Program probe;
        file = probe.ctx.pipelineCacheFile();
        const size_t empty = probe.bytes(probe.ctx.compiledCache());
        probe.compile(1, probe.ctx.compiledCache());
        if (probe.bytes(probe.ctx.compiledCache()) == empty) throw std::runtime_error("its pipeline cache keeps nothing");
    } catch (const std::exception& e) {
        std::printf("[skip] Vulkan device unavailable: %s\n", e.what());
        std::error_code ec;
        fs::remove_all(folder, ec);
        return vktest::kSkipCode;
    }
    second = file.parent_path() / (file.stem().string() + ".second.bin");
    lockFile = file.parent_path() / "threepp_pipeline_cache.lock";
    check(fs::equivalent(file.parent_path(), folder), "the cache files are in the test's own folder");

    // Numbers no earlier run has used, so that nothing but the file under test
    // can have their pipelines.
    uint32_t next = std::random_device{}();
    auto number = [&next] { return next++; };

    {
        removeFiles();
        const uint32_t a1 = number(), a2 = number(), b1 = number(), s1 = number(), s2 = number(), none = number();
        auto a = std::make_unique<Program>();
        auto b = std::make_unique<Program>();
        a->compile(a1, a->ctx.pipelineCache());
        a->compile(s1, a->ctx.compiledCache());
        a->ctx.savePipelineCacheNow();
        b->compile(b1, b->ctx.pipelineCache());
        b->compile(s2, b->ctx.compiledCache());
        b->ctx.savePipelineCacheNow();
        {
            const Program c;
            check(c.inFile(file, {none}) == 0, "a pipeline no one has compiled is not in the file");
            check(c.inFile(file, {b1}) == 1, "the last program to save finds its pipeline again");
            check(c.inFile(file, {a1}) == 1, "and so does the one that saved before it");
            check(c.inFile(file, {s1, s2}) == 2, "the shade variants of both are in the first file");
            check(c.inFile(second, {s1, s2}) == 2, "and in the second");
        }
        // Neither has read the other's: what the file has is not in the program.
        a->compile(a2, a->ctx.pipelineCache());
        a.reset();// saves as it ends
        b.reset();// has nothing new
        {
            const Program c;
            check(c.inFile(file, {a1, a2, b1}) == 3, "a program that ends later keeps them all");
            check(c.inFile(second, {s1, s2}) == 2, "also in the second file");
        }
    }

    {
        // Two programs that save at the same moment, again and again, while
        // others start: those read the file, and Windows does not replace a file
        // that is open.
        removeFiles();
        constexpr int kRounds = 25;
        std::vector<uint32_t> all;
        {
            Program a, b;
            std::vector<uint32_t> ofA, ofB;
            for (int i = 0; i < kRounds; ++i) {
                ofA.push_back(number());
                ofB.push_back(number());
            }
            auto run = [](const Program& p, const std::vector<uint32_t>& numbers) {
                for (const uint32_t n : numbers) {
                    p.compile(n, p.ctx.pipelineCache());
                    const_cast<Program&>(p).ctx.savePipelineCacheNow();
                }
            };
            std::atomic<bool> done{false};
            std::thread starts([&] {
                while (!done) {
                    std::ifstream f(file, std::ios::binary);
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    f.close();
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            });
            std::thread other([&] { run(b, ofB); });
            run(a, ofA);
            other.join();
            done = true;
            starts.join();
            all = ofA;
            all.insert(all.end(), ofB.begin(), ofB.end());
        }
        const Program c;
        const int n = c.inFile(file, all);
        check(n == 2 * kRounds, "two that save at once lose nothing: " + std::to_string(n) + " of " +
                                        std::to_string(2 * kRounds));
    }

    {
        // While another program saves, the save between two frames does not wait
        // for it, nor does a program that starts. The next save writes.
        removeFiles();
        const uint32_t n1 = number();
        Program a;
        a.compile(n1, a.ctx.pipelineCache());
        std::unique_ptr<Program> b;// ends after the lock, which its last save would wait for
        {
            const utils::FileLock other(lockFile, std::chrono::milliseconds(0));
            check(other.held(), "the test holds the lock");
            const auto t0 = std::chrono::steady_clock::now();
            a.ctx.savePipelineCacheIfChanged();
            check(msSince(t0) < 100.0, "a save between two frames does not wait for another program");
            check(!fs::exists(file), "and leaves the file to it");
            const auto t1 = std::chrono::steady_clock::now();
            b = std::make_unique<Program>();
            check(msSince(t1) < 15000.0, "nor does a program that starts");
        }
        b.reset();
        for (int i = 0; i < 120; ++i) a.ctx.savePipelineCacheIfChanged();
        const Program c;
        check(c.inFile(file, {n1}) == 1, "it writes the next time it looks");
    }

    // A renderer with a window compiles its shade variants on another thread,
    // and saves the cache on one too.
    vktest::setEnv("THREEPP_VK_SHADE_BACKGROUND", "1");
    {
        // The save waits for the other program there, and goes on by itself.
        // What is compiled meanwhile is saved later.
        removeFiles();
        const uint32_t n1 = number(), n2 = number();
        auto a = std::make_unique<Program>();
        a->compile(n1, a->ctx.compiledCache());
        {
            const utils::FileLock other(lockFile, std::chrono::milliseconds(0));
            const auto t0 = std::chrono::steady_clock::now();
            a->ctx.savePipelineCacheIfChanged();
            check(msSince(t0) < 100.0, "in the background: the frame does not wait for the save");
            check(!fs::exists(file), "which waits for the other program");
            a->compile(n2, a->ctx.compiledCache());
        }
        const auto t0 = std::chrono::steady_clock::now();
        while (!fs::exists(file) && msSince(t0) < 10000.0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        check(fs::exists(file), "and then writes without being asked again");
        a.reset();
        const Program c;
        check(c.inFile(file, {n1, n2}) == 2 && c.inFile(second, {n1, n2}) == 2,
              "what was compiled during the save is saved at the end");
    }

    {
        // A program that ends while its save waits.
        removeFiles();
        const uint32_t n1 = number();
        auto a = std::make_unique<Program>();
        a->compile(n1, a->ctx.pipelineCache());
        auto other = std::make_unique<utils::FileLock>(lockFile, std::chrono::milliseconds(0));
        a->ctx.savePipelineCacheIfChanged();
        std::thread release([&other] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            other.reset();
        });
        a.reset();
        release.join();
        const Program c;
        check(c.inFile(file, {n1}) == 1, "a program that ends finishes the save it has begun");
    }

    {
        // Frames that compile while saves run, in both ways there are: into the
        // cache, and merged into it from a finished compile's own.
        removeFiles();
        std::vector<uint32_t> inBlob, inCompiled;
        {
            Program a;
            for (int i = 0; i < 1200; ++i) {
                if (i % 60 == 0) {
                    inBlob.push_back(number());
                    a.compile(inBlob.back(), a.ctx.pipelineCache());
                }
                if (i % 10 == 0) {
                    inCompiled.push_back(number());
                    VkPipelineCacheCreateInfo ci{};
                    ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
                    VkPipelineCache own = VK_NULL_HANDLE;
                    Program::require(vkCreatePipelineCache(a.ctx.device(), &ci, nullptr, &own));
                    a.compile(inCompiled.back(), own);
                    const VkPipelineCache into = a.ctx.compiledCache();
                    Program::require(vkMergePipelineCaches(a.ctx.device(), into, 1, &own));
                    vkDestroyPipelineCache(a.ctx.device(), own, nullptr);
                }
                a.ctx.savePipelineCacheIfChanged();
            }
        }
        const Program c;
        const int n = c.inFile(file, inBlob) + c.inFile(file, inCompiled) + c.inFile(second, inCompiled);
        const auto all = inBlob.size() + 2 * inCompiled.size();
        check(n == static_cast<int>(all), "frames that compile during the saves lose nothing: " + std::to_string(n) +
                                                  " of " + std::to_string(all));
    }
    vktest::setEnv("THREEPP_VK_SHADE_BACKGROUND", "");

    {
        // A file over the size cap is dropped at the start. The save must not
        // bring it back.
        removeFiles();
        const uint32_t old = number(), fresh = number();
        {
            Program a;
            a.compile(old, a.ctx.pipelineCache());
        }
        std::ofstream(file, std::ios::binary | std::ios::app) << std::string((1u << 20) + 1u, '\0');
        vktest::setEnv("THREEPP_VK_PIPELINE_CACHE_CAP_MB", "1");
        {
            Program a;
            // The cap is the one the program started with.
            vktest::setEnv("THREEPP_VK_PIPELINE_CACHE_CAP_MB", "");
            a.compile(fresh, a.ctx.pipelineCache());
        }
        const auto size = fs::file_size(file);
        check(size < (1u << 20), "a file over the cap stays dropped: " + std::to_string(size) + " bytes");
        const Program c;
        check(c.inFile(file, {fresh}) == 1 && c.inFile(file, {old}) == 0,
              "with the new pipeline and without the old one");
    }

    std::error_code ec;
    fs::remove_all(folder, ec);
    std::printf("%s\n", vktest::failures == 0 ? "all checks passed" : "FAILED");
    return vktest::failures == 0 ? 0 : 1;
}
