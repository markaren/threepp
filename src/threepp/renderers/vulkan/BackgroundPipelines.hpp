// BackgroundPipelines — compute pipelines compiled while frames keep drawing.
//
// A driver compiles a pipeline on the thread that asks for it, and the deferred
// shade's longest kernels take a minute and more: a variant first needed mid-run
// (a rect light, an ocean feature, MSAA) froze the app for that long. start() asks on a thread of
// its own, with a pipeline cache of its own: a copy of the run's compiles, which
// the render thread merges into and so a worker may not read. take() hands the
// finished pipeline to the render thread and merges that cache back, from which
// the save writes it to disk.
//
// A compile cannot be cancelled. A teardown while one runs either waits for it,
// or leaves it to the process exit (shutdown): the thread is detached, and what
// it reads stays alive.
//
// Every member is the render thread's; a worker sees only its own job.

#ifndef THREEPP_VULKAN_BACKGROUND_PIPELINES_HPP
#define THREEPP_VULKAN_BACKGROUND_PIPELINES_HPP

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace threepp::vulkan {

    class BackgroundPipelines {

    public:
        // The create, into `cache`. Runs on the worker: it may read only that,
        // the device, what the job's `keepAlive` holds and caches that nothing
        // merges into or destroys while it runs. Throws on failure.
        using Build = std::function<VkPipeline(VkPipelineCache cache)>;

        enum class State { None,
                           Compiling,
                           Ready,
                           Failed };

        struct Result {
            State state = State::None;
            VkPipeline pipeline = VK_NULL_HANDLE;// Ready: the caller's from now on
            double ms = 0.0;                     // Ready: what the compile took
            std::exception_ptr error;            // Failed
        };

        BackgroundPipelines() = default;
        BackgroundPipelines(const BackgroundPipelines&) = delete;
        BackgroundPipelines& operator=(const BackgroundPipelines&) = delete;
        ~BackgroundPipelines() {
            // shutdown() has emptied the list; a thread must not be destroyed joinable.
            for (auto& job : jobs_) {
                if (job->thread.joinable()) job->thread.detach();
            }
        }

        // Runs `build` for `key` on a thread of its own, with a cache that starts
        // as a copy of `seed`. `mb`: the memory it may take (busyMB). False when
        // there is a job for the key already, or no thread or cache could be made.
        bool start(VkDevice device, uint64_t key, uint32_t mb, std::shared_ptr<const void> keepAlive,
                   VkPipelineCache seed, Build build) {
            if (find(key) != jobs_.end()) return false;
            auto job       = std::make_shared<Job>();
            job->key       = key;
            job->mb        = mb;
            job->keepAlive = std::move(keepAlive);
            job->build     = std::move(build);
            std::vector<char> data;
            std::size_t size = 0;
            if (seed != VK_NULL_HANDLE && vkGetPipelineCacheData(device, seed, &size, nullptr) == VK_SUCCESS) {
                data.resize(size);
                // VK_INCOMPLETE (it grew meanwhile) leaves a usable prefix.
                if (vkGetPipelineCacheData(device, seed, &size, data.data()) < 0) size = 0;
                data.resize(size);
            }
            VkPipelineCacheCreateInfo ci{};
            ci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
            ci.initialDataSize = data.size();
            ci.pInitialData    = data.data();
            if (vkCreatePipelineCache(device, &ci, nullptr, &job->cache) != VK_SUCCESS) return false;
            jobs_.reserve(jobs_.size() + 1u);
            try {
                job->thread = std::thread([job] {
                    const auto t0 = std::chrono::steady_clock::now();
                    try {
                        job->pipeline = job->build(job->cache);
                    } catch (...) {
                        job->error = std::current_exception();
                    }
                    job->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    job->done.store(true, std::memory_order_release);
                });
            } catch (const std::system_error&) {
                vkDestroyPipelineCache(device, job->cache, nullptr);
                return false;
            }
            jobs_.push_back(std::move(job));
            return true;
        }

        // There is a job for `key`, finished or not.
        [[nodiscard]] bool has(uint64_t key) const {
            return std::any_of(jobs_.begin(), jobs_.end(), [key](const auto& job) { return job->key == key; });
        }

        // A job for `key` is still compiling.
        [[nodiscard]] bool compiling(uint64_t key) const {
            return std::any_of(jobs_.begin(), jobs_.end(),
                               [key](const auto& job) { return job->key == key && !job->finished(); });
        }

        // Any job is.
        [[nodiscard]] bool busy() const {
            return std::any_of(jobs_.begin(), jobs_.end(), [](const auto& job) { return !job->finished(); });
        }

        // The memory the jobs still compiling may take, in MB. 0: there are none.
        [[nodiscard]] uint64_t busyMB() const {
            uint64_t mb = 0;
            for (const auto& job : jobs_) mb += job->finished() ? 0u : job->mb;
            return mb;
        }

        // The job for `key`. While it compiles nothing changes; a finished one
        // leaves the list, its cache merged into `mergeInto`.
        Result take(VkDevice device, VkPipelineCache mergeInto, uint64_t key) {
            const auto it = find(key);
            if (it == jobs_.end()) return {};
            Job& job = **it;
            if (!job.finished()) return {State::Compiling, VK_NULL_HANDLE, 0.0, {}};
            if (job.thread.joinable()) job.thread.join();
            merge(device, mergeInto, job);
            Result r{job.error ? State::Failed : State::Ready, job.pipeline, job.ms, job.error};
            jobs_.erase(it);
            return r;
        }

        // Blocks until the job for `key` has finished (nothing to wait for
        // without one): for a caller with nothing to draw with, which would
        // otherwise compile the same pipeline a second time.
        void wait(uint64_t key) {
            const auto it = find(key);
            if (it != jobs_.end() && (*it)->thread.joinable()) (*it)->thread.join();
        }

        // Teardown. Waits for what still compiles — or, with `leave` (the device
        // is not destroyed), detaches it: the thread keeps its job, so its cache,
        // its pipeline and what it reads are never destroyed under it. Finished
        // compiles are merged into `mergeInto`.
        void shutdown(VkDevice device, VkPipelineCache mergeInto, bool leave) noexcept {
            for (auto& job : jobs_) {
                if (leave && !job->finished()) {
                    job->thread.detach();
                    continue;
                }
                if (job->thread.joinable()) job->thread.join();
                merge(device, mergeInto, *job);
                if (job->pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, job->pipeline, nullptr);
            }
            jobs_.clear();
        }

    private:
        struct Job {
            uint64_t key = 0;
            uint32_t mb = 0;
            VkPipelineCache cache = VK_NULL_HANDLE;
            std::shared_ptr<const void> keepAlive;
            Build build;
            std::thread thread;
            // Set by the worker once the fields below are written.
            std::atomic<bool> done{false};
            VkPipeline pipeline = VK_NULL_HANDLE;
            double ms = 0.0;
            std::exception_ptr error;

            [[nodiscard]] bool finished() const { return done.load(std::memory_order_acquire); }
        };

        std::vector<std::shared_ptr<Job>>::iterator find(uint64_t key) {
            return std::find_if(jobs_.begin(), jobs_.end(), [key](const auto& job) { return job->key == key; });
        }

        static void merge(VkDevice device, VkPipelineCache into, Job& job) noexcept {
            if (job.cache == VK_NULL_HANDLE) return;
            // A merge that fails loses the entry for the next run, nothing else.
            if (into != VK_NULL_HANDLE && !job.error) (void) vkMergePipelineCaches(device, into, 1, &job.cache);
            vkDestroyPipelineCache(device, job.cache, nullptr);
            job.cache = VK_NULL_HANDLE;
        }

        std::vector<std::shared_ptr<Job>> jobs_;
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_BACKGROUND_PIPELINES_HPP
