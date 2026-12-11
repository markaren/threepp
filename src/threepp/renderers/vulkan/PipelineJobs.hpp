// PipelineJobs — pipelines compiled side by side while the renderer starts.
//
// A driver compiles a pipeline on the thread that asks for it, so asked for one
// after another the start-up's pipelines cost the sum of their compiles. Between
// begin() and finish(), add() queues the compile for a few worker threads and
// finish() hands out the handles; outside that window add() builds at once, on
// the calling thread, so a pass built later (a second view's) behaves as it
// always did.
//
// Only the compile runs on the other thread: it must read nothing but what it
// owns or what lives until finish() (the device, the pipeline cache, which
// Vulkan synchronises itself, a layout, an embedded SPIR-V blob), and `out`
// is written on the caller's thread, in finish().

#ifndef THREEPP_VULKAN_PIPELINE_JOBS_HPP
#define THREEPP_VULKAN_PIPELINE_JOBS_HPP

#include <vulkan/vulkan.h>

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace threepp::vulkan {

    // Whether a start-up pipeline may compile off the calling thread. Not on
    // Apple: MoltenVK translates the shader on the thread that asks, and a
    // secondary thread's 512 KB stack is not what that was built against.
#if defined(__APPLE__)
    inline constexpr bool kThreadedPipelineBuilds = false;
#else
    inline constexpr bool kThreadedPipelineBuilds = true;
#endif

    class PipelineJobs {

    public:
        PipelineJobs() = default;
        PipelineJobs(const PipelineJobs&) = delete;
        PipelineJobs& operator=(const PipelineJobs&) = delete;

        void begin() { deferring_ = kThreadedPipelineBuilds; }

        // `out` stays where it is until finish() (or is never read: abandon()).
        void add(VkPipeline& out, std::function<VkPipeline()> build) {
            if (!deferring_) {
                out = build();
                return;
            }
            std::size_t queued = 0;
            {
                std::lock_guard lock(mutex_);
                jobs_.push_back(std::make_unique<Job>(Job{&out, std::move(build), VK_NULL_HANDLE, nullptr}));
                queued = jobs_.size();
            }
            ready_.notify_one();
            // Half the machine, and no more than there is work: each compile
            // holds its own memory, and a software driver's is a large one.
            const std::size_t limit = std::max(1u, std::thread::hardware_concurrency() / 2);
            if (workers_.size() < std::min(limit, queued)) {
                // A thread that cannot start leaves its share to the others,
                // and finish() takes what is left.
                try {
                    workers_.emplace_back([this] { work(); });
                } catch (const std::system_error&) {
                }
            }
        }

        // Compiles what is left, hands every job its pipeline, then rethrows the
        // first failure.
        void finish() {
            deferring_ = false;
            drain();
            std::exception_ptr first;
            for (auto& j : jobs_) {
                *j->out = j->result;
                if (j->error && !first) first = j->error;
            }
            reset();
            if (first) std::rethrow_exception(first);
        }

        // A start-up that threw: the owners of `out` are on their way out. Drops
        // what has not started, waits for what has and destroys what it built.
        // Call before anything a job reads is destroyed; nothing to do after
        // finish().
        void abandon(VkDevice device) noexcept {
            deferring_ = false;
            {
                std::lock_guard lock(mutex_);
                next_ = jobs_.size();
            }
            drain();
            for (auto& j : jobs_) {
                if (j->result != VK_NULL_HANDLE) vkDestroyPipeline(device, j->result, nullptr);
            }
            reset();
        }

    private:
        struct Job {
            VkPipeline* out;
            std::function<VkPipeline()> build;
            VkPipeline result;
            std::exception_ptr error;
        };

        // One thread's loop: the next job, until there is none and no more come.
        void work() noexcept {
            for (;;) {
                Job* job = nullptr;
                {
                    std::unique_lock lock(mutex_);
                    ready_.wait(lock, [this] { return next_ < jobs_.size() || closed_; });
                    if (next_ >= jobs_.size()) return;
                    job = jobs_[next_++].get();
                }
                try {
                    job->result = job->build();
                } catch (...) {
                    job->error = std::current_exception();
                }
            }
        }

        // The queue is closed: this thread works through it too, then joins.
        void drain() noexcept {
            {
                std::lock_guard lock(mutex_);
                closed_ = true;
            }
            ready_.notify_all();
            work();
            for (auto& w : workers_) w.join();
            workers_.clear();
        }

        void reset() noexcept {
            jobs_.clear();
            next_ = 0;
            closed_ = false;
        }

        std::vector<std::unique_ptr<Job>> jobs_;
        std::vector<std::thread> workers_;
        std::mutex mutex_;
        std::condition_variable ready_;
        std::size_t next_ = 0;
        bool closed_ = false;
        bool deferring_ = false;
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_PIPELINE_JOBS_HPP
