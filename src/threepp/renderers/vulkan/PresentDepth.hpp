// PresentDepth: how many pictures a program that waits for the screen may have ahead of it.
//
// Every picture that waits its turn is one refresh of delay between the mouse and the screen, so the fewest that
// keep the picture moving are the best:
//   1: the processor's and the graphics card's work for a picture, one after the other, are done before the desktop
//      wants it. That is most of a refresh, or less than half of one: see DxgiSwapchain::oneAheadMs().
//   2: they fit in two refreshes, and each by itself in one. The two overlap: the processor is on the next picture
//      while the card draws this one. Two will also do when the card is far too slow for the screen: when a picture
//      has been shown it is still at the next one, and a third could only wait behind that.
//   3: otherwise. The screen cannot be followed, and the third picture keeps the wait for it from costing speed on
//      top: without it 9 ms of processor and 20 ms of graphics card run at 46 pictures a second instead of 50.
//
// Nobody says for sure how early the desktop wants a picture, so the outcome counts as well: when pictures keep missing
// their refresh though the work for them was short, one more goes ahead. The cause may have been another program, so
// fewer are tried again later, each time after twice as long. And when three do not help either, it was not for want of
// pictures: a monitor that runs slower than it says does that.
//
// Going up is quick, because every picture that comes late is seen as a stop. Going down waits until the work has
// been light for two seconds. Each change is one uneven step on the screen.

#ifndef THREEPP_VULKAN_PRESENT_DEPTH_HPP
#define THREEPP_VULKAN_PRESENT_DEPTH_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace threepp::vulkan {

    class PresentDepth {

    public:
        static constexpr std::uint32_t kMost = 3;

        // One frame, in milliseconds.
        struct Frame {
            float cpuMs; // the processor's work, without what it spent waiting
            float gpuMs; // the graphics card's work, without the frame before
            float tookMs;// from the end of the frame before to the end of this one, the wait for the screen included
        };

        // refreshMs: from one refresh of the monitor to the next. oneAheadMs: how long the work for a picture may take
        // with one ahead. Returns how many pictures may be ahead from here on.
        std::uint32_t update(const Frame& frame, float refreshMs, float oneAheadMs) {

            if (frame.cpuMs > kPauseMs) return ahead_;
            cpu_[next_] = frame.cpuMs;
            gpu_[next_] = frame.gpuMs;
            next_ = (next_ + 1) % kFrames;
            seen_ = std::min(seen_ + 1, kFrames);
            ++held_;
            if (trusted_ > 0) --trusted_;

            // The first frames after a change are uneven by themselves.
            const bool inVain = trusted_ > 0 && least_ == 1;
            const bool late = held_ > 2 && !inVain && frame.tookMs > 1.5f * refreshMs &&
                              std::max(frame.cpuMs, frame.gpuMs) < refreshMs;
            late_ = late ? late_ + 1.f : std::max(0.f, late_ - kLateForgotten);
            if (seen_ < kSpikes + 1) return ahead_;

            const Work work = usual();
            if (late_ > kLateMost) {
                least_ = ahead_ < kMost ? ahead_ + 1 : 1;
                leastWork_ = work.both;
                trusted_ = trust_;
                trust_ = std::min(2 * trust_, kLongestTrust);
                late_ = 0.f;
            }

            const std::uint32_t needed = needs(work, refreshMs, oneAheadMs, 1.f);
            if (needed > ahead_) return change(needed);
            // Down only with room to spare, so that work just at the limit does not go back and forth.
            const std::uint32_t enough = needs(work, refreshMs, oneAheadMs, kRoom);
            if (enough == ahead_ && trusted_ == 0 && held_ > kLongHeld) trust_ = kFirstTrust;
            calm_ = enough < ahead_ ? calm_ + 1 : 0;
            return calm_ < kCalmFrames ? ahead_ : change(enough);
        }

        [[nodiscard]] std::uint32_t ahead() const { return ahead_; }

    private:
        static constexpr std::size_t kFrames = 60;// looked back on
        static constexpr std::size_t kSpikes = 3; // of those, how many may be over: a stop now and then is not a load
        static constexpr std::uint32_t kCalmFrames = 120;
        static constexpr float kRoom = 0.85f;
        // Longer than this between two frames is a pause and no work: a window being dragged, a program that draws
        // only when something has changed.
        static constexpr float kPauseMs = 250.f;
        // Work, in refreshes, that two pictures ahead are taken to be enough for until some are seen to come late.
        static constexpr float kFitsTwo = 1.75f;
        // More pictures late than this are too many. One is forgotten every five seconds.
        static constexpr float kLateMost = 3.f, kLateForgotten = 1.f / 300.f;
        static constexpr std::uint32_t kFirstTrust = 600, kLongestTrust = 36000, kLongHeld = 3600;// frames

        using Frames = std::array<float, kFrames>;

        struct Work {
            float cpu, gpu;// of a frame, on average
            float both;    // the two together, in the longest of the frames looked back on but for the kSpikes longest
        };

        [[nodiscard]] Work usual() const {

            Work work{};
            Frames both{};
            for (std::size_t i = 0; i < seen_; ++i) {
                work.cpu += cpu_[i] / static_cast<float>(seen_);
                work.gpu += gpu_[i] / static_cast<float>(seen_);
                both[i] = cpu_[i] + gpu_[i];
            }
            const auto at = both.begin() + static_cast<std::ptrdiff_t>(kSpikes);
            std::nth_element(both.begin(), at, both.begin() + static_cast<std::ptrdiff_t>(seen_), std::greater<>());
            work.both = *at;
            return work;
        }

        // room: how much of each limit may be used.
        [[nodiscard]] std::uint32_t needs(const Work& work, float refreshMs, float oneAheadMs, float room) const {

            const std::uint32_t least = trusted_ > 0 && work.both > 0.7f * leastWork_ ? least_ : 1u;
            if (work.both <= oneAheadMs * room) return least;
            if (std::max(work.cpu, work.gpu) <= refreshMs * room && work.both <= kFitsTwo * refreshMs * room) return std::max(least, 2u);
            // The screen takes a picture up to a refresh after the card has finished it. The next one is on the card
            // in time when the processor needs no longer for it than the card is busy past that; being late in one
            // frame out of five costs next to nothing.
            if (work.gpu * room >= work.cpu + 0.8f * refreshMs) return std::max(least, 2u);
            return kMost;
        }

        std::uint32_t change(std::uint32_t ahead) {

            ahead_ = ahead;
            calm_ = held_ = 0;
            late_ = 0.f;
            return ahead_;
        }

        Frames cpu_{}, gpu_{};
        std::size_t next_ = 0, seen_ = 0;
        std::uint32_t ahead_ = 2;           // until the first frames have shown their work
        std::uint32_t calm_ = 0, held_ = 0;// frames that would do with fewer, and frames since the last change
        float late_ = 0.f;

        // What late pictures have taught: with about this much work, fewer than `least_` are too few. Trusted for a
        // while only. 1 says that more did not help.
        std::uint32_t least_ = 1;
        float leastWork_ = 0.f;
        std::uint32_t trusted_ = 0, trust_ = kFirstTrust;// frames left of it, and frames the next lesson gets
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_PRESENT_DEPTH_HPP
