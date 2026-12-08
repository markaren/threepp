// ClusterErrorBoost: how far the cluster cut's error is raised while the cull's lists run out, and how it comes back
// down (VulkanCoreClusters.cpp, prepareClusterPass). Plain arithmetic, no device: tests/renderers/ClusterErrorBoost_test.cpp
// drives it with a made-up demand.
//
// The lists have a size; a frame whose cut asks for more loses clusters at random (it has holes). A frame's usage is read
// when its slot comes round again (kFramesInFlight frames later), so the boost each slot was cut with is kept to read it
// against. When a frame ran out, the boost is raised by about how much its demand outgrew the lists (what a cut asks for
// goes as the 3/2 power of its error), once for the event: the frames cut before the raise ran out with the error it has
// answered. While the lists are less than 0.65 full the boost comes back down a step a frame, but not below a floor: the
// last boost seen to fit before they ran out. What a cut asks for can rise in a cliff (a crowd of small instances that
// change level at one error), and without the floor the way down walked back into the same overflow every few frames for
// as long as the view stood. Below the floor the way down is one frame at a time: a frame on the floor looks a step
// below it after a wait, and if that fits the floor comes down to it and the next look follows; if it runs out it is the
// only frame that loses clusters, and the wait doubles, until the last one. The floor goes when the view changes: the
// lists grew, or what a frame on the floor asks for halved.
#ifndef THREEPP_VULKAN_CLUSTERERRORBOOST_HPP
#define THREEPP_VULKAN_CLUSTERERRORBOOST_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace threepp::vulkan {

    // The floor of a small object's tolerance, as a share of tau (cluster_cull.comp). The raise relaxes that floor first
    // (stage one, up to a boost of 1 / kClusterFloorRatio, where it reaches tau), and only then tau itself.
    inline constexpr float kClusterFloorRatio = 0.15f;

    class ClusterErrorBoost {
    public:
        static constexpr uint32_t kMaxSlots = 4;
        static constexpr float kStageOne = 1.f / kClusterFloorRatio;
        static constexpr float kMaxBoost = 32.f * kStageOne;// tau itself raised up to 32 times
        // Frames on the floor before the first look below it (2 s at 60 Hz), and the last wait (32 s).
        static constexpr uint32_t kFloorWait0 = 120u;
        static constexpr uint32_t kFloorWaitMax = 1920u;

        // What the frame that last used `slot` did, read when the slot comes round again. valid: there is a reading (the
        // frame had cluster work); load: what it asked for against the lists' capacity, more than 1 when it ran out;
        // overflowed: it ran out; capacity: the lists' size now (they grow, which lifts the floor).
        void measure(uint32_t slot, bool valid, double load, bool overflowed, uint64_t capacity) {
            const bool probe = probeSlot_ == static_cast<int>(slot);
            if (probe) probeSlot_ = -1;
            if (!valid || slot >= kMaxSlots) return;
            const float measured = slotBoost_[slot];// the boost that frame was cut with
            // lists that have grown since the floor was laid may hold what ran out then
            if (floor_ > 0.f && capacity > floorCapacity_) floor_ = 0.f;
            if (overflowed) {
                if (probe) {
                    // the look below the floor ran out as before: stay on the floor, and look again after twice the
                    // wait, or not at all once the last wait is behind (0)
                    floorWait_ = floorWait_ >= kFloorWaitMax ? 0u : floorWait_ * 2u;
                    floorLeft_ = floorWait_;
                } else if (slotRaise_[slot] == raiseSerial_) {
                    const float step = static_cast<float>(std::clamp(std::pow(std::max(load, 1.0), 2.0 / 3.0), 1.25, 3.0));
                    boost_ = std::min(boost_ * step, kMaxBoost);
                    ++raiseSerial_;
                    // the floor: the last boost seen to fit, when that is above the one that ran out, else where the
                    // raise lands
                    floor_ = fitBoost_ > measured ? std::min(fitBoost_, boost_) : boost_;
                    floorCapacity_ = capacity;
                    floorLoad_ = 0.0;
                    floorWait_ = kFloorWait0;
                    floorLeft_ = floorWait_;
                }
                return;
            }
            if (measured > 0.f) fitBoost_ = measured;
            if (probe && measured > 0.f && floor_ > 0.f) {
                // the look below the floor fitted: the floor comes down to it, and with room to spare the next look follows
                // as soon as this one's reading is in (the way down below a floor is one frame at a time, so where it
                // meets the cliff again a single frame runs out)
                floor_ = measured;
                boost_ = measured;
                floorLoad_ = 0.0;
                floorLeft_ = load < 0.65 ? 0u : floorWait_;
            }
            if (floor_ > 0.f && measured == floor_) {
                // what a frame on the floor asks for: when it has halved, the view has moved off what ran out
                if (floorLoad_ == 0.0) floorLoad_ = load;
                else if (load < 0.5 * floorLoad_) floor_ = 0.f;
            }
            if (load < 0.65) {
                // back down as fast as it came up, to the floor
                const float d = down(boost_);
                if (floor_ > 0.f && d < floor_) {
                    boost_ = floor_;
                    if (floorLeft_ > 0) --floorLeft_;
                } else {
                    boost_ = std::max(1.0f, d);
                }
            }// else it fits with little to spare: hold, or the lists run out again as the error comes back down
        }

        // The boost to cut the frame in `slot` with: the boost, or for a frame on the floor whose wait is over, a step
        // below it.
        float cut(uint32_t slot) {
            if (floor_ > 0.f && boost_ <= floor_ && floorWait_ > 0 && floorLeft_ == 0 && probeSlot_ < 0 && slot < kMaxSlots) {
                probeSlot_ = static_cast<int>(slot);
                floorLeft_ = floorWait_;
                return std::max(1.0f, down(floor_));
            }
            return boost_;
        }

        // The frame in `slot` was cut with `boost`; drawn: it has cluster work, so its usage will be read.
        void cutDone(uint32_t slot, bool drawn, float boost) {
            if (slot >= kMaxSlots) return;
            slotBoost_[slot] = drawn ? boost : 0.f;
            slotRaise_[slot] = raiseSerial_;
            if (!drawn && probeSlot_ == static_cast<int>(slot)) probeSlot_ = -1;
        }

        [[nodiscard]] float boost() const { return boost_; }
        // 0 when there is none
        [[nodiscard]] float floor() const { return floor_; }

    private:
        // the way back down: slowly where it is the small objects', quicker once it was tau itself
        [[nodiscard]] static float down(float b) { return b * (b > kStageOne ? 0.93f : 0.97f); }

        float boost_ = 1.0f;
        std::array<float, kMaxSlots> slotBoost_{};// what each slot was cut with (0: no cluster work)
        std::array<uint32_t, kMaxSlots> slotRaise_{};// the raise each slot was cut after
        uint32_t raiseSerial_ = 0;
        float fitBoost_ = 0.0f;// the last boost a frame was seen to fit with
        float floor_ = 0.0f;
        uint64_t floorCapacity_ = 0;
        double floorLoad_ = 0.0;
        uint32_t floorWait_ = 0;
        uint32_t floorLeft_ = 0;
        int probeSlot_ = -1;// the slot of the look below the floor in flight
    };

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_CLUSTERERRORBOOST_HPP
