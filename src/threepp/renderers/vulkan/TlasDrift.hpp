// TlasDrift: when the top-level acceleration structure is worth building anew.
//
// A refit (MODE_UPDATE) moves the boxes of the tree and keeps its shape, and the
// shape is the one the instances' places gave at the last full build. Rows that
// were neighbours then and are not now hold their common boxes open over
// everything in between, and every ray that passes there walks into all of them.
// The picture is right and the frame is slow, for as long as nothing else asks
// for a build: 5,000 leaves walking about at 4 m/s took a 7.5 ms frame to 24 ms
// in eight seconds, and it stayed there once they stood still; a pool whose rows
// were handed to other trees at once did the same in one frame.
//
// A build is cheap (below), but not free, and one a frame is wasted on instances
// that move a little. So each row that has left its place is charged for what it
// is likely to cost the rays, frame after frame, and the tree is built when that
// sum has reached the price of the build. A pool that jumps is there at once, a
// crowd on foot after some fifteen frames, one car after a few seconds. However
// wrong the estimate is for a scene, the most it can spend is a build a frame.
//
// The prices, on an RTX 5080 at 1920x1080, in units of 1e-5 ms:
//   a row   d^2 / R^2, d how far it is from its place at the build and R the
//           radius about its origin that holds it, at most 256 (16 radii).
//           The crowd above cost the rays that much from 7 to 25 m out, and
//           more than twice that at 2 m; rows handed on at once, as much again.
//   a build what it costs over a refit: 0.16 ms at 15,000 instances, 0.22 at
//           105,000, 0.69 at 405,000.
// A slower GPU pays more for both. Nothing is read back or timed, so a run
// repeats. Rows tlas_gen.comp writes (setGpuTlasInstances) are not seen here.
//
// A tree that did not last long is followed by one built the quick way
// (PREFER_FAST_BUILD): in a wood where plants change their level of detail on
// every frame of a walk, 226,000 instances, such a build cost 0.65 ms over a
// refit and the slow one 1.30, and what the rays lost was too little to measure.
// Once things have come to rest the tree is built the slow way, to stay.
#ifndef THREEPP_VULKAN_TLASDRIFT_HPP
#define THREEPP_VULKAN_TLASDRIFT_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace threepp::vulkan {

    class TlasDrift {
    public:
        // The square of the radius about the object's origin that holds it
        // however it turns, from its bounding sphere; a radius of 0 is an
        // unknown one, taken for 1.
        [[nodiscard]] static float reach2(const float center[3], float radius) {
            if (!(radius > 0.f)) return 1.f;
            const float r = std::sqrt(center[0] * center[0] + center[1] * center[1] + center[2] * center[2]) + radius;
            return r * r;
        }

        // Row `row` is written with the world matrix `m` (column-major). Returns
        // what that changed in the strain, for add(): the rows of one span are
        // written by several threads, each its own.
        [[nodiscard]] int64_t place(size_t row, const float* m, float reach2) {
            if (row >= rows_.size()) return 0;// a new count, which is a full build by itself
            Row& r = rows_[row];
            const float dx = m[12] - r.at[0], dy = m[13] - r.at[1], dz = m[14] - r.at[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            uint32_t w = 0u;
            if (d2 > 0.f) {
                // The mean of the three axes' squared scales: the scale squared
                // of a matrix that does not stretch.
                const float s2 = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[4] * m[4] + m[5] * m[5] + m[6] * m[6] +
                                  m[8] * m[8] + m[9] * m[9] + m[10] * m[10]) *
                                 (1.f / 3.f);
                const float R2 = s2 * reach2;
                w = d2 < kRowMost * R2 ? static_cast<uint32_t>(d2 / R2 * float(kUnit)) : uint32_t(kRowMost) * kUnit;
                w = std::max(w, 1u);// a row that has moved is known by it (built())
            }
            const int64_t change = int64_t(w) - int64_t(r.strain);
            r.strain = w;
            return change;
        }
        void add(int64_t change) { strain_ = static_cast<uint64_t>(int64_t(strain_) + change); }
        // The rows [first, first + count) have been through place().
        void placed(size_t first, size_t count) {
            if (count == 0u || first >= rows_.size()) return;
            const size_t last = std::min(first + count, rows_.size()) - 1u;
            for (size_t b = first / kBlock; b <= last / kBlock; ++b) touched_[b] = 1u;
        }

        // Whether a build of these instances pays by now, this frame counted.
        [[nodiscard]] bool due(size_t instances) const {
            if (quick_ && age_ >= kRest) return true;
            return strain_ > 0u && waste_ + strain_ >= (kBuild + instances * kBuildPer100 / 100u) * kUnit;
        }
        // A frame's rays have been traced through the tree as it is.
        void frame() {
            waste_ += strain_;
            if (age_ < kRest) ++age_;
        }
        // Whether the tree built now had better be a quick one.
        [[nodiscard]] bool quick() const { return age_ < kOften; }

        // The tree was built of `count` instances, at(row) where each one's origin
        // is now: that is its place from here on. `quick`: the quick way.
        template<class At>
        void built(size_t count, At&& at, bool quick = false) {
            quick_ = quick;
            age_   = 0u;
            const size_t before = std::min(rows_.size(), count);
            rows_.resize(count);
            touched_.resize((count + kBlock - 1u) / kBlock, 0u);
            for (size_t b = 0; b < touched_.size(); ++b) {
                if (!touched_[b]) continue;
                touched_[b] = 0u;
                for (size_t i = b * kBlock; i < std::min((b + 1u) * kBlock, before); ++i)
                    if (rows_[i].strain != 0u) settle(i, at(i));
            }
            for (size_t i = before; i < count; ++i) settle(i, at(i));
            strain_ = waste_ = 0u;
        }

        [[nodiscard]] uint64_t strain() const { return strain_ / kUnit; }

    private:
        static constexpr float    kRowMost     = 256.f;
        static constexpr uint32_t kUnit        = 256u;// strains are whole numbers of 1/256: one sum whatever the order
        static constexpr uint64_t kBuild       = 15000u;
        static constexpr uint64_t kBuildPer100 = 14u;// and 0.14 an instance
        static constexpr size_t   kBlock       = 256u;
        static constexpr uint32_t kOften       = 8u; // frames: a tree that lasted no longer is followed by a quick one,
        static constexpr uint32_t kRest        = 32u;// and one that has lasted this long is to last

        struct Row {
            float    at[3] = {0.f, 0.f, 0.f};// its origin at the last build
            uint32_t strain = 0u;
        };
        void settle(size_t i, const std::array<float, 3>& p) {
            std::copy(p.begin(), p.end(), rows_[i].at);
            rows_[i].strain = 0u;
        }

        std::vector<Row>     rows_;
        std::vector<uint8_t> touched_;// blocks of rows placed since the last build
        uint64_t strain_ = 0u;        // the rows' now, in all
        uint64_t waste_  = 0u;        // ...and summed over the frames since the build
        uint32_t age_    = kRest;     // frames since the build, up to kRest
        bool     quick_  = false;     // how it was built
    };

}// namespace threepp::vulkan

#endif//THREEPP_VULKAN_TLASDRIFT_HPP
