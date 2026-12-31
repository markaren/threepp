// A value that goes through given ones at given times, for movements that are planned as a whole.

#ifndef THREEPP_CHARACTERTRACK_HPP
#define THREEPP_CHARACTERTRACK_HPP

#include "CharacterMath.hpp"

#include <optional>
#include <vector>

namespace threepp::character {

    // Joined by a cubic without overshoot: between two equal keys it stands still. A key may say how fast the
    // value passes it.
    template<class T>
    class Track {

    public:
        struct Key {
            float t = 0.f;
            T value{};
            std::optional<T> rate;
        };

        Track() = default;
        Track(std::initializer_list<Key> keys) {
            for (const auto& k : keys) add(k.t, k.value, k.rate);
        }

        // Later than the one before; one that is not is left out.
        void add(float t, const T& value, const std::optional<T>& rate = std::nullopt) {
            if (keys_.empty() || t > keys_.back().t + 1e-4f) keys_.push_back({t, value, rate});
        }

        [[nodiscard]] bool empty() const { return keys_.empty(); }
        [[nodiscard]] float begin() const { return keys_.front().t; }
        [[nodiscard]] float end() const { return keys_.back().t; }

        T operator()(float x) const {

            if (x <= keys_.front().t) return keys_.front().value;
            if (x >= keys_.back().t) return keys_.back().value;
            std::size_t i = 0;
            while (x > keys_[i + 1].t) ++i;
            const auto &a = keys_[i], &b = keys_[i + 1];
            const float h = b.t - a.t, u = (x - a.t) / h, u2 = u * u, u3 = u2 * u;
            return a.value * (2 * u3 - 3 * u2 + 1) + rate(i) * ((u3 - 2 * u2 + u) * h) + b.value * (3 * u2 - 2 * u3) + rate(i + 1) * ((u3 - u2) * h);
        }

    private:
        std::vector<Key> keys_;

        static float between(float a, float b) { return a * b <= 0.f ? 0.f : 2.f * a * b / (a + b); }
        static Vector3 between(const Vector3& a, const Vector3& b) { return {between(a.x, b.x), between(a.y, b.y), between(a.z, b.z)}; }

        [[nodiscard]] T slope(std::size_t i) const { return (keys_[i + 1].value - keys_[i].value) * (1.f / (keys_[i + 1].t - keys_[i].t)); }

        // It starts and ends at rest unless its first and last keys say otherwise.
        [[nodiscard]] T rate(std::size_t i) const {
            if (keys_[i].rate) return *keys_[i].rate;
            if (i == 0 || i + 1 == keys_.size()) return T{};
            return between(slope(i - 1), slope(i));
        }
    };

}// namespace threepp::character

#endif//THREEPP_CHARACTERTRACK_HPP
