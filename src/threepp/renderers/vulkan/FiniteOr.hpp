// The floats a public setter takes, made safe to keep.
//
// NaN passes every clamp the setters use: `x < 0 ? 0 : x`, std::clamp and std::max all hand it
// back, since every comparison with it is false, and an infinity gets past the clamps that have
// one bound. Stored, such a value reaches the shaders; a render scale of NaN reaches a device
// wait and an allocation with a NaN extent. finiteOr(value, fallback, setter) gives a value that
// is not finite up for `fallback` (the setting as it stands, or its documented default where it
// has no state to stand on), and the setter says so once, however often it is called with one.

#ifndef THREEPP_VULKAN_FINITE_OR_HPP
#define THREEPP_VULKAN_FINITE_OR_HPP

#include "VulkanLog.hpp"

#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/math/Vector4.hpp"

#include <cmath>
#include <mutex>
#include <set>
#include <string>

namespace threepp::vulkan {

    // True when `value` is finite. When it is not, the setter named is warned about, the first time only.
    inline bool finiteOrWarn(double value, const char* setter) {
        if (std::isfinite(value)) return true;
        static std::mutex            lock;
        static std::set<std::string> said;
        bool                         first = false;
        {
            const std::lock_guard guard(lock);
            first = said.emplace(setter).second;
        }
        if (first) {
            THREEPP_LOG(kLogRenderer, Warn) << setter << ": a value that is not finite (NaN or infinity) is ignored, "
                                            << "the setting stays as it was";
        }
        return false;
    }

    inline float finiteOr(float value, float fallback, const char* setter) {
        return finiteOrWarn(value, setter) ? value : fallback;
    }

    inline double finiteOr(double value, double fallback, const char* setter) {
        return finiteOrWarn(value, setter) ? value : fallback;
    }

    // Component by component: one bad one leaves its own component as it was.
    inline Vector3 finiteOr(const Vector3& value, const Vector3& fallback, const char* setter) {
        return {finiteOr(value.x, fallback.x, setter), finiteOr(value.y, fallback.y, setter),
                finiteOr(value.z, fallback.z, setter)};
    }

    inline Vector4 finiteOr(const Vector4& value, const Vector4& fallback, const char* setter) {
        return {finiteOr(value.x, fallback.x, setter), finiteOr(value.y, fallback.y, setter),
                finiteOr(value.z, fallback.z, setter), finiteOr(value.w, fallback.w, setter)};
    }

    inline Color finiteOr(const Color& value, const Color& fallback, const char* setter) {
        return {finiteOr(value.r, fallback.r, setter), finiteOr(value.g, fallback.g, setter),
                finiteOr(value.b, fallback.b, setter)};
    }

}// namespace threepp::vulkan

#endif// THREEPP_VULKAN_FINITE_OR_HPP
