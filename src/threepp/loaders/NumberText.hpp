
#ifndef THREEPP_NUMBERTEXT_HPP
#define THREEPP_NUMBERTEXT_HPP

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>

namespace threepp::detail {

    // The number at the start of `token`, with '.' as the decimal point whatever the
    // locale. A leading '+' is allowed, and a number too small or too large for a float
    // reads as 0 or infinity. False, and `number` left as it is, when there is none.
    inline bool parseNumber(std::string_view token, float& number) {

        if (token.starts_with('+')) token.remove_prefix(1);
        const char* const first = token.data();
        const char* const last = first + token.size();

#if defined(__cpp_lib_to_chars)
        float value{};
        const auto error = std::from_chars(first, last, value).ec;
        if (error == std::errc{}) {
            number = value;
            return true;
        }
        if (error != std::errc::result_out_of_range) return false;

        double wide{};
        std::from_chars(first, last, wide);// 0 when it is out of range here too
        constexpr double most = (std::numeric_limits<float>::max)();
        number = std::abs(wide) > most ? std::copysign(std::numeric_limits<float>::infinity(), wide < 0 ? -1.f : 1.f)
                                       : static_cast<float>(wide);
        return true;
#else
        // libc++ without float from_chars (see ColladaLoader.cpp).
        const std::string text(token);
        char* end = nullptr;
        const float value = std::strtof(text.c_str(), &end);
        if (end == text.c_str()) return false;
        number = value;
        return true;
#endif
    }

}// namespace threepp::detail

#endif//THREEPP_NUMBERTEXT_HPP
