// Numbers as text, read and written the same wherever the program runs: the
// decimal point is a '.', whatever the C locale says.

#ifndef THREEPP_UTILS_NUMBERTEXT_HPP
#define THREEPP_UTILS_NUMBERTEXT_HPP

#include <charconv>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>

namespace threepp::utils {

    // Reads the number that stands at `p`, a float or a double, and moves `p` past
    // it. False, with `p` and `number` as they were, where none stands: white space,
    // "inf" and "nan" are none, nor is what is too large for the type.
    template<class T>
    bool readNumber(const char*& p, const char* end, T& number) {

        const char* digits = p;
        if (digits != end && (*digits == '+' || *digits == '-')) ++digits;
        if (digits == end || !(*digits == '.' || (*digits >= '0' && *digits <= '9'))) return false;
        const char* first = p != end && *p == '+' ? p + 1 : p;// from_chars takes no plus sign

        T value{};
#if defined(__cpp_lib_to_chars)
        const auto [next, error] = std::from_chars(first, end, value);
        if (error != std::errc()) return false;
        p = next;
#else
        // libc++ without floating-point from_chars (see ColladaLoader.cpp): a
        // stream with the "C" locale's point reads what is a number.
        const auto digitsFrom = [&](const char* at) {
            while (at != end && *at >= '0' && *at <= '9') ++at;
            return at;
        };
        const char* next = digitsFrom(first != end && *first == '-' ? first + 1 : first);
        if (next != end && *next == '.') next = digitsFrom(next + 1);
        if (next != end && (*next == 'e' || *next == 'E')) {
            const char* power = next + 1;
            if (power != end && (*power == '+' || *power == '-')) ++power;
            if (digitsFrom(power) != power) next = digitsFrom(power);
        }
        std::istringstream in(std::string(first, next));
        in.imbue(std::locale::classic());
        if (!(in >> value) || !std::isfinite(value)) return false;
        p = next;
#endif
        number = value;
        return true;
    }

    // The same from the front of a text, which keeps what comes after it.
    template<class T>
    bool readNumber(std::string_view& text, T& number) {
        const char* p = text.data();
        if (!readNumber(p, text.data() + text.size(), number)) return false;
        text.remove_prefix(static_cast<size_t>(p - text.data()));
        return true;
    }

    // "12.500000": what std::to_string writes in the "C" locale, with `decimals` places.
    inline std::string writeNumber(double number, int decimals = 6) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::fixed << std::setprecision(decimals) << number;
        return out.str();
    }

}// namespace threepp::utils

#endif//THREEPP_UTILS_NUMBERTEXT_HPP
