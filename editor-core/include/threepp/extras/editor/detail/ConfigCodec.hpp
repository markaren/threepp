// Shared codec for the editor Config family's userData string format.
//
// Every Config serializes itself as a flat `key=value;…` string under one
// userData key. The four value codecs and the pair tokenizer below were
// copy-pasted into ~10 Config translation units (and had already begun to
// drift cosmetically); this header is the single source.
//
// Format stability matters: number() writes the SHORTEST text that reads back as
// the same float, so a value survives a save exactly (a 24-bit encoder
// resolution, a gyro random walk) and re-encoding a decoded value gives the same
// bytes, which keeps saved documents diff-clean. A whole number below a billion
// prints as plain digits, with no decimal point or exponent, as it always has;
// other values may take the exponent form ("1.9e-05"). No locale is consulted,
// writing or reading. Do not change the emitted text without considering every
// saved scene.

#ifndef THREEPP_EXTRAS_EDITOR_DETAIL_CONFIGCODEC_HPP
#define THREEPP_EXTRAS_EDITOR_DETAIL_CONFIGCODEC_HPP

#include "threepp/core/Object3D.hpp"
#include "threepp/math/Color.hpp"

#include <any>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace threepp::editor::codec {

    // The shortest text that reads back as the same float (see header note).
    inline std::string number(float value) {

        // Whole numbers keep plain digits: to_chars alone would write 1e6 as "1e+06".
        const bool whole = std::fabs(value) < 1e9f && value == std::trunc(value);

        // The longest text either call can write is 15 characters; to_chars stops
        // at the end of the buffer rather than past it.
        char buffer[32];
        const auto result = whole ? std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed)
                                  : std::to_chars(buffer, buffer + sizeof(buffer), value);
        return result.ec == std::errc{} ? std::string(buffer, result.ptr) : std::string("0");
    }

    // Finite or the fallback: std::stof also takes "nan" and "inf", which pass
    // every std::max and std::clamp that guards a field on its way to the physics
    // engine. Locale-free, unlike std::stof; like it, a leading blank, a leading
    // '+' and trailing text after the number are accepted.
    inline float toFloat(std::string_view text, float fallback) {

        while (!text.empty() && (text.front() == ' ' || (text.front() >= '\t' && text.front() <= '\r'))) {
            text.remove_prefix(1);
        }
        if (text.size() > 1 && text.front() == '+' && text[1] != '-') text.remove_prefix(1);// from_chars takes no plus sign

        float value = 0.f;
#if defined(__cpp_lib_to_chars)
        if (std::from_chars(text.data(), text.data() + text.size(), value).ec != std::errc{}) return fallback;
#else
        // libc++ without floating-point from_chars (see ColladaLoader.cpp): strtof
        // needs a terminator, and the view is a substring, so copy first.
        const std::string copy(text);
        char* end = nullptr;
        value = std::strtof(copy.c_str(), &end);
        if (end == copy.c_str()) return fallback;
#endif
        return std::isfinite(value) ? value : fallback;
    }

    inline int toInt(std::string_view text, int fallback) {

        try {
            return std::stoi(std::string(text));
        } catch (...) {
            return fallback;
        }
    }

    // Accepts what the editor writes ("1"/"0") plus what a hand-edited file is
    // likely to contain.
    inline bool toBool(std::string_view text, bool fallback) {

        if (text.empty()) return fallback;
        if (text == "1" || text == "true" || text == "True") return true;
        if (text == "0" || text == "false" || text == "False") return false;
        return fallback;
    }

    // A colour as the six digits its picker shows.
    inline std::string hex(const Color& colour) {

        char text[8];
        std::snprintf(text, sizeof(text), "%06x", static_cast<unsigned>(colour.getHex()) & 0xffffffu);
        return text;
    }

    inline Color toColor(std::string_view text, const Color& fallback) {

        if (text.size() != 6 || text.find_first_not_of("0123456789abcdefABCDEF") != std::string_view::npos) return fallback;
        return Color(static_cast<unsigned>(std::stoul(std::string(text), nullptr, 16)));
    }

    // The parts of a list: none for an empty text.
    inline std::vector<std::string_view> split(std::string_view text, char mark) {

        std::vector<std::string_view> out;
        while (!text.empty()) {
            const auto end = text.find(mark);
            out.push_back(text.substr(0, end));
            if (end == std::string_view::npos) break;
            text.remove_prefix(end + 1);
        }
        return out;
    }

    // Guarded userData string read: {} when the key is absent or not a string.
    inline std::string readString(const Object3D& object, const char* key) {

        const auto it = object.userData.find(key);
        if (it == object.userData.end()) return {};
        if (it->second.type() != typeid(std::string)) return {};
        return std::any_cast<const std::string&>(it->second);
    }

    // True when the object carries a string entry under `key`. This is the
    // whole of every isConveyor / isGranular / isParticleField: the entry's
    // PRESENCE is what makes a node one of those things, never its contents.
    inline bool hasEntry(const Object3D& object, const char* key) {

        const auto it = object.userData.find(key);
        return it != object.userData.end() && it->second.type() == typeid(std::string);
    }

    // Decode the entry under `key` through Config::decode.
    //
    // nullopt means "this object carries no such entry", which every read()
    // distinguishes from "carries one that decodes to the defaults" — the two
    // are different documents, and the erase-at-defaults write rule depends on
    // the difference. A present-but-unparsable entry still decodes (to the
    // defaults), because a newer editor's keys must not erase an older one's.
    template<class Config>
    std::optional<Config> readEntry(const Object3D& object, const char* key) {

        const auto it = object.userData.find(key);
        if (it == object.userData.end()) return std::nullopt;
        if (it->second.type() != typeid(std::string)) return std::nullopt;
        return Config::decode(std::any_cast<const std::string&>(it->second));
    }

    // Walk a flat `key=value;…` string, calling `apply(key, value)` per pair.
    // Unknown keys are the CALLER's business to ignore — every decode() does,
    // on purpose: a document written by a newer editor still loads.
    template<class F>
    void parsePairs(const std::string& text, F&& apply) {

        std::size_t start = 0;
        while (start <= text.size()) {
            const auto end = text.find(';', start);
            const auto token = std::string_view(text).substr(
                    start, (end == std::string::npos ? text.size() : end) - start);
            const auto eq = token.find('=');
            if (eq != std::string_view::npos) {
                apply(token.substr(0, eq), token.substr(eq + 1));
            }
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }

}// namespace threepp::editor::codec

#endif//THREEPP_EXTRAS_EDITOR_DETAIL_CONFIGCODEC_HPP
