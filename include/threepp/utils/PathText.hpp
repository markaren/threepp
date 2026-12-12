// A path as text in a document, and back.
//
// Documents (JSON, glTF, userData that ends up in either) are UTF-8.
// std::filesystem::path::string() is not: on Windows it converts to the ANSI
// code page, so a path with an "ø" in it becomes text that is not UTF-8, which
// JSON refuses, and one the code page cannot spell throws. The same goes the
// other way, for a path made from a std::string. Every path that is written to
// a document, or read out of one, goes through these two.

#ifndef THREEPP_PATHTEXT_HPP
#define THREEPP_PATHTEXT_HPP

#include <filesystem>
#include <string>
#include <string_view>

namespace threepp::utils {

    // UTF-8, with forward slashes: every platform reads those, so a document
    // does not depend on the one that wrote it.
    [[nodiscard]] inline std::string pathToUtf8(const std::filesystem::path& path) {

        const auto text = path.generic_u8string();
        return {text.begin(), text.end()};
    }

    [[nodiscard]] inline std::filesystem::path pathFromUtf8(std::string_view text) {

        return std::u8string(text.begin(), text.end());
    }

}// namespace threepp::utils

#endif//THREEPP_PATHTEXT_HPP
