// The editor's file dialog lists a folder holding names outside the ANSI code
// page and hands each back as the UTF-8 ImGui draws. Built from the editor's own
// source (apps/editor/FileBrowser.cpp); the listing needs no ImGui frame. The
// names are spelled with escapes so the test does not depend on the encoding
// the compiler reads this file in.

#include <catch2/catch_test_macros.hpp>

#include "FileBrowser.hpp"

#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace threepp::editor;

namespace {

    std::string utf8(const char8_t* text) {

        return reinterpret_cast<const char*>(text);
    }

    struct TempFolder {

        std::filesystem::path path;

        TempFolder()
            : path(std::filesystem::temp_directory_path() /
                   ("threepp_filebrowser_" + std::to_string(std::random_device{}()))) {

            std::filesystem::create_directories(path);
        }

        ~TempFolder() {

            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

    void touch(const std::filesystem::path& file) {

        std::ofstream(file) << "{}";
    }

    // A map, an open sandwich and a field: CJK, and two letters of the
    // Norwegian alphabet.
    constexpr auto kCjk = u8"\u5730\u56f3.json";
    constexpr auto kNorwegian = u8"sm\u00f8rbr\u00f8d.json";
    constexpr auto kFolder = u8"\u00e5ker";

}// namespace


TEST_CASE("the file dialog lists names outside the code page as UTF-8", "[editor]") {

    TempFolder folder;
    touch(folder.path / std::filesystem::path(kCjk));
    touch(folder.path / std::filesystem::path(kNorwegian));
    touch(folder.path / "notes.txt");
    std::filesystem::create_directory(folder.path / std::filesystem::path(kFolder));

    std::error_code ec;
    const auto entries = FileBrowser::list(folder.path, {".json"}, ec);
    REQUIRE_FALSE(ec);

    std::vector<std::string> names;
    for (const auto& entry : entries) names.push_back(toUtf8(entry.name));

    // Folders first, then the files the filter lets through.
    CHECK(names == std::vector<std::string>{utf8(kFolder), utf8(kNorwegian), utf8(kCjk)});
    REQUIRE(entries.size() == 3);
    CHECK(entries[0].isDirectory);
    CHECK_FALSE(entries[1].isDirectory);
}

TEST_CASE("a name typed into the file dialog reaches the file system unchanged", "[editor]") {

    TempFolder folder;
    const auto typed = utf8(u8"sm\u00f8rbr\u00f8d \u5730\u56f3.json");

    touch(folder.path / fromUtf8(typed));

    std::error_code ec;
    const auto entries = FileBrowser::list(folder.path, {}, ec);
    REQUIRE(entries.size() == 1);
    CHECK(toUtf8(entries.front().name) == typed);
    CHECK(entries.front().name == std::filesystem::path(u8"sm\u00f8rbr\u00f8d \u5730\u56f3.json"));
}
