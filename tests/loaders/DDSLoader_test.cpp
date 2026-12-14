
#include <catch2/catch_test_macros.hpp>

#include "threepp/loaders/DDSLoader.hpp"
#include "threepp/textures/Texture.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace threepp;

namespace {

    // Build a minimal DXT1 DDS in memory: 4-byte magic + 124-byte header,
    // followed by `payloadBytes` zeroed payload bytes.
    std::vector<unsigned char> craftDds(uint32_t width, uint32_t height, uint32_t mipCount, size_t payloadBytes) {

        std::vector<unsigned char> data(4 + 124 + payloadBytes, 0);
        auto put32 = [&data](size_t offset, uint32_t v) {
            std::memcpy(data.data() + offset, &v, 4);
        };

        put32(0, 0x20534444u);// "DDS "
        put32(4, 124);        // header dwSize
        put32(12, height);
        put32(16, width);
        put32(28, mipCount);
        put32(76, 32);         // ddspf.dwSize
        put32(80, 0x00000004u);// ddspf.dwFlags = DDPF_FOURCC
        put32(84, 0x31545844u);// "DXT1"

        return data;
    }

}// namespace

TEST_CASE("DDSLoader flips the rows inside the blocks of every S3TC and RGTC kind") {

    using Bytes = std::vector<unsigned char>;

    // The last 4 bytes of a colour block: one byte of 2-bit indices per pixel row.
    const Bytes colour{0x11, 0x22, 0x33, 0x44, 0x00, 0x55, 0xAA, 0xFF};
    const Bytes colourFlipped{0x11, 0x22, 0x33, 0x44, 0xFF, 0xAA, 0x55, 0x00};

    // A BC4 block: two end points, then 12 bits (four 3-bit indices) per pixel row.
    const auto bc4 = [](std::uint64_t row0, std::uint64_t row1, std::uint64_t row2, std::uint64_t row3) {
        const std::uint64_t bits = row0 | row1 << 12 | row2 << 24 | row3 << 36;
        Bytes block{200, 100};
        for (int i = 0; i < 6; ++i) block.push_back(static_cast<unsigned char>(bits >> (8 * i)));
        return block;
    };
    const Bytes alpha = bc4(01111, 02222, 03333, 04444);
    const Bytes alphaFlipped = bc4(04444, 03333, 02222, 01111);

    const auto join = [](Bytes a, const Bytes& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };

    // A 4x4 image of one block, by FourCC or, through a DX10 header, by DXGI_FORMAT.
    const auto load = [](const char* fourCC, std::uint32_t dxgi, const Bytes& block) {
        auto data = craftDds(4, 4, 1, 0);
        std::memcpy(data.data() + 84, fourCC, 4);
        if (dxgi) {
            data.resize(data.size() + 20);
            std::memcpy(data.data() + 128, &dxgi, 4);
        }
        data.insert(data.end(), block.begin(), block.end());
        const auto texture = DDSLoader().loadFromMemory(data, true);
        return texture ? texture->image().data() : Bytes{};
    };

    CHECK(load("DX10", 71, colour) == colourFlipped);// BC1
    CHECK(load("DX10", 72, colour) == colourFlipped);// BC1 sRGB
    CHECK(load("DX10", 77, join(alpha, colour)) == join(alphaFlipped, colourFlipped));// BC3
    CHECK(load("DX10", 78, join(alpha, colour)) == join(alphaFlipped, colourFlipped));// BC3 sRGB
    for (const char* name : {"ATI1", "BC4U"}) CHECK(load(name, 0, alpha) == alphaFlipped);
    for (const char* name : {"ATI2", "BC5U"}) CHECK(load(name, 0, join(alpha, alpha)) == join(alphaFlipped, alphaFlipped));
}

TEST_CASE("DDSLoader rejects dimensions whose mip size wraps 32-bit") {

    // 262144 x 262144 makes blocksX * blocksY * blockBytes wrap to 0 in 32-bit
    // arithmetic; the zero "size" then passed the truncation check and the
    // block flip wrote far outside a zero-byte allocation.
    DDSLoader loader;
    CHECK(loader.loadFromMemory(craftDds(262144, 262144, 1, 0)) == nullptr);
}

TEST_CASE("DDSLoader rejects zero dimensions") {

    DDSLoader loader;
    CHECK(loader.loadFromMemory(craftDds(0, 4, 1, 8)) == nullptr);
    CHECK(loader.loadFromMemory(craftDds(4, 0, 1, 8)) == nullptr);
}

TEST_CASE("DDSLoader rejects a payload-less file") {

    // 8x8 DXT1 needs 4 blocks (32 bytes); none are present.
    DDSLoader loader;
    CHECK(loader.loadFromMemory(craftDds(8, 8, 1, 0)) == nullptr);
}

TEST_CASE("DDSLoader still accepts a valid minimal file") {

    // 4x4 DXT1 = one 8-byte block.
    DDSLoader loader;
    CHECK(loader.loadFromMemory(craftDds(4, 4, 1, 8)) != nullptr);
}

TEST_CASE("DDSLoader reads a file from disk") {

    // load(path) reads the file whole (utils::readFileBytes) and parses it as
    // loadFromMemory does; a file that is not there is a null texture.
    const auto bytes = craftDds(4, 4, 1, 8);
    const auto path  = std::filesystem::temp_directory_path() / "threepp_ddsloader_test.dds";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        REQUIRE(out);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        REQUIRE(out.good());
    }
    DDSLoader loader;
    const auto tex = loader.load(path);
    std::filesystem::remove(path);
    REQUIRE(tex != nullptr);
    CHECK(tex->name == "threepp_ddsloader_test");
    CHECK(loader.load(path) == nullptr);
}

TEST_CASE("DDSLoader caps an absurd mip count") {

    // Only mip 0 is present; a hostile count must neither loop 4 billion times
    // nor read past the buffer - it truncates at the data that exists.
    DDSLoader loader;
    CHECK(loader.loadFromMemory(craftDds(4, 4, 0xFFFFFFFFu, 8)) != nullptr);
}
