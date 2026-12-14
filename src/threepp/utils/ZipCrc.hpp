// The checksum of a ZIP entry, shared by the reader and the writer.

#ifndef THREEPP_ZIPCRC_HPP
#define THREEPP_ZIPCRC_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace threepp::utils {

    // CRC-32/ISO-HDLC, the one ZIP uses: reflected input and output, so the
    // polynomial appears here bit-reversed (0x04C11DB7 -> 0xEDB88320) and the
    // register shifts right rather than left. Eight bytes at a time: table k
    // holds what a byte does to the register k bytes further on. The tables are
    // built once, on first use, rather than spelled out as 2048 magic constants.
    inline std::uint32_t zipCrc(const unsigned char* data, std::size_t size) {

        static const auto tables = [] {
            std::array<std::array<std::uint32_t, 256>, 8> t{};
            for (std::uint32_t i = 0; i < 256; ++i) {

                std::uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                t[0][i] = c;
            }
            for (std::size_t k = 1; k < 8; ++k) {
                for (std::size_t i = 0; i < 256; ++i) t[k][i] = t[0][t[k - 1][i] & 0xFFu] ^ (t[k - 1][i] >> 8);
            }
            return t;
        }();

        const auto word = [](const unsigned char* p) {
            return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
                   (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
        };

        std::uint32_t c = 0xFFFFFFFFu;
        for (; size >= 8; data += 8, size -= 8) {

            const std::uint32_t lo = c ^ word(data);
            const std::uint32_t hi = word(data + 4);
            c = tables[7][lo & 0xFFu] ^ tables[6][(lo >> 8) & 0xFFu] ^ tables[5][(lo >> 16) & 0xFFu] ^ tables[4][lo >> 24] ^
                tables[3][hi & 0xFFu] ^ tables[2][(hi >> 8) & 0xFFu] ^ tables[1][(hi >> 16) & 0xFFu] ^ tables[0][hi >> 24];
        }
        for (; size > 0; ++data, --size) c = tables[0][(c ^ *data) & 0xFFu] ^ (c >> 8);

        return c ^ 0xFFFFFFFFu;
    }

}// namespace threepp::utils

#endif//THREEPP_ZIPCRC_HPP
