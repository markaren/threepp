// How much memory the machine has left.

#ifndef THREEPP_SYSTEMMEMORY_HPP
#define THREEPP_SYSTEMMEMORY_HPP

#include <cstdint>
#include <istream>
#include <optional>

namespace threepp::utils {

    // The bytes a program can still allocate and use without pushing others out
    // to disk. On Windows the smaller of the free physical memory and what the
    // page file leaves to commit; on Linux the kernel's MemAvailable. Empty
    // where it is not known.
    [[nodiscard]] std::optional<std::uint64_t> availableMemory();

    // How many of `wanted` threads that need `bytesEach` fit in `available` with
    // `keepFree` of it left over. At least one, and all of them when the memory
    // is not known.
    [[nodiscard]] unsigned threadsForMemory(unsigned wanted, std::uint64_t bytesEach, std::uint64_t keepFree,
                                            std::optional<std::uint64_t> available);

    // MemAvailable of a /proc/meminfo.
    [[nodiscard]] std::optional<std::uint64_t> parseMemAvailable(std::istream& meminfo);

}// namespace threepp::utils

#endif//THREEPP_SYSTEMMEMORY_HPP
