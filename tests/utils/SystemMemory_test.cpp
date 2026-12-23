// Free memory, and how many threads fit in it.

#include "threepp/utils/SystemMemory.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <optional>
#include <sstream>

using namespace threepp::utils;

namespace {

    constexpr std::uint64_t GB = 1ull << 30;

}// namespace

TEST_CASE("threads are limited to what the free memory has room for") {

    // 11 of 2 GB with 4 GB to spare: 20 GB have room for 8.
    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, 20 * GB) == 8);
    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, 26 * GB) == 11);
    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, 500 * GB) == 11);
    CHECK(threadsForMemory(3, 2 * GB, 4 * GB, 20 * GB) == 3);
}

TEST_CASE("one thread works however little memory is free") {

    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, 5 * GB) == 1);
    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, 4 * GB) == 1);
    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, 0) == 1);
    CHECK(threadsForMemory(0, 2 * GB, 4 * GB, 20 * GB) == 1);
}

TEST_CASE("without a figure for the memory there is no limit") {

    CHECK(threadsForMemory(11, 2 * GB, 4 * GB, std::nullopt) == 11);
    CHECK(threadsForMemory(11, 0, 4 * GB, 5 * GB) == 11);
}

TEST_CASE("the free memory of this machine") {

    const auto free = availableMemory();
#if defined(_WIN32) || defined(__linux__)
    REQUIRE(free);
    CHECK(*free > GB / 64);
    CHECK(*free < 1024 * 1024 * GB);
#else
    SUCCEED("not known here");
#endif
}

TEST_CASE("MemAvailable is read from a meminfo") {

    std::istringstream full("MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:   20000000 kB\nBuffers: 5 kB\n");
    CHECK(parseMemAvailable(full) == 20000000ull * 1024);

    // Kernels before 3.14 have no such line.
    std::istringstream old("MemTotal:       32000000 kB\nMemFree:         1000000 kB\n");
    CHECK_FALSE(parseMemAvailable(old));
    std::istringstream empty;
    CHECK_FALSE(parseMemAvailable(empty));
}
