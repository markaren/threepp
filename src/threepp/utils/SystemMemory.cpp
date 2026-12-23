#include "threepp/utils/SystemMemory.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace threepp::utils {

    std::optional<std::uint64_t> parseMemAvailable(std::istream& meminfo) {
        std::string line;
        while (std::getline(meminfo, line)) {
            std::istringstream words(line);
            std::string name;
            std::uint64_t kilobytes = 0;
            if (words >> name >> kilobytes && name == "MemAvailable:") return kilobytes * 1024u;
        }
        return std::nullopt;
    }

    unsigned threadsForMemory(unsigned wanted, std::uint64_t bytesEach, std::uint64_t keepFree,
                              std::optional<std::uint64_t> available) {
        if (!available || bytesEach == 0) return std::max(1u, wanted);
        const std::uint64_t room = *available > keepFree ? (*available - keepFree) / bytesEach : 0;
        return static_cast<unsigned>(std::clamp<std::uint64_t>(room, 1u, std::max(1u, wanted)));
    }

    std::optional<std::uint64_t> availableMemory() {
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) return std::nullopt;
        return std::min<std::uint64_t>(status.ullAvailPhys, status.ullAvailPageFile);
#elif defined(__linux__)
        std::ifstream meminfo("/proc/meminfo");
        return parseMemAvailable(meminfo);
#else
        return std::nullopt;
#endif
    }

}// namespace threepp::utils
