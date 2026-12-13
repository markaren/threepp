
#include "threepp/core/BufferAttribute.hpp"

#include <atomic>

using namespace threepp;

// Out of line: an inline counter would be one per module, and a program and a
// shared threepp would both hand out the same ids.
std::uint64_t BufferAttribute::nextId() {

    static std::atomic<std::uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1;
}
