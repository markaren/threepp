// The renderer's chunked parallel loop (vulkan::par::runIf): an exception thrown by a chunk body reaches the
// caller. The chunks run on ThreadPool workers, where an exception ended the process (the pool's contract: fn
// should not throw), and the bodies in the renderer call check(), which throws on a Vulkan error. Nothing here
// needs a device.

#include <catch2/catch_test_macros.hpp>

#include "threepp/renderers/vulkan/CpuPar.hpp"

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace threepp;

namespace {

    // Waits, bounded, until `wanted` threads are inside chunk bodies at once, so that some of the chunks really
    // run on workers (the first thread to get here would otherwise be free to run them all before one wakes).
    void meet(std::atomic<unsigned>& inside, unsigned wanted) {
        inside.fetch_add(1);
        const auto t0 = std::chrono::steady_clock::now();
        while (inside.load() < wanted && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
            std::this_thread::yield();
    }

}// namespace

TEST_CASE("runIf runs every chunk once") {

    for (const unsigned chunks : {0u, 1u, 2u, 7u, 16u}) {
        std::vector<std::atomic<int>> hits(chunks);
        vulkan::par::runIf(true, chunks, [&](unsigned c) { hits[c].fetch_add(1); });
        for (unsigned c = 0; c < chunks; ++c) CHECK(hits[c].load() == 1);
    }
}

TEST_CASE("RowLists hands out every row of every list once, in order, in runs of equal length") {

    const std::vector<std::vector<uint32_t>> cases = {
            {}, {0}, {1}, {5000}, {0, 0, 3}, {3, 0, 0}, {1, 1, 1, 1, 1}, {4000, 1, 0, 1, 1, 2500, 0}, {1, 7000, 1}};
    for (const auto& lists : cases) {
        vulkan::par::RowLists rows;
        size_t total = 0;
        std::vector<std::pair<size_t, uint32_t>> want;
        for (size_t k = 0; k < lists.size(); ++k) {
            rows.add(lists[k]);
            total += lists[k];
            for (uint32_t j = 0; j < lists[k]; ++j) want.emplace_back(k, j);
        }
        CHECK(rows.rowCount() == total);
        for (const unsigned chunks : {1u, 2u, 3u, 16u}) {
            std::vector<std::pair<size_t, uint32_t>> got;
            for (unsigned c = 0; c < chunks; ++c) {
                const size_t before = got.size();
                rows.forRuns(c, chunks, [&](size_t k, uint32_t lo, uint32_t hi) {
                    CHECK(lo < hi);
                    for (uint32_t j = lo; j < hi; ++j) got.emplace_back(k, j);
                });
                CHECK(got.size() - before <= total / chunks + 1u);
            }
            CHECK(got == want);
        }
    }
}

TEST_CASE("runIf passes a chunk's exception on to the caller") {

    std::atomic<int> running{0};
    std::atomic<int> started{0};
    std::atomic<int> finished{0};
    const auto body = [&](unsigned c) {
        running.fetch_add(1);
        started.fetch_add(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (c == 3) {
            running.fetch_sub(1);
            throw std::runtime_error("chunk 3");
        }
        finished.fetch_add(1);
        running.fetch_sub(1);
    };

    REQUIRE_THROWS_AS(vulkan::par::runIf(true, 12, body), std::runtime_error);
    // Every chunk that began has let go by the time the call returns: nothing runs on past it, against state
    // the caller is about to tear down.
    CHECK(running.load() == 0);
    CHECK(started.load() >= 1);
    CHECK(started.load() <= 12);
    CHECK(finished.load() == started.load() - 1);// chunk 3 is the one that began and did not finish

    // The loop works after one failed.
    std::atomic<int> after{0};
    vulkan::par::runIf(true, 12, [&](unsigned) { after.fetch_add(1); });
    CHECK(after.load() == 12);
}

TEST_CASE("runIf with every chunk throwing, on workers too, ends in one exception on the caller") {

    const std::thread::id caller = std::this_thread::get_id();
    constexpr unsigned    chunks = 8;

    for (int round = 0; round < 20; ++round) {
        std::atomic<unsigned> inside{0};
        std::atomic<int>      workerThrows{0};
        std::atomic<int>      running{0};
        const auto            body = [&](unsigned c) {
            running.fetch_add(1);
            meet(inside, ThreadPool::shared().concurrency() > 1 ? 2u : 1u);
            if (std::this_thread::get_id() != caller) workerThrows.fetch_add(1);
            running.fetch_sub(1);
            throw std::runtime_error("chunk " + std::to_string(c));
        };

        bool caught = false;
        try {
            vulkan::par::runIf(true, chunks, body);
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()).rfind("chunk ", 0) == 0;
        }
        CHECK(caught);
        CHECK(running.load() == 0);
        // Two threads were in the loop together, so at least one of the throws came from a worker (unless the
        // pool has none, where the caller ran them all in turn).
        if (ThreadPool::shared().concurrency() > 1) CHECK(workerThrows.load() > 0);
    }
}

TEST_CASE("runIf in order lets a chunk's exception through and runs no more") {

    std::vector<unsigned> ran;
    REQUIRE_THROWS_AS(vulkan::par::runIf(false, 6, [&](unsigned c) {
                          ran.push_back(c);
                          if (c == 2) throw std::runtime_error("chunk 2");
                      }),
                      std::runtime_error);
    CHECK(ran == std::vector<unsigned>{0, 1, 2});
}

TEST_CASE("runIf keeps the thread context of its caller on the chunks, and puts it back") {

    int marker = 0;
    vulkan::par::ContextScope scope(&marker);
    std::atomic<int> wrong{0};
    REQUIRE_THROWS_AS(vulkan::par::runIf(true, 8, [&](unsigned c) {
                          if (vulkan::par::threadContext() != &marker) wrong.fetch_add(1);
                          if (c == 5) throw std::runtime_error("chunk 5");
                      }),
                      std::runtime_error);
    CHECK(wrong.load() == 0);
    CHECK(vulkan::par::threadContext() == &marker);
}
