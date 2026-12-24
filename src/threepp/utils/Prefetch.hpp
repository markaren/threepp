// prefetch(p): asks for the cache line at p ahead of its use, for a loop that
// knows the addresses to come and would otherwise wait for them one by one.
// Only a hint: no result depends on it, and any address will do.

#ifndef THREEPP_PREFETCH_HPP
#define THREEPP_PREFETCH_HPP

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace threepp {

    inline void prefetch(const void* p) {
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_X64) || defined(_M_IX86)
        _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(_M_ARM64)
        __prefetch(p);
#endif
#else
        __builtin_prefetch(p);
#endif
    }

    // Every line from the one `first` is on to the one `last` is on: a run of
    // members, by the addresses of the first and the last of them.
    inline void prefetch(const void* first, const void* last) {
        const char* const end = static_cast<const char*>(last);
        for (const char* at = static_cast<const char*>(first); at < end; at += 64) prefetch(at);
        prefetch(end);
    }

}// namespace threepp

#endif//THREEPP_PREFETCH_HPP
