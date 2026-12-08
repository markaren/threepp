// Runs a function when the scope it is declared in is left, by a throw too:
// for state a render sets aside and must put back on every way out.

#ifndef THREEPP_SCOPEEXIT_HPP
#define THREEPP_SCOPEEXIT_HPP

#include <utility>

namespace threepp::utils {

    template<class F>
    class ScopeExit {

    public:
        explicit ScopeExit(F f): f_(std::move(f)) {}

        ScopeExit(const ScopeExit&) = delete;
        ScopeExit& operator=(const ScopeExit&) = delete;

        ~ScopeExit() { f_(); }

    private:
        F f_;
    };

}// namespace threepp::utils

#endif//THREEPP_SCOPEEXIT_HPP
