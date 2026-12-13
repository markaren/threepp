// Where a control has its value from, and writes what the user chooses.

#ifndef THREEPP_UI_BINDING_HPP
#define THREEPP_UI_BINDING_HPP

#include <functional>
#include <utility>

namespace threepp::ui {

    template<class T>
    struct Binding {

        std::function<T()> read;
        std::function<void(const T&)> write;

        Binding() = default;
        Binding(std::function<T()> read, std::function<void(const T&)> write)
            : read(std::move(read)), write(std::move(write)) {}
        explicit Binding(T& variable)
            : read([&variable] { return variable; }), write([&variable](const T& value) { variable = value; }) {}
    };

}// namespace threepp::ui

#endif//THREEPP_UI_BINDING_HPP
