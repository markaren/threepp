// Lists of structs that Python reads and assigns by value.
//
//     .def_property("gates", copyOf(&Params::gates), assignTo(&Params::gates), "A copy: assign a list to change it.")
//
// The items of the list that def_readwrite gives point into the vector. They change, or are left hanging, when
// another list is assigned.
#ifndef THREEPP_PY_LIST_COPIES_HPP
#define THREEPP_PY_LIST_COPIES_HPP

#include <pybind11/stl.h>

#include <utility>
#include <vector>

namespace threepp_py {

    template<class Owner, class Item>
    auto copyOf(std::vector<Item> Owner::* list) {

        return [list](const Owner& owner) { return owner.*list; };
    }

    template<class Owner, class Item>
    auto assignTo(std::vector<Item> Owner::* list) {

        return [list](Owner& owner, std::vector<Item> items) { owner.*list = std::move(items); };
    }

}// namespace threepp_py

#endif// THREEPP_PY_LIST_COPIES_HPP
