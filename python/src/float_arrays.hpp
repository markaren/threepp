// Points and numbers on their way between C++ and whatever Python calls an array, and distance functions written in Python.
#ifndef THREEPP_PY_FLOAT_ARRAYS_HPP
#define THREEPP_PY_FLOAT_ARRAYS_HPP

#include "bindings.hpp"

#include <pybind11/numpy.h>

#include "threepp/extras/geometry/Sdf.hpp"
#include "threepp/math/Vector3.hpp"

#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace threepp_py {

    using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;

    static_assert(sizeof(threepp::Vector3) == 3 * sizeof(float) && std::is_standard_layout_v<threepp::Vector3>,
                  "Vector3 must be three tightly packed floats for the copies below");

    // What `from` holds as an array of the given shape, which keeps it. Nothing is copied.
    template<class Item, class T>
    py::array_t<Item> handedOver(std::vector<T> from, std::vector<py::ssize_t> shape) {
        auto* held = new std::vector<T>(std::move(from));
        const py::capsule keep(held, [](void* p) { delete static_cast<std::vector<T>*>(p); });
        return py::array_t<Item>(std::move(shape), reinterpret_cast<const Item*>(held->data()), keep);
    }

    inline py::array_t<float> rows(std::vector<threepp::Vector3> from) {
        const auto n = static_cast<py::ssize_t>(from.size());
        return handedOver<float>(std::move(from), {n, 3});
    }

    // What a function gave back, wherever it keeps it: numpy, torch (on the GPU too), Warp.
    inline py::array arrayOf(py::object o) {
        if (py::hasattr(o, "detach")) o = o.attr("detach")().attr("cpu")();
        if (!py::isinstance<py::array>(o) && py::hasattr(o, "numpy")) o = o.attr("numpy")();
        auto a = py::array::ensure(o, py::array::c_style);
        if (!a) throw py::type_error("not an array");
        return a;
    }
    inline Floats floatsOf(const py::object& o) { return Floats(arrayOf(o)); }

    inline std::vector<threepp::Vector3> pointsOf(const py::object& o, const std::string& what) {
        const Floats a = floatsOf(o);
        if (a.ndim() != 2 || a.shape(1) != 3) throw py::value_error(what + " must be an (N, 3) array");
        std::vector<threepp::Vector3> to(static_cast<std::size_t>(a.shape(0)));
        if (!to.empty()) std::memcpy(to.data(), a.data(), to.size() * sizeof(threepp::Vector3));
        return to;
    }

    // Asks a Python function, to be called without the GIL. It gets (N, 3) float32 points and gives N distances.
    inline threepp::sdf::Distances distancesOf(const py::function& distance, const std::string& who) {
        return [&distance, who](const threepp::Vector3* points, float* to, std::size_t count) {
            py::gil_scoped_acquire gil;
            Floats p({static_cast<py::ssize_t>(count), py::ssize_t{3}});
            std::memcpy(p.mutable_data(), points, count * sizeof(threepp::Vector3));
            const Floats d = floatsOf(distance(p));
            if (static_cast<std::size_t>(d.size()) != count) {
                throw py::value_error(who + ": the function gave " + std::to_string(d.size()) + " distances for " + std::to_string(count) + " points");
            }
            std::memcpy(to, d.data(), count * sizeof(float));
        };
    }

}// namespace threepp_py

#endif//THREEPP_PY_FLOAT_ARRAYS_HPP
