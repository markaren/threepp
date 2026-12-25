// How a Python scene object reaches C++ as an Object3D, or as one of its subclasses.
//
// pybind11 reads a subclass instance as its base by reinterpreting the pointer, unless
// something below the base needs the pointer adjusted. Object3D has such classes: Mesh,
// Points and Line derive from it virtually, and every vision sensor is bound with two
// bases, Object3D and Sensor. For such a base pybind11 (3.0) finds the adjustment by
// trying the base's registered subclasses one after another, in registration order, and
// each miss is a whole failed load: a field cost 0.25 us on a plain Object3D, 3 us on a
// Group, 12 us on a light and over 20 us on a sensor.
//
// The instance's own class already names the casts that lead to the base, so they are
// applied upwards from there. Only the case pybind11 would search is taken over; every
// other load is its own.
//
// The other way, a C++ object becomes the Python class of its exact type, and a plain
// Object3D when that has none. A level node of a class the library keeps to itself (a
// pallet rack's parts, a flock's) is an LOD to Python, whose auto_update can be set.
//
// Every translation unit that binds or casts a scene object has to see these
// specialisations, so bindings.hpp includes them.
#ifndef THREEPP_PY_SCENE_CASTER_HPP
#define THREEPP_PY_SCENE_CASTER_HPP

#include <pybind11/pybind11.h>

#include "threepp/core/Object3D.hpp"
#include "threepp/objects/LOD.hpp"

#include <type_traits>
#include <typeinfo>

namespace threepp_py::scene_cast {

    // Applies the casts pybind11 registered with each base, from the class `from` up to
    // `to`. False, with `ptr` untouched, when `to` is neither `from` nor one of its bases.
    inline bool upcast(const pybind11::detail::type_info* from, const pybind11::detail::type_info* to, void*& ptr) {
        namespace py = pybind11;
        if (from == to) return true;
        for (const py::handle base: py::reinterpret_borrow<py::tuple>(from->type->tp_bases)) {
            const auto* parent = py::detail::get_type_info(reinterpret_cast<PyTypeObject*>(base.ptr()));
            if (!parent) continue;
            for (const auto& [derived, cast]: parent->implicit_casts) {
                if (derived != from->cpptype) continue;
                void* up = cast(ptr);
                if (upcast(parent, to, up)) {
                    ptr = up;
                    return true;
                }
                break;
            }
        }
        return false;
    }

    // The `to` part of a Python instance of a subclass, where pybind11 would search for
    // it. Null in every other case, which leaves the load to pybind11.
    inline void* subclass_pointer(pybind11::handle src, const pybind11::detail::type_info* to) {
        namespace py = pybind11;
        // A "simple" type is one pybind11 already loads in constant time.
        if (!src || !to || to->simple_type) return nullptr;
        PyTypeObject* from = Py_TYPE(src.ptr());
        if (from == to->type || !PyType_IsSubtype(from, to->type)) return nullptr;
        const auto& types = py::detail::all_type_info(from);
        // A Python class over several bound classes holds one pointer for each.
        if (types.size() != 1) return nullptr;
        void* ptr = reinterpret_cast<py::detail::instance*>(src.ptr())->get_value_and_holder().value_ptr();
        if (!ptr || !upcast(types.front(), to, ptr)) return nullptr;
        return ptr;
    }

}// namespace threepp_py::scene_cast

namespace pybind11::detail {

    template<class T>
    class type_caster<T, std::enable_if_t<std::is_base_of_v<threepp::Object3D, T>>>: public type_caster_base<T> {
    public:
        bool load(handle src, bool convert) {
            if (void* ptr = threepp_py::scene_cast::subclass_pointer(src, this->typeinfo)) {
                this->value = ptr;
                return true;
            }
            return type_caster_base<T>::load(src, convert);
        }
    };

}// namespace pybind11::detail

namespace pybind11 {

    template<>
    struct polymorphic_type_hook<threepp::Object3D> {
        static const void* get(const threepp::Object3D* src, const std::type_info*& type) {
            type = src ? &typeid(*src) : nullptr;
            if (src && !detail::get_type_info(*type)) {
                if (const auto* lod = dynamic_cast<const threepp::LOD*>(src)) {
                    type = &typeid(threepp::LOD);
                    return lod;
                }
            }
            return dynamic_cast<const void*>(src);
        }
    };

}// namespace pybind11

#endif// THREEPP_PY_SCENE_CASTER_HPP
