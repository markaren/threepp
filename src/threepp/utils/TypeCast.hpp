// dynamic_cast, answered once per class, for the casts a renderer asks of the same objects every draw.
//
// A dynamic_cast through these hierarchies walks the class tree: 0.3 to 0.4 us from a Material to one of its capability
// interfaces (virtual inheritance, many bases), 0.05 to 0.1 us from an Object3D. Whether an object has a T, and where
// it sits inside the object, are fixed by the object's most-derived class, so the first cast made for a (class, T) pair
// answers for every later object of that class, and typeid is a vtable read.
//
// Only for objects that are fully constructed and not being destroyed: inside a constructor or destructor typeid names
// the base being built, which does not lie there as it would in an object of its own.

#ifndef THREEPP_TYPECAST_HPP
#define THREEPP_TYPECAST_HPP

#include <cstddef>
#include <limits>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>

namespace threepp::utils {

    // As dynamic_cast<T*>(object): null for null and for an object that is no T.
    template<class T, class B>
    std::conditional_t<std::is_const_v<B>, const T, T>* typeCast(B* object) {

        static_assert(std::is_polymorphic_v<B>, "typeid must read the object's own class");
        using Result = std::conditional_t<std::is_const_v<B>, const T, T>;
        using Byte = std::conditional_t<std::is_const_v<B>, const char, char>;
        constexpr std::ptrdiff_t none = std::numeric_limits<std::ptrdiff_t>::min();

        if (!object) return nullptr;

        // The class this thread asked about last and its answer: the objects of a frame mostly share a few classes.
        thread_local const std::type_info* lastClass = nullptr;
        thread_local std::ptrdiff_t lastOffset = none;

        const std::type_info* cls = &typeid(*object);
        if (cls != lastClass) {
            thread_local std::unordered_map<const std::type_info*, std::ptrdiff_t> offsets;
            auto it = offsets.find(cls);
            if (it == offsets.end()) {
                Result* cast = dynamic_cast<Result*>(object);
                const std::ptrdiff_t offset = cast ? reinterpret_cast<Byte*>(cast) - reinterpret_cast<Byte*>(object) : none;
                it = offsets.emplace(cls, offset).first;
            }
            lastOffset = it->second;
            lastClass = cls;
        }

        if (lastOffset == none) return nullptr;
        return reinterpret_cast<Result*>(reinterpret_cast<Byte*>(object) + lastOffset);
    }

}// namespace threepp::utils

#endif//THREEPP_TYPECAST_HPP
