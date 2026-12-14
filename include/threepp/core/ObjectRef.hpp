
#ifndef THREEPP_OBJECTREF_HPP
#define THREEPP_OBJECTREF_HPP

#include "threepp/core/Object3D.hpp"

#include <memory>

namespace threepp {

    // Points at an object of the scene without owning it. get() is null once the
    // object is destroyed. One that no shared_ptr owns (a local, a member) cannot
    // be watched: it has to outlive the reference.
    template<class T>
    class ObjectRef {

    public:
        ObjectRef() = default;

        explicit ObjectRef(T& object)
            : object_(&object), owner_(object.weak_from_this()), watched_(!owner_.expired()) {}

        [[nodiscard]] T* get() const {

            return watched_ && owner_.expired() ? nullptr : object_;
        }

        // A share in the object, null when no shared_ptr owns it.
        [[nodiscard]] std::shared_ptr<Object3D> share() const {

            return owner_.lock();
        }

    private:
        T* object_ = nullptr;
        std::weak_ptr<Object3D> owner_;
        bool watched_ = false;
    };

}// namespace threepp

#endif//THREEPP_OBJECTREF_HPP
