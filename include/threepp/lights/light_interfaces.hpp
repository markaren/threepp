
#ifndef THREEPP_LIGHT_INTERFACES_HPP
#define THREEPP_LIGHT_INTERFACES_HPP

#include "threepp/core/ObjectRef.hpp"
#include "threepp/lights/LightShadow.hpp"

#include <algorithm>
#include <memory>
#include <vector>

namespace threepp {

    class LightWithShadow {

    public:
        std::shared_ptr<LightShadow> shadow;

        virtual ~LightWithShadow() = default;

    protected:
        explicit LightWithShadow(const std::shared_ptr<LightShadow>& shadow): shadow(shadow) {}
    };

    class LightWithTarget {

    public:
        [[nodiscard]] const Object3D& target() const {

            const Object3D* target = target_.get();
            return target ? *target : defaultTarget;
        }

        // The light shares the target, so one taken out of the scene is still aimed at.
        void setTarget(Object3D& target) {

            const auto kept = target.weak_from_this().lock();// the old target may be all that owns it
            this->target_ = ObjectRef<Object3D>(target);
            this->kept_.reset();
            shareTarget(dynamic_cast<const Object3D*>(this));
        }

        virtual ~LightWithTarget() = default;

    protected:
        // Called at every updateMatrixWorld(). A light below its own target does not
        // share it: the two would keep each other alive.
        void shareTarget(const Object3D* self) {

            const Object3D* target = target_.get();
            if (!target) return;

            while (self && self != target) self = self->parent;

            if (self) {
                kept_.reset();
            } else if (!kept_) {
                kept_ = target_.share();
            }
        }

        // Called by a light's copy() after Object3D::copy has copied the
        // children. A target inside the source's own subtree (a loaded glTF
        // light's "target" child) was copied along with it, so the copy aims at
        // that copy, found by the same child-index path; without the children
        // (recursive false) it falls back to the default target, since the
        // source's child dies with the source. Any other target belongs to the
        // application's scene and is shared, as before. The default target
        // cannot be moved through this interface, so there is nothing to copy
        // when the source has none.
        void copyTarget(const LightWithTarget& source, const Object3D& sourceObject, Object3D& self, bool recursive) {

            this->target_ = {};
            this->kept_.reset();
            Object3D* target = source.target_.get();
            if (!target) return;

            // The child-index path from the source down to its target, if the
            // target is in its subtree.
            std::vector<size_t> path;
            const Object3D* node = target;
            while (node && node != &sourceObject) {
                const Object3D* parent = node->parent;
                if (!parent) break;
                const auto& siblings = parent->children;
                path.push_back(static_cast<size_t>(std::find(siblings.begin(), siblings.end(), node) - siblings.begin()));
                node = parent;
            }
            if (node != &sourceObject) {
                setTarget(*target);// outside the source: shared
                return;
            }
            if (!recursive && !path.empty()) return;// not copied: the default target

            // Object3D::copy appends the copied children after any the copy
            // already had, so the i-th source child is i places into the last
            // sourceChildren.size() of the copy's.
            const Object3D* from = &sourceObject;
            Object3D* to = &self;
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                const size_t skip = to->children.size() - std::min(to->children.size(), from->children.size());
                if (*it >= from->children.size() || skip + *it >= to->children.size()) return;
                from = from->children[*it];
                to = to->children[skip + *it];
            }
            setTarget(*to);
        }

    private:
        ObjectRef<Object3D> target_;
        std::shared_ptr<Object3D> kept_;
        Object3D defaultTarget;
    };

}// namespace threepp

#endif//THREEPP_LIGHT_INTERFACES_HPP
