
#include "threepp/core/MatrixWorldWalk.hpp"

#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/LineLoop.hpp"
#include "threepp/objects/LineSegments.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/utils/Prefetch.hpp"

#include <type_traits>
#include <typeinfo>

using namespace threepp;

namespace {

    // How far ahead of the node at work the next ones' lines are asked for.
    constexpr size_t kAhead = 8;

    template<class... T>
    bool isAnyOf(const std::type_info& type) {
        static_assert((std::is_same_v<decltype(&T::updateMatrixWorld), void (Object3D::*)(bool)> && ...),
                      "this type has an updateMatrixWorld of its own");
        return ((type == typeid(T)) || ...);
    }

    // The types whose update is Object3D's, most of any scene. By name: a type
    // that is not here, an application's own among them, may override it.
    bool plain(const Object3D& object) {
        return isAnyOf<Mesh, Object3D, Group, InstancedMesh, Bone, Line, LineSegments, LineLoop, Points, Sprite, LOD, Scene,
                       PointLight, AmbientLight, HemisphereLight>(typeid(object));
    }

}// namespace

void MatrixWorldWalk::update(Object3D& root) {

    if (&root != root_ || root.id != rootId_ || root.structureVersion() != version_) {
        nodes_.clear();
        root.updateMatrixWorld();
        root_ = &root;
        rootId_ = root.id;
        version_ = root.structureVersion();// as the update left it (an AsyncGroup takes in its children there)
        return;
    }
    if (nodes_.empty()) {
        list(root, 0u);
        follow_.assign(nodes_.size(), 0u);
    }

    const size_t count = nodes_.size();
    for (size_t i = 0; i < count; ++i) {
        if (i + kAhead < count) {
            const Object3D& next = *nodes_[i + kAhead].object;
            prefetch(&next.position);
            prefetch(&next.quaternion.x);
            prefetch(&next.quaternion.w);
            prefetch(&next.scale);
            prefetch(&next.matrix);
            prefetch(&next.composedPqs_);
            prefetch(&next.composedMatrix_, &next.matrixLocal_.elements.back());
        }
        const Node& n = nodes_[i];
        const bool force = i != 0u && follow_[n.parent] != 0u;
        if (!n.own) {
            follow_[i] = n.object->updateOwnMatrixWorld(force) ? 1u : 0u;
            continue;
        }
        n.object->updateMatrixWorld(force);
        if (root.structureVersion() != version_) {
            finish(static_cast<uint32_t>(i));
            return;
        }
    }
}

void MatrixWorldWalk::list(Object3D& object, uint32_t parent) {

    const auto at = static_cast<uint32_t>(nodes_.size());
    const bool own = !plain(object);
    nodes_.push_back({&object, parent, own});
    if (own) return;
    for (Object3D* child : object.children) list(*child, at);
}

// The scene changed while node `at` was updated (an AsyncGroup took in what it
// had loaded, and its callbacks may do anything): what is left of the walk, as
// the recursion does it, from the children as they are now.
void MatrixWorldWalk::finish(uint32_t at) {

    while (at != 0u) {
        const Node n = nodes_[at];
        const auto& siblings = nodes_[n.parent].object->children;
        const auto it = std::find(siblings.begin(), siblings.end(), n.object);
        size_t k = it != siblings.end() ? static_cast<size_t>(it - siblings.begin()) + 1u : 0u;
        for (; k < siblings.size(); ++k) siblings[k]->updateMatrixWorld(follow_[n.parent] != 0u);
        at = n.parent;
    }
    nodes_.clear();
    root_ = nullptr;
}
