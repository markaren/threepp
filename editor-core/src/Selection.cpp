
#include "threepp/extras/editor/Selection.hpp"

#include "threepp/core/Object3D.hpp"

#include <algorithm>
#include <unordered_set>

using namespace threepp;
using namespace threepp::editor;

namespace {

    void collectTopLevel(Object3D& object, const std::unordered_set<const Object3D*>& wanted,
                         std::vector<Object3D*>& out) {

        if (wanted.contains(&object)) {
            out.push_back(&object);
            return;
        }
        for (auto* child : object.children) collectTopLevel(*child, wanted, out);
    }

}// namespace


std::vector<Object3D*> threepp::editor::topLevel(Object3D& root, const std::vector<Object3D*>& objects) {

    std::vector<Object3D*> out;
    if (objects.empty()) return out;
    collectTopLevel(root, {objects.begin(), objects.end()}, out);
    return out;
}


bool Selection::contains(const Object3D* object) const {

    return std::find(objects_.begin(), objects_.end(), object) != objects_.end();
}

std::string Selection::uuid() const {

    return uuids_.empty() ? std::string{} : uuids_.back();
}

void Selection::set(Object3D* object) {

    if (object) {
        setAll({object});
    } else {
        clear();
    }
}

void Selection::setAll(const std::vector<Object3D*>& objects) {

    std::vector<Object3D*> next;
    next.reserve(objects.size());
    std::unordered_set<const Object3D*> seen;
    for (auto it = objects.rbegin(); it != objects.rend(); ++it) {
        if (*it && seen.insert(*it).second) next.push_back(*it);
    }
    std::reverse(next.begin(), next.end());

    if (next == objects_) return;

    objects_ = std::move(next);
    uuids_.clear();
    uuids_.reserve(objects_.size());
    for (const auto* object : objects_) uuids_.push_back(object->uuid);

    // Copy first: a listener is allowed to change the selection again (the
    // hierarchy scrolls, the inspector resets its drag state), which would
    // otherwise invalidate the iterator we are walking.
    const auto snapshot = listeners_;
    for (const auto& entry : snapshot) entry.fn(get());
}

int Selection::onChange(std::function<void(Object3D*)> listener) {

    if (!listener) return 0;
    const int id = nextId_++;
    listeners_.push_back({id, std::move(listener)});
    return id;
}

void Selection::removeListener(int id) {

    listeners_.erase(std::remove_if(listeners_.begin(), listeners_.end(),
                                    [id](const Entry& e) { return e.id == id; }),
                     listeners_.end());
}
