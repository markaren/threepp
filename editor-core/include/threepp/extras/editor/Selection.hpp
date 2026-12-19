// What the editor is currently pointed at.
//
// One object or several. The one chosen last is the primary: it is what get()
// returns, what the inspector shows and what the gizmo stands on. Whoever is
// about one object only reads get() and needs to know nothing of the others.
//
// The hierarchy, the inspector, the gizmo and the shortcut handlers all read
// this, and any of them may set it. Listeners let them stay in sync without
// knowing about each other.

#ifndef THREEPP_EDITOR_SELECTION_HPP
#define THREEPP_EDITOR_SELECTION_HPP

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace threepp {

    class Object3D;

}

namespace threepp::editor {

    // Those of `objects` that are in the scene under `root` and not inside
    // another of them, in the order of the scene. An edit of several objects is
    // one of these: what is inside one of them goes with it. Nothing in
    // `objects` is read, so one that has been deleted is simply left out.
    [[nodiscard]] std::vector<Object3D*> topLevel(Object3D& root, const std::vector<Object3D*>& objects);

    class Selection {

    public:
        // The primary. Non-owning: the scene graph owns the object. Whoever
        // removes an object from the scene is responsible for clearing (or
        // re-pointing) the selection first — see SceneDocument::replaceScene,
        // which re-resolves by uuid.
        [[nodiscard]] Object3D* get() const { return objects_.empty() ? nullptr : objects_.back(); }

        // In the order they were chosen, the primary last.
        [[nodiscard]] const std::vector<Object3D*>& all() const { return objects_; }

        [[nodiscard]] std::size_t size() const { return objects_.size(); }

        [[nodiscard]] bool empty() const { return objects_.empty(); }

        [[nodiscard]] bool contains(const Object3D* object) const;

        // uuid of the primary, "" when nothing is selected. Survives a scene
        // reload, which raw pointers do not.
        [[nodiscard]] std::string uuid() const;

        // Those of all(), in the same order.
        [[nodiscard]] const std::vector<std::string>& uuids() const { return uuids_; }

        // This object and no other; nullptr for none.
        void set(Object3D* object);

        // These, the last one being the primary. nullptr is skipped, and of an
        // object that is there twice the last place counts.
        void setAll(const std::vector<Object3D*>& objects);

        void clear() { setAll({}); }

        // Listeners fire only on an actual change, and receive the primary
        // (nullptr when cleared).
        int onChange(std::function<void(Object3D*)> listener);

        void removeListener(int id);

    private:
        struct Entry {
            int id;
            std::function<void(Object3D*)> fn;
        };

        std::vector<Object3D*> objects_;
        // Captured on setAll() rather than read back from objects_. Re-resolving
        // a selection is needed exactly when the old graph is gone, and
        // SceneDocument::replaceScene frees it before it notifies anyone.
        std::vector<std::string> uuids_;
        std::vector<Entry> listeners_;
        int nextId_ = 1;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_SELECTION_HPP
