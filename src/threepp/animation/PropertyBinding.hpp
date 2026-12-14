
#ifndef THREEPP_PROPERTYBINDING_HPP
#define THREEPP_PROPERTYBINDING_HPP

#include <charconv>
#include <iostream>
#include <memory>
#include <variant>
#include <vector>

#include "threepp/core/Object3D.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/ObjectWithMorphTargetInfluences.hpp"
#include "threepp/utils/Log.hpp"

namespace threepp {

    inline constinit log::Category kPropertyBindingLog{"core.animation"};

    class PropertyBinding {

        using GetterFn = void (*)(PropertyBinding*, std::vector<float>&, size_t);
        using SetterFn = void (*)(PropertyBinding*, const std::vector<float>&, size_t);

        // An object the track drives, and whether it is still there: removing
        // one that only its parent owned destroys it, also while its action
        // plays. One that no shared_ptr owns has to outlive the binding.
        struct Target {

            Object3D* object = nullptr;

            Target() = default;
            explicit Target(Object3D* object)
                : object(object), owner(object->weak_from_this()), owned(!owner.expired()) {}

            [[nodiscard]] bool gone() const {

                return owned && owner.expired();
            }

        private:
            std::weak_ptr<Object3D> owner;
            bool owned = false;
        };

    public:
        struct TrackResults {
            std::string nodeName;
            std::string propertyName;
        };

        GetterFn _getValue;
        SetterFn _setValue;

        void setValue(const std::vector<float>& buffer, size_t offset) {

            if (targetObject.gone()) return;

            _setValue(this, buffer, offset);
        }

        void getValue(std::vector<float>& buffer, size_t offset) {

            if (targetObject.gone()) return;

            _getValue(this, buffer, offset);
        }

        static std::shared_ptr<PropertyBinding> create(Object3D* root, const std::string& path, const std::optional<TrackResults>& parsedPath, size_t valueSize) {

            return std::shared_ptr<PropertyBinding>(new PropertyBinding(root, path, parsedPath, valueSize));
        }

    private:
        friend class AnimationMixer;

        Target rootNode;
        Object3D* node = nullptr;

        std::string path{};
        TrackResults parsedPath;
        size_t valueSize;// of one key

        using ResolvedProperty = std::variant<Vector3*, Quaternion*>;
        ResolvedProperty resolvedProperty;

        Target targetObject;
        // Sibling primitives that share the same morph weights. A glTF mesh
        // with several primitives becomes a Group of Meshes, and mesh-level
        // weights apply to ALL of them — but bind() picks one as targetObject,
        // so the rest are driven through here. Empty for everything else.
        std::vector<Target> extraTargets;
        std::string propertyName;

        // Write a single morph influence onto obj (if it carries any),
        // growing the array as needed. Shared by every direct setter so the
        // multi-primitive fan-out lives in one place.
        static void applyMorphInfluence(Object3D* obj, int idx, float value) {
            if (auto* m = dynamic_cast<ObjectWithMorphTargetInfluences*>(obj)) {
                auto& inf = m->morphTargetInfluences();
                if (idx >= static_cast<int>(inf.size())) inf.resize(idx + 1, 0.f);
                inf[idx] = value;
            }
        }

        PropertyBinding(Object3D* rootNode, const std::string& path, const std::optional<TrackResults>& parsedPath, size_t valueSize)
            : rootNode(rootNode), path(path), parsedPath(parsedPath.value_or(parseTrackName(path))), valueSize(valueSize) {

            this->_getValue = _getValue_unbound;
            this->_setValue = _setValue_unbound;
        }

        static void _getValue_unavailable(PropertyBinding*, std::vector<float>&, size_t) {}

        static void _setValue_unavailable(PropertyBinding*, const std::vector<float>&, size_t) {}

        static void _getValue_unbound(PropertyBinding* that, std::vector<float>& targetArray, size_t offset) {

            that->bind();
            that->getValue(targetArray, offset);
        }

        static void _setValue_unbound(PropertyBinding* that, const std::vector<float>& sourceArray, size_t offset) {

            that->bind();
            that->setValue(sourceArray, offset);
        }

        // -1 for another property, and for a target given by its name.
        static int parseMorphIndex(const std::string& name) {
            if (name.size() > 23 && name.compare(0, 22, "morphTargetInfluences[") == 0 && name.back() == ']') {
                const char* end = name.data() + name.size() - 1;
                int index = -1;
                if (const auto read = std::from_chars(name.data() + 22, end, index); read.ptr == end) return index;
            }
            return -1;
        }

        // The floats a key of `property` takes, 0 if that is not known.
        static size_t sizeOf(const std::string& property) {
            if (property == "quaternion") return 4;
            if (property == "position" || property == "scale") return 3;
            return 0;
        }

        static void _getValue_direct(PropertyBinding* that, std::vector<float>& buffer, size_t offset) {

            if (that->propertyName == "quaternion") {
                that->targetObject.object->quaternion.toArray(buffer, offset);
            } else if (that->propertyName == "position") {
                that->targetObject.object->position.toArray(buffer, offset);
            } else if (that->propertyName == "scale") {
                that->targetObject.object->scale.toArray(buffer, offset);
            } else if (int idx = parseMorphIndex(that->propertyName); idx >= 0) {
                if (auto* m = dynamic_cast<ObjectWithMorphTargetInfluences*>(that->targetObject.object)) {
                    auto& inf = m->morphTargetInfluences();
                    buffer[offset] = idx < static_cast<int>(inf.size()) ? inf[idx] : 0.f;
                }
            } else {
                THREEPP_LOG_ONCE(kPropertyBindingLog, Warn) << "Animation property '" << that->propertyName
                                                            << "' cannot be read; the track reads nothing for it";
            }
        }

        static void _setValue_direct_setMatrixWorldNeedsUpdate(PropertyBinding* that, const std::vector<float>& buffer, size_t offset) {

            if (that->propertyName == "quaternion") {
                that->targetObject.object->quaternion.fromArray(buffer, offset);
            } else if (that->propertyName == "position") {
                that->targetObject.object->position.fromArray(buffer, offset);
            } else if (that->propertyName == "scale") {
                that->targetObject.object->scale.fromArray(buffer, offset);
            } else if (int idx = parseMorphIndex(that->propertyName); idx >= 0) {
                applyMorphInfluence(that->targetObject.object, idx, buffer[offset]);
                for (const auto& t : that->extraTargets) {
                    if (!t.gone()) applyMorphInfluence(t.object, idx, buffer[offset]);
                }
            } else {
                THREEPP_LOG_ONCE(kPropertyBindingLog, Warn) << "Animation property '" << that->propertyName
                                                            << "' cannot be written; the track does not animate it";
            }
            that->targetObject.object->matrixWorldNeedsUpdate = true;
        }

        // Material property setters/getters (for glTF KHR_animation_pointer).
        // Defined in PropertyBinding.cpp; targetObject must be a MaterialAnimationProxy.
        static void _setValue_material(PropertyBinding* that, const std::vector<float>& buffer, size_t offset);
        static void _getValue_material(PropertyBinding* that, std::vector<float>& buffer, size_t offset);

        void bind();

        void unbind();

        static TrackResults parseTrackName(const std::string& trackName);

        static Object3D* findNode(Object3D* root, const std::string& nodeName);

    };

}// namespace threepp

#endif//THREEPP_PROPERTYBINDING_HPP
