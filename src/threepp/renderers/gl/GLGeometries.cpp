
#include "threepp/renderers/gl/GLGeometries.hpp"

#include "threepp/core/InterleavedBufferAttribute.hpp"
#include "threepp/utils/TypeCast.hpp"

#include "threepp/renderers/gl/GLAttributes.hpp"
#include "threepp/renderers/gl/GLBindingStates.hpp"
#include "threepp/renderers/gl/GLInfo.hpp"

#ifndef __EMSCRIPTEN__
#include <glad/glad.h>
#else
#include <GL/glew.h>
#endif

#include <algorithm>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <vector>

using namespace threepp;
using namespace threepp::gl;

struct GLGeometries::Impl {

    struct OnGeometryDispose: EventListener {

        explicit OnGeometryDispose(GLGeometries::Impl* scope)
            : scope_(scope) {}

        void onEvent(Event& event) override {

            const auto geometry = std::any_cast<BufferGeometry*>(event.target);

            // the index may have been given since the last update()
            scope_->recordAttributes(geometry);
            for (const auto key : scope_->geometries_[geometry].attributes) scope_->release(key);

            geometry->removeEventListener("dispose", *this);

            scope_->geometries_.erase(geometry);


            if (scope_->wireframeAttributes_.contains(geometry)) {

                const auto& wireframe = scope_->wireframeAttributes_.at(geometry);

                scope_->attributes_.remove(wireframe.attribute.get());
                scope_->wireframeAttributes_.erase(geometry);
            }

            scope_->bindingStates_.releaseStatesOfGeometry(geometry);

            //            if (auto ig = dynamic_cast<InstancedBufferGeometry*>(geometry)) {
            //                ig->_maxInstanceCount = 0;
            //            }

            --scope_->info_.memory.geometries;
        }

    private:
        GLGeometries::Impl* scope_;
    };

    GLInfo& info_;
    GLAttributes& attributes_;
    GLBindingStates& bindingStates_;

    OnGeometryDispose onGeometryDispose_;

    // The attributes a geometry had at its last update, by key (GLAttributes::
    // keyOf), and the attributesVersion() that set goes with.
    struct Known {
        std::optional<unsigned int> attributesVersion;
        std::vector<std::uint64_t> attributes;
        // Those sent to a buffer here (not the index: GLBindingStates sends that
        // one, with its vertex array bound), each with the version last sent.
        // The geometry owns them for as long as attributesVersion holds.
        std::vector<std::pair<BufferAttribute*, std::optional<unsigned int>>> sent;
        std::optional<std::size_t> frame;
    };

    // The line indices made from a geometry's triangles, and the attribute they
    // were made from: its index, or its positions when it has none.
    struct Wireframe {
        std::unique_ptr<IntBufferAttribute> attribute;
        std::uint64_t source = 0;
    };

    std::unordered_map<BufferGeometry*, Known> geometries_;
    // How many geometries hold each attribute: the buffer goes with the last one.
    std::unordered_map<std::uint64_t, int> users_;
    std::unordered_map<BufferGeometry*, Wireframe> wireframeAttributes_;

    Impl(GLAttributes& attributes, GLInfo& info, GLBindingStates& bindingStates)
        : info_(info),
          attributes_(attributes),
          bindingStates_(bindingStates),
          onGeometryDispose_(this) {}

    // The record of a geometry, made on first sight. Its "dispose" is listened
    // for from then on: a record holds attribute pointers, and must not outlive
    // the geometry.
    Known& knownOf(BufferGeometry* geometry) {

        const auto [it, fresh] = geometries_.try_emplace(geometry);

        if (fresh) {

            geometry->addEventListener("dispose", onGeometryDispose_);

            ++info_.memory.geometries;
        }

        return it->second;
    }

    void updateOncePerFrame(BufferGeometry* geometry, std::size_t frame) {

        auto& known = knownOf(geometry);

        if (known.frame == frame) return;
        known.frame = frame;

        update(geometry, known);
    }

    void release(std::uint64_t key) {

        const auto it = users_.find(key);
        if (it == users_.end() || --it->second > 0) return;

        users_.erase(it);
        attributes_.remove(key);
    }

    // Notes the attributes the geometry has now, and frees the buffers of those
    // it no longer has. An attribute that was replaced is gone by now and can't
    // say so itself.
    void recordAttributes(BufferGeometry* geometry) {

        recordAttributes(geometry, geometries_[geometry]);
    }

    void recordAttributes(BufferGeometry* geometry, Known& known) {

        if (known.attributesVersion == geometry->attributesVersion()) return;

        std::vector<std::uint64_t> now;
        const auto add = [&now](BufferAttribute* attribute) {
            const auto key = GLAttributes::keyOf(*attribute);
            if (std::ranges::find(now, key) == now.end()) now.push_back(key);
        };
        for (const auto& attribute : geometry->getAttributes() | std::views::values) add(attribute.get());
        if (geometry->hasIndex()) add(geometry->getIndex());

        // the new ones first: those that stay never drop to no user
        for (const auto key : now) ++users_[key];
        for (const auto key : known.attributes) release(key);

        known.attributes = std::move(now);
        known.attributesVersion = geometry->attributesVersion();

        // Morph attributes get no buffers: GLMorphTargets reads them into a texture.
        known.sent.clear();
        for (const auto& attribute : geometry->getAttributes() | std::views::values) {

            BufferAttribute* source = attribute.get();
            if (auto* interleaved = utils::typeCast<InterleavedBufferAttribute>(source)) source = interleaved->data.get();
            known.sent.emplace_back(source, std::nullopt);
        }
    }

    void update(BufferGeometry* geometry) {

        // it may have been disposed of since the walk collected it
        update(geometry, knownOf(geometry));
    }

    void update(BufferGeometry* geometry, Known& known) {

        recordAttributes(geometry, known);

        // a buffer is looked up only for what moved: on a scene of many
        // geometries the look-ups were most of this walk
        for (auto& [attribute, version] : known.sent) {

            if (version == attribute->version) continue;

            attributes_.update(attribute, GL_ARRAY_BUFFER);
            version = attribute->version;
        }
    }

    void updateWireframeAttribute(BufferGeometry* geometry) {

        std::vector<unsigned int> indices;

        const auto geometryIndex = geometry->getIndex();
        const auto geometryPosition = geometry->getAttribute<float>("position");
        unsigned int version = 0;
        std::uint64_t source = 0;

        if (geometryIndex != nullptr) {

            const auto& array = geometryIndex->array();
            version = geometryIndex->version;
            source = geometryIndex->id;

            for (unsigned i = 0, l = array.size(); i < l; i += 3) {

                const auto a = array[i + 0];
                const auto b = array[i + 1];
                const auto c = array[i + 2];

                indices.insert(indices.end(), {a, b, b, c, c, a});
            }

        } else {

            const auto& array = geometryPosition->array();
            version = geometryPosition->version;
            source = geometryPosition->id;

            for (unsigned i = 0, l = array.size() / 3 - 1; i < l; i += 3) {

                const auto a = i + 0;
                const auto b = i + 1;
                const auto c = i + 2;

                indices.insert(indices.end(), {a, b, b, c, c, a});
            }
        }

        auto attribute = IntBufferAttribute::create(indices, 1);
        attribute->version = version;

        // Updating index buffer in VAO now. See WebGLBindingStates

        if (wireframeAttributes_.contains(geometry)) {
            attributes_.remove(wireframeAttributes_.at(geometry).attribute.get());
        }

        wireframeAttributes_[geometry] = {std::move(attribute), source};
    }

    IntBufferAttribute* getWireframeAttribute(BufferGeometry* geometry) {

        if (wireframeAttributes_.contains(geometry)) {

            const auto& current = wireframeAttributes_.at(geometry);

            // if the attribute is obsolete, create a new one. Positions that
            // were only edited leave their edges as they are; others may be
            // more or fewer.

            const BufferAttribute* source = geometry->hasIndex()
                                                    ? static_cast<BufferAttribute*>(geometry->getIndex())
                                                    : geometry->getAttribute("position");

            if (current.source != source->id ||
                (geometry->hasIndex() && current.attribute->version < source->version)) {

                updateWireframeAttribute(geometry);
            }

        } else {

            updateWireframeAttribute(geometry);
        }

        return wireframeAttributes_.at(geometry).attribute.get();
    }

    ~Impl() {

        auto copy = geometries_;
        for (auto [geom, _] : copy) {
            geom->dispose();
        }
    }
};


GLGeometries::GLGeometries(GLAttributes& attributes, GLInfo& info, GLBindingStates& bindingStates)
    : pimpl_(std::make_unique<Impl>(attributes, info, bindingStates)) {}

void GLGeometries::updateOncePerFrame(BufferGeometry* geometry, std::size_t frame) {

    pimpl_->updateOncePerFrame(geometry, frame);
}

void GLGeometries::update(BufferGeometry* geometry) {

    pimpl_->update(geometry);
}

void GLGeometries::updateWireframeAttribute(BufferGeometry* geometry) {

    pimpl_->updateWireframeAttribute(geometry);
}

IntBufferAttribute* GLGeometries::getWireframeAttribute(BufferGeometry* geometry) {

    return pimpl_->getWireframeAttribute(geometry);
}

gl::GLGeometries::~GLGeometries() = default;
