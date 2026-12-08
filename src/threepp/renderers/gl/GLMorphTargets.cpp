
#include "threepp/renderers/gl/GLMorphTargets.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/InterleavedBufferAttribute.hpp"
#include "threepp/materials/interfaces.hpp"
#include "threepp/objects/ObjectWithMorphTargetInfluences.hpp"
#include "threepp/renderers/gl/GLCapabilities.hpp"
#include "threepp/renderers/gl/GLProgram.hpp"
#include "threepp/renderers/gl/GLTextures.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <numeric>
#include "threepp/renderers/gl/GLLog.hpp"
#include "threepp/utils/TypeCast.hpp"

using namespace threepp;
using namespace threepp::gl;

namespace {

    // The geometry's morph attributes of one name, or null when it has none.
    const std::vector<std::shared_ptr<BufferAttribute>>* morphList(const BufferGeometry& geometry, const std::string& name) {

        const auto& lists = geometry.getMorphAttributes();
        const auto it = lists.find(name);

        return (it == lists.end() || it->second.empty()) ? nullptr : &it->second;
    }

    // Moves when needsUpdate() is called on the data. An interleaved
    // attribute's data is its buffer's.
    unsigned int contentVersion(BufferAttribute& attribute) {

        const auto* interleaved = dynamic_cast<InterleavedBufferAttribute*>(&attribute);

        return attribute.version + (interleaved ? interleaved->data->version : 0);
    }

}// namespace

MorphLayout MorphLayout::of(Material& material, const BufferGeometry& geometry) {

    const auto* morphMaterial = utils::typeCast<MaterialWithMorphTargets>(&material);
    if (!morphMaterial || !morphMaterial->morphTargets) return {};

    const auto* positions = morphList(geometry, "position");
    const auto* base = geometry.getAttribute("position");
    if (!positions || !base || base->count() == 0) return {};

    const bool hasNormals = morphList(geometry, "normal") != nullptr;

    // one texture layer per target
    const auto maxTargets = static_cast<size_t>(GLCapabilities::instance().maxArrayTextureLayers);
    if (positions->size() > maxTargets) {

        THREEPP_LOG_ONCE(kLogTexture, Warn) << "A geometry has " << positions->size() << " morph targets, but the GPU holds "
                                            << maxTargets << "; the targets past that do not apply";
    }

    return {static_cast<int>(std::min(positions->size(), maxTargets)),
            hasNormals ? 2 : 1,
            hasNormals && morphMaterial->morphNormals};
}

GLMorphTargets::GLMorphTargets(GLTextures& textures): textures_(textures) {}

void GLMorphTargets::update(Object3D& object, BufferGeometry& geometry, const MorphLayout& layout, GLProgram& program) {

    auto& texture = textureFor(geometry, layout);

    // An object may carry fewer influences than there are targets (the rest
    // are zero) or more (the extra ones name nothing). Objects sharing a
    // geometry need not agree.
    influences_.assign(layout.count, 0.f);
    if (const auto morphed = object.as<ObjectWithMorphTargetInfluences>()) {

        const auto& source = morphed->morphTargetInfluences();
        std::copy_n(source.begin(), std::min(source.size(), influences_.size()), influences_.begin());
    }

    // The shader computes base * baseInfluence + sum(target * influence).
    // Relative targets leave the base its full weight; absolute ones get
    // sum((target - base) * influence) from a base weight of 1 - sum.
    const float sum = std::accumulate(influences_.begin(), influences_.end(), 0.f);

    auto* uniforms = program.getUniforms();
    uniforms->setValue("morphTargetBaseInfluence", geometry.morphTargetsRelative ? 1.f : 1.f - sum);
    uniforms->setValue("morphTargetInfluences", influences_);
    uniforms->setValue("morphTargetsTexture", &texture, &textures_);
}

Texture& GLMorphTargets::textureFor(BufferGeometry& geometry, const MorphLayout& layout) {

    // what the texture holds: the position targets, then the normal targets
    current_.clear();
    const auto collect = [&](const std::string& name) {
        if (const auto* list = morphList(geometry, name)) {

            for (size_t i = 0; i < std::min(list->size(), static_cast<size_t>(layout.count)); ++i) {

                current_.push_back(&(*list)[i]);
            }
        }
    };
    collect("position");
    collect("normal");

    const int vertexCount = geometry.getAttribute("position")->count();

    auto& entry = entries_[&geometry];

    if (!entry.texture) {

        entry.texture = Texture::create();
        entry.texture->name = "morphTargets";

        geometry.addEventListener("dispose", onGeometryDispose_);

    } else if (entry.layout.count == layout.count &&
               entry.layout.stride == layout.stride &&
               entry.vertexCount == vertexCount &&
               std::ranges::equal(entry.sources, current_, [](const Source& source, const std::shared_ptr<BufferAttribute>* attribute) {
                   // `alive` too: a freed attribute's address can be handed out again
                   return source.attribute == attribute->get() && !source.alive.expired() &&
                          source.version == contentVersion(**attribute);
               })) {

        return *entry.texture;
    }

    entry.layout = layout;
    entry.vertexCount = vertexCount;
    fill(entry, geometry);

    return *entry.texture;
}

void GLMorphTargets::fill(Entry& entry, BufferGeometry& geometry) {

    const auto count = static_cast<size_t>(entry.layout.count);
    const auto stride = static_cast<size_t>(entry.layout.stride);
    const auto vertexCount = static_cast<size_t>(entry.vertexCount);

    // A layer holds every vertex of one target, wrapped into rows.
    const auto texels = vertexCount * stride;
    const auto width = std::min(texels, static_cast<size_t>(textures_.maxTextureSize));
    const auto height = (texels + width - 1) / width;
    const auto layerSize = width * height * 4;

    // texels nothing is written to stay zero
    std::vector<float> data(layerSize * count);

    entry.sources.clear();

    for (size_t i = 0; i < current_.size(); ++i) {

        const auto& attribute = *current_[i];
        entry.sources.push_back({attribute.get(), attribute, contentVersion(*attribute)});

        const bool isNormal = i >= count;
        const auto target = isNormal ? i - count : i;
        const size_t offset = isNormal ? 1 : 0;

        // widens narrow and de-strides interleaved attributes
        const FloatAttributeView view(attribute.get());
        const auto itemSize = static_cast<size_t>(view.itemSize());
        const auto vertices = std::min(vertexCount, static_cast<size_t>(view.count()));

        float* layer = data.data() + target * layerSize;

        for (size_t v = 0; v < vertices; ++v) {

            for (size_t c = 0; c < std::min<size_t>(itemSize, 3); ++c) {

                layer[(v * stride + offset) * 4 + c] = view[v * itemSize + c];
            }
        }
    }

    textures_.uploadDataArray(*entry.texture, static_cast<int>(width), static_cast<int>(height), static_cast<int>(count), data.data());
}

void GLMorphTargets::release(BufferGeometry* geometry) {

    const auto it = entries_.find(geometry);
    if (it == entries_.end()) return;

    geometry->removeEventListener("dispose", onGeometryDispose_);
    it->second.texture->dispose();

    entries_.erase(it);
}

void GLMorphTargets::OnGeometryDispose::onEvent(Event& event) {

    scope_->release(std::any_cast<BufferGeometry*>(event.target));
}

void GLMorphTargets::dispose() {

    while (!entries_.empty()) {

        release(entries_.begin()->first);
    }
}

GLMorphTargets::~GLMorphTargets() {

    dispose();
}
