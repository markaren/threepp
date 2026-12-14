
#include "threepp/utils/BufferGeometryUtils.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>

#include "threepp/utils/Log.hpp"
using namespace threepp;

namespace {
    constinit log::Category kLog{"core.geometry"};
}

namespace {

    template<typename T>
    inline std::unique_ptr<BufferAttribute> mergeBufferAttributes(const std::vector<TypedBufferAttribute<T>*>& attributes) {

        std::optional<int> itemSize;
        std::optional<bool> normalized;
        size_t arrayLength = 0;

        for (unsigned i = 0; i < attributes.size(); ++i) {

            TypedBufferAttribute<T>* attribute = attributes[i];

            if (!itemSize) itemSize = attribute->itemSize();
            if (itemSize.value() != attribute->itemSize()) {

                THREEPP_LOG(kLog, Warn) << "mergeBufferAttributes: item sizes differ (" << itemSize.value() << " and "
                                        << attribute->itemSize() << "); nothing is merged";
                return nullptr;
            }

            if (!normalized) normalized = attribute->normalized();
            if (normalized.value() != attribute->normalized()) {

                THREEPP_LOG(kLog, Warn) << "mergeBufferAttributes: some attributes are normalized and some are not; nothing is merged";
                return nullptr;
            }

            arrayLength += attribute->items().count * itemSize.value();
        }

        std::vector<T> array;
        array.reserve(arrayLength);

        for (const auto* attribute : attributes) {

            // Item by item: an interleaved attribute shares its array with others.
            const auto items = attribute->items();
            for (size_t i = 0; i < items.count; ++i) {
                const T* item = items.data + i * items.stride;
                array.insert(array.end(), item, item + itemSize.value());
            }
        }

        return TypedBufferAttribute<T>::create(array, itemSize.value(), normalized.value());
    }

    // Merge `attr` as scalar type T if that is the first attribute's type.
    // Returns false when T doesn't match (caller tries the next type); returns
    // true with `out == nullptr` when the types are mixed across geometries.
    template<typename T>
    bool mergeAs(const std::vector<BufferAttribute*>& attr, std::unique_ptr<BufferAttribute>& out) {
        if (!attr.front()->typed<T>()) return false;
        std::vector<TypedBufferAttribute<T>*> typed;
        typed.reserve(attr.size());
        for (auto* a : attr) {
            auto* t = a->typed<T>();
            if (!t) {
                out = nullptr;
                return true;
            }
            typed.emplace_back(t);
        }
        out = mergeBufferAttributes<T>(typed);
        return true;
    }

    // Dispatch on the first geometry's scalar type; every supported
    // TypedBufferAttribute instantiation merges, so narrow (glTF-preserved
    // or compressAttributes) attributes survive a merge un-widened. A
    // geometry whose matching attribute has a DIFFERENT scalar type fails
    // the merge (typed<T> returns null → mergeAs yields nullptr).
    std::unique_ptr<BufferAttribute> mergeAnyType(const std::vector<BufferAttribute*>& attr) {
        std::unique_ptr<BufferAttribute> out;
        mergeAs<unsigned int>(attr, out) ||
                mergeAs<float>(attr, out) ||
                mergeAs<std::uint16_t>(attr, out) ||
                mergeAs<std::int16_t>(attr, out) ||
                mergeAs<std::uint8_t>(attr, out) ||
                mergeAs<std::int8_t>(attr, out);
        return out;
    }

    // How many morph targets a geometry has for each attribute that has any.
    std::map<std::string, size_t> morphTargetCounts(const BufferGeometry& geometry) {
        std::map<std::string, size_t> counts;
        for (const auto& [name, targets] : geometry.getMorphAttributes()) {
            if (!targets.empty()) counts[name] = targets.size();
        }
        return counts;
    }

    // One attribute of a geometry that is welded, or one of its morph targets:
    // its values, and those of the vertices kept so far.
    struct WeldedAttribute {

        const BufferAttribute* source;
        const TypedBufferAttribute<unsigned int>* uints;// null for every other type
        // Every non-uint attribute is read through a FloatAttributeView: zero-copy
        // for float sources, widened (and denormalized) once for narrow ones. The
        // welded output of a narrow source is therefore float — mergeVertices
        // trades that compression away rather than failing; re-run
        // compressAttributes() on the result to get it back.
        FloatAttributeView floats;

        std::vector<unsigned int> keptUints;
        std::vector<float> keptFloats;

        explicit WeldedAttribute(const BufferAttribute& attribute)
            : source(&attribute), uints(dynamic_cast<const TypedBufferAttribute<unsigned int>*>(&attribute)),
              floats(uints ? nullptr : &attribute) {}

        [[nodiscard]] bool readable() const {
            return uints || floats;
        }

        void keep(size_t vertex) {
            const auto itemSize = static_cast<size_t>(source->itemSize());
            for (size_t k = 0; k < itemSize; ++k) {
                if (uints) keptUints.emplace_back(uints->array()[vertex * itemSize + k]);
                else
                    keptFloats.emplace_back(floats[vertex * itemSize + k]);
            }
        }

        [[nodiscard]] std::unique_ptr<BufferAttribute> result() const {
            if (uints) return TypedBufferAttribute<unsigned int>::create(keptUints, source->itemSize(), source->normalized());
            // A widened narrow source was denormalized by the view, so the
            // output floats are plain values — clear the normalized flag.
            const bool wasNarrow = source->type() != AttributeType::Float;
            return TypedBufferAttribute<float>::create(keptFloats, source->itemSize(), !wasNarrow && source->normalized());
        }
    };

    // The cell a vertex falls in, one index per component of its attributes.
    using WeldCell = std::vector<std::int64_t>;

    struct WeldCellHash {
        size_t operator()(const WeldCell& cell) const {
            std::uint64_t h = 1469598103934665603ull;
            for (const auto v : cell) h = (h ^ static_cast<std::uint64_t>(v)) * 1099511628211ull;
            return static_cast<size_t>(h ^ (h >> 29));
        }
    };

}// namespace

std::shared_ptr<BufferGeometry> threepp::mergeBufferGeometries(const std::vector<BufferGeometry*>& geometries, bool useGroups) {

    if (geometries.empty()) return nullptr;

    if (std::ranges::find(geometries, nullptr) != geometries.end()) {

        THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: one of the geometries is null; nothing is merged";
        return nullptr;
    }

    bool isIndexed = geometries[0]->hasIndex();

    auto& attributesUsed = geometries[0]->getAttributes();
    const auto morphTargets = morphTargetCounts(*geometries[0]);

    std::unordered_map<std::string, std::vector<BufferAttribute*>> attributes;

    auto mergedGeometry = std::make_shared<BufferGeometry>();

    unsigned int offset = 0;

    for (unsigned i = 0; i < geometries.size(); ++i) {

        auto geometry = geometries[i];
        unsigned int attributesCount = 0;

        // ensure that all geometries are indexed, or none

        if (isIndexed != (geometry->hasIndex())) {

            THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: geometry " << i
                                    << (isIndexed ? " has no index and the first has one" : " has an index and the first has none")
                                    << "; all or none must be indexed. Nothing is merged";
            return nullptr;
        }

        // gather attributes, exit early if they're different

        for (auto& [name, attr] : geometry->getAttributes()) {

            if (!attributesUsed.contains(name)) {

                THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: geometry " << i << " has attribute '" << name
                                        << "' and the first has not; nothing is merged";
                return nullptr;
            }

            attributes[name].emplace_back(attr.get());

            attributesCount++;
        }

        // ensure geometries have the same number of attributes

        if (attributesCount != attributesUsed.size()) {

            THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: geometry " << i << " has " << attributesCount << " attributes and the first has "
                                    << attributesUsed.size() << "; nothing is merged";
            return nullptr;
        }

        // the same for the morph targets

        if (morphTargetCounts(*geometry) != morphTargets ||
            (!morphTargets.empty() && geometry->morphTargetsRelative != geometries[0]->morphTargetsRelative)) {

            THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: geometry " << i
                                    << " has other morph targets than the first; nothing is merged";
            return nullptr;
        }

        if (isIndexed && !geometry->hasAttribute("position")) {

            THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: geometry " << i
                                    << " has no position attribute, so its index cannot be moved past the ones before; nothing is merged";
            return nullptr;
        }

        if (useGroups) {

            unsigned int count = 0;

            if (isIndexed) {

                count = geometry->getIndex()->count();

            } else if (geometry->hasAttribute("position")) {

                count = geometry->getAttribute("position")->count();

            } else {

                THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: geometry " << i
                                        << " has neither an index nor a position attribute, so its group has no size; nothing is merged";
                return nullptr;
            }

            mergedGeometry->addGroup(offset, count, i);

            offset += count;
        }
    }

    // merge indices

    if (isIndexed) {

        unsigned int indexOffset = 0;
        std::vector<unsigned int> mergedIndex;

        for (auto geometry : geometries) {

            auto index = geometry->getIndex();

            for (auto j = 0; j < index->count(); ++j) {

                mergedIndex.emplace_back(index->getX(j) + indexOffset);
            }

            indexOffset += geometry->getAttribute("position")->count();
        }

        mergedGeometry->setIndex(mergedIndex);
    }

    // merge attributes

    for (const auto& [name, attr] : attributes) {

        auto mergedAttribute = mergeAnyType(attr);

        if (!mergedAttribute) {

            THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: attribute '" << name
                                    << "' could not be merged (its type differs between geometries or is not supported); nothing is merged";
            return nullptr;
        }

        mergedGeometry->setAttribute(name, std::move(mergedAttribute));
    }

    // merge morph targets

    for (const auto& [name, count] : morphTargets) {

        auto* mergedTargets = mergedGeometry->getOrCreateMorphAttribute(name);

        for (size_t target = 0; target < count; ++target) {

            std::vector<BufferAttribute*> parts;
            for (const auto* geometry : geometries) {
                parts.emplace_back(geometry->getMorphAttributes().at(name)[target].get());
            }

            std::shared_ptr<BufferAttribute> merged = mergeAnyType(parts);
            if (!merged) {

                THREEPP_LOG(kLog, Warn) << "mergeBufferGeometries: morph target " << target << " of attribute '" << name
                                        << "' could not be merged (its type differs between geometries or is not supported); nothing is merged";
                return nullptr;
            }
            mergedTargets->emplace_back(std::move(merged));
        }
    }
    mergedGeometry->morphTargetsRelative = geometries[0]->morphTargetsRelative;

    return mergedGeometry;
}

std::shared_ptr<BufferGeometry> threepp::mergeBufferGeometries(const std::vector<std::shared_ptr<BufferGeometry>>& geometries, bool useGroups) {

    std::vector<BufferGeometry*> arr;
    arr.reserve(geometries.size());

    for (const auto& g : geometries) {
        arr.emplace_back(g.get());
    }

    return mergeBufferGeometries(arr, useGroups);
}

std::shared_ptr<BufferGeometry> threepp::mergeVertices(const BufferGeometry& geometry, float tolerance) {

    tolerance = std::max(tolerance, std::numeric_limits<float>::epsilon());

    const auto* positionAttr = geometry.getAttribute<float>("position");
    if (!positionAttr) {

        THREEPP_LOG(kLog, Warn) << "mergeVertices: the geometry has no float 'position' attribute; it returns null";
        return nullptr;
    }

    const auto* index = geometry.getIndex();
    const unsigned int vertexCount = index ? index->count() : positionAttr->count();

    const auto& srcAttributes = geometry.getAttributes();
    const auto& srcMorphs = geometry.getMorphAttributes();

    std::vector<std::pair<std::string, WeldedAttribute>> attributes;
    for (const auto& [name, attr] : srcAttributes) attributes.emplace_back(name, WeldedAttribute(*attr));
    const auto morphsBegin = attributes.size();
    for (const auto& [name, targets] : srcMorphs) {
        for (const auto& target : targets) attributes.emplace_back(name, WeldedAttribute(*target));
    }

    size_t components = 0;
    for (const auto& [name, attribute] : attributes) {

        if (!attribute.readable()) {
            THREEPP_LOG(kLog, Warn) << "mergeVertices: attribute '" << name << "' has an unsupported type; it returns null";
            return nullptr;
        }
        components += static_cast<size_t>(attribute.source->itemSize());
    }

    // Two vertices are one when all their values round to the same multiples of
    // the tolerance. A value within `margin` of where the rounding turns also
    // counts as the next multiple, so values closer than that are never parted.
    constexpr double margin = 0.1;
    constexpr size_t maxTurning = 8;// tried in every combination, so there has to be an end to them
    const double perCell = 1.0 / static_cast<double>(tolerance);

    std::unordered_map<WeldCell, unsigned int, WeldCellHash> cells;
    std::vector<unsigned int> newIndices;
    newIndices.reserve(vertexCount);
    unsigned int nextIndex = 0;

    WeldCell cell(components), other;
    std::vector<std::pair<size_t, int>> turning;// which component, and to which side

    for (unsigned int i = 0; i < vertexCount; ++i) {

        const unsigned int srcIndex = index ? static_cast<unsigned int>(index->getX(i)) : i;

        turning.clear();
        size_t component = 0;
        for (const auto& [name, attribute] : attributes) {

            const auto itemSize = static_cast<size_t>(attribute.source->itemSize());
            for (size_t k = 0; k < itemSize; ++k, ++component) {

                const size_t at = srcIndex * itemSize + k;
                if (attribute.uints) {
                    cell[component] = attribute.uints->array()[at];
                    continue;
                }
                const double value = attribute.floats[at] * perCell;
                const double rounded = std::round(value);
                cell[component] = std::llround(rounded);
                if (std::abs(value - rounded) > 0.5 - margin && turning.size() < maxTurning) {
                    turning.emplace_back(component, value > rounded ? 1 : -1);
                }
            }
        }

        auto it = cells.find(cell);
        for (unsigned int combination = 1; it == cells.end() && combination < 1u << turning.size(); ++combination) {
            other = cell;
            for (size_t k = 0; k < turning.size(); ++k) {
                if (combination >> k & 1u) other[turning[k].first] += turning[k].second;
            }
            it = cells.find(other);
        }

        if (it != cells.end()) {

            newIndices.emplace_back(it->second);

        } else {

            for (auto& [name, attribute] : attributes) attribute.keep(srcIndex);
            cells.emplace(cell, nextIndex);
            newIndices.emplace_back(nextIndex);
            ++nextIndex;
        }
    }

    auto result = BufferGeometry::create();

    for (size_t i = 0; i < attributes.size(); ++i) {

        const auto& [name, attribute] = attributes[i];
        if (i < morphsBegin) result->setAttribute(name, attribute.result());
        else
            result->getOrCreateMorphAttribute(name)->emplace_back(attribute.result());
    }
    result->morphTargetsRelative = geometry.morphTargetsRelative;

    result->setIndex(newIndices);

    for (const auto& group : geometry.groups) {
        result->addGroup(group.start, group.count, group.materialIndex);
    }

    return result;
}

std::shared_ptr<BufferGeometry> threepp::simplifyGeometry(const BufferGeometry& geometry, float ratio, float error) {

    std::shared_ptr<BufferGeometry> geom;
    if (!geometry.getIndex()) {
        geom = mergeVertices(geometry);
    }
    if (!geom) geom = geometry.clone();

    auto* pos = geom->getAttribute<float>("position");
    auto* uv = geom->getAttribute<float>("uv");
    auto* idx = geom->getIndex();
    if (!pos || !idx || idx->count() == 0) return geom;

    const size_t vertexCount = pos->count();
    const size_t indexCount = idx->count();
    const auto* indices = idx->array().data();

    std::vector<float> positions(vertexCount * 3);
    for (size_t i = 0; i < vertexCount; ++i) {
        positions[i * 3 + 0] = pos->getX(i);
        positions[i * 3 + 1] = pos->getY(i);
        positions[i * 3 + 2] = pos->getZ(i);
    }

    std::vector<float> uvs;
    const bool hasUV = uv != nullptr;
    if (hasUV) {
        uvs.resize(vertexCount * 2);
        for (size_t i = 0; i < vertexCount; ++i) {
            uvs[i * 2 + 0] = uv->getX(i);
            uvs[i * 2 + 1] = uv->getY(i);
        }
    }

    size_t targetIndexCount = (static_cast<size_t>(static_cast<float>(indexCount) * ratio) / 3) * 3;
    std::vector<unsigned int> outIndices(indexCount);
    float resultError = 0.f;

    size_t outCount;
    if (hasUV) {
        float attrWeights[2] = {0.2f, 0.2f};
        outCount = meshopt_simplifyWithAttributes(
                outIndices.data(), indices, indexCount,
                positions.data(), vertexCount, sizeof(float) * 3,
                uvs.data(), sizeof(float) * 2, attrWeights, 2,
                nullptr, targetIndexCount, error, 0, &resultError);
    } else {
        outCount = meshopt_simplify(
                outIndices.data(), indices, indexCount,
                positions.data(), vertexCount, sizeof(float) * 3,
                targetIndexCount, error, 0, &resultError);
    }
    outIndices.resize(outCount);

    struct Vertex {
        float px, py, pz, u, v;
    };
    std::vector<Vertex> vertices(vertexCount);
    for (size_t i = 0; i < vertexCount; ++i) {
        vertices[i] = {
                pos->getX(i), pos->getY(i), pos->getZ(i),
                hasUV ? uv->getX(i) : 0.f,
                hasUV ? uv->getY(i) : 0.f};
    }

    std::vector<unsigned int> remap(vertexCount);
    size_t newVertexCount = meshopt_generateVertexRemap(
            remap.data(), outIndices.data(), outCount,
            vertices.data(), vertexCount, sizeof(Vertex));
    meshopt_remapIndexBuffer(outIndices.data(), outIndices.data(), outCount, remap.data());
    std::vector<Vertex> newVerts(newVertexCount);
    meshopt_remapVertexBuffer(newVerts.data(), vertices.data(), vertexCount,
                              sizeof(Vertex), remap.data());

    std::vector<float> outPos, outUV;
    outPos.reserve(newVertexCount * 3);
    outUV.reserve(newVertexCount * 2);
    for (const auto& v : newVerts) {
        outPos.insert(outPos.end(), {v.px, v.py, v.pz});
        outUV.insert(outUV.end(), {v.u, v.v});
    }

    auto out = BufferGeometry::create();
    out->setAttribute("position", FloatBufferAttribute::create(outPos, 3));
    if (hasUV) out->setAttribute("uv", FloatBufferAttribute::create(outUV, 2));
    out->setIndex(outIndices);
    return out;
}

namespace {

    // Quantise a float attribute into `Narrow`, using `scale` as the full-range
    // multiplier of the target normalized format. Returns nullptr when the
    // attribute is missing or is not float (already narrowed).
    template<class Narrow>
    std::unique_ptr<TypedBufferAttribute<Narrow>> quantize(
            const BufferAttribute* attribute, float scale, bool signedRange) {

        if (!attribute || attribute->type() != AttributeType::Float) return nullptr;
        if (attribute->normalized()) return nullptr;// already in a normalized domain

        const auto* src = static_cast<const float*>(attribute->data());
        const size_t n = attribute->byteLength() / sizeof(float);

        const float lo = signedRange ? -1.f : 0.f;

        std::vector<Narrow> out(n);
        for (size_t i = 0; i < n; ++i) {
            const float v = std::clamp(src[i], lo, 1.f);
            out[i] = static_cast<Narrow>(std::lround(v * scale));
        }

        return TypedBufferAttribute<Narrow>::create(std::move(out), attribute->itemSize(), true);
    }

    // Every component must already sit inside [lo, 1] for quantisation to be
    // lossless-in-range; otherwise clamping would silently move geometry.
    bool withinRange(const BufferAttribute* attribute, float lo) {

        if (!attribute || attribute->type() != AttributeType::Float) return false;

        const auto* src = static_cast<const float*>(attribute->data());
        const size_t n = attribute->byteLength() / sizeof(float);

        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(src[i]) || src[i] < lo || src[i] > 1.f) return false;
        }
        return true;
    }

    size_t replaceIfSmaller(BufferGeometry& geometry, const std::string& name,
                            std::unique_ptr<BufferAttribute> narrowed) {

        if (!narrowed) return 0;

        const size_t before = geometry.getAttribute(name)->byteLength();
        const size_t after = narrowed->byteLength();
        if (after >= before) return 0;

        geometry.setAttribute(name, std::move(narrowed));
        return before - after;
    }

}// namespace

size_t threepp::compressAttributes(BufferGeometry& geometry, const AttributeCompression& what) {

    size_t saved = 0;

    if (what.normal && geometry.hasAttribute("normal")) {
        const auto* attr = geometry.getAttribute("normal");
        // Normals are unit-length, so -1..1 is guaranteed rather than checked;
        // a non-finite component would still poison the quantisation.
        if (withinRange(attr, -1.f)) {
            saved += replaceIfSmaller(geometry, "normal", quantize<std::int16_t>(attr, 32767.f, true));
        }
    }

    if (what.tangent && geometry.hasAttribute("tangent")) {
        const auto* attr = geometry.getAttribute("tangent");
        if (withinRange(attr, -1.f)) {
            saved += replaceIfSmaller(geometry, "tangent", quantize<std::int16_t>(attr, 32767.f, true));
        }
    }

    if (what.uv && geometry.hasAttribute("uv")) {
        const auto* attr = geometry.getAttribute("uv");
        // Tiled or atlas UVs run outside [0,1]; unorm16 would clamp them onto the
        // texture edge, so those geometries keep their float UVs.
        if (withinRange(attr, 0.f)) {
            saved += replaceIfSmaller(geometry, "uv", quantize<std::uint16_t>(attr, 65535.f, false));
        }
    }

    if (what.color && geometry.hasAttribute("color")) {
        const auto* attr = geometry.getAttribute("color");
        if (withinRange(attr, 0.f)) {
            saved += replaceIfSmaller(geometry, "color", quantize<std::uint8_t>(attr, 255.f, false));
        }
    }

    return saved;
}

size_t threepp::compressSceneAttributes(Object3D& root, const AttributeCompression& what) {

    size_t saved = 0;

    root.traverseType<Mesh>([&](Mesh& m) {
        auto geom = m.geometry();
        if (!geom) return;

        // Deforming geometry must stay float: the Vulkan skinned/displaced/
        // grass-wind/morph/softbody paths rewrite float device buffers every
        // frame, and CPU-side skinning (boneTransform) reads typed float
        // attributes. Ocean derives DisplacedMesh and is covered by that check.
        if (dynamic_cast<SkinnedMesh*>(&m)) return;
        if (dynamic_cast<DisplacedMesh*>(&m)) return;
        if (dynamic_cast<GrassMesh*>(&m)) return;
        if (!geom->getMorphAttributes().empty()) return;
        if (geom->hasAttribute("tetIndex")) return;// SoftBody::enableGpuSkinning

        saved += compressAttributes(*geom, what);
    });

    return saved;
}
