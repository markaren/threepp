
#include "threepp/utils/BufferGeometryUtils.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/utils/BVH.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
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

namespace {

    // A mesh as it stands, or as a morph target of its shape and normals has it: which way its triangles face.
    struct FacingPose {
        std::vector<float> at, normal;// none if it isn't known

        [[nodiscard]] bool turned(unsigned int a, unsigned int b, unsigned int c) const {
            if (normal.empty()) return false;
            const auto row = [](const std::vector<float>& of, unsigned int i) { return Vector3{of[3 * i], of[3 * i + 1], of[3 * i + 2]}; };
            const Vector3 o = row(at, a), face = Vector3().crossVectors(row(at, b) - o, row(at, c) - o);
            return face.dot(row(normal, a) + row(normal, b) + row(normal, c)) < 0.f;
        }
    };

    // The normals of a mesh that has none: as the triangles round each vertex face, the larger the more.
    std::vector<float> facing(const std::vector<float>& at, const std::vector<unsigned int>& index) {
        std::vector<Vector3> sum(at.size() / 3);
        const auto row = [&](unsigned int i) { return Vector3{at[3 * i], at[3 * i + 1], at[3 * i + 2]}; };
        for (size_t t = 0; t < index.size(); t += 3) {
            const Vector3 o = row(index[t]), face = Vector3().crossVectors(row(index[t + 1]) - o, row(index[t + 2]) - o);
            for (size_t k = t; k < t + 3; ++k) sum[index[k]] += face;
        }
        std::vector<float> normal;
        normal.reserve(at.size());
        for (Vector3& n : sum) {
            n.normalize();
            normal.insert(normal.end(), {n.x, n.y, n.z});
        }
        return normal;
    }

    std::vector<FacingPose> facingPoses(const BufferGeometry& geometry, const std::vector<float>& at, const std::vector<unsigned int>& index) {
        const auto of = [](const BufferAttribute* attribute, size_t size) -> const std::vector<float>* {
            const auto* values = dynamic_cast<const TypedBufferAttribute<float>*>(attribute);
            return values && values->array().size() == size ? &values->array() : nullptr;
        };
        const auto* normal = of(geometry.getAttribute<float>("normal"), at.size());
        std::vector<FacingPose> poses{{at, normal ? *normal : facing(at, index)}};
        const auto& morphs = geometry.getMorphAttributes();
        const auto target = [&](const char* name, size_t i) -> const std::vector<float>* {
            return morphs.contains(name) && i < morphs.at(name).size() ? of(morphs.at(name)[i].get(), at.size()) : nullptr;
        };
        for (size_t i = 0; morphs.contains("position") && i < morphs.at("position").size(); ++i) {
            const auto *to = target("position", i), *turned = target("normal", i);
            if (!to) continue;
            FacingPose pose{*to, normal && turned ? *turned : std::vector<float>{}};
            for (size_t k = 0; geometry.morphTargetsRelative && k < at.size(); ++k) {
                pose.at[k] += at[k];
                if (normal && turned) pose.normal[k] += (*normal)[k];
            }
            if (!normal) pose.normal = facing(pose.at, index);
            poses.push_back(std::move(pose));
        }
        return poses;
    }

    // Where a surface ends: its hem, and the rims of its holes. Vertices in the same place are one here, so that a seam of
    // the texture is none of it.
    struct Hems {
        using Side = std::array<unsigned int, 2>;// from one to the next

        std::vector<unsigned int> first, vertices;   // those in place p are vertices[first[p]], up to vertices[first[p + 1]]
        std::vector<std::vector<unsigned int>> lines;// of places, in order. A closed one ends where it began; else more than one go on there.

        // Which of them go on from each.
        struct Onward {
            std::vector<unsigned int> first, to;

            Onward(const std::vector<Side>& sides, size_t count): first(count + 1, 0), to(sides.size()) {
                for (const auto& [a, b] : sides) ++first[a + 1];
                std::partial_sum(first.begin(), first.end(), first.begin());
                auto slot = first;
                for (const auto& [a, b] : sides) to[slot[a]++] = b;
            }
            [[nodiscard]] std::span<const unsigned int> from(unsigned int a) const { return {to.data() + first[a], to.data() + first[a + 1]}; }
        };

        // Those that aren't there the other way round as well, once each.
        static std::vector<Side> open(const std::vector<Side>& sides, size_t count) {
            const Onward onward(sides, count);
            std::vector<Side> found;
            for (unsigned int a = 0; a < count; ++a) {
                const auto on = onward.from(a);
                for (auto b = on.begin(); b != on.end(); ++b)
                    if (std::find(on.begin(), b, *b) == b && std::ranges::find(onward.from(*b), a) == onward.from(*b).end()) found.push_back({a, *b});
            }
            return found;
        }

        Hems() = default;

        Hems(const std::vector<float>& at, const std::vector<unsigned int>& index) {

            // First by the vertices, which nearly all sides share.
            std::vector<Side> sides;
            sides.reserve(index.size());
            for (size_t t = 0; t < index.size(); t += 3)
                for (size_t k = 0; k < 3; ++k) sides.push_back({index[t + k], index[t + (k + 1) % 3]});
            sides = open(sides, at.size() / 3);
            if (sides.empty()) return;

            // Then by the places of those that are left.
            const auto bits = [&](unsigned int v) {// 0 and -0 are one, and what isn't a number has its place too
                const auto of = [&](size_t k) { return std::bit_cast<std::uint32_t>(at[k] + 0.f); };
                return std::array{of(3 * size_t{v}), of(3 * size_t{v} + 1), of(3 * size_t{v} + 2)};
            };
            std::vector<unsigned int> place(at.size() / 3, ~0u), ends, found(std::bit_ceil(4 * sides.size()), ~0u);// one that is there, by a hash of where
            unsigned int places = 0;
            for (const auto& side : sides) {
                for (const auto v : side) {
                    if (place[v] != ~0u) continue;
                    const auto where = bits(v);
                    std::uint64_t hash = where[0];
                    for (const auto part : where) hash = (hash ^ part) * 0x9e3779b97f4a7c15ull, hash ^= hash >> 32;
                    size_t k = hash & (found.size() - 1);
                    while (found[k] != ~0u && bits(found[k]) != where) k = (k + 1) & (found.size() - 1);
                    if (found[k] == ~0u) found[k] = v, place[v] = places++;
                    else
                        place[v] = place[found[k]];
                    ends.push_back(v);
                }
            }
            first.assign(places + 1, 0), vertices.resize(ends.size());
            for (const auto v : ends) ++first[place[v] + 1];
            std::partial_sum(first.begin(), first.end(), first.begin());
            auto slot = first;
            for (const auto v : ends) vertices[slot[place[v]]++] = v;
            for (auto& [a, b] : sides) a = place[a], b = place[b];

            // And from one to the next, first from those where it isn't one alone.
            const Onward onward(open(sides, places), places);
            std::vector<unsigned int> come(places, 0), left(places);
            for (const auto b : onward.to) ++come[b];
            for (unsigned int p = 0; p < places; ++p) left[p] = static_cast<unsigned int>(onward.from(p).size());
            const auto forks = [&](unsigned int p) { return come[p] != 1 || onward.from(p).size() != 1; };
            for (const bool alone : {false, true}) {
                for (unsigned int p = 0; p < places; ++p) {
                    while (left[p] > 0 && (alone || forks(p))) {
                        auto& line = lines.emplace_back(1, p);
                        do line.push_back(onward.from(line.back())[--left[line.back()]]);
                        while (line.back() != p && !forks(line.back()));
                    }
                }
            }
        }
    };

    // How much detail there is to be round each vertex, and the few steps that comes to: in each it differs by less than a half.
    class Steps {

    public:
        Steps(std::span<const float> detail, size_t vertices): detail_(detail) {
            if (detail.empty()) return;
            if (detail.size() != vertices) throw std::invalid_argument("thinGeometry: " + std::to_string(detail.size()) + " numbers of detail for " + std::to_string(vertices) + " vertices");
            if (!std::ranges::all_of(detail, [](float d) { return d > 0.f && std::isfinite(d); })) throw std::invalid_argument("thinGeometry: detail has to be more than 0 everywhere");
            const float least = std::ranges::min(detail);
            const auto halfs = [&](float d) { return static_cast<int>(std::floor(2.f * std::log2(d / least) + 1e-3f)); };// how often it grows by a half, or nearly
            std::map<int, float, std::greater<>> most;
            for (const float d : detail) {
                auto& m = most.try_emplace(halfs(d), d).first->second;
                m = std::max(m, d);
            }
            most_.clear();
            std::map<int, size_t> place;
            for (const auto& [h, m] : most) place[h] = most_.size(), most_.push_back(m);
            step_.reserve(vertices);
            for (const float d : detail) step_.push_back(place[halfs(d)]);
        }

        [[nodiscard]] size_t count() const { return most_.size(); }
        [[nodiscard]] float most(size_t step) const { return most_[step]; }// in that step, of which the first has the most of all
        [[nodiscard]] size_t of(unsigned int vertex) const { return step_.empty() ? 0 : step_[vertex]; }
        [[nodiscard]] float detail(unsigned int vertex) const { return detail_.empty() ? 1.f : detail_[vertex]; }

    private:
        std::span<const float> detail_;
        std::vector<float> most_{1.f};
        std::vector<size_t> step_;
    };

}// namespace

std::vector<unsigned int> threepp::thinnedIndex(const BufferGeometry& geometry, float off, bool keepRim, std::span<const float> detail) {

    const auto* position = geometry.getAttribute<float>("position");
    if (!position) return {};
    const auto vertices = static_cast<size_t>(position->count());
    const Steps steps(detail, vertices);

    std::vector<unsigned int> from;
    if (const auto* index = geometry.getIndex()) {
        from = index->array();
    } else {
        from.resize(vertices);
        std::iota(from.begin(), from.end(), 0u);
    }
    from.resize(from.size() / 3 * 3);
    if (from.empty() || !(off > 0.f)) return from;

    std::vector<float> at(3 * vertices);
    for (size_t i = 0; i < vertices; ++i) {
        const auto v = static_cast<unsigned int>(i);
        at[3 * i] = position->getX(v), at[3 * i + 1] = position->getY(v), at[3 * i + 2] = position->getZ(v);
    }

    // What a vertex carries, with how far off a unit of each counts: a length, or below 0 so many times what is allowed.
    std::vector<std::pair<const TypedBufferAttribute<float>*, float>> carried;
    int components = 0;
    const auto carry = [&](const TypedBufferAttribute<float>* attribute, float unit) {
        constexpr int most = 32;// that the simplifier takes
        if (!attribute || static_cast<size_t>(attribute->count()) != vertices || components + attribute->itemSize() > most) return;
        carried.emplace_back(attribute, unit);
        components += attribute->itemSize();
    };
    carry(geometry.getAttribute<float>("normal"), -8.f);
    carry(geometry.getAttribute<float>("color"), -8.f);
    const auto* uv = geometry.getAttribute<float>("uv");
    if (uv && static_cast<size_t>(uv->count()) != vertices) uv = nullptr;
    const auto areas = [&](unsigned int a, unsigned int b, unsigned int c) {// on the surface and in the texture, both twice
        const Vector3 o{at[3 * a], at[3 * a + 1], at[3 * a + 2]};
        return std::pair{Vector3().crossVectors(Vector3{at[3 * b], at[3 * b + 1], at[3 * b + 2]} - o, Vector3{at[3 * c], at[3 * c + 1], at[3 * c + 2]} - o).length(),
                         std::abs((uv->getX(b) - uv->getX(a)) * (uv->getY(c) - uv->getY(a)) - (uv->getX(c) - uv->getX(a)) * (uv->getY(b) - uv->getY(a)))};
    };
    float texel = 0.f;// how long one unit of the texture is on the surface
    if (uv) {
        double surface = 0., texture = 0.;
        for (size_t t = 0; t < from.size(); t += 3) {
            const auto [real, flat] = areas(from[t], from[t + 1], from[t + 2]);
            surface += real, texture += flat;
        }
        if (texture > 1e-12) texel = static_cast<float>(std::sqrt(surface / texture));
        if (texel > 0.f) carry(uv, texel);
    }
    if (const auto& morphs = geometry.getMorphAttributes(); morphs.contains("position")) {
        for (const auto& target : morphs.at("position")) carry(dynamic_cast<const TypedBufferAttribute<float>*>(target.get()), 1.f);
    }
    // The pieces that the texture is cut into: for each vertex one that all of its piece have in common.
    std::vector<unsigned int> pieces(texel > 0.f ? vertices : 0);
    if (texel > 0.f) {
        std::iota(pieces.begin(), pieces.end(), 0u);
        const auto piece = [&](unsigned int v) {
            while (pieces[v] != v) v = pieces[v] = pieces[pieces[v]];
            return v;
        };
        for (size_t t = 0; t < from.size(); t += 3) pieces[piece(from[t + 1])] = piece(from[t]), pieces[piece(from[t + 2])] = piece(from[t]);
        for (unsigned int v = 0; v < vertices; ++v) pieces[v] = piece(v);
    }
    // With detail the texture has several scales as well, as unwrap() lays it out, so each piece of it is measured by itself.
    std::vector<float> scale;// of each vertex, so many times the one above
    if (texel > 0.f && steps.count() > 1) {
        std::vector<std::pair<double, double>> size(vertices);
        for (size_t t = 0; t < from.size(); t += 3) {
            const auto [real, flat] = areas(from[t], from[t + 1], from[t + 2]);
            auto& [surface, texture] = size[pieces[from[t]]];
            surface += real, texture += flat;
        }
        scale.assign(vertices, 1.f);
        for (unsigned int v = 0; v < vertices; ++v)
            if (const auto& [surface, texture] = size[pieces[v]]; surface > 0. && texture > 1e-12 * surface / (double(texel) * texel)) scale[v] = static_cast<float>(std::sqrt(surface / texture)) / texel;
    }

    std::vector<float> values, weights;
    values.reserve(vertices * static_cast<size_t>(components));
    for (const auto& [attribute, weight] : carried) weights.insert(weights.end(), static_cast<size_t>(attribute->itemSize()), weight);
    for (size_t i = 0; i < vertices; ++i) {
        for (const auto& [attribute, weight] : carried) {
            const auto size = static_cast<size_t>(attribute->itemSize());
            const float times = attribute == uv && !scale.empty() ? scale[i] : 1.f;
            for (size_t k = 0; k < size; ++k) values.push_back(times * attribute->array()[i * size + k]);
        }
    }

    // Where two sheets lie close, as in a fin, a triangle can come out turned over: a hole in a mesh that is seen from its front
    // only. And along an edge of the texture one can come out as a line in it, its picture smeared. The vertices round such a
    // place are kept, and it is done again. Such triangles as the mesh came with are its own.
    //
    // The coarser the mesh becomes, the more such places it has, and what is kept for them can outweigh all the rest. Once it
    // makes the mesh a quarter heavier, a triangle that is narrower than half of `off` may stay turned, and round the others
    // the mesh becomes as it is in a finer one, with a quarter off, instead of as it was.
    //
    // A mesh without normals is known by its shape alone, which leaves fewer triangles, and what is mended has to be light
    // as well, so it is done that way at once. That mends more, and only what lies on turned triangles of the mesh's own
    // altogether is excused.
    const auto* normal = geometry.getAttribute<float>("normal");
    const bool bare = !normal || normal->array().size() != at.size();
    const auto corner = [&](unsigned int i) { return Vector3{at[3 * i], at[3 * i + 1], at[3 * i + 2]}; };
    const auto wide = [&](unsigned int a, unsigned int b, unsigned int c, float times) {// so many times that
        const Vector3 u = corner(b) - corner(a), v = corner(c) - corner(a), w = corner(c) - corner(b);
        const float here = off / std::max({steps.detail(a), steps.detail(b), steps.detail(c)});
        return Vector3().crossVectors(u, v).length() > times * here * std::max({u.length(), v.length(), w.length()});
    };
    const auto poses = facingPoses(geometry, at, from);
    const auto turned = [&](unsigned int a, unsigned int b, unsigned int c) {
        return (!bare || wide(a, b, c, 0.5f)) && std::ranges::any_of(poses, [&](const FacingPose& pose) { return pose.turned(a, b, c); });
    };
    const auto smeared = [&](unsigned int a, unsigned int b, unsigned int c) {
        if (texel <= 0.f) return false;
        const auto [real, flat] = areas(a, b, c);
        const float here = scale.empty() ? texel : texel * scale[a];
        return flat * here * here < 0.02f * real && wide(a, b, c, 3.f);
    };
    size_t turnedOwn = 0, smearedOwn = 0;
    std::vector<unsigned char> own(vertices, 0);
    for (size_t t = 0; t < from.size(); t += 3) {
        const auto a = from[t], b = from[t + 1], c = from[t + 2];
        const bool over = turned(a, b, c), line = smeared(a, b, c);
        turnedOwn += over, smearedOwn += line;
        if (over || line) own[a] = own[b] = own[c] = 1;
    }
    // Where there are many, the normals say nothing of the faces, or the texture is not laid out on them.
    const bool mindTurned = turnedOwn * 3 <= from.size() / 50, mindSmeared = texel > 0.f && smearedOwn * 3 <= from.size() / 50;
    const auto spoilt = [&](unsigned int a, unsigned int b, unsigned int c, bool slivers) {// `slivers`: however narrow
        if (bare ? own[a] && own[b] && own[c] : own[a] || own[b] || own[c]) return false;
        return (mindTurned && turned(a, b, c) && (slivers || wide(a, b, c, 0.5f))) || (mindSmeared && smeared(a, b, c));
    };

    // The simplifier weighs how far a hem moves against all that lies round it, so that one can stray by several times what is
    // allowed, and a hole can close. So what each needs to stay within that is kept beforehand, and more if it strays still.
    Hems hems;

    // The simplifier weighs how far the texture slides by how large the surface round it is, so that on a large mesh it can slide
    // by many times what is allowed. So the vertices that hold it in place are found afterwards, and kept.
    //
    // How far one goes on the surface at each vertex while the texture goes by one, to its side and up: as on the largest triangle
    // there, and nothing if the texture is not laid out on that.
    std::vector<std::array<Vector3, 2>> along(texel > 0.f ? vertices : 0);
    if (texel > 0.f) {
        std::vector<float> largest(vertices, 0.f);
        for (size_t t = 0; t < from.size(); t += 3) {
            const std::array of{from[t], from[t + 1], from[t + 2]};
            const auto [a, b, c] = of;
            const auto [real, flat] = areas(a, b, c);
            const float size = scale.empty() ? texel : texel * scale[a];
            std::array<Vector3, 2> here;
            if (flat * size * size >= 0.02f * real) {
                const Vector3 p = corner(b) - corner(a), q = corner(c) - corner(a);
                const float pu = uv->getX(b) - uv->getX(a), pv = uv->getY(b) - uv->getY(a), qu = uv->getX(c) - uv->getX(a), qv = uv->getY(c) - uv->getY(a);
                const float per = 1.f / (pu * qv - pv * qu);
                here = {(p * qv - q * pv) * per, (q * pu - p * qu) * per};
            }
            for (const auto v : of)
                if (real > largest[v]) largest[v] = real, along[v] = here;
        }
    }

    // Some of the triangles, and the vertices they have.
    struct Part {
        std::vector<unsigned int> vertices, index;// the mesh's own, in order; and three for each triangle, counted in those

        explicit Part(std::span<const unsigned int> of): vertices(of.begin(), of.end()), index(of.size()) {
            std::ranges::sort(vertices);
            vertices.erase(std::ranges::unique(vertices).begin(), vertices.end());
            for (size_t i = 0; i < of.size(); ++i) index[i] = static_cast<unsigned int>(std::ranges::lower_bound(vertices, of[i]) - vertices.begin());
        }
    };

    // A part in fewer triangles that stay within `within` of it, with the vertices to keep among theirs.
    const auto fewer = [&](const Part& part, float within, bool keepEdge, const std::vector<unsigned char>& keep) {
        const size_t n = part.vertices.size(), m = static_cast<size_t>(components);
        std::vector<float> place(3 * n), with(m * n), weight(weights);
        for (size_t i = 0; i < n; ++i) {
            std::copy_n(at.begin() + static_cast<std::ptrdiff_t>(3 * size_t{part.vertices[i]}), 3, place.begin() + static_cast<std::ptrdiff_t>(3 * i));
            std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(m * part.vertices[i]), m, with.begin() + static_cast<std::ptrdiff_t>(m * i));
        }
        std::vector<unsigned int> thin(part.index);
        const float scale = meshopt_simplifyScale(place.data(), n, 3 * sizeof(float));
        if (!(scale > 0.f)) return thin;
        for (float& w : weight) w = (w < 0.f ? -w * within : w) / scale;
        thin.resize(meshopt_simplifyWithAttributes(
                thin.data(), part.index.data(), part.index.size(), place.data(), n, 3 * sizeof(float),
                with.data(), m * sizeof(float), weight.data(), m,
                keep.data(), 0, within / scale, keepEdge ? meshopt_SimplifyLockBorder : 0u, nullptr));
        return thin;
    };

    // Keeps, on each of a part's thinned triangles, the vertex from which the texture has slid the furthest, if that is more than
    // `most`; false if that is nothing more.
    const auto pin = [&](const Part& part, const std::vector<unsigned int>& thin, float most, std::vector<unsigned char>& keep) {
        if (thin.empty()) return false;
        std::vector<unsigned int> index;
        std::vector<Vector3> faces;
        std::vector<unsigned char> used(keep.size(), 0);
        for (const auto i : thin) used[i] = 1, index.push_back(part.vertices[i]);
        for (size_t t = 0; t < index.size(); t += 3) faces.push_back(Vector3().crossVectors(corner(index[t + 1]) - corner(index[t]), corner(index[t + 2]) - corner(index[t])));
        BVH surface;
        surface.build(at, index);
        std::vector<std::pair<float, int>> slid(keep.size(), {0.f, -1});// how far, and on which triangle
        ThreadPool::shared().parallelFor(0, static_cast<int>(slid.size()), [&](int i) {
            if (used[static_cast<size_t>(i)]) return;
            const auto v = part.vertices[static_cast<size_t>(i)];
            const auto& facing = poses.front().normal;
            const Vector3 up{facing[3 * v], facing[3 * v + 1], facing[3 * v + 2]};
            // In the same piece of the texture, and not on the other side of a thin sheet.
            const auto hit = surface.closestPoint(corner(v), std::numeric_limits<float>::infinity(), [&](int t, float far) {
                const bool same = pieces[index[3 * static_cast<size_t>(t)]] == pieces[v] && faces[static_cast<size_t>(t)].dot(up) >= 0.f;
                return same ? far : std::numeric_limits<float>::infinity();
            });
            if (!hit) return;
            float x = -uv->getX(v), y = -uv->getY(v);
            for (int k = 0; k < 3; ++k) {
                const auto there = index[static_cast<size_t>(3 * hit->triangleIndex + k)];
                x += hit->barycentric[k] * uv->getX(there), y += hit->barycentric[k] * uv->getY(there);
            }
            slid[static_cast<size_t>(i)] = {(along[v][0] * x + along[v][1] * y).length(), hit->triangleIndex};
        });
        std::vector<size_t> furthest(faces.size(), slid.size());
        bool more = false;
        for (size_t i = 0; i < slid.size(); ++i) {
            if (!(slid[i].first > most)) continue;
            auto& there = furthest[static_cast<size_t>(slid[i].second)];
            if (there == slid.size() || slid[i].first > slid[there].first) there = i;
        }
        for (const auto i : furthest)
            if (i < slid.size() && !keep[i]) keep[i] = 1, more = true;
        return more;
    };

    // The corners of a part's thinned triangles that are spoilt.
    const auto spoiltIn = [&](const Part& part, const std::vector<unsigned int>& thin, bool slivers) {
        std::vector<unsigned char> corners;
        for (size_t t = 0; t < thin.size(); t += 3) {
            if (!spoilt(part.vertices[thin[t]], part.vertices[thin[t + 1]], part.vertices[thin[t + 2]], slivers)) continue;
            corners.resize(part.vertices.size(), 0);
            corners[thin[t]] = corners[thin[t + 1]] = corners[thin[t + 2]] = 1;
        }
        return corners;
    };

    // Keeps what the hems of a part need to be within `hem` of what they were, going by what its thinned triangles have left of
    // them; false if that is nothing more. `mine`: which of its vertices those of the hems are, or ~0.
    const auto hold = [&](const std::vector<unsigned int>& mine, const std::vector<unsigned int>& thin, float hem, std::vector<unsigned char>& keep) {
        std::vector<unsigned char> used(keep.size(), 0);
        for (const auto i : thin) used[i] = 1;
        const auto any = [&](unsigned int place, const auto& of) {// of the part's vertices there
            return std::any_of(mine.begin() + hems.first[place], mine.begin() + hems.first[place + 1], [&](unsigned int i) { return i != ~0u && of(i); });
        };
        const auto left = [&](unsigned int place) { return any(place, [&](unsigned int i) { return used[i] != 0; }); };
        bool more = false;
        const auto take = [&](unsigned int place) {
            any(place, [&](unsigned int i) {
                more |= !keep[i], keep[i] = 1;
                return false;
            });
        };
        std::vector<float> away;
        std::vector<std::pair<size_t, size_t>> open;
        for (auto line : hems.lines) {
            // Of those between two of them the one that is furthest from the line from `a` to `b`, in whichever pose, and how
            // far that is; and the furthest that the part has.
            const auto furthest = [&](size_t from, size_t to, size_t a, size_t b) {
                away.assign(to - from, 0.f);
                for (const auto& pose : poses) {
                    const auto in = [&](size_t k) {
                        const size_t v = 3 * size_t{hems.vertices[hems.first[line[k]]]};
                        return Vector3{pose.at[v], pose.at[v + 1], pose.at[v + 2]};
                    };
                    const Vector3 start = in(a), along = in(b) - start;
                    const float size = along.lengthSq();
                    for (size_t i = from + 1; i < to; ++i) {
                        const Vector3 there = in(i) - start;
                        away[i - from] = std::max(away[i - from], (there - along * (size > 0.f ? std::clamp(there.dot(along) / size, 0.f, 1.f) : 0.f)).length());
                    }
                }
                size_t pick = from;
                for (size_t i = from + 1; i < to; ++i)
                    if (away[i - from] > away[pick - from] && any(line[i], [](unsigned int) { return true; })) pick = i;
                return std::pair{*std::ranges::max_element(away), pick};
            };
            const size_t last = line.size() - 1;
            const bool closed = line.front() == line.back();
            const auto begin = [&](size_t i) {
                line.pop_back();
                std::ranges::rotate(line, line.begin() + static_cast<std::ptrdiff_t>(i));
                line.push_back(line.front());
            };
            if (const auto some = static_cast<size_t>(std::ranges::find_if(line, left) - line.begin()); some <= last) {
                if (closed) begin(some);
            } else {// all of it is gone, and what lies about it may be: three that are kept make a triangle that stays
                if (closed) begin(furthest(0, last, 0, 0).second);
                const auto [most, far] = furthest(0, last, 0, closed ? 0 : last);
                if (most <= hem) continue;
                take(line[furthest(0, last, 0, far).second]);
            }
            for (size_t a = 0, b; a < last; a = b) {
                for (b = a + 1; b < last && !left(line[b]); ++b) {}
                open.assign(1, {a, b});
                while (!open.empty()) {
                    const auto [from, to] = open.back();
                    open.pop_back();
                    const auto [most, pick] = furthest(from, to, from, to);
                    if (most <= hem || pick == from) continue;
                    take(line[from]), take(line[pick]), take(line[to]);
                    open.emplace_back(from, pick), open.emplace_back(pick, to);
                }
            }
        }
        return more;
    };

    // The same until none is spoilt, with its hems within `hem`, or as they are if that is 0, and its texture within three times
    // `within`: to hold that as closely as the shape would take many more triangles, for what one hardly sees. `finer`: how often
    // it may turn to a finer one. What isn't of this step stays as it is.
    constexpr int often = 3;
    const std::function<std::vector<unsigned int>(std::span<const unsigned int>, float, float, int, size_t)> lean =
            [&](std::span<const unsigned int> of, float within, float hem, int finer, size_t step) {
                Part part(of);
                bool slivers = finer == often;
                std::vector<unsigned char> keep, near;
                std::vector<unsigned int> thin, mine;
                const auto shorten = [&] {
                    for (bool more = true; more;) {
                        thin = fewer(part, within, hem <= 0.f, keep);
                        more = !mine.empty() && hold(mine, thin, hem, keep);
                        if (texel > 0.f) more |= pin(part, thin, 3.f * within, keep);
                    }
                };
                const auto start = [&] {
                    keep.assign(part.vertices.size(), 0);
                    for (size_t i = 0; i < keep.size(); ++i) keep[i] = steps.of(part.vertices[i]) != step;
                    mine.assign(hem > 0.f ? hems.vertices.size() : 0, ~0u);
                    for (size_t i = 0; i < mine.size(); ++i) {
                        const auto at = std::ranges::lower_bound(part.vertices, hems.vertices[i]);
                        if (at != part.vertices.end() && *at == hems.vertices[i]) mine[i] = static_cast<unsigned int>(at - part.vertices.begin());
                    }
                    if (!mine.empty()) hold(mine, {}, hem, keep);
                    shorten();
                    near = spoiltIn(part, thin, slivers);
                };
                // Keeps what is round the spoilt ones, more of it each time; false once it takes `most` times the triangles.
                const auto mend = [&](float most) {
                    const auto light = static_cast<float>(thin.size());
                    for (int attempt = 0; !near.empty() && attempt < 12; ++attempt) {
                        for (int ring = 0; ring <= attempt; ++ring) {
                            const auto inner = near;
                            for (size_t t = 0; t < part.index.size(); t += 3) {
                                const auto i = part.index[t], j = part.index[t + 1], k = part.index[t + 2];
                                if (inner[i] || inner[j] || inner[k]) near[i] = near[j] = near[k] = 1;
                            }
                        }
                        for (size_t i = 0; i < keep.size(); ++i) keep[i] |= near[i];
                        shorten();
                        if (static_cast<float>(thin.size()) > most * light) return false;
                        near = spoiltIn(part, thin, slivers);
                    }
                    return true;
                };
                start();
                if (finer > 0 && !near.empty() && (bare || !mend(1.25f))) {
                    part = Part(lean(of, 0.25f * within, 0.25f * hem, finer - 1, step));
                    within *= 0.97f;// the two, each its own way, are 1 together
                    slivers = false;
                    start();
                    finer = 0;
                }
                if (finer == 0) mend(std::numeric_limits<float>::infinity());
                for (auto& i : thin) i = part.vertices[i];
                return thin;
            };

    // All steps in turn, each with the triangles that have some of it, as far off as it may be there so many times.
    const auto inSteps = [&](std::vector<unsigned int> of, float times, bool hemmed) {
        for (size_t step = 0; step < steps.count(); ++step) {
            std::vector<unsigned int> some, rest;
            for (size_t t = 0; t < of.size(); t += 3) {
                auto& to = steps.of(of[t]) == step || steps.of(of[t + 1]) == step || steps.of(of[t + 2]) == step ? some : rest;
                to.insert(to.end(), {of[t], of[t + 1], of[t + 2]});
            }
            if (some.empty()) continue;
            const float most = off / steps.most(step);
            of = lean(some, times * most, hemmed ? most : 0.f, often, step);
            of.insert(of.end(), rest.begin(), rest.end());
        }
        return of;
    };
    // A large mesh goes in pieces first, side by side. How far off the two are adds up as the sides of a right angle do, each its
    // own way: 0.8 and then 0.6 are 1 together.
    constexpr size_t piece = 3 * 12000;
    float left = 1.f;
    if (from.size() >= 3 * piece) {
        std::vector<std::vector<unsigned int>> parts((from.size() + piece - 1) / piece);
        ThreadPool::shared().parallelFor(0, static_cast<int>(parts.size()), [&](int i) {
            const auto begin = from.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(i) * piece);
            auto& part = parts[static_cast<size_t>(i)];
            part.assign(begin, begin + static_cast<std::ptrdiff_t>(std::min(piece, static_cast<size_t>(from.end() - begin))));
            part = inSteps(std::move(part), 0.8f, false);
        }, 1);
        from.clear();
        for (const auto& part : parts) from.insert(from.end(), part.begin(), part.end());
        left = 0.6f;
    }
    if (!keepRim) hems = Hems(at, from);// as they were: no piece has lost any of its edges
    return inSteps(std::move(from), left, !keepRim);
}

std::shared_ptr<BufferGeometry> threepp::thinGeometry(const BufferGeometry& geometry, float off, bool keepRim, std::span<const float> detail) {

    std::vector<std::pair<std::string, WeldedAttribute>> attributes;
    for (const auto& [name, attribute] : geometry.getAttributes()) attributes.emplace_back(name, WeldedAttribute(*attribute));
    const auto morphsBegin = attributes.size();
    for (const auto& [name, targets] : geometry.getMorphAttributes()) {
        for (const auto& target : targets) attributes.emplace_back(name, WeldedAttribute(*target));
    }
    if (!geometry.getAttribute<float>("position") || !geometry.groups.empty() ||
        std::ranges::any_of(attributes, [](const auto& a) { return !a.second.readable(); })) {

        THREEPP_LOG(kLog, Warn) << "thinGeometry: a geometry with groups, without a float 'position' or with an attribute of an unsupported type is left as it is";
        return geometry.clone();
    }

    auto index = thinnedIndex(geometry, off, keepRim, detail);
    std::vector<unsigned int> place(static_cast<size_t>(geometry.getAttribute<float>("position")->count()), ~0u);
    unsigned int kept = 0;
    for (auto& i : index) {
        if (place[i] == ~0u) {
            for (auto& [name, attribute] : attributes) attribute.keep(i);
            place[i] = kept++;
        }
        i = place[i];
    }

    auto result = BufferGeometry::create();
    for (size_t i = 0; i < attributes.size(); ++i) {
        const auto& [name, attribute] = attributes[i];
        if (i < morphsBegin) result->setAttribute(name, attribute.result());
        else
            result->getOrCreateMorphAttribute(name)->emplace_back(attribute.result());
    }
    result->morphTargetsRelative = geometry.morphTargetsRelative;
    result->setIndex(index);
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
