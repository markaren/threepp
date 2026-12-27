#include "MaterialParts.hpp"

#include <algorithm>
#include <map>

using namespace threepp;
using namespace threepp::vulkan;

namespace {

    // Frames the parts of a mesh that is no longer in the scene are kept.
    constexpr uint64_t kKeepFrames = 300;

    // `from`'s items at `verts`, packed. An item past the end reads as zero.
    template<class T>
    std::vector<T> gathered(const TypedBufferAttribute<T>& from, const std::vector<uint32_t>& verts) {
        const auto items = from.items();
        const T* const data = items.data;
        const size_t stride = items.stride;
        const auto size = static_cast<size_t>(from.itemSize());
        std::vector<T> out(verts.size() * size);
        for (size_t i = 0; i < verts.size(); ++i) {
            if (verts[i] < items.count) std::copy_n(data + verts[i] * stride, size, out.data() + i * size);
        }
        return out;
    }

    // f(typed attribute) for the scalar type `a` holds.
    template<class F>
    void visitTyped(const BufferAttribute& a, F&& f) {
        switch (a.type()) {
            case AttributeType::Float: f(static_cast<const TypedBufferAttribute<float>&>(a)); break;
            case AttributeType::UInt32: f(static_cast<const TypedBufferAttribute<unsigned int>&>(a)); break;
            case AttributeType::UInt16: f(static_cast<const TypedBufferAttribute<std::uint16_t>&>(a)); break;
            case AttributeType::Int16: f(static_cast<const TypedBufferAttribute<std::int16_t>&>(a)); break;
            case AttributeType::UInt8: f(static_cast<const TypedBufferAttribute<std::uint8_t>&>(a)); break;
            case AttributeType::Int8: f(static_cast<const TypedBufferAttribute<std::int8_t>&>(a)); break;
        }
    }

    std::shared_ptr<BufferAttribute> copyOf(const BufferAttribute& from, const std::vector<uint32_t>& verts) {
        std::shared_ptr<BufferAttribute> to;
        visitTyped(from, [&]<class T>(const TypedBufferAttribute<T>& a) {
            to = TypedBufferAttribute<T>::create(gathered(a, verts), a.itemSize(), a.normalized());
        });
        to->setUsage(from.getUsage());
        return to;
    }

    void copyInto(const BufferAttribute& from, const std::vector<uint32_t>& verts, BufferAttribute& to) {
        visitTyped(from, [&]<class T>(const TypedBufferAttribute<T>& a) {
            static_cast<TypedBufferAttribute<T>&>(to).array() = gathered(a, verts);
        });
        to.needsUpdate();
    }

    bool sameGroups(const std::vector<GeometryGroup>& a, const std::vector<GeometryGroup>& b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const GeometryGroup& x, const GeometryGroup& y) {
            return x.start == y.start && x.count == y.count && x.materialIndex == y.materialIndex;
        });
    }

    // The parts' own structure versions move with what is set on them. Their
    // mesh's must not: it is a parent they are attached to for the walks only,
    // and a version of it that moves in the middle of a walk costs the next
    // frame another one.
    struct Detached {
        Object3D& part;
        Object3D* parent;
        explicit Detached(Object3D& p): part(p), parent(p.parent) { part.parent = nullptr; }
        ~Detached() { part.parent = parent; }
    };

}// namespace

MaterialParts::~MaterialParts() {
    for (auto& [_, rec] : records_) drop(rec);
}

void MaterialParts::dropPart(Part& part) {
    if (!part.mesh) return;
    ownerOf_.erase(part.mesh->id);
    // The mesh may be gone, and ~Object3D detaches from the parent.
    part.mesh->parent = nullptr;
    part.mesh.reset();
}

void MaterialParts::drop(Record& rec) {
    for (Part& p : rec.parts) dropPart(p);
    rec.parts.clear();
    rec.list.clear();
}

const std::vector<Object3D*>* MaterialParts::find(const Object3D& mesh) const {
    if (records_.empty()) return nullptr;
    const auto it = records_.find(&mesh);
    // By address and id: another mesh may lie where a dead one did.
    return it != records_.end() && it->second.meshId == mesh.id ? &it->second.list : nullptr;
}

void MaterialParts::forget(const Mesh& mesh) {
    if (records_.empty()) return;
    const auto it = records_.find(&mesh);
    if (it == records_.end()) return;
    if (it->second.missingSince != 0u) --missing_;
    drop(it->second);
    records_.erase(it);
}

bool MaterialParts::sync(Mesh& mesh) {
    Record& rec = records_[&mesh];
    if (rec.meshId != mesh.id) {
        if (rec.missingSince != 0u) --missing_;
        drop(rec);
        rec = Record{};
        rec.meshId = mesh.id;
        rec.inst = dynamic_cast<InstancedMesh*>(&mesh);
        rec.skin = dynamic_cast<SkinnedMesh*>(&mesh);
    }

    const auto geometry = mesh.geometry();
    const auto& materials = mesh.materials();
    const auto* index = geometry ? geometry->getIndex() : nullptr;
    // A group's material that came or went changes which parts there are; one
    // swapped for another is set on its part (follow).
    bool stands = geometry && rec.geometryId == geometry->id && rec.geometry.lock() == geometry &&
                  rec.attributesVersion == geometry->attributesVersion() &&
                  rec.indexVersion == (index ? index->version : 0u) &&
                  rec.range.start == geometry->drawRange.start && rec.range.count == geometry->drawRange.count &&
                  sameGroups(rec.groups, geometry->groups);
    if (stands) {
        const size_t n = std::max(materials.size(), rec.materials.size());
        for (size_t i = 0; stands && i < n; ++i) {
            const bool had = i < rec.materials.size() && rec.materials[i] != nullptr;
            const bool has = i < materials.size() && materials[i] != nullptr;
            stands = had == has;
        }
    }
    if (!stands) build(mesh, rec, geometry);

    rec.materials.resize(materials.size());
    for (size_t i = 0; i < materials.size(); ++i) rec.materials[i] = materials[i].get();

    if (stands && !rec.parts.empty()) {
        // The attributes' contents. The list is the same for every part.
        const auto& first = rec.parts.front().attributes;
        for (size_t a = 0; a < first.size(); ++a) {
            const unsigned int v = first[a].from->version;
            if (v == rec.versions[a]) continue;
            rec.versions[a] = v;
            for (Part& p : rec.parts) copyInto(*p.attributes[a].from, p.verts, *p.attributes[a].to);
        }
    }
    for (Part& p : rec.parts) follow(mesh, rec, p);
    return !stands;
}

void MaterialParts::build(Mesh& mesh, Record& rec, const std::shared_ptr<BufferGeometry>& geometry) {
    // A part whose material index is still drawn stays the mesh it is, with
    // another geometry: its ids and its history hold.
    std::vector<Part> old = std::move(rec.parts);
    rec.parts.clear();
    rec.list.clear();
    rec.versions.clear();
    rec.geometry = geometry;
    rec.geometryId = geometry ? geometry->id : 0u;
    rec.attributesVersion = geometry ? geometry->attributesVersion() : 0u;
    rec.groups = geometry ? geometry->groups : std::vector<GeometryGroup>{};
    rec.range = geometry ? geometry->drawRange : DrawRange{};
    const auto* index = geometry ? geometry->getIndex() : nullptr;
    rec.indexVersion = index ? index->version : 0u;

    const auto& materials = mesh.materials();
    const auto* position = geometry ? geometry->getAttribute("position") : nullptr;
    if (position) {
        const auto vertexCount = static_cast<size_t>(std::max(position->count(), 0));
        const size_t drawn = index ? index->array().size() : vertexCount;
        // Corners by material index, whole triangles within the draw range, in
        // the order of the groups.
        std::map<unsigned int, std::vector<uint32_t>> corners;
        for (const GeometryGroup& g : geometry->groups) {
            if (g.materialIndex >= materials.size() || !materials[g.materialIndex]) continue;
            const int64_t start = std::max<int64_t>({g.start, geometry->drawRange.start, 0});
            const int64_t end = std::min<int64_t>({int64_t(g.start) + g.count,
                                                   int64_t(geometry->drawRange.start) + geometry->drawRange.count,
                                                   static_cast<int64_t>(drawn)});
            auto& out = corners[g.materialIndex];
            for (int64_t c = start; c + 3 <= end; c += 3) {
                uint32_t t[3];
                for (int k = 0; k < 3; ++k)
                    t[k] = index ? index->array()[static_cast<size_t>(c + k)] : static_cast<uint32_t>(c + k);
                if (std::max({t[0], t[1], t[2]}) >= vertexCount) continue;
                out.insert(out.end(), t, t + 3);
            }
        }
        // The vertices a part uses, numbered as it meets them: `at[v]` is
        // vertex v's number in part `in[v]`.
        std::vector<uint32_t> at(index ? vertexCount : 0u), in(index ? vertexCount : 0u, ~0u);
        for (auto& [materialIndex, list] : corners) {
            if (list.empty()) continue;
            Part p;
            p.materialIndex = materialIndex;
            auto part = BufferGeometry::create();
            if (index) {
                const auto n = static_cast<uint32_t>(rec.parts.size());
                std::vector<unsigned int> indices(list.size());
                for (size_t i = 0; i < list.size(); ++i) {
                    const uint32_t v = list[i];
                    if (in[v] != n) {
                        in[v] = n;
                        at[v] = static_cast<uint32_t>(p.verts.size());
                        p.verts.push_back(v);
                    }
                    indices[i] = at[v];
                }
                part->setIndex(std::move(indices));
            } else {
                p.verts = std::move(list);
            }
            part->name = geometry->name;
            part->morphTargetsRelative = geometry->morphTargetsRelative;
            for (const auto& [name, attribute] : geometry->getAttributes()) {
                if (!attribute) continue;
                auto to = copyOf(*attribute, p.verts);
                part->setAttribute(name, to);
                p.attributes.push_back({attribute.get(), std::move(to)});
            }
            for (const auto& [name, targets] : geometry->getMorphAttributes()) {
                for (const auto& attribute : targets) {
                    if (!attribute) continue;
                    auto to = copyOf(*attribute, p.verts);
                    part->getOrCreateMorphAttribute(name)->push_back(to);
                    p.attributes.push_back({attribute.get(), std::move(to)});
                }
            }
            if (rec.parts.empty())
                for (const Attribute& a : p.attributes) rec.versions.push_back(a.from->version);

            const auto& material = materials[materialIndex];
            const auto kept = std::find_if(old.begin(), old.end(),
                                           [&](const Part& o) { return o.mesh && o.materialIndex == materialIndex; });
            if (kept != old.end()) {
                p.mesh = std::move(kept->mesh);
                p.inst = kept->inst;
                p.skin = kept->skin;
                p.seenInstances = kept->seenInstances;
                p.seenMatrix = kept->seenMatrix;
                p.seenColor = kept->seenColor;
                p.seenFade = kept->seenFade;
                const Detached guard(*p.mesh);
                p.mesh->setGeometry(part);
            } else {
                if (rec.inst) {
                    auto inst = InstancedMesh::create(part, material, static_cast<size_t>(rec.inst->instanceMatrix()->count()));
                    p.inst = inst.get();
                    p.mesh = std::move(inst);
                } else if (rec.skin) {
                    auto skin = std::make_shared<SkinnedMesh>(part, material);
                    p.skin = skin.get();
                    p.mesh = std::move(skin);
                } else {
                    p.mesh = Mesh::create(part, material);
                }
                p.mesh->name = mesh.name;
                p.mesh->userData = mesh.userData;
                p.mesh->parent = &mesh;
                ownerOf_[p.mesh->id] = mesh.id;
            }
            rec.list.push_back(p.mesh.get());
            rec.parts.push_back(std::move(p));
        }
    }
    for (Part& p : old) dropPart(p);
}

void MaterialParts::follow(Mesh& mesh, Record& rec, Part& part) {
    Mesh& to = *part.mesh;
    const Detached guard(to);
    if (const auto& material = mesh.materials()[part.materialIndex]; to.material() != material) to.setMaterial(material);
    // The mesh's own handle, so that whatever moves the mesh moves the part.
    to.matrixWorld = mesh.matrixWorld;
    to.layers = mesh.layers;
    to.resident = mesh.resident;
    to.castShadow = mesh.castShadow;
    to.receiveShadow = mesh.receiveShadow;
    to.frustumCulled = mesh.frustumCulled;
    to.renderOrder = mesh.renderOrder;
    to.setFade(mesh.fade(), mesh.fadeComplement());
    if (const auto& influences = mesh.morphTargetInfluences(); !influences.empty() || !to.morphTargetInfluences().empty())
        to.morphTargetInfluences() = influences;
    if (part.skin) {
        part.skin->skeleton = rec.skin->skeleton;
        part.skin->bindMode = rec.skin->bindMode;
        part.skin->bindMatrix.copy(rec.skin->bindMatrix);
        part.skin->bindMatrixInverse.copy(rec.skin->bindMatrixInverse);
    }
    if (part.inst) followInstances(*rec.inst, part);
}

void MaterialParts::followInstances(const InstancedMesh& from, Part& part) {
    InstancedMesh& to = *part.inst;
    to.setCount(from.count());
    to.sway = from.sway;

    const auto rowsOf = [](const FloatBufferAttribute& a) { return static_cast<uint32_t>(a.count()); };
    const auto* matrix = from.instanceMatrix();
    if (!part.seenInstances || matrix->version != part.seenMatrix) {
        // The rows the mesh says it wrote, moved or placed as it says, else all.
        InstancedMesh::RowEdits e;
        const float* data = matrix->array().data();
        if (part.seenInstances && from.matrixRowsSince(part.seenMatrix, e)) {
            if (e.lo < e.hi) to.setMatrices(e.lo, e.hi - e.lo, data + size_t(e.lo) * 16u, true);
            if (e.movedLo < e.movedHi) to.markMatrixRows(e.movedLo, e.movedHi - e.movedLo);
        } else {
            to.instanceMatrix()->array() = matrix->array();
            to.instanceMatrix()->needsUpdate();
        }
        part.seenMatrix = matrix->version;
    }
    if (const auto* color = from.instanceColor(); color && (!to.instanceColor() || color->version != part.seenColor)) {
        to.setColors(0, rowsOf(*color), color->array().data());
        part.seenColor = color->version;
    }
    if (const auto* fade = from.instanceFade(); fade && (!to.instanceFade() || fade->version != part.seenFade)) {
        InstancedMesh::RowEdits e;
        if (!to.instanceFade() || !from.fadeRowsSince(part.seenFade, e)) {
            e.lo = 0u;
            e.hi = rowsOf(*fade);
        }
        if (e.lo < e.hi) {
            const size_t n = e.hi - e.lo;
            std::vector<float> fades(n);
            const std::unique_ptr<bool[]> complement(new bool[n]);
            for (size_t i = 0; i < n; ++i) {
                fades[i] = from.getFadeAt(e.lo + i);
                complement[i] = from.getFadeComplementAt(e.lo + i);
            }
            to.setFades(e.lo, n, fades.data(), complement.get());
        }
        part.seenFade = fade->version;
    }
    part.seenInstances = true;
}

void MaterialParts::retain(const std::unordered_set<const Object3D*>& present, uint64_t frame) {
    missing_ = 0;
    for (auto& [mesh, rec] : records_) {
        if (present.count(mesh) != 0u) {
            rec.missingSince = 0u;
        } else {
            if (rec.missingSince == 0u) rec.missingSince = std::max<uint64_t>(frame, 1u);
            ++missing_;
        }
    }
}

void MaterialParts::sweep(uint64_t frame) {
    if (missing_ == 0u || frame < sweptAt_ + kKeepFrames) return;
    sweptAt_ = frame;
    for (auto it = records_.begin(); it != records_.end();) {
        Record& rec = it->second;
        if (rec.missingSince == 0u || (frame < rec.missingSince + kKeepFrames && !rec.geometry.expired())) {
            ++it;
            continue;
        }
        drop(rec);
        --missing_;
        it = records_.erase(it);
    }
}
