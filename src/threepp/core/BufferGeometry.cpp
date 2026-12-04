
#include "threepp/core/BufferGeometry.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Matrix4.hpp"

#include <cmath>
#include <iostream>
#include <utility>

#include "threepp/utils/Log.hpp"
using namespace threepp;

namespace {
    constinit log::Category kLog{"core.geometry"};
}

namespace {

    // The attribute's elements in index order, in the attribute's own scalar
    // type: a narrow attribute stays narrow, and `normalized` goes with it.
    template<class T>
    std::unique_ptr<BufferAttribute> convertTyped(TypedBufferAttribute<T>& attribute, const std::vector<unsigned int>& indices) {

        const auto& array = attribute.array();
        const auto itemSize = attribute.itemSize();
        const auto normalized = attribute.normalized();

        auto array2 = std::vector<T>(indices.size() * itemSize);

        unsigned index = 0, index2 = 0;

        for (unsigned i = 0, l = indices.size(); i < l; i++) {

            index = indices[i] * itemSize;

            for (auto j = 0; j < itemSize; j++) {

                array2[index2++] = array[index++];
            }
        }

        return TypedBufferAttribute<T>::create(std::move(array2), itemSize, normalized);
    }

    std::unique_ptr<BufferAttribute> convertBufferAttribute(BufferAttribute& _attribute, const std::vector<unsigned int>& indices) {

        if (auto attribute = _attribute.typed<float>()) return convertTyped(*attribute, indices);
        if (auto attribute = _attribute.typed<unsigned int>()) return convertTyped(*attribute, indices);
        if (auto attribute = _attribute.typed<std::uint16_t>()) return convertTyped(*attribute, indices);
        if (auto attribute = _attribute.typed<std::int16_t>()) return convertTyped(*attribute, indices);
        if (auto attribute = _attribute.typed<std::uint8_t>()) return convertTyped(*attribute, indices);
        if (auto attribute = _attribute.typed<std::int8_t>()) return convertTyped(*attribute, indices);

        throw std::runtime_error("Unsupported operation");
    }

    // The attribute `name` as a float attribute a transform can run on. A narrow
    // one (normal and tangent after compressAttributes) holds raw integers, so
    // transforming it in place would store a unit vector back as 0 and 1; it is
    // widened to float, and the float copy takes its place in the geometry.
    TypedBufferAttribute<float>* transformable(BufferGeometry& geometry, const std::string& name) {

        auto* attribute = geometry.getAttribute(name);

        if (auto* typed = attribute->typed<float>()) return typed;

        const FloatAttributeView view(attribute);
        auto widened = FloatBufferAttribute::create(std::vector<float>(view.data(), view.data() + view.size()), attribute->itemSize());
        widened->setUsage(attribute->getUsage());

        auto* result = widened.get();
        geometry.setAttribute(name, std::move(widened));

        return result;
    }

    // An attribute's items as a packed run of at least `minItemSize` floats
    // each (see TypedBufferAttribute::packedData), or null: the loops below
    // index it directly and fall back to the accessors on null.
    const float* packedFloats(const FloatBufferAttribute& attribute, int minItemSize = 3) {

        return attribute.itemSize() >= minItemSize ? attribute.packedData() : nullptr;
    }

    float* packedFloats(FloatBufferAttribute& attribute, int minItemSize = 3) {

        return attribute.itemSize() >= minItemSize ? attribute.packedData() : nullptr;
    }

    // Marked inline: RelWithDebInfo builds with /Ob1, which inlines nothing else.
    inline void loadXYZ(const float* base, size_t stride, size_t item, Vector3& v) {

        const float* p = base + item * stride;
        v.set(p[0], p[1], p[2]);
    }

    inline void storeXYZ(float* base, size_t stride, size_t item, const Vector3& v) {

        float* p = base + item * stride;
        p[0] = v.x;
        p[1] = v.y;
        p[2] = v.z;
    }

    // The box around `position` and the geometry's position morph targets:
    // what computeBoundingBox stores, and where computeBoundingSphere centres
    // its sphere.
    void boxOfPositions(BufferGeometry& geometry, const FloatBufferAttribute& position, Box3& box) {

        position.setFromBufferAttribute(box);

        if (const auto morphs = geometry.getMorphAttribute("position")) {

            Box3 morphBox;
            Vector3 v;

            for (const auto& morph : *morphs) {

                morph->typed<float>()->setFromBufferAttribute(morphBox);

                if (geometry.morphTargetsRelative) {

                    v.addVectors(box.min(), morphBox.min());
                    box.expandByPoint(v);

                    v.addVectors(box.max(), morphBox.max());
                    box.expandByPoint(v);

                } else {

                    box.expandByPoint(morphBox.min());
                    box.expandByPoint(morphBox.max());
                }
            }
        }
    }

    // The largest squared distance from `center` to a point of `points`, or
    // `maxSq` if that is larger. With `offsets`, each point is first moved by
    // the same-index point of it (a relative morph target holds displacements
    // from the base positions).
    float farthestSq(const Vector3& center, const FloatBufferAttribute& points,
                     const FloatBufferAttribute* offsets, float maxSq) {

        Vector3 v, o;
        const auto n = static_cast<unsigned>(points.count());

        const float* p = packedFloats(points);
        const float* q = offsets && offsets->count() >= points.count() ? packedFloats(*offsets) : nullptr;

        if (p && (!offsets || q)) {

            const size_t ps = points.itemSize();
            const size_t qs = offsets ? offsets->itemSize() : 0;

            for (unsigned i = 0; i < n; i++) {

                loadXYZ(p, ps, i, v);

                if (q) {

                    loadXYZ(q, qs, i, o);
                    v.add(o);
                }

                maxSq = std::max(maxSq, center.distanceToSquared(v));
            }

            return maxSq;
        }

        for (unsigned i = 0; i < n; i++) {

            points.setFromBufferAttribute(v, i);

            if (offsets) {

                offsets->setFromBufferAttribute(o, i);
                v.add(o);
            }

            maxSq = std::max(maxSq, center.distanceToSquared(v));
        }

        return maxSq;
    }

    // Centres geometry.boundingSphere (which must exist) on `box`, the box
    // around the positions and their morph targets, and gives it the
    // smallest radius that holds every point: sqrt(3) smaller than the box's
    // own sphere in the best case.
    void sphereAround(BufferGeometry& geometry, const FloatBufferAttribute& position, const Box3& box) {

        auto& sphere = *geometry.boundingSphere;

        box.getCenter(sphere.center);

        float maxRadiusSq = farthestSq(sphere.center, position, nullptr, 0);

        if (const auto morphs = geometry.getMorphAttribute("position")) {

            for (const auto& morph : *morphs) {

                maxRadiusSq = farthestSq(sphere.center, *morph->typed<float>(),
                                         geometry.morphTargetsRelative ? &position : nullptr, maxRadiusSq);
            }
        }

        sphere.radius = std::sqrt(maxRadiusSq);

        if (std::isnan(sphere.radius)) {

            THREEPP_LOG(kLog, Warn) << "computeBoundingSphere: the radius is NaN; the 'position' attribute of geometry '" << geometry.name
                                    << "' probably holds NaN values";
        }
    }

}// namespace

BufferGeometry::BufferGeometry()
    : uuid(math::generateUUID()) {}

const std::string& BufferGeometry::type() const {

    static const std::string typeName = "BufferGeometry";
    return typeName;
}

bool BufferGeometry::hasIndex() const {

    return index_ != nullptr;
}

IntBufferAttribute* BufferGeometry::getIndex() {

    if (!index_) return nullptr;

    return this->index_.get();
}

const IntBufferAttribute* BufferGeometry::getIndex() const {

    if (!index_) return nullptr;

    return this->index_.get();
}

BufferAttribute* BufferGeometry::getAttribute(const std::string& name) {

    const auto it = attributes_.find(name);

    return it == attributes_.end() ? nullptr : it->second.get();
}

const BufferAttribute* BufferGeometry::getAttribute(const std::string& name) const {

    const auto it = attributes_.find(name);

    return it == attributes_.end() ? nullptr : it->second.get();
}

std::vector<std::shared_ptr<BufferAttribute>>* BufferGeometry::getMorphAttribute(const std::string& name) {

    const auto it = morphAttributes_.find(name);

    return it == morphAttributes_.end() ? nullptr : &it->second;
}

std::vector<std::shared_ptr<BufferAttribute>>* BufferGeometry::getOrCreateMorphAttribute(const std::string& name) {

    ++attributesVersion_;// callers typically add morph targets through this
    return &morphAttributes_[name];
}

const std::unordered_map<std::string, std::shared_ptr<BufferAttribute>>& BufferGeometry::getAttributes() const {

    return attributes_;
}

const std::unordered_map<std::string, std::vector<std::shared_ptr<BufferAttribute>>>& BufferGeometry::getMorphAttributes() const {

    return morphAttributes_;
}

void BufferGeometry::setAttribute(const std::string& name, std::shared_ptr<BufferAttribute> attribute) {

    attributes_[name] = std::move(attribute);
    ++attributesVersion_;
}

void BufferGeometry::deleteAttribute(const std::string& name) {

    if (attributes_.count(name)) {

        attributes_.erase(name);
        ++attributesVersion_;
    }
}

bool BufferGeometry::hasAttribute(const std::string& name) const {

    return attributes_.contains(name);
}

void BufferGeometry::addGroup(int start, int count, unsigned int materialIndex) {

    groups.emplace_back(GeometryGroup{start, count, materialIndex});
}

void BufferGeometry::clearGroups() {

    groups.clear();
}

BufferGeometry& BufferGeometry::setDrawRange(int start, int count) {

    this->drawRange.start = start;
    this->drawRange.count = count;

    return *this;
}

BufferGeometry& BufferGeometry::applyMatrix4(const Matrix4& matrix) {

    if (hasAttribute("position")) {

        auto position = transformable(*this, "position");

        position->applyMatrix4(matrix);

        position->needsUpdate();
    }


    if (hasAttribute("normal")) {

        auto normal = transformable(*this, "normal");

        auto normalMatrix = Matrix3().getNormalMatrix(matrix);

        normal->applyNormalMatrix(normalMatrix);

        normal->needsUpdate();
    }


    if (hasAttribute("tangent")) {

        auto tangent = transformable(*this, "tangent");

        tangent->transformDirection(matrix);

        tangent->needsUpdate();
    }

    // Unconditionally, where three.js recomputes only what was already
    // computed. The old test here was INVERTED — compute only when absent —
    // which left every cached box exactly where the geometry used to be:
    // center() computes the box to find the offset, translates, and handed
    // out an outline (and a raycast gate) sitting beside the vertices.
    // The sphere is centred on that same box, so the box is built once.
    this->computeBoundingBox();

    if (!this->boundingSphere) this->boundingSphere = Sphere();

    if (const auto position = this->getAttribute<float>("position")) {

        sphereAround(*this, *position, *this->boundingBox);
    }

    return *this;
}

BufferGeometry& BufferGeometry::applyQuaternion(const Quaternion& q) {

    Matrix4 _m1{};
    _m1.makeRotationFromQuaternion(q);

    this->applyMatrix4(_m1);

    return *this;
}

BufferGeometry& BufferGeometry::rotateX(float angle) {

    // rotate geometry around world x-axis

    Matrix4 _m1{};
    _m1.makeRotationX(angle);

    this->applyMatrix4(_m1);

    return *this;
}

BufferGeometry& BufferGeometry::rotateY(float angle) {

    // rotate geometry around world y-axis

    Matrix4 _m1{};
    _m1.makeRotationY(angle);

    this->applyMatrix4(_m1);

    return *this;
}

BufferGeometry& BufferGeometry::rotateZ(float angle) {

    // rotate geometry around world z-axis

    Matrix4 _m1{};
    _m1.makeRotationZ(angle);

    this->applyMatrix4(_m1);

    return *this;
}

BufferGeometry& BufferGeometry::translate(float x, float y, float z) {

    // translate geometry

    Matrix4 _m1{};
    _m1.makeTranslation(x, y, z);

    this->applyMatrix4(_m1);

    return *this;
}

BufferGeometry& BufferGeometry::scale(float x, float y, float z) {

    // scale geometry

    Matrix4 _m1{};
    _m1.makeScale(x, y, z);

    this->applyMatrix4(_m1);

    return *this;
}

BufferGeometry& BufferGeometry::center() {

    this->computeBoundingBox();

    Vector3 _offset{};
    this->boundingBox->getCenter(_offset);
    _offset.negate();

    this->translate(_offset.x, _offset.y, _offset.z);

    return *this;
}

BufferGeometry& BufferGeometry::setFromPoints(const std::vector<Vector2>& points) {

    std::vector<float> position(points.size() * 3);

    for (unsigned i = 0, j = 0, l = points.size(); i < l; i++) {

        const auto& point = points[i];
        position[j++] = point.x;
        position[j++] = point.y;
        position[j++] = 0;
    }

    this->setAttribute("position", FloatBufferAttribute::create(position, 3));

    return *this;
}

BufferGeometry& BufferGeometry::setFromPoints(const std::vector<Vector3>& points) {

    std::vector<float> position(points.size() * 3);

    for (unsigned i = 0, j = 0, l = points.size(); i < l; i++) {

        const auto& point = points[i];
        position[j++] = point.x;
        position[j++] = point.y;
        position[j++] = point.z;
    }

    this->setAttribute("position", FloatBufferAttribute::create(position, 3));

    return *this;
}

void BufferGeometry::computeBoundingBox() {

    if (!this->boundingBox) {

        this->boundingBox = Box3();
    }

    if (const auto position = this->getAttribute<float>("position")) {

        boxOfPositions(*this, *position, *this->boundingBox);

    } else {

        this->boundingBox->makeEmpty();
    }

    if (this->boundingBox->min().isNan()) {

        THREEPP_LOG(kLog, Warn) << "computeBoundingBox: the box is NaN; the 'position' attribute of geometry '" << this->name
                                << "' probably holds NaN values";
    }
}

void BufferGeometry::computeBoundingSphere() {

    if (!this->boundingSphere) {

        this->boundingSphere = Sphere();
    }

    if (const auto position = this->getAttribute<float>("position")) {

        Box3 box;
        boxOfPositions(*this, *position, box);

        sphereAround(*this, *position, box);
    }
}

void BufferGeometry::normalizeNormals() {

    auto normals = getAttribute<float>("normal");

    if (!normals) return;

    Vector3 _vector{};

    if (float* n = packedFloats(*normals)) {

        const size_t stride = normals->itemSize();

        for (size_t i = 0, il = normals->count(); i < il; i++) {

            loadXYZ(n, stride, i, _vector);
            _vector.normalize();
            storeXYZ(n, stride, i, _vector);
        }

        return;
    }

    for (int i = 0, il = normals->count(); i < il; i++) {

        normals->setFromBufferAttribute(_vector, i);

        _vector.normalize();

        normals->setXYZ(i, _vector.x, _vector.y, _vector.z);
    }
}

void BufferGeometry::copy(const BufferGeometry& source) {
    // reset

    this->index_ = nullptr;
    this->attributes_.clear();
    this->morphAttributes_.clear();
    ++this->attributesVersion_;// the whole set is replaced, even when the source has nothing to put back
    this->groups.clear();
    this->boundingBox = std::nullopt;
    this->boundingSphere = std::nullopt;

    // name

    this->name = source.name;

    // index

    auto& index = source.index_;

    if (index) {

        this->index_ = index->clone();
    }

    // attributes

    auto& attributes = source.attributes_;

    for (const auto& [name, attribute] : attributes) {

        // cloneUntyped() dispatches on the attribute's own scalar type, so this
        // copies narrow (uint8/int8/uint16/int16) attributes without widening
        // them — and without needing a branch per supported type.
        this->setAttribute(name, attribute->cloneUntyped());
    }

    // morph attributes

    for (const auto& [name, morphAttribute] : source.morphAttributes_) {

        auto& morphs = this->morphAttributes_[name];

        for (const auto& attribute : morphAttribute) {

            morphs.emplace_back(attribute->cloneUntyped());
        }
    }

    this->morphTargetsRelative = source.morphTargetsRelative;

    // groups

    for (auto& group : source.groups) {

        this->addGroup(group.start, group.count, group.materialIndex);
    }

    // bounding box

    auto& boundingBox = source.boundingBox;

    if (boundingBox) {

        this->boundingBox = boundingBox;
    }

    // bounding sphere

    auto& boundingSphere = source.boundingSphere;

    if (boundingSphere) {

        this->boundingSphere = boundingSphere;
    }

    // draw range

    this->drawRange.start = source.drawRange.start;
    this->drawRange.count = source.drawRange.count;
}

std::shared_ptr<BufferGeometry> BufferGeometry::toNonIndexed() const {

    if (!this->hasIndex()) {

        THREEPP_LOG(kLog, Warn) << "toNonIndexed: the geometry is already non-indexed; it returns null";
        return nullptr;
    }

    auto geometry2 = BufferGeometry::create();

    const auto& indices = this->index_->array();
    const auto& attributes = this->attributes_;

    // attributes

    for (const auto& [name, attribute] : attributes) {

        auto newAttribute = convertBufferAttribute(*attribute, indices);

        geometry2->setAttribute(name, std::move(newAttribute));
    }

    // morph attributes

    for (auto& [name, attr] : morphAttributes_) {

        std::vector<std::shared_ptr<BufferAttribute>> morphArray;
        auto& morphAttribute = morphAttributes_.at(name);// morphAttribute: array of Float32BufferAttributes

        for (const auto& attribute : morphAttribute) {

            auto newAttribute = convertBufferAttribute(*attribute, indices);

            morphArray.emplace_back(std::move(newAttribute));
        }

        geometry2->morphAttributes_[name] = morphArray;
    }

    geometry2->morphTargetsRelative = this->morphTargetsRelative;

    // groups

    const auto& groups = this->groups;

    for (unsigned i = 0, l = groups.size(); i < l; i++) {

        const auto group = groups[i];
        geometry2->addGroup(group.start, group.count, group.materialIndex);
    }

    return geometry2;
}


void BufferGeometry::computeVertexNormals() {

    auto index = getIndex();

    const auto positionAttribute = this->getAttribute<float>("position");

    if (positionAttribute) {

        auto normalAttribute = this->getAttribute<float>("normal");

        if (!normalAttribute) {

            this->setAttribute("normal", FloatBufferAttribute::create(std::vector<float>(positionAttribute->count() * 3), 3));
            normalAttribute = this->getAttribute<float>("normal");

        } else {

            // reset existing normals to zero

            if (float* n = packedFloats(*normalAttribute)) {

                const Vector3 zero;
                const size_t stride = normalAttribute->itemSize();

                for (size_t i = 0, il = normalAttribute->count(); i < il; i++) {

                    storeXYZ(n, stride, i, zero);
                }

            } else {

                for (unsigned i = 0, il = normalAttribute->count(); i < il; i++) {

                    normalAttribute->setXYZ(i, 0, 0, 0);
                }
            }
        }

        Vector3 pA, pB, pC;
        Vector3 nA, nB, nC;
        Vector3 cb, ab;

        // Direct loops over the arrays when all of them are packed; the
        // accessor loops further down do the same arithmetic otherwise.
        const float* P = packedFloats(*positionAttribute);
        float* N = packedFloats(*normalAttribute);
        const unsigned int* I = index && index->itemSize() == 1 ? index->packedData() : nullptr;

        if (P && N && (!index || I)) {

            const size_t ps = positionAttribute->itemSize();
            const size_t ns = normalAttribute->itemSize();

            if (index) {

                for (unsigned i = 0, il = index->count() - index->count() % 3; i < il; i += 3) {

                    const auto vA = I[i + 0];
                    const auto vB = I[i + 1];
                    const auto vC = I[i + 2];

                    loadXYZ(P, ps, vA, pA);
                    loadXYZ(P, ps, vB, pB);
                    loadXYZ(P, ps, vC, pC);

                    cb.subVectors(pC, pB);
                    ab.subVectors(pA, pB);
                    cb.cross(ab);

                    // All three read before any is written, as below: a
                    // triangle that repeats a vertex adds to it once.
                    loadXYZ(N, ns, vA, nA);
                    loadXYZ(N, ns, vB, nB);
                    loadXYZ(N, ns, vC, nC);

                    nA.add(cb);
                    nB.add(cb);
                    nC.add(cb);

                    storeXYZ(N, ns, vA, nA);
                    storeXYZ(N, ns, vB, nB);
                    storeXYZ(N, ns, vC, nC);
                }

            } else {

                for (unsigned i = 0, il = positionAttribute->count() - positionAttribute->count() % 3; i < il; i += 3) {

                    loadXYZ(P, ps, i + 0, pA);
                    loadXYZ(P, ps, i + 1, pB);
                    loadXYZ(P, ps, i + 2, pC);

                    cb.subVectors(pC, pB);
                    ab.subVectors(pA, pB);
                    cb.cross(ab);

                    storeXYZ(N, ns, i + 0, cb);
                    storeXYZ(N, ns, i + 1, cb);
                    storeXYZ(N, ns, i + 2, cb);
                }
            }

        } else if (index) {

            // Whole triangles only, as in the non-indexed branch below: an
            // index count that is not a multiple of 3 would read one or two
            // entries past the end of the index.
            for (unsigned i = 0, il = index->count() - index->count() % 3; i < il; i += 3) {

                auto vA = index->getX(i + 0);
                auto vB = index->getX(i + 1);
                auto vC = index->getX(i + 2);

                positionAttribute->setFromBufferAttribute(pA, vA);
                positionAttribute->setFromBufferAttribute(pB, vB);
                positionAttribute->setFromBufferAttribute(pC, vC);

                cb.subVectors(pC, pB);
                ab.subVectors(pA, pB);
                cb.cross(ab);

                normalAttribute->setFromBufferAttribute(nA, vA);
                normalAttribute->setFromBufferAttribute(nB, vB);
                normalAttribute->setFromBufferAttribute(nC, vC);

                nA.add(cb);
                nB.add(cb);
                nC.add(cb);

                normalAttribute->setXYZ(vA, nA.x, nA.y, nA.z);
                normalAttribute->setXYZ(vB, nB.x, nB.y, nB.z);
                normalAttribute->setXYZ(vC, nC.x, nC.y, nC.z);
            }

        } else {

            // non-indexed elements (unconnected triangle soup)
            // il is rounded down to a multiple of 3 — a trailing partial
            // triangle (e.g. a non-triangle-mode glTF primitive misread as
            // a triangle list) would otherwise read 1-2 vertices past the
            // end of positionAttribute.

            for (unsigned i = 0, il = positionAttribute->count() - positionAttribute->count() % 3; i < il; i += 3) {

                positionAttribute->setFromBufferAttribute(pA, i + 0);
                positionAttribute->setFromBufferAttribute(pB, i + 1);
                positionAttribute->setFromBufferAttribute(pC, i + 2);

                cb.subVectors(pC, pB);
                ab.subVectors(pA, pB);
                cb.cross(ab);

                normalAttribute->setXYZ(i + 0, cb.x, cb.y, cb.z);
                normalAttribute->setXYZ(i + 1, cb.x, cb.y, cb.z);
                normalAttribute->setXYZ(i + 2, cb.x, cb.y, cb.z);
            }
        }

        this->normalizeNormals();

        normalAttribute->needsUpdate();
    }
}

std::shared_ptr<BufferGeometry> BufferGeometry::clone() const {
    auto g = std::make_shared<BufferGeometry>();
    g->copy(*this);

    return g;
}

void BufferGeometry::dispose() {

    // Every call, as in three.js and Texture::dispose; see Material::dispose.
    // GLGeometries' teardown disposes every geometry it knows.
    this->dispatchEvent("dispose", this);
}

BufferGeometry::~BufferGeometry() {
    dispose();
}

std::shared_ptr<BufferGeometry> BufferGeometry::create() {

    return std::make_shared<BufferGeometry>();
}
