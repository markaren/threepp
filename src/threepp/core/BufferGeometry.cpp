
#include "threepp/core/BufferGeometry.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Matrix4.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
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

        const auto items = attribute.items();// an interleaved attribute's array holds its neighbours too
        const auto itemSize = static_cast<size_t>(attribute.itemSize());

        auto array2 = std::vector<T>(indices.size() * itemSize);

        for (size_t i = 0, l = indices.size(); i < l; i++) {

            std::copy_n(items.data + indices[i] * items.stride, itemSize, array2.data() + i * itemSize);
        }

        return TypedBufferAttribute<T>::create(std::move(array2), attribute.itemSize(), attribute.normalized());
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

    // A narrow attribute's values as floats.
    std::unique_ptr<FloatBufferAttribute> widen(const BufferAttribute& attribute) {

        const FloatAttributeView view(&attribute);

        return FloatBufferAttribute::create(std::vector<float>(view.data(), view.data() + view.size()), attribute.itemSize());
    }

    // `attribute` itself if it is float, else a widened copy kept in `widened`.
    const FloatBufferAttribute& asFloat(BufferAttribute& attribute, std::unique_ptr<FloatBufferAttribute>& widened) {

        if (const auto* typed = attribute.typed<float>()) return *typed;

        widened = widen(attribute);

        return *widened;
    }

    // The attribute `name` as a float attribute a transform can run on. A narrow
    // one (normal and tangent after compressAttributes) holds raw integers, so
    // transforming it in place would store a unit vector back as 0 and 1; it is
    // widened to float, and the float copy takes its place in the geometry.
    TypedBufferAttribute<float>* transformable(BufferGeometry& geometry, const std::string& name) {

        auto* attribute = geometry.getAttribute(name);

        if (auto* typed = attribute->typed<float>()) return typed;

        auto widened = widen(*attribute);
        widened->setUsage(attribute->getUsage());

        auto* result = widened.get();
        geometry.setAttribute(name, std::move(widened));

        return result;
    }

    // An item's first three components (see TypedBufferAttribute::items).
    void loadXYZ(const float* item, Vector3& v) {

        v.set(item[0], item[1], item[2]);
    }

    void storeXYZ(float* item, const Vector3& v) {

        item[0] = v.x;
        item[1] = v.y;
        item[2] = v.z;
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

                std::unique_ptr<FloatBufferAttribute> widened;
                asFloat(*morph, widened).setFromBufferAttribute(morphBox);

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

        if (points.itemSize() < 3 || (offsets && offsets->itemSize() < 3)) return maxSq;

        const auto p = points.items();
        const auto q = offsets ? offsets->items() : AttributeItems<const float>{};
        const float* const pd = p.data;
        const float* const qd = q.data;
        const size_t ps = p.stride;
        const size_t qs = q.stride;
        const size_t n = offsets ? std::min(p.count, q.count) : p.count;

        Vector3 v, o;
        for (size_t i = 0; i < n; i++) {

            loadXYZ(pd + i * ps, v);

            if (qd) {

                loadXYZ(qd + i * qs, o);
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

                std::unique_ptr<FloatBufferAttribute> widened;
                maxRadiusSq = farthestSq(sphere.center, asFloat(*morph, widened),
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
    // start + count is summed as int: the largest int is a usual "to the end"
    this->drawRange.count = std::min(count, std::numeric_limits<int>::max() - std::max(start, 0));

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

    if (!normals || normals->itemSize() < 3) return;

    const auto items = normals->items();
    float* const data = items.data;
    const size_t stride = items.stride;

    Vector3 _vector{};
    for (size_t i = 0, n = items.count; i < n; i++) {

        float* item = data + i * stride;

        loadXYZ(item, _vector);
        _vector.normalize();
        storeXYZ(item, _vector);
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

        // A geometry rebuilt with more vertices still has the normals of the
        // old ones, too few to write to.
        if (!normalAttribute || normalAttribute->count() < positionAttribute->count()) {

            this->setAttribute("normal", FloatBufferAttribute::create(std::vector<float>(positionAttribute->count() * 3), 3));
            normalAttribute = this->getAttribute<float>("normal");

        } else if (normalAttribute->itemSize() >= 3) {

            // reset existing normals to zero

            const auto normals = normalAttribute->items();
            float* const data = normals.data;
            const size_t stride = normals.stride;
            const Vector3 zero;

            for (size_t i = 0, n = normals.count; i < n; i++) {

                storeXYZ(data + i * stride, zero);
            }
        }

        // Positions and normals both need x, y and z.
        if (positionAttribute->itemSize() < 3 || normalAttribute->itemSize() < 3) return;

        const auto positions = positionAttribute->items();
        const auto normals = normalAttribute->items();
        const float* const P = positions.data;
        float* const N = normals.data;
        const size_t ps = positions.stride;
        const size_t ns = normals.stride;

        Vector3 pA, pB, pC;
        Vector3 nA, nB, nC;
        Vector3 cb, ab;

        // indexed elements

        if (index) {

            // Whole triangles only, as in the non-indexed branch below: an
            // index count that is not a multiple of 3 would read one or two
            // entries past the end of the index.
            const auto indices = index->items();
            const unsigned int* const I = indices.data;
            const size_t is = indices.stride;

            for (size_t i = 0, il = indices.count - indices.count % 3; i < il; i += 3) {

                const size_t vA = I[(i + 0) * is];
                const size_t vB = I[(i + 1) * is];
                const size_t vC = I[(i + 2) * is];

                loadXYZ(P + vA * ps, pA);
                loadXYZ(P + vB * ps, pB);
                loadXYZ(P + vC * ps, pC);

                cb.subVectors(pC, pB);
                ab.subVectors(pA, pB);
                cb.cross(ab);

                // All three read before any is written: a triangle that
                // repeats a vertex adds to it once.
                loadXYZ(N + vA * ns, nA);
                loadXYZ(N + vB * ns, nB);
                loadXYZ(N + vC * ns, nC);

                nA.add(cb);
                nB.add(cb);
                nC.add(cb);

                storeXYZ(N + vA * ns, nA);
                storeXYZ(N + vB * ns, nB);
                storeXYZ(N + vC * ns, nC);
            }

        } else {

            // non-indexed elements (unconnected triangle soup)
            // il is rounded down to a multiple of 3 — a trailing partial
            // triangle (e.g. a non-triangle-mode glTF primitive misread as
            // a triangle list) would otherwise read 1-2 vertices past the
            // end of positionAttribute.
            const size_t vertices = std::min(positions.count, normals.count);

            for (size_t i = 0, il = vertices - vertices % 3; i < il; i += 3) {

                loadXYZ(P + (i + 0) * ps, pA);
                loadXYZ(P + (i + 1) * ps, pB);
                loadXYZ(P + (i + 2) * ps, pC);

                cb.subVectors(pC, pB);
                ab.subVectors(pA, pB);
                cb.cross(ab);

                storeXYZ(N + (i + 0) * ns, cb);
                storeXYZ(N + (i + 1) * ns, cb);
                storeXYZ(N + (i + 2) * ns, cb);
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
