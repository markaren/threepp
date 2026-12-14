
#include "threepp/objects/SkinnedMesh.hpp"

#include "threepp/core/AttributeView.hpp"

#include <algorithm>

using namespace threepp;

namespace {

    Vector3 _basePosition;

    Vector4 _skinIndex;
    Vector4 _skinWeight;

    Vector3 _vector;
    Matrix4 _matrix;

}// namespace


SkinnedMesh::SkinnedMesh(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material)
    : Mesh(geometry, material) {}


const std::string& SkinnedMesh::type() const {

    static const std::string typeName = "SkinnedMesh";
    return typeName;
}

void SkinnedMesh::copy(const Object3D& source, bool recursive) {
    Mesh::copy(source, recursive);

    if (const auto m = source.as<SkinnedMesh>()) {

        bindMode = m->bindMode;
        bindMatrix.copy(m->bindMatrix);
        bindMatrixInverse.copy(m->bindMatrixInverse);
        skeleton = m->skeleton;

        posedBoundsDirty_ = true;
    }
}

std::shared_ptr<Object3D> SkinnedMesh::createDefault() {

    return create(nullptr, nullptr);
}

void SkinnedMesh::bind(const std::shared_ptr<Skeleton>& skeleton, std::optional<Matrix4> bindMatrix) {

    this->skeleton = skeleton;

    if (!bindMatrix) {

        this->updateMatrixWorld(true);

        this->skeleton->calculateInverses();

        bindMatrix = *this->matrixWorld;
    }

    this->bindMatrix.copy(*bindMatrix);
    this->bindMatrixInverse.copy(*bindMatrix).invert();

    this->reachSkeleton_ = nullptr;// the inverses may be new ones
}

void SkinnedMesh::pose() const {

    this->skeleton->pose();
}

void SkinnedMesh::normalizeSkinWeights() {

    Vector4 vector;

    auto skinWeight = this->geometry_->getAttribute<float>("skinWeight");

    for (unsigned i = 0, l = skinWeight->count(); i < l; i++) {

        vector.x = skinWeight->getX(i);
        vector.y = skinWeight->getY(i);
        vector.z = skinWeight->getZ(i);
        vector.w = skinWeight->getW(i);

        auto scale = 1.f / vector.manhattanLength();

        if (scale != std::numeric_limits<float>::infinity()) {

            vector.multiplyScalar(scale);

        } else {

            vector.set(1, 0, 0, 0);// do something reasonable
        }

        skinWeight->setXYZW(i, vector.x, vector.y, vector.z, vector.w);
    }
}

void SkinnedMesh::updateMatrixWorld(bool force) {
    Object3D::updateMatrixWorld(force);

    if (this->bindMode == BindMode::Attached) {
        this->bindMatrixInverse.copy(*this->matrixWorld).invert();
    } else {
        this->bindMatrixInverse.copy(this->bindMatrix).invert();
    }

    // The pose may have moved; the cached bounds describe the previous one.
    // Only a flag here — recomputing walks every vertex, and most frames
    // nobody asks (see posedBoundingBox).
    posedBoundsDirty_ = true;
}

void SkinnedMesh::computePosedBounds() {

    posedBoundsDirty_ = false;
    posedBox_.makeEmpty();

    const auto position = geometry_ ? geometry_->getAttribute<float>("position") : nullptr;
    if (!position || !skeleton || skeleton->bones.empty()) {
        // Not bound yet, or nothing to pose with: fall back to the geometry's
        // own bounds, which is exactly right for an unskinned rest pose.
        if (geometry_) {
            if (!geometry_->boundingBox) geometry_->computeBoundingBox();
            if (geometry_->boundingBox) posedBox_.copy(*geometry_->boundingBox);
        }
        posedBox_.getBoundingSphere(posedSphere_);
        return;
    }

    Vector3 vertex;
    for (unsigned i = 0, l = position->count(); i < l; ++i) {
        boneTransform(i, vertex);
        posedBox_.expandByPoint(vertex);
    }
    posedBox_.getBoundingSphere(posedSphere_);
}

const Box3& SkinnedMesh::posedBoundingBox() {

    if (posedBoundsDirty_) computePosedBounds();
    return posedBox_;
}

const Sphere& SkinnedMesh::posedBoundingSphere() {

    if (posedBoundsDirty_) computePosedBounds();
    return posedSphere_;
}

void SkinnedMesh::computeBoneReach(const FloatBufferAttribute& position) {

    reachPositions_ = position.revision();
    reachSkeleton_ = skeleton.get();
    reachBindMatrix_.copy(bindMatrix);

    const size_t nBones = std::min(skeleton->bones.size(), skeleton->boneInverses.size());
    boneReach_.assign(nBones, -1.f);

    const auto skinIndex = geometry_->getAttribute<float>("skinIndex");
    const auto skinWeight = geometry_->getAttribute<float>("skinWeight");
    if (!skinIndex || !skinWeight) return;

    const auto count = static_cast<size_t>(std::min({position.count(), skinIndex->count(), skinWeight->count()}));

    // How far the morph targets can carry each vertex, all at full weight.
    std::vector<float> morphReach(count, 0.f);
    if (const auto morphs = geometry_->getMorphAttribute("position")) {

        Vector3 base, target;
        for (const auto& morph : *morphs) {

            const FloatAttributeView view(morph.get());
            if (view.itemSize() < 3) continue;

            for (size_t i = 0, l = std::min(count, static_cast<size_t>(view.count())); i < l; ++i) {

                target.set(view[i * view.itemSize()], view[i * view.itemSize() + 1], view[i * view.itemSize() + 2]);
                if (!geometry_->morphTargetsRelative) {

                    position.setFromBufferAttribute(base, i);
                    target.sub(base);
                }
                morphReach[i] += target.length();
            }
        }
    }

    // From the mesh's space into each bone's.
    std::vector<Matrix4> toBone(nBones);
    std::vector<float> scale(nBones);
    for (size_t b = 0; b < nBones; ++b) {

        toBone[b].multiplyMatrices(skeleton->boneInverses[b], bindMatrix);
        scale[b] = toBone[b].getMaxScaleOnAxis();
    }

    Vector3 vertex;
    Vector4 bones, weights;
    for (size_t i = 0; i < count; ++i) {

        skinIndex->setFromBufferAttribute(bones, i);
        skinWeight->setFromBufferAttribute(weights, i);

        for (unsigned k = 0; k < 4; ++k) {

            const auto b = static_cast<int>(bones[k]);
            if (weights[k] == 0 || b < 0 || static_cast<size_t>(b) >= nBones) continue;

            position.setFromBufferAttribute(vertex, i);
            vertex.applyMatrix4(toBone[b]);
            boneReach_[b] = std::max(boneReach_[b], vertex.length() + morphReach[i] * scale[b]);
        }
    }
}

Sphere SkinnedMesh::boneBoundingSphere() {

    const auto position = geometry_ ? geometry_->getAttribute<float>("position") : nullptr;

    if (position && skeleton && !skeleton->bones.empty()) {

        if (reachPositions_ != position->revision() || reachSkeleton_ != skeleton.get() || reachBindMatrix_ != bindMatrix ||
            boneReach_.size() != std::min(skeleton->bones.size(), skeleton->boneInverses.size())) {

            computeBoneReach(*position);
        }

        // A posed vertex is a weighted mean of points within its bones' reach,
        // so it lies in the hull of those spheres.
        const auto boneSphere = [this](size_t b) {
            const auto& world = *skeleton->bones[b]->matrixWorld;
            return Sphere(Vector3().setFromMatrixPosition(world), boneReach_[b] * world.getMaxScaleOnAxis());
        };

        Box3 box;
        for (size_t b = 0; b < boneReach_.size(); ++b) {

            if (boneReach_[b] < 0 || !skeleton->bones[b]) continue;

            const auto s = boneSphere(b);
            box.expandByPoint(s.center - s.radius);
            box.expandByPoint(s.center + s.radius);
        }

        if (!box.isEmpty()) {

            Sphere sphere(box.getCenter(), 0.f);
            for (size_t b = 0; b < boneReach_.size(); ++b) {

                if (boneReach_[b] < 0 || !skeleton->bones[b]) continue;

                const auto s = boneSphere(b);
                sphere.radius = std::max(sphere.radius, sphere.center.distanceTo(s.center) + s.radius);
            }

            // Attached, the mesh's own transform cancels out of the skinning.
            if (bindMode == BindMode::Detached) {

                sphere.applyMatrix4(Matrix4().multiplyMatrices(*matrixWorld, bindMatrixInverse));
            }

            return sphere;
        }
    }

    Sphere sphere;
    if (geometry_) {

        if (!geometry_->boundingSphere) geometry_->computeBoundingSphere();
        sphere.copy(*geometry_->boundingSphere).applyMatrix4(*matrixWorld);
    }
    return sphere;
}

const Sphere* SkinnedMesh::raycastBoundingSphere() {

    const auto& sphere = posedBoundingSphere();
    // An empty box yields a negative radius, which intersectsSphere would read
    // as "never hit". Decline the early-out instead and let the triangles
    // answer.
    return sphere.radius >= 0.f ? &sphere : nullptr;
}

const Box3* SkinnedMesh::raycastBoundingBox() {

    const auto& box = posedBoundingBox();
    return box.isEmpty() ? nullptr : &box;
}

void SkinnedMesh::boneTransform(size_t index, Vector3& target) {

    // skinIndex is a float attribute everywhere it is produced (GLTFLoader's
    // readJointIndicesAsFloat, ColladaLoader, and the bones example all create a
    // FloatBufferAttribute), and the GL/Vulkan skinning paths both read it as
    // vec4<float>. Asking for <int> made the dynamic_cast fail and this line
    // dereference a null attribute.
    const auto position = geometry_->getAttribute<float>("position");
    const auto skinIndex = geometry_->getAttribute<float>("skinIndex");
    const auto skinWeight = geometry_->getAttribute<float>("skinWeight");

    if (!position) {

        target.set(0, 0, 0);
        return;
    }

    // Not bound yet, or the geometry carries no skin: nothing moves the vertex,
    // which stays where the geometry has it (as in computePosedBounds).
    if (!skeleton || skeleton->bones.empty() || !skinIndex || !skinWeight) {

        position->setFromBufferAttribute(target, index);
        return;
    }

    skinIndex->setFromBufferAttribute(_skinIndex, index);
    skinWeight->setFromBufferAttribute(_skinWeight, index);

    position->setFromBufferAttribute(_basePosition, index);
    _basePosition.applyMatrix4(this->bindMatrix);

    target.set(0, 0, 0);

    for (unsigned i = 0; i < 4; i++) {

        const auto& weight = _skinWeight[i];

        if (weight != 0) {

            auto boneIndex = static_cast<int>(_skinIndex[i]);

            // An influence naming a bone the skeleton lacks moves nothing.
            if (boneIndex < 0 || static_cast<size_t>(boneIndex) >= skeleton->bones.size() ||
                static_cast<size_t>(boneIndex) >= skeleton->boneInverses.size()) continue;

            _matrix.multiplyMatrices(*skeleton->bones[boneIndex]->matrixWorld, skeleton->boneInverses[boneIndex]);

            target.addScaledVector(_vector.copy(_basePosition).applyMatrix4(_matrix), weight);
        }
    }

    target.applyMatrix4(this->bindMatrixInverse);
}
