
#include "threepp/math/Frustum.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/utils/TypeCast.hpp"

using namespace threepp;

// The scratch Sphere/Vector3 below used to live at namespace scope, three.js
// style. They are written by const member functions, so two threads culling
// different objects against different frustums would clobber each other's
// scratch — a silent wrong-cull in an engine whose output has to be
// reproducible run to run. Neither carried state between calls (each is fully
// overwritten before it is read), so plain locals are an exact substitution.
// Plain locals rather than static thread_local: Sphere and Vector3 have
// user-provided constructors, so a function-local thread_local would pay a
// guard variable check on every access under both MSVC and the Itanium ABI,
// while these stay in registers.

Frustum::Frustum(Plane p0, Plane p1, Plane p2, Plane p3, Plane p4, Plane p5)
    : planes_{p0, p1, p2, p3, p4, p5} {}

Frustum& Frustum::set(const Plane& p0, const Plane& p1, const Plane& p2, const Plane& p3, const Plane& p4, const Plane& p5) {

    planes_[0].copy(p0);
    planes_[1].copy(p1);
    planes_[2].copy(p2);
    planes_[3].copy(p3);
    planes_[4].copy(p4);
    planes_[5].copy(p5);

    return *this;
}

Frustum& Frustum::copy(const Frustum& frustum) {

    for (int i = 0; i < 6; i++) {

        planes_[i].copy(frustum.planes_[i]);
    }

    return *this;
}

Frustum& Frustum::setFromProjectionMatrix(const Matrix4& m) {

    const auto& me = m.elements;
    const float me0 = me[0], me1 = me[1], me2 = me[2], me3 = me[3];
    const float me4 = me[4], me5 = me[5], me6 = me[6], me7 = me[7];
    const float me8 = me[8], me9 = me[9], me10 = me[10], me11 = me[11];
    const float me12 = me[12], me13 = me[13], me14 = me[14], me15 = me[15];

    planes_[0].setComponents(me3 - me0, me7 - me4, me11 - me8, me15 - me12).normalize();
    planes_[1].setComponents(me3 + me0, me7 + me4, me11 + me8, me15 + me12).normalize();
    planes_[2].setComponents(me3 + me1, me7 + me5, me11 + me9, me15 + me13).normalize();
    planes_[3].setComponents(me3 - me1, me7 - me5, me11 - me9, me15 - me13).normalize();
    planes_[4].setComponents(me3 - me2, me7 - me6, me11 - me10, me15 - me14).normalize();
    planes_[5].setComponents(me3 + me2, me7 + me6, me11 + me10, me15 + me14).normalize();

    return *this;
}

bool Frustum::intersectsObject(Object3D& object) const {

    const auto geometry = object.geometry();

    if (!geometry) return false;

    Sphere sphere{};

    if (auto instancedMesh = utils::typeCast<InstancedMesh>(&object)) {

        if (!instancedMesh->boundingSphere) instancedMesh->computeBoundingSphere();

        sphere.copy(instancedMesh->boundingSphere.value()).applyMatrix4(*object.matrixWorld);

    } else if (auto skinned = utils::typeCast<SkinnedMesh>(&object)) {

        // the bones place its vertices, not the geometry
        sphere = skinned->boneBoundingSphere();

    } else {

        if (!geometry->boundingSphere) geometry->computeBoundingSphere();

        sphere.copy(geometry->boundingSphere.value()).applyMatrix4(*object.matrixWorld);
    }

    return this->intersectsSphere(sphere);
}

bool Frustum::intersectsSprite(const Sprite& sprite) const {

    Sphere sphere{};
    sphere.center.set(0, 0, 0);
    sphere.radius = 0.7071067811865476f;
    sphere.applyMatrix4(*sprite.matrixWorld);

    return this->intersectsSphere(sphere);
}

bool Frustum::intersectsSphere(const Sphere& sphere) const {

    const auto& center = sphere.center;
    const float negRadius = -sphere.radius;

    for (int i = 0; i < 6; i++) {

        const float distance = planes_[i].distanceToPoint(center);

        if (distance < negRadius) {

            return false;
        }
    }

    return true;
}

bool Frustum::intersectsBox(const Box3& box) const {

    Vector3 corner{};

    for (int i = 0; i < 6; i++) {

        const auto& plane = planes_[i];

        // corner at max distance

        corner.x = plane.normal.x > 0 ? box.max().x : box.min().x;
        corner.y = plane.normal.y > 0 ? box.max().y : box.min().y;
        corner.z = plane.normal.z > 0 ? box.max().z : box.min().z;

        if (plane.distanceToPoint(corner) < 0) {

            return false;
        }
    }

    return true;
}

bool Frustum::containsPoint(const Vector3& point) const {

    for (int i = 0; i < 6; i++) {

        if (planes_[i].distanceToPoint(point) < 0) {

            return false;
        }
    }

    return true;
}

const std::array<Plane, 6>& Frustum::planes() const {

    return planes_;
}
