#include "threepp/extras/editor/GroupTransform.hpp"

using namespace threepp;
using namespace threepp::editor;

namespace {

    bool same(const Vector3& a, const Vector3& b) {

        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

    bool same(const Quaternion& a, const Quaternion& b) {

        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    }

    bool same(const SetTransformCommand::Trs& a, const SetTransformCommand::Trs& b) {

        return same(a.position, b.position) && same(a.quaternion, b.quaternion) && same(a.scale, b.scale);
    }

    // The upper 3x3 of a matrix on a vector that is no point.
    Vector3 turned(const Matrix4& m, const Vector3& v) {

        const auto& e = m.elements;
        return {e[0] * v.x + e[4] * v.y + e[8] * v.z,
                e[1] * v.x + e[5] * v.y + e[9] * v.z,
                e[2] * v.x + e[6] * v.y + e[10] * v.z};
    }

    // `rotation`, which is about the axes of one space, about those of another.
    // Where the way between them is no even scaling (a stretched parent), it is
    // the rotation nearest to it.
    Quaternion rotationIn(const Quaternion& rotation, const Matrix4& toOther, const Matrix4& fromOther) {

        const auto column = [&](const Vector3& axis) {
            auto v = turned(fromOther, axis);
            v.applyQuaternion(rotation);
            return turned(toOther, v);
        };
        Vector3 x = column({1, 0, 0}), y = column({0, 1, 0}), z;
        x.normalize();
        z.crossVectors(x, y).normalize();
        y.crossVectors(z, x);

        Matrix4 basis;
        basis.makeBasis(x, y, z);
        Quaternion out;
        out.setFromRotationMatrix(basis);
        return out;
    }

    float ratio(float after, float before) { return before == 0.f ? 1.f : after / before; }

}// namespace


void GroupTransform::begin(Object3D& pivot, const std::vector<Object3D*>& objects) {

    pivot_ = &pivot;
    pivotBefore_ = SetTransformCommand::read(pivot);
    members_.clear();

    const auto worldOf = [](Object3D* parent) {
        Matrix4 world;
        if (parent) {
            parent->updateWorldMatrix(true, false);
            world.copy(*parent->matrixWorld);
        }
        return world;
    };
    const Matrix4 pivotSpace = worldOf(pivot.parent);
    Matrix4 intoPivotSpace;
    intoPivotSpace.copy(pivotSpace).invert();

    for (auto* object : objects) {
        if (!object || object == &pivot) continue;

        Member member{object, SetTransformCommand::read(*object), object->parent == pivot.parent, {}, {}};
        if (!member.sibling) {
            const Matrix4 space = worldOf(object->parent);
            member.toPivot.multiplyMatrices(intoPivotSpace, space);
            member.fromPivot.copy(member.toPivot).invert();
        }
        members_.push_back(std::move(member));
    }
}

void GroupTransform::follow() {

    if (!pivot_ || members_.empty()) return;

    const auto now = SetTransformCommand::read(*pivot_);
    const bool turns = !same(now.quaternion, pivotBefore_.quaternion);
    const bool scales = !same(now.scale, pivotBefore_.scale);

    Quaternion unturn;
    unturn.copy(pivotBefore_.quaternion).invert();
    Quaternion turn;
    turn.multiplyQuaternions(now.quaternion, unturn);
    const Vector3 factor{ratio(now.scale.x, pivotBefore_.scale.x),
                         ratio(now.scale.y, pivotBefore_.scale.y),
                         ratio(now.scale.z, pivotBefore_.scale.z)};

    for (auto& member : members_) {

        auto after = member.before;

        // How far it goes, in the space of the pivot's parent: what the pivot
        // does itself, and what comes of standing beside it.
        Vector3 from = member.before.position;
        if (!member.sibling) from.applyMatrix4(member.toPivot);
        Vector3 way;
        way.subVectors(now.position, pivotBefore_.position);
        if (turns || scales) {
            Vector3 arm;
            arm.subVectors(from, pivotBefore_.position);
            Vector3 to = arm;
            to.applyQuaternion(unturn).multiply(factor).applyQuaternion(now.quaternion);
            way.add(to.sub(arm));
        }
        after.position.add(member.sibling ? way : turned(member.fromPivot, way));

        if (turns) {
            const auto own = member.sibling ? turn : rotationIn(turn, member.fromPivot, member.toPivot);
            after.quaternion.multiplyQuaternions(own, member.before.quaternion).normalize();
        }
        if (scales) after.scale.multiply(factor);

        auto& object = *member.object;
        object.position.copy(after.position);
        object.quaternion.copy(after.quaternion);
        object.scale.copy(after.scale);
        object.updateMatrix();
        object.matrixWorldNeedsUpdate = true;
    }
}

std::unique_ptr<Command> GroupTransform::end(const std::string& label) {

    if (!pivot_) return nullptr;

    std::vector<std::unique_ptr<Command>> parts;
    const auto record = [&](Object3D& object, const SetTransformCommand::Trs& before) {
        const auto after = SetTransformCommand::read(object);
        if (!same(before, after)) parts.push_back(std::make_unique<SetTransformCommand>(object, before, after, label));
    };
    record(*pivot_, pivotBefore_);
    for (const auto& member : members_) record(*member.object, member.before);
    cancel();

    return combine(std::move(parts), label);
}
