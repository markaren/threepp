#include "threepp/extras/character/HumanoidRig.hpp"

#include "HumanoidRigData.hpp"

#include "threepp/objects/Bone.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <cctype>
#include <functional>
#include <unordered_map>
#include <vector>

using namespace threepp;
using namespace threepp::character;

namespace {

    // "mixamorig:LeftUpLeg", "upperarm_l", "Upper_Arm.L" -> lowercase letters and digits, prefix off.
    std::string plain(const std::string& name) {

        std::string out;
        const auto colon = name.find_last_of(":|");
        for (const char c : colon == std::string::npos ? name : name.substr(colon + 1)) {
            if (std::isalnum(static_cast<unsigned char>(c))) out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (out.rfind("mixamorig", 0) == 0) out.erase(0, 9);
        return out;
    }

    // The names a limb bone goes by, without its side.
    struct Alias {
        HumanoidRig::Joint left;
        std::vector<std::string> names;
    };

    const std::vector<Alias>& limbNames() {
        static const std::vector<Alias> names{
                {HumanoidRig::ClavicleL, {"clavicle", "shoulder", "collarbone"}},
                {HumanoidRig::UpperArmL, {"upperarm", "arm", "uparm"}},
                {HumanoidRig::LowerArmL, {"lowerarm", "forearm", "loarm"}},
                {HumanoidRig::HandL, {"hand", "wrist"}},
                {HumanoidRig::ThighL, {"thigh", "upleg", "upperleg"}},
                {HumanoidRig::CalfL, {"calf", "leg", "lowerleg", "shin", "loleg"}},
                {HumanoidRig::FootL, {"foot", "ankle"}},
                {HumanoidRig::ToeL, {"ball", "toebase", "toe", "toes"}},
        };
        return names;
    }

    const std::array<std::vector<std::string>, 6>& centreNames() {
        static const std::array<std::vector<std::string>, 6> names{{
                {"pelvis", "hips", "hip"},
                {"spine01", "spine", "spine1", "abdomen"},
                {"spine02", "spine1", "spine2", "chest"},
                {"spine03", "spine2", "spine3", "upperchest"},
                {"neck01", "neck", "neck1"},
                {"head"},
        }};
        return names;
    }

    Quat rotationOf(const Matrix4& m) {

        Vector3 p, s;
        Quaternion q;
        Matrix4(m).decompose(p, q, s);
        return Quat::from(q).normalized();
    }

}// namespace

HumanoidRig::HumanoidRig(): data_(std::make_unique<Data>()) {}

HumanoidRig::~HumanoidRig() = default;

Object3D& HumanoidRig::root() const { return *data_->root; }

Object3D* HumanoidRig::node(Joint joint) const { return data_->bones[joint].node; }

const Vector3& HumanoidRig::restPosition(Joint joint) const { return data_->bones[joint].position; }

float HumanoidRig::legLength() const { return data_->thigh + data_->calf; }

float HumanoidRig::hipHeight() const { return data_->hipHeight; }

float HumanoidRig::ankleHeight() const { return data_->ankleHeight; }

std::unique_ptr<HumanoidRig> HumanoidRig::find(Object3D& root, std::string* problem) {

    const auto fail = [&](const std::string& why) -> std::unique_ptr<HumanoidRig> {
        if (problem) *problem = why;
        return nullptr;
    };

    std::unordered_map<std::string, Object3D*> byName;
    root.traverse([&](Object3D& node) {
        if (node.as<Bone>()) byName.emplace(plain(node.name), &node);
    });
    if (byName.empty()) return fail("the model has no skeleton");

    const auto lookup = [&](const std::string& name) -> Object3D* {
        const auto it = byName.find(name);
        return it == byName.end() ? nullptr : it->second;
    };

    std::unique_ptr<HumanoidRig> rig(new HumanoidRig());
    auto& d = *rig->data_;
    d.root = &root;

    // --- names -> joints
    for (int j = Pelvis; j <= Head; ++j) {
        for (const auto& name : centreNames()[j]) {
            auto* node = lookup(name);
            bool taken = false;
            for (int k = Pelvis; k < j; ++k) taken = taken || d.bones[k].node == node;
            if (node && !taken) {
                d.bones[j].node = node;
                break;
            }
        }
    }
    const auto side = [&](const std::string& base, bool left) -> Object3D* {
        const std::string s = left ? "l" : "r", word = left ? "left" : "right";
        for (const auto& name : {word + base, base + s, base + word, s + base}) {
            if (auto* node = lookup(name)) return node;
        }
        return nullptr;
    };
    for (const auto& alias : limbNames()) {
        for (const auto& name : alias.names) {
            auto& l = d.bones[alias.left];
            auto& r = d.bones[alias.left + (ClavicleR - ClavicleL)];
            if (!l.node) l.node = side(name, true);
            if (!r.node) r.node = side(name, false);
        }
    }
    static constexpr std::pair<Joint, const char*> kNeeded[] = {
            {Pelvis, "pelvis"}, {Spine1, "spine"}, {Head, "head"}, {UpperArmL, "left upper arm"}, {LowerArmL, "left forearm"}, {HandL, "left hand"}, {ThighL, "left thigh"}, {CalfL, "left calf"}, {FootL, "left foot"}, {UpperArmR, "right upper arm"}, {LowerArmR, "right forearm"}, {HandR, "right hand"}, {ThighR, "right thigh"}, {CalfR, "right calf"}, {FootR, "right foot"}};
    for (const auto& [joint, what] : kNeeded) {
        if (!d.bones[joint].node) return fail(std::string("no bone found for the ") + what);
    }

    // --- the rest pose, in the body's frame
    root.updateWorldMatrix(true, true);
    Matrix4 toRoot(*root.matrixWorld);
    toRoot.invert();

    // Where a bone is in the pose its skin was bound in, whatever pose it is in now: the skeleton
    // holds that for every bone below another one. The topmost bone is taken as it stands.
    std::unordered_map<const Object3D*, Matrix4> bindInverse;
    root.traverseType<SkinnedMesh>([&](SkinnedMesh& mesh) {
        if (!mesh.skeleton) return;
        const auto& bones = mesh.skeleton->bones;
        const auto& inverses = mesh.skeleton->boneInverses;
        for (std::size_t i = 0; i < bones.size() && i < inverses.size(); ++i) {
            if (bones[i]) bindInverse.emplace(bones[i].get(), inverses[i]);
        }
    });
    std::unordered_map<const Object3D*, Matrix4> rest;
    const std::function<const Matrix4&(const Object3D&)> inRoot = [&](const Object3D& node) -> const Matrix4& {
        if (const auto it = rest.find(&node); it != rest.end()) return it->second;
        Matrix4 m;
        const auto own = bindInverse.find(&node), above = node.parent ? bindInverse.find(node.parent) : bindInverse.end();
        if (own != bindInverse.end() && above != bindInverse.end()) {
            Matrix4 bound(own->second);
            bound.invert();
            m.copy(inRoot(*node.parent));
            m.multiply(above->second);
            m.multiply(bound);
        } else if (&node != &root && node.parent) {
            m.copy(inRoot(*node.parent));
            m.multiply(*node.matrix);
        } else {
            m.copy(toRoot);
            m.multiply(*node.matrixWorld);
        }
        return rest.emplace(&node, m).first->second;
    };
    {// Which way it faces, by its hips, to the nearest quarter turn.
        Vector3 l, r;
        l.setFromMatrixPosition(inRoot(*d.bones[ThighL].node));
        r.setFromMatrixPosition(inRoot(*d.bones[ThighR].node));
        const float quarters = std::round(std::atan2(r.z - l.z, l.x - r.x) / (0.5f * math::PI));
        if (quarters != 0.f) {
            d.facing = Quat::aboutY(quarters * 0.5f * math::PI);
            toRoot = d.world();
            toRoot.invert();
            rest.clear();
        }
    }
    for (int j = 0; j < JointCount; ++j) {
        auto& b = d.bones[j];
        if (!b.node) continue;
        const Matrix4 m = inRoot(*b.node);
        b.position.setFromMatrixPosition(m);
        b.rotation = rotationOf(m);
        // the closest joint above it
        for (const Object3D* p = b.node->parent; p && p != &root && b.parent < 0; p = p->parent) {
            for (int k = 0; k < JointCount; ++k) {
                if (d.bones[k].node == p) b.parent = k;
            }
        }
        if (j != Pelvis && b.parent < 0) return fail("bone \"" + b.node->name + "\" does not hang from the pelvis");
    }
    for (int j = 0; j < JointCount; ++j) {
        auto& b = d.bones[j];
        if (!b.node) continue;
        const Quat parentNode = rotationOf(inRoot(*b.node->parent));
        if (b.parent < 0) {
            b.fromParent = parentNode;
            d.pelvisParentInverse = inRoot(*b.node->parent);
            d.pelvisParentInverse.invert();
        } else {
            const auto& p = d.bones[b.parent];
            b.fromParent = (p.rotation.inverse() * parentNode).normalized();
            b.offset = p.rotation.inverse() * (b.position - p.position);
        }
    }

    // --- limb frames and lengths
    const Vector3 forward(0.f, 0.f, 1.f), up(0.f, 1.f, 0.f);
    const auto at = [&](int j) -> const Vector3& { return d.bones[j].position; };
    for (const int s : {0, ClavicleR - ClavicleL}) {
        const auto limb = [&](int a, int b) { d.bones[a + s].aimed = Quat::aim(at(b + s) - at(a + s), forward); };
        limb(UpperArmL, LowerArmL);
        limb(LowerArmL, HandL);
        d.bones[HandL + s].aimed = d.bones[LowerArmL + s].aimed;
        limb(ThighL, CalfL);
        limb(CalfL, FootL);
    }
    d.thigh = at(ThighL).distanceTo(at(CalfL));
    d.calf = at(CalfL).distanceTo(at(FootL));
    if (d.thigh < 1e-4f || d.calf < 1e-4f) return fail("the legs have no length");
    d.hipHeight = at(ThighL).y;
    d.ankleHeight = std::clamp(at(FootL).y, 0.02f * d.hipHeight, 0.25f * d.hipHeight);
    const float foot = d.bones[ToeL].node ? std::abs(at(ToeL).z - at(FootL).z) : 0.15f * d.hipHeight;
    d.ball = std::max(foot, 0.08f * d.hipHeight);
    d.heel = 0.45f * d.ball;
    d.toe = 0.55f * d.ball;

    // --- fingers: they curl towards the palm, which faces down and inwards in a T or A pose
    static constexpr const char* kDigits[] = {"thumb", "index", "middle", "ring", "pinky"};
    for (int hand = 0; hand < 2; ++hand) {
        const bool left = hand == 0;
        const auto& wrist = d.bones[left ? HandL : HandR];
        const Vector3 arm = normalized(wrist.position - d.bones[left ? LowerArmL : LowerArmR].position);
        const Vector3 palm = orthogonal({0.f, -1.f, 0.f}, arm);
        for (int digit = 0; digit < 5; ++digit) {
            for (int seg = 0; seg < 3; ++seg) {
                auto& f = d.fingers[hand * 15 + digit * 3 + seg];
                const std::string base = std::string(kDigits[digit]) + "0" + std::to_string(seg + 1);
                f.node = side(base, left);
                if (!f.node) {// Mixamo: LeftHandIndex1
                    f.node = side("hand" + std::string(kDigits[digit]) + std::to_string(seg + 1), left);
                }
                f.digit = digit;
                f.segment = seg;
                f.thumb = digit == 0;
                if (!f.node) continue;
                const Quat world = rotationOf(inRoot(*f.node));
                f.local = (rotationOf(inRoot(*f.node->parent)).inverse() * world).normalized();
                Vector3 dir = arm;
                for (const auto& child : f.node->children) {
                    if (!child->as<Bone>()) continue;
                    Vector3 a, b;
                    a.setFromMatrixPosition(inRoot(*f.node));
                    b.setFromMatrixPosition(inRoot(*child));
                    dir = normalized(b - a, arm);
                    break;
                }
                f.axis = world.inverse() * normalized(cross(dir, f.thumb ? normalized(palm - forward * 0.55f) : palm), forward);
            }
        }
    }
    return rig;
}
