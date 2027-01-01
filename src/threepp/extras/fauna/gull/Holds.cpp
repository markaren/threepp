#include "Holds.hpp"

#include "../eagle/Tools.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"
#include "threepp/utils/ThreadPool.hpp"

#include <algorithm>
#include <functional>

using namespace threepp;
using namespace threepp::fauna;
using namespace threepp::fauna::gull;

namespace {

    using Rig = GullRig;
    using eagle::ramp;

}// namespace

Hold gull::between(const Hold& a, const Hold& b, float t) {
    std::vector<std::pair<int, float>> all;
    for (const auto& [hold, share] : {std::pair{&a, 1.f - t}, std::pair{&b, t}}) {
        for (const auto& [bone, weight] : *hold) {
            if (weight * share <= 0.f) continue;
            const auto same = std::ranges::find(all, bone, &std::pair<int, float>::first);
            if (same == all.end()) all.emplace_back(bone, weight * share);
            else
                same->second += weight * share;
        }
    }
    std::ranges::sort(all, std::greater{}, &std::pair<int, float>::second);
    Hold out{};
    float sum = 0.f;
    for (size_t i = 0; i < std::min(all.size(), out.size()); ++i) out[i] = all[i], sum += all[i].second;
    for (auto& [bone, weight] : out) weight /= sum;
    return out;
}

int gull::otherSide(int bone) {
    if (bone >= Rig::ArmRight) return bone - Rig::sleeve;
    if (bone >= Rig::ArmLeft) return bone + Rig::sleeve;
    if (bone >= Rig::WingRight) return bone - Rig::feathers;
    if (bone >= Rig::WingLeft) return bone + Rig::feathers;
    if (bone >= Rig::TibiaRight) return bone - 3;
    if (bone >= Rig::TibiaLeft) return bone + 3;
    if (bone >= Rig::Tail) return 2 * Rig::Tail + Rig::fan - 1 - bone;
    return bone;
}

Hold gull::alongTrunk(float z) {
    const float neck = ramp(0.066f, 0.166f, z), head = ramp(0.146f, 0.203f, z);
    return {{{Rig::Body, 1.f - neck}, {Rig::Neck, neck * (1.f - head)}, {Rig::Head, neck * head}, {0, 0.f}}};
}

Hold gull::alongLeg(const Rig& rig, const Vector3& p) {
    const float ankle = rig.rest[Rig::TarsusLeft].y, foot = rig.rest[Rig::FootLeft].y;
    const float shank = ramp(0.006f, -0.006f, p.y - ankle), sole = ramp(0.0045f, -0.0025f, p.y - foot);
    return {{{Rig::TibiaLeft, 1.f - shank}, {Rig::TarsusLeft, shank * (1.f - sole)}, {Rig::FootLeft, shank * sole}, {0, 0.f}}};
}

Hold gull::armHold(const Rig& rig, float x, int feather, float ahead, bool loose) {
    const auto base = [&](int k) { return rig.rest[static_cast<size_t>(Rig::ArmLeft + k)].x; };
    int k = 0;
    while (k + 2 < Rig::sleeve && x > base(k + 1)) ++k;
    const float t = std::clamp((x - base(k)) / (base(k + 1) - base(k)), 0.f, 1.f), sleeve = ramp(-0.012f, 0.016f, ahead);
    const float body = loose ? 0.f : 1.f - ramp(0.026f, 0.060f, x);
    return {{{Rig::ArmLeft + k, (1.f - t) * sleeve * (1.f - body)}, {Rig::ArmLeft + k + 1, t * sleeve * (1.f - body)}, {Rig::WingLeft + feather, (1.f - sleeve) * (1.f - body)}, {Rig::Body, body}}};
}

Hold gull::alongArm(const Rig& rig, const Vector3& p) {
    const auto base = [&](int i) -> const Vector3& { return rig.quills[static_cast<size_t>(i)].base; };
    int i = 0;
    while (i + 2 < Rig::feathers && p.x > base(i + 1).x) ++i;
    const float t = std::clamp((p.x - base(i).x) / (base(i + 1).x - base(i).x), 0.f, 1.f);
    return between(armHold(rig, p.x, i, p.z - base(i).z, true), armHold(rig, p.x, i + 1, p.z - base(i + 1).z, true), t);
}

std::vector<unsigned int> gull::thinnedInPoses(const BufferGeometry& geometry, const Rig& rig, float off, std::span<const float> detail) {

    const auto& at = geometry.getAttribute<float>("position")->array();
    const auto& bone = geometry.getAttribute<float>("skinIndex")->array();
    const auto& weight = geometry.getAttribute<float>("skinWeight")->array();
    const std::vector<float>* facing = geometry.hasAttribute("normal") ? &geometry.getAttribute<float>("normal")->array() : nullptr;
    const auto posed = geometry.clone();
    BirdPose standing, rising;
    standing.flapWeight = 0.f, standing.perchFold = 1.f, standing.legExtend = 1.f, standing.tailSpread = 0.f;
    rising.cyclePos = 0.72f;
    for (const auto& pose : {standing, rising}) {
        const auto bones = poseGull(rig, pose, gullKinematics());
        std::vector<float> position(at.size()), normal(facing ? at.size() : 0);
        ThreadPool::shared().parallelFor(0, static_cast<int>(at.size() / 3), [&](int i) {
            const auto v = static_cast<size_t>(i);
            const Vector3 here{at[3 * v], at[3 * v + 1], at[3 * v + 2]};
            Vector3 p, n;
            for (size_t k = 4 * v; k < 4 * v + 4; ++k) {
                if (weight[k] <= 0.f) continue;
                const auto b = static_cast<size_t>(bone[k]);
                p += (here - rig.rest[b]).applyMatrix4(bones[b]) * weight[k];
                if (facing) n += Vector3((*facing)[3 * v], (*facing)[3 * v + 1], (*facing)[3 * v + 2]).transformDirection(bones[b]) * weight[k];
            }
            position[3 * v] = p.x, position[3 * v + 1] = p.y, position[3 * v + 2] = p.z;
            if (!facing) return;
            n = eagle::unit(n);
            normal[3 * v] = n.x, normal[3 * v + 1] = n.y, normal[3 * v + 2] = n.z;
        }, 1024);
        posed->getOrCreateMorphAttribute("position")->emplace_back(FloatBufferAttribute::create(std::move(position), 3));
        if (facing) posed->getOrCreateMorphAttribute("normal")->emplace_back(FloatBufferAttribute::create(std::move(normal), 3));
    }
    return thinnedIndex(*posed, off, false, detail);
}
