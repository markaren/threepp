// Keeps the generated meshes of each authored fence and guard rail in step with its config, and puts a
// handle on every corner of the selected one.
//
// The config is what an edit, undo or redo changes; the meshes follow it here, one sync later. One seen
// for the first time that has its meshes keeps them: the document, the factory or the original of a
// duplicate made them from the config it also carries. While something is held that is dragged, a fence
// that takes long to build follows with pauses in between. It catches up once that is let go, and before
// it is saved, copied, deleted or played.
//
// Dragging a corner moves it on the floor, y = 0 of the fence. It is one undo step.

#include "EditorApp.hpp"
#include "EditorTheme.hpp"

#include "threepp/extras/editor/EditorCommands.hpp"
#include "threepp/extras/editor/GuardingConfig.hpp"
#include "threepp/extras/editor/detail/ConfigCodec.hpp"

#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>

using namespace threepp;
using namespace threepp::editor;

namespace {

    constexpr int kHandleOrder = 3001;
    constexpr float kHandle = 7.f, kReach = 12.f;// pixels: a handle's radius, and how near a press grabs it

    // Calls f with the config that `object` carries, if it is a fence or a rail.
    template<class F>
    bool withGuard(const Object3D& object, F&& f) {

        if (const auto fence = SafetyFenceConfig::read(object)) f(*fence);
        else if (const auto rail = GuardRailConfig::read(object)) f(*rail);
        else if (const auto garden = FenceConfig::read(object)) f(*garden);
        else return false;
        return true;
    }

    // Where a ray in the world meets the floor of `owner`, in its frame.
    std::optional<Vector2> onFloor(Object3D& owner, const Vector3& origin, const Vector3& direction) {

        owner.updateWorldMatrix(true, false);
        Matrix4 toLocal;
        toLocal.copy(*owner.matrixWorld).invert();
        const Vector3 from = Vector3(origin).applyMatrix4(toLocal);
        const Vector3 way = Vector3(origin).add(direction).applyMatrix4(toLocal).sub(from);
        if (std::abs(way.y) < 1e-3f * way.length()) return std::nullopt;// along it
        const float t = -from.y / way.y;
        if (!(t > 0.f)) return std::nullopt;
        return Vector2(from.x + way.x * t, from.z + way.z * t);
    }

}// namespace

void EditorApp::syncGuarding(bool now) {

    placeGuardHandles();
    // The play copy's fences keep the meshes they were copied with.
    if (isPlaying()) return;

    static thread_local std::vector<Object3D*> owners;
    owners.clear();
    document_.scene().traverse([this](Object3D& object) {
        if (!document_.isEditorOnly(object) && (SafetyFenceConfig::is(object) || GuardRailConfig::is(object) || FenceConfig::is(object))) owners.push_back(&object);
    });
    std::erase_if(guarding_, [](const GuardingRecord& r) { return std::ranges::find(owners, r.owner) == owners.end(); });

    for (auto* owner : owners) {
        withGuard(*owner, [&](const auto& config) {
            const auto encoded = config.encode();
            const auto* group = config.derivedGroup(*owner);
            const bool whole = group && !group->children.empty();
            auto record = std::ranges::find(guarding_, owner, &GuardingRecord::owner);
            if (record == guarding_.end()) {
                guarding_.push_back({owner, whole ? encoded : std::string{}});
                record = std::prev(guarding_.end());
            }
            if (whole && record->encoded == encoded) return;

            // What only concerns collisions makes no new one.
            using Config = std::decay_t<decltype(config)>;
            const auto built = Config::decode(record->encoded).value_or(Config{});
            if (!whole || built.params() != config.params()) {
                using Clock = std::chrono::steady_clock;
                const auto from = Clock::now();
                if (!now && whole && (ImGui::IsAnyItemActive() || guardDrag_.active) && from < record->next) return;
                config.syncDerived(*owner);
                dropDetachedSelection();
                const auto done = Clock::now();
                record->next = done + 2 * (done - from);
            }
            record->encoded = encoded;
        });
    }
}

void EditorApp::clearGuarding() {

    guarding_.clear();
    for (const auto& handle : guardHandles_) handle->visible = false;
    if (guardDrag_.active) endGuardCornerDrag();
}

void EditorApp::placeGuardHandles() {

    std::size_t count = 0;
    auto* owner = selection_.size() == 1 && !isPlaying() ? selection_.get() : nullptr;
    if (owner) {
        withGuard(*owner, [&](const auto& config) {
            owner->updateWorldMatrix(true, false);
            const auto tint = theme::accent();
            for (const auto& corner : config.path) {
                if (count == guardHandles_.size()) {
                    auto material = MeshBasicMaterial::create();
                    material->depthTest = false;
                    material->transparent = true;
                    material->opacity = 0.95f;
                    material->toneMapped = false;
                    auto ball = Mesh::create(SphereGeometry::create(1.f, 16, 12), material);
                    ball->name = "__guard_corner";
                    ball->renderOrder = kHandleOrder;
                    ball->frustumCulled = false;
                    guardCorners_->add(ball);
                    guardHandles_.push_back(ball);
                }
                const auto& ball = guardHandles_[count++];
                ball->position.set(corner.x, 0.f, corner.y).applyMatrix4(*owner->matrixWorld);
                const float size = kHandle * viewportWorldPerPixel(ball->position);
                ball->scale.set(size, size, size);
                if (auto* material = ball->material()->as<MeshBasicMaterial>()) material->color.setRGB(tint.x, tint.y, tint.z);
                ball->visible = true;
            }
        });
    }
    for (std::size_t i = count; i < guardHandles_.size(); ++i) guardHandles_[i]->visible = false;
}

bool EditorApp::updateGuardCornerDrag() {

    const auto& io = ImGui::GetIO();
    const auto* viewport = ImGui::GetMainViewport();
    const float width = std::max(viewport->Size.x, 1.f), height = std::max(viewport->Size.y, 1.f);

    std::optional<std::size_t> grabbed;
    if (!guardDrag_.active) {
        if (io.WantCaptureMouse || fileBrowser_.isOpen() || gizmo_->isDragging() || isPlaying()) return false;
        if (!ImGui::IsMouseClicked(ImGuiMouseButton_Left)) return false;
        float nearest = kReach * contentScale_;
        for (std::size_t i = 0; i < guardHandles_.size(); ++i) {
            if (!guardHandles_[i]->visible) continue;
            Vector3 at = guardHandles_[i]->position;
            at.project(viewCamera());
            if (at.z > 1.f) continue;// behind the camera
            const float px = viewport->Pos.x + (at.x + 1.f) * 0.5f * width, py = viewport->Pos.y + (1.f - at.y) * 0.5f * height;
            const float away = std::hypot(io.MousePos.x - px, io.MousePos.y - py);
            if (away > nearest) continue;
            nearest = away;
            grabbed = i;
        }
        if (!grabbed) return false;
    } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        endGuardCornerDrag();
        return true;// the release too, or picking fires on it
    }

    const Vector2 ndc{((io.MousePos.x - viewport->Pos.x) / width) * 2.f - 1.f, -(((io.MousePos.y - viewport->Pos.y) / height) * 2.f - 1.f)};
    raycaster_.setFromCamera(ndc, viewCamera());
    const Vector3 origin = raycaster_.ray.origin, direction = raycaster_.ray.direction;
    if (grabbed) beginGuardCornerDrag(*grabbed, origin, direction);
    else applyGuardCornerDrag(origin, direction);
    return guardDrag_.active;
}

void EditorApp::beginGuardCornerDrag(std::size_t corner, const Vector3& rayOrigin, const Vector3& rayDirection) {

    auto* owner = selection_.get();
    if (!owner) return;
    const auto at = onFloor(*owner, rayOrigin, rayDirection);
    if (!at) return;
    withGuard(*owner, [&](const auto& config) {
        if (corner >= config.path.size()) return;
        // From where it was grabbed to the corner, so that a press alone moves nothing.
        const auto& from = config.path[corner];
        guardDrag_ = {true, owner->uuid, config.encode(), corner, Vector2(from.x - at->x, from.y - at->y)};
        orbit_->enabled = false;
        commands_.beginTransaction();
    });
}

void EditorApp::applyGuardCornerDrag(const Vector3& rayOrigin, const Vector3& rayDirection) {

    if (!guardDrag_.active) return;
    auto* owner = findByUuid(document_.scene(), guardDrag_.owner);
    const bool there = owner && withGuard(*owner, [&](const auto& now) {
        using Config = std::decay_t<decltype(now)>;
        const auto at = onFloor(*owner, rayOrigin, rayDirection);
        const auto before = Config::decode(guardDrag_.before).value_or(Config{});
        const auto i = guardDrag_.corner;
        if (!at || i >= before.path.size()) return;
        Vector2 to(at->x + guardDrag_.offset.x, at->y + guardDrag_.offset.y);
        if (snapEnabled_ || ImGui::GetIO().KeyShift) {
            to.set(std::round(to.x * 4.f) * 0.25f, std::round(to.y * 4.f) * 0.25f);
        } else {
            // In line with the corners beside it when it nearly is, and to the centimetre.
            const Vector3 where = Vector3(to.x, 0.f, to.y).applyMatrix4(*owner->matrixWorld);
            const float close = std::min(kHandle * viewportWorldPerPixel(where), 0.3f);
            const std::size_t n = before.path.size();
            to.set(std::round(to.x * 100.f) * 0.01f, std::round(to.y * 100.f) * 0.01f);
            for (const std::size_t next : {(i + 1) % n, (i + n - 1) % n}) {
                const auto& c = before.path[next];
                if (std::abs(c.x - to.x) < close) to.x = c.x;
                if (std::abs(c.y - to.y) < close) to.y = c.y;
            }
        }
        auto after = before;
        after.moveCorner(i, to);
        if (after == now) return;
        auto* node = owner;
        commands_.execute(makeProperty<Config>(
                *node, "Move Corner", std::string(Config::userDataKey) + ":corner:" + owner->uuid,
                [node](const Config& value) { value.write(*node); }, before, after));
        document_.setDirty(true);
    });
    if (!there) endGuardCornerDrag();
}

void EditorApp::endGuardCornerDrag() {

    if (!guardDrag_.active) return;
    guardDrag_ = {};
    commands_.endTransaction();
    if (orbit_) orbit_->enabled = true;
}
