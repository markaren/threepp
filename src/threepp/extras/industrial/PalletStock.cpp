#include "PalletStock.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    struct Kind {
        LoadKind load;
        float share;
        int variants;
    };

    constexpr Kind kinds[] = {
            {LoadKind::Cartons, 0.58f, 6},
            {LoadKind::Crates, 0.2f, 3},
            {LoadKind::Sacks, 0.14f, 2},
            {LoadKind::EmptyPallets, 0.08f, 2}};
    constexpr int kWooden = 3;// of kinds

    // Two forms of the same instances. These can stand far apart, so the nearest of them decides, and not the origin.
    // The mesh that is drawn stays the same one, and the two exchange their geometries: a mesh that is hidden after it was shown
    // stays in the tree that the Vulkan renderer's rays search, and costs them time.
    // A copy, or what is loaded from a file, is a plain LOD that goes by the origin: its distance is long enough for all of them.
    class Forms: public LOD {

    public:
        Forms(const std::shared_ptr<InstancedMesh>& near, const std::shared_ptr<InstancedMesh>& far, float from)
            : drawn_(*near), other_(*far), from_(from) {

            follow();
            Vector3 corner = around_.max();
            corner.max(Vector3(around_.min()).negate());
            addLevel(near, 0.f).addLevel(far, from + corner.length(), kHold);
            far->visible = false;
        }

        void update(Camera& camera) override {

            if (children.size() != 2 || children[0] != &drawn_ || children[1] != &other_) return LOD::update(camera);
            const auto* tones = drawn_.instanceColor();
            if (drawn_.instanceMatrix()->version != placed_ || (tones && tones->version != toned_) || drawn_.count() != other_.count()) follow();
            Vector3 eye, closest;
            eye.setFromMatrixPosition(*camera.matrixWorld);
            Matrix4 in;
            around_.clampPoint(Vector3(eye).applyMatrix4(in.copy(*drawn_.matrixWorld).invert()), closest);
            const float distance = closest.applyMatrix4(*drawn_.matrixWorld).distanceTo(eye) / camera.zoom;
            const std::size_t level = distance >= from_ * (_currentLevel == 1 ? 1.f - kHold : 1.f) ? 1 : 0;
            if (level == _currentLevel) return;
            _currentLevel = level;
            const auto geometry = drawn_.geometry();
            drawn_.setGeometry(other_.geometry());
            other_.setGeometry(geometry);
            std::swap(levels[0].object, levels[1].object);
        }

    private:
        static constexpr float kHold = 0.08f;// so that it does not change to and fro

        InstancedMesh &drawn_, &other_;
        float from_;
        Box3 around_;
        unsigned int placed_ = 0, toned_ = 0;

        // Someone may have moved an instance. A body writes its own at every step, and at rest only the last digits change.
        void follow() {

            const auto n = drawn_.count();
            if (const auto* tones = drawn_.instanceColor(); tones && tones->version != toned_) {
                other_.setColors(0, n, tones->array().data());
                toned_ = tones->version;
            }
            placed_ = drawn_.instanceMatrix()->version;
            const auto *now = drawn_.instanceMatrix()->array().data(), *had = other_.instanceMatrix()->array().data();
            if (n == other_.count() && !around_.isEmpty() &&
                std::equal(now, now + 16 * n, had, [](float a, float b) { return std::abs(a - b) < 1e-4f; })) return;
            other_.setCount(n);
            other_.setMatrices(0, n, now);
            other_.computeBoundingSphere();
            drawn_.computeBoundingBox();
            around_ = *drawn_.boundingBox;
        }
    };

}// namespace

void build::addInstances(Object3D& to, const char* name, const Form& form, const std::shared_ptr<Material>& material,
                         const std::vector<Matrix4>& where, const std::vector<float>& tones) {

    if (where.empty()) return;
    const auto made = [&](const std::shared_ptr<BufferGeometry>& geometry) {
        auto mesh = InstancedMesh::create(geometry, material, where.size());
        mesh->name = name;
        mesh->castShadow = true;
        mesh->receiveShadow = true;
        return mesh;
    };
    const auto mesh = made(form.near);
    for (std::size_t i = 0; i < where.size(); ++i) {
        mesh->setMatrixAt(i, where[i]);
        if (!tones.empty()) mesh->setColorAt(i, Color(tones[i], tones[i], tones[i]));
    }
    mesh->instanceMatrix()->needsUpdate();
    if (!tones.empty()) mesh->instanceColor()->needsUpdate();
    mesh->computeBoundingSphere();
    if (!form.far) {
        to.add(mesh);
        return;
    }
    auto both = std::make_shared<Forms>(mesh, made(form.far), form.from);
    both->name = name;
    to.add(both);
}

PalletStock::PalletStock(std::uint64_t seed, float room)
    : seed_(seed), room_(room), wooden_(palletColliders()) {

    materials_[kWooden] = makePalletMaterial();
}

PalletStock::Laid PalletStock::lay(math::Rng& rng, const Matrix4& where, std::size_t place) {

    auto& pallet = laid_[static_cast<std::size_t>(rng.nextInt(0, kPallets - 1))];
    pallet.where.push_back(where);
    pallet.tones.push_back(rng.nextFloat(0.86f, 1.06f));
    pallet.places.push_back(place);
    Laid out;
    out.colliders = wooden_;

    // Neighbours often hold the same.
    std::pair<int, int> pick;
    if (before_ && rng.nextFloat() < 0.4f) {
        pick = *before_;
    } else {
        float u = rng.nextFloat();
        int k = 0;
        while (k < 3 && u >= kinds[k].share) u -= kinds[k++].share;
        pick = {k, rng.nextInt(0, kinds[k].variants - 1)};
    }
    before_ = pick;

    auto& goods = goods_[pick];
    const auto seed = seed_ * 64 + static_cast<std::uint64_t>(pick.second);
    if (!goods.made) {
        goods.made = true;
        const auto load = kinds[pick.first].load;
        goods.form = {makeLoadGeometry(load, room_, seed, &goods.colliders), makeLoadGeometry(load, room_, seed, nullptr, true)};
        if (goods.form.near) {
            goods.form.near->translate(0, kPalletHeight, 0);
            goods.form.far->translate(0, kPalletHeight, 0);
            goods.height = goods.form.near->boundingBox->max().y - kPalletHeight;
        }
        for (auto& box : goods.colliders) box.center.y += kPalletHeight;
    }
    if (!goods.form.near) return out;
    goods.batch.where.push_back(where);
    goods.batch.tones.push_back(rng.nextFloat(0.92f, 1.05f));
    goods.batch.places.push_back(place);
    out.load = kinds[pick.first].load;
    out.height = goods.height;
    out.room = room_;
    out.seed = seed;
    out.colliders.insert(out.colliders.end(), goods.colliders.begin(), goods.colliders.end());
    return out;
}

void PalletStock::addTo(Object3D& to, std::vector<PalletRack::Stock>* stock) {

    const auto put = [&](bool isGoods, const Form& form, const std::shared_ptr<Material>& material, Batch& batch) {
        if (batch.where.empty()) return;
        if (stock) stock->push_back({to.children.size(), std::move(batch.places), isGoods});
        addInstances(to, isGoods ? "loads" : "pallets", form, material, batch.where, batch.tones);
        batch = {};
    };
    for (std::size_t i = 0; i < laid_.size(); ++i) {
        if (!pallets_[i].near && !laid_[i].where.empty()) pallets_[i] = {makePalletGeometry(seed_ * 64 + i), makePalletGeometry(seed_ * 64 + i, true)};
        put(false, pallets_[i], materials_[kWooden], laid_[i]);
    }
    for (auto& [what, goods] : goods_) {
        if (goods.batch.where.empty()) continue;
        auto& material = materials_[what.first];
        if (!material) material = makeLoadMaterial(kinds[what.first].load);
        put(true, goods.form, material, goods.batch);
    }
}
