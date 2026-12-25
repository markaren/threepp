#include "PalletStock.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/objects/InstancedMesh.hpp"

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

}// namespace

void build::addInstances(Object3D& to, const char* name, const std::shared_ptr<BufferGeometry>& geometry,
                         const std::shared_ptr<Material>& material, const std::vector<Matrix4>& where, const std::vector<float>& tones) {

    if (where.empty()) return;
    auto mesh = InstancedMesh::create(geometry, material, where.size());
    mesh->name = name;
    for (std::size_t i = 0; i < where.size(); ++i) {
        mesh->setMatrixAt(i, where[i]);
        if (!tones.empty()) mesh->setColorAt(i, Color(tones[i], tones[i], tones[i]));
    }
    mesh->instanceMatrix()->needsUpdate();
    if (!tones.empty()) mesh->instanceColor()->needsUpdate();
    mesh->computeBoundingSphere();
    mesh->castShadow = true;
    mesh->receiveShadow = true;
    to.add(mesh);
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
    if (!goods.made) {
        goods.made = true;
        goods.geometry = makeLoadGeometry(kinds[pick.first].load, room_, seed_ * 64 + static_cast<std::uint64_t>(pick.second), &goods.colliders);
        if (goods.geometry) {
            goods.geometry->translate(0, kPalletHeight, 0);
            goods.height = goods.geometry->boundingBox->max().y - kPalletHeight;
        }
        for (auto& box : goods.colliders) box.center.y += kPalletHeight;
    }
    if (!goods.geometry) return out;
    goods.batch.where.push_back(where);
    goods.batch.tones.push_back(rng.nextFloat(0.92f, 1.05f));
    goods.batch.places.push_back(place);
    out.load = kinds[pick.first].load;
    out.height = goods.height;
    out.colliders.insert(out.colliders.end(), goods.colliders.begin(), goods.colliders.end());
    return out;
}

void PalletStock::addTo(Object3D& to, std::vector<PalletRack::Stock>* stock) {

    const auto put = [&](const char* what, const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material, Batch& batch) {
        if (batch.where.empty()) return;
        if (stock) stock->push_back({to.children.size(), std::move(batch.places)});
        addInstances(to, what, geometry, material, batch.where, batch.tones);
        batch = {};
    };
    for (std::size_t i = 0; i < laid_.size(); ++i) {
        if (!pallets_[i] && !laid_[i].where.empty()) pallets_[i] = makePalletGeometry(seed_ * 64 + i);
        put("pallets", pallets_[i], materials_[kWooden], laid_[i]);
    }
    for (auto& [what, goods] : goods_) {
        if (goods.batch.where.empty()) continue;
        auto& material = materials_[what.first];
        if (!material) material = makeLoadMaterial(kinds[what.first].load);
        put("loads", goods.geometry, material, goods.batch);
    }
}
