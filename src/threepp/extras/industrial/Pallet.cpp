
#include "threepp/extras/industrial/Pallet.hpp"

#include "Goods.hpp"
#include "Packaging.hpp"
#include "Woodwork.hpp"

#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

using namespace threepp;
using namespace threepp::industrial;
using namespace threepp::industrial::build;

namespace {

    constexpr float kBoard = 0.022f, kBlock = 0.078f;
    // The blocks' rows across the pallet and their places along it.
    constexpr float kBlockX[] = {-0.5275f, 0.f, 0.5275f}, kBlockLength = 0.145f;
    constexpr float kRowZ[] = {-0.35f, 0.f, 0.35f}, kRowWidth[] = {0.1f, 0.145f, 0.1f};

    void addPallet(SolidBuilder& b, math::Rng& rng) {

        constexpr float board = kBoard, block = kBlock;
        const Color fresh(0xd3ae7d), wood = mixed(Color(0xcba87c), Color(0x948774), rng.nextFloat());
        const Matrix4 base = b.frame;

        b.uvScale.set(1.f / kWoodLength, 1.f / kWoodWidth);
        const auto piece = [&](const Vector3& centre, const Vector3& size, int grain, float loose, unsigned without = 0) {
            // Now and then one that was put in new.
            const float tone = rng.nextFloat(0.84f, 1.1f);
            b.colour = shade(rng.nextFloat() < 0.07f ? fresh : wood, tone);
            const float v = rng.nextFloat(), u = rng.nextFloat();
            b.uvOffset.set(u, v);
            const float askew = rng.nextFloatSpread(0.008f), offZ = rng.nextFloatSpread(0.006f), offX = rng.nextFloatSpread(0.004f);
            b.frame = placed(base, centre.x + offX * loose, centre.y, centre.z + offZ * loose, askew * loose);
            b.box({0, 0, 0}, size, 0.0025f, grain, without);
        };

        for (int r = 0; r < 3; ++r) {
            piece({0, board * 0.5f, kRowZ[r]}, {kPalletLength, board, kRowWidth[r]}, 0, 0.5f);
            for (const float x : kBlockX) {
                // A little smaller than the boards it is between, so that these cover it.
                piece({x, board + block * 0.5f, kRowZ[r]}, {kBlockLength - 0.006f, block, kRowWidth[r] - 0.006f}, 0, 0.5f, SolidBuilder::Below | SolidBuilder::Above);
            }
        }
        for (const float x : kBlockX) {
            piece({x, board * 1.5f + block, 0}, {kBlockLength, board, kPalletWidth}, 2, 0.5f);
        }
        const float deckZ[] = {-0.3275f, -0.16375f, 0.f, 0.16375f, 0.3275f};
        const float deckWidth[] = {0.145f, 0.1f, 0.145f, 0.1f, 0.145f};
        for (int i = 0; i < 5; ++i) {
            piece({0, board * 2.5f + block, deckZ[i]}, {kPalletLength, board, deckWidth[i]}, 0, 1.f);
        }

        b.frame = base;
        b.uvScale.set(1.f, 1.f);
        b.uvOffset.set(0.f, 0.f);
    }

    // 25 kg over a pallet's outline.
    constexpr float kStackedPallets = 25.f / (kPalletLength * kPalletWidth * kPalletHeight);

    void addEmptyPallets(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids, std::vector<LoadPiece>* pieces) {

        const int count = std::min(layersFor(rng, maxHeight, kPalletHeight, 0.5f), 10);
        if (count > 0) stand(solids, 0, 0, 0, {kPalletLength, kPalletHeight * static_cast<float>(count), kPalletWidth}, kStackedPallets);
        const Matrix4 base = b.frame;
        for (int i = 0; i < count; ++i) {
            const float askew = rng.nextFloatSpread(0.03f), offZ = rng.nextFloatSpread(0.03f), offX = rng.nextFloatSpread(0.03f);
            const float y = static_cast<float>(i) * kPalletHeight;
            if (pieces) {
                SolidBuilder alone;
                auto own = rng;
                addPallet(alone, own);
                pieces->push_back({alone.build(), {offX, y, offZ}, askew, palletColliders()});
            }
            b.frame = placed(base, offX, y, offZ, askew);
            addPallet(b, rng);
        }
        b.frame = base;
    }

    void addLoad(SolidBuilder& b, LoadKind kind, float maxHeight, std::uint64_t seed, Colliders& solids, std::vector<LoadPiece>* pieces = nullptr) {

        math::Rng rng = math::Rng(seed).fork(static_cast<std::uint64_t>(kind));
        switch (kind) {
            case LoadKind::None: break;
            case LoadKind::Cartons: addCartons(b, rng, maxHeight, seed, solids, pieces); break;
            case LoadKind::Crates: addCrates(b, rng, maxHeight, solids, pieces); break;
            case LoadKind::Sacks: addSacks(b, rng, maxHeight, solids, pieces); break;
            case LoadKind::EmptyPallets: addEmptyPallets(b, rng, maxHeight, solids, pieces); break;
        }
    }

}// namespace

std::shared_ptr<BufferGeometry> threepp::industrial::makePalletGeometry(std::uint64_t seed, bool afar) {

    SolidBuilder b;
    b.afar = afar;
    math::Rng rng(seed);
    addPallet(b, rng);
    return b.build();
}

std::shared_ptr<BufferGeometry> threepp::industrial::makeLoadGeometry(LoadKind kind, float maxHeight, std::uint64_t seed,
                                                                      std::vector<ColliderBox>* colliders, bool afar) {

    SolidBuilder b;
    b.afar = afar;
    Colliders solids;
    addLoad(b, kind, maxHeight, seed, solids);
    if (colliders) *colliders = std::move(solids);
    return b.empty() ? nullptr : b.build();
}

std::vector<LoadPiece> threepp::industrial::makeLoadPieces(LoadKind kind, float maxHeight, std::uint64_t seed) {

    SolidBuilder whole;
    Colliders solids;
    std::vector<LoadPiece> pieces;
    addLoad(whole, kind, maxHeight, seed, solids, &pieces);
    return pieces;
}

std::shared_ptr<Material> threepp::industrial::makePalletMaterial() {

    auto m = MeshStandardMaterial::create();
    m->name = "pallet wood";
    m->vertexColors = true;
    m->map = woodTexture();
    m->roughness = 0.88f;
    m->metalness = 0.f;
    return m;
}

std::shared_ptr<Material> threepp::industrial::makeLoadMaterial(LoadKind kind) {

    if (kind == LoadKind::EmptyPallets) return makePalletMaterial();
    return makePackagingMaterial(kind == LoadKind::Crates ? "crate plastic" : kind == LoadKind::Sacks ? "sack" : "cardboard");
}

std::shared_ptr<Group> threepp::industrial::createPallet(LoadKind kind, float maxHeight, std::uint64_t seed) {

    auto group = Group::create();
    group->name = "Pallet";
    auto pallet = Mesh::create(makePalletGeometry(seed), makePalletMaterial());
    pallet->name = "pallet";
    group->add(pallet);
    if (auto goods = makeLoadGeometry(kind, maxHeight, seed)) {
        auto load = Mesh::create(goods, makeLoadMaterial(kind));
        load->name = "load";
        load->position.y = kPalletHeight;
        group->add(load);
    }
    for (auto* child : group->children) child->castShadow = child->receiveShadow = true;
    return group;
}

std::vector<ColliderBox> threepp::industrial::palletColliders(LoadKind kind, float maxHeight, std::uint64_t seed) {

    Colliders out;
    const float deck = 2 * kBoard;
    stand(out, 0, kPalletHeight - deck, 0, {kPalletLength, deck, kPalletWidth}, 0.f);
    for (int r = 0; r < 3; ++r) {
        stand(out, 0, 0, kRowZ[r], {kPalletLength, kBoard, kRowWidth[r]}, 0.f);
        for (const float x : kBlockX) stand(out, x, kBoard, kRowZ[r], {kBlockLength, kBlock, kRowWidth[r]}, 0.f);
    }
    float volume = 0.f;
    for (const auto& box : out) volume += box.size.x * box.size.y * box.size.z;
    for (auto& box : out) box.density = 25.f / volume;

    Colliders goods;
    makeLoadGeometry(kind, maxHeight, seed, &goods);
    for (auto& box : goods) {
        box.center.y += kPalletHeight;
        out.push_back(box);
    }
    return out;
}
