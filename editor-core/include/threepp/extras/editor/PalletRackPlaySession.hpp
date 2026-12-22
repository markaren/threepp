// Bodies for the authored pallet racks, in the physics session's world.
//
// The steel is one static actor per rack. The pallets are static too, or with
// PalletRackConfig::loosePallets bodies that move the rack's instanced meshes. The world owns them all.
// Contacts and scene queries against any of them name the rack (PhysicsPlaySession::attribute).
//
// Header-only, like the other sessions that need PhysX.

#ifndef THREEPP_EDITOR_PALLETRACKPLAYSESSION_HPP
#define THREEPP_EDITOR_PALLETRACKPLAYSESSION_HPP

#include "threepp/extras/editor/PalletRackConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/PlaySession.hpp"

#include "threepp/extras/industrial/PalletRackPhysics.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace threepp::editor {

    class PalletRackPlaySession: public PlaySession {

    public:
        [[nodiscard]] std::string name() const override { return "Pallet racks"; }

        // Whose world the racks go into. Borrowed.
        void setPhysics(PhysicsPlaySession* physics) { physics_ = physics; }

        // Of the last start(): racks given bodies, and pallets that can move.
        [[nodiscard]] std::size_t rackCount() const { return racks_; }
        [[nodiscard]] std::size_t loosePalletCount() const { return loose_; }

        void start(Scene& scene) override {

            racks_ = loose_ = 0;
            auto* world = physics_ ? physics_->world() : nullptr;
            if (!world) return;

            std::vector<Object3D*> owners;
            scene.traverse([&](Object3D& object) {
                if (PalletRackConfig::isRack(object)) owners.push_back(&object);
            });
            for (auto* owner : owners) {
                const auto config = PalletRackConfig::read(*owner);
                if (!config || !config->colliders) continue;

                const float friction = std::max(config->friction, 0.f);
                auto* material = world->physics().createMaterial(friction, friction, 0.f);
                auto* drawn = PalletRackConfig::derivedGroup(*owner);
                // Without its meshes the rack has nothing that could move.
                const auto bodies = industrial::addPalletRack(*world, *config->build(), drawn ? *drawn : *owner,
                                                              drawn && config->loosePallets, material);
                physics_->attribute(bodies.steel, *owner);
                for (auto* pallet : bodies.pallets) {
                    physics_->attribute(pallet, *owner);
                    if (pallet && pallet->is<::physx::PxRigidDynamic>()) ++loose_;
                }
                ++racks_;
            }
        }

        void update(float) override {}

        void stop() override {}

    private:
        PhysicsPlaySession* physics_ = nullptr;
        std::size_t racks_ = 0, loose_ = 0;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_PALLETRACKPLAYSESSION_HPP
