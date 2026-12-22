// Bodies for the authored ladders, in the physics session's world.
//
// A ladder is one static actor of the boxes that industrial::Ladder gives. The world owns it. Contacts and
// scene queries against it name the ladder (PhysicsPlaySession::attribute).
//
// Header-only, like the other sessions that need PhysX.

#ifndef THREEPP_EDITOR_LADDERPLAYSESSION_HPP
#define THREEPP_EDITOR_LADDERPLAYSESSION_HPP

#include "threepp/extras/editor/LadderConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/PlaySession.hpp"

#include "threepp/extras/industrial/PalletRackPhysics.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace threepp::editor {

    class LadderPlaySession: public PlaySession {

    public:
        [[nodiscard]] std::string name() const override { return "Ladders"; }

        // Whose world the ladders go into. Borrowed.
        void setPhysics(PhysicsPlaySession* physics) { physics_ = physics; }

        // Of the last start(): ladders given a body.
        [[nodiscard]] std::size_t ladderCount() const { return ladders_; }

        void start(Scene& scene) override {

            ladders_ = 0;
            auto* world = physics_ ? physics_->world() : nullptr;
            if (!world) return;

            std::vector<Object3D*> owners;
            scene.traverse([&](Object3D& object) {
                if (LadderConfig::isLadder(object)) owners.push_back(&object);
            });
            for (auto* owner : owners) {
                const auto config = LadderConfig::read(*owner);
                if (!config || !config->colliders) continue;

                const float friction = std::max(config->friction, 0.f);
                auto* material = world->physics().createMaterial(friction, friction, 0.f);
                physics_->attribute(industrial::addColliderBoxes(*world, config->build()->colliders(), *owner, false, material), *owner);
                ++ladders_;
            }
        }

        void update(float) override {}

        void stop() override {}

    private:
        PhysicsPlaySession* physics_ = nullptr;
        std::size_t ladders_ = 0;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_LADDERPLAYSESSION_HPP
