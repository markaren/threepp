// Bodies for the authored factory halls, in the physics session's world.
//
// A hall is one static actor, its floor and roof included. The world owns it. Contacts and scene queries
// against it name the hall (PhysicsPlaySession::attribute).
//
// Header-only, like the other sessions that need PhysX.

#ifndef THREEPP_EDITOR_FACTORYHALLPLAYSESSION_HPP
#define THREEPP_EDITOR_FACTORYHALLPLAYSESSION_HPP

#include "threepp/extras/editor/FactoryHallConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/PlaySession.hpp"

#include "threepp/extras/industrial/FactoryHallPhysics.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace threepp::editor {

    class FactoryHallPlaySession: public PlaySession {

    public:
        [[nodiscard]] std::string name() const override { return "Factory halls"; }

        // Whose world the halls go into. Borrowed.
        void setPhysics(PhysicsPlaySession* physics) { physics_ = physics; }

        // Of the last start(): halls given a body.
        [[nodiscard]] std::size_t hallCount() const { return halls_; }

        void start(Scene& scene) override {

            halls_ = 0;
            auto* world = physics_ ? physics_->world() : nullptr;
            if (!world) return;

            std::vector<Object3D*> owners;
            scene.traverse([&](Object3D& object) {
                if (FactoryHallConfig::isHall(object)) owners.push_back(&object);
            });
            for (auto* owner : owners) {
                const auto config = FactoryHallConfig::read(*owner);
                if (!config || !config->colliders) continue;

                const float friction = std::max(config->friction, 0.f);
                auto* material = world->physics().createMaterial(friction, friction, 0.f);
                auto* drawn = FactoryHallConfig::derivedGroup(*owner);
                physics_->attribute(industrial::addFactoryHall(*world, config->params(), drawn ? *drawn : *owner, material), *owner);
                ++halls_;
            }
        }

        void update(float) override {}

        void stop() override {}

    private:
        PhysicsPlaySession* physics_ = nullptr;
        std::size_t halls_ = 0;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_FACTORYHALLPLAYSESSION_HPP
