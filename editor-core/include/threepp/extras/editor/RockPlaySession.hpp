// Bodies for the authored rocks, in the physics session's world.
//
// A rock is one static actor of its triangles, or with RockConfig::loose a convex body that moves it. Its
// collider is made from the meshes in the document. The world owns the actors. Contacts and scene queries
// against them name the rock (PhysicsPlaySession::attribute).
//
// Header-only, like the other sessions that need PhysX.

#ifndef THREEPP_EDITOR_ROCKPLAYSESSION_HPP
#define THREEPP_EDITOR_ROCKPLAYSESSION_HPP

#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/PlaySession.hpp"
#include "threepp/extras/editor/RockConfig.hpp"

#include "threepp/extras/terrain/RockPhysics.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace threepp::editor {

    class RockPlaySession: public PlaySession {

    public:
        [[nodiscard]] std::string name() const override { return "Rocks"; }

        // Whose world the rocks go into. Borrowed.
        void setPhysics(PhysicsPlaySession* physics) { physics_ = physics; }

        // Of the last start(): rocks given bodies, and those of them that can move.
        [[nodiscard]] std::size_t rockCount() const { return rocks_; }
        [[nodiscard]] std::size_t looseRockCount() const { return loose_; }

        void start(Scene& scene) override {

            rocks_ = loose_ = 0;
            auto* world = physics_ ? physics_->world() : nullptr;
            if (!world) return;

            std::vector<Object3D*> owners;
            scene.traverse([&](Object3D& object) {
                if (RockConfig::isRock(object)) owners.push_back(&object);
            });
            for (auto* owner : owners) {
                const auto config = RockConfig::read(*owner);
                if (!config || !config->colliders) continue;

                // Without its meshes a rock shows nothing, and gets nothing to bump into.
                auto* drawn = RockConfig::derived(*owner);
                terrain::Rock rock;
                rock.density = config->density();
                if (drawn) {
                    for (const auto& level : drawn->getLevels()) {
                        const auto geometry = level.object->geometry();
                        if (geometry && geometry->getIndex() && geometry->getAttribute<float>("position")) rock.levels.push_back(geometry);
                    }
                }
                if (rock.levels.empty() || terrain::rock_physics::flat(worldPlacement(*drawn).scale)) continue;

                const float friction = std::max(config->friction, 0.f);
                auto* material = world->physics().createMaterial(friction, friction, 0.f);
                physics_->attribute(terrain::addRock(*world, rock, *drawn, *owner, config->loose, material), *owner);
                ++rocks_;
                if (config->loose) ++loose_;
            }
        }

        void update(float) override {}

        void stop() override {}

    private:
        PhysicsPlaySession* physics_ = nullptr;
        std::size_t rocks_ = 0, loose_ = 0;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_ROCKPLAYSESSION_HPP
