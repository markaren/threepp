// Bodies for the authored safety fences, guard rails and garden fences, in the physics session's world.
//
// Each is one static actor of the boxes that its generator gives, with its doors and gates as far open as
// they are authored. The world owns it. Contacts and scene queries against it name the fence or the rail
// (PhysicsPlaySession::attribute).
//
// Header-only, like the other sessions that need PhysX.

#ifndef THREEPP_EDITOR_GUARDINGPLAYSESSION_HPP
#define THREEPP_EDITOR_GUARDINGPLAYSESSION_HPP

#include "threepp/extras/editor/GuardingConfig.hpp"
#include "threepp/extras/editor/PhysicsPlaySession.hpp"
#include "threepp/extras/editor/PlaySession.hpp"

#include "threepp/extras/industrial/PalletRackPhysics.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace threepp::editor {

    class GuardingPlaySession: public PlaySession {

    public:
        [[nodiscard]] std::string name() const override { return "Guarding"; }

        // Whose world they go into. Borrowed.
        void setPhysics(PhysicsPlaySession* physics) { physics_ = physics; }

        // Of the last start(): those given a body, a safety fence as well as a garden's.
        [[nodiscard]] std::size_t fenceCount() const { return fences_; }
        [[nodiscard]] std::size_t railCount() const { return rails_; }

        void start(Scene& scene) override {

            fences_ = rails_ = 0;
            if (!physics_ || !physics_->world()) return;
            std::vector<Object3D*> objects;
            scene.traverse([&](Object3D& object) { objects.push_back(&object); });
            for (auto* object : objects) {
                fences_ += give<SafetyFenceConfig>(*object) + give<FenceConfig>(*object);
                rails_ += give<GuardRailConfig>(*object);
            }
        }

        void update(float) override {}

        void stop() override {}

    private:
        // How many bodies that made.
        template<class Config>
        std::size_t give(Object3D& owner) {

            const auto config = Config::read(owner);
            if (!config || !config->colliders) return 0;
            auto& world = *physics_->world();
            const float friction = std::max(config->friction, 0.f);
            auto* material = world.physics().createMaterial(friction, friction, 0.f);
            physics_->attribute(industrial::addColliderBoxes(world, Config::Made::colliders(config->params()), owner, false, material), owner);
            return 1;
        }

        PhysicsPlaySession* physics_ = nullptr;
        std::size_t fences_ = 0, rails_ = 0;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_GUARDINGPLAYSESSION_HPP
