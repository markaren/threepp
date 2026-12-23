#include "threepp/extras/vehicle/BuggyDrive.hpp"

#include "threepp/extras/core/TriangleColliders.hpp"

#include <algorithm>
#include <cmath>
#include <map>

using namespace threepp;
using namespace threepp::vehicle;

struct BuggyDrive::Impl {

    std::map<float, TriangleColliders> grounds;// by their grip
    float still = 0.f;                         // seconds that the car has stood
    BuggyDynamics::Ray ray;
    BuggyDynamics::Near near;

    Impl() {

        ray = [this](const Vector3& from, const Vector3& way, float distance) {
            std::optional<BuggyDynamics::Hit> best;
            for (const auto& [grip, ground] : grounds) {
                const auto hit = ground.raycast(threepp::Ray(from, way), best ? best->distance : distance);
                if (hit && (!best || hit->distance < best->distance)) best = BuggyDynamics::Hit{hit->distance, hit->normal, grip};
            }
            return best;
        };
        near = [this](const Vector3& centre, float radius) {
            std::optional<BuggyDynamics::Touch> best;
            for (const auto& [grip, ground] : grounds) {
                const auto hit = ground.closest(centre, best ? best->distance : radius);
                if (hit && (!best || hit->distance < best->distance)) best = BuggyDynamics::Touch{hit->point, hit->distance};
            }
            return best;
        };
    }

    static void show(const BuggyDynamics& model, Buggy& car) {
        car.position.copy(model.body.position);
        car.quaternion.copy(model.body.rotation);
        car.pose(model.pose());
    }
};

BuggyDrive::BuggyDrive(Buggy& car, const BuggyDynamics::Settings& settings)
    : DrivenBuggy(car, settings), pimpl_(std::make_unique<Impl>()) {}

BuggyDrive::~BuggyDrive() = default;

void BuggyDrive::addCollider(Object3D& object, float grip, bool recursive) {

    removeCollider(object);
    pimpl_->grounds[grip].add(object, recursive, car_);
}

void BuggyDrive::removeCollider(const Object3D& object) {

    for (auto& [grip, ground] : pimpl_->grounds) ground.remove(object);
    pimpl_->still = 0.f;
}

void BuggyDrive::place(const Vector3& position, float heading) {

    model_.place(position, heading, pimpl_->ray);
    pimpl_->still = 0.f;
    Impl::show(model_, *car_);
}

void BuggyDrive::update(float dt) {

    dt = std::clamp(dt, 0.f, 0.1f);
    const auto& b = model_.body;
    const bool idle = std::abs(input.throttle) < 0.02f && std::abs(input.steer) < 0.02f && model_.throttle() + model_.brake() < 0.01f;
    pimpl_->still = idle && b.velocity.length() < 0.02f && b.spin.length() < 0.02f ? pimpl_->still + dt : 0.f;
    if (pimpl_->still > 1.f) return;// it stands where it stands
    model_.step(dt, input, pimpl_->ray, pimpl_->near);
    Impl::show(model_, *car_);
}
