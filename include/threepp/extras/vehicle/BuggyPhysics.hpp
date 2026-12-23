// Drives a Buggy in a PhysxWorld: over everything that has a body there, and into it.
//
//     auto car = vehicle::Buggy::create();
//     scene->add(car);
//
//     vehicle::BuggyPhysics drive(world, *car);
//     drive.place({4.f, 0.f, 0.f});
//
//     // every frame
//     drive.input = {throttle, steer};
//     world.step(dt);
//     drive.update();
//
// It drives as BuggyDrive does, whose springs and tyres it has. PhysX says what the wheels stand on and what
// the body runs into; the wheels press on what they stand on, and knock aside what is too light to carry them.

#ifndef THREEPP_BUGGYPHYSICS_HPP
#define THREEPP_BUGGYPHYSICS_HPP

#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/extras/vehicle/DrivenBuggy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace threepp::vehicle {

    class BuggyPhysics final: public DrivenBuggy {

    public:
        // kg: a body that weighs less is no ground to drive on, but something in the way.
        static constexpr float lightest = 60.f;

        // The car, which update() moves, is to be a child of the scene, or of something at the origin.
        BuggyPhysics(PhysxWorld& world, Buggy& car, const BuggyDynamics::Settings& settings = {})
            : DrivenBuggy(car, settings), world_(&world), alive_(world.lifetime()) {

            using namespace ::physx;
            auto& physics = world.physics();
            actor_ = physics.createRigidDynamic(toPxTransform(model_.body.position, model_.body.rotation));
            material_ = physics.createMaterial(0.35f, 0.3f, 0.1f);

            const auto attach = [&](const PxGeometry& geometry, const PxTransform& at) {
                PxShape* shape = physics.createShape(geometry, *material_, true);
                shape->setLocalPose(at);
                shape->setSimulationFilterData(PxFilterData(0, 0, 0, kVehicleChassisFilterBit));
                shape->setQueryFilterData(PxFilterData(0, 0, 0, kVehicleChassisQueryBit));
                actor_->attachShape(*shape);
                shape->release();
            };
            // The belly is one piece, turned up at both ends: where one shape begins below another the crest of a
            // bump would catch. The boxes begin inside it.
            constexpr float floor = 0.62f;
            std::vector<PxVec3> belly;
            for (const float side : {-1.f, 1.f}) {
                for (const auto& p : {PxVec3(0.40f, 0.62f, 1.78f), PxVec3(0.36f, 0.48f, 1.75f), PxVec3(0.32f, 0.385f, 1.42f), PxVec3(0.60f, 0.385f, 0.72f), PxVec3(0.75f, 0.50f, 0.72f),
                                      PxVec3(0.60f, 0.385f, -0.52f), PxVec3(0.75f, 0.50f, -0.52f), PxVec3(0.40f, 0.40f, -0.90f), PxVec3(0.40f, 0.60f, -1.74f),
                                      PxVec3(0.40f, 0.80f, 1.78f), PxVec3(0.75f, 0.80f, 0.72f), PxVec3(0.75f, 0.80f, -0.52f), PxVec3(0.40f, 0.80f, -1.74f)}) {
                    belly.emplace_back(side * p.x, p.y, p.z);
                }
            }
            PxConvexMesh* hull = world.cookConvexHull(&belly[0].x, belly.size());
            if (!hull) throw std::runtime_error("BuggyPhysics: could not cook the belly");
            attach(PxConvexMeshGeometry(hull), PxTransform(PxIdentity));
            hull->release();
            for (const auto& box : Buggy::colliders()) {
                const float top = box.center.y + 0.5f * box.size.y, bottom = std::max(box.center.y - 0.5f * box.size.y, floor);
                attach(PxBoxGeometry(0.5f * box.size.x, 0.5f * (top - bottom), 0.5f * box.size.z), PxTransform(PxVec3(box.center.x, 0.5f * (top + bottom), box.center.z), toPxQuat(box.rotation)));
            }
            // The sides of the wheels, high enough over the ground to leave it to the springs, and no further out than
            // the tread.
            for (const float x : {-0.78f, 0.78f}) {
                for (const float hub : {-0.5f * Buggy::wheelbase, 0.5f * Buggy::wheelbase}) {
                    for (const float end : {0.17f - BuggyDynamics::rollingRadius, BuggyDynamics::rollingRadius - 0.17f}) attach(PxSphereGeometry(0.17f), PxTransform(PxVec3(x, 0.55f, hub + end)));
                }
            }

            actor_->setMass(Buggy::mass);
            actor_->setMassSpaceInertiaTensor(toPxVec3(BuggyDynamics::inertia()));
            actor_->setCMassLocalPose(PxTransform(toPxVec3(kMass)));
            actor_->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);// the driving model has its own
            actor_->setLinearDamping(0.f);
            actor_->setAngularDamping(0.f);
            actor_->setMaxAngularVelocity(20.f);
            actor_->setSolverIterationCounts(8, 2);
            world.addToScene(*actor_);
            world.bind(car, *actor_);

            std::vector<PxVec3> rim;// a wheel, to knock things aside with
            for (int i = 0; i < 16; ++i) {
                const float a = math::TWO_PI * static_cast<float>(i) / 16.f, r = BuggyDynamics::rollingRadius - 0.01f;
                for (const float side : {-0.5f, 0.5f}) rim.emplace_back(side * Buggy::wheelWidth, r * std::cos(a), r * std::sin(a));
            }
            wheel_ = world.cookConvexHull(&rim[0].x, rim.size());
            if (!wheel_) throw std::runtime_error("BuggyPhysics: could not cook a wheel");

            ray_ = [this](const Vector3& from, const Vector3& way, float distance) { return look(from, way, distance); };
            before_ = world.onPreSubstep([this](float dt) { drive(dt); });
            after_ = world.onPostSubstep([this](float dt) { take(dt); });
            earlier_ = later_ = model_.pose();
        }

        ~BuggyPhysics() override {

            if (alive_.expired()) return;// the world is gone, and all that was in it
            world_->removeSubstepCallback(before_);
            world_->removeSubstepCallback(after_);
            world_->removeActor(actor_);
            wheel_->release();
            material_->release();
        }

        [[nodiscard]] ::physx::PxRigidDynamic& actor() const { return *actor_; }

        void place(const Vector3& position, float heading = 0.f) override {

            model_.place(position, heading, ray_);
            const auto& b = model_.body;
            actor_->setGlobalPose(toPxTransform(b.position, b.rotation));
            actor_->setLinearVelocity(::physx::PxVec3(0.f));
            actor_->setAngularVelocity(::physx::PxVec3(0.f));
            earlier_ = later_ = model_.pose();
            car_->position.copy(b.position);
            car_->quaternion.copy(b.rotation);
            car_->pose(later_);
        }

        // After the world's step(), which has moved the car: turns its wheels and shows what they do.
        void update() {

            const float t = world_->interpolation();
            auto pose = later_;
            for (int i = 0; i < 4; ++i) {
                const auto &a = earlier_.wheels[i], &b = later_.wheels[i];
                pose.wheels[i].lift = math::lerp(a.lift, b.lift, t);
                pose.wheels[i].steer = math::lerp(a.steer, b.steer, t);
                pose.wheels[i].spin = a.spin + std::remainder(b.spin - a.spin, math::TWO_PI) * t;
            }
            car_->pose(pose);
        }

    private:
        static constexpr float kHubAside = 0.5f * Buggy::track;
        inline static const Vector3 kMass{0.f, BuggyDynamics::massHeight, BuggyDynamics::massAhead};

        PhysxWorld* world_;
        std::weak_ptr<void> alive_;
        ::physx::PxRigidDynamic* actor_ = nullptr;
        ::physx::PxMaterial* material_ = nullptr;
        ::physx::PxConvexMesh* wheel_ = nullptr;
        PhysxWorld::SubstepHandle before_ = 0, after_ = 0;
        BuggyDynamics::Ray ray_;
        Vector3 going_, turning_;// what the actor was sent off with
        Buggy::Pose earlier_, later_;

        // What a wheel finds: everything but the car itself, other vehicles, and what is too light.
        struct Ground: ::physx::PxQueryFilterCallback {
            const ::physx::PxRigidActor* self = nullptr;
            bool light = false;// only what is too light, then

            static bool isLight(const ::physx::PxRigidActor& actor) {
                const auto* body = actor.is<::physx::PxRigidBody>();
                return body && !(body->getRigidBodyFlags() & ::physx::PxRigidBodyFlag::eKINEMATIC) && body->getMass() < lightest;
            }
            ::physx::PxQueryHitType::Enum preFilter(const ::physx::PxFilterData&, const ::physx::PxShape* shape,
                                                    const ::physx::PxRigidActor* actor, ::physx::PxHitFlags&) override {
                using namespace ::physx;
                if (actor == self || shape->getFlags() & PxShapeFlag::eTRIGGER_SHAPE) return PxQueryHitType::eNONE;
                if (shape->getQueryFilterData().word3 & kVehicleChassisQueryBit) return PxQueryHitType::eNONE;
                if (isLight(*actor) != light) return PxQueryHitType::eNONE;
                return light ? PxQueryHitType::eTOUCH : PxQueryHitType::eBLOCK;
            }
            ::physx::PxQueryHitType::Enum postFilter(const ::physx::PxFilterData&, const ::physx::PxQueryHit&,
                                                     const ::physx::PxShape*, const ::physx::PxRigidActor*) override {
                return ::physx::PxQueryHitType::eBLOCK;
            }
        };

        std::optional<BuggyDynamics::Hit> look(const Vector3& from, const Vector3& way, float distance) {

            using namespace ::physx;
            Ground ground;
            ground.self = actor_;
            PxRaycastBuffer hit;
            const PxQueryFilterData filter(PxQueryFlag::eSTATIC | PxQueryFlag::eDYNAMIC | PxQueryFlag::ePREFILTER);
            if (!world_->scene().raycast(toPxVec3(from), toPxVec3(way), distance, hit, PxHitFlag::ePOSITION | PxHitFlag::eNORMAL | PxHitFlag::eFACE_INDEX, filter, &ground) || !hit.hasBlock) return std::nullopt;

            BuggyDynamics::Hit out{hit.block.distance, fromPxVec3(hit.block.normal)};
            // as slippery as its material is beside the world's own
            if (const auto* material = static_cast<const PxMaterial*>(hit.block.shape->getMaterialFromInternalFaceIndex(hit.block.faceIndex))) {
                out.grip = std::clamp(material->getDynamicFriction() / std::max(world_->defaultMaterial().getDynamicFriction(), 0.01f), 0.02f, 1.2f);
            }
            if (auto* body = hit.block.actor->is<PxRigidBody>()) {
                out.velocity = fromPxVec3(PxRigidBodyExt::getVelocityAtPos(*body, hit.block.position));
                if (!(body->getRigidBodyFlags() & PxRigidBodyFlag::eKINEMATIC)) out.body = body;
            }
            return out;
        }

        [[nodiscard]] Vector3 middle() const {
            Vector3 m = kMass;
            return m.applyQuaternion(model_.body.rotation).add(model_.body.position);
        }

        void drive(float dt) {

            using namespace ::physx;
            auto& b = model_.body;
            const auto from = actor_->getGlobalPose();
            b.position = fromPxVec3(from.p);
            b.rotation = fromPxQuat(from.q);
            const Vector3 start = middle();

            model_.step(dt, input, ray_);
            for (const auto& w : model_.wheels()) {// what they stand on feels it
                auto* body = static_cast<PxRigidBody*>(w.body);
                if (!body || !w.grounded) continue;
                Vector3 push = w.push;
                push.clampLength(0.f, 4.f * body->getMass());
                PxRigidBodyExt::addForceAtPos(*body, toPxVec3(push), toPxVec3(w.contact), PxForceMode::eIMPULSE);
            }
            knock(dt);

            // The model has moved it already. PhysX does so again, in one stride and round what is in the way.
            going_ = (middle() - start) * (1.f / dt);
            PxQuat turned = toPxQuat(b.rotation) * from.q.getConjugate();
            if (turned.w < 0.f) turned = -turned;
            PxReal angle = 0.f;
            PxVec3 axis(1.f, 0.f, 0.f);
            turned.toRadiansAndUnitAxis(angle, axis);
            turning_ = fromPxVec3(axis * (angle / dt));
            actor_->setLinearVelocity(toPxVec3(going_));
            actor_->setAngularVelocity(toPxVec3(turning_));
        }

        void take(float) {

            auto& b = model_.body;
            b.velocity = b.velocity + (fromPxVec3(actor_->getLinearVelocity()) - going_);
            b.spin = b.spin + (fromPxVec3(actor_->getAngularVelocity()) - turning_);
            const auto pose = actor_->getGlobalPose();
            b.position = fromPxVec3(pose.p);
            b.rotation = fromPxQuat(pose.q);
            earlier_ = later_;
            later_ = model_.pose();
        }

        // The wheels against what they do not climb.
        void knock(float dt) {

            using namespace ::physx;
            auto& b = model_.body;
            const PxTransform car = toPxTransform(b.position, b.rotation);
            const PxConvexMeshGeometry round(wheel_);
            Ground light;
            light.self = actor_;
            light.light = true;
            for (int i = 0; i < 4; ++i) {
                const auto& w = model_.wheels()[i];
                const Vector3 hub(i % 2 ? -kHubAside : kHubAside, Buggy::hubHeight + w.lift, (i < 2 ? 0.5f : -0.5f) * Buggy::wheelbase);
                const PxTransform at = car * PxTransform(toPxVec3(hub), PxQuat(w.steer, PxVec3(0.f, 1.f, 0.f)));
                std::array<PxOverlapHit, 16> found;
                PxOverlapBuffer hits(found.data(), static_cast<PxU32>(found.size()));
                const PxQueryFilterData filter(PxQueryFlag::eDYNAMIC | PxQueryFlag::ePREFILTER | PxQueryFlag::eNO_BLOCK);
                world_->scene().overlap(round, at, hits, filter, &light);
                for (PxU32 k = 0; k < hits.getNbTouches(); ++k) {
                    const auto& hit = hits.getTouch(k);
                    auto* body = hit.actor->is<PxRigidBody>();
                    PxVec3 way;
                    PxReal deep = 0.f;
                    if (!body || !PxGeometryQuery::computePenetration(way, deep, hit.shape->getGeometry(), PxShapeExt::getGlobalPose(*hit.shape, *hit.actor), round, at)) continue;

                    const PxVec3 where = at.p + way * std::min(BuggyDynamics::rollingRadius, (PxShapeExt::getWorldBounds(*hit.shape, *hit.actor).getCenter() - at.p).magnitude());
                    // the tread there, which goes on and turns
                    const PxVec3 axle = at.q.rotate(PxVec3(1.f, 0.f, 0.f)), arm = where - at.p;
                    const PxVec3 tread = toPxVec3(b.velocity) + toPxVec3(b.spin).cross(at.p - toPxVec3(middle())) + axle.cross(arm) * w.speed;
                    const PxVec3 past = PxRigidBodyExt::getVelocityAtPos(*body, where) - tread;
                    const float away = std::min(deep / dt * 0.4f, 2.5f) - past.dot(way);
                    if (away <= 0.f) continue;
                    PxVec3 rub = past - way * past.dot(way);
                    if (const float s = rub.magnitude(); s > 1e-3f) rub *= std::min(0.5f * away, s) / s;
                    const PxVec3 push = (way * away - rub) * body->getMass();
                    PxRigidBodyExt::addForceAtPos(*body, push, where, PxForceMode::eIMPULSE);
                    b.velocity = b.velocity - fromPxVec3(push) * (1.f / Buggy::mass);
                }
            }
        }
    };

}// namespace threepp::vehicle

#endif//THREEPP_BUGGYPHYSICS_HPP
