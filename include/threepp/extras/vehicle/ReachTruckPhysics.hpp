// Drives a ReachTruck in a PhysxWorld, where it takes up what its forks are under.
//
//     auto truck = vehicle::ReachTruck::create();
//     scene->add(truck);
//
//     vehicle::ReachTruckPhysics drive(world, *truck);
//     drive.place({4.f, 0.f, 0.f});
//
//     // every frame
//     drive.input.speed = 1.f;
//     drive.input.lift = 2.f;
//     world.step(dt);
//     drive.update();
//
// ReachTruckPilot.hpp has a driver for it.
//
// The mast, the carriage and the forks are links of an articulation, each moved by a drive that can give no more
// force than its cylinder. Nothing holds a pallet but its weight and the friction of the forks: it can be pushed,
// dropped, or too heavy to lift. The wheels carry the truck without friction, and what a tyre does along the
// floor is a force on the whole of it, no greater than its grip.

#ifndef THREEPP_REACHTRUCKPHYSICS_HPP
#define THREEPP_REACHTRUCKPHYSICS_HPP

#include "threepp/extras/physx/PhysxWorld.hpp"
#include "threepp/extras/vehicle/ReachTruck.hpp"
#include "threepp/extras/vehicle/ReachTruckPilot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace threepp::vehicle {

    class ReachTruckPhysics {

    public:
        ReachTruck::Controls input;

        // The truck, which update() moves, is to be a child of the scene, or of something at the origin.
        ReachTruckPhysics(PhysxWorld& world, ReachTruck& truck): world_(&world), alive_(world.lifetime()), truck_(&truck) {

            using namespace ::physx;
            auto& physics = world.physics();
            wheels_ = physics.createMaterial(0.f, 0.f, 0.f);
            wheels_->setFrictionCombineMode(PxCombineMode::eMIN);
            wheels_->setRestitutionCombineMode(PxCombineMode::eMIN);
            steel_ = physics.createMaterial(0.35f, 0.3f, 0.f);
            forks_ = physics.createMaterial(0.55f, 0.5f, 0.f);

            art_ = physics.createArticulationReducedCoordinate();
            if (!art_) throw std::runtime_error("ReachTruckPhysics: could not create the articulation");
            art_->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION, true);
            art_->setArticulationFlag(PxArticulationFlag::eDRIVE_LIMITS_ARE_FORCES, true);
            art_->setSolverIterationCounts(96, 4);

            const auto start = truck.quaternion;
            const PxTransform at = toPxTransform(truck.position, start);
            const auto c = truck.colliders();
            chassis_ = link(nullptr, at, 2450.f, {0.f, 0.52f, -1.02f}, {1.1f, 0.9f, 1.4f});
            attach(*chassis_, c.body, *steel_);
            for (const auto& [x, z, r] : {std::array{-0.5525f, 0.f, T::loadWheelRadius}, std::array{0.5525f, 0.f, T::loadWheelRadius}, std::array{T::driveAside, -T::wheelbase, T::driveWheelRadius}, std::array{0.40f, -T::wheelbase, 0.09f}}) {
                PxShape* s = physics.createShape(PxSphereGeometry(r), *wheels_, true);
                s->setLocalPose(PxTransform(PxVec3(x, r, z)));
                chassis_->attachShape(*s);
                s->release();
            }
            mast_ = link(chassis_, at, 500.f, {0.f, 1.35f, -0.73f}, {0.8f, 2.7f, 0.2f});
            attach(*mast_, c.mast, *steel_);
            attach(*mast_, c.middle, *steel_, &middle_);
            attach(*mast_, c.inner, *steel_, &inner_);
            carriage_ = link(mast_, at, kCarriage, {0.f, 0.40f, -0.60f}, {0.75f, 0.6f, 0.15f});
            attach(*carriage_, c.carriage, *steel_);
            shifter_ = link(carriage_, at, kShifter, {0.f, 0.32f, -0.52f}, {0.7f, 0.45f, 0.08f});
            forkLink_ = link(shifter_, at, kForks, {0.f, 0.12f, -0.12f}, {0.5f, 0.25f, 1.0f});
            attach(*forkLink_, c.forks, *forks_);

            joint(*mast_, {0.f, 0.f, 1.f}, PxVec3(0.f), true, 0.f, T::reach, 1.5e6f, 9e4f, 3e4f);
            joint(*carriage_, {0.f, 1.f, 0.f}, PxVec3(0.f), true, 0.f, truck.params().lift, kLiftStiffness, 1.2e5f, kLiftMost * kGravity);
            joint(*shifter_, {1.f, 0.f, 0.f}, PxVec3(0.f), true, -T::sideshift, T::sideshift, 1.5e6f, 7e4f, 1.2e4f);
            joint(*forkLink_, {-1.f, 0.f, 0.f}, {0.f, T::tiltAxleY, T::tiltAxleZ}, false, -T::tiltForward, T::tiltBack, 4e6f, 1e5f, 2.6e4f);

            world.scene().addArticulation(*art_);
            world.bind(truck, *chassis_);
            before_ = world.onPreSubstep([this](float dt) { drive(dt); });
            after_ = world.onPostSubstep([this](float dt) { take(dt); });
            place(truck.position, 2.f * std::atan2(start.y, start.w));
        }

        ReachTruckPhysics(const ReachTruckPhysics&) = delete;
        ReachTruckPhysics& operator=(const ReachTruckPhysics&) = delete;

        ~ReachTruckPhysics() {

            if (alive_.expired()) return;// the world is gone, and all that was in it
            world_->removeSubstepCallback(before_);
            world_->removeSubstepCallback(after_);
            for (auto* l : {chassis_, mast_, carriage_, shifter_, forkLink_}) world_->forgetActor(*l);
            world_->scene().removeArticulation(*art_);
            art_->release();
            for (auto* m : {wheels_, steel_, forks_}) m->release();
        }

        // Puts it on the floor there, at rest and with its forks let down. What is on them stays behind.
        void place(const Vector3& position, float heading = 0.f) {

            using namespace ::physx;
            input = {};
            at_ = {};
            speed_ = steer_ = weighed_ = 0.f;
            held_ = false;
            Quaternion q;
            q.setFromAxisAngle({0.f, 1.f, 0.f}, heading);
            art_->setRootGlobalPose(toPxTransform(position, q), true);
            art_->setRootLinearVelocity(PxVec3(0.f));
            art_->setRootAngularVelocity(PxVec3(0.f));
            for (auto* l : {mast_, carriage_, shifter_, forkLink_}) {
                auto* j = l->getInboundJoint();
                j->setJointPosition(axisOf(*l), 0.f);
                j->setJointVelocity(axisOf(*l), 0.f);
            }
            art_->updateKinematic(PxArticulationKinematicFlag::ePOSITION | PxArticulationKinematicFlag::eVELOCITY);
            // anew, so that nothing is shown between where it was and here
            world_->unbind(*truck_);
            world_->bind(*truck_, *chassis_);
            pose_ = {};
            stages();
            earlier_ = later_ = pose_;
            truck_->position.copy(position);
            truck_->quaternion.copy(q);
            truck_->pose(pose_);
        }

        // After the world's step(), which has moved the truck: shows where its mast, its forks and its wheels are.
        void update() {

            const float t = world_->interpolation();
            auto pose = later_;
            const auto mixed = [t](float a, float b) { return math::lerp(a, b, t); };
            const auto turned = [t](float a, float b) { return a + std::remainder(b - a, math::TWO_PI) * t; };
            pose.steer = mixed(earlier_.steer, later_.steer);
            pose.reach = mixed(earlier_.reach, later_.reach);
            pose.lift = mixed(earlier_.lift, later_.lift);
            pose.shift = mixed(earlier_.shift, later_.shift);
            pose.tilt = mixed(earlier_.tilt, later_.tilt);
            pose.roll = turned(earlier_.roll, later_.roll);
            for (int i = 0; i < 2; ++i) pose.loadRoll[i] = turned(earlier_.loadRoll[i], later_.loadRoll[i]);
            truck_->pose(pose);
        }

        // As of the latest substep, whatever update() shows between two.
        [[nodiscard]] const ReachTruck::Pose& pose() const { return later_; }
        [[nodiscard]] Vector3 position() const { return fromPxVec3(chassis_->getGlobalPose().p); }
        [[nodiscard]] float heading() const {
            const auto z = chassis_->getGlobalPose().q.getBasisVector2();
            return std::atan2(z.x, z.z);
        }
        [[nodiscard]] float speed() const { return speed_; }// of the drive wheel
        // For ReachTruckPilot::step().
        [[nodiscard]] ReachTruckPilot::State state() const { return {position(), heading(), speed_, later_}; }
        // What its pilot sees of the world's bodies. Not to be used once this is gone.
        [[nodiscard]] ReachTruckPilot::Eyes eyes() const {

            using namespace ::physx;
            ReachTruckPilot::Eyes out;
            out.pallet = [this](const Vector3& place) -> std::optional<Matrix4> {
                const PxVec3 p = toPxVec3(place);
                const PxRigidActor* nearest = nullptr;
                float best = 0.35f;
                for (const auto* a : touched({0.3f, 0.12f, 0.3f}, PxTransform(p + PxVec3(0.f, 0.10f, 0.f)))) {
                    const PxVec3 off = a->getGlobalPose().p - p;
                    if (off.y > 0.12f) continue;// loose goods on it
                    if (const float d = off.magnitude(); d < best) {
                        best = d;
                        nearest = a;
                    }
                }
                if (!nearest) return std::nullopt;
                const auto pose = nearest->getGlobalPose();
                Matrix4 m;
                m.compose(fromPxVec3(pose.p), fromPxQuat(pose.q), {1.f, 1.f, 1.f});
                return m;
            };
            out.free = [this](const Matrix4& frame, const Vector3& size) {
                Vector3 position, scale;
                Quaternion rotation;
                frame.decompose(position, rotation, scale);
                const auto here = chassis_->getGlobalPose();
                const PxVec3 carried(later_.shift, later_.lift + T::forkLow - 0.10f, T::forkFace + later_.reach + 0.62f);
                for (const auto* a : touched(toPxVec3(size) * 0.5f, toPxTransform(position, rotation))) {
                    const PxVec3 off = here.transformInv(a->getGlobalPose().p) - carried;
                    const bool pallet = std::abs(off.y) <= 0.12f && std::hypot(off.x, off.z) <= 0.35f;
                    // Or loose goods on it, which it holds with its shorter side across.
                    const bool goods = off.y > 0.12f && off.y < 2.f && std::abs(off.x) < 0.45f && std::abs(off.z) < 0.65f;
                    if (!pallet && !goods) return false;
                }
                return true;
            };
            return out;
        }

        // kg on the forks, as the pressure in the cylinder tells it: about, and while they do not move.
        [[nodiscard]] float load() const { return std::max(weighed_, 0.f); }

        [[nodiscard]] ReachTruck& truck() const { return *truck_; }
        [[nodiscard]] ::physx::PxArticulationLink& chassis() const { return *chassis_; }
        [[nodiscard]] ::physx::PxArticulationLink& forks() const { return *forkLink_; }
        [[nodiscard]] ::physx::PxArticulationReducedCoordinate& articulation() const { return *art_; }

    private:
        using T = ReachTruck;
        static constexpr float kGravity = 9.81f;
        static constexpr float kCarriage = 180.f, kShifter = 40.f, kForks = 130.f, kLifted = kCarriage + kShifter + kForks;
        static constexpr float kLiftMost = kLifted + 1.15f * T::capacity;// kg that its cylinder can hold
        static constexpr float kLiftStiffness = 4e6f;
        static constexpr float kGrip = 0.55f;

        // Something that goes to where it is told, no faster than it can.
        struct Mover {
            float at = 0.f, speed = 0.f;

            void go(float to, float top, float gain, float dt) {
                const float left = to - at;
                // as fast as still lets it stop there
                const float want = std::copysign(std::min(top, std::sqrt(2.f * gain * std::abs(left))), left);
                speed += std::clamp(want - speed, -gain * dt, gain * dt);
                if (std::abs(left) < 1e-4f + std::abs(speed) * dt && std::abs(speed) <= 2.f * gain * dt) {
                    at = to;
                    speed = 0.f;
                } else {
                    at += speed * dt;
                }
            }
        };
        struct Movers {
            Mover reach, lift, shift, tilt;
        };

        PhysxWorld* world_;
        std::weak_ptr<void> alive_;
        ReachTruck* truck_;
        ::physx::PxMaterial *wheels_ = nullptr, *steel_ = nullptr, *forks_ = nullptr;
        ::physx::PxArticulationReducedCoordinate* art_ = nullptr;
        ::physx::PxArticulationLink *chassis_ = nullptr, *mast_ = nullptr, *carriage_ = nullptr, *shifter_ = nullptr, *forkLink_ = nullptr;
        std::vector<std::pair<::physx::PxShape*, ::physx::PxTransform>> middle_, inner_;
        PhysxWorld::SubstepHandle before_{}, after_{};
        Movers at_;
        float speed_ = 0.f, steer_ = 0.f, weighed_ = 0.f;
        bool held_ = false;// it stands, and is to stay there
        Vector3 stood_;
        float faced_ = 0.f;
        ReachTruck::Pose pose_, earlier_, later_;

        // The bodies that can move and that touch a box, but for the truck itself.
        [[nodiscard]] std::vector<::physx::PxRigidActor*> touched(const ::physx::PxVec3& half, const ::physx::PxTransform& at) const {

            using namespace ::physx;
            std::array<PxOverlapHit, 64> hits;
            PxOverlapBuffer found(hits.data(), static_cast<PxU32>(hits.size()));
            world_->scene().overlap(PxBoxGeometry(half), at, found, PxQueryFilterData(PxQueryFlag::eDYNAMIC | PxQueryFlag::eNO_BLOCK));
            std::vector<PxRigidActor*> out;
            for (PxU32 i = 0; i < found.getNbTouches(); ++i) {
                auto* a = found.getTouch(i).actor;
                if (auto* l = a->is<PxArticulationLink>(); l && &l->getArticulation() == art_) continue;
                if (std::find(out.begin(), out.end(), a) == out.end()) out.push_back(a);
            }
            return out;
        }

        static ::physx::PxArticulationAxis::Enum axisOf(const ::physx::PxArticulationLink& l) {
            return l.getInboundJoint()->getJointType() == ::physx::PxArticulationJointType::ePRISMATIC ? ::physx::PxArticulationAxis::eX : ::physx::PxArticulationAxis::eTWIST;
        }

        // Every link stands where the truck does while its joint is at 0. Its inertia is that of a box.
        ::physx::PxArticulationLink* link(::physx::PxArticulationLink* to, const ::physx::PxTransform& at, float mass, const ::physx::PxVec3& middle, const ::physx::PxVec3& size) {
            auto* l = art_->createLink(to, at);
            if (!l) throw std::runtime_error("ReachTruckPhysics: could not create a link");
            l->setMass(mass);
            l->setCMassLocalPose(::physx::PxTransform(middle));
            const ::physx::PxVec3 q = size.multiply(size);
            l->setMassSpaceInertiaTensor(::physx::PxVec3(q.y + q.z, q.x + q.z, q.x + q.y) * (mass / 12.f));
            l->setLinearDamping(0.f);
            l->setAngularDamping(0.f);
            return l;
        }

        void attach(::physx::PxArticulationLink& to, const std::vector<industrial::ColliderBox>& boxes, const ::physx::PxMaterial& material,
                    std::vector<std::pair<::physx::PxShape*, ::physx::PxTransform>>* moved = nullptr) {
            using namespace ::physx;
            for (const auto& b : boxes) {
                PxShape* s = world_->physics().createShape(PxBoxGeometry(0.5f * b.size.x, 0.5f * b.size.y, 0.5f * b.size.z), material, true);
                const PxTransform local = toPxTransform(b.center, b.rotation);
                s->setLocalPose(local);
                to.attachShape(*s);
                if (moved) moved->emplace_back(s, local);
                s->release();
            }
        }

        static void joint(::physx::PxArticulationLink& l, const ::physx::PxVec3& axis, const ::physx::PxVec3& at, bool slides, float from, float to, float stiffness, float damping, float force) {
            using namespace ::physx;
            auto* j = l.getInboundJoint();
            j->setJointType(slides ? PxArticulationJointType::ePRISMATIC : PxArticulationJointType::eREVOLUTE);
            const auto a = slides ? PxArticulationAxis::eX : PxArticulationAxis::eTWIST;
            const PxTransform frame(at, PxShortestRotation(PxVec3(1.f, 0.f, 0.f), axis));
            j->setParentPose(frame);
            j->setChildPose(frame);
            j->setMotion(a, PxArticulationMotion::eLIMITED);
            j->setLimitParams(a, PxArticulationLimit(from - 0.002f, to + 0.002f));
            j->setDriveParams(a, PxArticulationDrive(stiffness, damping, force));
            j->setFrictionCoefficient(0.f);
        }

        void stages() {
            const auto s = truck_->stages(pose_.lift);
            for (auto& [shape, local] : middle_) shape->setLocalPose(::physx::PxTransform(local.p + ::physx::PxVec3(0.f, s.middle, 0.f), local.q));
            for (auto& [shape, local] : inner_) shape->setLocalPose(::physx::PxTransform(local.p + ::physx::PxVec3(0.f, s.inner, 0.f), local.q));
        }

        void drive(float dt) {

            using namespace ::physx;
            // --- the mast and the forks
            const auto go = [&](PxArticulationLink& l, Mover& m, float to, float from, float end, float top, float gain) {
                m.go(std::clamp(to, from, end), top, gain, dt);
                // no further ahead of what it moves than takes all of its force, for what holds that back may give way
                const float is = l.getInboundJoint()->getJointPosition(axisOf(l));
                m.at = std::clamp(m.at, is - 0.03f, is + 0.03f);
                l.getInboundJoint()->setDriveTarget(axisOf(l), m.at);
                l.getInboundJoint()->setDriveVelocity(axisOf(l), m.speed);
            };
            const float heavy = std::clamp(load() / T::capacity, 0.f, 1.f);
            go(*mast_, at_.reach, input.reach, 0.f, T::reach, 0.24f, 0.35f);
            go(*carriage_, at_.lift, input.lift, 0.f, truck_->params().lift, input.lift > at_.lift.at ? 0.60f - 0.22f * heavy : 0.52f, 0.5f);
            go(*shifter_, at_.shift, input.shift, -T::sideshift, T::sideshift, 0.06f, 0.15f);
            go(*forkLink_, at_.tilt, input.tilt, -T::tiltForward, T::tiltBack, 0.05f, 0.15f);

            // --- the drive wheel: slower with the mast up, and while it is turned
            const float most = std::min(T::topSpeed - 1.7f * std::abs(std::sin(steer_)), math::lerp(T::topSpeed, 0.9f, std::clamp((pose_.lift - 0.3f) / 1.2f, 0.f, 1.f)));
            const float want = std::clamp(input.speed, -most, most);
            const bool slower = std::abs(want) < std::abs(speed_) || want * speed_ < 0.f;
            speed_ += std::clamp(want - speed_, (slower ? -1.5f : -0.9f) * dt, (slower ? 1.5f : 0.9f) * dt);
            steer_ += std::clamp(std::clamp(input.steer, -2.1f, 2.1f) - steer_, -1.8f * dt, 1.8f * dt);
            pose_.brake = slower && std::abs(speed_) > 0.05f ? 1.f : 0.f;

            // --- the tyres: the load wheels go straight on, the drive wheel the way that it is turned
            const PxTransform here = chassis_->getGlobalPose();
            PxVec3 ahead = here.q.getBasisVector2();
            ahead = PxVec3(ahead.x, 0.f, ahead.z).getNormalized();
            const PxVec3 left(ahead.z, 0.f, -ahead.x);
            float spin = -speed_ * std::sin(steer_) / T::wheelbase;
            float forward = speed_ * std::cos(steer_) + spin * T::driveAside, aside = 0.f;
            const float facing = std::atan2(ahead.x, ahead.z);
            if (std::abs(speed_) < 1e-3f && std::abs(want) < 1e-3f) {
                if (!held_) {
                    held_ = true;
                    stood_.set(here.p.x, 0.f, here.p.z);
                    faced_ = facing;
                }
                const PxVec3 off(stood_.x - here.p.x, 0.f, stood_.z - here.p.z);
                forward = std::clamp(4.f * off.dot(ahead), -0.05f, 0.05f);
                aside = std::clamp(4.f * off.dot(left), -0.05f, 0.05f);
                spin = std::clamp(4.f * std::remainder(faced_ - facing, math::TWO_PI), -0.05f, 0.05f);
            } else {
                held_ = false;
            }
            PxVec3 middle(0.f);
            float mass = 0.f;
            for (auto* l : {chassis_, mast_, carriage_, shifter_, forkLink_}) {
                const float m = l->getMass();
                middle += (l->getGlobalPose().transform(l->getCMassLocalPose()).p) * m;
                mass += m;
            }
            middle /= mass;
            const PxVec3 mine = here.transform(chassis_->getCMassLocalPose()).p;
            const PxVec3 arm(middle.x - here.p.x, 0.f, middle.z - here.p.z);
            // its own there, and not that of the mast as well: else it would creep the other way when that rolls
            const float turns = chassis_->getAngularVelocity().y;
            const PxVec3 velocity = chassis_->getLinearVelocity() + PxVec3(turns * (middle.z - mine.z), 0.f, -turns * (middle.x - mine.x));
            const PxVec3 wanted = ahead * forward + left * aside + PxVec3(spin * arm.z, 0.f, -spin * arm.x);
            PxVec3 force = PxVec3(wanted.x - velocity.x, 0.f, wanted.z - velocity.z) * (0.6f * mass / dt);
            const float grip = kGrip * mass * kGravity;
            if (const float f = force.magnitude(); f > grip) force *= grip / f;
            const float inertia = mass * 0.75f;
            float torque = (spin - turns) * 0.6f * inertia / dt;
            torque = std::clamp(torque, -0.8f * grip, 0.8f * grip);
            // at the floor, so that it leans on its wheels
            const PxVec3 at(middle.x, here.p.y, middle.z);
            chassis_->addForce(force, PxForceMode::eFORCE);
            chassis_->addTorque((at - mine).cross(force) + PxVec3(0.f, torque, 0.f), PxForceMode::eFORCE);
            art_->wakeUp();
        }

        void take(float dt) {

            const auto of = [](const ::physx::PxArticulationLink& l) { return l.getInboundJoint()->getJointPosition(axisOf(l)); };
            earlier_ = later_;
            pose_.reach = of(*mast_);
            pose_.lift = of(*carriage_);
            pose_.shift = of(*shifter_);
            pose_.tilt = of(*forkLink_);
            pose_.steer = steer_;
            pose_.roll = std::remainder(pose_.roll + speed_ * dt / T::driveWheelRadius, math::TWO_PI);
            const auto here = chassis_->getGlobalPose();
            const auto v = here.q.rotateInv(chassis_->getLinearVelocity()), w = chassis_->getAngularVelocity();
            // of the origin: the velocity is that of the chassis' centre of mass
            const auto c = chassis_->getCMassLocalPose().p;
            const float forward = v.z + w.y * c.x;
            for (int i = 0; i < 2; ++i) {
                const float x = i ? -0.5525f : 0.5525f;
                pose_.loadRoll[i] = std::remainder(pose_.loadRoll[i] + (forward - w.y * x) * dt / T::loadWheelRadius, math::TWO_PI);
            }
            if (std::abs(carriage_->getInboundJoint()->getJointVelocity(axisOf(*carriage_))) < 0.005f) {
                const float now = std::min(kLiftStiffness * (at_.lift.at - pose_.lift) / kGravity, kLiftMost) - kLifted;
                weighed_ += (now - weighed_) * std::min(4.f * dt, 1.f);
            }
            pose_.load = load();
            stages();
            later_ = pose_;
        }
    };

}// namespace threepp::vehicle

#endif//THREEPP_REACHTRUCKPHYSICS_HPP
