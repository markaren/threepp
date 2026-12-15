
#ifndef THREEPP_PHYSX_VEHICLE_BASE_HPP
#define THREEPP_PHYSX_VEHICLE_BASE_HPP

#include "threepp/extras/physx/PhysxWorld.hpp"

#include <PxPhysicsAPI.h>
#include <vehicle2/PxVehicleAPI.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace threepp {

    // Bit set in the QUERY filter data (word3) of every PhysxVehicle chassis
    // shape. The wheels' road queries reject the shapes that carry it (see
    // PhysxVehicleBaseSettings::wheelsHitOtherVehicles). Query filter data is
    // separate from the simulation filter data kContactReportFilterBit lives
    // in, so chassis-vs-chassis contacts are untouched; and PhysX compares a
    // shape's query filter data only for queries whose own filter data is
    // non-zero, which no threepp query is (the vehicles' included), so a
    // scene query that does not ask for this bit sees a chassis as before.
    inline constexpr ::physx::PxU32 kVehicleChassisQueryBit = 1u << 31;

    // Drive-agnostic tuning shared by PhysxVehicle (direct drive) and
    // PhysxVehicleEngineDrive. The defaults are the direct-drive tuning;
    // PhysxVehicleEngineDrive::Settings overrides several of them in its
    // constructor. SI units: meters, kg, seconds.
    struct PhysxVehicleBaseSettings {
        // Chassis box dimensions (meters).
        float chassisWidth = 1.8f;
        float chassisHeight = 1.0f;
        float chassisLength = 4.5f;

        // Chassis mass (kg). Inertia computed from a box of these dims and this mass.
        float chassisMass = 1500.f;

        // The chassis' moments of inertia (kg m^2) about its lateral (x), vertical
        // (y) and longitudinal (z) axes through the centre of mass, in place of the
        // box's. All zero (the default) keeps the box's. The box is a collider
        // first: kept within the wheelbase, so that a nose-down chassis cannot dig
        // its front edge into the face of the next bump before the tyre climbs it,
        // its inertia is a short box's, well under a real car's, whose engine and
        // people sit near its ends.
        Vector3 chassisInertia{0, 0, 0};

        // Wheel geometry (meters / kg).
        float wheelRadius = 0.4f;
        float wheelHalfWidth = 0.15f;
        float wheelMass = 25.f;

        // Track + wheelbase (defaults derived from chassis dims). Track is X-spread,
        // wheelbase is Z-spread between the two axles.
        float trackWidth = 1.6f;
        float wheelbase = 2.8f;

        // Suspension travel distance (meters), spring stiffness (N/m), damping (Ns/m).
        float suspensionTravelDist = 0.3f;
        float suspensionStiffness = 35'000.f;
        float suspensionDamping = 4500.f;

        // Vertical offset (chassis frame) of suspension attachment - the wheel pose
        // at maximum compression. Negative => below chassis center.
        float suspensionAttachmentY = -0.4f;

        // Where the tyre forces act on the chassis: this high (m) over the
        // wheel's contact patch, at every jounce. Negative (the default) keeps
        // PhysX's own point, the suspension attachment: the wheel's centre at
        // full compression.
        //
        // The height is a roll centre. A lateral tyre force F acting h under the
        // centre of mass rolls the body by F * h on the springs; acting above it,
        // it rolls the body INTO the turn and moves load onto the inside wheels.
        // PhysX's own point sits above the centre of mass whenever the travel is
        // long or the centre of mass is low: with a 0.40 m wheel, 0.46 m of
        // travel, 0.16 m of it taken at rest and the centre of mass 0.56 m up, the
        // attachment is 0.14 m over it. A car like that leans in and never rolls
        // over, and braking lifts its nose. 0.1 to 0.3 is where a double
        // wishbone's roll centre sits; 0 is the contact patch, every metre of the
        // centre of mass's height turned into roll.
        float tireForceHeight = -1.f;

        // Anti-roll bars (N/m of jounce difference across the axle; 0 = none,
        // the default). Each one is PhysX's: a torque on the chassis of about
        // stiffness * (jounce left - jounce right) * track, that resists the body
        // rolling on its springs without stiffening the ride over a bump both
        // wheels take. More of it at the front than the rear pushes the balance
        // toward understeer.
        float antiRollStiffnessFront = 0.f;
        float antiRollStiffnessRear = 0.f;

        // Brakes / steering.
        float maxBrakeTorque = 5000.f;// N*m at full brake, applied to all wheels
        float maxSteerAngleRad = 0.6f;// ~34 deg, applied to front wheels (must be <= PI)

        // Spawn pose.
        Vector3 spawnPosition{0, 1.0f, 0};
        Quaternion spawnRotation;

        // Drive layout: which wheels are driven (receive throttle / engine torque).
        // Default = rear-wheel drive.
        // Indices: 0 = front-right, 1 = front-left, 2 = rear-right, 3 = rear-left.
        std::array<bool, 4> drivenWheels{false, false, true, true};

        // Tire friction on the default ground material. PhysX scales the linear
        // tire forces by mu * load, so this is a hard ceiling on grip.
        float tireFriction = 1.5f;

        // Wheel spin damping (N*m*s/rad). Models engine braking + rolling
        // resistance; higher = car decelerates faster when coasting.
        float wheelDampingRate = 2.0f;

        // Linear/angular damping applied to the chassis actor. Linear models
        // aerodynamic drag; angular damps yaw oscillations after sharp turns.
        float chassisLinearDamping = 0.1f;
        float chassisAngularDamping = 0.5f;

        // Lateral cornering stiffness (N / rad of slip). Determines how quickly
        // the tire responds to steering. Realistic cars: 40k-150k.
        float lateralStiffness = 80'000.f;

        // Longitudinal stiffness (N / unit slip ratio). Determines how quickly
        // the tire responds to throttle/brake. Pre-friction-cap value.
        float longitudinalStiffness = 50'000.f;

        // Sticky tires: what holds a car that has come to rest. Once the tire's
        // speeds have stayed below `stickySpeedThreshold` for
        // `stickyTimeThreshold` seconds with no drive torque applied (or at
        // once, for a braked wheel that has locked), PhysX zeroes that tire's
        // slip, and with it the slip-based tire force (singular at v = 0), and
        // puts a velocity constraint on the contact patch instead.
        //
        // That constraint is a DAMPER, not a lock: an acceleration spring with
        // no stiffness (vehicleConstraintSolverPrep in
        // PxVehiclePhysXConstraintStates.h), so it decelerates the patch at
        // damping * v. Against a steady pull a (gravity on a grade: g * sin)
        // the car does not stop, it settles at v = a / damping. At PhysX's
        // stock damping of 1.0 that is 0.98 m/s on a 10 % grade, far above the
        // speed threshold, so a fully braked car ran away until the constraint
        // let go, was caught by the tire force, and was handed back: measured,
        // it backed down the grade at the threshold speed (0.7 km/h, 1.8 m in
        // 10 s), and slid 0.9 m sideways in 10 s parked across it.
        //
        // So there are two dampings. `stickyDampingHold` is stiff enough that
        // the car stands (measured on grades of 10 to 25 %: under 0.4 mm in a
        // minute once it has settled on its springs, and nothing once PhysX has
        // put the actor to sleep): it is used sideways always (a tire does not
        // roll sideways), and lengthways while a brake is applied.
        // `stickyDamping` is the soft one, lengthways with the brakes off: a
        // car let go on a grade rolls away, and on the flat it coasts to rest.
        // Neither acts above the speed threshold, so driving is untouched.
        //
        // On ground that itself moves (a deck, a platform) both directions
        // stay soft: the constraint pulls the patch towards rest in the WORLD,
        // not on the road, and the stiff one would nail the car to the world
        // while the ground left from under it.
        float stickySpeedThreshold = 0.2f;  // m/s; same as PhysX default
        float stickyTimeThreshold = 0.1f;   // s;   PhysX default is 1.0
        float stickyDamping = 1.0f;         // 1/s; PhysX default (1.0 lengthways, 0.1 sideways)
        float stickyDampingHold = 10'000.f; // 1/s

        // Vehicle sub-stepping. The wheel rotational dynamics — drive torque
        // fought by the slip-proportional tire force — form a stiff ODE. At a
        // 1/60 s timestep that ODE is numerically unstable at low speed: the
        // wheel spin oscillates (even reversing sign frame-to-frame) and the
        // tires report large spurious slip throughout ordinary acceleration.
        // The cure is to integrate the suspension/tire/drivetrain/wheel/rigid-
        // body components at a finer timestep via a PxVehicleComponentSequence
        // substep group (the road query + actor read/write stay at 1/60). The
        // instability is worst at low speed (the slip denominator is the
        // longitudinal speed), so use more substeps below a threshold and
        // fewer above — the same scheme as PhysX's SnippetVehicle2, with
        // higher counts to suit the larger 1/60 s timestep used here.
        unsigned subStepCountLowSpeed = 8; // below subStepThresholdSpeed
        unsigned subStepCountHighSpeed = 2;// at/above it
        float subStepThresholdSpeed = 6.f; // m/s (~22 km/h)

        // Tire-slip denominator floors (PxVehicleTireSlipParams). Slip is a
        // ratio whose denominator is the longitudinal speed:
        //   longitudinalSlip = (wheelω·r − v) / max(|v|, denom)
        //   lateralSlip      = atan(vLat / max(|v|, minLatSlipDenominator))
        // The floor keeps the quotient finite as v → 0. PhysX's stock active
        // floor (0.1) assumes a small timestep; at this demo's 1/60 s substep
        // it is far too small — during a wheel spinning up from rest the slip
        // explodes, the longitudinal force slams to the friction ceiling and
        // reverses every substep, and the tire "slips" all through ordinary
        // low-speed acceleration (the wheel-spin oscillation is plainly visible
        // in telemetry). A larger active floor matched to the timestep makes
        // the spin-up converge to its true ~few-percent slip. PhysX docs:
        // "Larger timesteps typically require larger values of
        // minActiveLongSlipDenominator." Passive/lateral keep PhysX defaults.
        float minLongSlipDenominatorActive = 2.0f; // PhysX default 0.1
        float minLongSlipDenominatorPassive = 4.0f;// PhysX default 4.0
        float minLatSlipDenominator = 1.0f;        // PhysX default 1.0

        // Whether this vehicle's wheels find road on ANOTHER vehicle's chassis.
        // Off: the wheel queries pass through every vehicle's chassis box, as
        // they always did through the car's own, and find the ground beneath.
        //
        // On, a wheel standing over a neighbour's chassis (two cars side by
        // side, one landing next to another) takes the roof for road. The
        // query starts at the wheel's mount, inside or just above that box, so
        // the suspension goes from droop to full compression in one step and
        // throws the car: the dune-buggy saw 40 m up and 58 rad/s of spin.
        // The other car does not feel any of it (PhysX puts no reaction on
        // what a wheel query hits), so it is not a car resting on a car
        // either. Chassis boxes still collide with chassis boxes either way:
        // that is what keeps two cars apart, and what a car landing on top of
        // another sits on. A single vehicle runs the same whichever way this
        // is set. Wheels are not collision shapes unless `wheelShapes` is on.
        bool wheelsHitOtherVehicles = false;

        // Whether each wheel is a collision shape against OTHER vehicles.
        // Off (the default): the wheels are suspension queries only, and pass
        // through other cars' wheels and bodies (two cars side by side touch
        // with their chassis boxes, wheels interleaved).
        //
        // On: each wheel gets a convex cylinder of wheelRadius x 2 *
        // wheelHalfWidth (16 sides, axle along the chassis' lateral axis) on
        // the chassis actor, moved to the wheel's suspension and steer pose
        // every step (without the spin, which a round wheel does not need).
        // It collides with other vehicles' wheel shapes and chassis boxes only
        // (kVehicleWheelFilterBit): never with the ground, a static, a prop or
        // a trigger, since the suspension owns the ground. It is no scene
        // query shape, so no wheel query (this vehicle's or another's) and no
        // raycast finds it. It is frictionless against what it touches (its
        // material combines friction by min), and the chassis' mass, centre of
        // mass and inertia are computed before it is switched on, so they are
        // unchanged. A contact watcher on the chassis actor (watchContacts,
        // ContactSensor) hears the wheels' contacts as the chassis'. A single
        // vehicle runs bit-identical with this on or off.
        bool wheelShapes = false;
    };

    // Drive-agnostic core of a 4-wheel vehicle built on PxVehicle2 components —
    // the shape PhysX's own snippet code uses (BaseVehicle/PhysXActorVehicle).
    // Creates its own PxRigidDynamic chassis + 4 wheel shapes, builds every
    // non-drivetrain param block, wires the component sequence, and steps via
    // PhysxWorld::onPreSubstep so the substep cadence stays in sync with PhysX.
    // The leaves differ only in the drive components: PhysxVehicle adds the
    // DirectDrive chain, PhysxVehicleEngineDrive the EngineDrive chain
    // (engine/clutch/gearbox/autobox/differential).
    //
    // Leaf contract: derive with your Settings type (a PhysxVehicleBaseSettings
    // subclass), build the drive-specific params in your constructor body, then
    // call completeSetup() — it wires the component sequence (via the virtual
    // addDrivetrainComponents(), which is why it cannot run from this base
    // constructor) and registers the step callback. Implement the ActorBegin /
    // ActorEnd data getters: their gearbox/engine slots differ per drive type.
    //
    // Frame convention is threepp-native: lng=+Z (forward), lat=+X (right), vrt=+Y (up).
    // SI units: meters, kg, seconds.
    template<class SettingsT>
    class PhysxVehicleBase
        : public ::physx::vehicle2::PxVehiclePhysXActorBeginComponent,
          public ::physx::vehicle2::PxVehiclePhysXRoadGeometrySceneQueryComponent,
          public ::physx::vehicle2::PxVehicleSuspensionComponent,
          public ::physx::vehicle2::PxVehicleTireComponent,
          public ::physx::vehicle2::PxVehicleWheelComponent,
          public ::physx::vehicle2::PxVehicleRigidBodyComponent,
          public ::physx::vehicle2::PxVehiclePhysXConstraintComponent,
          public ::physx::vehicle2::PxVehiclePhysXActorEndComponent {

    public:
        virtual ~PhysxVehicleBase() {
            // Unregister FIRST: stepCallback_ captures `this`, so a world that
            // kept calling it after the vehicle died would run stepVehicle() on
            // freed memory.
            if (world_ && stepHandle_) {
                world_->removeSubstepCallback(stepHandle_);
                stepHandle_ = 0;
            }

            if (constraintsCreated_) {
                ::physx::vehicle2::PxVehicleConstraintsDestroy(physxConstraints_);
                constraintsCreated_ = false;
            }
            if (chassisActor_) {
                chassisActor_->getScene()->removeActor(*chassisActor_);
                chassisActor_->release();
                chassisActor_ = nullptr;
            }
            if (wheelShapeMaterial_) {
                wheelShapeMaterial_->release();
                wheelShapeMaterial_ = nullptr;
            }
            if (initialised_) {
                ::physx::vehicle2::PxCloseVehicleExtension();
                initialised_ = false;
            }
        }

        PhysxVehicleBase(const PhysxVehicleBase&) = delete;
        PhysxVehicleBase& operator=(const PhysxVehicleBase&) = delete;

        // -- Inputs --

        void setThrottle(float v) { commands_.throttle = std::clamp(v, 0.f, 1.f); }
        void setBrake(float v) { commands_.brakes[0] = std::clamp(v, 0.f, 1.f); }
        void setSteer(float v) { commands_.steer = std::clamp(v, -1.f, 1.f); }

        // -- Road override (an external ground model under one wheel) --
        //
        // The wheels normally find ground by raycasting the PhysX scene. A caller
        // that owns a ground model PhysX knows nothing about — a deformable
        // terrain, a terramechanics soil model, a heightfield living on the GPU —
        // can hand the suspension its own road instead: a horizontal plane at
        // world height `height` carrying friction `mu`. The scene query still
        // runs every frame (it is the fallback under every wheel that has no
        // override), and the override is stamped over its result immediately
        // afterwards, before the suspension or the tire model read it.
        //
        // `height` is where the wheel's contact patch should sit — e.g. a soil
        // model's terrain grade minus its equilibrium sinkage, so the wheel rides
        // *in* the ground by exactly the sinkage the soil dictates. `mu` is the
        // friction the tire model gets there (2.0 is dry asphalt; wet clay ~0.25),
        // replacing the material-based friction lookup for that wheel.
        //
        // Set it per wheel, per frame; clearRoadOverride() gives the wheel back to
        // the scene query. Zero heap, no effect at all while no override is set.
        //
        // vRoad is the road surface's own vertical velocity under the wheel (m/s,
        // +up). A road profile rising under a wheel travelling at v on slope s
        // moves at v*s. CAVEAT, probe-verified on PhysX 5.x: the suspension state
        // update IGNORES the road velocity -- it reaches the tire slip terms only.
        // The damper measures against a motionless plane, bleeding
        // damping * v * slope from the REPORTED suspension force on every grade
        // (~1.6 kN/wheel at 25 km/h on 5 %); the suspension-limit constraint
        // quietly carries the difference, so the ride itself stays correct.
        // Do NOT compensate by pushing the chassis up externally: that unloads
        // the spring and corrupts suspensionForce() further (tried, measured).
        // A truthful per-wheel load on a moving road needs the constraint
        // impulses exposed as a readout -- future work. Until then, treat
        // suspensionForce() on grades as biased low by damping * vRoad.
        void setRoadOverride(int wheel, float height, float mu, float vRoad = 0.f) {
            checkWheelIndex(wheel);
            auto& o = roadOverrides_[static_cast<std::size_t>(wheel)];
            o.active = true;
            o.height = height;
            o.friction = mu;
            o.vRoad = vRoad;
        }

        void clearRoadOverride(int wheel) {
            checkWheelIndex(wheel);
            roadOverrides_[static_cast<std::size_t>(wheel)].active = false;
        }

        bool roadOverrideActive(int wheel) const {
            checkWheelIndex(wheel);
            return roadOverrides_[static_cast<std::size_t>(wheel)].active;
        }

        // -- External wheel torque (an external contact model drives the spin) --
        //
        // With a road override at mu = 0 the PhysX tire develops no force and no
        // torque, so a caller that owns the whole contact (a granular soil, say)
        // can apply the soil's horizontal force to the chassis itself and hand the
        // soil's moment about the axle to the wheel's spin here. `torque` (N m) is
        // added to the tire's wheelTorque every substep, in the wheel-spin sign
        // convention of wheelAngularSpeed(): a torque resisting a forward-spinning
        // wheel is negative. The soil answers once per frame, so the torque can be
        // linearised around the spin it was measured at:
        //     wheelTorque += torque + dTorqueDOmega * (omega - omegaRef)
        // with dTorqueDOmega <= 0 the soil's (negative) slope; it keeps the
        // frame-lagged coupling from ringing against a 1000+ N m drive.
        // While active the wheel's sticky-tire states are held off: sticky tires
        // pin a slow wheel with a constraint the external model knows nothing of.
        // CAVEAT (probe-verified, PhysX 5.x direct drive): a wheel with neither
        // drive nor brake applied is FREE-ROLLING -- the drivetrain sets its spin
        // from the ground speed and integrates no torque, so the external torque
        // only acts while throttle or brake is on. Coasting wheels then roll
        // without slip; the soil's horizontal force (applied by the caller) still
        // slows the car.
        void setWheelExternalTorque(int wheel, float torque, float dTorqueDOmega = 0.f, float omegaRef = 0.f) {
            checkWheelIndex(wheel);
            auto& e = wheelTorques_[static_cast<std::size_t>(wheel)];
            e.active = true;
            e.torque = torque;
            e.slope = dTorqueDOmega;
            e.omegaRef = omegaRef;
        }

        void clearWheelExternalTorque(int wheel) {
            checkWheelIndex(wheel);
            wheelTorques_[static_cast<std::size_t>(wheel)].active = false;
        }

        // -- Readouts --

        ::physx::PxRigidDynamic* chassisActor() const { return chassisActor_; }
        ::physx::PxTransform chassisPose() const { return rigidBodyState_.pose; }

        // Make sensors attached at or under `obj` (an Imu on the car's visual)
        // resolve to the chassis actor. The node is not moved by the simulation:
        // keep copying chassis pose onto it as before.
        void associate(Object3D& obj) { world_->associate(obj, *chassisActor_); }

        ::physx::PxTransform wheelLocalPose(int i) const {
            return wheelLocalPoses_[i].localPose;
        }

        // Forward speed in chassis longitudinal direction (m/s).
        float forwardSpeed() const {
            return rigidBodyState_.getLongitudinalSpeed(simContext_.frame);
        }

        // Wheel spin angle in radians, in (-2π, 2π).
        float wheelRotationAngle(int i) const {
            return wheelRigidBody1dStates_[i].rotationAngle;
        }

        // Wheel spin rate in rad/s.
        float wheelAngularSpeed(int i) const {
            return wheelRigidBody1dStates_[i].rotationSpeed;
        }

        // Longitudinal tire slip ratio (0 = pure rolling; ±1 = full spin/lock).
        float tireLongitudinalSlip(int i) const {
            return tireSlipStates_[i].slips[::physx::vehicle2::PxVehicleTireDirectionModes::eLONGITUDINAL];
        }

        // Lateral tire slip (≈ tan of the slip angle; 0.1 ≈ 6° of drift).
        float tireLateralSlip(int i) const {
            return tireSlipStates_[i].slips[::physx::vehicle2::PxVehicleTireDirectionModes::eLATERAL];
        }

        // Suspension compression (m): 0 = full droop … suspensionTravelDist = bottomed out.
        float suspensionJounce(int i) const {
            return suspensionStates_[i].jounce;
        }

        // Compression rate (m/s). Spikes on curb strikes / jump landings —
        // useful for impact effects (audio thuds, camera shake).
        float suspensionJounceSpeed(int i) const {
            return suspensionStates_[i].jounceSpeed;
        }

        // Magnitude of the suspension force this wheel puts into the chassis (N) —
        // the wheel load. On level ground the four sum to the chassis weight, and
        // they redistribute under braking/cornering exactly as load transfer says.
        // This is the W an external ground model wants: sinkage, bearing capacity
        // and Mohr-Coulomb friction are all functions of the load the wheel carries.
        float suspensionForce(int i) const {
            return suspensionForces_[i].force.magnitude();
        }

        // True when the wheel's road query found ground within suspension reach.
        bool wheelGrounded(int i) const {
            return roadGeometryStates_[i].hitState;
        }

        const SettingsT& settings() const { return settings_; }

    protected:
        // Initialises the PhysX vehicle extension and builds every drive-agnostic
        // param block. The leaf constructor body must then build its drive-specific
        // params and finish with completeSetup().
        PhysxVehicleBase(PhysxWorld& world, const SettingsT& s)
            : world_(&world), settings_(s) {

            if (!::physx::vehicle2::PxInitVehicleExtension(world.foundation())) {
                throw std::runtime_error("PxInitVehicleExtension failed");
            }
            initialised_ = true;

            resetSimulationStates();
            buildAxleDescription();
            buildRigidBodyParams();
            buildWheelParams();
            buildSuspensionParams();
            buildTireParams();
        }

        // ---- Construction helpers ----

        // Explicitly default-initialise every simulation state block, the way
        // PhysX's own snippets do. The `{}` member initialisers are NOT enough:
        // PxVec3 / PxTransform / PxQuat have user-provided default constructors
        // that deliberately leave data uninitialised, and on GCC/Linux the
        // state arrays holding them (verified byte-exact with a poisoned heap:
        // tireDirectionStates_ and wheelLocalPoses_) come out of construction
        // as raw heap garbage. On a heap-allocated vehicle — which is how the
        // play sessions build one — that garbage reads as NaN, the first
        // component-sequence update writes NaN velocities onto the chassis
        // actor, and the car never moves. MSVC happened to hand out benign
        // memory, which is why the Windows test runs never caught it.
        void resetSimulationStates() {
            using namespace ::physx;
            rigidBodyState_.setToDefault();
            antiRollTorque_.setToDefault();
            for (PxU32 i = 0; i < 4; ++i) {
                suspensionStates_[i].setToDefault();
                suspensionComplianceStates_[i].setToDefault();
                suspensionForces_[i].setToDefault();
                tireDirectionStates_[i].setToDefault();
                tireSpeedStates_[i].setToDefault();
                tireSlipStates_[i].setToDefault();
                tireGripStates_[i].setToDefault();
                tireCamberAngleStates_[i].setToDefault();
                tireStickyStates_[i].setToDefault();
                tireForces_[i].setToDefault();
                actuationStates_[i].setToDefault();
                wheelRigidBody1dStates_[i].setToDefault();
                wheelLocalPoses_[i].setToDefault();
                roadGeometryStates_[i].setToDefault();
            }
        }

        // Steer response: front wheels (ids 0, 1) steer, rear wheels do not.
        void buildSteerResponseParams() {
            std::memset(&steerResponseParams_, 0, sizeof(steerResponseParams_));
            steerResponseParams_.maxResponse = settings_.maxSteerAngleRad;
            steerResponseParams_.wheelResponseMultipliers[0] = 1.f;
            steerResponseParams_.wheelResponseMultipliers[1] = 1.f;
            steerResponseParams_.wheelResponseMultipliers[2] = 0.f;
            steerResponseParams_.wheelResponseMultipliers[3] = 0.f;
        }

        void initCommandState(::physx::PxU32 nbBrakes) {
            commands_.brakes[0] = 0.f;
            commands_.brakes[1] = 0.f;
            commands_.nbBrakes = nbBrakes;
            commands_.throttle = 0.f;
            commands_.steer = 0.f;
        }

        // Completes construction — call as the LAST step of the leaf constructor,
        // after the drive-specific params are built. Order matters: the actor must
        // exist and be in the scene before the constraints helper runs, and the
        // step callback goes live only once the component sequence is complete.
        void completeSetup() {
            using namespace ::physx;

            physxSteerState_.setToDefault();
            physxConstraints_.setToDefault();
            // ePREFILTER required so queryFilter_.preFilter() is actually invoked;
            // without it the wheel rays hit the chassis box from inside (suspension
            // attachment is below chassis center) and the vehicle "rests" on itself.
            physxRoadGeomQueryParams_.defaultFilterData = PxQueryFilterData(
                    PxQueryFlag::eSTATIC | PxQueryFlag::eDYNAMIC | PxQueryFlag::ePREFILTER);
            physxRoadGeomQueryParams_.filterDataEntries = nullptr;
            physxRoadGeomQueryParams_.filterCallback = &queryFilter_;
            physxRoadGeomQueryParams_.roadGeometryQueryType =
                    ::physx::vehicle2::PxVehiclePhysXRoadGeometryQueryType::eRAYCAST;

            buildSimContext();
            createPhysxActor();
            createPhysxConstraints();
            buildComponentSequence();

            stepCallback_ = [this](float dt) { stepVehicle(dt); };
            stepHandle_ = world_->onPreSubstep(stepCallback_);
        }

        // ---- Leaf hooks ----

        // Adds the drive-specific components (command response → … → drivetrain)
        // to componentSequence_. Called from buildComponentSequence() inside the
        // substep group, between the tire and wheel components.
        virtual void addDrivetrainComponents() = 0;

    private:
        void buildAxleDescription() {
            using namespace ::physx;
            const PxU32 frontIds[2] = {0, 1};
            const PxU32 rearIds[2] = {2, 3};
            axleDesc_.setToDefault();
            axleDesc_.addAxle(2, frontIds);
            axleDesc_.addAxle(2, rearIds);
        }

        void buildRigidBodyParams() {
            using namespace ::physx;
            rigidBodyParams_.mass = settings_.chassisMass;
            // Box inertia: I_x = m/12 (h^2 + L^2), I_y = m/12 (W^2 + L^2), I_z = m/12 (W^2 + h^2)
            const float W = settings_.chassisWidth;
            const float H = settings_.chassisHeight;
            const float L = settings_.chassisLength;
            const float m = settings_.chassisMass;
            rigidBodyParams_.moi = PxVec3(
                    m / 12.f * (H * H + L * L),
                    m / 12.f * (W * W + L * L),
                    m / 12.f * (W * W + H * H));
            if (hasInertiaOverride()) {
                const auto& I = settings_.chassisInertia;
                rigidBodyParams_.moi = PxVec3(I.x, I.y, I.z);
            }
            // setToDefault, not `= PxVehicleRigidBodyState()`: the temp would be
            // built from the same untrustworthy PxVec3/PxTransform default ctors.
            rigidBodyState_.setToDefault();
            rigidBodyState_.pose = toPxTransform(settings_.spawnPosition, settings_.spawnRotation);
        }

        void buildWheelParams() {
            using namespace ::physx;
            for (PxU32 i = 0; i < 4; ++i) {
                wheelParams_[i].radius = settings_.wheelRadius;
                wheelParams_[i].halfWidth = settings_.wheelHalfWidth;
                wheelParams_[i].mass = settings_.wheelMass;
                wheelParams_[i].moi = 0.5f * settings_.wheelMass * settings_.wheelRadius * settings_.wheelRadius;
                // Spin damping models engine/drivetrain friction + rolling resistance.
                // Without it the car coasts forever after throttle release.
                wheelParams_[i].dampingRate = settings_.wheelDampingRate;
            }
        }

        void buildSuspensionParams() {
            using namespace ::physx;
            const float halfTrack = settings_.trackWidth * 0.5f;
            const float halfBase = settings_.wheelbase * 0.5f;
            const float ay = settings_.suspensionAttachmentY;

            // Wheel id -> chassis-space (X, Z) position. Y from settings_.suspensionAttachmentY.
            const PxVec3 wheelPos[4] = {
                    PxVec3(+halfTrack, ay, +halfBase),// 0 front-right
                    PxVec3(-halfTrack, ay, +halfBase),// 1 front-left
                    PxVec3(+halfTrack, ay, -halfBase),// 2 rear-right
                    PxVec3(-halfTrack, ay, -halfBase),// 3 rear-left
            };

            for (PxU32 i = 0; i < 4; ++i) {
                suspensionParams_[i].suspensionAttachment = PxTransform(wheelPos[i]);
                suspensionParams_[i].suspensionTravelDir = PxVec3(0, -1, 0);
                suspensionParams_[i].suspensionTravelDist = settings_.suspensionTravelDist;
                suspensionParams_[i].wheelAttachment = PxTransform(PxIdentity);

                suspensionForceParams_[i].stiffness = settings_.suspensionStiffness;
                suspensionForceParams_[i].damping = settings_.suspensionDamping;
                suspensionForceParams_[i].sprungMass = settings_.chassisMass * 0.25f;

                // Empty compliance lookup tables -> zero compliance (toe/camber/offsets all 0).
                suspensionComplianceParams_[i].wheelToeAngle.clear();
                suspensionComplianceParams_[i].wheelCamberAngle.clear();
                suspensionComplianceParams_[i].suspForceAppPoint.clear();
                suspensionComplianceParams_[i].tireForceAppPoint.clear();
                // The tyre forces at tireForceHeight over the contact patch. The
                // table's x is jounce / travel and its offset is from the
                // attachment, where the wheel's centre is at x = 1; at x it is
                // travel * (1 - x) under it, and the patch a radius further.
                if (settings_.tireForceHeight >= 0.f) {
                    const float T = settings_.suspensionTravelDist;
                    const float below = settings_.wheelRadius - settings_.tireForceHeight;
                    suspensionComplianceParams_[i].tireForceAppPoint.addPair(0.f, PxVec3(0, -(T + below), 0));
                    suspensionComplianceParams_[i].tireForceAppPoint.addPair(1.f, PxVec3(0, -below, 0));
                }

                // Constraint params for the PhysXConstraintComponent. eROAD_GEOMETRY_NORMAL
                // pushes wheels back to the ground along the road normal — recommended by the
                // PhysX docs over eSUSPENSION (which can self-right the car when on its side).
                // restitution=0 disables the velocity restitution model.
                suspensionLimitParams_[i].restitution = 0.f;
                suspensionLimitParams_[i].directionForSuspensionLimitConstraint =
                        ::physx::vehicle2::PxVehiclePhysXSuspensionLimitConstraintParams::eROAD_GEOMETRY_NORMAL;
            }

            suspensionStateCalcParams_.suspensionJounceCalculationType =
                    ::physx::vehicle2::PxVehicleSuspensionJounceCalculationType::eRAYCAST;
            suspensionStateCalcParams_.limitSuspensionExpansionVelocity = false;

            // Anti-roll bars across each axle that has one (wheels 0/1 front, 2/3 rear).
            antiRollBarCount_ = 0;
            const std::pair<float, std::array<PxU32, 2>> bars[2] = {
                    {settings_.antiRollStiffnessFront, {0, 1}},
                    {settings_.antiRollStiffnessRear, {2, 3}}};
            for (const auto& [stiffness, wheels] : bars) {
                if (stiffness <= 0.f) continue;
                auto& bar = antiRollParams_[antiRollBarCount_++];
                bar.wheel0 = wheels[0];
                bar.wheel1 = wheels[1];
                bar.stiffness = stiffness;
            }
        }

        void buildTireParams() {
            using namespace ::physx;
            for (PxU32 i = 0; i < 4; ++i) {
                // latStiffX = 0 -> tire lateral stiffness is independent of load
                // (uses latStiffY directly for all loads). Simpler tuning.
                tireForceParams_[i].latStiffX = 0.f;
                tireForceParams_[i].latStiffY = settings_.lateralStiffness;
                tireForceParams_[i].longStiff = settings_.longitudinalStiffness;
                tireForceParams_[i].camberStiff = 0.f;
                tireForceParams_[i].restLoad = tireRestLoad(world_->scene().getGravity());

                // friction vs slip: flat unit profile across slip range (linear ramp 0->1, plateau, linear).
                tireForceParams_[i].frictionVsSlip[0][0] = 0.f;
                tireForceParams_[i].frictionVsSlip[0][1] = 1.f;
                tireForceParams_[i].frictionVsSlip[1][0] = 0.1f;
                tireForceParams_[i].frictionVsSlip[1][1] = 1.f;
                tireForceParams_[i].frictionVsSlip[2][0] = 1.f;
                tireForceParams_[i].frictionVsSlip[2][1] = 1.f;

                // load filter: identity (input load = filtered load) at low and high points.
                tireForceParams_[i].loadFilter[0][0] = 0.f;
                tireForceParams_[i].loadFilter[0][1] = 0.23f;
                tireForceParams_[i].loadFilter[1][0] = 3.f;
                tireForceParams_[i].loadFilter[1][1] = 3.f;
            }

            // Default ground material maps to settings_.tireFriction.
            materialFriction_.material = &world_->defaultMaterial();
            materialFriction_.friction = settings_.tireFriction;
            for (PxU32 i = 0; i < 4; ++i) {
                perWheelMaterialFriction_[i].materialFrictions = &materialFriction_;
                perWheelMaterialFriction_[i].nbMaterialFrictions = 1;
                perWheelMaterialFriction_[i].defaultFriction = settings_.tireFriction;
            }
        }

        // What a tire carries standing still: its share of the weight under
        // `gravity`. PhysX wants it above zero, which a world without gravity
        // would not give.
        float tireRestLoad(const ::physx::PxVec3& gravity) const {
            return settings_.chassisMass * 0.25f * std::max(gravity.magnitude(), 1e-3f);
        }

        void buildSimContext() {
            using namespace ::physx;
            using namespace ::physx::vehicle2;
            simContext_.setToDefault();
            simContext_.frame.lngAxis = PxVehicleAxes::ePosZ;
            simContext_.frame.latAxis = PxVehicleAxes::ePosX;
            simContext_.frame.vrtAxis = PxVehicleAxes::ePosY;
            simContext_.scale.scale = 1.f;
            simContext_.gravity = world_->scene().getGravity();
            simContext_.physxScene = &world_->scene();
            simContext_.physxUnitCylinderSweepMesh = nullptr;// raycast mode -> not needed
            simContext_.physxActorUpdateMode = ::physx::vehicle2::PxVehiclePhysXActorUpdateMode::eAPPLY_VELOCITY;

            // Override the stock sticky-tire defaults — see Settings docs above.
            // The dampings are chosen per step, in updateStickyDamping().
            auto& sticky = simContext_.tireStickyParams;
            sticky.stickyParams[PxVehicleTireDirectionModes::eLONGITUDINAL].thresholdSpeed = settings_.stickySpeedThreshold;
            sticky.stickyParams[PxVehicleTireDirectionModes::eLONGITUDINAL].thresholdTime = settings_.stickyTimeThreshold;
            sticky.stickyParams[PxVehicleTireDirectionModes::eLATERAL].thresholdSpeed = settings_.stickySpeedThreshold;
            sticky.stickyParams[PxVehicleTireDirectionModes::eLATERAL].thresholdTime = settings_.stickyTimeThreshold;
            updateStickyDamping();

            // Raise the longitudinal slip-ratio denominator floor to match the
            // sim timestep — see Settings docs. Without this the wheel spin-up is
            // numerically unstable and the tires slip during normal acceleration.
            auto& slip = simContext_.tireSlipParams;
            slip.minActiveLongSlipDenominator = settings_.minLongSlipDenominatorActive;
            slip.minPassiveLongSlipDenominator = settings_.minLongSlipDenominatorPassive;
            slip.minLatSlipDenominator = settings_.minLatSlipDenominator;
        }

        // The sticky-tire dampings for the coming step — see Settings docs. The
        // constraint component reads them from the context each update. The
        // road states are the previous step's query, which is as good: ground
        // does not start moving within a step.
        void updateStickyDamping() {
            using namespace ::physx::vehicle2;
            bool braked = false;
            for (::physx::PxU32 i = 0; i < commands_.nbBrakes; ++i) {
                braked = braked || commands_.brakes[i] > 0.f;
            }
            // A held car comes fully to rest, and PhysX puts its actor to sleep.
            // PhysX wakes a sleeping vehicle for the throttle and the steering
            // only (PxVehiclePhysxActorWakeup), and a sleeping one is not even
            // given gravity: let go of the brake on a grade and it would stay
            // where it was.
            if (wasBraked_ && !braked && chassisActor_ && chassisActor_->isSleeping()) {
                chassisActor_->wakeUp();
            }
            wasBraked_ = braked;
            bool groundMoves = false;
            for (const auto& road : roadGeometryStates_) {
                groundMoves = groundMoves || (road.hitState && road.velocity.magnitudeSquared() > 1e-6f);
            }
            const float hold = groundMoves ? settings_.stickyDamping : settings_.stickyDampingHold;
            auto& sticky = simContext_.tireStickyParams;
            sticky.stickyParams[PxVehicleTireDirectionModes::eLONGITUDINAL].damping = braked ? hold : settings_.stickyDamping;
            sticky.stickyParams[PxVehicleTireDirectionModes::eLATERAL].damping = hold;
        }

        void createPhysxActor() {
            using namespace ::physx;
            auto& physics = world_->physics();

            chassisActor_ = physics.createRigidDynamic(rigidBodyState_.pose);
            chassisActor_->setActorFlag(PxActorFlag::eDISABLE_GRAVITY, true);
            chassisActor_->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD, false);
            chassisActor_->setLinearDamping(settings_.chassisLinearDamping);
            chassisActor_->setAngularDamping(settings_.chassisAngularDamping);

            // Chassis box.
            const PxBoxGeometry chassisGeom(
                    settings_.chassisWidth * 0.5f,
                    settings_.chassisHeight * 0.5f,
                    settings_.chassisLength * 0.5f);
            PxShape* chassisShape = physics.createShape(chassisGeom, world_->defaultMaterial(), true);
            // Marks it for every vehicle's wheel queries: see kVehicleChassisQueryBit.
            chassisShape->setQueryFilterData(PxFilterData(0, 0, 0, kVehicleChassisQueryBit));
            // What other vehicles' wheel shapes collide with: see kVehicleChassisFilterBit.
            chassisShape->setSimulationFilterData(PxFilterData(0, 0, 0, kVehicleChassisFilterBit));
            chassisActor_->attachShape(*chassisShape);
            chassisShape->release();

            // Per-wheel shapes. eSCENE_QUERY_SHAPE off so wheel raycasts ignore them
            // (the prefilter callback also rejects the chassis actor as a belt-and-suspenders).
            // Without Settings::wheelShapes they are spheres that never simulate (the debug
            // view's wheels); with it, cylinders that collide with other vehicles.
            wheelShapeMaterial_ = physics.createMaterial(0.f, 0.f, 0.f);
            const float halfTrack = settings_.trackWidth * 0.5f;
            const float halfBase = settings_.wheelbase * 0.5f;
            const float ay = settings_.suspensionAttachmentY;
            const PxVec3 wheelInitial[4] = {
                    PxVec3(+halfTrack, ay, +halfBase),
                    PxVec3(-halfTrack, ay, +halfBase),
                    PxVec3(+halfTrack, ay, -halfBase),
                    PxVec3(-halfTrack, ay, -halfBase),
            };
            const PxSphereGeometry sphereGeom(settings_.wheelRadius);
            PxConvexMesh* wheelMesh = settings_.wheelShapes ? cookWheelCylinder() : nullptr;
            if (settings_.wheelShapes && !wheelMesh) {
                throw std::runtime_error("PhysxVehicle: cooking the wheel cylinder failed");
            }
            if (wheelMesh) {
                wheelShapeMaterial_->setFrictionCombineMode(PxCombineMode::eMIN);
            }
            for (PxU32 i = 0; i < 4; ++i) {
                PxShape* ws = wheelMesh
                                      ? physics.createShape(PxConvexMeshGeometry(wheelMesh), *wheelShapeMaterial_, true)
                                      : physics.createShape(sphereGeom, *wheelShapeMaterial_, true);
                ws->setLocalPose(PxTransform(wheelInitial[i]));
                ws->setFlag(PxShapeFlag::eSCENE_QUERY_SHAPE, false);
                ws->setFlag(PxShapeFlag::eSIMULATION_SHAPE, false);
                if (wheelMesh) {
                    ws->setSimulationFilterData(PxFilterData(0, 0, 0, kVehicleWheelFilterBit));
                }
                chassisActor_->attachShape(*ws);
                wheelShapeLocalPoses_[i] = ws->getLocalPose();
                physxActor_.wheelShapes[i] = ws;
                ws->release();
            }
            if (wheelMesh) wheelMesh->release();// the shapes hold their own references
            physxActor_.rigidBody = chassisActor_;

            // Mass properties from the chassis box alone: the wheel shapes are not
            // simulation shapes yet, so they add nothing (setMassAndUpdateInertia
            // skips non-simulation shapes).
            PxRigidBodyExt::setMassAndUpdateInertia(*chassisActor_, settings_.chassisMass);
            if (hasInertiaOverride()) chassisActor_->setMassSpaceInertiaTensor(rigidBodyParams_.moi);
            if (wheelMesh) {
                for (PxU32 i = 0; i < 4; ++i) {
                    physxActor_.wheelShapes[i]->setFlag(PxShapeFlag::eSIMULATION_SHAPE, true);
                }
            }
            world_->scene().addActor(*chassisActor_);

            queryFilter_.ignored = chassisActor_;
            queryFilter_.ignoreVehicles = !settings_.wheelsHitOtherVehicles;
        }

        bool hasInertiaOverride() const {
            const auto& I = settings_.chassisInertia;
            return I.x > 0.f && I.y > 0.f && I.z > 0.f;
        }

        // The wheel's collision cylinder (Settings::wheelShapes): 16 sides, axle
        // along the chassis' lateral axis (+X), centred on the wheel.
        ::physx::PxConvexMesh* cookWheelCylinder() const {
            constexpr int kSides = 16;
            const float r = settings_.wheelRadius;
            const float hw = settings_.wheelHalfWidth;
            std::array<float, kSides * 2 * 3> pts{};
            for (int k = 0; k < kSides; ++k) {
                const float a = 2.f * 3.14159265358979f * static_cast<float>(k) / kSides;
                const float y = r * std::cos(a);
                const float z = r * std::sin(a);
                for (int side = 0; side < 2; ++side) {
                    float* p = &pts[static_cast<std::size_t>((k * 2 + side) * 3)];
                    p[0] = side ? hw : -hw;
                    p[1] = y;
                    p[2] = z;
                }
            }
            return world_->cookConvexHull(pts.data(), kSides * 2, kSides * 2);
        }

        // Where a wheel shape sits (Settings::wheelShapes): the wheel's pose on its
        // suspension and steer, without the spin about the axle.
        ::physx::PxTransform wheelShapePose(::physx::PxU32 i) const {
            return ::physx::vehicle2::PxVehicleComputeWheelLocalPose(
                    simContext_.frame, suspensionParams_[i], suspensionStates_[i],
                    suspensionComplianceStates_[i].camber, suspensionComplianceStates_[i].toe,
                    steerResponseStates_[i], 0.f);
        }

        void createPhysxConstraints() {
            // Sticky-tire + suspension-limit constraints. Without these, low-speed brake
            // commands compute a tire sticky state but it is never applied to PhysX, so
            // the car keeps slip-creeping under full brake. Must run after the chassis
            // actor has been added to the scene (helper registers PxConstraints with it).
            ::physx::vehicle2::PxVehicleConstraintsCreate(
                    axleDesc_, world_->physics(), *chassisActor_, physxConstraints_);
            constraintsCreated_ = true;
        }

        void buildComponentSequence() {
            using namespace ::physx::vehicle2;
            componentSequence_.add(static_cast<PxVehiclePhysXActorBeginComponent*>(this));
            componentSequence_.add(static_cast<PxVehiclePhysXRoadGeometrySceneQueryComponent*>(this));

            // Stamp any active road overrides over what the scene query just wrote,
            // before suspension/tire/constraints read roadGeometryStates_. It is a
            // separate one-line component rather than an override of the query
            // component's update(): this class inherits eight PxVehicleComponents,
            // every one of which declares the same `update(dt, context)` virtual, so
            // a single override here would hijack ALL of them — suspension, tire,
            // wheel, rigid body — not just the road query. Inert (a loop over four
            // flags, all false) until a caller sets an override. Outside the substep
            // group with the query it replaces: the plane holds for the whole frame.
            roadOverrideComponent_.owner = this;
            componentSequence_.add(&roadOverrideComponent_);

            // Sub-step the integration-heavy components (suspension through rigid
            // body). They form the stiff wheel-spin ODE that is unstable at the
            // full timestep — see Settings::subStepCount* docs. The per-step count
            // is set by speed in stepVehicle(); seed with the low-speed count. The
            // road query + actor read/write stay outside the group so they run
            // once per frame. Mirrors PhysX's SnippetVehicle2 layout.
            substepGroupHandle_ = componentSequence_.beginSubstepGroup(
                    static_cast<::physx::PxU8>(std::max(1u, settings_.subStepCountLowSpeed)));
            componentSequence_.add(static_cast<PxVehicleSuspensionComponent*>(this));
            componentSequence_.add(static_cast<PxVehicleTireComponent*>(this));
            // External wheel torques (setWheelExternalTorque) go onto the tire's
            // wheelTorque after the tire component wrote it and before the
            // drivetrain integrates the spin. Same one-line-component pattern as
            // the road override; inert while no wheel has one.
            wheelTorqueComponent_.owner = this;
            componentSequence_.add(&wheelTorqueComponent_);
            addDrivetrainComponents();
            componentSequence_.add(static_cast<PxVehicleWheelComponent*>(this));
            componentSequence_.add(static_cast<PxVehicleRigidBodyComponent*>(this));
            componentSequence_.endSubstepGroup();

            // Convert sticky-tire + suspension-limit states into PxConstraint impulses.
            // Goes after rigid-body update so it sees the up-to-date pose, before
            // ActorEnd which writes velocities back onto the PxRigidBody.
            componentSequence_.add(static_cast<PxVehiclePhysXConstraintComponent*>(this));
            componentSequence_.add(static_cast<PxVehiclePhysXActorEndComponent*>(this));
        }

        void stepVehicle(float dt) {
            // Pick the substep count by speed: the wheel-spin ODE is stiffest (and
            // the slip denominator smallest) at low speed, so spend more substeps
            // there and fewer once the vehicle is rolling. See Settings docs.
            const float fwdSpeed = std::abs(rigidBodyState_.getLongitudinalSpeed(simContext_.frame));
            const unsigned nSub = fwdSpeed < settings_.subStepThresholdSpeed
                                          ? settings_.subStepCountLowSpeed
                                          : settings_.subStepCountHighSpeed;
            componentSequence_.setSubsteps(substepGroupHandle_,
                                           static_cast<::physx::PxU8>(std::max(1u, nSub)));
            updateStickyDamping();
            // The chassis actor has PhysX gravity off and the sequence integrates
            // its own, so it takes the world's gravity as it is NOW (setGravity
            // may have changed it since the vehicle was made).
            const ::physx::PxVec3 gravity = world_->scene().getGravity();
            simContext_.gravity = gravity;
            for (auto& tire : tireForceParams_) tire.restLoad = tireRestLoad(gravity);
            componentSequence_.update(dt, simContext_);
            // PxVehicle's component sequence updates wheelLocalPoses_ but doesn't
            // push them onto the chassis-attached wheel shapes — debug visualization
            // would otherwise stay frozen at the initial rest pose. Sync explicitly.
            // A collision wheel (Settings::wheelShapes) takes the pose without the
            // spin: the cylinder is round, and a turning 16-gon would only rattle
            // its contacts.
            for (::physx::PxU32 i = 0; i < 4; ++i) {
                if (auto* shape = physxActor_.wheelShapes[i]) {
                    shape->setLocalPose(settings_.wheelShapes ? wheelShapePose(i)
                                                              : wheelLocalPoses_[i].localPose);
                }
            }
        }

    protected:
        // ---- Shared component getDataFor* overrides ----
        // (ActorBegin/ActorEnd stay in the leaves: their gearbox/engine slots differ.)

        void getDataForPhysXRoadGeometrySceneQueryComponent(
                const ::physx::vehicle2::PxVehicleAxleDescription*& axleDescription,
                const ::physx::vehicle2::PxVehiclePhysXRoadGeometryQueryParams*& roadGeomParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::PxReal>& steerResponseStates,
                const ::physx::vehicle2::PxVehicleRigidBodyState*& rigidBodyState,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelParams>& wheelParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionParams>& suspensionParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehiclePhysXMaterialFrictionParams>& materialFrictionParams,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleRoadGeometryState>& roadGeometryStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehiclePhysXRoadGeometryQueryState>& physxRoadGeometryStates) override {
            axleDescription = &axleDesc_;
            roadGeomParams = &physxRoadGeomQueryParams_;
            steerResponseStates.setData(steerResponseStates_.data());
            rigidBodyState = &rigidBodyState_;
            wheelParams.setData(wheelParams_.data());
            suspensionParams.setData(suspensionParams_.data());
            materialFrictionParams.setData(perWheelMaterialFriction_.data());
            roadGeometryStates.setData(roadGeometryStates_.data());
            physxRoadGeometryStates.setEmpty();
        }

        void getDataForSuspensionComponent(
                const ::physx::vehicle2::PxVehicleAxleDescription*& axleDescription,
                const ::physx::vehicle2::PxVehicleRigidBodyParams*& rigidBodyParams,
                const ::physx::vehicle2::PxVehicleSuspensionStateCalculationParams*& suspensionStateCalculationParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::PxReal>& steerResponseStates,
                const ::physx::vehicle2::PxVehicleRigidBodyState*& rigidBodyState,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelParams>& wheelParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionParams>& suspensionParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionComplianceParams>& suspensionComplianceParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionForceParams>& suspensionForceParams,
                ::physx::vehicle2::PxVehicleSizedArrayData<const ::physx::vehicle2::PxVehicleAntiRollForceParams>& antiRollForceParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleRoadGeometryState>& wheelRoadGeomStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleSuspensionState>& suspensionStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleSuspensionComplianceState>& suspensionComplianceStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleSuspensionForce>& suspensionForces,
                ::physx::vehicle2::PxVehicleAntiRollTorque*& antiRollTorque) override {
            axleDescription = &axleDesc_;
            rigidBodyParams = &rigidBodyParams_;
            suspensionStateCalculationParams = &suspensionStateCalcParams_;
            steerResponseStates.setData(steerResponseStates_.data());
            rigidBodyState = &rigidBodyState_;
            wheelParams.setData(wheelParams_.data());
            suspensionParams.setData(suspensionParams_.data());
            suspensionComplianceParams.setData(suspensionComplianceParams_.data());
            suspensionForceParams.setData(suspensionForceParams_.data());
            // Both or neither (PhysX): the bars' params and the torque they sum into.
            if (antiRollBarCount_ > 0) {
                antiRollForceParams.setDataAndCount(antiRollParams_.data(), antiRollBarCount_);
                antiRollTorque = &antiRollTorque_;
            } else {
                antiRollForceParams.setEmpty();
                antiRollTorque = nullptr;
            }
            wheelRoadGeomStates.setData(roadGeometryStates_.data());
            suspensionStates.setData(suspensionStates_.data());
            suspensionComplianceStates.setData(suspensionComplianceStates_.data());
            suspensionForces.setData(suspensionForces_.data());
        }

        void getDataForTireComponent(
                const ::physx::vehicle2::PxVehicleAxleDescription*& axleDescription,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::PxReal>& steerResponseStates,
                const ::physx::vehicle2::PxVehicleRigidBodyState*& rigidBodyState,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelActuationState>& actuationStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelParams>& wheelParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionParams>& suspensionParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleTireForceParams>& tireForceParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleRoadGeometryState>& roadGeomStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionState>& suspensionStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionComplianceState>& suspensionComplianceStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionForce>& suspensionForces,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelRigidBody1dState>& wheelRigidBody1DStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireGripState>& tireGripStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireDirectionState>& tireDirectionStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireSpeedState>& tireSpeedStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireSlipState>& tireSlipStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireCamberAngleState>& tireCamberAngleStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireStickyState>& tireStickyStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleTireForce>& tireForces) override {
            axleDescription = &axleDesc_;
            steerResponseStates.setData(steerResponseStates_.data());
            rigidBodyState = &rigidBodyState_;
            actuationStates.setData(actuationStates_.data());
            wheelParams.setData(wheelParams_.data());
            suspensionParams.setData(suspensionParams_.data());
            tireForceParams.setData(tireForceParams_.data());
            roadGeomStates.setData(roadGeometryStates_.data());
            suspensionStates.setData(suspensionStates_.data());
            suspensionComplianceStates.setData(suspensionComplianceStates_.data());
            suspensionForces.setData(suspensionForces_.data());
            wheelRigidBody1DStates.setData(wheelRigidBody1dStates_.data());
            tireGripStates.setData(tireGripStates_.data());
            tireDirectionStates.setData(tireDirectionStates_.data());
            tireSpeedStates.setData(tireSpeedStates_.data());
            tireSlipStates.setData(tireSlipStates_.data());
            tireCamberAngleStates.setData(tireCamberAngleStates_.data());
            tireStickyStates.setData(tireStickyStates_.data());
            tireForces.setData(tireForces_.data());
        }

        void getDataForWheelComponent(
                const ::physx::vehicle2::PxVehicleAxleDescription*& axleDescription,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::PxReal>& steerResponseStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelParams>& wheelParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionParams>& suspensionParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleWheelActuationState>& actuationStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionState>& suspensionStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionComplianceState>& suspensionComplianceStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleTireSpeedState>& tireSpeedStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleWheelRigidBody1dState>& wheelRigidBody1dStates,
                ::physx::vehicle2::PxVehicleArrayData<::physx::vehicle2::PxVehicleWheelLocalPose>& wheelLocalPoses) override {
            axleDescription = &axleDesc_;
            steerResponseStates.setData(steerResponseStates_.data());
            wheelParams.setData(wheelParams_.data());
            suspensionParams.setData(suspensionParams_.data());
            actuationStates.setData(actuationStates_.data());
            suspensionStates.setData(suspensionStates_.data());
            suspensionComplianceStates.setData(suspensionComplianceStates_.data());
            tireSpeedStates.setData(tireSpeedStates_.data());
            wheelRigidBody1dStates.setData(wheelRigidBody1dStates_.data());
            wheelLocalPoses.setData(wheelLocalPoses_.data());
        }

        void getDataForRigidBodyComponent(
                const ::physx::vehicle2::PxVehicleAxleDescription*& axleDescription,
                const ::physx::vehicle2::PxVehicleRigidBodyParams*& rigidBodyParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionForce>& suspensionForces,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleTireForce>& tireForces,
                const ::physx::vehicle2::PxVehicleAntiRollTorque*& antiRollTorque,
                ::physx::vehicle2::PxVehicleRigidBodyState*& rigidBodyState) override {
            axleDescription = &axleDesc_;
            rigidBodyParams = &rigidBodyParams_;
            suspensionForces.setData(suspensionForces_.data());
            tireForces.setData(tireForces_.data());
            antiRollTorque = antiRollBarCount_ > 0 ? &antiRollTorque_ : nullptr;
            rigidBodyState = &rigidBodyState_;
        }

        void getDataForPhysXConstraintComponent(
                const ::physx::vehicle2::PxVehicleAxleDescription*& axleDescription,
                const ::physx::vehicle2::PxVehicleRigidBodyState*& rigidBodyState,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionParams>& suspensionParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehiclePhysXSuspensionLimitConstraintParams>& suspensionLimitParams,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionState>& suspensionStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleSuspensionComplianceState>& suspensionComplianceStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleRoadGeometryState>& wheelRoadGeomStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleTireDirectionState>& tireDirectionStates,
                ::physx::vehicle2::PxVehicleArrayData<const ::physx::vehicle2::PxVehicleTireStickyState>& tireStickyStates,
                ::physx::vehicle2::PxVehiclePhysXConstraints*& constraints) override {
            axleDescription = &axleDesc_;
            rigidBodyState = &rigidBodyState_;
            suspensionParams.setData(suspensionParams_.data());
            suspensionLimitParams.setData(suspensionLimitParams_.data());
            suspensionStates.setData(suspensionStates_.data());
            suspensionComplianceStates.setData(suspensionComplianceStates_.data());
            wheelRoadGeomStates.setData(roadGeometryStates_.data());
            tireDirectionStates.setData(tireDirectionStates_.data());
            tireStickyStates.setData(tireStickyStates_.data());
            constraints = &physxConstraints_;
        }

        // ---- Road override ----

        void checkWheelIndex(int i) const {
            if (i < 0 || i > 3) {
                throw std::out_of_range("wheel index must be 0..3 (0=front-right, 1=front-left, 2=rear-right, 3=rear-left)");
            }
        }

        // Overwrite the road under every overridden wheel. Runs once per frame,
        // right after the scene query — see buildComponentSequence().
        void applyRoadOverrides() {
            using namespace ::physx;
            for (std::size_t i = 0; i < 4; ++i) {
                const auto& o = roadOverrides_[i];
                if (!o.active) continue;
                auto& s = roadGeometryStates_[i];
                // Horizontal plane through (0, height, 0). Ground models that need
                // a tilted road can be added here later; terrain slopes under a car
                // are gentle enough that up is a good normal.
                s.plane = PxPlane(PxVec3(0.f, o.height, 0.f), PxVec3(0.f, 1.f, 0.f));
                s.friction = o.friction;
                // The plane is horizontal but the ROAD under a moving wheel is not
                // motionless: on a profile it rises/falls at v * slope. See
                // setRoadOverride's vRoad doc for what omitting this costs.
                s.velocity = PxVec3(0.f, o.vRoad, 0.f);
                s.hitState = true;
            }
        }

        // Add the external wheel torques. Runs every substep, between the tire
        // component and the drivetrain -- see buildComponentSequence().
        void applyWheelExternalTorques() {
            using namespace ::physx::vehicle2;
            for (std::size_t i = 0; i < 4; ++i) {
                const auto& e = wheelTorques_[i];
                if (!e.active) continue;
                const float omega = wheelRigidBody1dStates_[i].rotationSpeed;
                tireForces_[i].wheelTorque += e.torque + e.slope * (omega - e.omegaRef);
                auto& st = tireStickyStates_[i];
                st.activeStatus[PxVehicleTireDirectionModes::eLONGITUDINAL] = false;
                st.activeStatus[PxVehicleTireDirectionModes::eLATERAL] = false;
                st.lowSpeedTime[PxVehicleTireDirectionModes::eLONGITUDINAL] = 0.f;
                st.lowSpeedTime[PxVehicleTireDirectionModes::eLATERAL] = 0.f;
            }
        }

        // ---- Internal types ----

        struct RoadOverride {
            bool active = false;
            float height = 0.f;
            float friction = 1.f;
            float vRoad = 0.f;// road surface vertical velocity under the wheel, +up
        };

        // Sequence element that does nothing but call applyRoadOverrides().
        struct RoadOverrideComponent : public ::physx::vehicle2::PxVehicleComponent {
            PhysxVehicleBase* owner = nullptr;

            bool update(const ::physx::PxReal,
                        const ::physx::vehicle2::PxVehicleSimulationContext&) override {
                owner->applyRoadOverrides();
                return true;
            }
        };

        struct WheelTorque {
            bool active = false;
            float torque = 0.f;  // N m, in the wheelAngularSpeed() sign convention
            float slope = 0.f;   // dTorque/dOmega, N m s (<= 0 for a resisting soil)
            float omegaRef = 0.f;// the spin the torque was measured at, rad/s
        };

        // Sequence element that does nothing but call applyWheelExternalTorques().
        struct WheelTorqueComponent : public ::physx::vehicle2::PxVehicleComponent {
            PhysxVehicleBase* owner = nullptr;

            bool update(const ::physx::PxReal,
                        const ::physx::vehicle2::PxVehicleSimulationContext&) override {
                owner->applyWheelExternalTorques();
                return true;
            }
        };

        // The wheel queries' pre-filter: never the vehicle's own chassis, and
        // no other vehicle's either unless Settings::wheelsHitOtherVehicles.
        struct ChassisQueryFilter : public ::physx::PxQueryFilterCallback {
            ::physx::PxRigidActor const* ignored = nullptr;
            bool ignoreVehicles = true;

            ::physx::PxQueryHitType::Enum preFilter(
                    const ::physx::PxFilterData&,
                    const ::physx::PxShape* shape,
                    const ::physx::PxRigidActor* actor,
                    ::physx::PxHitFlags&) override {
                if (actor == ignored) return ::physx::PxQueryHitType::eNONE;
                if (ignoreVehicles && shape && (shape->getQueryFilterData().word3 & kVehicleChassisQueryBit)) {
                    return ::physx::PxQueryHitType::eNONE;
                }
                return ::physx::PxQueryHitType::eBLOCK;
            }

            ::physx::PxQueryHitType::Enum postFilter(
                    const ::physx::PxFilterData&,
                    const ::physx::PxQueryHit&,
                    const ::physx::PxShape*,
                    const ::physx::PxRigidActor*) override {
                return ::physx::PxQueryHitType::eBLOCK;
            }
        };

        // ---- State ----

        PhysxWorld* world_ = nullptr;
        SettingsT settings_;
        bool initialised_ = false;

        std::function<void(float)> stepCallback_;
        PhysxWorld::SubstepHandle stepHandle_ = 0;

        ::physx::PxRigidDynamic* chassisActor_ = nullptr;
        ::physx::PxMaterial* wheelShapeMaterial_ = nullptr;

        ::physx::vehicle2::PxVehicleAxleDescription axleDesc_{};
        ::physx::vehicle2::PxVehicleRigidBodyParams rigidBodyParams_{};
        ::physx::vehicle2::PxVehicleRigidBodyState rigidBodyState_{};

        std::array<::physx::vehicle2::PxVehicleWheelParams, 4> wheelParams_{};
        std::array<::physx::vehicle2::PxVehicleSuspensionParams, 4> suspensionParams_{};
        std::array<::physx::vehicle2::PxVehicleSuspensionComplianceParams, 4> suspensionComplianceParams_{};
        std::array<::physx::vehicle2::PxVehicleSuspensionForceParams, 4> suspensionForceParams_{};
        std::array<::physx::vehicle2::PxVehiclePhysXSuspensionLimitConstraintParams, 4> suspensionLimitParams_{};
        ::physx::vehicle2::PxVehicleSuspensionStateCalculationParams suspensionStateCalcParams_{};
        std::array<::physx::vehicle2::PxVehicleTireForceParams, 4> tireForceParams_{};
        std::array<::physx::vehicle2::PxVehicleAntiRollForceParams, 2> antiRollParams_{};
        ::physx::PxU32 antiRollBarCount_ = 0;
        ::physx::vehicle2::PxVehicleAntiRollTorque antiRollTorque_{};

        std::array<::physx::vehicle2::PxVehicleSuspensionState, 4> suspensionStates_{};
        std::array<::physx::vehicle2::PxVehicleSuspensionComplianceState, 4> suspensionComplianceStates_{};
        std::array<::physx::vehicle2::PxVehicleSuspensionForce, 4> suspensionForces_{};
        std::array<::physx::vehicle2::PxVehicleTireDirectionState, 4> tireDirectionStates_{};
        std::array<::physx::vehicle2::PxVehicleTireSpeedState, 4> tireSpeedStates_{};
        std::array<::physx::vehicle2::PxVehicleTireSlipState, 4> tireSlipStates_{};
        std::array<::physx::vehicle2::PxVehicleTireGripState, 4> tireGripStates_{};
        std::array<::physx::vehicle2::PxVehicleTireCamberAngleState, 4> tireCamberAngleStates_{};
        std::array<::physx::vehicle2::PxVehicleTireStickyState, 4> tireStickyStates_{};
        std::array<::physx::vehicle2::PxVehicleTireForce, 4> tireForces_{};

        std::array<::physx::vehicle2::PxVehicleWheelActuationState, 4> actuationStates_{};
        std::array<::physx::vehicle2::PxVehicleWheelRigidBody1dState, 4> wheelRigidBody1dStates_{};
        std::array<::physx::vehicle2::PxVehicleWheelLocalPose, 4> wheelLocalPoses_{};
        std::array<::physx::PxTransform, 4> wheelShapeLocalPoses_{
                ::physx::PxTransform(::physx::PxIdentity),
                ::physx::PxTransform(::physx::PxIdentity),
                ::physx::PxTransform(::physx::PxIdentity),
                ::physx::PxTransform(::physx::PxIdentity)};

        std::array<::physx::PxReal, 4> brakeResponseStates_{};
        std::array<::physx::PxReal, 4> steerResponseStates_{};

        ::physx::vehicle2::PxVehicleSteerCommandResponseParams steerResponseParams_{};

        ::physx::vehicle2::PxVehicleCommandState commands_{};
        bool wasBraked_ = false;// a brake was applied last step — see updateStickyDamping()

        ::physx::vehicle2::PxVehiclePhysXActor physxActor_{};
        ::physx::vehicle2::PxVehiclePhysXSteerState physxSteerState_{};
        ::physx::vehicle2::PxVehiclePhysXConstraints physxConstraints_{};
        bool constraintsCreated_ = false;
        ::physx::vehicle2::PxVehiclePhysXRoadGeometryQueryParams physxRoadGeomQueryParams_;
        ::physx::vehicle2::PxVehiclePhysXMaterialFriction materialFriction_{};
        std::array<::physx::vehicle2::PxVehiclePhysXMaterialFrictionParams, 4> perWheelMaterialFriction_{};
        std::array<::physx::vehicle2::PxVehicleRoadGeometryState, 4> roadGeometryStates_{};
        std::array<RoadOverride, 4> roadOverrides_{};
        RoadOverrideComponent roadOverrideComponent_{};
        std::array<WheelTorque, 4> wheelTorques_{};
        WheelTorqueComponent wheelTorqueComponent_{};

        ChassisQueryFilter queryFilter_{};

        ::physx::vehicle2::PxVehiclePhysXSimulationContext simContext_{};
        ::physx::vehicle2::PxVehicleComponentSequence componentSequence_{};
        ::physx::PxU8 substepGroupHandle_ = 0;
    };

}// namespace threepp

#endif//THREEPP_PHYSX_VEHICLE_BASE_HPP
