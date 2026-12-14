// ============================================================================
//  FPS demo — the drones
//  Included inside namespace {} in main.cpp — not a standalone header.
//  Requires: fps_constants.hpp, fps_fx.hpp, fps_audio.hpp, PhysX, threepp types
//
//  A drone is a PhysX body with four propellers, and nothing holds it up but
//  the thrust each of them gives where it sits. A flight controller like a real
//  one's tilts it toward where it wants to go and shares the work out between
//  the four. It is never told that one has been shot off: the thrust is simply
//  missing, and the machine flips over and comes down by itself, onto whatever
//  is under it.
// ============================================================================

struct DroneType {
    float mass;         // kg
    float arm;          // m, a propeller's place along x and along z
    float rotor;        // m, its radius
    Vector3 hull;       // half extents
    Vector3 inertia;    // kg m^2
    int hp;             // rounds it can take, two in one propeller do as well
    float speed;        // m/s
    float accel;        // m/s^2 sideways, so how far it tilts
    float agility;      // rad/s, of its attitude control
    float blast;        // size of its explosion, 1 is the full radius
    int blastDamage;
};

const DroneType kGunner{3.6f, 0.33f, 0.21f, {0.16f, 0.08f, 0.25f}, {0.16f, 0.26f, 0.16f}, 5, 7.f, 9.f, 9.f, 0.75f, 18};
const DroneType kDiver{1.6f, 0.20f, 0.135f, {0.08f, 0.06f, 0.17f}, {0.035f, 0.055f, 0.035f}, 2, 14.f, 26.f, 13.f, 1.f, 42};

struct Drone {
    enum class State { Parked,
                       Flying,
                       Falling };

    const DroneType* type = nullptr;
    bool diver = false;
    size_t slot = 0;// among those of its type
    PxRigidDynamic* body = nullptr;
    std::shared_ptr<Object3D> node;// follows the body
    std::unique_ptr<PositionalAudio> sound;

    State state = State::Parked;
    int hp = 0;
    std::array<int, 4> rotors{};// rounds each can take: 2 whole, 1 cracked, 0 gone
    std::array<float, 4> thrust{};
    std::array<float, 4> turn{};
    float age = 0.f, stateTime = 0.f;
    Vector3 want;// the velocity it flies at
    float wantYaw = 0.f;
    Vector3 velocity;// before the last step: what it hit something with
    bool touched = false;

    // where it keeps to, round the player
    float orbit = 0.f, orbitSpeed = 0.f, radius = 0.f, height = 0.f;
    float seen = 0.f, unseen = 0.f;// s with and without a line to the player
    float cooldown = 0.f;
    float charge = 0.f;// > 0: about to fire, or to dive
    int burst = 0;
    float burstTimer = 0.f, beep = 0.f;
    bool diving = false;
    float dodge = 0.f, dodgeWay = 1.f;// s of getting out of the way of fire

    [[nodiscard]] bool flying() const { return state == State::Flying; }
    [[nodiscard]] Vector3 position() const { return fromPxVec3(body->getGlobalPose().p); }
};

// Propeller i: front right, front left, back left, back right.
Vector3 rotorPlace(const DroneType& t, int i) {
    const float x = (i == 0 || i == 3) ? t.arm : -t.arm;
    const float z = (i == 0 || i == 1) ? t.arm : -t.arm;
    return {x, t.hull.y * 0.5f, z};
}

// Loose parts of drones, each a body of its own.
struct Wreckage {
    Instances instances;
    std::vector<PxRigidDynamic*> bodies;
    std::vector<float> left;

    Wreckage(Scene& scene, PhysxWorld& world, const std::shared_ptr<BufferGeometry>& geometry,
             const std::shared_ptr<Material>& material, const Vector3& half, float mass, size_t n)
        : instances(scene, geometry, material, n), left(n, 0.f) {
        for (size_t i = 0; i < n; ++i) {
            auto* b = world.addDynamic(PxBoxGeometry(toPxVec3(half)), PxTransform(PxVec3(0.f, kParkY, 0.f)), 100.f);
            PxRigidBodyExt::setMassAndUpdateInertia(*b, mass);
            b->setAngularDamping(0.4f);
            b->setActorFlag(PxActorFlag::eDISABLE_SIMULATION, true);
            bodies.push_back(b);
        }
    }
    void add(const PxTransform& at, const PxVec3& velocity, const PxVec3& spin) {
        const size_t i = instances.take();
        auto* b = bodies[i];
        b->setActorFlag(PxActorFlag::eDISABLE_SIMULATION, false);
        b->setGlobalPose(at);
        b->setLinearVelocity(velocity);
        b->setAngularVelocity(spin);
        left[i] = frand(7.f, 10.f);
    }
    void update(float dt) {
        for (size_t i = 0; i < bodies.size(); ++i) {
            if (left[i] <= 0.f) continue;
            left[i] -= dt;
            if (left[i] <= 0.f) {
                bodies[i]->setActorFlag(PxActorFlag::eDISABLE_SIMULATION, true);
                bodies[i]->setGlobalPose(PxTransform(PxVec3(0.f, kParkY, 0.f)));
                instances.park(i);
                continue;
            }
            const auto p = bodies[i]->getGlobalPose();
            const float s = std::min(1.f, left[i] * 2.f);
            Matrix4 m;
            m.compose(fromPxVec3(p.p), fromPxQuat(p.q), Vector3(s, s, s));
            instances.set(i, m);
        }
        instances.upload();
    }
};

// How the drones of one type are drawn: a few meshes for all of them together.
struct DroneLook {
    std::unique_ptr<Instances> frame, shell, eyes, guards, blades, discs, lamps;
    float eyeSize;

    DroneLook(Scene& scene, const DroneType& t, size_t n, const Color& paint, const Color& eye, float eyeSize)
        : eyeSize(eyeSize) {

        const auto dark = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x23272e).roughness(0.45f).metalness(0.35f));
        const auto painted = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(paint).roughness(0.38f).metalness(0.1f));

        frame = std::make_unique<Instances>(scene, frameGeometry(t), dark, n);
        shell = std::make_unique<Instances>(scene, shellGeometry(t), painted, n);
        eyes = std::make_unique<Instances>(scene, SphereGeometry::create(1.f, 16, 12), glowing(eye, 7.f), n, false);
        guards = std::make_unique<Instances>(scene, guardGeometry(t), dark, n * 4);
        blades = std::make_unique<Instances>(scene, bladeGeometry(t), dark, n * 4);
        // what a propeller is at speed: a shade on the air
        auto blur = MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x15181d).roughness(0.6f).metalness(0.f));
        blur->transparent = true;
        blur->opacity = 0.2f;
        blur->depthWrite = false;
        discs = std::make_unique<Instances>(scene, CylinderGeometry::create(t.rotor, t.rotor, 0.004f, 28), blur, n * 4, false);
        // one under each motor: steady, flickering once the propeller is cracked
        lamps = std::make_unique<Instances>(scene, SphereGeometry::create(t.rotor * 0.15f, 12, 8), glowing(eye, 3.5f), n * 4, false);
    }

    static std::shared_ptr<BufferGeometry> merged(const std::vector<std::shared_ptr<BufferGeometry>>& parts) {
        return mergeBufferGeometries(parts);
    }

    static std::shared_ptr<BufferGeometry> frameGeometry(const DroneType& t) {
        std::vector<std::shared_ptr<BufferGeometry>> parts;
        auto hull = BoxGeometry::create(t.hull.x * 1.5f, t.hull.y * 1.5f, t.hull.z * 1.9f);
        parts.push_back(hull);
        for (int i = 0; i < 4; ++i) {
            const Vector3 p = rotorPlace(t, i);
            const float length = std::sqrt(p.x * p.x + p.z * p.z);
            auto arm = BoxGeometry::create(t.rotor * 0.22f, t.hull.y * 0.45f, length);
            arm->translate(0.f, 0.f, length * 0.5f);
            arm->rotateY(std::atan2(p.x, p.z));
            parts.push_back(arm);
            auto motor = CylinderGeometry::create(t.rotor * 0.16f, t.rotor * 0.2f, t.hull.y * 1.1f, 14);
            motor->translate(p.x, p.y * 0.7f, p.z);
            parts.push_back(motor);
        }
        // the barrel, or the nose that goes off
        auto barrel = CylinderGeometry::create(t.hull.x * 0.2f, t.hull.x * 0.24f, t.hull.z * 1.1f, 12);
        barrel->rotateX(math::PI / 2);
        barrel->translate(0.f, -t.hull.y * 1.15f, t.hull.z * 0.75f);
        parts.push_back(barrel);
        auto housing = BoxGeometry::create(t.hull.x * 0.8f, t.hull.y * 0.9f, t.hull.z * 0.9f);
        housing->translate(0.f, -t.hull.y * 1.05f, t.hull.z * 0.1f);
        parts.push_back(housing);
        return merged(parts);
    }
    static std::shared_ptr<BufferGeometry> shellGeometry(const DroneType& t) {
        auto top = RoundedBoxGeometry::create(t.hull.x * 1.75f, t.hull.y * 1.1f, t.hull.z * 1.7f, 4, t.hull.y * 0.42f);
        top->translate(0.f, t.hull.y * 0.75f, -t.hull.z * 0.12f);
        return top;
    }
    static std::shared_ptr<BufferGeometry> guardGeometry(const DroneType& t) {
        auto ring = TorusGeometry::create(t.rotor * 1.05f, t.rotor * 0.075f, 8, 28);
        ring->rotateX(math::PI / 2);
        return ring;
    }
    static std::shared_ptr<BufferGeometry> bladeGeometry(const DroneType& t) {
        return BoxGeometry::create(t.rotor * 1.9f, 0.007f, t.rotor * 0.18f);
    }

    void draw(const Drone& d) {
        const size_t i = d.slot;
        if (d.state == Drone::State::Parked) {
            for (auto* part : {&frame, &shell, &eyes}) (*part)->park(i);
            for (size_t r = 0; r < 4; ++r) {
                for (auto* part : {&guards, &blades, &discs, &lamps}) (*part)->park(i * 4 + r);
            }
            return;
        }
        const Matrix4& at = *d.node->matrixWorld;
        frame->set(i, at);
        shell->set(i, at);

        Matrix4 local, m;
        const float s = eyeSize * (1.f + 1.3f * std::clamp(d.charge * 2.f, 0.f, 1.f) + (d.diving ? 0.8f : 0.f));
        local.compose(Vector3(0.f, d.type->hull.y * 0.1f, d.type->hull.z * 0.98f), Quaternion(), Vector3(s, s, s * 0.6f));
        eyes->set(i, m.multiplyMatrices(at, local));

        for (int r = 0; r < 4; ++r) {
            const size_t k = i * 4 + static_cast<size_t>(r);
            if (!d.rotors[r]) {
                for (auto* part : {&guards, &blades, &discs, &lamps}) (*part)->park(k);
                continue;
            }
            const Vector3 p = rotorPlace(*d.type, r) + Vector3(0.f, d.type->hull.y * 0.35f, 0.f);
            local.makeTranslation(p.x, p.y, p.z);
            guards->set(k, m.multiplyMatrices(at, local));
            discs->set(k, m);
            const bool lit = d.rotors[r] > 1 || std::fmod(d.age * 11.f, 1.f) < 0.45f;
            if (lit) lamps->set(k, m.multiplyMatrices(at, local.makeTranslation(p.x, -d.type->hull.y * 0.28f, p.z)));
            else lamps->park(k);
            Quaternion q;
            q.setFromAxisAngle(Vector3(0, 1, 0), d.turn[r]);
            local.compose(p, q, Vector3(1, 1, 1));
            blades->set(k, m.multiplyMatrices(at, local));
        }
    }
    void upload() {
        for (auto* part : {&frame, &shell, &eyes, &guards, &blades, &discs, &lamps}) (*part)->upload();
    }
};

// What the drones know of the player.
struct Prey {
    Vector3 chest, velocity;
    bool alive = true;
};

class Fleet {

public:
    enum class Hit { Hull,
                     Rotor,
                     Destroyed };

    std::vector<std::unique_ptr<Drone>> drones;

    // What the game does about it. `by` is never null.
    std::function<void(const Vector3& from, const Vector3& dir)> onShoot;
    std::function<void(const Vector3& at, const Drone& by)> onBlast;

    Fleet(Scene& scene, PhysxWorld& world, SoundBank& sfx, Effects& fx)
        : world_(world), sfx_(sfx), fx_(fx),
          gunners_(scene, kGunner, kGunnerPool, Color(0xd9822b), Color(1.f, 0.16f, 0.02f), 0.045f),
          divers_(scene, kDiver, kDiverPool, Color(0xc2272d), Color(1.f, 0.02f, 0.01f), 0.034f),
          guards_(scene, world, DroneLook::guardGeometry(kGunner), MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x23272e).roughness(0.45f).metalness(0.35f)),
                  {kGunner.rotor, 0.02f, kGunner.rotor}, 0.15f, 16),
          shells_(scene, world, DroneLook::shellGeometry(kGunner), MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x3a2a1c).roughness(0.9f).metalness(0.1f)),
                  {kGunner.hull.x * 0.9f, kGunner.hull.y * 0.8f, kGunner.hull.z * 0.8f}, 0.7f, 8),
          bits_(scene, world, armGeometry(), MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x1b1e23).roughness(0.6f).metalness(0.4f)),
                {0.03f, 0.03f, 0.12f}, 0.2f, 32) {

        for (size_t i = 0; i < kGunnerPool; ++i) build(kGunner, false, i);
        for (size_t i = 0; i < kDiverPool; ++i) build(kDiver, true, i);
        substep_ = world_.onPreSubstep([this](float h) {
            for (auto& d : drones)
                if (d->state != Drone::State::Parked) fly(*d, h);
        });
    }
    ~Fleet() { world_.removeSubstepCallback(substep_); }
    Fleet(const Fleet&) = delete;
    Fleet& operator=(const Fleet&) = delete;

    [[nodiscard]] int flying() const {
        return static_cast<int>(std::count_if(drones.begin(), drones.end(), [](const auto& d) { return d->flying(); }));
    }

    // Comes in over the wall. False if all of its type are in use.
    bool launch(bool diver) {
        for (auto& p : drones) {
            auto& d = *p;
            if (d.diver != diver || d.state != Drone::State::Parked) continue;
            const float a = frand(-math::PI, math::PI);
            const Vector3 at(std::sin(a) * 36.f, frand(7.f, 9.f), std::cos(a) * 36.f);
            d.state = Drone::State::Flying;
            d.hp = d.type->hp;
            d.rotors.fill(2);
            d.thrust.fill(d.type->mass * kGravity * 0.25f);
            d.age = d.stateTime = d.seen = d.unseen = d.charge = d.dodge = 0.f;
            d.burst = 0;
            d.diving = d.touched = false;
            d.orbit = a + frand(-0.6f, 0.6f);
            d.orbitSpeed = frand(0.22f, 0.5f) * (frand(0.f, 1.f) < 0.5f ? -1.f : 1.f);
            d.radius = diver ? frand(11.f, 14.f) : frand(10.f, 16.f);
            d.height = diver ? frand(4.5f, 6.5f) : frand(3.6f, 6.4f);
            d.cooldown = frand(0.6f, 2.2f);
            d.wantYaw = wrapPi(a + math::PI);
            d.body->setActorFlag(PxActorFlag::eDISABLE_SIMULATION, false);
            d.body->setGlobalPose(PxTransform(toPxVec3(at), PxQuat(d.wantYaw, PxVec3(0, 1, 0))));
            d.body->setLinearVelocity(PxVec3(-std::sin(a), 0.f, -std::cos(a)) * 5.f);
            d.body->setAngularVelocity(PxVec3(0.f));
            if (d.sound) {
                d.sound->setVolume((diver ? 0.3f : 0.4f) * kLoudness);
                d.sound->play();
            }
            return true;
        }
        return false;
    }

    // A round into one. `part` is what PhysX said was hit: 0 the hull, or 1 to 4.
    Hit hit(Drone& d, int part, const Vector3& at, const Vector3& dir) {
        PxRigidBodyExt::addForceAtPos(*d.body, toPxVec3(dir * kBulletImpulse), toPxVec3(at), PxForceMode::eIMPULSE);
        d.dodge = 0.55f;
        d.dodgeWay = frand(0.f, 1.f) < 0.5f ? -1.f : 1.f;
        --d.hp;// wherever it lands
        if (part > 0 && d.rotors[static_cast<size_t>(part - 1)] > 0 && --d.rotors[static_cast<size_t>(part - 1)] == 0) {
            breakRotor(d, part - 1, dir);
            return Hit::Rotor;
        }
        if (d.hp > 0) return Hit::Hull;
        explode(d);
        return Hit::Destroyed;
    }

    // The blast of something else reaches them.
    void shockwave(const Vector3& at, float radius, float impulse) {
        for (auto& p : drones) {
            auto& d = *p;
            if (d.state == Drone::State::Parked) continue;
            const Vector3 away = d.position() - at;
            const float distance = away.length();
            if (distance > radius || distance < 1e-3f) continue;
            const float share = 1.f - distance / radius;
            d.body->addForce(toPxVec3(away * (impulse * share / distance)), PxForceMode::eIMPULSE);
            if (share < 0.3f || !d.flying()) continue;
            // it loses the propeller that faces the blast
            int nearest = 0;
            float best = 1e9f;
            for (int r = 0; r < 4; ++r) {
                if (!d.rotors[r]) continue;
                const float q = (worldRotor(d, r) - at).lengthSq();
                if (q < best) {
                    best = q;
                    nearest = r;
                }
            }
            breakRotor(d, nearest, away * (1.f / distance));
        }
    }

    void update(float dt, const Prey& prey) {
        int attacking = 0;
        for (const auto& d : drones)
            if (d->flying() && (d->charge > 0.f || d->burst > 0 || d->diving)) ++attacking;

        for (auto& p : drones) {
            auto& d = *p;
            if (d.state == Drone::State::Parked) continue;
            d.age += dt;
            d.stateTime += dt;
            d.velocity = fromPxVec3(d.body->getLinearVelocity());
            if (d.flying()) think(d, prey, dt, attacking);
        }
    }

    // After the physics: what has crashed goes off, and the rest is drawn.
    void settle(float dt) {
        for (auto& p : drones) {
            auto& d = *p;
            if (d.state != Drone::State::Parked) {
                const Vector3 at = d.position();
                const bool fell = d.state == Drone::State::Falling && (d.touched || d.stateTime > 4.f);
                const bool rammed = d.flying() && d.touched && (d.diving || d.velocity.length() > 9.f);
                if (fell || rammed || at.y < -2.f || at.length() > 70.f) explode(d);
                d.touched = false;
            }
            if (d.state != Drone::State::Parked) {
                d.node->updateMatrixWorld(true);
                float mean = 0.f;
                for (int r = 0; r < 4; ++r) {
                    const float share = d.thrust[r] / (d.type->mass * kGravity * 0.25f);
                    mean += 0.25f * share;
                    d.turn[r] = std::fmod(d.turn[r] + (r % 2 ? -1.f : 1.f) * (50.f + 25.f * share) * dt, 2.f * math::PI);
                }
                if (d.sound) {
                    d.sound->position.copy(d.node->position);
                    d.sound->updateMatrixWorld(true);
                    d.sound->setPlaybackRate(std::clamp(0.72f + 0.28f * mean + (d.diving ? 0.35f : 0.f), 0.3f, 2.2f));
                }
            }
            (d.diver ? divers_ : gunners_).draw(d);
        }
        gunners_.upload();
        divers_.upload();
        guards_.update(dt);
        shells_.update(dt);
        bits_.update(dt);
    }

    void clear() {
        for (auto& d : drones) park(*d);
    }

    void explode(Drone& d) {
        if (d.state == Drone::State::Parked) return;
        const PxTransform pose = d.body->getGlobalPose();
        const PxVec3 v = d.body->getLinearVelocity();
        const Vector3 at = fromPxVec3(pose.p);
        const auto thrown = [&](float speed) { return v * 0.6f + toPxVec3(randomDirection() * speed) + PxVec3(0.f, 2.5f, 0.f); };
        for (int r = 0; r < 4; ++r) {
            const PxTransform there = pose * PxTransform(toPxVec3(rotorPlace(*d.type, r)));
            if (d.rotors[r] && !d.diver) guards_.add(there, thrown(5.f), toPxVec3(randomDirection() * 20.f));
            bits_.add(there, thrown(7.f), toPxVec3(randomDirection() * 25.f));
        }
        if (!d.diver) shells_.add(pose, thrown(3.f), toPxVec3(randomDirection() * 9.f));

        park(d);
        if (onBlast) onBlast(at, d);
    }

private:
    PhysxWorld& world_;
    SoundBank& sfx_;
    Effects& fx_;
    DroneLook gunners_, divers_;
    Wreckage guards_, shells_, bits_;
    PhysxWorld::SubstepHandle substep_{};

    // An arm that has come off, with its motor at the end and half a blade.
    static std::shared_ptr<BufferGeometry> armGeometry() {
        auto arm = BoxGeometry::create(0.035f, 0.026f, 0.2f);
        auto motor = CylinderGeometry::create(0.03f, 0.036f, 0.065f, 12);
        motor->translate(0.f, 0.02f, 0.1f);
        auto blade = BoxGeometry::create(0.14f, 0.006f, 0.03f);
        blade->rotateZ(0.25f);
        blade->translate(0.07f, 0.065f, 0.1f);
        return DroneLook::merged({arm, motor, blade});
    }

    void build(const DroneType& t, bool diver, size_t slot) {
        auto d = std::make_unique<Drone>();
        d->type = &t;
        d->diver = diver;
        d->slot = slot;
        d->node = Object3D::create();
        d->sound = sfx_.rotors(diver);
        auto* body = world_.addDynamic(PxBoxGeometry(toPxVec3(t.hull)), PxTransform(PxVec3(0.f, kParkY, 0.f)), 100.f);
        for (int r = 0; r < 4; ++r) {
            PxShape* s = world_.physics().createShape(PxBoxGeometry(t.rotor * 0.85f, 0.05f, t.rotor * 0.85f), world_.defaultMaterial(), true);
            s->setLocalPose(PxTransform(toPxVec3(rotorPlace(t, r) + Vector3(0.f, t.hull.y * 0.35f, 0.f))));
            s->userData = reinterpret_cast<void*>(static_cast<std::intptr_t>(r + 1));
            body->attachShape(*s);
            s->release();
        }
        body->setMass(t.mass);
        body->setCMassLocalPose(PxTransform(PxIdentity));
        body->setMassSpaceInertiaTensor(toPxVec3(t.inertia));
        body->setLinearDamping(0.15f);
        body->setAngularDamping(0.3f);
        body->setMaxAngularVelocity(40.f);
        body->userData = d.get();
        body->setActorFlag(PxActorFlag::eDISABLE_SIMULATION, true);
        world_.bind(*d->node, *body);
        world_.watchContacts(body, [p = d.get()](const ContactEvent& e) {
            if (e.touchFound) p->touched = true;
        });
        d->body = body;
        drones.push_back(std::move(d));
    }

    void park(Drone& d) {
        if (d.state == Drone::State::Parked) return;
        d.state = Drone::State::Parked;
        d.body->setGlobalPose(PxTransform(PxVec3(0.f, kParkY, 0.f)));
        d.body->setActorFlag(PxActorFlag::eDISABLE_SIMULATION, true);
        if (d.sound) d.sound->stop();
    }

    Vector3 worldRotor(const Drone& d, int r) const {
        return fromPxVec3(d.body->getGlobalPose().transform(toPxVec3(rotorPlace(*d.type, r))));
    }

    void breakRotor(Drone& d, int r, const Vector3& dir) {
        d.rotors[r] = 0;
        const Vector3 at = worldRotor(d, r);
        const PxTransform pose(toPxVec3(at), d.body->getGlobalPose().q);
        const PxVec3 v = d.body->getLinearVelocity();
        if (!d.diver) guards_.add(pose, v + toPxVec3(dir * 4.f + randomDirection() * 2.f + Vector3(0, 3.f, 0)), toPxVec3(randomDirection() * 25.f));
        bits_.add(pose, v + toPxVec3(dir * 5.f + randomDirection() * 3.f), toPxVec3(randomDirection() * 30.f));
        fx_.metalHit(at, Vector3(0, 1, 0), dir, 20);
        sfx_.rotorSnap.playAt(at, 1.f, frand(0.9f, 1.1f));
        if (d.flying()) {
            d.state = Drone::State::Falling;
            d.stateTime = 0.f;
            d.charge = 0.f;
            d.burst = 0;
            d.diving = false;
        }
    }

    // The flight controller, once per physics step.
    static void fly(Drone& d, float h) {
        const DroneType& t = *d.type;
        const PxTransform pose = d.body->getGlobalPose();
        const PxVec3 v = d.body->getLinearVelocity();
        const PxVec3 w = d.body->getAngularVelocity();
        const PxVec3 up = pose.q.getBasisVector1();
        const PxVec3 nose = pose.q.getBasisVector2();

        // the acceleration it wants, and the thrust that gives it
        PxVec3 a = (toPxVec3(d.want) - v) * 3.2f;
        const float level = std::sqrt(a.x * a.x + a.z * a.z);
        if (level > t.accel) {
            a.x *= t.accel / level;
            a.z *= t.accel / level;
        }
        a.y = std::clamp(a.y, -9.f, 12.f) + kGravity;
        const float weight = t.mass * kGravity;
        const float total = std::clamp(t.mass * a.dot(up), 0.15f * weight, 2.2f * weight);

        // the turn that points the propellers that way, and the nose at the player
        PxVec3 error = up.cross(a.getNormalized());
        if (up.dot(a) < 0.f && error.magnitudeSquared() > 1e-6f) error.normalize();
        const float yaw = wrapPi(d.wantYaw - std::atan2(nose.x, nose.z));
        const PxVec3 spin = error * (t.agility * t.agility) + up * (std::clamp(yaw, -0.6f, 0.6f) * 22.f) - w * (1.7f * t.agility);
        const PxVec3 torque = pose.q.rotateInv(spin).multiply(toPxVec3(t.inertia));

        constexpr float kTwist = 0.07f;// m, the torque a propeller gives per newton
        const float lag = ease(28.f, h);
        float twist = 0.f;
        for (int r = 0; r < 4; ++r) {
            const Vector3 p = rotorPlace(t, r);
            const float way = r % 2 ? -1.f : 1.f;
            const float turn = std::clamp(way * torque.y / (4.f * kTwist), -0.06f * weight, 0.06f * weight);
            const float wanted = total * 0.25f - p.z * torque.x / (4.f * t.arm * t.arm) + p.x * torque.z / (4.f * t.arm * t.arm) + turn;
            d.thrust[r] += (std::clamp(wanted, 0.f, 0.7f * weight) - d.thrust[r]) * lag;
            // what is left of the propeller decides, and the controller is not told
            if (d.rotors[r] == 0) d.thrust[r] = 0.f;
            if (d.rotors[r] == 1) d.thrust[r] *= 0.94f + 0.06f * std::sin(d.age * 70.f);
            PxRigidBodyExt::addLocalForceAtLocalPos(*d.body, PxVec3(0.f, d.thrust[r], 0.f), toPxVec3(p));
            twist += way * d.thrust[r] * kTwist;
        }
        d.body->addTorque(up * twist);
    }

    [[nodiscard]] bool clear(const Vector3& from, const Vector3& to) const {
        const Vector3 d = to - from;
        const float length = d.length();
        PxRaycastBuffer hit;
        return length < 1e-3f || !world_.scene().raycast(toPxVec3(from), toPxVec3(d * (1.f / length)), length, hit, PxHitFlags(PxHitFlag::eDEFAULT),
                                                         PxQueryFilterData(PxQueryFlag::eSTATIC));
    }

    void think(Drone& d, const Prey& prey, float dt, int& attacking) {
        const Vector3 at = d.position();
        const Vector3 to = prey.chest - at;
        const float distance = to.length();
        d.wantYaw = std::atan2(to.x, to.z);

        const bool inside = std::abs(at.x) < kArena && std::abs(at.z) < kArena;
        if (prey.alive && inside && clear(at, prey.chest)) {
            d.seen += dt;
            d.unseen = 0.f;
        } else {
            d.seen = 0.f;
            d.unseen += dt;
        }

        // round the player, and quicker round to where it can be seen from
        d.orbit += d.orbitSpeed * (d.unseen > 1.f ? 3.f : 1.f) * dt;
        Vector3 post = prey.chest + Vector3(std::sin(d.orbit) * d.radius, 0.f, std::cos(d.orbit) * d.radius);
        const float edge = kArena - 2.f;
        post.x = std::clamp(post.x, -edge, edge);
        post.z = std::clamp(post.z, -edge, edge);
        post.y = std::max(prey.chest.y + d.height - 1.f, 3.f) + 0.35f * std::sin(d.age * 1.3f + d.orbitSpeed * 20.f);
        d.want = (post - at) * 1.1f;
        const float fastest = d.type->speed * (d.diver ? 0.6f : 1.f);
        if (d.want.length() > fastest) d.want.setLength(fastest);

        if (d.dodge > 0.f && !d.diving) {
            d.dodge -= dt;
            d.want += Vector3(to.z, 0.f, -to.x).normalize() * (d.dodgeWay * 8.f) + Vector3(0.f, 2.f, 0.f);
        }

        d.cooldown -= dt;
        if (d.diver) dive(d, prey, at, distance, dt, attacking);
        else shoot(d, prey, at, distance, dt, attacking);

        // out of each other's way
        for (const auto& o : drones) {
            if (o.get() == &d || !o->flying()) continue;
            const Vector3 away = at - o->position();
            const float gap = away.length();
            if (gap < 2.4f && gap > 1e-3f) d.want += away * ((2.4f - gap) * 2.5f / gap);
        }
        // and over what is ahead
        if (!d.diving && d.want.length() > 0.5f) {
            PxSweepBuffer hit;
            const Vector3 ahead = d.want.clone().normalize();
            if (world_.scene().sweep(PxSphereGeometry(d.type->arm * 1.8f), PxTransform(toPxVec3(at)), toPxVec3(ahead), 1.5f + d.want.length() * 0.5f, hit,
                                     PxHitFlags(PxHitFlag::eDEFAULT), PxQueryFilterData(PxQueryFlag::eSTATIC)) &&
                hit.hasBlock) {
                d.want.x *= 0.35f;
                d.want.z *= 0.35f;
                d.want.y = 5.f;
            }
        }
    }

    // No more than two of them come at the player at a time.
    void shoot(Drone& d, const Prey& prey, const Vector3& at, float distance, float dt, int& attacking) {
        if (d.burst > 0) {
            d.want *= 0.5f;
            d.burstTimer -= dt;
            if (d.burstTimer > 0.f) return;
            d.burstTimer = 0.13f;
            --d.burst;
            Vector3 muzzle(0.f, -d.type->hull.y * 1.15f, d.type->hull.z * 1.35f);
            d.node->localToWorld(muzzle);
            // at where the player will be, if half of what it sees is right
            const Vector3 aim = prey.chest + prey.velocity * (0.55f * distance / kBoltSpeed) - muzzle;
            Vector3 dir = aim.clone().normalize() + randomDirection() * 0.028f;
            if (onShoot) onShoot(muzzle, dir.normalize());
            if (d.burst == 0) d.cooldown = frand(2.6f, 4.6f);
            return;
        }
        if (d.charge > 0.f) {
            d.charge -= dt;
            if (d.charge <= 0.f) {
                d.charge = 0.f;
                d.burst = 4;
                d.burstTimer = 0.f;
            }
            return;
        }
        if (d.cooldown <= 0.f && d.seen > 0.35f && distance < 32.f && attacking < 2) {
            ++attacking;
            d.charge = 0.42f;
            sfx_.charge.playAt(at);
        }
    }

    void dive(Drone& d, const Prey& prey, const Vector3& at, float distance, float dt, int& attacking) {
        if (d.diving) {
            d.want = (prey.chest + prey.velocity * std::min(0.5f, distance / d.type->speed) - at).normalize() * d.type->speed;
            d.beep -= dt;
            if (d.beep <= 0.f) {
                sfx_.beep.playAt(at, 1.f, 1.25f);
                d.beep = 0.07f;
            }
            if (distance < 1.3f) {
                explode(d);
            } else if (d.stateTime > 3.f) {
                d.diving = false;
                d.cooldown = 2.f;
            }
            return;
        }
        if (d.charge > 0.f) {
            d.want *= 0.2f;
            d.beep -= dt;
            if (d.beep <= 0.f) {
                sfx_.beep.playAt(at);
                d.beep = 0.16f;
            }
            d.charge -= dt;
            if (d.charge <= 0.f) {
                d.charge = 0.f;
                d.diving = true;
                d.stateTime = 0.f;
            }
            return;
        }
        if (d.cooldown <= 0.f && d.seen > 0.3f && distance < 20.f && attacking < 2) {
            ++attacking;
            d.charge = 0.75f;
            d.beep = 0.f;
        }
    }
};
