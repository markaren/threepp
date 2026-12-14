// ============================================================================
//  FPS demo — effects: sparks, tracers, brass, bullet holes, dust, explosions
//  Included inside namespace {} in main.cpp — not a standalone header.
//  Requires: fps_constants.hpp, PhysX and threepp types
//
//  Nothing here is added to the scene or taken out of it while the game runs.
//  What comes and goes is an instance of an InstancedMesh, or a particle of a
//  ParticleField: to a deferred renderer a new mesh is a new scene, and a
//  hitch on every shot.
// ============================================================================

// Where instances wait that are not in use: under the floor.
constexpr float kParkY = -7.f;

Matrix4 parked() {
    Matrix4 m;
    m.makeScale(0.001f, 0.001f, 0.001f);
    m.setPosition(0.f, kParkY, 0.f);
    return m;
}

// A fixed number of one thing, each with a place of its own or parked. take()
// gives the next one round the ring, the oldest when all are in use.
struct Instances {
    std::shared_ptr<InstancedMesh> mesh;
    size_t next = 0;

    Instances(Scene& scene, const std::shared_ptr<BufferGeometry>& geometry,
              const std::shared_ptr<Material>& material, size_t n, bool shadow = true)
        : mesh(InstancedMesh::create(geometry, material, n)) {
        mesh->frustumCulled = false;// they are all over the place
        mesh->castShadow = shadow;
        mesh->receiveShadow = true;
        const auto m = parked();
        for (size_t i = 0; i < n; ++i) mesh->setMatrixAt(i, m);
        scene.add(mesh);
    }
    size_t take() {
        const size_t i = next;
        next = (next + 1) % mesh->count();
        return i;
    }
    void set(size_t i, const Matrix4& m) { mesh->setMatrixAt(i, m); }
    void park(size_t i) { mesh->setMatrixAt(i, parked()); }
    void upload() { mesh->instanceMatrix()->needsUpdate(); }
};

// `color` is light, not paint: linear, and green and blue in it go a long way.
std::shared_ptr<MeshStandardMaterial> glowing(const Color& color, float intensity) {
    auto m = MeshStandardMaterial::create(MeshStandardMaterial::Params{}
                                                  .color(0x000000)
                                                  .roughness(1.f)
                                                  .metalness(0.f)
                                                  .emissive(color)
                                                  .emissiveIntensity(intensity));
    // Light throws no shadow. With ray-traced shadows castShadow is not asked,
    // but what is blended is let through.
    m->transparent = true;
    return m;
}

// Where a flash waits until it is seen. It is moved and never hidden: on Vulkan
// the frame a sprite appears in took 10 ms longer with a tracer in the air,
// which was every shot of a burst but the first.
constexpr float kAway = 150.f;// m, down

// Stretches a 1 m box along a direction: a streak of light.
Matrix4 streak(const Vector3& centre, const Vector3& direction, float length, float thickness) {
    Quaternion q;
    q.setFromUnitVectors(Vector3(0, 0, 1), direction);
    Matrix4 m;
    m.compose(centre, q, Vector3(thickness, thickness, length));
    return m;
}

// ---- sparks and chips -------------------------------------------------------
// Both fly, fall and bounce once or twice; a spark is drawn as long as it is
// fast, a chip tumbles.
struct Scatter {
    struct Bit {
        Vector3 pos, vel, spin;
        float age = 0.f, life = 0.f, size = 0.f, floor = 0.f;
        bool live = false;
    };
    Instances instances;
    std::vector<Bit> bits;
    bool glows;

    Scatter(Scene& scene, const std::shared_ptr<Material>& material, size_t n, bool glows)
        : instances(scene, BoxGeometry::create(1.f, 1.f, 1.f), material, n, false), bits(n), glows(glows) {}

    void add(const Vector3& pos, const Vector3& vel, float life, float size, float floor) {
        auto& b = bits[instances.take()];
        b = {pos, vel, randomDirection() * frand(8.f, 30.f), 0.f, life, size, floor, true};
    }

    void update(float dt, const Vector3& eye) {
        for (size_t i = 0; i < bits.size(); ++i) {
            auto& b = bits[i];
            if (!b.live) continue;
            b.age += dt;
            if (b.age >= b.life) {
                b.live = false;
                instances.park(i);
                continue;
            }
            b.vel.y -= kGravity * 0.7f * dt;
            b.vel *= std::exp(-(glows ? 1.6f : 0.6f) * dt);
            b.pos += b.vel * dt;
            if (b.pos.y < b.floor + b.size * 0.5f && b.vel.y < 0.f) {
                b.pos.y = b.floor + b.size * 0.5f;
                b.vel.y *= -0.35f;
                b.vel.x *= 0.6f;
                b.vel.z *= 0.6f;
                b.spin *= 0.4f;
            }
            const float left = 1.f - b.age / b.life;
            if (glows) {
                // one that flies past the eye would be a bar across the screen
                const float clear = std::clamp((b.pos - eye).length() * 0.6f - 0.3f, 0.02f, 1.f);
                const float speed = b.vel.length();
                const Vector3 along = speed > 1e-3f ? b.vel * (1.f / speed) : Vector3(0, 1, 0);
                instances.set(i, streak(b.pos, along, std::clamp(speed * 0.022f, 0.012f, 0.4f) * clear, b.size * std::sqrt(left) * clear));
            } else {
                const float angle = b.spin.length() * b.age;
                Quaternion q;
                q.setFromAxisAngle(b.spin.clone().normalize(), angle);
                Matrix4 m;
                m.compose(b.pos, q, Vector3(b.size, b.size * 0.6f, b.size * 0.8f) * std::min(1.f, left * 4.f));
                instances.set(i, m);
            }
        }
        instances.upload();
    }
};

// ---- rounds in flight -------------------------------------------------------
// The player's are only drawn: their hit was found when they were fired. A
// drone's bolt is a thing in the world, and main.cpp asks what it meets.
struct Tracers {
    struct Round {
        Vector3 pos, dir;
        float left = 0.f;
    };
    Instances instances;
    std::vector<Round> rounds;

    Tracers(Scene& scene, size_t n)
        : instances(scene, BoxGeometry::create(1.f, 1.f, 1.f), glowing(Color(1.f, 0.42f, 0.10f), 5.f), n, false), rounds(n) {}

    void add(const Vector3& from, const Vector3& to) {
        Vector3 d = to - from;
        const float length = d.length();
        if (length < 1.5f) return;
        rounds[instances.take()] = {from, d * (1.f / length), length};
    }
    void update(float dt) {
        for (size_t i = 0; i < rounds.size(); ++i) {
            auto& r = rounds[i];
            if (r.left <= 0.f) continue;
            const float length = std::min(3.2f, r.left);
            instances.set(i, streak(r.pos + r.dir * (length * 0.5f), r.dir, length, 0.011f));
            const float step = kTracerSpeed * dt;
            r.pos += r.dir * step;
            r.left -= step;
            if (r.left <= 0.f) r.left = -1.f;
        }
        // one frame after the last one it was drawn in
        for (size_t i = 0; i < rounds.size(); ++i) {
            auto& r = rounds[i];
            if (r.left == -1.f) r.left = -2.f;
            else if (r.left == -2.f) {
                r.left = 0.f;
                instances.park(i);
            }
        }
        instances.upload();
    }
};

// ---- spent brass ------------------------------------------------------------
struct Brass {
    struct Case {
        Vector3 pos, vel, axis;
        Quaternion turn;
        float spin = 0.f, ttl = 0.f, floor = 0.f;
        bool rang = false;
    };
    Instances instances;
    std::vector<Case> cases;

    Brass(Scene& scene, size_t n)
        : instances(scene, CylinderGeometry::create(0.0055f, 0.0055f, 0.034f, 10),
                    MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0xd8b04e).roughness(0.3f).metalness(0.9f)), n),
          cases(n) {}

    void add(const Vector3& pos, const Vector3& vel, float floor) {
        auto& c = cases[instances.take()];
        c = {pos, vel, randomDirection(), Quaternion(), frand(16.f, 30.f), frand(2.2f, 3.f), floor, false};
        c.turn.setFromAxisAngle(randomDirection(), frand(0.f, 3.f));
    }
    // `ring` is called where one first meets the floor.
    void update(float dt, const std::function<void(const Vector3&)>& ring) {
        for (size_t i = 0; i < cases.size(); ++i) {
            auto& c = cases[i];
            if (c.ttl <= 0.f) continue;
            c.ttl -= dt;
            if (c.ttl <= 0.f) {
                instances.park(i);
                continue;
            }
            c.vel.y -= 9.81f * dt;
            c.pos += c.vel * dt;
            if (c.pos.y < c.floor && c.vel.y < 0.f) {
                c.pos.y = c.floor;
                c.vel.y *= -0.35f;
                c.vel.x *= 0.6f;
                c.vel.z *= 0.6f;
                c.spin *= 0.5f;
                if (!c.rang) ring(c.pos);
                c.rang = true;
            }
            Quaternion dq;
            dq.setFromAxisAngle(c.axis, c.spin * dt);
            c.turn.premultiply(dq);
            Matrix4 m;
            m.compose(c.pos, c.turn, Vector3(1, 1, 1));
            instances.set(i, m);
        }
        instances.upload();
    }
};

// ---- bullet holes and scorch marks ------------------------------------------
// Flat squares a few millimetres off the surface, which ride on what they are
// on: shoot a crate and push it, and the holes go with it.
struct Marks {
    struct Mark {
        Object3D* on = nullptr;
        Matrix4 local;
    };
    Instances instances;
    std::vector<Mark> marks;

    Marks(Scene& scene, const std::shared_ptr<Material>& material, size_t n)
        : instances(scene, PlaneGeometry::create(1.f, 1.f), material, n, false), marks(n) {}

    void add(Object3D* on, const Vector3& point, const Vector3& normal, float size) {
        if (!on) return;
        Quaternion q, roll;
        q.setFromUnitVectors(Vector3(0, 0, 1), normal);
        roll.setFromAxisAngle(Vector3(0, 0, 1), frand(0.f, math::PI * 2.f));
        Matrix4 m;
        m.compose(point + normal * frand(0.003f, 0.006f), q.multiply(roll), Vector3(size, size, 1.f));
        on->updateMatrixWorld();
        const size_t i = instances.take();
        marks[i].on = on;
        marks[i].local.copy(*on->matrixWorld).invert().multiply(m);
        instances.set(i, m);
    }
    void update() {
        for (size_t i = 0; i < marks.size(); ++i) {
            if (!marks[i].on) continue;
            Matrix4 m;
            m.multiplyMatrices(*marks[i].on->matrixWorld, marks[i].local);
            instances.set(i, m);
        }
        instances.upload();
    }
    void clear() {
        for (size_t i = 0; i < marks.size(); ++i) {
            marks[i].on = nullptr;
            instances.park(i);
        }
        instances.upload();
    }
};

// ---- clouds -----------------------------------------------------------------
// Dust and smoke are a medium, not pictures of one: thousands of specks that
// nobody sees, whose density the renderer marches through and lights.
struct Cloud {
    struct Speck {
        Vector3 vel;
        float left = 0.f;
    };
    std::shared_ptr<ParticleField> field;
    std::vector<ParticlePos> pos;
    std::vector<Speck> specks;
    size_t next = 0;
    float half;
    bool live = false;

    // Keep the box no larger, and the smoke no longer, than can be seen: Vulkan
    // marches every pixel the box covers, however thin the rest of it is.
    Cloud(Scene& scene, std::uint32_t n, float half, std::uint32_t resolution, float sigma, const Color& albedo)
        : pos(n, ParticlePos{0.f, kParkY, 0.f, -1.f}), specks(n), half(half) {
        ParticleField::Config c;
        c.capacity = n;
        c.ownership = ParticleField::Ownership::HostRing;
        c.uniformRadius = 0.05f;
        field = ParticleField::create(c);
        field->setDensityRepr(Vector3(0.f, kParkY, 0.f), Vector3(half, half, half), sigma, resolution);
        field->densityRepr().albedo = albedo;
        field->densityRepr().anisotropy = 0.2f;
        field->frustumCulled = false;
        field->submit(pos.data(), n);
        field->setLiveCount(0);
        scene.add(field);
    }

    void centre(const Vector3& c) { field->densityRepr().center = c; }

    void add(const Vector3& p, const Vector3& v, float life) {
        pos[next] = {p.x, p.y, p.z, 1.f};
        specks[next] = {v, life};
        next = (next + 1) % pos.size();
        live = true;
    }

    // `drag` and `rise` as the cloud is, hot or cold; `floor` is where it ends.
    void update(float dt, float drag, float rise, float floor, float time) {
        if (!live) return;
        const float keep = std::exp(-drag * dt);
        live = false;
        for (size_t i = 0; i < pos.size(); ++i) {
            auto& p = pos[i];
            if (p.w < 0.f) continue;
            auto& s = specks[i];
            s.left -= dt;
            if (s.left <= 0.f) {
                p.w = -1.f;
                continue;
            }
            live = true;
            s.vel *= keep;
            s.vel.y += rise * dt;
            // the air's own slow curls
            const float a = 2.1f * p.x + 1.3f * time, b = 1.9f * p.y - 1.1f * time, c = 2.3f * p.z + 0.9f * time;
            s.vel.x += (std::sin(b) + std::cos(c)) * 0.9f * dt;
            s.vel.y += (std::sin(c) + std::cos(a)) * 0.6f * dt;
            s.vel.z += (std::sin(a) + std::cos(b)) * 0.9f * dt;
            p.x += s.vel.x * dt;
            p.y = std::max(floor + 0.02f, p.y + s.vel.y * dt);
            p.z += s.vel.z * dt;
        }
        if (live) field->submit(pos.data(), static_cast<std::uint32_t>(pos.size()), dt);
        else field->setLiveCount(0);
    }
};

// ---- flashes ----------------------------------------------------------------
// The picture of a muzzle flash, seen from behind the gun: a white core and a
// few uneven tongues of burning gas. How hot it is there decides both the
// colour and how much it covers, and it is laid over what is behind: added to
// a bright sky it would come out white.
std::shared_ptr<DataTexture> makeFlashTexture(std::uint32_t seed, int tongues) {
    const int N = 128;
    std::mt19937 r(seed);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    struct Tongue {
        float angle, width, reach;
    };
    std::vector<Tongue> t;
    for (int i = 0; i < tongues; ++i) {
        t.push_back({(static_cast<float>(i) + 0.7f * u(r)) * 2.f * math::PI / static_cast<float>(tongues),
                     0.10f + 0.16f * u(r), 0.45f + 0.5f * u(r)});
    }
    std::vector<unsigned char> px(static_cast<size_t>(N) * N * 4);
    for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) / (N * 0.5f) - 1.f;
            const float dy = (static_cast<float>(y) + 0.5f) / (N * 0.5f) - 1.f;
            const float d = std::sqrt(dx * dx + dy * dy);
            float heat = 1.3f * std::exp(-d * d * 22.f) + 0.22f * std::exp(-d * d * 5.f);
            for (const auto& k : t) {
                const float off = wrapPi(std::atan2(dy, dx) - k.angle) / k.width;
                const float along = d / k.reach;
                if (along < 1.f) heat += std::exp(-off * off * (1.f + 2.f * along)) * (1.f - along) * (1.f - along) * 0.9f;
            }
            heat *= std::clamp((1.f - d) * 5.f, 0.f, 1.f);
            const size_t i = (static_cast<size_t>(y) * N + x) * 4;
            const auto byte = [](float v) { return static_cast<unsigned char>(std::clamp(v, 0.f, 1.f) * 255.f); };
            px[i + 0] = 255;
            px[i + 1] = byte(0.50f + 0.65f * heat);
            px[i + 2] = byte(0.12f + 0.95f * heat * heat);
            px[i + 3] = byte(heat * 1.6f);
        }
    }
    auto tex = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(N), static_cast<unsigned int>(N));
    tex->colorSpace = ColorSpace::sRGB;
    tex->magFilter = Filter::Linear;
    tex->minFilter = Filter::Linear;
    return tex;
}

std::shared_ptr<Sprite> flashSprite(const std::shared_ptr<Texture>& picture, const Color& tint) {
    auto m = SpriteMaterial::create();
    m->map = picture;
    m->color = tint;
    m->transparent = true;
    m->depthWrite = false;
    auto s = Sprite::create(m);
    s->position.y = -kAway;
    return s;
}

// ---- all of it --------------------------------------------------------------
struct Effects {

    Scatter sparks, chips;
    Tracers tracers;
    Brass brass;
    Marks holes, scorch;
    Cloud dust;

    // An explosion: a cloud that glows as it bursts and goes dark as it cools,
    // a light and a flash.
    struct Blast {
        std::unique_ptr<Cloud> smoke;
        std::shared_ptr<PointLight> light;
        std::shared_ptr<Sprite> flash;
        float age = 1e3f, size = 1.f, floor = 0.f;
    };
    std::vector<Blast> blasts;
    size_t nextBlast = 0;
    float time = 0.f;

    Effects(Scene& scene, PhysxWorld& world, const std::shared_ptr<Material>& hole)
        : sparks(scene, glowing(Color(1.f, 0.12f, 0.012f), 4.f), 320, true),
          chips(scene, MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(0x8e949d).roughness(0.95f).metalness(0.f)), 160, false),
          tracers(scene, 24), brass(scene, 40), holes(scene, hole, 96), scorch(scene, hole, 12),
          dust(scene, 4000, 1.5f, 36, 0.5f, Color(0.80f, 0.74f, 0.65f)), world_(world) {

        const auto picture = makeFlashTexture(77, 9);
        for (int i = 0; i < 3; ++i) {
            Blast b;
            b.smoke = std::make_unique<Cloud>(scene, 14000, 2.6f, 36, 1.f, Color(0.34f, 0.30f, 0.26f));
            b.light = PointLight::create(0xffa860, 0.f, 26.f);
            scene.add(b.light);
            b.flash = flashSprite(picture, Color(0xffe2b8));
            scene.add(b.flash);
            blasts.push_back(std::move(b));
        }
    }

    // The height of the floor under a point.
    float floorUnder(const Vector3& p) const {
        PxRaycastBuffer hit;
        PxQueryFilterData fixed(PxQueryFlag::eSTATIC);
        if (world_.scene().raycast(toPxVec3(p + Vector3(0, 0.05f, 0)), PxVec3(0, -1, 0), 20.f, hit,
                                   PxHitFlags(PxHitFlag::eDEFAULT), fixed) &&
            hit.hasBlock) {
            return hit.block.position.y;
        }
        return 0.f;
    }

    void concreteHit(Object3D* on, const Vector3& p, const Vector3& n, const Vector3& dir) {
        const float floor = floorUnder(p + n * 0.05f);
        const Vector3 out = dir - n * (2.f * dir.dot(n));// the way it glances off
        for (int i = 0; i < 7; ++i) {
            chips.add(p + n * 0.02f, (n * 1.1f + out * 0.5f + randomDirection() * 0.8f) * frand(1.5f, 5.f),
                      frand(0.5f, 1.1f), frand(0.008f, 0.026f), floor);
        }
        for (int i = 0; i < 4; ++i) {
            sparks.add(p, (out + randomDirection() * 0.6f) * frand(4.f, 11.f), frand(0.08f, 0.2f), 0.007f, floor);
        }
        dust.centre(p);
        for (int i = 0; i < 90; ++i) {
            dust.add(p + randomDirection() * frand(0.f, 0.04f),
                     (n * frand(0.5f, 1.4f) + randomDirection() * 0.45f) * frand(0.6f, 3.4f), frand(0.25f, 0.85f));
        }
        dustFloor_ = floor;
        holes.add(on, p, n, frand(0.07f, 0.11f));
    }

    void metalHit(const Vector3& p, const Vector3& n, const Vector3& dir, int count = 14) {
        const float floor = floorUnder(p);
        const Vector3 out = dir - n * (2.f * dir.dot(n));
        for (int i = 0; i < count; ++i) {
            sparks.add(p, (out * 0.8f + n * 0.5f + randomDirection() * 0.9f) * frand(3.f, 13.f), frand(0.12f, 0.45f),
                       frand(0.006f, 0.011f), floor);
        }
    }

    void explode(const Vector3& p, float size) {
        auto& b = blasts[nextBlast];
        nextBlast = (nextBlast + 1) % blasts.size();
        b.age = 0.f;
        b.size = size;
        b.floor = floorUnder(p);
        b.smoke->centre(p + Vector3(0, 0.45f * size, 0));
        const float half = b.smoke->half * size;
        b.smoke->field->densityRepr().halfExtent.set(half, half, half);
        for (auto& q : b.smoke->pos) q.w = -1.f;
        for (size_t i = 0; i < b.smoke->pos.size(); ++i) {
            // in lumps, as each bit of it is torn off by itself
            const size_t lump = i % 23;
            if (lump == 0) lump_ = randomDirection() * frand(2.f, 11.f);
            const Vector3 v = (lump_ * 0.75f + randomDirection() * frand(0.5f, 5.f)) * size;
            b.smoke->add(p + v * 0.03f, v, frand(0.35f, 1.f) * frand(0.9f, 1.6f));
        }
        for (int i = 0; i < 46; ++i) {
            Vector3 v = randomDirection();
            v.y = std::abs(v.y) * 0.8f + v.y * 0.2f;
            sparks.add(p, v * frand(5.f, 20.f) * size, frand(0.25f, 0.9f), frand(0.009f, 0.018f), b.floor);
        }
        b.light->position.copy(p);
        b.flash->position.copy(p);
        b.flash->material()->as<SpriteMaterial>()->rotation = frand(0.f, 6.f);
        if (p.y - b.floor < 1.6f) {
            PxRaycastBuffer hit;
            if (world_.scene().raycast(toPxVec3(p + Vector3(0, 0.05f, 0)), PxVec3(0, -1, 0), 2.f, hit,
                                       PxHitFlags(PxHitFlag::eDEFAULT), PxQueryFilterData(PxQueryFlag::eSTATIC)) &&
                hit.hasBlock && groundMesh) {
                scorch.add(groundMesh(hit.block.actor), fromPxVec3(hit.block.position), fromPxVec3(hit.block.normal), 1.7f * size);
            }
        }
    }

    // What mesh an actor is drawn as, for the marks to ride on.
    std::function<Object3D*(const PxRigidActor*)> groundMesh;

    void update(float dt, const Vector3& eye, const std::function<void(const Vector3&)>& brassRings) {
        time += dt;
        sparks.update(dt, eye);
        chips.update(dt, eye);
        tracers.update(dt);
        brass.update(dt, brassRings);
        holes.update();
        scorch.update();
        dust.update(dt, 5.f, 0.35f, dustFloor_, time);
        for (auto& b : blasts) {
            if (b.age > 10.f) continue;
            b.age += dt;
            b.smoke->update(dt, 5.5f, 1.5f, b.floor, time);
            auto& d = b.smoke->field->densityRepr();
            // 2100 K as it bursts; under about 900 K it no longer glows
            const float kelvin = 2150.f * std::exp(-b.age * 3.2f);
            d.tempBottomK = kelvin;
            d.tempTopK = kelvin * 0.9f;
            d.emissiveIntensity = kelvin > 800.f ? 38.f : 0.f;
            d.sigmaPerParticle = 1.5f / (1.f + 1.1f * b.age);
            b.light->intensity = 150.f * b.size * std::exp(-b.age * 10.f);
            const float f = b.age / 0.09f;
            if (f >= 1.f) b.flash->position.y = -kAway;
            const float s = b.size * (1.3f + 2.2f * std::min(1.f, f));
            b.flash->scale.set(s, s, 1.f);
            b.flash->material()->as<SpriteMaterial>()->opacity = std::max(0.f, 1.f - f * f);
        }
    }

private:
    PhysxWorld& world_;
    float dustFloor_ = 0.f;
    Vector3 lump_;
};
