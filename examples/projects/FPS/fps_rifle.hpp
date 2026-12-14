// ============================================================================
//  FPS demo — the rifle in the player's hands
//  Included inside namespace {} in main.cpp — not a standalone header.
//  Requires: fps_constants.hpp, fps_fx.hpp, threepp types
//
//  The Sketchfab AK-12 rig (arms, gun and the clips Idle / Shoot / Reload /
//  Equip, CC-BY by SlipS) hangs under the camera. The clips move the hands;
//  what a shot does to the gun and to the view is springs, so that every round
//  adds to what the last one left.
// ============================================================================

class Rifle {

public:
    // Placement under the camera is AUTO-FIT at load: the Sketchfab rig is
    // ~2.4x oversized and floats ~2.5 m up. Scale is normalised from the
    // bind-pose armspan, then the model is positioned so the Eject bone (the
    // breech, between the hands) lands on this camera-space anchor.
    static constexpr float kArmSpan = 1.55f;
    const Vector3 kAnchor{0.13f, -0.22f, -0.40f};

    float aim = 0.f;// 0 at the hip, 1 at the scope
    // What the recoil adds to where the player looks, rad.
    float climb = 0.f, climbYaw = 0.f;

    Rifle(Object3D& camera) {
        camera.add(rig_);
        load();

        for (std::uint32_t i = 0; i < 3; ++i) {
            flashes_.push_back(flashSprite(makeFlashTexture(i + 3, 5 + static_cast<int>(i)), Color(0xffffff)));
            rig_->add(flashes_.back());
        }
        light_ = PointLight::create(0xffb060, 0.f, 14.f);
        rig_->add(light_);
    }

    [[nodiscard]] bool scoped() const { return aim > 0.86f; }
    [[nodiscard]] bool ready() const { return equipTimer_ <= 0.f; }
    [[nodiscard]] float viewPitch() const { return climb + view_.x; }
    [[nodiscard]] float viewYaw() const { return climbYaw + viewYaw_.x; }
    [[nodiscard]] float viewRoll() const { return viewRoll_.x; }
    [[nodiscard]] float zoomKick() const { return push_.x * 22.f; }// degrees of view

    // Draw it again, from the start.
    void equip() {
        equipTimer_ = equipLength_ + kEquipFade;
        climb = climbYaw = 0.f;
        if (equip_ && current_ != equip_) {
            equip_->reset();
            equip_->play();
            if (current_) current_->crossFadeTo(equip_, 0.1f);
            current_ = equip_;
        }
    }

    // One round. `n` is how many came before it in this burst.
    void shoot(int n) {
        // It climbs at first, then wanders from side to side: the same way
        // every time, so that it can be learnt, with a little of its own.
        const float share = 1.f + (kAimRecoil - 1.f) * aim;
        const float settle = 1.f / (1.f + 0.06f * static_cast<float>(n));
        climb = std::min(kClimbMax, climb + kClimbPerShot * share * settle * frand(0.85f, 1.15f));
        climbYaw += share * (0.0026f * std::sin(0.55f * static_cast<float>(n) - 0.6f) + frand(-0.0012f, 0.0012f));

        view_.kick(0.5f * share);
        viewYaw_.kick(frand(-0.12f, 0.12f) * share);
        viewRoll_.kick(frand(-0.22f, 0.22f) * share);
        push_.kick(1.15f);
        rise_.kick(1.5f);
        twist_.kick(frand(-1.3f, 1.3f));
        if (shoot_) shoot_->reset();

        flashTime_ = 0.04f;
        const float size = frand(0.26f, 0.36f);
        flash_ = (flash_ + 1) % flashes_.size();
        flashes_[flash_]->scale.set(size, size, 1.f);
        flashes_[flash_]->material()->as<SpriteMaterial>()->rotation = frand(0.f, 2.f * math::PI);
        sinceShot_ = 0.f;
    }

    // Pulling down against the climb takes it off before it moves the aim.
    float holdAgainstClimb(float pitch) {
        if (pitch >= 0.f || climb <= 0.f) return pitch;
        const float taken = std::min(climb, -pitch);
        climb -= taken;
        return pitch + taken;
    }

    struct Hold {
        bool firing = false, reloading = false, aiming = false, sprinting = false;
        float look = 0.f, lookUp = 0.f;// rad the view turned this frame
        float bobPhase = 0.f, bob = 0.f;
        float fall = 0.f;// speed the player just landed with
    };

    void update(float dt, const Hold& h) {
        equipTimer_ = std::max(0.f, equipTimer_ - dt);
        // Crossfade to Idle only once the draw has finished and holds its final
        // frame, so the blend is between two poses that already match.
        if (equip_ && idle_ && current_ == equip_ && equipTimer_ <= kEquipFade) {
            idle_->reset();
            idle_->play();
            current_->crossFadeTo(idle_, kEquipFade);
            current_ = idle_;
        }

        const float way = h.aiming && ready() ? 1.f : -1.f;
        aim = std::clamp(aim + way * dt / kAimTime, 0.f, 1.f);

        sinceShot_ += dt;
        if (!h.firing || sinceShot_ > 0.2f) {
            climb -= climb * ease(kClimbReturn, dt);
            climbYaw -= climbYaw * ease(kClimbReturn, dt);
        }
        if (h.fall > 2.f) rise_.kick(-0.18f * h.fall);
        for (auto* s : {&view_, &viewYaw_, &viewRoll_, &push_, &rise_, &twist_}) s->update(dt);

        if (mixer_) {
            if (h.reloading && !wasReloading_ && reload_) {
                reload_->reset();// also clears the pause of the last one's end
                reload_->play();
            }
            wasReloading_ = h.reloading;
            shootWeight_ += ((sinceShot_ < 0.12f ? 1.f : 0.f) - shootWeight_) * ease(25.f, dt);
            reloadWeight_ += ((h.reloading ? 1.f : 0.f) - reloadWeight_) * ease(12.f, dt);
            if (shoot_) shoot_->setEffectiveWeight(shootWeight_);
            if (reload_) reload_->setEffectiveWeight(reloadWeight_);
            mixer_->update(dt);
        }

        // the gun lags the look a little, swings with the steps, and is
        // carried lower and across in a run
        const float a = aim * aim * (3.f - 2.f * aim);
        swayX_ += (std::clamp(h.look * 5.f, -0.05f, 0.05f) - swayX_) * ease(10.f, dt);
        swayY_ += (std::clamp(h.lookUp * 5.f, -0.05f, 0.05f) - swayY_) * ease(10.f, dt);
        run_ += ((h.sprinting && !h.reloading && sinceShot_ > 0.25f ? 1.f : 0.f) - run_) * ease(9.f, dt);
        const float bob = h.bob * (1.f - 0.85f * a);
        const float loose = 1.f - 0.8f * a;

        Vector3 hold(std::sin(h.bobPhase) * (0.010f + 0.014f * run_) * bob + swayX_ * 0.5f * loose - 0.03f * run_,
                     std::sin(h.bobPhase * 2.f) * 0.009f * bob - std::abs(std::sin(h.bobPhase)) * 0.006f * bob - swayY_ * 0.4f * loose - 0.05f * run_,
                     push_.x * (1.f - 0.4f * a));
        hold += toScope_ * a;
        // Through the scope the gun is out of the picture. It is moved and not
        // hidden: to a deferred renderer a mesh that comes and goes is a new scene.
        if (scoped()) hold.y -= 3.f;
        rig_->position.copy(hold);
        rig_->rotation.set(-swayY_ * 0.6f * loose + rise_.x * (1.f - 0.5f * a) - 0.16f * run_,
                           swayX_ * 0.8f * loose + 0.38f * run_,
                           swayX_ * 0.3f * loose + twist_.x + 0.12f * run_);

        flashTime_ -= dt;
        light_->intensity = 26.f * std::exp(-sinceShot_ * 45.f);
        if (muzzle_) {
            rig_->updateWorldMatrix(true, true);
            Vector3 m;
            m.setFromMatrixPosition(*muzzle_->matrixWorld);
            rig_->worldToLocal(m);
            for (size_t i = 0; i < flashes_.size(); ++i) {
                const bool burns = i == flash_ && flashTime_ > 0.f && !scoped();
                flashes_[i]->position.copy(m + Vector3(0.f, burns ? 0.f : -kAway, -0.09f));
            }
            light_->position.copy(m + Vector3(0.f, 0.05f, -0.15f));
        }
        if (!measured_ && current_ == idle_ && equipTimer_ <= 0.f) findScope();
    }

    // Where rounds leave, and brass. Below the view through the scope, where the
    // gun itself is not.
    [[nodiscard]] Vector3 muzzle(const Camera& camera) const {
        return boneOr(muzzle_, camera, Vector3(0.f, -0.06f, -0.8f));
    }
    [[nodiscard]] Vector3 breech(const Camera& camera) const {
        return boneOr(eject_, camera, Vector3(0.1f, -0.1f, -0.4f));
    }

private:
    std::shared_ptr<Group> rig_ = Group::create();
    std::shared_ptr<Object3D> model_;
    std::unique_ptr<AnimationMixer> mixer_;
    AnimationAction *idle_ = nullptr, *shoot_ = nullptr, *reload_ = nullptr, *equip_ = nullptr;
    AnimationAction* current_ = nullptr;
    Object3D *muzzle_ = nullptr, *eject_ = nullptr;
    SkinnedMesh* lens_ = nullptr;
    float equipLength_ = kEquipTime;
    float equipTimer_ = kEquipTime + kEquipFade;

    std::vector<std::shared_ptr<Sprite>> flashes_;
    std::shared_ptr<PointLight> light_;
    size_t flash_ = 0;
    float flashTime_ = 0.f, sinceShot_ = 10.f;

    // view: quick and let go of at once. Gun: slower, with a bounce to it.
    Spring view_{5.5f, 0.75f}, viewYaw_{5.f, 0.6f}, viewRoll_{4.5f, 0.45f};
    Spring push_{5.5f, 0.6f}, rise_{4.5f, 0.55f}, twist_{5.f, 0.4f};

    float shootWeight_ = 0.f, reloadWeight_ = 0.f;
    bool wasReloading_ = false;
    float swayX_ = 0.f, swayY_ = 0.f, run_ = 0.f;

    // How far the rig moves to have the scope in front of the eye.
    Vector3 toScope_{-0.13f, 0.1f, 0.06f};
    bool measured_ = false;

    Vector3 boneOr(Object3D* bone, const Camera& camera, Vector3 scopedPlace) const {
        if (bone && !scoped()) {
            bone->updateWorldMatrix(true, false);
            return Vector3().setFromMatrixPosition(*bone->matrixWorld);
        }
        return scopedPlace.applyMatrix4(*camera.matrixWorld);
    }

    // Reads the middle of the scope's lenses off the gun as it is held.
    void findScope() {
        measured_ = true;
        if (!lens_) return;
        const auto* position = lens_->geometry()->getAttribute<float>("position");
        Box3 box;
        const auto n = static_cast<size_t>(position->count());
        for (size_t i = 0; i < n; ++i) {
            Vector3 p(position->getX(i), position->getY(i), position->getZ(i));
            lens_->boneTransform(i, p);
            lens_->localToWorld(p);
            rig_->worldToLocal(p);
            box.expandByPoint(p);
        }
        Vector3 middle;
        box.getCenter(middle);
        toScope_.set(-middle.x, -middle.y, 0.06f);
    }

    void load() {
        GLTFLoader loader;
        const std::string path = std::string(DATA_FOLDER) + "/models/gltf/ak-12animated/ak-12animated.glb";
        auto res = loader.load(path);
        if (!res) {
            std::cerr << "Failed to load " << path << "\n";
            return;
        }
        const auto lower = [](std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        };

        model_ = res->scene;
        model_->rotation.y = math::PI;
        rig_->add(model_);
        model_->traverseType<Mesh>([](Mesh& m) {
            m.castShadow = false;// floating first-person arms shadow looks wrong
            m.frustumCulled = false;
        });

        mixer_ = std::make_unique<AnimationMixer>(*model_);
        // additive overlays must be converted BEFORE clipAction
        for (auto& c : res->animations) {
            const auto n = lower(c->name());
            if (n == "shoot" || n == "reload") c->makeAdditive();
            auto* action = mixer_->clipAction(c);
            action->setLoop(Loop::Repeat);
            if (n == "idle") idle_ = action;
            else if (n == "shoot") shoot_ = action;
            else if (n == "reload") reload_ = action;
            else if (n == "equip") {
                equip_ = action;
                equipLength_ = c->getDuration();
            }
        }
        if (shoot_) {
            shoot_->setDuration(0.16f);
            shoot_->play();
            shoot_->setEffectiveWeight(0.f);
        }
        if (equip_) {// once, holding the last frame while the crossfade runs
            equip_->setLoop(Loop::Once, 1);
            equip_->setClampWhenFinished(true);
        }
        if (reload_) {
            // Ends kReloadHold early and holds its last frame, so that the
            // fade-out starts from the pose the clip ended on.
            reload_->setLoop(Loop::Once, 1);
            reload_->setClampWhenFinished(true);
            reload_->setDuration(kReloadTime - kReloadHold);
            reload_->play();
            reload_->setEffectiveWeight(0.f);
        }
        current_ = equip_ ? equip_ : idle_;
        if (current_) current_->play();
        equipTimer_ = equipLength_ + kEquipFade;

        model_->traverse([&](Object3D& o) {
            const auto n = lower(o.name);
            if (!muzzle_ && n.find("silencer") != std::string::npos) muzzle_ = &o;
            if (!eject_ && n.find("eject") != std::string::npos) eject_ = &o;
            if (!lens_ && n.find("lense") != std::string::npos) lens_ = o.as<SkinnedMesh>();
        });

        // auto-fit: normalise scale by armspan, anchor the breech
        model_->updateMatrixWorld(true);
        Box3 box;
        box.setFromObject(*model_);
        const float span = box.max().x - box.min().x;
        model_->scale.setScalar(kArmSpan / (span > 1e-4f ? span : 1.f));
        model_->updateMatrixWorld(true);
        Vector3 breech;
        if (eject_) breech.setFromMatrixPosition(*eject_->matrixWorld);
        model_->position.copy(kAnchor - breech);
        model_->updateMatrixWorld(true);
    }
};
