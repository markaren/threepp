// ============================================================================
//  FPS demo — tuning constants, shared RNG, and simple math helpers
//  Included inside namespace {} in main.cpp — not a standalone header.
// ============================================================================

// ---- arena ---------------------------------------------------------------
constexpr float kArena = 26.f;// half-extent of the play area

// ---- player --------------------------------------------------------------
constexpr float kPlayerRadius = 0.35f;
constexpr float kPlayerLen = 1.1f;                              // capsule cylinder segment
constexpr float kPlayerHalf = kPlayerLen * 0.5f + kPlayerRadius;// centre->foot
constexpr float kEyeOffset = 0.62f;                             // eye above capsule centre
constexpr float kWalkSpeed = 4.6f;
constexpr float kRunSpeed = 7.4f;
constexpr float kAimSpeed = 2.6f;// walking while looking through the scope
// Real-world gravity (9.81) + this jump speed gave a ~1.5 m, 1.1 s-hang-time
// arc — floaty, "moon gravity" jumping. Arcade FPS gravity (~2x earth) plus a
// faster launch keeps a similar ~1.2 m apex but cuts hang time to ~0.7 s.
constexpr float kGravity = 20.f;
constexpr float kJumpSpeed = 8.2f;
constexpr float kMouseSens = 0.0024f;
constexpr float kRegenDelay = 4.f;// seconds without damage before health comes back
constexpr float kRegenRate = 12.f;// hp per second

// ---- weapon (AK-12) --------------------------------------------------------
constexpr float kFireInterval = 0.1f;// 600 rpm
constexpr float kReloadTime = 2.4f;  // Reload clip is squeezed into this
constexpr float kReloadHold = 0.35f; // ...minus this, held on the last frame
                                     // while the overlay weight fades out
// Fallback equip window, used only if the Equip clip is missing. The clip ends
// exactly on Idle's first pose, so it has to run out before the crossfade.
constexpr float kEquipTime = 2.1f;
constexpr float kEquipFade = 0.22f;// crossfade to Idle over this, after the clip ends
constexpr int kMagSize = 30;
constexpr int kLowAmmo = 6;// the last rounds click, so the ear knows before the eye
// What a round gives the body it hits, N s. A 5.45 mm round carries 3; twice
// that goes with twice the gravity. Every body takes the same: its mass, and
// where on it the round lands, decide the rest.
constexpr float kBulletImpulse = 6.f;
constexpr float kTracerSpeed = 260.f;// m/s, as drawn; the hit itself is immediate

constexpr float kFovHip = 68.f;
constexpr float kFovAim = 24.f;  // through the scope, about 3x
constexpr float kAimTime = 0.17f;// s to bring the scope to the eye

// ---- recoil ----------------------------------------------------------------
// Two things at once, as with a real rifle. The KICK is a spring: it throws the
// gun and the view up and lets go. The CLIMB stays until the trigger is
// released, and pulling the mouse down takes it off: that is the part the
// player learns to hold.
constexpr float kClimbPerShot = 0.0062f;// rad
constexpr float kClimbMax = 0.12f;
constexpr float kClimbReturn = 7.f; // per second, once the trigger is released
constexpr float kAimRecoil = 0.45f; // share of it through the scope
constexpr float kHipSpread = 0.0055f;// rad, standing still; none through the scope

// ---- drones ----------------------------------------------------------------
constexpr int kGunnerPool = 8;
constexpr int kDiverPool = 6;
constexpr float kBoltSpeed = 30.f;// slow enough to step out of the way of
constexpr int kBoltDamage = 7;
constexpr float kBlastRadius = 5.f;
constexpr float kWaveBreak = 4.f;// s between waves

// ---- palette (HUD) ---------------------------------------------------------
constexpr std::uint32_t kHudWarn = 0xff4d4d;
constexpr std::uint32_t kHudAmber = 0xffb347;

std::mt19937 rng{1337};
float frand(float a, float b) {
    return a + (b - a) * std::uniform_real_distribution<float>(0.f, 1.f)(rng);
}

Vector3 randomDirection() {
    Vector3 v;
    do {
        v.set(frand(-1.f, 1.f), frand(-1.f, 1.f), frand(-1.f, 1.f));
    } while (v.lengthSq() > 1.f || v.lengthSq() < 1e-3f);
    return v.normalize();
}

float wrapPi(float a) {
    while (a > math::PI) a -= 2.f * math::PI;
    while (a < -math::PI) a += 2.f * math::PI;
    return a;
}

// The share of the way to go to a target in dt, for a value that closes in on
// it at `rate` per second: the same curve at every frame rate.
float ease(float rate, float dt) { return 1.f - std::exp(-rate * dt); }

// A damped spring at rest at 0. kick() sets it moving; it comes back by itself.
struct Spring {
    float hz, damping;
    float x = 0.f, v = 0.f;
    void kick(float speed) { v += speed; }
    void update(float dt) {
        const float w = 2.f * math::PI * hz;
        for (int i = 0; i < 4; ++i) {// in steps, as it is stiff
            const float h = dt / 4.f;
            v += (-w * w * x - 2.f * damping * w * v) * h;
            x += v * h;
        }
    }
};
