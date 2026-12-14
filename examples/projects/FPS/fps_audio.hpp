// ============================================================================
//  FPS demo — audio
//  Included inside namespace {} in main.cpp — not a standalone header.
//  Requires: fps_constants.hpp (frand, math::PI),
//            threepp/extras/audio/SynthUtil.hpp (the filters and the normaliser)
//
//  Four recordings (the rifle, its reload, steel, an explosion) and the rest
//  made here. All of it is played from memory, for two reasons: a recording
//  begins with some silence, which is trimmed off so that a shot is heard when
//  the trigger is pulled and a hit when it lands (the steel had 0.18 s of it),
//  and one sound can ring out over the last (playOneShot).
// ============================================================================

using audio::synth::lpAlpha;
using audio::synth::normalized;
using audio::synth::OnePole;

constexpr int kRate = 44100;
using Samples = std::vector<float>;
// On every sound: the loudest moment of a fight stays below full scale.
constexpr float kLoudness = 0.62f;

// One channel of a recording, from 2 ms before it first reaches a quarter of
// its peak, at full level. Empty if there is no such file.
Samples recording(const std::string& name) {
    const auto file = fs::path(DATA_FOLDER) / "sounds" / name;
    if (!fs::exists(file)) return {};
    const auto buffer = AudioBuffer::load(file);
    const size_t channels = buffer->channels();
    Samples all(buffer->samples().size() / channels);
    for (size_t i = 0; i < all.size(); ++i)
        for (size_t c = 0; c < channels; ++c) all[i] += buffer->samples()[i * channels + c];
    all = normalized(std::move(all), 1.f);

    // to the rate everything else here has
    const double step = static_cast<double>(buffer->sampleRate()) / kRate;
    Samples s(static_cast<size_t>(static_cast<double>(all.size() - 1) / step));
    for (size_t i = 0; i < s.size(); ++i) {
        const double at = static_cast<double>(i) * step;
        const auto k = static_cast<size_t>(at);
        const auto f = static_cast<float>(at - static_cast<double>(k));
        s[i] = all[k] * (1.f - f) + all[k + 1] * f;
    }

    const auto onset = std::find_if(s.begin(), s.end(), [](float x) { return std::abs(x) > 0.25f; });
    const auto lead = std::min<std::ptrdiff_t>(onset - s.begin(), kRate / 500);
    s.erase(s.begin(), onset - lead);
    for (std::ptrdiff_t i = 0; i < lead; ++i) s[i] *= static_cast<float>(i) / static_cast<float>(lead);
    return s;
}

// Noise and pitch of one generated sound, its own for each seed.
struct Dice {
    std::mt19937 r;
    explicit Dice(std::uint32_t seed): r(seed) {}
    float range(float a, float b) { return a + (b - a) * std::uniform_real_distribution<float>(0.f, 1.f)(r); }
    float noise() { return range(-1.f, 1.f); }
};

// What the recording of the rifle lacks at its front: the crack, which is over
// in a few milliseconds, and a push in the chest under it. Added to `body`.
Samples riflePunch(Samples body, std::uint32_t seed) {
    Dice d(seed);
    if (body.size() < kRate / 2) body.resize(kRate / 2);
    OnePole low, rumble;
    const float aLow = lpAlpha(d.range(1500.f, 2000.f), kRate);
    const float aRumble = lpAlpha(300.f, kRate);
    float phase = 0.f;
    for (size_t i = 0; i < body.size(); ++i) {
        const float t = static_cast<float>(i) / kRate;
        const float w = d.noise();
        const float crack = (w - low(w, aLow)) * std::exp(-t * 160.f) * 1.1f;
        phase += 2.f * math::PI * (46.f + 95.f * std::exp(-t * 45.f)) / kRate;
        const float push = std::sin(phase) * std::exp(-t * 20.f) * 0.75f;
        const float blast = rumble(w, aRumble) * std::exp(-t * 14.f) * 1.2f;
        body[i] = std::tanh(1.3f * (body[i] * 0.8f + crack + push + blast));
    }
    return normalized(std::move(body), 0.9f);
}

std::vector<float> synthClick(int sr = 44100) {
    const int n = sr * 3 / 100;
    std::vector<float> s(n);
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / sr;
        s[i] = frand(-1.f, 1.f) * std::exp(-t * 120.f) * 0.5f;
    }
    return s;
}

// A round into a hull: a short thwack, and the cue that the shot told.
std::vector<float> synthHit(uint32_t seed, int sr = 44100) {
    std::mt19937 r(seed);
    auto rf = [&](float a, float b) { return a + (b - a) * std::uniform_real_distribution<float>(0.f, 1.f)(r); };
    auto rn = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(r); };
    const int n = sr * 9 / 100;
    std::vector<float> s(n);
    const float f0 = rf(190.f, 240.f);
    OnePole lpHi, lpLo, lpWet;
    const float aHi = lpAlpha(rf(2600.f, 3400.f), sr);
    const float aLo = lpAlpha(800.f, sr);
    const float aWet = lpAlpha(550.f, sr);
    float phase = 0.f;
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / sr;
        const float f = 80.f + f0 * std::exp(-t * 35.f);
        phase += 2.f * math::PI * f / sr;
        const float w = rn();
        const float thump = std::sin(phase) * std::exp(-t * 38.f) * 0.8f;
        const float crack = (lpHi(w, aHi) - lpLo(w, aLo)) * std::exp(-t * 70.f) * 1.6f;
        const float wet = lpWet(w, aWet) * std::exp(-t * 22.f) * 0.9f;
        s[i] = thump + crack + wet;
    }
    return normalized(std::move(s), 0.75f);
}

// Kill confirm: a deeper double knock with a low noise tail.
std::vector<float> synthKill(uint32_t seed, int sr = 44100) {
    std::mt19937 r(seed);
    auto rf = [&](float a, float b) { return a + (b - a) * std::uniform_real_distribution<float>(0.f, 1.f)(r); };
    auto rn = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(r); };
    const int n = sr * 30 / 100;
    std::vector<float> s(n, 0.f);
    auto knock = [&](float at, float f0, float amp) {
        const int start = static_cast<int>(at * sr);
        float phase = 0.f;
        for (int i = 0; start + i < n; ++i) {
            const float t = static_cast<float>(i) / sr;
            const float f = f0 * (0.45f + 0.55f * std::exp(-t * 28.f));
            phase += 2.f * math::PI * f / sr;
            s[start + i] += std::sin(phase) * std::exp(-t * 22.f) * amp;
        }
    };
    knock(0.f, rf(120.f, 145.f), 1.f);
    knock(rf(0.06f, 0.08f), rf(90.f, 110.f), 0.65f);
    OnePole lp;
    const float aLp = lpAlpha(420.f, sr);
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / sr;
        s[i] += lp(rn(), aLp) * std::exp(-t * 14.f) * 0.7f;
    }
    return normalized(std::move(s), 0.8f);
}

// Player-hit cue: body thump under a falling tone with a breathy layer.
std::vector<float> synthHurt(int sr = 44100) {
    const int n = sr * 30 / 100;
    std::vector<float> s(n);
    OnePole lpHi, lpLo;
    const float aHi = lpAlpha(1400.f, sr);
    const float aLo = lpAlpha(500.f, sr);
    float phase = 0.f, phaseT = 0.f;
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / sr;
        const float f = 150.f + 180.f * std::exp(-t * 7.f) + 12.f * std::sin(2.f * math::PI * 9.f * t);
        phaseT += 2.f * math::PI * f / sr;
        const float tone = std::sin(phaseT) * std::exp(-t * 8.f) * 0.7f;
        phase += 2.f * math::PI * (70.f + 100.f * std::exp(-t * 40.f)) / sr;
        const float thump = std::sin(phase) * std::exp(-t * 30.f) * 0.8f;
        const float w = frand(-1.f, 1.f);
        const float breath = (lpHi(w, aHi) - lpLo(w, aLo)) * std::exp(-t * 12.f) * 0.6f;
        s[i] = tone + thump + breath;
    }
    return normalized(std::move(s), 0.7f);
}

// One footstep on hard flooring: pitch-dropping heel thump + band-passed scuff.
std::vector<float> synthStep(uint32_t seed, int sr = 44100) {
    std::mt19937 r(seed);
    auto rf = [&](float a, float b) { return a + (b - a) * std::uniform_real_distribution<float>(0.f, 1.f)(r); };
    auto rn = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(r); };
    const int n = static_cast<int>(static_cast<float>(sr) * rf(0.10f, 0.13f));
    std::vector<float> s(n);
    const float f0 = rf(110.f, 150.f);
    const float scuffAt = rf(0.008f, 0.018f);
    OnePole lpHi, lpHi2, lpLo, grit;
    const float aHi = lpAlpha(rf(1900.f, 2700.f), sr);
    const float aLo = lpAlpha(rf(320.f, 460.f), sr);
    const float aGrit = lpAlpha(rf(60.f, 90.f), sr);
    float phase = 0.f;
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / sr;
        phase += 2.f * math::PI * (55.f + f0 * std::exp(-t * 30.f)) / sr;
        const float heel = std::sin(phase) * std::exp(-t * 45.f) * 0.8f;
        const float w = rn();
        const float band = lpHi2(lpHi(w, aHi), aHi) - lpLo(w, aLo);
        const float tex = std::clamp(0.35f + 9.f * std::abs(grit(rn(), aGrit)), 0.f, 1.f);
        const float ts = t - scuffAt;
        const float scuff = ts > 0.f ? band * tex * std::exp(-ts * 32.f) * 1.4f : 0.f;
        s[i] = heel + scuff;
    }
    return normalized(std::move(s), 0.6f);
}

// Spent-brass tink: two short ringing modes with fast decay, seeded variants.
std::vector<float> synthTink(uint32_t seed, int sr = 44100) {
    std::mt19937 r(seed);
    auto rf = [&](float a, float b) { return a + (b - a) * std::uniform_real_distribution<float>(0.f, 1.f)(r); };
    const int n = sr * 8 / 100;
    std::vector<float> s(n);
    const float f1 = rf(3800.f, 5200.f);
    const float f2 = f1 * rf(1.4f, 1.7f);
    for (int i = 0; i < n; ++i) {
        const float t = static_cast<float>(i) / sr;
        const float ring = std::sin(2.f * math::PI * f1 * t) * 0.7f + std::sin(2.f * math::PI * f2 * t) * 0.4f;
        s[i] = ring * std::exp(-t * rf(55.f, 75.f));
    }
    return normalized(std::move(s), 0.35f);
}

// A round into concrete: a dry tick and the grit that follows it.
Samples synthConcrete(std::uint32_t seed) {
    Dice d(seed);
    Samples s(kRate * 16 / 100);
    OnePole hi, lo, body;
    const float aHi = lpAlpha(d.range(4200.f, 6000.f), kRate);
    const float aLo = lpAlpha(d.range(700.f, 1000.f), kRate);
    const float aBody = lpAlpha(380.f, kRate);
    for (size_t i = 0; i < s.size(); ++i) {
        const float t = static_cast<float>(i) / kRate;
        const float w = d.noise();
        const float band = hi(w, aHi) - lo(w, aLo);
        const float grit = d.range(0.f, 1.f) < 0.03f + 0.3f * std::exp(-t * 30.f) ? 1.f : 0.25f;
        s[i] = band * std::exp(-t * 130.f) * 2.f + body(w, aBody) * std::exp(-t * 55.f) * 2.f +
               band * grit * std::exp(-t * 26.f) * 0.5f;
    }
    return normalized(std::move(s), 0.8f);
}

// A propeller let go of its motor: a crack, and a whirr that runs down.
Samples synthRotorSnap(std::uint32_t seed) {
    Dice d(seed);
    Samples s(kRate * 45 / 100);
    OnePole low;
    const float aLow = lpAlpha(1200.f, kRate);
    const float f0 = d.range(620.f, 760.f);
    float phase = 0.f;
    for (size_t i = 0; i < s.size(); ++i) {
        const float t = static_cast<float>(i) / kRate;
        const float w = d.noise();
        const float snap = (w - low(w, aLow)) * std::exp(-t * 90.f) * 1.4f;
        phase += (70.f + f0 * std::exp(-t * 6.f)) / kRate;
        const float saw = 2.f * (phase - std::floor(phase)) - 1.f;
        s[i] = snap + saw * std::exp(-t * 7.f) * 0.45f;
    }
    return normalized(std::move(s), 0.85f);
}

// A bolt leaving a drone: a falling chirp with a hiss on it.
Samples synthZap(std::uint32_t seed) {
    Dice d(seed);
    Samples s(kRate * 22 / 100);
    OnePole low;
    const float aLow = lpAlpha(3000.f, kRate);
    const float f0 = d.range(1500.f, 1900.f);
    float phase = 0.f;
    for (size_t i = 0; i < s.size(); ++i) {
        const float t = static_cast<float>(i) / kRate;
        phase += 2.f * math::PI * (170.f + f0 * std::exp(-t * 24.f)) / kRate;
        const float tone = std::tanh(2.2f * std::sin(phase)) * std::exp(-t * 17.f);
        s[i] = tone * 0.7f + low(d.noise(), aLow) * std::exp(-t * 45.f) * 0.8f;
    }
    return normalized(std::move(s), 0.8f);
}

// The warning ahead of a burst: a tone that climbs.
Samples synthCharge() {
    Samples s(kRate * 40 / 100);
    float phase = 0.f;
    for (size_t i = 0; i < s.size(); ++i) {
        const float t = static_cast<float>(i) / kRate;
        const float u = static_cast<float>(i) / static_cast<float>(s.size());
        phase += 2.f * math::PI * (420.f + 1100.f * u * u) / kRate;
        s[i] = std::sin(phase + 0.8f * std::sin(2.f * phase)) * u * std::min(1.f, (0.4f - t) * 60.f);
    }
    return normalized(std::move(s), 0.6f);
}

Samples synthBeep(float hz, float seconds) {
    Samples s(static_cast<size_t>(kRate * seconds));
    for (size_t i = 0; i < s.size(); ++i) {
        const float t = static_cast<float>(i) / kRate;
        const float edge = std::min({1.f, t * 400.f, (seconds - t) * 400.f});
        s[i] = std::tanh(1.8f * std::sin(2.f * math::PI * hz * t)) * edge;
    }
    return normalized(std::move(s), 0.6f);
}

// Four propellers a little out of step with each other, for a second, round and
// round: every tone makes a whole number of turns in it, so the seam is silent.
Samples synthRotors(std::uint32_t seed, int hz) {
    Dice d(seed);
    const int n = kRate, extra = kRate / 10;
    std::vector<float> tones(static_cast<size_t>(n + extra));
    OnePole hi, lo;
    const float aHi = lpAlpha(static_cast<float>(hz) * 14.f, kRate);
    const float aLo = lpAlpha(static_cast<float>(hz) * 3.f, kRate);
    const std::array<int, 4> rotors{hz, hz + 3, hz + 7, hz - 4};
    for (int i = 0; i < n + extra; ++i) {
        const float t = static_cast<float>(i) / kRate;
        float x = 0.f;
        for (int r = 0; r < 4; ++r) {
            const float turn = 2.f * math::PI * static_cast<float>(rotors[r]) * t + static_cast<float>(r) * 1.7f;
            for (int k = 1; k <= 7; ++k) x += std::sin(turn * static_cast<float>(k)) / std::pow(static_cast<float>(k), 0.9f);
        }
        const float w = d.noise();
        const float wash = (hi(w, aHi) - lo(w, aLo)) * (0.7f + 0.3f * std::sin(2.f * math::PI * static_cast<float>(hz) * t));
        tones[i] = x * 0.2f + wash * 2.2f;
    }
    return normalized(audio::synth::loopable(tones, n, extra), 0.8f);
}

// A sound without a place: the player's own gun, hands, feet and cues. It picks
// one of its variants each time.
struct Sound {
    std::vector<std::unique_ptr<Audio>> variants;
    size_t next = 0;
    void play(float volume = 1.f, float rate = 1.f) {
        if (variants.empty()) return;
        variants[next]->playOneShot(volume, rate);
        next = (next + 1) % variants.size();
    }
};

// A sound in the world, heard from where it happened.
struct PlacedSound {
    std::vector<std::unique_ptr<PositionalAudio>> variants;
    size_t next = 0;
    void playAt(const Vector3& where, float volume = 1.f, float rate = 1.f) {
        if (variants.empty()) return;
        auto& a = *variants[next];
        a.position.copy(where);
        a.updateMatrixWorld(true);
        a.playOneShot(volume, rate);
        next = (next + 1) % variants.size();
    }
};

struct SoundBank {
    std::unique_ptr<AudioListener> listener;
    Sound shot, empty, reload, hit, kill, hurt, step, tink, low, wave;
    PlacedSound concrete, steel, rotorSnap, zap, charge, beep, explosion;
    std::shared_ptr<AudioBuffer> gunnerRotors, diverRotors;

    // Leaves everything silent where there is no sound card.
    void init(Object3D& ears) {
        try {
            listener = std::make_unique<AudioListener>();
            ears.addRef(*listener);

            const auto rifle = recording("freesound_community-submachine-gun-79846.mp3");
            const auto hands = recording("freesound_community-1911-reload-6248.mp3");
            const auto metal = recording("freesound_community-hard-metal-impact-43052.mp3");
            const auto blast = recording("grenade_explosion.mp3");

            add(shot, 0.5f, {riflePunch(rifle, 1), riflePunch(rifle, 2), riflePunch(rifle, 3)});
            add(empty, 0.5f, {synthClick()});
            add(reload, 0.5f, {hands});
            add(hit, 0.5f, {synthHit(11), synthHit(22), synthHit(33)});
            add(kill, 0.6f, {synthKill(41), synthKill(42)});
            add(hurt, 0.6f, {synthHurt()});
            add(step, 0.4f, {synthStep(1), synthStep(2), synthStep(3), synthStep(4)});
            add(tink, 0.5f, {synthTink(7), synthTink(8), synthTink(9)});
            add(low, 0.35f, {synthClick()});
            add(wave, 0.35f, {synthBeep(660.f, 0.09f)});

            place(concrete, 0.6f, 5.f, {synthConcrete(1), synthConcrete(2), synthConcrete(3), synthConcrete(4)});
            place(steel, 0.6f, 6.f, {metal});
            place(rotorSnap, 0.9f, 9.f, {synthRotorSnap(1), synthRotorSnap(2)});
            place(zap, 0.6f, 9.f, {synthZap(1), synthZap(2), synthZap(3)});
            place(charge, 0.5f, 9.f, {synthCharge()});
            place(beep, 0.5f, 7.f, {synthBeep(1250.f, 0.06f)});
            place(explosion, 1.f, 12.f, {blast});

            gunnerRotors = AudioBuffer::create(synthRotors(5, 96));
            diverRotors = AudioBuffer::create(synthRotors(6, 171));
        } catch (const std::exception& e) {
            std::cerr << "[audio] disabled: " << e.what() << "\n";
        }
    }

    // A drone's rotors, which never stop: its own source, to be moved with it.
    std::unique_ptr<PositionalAudio> rotors(bool diver) {
        const auto& buffer = diver ? diverRotors : gunnerRotors;
        if (!buffer) return nullptr;
        auto a = std::make_unique<PositionalAudio>(*listener, buffer);
        a->setLooping(true);
        a->setMinDistance(3.f);
        a->setRolloffFactor(1.1f);
        return a;
    }

private:
    void add(Sound& to, float volume, std::vector<Samples> variants) {
        for (auto& v : variants) {
            if (v.empty()) continue;
            to.variants.push_back(std::make_unique<Audio>(*listener, AudioBuffer::create(std::move(v))));
            to.variants.back()->setVolume(volume * kLoudness);
        }
    }
    // `close`: up to this distance it is at its loudest
    void place(PlacedSound& to, float volume, float close, std::vector<Samples> variants) {
        for (auto& v : variants) {
            if (v.empty()) continue;
            auto a = std::make_unique<PositionalAudio>(*listener, AudioBuffer::create(std::move(v)));
            a->setVolume(volume * kLoudness);
            a->setMinDistance(close);
            a->setRolloffFactor(0.8f);
            to.variants.push_back(std::move(a));
        }
    }
};
