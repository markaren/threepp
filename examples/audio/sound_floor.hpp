// The acoustics demo's floor: a ripple tank for the music.
//
// Each speaker sends its waves over a grid of 5 cm cells, by the wave equation in two dimensions:
// they spread, bounce off concrete, thin out through a curtain, bend around corners and come out of
// a doorway as a real wave does. What a speaker sends out is how loud its music is at that moment, so
// the bright rings that run outwards are the last few beats. They are slowed down some sixty times, or
// nobody would see them.
//
// This is a picture of the sound. What is heard comes from AcousticsSystem.

#ifndef THREEPP_EXAMPLES_SOUND_FLOOR_HPP
#define THREEPP_EXAMPLES_SOUND_FLOOR_HPP

#include "threepp/audio/Audio.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

// Of pointers: nothing else points there, so that the compiler can take several cells at once.
#if defined(_MSC_VER)
#define THREEPP_APART __restrict
#else
#define THREEPP_APART __restrict__
#endif

// How loud a piece of music is from moment to moment, 0 to 1: mostly its drums and bass.
class Loudness {

public:
    explicit Loudness(const threepp::AudioBuffer& music): duration_(music.duration()) {

        const auto& samples = music.samples();
        const auto channels = music.channels();
        const auto rate = static_cast<float>(music.sampleRate());
        const auto window = static_cast<size_t>(rate / perSecond);
        const float bass = 1.f - std::exp(-threepp::math::TWO_PI * 160.f / rate);

        float low = 0.f, lower = 0.f;
        for (size_t frame = 0; frame + window <= samples.size() / channels; frame += window) {
            float loud = 0.f, all = 0.f;
            for (size_t i = frame; i < frame + window; ++i) {
                const float s = samples[i * channels];
                low += bass * (s - low);
                lower += bass * (low - lower);
                loud += lower * lower;
                all += s * s;
            }
            values_.push_back(std::sqrt(loud / static_cast<float>(window)) + 0.25f * std::sqrt(all / static_cast<float>(window)));
        }

        // Full scale is what only the loudest moments go over, so that one crash does not dim the rest.
        auto sorted = values_;
        std::ranges::sort(sorted);
        const float full = sorted.empty() ? 1.f : std::max(1e-6f, sorted[sorted.size() * 97 / 100]);
        float held = 0.f;
        for (float& v : values_) {
            held = std::max(std::min(v / full, 1.f), held * 0.93f);
            v = held * held;
        }
    }

    [[nodiscard]] float at(double seconds) const {

        if (values_.empty()) return 0.f;
        return values_[static_cast<size_t>(std::fmod(seconds, duration_) * perSecond) % values_.size()];
    }

private:
    static constexpr float perSecond = 100.f;
    std::vector<float> values_;
    double duration_;
};

class SoundFloor {

public:
    // In metres, and per second as it is shown.
    static constexpr float cell = 0.05f, speed = 6.f, wavelength = 0.65f;

    SoundFloor(float minX, float minZ, float width, float depth)
        : minX_(minX), maxZ_(minZ + depth),
          nx_(static_cast<int>(std::lround(width / cell))), nz_(static_cast<int>(std::lround(depth / cell))),
          across_(size(), 1.f), along_(size(), 1.f), damping_(size(), airDamping), solid_(size(), 0) {

        // Nothing comes back from the edge: the last metres swallow what gets there.
        constexpr float rim = 2.2f;
        for (int j = 0; j < nz_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const float edge = cell * static_cast<float>(std::min({i, j, nx_ - 1 - i, nz_ - 1 - j}));
                const float in = std::max(0.f, 1.f - edge / rim);
                damping_[index(i, j)] += 14.f * in * in;
            }
        }

        texture_ = threepp::DataTexture::create(4, nx_, nz_);
        texture_->magFilter = threepp::Filter::Linear;
        texture_->minFilter = threepp::Filter::LinearMipmapLinear;
        texture_->generateMipmaps = true;
        texture_->colorSpace = threepp::ColorSpace::sRGB;
        texture_->anisotropy = 8;
        auto& pixels = texture_->image().data<unsigned char>();
        for (size_t p = 3; p < pixels.size(); p += 4) pixels[p] = 255;
    }

    // A box that stands on the floor, seen from above, turned by `angle` about its middle. `through` is
    // the share of a wave's height that comes out behind it; 0 is a hard wall.
    void addBox(const threepp::Vector3& middle, float width, float depth, float angle, float through) {

        keep_.clear();
        const float c = std::cos(angle), s = std::sin(angle);
        for (int j = 0; j < nz_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const float x = xOf(i) - middle.x, z = zOf(j) - middle.z;
                if (std::abs(c * x - s * z) > 0.5f * width || std::abs(s * x + c * z) > 0.5f * depth) continue;
                if (through > 0.f) damping_[index(i, j)] += -std::log(through) * speed / std::min(width, depth);
                else solid_[index(i, j)] = 1;
            }
        }
        // A wave has no slope across the face of a hard wall: no exchange between a free cell and a solid one.
        for (int j = 0; j < nz_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                const auto at = index(i, j);
                across_[at] = i + 1 < nx_ && !solid_[at] && !solid_[at + 1] ? 1.f : 0.f;
                along_[at] = j + 1 < nz_ && !solid_[at] && !solid_[at + nx_] ? 1.f : 0.f;
            }
        }
    }

    // Returns the number update() wants its loudness by.
    size_t addSpeaker(const threepp::Vector3& at, const threepp::Color& color) {

        speakers_.push_back({at, color, std::vector<float>(size()), std::vector<float>(size())});
        return speakers_.size() - 1;
    }

    // `loudness(speaker, seconds ago)`, 0 to 1.
    template<class LoudnessOf>
    void update(float dt, LoudnessOf&& loudness) {

        owed_ = std::min(owed_ + dt, 0.1f);
        for (; owed_ >= step; owed_ -= step) {
            time_ += step;
            const float swing = std::sin(static_cast<float>(std::fmod(time_ * speed / wavelength, 1.0)) * threepp::math::TWO_PI);
            for (size_t s = 0; s < speakers_.size(); ++s) advance(speakers_[s], swing * loudness(s, owed_));
        }
    }

    // How high the waves of a speaker stand here.
    [[nodiscard]] float height(size_t speaker, float x, float z) const {

        const int i = std::clamp(static_cast<int>((x - minX_) / cell), 0, nx_ - 1);
        const int j = std::clamp(static_cast<int>((maxZ_ - z) / cell), 0, nz_ - 1);
        return speakers_[speaker].now[index(i, j)];
    }

    // What paint() put here, as light.
    [[nodiscard]] threepp::Color light(float x, float z) const {

        const size_t at = index(std::clamp(static_cast<int>((x - minX_) / cell), 0, nx_ - 1), std::clamp(static_cast<int>((maxZ_ - z) / cell), 0, nz_ - 1));
        const auto linear = [&](size_t channel) { return std::pow(light_[channel * size() + at] / 255.f, 2.f); };
        return {linear(0), linear(1), linear(2)};
    }

    [[nodiscard]] const std::shared_ptr<threepp::DataTexture>& texture() const { return texture_; }

    // The crests, each speaker's in its own colour and paler the higher they are.
    void paint() {

        auto& pixels = texture_->image().data<unsigned char>();
        const size_t cells = size();
        light_.assign(cells * 3, 0.f);// all red, all green, all blue
        for (const auto& speaker : speakers_) {
            const float r = speaker.color.r, g = speaker.color.g, b = speaker.color.b;
            const float* THREEPP_APART now = speaker.now.data();
            float *THREEPP_APART red = light_.data(), *THREEPP_APART green = red + cells, *THREEPP_APART blue = green + cells;
            for (size_t p = 0; p < cells; ++p) {
                const float crest = std::max(0.f, now[p]);
                const float a = crest / (crest + knee), glow = a * a * a, core = 0.22f * glow * glow;
                red[p] += glow * r + core;
                green[p] += glow * g + core;
                blue[p] += glow * b + core;
            }
        }
        for (float& l : light_) l = 255.f * std::sqrt(std::min(1.f, l));
        for (size_t p = 0; p < cells; ++p) {
            for (int c = 0; c < 3; ++c) pixels[4 * p + c] = static_cast<unsigned char>(light_[c * cells + p]);
        }
        texture_->needsUpdate();
    }

private:
    static constexpr float step = 1.f / 200;
    static constexpr float airDamping = 0.35f;
    static constexpr float knee = 0.022f;// the height that is painted at an eighth of full light

    struct Speaker {
        threepp::Vector3 at;
        threepp::Color color;
        std::vector<float> now, before;
    };

    float minX_, maxZ_;
    int nx_, nz_;
    std::vector<float> across_, along_;// 1 where a cell and the next one, in x and in z, are both free
    std::vector<float> damping_, keep_, share_;
    std::vector<unsigned char> solid_;
    std::vector<Speaker> speakers_;
    std::vector<float> light_;
    std::shared_ptr<threepp::DataTexture> texture_;
    float owed_ = 0.f;
    double time_ = 0.;

    [[nodiscard]] size_t size() const { return static_cast<size_t>(nx_) * nz_; }
    [[nodiscard]] size_t index(int i, int j) const { return static_cast<size_t>(j) * nx_ + i; }
    // Rows go from the far edge, z at its largest, to the near one: from the bottom of the texture up.
    [[nodiscard]] float xOf(int i) const { return minX_ + (static_cast<float>(i) + 0.5f) * cell; }
    [[nodiscard]] float zOf(int j) const { return maxZ_ - (static_cast<float>(j) + 0.5f) * cell; }

    void advance(Speaker& speaker, float push) {

        constexpr float courant = speed * step / cell;
        static_assert(courant < 0.7f, "the waves would outrun the grid");
        constexpr float rate = courant * courant;

        // What the air and the curtain take: the same every step.
        if (keep_.empty()) {
            keep_.resize(size());
            share_.resize(size());
            for (size_t p = 0; p < size(); ++p) {
                share_[p] = 1.f / (1.f + damping_[p] * step);
                keep_[p] = (1.f - damping_[p] * step) * share_[p];
            }
        }

        const float* now = speaker.now.data();
        float* next = speaker.before.data();// what was before is not needed after this
        for (int j = 1; j + 1 < nz_; ++j) {
            const auto row = index(0, j);
            const float *THREEPP_APART u = now + row, *THREEPP_APART up = u + nx_, *THREEPP_APART down = u - nx_;
            const float *THREEPP_APART ax = across_.data() + row, *THREEPP_APART az = along_.data() + row, *THREEPP_APART below = az - nx_;
            const float *THREEPP_APART keep = keep_.data() + row, *THREEPP_APART share = share_.data() + row;
            float* THREEPP_APART n = next + row;
            const int end = nx_ - 1;
            for (int i = 1; i < end; ++i) {
                const float pull = ax[i] * (u[i + 1] - u[i]) + ax[i - 1] * (u[i - 1] - u[i]) +
                                   az[i] * (up[i] - u[i]) + below[i] * (down[i] - u[i]);
                n[i] = share[i] * (2.f * u[i] + rate * pull) - keep[i] * n[i];
            }
        }

        const int ci = static_cast<int>((speaker.at.x - minX_) / cell), cj = static_cast<int>((maxZ_ - speaker.at.z) / cell);
        for (int j = std::max(1, cj - 6); j <= std::min(nz_ - 2, cj + 6); ++j) {
            for (int i = std::max(1, ci - 6); i <= std::min(nx_ - 2, ci + 6); ++i) {
                const auto r2 = static_cast<float>((i - ci) * (i - ci) + (j - cj) * (j - cj));
                if (!solid_[index(i, j)]) next[index(i, j)] += 0.03f * push * std::exp(-r2 / 9.f);
            }
        }
        speaker.now.swap(speaker.before);
    }
};

#undef THREEPP_APART

#endif//THREEPP_EXAMPLES_SOUND_FLOOR_HPP
