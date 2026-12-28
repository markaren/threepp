// What Audio sends to the sound card, sample by sample.
//
// Audio.cpp is compiled in here, with its engine opened without a device, so
// that the test runs where there is none and can read the mix itself.

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpedantic"
#endif

#ifndef NOMINMAX
#define NOMINMAX// miniaudio includes windows.h
#endif
#define MINIAUDIO_IMPLEMENTATION
#include "external/miniaudio/miniaudio.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace {

    constexpr unsigned int engineRate = 44100;
    ma_engine* engineUnderTest = nullptr;

    // Set, the next engine gets a device that plays in real time, to nobody.
    ma_context* silentDevice = nullptr;

    ma_result initWithoutDevice(const ma_engine_config* wanted, ma_engine* engine) {

        if (silentDevice) {
            auto config = *wanted;
            config.pContext = silentDevice;
            return ma_engine_init(&config, engine);
        }

        auto config = *wanted;
        config.noDevice = MA_TRUE;
        config.channels = 2;
        config.sampleRate = engineRate;
        engineUnderTest = engine;

        return ma_engine_init(&config, engine);
    }

}// namespace

#define ma_engine_init initWithoutDevice
#include "threepp/audio/Audio.cpp"
#undef ma_engine_init

#include "threepp/audio/WavFile.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <thread>

using Catch::Approx;

// As Audio.cpp, for the AudioBuffer that CoreAudio has on macOS.
namespace threepp {

namespace {

    // The left channel of the next frames of the mix.
    std::vector<float> listen(size_t frames) {

        std::vector<float> both(frames * 2);
        REQUIRE(ma_engine_read_pcm_frames(engineUnderTest, both.data(), frames, nullptr) == MA_SUCCESS);

        std::vector<float> left(frames);
        for (size_t i = 0; i < frames; ++i) left[i] = both[2 * i];
        return left;
    }

    float loudest(const std::vector<float>& samples) {

        float m = 0;
        for (const float s : samples) m = (std::max)(m, std::abs(s));
        return m;
    }

    std::vector<float> constant(size_t frames, float level) { return std::vector<float>(frames, level); }

    // Well clear of the ramps miniaudio puts on a change of volume.
    constexpr size_t settle = 2000;

}// namespace

TEST_CASE("an AudioBuffer says what it holds and refuses what it cannot") {

    const auto stereo = AudioBuffer::create(constant(200, 0.f), 100, 2);
    CHECK(stereo->samples().size() == 200);
    CHECK(stereo->sampleRate() == 100);
    CHECK(stereo->channels() == 2);
    CHECK(stereo->duration() == Approx(1.f));

    CHECK_THROWS_AS(AudioBuffer::create({}), std::invalid_argument);
    CHECK_THROWS_AS(AudioBuffer::create({0.f}, 0), std::invalid_argument);
    CHECK_THROWS_AS(AudioBuffer::create({0.f}, 44100, 0), std::invalid_argument);
    CHECK_THROWS_AS(AudioBuffer::create({0.f, 0.f, 0.f}, 44100, 2), std::invalid_argument);

    AudioListener listener;
    CHECK_THROWS_AS(Audio(listener, std::shared_ptr<AudioBuffer>()), std::invalid_argument);
}

TEST_CASE("an AudioBuffer is loaded from a file at the file's own rate") {

    const auto file = std::filesystem::temp_directory_path() / "threepp_audio_buffer_load.wav";
    std::vector<float> samples(2205);
    for (size_t i = 0; i < samples.size(); ++i) samples[i] = 0.5f * std::sin(static_cast<float>(i) * 0.05f);
    audio::writeWav(file, samples, 22050);

    const auto buffer = AudioBuffer::load(file);
    std::filesystem::remove(file);

    CHECK(buffer->sampleRate() == 22050);
    CHECK(buffer->channels() == 1);
    REQUIRE(buffer->samples().size() == samples.size());
    for (size_t i = 0; i < samples.size(); i += 100) {
        CHECK(buffer->samples()[i] == Approx(samples[i]).margin(1e-3));
    }

    CHECK_THROWS_AS(AudioBuffer::load("there_is_no_such_sound.wav"), std::runtime_error);
    CHECK_THROWS_AS(AudioBuffer::loadDataUri("data:audio/wav;base64,AAAA"), std::runtime_error);
    CHECK_THROWS_AS(AudioBuffer::loadDataUri("sound.wav"), std::runtime_error);
}

TEST_CASE("samples in memory are played as they are") {

    AudioListener listener;

    std::vector<float> wave(4000);
    for (size_t i = 0; i < wave.size(); ++i) wave[i] = 0.5f * std::sin(static_cast<float>(i) * 0.05f);

    Audio audio(listener, AudioBuffer::create(wave));// which alone keeps the buffer alive
    CHECK_FALSE(audio.isPlaying());
    CHECK(loudest(listen(500)) == 0.f);

    audio.play();
    CHECK(audio.isPlaying());

    // miniaudio's resampler, which every sound goes through, is one sample late
    const auto heard = listen(3000);
    float off = 0;
    for (size_t i = 1; i < heard.size(); ++i) off = (std::max)(off, std::abs(heard[i] - wave[i - 1]));
    CHECK(off < 1e-5f);

    listen(2000);
    CHECK_FALSE(audio.isPlaying());

    audio.play();// from the start again
    CHECK(listen(200)[100] == Approx(wave[99]).margin(1e-5));
}

TEST_CASE("a buffer plays at its own sample rate") {

    AudioListener listener;
    Audio audio(listener, AudioBuffer::create(constant(engineRate / 2 / 10, 0.5f), engineRate / 2));// 0.1 s

    audio.play();
    const auto heard = listen(engineRate / 5);
    CHECK(heard[engineRate / 10 - 200] == Approx(0.5f).margin(1e-2));
    CHECK(std::abs(heard[engineRate / 10 + 200]) < 1e-3f);
}

TEST_CASE("one-shots add up instead of cutting each other off") {

    AudioListener listener;
    const auto buffer = AudioBuffer::create(constant(10000, 0.1f));
    Audio audio(listener, buffer);

    audio.playOneShot();
    CHECK(audio.isPlaying());
    CHECK(listen(settle).back() == Approx(0.1f).margin(1e-3));
    audio.playOneShot();
    CHECK(listen(settle).back() == Approx(0.2f).margin(1e-3));
    audio.play();
    CHECK(listen(settle).back() == Approx(0.3f).margin(1e-3));
    audio.playOneShot(0.5f);
    CHECK(listen(settle).back() == Approx(0.35f).margin(1e-3));

    // the first one ends, the others go on
    CHECK(listen(settle + 1000).back() == Approx(0.25f).margin(1e-3));

    SECTION("the volume reaches all of them") {
        audio.setVolume(2.f);
        listen(settle / 4);
        const auto before = loudest(listen(100));
        audio.setVolume(0.f);
        listen(settle / 4);
        CHECK(before > 0.2f);
        CHECK(loudest(listen(100)) < 1e-3f);
    }
    SECTION("stop silences all of them") {
        audio.stop();
        CHECK_FALSE(audio.isPlaying());
        CHECK(loudest(listen(settle)) < 1e-3f);

        audio.playOneShot();// and they can be used again, from the start
        CHECK(listen(9000).back() == Approx(0.1f).margin(1e-3));
        listen(2000);
        CHECK_FALSE(audio.isPlaying());
    }
    SECTION("other sounds on the same buffer are their own") {
        Audio other(listener, buffer);
        other.playOneShot();
        audio.stop();
        CHECK(listen(settle).back() == Approx(0.1f).margin(1e-3));
    }
}

TEST_CASE("a one-shot never loops and takes its rate along") {

    AudioListener listener;
    Audio audio(listener, AudioBuffer::create(constant(4000, 0.1f)));
    audio.setLooping(true);
    audio.setPlaybackRate(2.f);

    audio.playOneShot(1.f, 0.5f);// 2 * 0.5: as recorded
    CHECK(listen(3500).back() == Approx(0.1f).margin(1e-3));
    CHECK(loudest(listen(2000)) < 0.11f);
    CHECK_FALSE(audio.isPlaying());

    audio.playOneShot();// twice as fast
    CHECK(listen(1500).back() == Approx(0.1f).margin(1e-3));
    listen(1000);
    CHECK_FALSE(audio.isPlaying());
}

TEST_CASE("one-shots beyond the sixteenth replace the oldest") {

    AudioListener listener;
    Audio audio(listener, AudioBuffer::create(constant(20000, 0.01f)));

    for (int i = 0; i < 50; ++i) audio.playOneShot();
    CHECK(listen(settle).back() == Approx(0.16f).margin(1e-3));

    // spread out: the 17th goes in where the first was, so the first is gone early
    audio.stop();
    for (int i = 0; i < 16; ++i) {
        audio.playOneShot();
        listen(100);
    }
    audio.playOneShot(3.f);
    CHECK(listen(settle).back() == Approx(0.18f).margin(1e-3));
}

TEST_CASE("one-shots of a file overlap as well") {

    const auto file = std::filesystem::temp_directory_path() / "threepp_audio_test.wav";
    audio::writeWav(file, constant(20000, 0.1f));
    {
        AudioListener listener;
        Audio audio(listener, file);
        audio.play();
        audio.playOneShot();
        audio.playOneShot();
        CHECK(listen(settle).back() == Approx(0.3f).margin(1e-3));
        CHECK_THROWS_AS(Audio(listener, file / "missing.wav"), std::runtime_error);
    }
    std::filesystem::remove(file);
}

TEST_CASE("without a sound card, a sound takes the time it is given") {

    AudioListener listener(AudioListener::Output::None);
    Audio sound(listener, AudioBuffer::create(constant(engineRate / 2, 0.5f), engineRate));
    sound.play();

    for (int i = 0; i < 28; ++i) listener.advance(1.f / 60.f);
    CHECK(sound.isPlaying());

    // Held, no time passes.
    listener.suspend();
    for (int i = 0; i < 100; ++i) listener.advance(1.f / 60.f);
    CHECK(sound.isPlaying());

    listener.resume();
    for (int i = 0; i < 4; ++i) listener.advance(1.f / 60.f);
    CHECK_FALSE(sound.isPlaying());
}

TEST_CASE("a suspended listener holds what a sound card plays") {

    ma_context context;
    const ma_backend backend = ma_backend_null;
    REQUIRE(ma_context_init(&backend, 1, nullptr, &context) == MA_SUCCESS);
    silentDevice = &context;
    {
        AudioListener listener;
        Audio sound(listener, AudioBuffer::create(constant(engineRate / 5, 0.5f), engineRate));
        const auto wait = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        sound.play();
        listener.suspend();
        wait(400);
        CHECK(sound.isPlaying());

        listener.resume();
        for (int i = 0; i < 40 && sound.isPlaying(); ++i) wait(50);
        CHECK_FALSE(sound.isPlaying());
    }
    silentDevice = nullptr;
    ma_context_uninit(&context);
}

TEST_CASE("a positional one-shot stays where it was started") {

    AudioListener listener;
    PositionalAudio sound(listener, AudioBuffer::create(constant(30000, 0.5f)));
    sound.setRolloffFactor(1.f);
    sound.setMinDistance(1.f);

    sound.position.set(0, 0, -10);// and not drawn since
    sound.playOneShot();
    const float distant = listen(settle).back();
    CHECK(distant > 0.f);

    SECTION("when the object moves") {
        sound.position.set(0, 0, -1);
        sound.updateMatrixWorld(true);
        CHECK(listen(settle).back() == Approx(distant).margin(1e-3));
    }
    SECTION("when another one is started close by") {
        sound.position.set(0, 0, -1);
        sound.playOneShot();
        const float both = listen(settle).back();
        CHECK(both - distant == Approx(10 * distant).epsilon(0.05));
    }
}

TEST_CASE("a sound without a distance model has its volume all the same") {

    AudioListener listener;
    PositionalAudio sound(listener, AudioBuffer::create(constant(30000, 0.5f)));
    sound.setDistanceModel(PositionalAudio::DistanceModel::None);
    sound.position.set(3, 0, -40);// far off, which is not to matter
    sound.updateMatrixWorld(true);

    SECTION("played") {
        sound.play();
        CHECK(listen(settle).back() == Approx(0.5f).margin(1e-3));
        sound.setVolume(0.2f);
        CHECK(listen(settle).back() == Approx(0.1f).margin(1e-3));
        sound.setVolume(0.f);
        CHECK(listen(settle).back() == Approx(0.f).margin(1e-6));
    }
    SECTION("as a one-shot") {
        sound.setVolume(0.5f);
        sound.playOneShot(0.4f);
        CHECK(listen(settle).back() == Approx(0.1f).margin(1e-3));
    }
}

TEST_CASE("one-shots go through the occlusion filter and the reverb send") {

    AudioListener listener;

    // the highest pitch there is, which the filter takes away
    std::vector<float> shrill(30000);
    for (size_t i = 0; i < shrill.size(); ++i) shrill[i] = i % 4 < 2 ? 0.5f : -0.5f;
    PositionalAudio sound(listener, AudioBuffer::create(shrill));
    sound.setDistanceModel(PositionalAudio::DistanceModel::None);

    sound.playOneShot();
    listen(settle);
    const float open = loudest(listen(500));

    SECTION("started before the filter was there") {
        sound.setOcclusion(1.f);
    }
    SECTION("started after") {
        sound.stop();
        sound.setOcclusion(1.f);
        sound.playOneShot();
    }
    SECTION("with a reverb send as well") {
        sound.setReverbSend(1.f);
        sound.setOcclusion(1.f);
    }

    listen(settle);
    const float occluded = loudest(listen(500));
    CHECK(open > 0.1f);
    CHECK(occluded < 0.05f * open);
    CHECK(sound.isPlaying());
}

}// namespace threepp
