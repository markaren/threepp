
#include "threepp/audio/Audio.hpp"

#include "threepp/utils/Base64.hpp"


#ifndef MINIAUDIO_IMPLEMENTATION

#if defined(__GNUC__) || defined(__clang__)
// Temporarily disable specific warnings
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"    // Disables all warnings
#pragma GCC diagnostic ignored "-Wextra"  // Disables extra warnings
#pragma GCC diagnostic ignored "-Wpedantic"  // Disables pedantic warnings
#endif

#ifdef __EMSCRIPTEN__
// In a browser the mixing runs on the page's own thread, on the program's one
// stack (64 KB unless the app links a bigger one), on top of whatever main()
// keeps alive under emscripten_set_main_loop. miniaudio sizes its scratch for
// a desktop audio thread: 4 KB arrays at every node a buffer passes through,
// three of them in each data converter, 20 KB in a sound that converts its
// samples, and two 254-pointer arrays at every node. One mix of a sound behind
// a send to the reverb bus took 53 KB (a dry one 41 KB), ran off the end of
// the stack into the heap, and the page trapped in malloc a frame later. With
// these it takes 15 KB (dry 13 KB). Smaller scratch costs a few more loop
// turns, nothing else (miniaudio derives every chunk size from these); no node
// here has more than 2 buses. A desktop audio thread has stack to spare.
#define MA_DATA_CONVERTER_STACK_BUFFER_SIZE 1024
#define MA_MAX_NODE_BUS_COUNT 4
#endif

#define MINIAUDIO_IMPLEMENTATION
#include "miniaudio.h"

#if defined(__GNUC__) || defined(__clang__)
// Re-enable the warnings
#pragma GCC diagnostic pop
#endif

#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>


// Not `using namespace threepp`: miniaudio includes CoreAudio on macOS, which has
// an AudioBuffer of its own in the global namespace, and the name would mean both.
namespace threepp {

namespace {

    Vector3 _pos;
    Vector3 _scale;
    Quaternion _quat;
    Vector3 _orientation;

    // 20 kHz (open) down to ~600 Hz (fully occluded), interpolated in log
    // frequency — linear interpolation spends the whole first half of the
    // range somewhere inaudible.
    float occlusionCutoff(float occlusion, ma_uint32 sampleRate) {

        const auto cutoff = static_cast<float>(20000.0 * std::pow(600.0 / 20000.0, occlusion));

        // Below Nyquist, or the biquad turns into a divide-by-nonsense.
        // Parenthesized: miniaudio drags in windows.h, and with it min/max macros.
        return (std::min)(cutoff, static_cast<float>(sampleRate) * 0.45f);
    }


    // miniaudio ships no reverb, so here is Schroeder's, by way of Jezar's
    // Freeverb: 8 damped feedback combs in parallel into 4 series allpasses,
    // per channel, with the channels detuned against each other to widen the
    // image. Delay lengths are the canonical 44.1 kHz ones, rescaled.
    constexpr int _combTuning[8]{1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617};
    constexpr int _allpassTuning[4]{556, 441, 341, 225};
    constexpr int _stereoSpread = 23;
    constexpr float _reverbInputGain = 0.015f;

    struct Comb {
        std::vector<float> buffer;
        size_t index{};
        float store{};

        float process(float input, float feedback, float damp) {

            const float output = buffer[index];
            store = output * (1.f - damp) + store * damp;
            buffer[index] = input + store * feedback;
            if (++index >= buffer.size()) index = 0;

            return output;
        }
    };

    struct Allpass {
        std::vector<float> buffer;
        size_t index{};

        float process(float input) {

            const float buffered = buffer[index];
            buffer[index] = input + buffered * 0.5f;
            if (++index >= buffer.size()) index = 0;

            return buffered - input;
        }
    };

    struct ReverbNode {
        ma_node_base base{};

        ma_uint32 channels{};
        std::vector<std::array<Comb, 8>> combs;
        std::vector<std::array<Allpass, 4>> allpasses;

        // Written from whatever thread drives the acoustics, read from the
        // audio thread.
        std::atomic<float> roomSize{0.7f};
        std::atomic<float> damp{0.4f};
        std::atomic<float> wet{0.f};
    };

    void reverbProcess(ma_node* pNode, const float** ppFramesIn, ma_uint32* pFrameCountIn,
                       float** ppFramesOut, ma_uint32* pFrameCountOut) {

        auto* node = reinterpret_cast<ReverbNode*>(pNode);

        // NULL only with MA_NODE_FLAG_ALLOW_NULL_INPUT, which this node does not
        // set; read as silence all the same rather than through a null pointer.
        const float* in = ppFramesIn ? ppFramesIn[0] : nullptr;
        float* out = ppFramesOut[0];

        // One frame in, one frame out: never read more input than was handed
        // in, nor write more output than there is room for.
        const ma_uint32 frames = (std::min)(*pFrameCountIn, *pFrameCountOut);
        const ma_uint32 channels = node->channels;

        const float feedback = node->roomSize.load(std::memory_order_relaxed);
        const float damp = node->damp.load(std::memory_order_relaxed);
        const float wet = node->wet.load(std::memory_order_relaxed);

        for (ma_uint32 frame = 0; frame < frames; ++frame) {
            for (ma_uint32 c = 0; c < channels; ++c) {

                const float input = in ? in[frame * channels + c] * _reverbInputGain : 0.f;

                float acc = 0.f;
                for (auto& comb : node->combs[c]) acc += comb.process(input, feedback, damp);
                for (auto& allpass : node->allpasses[c]) acc = allpass.process(acc);

                out[frame * channels + c] = acc * wet;
            }
        }

        *pFrameCountIn = frames;
        *pFrameCountOut = frames;
    }

    // CONTINUOUS_PROCESSING: the tail has to keep ringing after the sends fall silent.
    ma_node_vtable _reverbVtable{reverbProcess, nullptr, 1, 1, MA_NODE_FLAG_CONTINUOUS_PROCESSING};

    std::unique_ptr<ReverbNode> createReverbNode(ma_engine* engine) {

        ma_uint32 channels = ma_engine_get_channels(engine);
        const float scale = static_cast<float>(ma_engine_get_sample_rate(engine)) / 44100.f;

        const auto length = [scale](int tuning, int spread) {
            return static_cast<size_t>((std::max)(1, static_cast<int>(std::lround((tuning + spread) * scale))));
        };

        auto node = std::make_unique<ReverbNode>();
        node->channels = channels;
        node->combs.resize(channels);
        node->allpasses.resize(channels);

        for (ma_uint32 c = 0; c < channels; ++c) {

            const int spread = static_cast<int>(c) * _stereoSpread;

            for (int i = 0; i < 8; ++i) node->combs[c][i].buffer.assign(length(_combTuning[i], spread), 0.f);
            for (int i = 0; i < 4; ++i) node->allpasses[c][i].buffer.assign(length(_allpassTuning[i], spread), 0.f);
        }

        auto config = ma_node_config_init();
        config.vtable = &_reverbVtable;
        config.pInputChannels = &channels;
        config.pOutputChannels = &channels;

        if (ma_node_init(ma_engine_get_node_graph(engine), &config, nullptr, &node->base) != MA_SUCCESS) {
            return nullptr;
        }

        if (ma_node_attach_output_bus(&node->base, 0, ma_engine_get_endpoint(engine), 0) != MA_SUCCESS) {
            ma_node_uninit(&node->base, nullptr);
            return nullptr;
        }

        return node;
    }

    // The engine and the reverb bus every source feeds. Every Audio holds it
    // as its listener does: miniaudio uninits a sound through the sound's
    // engine, and an Audio can outlive the listener it was made from.
    struct AudioEngine {

        ma_engine engine{};
        ma_engine_config engineConfig;

        std::unique_ptr<ReverbNode> reverb;


        explicit AudioEngine(AudioListener::Output output): engineConfig(ma_engine_config_init()) {

            if (output == AudioListener::Output::None) {
                engineConfig.noDevice = MA_TRUE;
                engineConfig.channels = 2;
                engineConfig.sampleRate = 48000;
            }

#ifdef __EMSCRIPTEN__
            // In a browser the mixing runs on the page's own thread, between the
            // frames it draws (a ScriptProcessorNode). The default period comes
            // out as 256 frames, 5 ms, and a frame takes three times that to
            // draw, so every frame left a hole in the sound. 2048 frames (43 ms
            // at 48 kHz) rides over a frame or two, for that much more delay.
            engineConfig.periodSizeInFrames = 2048;
#endif

            ma_result result = ma_engine_init(&engineConfig, &engine);
            if (result != MA_SUCCESS) {
                throw std::runtime_error("[Audio] Failed to init engine");
            }
        }

        AudioEngine(const AudioEngine&) = delete;
        AudioEngine& operator=(const AudioEngine&) = delete;

        // The bus is shared by every source, so whoever needs it first builds it.
        ReverbNode* reverbNode() {

            if (!reverb) reverb = createReverbNode(&engine);

            return reverb.get();
        }

        ~AudioEngine() {

            if (reverb) ma_node_uninit(&reverb->base, nullptr);

            ma_engine_uninit(&engine);
        }
    };

}// namespace


struct AudioListener::Impl {

    std::shared_ptr<AudioEngine> shared;

    const Output output;
    double owed = 0;// frames advance() has been asked for and not yet mixed
    std::vector<float> unheard;

    explicit Impl(Output output): shared(std::make_shared<AudioEngine>(output)), output(output) {}
};


AudioListener::AudioListener(Output output)
    : pimpl_(std::make_unique<Impl>(output)) {}

void AudioListener::suspend() {

    // Where everything is mixed together: stopped, it asks nothing of the sounds,
    // and silence goes out. The sound card runs on, since starting one again can
    // take a third of a second.
    ma_node_set_state(ma_engine_get_endpoint(&pimpl_->shared->engine), ma_node_state_stopped);
}

void AudioListener::resume() {

    ma_node_set_state(ma_engine_get_endpoint(&pimpl_->shared->engine), ma_node_state_started);
}

void AudioListener::advance(float seconds) {

    if (pimpl_->output != Output::None) return;

    auto& engine = pimpl_->shared->engine;
    constexpr ma_uint64 block = 480;// 10 ms, as a sound card asks for
    pimpl_->unheard.resize(block * ma_engine_get_channels(&engine));

    pimpl_->owed += static_cast<double>((std::max)(seconds, 0.f)) * ma_engine_get_sample_rate(&engine);
    while (pimpl_->owed >= 1) {
        const auto frames = (std::min)(static_cast<ma_uint64>(pimpl_->owed), block);
        if (ma_engine_read_pcm_frames(&engine, pimpl_->unheard.data(), frames, nullptr) != MA_SUCCESS) return;
        pimpl_->owed -= static_cast<double>(frames);
    }
}

float AudioListener::getMasterVolume() const {

    float volume{};
    ma_device_get_master_volume(pimpl_->shared->engine.pDevice, &volume);

    return volume;
}
void AudioListener::setMasterVolume(float volume) {

    ma_device_set_master_volume(pimpl_->shared->engine.pDevice, volume);
}

void AudioListener::setReverb(float rt60, float wet) {

    if (!pimpl_->shared->reverb && (rt60 <= 0.f || wet <= 0.f)) return;

    auto* reverb = pimpl_->shared->reverbNode();
    if (!reverb) return;

    // rt60 0 -> 0.7 (a cupboard), ~1 s -> ~0.89, >= 3 s -> 0.98 (a cathedral).
    // Freeverb's decay is not calibrated in seconds; the curve is tuning.
    const float roomSize = (std::clamp)(0.7f + 0.28f * (rt60 / (rt60 + 1.f)) / 0.75f, 0.7f, 0.98f);

    reverb->roomSize.store(roomSize, std::memory_order_relaxed);
    reverb->wet.store((std::clamp)(wet, 0.f, 1.f), std::memory_order_relaxed);
}

void AudioListener::updateMatrixWorld(bool force) {
    Object3D::updateMatrixWorld(force);

    matrixWorld->decompose(_pos, _quat, _scale);

    _orientation.set(0, 0, -1).applyQuaternion(_quat);

    ma_engine_listener_set_position(&pimpl_->shared->engine, 0, _pos.x, _pos.y, _pos.z);
    ma_engine_listener_set_direction(&pimpl_->shared->engine, 0, _orientation.x, _orientation.y, _orientation.z);
}

AudioListener::~AudioListener() = default;


AudioBuffer::AudioBuffer(std::vector<float> samples, unsigned int sampleRate, unsigned int channels)
    : samples_(std::move(samples)), sampleRate_(sampleRate), channels_(channels) {

    if (samples_.empty()) throw std::invalid_argument("[AudioBuffer] No samples");
    if (sampleRate_ == 0 || channels_ == 0) throw std::invalid_argument("[AudioBuffer] The sample rate and the channel count must be above 0");
    if (samples_.size() % channels_ != 0) throw std::invalid_argument("[AudioBuffer] The number of samples is not a multiple of the channel count");
}

float AudioBuffer::duration() const {

    return static_cast<float>(samples_.size() / channels_) / static_cast<float>(sampleRate_);
}

std::shared_ptr<AudioBuffer> AudioBuffer::create(std::vector<float> samples, unsigned int sampleRate, unsigned int channels) {

    return std::shared_ptr<AudioBuffer>(new AudioBuffer(std::move(samples), sampleRate, channels));
}

namespace {

    // What a sound file holds. No samples if it is none.
    struct Decoded {
        std::vector<float> samples;
        unsigned int sampleRate = 0, channels = 0;
    };

    Decoded decode(const void* bytes, size_t size) {

        auto config = ma_decoder_config_init(ma_format_f32, 0, 0);
        ma_uint64 frames = 0;
        void* decoded = nullptr;
        if (size == 0 || ma_decode_memory(bytes, size, &config, &frames, &decoded) != MA_SUCCESS) return {};

        const auto* first = static_cast<const float*>(decoded);
        Decoded out{std::vector<float>(first, first + frames * config.channels), config.sampleRate, config.channels};
        ma_free(decoded, nullptr);
        return out;
    }

}// namespace

std::shared_ptr<AudioBuffer> AudioBuffer::load(const std::filesystem::path& file) {

    std::ifstream in(file, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};

    auto sound = decode(bytes.data(), bytes.size());
    if (sound.samples.empty()) throw std::runtime_error("[AudioBuffer] Failed to load " + file.string());

    return create(std::move(sound.samples), sound.sampleRate, sound.channels);
}

std::shared_ptr<AudioBuffer> AudioBuffer::loadDataUri(const std::string& uri) {

    const auto bytes = utils::decodeDataUri(uri).value_or(std::vector<uint8_t>{});

    auto sound = decode(bytes.data(), bytes.size());
    if (sound.samples.empty()) throw std::runtime_error("[AudioBuffer] the data: URI holds no sound that can be read");

    return create(std::move(sound.samples), sound.sampleRate, sound.channels);
}


namespace {

    // One playing of a sound, with a read position of its own. The samples are
    // shared: those of an AudioBuffer, or what the engine loaded from the file.
    struct Voice {

        ma_sound sound{};
        ma_audio_buffer_ref memory{};// not used for a file
        bool ready{false};
        float volume{1};
        unsigned int number{0};// the higher, the later it was started

        Voice() = default;
        Voice(const Voice&) = delete;
        Voice& operator=(const Voice&) = delete;

        [[nodiscard]] bool sounds() const {

            return ma_sound_is_playing(&sound) && !ma_sound_at_end(&sound);
        }

        ~Voice() {

            if (ready) ma_sound_uninit(&sound);
        }
    };

}// namespace


struct Audio::Impl {

    static constexpr size_t maxShots = 16;

    std::shared_ptr<AudioEngine> shared_;
    ma_engine* engine_;

    std::filesystem::path file_;
    std::shared_ptr<const AudioBuffer> buffer_;// plays this if set, else the file

    std::unique_ptr<Voice> main_;             // play()
    std::vector<std::unique_ptr<Voice>> shots_;// playOneShot(), made as they are needed
    unsigned int started_{0};

    ma_lpf_node lpf_{};
    bool lpfActive_{false};
    float lpfCutoff_{0};

    ma_splitter_node splitter_{};
    bool splitterActive_{false};

    float userVolume_{1};
    float occlusionGain_{1};

    Impl(AudioListener& ctx, const std::filesystem::path& file)
        : shared_(ctx.pimpl_->shared), engine_(&shared_->engine), file_(file) {

        main_ = createVoice();
        if (!main_) throw std::runtime_error("[Audio] Failed to load audio file");
    }

    Impl(AudioListener& ctx, std::shared_ptr<const AudioBuffer> buffer)
        : shared_(ctx.pimpl_->shared), engine_(&shared_->engine), buffer_(std::move(buffer)) {

        if (!buffer_) throw std::invalid_argument("[Audio] No audio buffer");

        main_ = createVoice();
        if (!main_) throw std::runtime_error("[Audio] Failed to play from an audio buffer");
    }

    // Null if miniaudio refuses. The first one is the sound's own voice, and the
    // later ones of a file are copies of it.
    std::unique_ptr<Voice> createVoice() {

        auto voice = std::make_unique<Voice>();
        constexpr ma_uint32 flags = MA_SOUND_FLAG_NO_SPATIALIZATION;

        ma_result result;
        if (buffer_) {

            const auto& samples = buffer_->samples();
            result = ma_audio_buffer_ref_init(ma_format_f32, buffer_->channels(), samples.data(), samples.size() / buffer_->channels(), &voice->memory);
            if (result != MA_SUCCESS) return nullptr;

            // Its init leaves the rate at 0, which plays as the engine's own.
            voice->memory.sampleRate = buffer_->sampleRate();
            result = ma_sound_init_from_data_source(engine_, &voice->memory, flags, nullptr, &voice->sound);

        } else if (main_) {

            result = ma_sound_init_copy(engine_, &main_->sound, flags, nullptr, &voice->sound);

        } else {

            result = ma_sound_init_from_file(engine_, file_.string().c_str(), flags, nullptr, nullptr, &voice->sound);
        }
        if (result != MA_SUCCESS) return nullptr;

        voice->ready = true;

        return voice;
    }

    template<class Function>
    void forEachVoice(Function function) {

        function(*main_);
        for (auto& shot : shots_) function(*shot);
    }

    void playOneShot(float volume, float rate) {

        Voice* voice = nullptr;
        for (auto& shot : shots_) {
            if (!shot->sounds()) {
                voice = shot.get();
                break;
            }
        }

        if (!voice && shots_.size() < maxShots) {
            if (auto created = createVoice()) {
                ma_node_attach_output_bus(&created->sound, 0, chainHead(), 0);
                voice = shots_.emplace_back(std::move(created)).get();
            }
        }

        if (!voice) {
            if (shots_.empty()) return;
            voice = std::min_element(shots_.begin(), shots_.end(), [](const auto& a, const auto& b) { return a->number < b->number; })->get();
        }

        auto* sound = &voice->sound;
        const auto* like = &main_->sound;

        ma_sound_stop(sound);
        ma_sound_seek_to_pcm_frame(sound, 0);

        voice->number = ++started_;
        voice->volume = volume;
        ma_sound_set_volume(sound, userVolume_ * occlusionGain_ * volume);
        ma_sound_set_pitch(sound, ma_sound_get_pitch(like) * rate);

        if (ma_sound_is_spatialization_enabled(like)) {

            const auto position = ma_sound_get_position(like), direction = ma_sound_get_direction(like);
            ma_sound_set_spatialization_enabled(sound, MA_TRUE);
            ma_sound_set_position(sound, position.x, position.y, position.z);
            ma_sound_set_direction(sound, direction.x, direction.y, direction.z);
            ma_sound_set_attenuation_model(sound, ma_sound_get_attenuation_model(like));
            ma_sound_set_min_distance(sound, ma_sound_get_min_distance(like));
            ma_sound_set_max_distance(sound, ma_sound_get_max_distance(like));
            ma_sound_set_rolloff(sound, ma_sound_get_rolloff(like));
        }

        ma_sound_start(sound);
    }

    // Where the voices go in.
    ma_node* chainHead() {

        if (lpfActive_) return &lpf_;
        if (splitterActive_) return &splitter_;
        return ma_engine_get_endpoint(engine_);
    }

    // voices -> [lpf] -> [splitter] -> {endpoint, reverb}. One place for the
    // four lpf/splitter states, so splicing one never unpicks the other.
    // Spatialization lives inside the sound's own node, so panning and
    // attenuation survive the detour.
    void rebuildChain() {

        auto* endpoint = ma_engine_get_endpoint(engine_);
        auto* tail = splitterActive_ ? reinterpret_cast<ma_node*>(&splitter_) : endpoint;

        forEachVoice([&](Voice& voice) { ma_node_attach_output_bus(&voice.sound, 0, chainHead(), 0); });

        if (lpfActive_) ma_node_attach_output_bus(&lpf_, 0, tail, 0);

        if (splitterActive_) {
            ma_node_attach_output_bus(&splitter_, 0, endpoint, 0);

            if (auto* reverb = shared_->reverb.get()) {
                ma_node_attach_output_bus(&splitter_, 1, &reverb->base, 0);
            }
        }
    }

    void setReverbSend(float send) {

        if (!splitterActive_) {

            if (send <= 0.f) return;

            // The reverb bus has to exist before the splitter can be pointed at
            // it, so callers never have to order the two calls themselves.
            if (!shared_->reverbNode()) return;

            auto config = ma_splitter_node_config_init(ma_engine_get_channels(engine_));
            if (ma_splitter_node_init(ma_engine_get_node_graph(engine_), &config, nullptr, &splitter_) != MA_SUCCESS) {
                return;
            }

            splitterActive_ = true;
            rebuildChain();
        }

        ma_node_set_output_bus_volume(&splitter_, 1, (std::clamp)(send, 0.f, 1.f));
    }

    void applyVolume() {

        forEachVoice([this](Voice& voice) { ma_sound_set_volume(&voice.sound, userVolume_ * occlusionGain_ * voice.volume); });
    }

    void setOcclusion(float occlusion) {

        // The filter does most of the perceptual work; keep some transmitted
        // energy so an occluded source never goes silent.
        occlusionGain_ = 1.f - 0.7f * occlusion;
        applyVolume();

        if (!lpfActive_ && occlusion <= 0.f) return;

        const auto sampleRate = ma_engine_get_sample_rate(engine_);
        const float cutoff = occlusionCutoff(occlusion, sampleRate);

        if (!lpfActive_) {

            auto config = ma_lpf_node_config_init(ma_engine_get_channels(engine_), sampleRate, cutoff, 2);
            if (ma_lpf_node_init(ma_engine_get_node_graph(engine_), &config, nullptr, &lpf_) != MA_SUCCESS) {
                return;// gain-only fallback
            }

            lpfActive_ = true;
            lpfCutoff_ = cutoff;

            // Ahead of the splitter if there is one: the reverb should hear the
            // muffled version too.
            rebuildChain();

            return;
        }

        if (std::abs(cutoff - lpfCutoff_) > 1.f) {

            auto config = ma_lpf_config_init(ma_format_f32, ma_engine_get_channels(engine_), sampleRate, cutoff, 2);
            ma_lpf_node_reinit(&config, &lpf_);

            lpfCutoff_ = cutoff;
        }
    }

    ~Impl() {
        // ahead of the nodes they feed
        shots_.clear();
        main_.reset();
        if (splitterActive_) {
            ma_splitter_node_uninit(&splitter_, nullptr);
        }
        if (lpfActive_) {
            ma_lpf_node_uninit(&lpf_, nullptr);
        }
    }
};

Audio::Audio(AudioListener& ctx, const std::filesystem::path& file)
    : pimpl_(std::make_unique<Impl>(ctx, file)) {}

Audio::Audio(AudioListener& ctx, std::shared_ptr<const AudioBuffer> buffer)
    : pimpl_(std::make_unique<Impl>(ctx, std::move(buffer))) {}

Audio::~Audio() = default;

void Audio::setLooping(bool flag) {

    ma_sound_set_looping(&pimpl_->main_->sound, flag);
}

void Audio::stop() {

    pimpl_->forEachVoice([](Voice& voice) { ma_sound_stop(&voice.sound); });
}

void Audio::seekToStart() {

    ma_sound_seek_to_pcm_frame(&pimpl_->main_->sound, 0);
}

void Audio::togglePlay() {

    if (!isPlaying()) {
        play();
    } else {
        stop();
    }
}

void Audio::setVolume(float volume) {

    pimpl_->userVolume_ = volume;
    pimpl_->applyVolume();
}

void Audio::setReverbSend(float send) {

    pimpl_->setReverbSend((std::clamp)(send, 0.f, 1.f));
}

void Audio::setPlaybackRate(float rate) {

    ma_sound_set_pitch(&pimpl_->main_->sound, rate);
}

void Audio::play() {

    ma_sound_start(&pimpl_->main_->sound);
}

void Audio::playOneShot(float volume, float rate) {

    pimpl_->playOneShot(volume, rate);
}

bool Audio::isPlaying() const {

    if (ma_sound_is_playing(&pimpl_->main_->sound)) return true;

    return std::any_of(pimpl_->shots_.begin(), pimpl_->shots_.end(), [](const auto& shot) { return shot->sounds(); });
}

PositionalAudio::PositionalAudio(AudioListener& ctx, const std::filesystem::path& file): Audio(ctx, file) {

    ma_sound_set_spatialization_enabled(&pimpl_->main_->sound, true);
}

PositionalAudio::PositionalAudio(AudioListener& ctx, std::shared_ptr<const AudioBuffer> buffer): Audio(ctx, std::move(buffer)) {

    ma_sound_set_spatialization_enabled(&pimpl_->main_->sound, true);
}

void PositionalAudio::playOneShot(float volume, float rate) {

    // The scene may not have been drawn since this was moved.
    updateWorldMatrix(true, false);
    placeSound();

    Audio::playOneShot(volume, rate);
}

void PositionalAudio::setMinDistance(float distance) {

    ma_sound_set_min_distance(&pimpl_->main_->sound, distance);
}

void PositionalAudio::setMaxDistance(float distance) {

    ma_sound_set_max_distance(&pimpl_->main_->sound, distance);
}

void PositionalAudio::setRolloffFactor(float rolloff) {

    ma_sound_set_rolloff(&pimpl_->main_->sound, rolloff);
}

void PositionalAudio::setOcclusion(float occlusion) {

    pimpl_->setOcclusion((std::clamp)(occlusion, 0.f, 1.f));
}

void PositionalAudio::setDistanceModel(DistanceModel model) {

    ma_attenuation_model m = ma_attenuation_model_inverse;
    switch (model) {
        case DistanceModel::None: m = ma_attenuation_model_none; break;
        case DistanceModel::Inverse: m = ma_attenuation_model_inverse; break;
        case DistanceModel::Linear: m = ma_attenuation_model_linear; break;
        case DistanceModel::Exponential: m = ma_attenuation_model_exponential; break;
    }
    ma_sound_set_attenuation_model(&pimpl_->main_->sound, m);
}

void PositionalAudio::updateMatrixWorld(bool force) {
    Object3D::updateMatrixWorld(force);

    placeSound();
}

void PositionalAudio::placeSound() {

    // Into the file-local scratch, not into this object's own `scale`: writing
    // the decomposed WORLD scale back into the LOCAL one re-multiplies it by
    // the parent's every frame, so a sound attached to a scaled node shrank
    // geometrically. Nothing audible depends on it (spatialization reads the
    // translation and the direction) — it is the node that went wrong.
    matrixWorld->decompose(_pos, _quat, _scale);

    _orientation.set(0, 0, -1).applyQuaternion(_quat);

    ma_sound_set_position(&pimpl_->main_->sound, _pos.x, _pos.y, _pos.z);
    ma_sound_set_direction(&pimpl_->main_->sound, _orientation.x, _orientation.y, _orientation.z);
}

}// namespace threepp
