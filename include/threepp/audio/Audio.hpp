
#ifndef THREEPP_AUDIO_HPP
#define THREEPP_AUDIO_HPP

#include "threepp/core/Object3D.hpp"

#include <filesystem>
#include <memory>
#include <vector>


namespace threepp {

    // The Audio API is highly experimental
    class AudioListener: public Object3D {

    public:
        // Where what it hears goes.
        enum class Output {
            Device,// the sound card; the constructor throws std::runtime_error without one
            None   // nowhere, for a run nobody listens to; advance() is then the only clock
        };

        explicit AudioListener(Output output = Output::Device);

        [[nodiscard]] float getMasterVolume() const;

        void setMasterVolume(float volume);

        // Retunes the shared reverb bus every source sends to. `rt60` is the
        // decay time in seconds, `wet` the bus output gain [0,1]. The bus is
        // created on first use — see AcousticsSystem in
        // threepp/audio/Acoustics.hpp for a probe that drives both.
        void setReverb(float rt60, float wet);

        // Holds every sound where it is, echoes too, until resume().
        void suspend();
        void resume();

        // With Output::None, plays everything on by `seconds`. A sound card does that
        // by itself, and this does nothing.
        void advance(float seconds);

        void updateMatrixWorld(bool force) override;

        ~AudioListener() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;

        friend class Audio;
    };

    // Sound held in memory: samples in [-1, 1], interleaved where there is more
    // than one channel. It never changes once made, so any number of Audio can
    // play the same one, and they keep it alive.
    class AudioBuffer {

    public:
        [[nodiscard]] const std::vector<float>& samples() const { return samples_; }
        [[nodiscard]] unsigned int sampleRate() const { return sampleRate_; }
        [[nodiscard]] unsigned int channels() const { return channels_; }

        // in seconds
        [[nodiscard]] float duration() const;

        // Throws std::invalid_argument for no samples, for a rate or a channel
        // count of 0, and for a last frame that is not whole.
        static std::shared_ptr<AudioBuffer> create(std::vector<float> samples, unsigned int sampleRate = 44100, unsigned int channels = 1);

        // The samples of a sound file (wav, mp3, flac), at the file's own rate
        // and channels: to trim the silence a recording begins with, to mix or
        // to filter it before it is played. Samples can exceed [-1, 1] where an
        // mp3 was made from a recording at full level. Throws
        // std::runtime_error if the file cannot be read.
        static std::shared_ptr<AudioBuffer> load(const std::filesystem::path& file);

        // The same from a data: URI ("data:audio/wav;base64,..."), for a sound
        // that travels inside a document.
        static std::shared_ptr<AudioBuffer> loadDataUri(const std::string& uri);

    private:
        std::vector<float> samples_;
        unsigned int sampleRate_;
        unsigned int channels_;

        AudioBuffer(std::vector<float> samples, unsigned int sampleRate, unsigned int channels);
    };

    class Audio {

    public:
        Audio(AudioListener& ctx, const std::filesystem::path& file);

        Audio(AudioListener& ctx, std::shared_ptr<const AudioBuffer> buffer);

        Audio(Audio&&) = delete;
        Audio& operator=(Audio&&) = delete;
        Audio(const Audio&) = delete;
        Audio& operator=(const Audio&) = delete;

        // Whether any of it is heard, one-shots included.
        [[nodiscard]] bool isPlaying() const;

        void play();

        // Plays the sound once, from the start, over whatever of it already
        // sounds: a shot that does not cut off the tail of the last one. Volume
        // and rate are factors on those set below. It never loops, and setVolume()
        // and stop() reach it. Sixteen can sound at a time; one more takes the
        // place of the oldest.
        virtual void playOneShot(float volume = 1.f, float rate = 1.f);

        void setVolume(float volume);

        // How much of this sound is copied onto the listener's reverb bus
        // [0,1]. The dry signal keeps its own path to the endpoint, so this is
        // a send, not a mix. Occluded sounds send their muffled selves.
        void setReverbSend(float send);

        // Playback rate / pitch multiplier (1 = as recorded). Applies from the
        // next audio period, a few ms, whether or not the sound is playing:
        // ramp it while a loop plays to bend its pitch (an engine note), or
        // re-roll it per trigger so short one-shots (footsteps, impacts) do
        // not sound machine-gunned. A rate <= 0 is ignored.
        void setPlaybackRate(float rate);

        void togglePlay();

        // Stops the one-shots too.
        void stop();

        // Rewind the playback cursor to the start. stop()/play() only
        // pause/resume (miniaudio semantics), so call this before play() to
        // re-trigger a one-shot sound from the beginning (e.g. rapid fire).
        void seekToStart();

        void setLooping(bool flag);

        virtual ~Audio();

    protected:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

    class PositionalAudio: public Audio, public Object3D {

    public:
        // Distance-attenuation curve, mirroring three.js PositionalAudio /
        // the Web Audio PannerNode distance models.
        enum class DistanceModel {
            None,       // no attenuation (constant volume)
            Inverse,    // gain = min / (min + rolloff * (d - min))   [default]
            Linear,     // gain = 1 - rolloff * (d - min) / (max - min)
            Exponential // gain = (d / min) ^ -rolloff
        };

        PositionalAudio(AudioListener& ctx, const std::filesystem::path& file);

        PositionalAudio(AudioListener& ctx, std::shared_ptr<const AudioBuffer> buffer);

        // Heard from where this object is now, and from there until it has rung
        // out: the object can move on, and start another one elsewhere.
        void playOneShot(float volume = 1.f, float rate = 1.f) override;

        // World-space distance within which the sound plays at full volume.
        void setMinDistance(float distance);
        // Distance at which attenuation stops increasing (matters for the Linear model).
        void setMaxDistance(float distance);
        // How quickly volume falls off with distance (higher = steeper).
        void setRolloffFactor(float rolloff);
        // Selects the attenuation curve above.
        void setDistanceModel(DistanceModel model);

        // 0 = unobstructed, 1 = fully occluded. Drives a low-pass filter and a
        // gain dip on this sound. Call at most once per frame with a smoothed
        // value — see AcousticsSystem in threepp/audio/Acoustics.hpp.
        void setOcclusion(float occlusion);

        void updateMatrixWorld(bool force) override;

    private:
        void placeSound();
    };

}// namespace threepp


#endif//THREEPP_AUDIO_HPP
