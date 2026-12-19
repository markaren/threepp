// Plays each object's authored sound during a play session.
//
// Every object carrying a SoundConfig and a file gets one miniaudio sound: a
// PositionalAudio parented to the authored node (so its world matrix, and
// therefore the spatialization, follows whatever moves it) or a plain Audio
// when the config asked for ambience. Autoplay ones start immediately.
//
// FAILURE IS NORMAL HERE, and never fatal. A machine with no audio device
// cannot construct an AudioListener at all — ma_engine_init throws — and a
// missing or undecodable file throws per sound. Both are caught, logged, and
// skipped: a scene whose sound file moved must still play, exactly as a soft
// body that cannot cook still leaves the rigid bodies simulating.
//
// Meshes flagged with an AcousticSurfaceConfig turn the session's positional
// sounds into RAY-TRACED ones: an AcousticScene over the flagged geometry and
// an AcousticsSystem over this session's listener and sounds, occluding through
// walls and probing the room for reverb every tick. Both halves have to be
// authored — flagged geometry and a positional sound — or nothing is built.
//
// Compiled only into builds configured with -DTHREEPP_WITH_AUDIO=ON, which is
// also the macro (PUBLIC on the threepp target, so every consumer compiles the
// same one) the editor gates its own audio code on.

#ifndef THREEPP_EDITOR_AUDIOPLAYSESSION_HPP
#define THREEPP_EDITOR_AUDIOPLAYSESSION_HPP

#include "threepp/extras/editor/PlaySession.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace threepp {

    class AcousticScene;
    class AcousticsSystem;
    class Audio;
    class AudioListener;
    class Object3D;
    class PositionalAudio;

}// namespace threepp

namespace threepp::editor {

    class AudioPlaySession: public PlaySession {

    public:
        // Out of line: the audio types are forward-declared here, and the
        // implicit members would need them complete in every including TU.
        AudioPlaySession();
        ~AudioPlaySession() override;

        [[nodiscard]] std::string name() const override { return "Audio"; }

        // Anything worth telling the user about a sound that could not be
        // loaded, or about the device that could not be opened, is a record
        // in editor.audio (EditorLog.hpp); this callback also receives each
        // one, after it is written.
        void setLogger(std::function<void(const std::string&)> logger);

        // Where a RELATIVE userData["soundFile"] resolves from; the editor
        // passes the open document's directory. Absolute paths ignore it.
        void setResourcePath(std::filesystem::path directory);

        // The node whose world pose the listener rides — the play camera.
        // Borrowed, and only read during update(); null simply leaves the
        // listener at the origin, which is what a headless run wants.
        void setListenerHost(Object3D* host);

        // Off, for a run nobody listens to: the sounds are loaded and played all the
        // same, by the time update() is given, and nothing reaches the sound card.
        // From the next start() on.
        void setAudible(bool audible);

        void start(Scene& scene) override;
        void update(float dt) override;
        void pause() override;
        void resume() override;
        void stop() override;

        // --- readouts ---------------------------------------------------
        // Whether the audio device came up. False after a start() on a machine
        // with no output device, in which case the session is a no-op.
        [[nodiscard]] bool listenerReady() const;
        // Sounds this session actually built (files that failed are not here).
        [[nodiscard]] std::size_t soundCount() const;
        // Whether the sound authored on `uuid` is playing right now.
        [[nodiscard]] bool isPlaying(const std::string& uuid) const;

        // --- for a script ---------------------------------------------------
        // The session that is playing, or nullptr; set by start(), cleared by
        // stop(), as PhysicsPlaySession's.
        [[nodiscard]] static AudioPlaySession* active() { return active_; }
        // Whether `uuid` carries a sound this session built. The calls below are
        // about that one and do nothing for any other.
        [[nodiscard]] bool hasSound(const std::string& uuid) const;
        void play(const std::string& uuid);
        // A further playing of it, over those that are still sounding.
        void playOneShot(const std::string& uuid, float volume = 1.f, float rate = 1.f);
        void halt(const std::string& uuid);
        // In place of the authored volume. The falloff with distance stays.
        void setVolume(const std::string& uuid, float volume);
        [[nodiscard]] float volumeOf(const std::string& uuid) const;
        // Speed and pitch: 2 is an octave up.
        void setRate(const std::string& uuid, float rate);
        [[nodiscard]] float rateOf(const std::string& uuid) const;

        // --- acoustics ----------------------------------------------------
        // Whether the ray-traced acoustics runtime came up. It needs BOTH
        // halves: at least one mesh carrying an enabled AcousticSurfaceConfig
        // and at least one positional sound to occlude. A scene missing either
        // plays exactly as it did before acoustics existed.
        [[nodiscard]] bool acousticsActive() const;
        // Meshes registered as acoustic surfaces.
        [[nodiscard]] std::size_t acousticSurfaceCount() const;
        // Smoothed occlusion [0,1] on the sound authored on `uuid` — 0 when
        // acoustics are not running, which is also what "unobstructed" reads as.
        [[nodiscard]] float occlusionOf(const std::string& uuid) const;

        // The audibility bound update() enforces on every positional sound:
        // 1 inside max distance minus a short ease-out band, 0 at and past
        // max. miniaudio itself only CLAMPS its falloff at max — without this
        // an Inverse sound stays audible everywhere at its max-distance level.
        // Static and pure so the selftest can pin the curve.
        [[nodiscard]] static float distanceGate(float distance, float maxDistance);

    private:
        struct Entry {
            std::string uuid;
            // Borrowed; the editor does not touch the graph while playing, and
            // stop() runs before the scene is restored.
            Object3D* node = nullptr;
            std::unique_ptr<Audio> sound;
            // The same object as `sound` when the sound is spatialized — kept
            // as the Object3D half, which is what was addRef'd to `node`.
            PositionalAudio* spatial = nullptr;
            // Authored volume and range, re-applied by update()'s distance
            // gate — the gate multiplies the volume, so the authored value has
            // to live outside the ma_sound it keeps overwriting.
            float volume = 1;
            float rate = 1;
            float maxDistance = 10000;
        };

        [[nodiscard]] Entry* entryOf(const std::string& uuid);
        [[nodiscard]] const Entry* entryOf(const std::string& uuid) const;

        static inline AudioPlaySession* active_ = nullptr;

        void log(const std::string& message) const;
        void logWarn(const std::string& message) const;
        void logError(const std::string& message) const;

        // DECLARED FIRST so it is DESTROYED LAST. An ma_sound holds a pointer
        // into the ma_engine it was initialised from, and uninitialising the
        // engine first is a use-after-free — so the listener outlives every
        // sound by construction, not by remembering to clear in order.
        std::unique_ptr<AudioListener> listener_;
        std::vector<Entry> entries_;

        // Declared AFTER the two above so they are destroyed BEFORE them: the
        // system borrows the listener and every sound it drives, and the scene
        // borrows meshes out of the played graph. The system borrows the scene,
        // hence this order between the pair.
        std::unique_ptr<AcousticScene> acousticScene_;
        std::unique_ptr<AcousticsSystem> acoustics_;
        std::size_t surfaceCount_ = 0;

        Object3D* listenerHost_ = nullptr;
        bool audible_ = true;
        std::filesystem::path resourcePath_;
        std::function<void(const std::string&)> logger_;
    };

}// namespace threepp::editor

#endif//THREEPP_EDITOR_AUDIOPLAYSESSION_HPP
