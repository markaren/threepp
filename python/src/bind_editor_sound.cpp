// threepp.editor, sound half: sound_from_object(obj) hands a script the sound that
// is authored on that object, while the play session plays it.
//
// The handle keeps nothing but the object's uuid and asks the session that is
// playing, each time, so one kept beyond Stop reaches nothing that has been freed:
// it raises, as the body and sensor handles do.
//
// Without a sound there is nothing to hand over, and the answer is None: an object
// that carries none, a file that did not load, a machine without an audio device,
// a build without audio. A script that makes a noise has to run there too.

#include "bindings.hpp"

#include "threepp/core/Object3D.hpp"

#ifdef THREEPP_WITH_AUDIO
#include "threepp/extras/editor/AudioPlaySession.hpp"
#endif

#include <stdexcept>
#include <string>
#include <utility>

using namespace threepp;

namespace {

    namespace py = pybind11;

#ifdef THREEPP_WITH_AUDIO
    using Session = editor::AudioPlaySession;

    class SoundHandle {

    public:
        SoundHandle(std::string uuid, std::string name): uuid_(std::move(uuid)), name_(std::move(name)) {}

        [[nodiscard]] bool valid() const { return Session::active() && Session::active()->hasSound(uuid_); }

        [[nodiscard]] bool playing() const { return session().isPlaying(uuid_); }
        void play() const { session().play(uuid_); }
        void playOneShot(float volume, float rate) const { session().playOneShot(uuid_, volume, rate); }
        void stop() const { session().halt(uuid_); }
        [[nodiscard]] float volume() const { return session().volumeOf(uuid_); }
        void setVolume(float v) const { session().setVolume(uuid_, v); }
        [[nodiscard]] float rate() const { return session().rateOf(uuid_); }
        void setRate(float r) const { session().setRate(uuid_, r); }

        [[nodiscard]] std::string repr() const {

            if (!valid()) return "<Sound (session stopped)>";
            return "<Sound '" + name_ + "'" + (playing() ? " playing>" : ">");
        }

    private:
        std::string uuid_, name_;

        [[nodiscard]] Session& session() const {

            if (!valid()) {
                throw std::runtime_error("this sound belongs to a play session that has stopped - "
                                         "ask for it again after Play starts");
            }
            return *Session::active();
        }
    };
#endif

}// namespace

namespace threepp_py {

    void init_editor_sound(py::module_& m) {

        // The submodule init_editor made; see bind_editor_authoring.cpp.
        auto sub = m.def_submodule("editor");

#ifdef THREEPP_WITH_AUDIO
        py::class_<SoundHandle>(sub, "Sound", "The sound authored on an object, while it is played. From sound_from_object().")
                .def_property_readonly("valid", &SoundHandle::valid, "False once the play session that made it has stopped.")
                .def_property_readonly("playing", &SoundHandle::playing)
                .def("play", &SoundHandle::play, "From the start.")
                .def("play_one_shot", &SoundHandle::playOneShot, py::arg("volume") = 1.f, py::arg("rate") = 1.f,
                     "Plays it once over whatever of it is still sounding, at a volume and rate of its own.")
                .def("stop", &SoundHandle::stop)
                .def_property("volume", &SoundHandle::volume, &SoundHandle::setVolume,
                              "In place of the authored volume. The falloff with distance stays.")
                .def_property("rate", &SoundHandle::rate, &SoundHandle::setRate,
                              "How fast it is played, and so its pitch: 2 is an octave up.")
                .def("__repr__", &SoundHandle::repr);
#endif

        sub.def(
                "sound_from_object", [](const py::handle& h) -> py::object {
#ifdef THREEPP_WITH_AUDIO
                    const auto object = as_object3d_or_null(h);
                    if (object && Session::active() && Session::active()->hasSound(object->uuid)) {
                        return py::cast(SoundHandle(object->uuid, object->name));
                    }
#else
                    (void) h;
#endif
                    return py::none();
                },
                py::arg("object"),
                "The sound authored on exactly this object, or None: outside Play, where it carries "
                "none, and where there is nothing to hear it with.");
    }

}// namespace threepp_py
