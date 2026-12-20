
#ifndef THREEPP_INPUTLAYER_HPP
#define THREEPP_INPUTLAYER_HPP

#include "threepp/input/KeyListener.hpp"
#include "threepp/math/Vector2.hpp"

namespace threepp {

    // Stands between an event source and its listeners, as an interface drawn
    // over the scene does: it sees every event first, and keeps the ones that
    // are its own by returning true. See PeripheralsEventSource::addInputLayer.
    struct InputLayer {

        virtual bool onMouseDown(int /*button*/, const Vector2& /*pos*/) { return false; }
        virtual bool onMouseUp(int /*button*/, const Vector2& /*pos*/) { return false; }
        virtual bool onMouseMove(const Vector2& /*pos*/) { return false; }
        virtual bool onMouseWheel(const Vector2& /*delta*/) { return false; }
        // The pointer is another's now (an IOCapture took the move).
        virtual void onMouseLost() {}

        // `down` is true for a press and for its repeats.
        virtual bool onKey(const KeyEvent& /*event*/, bool /*down*/) { return false; }
        // A character typed, after the keyboard layout and any dead keys.
        virtual bool onText(char32_t /*character*/) { return false; }
        // True while the keys are its own, as when a field in it is being typed in: the
        // event source's isKeyDown() says no key is down then.
        [[nodiscard]] virtual bool wantsKeyboard() const { return false; }

        virtual ~InputLayer() = default;
    };

}// namespace threepp

#endif//THREEPP_INPUTLAYER_HPP
