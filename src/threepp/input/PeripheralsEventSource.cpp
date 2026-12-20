
#include "threepp/input/PeripheralsEventSource.hpp"

#include <algorithm>

using namespace threepp;

namespace {

    // An event is delivered over a copy of the listeners, so a handler can add or
    // remove listeners as it runs. One removed before its turn must not be
    // called (it may be gone), which only the live list can say.
    template<class T>
    bool isRegistered(const std::vector<T*>& listeners, const T* listener) {

        return std::ranges::find(listeners, listener) != listeners.end();
    }

    template<class Owned>
    bool isRegistered(const std::vector<Owned>& owned, int id) {

        return std::ranges::any_of(owned, [id](const Owned& l) { return l.id == id; });
    }

}// namespace

void PeripheralsEventSource::setIOCapture(IOCapture* capture) {
    ioCapture_ = capture;
}

void PeripheralsEventSource::addInputLayer(InputLayer& layer, bool behind) {
    if (!isRegistered(layers_, &layer)) layers_.insert(behind ? layers_.begin() : layers_.end(), &layer);
}

bool PeripheralsEventSource::removeInputLayer(const InputLayer& layer) {
    return std::erase(layers_, &layer) > 0;
}

bool PeripheralsEventSource::throughLayers(const std::function<bool(InputLayer&)>& offer) {
    if (layers_.empty()) return false;
    const auto layers = layers_;//copy - IMPORTANT
    for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
        if (isRegistered(layers_, *it) && offer(**it)) return true;
    }
    return false;
}

bool PeripheralsEventSource::offerToLayers(const KeyEvent& evt, bool down) {
    if (ioCapture_ && ioCapture_->preventKeyboardEvent()) return false;
    return throughLayers([&](InputLayer& l) { return l.onKey(evt, down); });
}

void PeripheralsEventSource::addKeyListener(KeyListener& listener) {
    if (const auto find = std::ranges::find(keyListeners_, &listener); find == keyListeners_.end()) {
        keyListeners_.emplace_back(&listener);
    }
}

bool PeripheralsEventSource::removeKeyListener(const KeyListener& listener) {
    if (const auto find = std::ranges::find(keyListeners_, &listener); find != keyListeners_.end()) {
        keyListeners_.erase(find);
        return true;
    }
    return false;
}

int PeripheralsEventSource::onKeyPressed(std::function<void(KeyEvent)> callback) {
    const int id = nextListenerId_++;
    ownedKeyListeners_.push_back({id, KeyAction::PRESS, std::move(callback)});
    return id;
}

int PeripheralsEventSource::onKeyReleased(std::function<void(KeyEvent)> callback) {
    const int id = nextListenerId_++;
    ownedKeyListeners_.push_back({id, KeyAction::RELEASE, std::move(callback)});
    return id;
}

int PeripheralsEventSource::onKeyRepeat(std::function<void(KeyEvent)> callback) {
    const int id = nextListenerId_++;
    ownedKeyListeners_.push_back({id, KeyAction::REPEAT, std::move(callback)});
    return id;
}

int PeripheralsEventSource::onTextInput(std::function<void(char32_t)> callback) {
    const int id = nextListenerId_++;
    ownedTextListeners_.push_back({id, std::move(callback)});
    return id;
}

void PeripheralsEventSource::removeKeyListener(int id) {
    std::erase_if(ownedKeyListeners_, [id](const OwnedKeyListener& l) { return l.id == id; });
    std::erase_if(ownedTextListeners_, [id](const OwnedTextListener& l) { return l.id == id; });
}

bool PeripheralsEventSource::isKeyDown(Key key) const {
    if (!keysDown_.contains(key)) return false;
    return std::ranges::none_of(layers_, [](const InputLayer* layer) { return layer->wantsKeyboard(); });
}

bool PeripheralsEventSource::isKeyHeld(Key key) const {
    return keysDown_.contains(key);
}

void PeripheralsEventSource::addMouseListener(MouseListener& listener) {
    if (const auto find = std::ranges::find(mouseListeners_, &listener); find == mouseListeners_.end()) {
        mouseListeners_.emplace_back(&listener);
    }
}

bool PeripheralsEventSource::removeMouseListener(const MouseListener& listener) {
    if (const auto find = std::ranges::find(mouseListeners_, &listener); find != mouseListeners_.end()) {
        mouseListeners_.erase(find);
        return true;
    }
    return false;
}

int PeripheralsEventSource::addOwnedMouseListener(OwnedMouseListener listener) {
    listener.id = nextListenerId_++;
    ownedMouseListeners_.push_back(std::move(listener));
    return ownedMouseListeners_.back().id;
}

int PeripheralsEventSource::onMouseDown(std::function<void(int, Vector2)> callback) {
    return addOwnedMouseListener({0, MouseCallbackKind::DOWN, std::move(callback), {}});
}

int PeripheralsEventSource::onMouseUp(std::function<void(int, Vector2)> callback) {
    return addOwnedMouseListener({0, MouseCallbackKind::UP, std::move(callback), {}});
}

int PeripheralsEventSource::onMouseMove(std::function<void(Vector2)> callback) {
    return addOwnedMouseListener({0, MouseCallbackKind::MOVE, {}, std::move(callback)});
}

int PeripheralsEventSource::onMouseWheel(std::function<void(Vector2)> callback) {
    return addOwnedMouseListener({0, MouseCallbackKind::WHEEL, {}, std::move(callback)});
}

void PeripheralsEventSource::removeMouseListener(int id) {
    std::erase_if(ownedMouseListeners_, [id](const OwnedMouseListener& l) { return l.id == id; });
}

Vector2 PeripheralsEventSource::mousePosition() const {
    return mousePosition_;
}

void PeripheralsEventSource::onMousePressedEvent(int button, const Vector2& pos, MouseAction action) {
    if (ioCapture_ && ioCapture_->preventMouseEvent()) return;
    if (throughLayers([&](InputLayer& l) {
            return action == MouseAction::PRESS ? l.onMouseDown(button, pos) : l.onMouseUp(button, pos);
        })) return;

    auto listeners = mouseListeners_;//copy - IMPORTANT
    for (auto l : listeners) {
        if (!isRegistered(mouseListeners_, l)) continue;
        switch (action) {
            case MouseAction::RELEASE: {
                l->onMouseUp(button, pos);
                break;
            }
            case MouseAction::PRESS: {
                l->onMouseDown(button, pos);
                break;
            }
        }
    }

    // Owning callbacks. Copy first so a callback may add/remove listeners during
    // dispatch without invalidating iterators.
    const auto kind = action == MouseAction::PRESS ? MouseCallbackKind::DOWN : MouseCallbackKind::UP;
    auto owned = ownedMouseListeners_;
    for (const auto& l : owned) {
        if (l.kind == kind && isRegistered(ownedMouseListeners_, l.id)) l.buttonCb(button, pos);
    }
}

void PeripheralsEventSource::onMouseMoveEvent(const Vector2& pos) {
    // Track the cursor regardless of IOCapture so mousePosition() stays accurate
    // while UI has mouse focus (same reasoning as keysDown_ in onKeyEvent).
    mousePosition_ = pos;

    if (ioCapture_ && ioCapture_->preventMouseEvent()) {
        throughLayers([](InputLayer& l) { return l.onMouseLost(), false; });
        return;
    }
    if (throughLayers([&](InputLayer& l) { return l.onMouseMove(pos); })) return;

    auto listeners = mouseListeners_;//copy - IMPORTANT
    for (auto l : listeners) {
        if (!isRegistered(mouseListeners_, l)) continue;
        l->onMouseMove(pos);
    }

    // Owning callbacks; copy first, see onMousePressedEvent.
    auto owned = ownedMouseListeners_;
    for (const auto& l : owned) {
        if (l.kind == MouseCallbackKind::MOVE && isRegistered(ownedMouseListeners_, l.id)) l.vecCb(pos);
    }
}

void PeripheralsEventSource::onMouseWheelEvent(const Vector2& eventData) {
    if (ioCapture_ && ioCapture_->preventScrollEvent()) return;
    if (throughLayers([&](InputLayer& l) { return l.onMouseWheel(eventData); })) return;

    auto listeners = mouseListeners_;//copy - IMPORTANT
    for (auto l : listeners) {

        if (!isRegistered(mouseListeners_, l)) continue;
        l->onMouseWheel(eventData);
    }

    // Owning callbacks; copy first, see onMousePressedEvent.
    auto owned = ownedMouseListeners_;
    for (const auto& l : owned) {
        if (l.kind == MouseCallbackKind::WHEEL && isRegistered(ownedMouseListeners_, l.id)) l.vecCb(eventData);
    }
}

void PeripheralsEventSource::onKeyEvent(KeyEvent evt, PeripheralsEventSource::KeyAction action) {
    // Track held state regardless of IOCapture so isKeyDown() stays physically accurate
    // and never sticks (e.g. a RELEASE arriving while UI has keyboard focus).
    if (action == KeyAction::PRESS) keysDown_.insert(evt.key);
    else if (action == KeyAction::RELEASE) keysDown_.erase(evt.key);

    if (ioCapture_ && ioCapture_->preventKeyboardEvent()) return;
    if (offerToLayers(evt, action != KeyAction::RELEASE)) return;

    auto listeners = keyListeners_;//copy - IMPORTANT
    for (auto l : listeners) {
        if (!isRegistered(keyListeners_, l)) continue;
        switch (action) {
            case KeyAction::PRESS: {
                l->onKeyPressed(evt);
                break;
            }
            case KeyAction::RELEASE: {
                l->onKeyReleased(evt);
                break;
            }
            case KeyAction::REPEAT: {
                l->onKeyRepeat(evt);
                break;
            }
        }
    }

    // Owning callbacks (registered via onKeyPressed/Released/Repeat). Copy first so a
    // callback may add/remove listeners during dispatch without invalidating iterators.
    auto owned = ownedKeyListeners_;
    for (const auto& l : owned) {
        if (l.action == action && isRegistered(ownedKeyListeners_, l.id)) l.cb(evt);
    }
}

void PeripheralsEventSource::onTextEvent(char32_t character) {
    if (ioCapture_ && ioCapture_->preventKeyboardEvent()) return;
    if (throughLayers([&](InputLayer& l) { return l.onText(character); })) return;

    // Owning callbacks; copy first, see onMousePressedEvent.
    auto owned = ownedTextListeners_;
    for (const auto& l : owned) {
        if (isRegistered(ownedTextListeners_, l.id)) l.cb(character);
    }
}

void PeripheralsEventSource::onDrop(std::function<void(std::vector<std::string>)> paths) {
    dropListener_ = std::move(paths);
}

void PeripheralsEventSource::onDropEvent(std::vector<std::string> paths) {
    if (dropListener_ && !paths.empty()) {
        dropListener_(std::move(paths));
    }
}
