
// An event is delivered over a snapshot of the listeners, so a handler can add or
// remove listeners while it runs. A listener removed by an earlier handler of the
// same event must not be called for it, as with EventDispatcher.

#include <catch2/catch_test_macros.hpp>

#include "threepp/input/PeripheralsEventSource.hpp"

#include <memory>

using namespace threepp;

namespace {

    class FakeEventSource: public PeripheralsEventSource {

    public:
        [[nodiscard]] WindowSize size() const override {

            return {64, 64};
        }

        void press(int button, const Vector2& pos) {

            onMousePressedEvent(button, pos, MouseAction::PRESS);
        }

        void release(int button, const Vector2& pos) {

            onMousePressedEvent(button, pos, MouseAction::RELEASE);
        }

        void move(const Vector2& pos) {

            onMouseMoveEvent(pos);
        }

        void wheel(const Vector2& delta) {

            onMouseWheelEvent(delta);
        }

        void key(Key key) {

            onKeyEvent(KeyEvent{key, 0, 0}, KeyAction::PRESS);
        }
    };

    struct CountingMouseListener: MouseListener {

        int& calls;

        explicit CountingMouseListener(int& calls): calls(calls) {}

        void onMouseDown(int, const Vector2&) override { ++calls; }
        void onMouseUp(int, const Vector2&) override { ++calls; }
        void onMouseMove(const Vector2&) override { ++calls; }
        void onMouseWheel(const Vector2&) override { ++calls; }
    };

    // Whatever event reaches it, it takes `victim` off the source (and, if given,
    // destroys it).
    struct MouseRemover: MouseListener {

        PeripheralsEventSource& source;
        MouseListener& victim;
        std::unique_ptr<MouseListener>* owner;
        int calls = 0;

        MouseRemover(PeripheralsEventSource& source, MouseListener& victim, std::unique_ptr<MouseListener>* owner = nullptr)
            : source(source), victim(victim), owner(owner) {}

        void act() {

            ++calls;
            source.removeMouseListener(victim);
            if (owner) owner->reset();
        }

        void onMouseDown(int, const Vector2&) override { act(); }
        void onMouseUp(int, const Vector2&) override { act(); }
        void onMouseMove(const Vector2&) override { act(); }
        void onMouseWheel(const Vector2&) override { act(); }
    };

    struct KeyRemover: KeyListener {

        PeripheralsEventSource& source;
        KeyListener& victim;
        std::unique_ptr<KeyListener>* owner;
        int calls = 0;

        KeyRemover(PeripheralsEventSource& source, KeyListener& victim, std::unique_ptr<KeyListener>* owner = nullptr)
            : source(source), victim(victim), owner(owner) {}

        void onKeyPressed(KeyEvent) override {

            ++calls;
            source.removeKeyListener(victim);
            if (owner) owner->reset();
        }
    };

    struct CountingKeyListener: KeyListener {

        int& calls;

        explicit CountingKeyListener(int& calls): calls(calls) {}

        void onKeyPressed(KeyEvent) override { ++calls; }
    };

}// namespace

TEST_CASE("a mouse listener removed during dispatch is not called for that event") {

    FakeEventSource source;

    int victimCalls = 0;
    CountingMouseListener victim(victimCalls);
    MouseRemover remover(source, victim);

    source.addMouseListener(remover);
    source.addMouseListener(victim);

    SECTION("a move") { source.move({1, 2}); }
    SECTION("a press") { source.press(0, {1, 2}); }
    SECTION("a release") { source.release(0, {1, 2}); }
    SECTION("a wheel") { source.wheel({0, 1}); }

    CHECK(remover.calls == 1);
    CHECK(victimCalls == 0);
}

TEST_CASE("a key listener removed during dispatch is not called for that event") {

    FakeEventSource source;

    int victimCalls = 0;
    CountingKeyListener victim(victimCalls);
    KeyRemover remover(source, victim);

    source.addKeyListener(remover);
    source.addKeyListener(victim);

    source.key(Key::A);

    CHECK(remover.calls == 1);
    CHECK(victimCalls == 0);
}

TEST_CASE("an owned mouse callback removed during dispatch is not called for that event") {

    FakeEventSource source;

    int victimCalls = 0;
    int victimId = 0;

    source.onMouseMove([&](Vector2) { source.removeMouseListener(victimId); });
    victimId = source.onMouseMove([&](Vector2) { ++victimCalls; });

    source.move({1, 2});

    CHECK(victimCalls == 0);

    // and it stays gone
    source.move({3, 4});
    CHECK(victimCalls == 0);
}

TEST_CASE("an owned key callback removed during dispatch is not called for that event") {

    FakeEventSource source;

    int victimCalls = 0;
    int victimId = 0;

    source.onKeyPressed([&](KeyEvent) { source.removeKeyListener(victimId); });
    victimId = source.onKeyPressed([&](KeyEvent) { ++victimCalls; });

    source.key(Key::A);

    CHECK(victimCalls == 0);
}

TEST_CASE("a listener added during dispatch hears the next event and not this one") {

    FakeEventSource source;

    int lateCalls = 0;
    CountingMouseListener late(lateCalls);

    bool added = false;
    MouseMoveListener adder([&](const Vector2&) {
        if (!added) {
            added = true;
            source.addMouseListener(late);
        }
    });
    source.addMouseListener(adder);

    source.move({1, 2});
    CHECK(lateCalls == 0);

    source.move({3, 4});
    CHECK(lateCalls == 1);
}

TEST_CASE("a mouse listener destroyed during dispatch is not called afterwards") {

    FakeEventSource source;

    int victimCalls = 0;
    std::unique_ptr<MouseListener> victim = std::make_unique<CountingMouseListener>(victimCalls);
    MouseRemover remover(source, *victim, &victim);

    source.addMouseListener(remover);
    source.addMouseListener(*victim);

    // the remover takes the victim off the source and frees it before its turn
    source.move({1, 2});

    CHECK(remover.calls == 1);
    CHECK(victimCalls == 0);
    CHECK(victim == nullptr);
}

TEST_CASE("a key listener destroyed during dispatch is not called afterwards") {

    FakeEventSource source;

    int victimCalls = 0;
    std::unique_ptr<KeyListener> victim = std::make_unique<CountingKeyListener>(victimCalls);
    KeyRemover remover(source, *victim, &victim);

    source.addKeyListener(remover);
    source.addKeyListener(*victim);

    source.key(Key::A);

    CHECK(remover.calls == 1);
    CHECK(victimCalls == 0);
    CHECK(victim == nullptr);
}
