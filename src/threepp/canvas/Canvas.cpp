
#include "threepp/canvas/Canvas.hpp"
#include "threepp/canvas/Monitor.hpp"

#include "threepp/favicon.hpp"
#include "threepp/loaders/ImageLoader.hpp"
#include "threepp/utils/StringUtils.hpp"

#ifndef __EMSCRIPTEN__
#include "threepp/utils/LoadGlad.hpp"
#define GLFW_INCLUDE_NONE
#else
#include <emscripten.h>
#endif

#include <GLFW/glfw3.h>

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "threepp/utils/Log.hpp"

// stb_image_write - implementation is compiled in utils/StbImageWrite.cpp.
#include "stb_image_write.h"
using namespace threepp;

#ifdef __EMSCRIPTEN__
EM_JS_DEPS(threepp_canvas_clipboard, "$UTF8ToString");

// GLFW's clipboard does nothing in a browser. This is the old way to copy, which
// answers at once whether it did; navigator.clipboard only promises to, and is
// missing on a page that is not served over https.
EM_JS(int, threepp_copy_text, (const char* text), {
    const before = document.activeElement;
    const area = document.createElement("textarea");
    area.value = UTF8ToString(text);
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    let done = false;
    try {
        done = document.execCommand("copy");
    } catch (e) {
    }
    area.remove();
    if (before) before.focus({preventScroll: true});
    return done ? 1 : 0;
});
#endif

namespace {
    constinit log::Category kLog{"core.canvas"};
}

namespace {

#ifdef __EMSCRIPTEN__
    struct FunctionWrapper {
        std::function<void()> loopFunction;
        std::function<void()> frameEndCallback;

        FunctionWrapper(std::function<void()> loopFunction, std::function<void()> frameEndCallback)
            : loopFunction(std::move(loopFunction)), frameEndCallback(std::move(frameEndCallback)) {}

        void loop() {
            loopFunction();
            if (frameEndCallback) {
                frameEndCallback();
            }
        }
    };

    EMSCRIPTEN_KEEPALIVE
    void emscriptenLoop(void* arg) {
        static_cast<FunctionWrapper*>(arg)->loop();
    }

#else
    void setWindowIcon(GLFWwindow* window, std::optional<std::filesystem::path> customIcon) {

#ifdef __APPLE__
        return;// operation is not supported on macOS
#endif

        ImageLoader imageLoader;
        std::optional<Image> favicon;
        if (customIcon) {
            favicon = imageLoader.load(*customIcon, 4, false);
        } else {
            favicon = imageLoader.load(faviconSource(), 4, false);
        }
        if (favicon) {
            GLFWimage images[1];
            images[0] = {static_cast<int>(favicon->width()),
                         static_cast<int>(favicon->height()),
                         favicon->data().data()};
            glfwSetWindowIcon(window, 1, images);
        }
    }
#endif

    Key glfwKeyCodeToKey(int keyCode) {

        // clang-format off
        switch (keyCode) {
            case GLFW_KEY_0: return Key::NUM_0;
            case GLFW_KEY_1: return Key::NUM_1;
            case GLFW_KEY_2: return Key::NUM_2;
            case GLFW_KEY_3: return Key::NUM_3;
            case GLFW_KEY_4: return Key::NUM_4;
            case GLFW_KEY_5: return Key::NUM_5;
            case GLFW_KEY_6: return Key::NUM_6;
            case GLFW_KEY_7: return Key::NUM_7;
            case GLFW_KEY_8: return Key::NUM_8;
            case GLFW_KEY_9: return Key::NUM_9;

            case GLFW_KEY_F1: return Key::F1;
            case GLFW_KEY_F2: return Key::F2;
            case GLFW_KEY_F3: return Key::F3;
            case GLFW_KEY_F4: return Key::F4;
            case GLFW_KEY_F5: return Key::F5;
            case GLFW_KEY_F6: return Key::F6;
            case GLFW_KEY_F7: return Key::F7;
            case GLFW_KEY_F8: return Key::F8;
            case GLFW_KEY_F9: return Key::F9;
            case GLFW_KEY_F10: return Key::F10;
            case GLFW_KEY_F11: return Key::F11;
            case GLFW_KEY_F12: return Key::F12;
            case GLFW_KEY_F13: return Key::F13;
            case GLFW_KEY_F14: return Key::F14;
            case GLFW_KEY_F15: return Key::F15;
            case GLFW_KEY_F16: return Key::F16;
            case GLFW_KEY_F17: return Key::F17;
            case GLFW_KEY_F18: return Key::F18;
            case GLFW_KEY_F19: return Key::F19;
            case GLFW_KEY_F20: return Key::F20;
            case GLFW_KEY_F21: return Key::F21;
            case GLFW_KEY_F22: return Key::F22;
            case GLFW_KEY_F23: return Key::F23;
            case GLFW_KEY_F24: return Key::F24;
            case GLFW_KEY_F25: return Key::F25;

            case GLFW_KEY_A: return Key::A;
            case GLFW_KEY_B: return Key::B;
            case GLFW_KEY_C: return Key::C;
            case GLFW_KEY_D: return Key::D;
            case GLFW_KEY_E: return Key::E;
            case GLFW_KEY_F: return Key::F;
            case GLFW_KEY_G: return Key::G;
            case GLFW_KEY_H: return Key::H;
            case GLFW_KEY_I: return Key::I;
            case GLFW_KEY_J: return Key::J;
            case GLFW_KEY_K: return Key::K;
            case GLFW_KEY_L: return Key::L;
            case GLFW_KEY_M: return Key::M;
            case GLFW_KEY_N: return Key::N;
            case GLFW_KEY_O: return Key::O;
            case GLFW_KEY_P: return Key::P;
            case GLFW_KEY_Q: return Key::Q;
            case GLFW_KEY_R: return Key::R;
            case GLFW_KEY_S: return Key::S;
            case GLFW_KEY_T: return Key::T;
            case GLFW_KEY_U: return Key::U;
            case GLFW_KEY_V: return Key::V;
            case GLFW_KEY_W: return Key::W;
            case GLFW_KEY_X: return Key::X;
            case GLFW_KEY_Y: return Key::Y;
            case GLFW_KEY_Z: return Key::Z;

            case GLFW_KEY_UP: return Key::UP;
            case GLFW_KEY_DOWN: return Key::DOWN;
            case GLFW_KEY_LEFT: return Key::LEFT;
            case GLFW_KEY_RIGHT: return Key::RIGHT;

            case GLFW_KEY_SPACE: return Key::SPACE;
            case GLFW_KEY_COMMA: return Key::COMMA;
            case GLFW_KEY_MINUS: return Key::MINUS;
            case GLFW_KEY_PERIOD: return Key::PERIOD;
            case GLFW_KEY_SLASH: return Key::SLASH;
            case GLFW_KEY_APOSTROPHE: return Key::APOSTROPHE;
            case GLFW_KEY_SEMICOLON: return Key::SEMICOLON;
            case GLFW_KEY_EQUAL: return Key::EQUAL;
            case GLFW_KEY_LEFT_BRACKET: return Key::LEFT_BRACKET;
            case GLFW_KEY_BACKSLASH: return Key::BACKSLASH;
            case GLFW_KEY_RIGHT_BRACKET: return Key::RIGHT_BRACKET;
            case GLFW_KEY_GRAVE_ACCENT: return Key::GRAVE_ACCENT;

            case GLFW_KEY_ESCAPE: return Key::ESCAPE;
            case GLFW_KEY_ENTER: return Key::ENTER;
            case GLFW_KEY_KP_ENTER: return Key::ENTER;   // Key has no KP_ENTER: both Enters are ENTER
            case GLFW_KEY_TAB: return Key::TAB;
            case GLFW_KEY_BACKSPACE: return Key::BACKSPACE;
            case GLFW_KEY_INSERT: return Key::INSERT;
            case GLFW_KEY_DELETE: return Key::DEL;
            case GLFW_KEY_PAGE_UP: return Key::PAGE_UP;
            case GLFW_KEY_PAGE_DOWN: return Key::PAGE_DOWN;
            case GLFW_KEY_HOME: return Key::HOME;
            case GLFW_KEY_END: return Key::END;
            case GLFW_KEY_CAPS_LOCK: return Key::CAPS_LOCK;
            case GLFW_KEY_SCROLL_LOCK: return Key::SCROLL_LOCK;
            case GLFW_KEY_NUM_LOCK: return Key::NUM_LOCK;
            case GLFW_KEY_PRINT_SCREEN: return Key::PRINT_SCREEN;
            case GLFW_KEY_PAUSE: return Key::PAUSE;

            case GLFW_KEY_KP_0: return Key::KP_0;
            case GLFW_KEY_KP_1: return Key::KP_1;
            case GLFW_KEY_KP_2: return Key::KP_2;
            case GLFW_KEY_KP_3: return Key::KP_3;
            case GLFW_KEY_KP_4: return Key::KP_4;
            case GLFW_KEY_KP_5: return Key::KP_5;
            case GLFW_KEY_KP_6: return Key::KP_6;
            case GLFW_KEY_KP_7: return Key::KP_7;
            case GLFW_KEY_KP_8: return Key::KP_8;
            case GLFW_KEY_KP_9: return Key::KP_9;

            // Key has one of each modifier: the right-hand keys report as the left
            case GLFW_KEY_LEFT_SHIFT: return Key::LEFT_SHIFT;
            case GLFW_KEY_RIGHT_SHIFT: return Key::LEFT_SHIFT;
            case GLFW_KEY_LEFT_CONTROL: return Key::LEFT_CONTROL;
            case GLFW_KEY_RIGHT_CONTROL: return Key::LEFT_CONTROL;
            case GLFW_KEY_LEFT_ALT: return Key::LEFT_ALT;
            case GLFW_KEY_RIGHT_ALT: return Key::LEFT_ALT;

            default: return Key::UNKNOWN;

        }
        // clang-format on
    }
    void error_callback(int /*error*/, const char* description) {
        THREEPP_LOG(kLog, Error) << "GLFW: " << description;
    }

    static int& glfwRefCount() {
        static int count = 0;
        return count;
    }

    // How many times this process has initialised GLFW. A new generation means
    // glfwTerminate() ran in between, and with it the GL module GLFW had
    // loaded was closed: whatever GLAD resolved against it is stale.
    static int& glfwGeneration() {
        static int generation = 0;
        return generation;
    }

    // GLFW opens the GL client library itself (libGLX.so.0 or libGL.so.1 for
    // a GLX context, libEGL.so.1 for EGL) and closes it again in
    // glfwTerminate(). Closing it unloads the whole GL stack behind it - glvnd,
    // the vendor library, the driver - and a second Canvas in the same process
    // loads all of it again. Not every stack comes back from that: the
    // python-bindings CI job (Ubuntu 22.04, llvmpipe under Xvfb) segfaulted
    // constructing the second canvas's GLRenderer once the first canvas's
    // death terminated GLFW in between. Hold the client libraries open once,
    // for the life of the process, so GLFW's close only drops its own
    // reference and the stack stays mapped. Missing libraries are simply
    // skipped.
    //
    // Called for a window that gets a GL context, and only for that. A Vulkan
    // canvas has no use for these libraries, and opening them is not neutral
    // there. NVIDIA's Vulkan ICD (libGLX_nvidia.so.0) maps libEGL.so.1
    // itself; when the application has opened libEGL.so.1 before the ICD
    // loads, the ICD's exit handler aborts the process on a bad free
    // ("corrupted size vs. prev_size", "double free or corruption") if the
    // ICD is still loaded at exit, which it is whenever the device is left to
    // process exit. Measured on driver 580.178.04 (H100), and without threepp:
    // dlopen("libEGL.so.1") followed by vkEnumerateInstanceExtensionProperties
    // exits 134, the same call alone exits 0. A process that makes a GL
    // window and then loads that ICD is still exposed.
    void holdGlClientLibraries() {
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
        static bool held = false;
        if (held) return;
        held = true;
        for (const char* soname : {"libGLX.so.0", "libGL.so.1", "libEGL.so.1"}) {
            dlopen(soname, RTLD_LAZY | RTLD_NODELETE);
        }
#endif
    }

    void initGLfw(bool headless) {
        if (glfwRefCount()++ == 0) {
            ++glfwGeneration();
            glfwSetErrorCallback(error_callback);
            (void) headless;
#if !defined(__EMSCRIPTEN__) && defined(GLFW_PLATFORM)
            // Pick the GLFW platform before the first glfwInit reads the hint.
            // A headless canvas on a machine with no display server (cloud GPU
            // instances: DISPLAY/WAYLAND_DISPLAY unset) selects the Null
            // platform — glfwInit would otherwise fail outright on X11/Wayland,
            // and a headless Vulkan canvas never needs the window system: its
            // surface comes from VK_EXT_headless_surface, or it renders with
            // no surface where the driver has none (see VulkanContext).
            // Windows and macOS always have a window system, so headless keeps
            // the native platform (hidden window). THREEPP_GLFW_PLATFORM=null
            // forces the Null platform anywhere, which is how the display-free
            // path is exercised on a developer machine. The hint is sticky
            // across init/terminate cycles, so the windowed case must reset it
            // to ANY_PLATFORM.
            bool wantNull = false;
            if (const char* forced = std::getenv("THREEPP_GLFW_PLATFORM"); forced && *forced) {
                wantNull = std::string_view{forced} == "null";
            }
#if !defined(_WIN32) && !defined(__APPLE__)
            else if (headless) {
                const char* x11 = std::getenv("DISPLAY");
                const char* wl = std::getenv("WAYLAND_DISPLAY");
                wantNull = (!x11 || !*x11) && (!wl || !*wl);
            }
#endif
            glfwInitHint(GLFW_PLATFORM, wantNull ? GLFW_PLATFORM_NULL : GLFW_ANY_PLATFORM);
#elif !defined(__EMSCRIPTEN__)
            // GLFW before 3.4 has no platform selection and no Null platform:
            // a display-less machine just fails in glfwInit below. Distro
            // packages still ship 3.3 (Ubuntu 22.04), so an external GLFW can
            // land here even though the vendored copy is 3.4.
            if (const char* forced = std::getenv("THREEPP_GLFW_PLATFORM"); forced && std::string_view{forced} == "null") {
                THREEPP_LOG(kLog, Warn) << "THREEPP_GLFW_PLATFORM=null is ignored: GLFW "
                                        << GLFW_VERSION_MAJOR << '.' << GLFW_VERSION_MINOR
                                        << " has no Null platform (it needs 3.4)";
            }
#endif
            if (!glfwInit()) {
#if !defined(__EMSCRIPTEN__) && defined(GLFW_PLATFORM) && !defined(_WIN32) && !defined(__APPLE__)
                // DISPLAY/WAYLAND_DISPLAY being set was only ever a hint that a
                // window system is reachable, and it can lie: a dead X server
                // leaves the variable behind (observed on Colab, where a failed
                // Xorg experiment left DISPLAY=:1 and glfwInit died on "Failed
                // to open display" with the GPU perfectly able to render). A
                // headless canvas never needed the window system it just failed
                // to reach, so retry on the Null platform instead of giving up.
                if (headless && !wantNull) {
                    glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_NULL);
                    if (glfwInit()) {
                        THREEPP_LOG(kLog, Warn) << "No display server; the headless canvas runs on the GLFW Null platform";
                        return;
                    }
                }
#elif !defined(__EMSCRIPTEN__) && !defined(_WIN32) && !defined(__APPLE__)
                // Pre-3.4 GLFW has nowhere to fall back to. Say so, rather than
                // leaving "glfwInit() failed" next to an X11 error on a machine
                // whose only fault is having no display server.
                if (headless) {
                    THREEPP_LOG(kLog, Error) << "A headless canvas needs a display server here: GLFW "
                                             << GLFW_VERSION_MAJOR << '.' << GLFW_VERSION_MINOR
                                             << " has no Null platform (it needs 3.4)";
                }
#endif
                --glfwRefCount();
                throw std::runtime_error("Canvas: glfwInit() failed");
            }
        }
    }

    void termGLfw() {
        if (--glfwRefCount() == 0) {
            glfwTerminate();
        }
    }

    // Say so, once, when the context we just got draws on the CPU.
    //
    // This is not hypothetical and it is not cosmetic. A display-less Linux box
    // with libOSMesa installed — which includes the compute nodes of at least
    // one supercomputer — gives a headless GL canvas a context that comes up
    // perfectly and rasterises in software. Every frame is correct, nothing
    // fails, and a job renders on the CPU while holding a GPU nobody else can
    // use. A line on stderr is the difference between noticing that in the
    // first minute and noticing it in the invoice.
    //
    // THREEPP_REQUIRE_HARDWARE_GL=1 turns it into a throw, which is what a
    // batch job wants: fail at once rather than produce a plausible film.
    void warnIfSoftwareRenderer() {
#ifndef __EMSCRIPTEN__
        const auto* r = glGetString(GL_RENDERER);
        if (!r) return;
        const std::string renderer(reinterpret_cast<const char*>(r));

        bool software = false;
        for (const char* needle : {"llvmpipe", "lavapipe", "softpipe", "swrast",
                                   "Software Rasterizer", "Mesa Offscreen"}) {
            if (renderer.find(needle) != std::string::npos) software = true;
        }
        if (!software) return;

        const char* strict = std::getenv("THREEPP_REQUIRE_HARDWARE_GL");
        const std::string message =
                "threepp: this OpenGL context is a SOFTWARE rasteriser (GL_RENDERER = \"" +
                renderer +
                "\"). Rendering will be correct and very slow, and on a GPU node it means the "
                "GPU is idle. For a display-less machine use threepp::EglContext, which asks the "
                "driver directly and refuses a software device by default.";

        if (strict && std::string_view{strict} == "1") {
            throw std::runtime_error(message + " (THREEPP_REQUIRE_HARDWARE_GL=1)");
        }
        THREEPP_LOG(kLog, Warn) << message;
#endif
    }

    // True when GLFW is running on its Null platform, whose only OpenGL context
    // is OSMesa's software rasteriser. That one fact changes which context
    // hints are legal (see initWindow), so it is asked rather than assumed.
    // glfwGetPlatform arrived with the platform selection in GLFW 3.4, so it is
    // compiled out alongside the rest of that code.
    bool onNullPlatform() {
#if !defined(__EMSCRIPTEN__) && defined(GLFW_PLATFORM)
        return glfwGetPlatform() == GLFW_PLATFORM_NULL;
#else
        return false;
#endif
    }

    // The primary monitor's current video mode, in screen coordinates — the
    // size a borderless-fullscreen window takes. Unlike monitor::monitorSize()
    // this takes no GLFW reference of its own (it assumes glfwInit has already
    // run, which it has by the time the Canvas ctor asks), so a fullscreen
    // canvas still terminates GLFW when it is destroyed. Returns {0,0} if
    // there is no monitor to ask, which the caller treats as "not fullscreen".
    WindowSize primaryMonitorSize() {
#ifdef __EMSCRIPTEN__
        return monitor::monitorSize();
#else
        if (GLFWmonitor* m = glfwGetPrimaryMonitor()) {
            if (const GLFWvidmode* mode = glfwGetVideoMode(m)) {
                return {mode->width, mode->height};
            }
        }
        return {0, 0};
#endif
    }

#ifndef __EMSCRIPTEN__
    // The monitor under the window's centre, else the primary one (also when
    // the centre is between screens).
    GLFWmonitor* monitorUnder(GLFWwindow* window) {
        int x = 0, y = 0, w = 0, h = 0;
        glfwGetWindowPos(window, &x, &y);
        glfwGetWindowSize(window, &w, &h);
        const int cx = x + w / 2, cy = y + h / 2;
        int count = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&count);
        for (int i = 0; i < count; ++i) {
            const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
            if (!mode) continue;
            int mx = 0, my = 0;
            glfwGetMonitorPos(monitors[i], &mx, &my);
            if (cx >= mx && cx < mx + mode->width && cy >= my && cy < my + mode->height) return monitors[i];
        }
        return glfwGetPrimaryMonitor();
    }
#endif

}// namespace

struct Canvas::Impl {

    Canvas& scope;
    GLFWwindow* window{nullptr};

    WindowSize size_;
    Vector2 lastMousePos_;
    Canvas::CursorMode cursorMode_ = Canvas::CursorMode::Normal;
    std::unordered_map<int, GLFWcursor*> cursors_;// by GLFW shape, made when first wanted

    bool close_{false};

    // Retained for lazy window creation (initWindow called on first animate).
    Parameters params_;

    std::vector<std::function<void(WindowSize)>> resizeListener;
    std::vector<std::function<void(int monitor)>> monitorChangesListener;
    std::function<void()> frameEndCallback_;
    std::function<bool()> closeRequestCallback_;
    // THREEPP_SHOT: the picture to take of a frame, and after how many frames.
    std::string shot_;
    // Writes a frame only its renderer can read (Vulkan); set by that renderer.
    std::function<void(const std::filesystem::path&)> shotWriter_;
    int shotAfter_{90};
    int frames_{0};
    // Frame functions running: animateOnce() can be entered from inside one.
    int animateDepth_{0};
    // Content-area position and size (x, y, w, h) when setFullscreen(true)
    // left the windowed state, restored by setFullscreen(false).
    std::optional<std::array<int, 4>> windowedRect_;

    explicit Impl(Canvas& scope, const Parameters& params)
        : scope(scope),
          params_(params) {

        // A program that was made with a window can be run without one, to be checked.
        if (const char* headless = std::getenv("THREEPP_HEADLESS"); headless && *headless && std::string_view{headless} != "0") params_.headless_ = true;
        if (const char* shot = std::getenv("THREEPP_SHOT"); shot && *shot) {
            shot_ = shot;
            if (const char* after = std::getenv("THREEPP_SHOT_FRAMES"); after && *after) shotAfter_ = std::max(1, std::atoi(after));
        }
        initGLfw(params_.headless_);

        // Fullscreen takes the monitor's size and ignores any requested one.
        // Headless wins over it: there is no window to make borderless, and a
        // display-less machine has no monitor to measure.
        const WindowSize screen = borderlessFullscreen() ? primaryMonitorSize() : WindowSize{0, 0};
        if (screen.width() > 0 && screen.height() > 0) {
            size_ = screen;
        } else if (params.size_) {
            size_ = *params.size_;
        } else {
            const auto fullSize = monitor::monitorSize();
            size_ = {fullSize.width() / 2, fullSize.height() / 2};
        }
    }

    // Borderless windowed fullscreen requested AND applicable. Headless has no
    // window at all, so it wins; see Parameters::fullscreen.
    [[nodiscard]] bool borderlessFullscreen() const {
        return params_.fullscreen_ && !params_.headless_;
    }

    void initWindow(GraphicsAPI api) {
        if (window) return; // already initialised
        params_.graphicsApi_ = api;

#ifndef __EMSCRIPTEN__
        // GLFW window hints are sticky, process-global state: whatever the last
        // canvas asked for still applies to the next glfwCreateWindow. A Vulkan
        // canvas sets GLFW_CLIENT_API=GLFW_NO_API, so without this reset a GL
        // canvas created afterwards silently got a window with no GL context
        // (and the same leak applied to GLFW_SAMPLES). Start from a known state.
        glfwDefaultWindowHints();

        if (api == GraphicsAPI::Vulkan) {
            glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        } else {
            holdGlClientLibraries();
            glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
            // Forward-compatible is what macOS demands before it will hand out
            // a 3.3 core context at all, and it costs nothing on WGL or GLX.
            // OSMesa refuses it outright ("OSMesa: Forward-compatible contexts
            // not supported", osmesa_context.c), and OSMesa is the only GL
            // context the Null platform can create — so on a display-less
            // machine this single hint failed EVERY headless GL canvas, with
            // libOSMesa installed or not, behind the generic "glfwCreateWindow
            // failed" below. Core profile and the 3.3 version do survive
            // OSMesaCreateContextAttribs, so only this hint is dropped.
            if (!onNullPlatform()) {
                glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
            }
            glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        }
        // Borderless windowed fullscreen: strip the decorations and pin the
        // size. Deliberately NOT glfwCreateWindow(..., monitor, ...) — an
        // exclusive-fullscreen window owns the display mode, cannot stay hidden
        // until the first present (see deferShow below), and mode-switches the
        // monitor on every alt-tab. An undecorated window covering the monitor
        // looks the same and keeps all of that machinery intact.
        const bool borderless = borderlessFullscreen();
        if (borderless) {
            glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
        }
        glfwWindowHint(GLFW_RESIZABLE, borderless ? GLFW_FALSE : params_.resizable_);
        // A Vulkan canvas starts hidden and is revealed by the renderer once it
        // has presented a first frame (Canvas::showWindow). Device and pipeline
        // setup leaves a visible window blank and unresponsive for seconds —
        // long enough that the user clicks back to whatever launched the app,
        // and the first real frame then surfaces in the background. GL windows
        // paint within the same frame they appear, so they stay visible-on-create.
        // A borderless-fullscreen GL window is also created hidden, so that it
        // can be moved onto the monitor origin before it is ever painted —
        // otherwise it flashes at GLFW's default (centred) position first. It
        // is revealed at the end of this function, unlike a Vulkan canvas,
        // which stays hidden until its renderer has presented.
        // Manual placement. Fullscreen wins: it already owns the position (the
        // monitor origin). Deliberately NOT the GLFW 3.4 position hints: those
        // (like glfwSetWindowPos) place the CONTENT area, so (0, 0) tucks the
        // title bar and border off the top of the screen. The API promises the
        // OUTER frame instead, and the frame is only measurable once the window
        // exists (glfwGetWindowFrameSize) — so placement always follows the
        // borderless recipe: create hidden, measure, move, reveal. Wayland
        // ignores the move (the protocol has no client-side positioning) and
        // GLFW says so through the error callback.
        const bool manualPos = params_.position_.has_value() && !borderless;
        const bool deferShow = params_.headless_ || api == GraphicsAPI::Vulkan;
        glfwWindowHint(GLFW_VISIBLE, (deferShow || borderless || manualPos) ? GLFW_FALSE : GLFW_TRUE);
#else
        // Browser: OpenGL (WebGL2) needs GLFW to create the WebGL context.
        // Suppressing it left GLctx undefined and crashed the GL renderer on
        // startup.
        glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_ES_API);
#endif

        if (params_.antialiasing_ > 0) {
            glfwWindowHint(GLFW_SAMPLES, params_.antialiasing_);
        }

        window = glfwCreateWindow(size_.width(), size_.height(), params_.title_.c_str(), nullptr, nullptr);
        if (!window) {
            // Deliberately NOT termGLfw() here. initWindow runs lazily, long
            // after ~Impl has been armed, so the destructor releases the same
            // reference on the way out — dropping it twice drove glfwRefCount
            // to -1, and the NEXT canvas in the process then saw a non-zero
            // count and skipped glfwInit entirely. That matters most in a
            // long-lived host (the Python module) where one failed GL canvas
            // silently broke every window created afterwards.
            throw std::runtime_error(
                    "Canvas: glfwCreateWindow failed for '" + params_.title_ + "' (requested " +
                    (api == GraphicsAPI::Vulkan ? "Vulkan" : "OpenGL") + ")");
        }

        // NOTE, because it is the root of a crash that took a while to find:
        // size_ is what was REQUESTED and the platform is free to disagree.
        // Windows clamps a window's client area to the desktop work area (a
        // 1200-tall window on a 1200-tall monitor comes back 1181 tall with a
        // taskbar on screen) and enforces a minimum width (a 64-wide window is
        // really 120 wide). GLFW fires no resize callback for a size it only
        // ever set once, at creation, so size_ keeps describing a window that
        // never existed. Syncing it from glfwGetWindowSize here is NOT safe:
        // size_ also drives the GL viewport and the camera aspect, and the
        // small offscreen-style canvases the GL tests render into would start
        // rendering at the platform's minimum width instead of the size they
        // asked for. Consumers that pair this number with a driver-sized
        // buffer must therefore ask the driver, not the canvas — see
        // VulkanRenderer::writeFramebuffer and Impl::Impl, which both size
        // from the swapchain extent for exactly this reason.

#ifndef __EMSCRIPTEN__
        if (borderless) {
            // Cover the primary monitor from its own origin (which is NOT
            // (0,0) on a multi-monitor desktop whose primary sits to the right
            // of another screen).
            int mx = 0, my = 0;
            if (GLFWmonitor* m = glfwGetPrimaryMonitor()) {
                glfwGetMonitorPos(m, &mx, &my);
            }
            glfwSetWindowPos(window, mx, my);
            // The reveal waits until the icon and callbacks are installed
            // below — see the end of this function.
        } else if (manualPos) {
            // The window was created hidden, so this move is never seen.
            // Revealed at the end of this function.
            moveFrameTo(params_.position_->first, params_.position_->second);
        }
#endif

#ifdef __EMSCRIPTEN__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdollar-in-identifier-extension"
        EM_ASM({ document.title = UTF8ToString($0); }, params_.title_.c_str());
#pragma GCC diagnostic pop
#endif

        glfwSetWindowUserPointer(window, this);

#ifndef __EMSCRIPTEN__
        setWindowIcon(window, params_.favicon_);
#endif

        glfwSetKeyCallback(window, key_callback);
        glfwSetCharCallback(window, char_callback);
        glfwSetMouseButtonCallback(window, mouse_callback);
        glfwSetCursorPosCallback(window, cursor_callback);
        applyCursorMode();// a mode requested before the window existed
        glfwSetScrollCallback(window, scroll_callback);
        glfwSetWindowSizeCallback(window, window_size_callback);
        glfwSetWindowPosCallback(window, window_pos_callback);
        glfwSetDropCallback(window, drop_callback);

        if (api == GraphicsAPI::OpenGL) {
#ifndef __EMSCRIPTEN__
            // Belt and braces for the hint reset above: a context-less window
            // would otherwise fail deep inside glad with no useful message.
            if (glfwGetWindowAttrib(window, GLFW_CLIENT_API) == GLFW_NO_API) {
                throw std::runtime_error(
                        "Canvas: OpenGL was requested for '" + params_.title_ +
                        "' but the window was created without a GL context "
                        "(GLFW_CLIENT_API=GLFW_NO_API leaked from a Vulkan canvas)");
            }
#endif
            glfwMakeContextCurrent(window);

#ifndef __EMSCRIPTEN__
            // Through GLFW's own getter, not GLAD's built-in one: this context
            // was made by GLFW, so GLFW knows which API it came from and
            // resolves against WGL, GLX, EGL or OSMesa accordingly. GLAD's
            // gladLoadGL() instead dlopens libGL.so.1 and insists on
            // glXGetProcAddressARB, which an OSMesa or EGL context does not
            // feed — the second reason a display-less GL canvas could not work.
            //
            // Resolved once per GLFW generation. The first Canvas loads; a
            // Canvas made after the last one died (glfwTerminate, then
            // glfwInit again for this window) resolves everything afresh,
            // since the libGL those pointers belonged to was closed in
            // between. On X11 that is a real dlclose, and a long-lived host
            // such as the Python module makes and drops canvases in one
            // process: the second GLRenderer crashed in its first GL call.
            static int gladResolvedInGeneration = 0;
            if (gladResolvedInGeneration != 0 && gladResolvedInGeneration != glfwGeneration()) {
                reloadGlad(reinterpret_cast<GLADloadproc>(glfwGetProcAddress));
            } else {
                loadGlad(reinterpret_cast<GLADloadproc>(glfwGetProcAddress));
            }
            gladResolvedInGeneration = glfwGeneration();
            warnIfSoftwareRenderer();
            glfwSwapInterval(params_.vsync_ ? 1 : 0);

            if (params_.antialiasing_ > 0) {
                glEnable(GL_MULTISAMPLE);
            }

            glEnable(GL_PROGRAM_POINT_SIZE);
#endif
        }

#ifndef __EMSCRIPTEN__
        // A borderless-fullscreen or manually placed window was created hidden
        // only so it could be moved into place unseen; now that it is placed,
        // iconed and wired up, reveal it. A canvas with a real reason to stay
        // hidden (headless, or Vulkan waiting on its first present) is left
        // alone.
        if ((borderless || manualPos) && !deferShow) {
            glfwShowWindow(window);
        }
#endif
    }

    [[nodiscard]] bool headlessVulkan() const {
        return params_.headless_ && params_.graphicsApi_ == GraphicsAPI::Vulkan;
    }

    [[nodiscard]] const WindowSize& getSize() const {

        return size_;
    }

    void setSize(std::pair<int, int> size) {

        if (!window) {
            params_.size(size);
            return;
        }

        if (headlessVulkan()) {
            // A headless Vulkan canvas's size is the image it renders, not its
            // hidden window's, which the window system may clamp to the
            // desktop: the renderer sizes its offscreen frames from this.
            size_ = {size.first, size.second};
            for (const auto& listener : resizeListener) listener(size_);
        }
        glfwSetWindowSize(window, size.first, size.second);
    }

#ifndef __EMSCRIPTEN__
    // Position (x, y) as the OUTER frame's top-left corner, decorations
    // included. GLFW's coordinate is the content area, so a raw
    // glfwSetWindowPos(0, 0) tucks the title bar off the top of the screen;
    // offsetting by the frame size keeps the whole window on it. An
    // undecorated window (borderless fullscreen) has a zero frame, so this is
    // exact there too.
    void moveFrameTo(int x, int y) const {

        int frameLeft = 0, frameTop = 0, frameRight, frameBottom;
        glfwGetWindowFrameSize(window, &frameLeft, &frameTop, &frameRight, &frameBottom);
        glfwSetWindowPos(window, x + frameLeft, y + frameTop);
    }
#endif

    void setPosition(std::pair<int, int> position) {

        if (!window) {
            params_.position(position.first, position.second);
            return;
        }

#ifndef __EMSCRIPTEN__
        moveFrameTo(position.first, position.second);
#endif
    }

    void applyCursorMode() {
#ifndef __EMSCRIPTEN__
        if (!window || params_.headless_) return;
        const int glfwMode = cursorMode_ == CursorMode::Disabled ? GLFW_CURSOR_DISABLED
                           : cursorMode_ == CursorMode::Hidden   ? GLFW_CURSOR_HIDDEN
                                                                 : GLFW_CURSOR_NORMAL;
        glfwSetInputMode(window, GLFW_CURSOR, glfwMode);
        if (glfwRawMouseMotionSupported())
            glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, cursorMode_ == CursorMode::Disabled ? GLFW_TRUE : GLFW_FALSE);
#endif
    }

    void setFullscreen(bool flag) {

        if (flag == params_.fullscreen_) return;
        params_.fullscreen_ = flag;
#ifndef __EMSCRIPTEN__
        // Before the window exists initWindow applies the request; headless
        // has no window to change (see Parameters::fullscreen).
        if (!window || params_.headless_) return;
        GLFWmonitor* monitor = monitorUnder(window);
        const GLFWvidmode* mode = monitor ? glfwGetVideoMode(monitor) : nullptr;
        int mx = 0, my = 0;
        if (monitor) glfwGetMonitorPos(monitor, &mx, &my);
        if (flag) {
            if (!mode) {
                params_.fullscreen_ = false;// nothing to cover
                return;
            }
            int x = 0, y = 0, w = 0, h = 0;
            glfwGetWindowPos(window, &x, &y);
            glfwGetWindowSize(window, &w, &h);
            windowedRect_ = std::array<int, 4>{x, y, w, h};
            // The same recipe as a fullscreen canvas at creation: undecorated,
            // fixed size, at the monitor's own origin.
            glfwSetWindowAttrib(window, GLFW_DECORATED, GLFW_FALSE);
            glfwSetWindowAttrib(window, GLFW_RESIZABLE, GLFW_FALSE);
            glfwSetWindowPos(window, mx, my);
            glfwSetWindowSize(window, mode->width, mode->height);
        } else {
            glfwSetWindowAttrib(window, GLFW_DECORATED, GLFW_TRUE);
            glfwSetWindowAttrib(window, GLFW_RESIZABLE, params_.resizable_ ? GLFW_TRUE : GLFW_FALSE);
            if (windowedRect_) {
                const auto& r = *windowedRect_;
                glfwSetWindowSize(window, r[2], r[3]);
                glfwSetWindowPos(window, r[0], r[1]);
                windowedRect_.reset();
            } else {
                const int mw = mode ? mode->width : 1280, mh = mode ? mode->height : 720;
                const WindowSize s = params_.size_ ? *params_.size_ : WindowSize{mw / 2, mh / 2};
                glfwSetWindowSize(window, s.width(), s.height());
                moveFrameTo(mx + (mw - s.width()) / 2, my + (mh - s.height()) / 2);
            }
        }
#endif
    }

    [[nodiscard]] std::pair<int, int> getPosition() const {

#ifndef __EMSCRIPTEN__
        if (window) {
            int x, y;
            glfwGetWindowPos(window, &x, &y);
            int frameLeft = 0, frameTop = 0, frameRight, frameBottom;
            glfwGetWindowFrameSize(window, &frameLeft, &frameTop, &frameRight, &frameBottom);
            return {x - frameLeft, y - frameTop};
        }
#endif
        return params_.position_.value_or(std::pair<int, int>{0, 0});
    }

    // The OpenGL frame that is about to be shown, to the file THREEPP_SHOT names. Not in a
    // browser, which has no environment to name one.
    void takeShot() {
#ifndef __EMSCRIPTEN__
        int width = 0, height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        if (width <= 0 || height <= 0) return;
        std::vector<unsigned char> rows(static_cast<size_t>(width) * height * 3);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glReadBuffer(GL_BACK);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, rows.data());
        const std::filesystem::path path = shot_;
        if (path.has_parent_path()) {
            std::error_code ignored;
            std::filesystem::create_directories(path.parent_path(), ignored);
        }
        // OpenGL counts rows from the bottom.
        stbi_flip_vertically_on_write(1);
        const bool written = stbi_write_png(path.string().c_str(), width, height, 3, rows.data(), width * 3) != 0;
        stbi_flip_vertically_on_write(0);
        if (written) THREEPP_LOG(kLog, Info) << "THREEPP_SHOT: wrote " << path.string() << " after " << frames_ << " frames";
        else THREEPP_LOG(kLog, Error) << "THREEPP_SHOT: cannot write " << path.string();
#endif
    }

    // A frame only its renderer can read (Vulkan), through the writer it left here.
    void takeRendererShot() {
        const std::filesystem::path path = shot_;
        if (!shotWriter_) {
            THREEPP_LOG(kLog, Error) << "THREEPP_SHOT: no renderer on this canvas can write " << path.string();
            return;
        }
        try {
            shotWriter_(path);
            THREEPP_LOG(kLog, Info) << "THREEPP_SHOT: wrote " << path.string() << " after " << frames_ << " frames";
        } catch (const std::exception& e) {
            THREEPP_LOG(kLog, Error) << "THREEPP_SHOT: cannot write " << path.string() << ": " << e.what();
        }
    }

    bool animateOnce(const std::function<void()>& f) {

        if (!window) initWindow(params_.graphicsApi_);

        if (close_) return false;
        if (glfwWindowShouldClose(window)) {
            // A request from the window, which the application may refuse.
            if (closeRequestCallback_ && !closeRequestCallback_()) {
                glfwSetWindowShouldClose(window, GLFW_FALSE);
            } else {
                close_ = true;
                return false;
            }
        }

        {
            // Left on every way out of f(), a throw included: the flag decides
            // how a renderer treats the next frame.
            struct Inside {
                int& depth;
                explicit Inside(int& depth): depth(depth) { ++depth; }
                ~Inside() { --depth; }
            } inside{animateDepth_};

            f();
        }

        const bool shoot = !shot_.empty() && ++frames_ == shotAfter_;
        if (params_.graphicsApi_ == GraphicsAPI::OpenGL) {
            if (shoot) takeShot();
            glfwSwapBuffers(window);
        } else {
            // Before the frame end, with the frame still open: the renderer finishes it and
            // reads it, as an application's own writeFramebuffer() after render() would.
            if (shoot) takeRendererShot();
            if (frameEndCallback_) frameEndCallback_();
        }
        // Closed with or without a picture, so a run without a window always ends.
        if (shoot) close_ = true;
        glfwPollEvents();

        return true;
    }

    void animate(const std::function<void()>& f) {
#ifdef __EMSCRIPTEN__
        // On the heap, and never freed: the browser calls the loop for the
        // rest of the page's life. A stack wrapper is only safe while nothing
        // rewinds the stack, and a build with C++ exceptions does: its invoke
        // wrappers restore the stack pointer as the simulated infinite loop
        // unwinds, and the next frame's calls then overwrite the wrapper.
        auto* wrapper = new FunctionWrapper(f, frameEndCallback_);
        emscripten_set_main_loop_arg(&emscriptenLoop, wrapper, 0, true);
#else
        while (animateOnce(f)) {}
#endif
    }

    void onWindowResize(std::function<void(WindowSize)> f) {
        this->resizeListener.emplace_back(std::move(f));
    }

    void onMonitorChange(std::function<void(int)> f) {
        this->monitorChangesListener.emplace_back(std::move(f));
    }

    void close() {

        close_ = true;
    }

    ~Impl() {
        if (window) {
            // Hand the pointer back BEFORE the window goes away, for apps that
            // grabbed it for mouse-look (GLFW_CURSOR_DISABLED + raw motion —
            // see the FPS/TPS demos). The bundled GLFW does call enableCursor()
            // from its destroy path, but GLFW 3.3.x does not (it only nulls
            // _glfw.win32.disabledCursorWindow), so a system/older GLFW leaves
            // the OS cursor hidden, clipped and in raw-motion mode after the
            // process ends. Doing it here makes the release explicit and
            // version-independent. Paths that never reach this destructor at
            // all (std::exit, Ctrl+C, a crash) still have to release it
            // themselves — the demos do so before their std::exit.
            if (glfwRawMouseMotionSupported())// else GLFW_FEATURE_UNAVAILABLE
                glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
#ifndef __EMSCRIPTEN__
            for (const auto& [shape, cursor] : cursors_) {
                if (cursor) glfwDestroyCursor(cursor);
            }
#endif
            glfwDestroyWindow(window);
        }
        termGLfw();
    }


    static void window_pos_callback(GLFWwindow* w, int wx, int wy) {

        auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));

        int count;
        GLFWmonitor** monitors = glfwGetMonitors(&count);

        // For each monitor, get its bounds
        for (int i = 0; i < count; ++i) {
            int mx, my;
            glfwGetMonitorPos(monitors[i], &mx, &my);
            const GLFWvidmode* mode = glfwGetVideoMode(monitors[i]);
            const int mw = mode->width;
            const int mh = mode->height;

            // Check if window is within this monitor's bounds
            if (wx >= mx && wx < mx + mw && wy >= my && wy < my + mh) {
                for (const auto& listener : p->monitorChangesListener) {
                    listener(i);
                }
                break;
            }
        }
    }


    static void window_size_callback(GLFWwindow* w, int width, int height) {
        auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));
        // Headless Vulkan: the hidden window's size is whatever the platform
        // granted it and says nothing about the image (setSize keeps that).
        // A GL canvas draws into that window's framebuffer, so it follows it.
        if (p->headlessVulkan()) return;
        p->size_ = {width, height};
        for (const auto& listener : p->resizeListener) {
            listener(p->size_);
        }
    }


    static void scroll_callback(GLFWwindow* w, double xoffset, double yoffset) {
        const auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));

        p->scope.onMouseWheelEvent({static_cast<float>(xoffset), static_cast<float>(yoffset)});
    }

    static void mouse_callback(GLFWwindow* w, int button, int action, int) {
        const auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));

#ifdef __EMSCRIPTEN__
        // A finger comes down where nothing has moved to.
        double x, y;
        glfwGetCursorPos(w, &x, &y);
        if (static_cast<float>(x) != p->lastMousePos_.x || static_cast<float>(y) != p->lastMousePos_.y) cursor_callback(w, x, y);
#endif

        switch (action) {
            case GLFW_PRESS:
                p->scope.onMousePressedEvent(button, p->lastMousePos_, MouseAction::PRESS);
                break;
            case GLFW_RELEASE:
                p->scope.onMousePressedEvent(button, p->lastMousePos_, MouseAction::RELEASE);
                break;
            default:
                break;
        }
    }

    static void cursor_callback(GLFWwindow* w, double xpos, double ypos) {
        const auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));

        Vector2 mousePos(static_cast<float>(xpos), static_cast<float>(ypos));
        p->scope.onMouseMoveEvent(mousePos);
        p->lastMousePos_.copy(mousePos);
    }

    static void key_callback(GLFWwindow* w, int key, int scancode, int action, int mods) {

        const auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));

        const KeyEvent evt{glfwKeyCodeToKey(key), scancode, mods};

        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS && p->params_.exitOnKeyEscape_) {
            // An open menu or a text field being typed in is what Escape leaves first.
            if (!p->scope.offerToLayers(evt, true)) glfwSetWindowShouldClose(w, GLFW_TRUE);
            return;
        }

        switch (action) {
            case GLFW_PRESS: {
                p->scope.onKeyEvent(evt, KeyAction::PRESS);
                break;
            }
            case GLFW_RELEASE: {
                p->scope.onKeyEvent(evt, KeyAction::RELEASE);
                break;
            }
            case GLFW_REPEAT: {
                p->scope.onKeyEvent(evt, KeyAction::REPEAT);
                break;
            }
            default:
                break;
        }
    }

    static void char_callback(GLFWwindow* w, unsigned int character) {

        static_cast<Impl*>(glfwGetWindowUserPointer(w))->scope.onTextEvent(character);
    }

    static void drop_callback(GLFWwindow* w, int count, const char** paths) {

        auto p = static_cast<Impl*>(glfwGetWindowUserPointer(w));

        std::vector<std::string> v;
        for (int i = 0; i < count; ++i) {
            v.emplace_back(paths[i]);
        }

        p->scope.onDropEvent(v);
    }
};

Canvas::Canvas(const Parameters& params)
    : pimpl_(std::make_unique<Impl>(*this, params)) {}

Canvas::Canvas(const std::string& name)
    : Canvas(Parameters().title(name)) {}

Canvas::Canvas(const std::string& name, const std::unordered_map<std::string, ParameterValue>& values)
    : Canvas(Parameters(values).title(name)) {}


void Canvas::animate(const std::function<void()>& f) {

    pimpl_->animate(f);
}

bool Canvas::animateOnce(const std::function<void()>& f) {

    return pimpl_->animateOnce(f);
}

bool Canvas::isOpen() const {

    return !pimpl_->close_;
}

WindowSize Canvas::size() const {

    return pimpl_->getSize();
}

float Canvas::aspect() const {

    return size().aspect();
}

void Canvas::exitOnKeyEscape(bool value) {
    pimpl_->params_.exitOnKeyEscape_ = value;
}

void Canvas::setSize(std::pair<int, int> size) {

    pimpl_->setSize(size);
}

void Canvas::setPosition(std::pair<int, int> position) {

    pimpl_->setPosition(position);
}

std::pair<int, int> Canvas::position() const {

    return pimpl_->getPosition();
}

void Canvas::setFullscreen(bool flag) {

    pimpl_->setFullscreen(flag);
}

bool Canvas::isFullscreen() const {

    return pimpl_->params_.fullscreen_;
}

void Canvas::setCursorMode(CursorMode mode) {

    pimpl_->cursorMode_ = mode;
    pimpl_->applyCursorMode();
}

Canvas::CursorMode Canvas::cursorMode() const {

    return pimpl_->cursorMode_;
}

void Canvas::setCursorShape(CursorShape shape) {

#ifndef __EMSCRIPTEN__
    if (!pimpl_->window || headless()) return;
    const auto glfwShape = [shape] {
        switch (shape) {
            case CursorShape::Hand: return GLFW_HAND_CURSOR;
            case CursorShape::IBeam: return GLFW_IBEAM_CURSOR;
            case CursorShape::ResizeHorizontal: return GLFW_HRESIZE_CURSOR;
            case CursorShape::ResizeVertical: return GLFW_VRESIZE_CURSOR;
            case CursorShape::Crosshair: return GLFW_CROSSHAIR_CURSOR;
#ifdef GLFW_RESIZE_ALL_CURSOR// since GLFW 3.4
            case CursorShape::Move: return GLFW_RESIZE_ALL_CURSOR;
            case CursorShape::ResizeNWSE: return GLFW_RESIZE_NWSE_CURSOR;
#endif
            default: return GLFW_ARROW_CURSOR;
        }
    }();
    // Kept by the window: GLFW destroys what is left of them when it terminates.
    auto& cursor = pimpl_->cursors_[glfwShape];
    if (!cursor && glfwShape != GLFW_ARROW_CURSOR) cursor = glfwCreateStandardCursor(glfwShape);
    glfwSetCursor(pimpl_->window, cursor);// null is the arrow
#endif
}

std::string Canvas::clipboardText() const {

#ifndef __EMSCRIPTEN__
    if (pimpl_->window) {
        if (const char* text = glfwGetClipboardString(pimpl_->window)) return text;
    }
#endif
    return {};
}

bool Canvas::setClipboardText(const std::string& text) {

#ifndef __EMSCRIPTEN__
    if (!pimpl_->window) return false;
    glfwSetClipboardString(pimpl_->window, text.c_str());
    return true;
#else
    return threepp_copy_text(text.c_str()) != 0;
#endif
}

float Canvas::contentScale() const {

#if defined(__EMSCRIPTEN__) || defined(__APPLE__)
    return 1.f;
#else
    if (!pimpl_->window || headless()) return 1.f;
    float x = 1.f, y = 1.f;
    glfwGetWindowContentScale(pimpl_->window, &x, &y);
    return x > 0.f ? x : 1.f;
#endif
}

void Canvas::onWindowResize(std::function<void(WindowSize)> f) {

    pimpl_->onWindowResize(std::move(f));
}

void Canvas::onMonitorChange(std::function<void(int)> f) const {

    pimpl_->onMonitorChange(std::move(f));
}

void Canvas::close() {

    pimpl_->close();
}

void* Canvas::windowPtr() const {

    return pimpl_->window;
}

GraphicsAPI Canvas::graphicsApi() const {

    return pimpl_->params_.graphicsApi_;
}

void Canvas::initWindow(GraphicsAPI api) {

    pimpl_->initWindow(api);
}

bool Canvas::vsync() const {

    return pimpl_->params_.vsync_;
}

int Canvas::samples() const {

    return pimpl_->params_.antialiasing_;
}

bool Canvas::headless() const {

    return pimpl_->params_.headless_;
}

bool Canvas::fastExit() const {

    return pimpl_->params_.fastExit_;
}

void Canvas::setFrameEndCallback(std::function<void()> callback) {
    pimpl_->frameEndCallback_ = std::move(callback);
}

void Canvas::setShotWriter(std::function<void(const std::filesystem::path&)> writer) {
    pimpl_->shotWriter_ = std::move(writer);
}

void Canvas::setCloseRequestCallback(std::function<bool()> callback) {
    pimpl_->closeRequestCallback_ = std::move(callback);
}

void Canvas::showWindow() {

#ifndef __EMSCRIPTEN__
    // Never un-hide a headless canvas: hidden IS its contract, and on the GLFW
    // Null platform there is nothing to show anyway.
    if (pimpl_->params_.headless_) return;
    if (!pimpl_->window) return;
    if (glfwGetWindowAttrib(pimpl_->window, GLFW_VISIBLE)) return;
    glfwShowWindow(pimpl_->window);
#endif
}

bool Canvas::isInsideAnimateLoop() const {
    return pimpl_->animateDepth_ > 0;
}

Canvas::~Canvas() = default;


Canvas::Parameters::Parameters() = default;

Canvas::Parameters::Parameters(const std::unordered_map<std::string, ParameterValue>& values) {

    std::vector<std::string> unused;
    for (const auto& [key, value] : values) {

        bool used = false;

        if (key == "antialiasing" || key == "aa") {

            antialiasing(std::get<int>(value));
            used = true;

        } else if (key == "vsync") {

            vsync(std::get<bool>(value));
            used = true;

        } else if (key == "resizable") {

            resizable(std::get<bool>(value));
            used = true;

        } else if (key == "size") {

            size(std::get<WindowSize>(value));
            used = true;

        } else if (key == "favicon") {

            auto path = std::get<std::string>(value);
            favicon(path);
            used = true;

        } else if (key == "exitOnKeyEscape") {

            exitOnKeyEscape(std::get<bool>(value));
            used = true;

        } else if (key == "headless") {

            headless(std::get<bool>(value));
            used = true;

        } else if (key == "fullscreen") {

            fullscreen(std::get<bool>(value));
            used = true;

        }

        if (!used) {
            unused.emplace_back(key);
        }
    }

    if (!unused.empty()) {

        THREEPP_LOG(kLog, Warn) << "Canvas parameters not recognised and ignored: " << utils::join(unused, ',');
    }
}

Canvas::Parameters& Canvas::Parameters::title(std::string value) {

    this->title_ = std::move(value);

    return *this;
}

Canvas::Parameters& Canvas::Parameters::size(WindowSize size) {

    this->size_ = size;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::size(int width, int height) {

    return this->size({width, height});
}

Canvas::Parameters& Canvas::Parameters::position(int x, int y) {

    this->position_ = {x, y};

    return *this;
}

Canvas::Parameters& Canvas::Parameters::antialiasing(int antialiasing) {

    this->antialiasing_ = antialiasing;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::vsync(bool flag) {

    this->vsync_ = flag;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::resizable(bool flag) {

    this->resizable_ = flag;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::favicon(const std::filesystem::path& path) {

    if (exists(path)) {
        favicon_ = path;
    } else {
        THREEPP_LOG(kLog, Warn) << "Favicon " << absolute(path) << " does not exist; the window keeps its default icon";
    }

    return *this;
}

Canvas::Parameters& Canvas::Parameters::exitOnKeyEscape(bool flag) {

    exitOnKeyEscape_ = flag;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::headless(bool flag) {

    headless_ = flag;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::fastExit(bool flag) {

    fastExit_ = flag;

    return *this;
}

Canvas::Parameters& Canvas::Parameters::fullscreen(bool flag) {

    fullscreen_ = flag;

    return *this;
}

WindowSize monitor::monitorSize(int monitor) {

#ifdef __EMSCRIPTEN__
    int width = EM_ASM_INT({
        return window.innerWidth;
    });

    int height = EM_ASM_INT({
        return window.innerHeight;
    });

    return {width, height};
#else

    initGLfw(/*headless*/ false);

    int count;
    auto monitors = glfwGetMonitors(&count);
    const GLFWvidmode* mode = glfwGetVideoMode(monitors[monitor]);

    return {mode->width, mode->height};
#endif
}

int monitor::monitorCount() {
#ifdef __EMSCRIPTEN__
    return 1;
#else
    initGLfw(/*headless*/ false);

    int count = 0;
    glfwGetMonitors(&count);

    return count;
#endif
}

std::pair<int, int> monitor::monitorPosition(int monitor) {
#ifdef __EMSCRIPTEN__
    return {0, 0};
#else
    initGLfw(/*headless*/ false);

    int count;
    auto monitors = glfwGetMonitors(&count);

    int x = 0, y = 0;
    glfwGetMonitorPos(monitors[monitor], &x, &y);

    return {x, y};
#endif
}

std::pair<float, float> monitor::contentScale(int monitor) {
#ifdef __EMSCRIPTEN__
    // 1, not window.devicePixelRatio: the canvas is created without
    // GLFW_SCALE_TO_MONITOR, so Emscripten's GLFW keeps the framebuffer in CSS
    // pixels and the browser does the scaling to device pixels.
    return {1, 1};
#else
    initGLfw(/*headless*/ false);

    int count;
    auto monitors = glfwGetMonitors(&count);

    float xscale, yscale;
    glfwGetMonitorContentScale(monitors[monitor], &xscale, &yscale);

    return {xscale, yscale};
#endif
}
