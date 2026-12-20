// The user interface of a window: a tree of elements laid over what the
// renderer drew, with the pointer and the keyboard.
//
//   Canvas canvas("app");
//   GLRenderer renderer(canvas);            // or VulkanRenderer
//   ui::Document ui(canvas);
//   auto& panel = ui.add<ui::Panel>("Vehicle");
//   panel.slider("Speed", speed, 0, 10);
//
//   canvas.animate([&] {
//       renderer.render(scene, camera);
//       ui.render(renderer);
//   });
//
// What the pointer does over the interface stays there: the listeners of the
// canvas (OrbitControls, your own) do not hear of it, nor of the keys while a
// text field has the keyboard.

#ifndef THREEPP_UI_DOCUMENT_HPP
#define THREEPP_UI_DOCUMENT_HPP

#include "threepp/input/PeripheralsEventSource.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/ui/DrawList.hpp"
#include "threepp/ui/Element.hpp"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace threepp {
    class Camera;
    struct Font;
    class Object3D;
    class Renderer;
}// namespace threepp

namespace threepp::ui {

    class Dialog;
    class Menu;

    class Document: private InputLayer {

    public:
        // On a window: a Canvas.
        explicit Document(PeripheralsEventSource& window);
        // On its own, `width` by `height` UI units: a panel to draw into a
        // texture (ui::Surface), or a test. Its input is what you give it.
        Document(float width, float height);

        Document(const Document&) = delete;
        Document& operator=(const Document&) = delete;
        ~Document();

        // ---- Content ----

        // Fills the window and lets the pointer through. A column, so that a
        // full-window layout is made of children with flex: 1.
        [[nodiscard]] Element& root() const { return *root_; }

        template<class T, class... Args>
        T& add(Args&&... args) {
            return root_->add<T>(std::forward<Args>(args)...);
        }
        [[nodiscard]] Element* find(std::string_view id) const { return root_->find(id); }
        template<class T>
        [[nodiscard]] T* find(std::string_view id) const {
            return root_->find<T>(id);
        }

        // Adds elements written as HTML to the root, and the rules of any
        // <style> in it. Markup.hpp lists the elements it knows.
        void load(std::string_view html);

        // Rules over the default look. Sheets added later win over earlier ones.
        void addStyleSheet(std::string_view css);
        // Back to the default look.
        void clearStyleSheets();
        // A variable of the theme, "--accent" say, for the whole document.
        void setVariable(const std::string& name, const std::string& value);
        // Names a font for font-family. Without a bold face, bold is the regular one.
        void addFont(const std::string& family, const Font& regular);
        void addFont(const std::string& family, const Font& regular, const Font& bold);

        // ---- Every frame ----

        // Lays out what has changed and draws over what the renderer drew last.
        // `dt` is the time since the last frame, for a film made at its own pace;
        // without it, the time that has passed.
        void render(Renderer& renderer, std::optional<float> dt = std::nullopt);

        // For a window that another interface (ImGui) draws in as well. With this,
        // render() leaves out what is to lie over everything (menus, the lists of
        // dropdowns, dialogs, tooltips, what is being dragged), and renderPopups(),
        // called after the other one has drawn, draws it over that:
        //
        //   ui.setPopupsApart(true);
        //   ...
        //   ui.render(renderer);
        //   imgui.render();
        //   ui.renderPopups(renderer);
        void setPopupsApart(bool apart);
        void renderPopups(Renderer& renderer);

        // The same without drawing: what there is to draw, after `dt` seconds.
        const DrawList& update(float dt);
        // And what renderPopups() draws.
        [[nodiscard]] const DrawList& popups() const { return popupList_; }

        // Pixels per UI unit. Unset (the default) it follows the window's
        // display: 1.5 on a display Windows scales by 150 %.
        void setScale(std::optional<float> scale);
        [[nodiscard]] float scale() const { return scale_; }
        // Size in UI units.
        [[nodiscard]] Size size() const { return {width_ / scale_, height_ / scale_}; }
        // For a document without a window: pixels, and pixels per UI unit.
        void setSize(float width, float height, float scale = 1.f);

        // ---- Elements that follow the scene ----

        // Keeps `element` at an object, a point or wherever `position` says, as
        // `camera` sees it. It is hidden while that is behind the camera or
        // `position` returns nothing. The element's centre goes there; a
        // `translate` in its style moves it, "-50% -100%" to stand on the point.
        // It goes behind the rest of the interface, unless a z-index lifts it.
        void anchor(Element& element, const std::shared_ptr<Object3D>& object, const Camera& camera, const Vector3& offset = Vector3());
        void anchor(Element& element, const Vector3& point, const Camera& camera);
        void anchor(Element& element, std::function<std::optional<Vector3>()> position, const Camera& camera);
        void unanchor(Element& element);

        // ---- Input ----

        // True while the pointer is over the interface, or was pressed on it.
        [[nodiscard]] bool wantsPointer() const;
        // True from a press on the interface until it is let go of, wherever the pointer
        // is meanwhile.
        [[nodiscard]] bool holdsPointer() const { return buttons_ != 0; }
        // True while something that takes text has the keyboard, a menu is open or a
        // dialog is up: the keys are not the scene's then.
        [[nodiscard]] bool wantsKeyboard() const override;

        [[nodiscard]] Element* focused() const { return focused_.lock().get(); }
        void focus(Element* element, bool byKeyboard = false);
        // The topmost element that stops the pointer there, in UI units, or null.
        [[nodiscard]] Element* elementAt(const Vector2& point) const;

        // Where the pointer is, or was last.
        [[nodiscard]] const Vector2& pointer() const { return pointer_; }

        // ---- Menus and dialogs ----

        // A menu at a point, or where the pointer is: for a right click in the scene.
        Menu& openMenu(const std::function<void(Menu&)>& fill);
        Menu& openMenu(const std::function<void(Menu&)>& fill, const Vector2& at);

        // A window in the middle that keeps everything else from being used until it is
        // closed. Fill it as any panel. Another one opened meanwhile goes on top.
        Dialog& openDialog(const std::string& title);
        void openDialog(const std::shared_ptr<Dialog>& dialog);
        void closeDialog(Dialog& dialog);
        // The one on top, or null.
        [[nodiscard]] Dialog* dialog() const;

        // ---- Dragging things (Element::setDraggable, Element::onDrop) ----

        // What is under way, or null.
        [[nodiscard]] const DragData* dragged() const { return drag_ ? &*drag_ : nullptr; }
        void startDrag(DragData data);
        void cancelDrag();
        // Hears what is let go of outside the interface, at pointer().
        void onDropInScene(std::function<void(const DragData&)> handler) { dropInScene_ = std::move(handler); }
        // Gives something to what the pointer is over, as if it had been dragged
        // there: a file from the desktop, say. Returns whether it was taken.
        bool drop(const DragData& data);

        // Input by hand, in UI units: for a document without a window, and for
        // tests. Each returns whether the interface used it.
        bool pointerMove(const Vector2& position, int mods = 0);
        bool pointerDown(int button = 0, int mods = 0);
        bool pointerUp(int button = 0, int mods = 0);
        bool pointerLeave();
        bool wheel(const Vector2& delta, int mods = 0);
        bool key(Key key, bool down, int mods = 0);
        bool text(char32_t character);

        // ---- For widgets ----

        enum class PopupSide { Below,// or above, short of room there
                               Beside };

        // Shows an element over everything, next to `owner` or at a point. It is gone
        // at Escape or a press anywhere else, and when its owner is gone or hidden. One opened from
        // within another leaves that open, and goes when it goes.
        void openPopup(std::shared_ptr<Element> popup, Element& owner, PopupSide side = PopupSide::Below);
        void openPopup(std::shared_ptr<Element> popup, const Vector2& at);
        // All of them.
        void closePopup();
        // Those that were opened from `owner` or from within it.
        void closePopupsOf(const Element& owner);
        // The last one opened, and the one that was opened from `owner`; or null.
        [[nodiscard]] Element* popup() const { return popups_.empty() ? nullptr : popups_.back().element.get(); }
        [[nodiscard]] Element* popupOf(const Element& owner) const;
        [[nodiscard]] Element* popupOwner(const Element& popup) const;

        // `family` as in font-family: several, separated by commas, for the first there is.
        [[nodiscard]] const FontFace& face(const std::string& family, bool bold) const;
        [[nodiscard]] std::string clipboard() const;
        // Returns whether it is there now: a browser may refuse.
        bool setClipboard(const std::string& text);
        // Seconds of update() so far.
        [[nodiscard]] double time() const { return time_; }

        // What the last whole second of frames cost: elements styled, layouts and
        // repaints. An interface at rest has none.
        struct Stats {
            unsigned int styled{}, layouts{}, paints{};
            size_t primitives{}, elements{};
        };
        [[nodiscard]] const Stats& stats() const { return stats_; }

    private:
        friend class Element;
        friend class Surface;

        struct Family {
            std::shared_ptr<FontFace> regular, bold;
        };
        struct Anchor {
            std::weak_ptr<Element> element;
            std::function<std::optional<Vector3>()> position;
            const Camera* camera;
        };

        PeripheralsEventSource* window_{nullptr};
        std::shared_ptr<Element> root_;
        std::vector<StyleSheet> sheets_;
        std::map<std::string, Family, std::less<>> families_;
        Family defaultFamily_;
        mutable std::set<std::string, std::less<>> unknownFamilies_;// told of in the log

        float width_{0.f}, height_{0.f};// pixels
        float scale_{1.f};
        std::optional<float> askedScale_;

        bool layoutDirty_{true}, paintDirty_{true};
        DrawList list_, popupList_;
        bool popupsApart_{false};
        Stats stats_, counting_;
        double time_{0.0}, statsSince_{0.0};
        std::optional<std::chrono::steady_clock::time_point> lastFrame_;

        std::vector<Anchor> anchors_;

        Vector2 pointer_{-1.f, -1.f};
        bool pointerInside_{false};
        int buttons_{0};     // held since a press on the interface, a bit each
        int sceneButtons_{0};// held since one on the scene
        std::vector<std::weak_ptr<Element>> hovered_;// innermost first
        std::weak_ptr<Element> pressed_;
        int pressedWith_{0};// the button
        std::weak_ptr<Element> focused_;
        std::weak_ptr<Element> scrolling_;// its thumb is being dragged
        bool scrollingX_{false};          // the one for the right and left
        float scrollGrab_{0.f};
        Cursor cursor_{Cursor::Default};
        double lastClick_{-1.0};
        std::weak_ptr<Element> lastClicked_;

        struct Popup {
            std::shared_ptr<Element> element;
            std::weak_ptr<Element> owner;// none: at a point
            bool owned;
            PopupSide side;
            Vector2 at;
            bool measured{false};// laid out once, so its size is known
        };
        struct Modal {
            std::shared_ptr<Element> backdrop;
            std::shared_ptr<Dialog> dialog;
            std::weak_ptr<Element> focusBefore;
        };
        std::vector<Popup> popups_;// each opened from within the one before
        std::vector<Modal> modals_;

        std::weak_ptr<Element> editing_;

        std::optional<DragData> drag_;
        std::shared_ptr<Element> dragGhost_;
        std::weak_ptr<Element> dropOn_;
        Vector2 pressPoint_;
        std::function<void(const DragData&)> dropInScene_;
        std::shared_ptr<Element> tooltip_;
        float restedFor_{0.f};
        std::string ownClipboard_;// without a window

        Document();

        void dispatch(InputEvent& event, Element& target);
        void setHovered(Element* element);
        void refreshHover();
        void updateCursor();
        void updateTooltip(float dt);
        void placeAnchors();
        void placePopups();
        void closePopupsFrom(size_t index);
        void dropGone();
        void beginEdit(Element& element);
        void endEditIn(const Element& element);
        // The element that would take it at the pointer, with its handler.
        [[nodiscard]] std::pair<Element*, const Element::DropTarget*> dropTarget(const DragData& data) const;
        void dragOver();
        void scrollWhileDragging(float dt);
        void moveFocus(int direction);
        [[nodiscard]] Element* hit(Element& element, const Vector2& point, const Vector2& shift) const;
        [[nodiscard]] Vector2 fromWindow(const Vector2& position) const;
        [[nodiscard]] static int heldMods(const PeripheralsEventSource& window);

        // InputLayer
        bool onMouseDown(int button, const Vector2& pos) override;
        bool onMouseUp(int button, const Vector2& pos) override;
        bool onMouseMove(const Vector2& pos) override;
        bool onMouseWheel(const Vector2& delta) override;
        void onMouseLost() override;
        bool onKey(const KeyEvent& event, bool down) override;
        bool onText(char32_t character) override;
    };

}// namespace threepp::ui

#endif//THREEPP_UI_DOCUMENT_HPP
