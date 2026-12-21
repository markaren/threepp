// A node of the interface: a box with a style, text or children, and handlers.
//
//   auto& panel = ui.add<ui::Element>();
//   panel.setStyle("position: absolute; right: 16px; top: 16px; padding: 12px; gap: 8px");
//   panel.add<ui::Label>("Speed").addClass("muted");
//   panel.add<ui::Button>("Stop").onClick([&] { vehicle.stop(); });
//
// An element belongs to its parent. The reference add() returns is good until
// the element is removed; keep shared_from_this() to hold on to one.

#ifndef THREEPP_UI_ELEMENT_HPP
#define THREEPP_UI_ELEMENT_HPP

#include "threepp/input/KeyListener.hpp"
#include "threepp/ui/Style.hpp"

#include <any>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace threepp::ui {

    class Document;
    class Element;
    class Menu;

    struct Size {
        float w{}, h{};
        bool operator==(const Size&) const = default;
    };

    struct InputEvent {

        enum class Type {
            PointerDown,
            PointerUp,
            PointerMove,
            PointerEnter,// these two do not bubble
            PointerLeave,
            Click,
            DoubleClick,
            Wheel,
            KeyDown,// repeats too
            KeyUp,
            Text,
            Focus,
            Blur,
            Change,// a widget's value was changed by the user
            // Around the changes that belong together: one drag, one text typed. Sent
            // before the first value is written, so that what was there can be kept,
            // and after the last.
            EditBegin,
            EditEnd
        };

        // KeyEvent::mods
        enum Mods { Shift = 1,
                    Control = 2,
                    Alt = 4,
                    Super = 8 };

        Type type;
        Element* target{nullptr};

        Vector2 position{};// of the pointer, in the document
        Vector2 delta{};   // PointerMove: since the last; Wheel: notches
        int button{0};   // 0 left, 1 right, 2 middle
        int mods{0};
        Key key{Key::UNKNOWN};
        char32_t character{0};

        // Keeps the event from the element's ancestors.
        void stopPropagation() { stopped = true; }
        bool stopped{false};
        // Wheel and KeyDown: somebody used it, so it is not for the scene.
        bool handled{false};
    };

    // Something that is dragged from one element to another, or into the scene.
    struct DragData {
        std::string kind; // what it is, for those that take only some things
        std::any value;
        std::string label;// shown next to the pointer
    };

    class Element: public std::enable_shared_from_this<Element> {

    public:
        // `type` is what a stylesheet's type selector matches.
        explicit Element(std::string type = "div");

        Element(const Element&) = delete;
        Element& operator=(const Element&) = delete;
        virtual ~Element();

        // ---- Tree ----

        template<class T, class... Args>
        T& add(Args&&... args) {
            auto child = std::make_shared<T>(std::forward<Args>(args)...);
            T& ref = *child;
            append(std::move(child));
            return ref;
        }
        Element& append(std::shared_ptr<Element> child);
        void insert(size_t index, std::shared_ptr<Element> child);
        // Takes the element out of its parent. It is destroyed unless somebody holds it.
        void remove();
        virtual void clear();

        [[nodiscard]] Element* parent() const { return parent_; }
        [[nodiscard]] const std::vector<std::shared_ptr<Element>>& children() const { return children_; }
        [[nodiscard]] Document* document() const { return document_; }

        // The first descendant with that id, or null.
        [[nodiscard]] Element* find(std::string_view id) const;
        template<class T>
        [[nodiscard]] T* find(std::string_view id) const {
            return dynamic_cast<T*>(find(id));
        }

        // ---- What a stylesheet sees ----

        [[nodiscard]] const std::string& type() const { return type_; }
        Element& setId(std::string id);
        [[nodiscard]] const std::string& id() const { return id_; }
        // One class or several, separated by spaces.
        Element& addClass(std::string_view names);
        Element& removeClass(std::string_view names);
        Element& setClass(std::string_view name, bool on);
        [[nodiscard]] bool hasClass(std::string_view name) const;

        enum State : unsigned int {
            Hover = 1,
            Active = 2,// pressed
            Focused = 4,
            Disabled = 8,
            Checked = 16,
            FirstChild = 32,
            LastChild = 64,
            FocusVisible = 128// focused by the keyboard, so worth a mark
        };
        [[nodiscard]] bool is(State state) const { return (states() & state) != 0; }
        [[nodiscard]] unsigned int states() const;

        // Declarations of its own, which win over every stylesheet. Those given
        // before stay unless named again; an empty value takes one away.
        Element& setStyle(std::string_view css);
        Element& setStyle(const std::string& property, const std::string& value);
        // What setStyle gave `property`; empty if nothing.
        [[nodiscard]] std::string ownStyle(std::string_view property) const;
        [[nodiscard]] const ComputedStyle& style() const { return style_; }

        // ---- Content and state ----

        // UTF-8. Shown when the element has no children.
        virtual Element& setText(std::string text);
        [[nodiscard]] const std::string& text() const { return text_; }

        Element& setVisible(bool visible);
        [[nodiscard]] bool visible() const { return visible_; }
        Element& setDisabled(bool disabled);
        [[nodiscard]] bool disabled() const;// itself or an ancestor
        // Shown next to the pointer after it has rested on the element.
        Element& setTooltip(std::string text);
        [[nodiscard]] const std::string& tooltip() const { return tooltip_; }
        [[nodiscard]] const std::vector<std::string>& classes() const { return classes_; }
        // Its text did not fit where it was drawn last and ends in "\u2026": resting the
        // pointer on it shows all of it, where it has no tooltip of its own.
        [[nodiscard]] bool cut() const { return cut_; }

        // Whether Tab and a click give it the keyboard.
        Element& setFocusable(bool focusable);
        [[nodiscard]] bool focusable() const { return focusable_; }
        void focus();
        void blur();

        // ---- Events ----

        using Handler = std::function<void(InputEvent&)>;
        // Handlers run from the target up through its ancestors. The id is for off().
        int on(InputEvent::Type type, Handler handler);
        void off(int id);
        Element& onClick(std::function<void()> handler);
        Element& onChange(std::function<void()> handler);
        // Called before the first and after the last change of an edit by the user, of
        // this element or of any in it: what an undo step is made of.
        Element& onEdit(std::function<void()> begin, std::function<void()> end);
        // Delivers an event to this element and up through its ancestors.
        void send(InputEvent& event);

        // A menu for the right mouse button, filled anew each time.
        Element& setContextMenu(std::function<void(Menu&)> fill);

        // What is dragged when the user drags the element; nothing: not now.
        Element& setDraggable(std::function<std::optional<DragData>()> data);
        // Takes what is dropped on it if it is of that kind, and `accepts` it.
        Element& onDrop(std::string kind, std::function<void(const DragData&)> drop, std::function<bool(const DragData&)> accepts = {});

        // ---- Geometry, as of the last layout ----

        // The border box in the document, in UI units.
        [[nodiscard]] Rect bounds() const;
        // Inside the border and padding.
        [[nodiscard]] Rect contentBox() const;

        [[nodiscard]] float scrollOffset() const { return scroll_; }
        void scrollTo(float offset, bool smooth = false);
        // To the right, where the style has overflow-x: auto.
        [[nodiscard]] float scrollOffsetX() const { return side_; }
        void scrollToX(float offset, bool smooth = false);
        void scrollIntoView();

        // ---- For widgets and elements of your own ----

        // Draws over the element's own background, under its children. Call
        // markForPaint() when what it would draw has changed.
        virtual void paint(Painter& painter, const Rect& content);
        // The size of the content of an element without children, no wider than
        // `maxWidth` (which may be infinite).
        virtual Size measure(float maxWidth);
        // The same, as narrow as it can get.
        virtual float minContentWidth();
        // Sees an event of which it is the target or an ancestor, before handlers.
        virtual void handle(InputEvent& event);
        // Every frame, with the time since the last in seconds.
        virtual void update(float dt);
        // What is marked (class ui-drop) while something it takes is held over it.
        [[nodiscard]] virtual Element* dropMark() { return this; }
        // While it has the focus, keys are typing and not for the scene.
        [[nodiscard]] virtual bool takesText() const { return false; }
        // It is used with the keys after a click, and not only after Tab.
        [[nodiscard]] virtual bool usesKeys() const { return takesText(); }

        void markForPaint();
        void markForLayout();
        void markForStyle();

    protected:
        void setChecked(bool checked);
        // Tells handlers of InputEvent::Type::Change, this element's and its ancestors'.
        void changed();
        // Around what the user does with one gesture. beginEdit() comes before a value
        // is written, and may be called again during the same edit. An edit also ends
        // where another begins, and with the element.
        void beginEdit();
        void endEdit();
        [[nodiscard]] const FontFace& font() const;
        [[nodiscard]] std::string shownText() const;// uppercased if the style says so
        void paintText(Painter& painter, const Rect& box, const Rgba& color);

        std::string text_;

    private:
        friend class Document;
        friend class Layout;

        struct DropTarget {
            std::string kind;
            std::function<void(const DragData&)> drop;
            std::function<bool(const DragData&)> accepts;
        };
        struct Dragging {
            std::function<std::optional<DragData>()> data;
            std::vector<DropTarget> targets;
        };

        struct Listener {
            int id;
            InputEvent::Type type;
            Handler handler;
        };

        std::string type_;
        std::string id_;
        std::vector<std::string> classes_;
        std::string tooltip_;
        bool cut_{false};
        std::vector<Declaration> inline_;

        Element* parent_{nullptr};
        Document* document_{nullptr};
        std::vector<std::shared_ptr<Element>> children_;
        std::vector<Listener> listeners_;
        int nextListener_{1};
        int contextMenu_{0};// its listener
        std::unique_ptr<Dragging> dragging_;

        bool visible_{true};
        bool focusable_{false};
        unsigned int flags_{0};// the State bits that are the element's own

        ComputedStyle style_;
        bool styleDirty_{true};
        bool styleDirtyBelow_{true};
        bool styled_{false};

        // A transition under way.
        Looks shown_;
        Looks from_;
        float transitionTime_{-1.f};// below 0: none

        // ---- Layout results and scratch ----

        // Where Document::anchor put it this frame.
        Vector2 anchorAt_;
        bool anchored_{false};
        bool onTop_{false};// a popup, a dialog, a tooltip or what is dragged: Document::setPopupsApart
        bool anchorHidden_{false};

        Rect box_;// in the document, without any translate
        Size content_;// of the children, for scrolling
        std::array<float, 4> pad_{};   // border and padding together
        float scroll_{0.f}, scrollTarget_{0.f};
        float side_{0.f}, sideTarget_{0.f};// the same to the right
        float stuck_{0.f};                 // the height of what is sticky at its top

        struct Measured {
            float w{}, h{}, pw{}, ph{};
            int modes{-1};
            unsigned int pass{0};
            Size size;
        };
        std::array<Measured, 8> measured_{};
        int nextMeasured_{0};
        float minContent_{0.f};
        unsigned int minContentPass_{0};

        void attach(Document* document);
        void setFlag(unsigned int state, bool on);
        void advance(float dt);
        void computeStyle(const ComputedStyle& parent, bool force);
        void restyle(const ComputedStyle& parent);
        [[nodiscard]] bool stopsPointer() const;
        [[nodiscard]] Vector2 translation() const;
        [[nodiscard]] float maxScroll() const;
        [[nodiscard]] std::vector<Element*> paintOrder() const;
        void paintTree(Painter& painter, const Vector2& shift);
        [[nodiscard]] float maxScrollX() const;
        [[nodiscard]] Rect scrollThumb(const Rect& box) const;
        [[nodiscard]] Rect scrollThumbX(const Rect& box) const;
    };

}// namespace threepp::ui

#endif//THREEPP_UI_ELEMENT_HPP
