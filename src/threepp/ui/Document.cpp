
#include "threepp/ui/Document.hpp"

#include "Layout.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/renderers/Renderer.hpp"
#include "threepp/ui/FontFace.hpp"
#include "threepp/ui/Menu.hpp"
#include "threepp/utils/Log.hpp"
#include "threepp/utils/NumberText.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constinit log::Category kLog{"ui"};

    constexpr double kDoubleClick = 0.35;// seconds
    constexpr float kTooltipDelay = 0.5f;
    constexpr float kWheelStep = 48.f;// UI units a notch
    constexpr float kDragStart = 5.f; // a press that moves less is a click

    bool within(const Element* element, const Element* ancestor) {
        for (; element; element = element->parent()) {
            if (element == ancestor) return true;
        }
        return false;
    }

    bool shown(const Element* element) {
        for (; element; element = element->parent()) {
            if (!element->visible() || element->style().layout.display == Display::None) return false;
        }
        return true;
    }

    PeripheralsEventSource::CursorShape shapeOf(Cursor cursor) {
        using Shape = PeripheralsEventSource::CursorShape;
        switch (cursor) {
            case Cursor::Pointer: return Shape::Hand;
            case Cursor::Text: return Shape::IBeam;
            case Cursor::Move: return Shape::Move;
            case Cursor::ResizeH: return Shape::ResizeHorizontal;
            case Cursor::ResizeV: return Shape::ResizeVertical;
            case Cursor::ResizeNWSE: return Shape::ResizeNWSE;
            case Cursor::Crosshair: return Shape::Crosshair;
            default: return Shape::Arrow;
        }
    }

    std::string px(float v) { return utils::writeNumber(v) + "px"; }

}// namespace

Document::Document()
    : root_(std::make_shared<Element>("root")),
      defaultFamily_{FontFace::defaultRegular(), FontFace::defaultBold()} {

    root_->attach(this);
    list_.atlas = std::make_shared<GlyphAtlas>();
}

Document::Document(PeripheralsEventSource& window): Document() {
    window_ = &window;
    window_->addInputLayer(*this);
}

Document::Document(float width, float height): Document() {
    setSize(width, height);
}

Document::~Document() {
    if (window_) {
        window_->removeInputLayer(*this);
        if (cursor_ != Cursor::Default) window_->setCursorShape(shapeOf(Cursor::Default));
    }
    if (const auto e = focused_.lock()) e->setFlag(Element::Focused | Element::FocusVisible, false);
    root_->attach(nullptr);
}

// ---- Content -----------------------------------------------------------------------

void Document::addStyleSheet(std::string_view css) {
    sheets_.emplace_back(css);
    root_->markForStyle();
}

void Document::clearStyleSheets() {
    sheets_.clear();
    root_->markForStyle();
}

void Document::setVariable(const std::string& name, const std::string& value) {
    root_->setStyle(name, value);
}

void Document::addFont(const std::string& family, const Font& regular) {
    const auto face = std::make_shared<FontFace>(regular);
    families_[family] = {face, face};
    layoutDirty_ = true;
}

void Document::addFont(const std::string& family, const Font& regular, const Font& bold) {
    families_[family] = {std::make_shared<FontFace>(regular), std::make_shared<FontFace>(bold)};
    layoutDirty_ = true;
}

const FontFace& Document::face(const std::string& family, bool bold) const {
    const auto of = [bold](const Family& f) -> const FontFace& { return bold ? *f.bold : *f.regular; };
    for (std::string_view rest = family; !rest.empty();) {
        std::string_view name = rest.substr(0, rest.find(','));
        rest.remove_prefix(std::min(name.size() + 1, rest.size()));
        while (name.starts_with(' ')) name.remove_prefix(1);
        if (const auto it = families_.find(name); it != families_.end()) return of(it->second);
        if (name == "monospace") return *FontFace::defaultMono();
        if (name == "sans-serif" || name == "system-ui" || name == "Roboto") return of(defaultFamily_);
    }
    if (!family.empty() && !unknownFamilies_.contains(family)) {
        unknownFamilies_.insert(family);
        THREEPP_LOG(kLog, Warn) << "font-family: there is no '" << family << "', Document::addFont names one";
    }
    return of(defaultFamily_);
}

// ---- Every frame -------------------------------------------------------------------

void Document::setScale(std::optional<float> scale) {
    askedScale_ = scale;
    if (scale && !window_) setSize(width_, height_, *scale);
}

void Document::setSize(float width, float height, float scale) {
    if (width == width_ && height == height_ && scale == scale_) return;
    width_ = width;
    height_ = height;
    scale_ = scale;
    layoutDirty_ = true;
}

void Document::render(Renderer& renderer, std::optional<float> dt) {

    Vector4 viewport;
    renderer.getCurrentViewport(viewport);
    if (viewport.z < 1.f || viewport.w < 1.f) return;// minimised

    float scale = askedScale_.value_or(0.f);
    if (scale <= 0.f) {
        scale = 1.f;
        if (window_) {
            const auto size = window_->size();
            const float density = size.width() > 0 ? viewport.z / static_cast<float>(size.width()) : 1.f;
            scale = window_->contentScale() * (renderer.getRenderTarget() ? 1.f : density);
        }
    }
    setSize(viewport.z, viewport.w, scale);

    if (!dt) {
        const auto now = std::chrono::steady_clock::now();
        dt = lastFrame_ ? std::chrono::duration<float>(now - *lastFrame_).count() : 0.f;
        lastFrame_ = now;
    }
    renderer.renderUi(update(*dt));
}

void Document::setPopupsApart(bool apart) {
    if (apart == popupsApart_) return;
    popupsApart_ = apart;
    popupList_.clear();
    paintDirty_ = true;
}

void Document::renderPopups(Renderer& renderer) {
    if (!popupList_.primitives.empty()) renderer.renderUi(popupList_, true);
}

const DrawList& Document::update(float dt) {

    dt = std::clamp(dt, 0.f, 0.25f);// a breakpoint is not an animation
    time_ += dt;

    root_->advance(dt);
    updateTooltip(dt);
    if (drag_) scrollWhileDragging(dt);

    const ComputedStyle initial;
    const auto layOut = [&] {
        root_->computeStyle(initial, false);
        if (!layoutDirty_) return false;
        layoutDirty_ = false;
        Layout(width_ / scale_, height_ / scale_, root_->style_.layout.fontSize).run(*root_);
        ++counting_.layouts;
        return paintDirty_ = true;
    };
    const auto layOutPopups = [&] {
        if (popups_.empty() || popups_.back().measured) return;
        // Now that their size is known, they can keep clear of the edges.
        for (auto& p : popups_) p.measured = true;
        placePopups();
        layOut();
    };

    root_->computeStyle(initial, false);
    dropGone();
    placePopups();
    bool moved = layOut();
    layOutPopups();
    if (!anchors_.empty()) {
        placeAnchors();
        moved |= paintDirty_;
    }
    if (moved && pointerInside_) {
        // Something else may be under a pointer that has not moved.
        refreshHover();
        layOut();
        layOutPopups();
    }

    if (paintDirty_) {
        paintDirty_ = false;
        ++counting_.paints;
        // An atlas that filled up on the way started over, and took the glyphs
        // of the primitives already written with it.
        for (int attempt = 0; attempt < 3; ++attempt) {
            const unsigned int generation = list_.atlas->generation();
            list_.clear();
            list_.width = width_;
            list_.height = height_;
            Painter painter(list_, scale_);
            root_->paintTree(painter, {});
            if (popupsApart_) {
                popupList_.clear();
                popupList_.atlas = list_.atlas;
                popupList_.width = width_;
                popupList_.height = height_;
                Painter over(popupList_, scale_);
                for (Element* child : root_->paintOrder()) {
                    if (child->onTop_) child->paintTree(over, root_->translation());
                }
            }
            if (list_.atlas->generation() == generation) break;
        }
    }

    if (time_ - statsSince_ >= 1.0) {
        stats_ = counting_;
        counting_ = {};
        statsSince_ = time_;
        const std::function<size_t(const Element&)> count = [&](const Element& e) {
            size_t n = 1;
            for (const auto& c : e.children()) n += count(*c);
            return n;
        };
        stats_.elements = count(*root_);
    }
    stats_.primitives = list_.primitives.size();
    return list_;
}

// ---- Elements that follow the scene --------------------------------------------------

void Document::anchor(Element& element, const std::shared_ptr<Object3D>& object, const Camera& camera, const Vector3& offset) {

    anchor(element, [weak = std::weak_ptr<Object3D>(object), offset]() -> std::optional<Vector3> {
        const auto o = weak.lock();
        if (!o) return std::nullopt;
        for (const Object3D* up = o.get(); up; up = up->parent) {
            if (!up->visible) return std::nullopt;
        }
        Vector3 p = offset;
        o->updateWorldMatrix(true, false);
        return p.applyMatrix4(*o->matrixWorld); }, camera);
}

void Document::anchor(Element& element, const Vector3& point, const Camera& camera) {
    anchor(element, [point]() -> std::optional<Vector3> { return point; }, camera);
}

void Document::anchor(Element& element, std::function<std::optional<Vector3>()> position, const Camera& camera) {
    unanchor(element);
    element.setStyle("position: absolute; left: 0; top: 0");
    element.anchored_ = true;
    element.anchorHidden_ = true;// until it has been placed
    anchors_.push_back({element.weak_from_this(), std::move(position), &camera});
    layoutDirty_ = true;
}

void Document::unanchor(Element& element) {
    std::erase_if(anchors_, [&](const Anchor& a) { return a.element.lock().get() == &element; });
    element.anchored_ = element.anchorHidden_ = false;
    paintDirty_ = true;
}

void Document::placeAnchors() {

    std::erase_if(anchors_, [](const Anchor& a) { return a.element.expired(); });
    const Size view = size();
    for (const auto& a : anchors_) {
        const auto element = a.element.lock();
        auto p = a.position();
        bool hidden = !p;
        Vector2 at = element->anchorAt_;
        if (p) {
            p->applyMatrix4(a.camera->matrixWorldInverse);
            hidden = p->z >= 0.f;
            if (!hidden) {
                p->applyMatrix4(a.camera->projectionMatrix);
                at.set((p->x + 1.f) * 0.5f * view.w, (1.f - p->y) * 0.5f * view.h);
            }
        }
        // Less than a tenth of a pixel is not worth a new list.
        const bool moved = std::abs(at.x - element->anchorAt_.x) + std::abs(at.y - element->anchorAt_.y) > 0.1f / scale_;
        if (moved || hidden != element->anchorHidden_) {
            element->anchorAt_ = at;
            element->anchorHidden_ = hidden;
            paintDirty_ = true;
        }
    }
}

// Elements that were taken out or hidden some other way than by the document, and not
// put back since: there is nothing to type in, to finish or to answer any more.
void Document::dropGone() {

    const auto usable = [&](const Element& e) { return e.document() == this && shown(&e) && !e.disabled(); };
    if (const auto e = focused_.lock(); e && !usable(*e)) {
        if (e->document() == this) focus(nullptr);
        else {
            focused_.reset();
            if (!e->document() || e->document()->focused() != e.get()) e->setFlag(Element::Focused | Element::FocusVisible, false);
        }
    }
    if (const auto e = editing_.lock(); e && !usable(*e)) endEditIn(*e);
    for (size_t i = 0; i < popups_.size(); ++i) {
        if (popups_[i].element->document() != this) closePopupsFrom(i);
    }
    while (true) {
        const auto it = std::ranges::find_if(modals_, [&](const Modal& m) { return m.dialog->document() != this; });
        if (it == modals_.end()) return;
        const auto dialog = it->dialog;
        closeDialog(*dialog);
    }
}

// ---- Pointer --------------------------------------------------------------------------

Element* Document::hit(Element& e, const Vector2& point, const Vector2& outer) const {

    const Vector2 t = e.translation();
    const Vector2 shift{outer.x + t.x, outer.y + t.y};
    const Rect box{e.box_.x + shift.x, e.box_.y + shift.y, e.box_.w, e.box_.h};
    const bool inside = box.contains(point);
    if (!inside && e.style_.layout.overflow != Overflow::Visible) return nullptr;

    const auto order = e.paintOrder();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        if (Element* found = hit(**it, point, shift)) return found;
    }
    return inside && e.stopsPointer() ? &e : nullptr;
}

Element* Document::elementAt(const Vector2& point) const {
    return hit(*root_, point, {});
}

void Document::dispatch(InputEvent& event, Element& target) {

    event.position = pointer_;
    if (target.document() == this && !target.disabled()) target.send(event);
}

void Document::setHovered(Element* element) {

    std::vector<std::weak_ptr<Element>> path;
    for (Element* e = element; e && e != root_.get(); e = e->parent()) path.push_back(e->weak_from_this());

    const auto before = std::move(hovered_);
    hovered_ = path;

    const auto holds = [](const std::vector<std::weak_ptr<Element>>& list, const Element* e) {
        return std::ranges::any_of(list, [e](const auto& w) { return w.lock().get() == e; });
    };
    bool change = before.size() != path.size();
    for (const auto& w : before) {
        const auto e = w.lock();
        if (!e || holds(path, e.get())) continue;
        change = true;
        e->setFlag(Element::Hover, false);
        InputEvent event{InputEvent::Type::PointerLeave};
        dispatch(event, *e);
    }
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        const auto e = it->lock();
        if (!e || holds(before, e.get())) continue;
        change = true;
        e->setFlag(Element::Hover, true);
        InputEvent event{InputEvent::Type::PointerEnter};
        dispatch(event, *e);
    }
    if (change) restedFor_ = 0.f;
    updateCursor();
}

void Document::refreshHover() {
    if (!pressed_.lock() && sceneButtons_ == 0) setHovered(elementAt(pointer_));
}

void Document::updateCursor() {

    Cursor cursor = Cursor::Default;
    if (const auto e = pressed_.lock()) cursor = e->style_.cursor;
    else if (!hovered_.empty()) {
        if (const auto h = hovered_.front().lock()) cursor = h->style_.cursor;
    }
    if (cursor == cursor_) return;
    cursor_ = cursor;
    if (window_) window_->setCursorShape(shapeOf(cursor));
}

bool Document::wantsPointer() const {
    return buttons_ != 0 || (sceneButtons_ == 0 && !hovered_.empty());
}

bool Document::pointerMove(const Vector2& position, int mods) {

    const Vector2 delta{position.x - pointer_.x, position.y - pointer_.y};
    const bool moved = delta.x != 0.f || delta.y != 0.f;
    pointer_ = position;
    pointerInside_ = true;
    if (moved) restedFor_ = 0.f;

    if (sceneButtons_ != 0) return false;// the scene is being dragged

    if (drag_) {
        dragOver();
        return true;
    }
    if (const auto e = scrolling_.lock()) {
        const Rect box = e->bounds();
        if (scrollingX_) {
            const Rect thumb = e->scrollThumbX(box);
            const float track = box.w - 6.f - (e->maxScroll() > 0.5f ? 8.f : 0.f) - thumb.w;
            if (track > 0.f) e->scrollToX((position.x - scrollGrab_ - box.x - 3.f) / track * e->maxScrollX());
            return true;
        }
        const Rect thumb = e->scrollThumb(box);
        const float track = box.h - e->stuck_ - 6.f - thumb.h;
        if (track > 0.f) e->scrollTo((position.y - scrollGrab_ - box.y - e->stuck_ - 3.f) / track * e->maxScroll());
        return true;
    }

    InputEvent event{InputEvent::Type::PointerMove};
    event.delta = delta;
    event.mods = mods;
    if (const auto e = pressed_.lock()) {
        if (buttons_ == 1 && std::abs(position.x - pressPoint_.x) + std::abs(position.y - pressPoint_.y) >= kDragStart) {
            for (Element* up = e.get(); up; up = up->parent()) {
                if (!up->dragging_ || !up->dragging_->data || up->disabled()) continue;
                if (auto data = up->dragging_->data()) {
                    startDrag(std::move(*data));
                    return true;
                }
                break;
            }
        }
        dispatch(event, *e);
        return true;
    }
    Element* over = elementAt(position);
    const auto keep = over ? over->shared_from_this() : nullptr;
    setHovered(over);
    if (over) dispatch(event, *over);
    return over != nullptr;
}

bool Document::pointerLeave() {
    pointerInside_ = false;
    if (!pressed_.lock()) setHovered(nullptr);
    return false;
}

bool Document::pointerDown(int button, int mods) {

    restedFor_ = -1.0e6f;// no tooltip until the pointer moves again
    const auto target = [&] {
        Element* e = elementAt(pointer_);
        return e ? e->shared_from_this() : nullptr;
    }();

    if (!popups_.empty()) {
        size_t in = popups_.size();
        while (in > 0 && !within(target.get(), popups_[in - 1].element.get())) --in;
        if (in == 0) {
            // Outside the menu: that press closes it and does nothing else, unless it
            // is the right button's, which may open another.
            closePopup();
            if (button != 1 || !target) {
                buttons_ |= 1 << button;
                return true;
            }
        }
        // In one of several: those further on go, unless it is what opened them.
        if (in > 0 && in < popups_.size() && !within(target.get(), popups_[in].owner.lock().get())) closePopupsFrom(in);
    }
    if (!target) {
        sceneButtons_ |= 1 << button;
        focus(nullptr);
        setHovered(nullptr);
        return false;
    }

    buttons_ |= 1 << button;
    if (button == 0) {
        for (Element* e = target.get(); e; e = e->parent()) {
            const Rect thumb = e->scrollThumb(e->bounds());
            if (thumb.h > 0.f && Rect{thumb.x - 3.f, thumb.y, thumb.w + 6.f, thumb.h}.contains(pointer_)) {
                scrolling_ = e->weak_from_this();
                scrollingX_ = false;
                scrollGrab_ = pointer_.y - thumb.y;
                return true;
            }
            const Rect across = e->scrollThumbX(e->bounds());
            if (across.w > 0.f && Rect{across.x, across.y - 3.f, across.w, across.h + 6.f}.contains(pointer_)) {
                scrolling_ = e->weak_from_this();
                scrollingX_ = true;
                scrollGrab_ = pointer_.x - across.x;
                return true;
            }
        }
    }
    if (pressed_.lock()) return true;// a second button during a press
    pressed_ = target;
    pressedWith_ = button;
    pressPoint_ = pointer_;
    if (target->disabled()) return true;

    if (button == 0) {
        for (Element* e = target.get(); e && e != root_.get(); e = e->parent()) e->setFlag(Element::Active, true);
        Element* takes = target.get();
        while (takes && !takes->focusable()) takes = takes->parent();
        // A press inside a menu leaves the keyboard where it was.
        if (popups_.empty() || takes) focus(takes);
    }
    InputEvent event{InputEvent::Type::PointerDown};
    event.button = button;
    event.mods = mods;
    dispatch(event, *target);
    return true;
}

bool Document::pointerUp(int button, int mods) {

    const int bit = 1 << button;
    if (!(buttons_ & bit)) {
        sceneButtons_ &= ~bit;
        return false;
    }
    buttons_ &= ~bit;
    if (drag_) {
        if (buttons_ != 0) return true;
        const auto data = std::move(*drag_);
        const bool inScene = !elementAt(pointer_);
        cancelDrag();
        if (!drop(data) && inScene && dropInScene_) dropInScene_(data);
        setHovered(elementAt(pointer_));
        return true;
    }
    if (scrolling_.lock()) {
        scrolling_.reset();
        return true;
    }
    const auto pressed = pressed_.lock();
    if (pressed && button != pressedWith_) return true;// another one meanwhile
    pressed_.reset();
    if (!pressed) return true;

    for (Element* e = pressed.get(); e && e != root_.get(); e = e->parent()) e->setFlag(Element::Active, false);

    InputEvent up{InputEvent::Type::PointerUp};
    up.button = button;
    up.mods = mods;
    dispatch(up, *pressed);

    Element* over = pointerInside_ ? elementAt(pointer_) : nullptr;
    if (button == 0) {
        // The click is on what both the press and the release were on.
        Element* clicked = over;
        while (clicked && !within(pressed.get(), clicked)) clicked = clicked->parent();
        if (clicked && clicked != root_.get()) {
            const auto keep = clicked->shared_from_this();
            InputEvent click{InputEvent::Type::Click};
            click.mods = mods;
            dispatch(click, *keep);
            if (lastClicked_.lock() == keep && time_ - lastClick_ < kDoubleClick) {
                InputEvent twice{InputEvent::Type::DoubleClick};
                twice.mods = mods;
                dispatch(twice, *keep);
                lastClick_ = -1.0;
            } else {
                lastClick_ = time_;
            }
            lastClicked_ = keep;
        }
    }
    setHovered(pointerInside_ ? elementAt(pointer_) : nullptr);
    return true;
}

bool Document::wheel(const Vector2& delta, int mods) {

    if (sceneButtons_ != 0) return false;
    Element* target = elementAt(pointer_);
    // Nothing moves away from under an open menu.
    if (!popups_.empty() && std::ranges::none_of(popups_, [&](const Popup& p) { return within(target, p.element.get()); })) return true;
    if (!target) return false;

    const auto keep = target->shared_from_this();
    InputEvent event{InputEvent::Type::Wheel};
    event.delta = delta;
    event.mods = mods;
    dispatch(event, *keep);
    if (event.handled || event.stopped) return true;

    // To the side with Shift, or with what can be tilted or swiped that way.
    const bool shift = (mods & InputEvent::Shift) && delta.x == 0.f;
    const float across = shift ? delta.y : delta.x;
    bool side = false;
    for (Element* e = keep.get(); e && across != 0.f; e = e->parent()) {
        if (e->style_.layout.overflow != Overflow::Scroll || e->maxScrollX() <= 0.f) continue;
        side = true;// this is the one, at its end or not
        e->scrollToX(e->sideTarget_ - across * kWheelStep, true);
        break;
    }
    if (shift && side) return true;
    for (Element* e = keep.get(); e; e = e->parent()) {
        if (e->style_.layout.overflow != Overflow::Scroll) continue;
        const float to = std::clamp(e->scrollTarget_ - delta.y * kWheelStep, 0.f, e->maxScroll());
        if (to == e->scrollTarget_) continue;// at its end: what it is in goes on
        e->scrollTo(to, true);
        break;
    }
    return true;// the scene behind a panel does not zoom, scrolled or not
}

// ---- Keyboard -------------------------------------------------------------------------

bool Document::wantsKeyboard() const {
    const auto e = focused_.lock();
    return !popups_.empty() || !modals_.empty() || (e && e->takesText());
}

void Document::focus(Element* element, bool byKeyboard) {

    if (element && (!element->focusable() || element->disabled() || element->document() != this)) element = nullptr;
    const auto keep = element ? element->shared_from_this() : nullptr;
    const auto before = focused_.lock();
    if (element && element->usesKeys()) byKeyboard = true;
    if (before.get() == element) {
        if (element) element->setFlag(Element::FocusVisible, byKeyboard);
        return;
    }
    if (element) focused_ = element->weak_from_this();
    else focused_.reset();
    // (Focused: not one that is only about to get the focus, when its Blur handler asks for another)
    if (before && before->is(Element::Focused)) {
        before->setFlag(Element::Focused | Element::FocusVisible, false);
        InputEvent event{InputEvent::Type::Blur};
        dispatch(event, *before);
        // Who heard of it may have given the focus to another, or taken the element out.
        if (focused_.lock() != keep) return;
        if (element && element->document() != this) {
            focused_.reset();
            return;
        }
    }
    if (element) {
        element->setFlag(Element::Focused, true);
        element->setFlag(Element::FocusVisible, byKeyboard);
        element->scrollIntoView();
        InputEvent event{InputEvent::Type::Focus};
        dispatch(event, *keep);
    }
}

void Document::moveFocus(int direction) {

    std::vector<Element*> stops;
    const std::function<void(Element&)> collect = [&](Element& e) {
        if (!e.visible_ || e.style_.layout.display == Display::None || e.anchorHidden_) return;
        if (e.focusable() && !e.disabled()) stops.push_back(&e);
        for (const auto& c : e.children_) collect(*c);
    };
    collect(!popups_.empty() ? *popups_.back().element : !modals_.empty() ? *modals_.back().backdrop
                                                                          : *root_);
    if (stops.empty()) return;
    const auto n = static_cast<int>(stops.size());
    const auto it = std::ranges::find(stops, focused_.lock().get());
    const int at = it == stops.end() ? (direction > 0 ? -1 : 0) : static_cast<int>(it - stops.begin());
    focus(stops[((at + direction) % n + n) % n], true);
}

bool Document::key(Key key, bool down, int mods) {

    InputEvent event{down ? InputEvent::Type::KeyDown : InputEvent::Type::KeyUp};
    event.key = key;
    event.mods = mods;

    if (down && drag_ && key == Key::ESCAPE) {
        cancelDrag();
        return true;
    }
    if (down && !popups_.empty()) {
        if (key == Key::ESCAPE) {
            closePopupsFrom(popups_.size() - 1);
            return true;
        }
        dispatch(event, *popups_.back().element);// a menu is walked with the arrows
        if (event.handled || event.stopped) return true;
    }
    const auto held = !modals_.empty() ? modals_.back().dialog : nullptr;
    const auto target = focused_.lock();
    if (!target) {
        if (down && held && key == Key::TAB) moveFocus(mods & InputEvent::Shift ? -1 : 1);
        else if (down && held) held->answer(key);
        return down && wantsKeyboard();
    }
    // A button last used with the pointer does not answer to the space bar:
    // that key may well be the scene's.
    if (target->is(Element::FocusVisible) || !popups_.empty() || held) dispatch(event, *target);

    if (!down) return false;// whoever heard the press hears the release
    if (event.handled || event.stopped) return true;

    if (key == Key::TAB) {
        moveFocus(mods & InputEvent::Shift ? -1 : 1);
        return true;
    }
    if (held && held->answer(key)) return true;
    if (key == Key::ESCAPE && target->is(Element::FocusVisible)) {
        focus(nullptr);
        return true;
    }
    return wantsKeyboard();
}

bool Document::text(char32_t character) {

    const auto target = focused_.lock();
    if (!target || !target->takesText()) return wantsKeyboard();
    InputEvent event{InputEvent::Type::Text};
    event.character = character;
    dispatch(event, *target);
    return true;
}

// ---- Popups ------------------------------------------------------------------------------

void Document::openPopup(std::shared_ptr<Element> popup, Element& owner, PopupSide side) {

    size_t in = popups_.size();
    while (in > 0 && !within(&owner, popups_[in - 1].element.get())) --in;
    closePopupsFrom(in);
    popup->onTop_ = true;
    root_->append(popup);
    popups_.push_back({std::move(popup), owner.weak_from_this(), true, side, {}});
    placePopups();
}

void Document::openPopup(std::shared_ptr<Element> popup, const Vector2& at) {

    closePopup();
    popup->onTop_ = true;
    root_->append(popup);
    popups_.push_back({std::move(popup), {}, false, PopupSide::Below, at});
    placePopups();
}

void Document::closePopupsFrom(size_t index) {
    while (popups_.size() > index) {
        const auto popup = std::move(popups_.back().element);
        popups_.pop_back();
        popup->remove();
    }
}

void Document::closePopup() { closePopupsFrom(0); }

void Document::closePopupsOf(const Element& owner) {
    for (size_t i = 0; i < popups_.size(); ++i) {
        if (!within(popups_[i].owner.lock().get(), &owner)) continue;
        closePopupsFrom(i);
        return;
    }
}

Element* Document::popupOf(const Element& owner) const {
    for (const auto& p : popups_) {
        if (p.owned && p.owner.lock().get() == &owner) return p.element.get();
    }
    return nullptr;
}

Element* Document::popupOwner(const Element& popup) const {
    for (const auto& p : popups_) {
        if (p.element.get() == &popup) return p.owner.lock().get();
    }
    return nullptr;
}

void Document::placePopups() {

    const Size view = size();
    for (size_t i = 0; i < popups_.size(); ++i) {
        const auto& p = popups_[i];
        Element& e = *p.element;
        const Size own{e.box_.w, e.box_.h};
        // Measured at the left edge, where it is not narrowed by what is left of the room.
        const auto setLeft = [&](float x) { e.setStyle("left", px(p.measured ? x : 0.f)); };
        if (!p.owned) {
            const bool fits = p.at.y + own.h <= view.h;
            setLeft(std::clamp(p.at.x, 0.f, std::max(0.f, view.w - own.w)));
            e.setStyle("top", px(fits ? p.at.y : std::max(0.f, p.at.y - own.h)));
            e.setStyle("max-height", px(std::max(40.f, view.h - 8.f)));
            continue;
        }
        const auto owner = p.owner.lock();
        if (!owner || owner->document() != this || !shown(owner.get())) {
            closePopupsFrom(i);
            return;
        }
        const Rect at = owner->bounds();
        if (p.side == PopupSide::Beside) {
            // Beside all of the menu that its owner is in.
            const Rect edge = i > 0 ? popups_[i - 1].element->bounds() : at;
            const bool right = edge.right() + own.w - 2.f <= view.w || edge.x < own.w;
            setLeft(right ? edge.right() - 2.f : edge.x - own.w + 2.f);
            e.setStyle("top", px(std::clamp(at.y - 5.f, 0.f, std::max(0.f, view.h - own.h))));
            e.setStyle("max-height", px(std::max(40.f, view.h - 8.f)));
            continue;
        }
        const float under = view.h - at.bottom(), above = at.y;
        const bool below = under >= std::min(220.f, above);
        setLeft(std::clamp(at.x, 0.f, std::max(0.f, view.w - std::max(at.w, own.w))));
        e.setStyle("min-width", px(at.w));
        e.setStyle("top", below ? px(at.bottom() + 4.f) : "");
        e.setStyle("bottom", below ? "" : px(view.h - at.y + 4.f));
        const float most = dynamic_cast<const Menu*>(&e) ? view.h : 320.f;
        e.setStyle("max-height", px(std::max(40.f, std::min(most, (below ? under : above) - 10.f))));
    }
}

// ---- Menus and dialogs --------------------------------------------------------------------

Menu& Document::openMenu(const std::function<void(Menu&)>& fill) { return openMenu(fill, pointer_); }

Menu& Document::openMenu(const std::function<void(Menu&)>& fill, const Vector2& at) {
    auto menu = std::make_shared<Menu>();
    if (fill) fill(*menu);
    Menu& out = *menu;
    if (!menu->children().empty()) openPopup(std::move(menu), at);
    else closePopup();
    return out;
}

Dialog& Document::openDialog(const std::string& title) {
    const auto dialog = std::make_shared<Dialog>(title);
    openDialog(dialog);
    return *dialog;
}

void Document::openDialog(const std::shared_ptr<Dialog>& dialog) {

    if (std::ranges::any_of(modals_, [&](const Modal& m) { return m.dialog == dialog; })) return;

    closePopup();
    cancelDrag();
    auto backdrop = std::make_shared<Element>("backdrop");
    backdrop->append(dialog);
    backdrop->onTop_ = true;
    modals_.push_back({backdrop, dialog, focused_});
    focus(nullptr);
    root_->append(std::move(backdrop));
    setHovered(nullptr);
}

void Document::closeDialog(Dialog& dialog) {

    const auto it = std::ranges::find_if(modals_, [&](const Modal& m) { return m.dialog.get() == &dialog; });
    if (it == modals_.end()) return;
    const bool top = it + 1 == modals_.end();
    const Modal modal = std::move(*it);
    modals_.erase(it);
    closePopup();
    modal.backdrop->remove();
    if (top) focus(modal.focusBefore.lock().get());
}

Dialog* Document::dialog() const { return modals_.empty() ? nullptr : modals_.back().dialog.get(); }

// ---- Edits ---------------------------------------------------------------------------------

void Document::beginEdit(Element& element) {

    if (editing_.lock().get() == &element) return;
    if (const auto before = editing_.lock()) endEditIn(*before);
    editing_ = element.weak_from_this();
    InputEvent event{InputEvent::Type::EditBegin};
    element.send(event);
}

void Document::endEditIn(const Element& element) {

    const auto edited = editing_.lock();
    if (!edited || !within(edited.get(), &element)) return;
    editing_.reset();
    InputEvent event{InputEvent::Type::EditEnd};
    edited->send(event);
}

// ---- Dragging things -------------------------------------------------------------------------

void Document::startDrag(DragData data) {

    cancelDrag();
    closePopup();
    if (const auto pressed = pressed_.lock()) {
        for (Element* e = pressed.get(); e && e != root_.get(); e = e->parent()) e->setFlag(Element::Active, false);
        pressed_.reset();
    }
    setHovered(nullptr);
    drag_ = std::move(data);
    dragGhost_ = std::make_shared<Element>("ghost");
    dragGhost_->setText(drag_->label);
    dragGhost_->setVisible(!drag_->label.empty());
    dragGhost_->onTop_ = true;
    root_->append(dragGhost_);
    dragOver();
}

void Document::cancelDrag() {
    if (const auto marked = dropOn_.lock()) marked->removeClass("ui-drop");
    dropOn_.reset();
    if (dragGhost_) dragGhost_->remove();
    dragGhost_.reset();
    drag_.reset();
}

std::pair<Element*, const Element::DropTarget*> Document::dropTarget(const DragData& data) const {

    for (Element* e = elementAt(pointer_); e; e = e->parent()) {
        if (!e->dragging_ || e->disabled()) continue;
        for (const auto& target : e->dragging_->targets) {
            if (target.kind == data.kind && (!target.accepts || target.accepts(data))) return {e, &target};
        }
    }
    return {};
}

void Document::dragOver() {

    dragGhost_->setStyle("left", px(pointer_.x + 14.f));
    dragGhost_->setStyle("top", px(pointer_.y + 10.f));
    Element* target = dropTarget(*drag_).first;
    Element* mark = target ? target->dropMark() : nullptr;
    const auto marked = dropOn_.lock();
    if (marked.get() == mark) return;
    if (marked) marked->removeClass("ui-drop");
    dropOn_.reset();
    if (!mark) return;
    mark->addClass("ui-drop");
    dropOn_ = mark->weak_from_this();
}

void Document::scrollWhileDragging(float dt) {

    constexpr float kEdge = 24.f, kSpeed = 420.f;
    for (Element* e = elementAt(pointer_); e; e = e->parent()) {
        if (e->style_.layout.overflow != Overflow::Scroll || e->maxScroll() <= 0.f) continue;
        const Rect box = e->bounds();
        const float by = pointer_.y < box.y + kEdge ? -1.f : pointer_.y > box.bottom() - kEdge ? 1.f
                                                                                              : 0.f;
        if (by != 0.f) {
            e->scrollTo(e->scroll_ + by * kSpeed * dt);
            dragOver();
        }
        return;
    }
}

bool Document::drop(const DragData& data) {

    const auto [element, target] = dropTarget(data);
    if (!element) return false;
    const auto keep = element->shared_from_this();
    const auto take = target->drop;// what it does may change the targets
    take(data);
    return true;
}

// ---- Tooltips --------------------------------------------------------------------------------

namespace {

    // The topmost element at `point` in `e` whose text is cut short, the pointer or not.
    const Element* cutAt(const Element& e, const Vector2& point) {
        const auto& children = e.children();
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
            if (!(*it)->visible() || !(*it)->bounds().contains(point)) continue;
            if (const Element* found = cutAt(**it, point)) return found;
            break;
        }
        return e.cut() ? &e : nullptr;
    }

}// namespace

void Document::updateTooltip(float dt) {

    Element* about = nullptr;
    for (const auto& w : hovered_) {
        const auto e = w.lock();
        if (e && !e->tooltip().empty()) {
            about = e.get();
            break;
        }
    }
    // Without one of its own, a text that is cut short shows all of itself: a name in a
    // narrow row, the choice in a dropdown.
    std::string text = about ? about->tooltip() : std::string{};
    if (!about && !hovered_.empty()) {
        if (const auto under = hovered_.front().lock()) {
            if (const Element* cut = cutAt(*under, pointer_)) {
                about = under.get();
                text = cut->shownText();
            }
        }
    }
    // With a menu open, only what is in it has one.
    const bool covered = about && !popups_.empty() && std::ranges::none_of(popups_, [&](const Popup& p) { return within(about, p.element.get()); });
    if (!about || covered || pressed_.lock() || drag_ || !pointerInside_) {
        if (tooltip_ && tooltip_->parent()) tooltip_->remove();
        return;
    }
    const bool shown = tooltip_ && tooltip_->parent();
    restedFor_ += dt;
    if (!shown && restedFor_ < kTooltipDelay) return;
    if (!tooltip_) {
        tooltip_ = std::make_shared<Element>("tooltip");
        tooltip_->onTop_ = true;
    }
    if (shown && tooltip_->text() == text) return;// stays where it came up

    tooltip_->setText(text);
    const Size view = size();
    const bool left = pointer_.x < view.w * 0.6f, above = pointer_.y > view.h * 0.75f;
    tooltip_->setStyle("left", left ? px(pointer_.x + 12.f) : "");
    tooltip_->setStyle("right", left ? "" : px(view.w - pointer_.x + 6.f));
    tooltip_->setStyle("top", above ? "" : px(pointer_.y + 18.f));
    tooltip_->setStyle("bottom", above ? px(view.h - pointer_.y + 8.f) : "");
    if (!shown) root_->append(tooltip_);
}

std::string Document::clipboard() const {
    return window_ ? window_->clipboardText() : ownClipboard_;
}

bool Document::setClipboard(const std::string& text) {
    if (window_) return window_->setClipboardText(text);
    ownClipboard_ = text;
    return true;
}

// ---- From the window ----------------------------------------------------------------------

Vector2 Document::fromWindow(const Vector2& position) const {
    const auto size = window_->size();
    if (size.width() <= 0 || size.height() <= 0) return position;
    return {position.x / static_cast<float>(size.width()) * width_ / scale_,
            position.y / static_cast<float>(size.height()) * height_ / scale_};
}

int Document::heldMods(const PeripheralsEventSource& window) {
    int mods = 0;
    if (window.isKeyHeld(Key::LEFT_SHIFT)) mods |= InputEvent::Shift;
    if (window.isKeyHeld(Key::LEFT_CONTROL)) mods |= InputEvent::Control;
    if (window.isKeyHeld(Key::LEFT_ALT)) mods |= InputEvent::Alt;
    return mods;
}

bool Document::onMouseDown(int button, const Vector2& pos) {
    const int mods = heldMods(*window_);
    pointerMove(fromWindow(pos), mods);
    return pointerDown(button, mods);
}

bool Document::onMouseUp(int button, const Vector2& pos) {
    const int mods = heldMods(*window_);
    pointerMove(fromWindow(pos), mods);
    return pointerUp(button, mods);
}

bool Document::onMouseMove(const Vector2& pos) { return pointerMove(fromWindow(pos), heldMods(*window_)); }

bool Document::onMouseWheel(const Vector2& delta) { return wheel(delta, heldMods(*window_)); }

void Document::onMouseLost() { pointerLeave(); }

bool Document::onKey(const KeyEvent& event, bool down) { return key(event.key, down, event.mods); }

bool Document::onText(char32_t character) { return text(character); }
