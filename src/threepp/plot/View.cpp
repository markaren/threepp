#include "threepp/plot/View.hpp"

#include "Internal.hpp"
#include "ViewImpl.hpp"

#include "threepp/ui/Menu.hpp"
#include "threepp/utils/WebDownload.hpp"

#include <filesystem>

using namespace threepp;
using namespace threepp::plot;
using threepp::ui::InputEvent;

namespace {

    // A variable of the stylesheet, as a colour.
    Rgba variable(const ui::ComputedStyle& style, const std::string& name, const Rgba& otherwise) {
        if (!style.variables) return otherwise;
        const auto it = style.variables->find(name);
        if (it == style.variables->end()) return otherwise;
        return Rgba::parse(it->second).value_or(otherwise);
    }

    void drawReading(Pen& pen, const Theme& theme, const Reading& r, const Vector2& at, const Rect& room) {

        if (r.rows.empty()) return;
        const float fs = theme.fontSize, size = fs * 0.92f, line = fs * 1.5f, pad = fs * 0.7f;
        constexpr size_t most = 14;
        const size_t count = std::min(r.rows.size(), most);
        float values = 0.f, labels = 0.f;
        bool keyed = false;
        for (size_t i = 0; i < count; ++i) {
            values = std::max(values, pen.textWidth(r.rows[i].value, size, true));
            labels = std::max(labels, pen.textWidth(r.rows[i].label, size));
            keyed = keyed || r.rows[i].color.a > 0.f;
        }
        const float key = keyed ? 18.f : 0.f, gap = labels > 0.f ? 10.f : 0.f;
        const float w = std::max(key + labels + gap + values, pen.textWidth(r.head, size)) + 2.f * pad;
        const float h = static_cast<float>(count) * line + (r.head.empty() ? 0.f : line) + 1.4f * pad;
        float x = at.x + 16.f, y = at.y - h - 10.f;
        if (x + w > room.right() - 2.f) x = at.x - 16.f - w;
        if (y < room.y + 2.f) y = std::min(at.y + 18.f, room.bottom() - h - 2.f);
        x = std::max(x, room.x + 2.f);

        const Rgba ground = theme.background.mix(theme.text, isDark(theme) ? 0.09f : 0.f).withAlpha(0.97f);
        pen.shadow({x, y, w, h}, 6.f, 18.f, {0, 0, 0, isDark(theme) ? 0.5f : 0.2f});
        pen.box({x, y, w, h}, ground, {6, 6, 6, 6}, theme.text.faded(0.14f), 1.f);
        float row = y + 0.7f * pad + line * 0.5f;
        if (!r.head.empty()) {
            pen.text(r.head, x + pad, row + size * 0.35f, size, theme.muted);
            row += line;
        }
        for (size_t i = 0; i < count; ++i) {
            const auto& e = r.rows[i];
            if (e.color.a > 0.f) {
                switch (e.kind) {
                    case LegendKey::Kind::Line: pen.stroke({{x + pad, row}, {x + pad + 10.f, row}}, 2.5f, e.color.withAlpha(1.f)); break;
                    case LegendKey::Kind::Dot: pen.marker(Marker::Circle, {x + pad + 5.f, row}, 4.f, e.color.withAlpha(1.f)); break;
                    case LegendKey::Kind::Box: pen.box({x + pad, row - 4.5f, 9.f, 9.f}, e.color.withAlpha(1.f), {2, 2, 2, 2}); break;
                }
            }
            pen.text(e.label, x + pad + key, row + size * 0.35f, size, theme.muted);
            pen.text(e.value, x + w - pad, row + size * 0.35f, size, theme.text, Align::Right, true);
            row += line;
        }
    }

    // What the marks of a figure hold, as a table for a spreadsheet.
    std::string table(const FigureState& figure) {
        std::string out;
        const auto number = [](double v) {
            char text[32];
            std::snprintf(text, sizeof(text), "%.9g", v);
            return std::string(text);
        };
        for (const auto& a : figure.axes) {
            for (const auto& m : a->marks) {
                if (const auto* s = dynamic_cast<const Series*>(m.get())) {
                    const auto *ofX = drawn(*m).names(true), *names = ofX ? ofX : drawn(*m).names(false);
                    out += (a->x.label.empty() ? "x" : a->x.label) + "\t" + (s->label().empty() ? (a->y.label.empty() ? "y" : a->y.label) : s->label()) + "\n";
                    for (size_t i = 0; i < s->size(); ++i) out += (names && i < names->size() ? (*names)[i] : number(s->xs()[i])) + "\t" + number(s->ys()[i]) + "\n";
                    out += "\n";
                } else if (const auto* path = dynamic_cast<const Series3*>(m.get())) {
                    for (const auto* axis : {&a->x, &a->y, &a->z}) out += (axis->label.empty() ? (axis == &a->x ? "x" : axis == &a->y ? "y" : "z") : axis->label) + (axis == &a->z ? "\n" : "\t");
                    for (size_t i = 0; i < path->size(); ++i) out += number(path->xs()[i]) + "\t" + number(path->ys()[i]) + "\t" + number(path->zs()[i]) + "\n";
                    out += "\n";
                } else if (const auto* f = dynamic_cast<const Field*>(m.get())) {
                    const Grid& g = f->grid();
                    for (int j = 0; j < g.rows; ++j) {
                        for (int i = 0; i < g.cols; ++i) out += (i ? "\t" : "") + number(g.at(i, j));
                        out += "\n";
                    }
                    out += "\n";
                }
            }
        }
        return out;
    }

}// namespace

// ---- View::Impl -------------------------------------------------------------------------

AxesState* View::Impl::axesAt(const Vector2& p) const {
    for (const auto& a : state->axes) {
        if (a->layout.cell.contains(p)) return a.get();
    }
    return nullptr;
}

std::optional<size_t> View::Impl::legendAt(const AxesState& a, const Vector2& p) const {
    for (const auto& [rect, mark] : a.layout.legend) {
        if (rect.contains(p) && mark < a.marks.size()) return mark;
    }
    return std::nullopt;
}

void View::Impl::aim(AxesState& a, bool ofX, const Range& to, bool home) {
    const Scale& now = ofX ? a.layout.x : a.layout.y;
    state->tied(a, ofX, [&](AxisState& axis) {
        if (!axis.zoomed || !homes.contains(&axis)) homes[&axis] = axis.zoomed.value_or(Range{now.lo, now.hi});
        auto it = std::find_if(moves.begin(), moves.end(), [&](const Move& m) { return m.axis == &axis; });
        if (it == moves.end()) {
            // The other axes that are tied may have turned the other way.
            moves.push_back({&axis, axis.zoomed.value_or(Range{now.lo, now.hi}), axis.zoomed.value_or(Range{now.lo, now.hi}), false, now.log});
            it = moves.end() - 1;
            axis.zoomed = it->now;
        }
        it->to = to;
        it->home = home;
    });
}

void View::Impl::set(AxesState& a, bool ofX, const Range& to) {
    const Scale& now = ofX ? a.layout.x : a.layout.y;
    state->tied(a, ofX, [&](AxisState& axis) {
        if (!axis.zoomed || !homes.contains(&axis)) homes[&axis] = axis.zoomed.value_or(Range{now.lo, now.hi});
        std::erase_if(moves, [&](const Move& m) { return m.axis == &axis; });
        axis.zoomed = to;
    });
}

void View::Impl::zoom(AxesState& a, const Vector2& at, float by, bool onlyX) {

    const auto& l = a.layout;
    if (a.is3d()) {
        View3 v = a.turned.value_or(a.view);
        v.zoom = std::clamp(v.zoom / by, 0.3, 12.0);
        a.turned = v;
        return;
    }
    if (a.isBare() || a.polar) return;
    const bool under = at.y > l.area.bottom(), beside = at.x < l.area.x;
    for (const bool ofX : {true, false}) {
        if (ofX ? beside && !under : under || onlyX) continue;
        if (a.names(ofX)) continue;
        // About the pointer, and further along the way it is already going.
        Scale s = ofX ? l.x : l.y;
        const double p = std::clamp((ofX ? at.x - s.from : at.y - s.from) / (s.to - s.from), 0.f, 1.f);
        for (const auto& m : moves) {
            if (m.axis == &(ofX ? a.x : a.y) && !m.home) {
                s.lo = m.to.first;
                s.hi = m.to.second;
            }
        }
        const Range to{s.value(p - p * by), s.value(p + (1 - p) * by)};
        const double size = std::max(std::abs(to.first), std::abs(to.second));
        if (std::abs(to.second - to.first) < 1.0e-9 * size || !std::isfinite(to.first + to.second)) continue;
        aim(a, ofX, to, false);
    }
}

void View::Impl::reset(AxesState& a) {
    if (a.is3d()) {
        a.turned.reset();
        return;
    }
    for (const bool ofX : {true, false}) {
        state->tied(a, ofX, [&](AxisState& axis) {
            if (!axis.zoomed) return;
            const auto home = homes.find(&axis);
            if (home == homes.end()) {
                axis.zoomed.reset();
                return;
            }
            std::erase_if(moves, [&](const Move& m) { return m.axis == &axis; });
            moves.push_back({&axis, *axis.zoomed, home->second, true, axis.kind == ScaleKind::Log});
        });
    }
}

bool View::Impl::animate(float dt) {

    if (moves.empty()) return false;
    const double k = 1 - std::exp(-16.0 * dt);
    for (auto& m : moves) {
        if (!m.axis->zoomed) {// the program has set other limits meanwhile
            homes.erase(m.axis);
            m.done = true;
            continue;
        }
        const auto step = [&](double from, double to) { return m.log && from > 0 && to > 0 ? from * std::pow(to / from, k) : from + (to - from) * k; };
        m.now = {step(m.now.first, m.to.first), step(m.now.second, m.to.second)};
        const double span = std::abs(m.to.second - m.to.first);
        const bool there = std::abs(m.now.first - m.to.first) + std::abs(m.now.second - m.to.second) < 0.002 * span;
        if (there) m.now = m.to;
        m.axis->zoomed = m.now;
        if (there && m.home) {// follows its data again
            m.axis->zoomed.reset();
            homes.erase(m.axis);
        }
        m.done = there;
    }
    std::erase_if(moves, [](const Move& m) { return m.done; });
    return true;
}

// ---- View ----------------------------------------------------------------------------------

View::View(Figure figure): Element("figure"), figure_(std::move(figure)), impl_(std::make_unique<Impl>()) {

    impl_->state = figure_.figure();
    setContextMenu([this](ui::Menu& menu) {
        const auto save = [this](const char* ending) {
            return [this, ending] {
                // Named for the figure, where the program runs.
                std::string name;
                for (const char c : impl_->state->options.title) {
                    if (std::isalnum(static_cast<unsigned char>(c))) name += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    else if (!name.empty() && name.back() != '_') name += '_';
                }
                while (!name.empty() && name.back() == '_') name.pop_back();
                const auto file = std::filesystem::path(name.empty() ? "plot" : name).replace_extension(ending);
                try {
                    figure_.save(file);
#ifdef __EMSCRIPTEN__
                    // The page's own files are in its memory: the visitor gets a download.
                    const bool offered = web::offerDownload(file);
                    std::error_code ignored;
                    std::filesystem::remove(file, ignored);
                    impl_->say(offered ? "Downloading " + file.string() : "Could not save " + file.string());
#else
                    const auto where = std::filesystem::absolute(file).u8string();
                    impl_->say("Saved " + std::string(where.begin(), where.end()));
#endif
                } catch (const std::exception& e) {
                    impl_->say(e.what());
                }
                markForPaint();
            };
        };
        menu.item("Save as PNG", save(".png"));
        menu.item("Save as SVG", save(".svg"));
        menu.item("Save as PDF", save(".pdf"));
        menu.item("Copy the data", [this] {
            const std::string data = table(*impl_->state);
            if (data.empty()) impl_->say("Nothing here can be copied");
            else impl_->say(document() && document()->setClipboard(data) ? "Copied" : "Could not copy");
            markForPaint();
        });
        menu.item("Show everything", [this] {
            for (const auto& a : impl_->state->axes) impl_->reset(*a);
            markForPaint();
        });
    });
}

View::~View() = default;

ui::Size View::measure(float maxWidth) {
    const float w = std::min(maxWidth, figure_.width());
    return {w, figure_.height() * w / std::max(1.f, figure_.width())};
}

void View::update(float dt) {
    if (const size_t now = figure_.version(); now != impl_->shown) {
        impl_->shown = now;
        markForPaint();
    }
    if (impl_->animate(dt)) markForPaint();
    if (impl_->sayFor > 0.f) {
        impl_->sayFor -= dt;
        if (impl_->sayFor <= 0.f) markForPaint();
    }
}

void View::paint(Painter& painter, const Rect& content) {

    if (content.w < 8.f || content.h < 8.f) return;
    auto& im = *impl_;
    const auto pen = makePainterPen(painter);

    Theme theme = im.state->theme();
    const bool own = im.standalone || im.state->options.theme.has_value();
    if (!own) {
        // The interface's colours, and the series that go with them.
        const Rgba text = style().looks.color;
        theme = luminance(text) > 0.25f ? Theme::dark() : Theme::light();
        theme.text = text;
        theme.muted = variable(style(), "--muted", theme.muted);
        theme.background = variable(style(), "--surface", theme.background).withAlpha(1.f);
        theme.grid = theme.background.mix(text, 0.10f);
        theme.axis = theme.background.mix(text, 0.32f);
        theme.middle = theme.background.mix(text, 0.12f);
        theme.fontSize = style().layout.fontSize;
        theme.titleSize = theme.fontSize * 1.3f;
    }

    std::optional<FigureState::Highlight> highlight;
    if (im.pointer && im.drag == Impl::Drag::None) {
        if (const auto* a = im.axesAt(*im.pointer)) {
            if (const auto mark = im.legendAt(*a, *im.pointer); mark && a->marks[*mark]->visible()) highlight = FigureState::Highlight{a, *mark};
        }
    }
    painter.pushClip(content);
    im.state->draw(*pen, theme, content, highlight, own);

    // ---- What is at the pointer ----
    if (im.pointer && !highlight && im.drag == Impl::Drag::None) {
        if (auto* a = im.axesAt(*im.pointer); a && (a->layout.area.contains(*im.pointer) || a->isBare())) {
            Reading r;
            if (a->is3d()) {
                readSpace(*a, theme, *im.pointer, r);
            } else {
                const Pick pick = a->pick(*im.pointer);
                const auto slots = a->slots();
                for (size_t i = 0; i < a->marks.size(); ++i) {
                    if (a->marks[i]->visible()) drawn(*a->marks[i]).read(a->frame(*pen, theme, i, slots[i]), pick, r);
                }
            }
            if (r.line) pen->box({std::round(*r.line) - 0.5f, a->layout.area.y, 1.f, a->layout.area.h}, theme.muted.faded(0.7f));
            if (r.box) pen->box(r.box->inset(-1.f), theme.text.faded(0.08f), {4, 4, 4, 4}, theme.text.faded(0.8f), 1.5f);
            for (const auto& [at, color] : r.dots) pen->marker(Marker::Circle, at, 4.5f, color, 2.f, theme.text);
            drawReading(*pen, theme, r, *im.pointer, content);
        }
    }
    if (im.drag == Impl::Drag::Box && im.pointer && im.grabbed) {
        const Rect area = im.grabbed->layout.area;
        const Rect box = Rect{std::min(im.from.x, im.pointer->x), std::min(im.from.y, im.pointer->y), std::abs(im.from.x - im.pointer->x), std::abs(im.from.y - im.pointer->y)}.intersect(area);
        pen->box(box, theme.series.front().faded(0.15f), {}, theme.series.front(), 1.f);
    }
    if (im.sayFor > 0.f) {
        const float size = theme.fontSize, w = pen->textWidth(im.said, size) + 24.f;
        const Rect box{content.center().x - 0.5f * w, content.bottom() - size * 3.4f, w, size * 2.2f};
        pen->box(box, theme.text, {6, 6, 6, 6});
        pen->text(im.said, box.center().x, box.center().y + size * 0.35f, size, theme.background, Align::Center);
    }
    painter.popClip();
}

void View::handle(InputEvent& event) {

    auto& im = *impl_;
    using Type = InputEvent::Type;
    using Drag = Impl::Drag;

    switch (event.type) {

        case Type::PointerLeave:
            if (im.drag == Drag::None) im.pointer.reset();
            markForPaint();
            break;

        case Type::PointerEnter:
        case Type::PointerMove: {
            im.pointer = event.position;
            AxesState* a = im.grabbed;
            const Vector2 moved = event.position - im.from;
            if (im.drag == Drag::Turn && a) {
                View3 v = im.turnedFrom;
                v.azimuth -= moved.x * 0.45;
                v.elevation = std::clamp(v.elevation + moved.y * 0.45, -89.0, 89.0);
                a->turned = v;
            } else if (im.drag == Drag::Pan && a && (im.moved || std::abs(moved.x) + std::abs(moved.y) > 4.f)) {
                im.moved = true;
                for (const bool ofX : {true, false}) {
                    if (a->names(ofX)) continue;
                    const Scale& s = ofX ? im.panX : im.panY;
                    const double by = -(ofX ? moved.x : moved.y) / (s.to - s.from);
                    im.set(*a, ofX, {s.value(by), s.value(1 + by)});
                }
            }
            markForPaint();
            break;
        }

        case Type::PointerDown: {
            if (event.button != 0) break;
            AxesState* a = im.axesAt(event.position);
            if (!a) break;
            im.from = event.position;
            im.grabbed = a;
            im.moved = false;
            im.panX = a->layout.x;
            im.panY = a->layout.y;
            if (im.legendAt(*a, event.position)) im.drag = Drag::Legend;
            else if (a->is3d()) im.drag = Drag::Turn;
            else if (a->isBare() || a->polar || !a->layout.area.contains(event.position)) im.drag = Drag::None;
            else im.drag = event.mods & InputEvent::Shift ? Drag::Box : Drag::Pan;
            im.turnedFrom = a->turned.value_or(a->view);
            break;
        }

        case Type::PointerUp: {
            if (event.button != 0) break;
            AxesState* a = im.grabbed;
            if (a && im.drag == Drag::Legend) {
                const auto mark = im.legendAt(*a, event.position);
                if (mark && mark == im.legendAt(*a, im.from)) a->marks[*mark]->setVisible(!a->marks[*mark]->visible());
            } else if (a && im.drag == Drag::Box) {
                const auto& l = a->layout;
                if (std::abs(event.position.x - im.from.x) > 6.f && std::abs(event.position.y - im.from.y) > 6.f) {
                    for (const bool ofX : {true, false}) {
                        if (a->names(ofX)) continue;
                        const Scale& s = ofX ? l.x : l.y;
                        const auto part = [&](const Vector2& p) { return std::clamp(((ofX ? p.x : p.y) - s.from) / (s.to - s.from), 0.f, 1.f); };
                        const float p = part(im.from), q = part(event.position);
                        im.aim(*a, ofX, {s.value(std::min(p, q)), s.value(std::max(p, q))}, false);
                    }
                }
            }
            im.drag = Drag::None;
            im.grabbed = nullptr;
            markForPaint();
            break;
        }

        case Type::Wheel:
            if (AxesState* a = im.axesAt(event.position)) {
                im.zoom(*a, event.position, std::pow(0.82f, event.delta.y), (event.mods & InputEvent::Shift) != 0);
                event.handled = true;
                markForPaint();
            }
            break;

        case Type::DoubleClick:
            if (AxesState* a = im.axesAt(event.position)) {
                im.reset(*a);
                markForPaint();
            }
            break;

        default: break;
    }
}
