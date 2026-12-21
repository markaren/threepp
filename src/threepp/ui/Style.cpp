
#include "threepp/ui/Style.hpp"

#include "threepp/ui/Element.hpp"
#include "threepp/utils/Log.hpp"
#include "threepp/utils/NumberText.hpp"

#include <algorithm>
#include <cctype>
#include <mutex>
#include <numbers>
#include <unordered_map>
#include <unordered_set>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constinit log::Category kLog{"ui"};

    void warnOnce(const std::string& message) {
        static std::mutex mutex;
        static std::unordered_set<std::string> told;
        {
            const std::lock_guard lock(mutex);
            if (!told.insert(message).second) return;
        }
        THREEPP_LOG(kLog, Warn) << message;
    }

    // std::isspace goes by the locale, where a byte of a UTF-8 letter may be a space.
    bool isSpace(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

    std::string_view trim(std::string_view s) {
        while (!s.empty() && isSpace(s.front())) s.remove_prefix(1);
        while (!s.empty() && isSpace(s.back())) s.remove_suffix(1);
        return s;
    }

    // Splits outside parentheses; `by` ' ' stands for any run of white space.
    std::vector<std::string_view> split(std::string_view s, char by) {
        std::vector<std::string_view> out;
        int depth = 0;
        size_t begin = 0;
        const auto take = [&](size_t end) {
            const auto part = trim(s.substr(begin, end - begin));
            if (!part.empty()) out.push_back(part);
            begin = end + 1;
        };
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '(') ++depth;
            else if (s[i] == ')') --depth;
            else if (depth == 0 && (by == ' ' ? isSpace(s[i]) : s[i] == by)) take(i);
        }
        take(s.size());
        return out;
    }

    std::string withoutComments(std::string_view css) {
        std::string out;
        out.reserve(css.size());
        for (size_t i = 0; i < css.size();) {
            if (css[i] == '/' && i + 1 < css.size() && css[i + 1] == '*') {
                const auto end = css.find("*/", i + 2);
                if (end == std::string_view::npos) break;
                i = end + 2;
                out += ' ';
            } else {
                out += css[i++];
            }
        }
        return out;
    }

    bool parseNumber(std::string_view text, float& value, std::string_view& rest) {
        if (!utils::readNumber(text, value)) return false;
        rest = text;
        return true;
    }

    bool parseLength(std::string_view text, Length& out) {
        if (text == "auto" || text == "none" || text == "max-content") {
            out = Length();
            return true;
        }
        float v = 0.f;
        std::string_view unit;
        if (!parseNumber(text, v, unit)) return false;
        if (unit.empty() || unit == "px") out = {v, Length::Px};
        else if (unit == "%") out = {v, Length::Percent};
        else if (unit == "em") out = {v, Length::Em};
        else if (unit == "rem") out = {v, Length::Rem};
        else if (unit == "vw") out = {v, Length::Vw};
        else if (unit == "vh") out = {v, Length::Vh};
        else if (unit == "fr") out = {v, Length::Fr};
        else return false;
        return true;
    }

    // A length that has to come to pixels here and now.
    bool parsePixels(std::string_view text, float fontSize, float rootFontSize, float& out) {
        Length l;
        if (!parseLength(text, l)) return false;
        switch (l.unit) {
            case Length::Px: out = l.value; return true;
            case Length::Em: out = l.value * fontSize; return true;
            case Length::Rem: out = l.value * rootFontSize; return true;
            default: return false;
        }
    }

    bool parseTime(std::string_view text, float& seconds) {
        std::string_view unit;
        if (!parseNumber(text, seconds, unit)) return false;
        if (unit == "ms") seconds /= 1000.f;
        else if (unit != "s") return false;
        return true;
    }

    bool parseAngle(std::string_view text, float& radians) {
        constexpr float kPi = std::numbers::pi_v<float>;
        static const std::unordered_map<std::string_view, float> sides{
                {"to top", 0.f}, {"to right", 90.f}, {"to bottom", 180.f}, {"to left", 270.f},
                {"to top right", 45.f}, {"to bottom right", 135.f}, {"to bottom left", 225.f}, {"to top left", 315.f}};
        if (const auto it = sides.find(text); it != sides.end()) {
            radians = it->second * kPi / 180.f;
            return true;
        }
        std::string_view unit;
        if (!parseNumber(text, radians, unit)) return false;
        if (unit == "deg") radians *= kPi / 180.f;
        else if (unit == "turn") radians *= 2.f * kPi;
        else if (unit != "rad") return false;
        return true;
    }

    struct Context {
        ComputedStyle& style;
        const ComputedStyle& parent;
        float rootFontSize;
        std::string_view value;
        std::vector<std::string_view> words;// of the value

        [[nodiscard]] float em() const { return style.layout.fontSize; }

        [[nodiscard]] std::optional<Rgba> color(std::string_view text) const {
            if (text == "currentColor" || text == "currentcolor") return style.looks.color;
            return Rgba::parse(text);
        }
    };

    using Apply = std::function<bool(Context&)>;

    template<class T>
    Apply keyword(std::vector<std::pair<std::string_view, T>> names, std::function<T&(ComputedStyle&)> field) {
        return [names = std::move(names), field = std::move(field)](Context& c) {
            for (const auto& [name, v] : names) {
                if (name == c.value) {
                    field(c.style) = v;
                    return true;
                }
            }
            return false;
        };
    }

    Apply length(std::function<Length&(ComputedStyle&)> field) {
        return [field = std::move(field)](Context& c) {
            Length l;
            if (!parseLength(c.value, l)) return false;
            field(c.style) = l;
            return true;
        };
    }

    Apply number(std::function<float&(ComputedStyle&)> field) {
        return [field = std::move(field)](Context& c) {
            float v = 0.f;
            std::string_view rest;
            if (!parseNumber(c.value, v, rest) || !(rest.empty() || rest == "%")) return false;
            field(c.style) = rest == "%" ? v / 100.f : v;
            return true;
        };
    }

    // One to four lengths: top, right, bottom, left.
    Apply sides(std::function<std::array<Length, 4>&(ComputedStyle&)> field) {
        return [field = std::move(field)](Context& c) {
            if (c.words.empty() || c.words.size() > 4) return false;
            std::array<Length, 4> l;
            for (size_t i = 0; i < c.words.size(); ++i) {
                if (!parseLength(c.words[i], l[i])) return false;
            }
            if (c.words.size() < 2) l[1] = l[0];
            if (c.words.size() < 3) l[2] = l[0];
            if (c.words.size() < 4) l[3] = l[1];
            field(c.style) = l;
            return true;
        };
    }

    // One to four colours, as the sides; `side` -1 for all of them.
    bool borderColor(Context& c, int side) {
        if (c.words.empty() || c.words.size() > (side < 0 ? 4u : 1u)) return false;
        std::array<Rgba, 4> colors;
        for (size_t i = 0; i < c.words.size(); ++i) {
            const auto v = c.color(c.words[i]);
            if (!v) return false;
            colors[i] = *v;
        }
        auto& looks = c.style.looks;
        if (side >= 0) {
            looks.sideColors[side] = colors[0];
            return true;
        }
        looks.borderColor = colors[0];
        looks.sideColors = {};
        if (c.words.size() > 1) looks.sideColors = {colors[0], colors[1], colors[c.words.size() > 2 ? 2 : 0], colors[c.words.size() > 3 ? 3 : 1]};
        return true;
    }

    // "1px solid #333", "none"; `side` -1 for all of them.
    bool border(Context& c, int side) {
        float width = 0.f;
        std::optional<Rgba> paint;
        if (c.value != "none") {
            width = 1.f;
            for (const auto w : c.words) {
                float px = 0.f;
                if (w == "solid") continue;
                if (parsePixels(w, c.em(), c.rootFontSize, px)) width = px;
                else if (const auto v = c.color(w)) paint = v;
                else return false;
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (side < 0 || side == i) c.style.layout.border[i] = width;
        }
        if (!paint) return true;
        if (side < 0) {
            c.style.looks.borderColor = *paint;
            c.style.looks.sideColors = {};
        } else {
            c.style.looks.sideColors[side] = *paint;
        }
        return true;
    }

    bool background(Context& c) {

        auto& looks = c.style.looks;
        if (c.value == "none") {
            looks.background = looks.background2 = Rgba{};
            c.style.gradient = false;
            return true;
        }
        constexpr std::string_view kGradient = "linear-gradient(";
        if (c.value.starts_with(kGradient) && c.value.back() == ')') {
            auto parts = split(c.value.substr(kGradient.size(), c.value.size() - kGradient.size() - 1), ',');
            float angle = std::numbers::pi_v<float>;
            if (!parts.empty() && parseAngle(parts.front(), angle)) parts.erase(parts.begin());
            if (parts.size() != 2) return false;
            std::array<std::optional<Rgba>, 2> stops;
            for (int i = 0; i < 2; ++i) {
                const auto words = split(parts[i], ' ');
                if (words.empty() || !(stops[i] = c.color(words.front()))) return false;
                if (words.size() > 1 && words[1] != (i == 0 ? "0%" : "100%")) warnOnce("'" + std::string(c.value) + "': where its colours stand is not understood, they go from one end to the other");
            }
            looks.background = *stops[0];
            looks.background2 = *stops[1];
            c.style.gradient = true;
            c.style.gradientAngle = angle;
            return true;
        }
        const auto v = c.color(c.value);
        if (!v) return false;
        looks.background = looks.background2 = *v;
        c.style.gradient = false;
        return true;
    }

    bool boxShadow(Context& c) {
        if (c.value == "none") {
            c.style.looks.shadow = {};
            return true;
        }
        BoxShadow s;
        s.color = {0.f, 0.f, 0.f, 0.5f};
        std::array<float*, 4> fields{&s.x, &s.y, &s.blur, &s.spread};
        size_t n = 0;
        for (const auto w : c.words) {
            float px = 0.f;
            if (parsePixels(w, c.em(), c.rootFontSize, px)) {
                if (n >= fields.size()) return false;
                *fields[n++] = px;
            } else if (const auto v = c.color(w)) {
                s.color = *v;
            } else {
                return false;// "inset", a second shadow
            }
        }
        if (n < 2) return false;
        c.style.looks.shadow = s;
        return true;
    }

    bool flex(Context& c) {
        auto& l = c.style.layout;
        if (c.value == "none") {
            l.grow = l.shrink = 0.f;
            l.basis = Length();
            return true;
        }
        if (c.value == "auto") {
            l.grow = l.shrink = 1.f;
            l.basis = Length();
            return true;
        }
        // "flex: 1" is 1 1 0: shares of the whole line, whatever the content.
        float grow = 1.f, shrink = 1.f;
        Length basis(0.f);
        int n = 0;
        for (const auto w : c.words) {
            float v = 0.f;
            std::string_view unit;
            if (parseNumber(w, v, unit) && unit.empty() && n < 2) {
                (n++ == 0 ? grow : shrink) = v;
            } else if (!parseLength(w, basis)) {
                return false;
            }
        }
        l.grow = grow;
        l.shrink = shrink;
        l.basis = basis;
        return true;
    }

    bool gridColumns(Context& c) {
        std::vector<Length> columns;
        const std::function<bool(const std::vector<std::string_view>&)> tracks = [&](const std::vector<std::string_view>& words) {
            for (const auto w : words) {
                if (w.starts_with("repeat(") && w.back() == ')') {
                    const auto inner = w.substr(7, w.size() - 8);
                    const auto parts = split(inner, ',');
                    float n = 0.f;
                    std::string_view rest;
                    if (parts.size() != 2 || !parseNumber(parts[0], n, rest)) return false;
                    for (int i = 0; i < static_cast<int>(n) && i < 256; ++i) {
                        if (!tracks(split(parts[1], ' '))) return false;
                    }
                } else {
                    Length l;
                    if (!parseLength(w, l)) return false;
                    columns.push_back(l);
                }
            }
            return true;
        };
        if (c.value != "none" && !tracks(c.words)) return false;
        c.style.layout.columns = std::move(columns);
        return true;
    }

    bool radius(Context& c) {
        if (c.words.empty() || c.words.size() > 4) return false;
        Radii r{};
        for (size_t i = 0; i < c.words.size(); ++i) {
            // The painter shrinks corners that do not fit, so half of anything is a pill.
            if (c.words[i].ends_with('%')) r[i] = 1.0e4f;
            else if (!parsePixels(c.words[i], c.em(), c.rootFontSize, r[i])) return false;
        }
        if (c.words.size() < 2) r[1] = r[0];
        if (c.words.size() < 3) r[2] = r[0];
        if (c.words.size() < 4) r[3] = r[1];
        c.style.radii = r;
        return true;
    }

    bool fontSize(Context& c) {
        static const std::unordered_map<std::string_view, float> names{
                {"smaller", 0.85f}, {"larger", 1.2f}};
        const float inherited = c.parent.layout.fontSize;
        float px = 0.f;
        if (const auto it = names.find(c.value); it != names.end()) px = inherited * it->second;
        else if (c.value.ends_with('%')) {
            std::string_view rest;
            if (!parseNumber(c.value, px, rest)) return false;
            px *= inherited / 100.f;
        } else if (!parsePixels(c.value, inherited, c.rootFontSize, px)) {
            return false;
        }
        if (px <= 0.f) return false;
        c.style.layout.fontSize = px;
        return true;
    }

    bool lineHeight(Context& c) {
        float v = 1.35f;
        std::string_view unit;
        if (c.value != "normal" && !parseNumber(c.value, v, unit)) return false;
        c.style.layout.linePixels = unit == "px" ? v : 0.f;
        if (unit == "%") v /= 100.f;
        else if (unit == "px") v /= c.em();
        else if (!unit.empty() && unit != "em") return false;
        c.style.layout.lineHeight = v;
        return true;
    }

    bool fontWeight(Context& c) {
        float v = 0.f;
        std::string_view rest;
        if (c.value == "bold") c.style.layout.bold = true;
        else if (c.value == "normal") c.style.layout.bold = false;
        else if (parseNumber(c.value, v, rest)) c.style.layout.bold = v >= 600.f;
        else return false;
        return true;
    }

    bool transition(Context& c) {
        if (c.value == "none") {
            c.style.transition = 0.f;
            return true;
        }
        for (const auto part : split(c.value, ',')) {
            for (const auto w : split(part, ' ')) {
                float t = 0.f;
                if (parseTime(w, t)) {
                    c.style.transition = t;// one time for all that it animates
                    return true;
                }
            }
        }
        return false;
    }

    const std::unordered_map<std::string, Apply>& properties() {

        static const auto table = [] {
            std::unordered_map<std::string, Apply> t;

            t["display"] = keyword<Display>({{"none", Display::None}, {"block", Display::Block}, {"flex", Display::Flex}, {"grid", Display::Grid}},
                                            [](ComputedStyle& s) -> Display& { return s.layout.display; });
            t["flex-direction"] = keyword<Direction>({{"row", Direction::Row}, {"column", Direction::Column}, {"row-reverse", Direction::RowReverse}, {"column-reverse", Direction::ColumnReverse}},
                                                     [](ComputedStyle& s) -> Direction& { return s.layout.direction; });
            t["flex-wrap"] = keyword<bool>({{"wrap", true}, {"nowrap", false}}, [](ComputedStyle& s) -> bool& { return s.layout.wrap; });
            t["justify-content"] = keyword<Justify>({{"flex-start", Justify::Start}, {"start", Justify::Start}, {"center", Justify::Center}, {"flex-end", Justify::End}, {"end", Justify::End}, {"space-between", Justify::SpaceBetween}, {"space-around", Justify::SpaceAround}, {"space-evenly", Justify::SpaceEvenly}},
                                                    [](ComputedStyle& s) -> Justify& { return s.layout.justify; });
            const std::vector<std::pair<std::string_view, Align>> aligns{{"auto", Align::Auto}, {"flex-start", Align::Start}, {"start", Align::Start}, {"center", Align::Center}, {"flex-end", Align::End}, {"end", Align::End}, {"stretch", Align::Stretch}, {"baseline", Align::Baseline}};
            t["align-items"] = keyword<Align>(aligns, [](ComputedStyle& s) -> Align& { return s.layout.alignItems; });
            t["align-self"] = keyword<Align>(aligns, [](ComputedStyle& s) -> Align& { return s.layout.alignSelf; });
            t["flex"] = flex;
            t["flex-grow"] = number([](ComputedStyle& s) -> float& { return s.layout.grow; });
            t["flex-shrink"] = number([](ComputedStyle& s) -> float& { return s.layout.shrink; });
            t["flex-basis"] = length([](ComputedStyle& s) -> Length& { return s.layout.basis; });
            t["row-gap"] = length([](ComputedStyle& s) -> Length& { return s.layout.rowGap; });
            t["column-gap"] = length([](ComputedStyle& s) -> Length& { return s.layout.columnGap; });
            t["gap"] = [](Context& c) {
                Length row, column;
                if (c.words.empty() || c.words.size() > 2 || !parseLength(c.words.front(), row) || !parseLength(c.words.back(), column)) return false;
                c.style.layout.rowGap = row;
                c.style.layout.columnGap = column;
                return true;
            };
            t["grid-template-columns"] = gridColumns;
            t["grid-column"] = [](Context& c) {
                float n = 1.f;
                std::string_view rest;
                if (c.words.size() != 2 || c.words[0] != "span" || !parseNumber(c.words[1], n, rest)) return false;
                c.style.layout.columnSpan = std::max(1, static_cast<int>(n));
                return true;
            };

            t["width"] = length([](ComputedStyle& s) -> Length& { return s.layout.width; });
            t["height"] = length([](ComputedStyle& s) -> Length& { return s.layout.height; });
            t["min-width"] = length([](ComputedStyle& s) -> Length& { return s.layout.minWidth; });
            t["min-height"] = length([](ComputedStyle& s) -> Length& { return s.layout.minHeight; });
            t["max-width"] = length([](ComputedStyle& s) -> Length& { return s.layout.maxWidth; });
            t["max-height"] = length([](ComputedStyle& s) -> Length& { return s.layout.maxHeight; });

            t["margin"] = sides([](ComputedStyle& s) -> std::array<Length, 4>& { return s.layout.margin; });
            t["padding"] = sides([](ComputedStyle& s) -> std::array<Length, 4>& { return s.layout.padding; });
            t["inset"] = sides([](ComputedStyle& s) -> std::array<Length, 4>& { return s.layout.inset; });
            t["border"] = [](Context& c) { return border(c, -1); };
            t["border-color"] = [](Context& c) { return borderColor(c, -1); };
            t["border-width"] = [](Context& c) {
                std::array<float, 4> w{};
                if (c.words.empty() || c.words.size() > 4) return false;
                for (size_t i = 0; i < c.words.size(); ++i) {
                    if (!parsePixels(c.words[i], c.em(), c.rootFontSize, w[i])) return false;
                }
                if (c.words.size() < 2) w[1] = w[0];
                if (c.words.size() < 3) w[2] = w[0];
                if (c.words.size() < 4) w[3] = w[1];
                c.style.layout.border = w;
                return true;
            };
            const std::array<std::string, 4> names{"top", "right", "bottom", "left"};
            for (int i = 0; i < 4; ++i) {
                t["margin-" + names[i]] = length([i](ComputedStyle& s) -> Length& { return s.layout.margin[i]; });
                t["padding-" + names[i]] = length([i](ComputedStyle& s) -> Length& { return s.layout.padding[i]; });
                t[names[i]] = length([i](ComputedStyle& s) -> Length& { return s.layout.inset[i]; });
                t["border-" + names[i]] = [i](Context& c) { return border(c, i); };
                t["border-" + names[i] + "-color"] = [i](Context& c) { return borderColor(c, i); };
                t["border-" + names[i] + "-width"] = [i](Context& c) { return parsePixels(c.value, c.em(), c.rootFontSize, c.style.layout.border[i]); };
            }
            t["position"] = [](Context& c) {
                const bool absolute = c.value == "absolute" || c.value == "fixed", sticky = c.value == "sticky";
                if (!absolute && !sticky && c.value != "relative" && c.value != "static") return false;
                c.style.layout.absolute = absolute;
                c.style.layout.sticky = sticky;
                return true;
            };
            const std::vector<std::pair<std::string_view, Overflow>> overflows{{"visible", Overflow::Visible}, {"hidden", Overflow::Hidden}, {"scroll", Overflow::Scroll}, {"auto", Overflow::Scroll}};
            t["overflow"] = keyword<Overflow>(overflows, [](ComputedStyle& s) -> Overflow& { return s.layout.overflow; });
            t["overflow-y"] = t["overflow"];
            t["overflow-x"] = keyword<bool>({{"visible", false}, {"hidden", false}, {"scroll", true}, {"auto", true}}, [](ComputedStyle& s) -> bool& { return s.layout.sideways; });

            t["font-size"] = fontSize;
            t["font-weight"] = fontWeight;
            t["font-family"] = [](Context& c) {
                std::string families;
                for (auto name : split(c.value, ',')) {
                    if (name.size() > 1 && (name.front() == '"' || name.front() == '\'')) name = name.substr(1, name.size() - 2);
                    if (!families.empty()) families += ',';
                    families += name;
                }
                if (families.empty()) return false;
                c.style.layout.fontFamily = std::move(families);
                return true;
            };
            t["line-height"] = lineHeight;
            t["letter-spacing"] = [](Context& c) {
                return c.value == "normal" ? (c.style.layout.letterSpacing = 0.f, true)
                                           : parsePixels(c.value, c.em(), c.rootFontSize, c.style.layout.letterSpacing);
            };
            t["white-space"] = keyword<bool>({{"normal", false}, {"nowrap", true}, {"pre-line", false}}, [](ComputedStyle& s) -> bool& { return s.layout.noWrap; });
            t["text-overflow"] = keyword<bool>({{"ellipsis", true}, {"clip", false}}, [](ComputedStyle& s) -> bool& { return s.layout.ellipsis; });
            t["text-transform"] = keyword<bool>({{"uppercase", true}, {"none", false}}, [](ComputedStyle& s) -> bool& { return s.layout.uppercase; });
            t["text-align"] = keyword<TextAlign>({{"left", TextAlign::Left}, {"start", TextAlign::Left}, {"center", TextAlign::Center}, {"right", TextAlign::Right}, {"end", TextAlign::Right}},
                                                 [](ComputedStyle& s) -> TextAlign& { return s.layout.textAlign; });

            t["color"] = [](Context& c) {
                if (c.value == "inherit" || c.value == "currentColor" || c.value == "currentcolor") {
                    c.style.looks.color = c.parent.looks.color;
                    return true;
                }
                const auto v = Rgba::parse(c.value);
                if (v) c.style.looks.color = *v;
                return v.has_value();
            };
            t["background"] = background;
            t["background-color"] = background;
            t["border-radius"] = radius;
            t["box-shadow"] = boxShadow;
            t["opacity"] = number([](ComputedStyle& s) -> float& { return s.looks.opacity; });
            t["translate"] = [](Context& c) {
                Length x(0.f), y(0.f);
                if (c.value != "none") {
                    if (c.words.empty() || c.words.size() > 2 || !parseLength(c.words[0], x)) return false;
                    if (c.words.size() == 2 && !parseLength(c.words[1], y)) return false;
                }
                c.style.looks.translate[0] = x;
                c.style.looks.translate[1] = y;
                return true;
            };
            t["transition"] = transition;

            t["z-index"] = [](Context& c) {
                float v = 0.f;
                std::string_view rest;
                if (c.value != "auto" && (!parseNumber(c.value, v, rest) || !rest.empty())) return false;
                c.style.zIndex = static_cast<int>(v);
                return true;
            };
            t["cursor"] = keyword<Cursor>({{"default", Cursor::Default}, {"auto", Cursor::Default}, {"pointer", Cursor::Pointer}, {"text", Cursor::Text}, {"move", Cursor::Move}, {"grab", Cursor::Move}, {"ew-resize", Cursor::ResizeH}, {"col-resize", Cursor::ResizeH}, {"ns-resize", Cursor::ResizeV}, {"row-resize", Cursor::ResizeV}, {"nwse-resize", Cursor::ResizeNWSE}, {"crosshair", Cursor::Crosshair}},
                                          [](ComputedStyle& s) -> Cursor& { return s.cursor; });
            t["pointer-events"] = keyword<PointerEvents>({{"auto", PointerEvents::Auto}, {"none", PointerEvents::None}, {"all", PointerEvents::All}},
                                                         [](ComputedStyle& s) -> PointerEvents& { return s.pointerEvents; });
            return t;
        }();
        return table;
    }

    Length mixLength(const Length& a, const Length& b, float t) {
        if (a.unit != b.unit) {
            // Nought is nought in any unit; between two different ones there is no way.
            if (a.value == 0.f) return {b.value * t, b.unit};
            if (b.value == 0.f) return {a.value * (1.f - t), a.unit};
            return t < 1.f ? a : b;
        }
        return {a.value + (b.value - a.value) * t, a.unit};
    }

}// namespace

Looks Looks::mix(const Looks& to, float t) const {

    Looks out;
    out.color = color.mix(to.color, t);
    out.background = background.mix(to.background, t);
    out.background2 = background2.mix(to.background2, t);
    out.borderColor = borderColor.mix(to.borderColor, t);
    for (int i = 0; i < 4; ++i) {
        if (sideColors[i] || to.sideColors[i]) out.sideColors[i] = border(i).mix(to.border(i), t);
    }
    out.shadow = {shadow.x + (to.shadow.x - shadow.x) * t, shadow.y + (to.shadow.y - shadow.y) * t,
                  shadow.blur + (to.shadow.blur - shadow.blur) * t, shadow.spread + (to.shadow.spread - shadow.spread) * t,
                  shadow.color.mix(to.shadow.color, t)};
    out.opacity = opacity + (to.opacity - opacity) * t;
    for (int i = 0; i < 2; ++i) out.translate[i] = mixLength(translate[i], to.translate[i], t);
    return out;
}

std::vector<Declaration> threepp::ui::parseDeclarations(std::string_view css) {

    std::vector<Declaration> out;
    const std::string clean = withoutComments(css);
    for (const auto part : split(clean, ';')) {
        const auto colon = part.find(':');
        if (colon == std::string_view::npos) {
            warnOnce("'" + std::string(part) + "' is not a declaration (property: value)");
            continue;
        }
        std::string property(trim(part.substr(0, colon)));
        if (!property.starts_with("--")) {
            for (char& c : property) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        out.push_back({std::move(property), std::string(trim(part.substr(colon + 1)))});
    }
    return out;
}

void threepp::ui::applyDeclaration(ComputedStyle& style, const ComputedStyle& parent, float rootFontSize,
                                   const std::string& property, const std::string& value) {

    const auto it = properties().find(property);
    if (it == properties().end()) {
        warnOnce("unknown property '" + property + "'");
        return;
    }
    Context c{style, parent, rootFontSize, value, split(value, ' ')};
    if (value.empty() || !it->second(c)) warnOnce("'" + property + ": " + value + "' is not understood");
}

// ---- StyleSheet ------------------------------------------------------------------

bool StyleSheet::parseSelector(std::string_view text, Rule& rule) {

    static const std::unordered_map<std::string_view, unsigned int> states{
            {"hover", Element::Hover}, {"active", Element::Active}, {"focus", Element::Focused}, {"focus-visible", Element::FocusVisible}, {"disabled", Element::Disabled}, {"checked", Element::Checked}, {"first-child", Element::FirstChild}, {"last-child", Element::LastChild}};

    bool child = false;
    size_t i = 0;
    const auto name = [&] {
        const size_t begin = i;
        while (i < text.size() && (std::isalnum(static_cast<unsigned char>(text[i])) || text[i] == '-' || text[i] == '_')) ++i;
        return text.substr(begin, i - begin);
    };
    while (i < text.size()) {
        if (isSpace(text[i])) {
            ++i;
            continue;
        }
        if (text[i] == '>') {
            child = true;
            ++i;
            continue;
        }
        Simple simple;
        simple.child = child;
        child = false;
        bool any = false;
        while (i < text.size() && !isSpace(text[i]) && text[i] != '>') {
            const char c = text[i];
            if (c == '*') {
                ++i;
            } else if (c == '.') {
                ++i;
                simple.classes.emplace_back(name());
                if (simple.classes.back().empty()) return false;
                rule.specificity += 100;
            } else if (c == '#') {
                ++i;
                simple.id = std::string(name());
                if (simple.id.empty()) return false;
                rule.specificity += 10000;
            } else if (c == ':') {
                ++i;
                const auto state = name();
                if (state == "root") {
                    simple.type = "root";
                } else if (const auto it = states.find(state); it != states.end()) {
                    simple.states |= it->second;
                } else {
                    return false;
                }
                rule.specificity += 100;
            } else {
                simple.type = std::string(name());
                if (simple.type.empty()) return false;
                rule.specificity += 1;
            }
            any = true;
        }
        if (!any) return false;
        rule.selector.push_back(std::move(simple));
    }
    return !rule.selector.empty() && !child;
}

void StyleSheet::add(std::string_view css) {

    const std::string clean = withoutComments(css);
    std::string_view rest = clean;
    while (true) {
        rest = trim(rest);
        if (rest.starts_with('@')) {
            // @media and the like: up to its ';', or with all that is in its braces.
            size_t end = std::min(rest.find_first_of(";{"), rest.size());
            warnOnce("stylesheet: '" + std::string(trim(rest.substr(0, end))) + "' is left out");
            for (int depth = 0; end < rest.size(); ++end) {
                if (rest[end] == '{') ++depth;
                else if (rest[end] == '}') --depth;
                if (depth <= 0 && (rest[end] == '}' || rest[end] == ';')) break;
            }
            rest.remove_prefix(std::min(end + 1, rest.size()));
            continue;
        }
        const auto open = rest.find('{');
        if (open == std::string_view::npos) {
            if (!trim(rest).empty()) warnOnce("stylesheet: '" + std::string(trim(rest)) + "' has no { }");
            return;
        }
        const auto close = rest.find('}', open);
        if (close == std::string_view::npos) {
            warnOnce("stylesheet: the rule '" + std::string(trim(rest.substr(0, open))) + "' is not closed");
            return;
        }
        const auto selectors = trim(rest.substr(0, open));
        const auto declarations = std::make_shared<std::vector<Declaration>>(parseDeclarations(rest.substr(open + 1, close - open - 1)));
        for (const auto selector : split(selectors, ',')) {
            Rule rule;
            if (parseSelector(selector, rule)) {
                rule.declarations = declarations;
                const Simple& last = rule.selector.back();
                const size_t index = rules_.size();
                if (!last.type.empty()) byType_[last.type].push_back(index);
                else if (!last.classes.empty()) byClass_[last.classes.front()].push_back(index);
                else others_.push_back(index);
                rules_.push_back(std::move(rule));
            } else {
                warnOnce("stylesheet: the selector '" + std::string(selector) + "' is not understood");
            }
        }
        rest = rest.substr(close + 1);
    }
}

bool StyleSheet::matches(const Simple& s, const Element& e) {

    if (!s.type.empty() && s.type != e.type()) return false;
    if (!s.id.empty() && s.id != e.id()) return false;
    for (const auto& c : s.classes) {
        if (!e.hasClass(c)) return false;
    }
    return s.states == 0 || (e.states() & s.states) == s.states;
}

bool StyleSheet::matches(const std::vector<Simple>& selector, size_t last, const Element& element) {

    if (!matches(selector[last], element)) return false;
    if (last == 0) return true;
    const Element* up = element.parent();
    if (selector[last].child) return up && matches(selector, last - 1, *up);
    for (; up; up = up->parent()) {
        if (matches(selector, last - 1, *up)) return true;
    }
    return false;
}

void StyleSheet::clear() {
    rules_.clear();
    byType_.clear();
    byClass_.clear();
    others_.clear();
}

void StyleSheet::collect(const Element& element, std::vector<Match>& out) const {

    // In no order: the caller sorts by specificity and then by `order`.
    const auto among = [&](const std::vector<size_t>& indices) {
        for (const size_t i : indices) {
            const Rule& rule = rules_[i];
            if (matches(rule.selector, rule.selector.size() - 1, element)) {
                out.push_back({rule.specificity, i, rule.declarations.get()});
            }
        }
    };
    if (const auto it = byType_.find(element.type()); it != byType_.end()) among(it->second);
    for (const auto& name : element.classes()) {
        if (const auto it = byClass_.find(name); it != byClass_.end()) among(it->second);
    }
    among(others_);
}

// ---- The default look ------------------------------------------------------------

const StyleSheet& threepp::ui::defaultStyleSheet() {

    static const StyleSheet sheet(R"css(

:root {
    --background: #1b1d21;
    --surface: rgba(24, 26, 30, 0.94);
    --raised: #2b2e35;
    --control: #33373f;
    --control-hover: #3d424c;
    --control-active: #282b32;
    --field: rgba(0, 0, 0, 0.28);
    --line: rgba(255, 255, 255, 0.10);
    --text: #e9ebee;
    --muted: #9ba1ab;
    --accent: #4a90e2;
    --accent-hover: #62a3ee;
    --accent-text: #ffffff;
    --danger: #e5534b;
    --warning: #e3a63b;
    --ok: #46b26b;
    --radius: 6px;
    --shadow: rgba(0, 0, 0, 0.45);
    --drop: rgba(74, 144, 226, 0.38);

    color: var(--text);
    font-size: 14px;
}

h1 { font-size: 1.7em; font-weight: bold; line-height: 1.2 }
h2 { font-size: 1.3em; font-weight: bold; line-height: 1.25 }
h3 { font-size: 1.07em; font-weight: bold }
hr { height: 1px; background: var(--line); flex-shrink: 0 }
.muted { color: var(--muted) }
.caption { color: var(--muted); font-size: 0.82em; letter-spacing: 0.04em; text-transform: uppercase }

row { display: flex; align-items: center; gap: 10px; min-height: 26px }
row > .ui-name { flex: 0 1 38%; min-width: 24px; color: var(--muted); white-space: nowrap; text-overflow: ellipsis }
row > .ui-control { flex: 1; min-width: 0 }
row.ui-wide > .ui-name { flex-basis: 23% }
column { display: flex; flex-direction: column }

button {
    padding: 5px 12px;
    min-height: 28px;
    display: flex; align-items: center; justify-content: center; gap: 6px;
    background: var(--control);
    border-radius: var(--radius);
    white-space: nowrap;
    cursor: pointer;
    transition: 90ms;
}
button:hover { background: var(--control-hover) }
button:active { background: var(--control-active) }
button.primary { background: var(--accent); color: var(--accent-text) }
button.primary:hover { background: var(--accent-hover) }
button.primary:active { background: var(--accent) }
button.danger { background: var(--danger); color: white }
button.flat { background: transparent }
button.flat:hover { background: var(--control) }
button:disabled, checkbox:disabled, switch:disabled, slider:disabled, input:disabled, select:disabled {
    opacity: 0.45; cursor: default
}
button:focus-visible, select:focus-visible, checkbox:focus-visible > .ui-box, switch:focus-visible > .ui-track,
slider:focus-visible > .ui-thumb, tab:focus-visible { box-shadow: 0 0 0 2px var(--accent) }

checkbox { display: flex; align-items: center; gap: 8px; min-height: 26px; cursor: pointer }
checkbox > .ui-box {
    width: 16px; height: 16px; flex-shrink: 0; border-radius: 4px;
    background: var(--field); border: 1px solid var(--line); transition: 90ms
}
checkbox:hover > .ui-box { border-color: var(--muted) }
checkbox:checked > .ui-box { background: var(--accent); border-color: var(--accent); color: var(--accent-text) }

switch { display: flex; align-items: center; gap: 8px; min-height: 26px; cursor: pointer }
switch > .ui-track { width: 32px; height: 18px; flex-shrink: 0; border-radius: 9px; padding: 2px; background: var(--control-hover); transition: 120ms }
switch > .ui-track > .ui-knob { width: 14px; height: 14px; border-radius: 7px; background: white; transition: 120ms }
switch:checked > .ui-track { background: var(--accent) }
switch:checked > .ui-track > .ui-knob { translate: 14px 0 }

slider { height: 20px; min-width: 40px; cursor: pointer }
slider > .ui-track { position: absolute; left: 0; right: 0; top: 8px; height: 4px; border-radius: 2px; background: var(--control-hover) }
slider > .ui-track > .ui-fill { height: 4px; border-radius: 2px; background: var(--accent) }
slider > .ui-thumb {
    position: absolute; top: 3px; width: 14px; height: 14px; border-radius: 7px;
    background: white; box-shadow: 0 1px 3px var(--shadow); transition: 90ms
}

progress { height: 6px; border-radius: 3px; background: var(--control-hover); overflow: hidden }
progress > .ui-fill { height: 100%; background: var(--accent) }
progress.ui-labelled { height: 18px; border-radius: 4px }
progress > .ui-text { position: absolute; left: 0; right: 0; top: 0; bottom: 0; display: flex; align-items: center; justify-content: center; font-size: 0.85em; white-space: nowrap }

input {
    height: 28px; padding: 4px 8px; min-width: 40px; border-radius: var(--radius);
    background: var(--field); border: 1px solid var(--line);
    white-space: nowrap; cursor: text; transition: 90ms
}
textarea {
    padding: 6px 8px; min-height: 60px; border-radius: var(--radius); overflow: auto;
    background: var(--field); border: 1px solid var(--line); cursor: text
}
textarea:focus { border-color: var(--accent) }
textarea.ui-code { font-family: monospace; font-size: 13px; line-height: 1.45 }
input.ui-number { cursor: ew-resize }
input.ui-number:focus { cursor: text }
vector { display: flex; align-items: center; gap: 4px }
vector > input { flex: 1; min-width: 34px; padding: 4px 5px }
vector > .ui-axis { font-size: 0.8em; font-weight: bold }
vector > .ui-x { color: #e5534b }
vector > .ui-y { color: #57ab5a }
vector > .ui-z { color: #539bf5 }
input:hover { border-color: var(--muted) }
input:focus { border-color: var(--accent) }
input.ui-invalid { border-color: var(--danger) }

select {
    height: 28px; padding: 4px 26px 4px 10px; min-width: 60px; border-radius: var(--radius);
    display: flex; align-items: center; background: var(--control); white-space: nowrap; text-overflow: ellipsis;
    cursor: pointer; transition: 90ms
}
select:hover { background: var(--control-hover) }
menu {
    position: absolute; z-index: 1000; padding: 4px; max-height: 320px; overflow: auto;
    background: var(--raised); border: 1px solid var(--line); border-radius: var(--radius);
    box-shadow: 0 8px 24px var(--shadow)
}
menu > hr { margin: 4px 6px; flex-shrink: 0 }
item { display: flex; align-items: center; gap: 8px; padding: 5px 10px 5px 6px; border-radius: 4px; white-space: nowrap; cursor: pointer; flex-shrink: 0; pointer-events: all }
item.ui-current { background: var(--accent); color: var(--accent-text) }
item:disabled { opacity: 0.45; cursor: default }
item > .ui-label { flex: 1 }
item > .ui-shortcut { color: var(--muted); padding-left: 24px }
item.ui-current > .ui-shortcut { color: inherit }
item > .ui-arrow { margin: 0 -6px 0 16px }
menubar { display: flex; align-items: center; height: 32px; padding: 0 6px; gap: 2px; background: var(--background); border-bottom: 1px solid var(--line); flex-shrink: 0 }
menutitle { padding: 4px 9px; border-radius: 4px; white-space: nowrap; pointer-events: all }
menutitle:hover { background: var(--control) }
menutitle.ui-open { background: var(--control-hover) }

backdrop { position: absolute; inset: 0; z-index: 900; display: flex; align-items: center; justify-content: center; pointer-events: all; background: rgba(0, 0, 0, 0.45) }
backdrop > panel { min-width: 320px; max-width: 80%; max-height: 90% }
panel > .ui-foot { display: flex; justify-content: flex-end; gap: 8px; padding: 10px 12px 12px 12px; flex-shrink: 0 }
panel > .ui-foot > button { min-width: 76px }
ghost { position: absolute; z-index: 2100; pointer-events: none; padding: 4px 9px; border-radius: 4px; background: var(--raised); border: 1px solid var(--line); box-shadow: 0 3px 10px var(--shadow); white-space: nowrap }
.ui-drop { background: var(--drop) }

list, tree { overflow: auto; min-height: 60px; flex: 1 1 auto; background: var(--field); border-radius: var(--radius) }
list > space, tree > space { flex-shrink: 0 }
entry { display: flex; align-items: center; gap: 6px; padding: 0 8px; flex-shrink: 0; white-space: nowrap; pointer-events: all }
entry > .ui-label { flex: 1; min-width: 0; text-overflow: ellipsis }
entry > .ui-note { color: var(--muted); font-size: 0.85em }
entry > .ui-rename { flex: 1; height: 20px; padding: 0 4px }
tree > entry:hover { background: var(--control) }
tree > entry.ui-selected { background: var(--accent); color: var(--accent-text) }
tree > entry.ui-selected > .ui-note { color: inherit }
tree > entry.ui-drop { background: var(--drop) }

table { overflow: auto; overflow-x: auto; min-height: 60px; flex: 1 1 auto; background: var(--field); border-radius: var(--radius) }
table > space { flex-shrink: 0 }
table > head { display: flex; position: sticky; top: 0; z-index: 1; height: 28px; flex-shrink: 0; background: var(--raised); border-bottom: 1px solid var(--line); pointer-events: all }
table > head > heading { display: flex; align-items: center; gap: 6px; flex-shrink: 0; padding: 0 10px; color: var(--muted); white-space: nowrap; pointer-events: all }
table > head > heading > .ui-label { min-width: 0; text-overflow: ellipsis }
table > head > heading.ui-sortable { cursor: pointer }
table > head > heading.ui-sortable:hover { color: var(--text) }
table > head > heading > arrow { flex-shrink: 0; color: var(--accent) }
table > head > heading > edge { position: absolute; right: 0; top: 0; bottom: 0; width: 8px; pointer-events: all; cursor: ew-resize; color: var(--line) }
table > head > heading > edge:hover, table > head > heading > edge:active { color: var(--accent) }
table > entry { align-items: stretch; gap: 0; padding: 0 }
table > entry:hover { background: var(--control) }
table > entry.ui-selected { background: color-mix(in srgb, var(--accent) 35%, transparent) }
table > entry > cell { display: flex; align-items: center; gap: 6px; flex-shrink: 0; padding: 0 10px; white-space: nowrap; text-overflow: ellipsis; overflow: hidden; pointer-events: all }

option { padding: 5px 10px; border-radius: 4px; white-space: nowrap; cursor: pointer; flex-shrink: 0 }
option:hover { background: var(--control-hover) }
option:checked { color: var(--accent-text); background: var(--accent) }

panel {
    background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
    box-shadow: 0 8px 28px var(--shadow); overflow: hidden; pointer-events: all
}
panel > .ui-title { display: flex; align-items: center; gap: 8px; padding: 8px 12px; min-height: 36px; font-weight: bold; white-space: nowrap; flex-shrink: 0 }
panel.ui-movable > .ui-title { cursor: move }
panel.ui-foldable > .ui-title { padding-left: 26px }
panel.ui-file-dialog { width: 680px }
panel.ui-file-dialog > .ui-body { gap: 8px }
panel.ui-file-dialog table { height: 320px; flex: none; border: 1px solid var(--line); border-radius: 6px }
.ui-crumbs { display: flex; flex-wrap: wrap; align-items: center; gap: 2px; flex-shrink: 0 }
.ui-crumbs > button { padding: 3px 7px }
.ui-crumbs > button.ui-here { font-weight: bold }
.ui-crumbs > select.ui-drive { width: 64px; margin-right: 4px }
.ui-name-row { display: flex; align-items: center; gap: 8px; flex-shrink: 0 }
.ui-name-row > input { flex: 1 1 auto; min-width: 0 }
.ui-name-row > select { width: 150px; flex-shrink: 0 }
.ui-upload-row { display: flex; align-items: center; gap: 8px; flex-shrink: 0 }
table > entry > cell > img.ui-icon { width: 16px; height: 16px; flex-shrink: 0; opacity: 0.8 }
root > panel { position: absolute; left: 16px; top: 16px; width: 300px; max-height: 92% }
panel > .ui-body { flex: 1 1 auto; min-height: 0; padding: 4px 12px 12px 12px; gap: 6px; overflow: auto }
grip { position: absolute; z-index: 20; pointer-events: all; cursor: ew-resize }
grip.ui-left { left: -1px; top: 0; bottom: 0; width: 5px }
grip.ui-right { right: -1px; top: 0; bottom: 0; width: 5px }
grip.ui-bottom { left: 0; right: 0; bottom: -1px; height: 5px; cursor: ns-resize }
grip.ui-corner { right: -1px; bottom: -1px; width: 15px; height: 15px; z-index: 21; cursor: nwse-resize }
panel.ui-collapsed > grip.ui-bottom, panel.ui-collapsed > grip.ui-corner { display: none }

divider { flex: 0 0 9px; margin: -4px 0; z-index: 10; pointer-events: all; cursor: ns-resize; color: var(--line) }
divider.ui-upright { margin: 0 -4px; cursor: ew-resize }
divider:hover, divider:active { color: var(--accent) }

dock { display: flex; flex-direction: column; flex: 1; min-height: 0 }
dock > .ui-middle { display: flex; flex: 1; min-height: 120px }
dock > .ui-middle > .ui-center { flex: 1; min-width: 120px }
dock divider.ui-left { margin: 0 -4px 0 -5px }
dock divider.ui-right { margin: 0 -5px 0 -4px }
dock divider.ui-bottom { margin: -4px 0 -5px }
region { display: flex; flex-direction: column; flex: 0 1 300px; min-width: 180px; min-height: 0; overflow: hidden; background: var(--background) }
region.ui-bottom { flex-direction: row; flex-basis: 200px; min-height: 80px }
region > panel { flex: 0 1 auto; min-height: 37px; background: transparent; border: none; border-radius: 0; box-shadow: none }
region > panel:last-child { flex: 1 1 auto }
region.ui-bottom > panel { flex: 1 1 0; min-width: 120px }
dock > panel { position: absolute; width: 320px; max-height: 80% }
region > panel > .ui-title, dock > panel > .ui-title { cursor: move }
dock > panel.ui-moving { opacity: 0.8 }
panel.ui-stack > .ui-title { align-items: stretch; gap: 0; padding: 0; font-weight: normal; border-bottom: 1px solid var(--line); overflow: hidden }
panel.ui-stack > .ui-title > tab { flex: 0 1 auto; min-width: 36px; padding: 2px 12px 0 12px; text-overflow: ellipsis }
panel.ui-stack > .ui-body { padding: 0; overflow: hidden }
panel.ui-stack > .ui-body > .ui-page { flex: 1 1 auto; min-height: 0 }
.ui-page > panel { flex: 1 1 auto; min-height: 0; background: transparent; border: none; border-radius: 0; box-shadow: none }
.ui-page > panel > .ui-title { display: none }
.ui-page > panel > .ui-body { padding-top: 10px }
drop { position: absolute; pointer-events: none; background: var(--accent); opacity: 0.3; border-radius: 3px }
drop.ui-line { opacity: 0.9 }

section { gap: 6px; flex-shrink: 0 }
section > .ui-header { display: flex; align-items: center; gap: 6px; min-height: 28px; cursor: pointer; font-weight: bold; white-space: nowrap }
section > .ui-body { gap: 6px; padding: 0 0 6px 0; flex-shrink: 0 }

tabs { display: flex; flex-direction: column; min-height: 0 }
tabs > .ui-bar { display: flex; gap: 2px; border-bottom: 1px solid var(--line); flex-shrink: 0 }
tabs > .ui-pages { flex: 1; min-height: 0 }
page { padding: 10px 0; gap: 6px; min-height: 0 }
tab { padding: 7px 12px 8px 12px; color: var(--muted); white-space: nowrap; cursor: pointer; border-bottom: 2px solid transparent; transition: 90ms }
tab:hover { color: var(--text) }
tab:checked { color: var(--text); border-color: var(--accent) }
tab { display: flex; align-items: center; gap: 8px }
cross { padding: 3px; border-radius: 3px; pointer-events: all }
cross:hover { background: var(--control-hover) }

plot { min-height: 60px; font-size: 12px; background: var(--field); border-radius: var(--radius) }
svg { flex-shrink: 0 }
sparkline { height: 64px; min-width: 60px; color: var(--accent) }
color {
    height: 28px; padding: 4px 8px; min-width: 60px; border-radius: var(--radius);
    background: var(--field); border: 1px solid var(--line); cursor: pointer; transition: 90ms
}
color:hover { border-color: var(--muted) }
picker { cursor: crosshair; pointer-events: all }

tooltip {
    position: absolute; z-index: 2000; padding: 5px 9px; max-width: 320px; pointer-events: none;
    background: var(--raised); border: 1px solid var(--line); border-radius: 5px;
    font-size: 0.9em; box-shadow: 0 4px 14px var(--shadow)
}
)css");
    return sheet;
}

const char* threepp::ui::lightTheme() {

    return R"css(
:root {
    --background: #f3f4f6;
    --surface: rgba(250, 250, 251, 0.96);
    --raised: #ffffff;
    --control: #e6e8ec;
    --control-hover: #d9dce2;
    --control-active: #cfd3da;
    --field: #ffffff;
    --line: rgba(20, 24, 32, 0.14);
    --text: #1c2027;
    --muted: #626a76;
    --accent: #2f74c9;
    --accent-hover: #3d84db;
    --shadow: rgba(20, 24, 32, 0.22);
}
)css";
}
