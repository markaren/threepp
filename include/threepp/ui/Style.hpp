// How elements look and are laid out, written as CSS.
//
// The subset is the part of CSS an application's interface uses; the names and
// the meaning are CSS's own, so what you know from the web holds:
//
//   selectors   type, .class, #id, *, :hover :active :focus :disabled :checked
//               :first-child :last-child, descendant (a b), child (a > b), lists
//   variables   --name: value; on any rule, inherited, read with var(--name)
//   units       px (or none), %, em, rem, vw, vh, auto
//
// Three differences, all towards less surprise: every size is a border-box
// size, a percentage height works without its ancestors having one when the
// parent's is known, and an absolutely placed element is placed in its parent.
// doc/ui.md lists the properties.

#ifndef THREEPP_UI_STYLE_HPP
#define THREEPP_UI_STYLE_HPP

#include "threepp/ui/DrawList.hpp"

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace threepp::ui {

    class Element;

    struct Length {

        enum Unit : std::uint8_t { Auto,
                                   Px,
                                   Percent,
                                   Em,
                                   Rem,
                                   Vw,
                                   Vh,
                                   Fr };

        float value{};
        Unit unit{Auto};

        Length() = default;
        Length(float px): value(px), unit(Px) {}// NOLINT(google-explicit-constructor)
        Length(float value, Unit unit): value(value), unit(unit) {}

        [[nodiscard]] bool isAuto() const { return unit == Auto; }

        bool operator==(const Length&) const = default;
    };

    enum class Display : std::uint8_t { None,
                                        Block,
                                        Flex,
                                        Grid };
    enum class Direction : std::uint8_t { Row,
                                          Column,
                                          RowReverse,
                                          ColumnReverse };
    enum class Justify : std::uint8_t { Start,
                                        Center,
                                        End,
                                        SpaceBetween,
                                        SpaceAround,
                                        SpaceEvenly };
    enum class Align : std::uint8_t { Auto,
                                      Start,
                                      Center,
                                      End,
                                      Stretch,
                                      Baseline };
    enum class Overflow : std::uint8_t { Visible,
                                         Hidden,
                                         Scroll };
    enum class TextAlign : std::uint8_t { Left,
                                          Center,
                                          Right };
    enum class Cursor : std::uint8_t { Default,
                                       Pointer,
                                       Text,
                                       Move,
                                       ResizeH,
                                       ResizeV,
                                       ResizeNWSE,
                                       Crosshair };
    // Whether the pointer stops at an element or goes on to what is behind it,
    // the 3D scene in the end. Auto: it stops at an element that can be seen
    // (a background, a border, a picture) or that handles the pointer, and
    // passes through a box that only arranges others.
    enum class PointerEvents : std::uint8_t { Auto,
                                              None,
                                              All };

    struct BoxShadow {
        float x{}, y{}, blur{}, spread{};
        Rgba color;

        bool operator==(const BoxShadow&) const = default;
    };

    // The properties that a transition animates.
    struct Looks {

        Rgba color{1.f, 1.f, 1.f, 1.f};
        Rgba background;
        Rgba background2;// the far end of a gradient
        Rgba borderColor;
        std::array<std::optional<Rgba>, 4> sideColors;// top, right, bottom, left: where it is another
        BoxShadow shadow;
        float opacity{1.f};
        Length translate[2]{0.f, 0.f};

        [[nodiscard]] Rgba border(int side) const { return sideColors[side].value_or(borderColor); }
        [[nodiscard]] Looks mix(const Looks& to, float t) const;
        bool operator==(const Looks&) const = default;
    };

    // Every property with a value: what the cascade came to for one element.
    struct ComputedStyle {

        // Layout. A change here costs a new layout.
        struct Layout {

            Display display{Display::Block};
            Direction direction{Direction::Row};
            bool wrap{false};
            Justify justify{Justify::Start};
            Align alignItems{Align::Stretch};
            Align alignSelf{Align::Auto};
            float grow{0.f}, shrink{1.f};
            Length basis;
            Length rowGap{0.f}, columnGap{0.f};
            std::vector<Length> columns;// grid-template-columns; Auto is max-content
            int columnSpan{1};

            Length width, height, minWidth, minHeight, maxWidth, maxHeight;
            // top, right, bottom, left
            std::array<Length, 4> margin{0.f, 0.f, 0.f, 0.f};
            std::array<Length, 4> padding{0.f, 0.f, 0.f, 0.f};
            std::array<float, 4> border{};
            std::array<Length, 4> inset;
            bool absolute{false};
            bool sticky{false};// stays at `top` of its parent while that is scrolled down
            Overflow overflow{Overflow::Visible};
            bool sideways{false};// overflow-x: scrolls to the left and right as well

            float fontSize{14.f};// resolved, in UI units
            bool bold{false};
            std::string fontFamily;// or several, separated by commas: the first there is
            float lineHeight{1.35f};// of the font size
            float linePixels{0.f};  // what it was given in pixels, as it is inherited; 0: by the font size
            float letterSpacing{0.f};
            bool noWrap{false};
            bool ellipsis{false};
            bool uppercase{false};
            TextAlign textAlign{TextAlign::Left};

            bool operator==(const Layout&) const = default;
        } layout;

        Looks looks;

        bool gradient{false};
        float gradientAngle{3.14159265f};
        Radii radii{};
        int zIndex{0};
        Cursor cursor{Cursor::Default};
        PointerEvents pointerEvents{PointerEvents::Auto};
        float transition{0.f};// seconds

        // --name -> value, variables in it already replaced.
        std::shared_ptr<const std::map<std::string, std::string, std::less<>>> variables;
    };

    struct Declaration {
        std::string property;
        std::string value;
    };

    // "color: red; padding: 4px 8px" -> declarations. Comments are skipped.
    [[nodiscard]] std::vector<Declaration> parseDeclarations(std::string_view css);

    // What a declaration does to a style. Empty when the property is unknown or
    // the value makes no sense for it; that is also logged, once per text.
    // `rootFontSize` and the parent's font size are what rem and em refer to.
    void applyDeclaration(ComputedStyle& style, const ComputedStyle& parent, float rootFontSize,
                          const std::string& property, const std::string& value);

    class StyleSheet {

    public:
        StyleSheet() = default;
        explicit StyleSheet(std::string_view css) { add(css); }

        // Appends rules. Later rules win over earlier ones of the same specificity.
        void add(std::string_view css);
        void clear();
        [[nodiscard]] bool empty() const { return rules_.empty(); }

        struct Match {
            int specificity;
            size_t order;
            const std::vector<Declaration>* declarations;
        };
        void collect(const Element& element, std::vector<Match>& out) const;

    private:
        struct Simple {// one compound selector
            std::string type;
            std::string id;
            std::vector<std::string> classes;
            unsigned int states{0};
            bool child{false};// joined to the one before it by '>'
        };
        struct Rule {
            std::vector<Simple> selector;
            int specificity{};
            std::shared_ptr<std::vector<Declaration>> declarations;
        };
        std::vector<Rule> rules_;
        // Where an element's rules can be: under the type of the last compound, else under
        // its first class, else among the rest. Only those are tried.
        std::unordered_map<std::string, std::vector<size_t>> byType_, byClass_;
        std::vector<size_t> others_;

        static bool matches(const Simple& simple, const Element& element);
        static bool matches(const std::vector<Simple>& selector, size_t last, const Element& element);
        static bool parseSelector(std::string_view text, Rule& rule);
    };

    // The look every document starts from: the widgets' structure and the dark
    // theme's variables. Overriding a variable (--accent, --surface, ...) on
    // :root restyles everything that uses it.
    [[nodiscard]] const StyleSheet& defaultStyleSheet();
    // The variables of the light theme, as CSS for Document::addStyleSheet.
    [[nodiscard]] const char* lightTheme();

}// namespace threepp::ui

#endif//THREEPP_UI_STYLE_HPP
