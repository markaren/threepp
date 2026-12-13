// Places a tree of elements: CSS flexbox (with wrapping), a block as a column,
// grids of rows as tall as their content, and absolute children.
//
// Sizes are found by measuring (how large would you be in this much room?) and
// fixed on the way down again. Measurements are remembered per element for the
// length of one pass, so nesting costs no more than the number of elements.

#ifndef THREEPP_UI_LAYOUT_HPP
#define THREEPP_UI_LAYOUT_HPP

#include "threepp/ui/Element.hpp"

#include <optional>

namespace threepp::ui {

    class Layout {

    public:
        Layout(float width, float height, float rootFontSize);

        // Lays `root` out to fill the viewport.
        void run(Element& root);

    private:
        // How much room there is along an axis.
        struct Room {
            enum Mode { Exact,
                        AtMost,
                        Free };
            float size;
            Mode mode;

            static Room exact(float v) { return {v, Exact}; }
            static Room atMost(float v) { return v < kInfinity ? Room{v, AtMost} : Room{kInfinity, Free}; }
            static Room free() { return {kInfinity, Free}; }
            [[nodiscard]] Room less(float by) const;
        };

        static constexpr float kInfinity = std::numeric_limits<float>::infinity();

        struct Item {
            Element* element;
            std::array<float, 4> margin{};
            unsigned int autoMargins{0};// bit per side
            float base{}, min{}, max{};
            float main{}, cross{};
            float pos{};
            bool frozen{false};
        };

        float width_, height_, rootFontSize_;
        unsigned int pass_;

        // Pixels, or nothing for auto and for a percentage of the unknown.
        [[nodiscard]] std::optional<float> resolve(const Length& l, const Element& e, float of) const;
        [[nodiscard]] float resolveOr(const Length& l, const Element& e, float of, float otherwise) const;
        [[nodiscard]] float clampWidth(float w, const Element& e, float of) const;
        [[nodiscard]] float clampHeight(float h, const Element& e, float of) const;

        // The border box `e` takes in this room. `pw`, `ph`: the inside of its
        // parent, which percentages refer to; NaN where not known yet.
        Size measure(Element& e, Room w, Room h, float pw, float ph);
        // Gives `e` its box and places what is inside it.
        void place(Element& e, const Rect& box);

        Size content(Element& e, Room w, Room h, bool commit, float x, float y);
        Size flex(Element& e, Room w, Room h, bool commit, float x, float y);
        Size grid(Element& e, Room w, Room h, bool commit, float x, float y);
        void placeAbsolute(Element& parent, Element& child);

        // As narrow as `e` gets by what is in it, whatever width it asks for.
        float contentMinimum(Element& e);
        // The same of an item with its own width taken into account.
        float minContentWidth(Element& e);
        float baseline(Element& e, float width);
        void preparePadding(Element& e, float pw);
    };

}// namespace threepp::ui

#endif//THREEPP_UI_LAYOUT_HPP
