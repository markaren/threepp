// What a plot::View remembers of the mouse. Window makes one of its own kind.

#ifndef THREEPP_PLOT_VIEWIMPL_HPP
#define THREEPP_PLOT_VIEWIMPL_HPP

#include "Internal.hpp"
#include "threepp/plot/View.hpp"

#include <map>

namespace threepp::plot {

    struct View::Impl {

        enum class Drag { None,
                          Pan,
                          Box,
                          Turn,
                          Legend };

        // An axis on its way to other limits.
        struct Move {
            AxisState* axis;
            Range now, to;
            bool home;// and from there on it follows its data
            bool log;
            bool done{false};
        };

        std::shared_ptr<FigureState> state;
        bool standalone{false};// the whole window is the figure's
        size_t shown{0};

        std::optional<Vector2> pointer;
        Drag drag{Drag::None};
        bool moved{false};
        Vector2 from;
        AxesState* grabbed{nullptr};
        Scale panX, panY;
        View3 turnedFrom;

        std::vector<Move> moves;
        std::map<const AxisState*, Range> homes;// where each was before it was moved

        std::string said;
        float sayFor{0};
        void say(std::string what) {
            said = std::move(what);
            sayFor = 3.f;
        }

        [[nodiscard]] AxesState* axesAt(const Vector2& p) const;
        [[nodiscard]] std::optional<size_t> legendAt(const AxesState& a, const Vector2& p) const;

        // Moves an axis, and those tied to it, there: soon, or now.
        void aim(AxesState& a, bool ofX, const Range& to, bool home);
        void set(AxesState& a, bool ofX, const Range& to);
        void zoom(AxesState& a, const Vector2& at, float by, bool onlyX);
        void reset(AxesState& a);
        bool animate(float dt);
    };

}// namespace threepp::plot

#endif//THREEPP_PLOT_VIEWIMPL_HPP
