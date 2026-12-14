// The colours and sizes of a plot that do not belong to its data.

#ifndef THREEPP_PLOT_THEME_HPP
#define THREEPP_PLOT_THEME_HPP

#include "threepp/ui/DrawList.hpp"

#include <string>
#include <vector>

namespace threepp::plot {

    struct Theme {

        ui::Rgba background;
        ui::Rgba text; // titles, the numbers in a tooltip
        ui::Rgba muted;// ticks, axis labels, the legend
        ui::Rgba grid;
        ui::Rgba axis;// the line at zero
        // Given to marks in this order. A ninth is not made up: it takes the first again.
        std::vector<ui::Rgba> series;
        ui::Rgba middle;// what zero is in a map that diverges

        float fontSize{13};
        float titleSize{17};
        float glow{0};// of every line that does not say otherwise

        static Theme dark();
        static Theme light();
        // Black on white and nothing around it, in the sizes a printed column wants.
        static Theme paper();
        // Deep blue, with lines that shine.
        static Theme neon();

        // "dark", "light", "paper" or "neon". Throws std::invalid_argument otherwise.
        static Theme named(const std::string& name);

        // What a figure has that is not given one. Dark at first.
        static void setDefault(const Theme& theme);
        static const Theme& standard();
    };

}// namespace threepp::plot

#endif//THREEPP_PLOT_THEME_HPP
