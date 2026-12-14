// Numbers to colours. A map is named, or made from colours of your own:
//
//   ax.heatmap(field, {.map = "magma"});
//   ax.heatmap(field, {.map = Colormap({"navy", "white", "crimson"})});
//   ax.heatmap(field, {.map = "viridis_r"});          // reversed

#ifndef THREEPP_PLOT_COLORMAP_HPP
#define THREEPP_PLOT_COLORMAP_HPP

#include "threepp/ui/DrawList.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace threepp::plot {

    struct Theme;

    class Colormap {

    public:
        // For magnitude, dark to light: viridis, magma, inferno, plasma, cividis,
        // ice, ember, gray. One hue: blues. For what has a middle: balance (blue to
        // red), tidal (teal to orange). For angles, the ends alike: compass. For heights, the sea below
        // 0.5: terrain. For depth pictures: rainbow. A name may end in "_r".
        // Throws std::invalid_argument for a name there is not.
        Colormap(const char* name = "viridis");// NOLINT(google-explicit-constructor)
        Colormap(const std::string& name);     // NOLINT(google-explicit-constructor)
        // Evenly spaced colours. Give at least two.
        explicit Colormap(std::vector<ui::Rgba> colors);
        // The same as CSS colours.
        explicit Colormap(const std::vector<std::string>& colors);

        // `t` from 0 to 1; beyond them, the ends.
        [[nodiscard]] ui::Rgba operator()(double t) const;

        [[nodiscard]] Colormap reversed() const;

        // Whether its middle stands for zero, so that a range is laid evenly about zero.
        [[nodiscard]] bool diverging() const { return kind_ == Kind::Balance || kind_ == Kind::Tidal; }

        // The map as it is on a theme's background: what stands for nothing goes back
        // into it.
        [[nodiscard]] Colormap on(const Theme& theme) const;

        [[nodiscard]] static const std::vector<std::string>& names();

    private:
        enum class Kind { Plain,
                          Blues,
                          Balance,
                          Tidal };

        std::vector<ui::Rgba> table_;// 256, evenly spaced
        Kind kind_{Kind::Plain};
        bool turned_{false};

        void fill(const std::vector<ui::Rgba>& knots);
    };

}// namespace threepp::plot

#endif//THREEPP_PLOT_COLORMAP_HPP
