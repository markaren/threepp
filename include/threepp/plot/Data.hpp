// What a plot is given: numbers in whatever container they are in, colours
// however they are written.

#ifndef THREEPP_PLOT_DATA_HPP
#define THREEPP_PLOT_DATA_HPP

#include "threepp/math/Color.hpp"
#include "threepp/ui/DrawList.hpp"

#include <concepts>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace threepp::plot {

    using Range = std::pair<double, double>;

    // A copy of any range of numbers: std::vector<float>, std::array<int, 5>, a
    // span, {1, 2, 3}. NaN is a gap.
    class Values {

    public:
        Values() = default;
        Values(std::initializer_list<double> values): data_(values) {}
        Values(std::vector<double> values): data_(std::move(values)) {}// NOLINT(google-explicit-constructor)

        template<std::ranges::input_range R>
            requires(!std::same_as<std::remove_cvref_t<R>, Values> && std::is_arithmetic_v<std::ranges::range_value_t<R>> &&
                     !std::same_as<std::ranges::range_value_t<R>, char>)// text is not numbers
        Values(R&& values) {// NOLINT(google-explicit-constructor)
            if constexpr (std::ranges::sized_range<R>) data_.reserve(std::ranges::size(values));
            for (const auto v : values) data_.push_back(static_cast<double>(v));
        }

        // `count` values from `first` to `last`, both included.
        static Values linspace(double first, double last, size_t count = 200);

        // f of each of them.
        template<class F>
        [[nodiscard]] Values map(F&& f) const {
            std::vector<double> out;
            out.reserve(data_.size());
            for (const double v : data_) out.push_back(static_cast<double>(f(v)));
            return out;
        }

        [[nodiscard]] size_t size() const { return data_.size(); }
        [[nodiscard]] bool empty() const { return data_.empty(); }
        [[nodiscard]] double operator[](size_t i) const { return data_[i]; }
        [[nodiscard]] auto begin() const { return data_.begin(); }
        [[nodiscard]] auto end() const { return data_.end(); }
        [[nodiscard]] const std::vector<double>& data() const { return data_; }

    private:
        std::vector<double> data_;
    };

    // Numbers where one can stand for all of them: circle(xs, ys, 0.5).
    class Each: public Values {

    public:
        using Values::Values;
        Each() = default;
        Each(Values values): Values(std::move(values)) {}// NOLINT(google-explicit-constructor)
        template<class T>
            requires(std::is_arithmetic_v<T>)
        Each(T value): Values({static_cast<double>(value)}) {}// NOLINT(google-explicit-constructor)

        [[nodiscard]] double operator[](size_t i) const { return data()[size() == 1 ? 0 : i]; }
    };

    // Text that a number is not taken for: line({0, 1, 2}, {0, 1, 4}) is two lists
    // of numbers, and the second not a style.
    struct Label: std::string {

        Label() = default;
        template<class T>
            requires(std::convertible_to<T, std::string_view> && !std::is_arithmetic_v<std::remove_cvref_t<T>> && !std::is_null_pointer_v<std::remove_cvref_t<T>>)
        Label(const T& text): std::string(std::string_view(text)) {}// NOLINT(google-explicit-constructor)
    };

    // Numbers on a grid over x and y. The first row is at the lowest y.
    struct Grid {

        int cols{0}, rows{0};
        std::vector<double> z;// row by row
        Range x, y;           // where the first and the last column and row are

        Grid() = default;
        // Without ranges, x and y count columns and rows. Throws
        // std::invalid_argument if there are not cols * rows values.
        Grid(int cols, int rows, Values z, std::optional<Range> x = {}, std::optional<Range> y = {});
        explicit Grid(const std::vector<std::vector<double>>& rows, std::optional<Range> x = {}, std::optional<Range> y = {});
        // z = f(x, y)
        Grid(const std::function<double(double, double)>& f, Range x, Range y, int cols = 120, int rows = 120);

        [[nodiscard]] double at(int col, int row) const { return z[static_cast<size_t>(row) * cols + col]; }
        // Between the grid's points; NaN outside it.
        [[nodiscard]] double sample(double x, double y) const;
        // The lowest and the highest that are finite.
        [[nodiscard]] Range range() const;
    };

    // A colour: 0x2a78d6, "tomato", "#ff8800", a threepp::Color; or none, and the
    // theme gives one.
    class Ink {

    public:
        Ink() = default;
        Ink(int rgb): rgba_(ui::Rgba::hex(static_cast<std::uint32_t>(rgb))) {}// NOLINT(google-explicit-constructor)
        Ink(Color::ColorName name): Ink(static_cast<int>(name)) {}            // NOLINT(google-explicit-constructor)
        Ink(const ui::Rgba& rgba): rgba_(rgba) {}                             // NOLINT(google-explicit-constructor)
        Ink(const Color& color): rgba_(ui::Rgba::fromColor(color)) {}         // NOLINT(google-explicit-constructor)
        // Throws std::invalid_argument for a name CSS does not know.
        Ink(const char* css);       // NOLINT(google-explicit-constructor)
        Ink(const std::string& css);// NOLINT(google-explicit-constructor)

        [[nodiscard]] explicit operator bool() const { return rgba_.has_value(); }
        [[nodiscard]] ui::Rgba operator*() const { return *rgba_; }
        [[nodiscard]] ui::Rgba valueOr(const ui::Rgba& other) const { return rgba_.value_or(other); }

    private:
        std::optional<ui::Rgba> rgba_;
    };

}// namespace threepp::plot

#endif//THREEPP_PLOT_DATA_HPP
