// What plots do with numbers before they draw them: ticks and how they are
// written, grids, statistics, contours, the Fourier transform.

#include "Internal.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

using namespace threepp;
using namespace threepp::plot;

namespace {

    const std::string kMinus = "\xE2\x88\x92";

    std::string fixed(double v, int decimals) {
        char buffer[400];
        const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), std::abs(v), std::chars_format::fixed, decimals);
        return {buffer, end};
    }

    // Decimals that tell v from v + step.
    int decimalsFor(double step) {
        if (!(step > 0) || !std::isfinite(step)) return 0;
        int d = std::max(0, static_cast<int>(std::ceil(-std::log10(step) - 1.0e-9)));
        // 2.5 takes one more than 2.
        const double first = step * std::pow(10., d);
        if (std::abs(first - std::round(first)) > 1.0e-6 * first) ++d;
        return std::min(d, 16);
    }

    std::string signedText(double v, const std::string& digits) {
        const bool zero = digits.find_first_not_of("0.,") == std::string::npos;
        return v < 0 && !zero ? kMinus + digits : digits;
    }

    std::string separated(std::string digits) {
        size_t end = digits.find('.');
        if (end == std::string::npos) end = digits.size();
        if (end > 4) {
            for (size_t i = end; i > 3; i -= 3) digits.insert(i - 3, i - 3 == 0 ? "" : ",");
        }
        return digits;
    }

}// namespace

// ---- Values, Grid, Ink ---------------------------------------------------------

Values Values::linspace(double first, double last, size_t count) {
    std::vector<double> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = count > 1 ? first + (last - first) * static_cast<double>(i) / static_cast<double>(count - 1) : first;
    return out;
}

Grid::Grid(int cols, int rows, Values values, std::optional<Range> xs, std::optional<Range> ys)
    : cols(cols), rows(rows), z(values.data()), x(xs.value_or(Range{0, std::max(0, cols - 1)})), y(ys.value_or(Range{0, std::max(0, rows - 1)})) {
    if (cols < 1 || rows < 1 || z.size() != static_cast<size_t>(cols) * rows)
        throw std::invalid_argument("plot::Grid: " + std::to_string(cols) + " by " + std::to_string(rows) + " takes as many values, not " + std::to_string(z.size()));
}

Grid::Grid(const std::vector<std::vector<double>>& lines, std::optional<Range> xs, std::optional<Range> ys)
    : Grid(lines.empty() ? 0 : static_cast<int>(lines.front().size()), static_cast<int>(lines.size()), [&] {
          std::vector<double> all;
          for (const auto& line : lines) all.insert(all.end(), line.begin(), line.end());
          return Values(std::move(all));
      }(), xs, ys) {}

Grid::Grid(const std::function<double(double, double)>& f, Range xs, Range ys, int cols, int rows): cols(cols), rows(rows), x(xs), y(ys) {
    if (cols < 2 || rows < 2) throw std::invalid_argument("plot::Grid: at least two columns and rows");
    z.reserve(static_cast<size_t>(cols) * rows);
    for (int j = 0; j < rows; ++j) {
        for (int i = 0; i < cols; ++i) z.push_back(f(x.first + (x.second - x.first) * i / (cols - 1), y.first + (y.second - y.first) * j / (rows - 1)));
    }
}

double Grid::sample(double px, double py) const {
    const double fx = cols > 1 ? (px - x.first) / (x.second - x.first) * (cols - 1) : 0.0, fy = rows > 1 ? (py - y.first) / (y.second - y.first) * (rows - 1) : 0.0;
    if (!(fx >= -1.0e-9 && fy >= -1.0e-9 && fx <= cols - 1 + 1.0e-9 && fy <= rows - 1 + 1.0e-9)) return kNaN;
    const int i = std::clamp(static_cast<int>(fx), 0, std::max(0, cols - 2)), j = std::clamp(static_cast<int>(fy), 0, std::max(0, rows - 2));
    const int i1 = std::min(i + 1, cols - 1), j1 = std::min(j + 1, rows - 1);
    const double u = fx - i, v = fy - j;
    return (at(i, j) * (1 - u) + at(i1, j) * u) * (1 - v) + (at(i, j1) * (1 - u) + at(i1, j1) * u) * v;
}

Range Grid::range() const {
    double lo = kInf, hi = -kInf;
    for (const double v : z) {
        if (!std::isfinite(v)) continue;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    return lo <= hi ? Range{lo, hi} : Range{0, 1};
}

Ink::Ink(const std::string& css): rgba_(ui::Rgba::parse(css)) {
    if (!rgba_ && !css.empty()) throw std::invalid_argument("plot: '" + css + "' is not a colour");
}

Ink::Ink(const char* css): Ink(std::string(css ? css : "")) {}

Range threepp::plot::colorRange(const std::optional<Range>& asked, const Colormap& map, Range data) {
    if (asked) return *asked;
    if (map.diverging()) {
        const double most = std::max(std::abs(data.first), std::abs(data.second));
        return {-most, most};
    }
    return data;
}

// ---- Ticks ----------------------------------------------------------------------

std::string threepp::plot::formatNumber(double v, double step, bool compact) {
    if (!std::isfinite(v)) return "\xE2\x80\x93";
    if (compact) {
        for (const auto& [size, name] : {std::pair{1.0e12, "T"}, std::pair{1.0e9, "G"}, std::pair{1.0e6, "M"}, std::pair{1.0e3, "k"}}) {
            if (std::abs(v) >= size * 0.9999) return signedText(v, fixed(v / size, decimalsFor(step / size))) + name;
        }
        if (v == 0) return "0";
    }
    return signedText(v, separated(fixed(v, decimalsFor(step))));
}

std::string threepp::plot::formatValue(double v) {
    if (!std::isfinite(v)) return "\xE2\x80\x93";
    if (v == 0) return "0";
    const double size = std::abs(v);
    const int power = static_cast<int>(std::floor(std::log10(size)));
    if (power >= 7 || power < -4) {
        std::string digits = fixed(v / std::pow(10., power), 3);
        while (digits.back() == '0') digits.pop_back();
        if (digits.back() == '.') digits.pop_back();
        return signedText(v, digits) + "\xC2\xB7" "10^{" + (power < 0 ? kMinus : "") + std::to_string(std::abs(power)) + "}";
    }
    std::string digits = fixed(v, std::clamp(3 - power, 0, 8));
    if (digits.find('.') != std::string::npos) {
        while (digits.back() == '0') digits.pop_back();
        if (digits.back() == '.') digits.pop_back();
    }
    return signedText(v, separated(digits));
}

std::vector<std::string> threepp::plot::formatValues(const std::vector<double>& values) {
    std::vector<std::string> out;
    for (const double v : values) out.push_back(formatValue(v));
    double gap = kInf;
    for (size_t i = 0; i + 1 < values.size(); ++i) gap = std::min(gap, values[i + 1] - values[i]);
    if (!(gap > 0) || std::adjacent_find(out.begin(), out.end()) == out.end()) return out;
    // Each to a hundredth of what is between the nearest two.
    double step = 1;
    for (int d = 0; d < 16 && std::any_of(values.begin(), values.end(), [&](double v) { return std::abs(v - std::round(v / step) * step) > 0.01 * gap; }); ++d) step /= 10;
    for (size_t i = 0; i < values.size(); ++i) out[i] = formatNumber(values[i], step);
    return out;
}

std::string threepp::plot::formatWith(const std::string& format, double v) {

    // One conversion of a double, and nothing else that printf would take.
    const auto refuse = [&] { throw std::invalid_argument("plot: '" + format + "' is not a format for one number, as \"%.1f s\""); };
    bool found = false;
    for (size_t i = 0; i < format.size(); ++i) {
        if (format[i] != '%') continue;
        if (i + 1 < format.size() && format[i + 1] == '%') {
            ++i;
            continue;
        }
        const size_t end = format.find_first_not_of("-+ #0123456789.", i + 1);
        if (found || end == std::string::npos || std::string_view("feEgG").find(format[end]) == std::string_view::npos || end - i > 8) refuse();
        found = true;
        i = end;
    }
    if (!found) refuse();

    char buffer[512];
    std::snprintf(buffer, sizeof(buffer), format.c_str(), v);
    std::string s = buffer;
    if (const size_t at = s.find('-'); at != std::string::npos && at + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[at + 1])) && v < 0) s.replace(at, 1, kMinus);
    return s;
}

double threepp::plot::niceStep(double lo, double hi, double most) {
    const double rough = (hi - lo) / std::max(1.0, most);
    if (!(rough > 0) || !std::isfinite(rough)) return 1;
    const double ten = std::pow(10., std::floor(std::log10(rough)));
    for (const double k : {1.0, 2.0, 2.5, 5.0}) {
        // 25 is round, 2.5 and 0.25 take a decimal more than their neighbours.
        if (k == 2.5 && ten < 9) continue;
        if (k * ten >= rough * 0.999) return k * ten;
    }
    return 10 * ten;
}

Range threepp::plot::widened(Range r, bool log) {
    // What differs by no more than rounding is one value.
    if (std::abs(r.second - r.first) > 5.0e-15 * std::max(std::abs(r.first), std::abs(r.second))) return r;
    if (log) return {r.first / 2, r.first * 2};
    const double by = r.first == 0 ? 0.5 : std::abs(r.first) * 0.1;
    return {r.first - by, r.first + by};
}

double threepp::plot::commonStep(const std::vector<double>& values, int decimals) {
    double step = 1;
    for (int d = 0; d < decimals; ++d) {
        const bool whole = std::all_of(values.begin(), values.end(), [&](double v) { return !std::isfinite(v) || std::abs(v / step - std::round(v / step)) < 1.0e-6 * std::max(1.0, std::abs(v / step)); });
        if (whole) break;
        step /= 10;
    }
    return step;
}

Range threepp::plot::roomy(double lo, double hi, double most, bool zeroLow, bool zeroHigh) {
    // Down to zero, if it is not far, and not past it.
    if (zeroLow || (lo >= 0 && lo <= 0.2 * hi)) lo = std::min(0.0, lo);
    if (zeroHigh || (hi <= 0 && hi >= 0.2 * lo)) hi = std::max(0.0, hi);
    const double air = 0.04 * (hi - lo);
    // To the next tick if it is less than half a step away, and otherwise past the data
    // by a little. The ticks are those of the limits that come of it.
    Range r{lo, hi};
    for (int i = 0; i < 3; ++i) {
        const double step = niceStep(r.first, r.second, most), down = std::floor(lo / step + 1.0e-9) * step, up = std::ceil(hi / step - 1.0e-9) * step;
        r = {lo - down <= 0.5 * step ? down : lo - air, up - hi <= 0.5 * step ? up : hi + air};
        if (niceStep(r.first, r.second, most) == step) break;
    }
    return r;
}

Ticks threepp::plot::linearTicks(double lo, double hi, double most) {

    Ticks out;
    const double a = std::min(lo, hi), b = std::max(lo, hi), step = niceStep(a, b, most);
    out.step = step;
    const double largest = std::max(std::abs(a), std::abs(b));
    const bool compact = largest >= 1.0e4 && step < 1.0e15 && (b - a) / largest > 0.02;
    // What is small has its power of ten said once, for all of them.
    double unit = 1;
    if (largest < 1.0e-3 || largest >= 1.0e15) {
        const int power = static_cast<int>(std::floor(std::log10(std::max(largest, 1.0e-300))));
        unit = std::pow(10., power);
        out.exponent = "\xC3\x97" "10^{" + (power < 0 ? kMinus : "") + std::to_string(std::abs(power)) + "}";
    }
    for (double i = std::ceil(a / step - 1.0e-6); i * step <= b + 1.0e-6 * step; ++i) {
        const double v = i * step;
        out.ticks.push_back({v, formatNumber(v / unit, step / unit, compact)});
        if (out.ticks.size() > 200) break;
    }
    return out;
}

Ticks threepp::plot::logTicks(double lo, double hi, double most) {

    Ticks out;
    const double a = std::min(lo, hi), b = std::max(lo, hi);
    if (!(a > 0 && b > a && std::isfinite(b))) return out;
    const double decades = std::log10(b / a);
    if (decades < 1.2) {// too few powers of ten to go by
        out = linearTicks(a, b, most);
        std::erase_if(out.ticks, [](const Tick& t) { return t.at <= 0; });
        return out;
    }

    const int first = static_cast<int>(std::floor(std::log10(a) + 1.0e-9)), last = static_cast<int>(std::ceil(std::log10(b) - 1.0e-9));
    const int every = std::max(1, static_cast<int>(std::ceil((decades + 1) / std::max(1.0, most))));
    const bool plain = first >= -3 && last <= 4;
    for (int p = first; p <= last; ++p) {
        const double v = std::pow(10., p);
        if (v >= a * (1 - 1.0e-9) && v <= b * (1 + 1.0e-9)) {
            const bool named = (p - first) % every == 0;
            std::string text;
            if (named) text = plain ? formatNumber(v, v) : "10^{" + (p < 0 ? kMinus : "") + std::to_string(std::abs(p)) + "}";
            out.ticks.push_back({v, text, !named});
        }
        if (every == 1 && decades < 7) {
            for (int k = 2; k < 10; ++k) {
                if (k * v > a && k * v < b) out.ticks.push_back({k * v, "", true});
            }
        }
    }
    return out;
}

namespace {

    const char* const kMonths[]{"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};

    std::chrono::year_month_day dateOf(double t) {
        using namespace std::chrono;
        return floor<days>(sys_seconds(seconds(static_cast<long long>(std::floor(t)))));
    }
    // "14 Dec"
    std::string shortText(const std::chrono::year_month_day& d) { return std::to_string(static_cast<unsigned>(d.day())) + " " + kMonths[static_cast<unsigned>(d.month()) - 1]; }

}// namespace

std::string threepp::plot::dayText(double t) {
    if (std::abs(t) > 1.0e11) return formatValue(t);
    const auto d = dateOf(t);
    return shortText(d) + " " + std::to_string(static_cast<int>(d.year()));
}

Ticks threepp::plot::timeTicks(double lo, double hi, double most) {

    using namespace std::chrono;
    Ticks out;
    const double a = std::min(lo, hi), b = std::max(lo, hi), rough = (b - a) / std::max(1.0, most);
    if (!(b > a) || std::abs(a) > 1.0e11 || std::abs(b) > 1.0e11) return linearTicks(lo, hi, most);

    const auto date = dateOf;
    const auto two = [](int v) { return (v < 10 ? "0" : "") + std::to_string(v); };

    constexpr double day = 86400;
    if (rough <= day / 2) {
        double step = day / 2;
        if (rough < 1) {
            step = niceStep(a, b, most);
        } else {
            for (const double s : {1., 2., 5., 10., 15., 30., 60., 120., 300., 600., 900., 1800., 3600., 7200., 10800., 21600., 43200.}) {
                if (s >= rough) {
                    step = s;
                    break;
                }
            }
        }
        out.step = step;
        const double base = std::floor(a / day) * day;
        for (double i = std::ceil((a - base) / step - 1.0e-6); base + i * step <= b + 1.0e-6 * step; ++i) {
            const double t = base + i * step;
            const double within = t - std::floor(t / day + 1.0e-9) * day;
            const int total = static_cast<int>(std::floor(within + 1.0e-6)), h = total / 3600, m = total / 60 % 60, s = total % 60;
            std::string text = two(h) + ":" + two(m);
            if (step < 60) text += ":" + two(s);
            if (step < 1) text += formatNumber(within - total, step).substr(1);
            if (total == 0 && step >= 60 && !out.ticks.empty()) text = shortText(date(t + 1));
            out.ticks.push_back({t, text});
            if (out.ticks.size() > 200) break;
        }
        // The day of the first of them, which need not be that of where the axis begins.
        out.context = dayText(out.ticks.empty() ? a : out.ticks.front().at + 1.0e-3);
        return out;
    }

    const auto stamp = [](const year_month_day& d) { return static_cast<double>(sys_days(d).time_since_epoch().count()) * day; };
    const auto first = date(a);
    if (rough <= 16 * day) {
        const int step = rough <= day ? 1 : rough <= 2 * day ? 2 : rough <= 7 * day ? 7 : 14;
        out.step = step * day;
        // From one Monday, so that weeks stay where they are when the view moves.
        const double monday = 4 * day;
        auto year = first.year();
        for (double i = std::ceil((a - monday) / (step * day) - 1.0e-9); monday + i * step * day <= b; ++i) {
            const auto d = date(monday + i * step * day + 1);
            std::string text = shortText(d);
            // The year under the axis is that of the first of them.
            if (d.year() != year && !out.ticks.empty()) text += " " + std::to_string(static_cast<int>(d.year()));
            year = d.year();
            if (out.ticks.empty()) out.context = std::to_string(static_cast<int>(year));
            out.ticks.push_back({monday + i * step * day, std::move(text)});
        }
        if (out.ticks.empty()) out.context = std::to_string(static_cast<int>(first.year()));
        return out;
    }
    const double month = 30.4 * day;
    if (rough <= 7 * month) {
        const int step = rough <= month * 1.05 ? 1 : rough <= 2.1 * month ? 2 : rough <= 3.1 * month ? 3 : 6;
        out.step = step * month;
        for (auto m = first.year() / January; stamp(m / 1) <= b; m += std::chrono::months(step)) {
            const double t = stamp(m / 1);
            if (t < a) continue;
            const bool newYear = m.month() == January;
            // Where the first of them does not say the year, it is under the axis.
            if (out.ticks.empty() && !newYear) out.context = std::to_string(static_cast<int>(m.year()));
            out.ticks.push_back({t, newYear ? std::to_string(static_cast<int>(m.year())) : kMonths[static_cast<unsigned>(m.month()) - 1]});
        }
        return out;
    }
    const double years = niceStep(0, (b - a) / (365.25 * day), most), step = std::max(1.0, std::round(years));
    out.step = step * 365.25 * day;
    for (int y = static_cast<int>(std::floor(static_cast<int>(first.year()) / step) * step); stamp(year(y) / 1 / 1) <= b; y += static_cast<int>(step)) {
        if (stamp(year(y) / 1 / 1) >= a) out.ticks.push_back({stamp(year(y) / 1 / 1), std::to_string(y)});
    }
    return out;
}

// ---- Statistics -------------------------------------------------------------------

double threepp::plot::quantile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return kNaN;
    const double at = q * static_cast<double>(sorted.size() - 1);
    const auto i = static_cast<size_t>(at);
    const size_t k = std::min(i + 1, sorted.size() - 1);
    return sorted[i] + (sorted[k] - sorted[i]) * (at - static_cast<double>(i));
}

double threepp::plot::bandwidth(const std::vector<double>& samples) {
    // Silverman's rule of thumb.
    if (samples.size() < 2) return 1;
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const double n = static_cast<double>(samples.size()), mean = std::accumulate(samples.begin(), samples.end(), 0.0) / n;
    double variance = 0;
    for (const double v : samples) variance += (v - mean) * (v - mean);
    const double deviation = std::sqrt(variance / (n - 1)), spread = (quantile(sorted, 0.75) - quantile(sorted, 0.25)) / 1.34;
    const double width = spread > 0 ? std::min(deviation, spread) : deviation;
    return width > 0 ? 0.9 * width * std::pow(n, -0.2) : std::max(1.0e-9, std::abs(mean) * 0.01);
}

std::vector<double> threepp::plot::density(const std::vector<double>& samples, const std::vector<double>& at, double h) {
    if (h <= 0) h = bandwidth(samples);
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    std::vector<double> out;
    out.reserve(at.size());
    const double k = 1 / (static_cast<double>(std::max<size_t>(1, samples.size())) * h * std::sqrt(2 * std::numbers::pi));
    for (const double x : at) {
        // What is further than four widths away does not count.
        auto it = std::lower_bound(sorted.begin(), sorted.end(), x - 4 * h);
        const auto end = std::upper_bound(it, sorted.end(), x + 4 * h);
        double sum = 0;
        for (; it != end; ++it) sum += std::exp(-0.5 * (x - *it) * (x - *it) / (h * h));
        out.push_back(sum * k);
    }
    return out;
}

void threepp::plot::fft(std::vector<double>& re, std::vector<double>& im) {
    const size_t n = re.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t size = 2; size <= n; size <<= 1) {
        const double turn = -2 * std::numbers::pi / static_cast<double>(size);
        for (size_t k = 0; k < size / 2; ++k) {
            const double wr = std::cos(turn * static_cast<double>(k)), wi = std::sin(turn * static_cast<double>(k));
            for (size_t i = k; i < n; i += size) {
                const size_t j = i + size / 2;
                const double r = re[j] * wr - im[j] * wi, m = re[j] * wi + im[j] * wr;
                re[j] = re[i] - r;
                im[j] = im[i] - m;
                re[i] += r;
                im[i] += m;
            }
        }
    }
}

// ---- Contours -----------------------------------------------------------------------

Grid threepp::plot::refined(const Grid& g, int factor) {

    if (factor <= 1 || g.cols < 2 || g.rows < 2) return g;
    const int cols = (g.cols - 1) * factor + 1, rows = (g.rows - 1) * factor + 1;
    // Catmull-Rom, and a straight line where a neighbour is missing.
    const auto between = [](double a, double b, double c, double d, double t) {
        if (t == 0) return b;
        if (!std::isfinite(a)) a = 2 * b - c;
        if (!std::isfinite(d)) d = 2 * c - b;
        return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
    };
    std::vector<double> wide(static_cast<size_t>(cols) * g.rows), out(static_cast<size_t>(cols) * rows);
    for (int j = 0; j < g.rows; ++j) {
        for (int i = 0; i < cols; ++i) {
            const int k = std::min(i / factor, g.cols - 2);
            const double t = static_cast<double>(i - k * factor) / factor;
            const auto at = [&](int c) { return c < 0 || c >= g.cols ? kNaN : g.at(c, j); };
            wide[static_cast<size_t>(j) * cols + i] = t == 1 ? at(k + 1) : between(at(k - 1), at(k), at(k + 1), at(k + 2), t);
        }
    }
    for (int j = 0; j < rows; ++j) {
        const int k = std::min(j / factor, g.rows - 2);
        const double t = static_cast<double>(j - k * factor) / factor;
        for (int i = 0; i < cols; ++i) {
            const auto at = [&](int r) { return r < 0 || r >= g.rows ? kNaN : wide[static_cast<size_t>(r) * cols + i]; };
            out[static_cast<size_t>(j) * cols + i] = t == 1 ? at(k + 1) : between(at(k - 1), at(k), at(k + 1), at(k + 2), t);
        }
    }
    return {cols, rows, Values(std::move(out)), g.x, g.y};
}

std::vector<Points> threepp::plot::isolines(const Grid& g, double level) {

    // Marching squares. Every crossing lies on an edge of the grid, and an edge has
    // a number, so the pieces are joined by it and not by where they end.
    struct Link {
        long long other[2]{-1, -1};
        Vector2 at;
        bool used{false};
    };
    std::unordered_map<long long, Link> links;
    const auto edge = [&](int i, int j, bool up) { return (static_cast<long long>(j) * g.cols + i) * 2 + (up ? 1 : 0); };
    const auto cross = [&](int i, int j, bool up) {
        const long long id = edge(i, j, up);
        auto& link = links[id];
        const double a = g.at(i, j) - level, b = (up ? g.at(i, j + 1) : g.at(i + 1, j)) - level;
        const double t = a == b ? 0.5 : a / (a - b);
        link.at = Vector2(static_cast<float>(i + (up ? 0 : t)), static_cast<float>(j + (up ? t : 0)));
        return id;
    };
    const auto join = [&](long long a, long long b) {
        for (const auto& [from, to] : {std::pair{a, b}, std::pair{b, a}}) {
            auto& l = links[from];
            (l.other[0] < 0 ? l.other[0] : l.other[1]) = to;
        }
    };

    for (int j = 0; j + 1 < g.rows; ++j) {
        for (int i = 0; i + 1 < g.cols; ++i) {
            const double a = g.at(i, j), b = g.at(i + 1, j), c = g.at(i + 1, j + 1), d = g.at(i, j + 1);
            if (!std::isfinite(a + b + c + d)) continue;
            const int which = (a >= level) | (b >= level) << 1 | (c >= level) << 2 | (d >= level) << 3;
            if (which == 0 || which == 15) continue;
            const auto bottom = [&] { return cross(i, j, false); };
            const auto right = [&] { return cross(i + 1, j, true); };
            const auto top = [&] { return cross(i, j + 1, false); };
            const auto left = [&] { return cross(i, j, true); };
            switch (which) {
                case 1:
                case 14: join(left(), bottom()); break;
                case 2:
                case 13: join(bottom(), right()); break;
                case 3:
                case 12: join(left(), right()); break;
                case 4:
                case 11: join(right(), top()); break;
                case 6:
                case 9: join(bottom(), top()); break;
                case 7:
                case 8: join(left(), top()); break;
                default: {// a saddle: the middle decides
                    const bool high = (a + b + c + d) / 4 >= level;
                    if ((which == 5) == high) {
                        join(left(), top());
                        join(bottom(), right());
                    } else {
                        join(left(), bottom());
                        join(right(), top());
                    }
                }
            }
        }
    }

    std::vector<Points> out;
    const auto follow = [&](long long from) {
        Points line;
        long long before = -1, now = from;
        while (now >= 0) {
            auto& l = links[now];
            line.push_back(l.at);
            if (l.used) break;// round
            l.used = true;
            const long long next = l.other[0] != before || l.other[0] == l.other[1] ? l.other[0] : l.other[1];
            before = now;
            now = next;
        }
        if (line.size() > 1) out.push_back(std::move(line));
    };
    // Lines that end at the border first, then those that close.
    std::vector<long long> order;
    order.reserve(links.size());
    for (const auto& [id, link] : links) order.push_back(id);
    std::sort(order.begin(), order.end());
    for (const auto id : order) {
        if (!links[id].used && links[id].other[1] < 0) follow(id);
    }
    for (const auto id : order) {
        if (!links[id].used) follow(id);
    }
    return out;
}
