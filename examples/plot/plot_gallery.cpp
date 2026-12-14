// One figure of every kind that threepp::plot draws, from a few lines each.
//
//   plot_gallery                         all of them in a window, to switch between
//   plot_gallery surface                 the same, opened at that one
//   plot_gallery --list                  the names there are
//   plot_gallery --save out [name...]    as pictures, without a window or a GPU
//                [--type svg] [--scale 2]
//   --theme light                        with any of these; or dark, paper, neon
//
// In the window the arrows up and down go through the list as well.
//
// Headless (dev): plot_gallery [name] --shot file.png    a picture of that window
//
// All data here is made up.

#include "threepp/canvas/Canvas.hpp"
#include "threepp/core/Clock.hpp"
#include "threepp/plot/plot.hpp"
#include "threepp/renderers/GLRenderer.hpp"
#include "threepp/ui/ui.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <random>

using namespace threepp::plot;

namespace {

    constexpr double pi = std::numbers::pi;

    std::mt19937 random(7);

    double gauss(double mean = 0, double deviation = 1) { return std::normal_distribution<double>(mean, deviation)(random); }

    std::vector<double> samples(size_t n, double mean, double deviation) {
        std::vector<double> out(n);
        for (double& v : out) v = gauss(mean, deviation);
        return out;
    }

    Figure lines() {
        Figure fig({.title = "Step response", .subtitle = "A second-order system at three damping ratios"});
        for (const double zeta : {0.15, 0.4, 1.0}) {
            char label[32];
            std::snprintf(label, sizeof(label), "\xCE\xB6 = %.2g", zeta);
            fig.function([=](double t) {
                if (zeta >= 1) return 1 - std::exp(-t) * (1 + t);
                const double w = std::sqrt(1 - zeta * zeta);
                return 1 - std::exp(-zeta * t) * (std::cos(w * t) + zeta / w * std::sin(w * t));
            }, {0, 20}, {.label = label});
        }
        fig.hspan(0.95, 1.05, {.label = "\xC2\xB1 5 %"});
        fig.note(3.18, 1.62, "overshoot 62 %");
        fig.xLabel("time [s]").yLabel("output").legend(Legend::Ends);
        return fig;
    }

    Figure area() {
        Figure fig({.title = "Battery state of charge"});
        std::vector<double> t, measured, model, low, high;
        double soc = 96;
        for (int i = 0; i <= 480; ++i) {
            t.push_back(i / 60.0);
            soc -= 0.16 + 0.1 * std::sin(i * 0.05);
            model.push_back(soc);
            measured.push_back(soc + gauss(0, 0.7));
            low.push_back(soc - 1.5 - i * 0.012);
            high.push_back(soc + 1.5 + i * 0.012);
        }
        fig.band(t, low, high, {.label = "95 % interval", .color = "gray"});
        fig.line(t, measured, {.label = "measured", .width = 1.5f, .fill = 0.28f});
        fig.line(t, model, {.label = "model", .dash = Dash::Dashed});
        fig.hline(20, {.label = "return to dock at 20 %"});
        fig.xLabel("time [h]").yLabel("charge [%]").yLimits(0, 100);
        return fig;
    }

    Figure scatter() {
        Figure fig({.title = "Three clusters", .width = 1100, .height = 480});
        const double at[3][2]{{0, 0}, {3.2, 1.4}, {1.2, 3.4}};
        const char* names[]{"hull", "mooring", "sea bed"};
        for (int k = 0; k < 3; ++k) {
            std::vector<double> x, y;
            for (int i = 0; i < 90; ++i) {
                x.push_back(at[k][0] + gauss(0, 0.55));
                y.push_back(at[k][1] + gauss(0, 0.5));
            }
            fig.scatter(x, y, {.label = names[k], .marker = k == 1 ? Marker::Diamond : k == 2 ? Marker::TriangleUp : Marker::Circle});
        }
        fig(0, 0).title("By class").xLabel("x_{1}").yLabel("x_{2}");

        std::vector<double> length, power, crew, speed;
        for (int i = 0; i < 46; ++i) {
            const double l = std::uniform_real_distribution<double>(12, 92)(random);
            length.push_back(l);
            power.push_back(28 * l * std::exp(gauss(0, 0.22)));
            crew.push_back(2 + l * 0.2);
            speed.push_back(9 + std::sqrt(l) * 0.9 + gauss(0, 1));
        }
        auto ships = fig(0, 1);
        ships.scatter(length, power, {.size = 13, .sizes = crew, .values = speed, .map = "ember", .colorLabel = "speed [kn]", .trend = true});
        ships.title("Size is crew, colour is speed").xLabel("length [m]").yLabel("power [kW]");
        return fig;
    }

    Figure bars() {
        Figure fig({.title = "Frame time by pass", .width = 1200, .height = 460});
        const std::vector<std::string> scenes{"fjord", "harbour", "forest", "cabin"};
        fig.bars(scenes, {2.1, 1.7, 2.9, 1.2}, {.label = "shadows", .errors = {0.2, 0.15, 0.3, 0.1}});
        fig.bars(scenes, {3.4, 2.8, 4.6, 2.2}, {.label = "lighting", .errors = {0.3, 0.2, 0.4, 0.2}});
        fig.bars(scenes, {1.1, 1.3, 0.9, 1.0}, {.label = "upscaling", .errors = {0.1, 0.1, 0.1, 0.1}});
        fig.yLabel("ms");

        auto stacked = fig(0, 1);
        stacked.bars(scenes, {2.1, 1.7, 2.9, 1.2}, {.label = "shadows", .numbers = true});
        stacked.bars(scenes, {3.4, 2.8, 4.6, 2.2}, {.label = "lighting", .stacked = true, .numbers = true});
        stacked.bars(scenes, {1.1, 1.3, 0.9, 1.0}, {.label = "upscaling", .stacked = true, .numbers = true});
        stacked.yLabel("ms");

        auto across = fig(0, 2);
        across.bars({"path tracer", "deferred", "forward", "software raster"}, {41.5, 6.6, 3.2, 12.9}, {.horizontal = true, .numbers = true});
        across.xLabel("ms");
        return fig;
    }

    Figure distributions() {
        Figure fig({.title = "Distributions", .width = 1200, .height = 760});
        fig.histogram(samples(2400, 0, 1), {.label = "before", .bins = 44, .range = Range{-4, 6}, .curve = true, .opacity = 0.5f});
        fig.histogram(samples(1800, 2.1, 0.8), {.label = "after", .bins = 44, .range = Range{-4, 6}, .curve = true, .opacity = 0.5f});
        fig.xLabel("error [mm]").yLabel("samples");

        const std::vector<std::string> names{"PID", "LQR", "MPC", "learned"};
        const std::vector<Values> groups{samples(120, 3.2, 1.0), samples(120, 2.4, 0.7), samples(120, 1.6, 0.45), samples(120, 1.8, 0.9)};
        auto box = fig(0, 1);
        box.box(names, groups, {.points = true});
        box.yLabel("tracking error [cm]");

        auto violin = fig(1, 0);
        violin.violin(names, groups, {.colors = {0x257de0, 0xf47230, 0x00b894, 0xee7fac}});
        violin.yLabel("tracking error [cm]");

        std::vector<double> x, y;
        for (int i = 0; i < 60000; ++i) {
            const double a = std::uniform_real_distribution<double>(0, 2 * pi)(random), r = 2 + gauss(0, 0.4);
            x.push_back(r * std::cos(a) + gauss(0, 0.15));
            y.push_back(r * std::sin(a) * 0.6 + 0.4 * r * std::cos(a) + gauss(0, 0.15));
        }
        auto hex = fig(1, 1);
        hex.hexbin(x, y, {.map = "magma"});
        hex.xLabel("x [m]").yLabel("y [m]");
        return fig;
    }

    double hills(double x, double y) {
        return 3 * (1 - x) * (1 - x) * std::exp(-x * x - (y + 1) * (y + 1)) - 10 * (x / 5 - x * x * x - std::pow(y, 5)) * std::exp(-x * x - y * y) -
               std::exp(-(x + 1) * (x + 1) - y * y) / 3;
    }

    Figure fields() {
        Figure fig({.title = "Fields", .width = 1200, .height = 820});
        const Grid field(hills, {-3, 3}, {-3, 3}, 60, 60);
        fig.contour(field, {.label = "height [m]", .levels = 12, .numbers = true});
        fig.xLabel("x [m]").yLabel("y [m]");

        auto heat = fig(0, 1);
        heat.heatmap(Grid(hills, {-3, 3}, {-3, 3}, 24, 24), {.label = "residual", .map = "balance"});
        heat.xLabel("x [m]").yLabel("y [m]");

        // Past a cylinder.
        const auto u = [](double x, double y) { const double r2 = x * x + y * y; return r2 < 1 ? std::nan("") : 1 - (x * x - y * y) / (r2 * r2); };
        const auto v = [](double x, double y) { const double r2 = x * x + y * y; return r2 < 1 ? std::nan("") : -2 * x * y / (r2 * r2); };
        auto flow = fig(1, 0);
        flow.streamlines(Grid(u, {-4, 4}, {-2.5, 2.5}, 160, 100), Grid(v, {-4, 4}, {-2.5, 2.5}, 160, 100), {.label = "speed", .map = Colormap("ice")});
        flow.equal().xLabel("x / R").yLabel("y / R");

        auto arrows = fig(1, 1);
        std::vector<double> x, y, p, q;
        for (int j = 0; j < 13; ++j) {
            for (int i = 0; i < 19; ++i) {
                const double a = -3 + i / 3.0, b = -2 + j / 3.0;
                x.push_back(a);
                y.push_back(b);
                p.push_back(std::sin(b) + 0.4);
                q.push_back(std::cos(a));
            }
        }
        arrows.arrows(x, y, p, q, {.label = "current [m/s]", .map = Colormap("plasma")});
        arrows.xLabel("east [km]").yLabel("north [km]");
        return fig;
    }

    Figure tables() {
        Figure fig({.title = "Tables", .width = 1100, .height = 480});
        fig.table({"boat", "buoy", "kayak", "bird"}, {"boat", "buoy", "kayak", "bird"},
                  {{0.94, 0.02, 0.03, 0.01}, {0.03, 0.91, 0.01, 0.05}, {0.08, 0.02, 0.88, 0.02}, {0.01, 0.06, 0.01, 0.92}});
        fig.xLabel("predicted").yLabel("true");
        auto c = fig(0, 1);
        const std::vector<std::string> names{"speed", "heave", "pitch", "roll", "wind", "power"};
        std::vector<std::vector<double>> r(6, std::vector<double>(6));
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) r[i][j] = i == j ? 1 : std::cos(1.1 * (i + j) + 0.6 * i * j) * 0.85;
        }
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < i; ++j) r[i][j] = r[j][i];
        }
        c.table(names, names, r, {.label = "correlation", .map = "balance", .range = Range{-1, 1}, .bar = true});
        return fig;
    }

    Figure signals() {
        Figure fig({.title = "A chirp and a hum", .width = 1200, .height = 760});
        const double rate = 8000;
        std::vector<double> s, t;
        double phase = 0;
        for (int i = 0; i < 8000 * 4; ++i) {
            const double at = i / rate, f = 200 + 2800 * std::pow(at / 4, 2);
            phase += 2 * pi * f / rate;
            t.push_back(at);
            s.push_back(0.7 * std::sin(phase) * std::exp(-std::pow((at - 2) / 1.6, 4)) + 0.2 * std::sin(2 * pi * 1200 * at) + gauss(0, 0.03));
        }
        fig.cell(0, 0, 1, 2).line(t, s, {.width = 1});
        fig.xLabel("time [s]").yLabel("pressure [Pa]");
        fig(1, 0).spectrogram(s, rate);
        auto power = fig(1, 1);
        power.spectrum(s, rate, {.width = 1.5f, .fill = 0.0f});
        power.xLog();
        fig.rows({1, 2});
        return fig;
    }

    Figure polar() {
        Figure fig({.title = "Round", .width = 1200, .height = 460});
        // A line array of eight elements, half a wave apart.
        const auto beam = [](double a) {
            const double psi = pi * std::sin(a), n = 8;
            const double v = std::abs(std::sin(psi) < 1e-9 && std::abs(std::sin(psi / 2)) < 1e-9 ? 1 : std::sin(n * psi / 2) / (n * std::sin(psi / 2)));
            return std::max(-40.0, 20 * std::log10(std::max(v, 1e-4)));
        };
        fig.polar(true).yLimits(-40, 0).title("Beam pattern [dB]");
        fig.function(beam, {0, 2 * pi}, {.fill = 0.2f});

        auto rose = fig(0, 1);
        rose.polar();
        rose.title("A spiral, coloured by speed");
        const auto a = Values::linspace(0, 6 * pi, 500);
        rose.line(a, a.map([](double v) { return std::sqrt(v); }), {.width = 4, .values = a, .map = "plasma"});

        auto pie = fig(0, 2);
        pie.title("Where the energy went");
        pie.pie({"thrusters", "computers", "sonar", "lights", "losses"}, {46, 21, 14, 8, 11}, {.middle = "4.2 kWh"});
        return fig;
    }

    Figure axes() {
        Figure fig({.title = "Axes of every kind", .width = 1200, .height = 760});
        fig.xLog().yLog().xLabel("frequency [Hz]").yLabel("gain");
        for (const double q : {0.7, 2.0, 8.0}) {
            std::vector<double> f, g;
            for (int i = 0; i <= 300; ++i) {
                const double w = std::pow(10, -1 + 5.0 * i / 300);
                f.push_back(w);
                g.push_back(1 / std::abs(std::complex<double>(1 - std::pow(w / 100, 2), w / 100 / q)));
            }
            char label[16];
            std::snprintf(label, sizeof(label), "Q = %g", q);
            fig.line(f, g, {.label = label});
        }

        auto when = fig(0, 1);
        std::vector<double> t, level;
        for (int i = 0; i < 24 * 12; ++i) {
            t.push_back(1.7973e9 + i * 900);
            level.push_back(110 + 78 * std::cos(2 * pi * i * 900 / 44714.0) + 22 * std::cos(2 * pi * i * 900 / 43200.0));
        }
        when.line(t, level, {.fill = 0.2f});
        when.xTime().yLabel("tide [cm]");

        auto small = fig(1, 0);
        small.stem(Values::linspace(0, 24, 25), Values::linspace(0, 24, 25).map([](double n) { return 2.4e-6 * std::exp(-n / 7) * std::cos(n * 0.9); }));
        small.xLabel("sample").yLabel("current [A]");

        auto errors = fig(1, 1);
        errors.errorBars({1, 2, 3, 4, 5, 6}, {12800, 15200, 21300, 24100, 33800, 41200}, {900, 1300, 1500, 2600, 2100, 3900}, {.label = "measured"});
        errors.line({1, 2, 3, 4, 5, 6}, {12000, 15800, 20400, 26000, 32800, 41000}, {.label = "fit", .dash = Dash::Dashed});
        errors.line({1, 2, 3, 4, 5, 6}, {10000, 12000, 12000, 18000, 24000, 24000}, {.label = "limit", .dash = Dash::Dotted, .step = Step::After});
        errors.xLabel("knots").yLabel("power [W]").legend(Legend::Inside);
        return fig;
    }

    Figure stack() {
        Figure fig({.title = "Power by source", .subtitle = "One day, simulated"});
        const auto t = Values::linspace(0, 24, 145);
        const auto bump = [](double at, double wide, double high) { return [=](double v) { return high * std::exp(-std::pow((v - at) / wide, 2)); }; };
        fig.stack(t, {t.map([](double v) { return 3 + 0.5 * std::sin(v * 0.4); }), t.map(bump(13, 3.4, 5)), t.map([](double v) { return 1.6 + std::sin(v * 0.9 + 1) + 0.4 * std::sin(v * 2.3); }), t.map(bump(19, 2, 2.4))},
                  {.labels = {"hydro", "solar", "wind", "battery"}});
        fig.xLabel("hour").yLabel("MW").xLimits(0, 24);
        return fig;
    }

    Figure surface() {
        Figure fig({.title = "A surface", .width = 1000, .height = 680});
        fig.surface(Grid(hills, {-3, 3}, {-3, 3}, 140, 140), {.label = "height [m]", .floor = true});
        fig.xLabel("x [m]").yLabel("y [m]").zLabel("z [m]").zLimits(-12, 9).proportions(1, 1, 0.7);
        return fig;
    }

    double ridges(double x, double y) {
        double h = 0, size = 1, wide = 0.55;
        for (int k = 0; k < 7; ++k) {
            const double a = k * 1.1;
            const double u = (x * std::cos(a) + y * std::sin(a)) * wide + k * 1.7, v = (y * std::cos(a) - x * std::sin(a)) * wide + k * 3.1;
            const double r = 1 - std::abs(std::sin(u + 0.6 * std::sin(v)) * std::cos(v * 0.8 + 0.5 * std::sin(u)));
            h += size * r * r;
            size *= 0.46;
            wide *= 2.05;
        }
        const double fjord = std::exp(-std::pow((y - 1.2 * std::sin(x * 0.7)) / 0.9, 2));
        return 1150 * (h - 0.55) * (1 - 0.95 * fjord) - 420 * fjord;
    }

    Figure terrain() {
        Figure fig({.title = "Terrain, shaded by its own horizon", .width = 1100, .height = 640});
        const Grid land(ridges, {0, 8}, {-4, 4}, 420, 420);
        fig.surface(land, {.label = "m above sea level", .map = "terrain", .range = Range{-1600, 1600}, .lines = 0});
        fig.xLabel("east [km]").yLabel("north [km]").proportions(1, 1, 0.28).view(-60, 38);
        return fig;
    }

    Figure space() {
        Figure fig({.title = "Three dimensions", .width = 1200, .height = 900});

        std::vector<double> x, y, z, s;
        double a = 0.1, b = 0, c = 0;
        for (int i = 0; i < 6000; ++i) {
            const double dt = 0.008, da = 10 * (b - a), db = a * (28 - c) - b, dc = a * b - 8.0 / 3 * c;
            a += da * dt;
            b += db * dt;
            c += dc * dt;
            x.push_back(a);
            y.push_back(b);
            z.push_back(c);
            s.push_back(std::sqrt(da * da + db * db + dc * dc));
        }
        fig.line3(x, y, z, {.width = 1.6f, .values = s, .map = "plasma"});
        fig(0, 0).title("Lorenz attractor").proportions(1, 1, 0.8);

        auto cloud = fig(0, 1);
        std::vector<double> px, py, pz, pv;
        for (int i = 0; i < 420; ++i) {
            px.push_back(gauss());
            py.push_back(gauss());
            pz.push_back(0.6 * px.back() - 0.5 * py.back() + gauss(0, 0.35));
            pv.push_back(pz.back());
        }
        cloud.scatter3(px, py, pz, {.size = 11, .values = pv});
        cloud.title("Points").xLabel("a").yLabel("b").zLabel("c");

        auto city = fig(1, 0);
        city.bars3(Grid([](double u, double v) { return 1 + 6 * std::exp(-(u * u + v * v) / 6) + std::sin(u * 2) * std::cos(v); }, {-4, 4}, {-4, 4}, 11, 11));
        city.title("Bars");

        auto shell = fig(1, 1);
        const auto make = [](auto&& f) { return Grid([f](double u, double v) { return f(u, v); }, {0, 2 * pi}, {0, 2 * pi}, 120, 60); };
        shell.surface(make([](double u, double v) { return (2 + std::cos(v)) * std::cos(u); }), make([](double u, double v) { return (2 + std::cos(v)) * std::sin(u); }),
                      make([](double u, double v) { return std::sin(v) + 0.5 * std::cos(2 * u); }), {.map = "compass", .bar = false});
        shell.title("Any shape").proportions(1, 1, 0.55);
        return fig;
    }

    Figure sonar() {
        Figure fig({.title = "Polar axes", .width = 1200, .height = 460});
        // What a sonar with 128 beams sees of a sea bed and a wreck on it.
        const Grid echo([](double a, double r) {
            const double bed = 34 - 3 * std::cos(2.5 * a) + 1.5 * std::sin(9 * a), wreck = std::exp(-std::pow((r - bed + 3) / 2.2, 2) - std::pow((a - 0.28) / 0.07, 2));
            return 0.9 * std::exp(-std::pow((r - bed) / 0.9, 2)) + wreck + 0.35 * std::exp(-std::max(0.0, r - bed) / 4) * (r > bed) + 0.10 * std::abs(gauss());
        }, {-0.85, 0.85}, {0, 45}, 128, 240);
        fig.polar(true).xLimits(-0.85, 0.85).yLabel("range [m]").title("Sonar");
        fig.heatmap(echo, {.map = "ember", .smooth = true, .bar = false});
        fig.hline(40, {.label = "range gate"});

        auto rose = fig(0, 1);
        rose.polar(true).title("Wind, share of the time [%]");
        const std::vector<std::string> from{"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
        rose.bars(from, {3, 4, 2, 5, 8, 11, 6, 3}, {.label = "to 5 m/s", .width = 0.9f});
        rose.bars(from, {1, 2, 1, 3, 6, 9, 4, 2}, {.label = "to 10", .stacked = true, .width = 0.9f});
        rose.bars(from, {0, 1, 0, 1, 3, 5, 2, 1}, {.label = "over", .stacked = true, .width = 0.9f});

        auto map = fig(0, 2);
        map.polar().title("A mode of a drum");
        map.contour(Grid([](double a, double r) { return std::sin(r * 7) * std::cos(3 * a) * r; }, {0, 2 * pi}, {0, 1}, 91, 40), {.map = "balance", .bar = false});
        return fig;
    }

    Figure harbour() {
        Figure fig({.title = "Through the harbour", .width = 1000, .height = 560});
        fig.xLabel("east [m]").yLabel("north [m]");
        fig.polygon({-8, 22, 27, 10, -8}, {20, 22, 31, 36, 33}, {.label = "quay", .color = 0x8a94a6});
        fig.circle({20, 41, 57}, {1, -5, 15}, {3, 4.5, 2.5}, {.label = "buoys and rocks", .color = "tomato"});

        const auto east = [](double t) { return 66 * t; };
        const auto north = [](double t) { return 12 * std::sin(4 * t) + 6 * t; };
        const auto t = Values::linspace(0, 1, 200), k = Values::linspace(0.03, 0.97, 9);
        fig.line(t.map(east), t.map(north), {.label = "track", .dash = Dash::Dashed});
        // Less sure of where it is the longer it has sailed without a fix.
        std::vector<double> covariance;
        for (const double v : k) covariance.insert(covariance.end(), {0.6 + 5 * v, 1.6 * v, 1.6 * v, 0.5 + 2 * v});
        fig.uncertainty(k.map(east), k.map(north), covariance, 2, {.label = "two deviations", .color = 0x43c59e, .edge = 1});
        fig.rectangle(k.map(east), k.map(north), 5, 2, k.map([](double v) { return std::atan2(48 * std::cos(4 * v) + 6, 66); }), {.label = "boat", .color = 0xf5b942, .opacity = 0.75f});
        return fig;
    }

    Figure arm() {
        Figure fig({.title = "Frames and arrows", .width = 1200, .height = 600});

        // An arm of five joints: where each is, and how it is turned.
        std::vector<threepp::Matrix4> poses(1);
        std::vector<double> x, y, z;
        for (const double turn : {0.7, 0.5, 0.9, -0.6, 0.7}) {
            threepp::Matrix4 rotate, along;
            if (poses.size() == 1) rotate.makeRotationZ(static_cast<float>(turn));
            else rotate.makeRotationY(static_cast<float>(turn));
            along.makeTranslation(0, 0, 0.35f);
            threepp::Matrix4 next = poses.back();
            next.multiply(rotate).multiply(along);
            poses.push_back(next);
        }
        for (const auto& pose : poses) {
            x.push_back(pose.elements[12]);
            y.push_back(pose.elements[13]);
            z.push_back(pose.elements[14]);
        }
        fig.line3(x, y, z, {.color = 0x9aa4b2, .width = 8});
        fig.frames(poses, {.size = 0.16});
        fig.arrows3({x.back()}, {y.back()}, {z.back()}, {0}, {0}, {-0.45}, {.color = 0xf5b942, .scale = 1, .width = 4});
        fig.note3(x.back(), y.back(), z.back(), "45 N");
        fig.equal().view(-60, 18).xLabel("x [m]").yLabel("y [m]").zLabel("z [m]");

        auto climb = fig(0, 1);
        const auto t = Values::linspace(0, 6 * pi, 500), k = Values::linspace(0, 6 * pi, 40);
        const auto px = [](double v) { return std::cos(v) * (3 + v / 6); };
        const auto py = [](double v) { return std::sin(v) * (3 + v / 6); };
        const auto slope = [](auto&& f) { return [f](double v) { return (f(v + 1e-4) - f(v - 1e-4)) / 2e-4; }; };
        climb.line3(t.map(px), t.map(py), t.map([](double v) { return v / 3; }), {.color = 0x6b7280, .width = 2});
        climb.arrows3(k.map(px), k.map(py), k.map([](double v) { return v / 3; }), k.map(slope(px)), k.map(slope(py)), k.map([](double) { return 1.0 / 3; }), {.label = "speed [m/s]", .map = Colormap("plasma")});
        climb.equal().title("A climb, and how fast");
        return fig;
    }

    Figure neon() {
        Figure fig({.title = "Neon", .theme = Theme::neon()});
        for (int k = 0; k < 4; ++k) {
            fig.function([=](double x) { return (4 - k) * std::sin(x + k * 0.7) * std::exp(-x * 0.06 * (k + 1)); }, {0, 24}, {.label = "mode " + std::to_string(k + 1), .width = 2.5f});
        }
        fig.xLabel("time [s]").yLabel("amplitude");
        return fig;
    }

    using Gallery = std::vector<std::pair<std::string, Figure (*)()>>;

    // One window for the whole gallery: the list, and beside it the figure that is
    // chosen there. A figure is made when it is first looked at, and then kept with
    // its zoom and its view.
    void browse(const Gallery& gallery, size_t first, const std::string& theme, const std::string& shot) {

        namespace ui = threepp::ui;

        threepp::Canvas canvas(threepp::Canvas::Parameters().title("Plot gallery").size(1440, 880).antialiasing(0).headless(!shot.empty()));
        threepp::GLRenderer renderer(canvas);
        canvas.onWindowResize([&](threepp::WindowSize size) { renderer.setSize(size); });

        ui::Document document(canvas);
        auto& dock = document.add<ui::Dock>();
        dock.setSideSize(ui::Dock::Side::Left, 190);
        auto& panel = dock.addPanel("Plots", ui::Dock::Side::Left);
        auto& list = panel.body().add<ui::Tree>();
        auto& stage = dock.center();
        stage.setStyle("background: var(--surface)");

        const std::vector<std::string> themes{"dark", "light", "paper", "neon"};
        std::string look = theme;
        std::vector<View*> views(gallery.size(), nullptr);
        size_t chosen = first;

        // A tree calls what holds its outermost things 0, so the figures start at 1.
        const auto choose = [&](size_t i) {
            if (views[chosen]) views[chosen]->setVisible(false);
            if (!views[i]) {
                random.seed(7);// the same data, whichever was looked at before
                Figure figure = gallery[i].second();
                // It takes the colours of the interface, where these themes are not among them.
                if ((look == "paper" || look == "neon") && gallery[i].first != "neon") figure.theme(look);
                views[i] = &stage.add<View>(figure);
                views[i]->setStyle("flex: 1; min-height: 0");
            }
            views[i]->setVisible(true);
            chosen = i;
            list.setSelected(i + 1);
            list.reveal(i + 1);
        };
        const auto dress = [&](const std::string& name) {
            look = name;
            document.clearStyleSheets();
            const bool light = look == "light" || look == "paper";
            if (light) document.addStyleSheet(ui::lightTheme());
            // What a figure is drawn on. The themes let a little through it, for panels over a scene.
            document.addStyleSheet(light ? ":root { --surface: #fafafb }" : ":root { --surface: #181a1e }");
            stage.clear();
            std::ranges::fill(views, nullptr);
            choose(chosen);
        };

        list.setChildren([&](ui::Tree::Id parent) {
            std::vector<ui::Tree::Id> all;
            for (size_t i = 0; parent == 0 && i < gallery.size(); ++i) all.push_back(i + 1);
            return all;
        });
        list.setRow([&](ui::Tree::Id id, ui::Tree::Row& row) {
            row.text = gallery[id - 1].first;
            row.text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(row.text[0])));
        });
        list.onSelect([&](ui::Tree::Id id) { choose(id - 1); });

        const auto at = std::ranges::find(themes, theme);
        panel.select("Theme", static_cast<int>(at - themes.begin()), {"Dark", "Light", "Paper", "Neon"}, [&](int i) { dress(themes[i]); });

        // What the interface has no use for comes here: the arrows, when the list does
        // not have the keyboard.
        const auto step = [&](threepp::KeyEvent event) {
            if (event.key == threepp::Key::DOWN && chosen + 1 < gallery.size()) choose(chosen + 1);
            else if (event.key == threepp::Key::UP && chosen > 0) choose(chosen - 1);
        };
        canvas.onKeyPressed(step);
        canvas.onKeyRepeat(step);

        dress(theme);

        const auto frame = [&](float dt) {
            renderer.clear();
            document.render(renderer, dt);
        };

        if (!shot.empty()) {
            constexpr int frames = 10;
            for (int i = 0; i < frames; ++i) {
                canvas.animateOnce([&] {
                    frame(1.f / 60);
                    if (i == frames - 1) renderer.writeFramebuffer(shot);
                });
            }
            std::cout << "wrote " << shot << std::endl;
            return;
        }

        threepp::Clock clock;
        canvas.animate([&] { frame(clock.getDelta()); });
    }

}// namespace

int main(int argc, char** argv) {

    const Gallery gallery{
            {"lines", lines}, {"area", area}, {"scatter", scatter}, {"bars", bars}, {"distributions", distributions}, {"fields", fields}, {"tables", tables},
            {"signals", signals}, {"polar", polar}, {"sonar", sonar}, {"axes", axes}, {"stack", stack}, {"harbour", harbour}, {"surface", surface}, {"terrain", terrain}, {"space", space}, {"arm", arm}, {"neon", neon}};

    std::string folder, type = "png", theme = "dark", shot;
    float scale = 2;
    bool list = false;
    std::vector<std::string> wanted;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--save" && i + 1 < argc) folder = argv[++i];
        else if (a == "--type" && i + 1 < argc) type = argv[++i];
        else if (a == "--scale" && i + 1 < argc) scale = std::stof(argv[++i]);
        else if (a == "--theme" && i + 1 < argc) Theme::setDefault(Theme::named(theme = argv[++i]));
        else if (a == "--shot" && i + 1 < argc) shot = argv[++i];
        else if (a == "--list") list = true;
        else wanted.push_back(a);
    }

    const auto named = [&](const std::string& name) { return std::ranges::find(gallery, name, [](const auto& entry) { return entry.first; }); };
    const auto unknown = std::ranges::find_if(wanted, [&](const std::string& name) { return named(name) == gallery.end(); });
    if (list || unknown != wanted.end()) {
        if (!list) std::cerr << "there is no \"" << *unknown << "\" in the gallery" << std::endl;
        std::cout << "plot_gallery <name>, one of:";
        for (const auto& [name, make] : gallery) std::cout << " " << name;
        std::cout << std::endl;
        return list ? 0 : 1;
    }

    if (folder.empty()) {
        browse(gallery, wanted.empty() ? 0 : static_cast<size_t>(named(wanted.front()) - gallery.begin()), theme, shot);
        return 0;
    }

    for (const auto& [name, make] : gallery) {
        if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), name) == wanted.end()) continue;
        const Figure figure = make();
        const auto file = std::filesystem::path(folder) / (name + "." + type);
        const auto start = std::chrono::steady_clock::now();
        figure.save(file, scale);
        std::cout << file.string() << "  " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << " ms" << std::endl;
    }
    return 0;
}
