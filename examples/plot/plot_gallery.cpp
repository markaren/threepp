// One figure of every kind that threepp::plot draws, from a few lines each.
//
//   plot_gallery                         the names there are
//   plot_gallery surface                 that one in a window
//   plot_gallery --save out [name...]    as pictures, without a window or a GPU
//                [--theme light] [--type svg] [--scale 2]
//
// All data here is made up.

#include "threepp/plot/plot.hpp"

#include <algorithm>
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

    Figure neon() {
        Figure fig({.title = "Neon", .theme = Theme::neon()});
        for (int k = 0; k < 4; ++k) {
            fig.function([=](double x) { return (4 - k) * std::sin(x + k * 0.7) * std::exp(-x * 0.06 * (k + 1)); }, {0, 24}, {.label = "mode " + std::to_string(k + 1), .width = 2.5f});
        }
        fig.xLabel("time [s]").yLabel("amplitude");
        return fig;
    }

}// namespace

int main(int argc, char** argv) {

    const std::vector<std::pair<std::string, Figure (*)()>> gallery{
            {"lines", lines}, {"area", area}, {"scatter", scatter}, {"bars", bars}, {"distributions", distributions}, {"fields", fields}, {"tables", tables},
            {"signals", signals}, {"polar", polar}, {"axes", axes}, {"stack", stack}, {"surface", surface}, {"terrain", terrain}, {"space", space}, {"neon", neon}};

    std::string folder, type = "png";
    float scale = 2;
    std::vector<std::string> wanted;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--save" && i + 1 < argc) folder = argv[++i];
        else if (a == "--type" && i + 1 < argc) type = argv[++i];
        else if (a == "--scale" && i + 1 < argc) scale = std::stof(argv[++i]);
        else if (a == "--theme" && i + 1 < argc) Theme::setDefault(Theme::named(argv[++i]));
        else wanted.push_back(a);
    }
    if (folder.empty() && wanted.empty()) {
        std::cout << "plot_gallery <name>, one of:";
        for (const auto& [name, make] : gallery) std::cout << " " << name;
        std::cout << std::endl;
        return 0;
    }

    for (const auto& [name, make] : gallery) {
        if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), name) == wanted.end()) continue;
        const Figure figure = make();
        if (folder.empty()) {
            figure.show();
            continue;
        }
        const auto file = std::filesystem::path(folder) / (name + "." + type);
        const auto start = std::chrono::steady_clock::now();
        figure.save(file, scale);
        std::cout << file.string() << "  " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() << " ms" << std::endl;
    }
    return 0;
}
