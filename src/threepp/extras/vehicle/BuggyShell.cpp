// The buggy's shell: bonnet and wings, flares, rockers, nose, tail, belly and roof.
//
// Painted panels are sampled from curved skins. Two that meet share the line where they do, a few millimetres
// apart, and there is something black behind every gap.

#include "BuggyLayout.hpp"
#include "BuggyParts.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace threepp::vehicle;
using namespace threepp::vehicle::build;

namespace {

    using Rows = std::vector<Path>;

    constexpr float kThick = 0.0065f, kRound = 0.0026f, kCrease = 9.f;
    const Vector3 kX{1.f, 0.f, 0.f}, kY{0.f, 1.f, 0.f}, kZ{0.f, 0.f, 1.f};

    // ------------------------------------------------------------------ panels

    // `from`, and by so many steps to each of the others.
    std::vector<float> lines(float from, const std::vector<std::pair<float, int>>& to) {

        std::vector<float> out{from};
        for (const auto& [end, steps] : to) {
            const float start = out.back();
            for (int i = 1; i <= steps; ++i) out.push_back(start + (end - start) * static_cast<float>(i) / static_cast<float>(steps));
        }
        return out;
    }

    // The same to both sides of `middle`.
    std::vector<float> bothWays(float middle, const std::vector<float>& half) {

        std::vector<float> out;
        for (std::size_t i = half.size(); i-- > 1;) out.push_back(middle - half[i]);
        for (const float h : half) out.push_back(middle + h);
        return out;
    }

    struct Panel {

        struct Band {
            float from, to;// of its columns
            Slot slot;
        };
        struct Opening {
            float u0, u1, v0, v1;
        };

        const Skin& skin;
        std::vector<float> u, v;// where it is sampled: columns and rows
        Vector3 out;            // roughly the way it faces
        Slot slot = Slot::Paint;
        std::vector<Band> bands{};
        std::vector<Opening> openings{};
        Vector3 lip{};// from its last row on
        Vector3 (*at)(float, float) = nullptr;// where it is, if not on the skin itself

        [[nodiscard]] float wide(float row) const {

            const int i = std::min(static_cast<int>(row + 1e-4f), skin.rows() - 1);
            const bool on = row - static_cast<float>(i) < 2e-4f;
            return static_cast<float>((on ? skin.columns(i) : std::min(skin.columns(i), skin.columns(i + 1))) - 1) + 1e-4f;
        }

        [[nodiscard]] Solid solid() const {

            Rows rows;
            std::vector<std::pair<int, int>> gone;
            const int m = static_cast<int>(v.size()), n = static_cast<int>(u.size());
            for (int i = 0; i < m; ++i) {
                Path row;
                for (const float c : u) row.push_back(c > wide(v[i]) ? Vector3() : at ? at(c, v[i]) : skin.at(c, v[i]));
                rows.push_back(std::move(row));
                const bool last = i + 1 == m;
                const float q = last ? v[i] : 0.5f * (v[i] + v[i + 1]);
                for (int j = 0; j + 1 < n; ++j) {
                    const float p = 0.5f * (u[j] + u[j + 1]);
                    bool open = u[j + 1] > wide(q);
                    for (const auto& o : openings) open = open || (p > o.u0 && p < o.u1 && q > o.v0 && q < o.v1);
                    if (open) gone.emplace_back(i, j);
                }
            }
            if (lip.length() > 0.f) {
                Path row;
                for (const auto& p : rows.back()) row.push_back(p + lip);
                rows.push_back(std::move(row));
            }
            const Vector3 way = out;
            return sheet(rows, kThick, [way](const Vector3&) { return way; }, gone);
        }

        [[nodiscard]] Part::Choice choice() const {

            return [this](int tag) {
                if (tag == kInside) return Slot::Plastic;
                if (tag == kEdge) return slot;
                const float p = 0.5f * (u[tag] + u[tag + 1]);
                for (const auto& b : bands) {
                    if (p > b.from && p < b.to) return b.slot;
                }
                return slot;
            };
        }
    };

    // The stripes run along the crests of the wings, in front and behind: columns from the crest's inner fold on.
    constexpr float kStripe[2][2]{{0.15f, 0.60f}, {0.72f, 0.80f}};

    std::vector<std::pair<float, int>> stripedCrest(float fold) {
        return {{fold + kStripe[0][0], 1}, {fold + kStripe[0][1], 3}, {fold + kStripe[1][0], 1}, {fold + kStripe[1][1], 1}, {fold + 1.f, 1}};
    }

    // Bonnet and front wings in one, from the cowl to the nose. Columns: the middle, the fold beside it, the
    // valley, the wing's crest between two folds, and its edge over the flare.
    const Skin& bonnet() {

        static const Skin skin(whole({
                                       {{0.f, 1.106f, 0.790f}, {0.150f, 1.101f, 0.790f}, {0.290f, 1.074f, 0.792f}, {0.440f, 1.096f, 0.797f}, {0.572f, 1.124f, 0.808f}, {0.700f, 1.124f, 0.835f}, {0.786f, 1.070f, 0.866f}},
                                       {{0.f, 1.101f, 0.950f}, {0.154f, 1.095f, 0.950f}, {0.280f, 1.058f, 0.952f}, {0.430f, 1.100f, 0.955f}, {0.564f, 1.154f, 0.960f}, {0.700f, 1.156f, 0.970f}, {0.791f, 1.100f, 0.975f}},
                                       {{0.f, 1.088f, 1.100f}, {0.153f, 1.082f, 1.100f}, {0.270f, 1.040f, 1.100f}, {0.420f, 1.096f, 1.100f}, {0.557f, 1.172f, 1.100f}, {0.700f, 1.174f, 1.100f}, {0.794f, 1.119f, 1.100f}},
                                       {{0.f, 1.066f, 1.260f}, {0.150f, 1.060f, 1.260f}, {0.262f, 1.015f, 1.260f}, {0.410f, 1.080f, 1.255f}, {0.551f, 1.172f, 1.250f}, {0.699f, 1.176f, 1.245f}, {0.796f, 1.124f, 1.235f}},
                                       {{0.f, 1.030f, 1.430f}, {0.145f, 1.024f, 1.430f}, {0.254f, 0.980f, 1.425f}, {0.400f, 1.043f, 1.415f}, {0.546f, 1.140f, 1.400f}, {0.695f, 1.148f, 1.385f}, {0.796f, 1.097f, 1.365f}},
                                       {{0.f, 0.972f, 1.610f}, {0.140f, 0.966f, 1.605f}, {0.248f, 0.926f, 1.592f}, {0.397f, 0.979f, 1.568f}, {0.545f, 1.066f, 1.538f}, {0.690f, 1.083f, 1.508f}, {0.794f, 1.041f, 1.482f}},
                                       {{0.f, 0.896f, 1.772f}, {0.136f, 0.891f, 1.765f}, {0.246f, 0.874f, 1.744f}, {0.400f, 0.908f, 1.702f}, {0.546f, 0.955f, 1.657f}, {0.686f, 0.991f, 1.614f}, {0.790f, 0.974f, 1.580f}},
                               }),
                               {1, 2, 5, 7, 10, 11});
        return skin;
    }

    // It, with its folds faded out towards the edge before the seats, so that this is one smooth line.
    Vector3 bonnetAt(float column, float row) {

        const Vector3 p = bonnet().at(column, row);
        const float near = 1.f - row / 0.75f, half = std::min(0.36f, 4.66f - std::abs(column - 6.f));// as far as the cowl
        if (near <= 0.f || half <= 0.f) return p;
        Vector3 mean;
        for (int i = -4; i <= 4; ++i) mean = mean + bonnet().at(column + half * static_cast<float>(i) / 4.f, row) * (static_cast<float>(5 - std::abs(i)) / 25.f);
        return between(p, mean, near * near * (3.f - 2.f * near));
    }

    // --- the flares, black rubber over the wheels

    // y, and z from the axle; `wide` is how much of its section there is.
    struct Station {
        float z, y, wide;
    };
    const std::vector<Station> kFront{{-0.478f, 0.470f, 0.62f}, {-0.484f, 0.640f, 0.86f}, {-0.478f, 0.800f, 1.f}, {-0.450f, 0.960f, 1.f}, {-0.384f, 1.0614f, 1.f}, {-0.309f, 1.0833f, 1.f}, {-0.234f, 1.0993f, 1.f}, {-0.159f, 1.1096f, 1.f},
                                      {-0.084f, 1.1159f, 1.f}, {-0.009f, 1.1149f, 1.f}, {0.066f, 1.1023f, 1.f}, {0.141f, 1.0780f, 1.f}, {0.216f, 1.0404f, 1.f}, {0.291f, 0.9928f, 1.f}, {0.330f, 0.9640f, 0.90f}, {0.390f, 0.888f, 0.70f}, {0.422f, 0.805f, 0.45f}};
    const std::vector<Station> kRear{{-0.478f, 0.470f, 0.62f}, {-0.484f, 0.640f, 0.86f}, {-0.478f, 0.800f, 1.f}, {-0.450f, 0.960f, 1.f}, {-0.384f, 1.0634f, 1.f}, {-0.309f, 1.0818f, 1.f}, {-0.234f, 1.0962f, 1.f}, {-0.159f, 1.1071f, 1.f},
                                     {-0.084f, 1.1149f, 1.f}, {-0.009f, 1.1151f, 1.f}, {0.066f, 1.1059f, 1.f}, {0.141f, 1.0878f, 1.f}, {0.216f, 1.0585f, 1.f}, {0.291f, 1.0217f, 1.f}, {0.366f, 0.9786f, 1.f}, {0.395f, 0.9600f, 1.f}, {0.452f, 0.860f, 0.93f}, {0.470f, 0.780f, 0.85f}};
    constexpr float kFlareFoot = 0.752f;// x where a flare begins

    Path arch(const std::vector<Station>& stations) {

        Path p;
        for (const auto& s : stations) p.emplace_back(0.05f * s.wide, s.y, s.z);
        return eased(p, 3);
    }

    // How far before or behind the axle the side panels end in the flare, at a height.
    float archAt(float y) {

        static const Path p = arch(kFront);
        std::size_t i = 1;
        while (p[i].y < y) ++i;
        return -(p[i - 1].z + (p[i].z - p[i - 1].z) * (y - p[i - 1].y) / (p[i].y - p[i - 1].y)) - 0.008f;
    }

    // Before the door: up from the rocker, over the shoulder and in to the windscreen's post.
    const Skin& cowl() {

        static const Skin skin({{{0.750f, 0.562f, 1.25f - archAt(0.562f)}, {0.760f, 0.740f, 1.25f - archAt(0.740f)}, {0.770f, 0.900f, 1.25f - archAt(0.900f)}, {0.779f, 1.000f, 1.25f - archAt(1.000f)},
                                 {0.786f, 1.069f, 0.861f}, {0.700f, 1.124f, 0.830f}, {0.660f, 1.1245f, 0.8205f}},
                                {{0.760f, 0.562f, 0.655f}, {0.766f, 0.740f, 0.660f}, {0.770f, 0.900f, 0.680f}, {0.770f, 0.990f, 0.700f}, {0.766f, 1.062f, 0.745f}, {0.706f, 1.104f, 0.745f}, {0.664f, 1.108f, 0.745f}},
                                {{0.757f, 0.562f, 0.530f}, {0.752f, 0.740f, 0.548f}, {0.744f, 0.900f, 0.585f}, {0.738f, 0.980f, 0.610f}, {0.730f, 1.046f, 0.640f}, {0.702f, 1.076f, 0.650f}, {0.666f, 1.086f, 0.655f}}},
                               {4, 5});
        return skin;
    }

    // Behind the door, and the rear wing with it: from the cage outwards over the crest, and before the wheel
    // down to the rocker.
    const Skin& quarter() {

        static const Skin skin({{{0.662f, 1.100f, -0.574f}, {0.690f, 1.108f, -0.572f}, {0.716f, 1.094f, -0.560f}, {0.736f, 1.056f, -0.533f}, {0.743f, 0.985f, -0.478f}, {0.748f, 0.900f, -0.425f}, {0.756f, 0.740f, -0.345f}, {0.760f, 0.562f, -0.278f}},
                                {{0.562f, 1.112f, -0.690f}, {0.630f, 1.132f, -0.690f}, {0.712f, 1.124f, -0.690f}, {0.770f, 1.066f, -0.690f}, {0.772f, 0.995f, -0.640f}, {0.772f, 0.900f, -0.600f}, {0.768f, 0.740f, -0.555f}, {0.762f, 0.562f, -0.520f}},
                                {{0.486f, 1.118f, -0.850f}, {0.585f, 1.150f, -0.855f}, {0.704f, 1.146f, -0.860f}, {0.788f, 1.072f, -0.866f}, {0.780f, 1.000f, archAt(1.000f) - 1.25f}, {0.772f, 0.900f, archAt(0.900f) - 1.25f},
                                 {0.760f, 0.740f, archAt(0.740f) - 1.25f}, {0.750f, 0.562f, archAt(0.562f) - 1.25f}},
                                {{0.482f, 1.126f, -1.050f}, {0.570f, 1.170f, -1.050f}, {0.702f, 1.166f, -1.050f}, {0.793f, 1.110f, -1.050f}},
                                {{0.488f, 1.128f, -1.240f}, {0.565f, 1.180f, -1.240f}, {0.700f, 1.178f, -1.240f}, {0.796f, 1.124f, -1.235f}},
                                {{0.512f, 1.116f, -1.420f}, {0.572f, 1.162f, -1.420f}, {0.698f, 1.160f, -1.410f}, {0.796f, 1.097f, -1.390f}},
                                {{0.505f, 1.084f, -1.590f}, {0.566f, 1.118f, -1.590f}, {0.692f, 1.114f, -1.565f}, {0.795f, 1.042f, -1.520f}},
                                {{0.425f, 1.036f, -1.730f}, {0.545f, 1.056f, -1.730f}, {0.678f, 1.048f, -1.708f}, {0.790f, 0.970f, -1.645f}}},
                               {1, 2, 3});
        return skin;
    }

    void flare(Part& out, const std::vector<Station>& stations, float axle, float way, float liner) {

        // its section: outwards, and away from the wheel
        static const Outline section{{0.f, -0.006f}, {0.050f, 0.001f}, {0.082f, 0.004f}, {0.092f, 0.016f}, {0.140f, 0.021f}, {0.188f, 0.013f}, {0.212f, -0.004f}, {0.222f, -0.028f}, {0.224f, -0.054f}};
        const Path line = arch(stations);
        const Vector3 middle(0.f, 0.55f, axle);
        Rows rows, inside;
        Path along_, away;
        for (std::size_t i = 0; i < line.size(); ++i) {
            const Vector3 p(0.f, line[i].y, axle + way * line[i].z);
            const Vector3 t = line[std::min(i + 1, line.size() - 1)] - line[i > 0 ? i - 1 : 0];
            Vector3 n = unit(Vector3(0.f, way * t.z, -t.y));
            if (n.dot(p - middle) < 0.f) n = n * -1.f;
            const float wide = 20.f * line[i].x;
            Path row;
            for (const auto& q : section) row.push_back(p + Vector3(kFlareFoot + wide * q.x, 0.f, 0.f) + n * (wide * q.y));
            rows.push_back(std::move(row));
            if (way < 0.f || line[i].z < 0.20f) inside.push_back({p + Vector3(liner, 0.f, 0.f) - n * 0.012f, p + Vector3(kFlareFoot + 0.012f, 0.f, 0.f) - n * 0.0085f});
            along_.push_back(p);
            away.push_back(n);
        }
        out.both(sheet(rows, 0.007f, [middle](const Vector3& p) { return Vector3(0.6f, p.y - middle.y, p.z - middle.z); }), Slot::Plastic, 0.0025f, 22.f);
        // the arch goes on inwards, up to where a wheel comes by
        out.both(sheet(inside, 0.005f, [middle](const Vector3& p) { return Vector3(0.f, middle.y - p.y, middle.z - p.z); }), Slot::Plastic, 0.f, 22.f);
        // bolts, evenly along its foot
        float since = 0.045f;
        for (std::size_t i = 1; i + 1 < along_.size(); ++i) {
            since += along_[i].distanceTo(along_[i - 1]);
            if (since < 0.105f || line[i].x < 0.040f) continue;
            since = 0.f;
            const Vector3 p = along_[i] + away[i] * 0.0015f, n = unit(away[i] + kX * -0.10f);
            for (const float side : {1.f, -1.f}) out.bolt({side * (kFlareFoot + 0.060f), p.y, p.z}, {side * n.x, n.y, n.z}, 0.0075f);
        }
    }

    // --- an opening with a black frame, slats across it and nothing to see behind them
    void vent(Part& out, const Skin& skin, const Panel::Opening& o, int slats) {

        const Vector3 n = skin.normal(0.5f * (o.u0 + o.u1), 0.5f * (o.v0 + o.v1), kX);
        const bool up = skin.at(o.u1, o.v0).y > skin.at(o.u0, o.v0).y;
        const auto at_ = [&](float high, float along_, float in) {
            const float s = up ? high : 1.f - high;
            return skin.at(o.u0 + (o.u1 - o.u0) * s, o.v0 + (o.v1 - o.v0) * along_) - n * in;
        };
        constexpr float deep = 0.0085f;
        out.both(swept({at_(0.f, 0.f, deep), at_(0.5f, 0.f, deep), at_(1.f, 0.f, deep), at_(1.f, 0.5f, deep), at_(1.f, 1.f, deep), at_(0.5f, 1.f, deep), at_(0.f, 1.f, deep), at_(0.f, 0.5f, deep)},
                       roundedRect(0.023f, 0.010f, 0.0025f), true, n),
                 Slot::Plastic, 0.f, 30.f);
        out.both(loft({{at_(0.f, 0.f, 0.018f), at_(0.f, 1.f, 0.018f), at_(1.f, 1.f, 0.018f), at_(1.f, 0.f, 0.018f)}, {at_(0.f, 0.f, 0.022f), at_(0.f, 1.f, 0.022f), at_(1.f, 1.f, 0.022f), at_(1.f, 0.f, 0.022f)}}), Slot::Grille);
        for (int i = 0; i < slats; ++i) {
            const float s = (static_cast<float>(i) + 0.5f) / static_cast<float>(slats), d = 0.27f / static_cast<float>(slats);
            out.both(plate({at_(s - d, 0.f, 0.f), at_(s - d, 1.f, 0.f), at_(s + d, 1.f, 0.014f), at_(s + d, 0.f, 0.014f)}, 0.003f), Slot::Plastic, 0.0008f);
        }
    }

    // On a line of points, at a height.
    Vector3 atHeight(const Path& line, float y) {

        std::size_t i = 1;
        while (i + 1 < line.size() && line[i].y < y) ++i;
        return between(line[i - 1], line[i], std::clamp((y - line[i - 1].y) / (line[i].y - line[i - 1].y), 0.f, 1.f));
    }

    // ------------------------------------------------------------------ the sides

    void sides(Part& out) {

        const std::vector<float> dense = lines(0.f, {{1.f, 5}, {2.f, 6}});
        const Panel::Opening before{1.10f, 1.92f, 0.55f, 1.55f}, behind{5.08f, 5.92f, 1.12f, 1.72f};
        const Panel front{cowl(), lines(0.f, {{1.f, 4}, {1.10f, 1}, {1.92f, 4}, {2.f, 1}, {3.f, 4}, {4.f, 4}, {5.f, 4}, {6.f, 2}}), lines(0.f, {{0.55f, 3}, {1.f, 3}, {1.55f, 3}, {2.f, 3}}), {1.f, 1.f, 0.f}, Slot::Paint, {}, {before}};
        out.both(front.solid(), front.choice(), kRound, kCrease);
        vent(out, cowl(), before, 4);
        // rubber between it and the dash, along its inner edge and the one to the rear
        const auto seal = [](float u, float v) { return cowl().at(u, v) - cowl().normal(u, v, kY) * (kThick + 0.0025f); };
        Path inner, rearward;
        for (int i = 0; i <= 12; ++i) {
            const float f = static_cast<float>(i) / 12.f;
            inner.push_back(seal(6.f, 1.6f * f) + kX * 0.006f);// into the rubber round the post
            rearward.push_back(seal(5.8f - 1.8f * f, 2.f) + kZ * 0.007f);
        }
        out.both(tube(inner, 0.0045f, 8), Slot::Rubber);
        out.both(tube(rearward, 0.0045f, 8), Slot::Rubber);

        std::vector<std::pair<float, int>> columns{{1.f, 4}};
        for (const auto& c : stripedCrest(1.f)) columns.push_back(c);
        columns.insert(columns.end(), {{3.f, 4}, {4.f, 4}, {5.f, 4}, {5.08f, 1}, {5.92f, 4}, {6.f, 1}, {7.f, 4}});
        const Panel rear{quarter(), lines(0.f, columns), lines(0.f, {{1.f, 5}, {1.12f, 1}, {1.72f, 4}, {2.f, 2}, {7.f, 20}}), {1.f, 1.f, -0.35f}, Slot::Paint,
                         {{1.f + kStripe[0][0], 1.f + kStripe[0][1], Slot::Trim}, {1.f + kStripe[1][0], 1.f + kStripe[1][1], Slot::Trim}}, {behind}, {0.f, -0.026f, -0.0125f}};
        out.both(rear.solid(), rear.choice(), kRound, kCrease);
        vent(out, quarter(), behind, 4);

        // --- the opening's edges, from the panels in to the cabin's walls
        const Path wall{{0.648f, 0.420f, 0.520f}, {0.664f, 0.700f, 0.545f}, {0.690f, 1.030f, 0.640f}}, back{{0.648f, 0.420f, -0.300f}, {0.662f, 0.700f, -0.340f}, {0.676f, 0.920f, -0.440f}, {0.676f, 1.050f, -0.545f}};
        Rows jamb, other_;
        for (int i = 0; i <= 12; ++i) {
            const float f = static_cast<float>(i) / 12.f;
            const Vector3 a = cowl().at(4.f * f, 2.f) + Vector3(-0.004f, 0.f, 0.0035f), b = quarter().at(7.f - 4.f * f, 0.f) + Vector3(-0.004f, 0.f, -0.0035f);
            jamb.push_back({a, atHeight(wall, a.y) + Vector3(0.f, a.y - atHeight(wall, a.y).y, 0.002f)});
            other_.push_back({b, atHeight(back, b.y) + Vector3(0.f, b.y - atHeight(back, b.y).y, -0.002f)});
        }
        out.both(sheet(jamb, 0.005f, [](const Vector3&) { return kZ * -1.f; }), Slot::Plastic, 0.f, 25.f);
        out.both(sheet(other_, 0.005f, [](const Vector3&) { return kZ; }), Slot::Plastic, 0.f, 25.f);

        // --- the rocker, in one piece from arch to arch, with an upstand behind the panels' lower edges
        const Outline sill{{0.655f, 0.425f}, {0.720f, 0.425f}, {0.758f, 0.465f}, {0.760f, 0.532f}, {0.744f, 0.553f}, {0.655f, 0.553f}};
        Path a, b;
        for (const auto& p : sill) {
            a.emplace_back(p.x, p.y, 0.776f);
            b.emplace_back(p.x, p.y, -0.776f);
        }
        out.both(loft({a, b}), Slot::Plastic, 0.004f, 25.f);
        out.both(box({0.727f, 0.572f, 0.655f}, {0.020f, 0.060f, 0.242f}), Slot::Plastic, 0.002f);
        out.both(box({0.727f, 0.572f, -0.529f}, {0.020f, 0.060f, 0.494f}), Slot::Plastic, 0.002f);
        out.both(sheet({{{0.7625f, 0.482f, 0.480f}, {0.7625f, 0.482f, -0.240f}}, {{0.7628f, 0.524f, 0.460f}, {0.7628f, 0.524f, -0.260f}}}, 0.004f, [](const Vector3&) { return kX; }), Slot::Paint, 0.001f);
        // a plate to tread on
        out.both(box({0.700f, 0.5540f, 0.120f}, {0.080f, 0.003f, 0.640f}), Slot::Aluminium, 0.0008f);
        for (int i = 0; i < 26; ++i) {
            const float z = 0.120f + 0.0238f * (static_cast<float>(i) - 12.5f);
            for (int j = 0; j < 3; ++j) {
                const float x = 0.676f + 0.024f * static_cast<float>(j), w = (i + j) % 2 ? 0.7f : -0.7f;
                const Vector3 d(0.0075f * std::cos(w), 0.f, 0.0075f * std::sin(w));
                out.both(tube(Vector3(x, 0.5555f, z) - d, Vector3(x, 0.5555f, z) + d, 0.0018f, 5), Slot::Aluminium);
            }
        }
    }

    // ------------------------------------------------------------------ the front

    void nose(Part& out) {

        std::vector<std::pair<float, int>> columns{{1.f, 6}, {2.f, 8}, {3.f, 6}, {4.f, 6}};
        for (const auto& c : stripedCrest(4.f)) columns.push_back(c);
        columns.emplace_back(6.f, 4);
        std::vector<Panel::Band> bands;
        for (const auto& s : kStripe) {
            bands.push_back({6.f + 4.f + s[0], 6.f + 4.f + s[1], Slot::Trim});
            bands.push_back({6.f - 4.f - s[1], 6.f - 4.f - s[0], Slot::Trim});
        }
        const Panel lid{bonnet(), bothWays(6.f, lines(0.f, columns)), lines(0.f, {{6.f, 24}}), {0.f, 1.f, 0.35f}, Slot::Paint, bands, {}, {0.f, -0.0235f, 0.011f}, bonnetAt};
        out.add(lid.solid(), lid.choice(), kRound, kCrease);
        // it lies on rubber where the dash goes in under it
        Path seal;
        for (int i = -24; i <= 24; ++i) seal.push_back(parts::bonnetEdge(0.665f * static_cast<float>(i) / 24.f) + Vector3(0.f, -kThick - 0.0015f, 0.011f));
        out.add(tube(seal, 0.0048f, 8), Slot::Rubber);

        // --- louvres over the radiator, open to the rear
        for (int i = 0; i < 4; ++i) {
            const float v = 2.52f + 0.36f * static_cast<float>(i);
            const Vector3 c = bonnet().at(6.f, v), n = bonnet().normal(6.f, v, kY), d = unit(crossed(kX, n));
            const auto p = [&](float x, float y, float z) { return c + kX * x + n * y + d * z; };
            out.add(loft({{p(-0.112f, 0.001f, 0.022f), p(0.112f, 0.001f, 0.022f), p(0.108f, 0.012f, -0.016f), p(-0.108f, 0.012f, -0.016f)},
                          {p(-0.112f, -0.010f, 0.022f), p(0.112f, -0.010f, 0.022f), p(0.110f, -0.010f, -0.018f), p(-0.110f, -0.010f, -0.018f)}}),
                    Slot::Plastic, 0.0016f, 22.f);
            out.add(plate({p(-0.100f, -0.004f, -0.0176f), p(0.100f, -0.004f, -0.0176f), p(0.098f, 0.0085f, -0.0166f), p(-0.098f, 0.0085f, -0.0166f)}, 0.001f), Slot::Grille);
        }

        // --- the lamps, in black pods under the bonnet's lip; shallow where the wheel comes near
        const auto pod = [](float x, float y, float in) { return Vector3(x, y, 1.746f - 0.30f * std::max(0.f, x - 0.22f) - in * (1.f - 0.85f * std::clamp((x - 0.32f) / 0.30f, 0.f, 1.f))); };
        const std::vector<Vector2> eye{{0.240f, 0.846f}, {0.400f, 0.881f}, {0.546f, 0.929f}, {0.686f, 0.965f}, {0.764f, 0.955f}, {0.752f, 0.930f}, {0.690f, 0.900f}, {0.560f, 0.828f}, {0.420f, 0.782f}, {0.252f, 0.768f}};
        const auto ring = [&](float shrink, float in) {
            Path r;
            for (const auto& p : eye) r.push_back(pod(0.500f + (p.x - 0.500f) * shrink, 0.866f + (p.y - 0.866f) * shrink, in));
            return r;
        };
        out.both(loft({ring(0.80f, 0.075f), ring(0.97f, 0.040f), ring(1.f, 0.012f), ring(0.99f, 0.f), ring(0.92f, 0.f), ring(0.885f, 0.022f)}), Slot::Plastic, 0.002f, 25.f);
        // a line of light under the brow, down at its inner end
        {
            const auto q = [&](float x, float y) { return pod(x, y, 0.016f); };
            out.both(swept(bent({q(0.272f, 0.796f), q(0.266f, 0.838f), q(0.400f, 0.866f), q(0.546f, 0.9125f), q(0.676f, 0.9465f)}, 0.012f, 3), roundedRect(0.010f, 0.016f, 0.003f), false, kY), Slot::Led);
        }
        for (const auto& p : {Vector2(0.348f, 0.818f), Vector2(0.450f, 0.8415f), Vector2(0.548f, 0.8745f)}) {
            const Matrix4 m = along(pod(p.x, p.y, 0.020f), unit(Vector3(0.10f, -0.02f, 1.f)));
            const float r = p.x > 0.5f ? 0.0225f : 0.0290f;
            out.both(revolved({{r + 0.005f, -0.010f}, {r + 0.005f, 0.008f}, {r, 0.010f}, {0.72f * r, -0.004f}, {0.72f * r, -0.010f}}, 28, true).moved(m), Slot::Chrome, 0.001f, 25.f);
            out.both(revolved({{0.74f * r, -0.006f}, {0.66f * r, 0.002f}, {0.45f * r, 0.0065f}, {0.22f * r, 0.0085f}, {0.f, 0.009f}}, 24).moved(m), Slot::Led, 0.f, 60.f);
        }
        out.both(tube({0.292f, 0.840f, 1.540f}, pod(0.360f, 0.830f, 0.050f), 0.009f, 10), Slot::Frame);// what it stands on

        // --- the grille between them, and a honeycomb before it
        const auto face = [](float x, float y) { return Vector3(x, y, 1.743f + 0.10f * (y - 0.70f) - 0.05f * std::abs(x)); };
        const Vector3 past(0.030f, 0.f, -0.034f);// behind the cheeks and the pods
        const Rows mesh = whole({{face(0.f, 0.572f), face(0.238f, 0.572f), face(0.238f, 0.572f) + past}, {face(0.f, 0.845f), face(0.246f, 0.845f), face(0.246f, 0.845f) + past}, {face(0.f, 0.884f), face(0.246f, 0.862f), face(0.246f, 0.862f) + past}});
        out.add(sheet(mesh, 0.006f, [](const Vector3&) { return kZ; }), Slot::Grille);
        for (int row = 0; row < 7; ++row) {
            for (int col = 0; col < 11; ++col) {
                const float x = -0.228f + 0.0456f * static_cast<float>(col) - (row % 2 ? 0.f : -0.0228f), y = 0.624f + 0.0396f * static_cast<float>(row);
                if (std::abs(x) > 0.215f || y + 0.018f > 0.872f - 0.085f * std::abs(x)) continue;
                Path hex;
                for (int i = 0; i < 6; ++i) hex.push_back(face(x, y) + Vector3(0.0252f * std::sin(math::PI * static_cast<float>(i) / 3.f), 0.0252f * std::cos(math::PI * static_cast<float>(i) / 3.f), 0.0045f));
                out.add(swept(hex, roundedRect(0.0048f, 0.012f, 0.001f, 1), true, kZ), Slot::Plastic, 0.f, 25.f);
            }
        }

        // --- painted cheeks beside it, down from the lamps and round to the side
        static const Skin cheek({{{0.236f, 0.600f, 1.743f}, {0.330f, 0.606f, 1.704f}, {0.414f, 0.616f, 1.660f}, {0.424f, 0.622f, 1.590f}},
                                 {{0.242f, 0.690f, 1.748f}, {0.345f, 0.691f, 1.709f}, {0.436f, 0.692f, 1.664f}, {0.428f, 0.692f, 1.588f}},
                                 {{0.250f, 0.763f, 1.744f}, {0.360f, 0.771f, 1.708f}, {0.470f, 0.792f, 1.670f}, {0.434f, 0.792f, 1.586f}}},
                                {2});
        const Panel side{cheek, lines(0.f, {{2.f, 8}, {3.f, 3}}), lines(0.f, {{2.f, 8}}), {0.7f, 0.f, 1.f}};
        out.both(side.solid(), side.choice(), kRound, kCrease);

        // --- the chin with the winch
        static const Skin chin(whole({{{0.f, 0.598f, 1.768f}, {0.225f, 0.594f, 1.752f}, {0.405f, 0.606f, 1.664f}, {0.430f, 0.614f, 1.578f}},
                                      {{0.f, 0.553f, 1.790f}, {0.225f, 0.550f, 1.774f}, {0.412f, 0.566f, 1.678f}, {0.437f, 0.580f, 1.576f}},
                                      {{0.f, 0.492f, 1.768f}, {0.200f, 0.490f, 1.750f}, {0.390f, 0.507f, 1.654f}, {0.418f, 0.527f, 1.572f}}}),
                               {1, 2, 4, 5});
        const Panel jaw{chin, bothWays(3.f, lines(0.f, {{1.f, 3}, {2.f, 4}, {3.f, 3}})), lines(0.f, {{2.f, 8}}), {0.f, 0.f, 1.f}, Slot::Plastic};
        out.add(jaw.solid(), Slot::Plastic, 0.003f, kCrease);
        out.add(box({0.f, 0.551f, 1.7935f}, {0.176f, 0.056f, 0.012f}), Slot::Aluminium, 0.004f);
        out.add(box({0.f, 0.551f, 1.8000f}, {0.118f, 0.024f, 0.004f}), Slot::Grille, 0.001f);
        for (const float s : {-1.f, 1.f}) out.bolt({s * 0.074f, 0.551f, 1.7995f}, kZ, 0.010f);
    }

    // ------------------------------------------------------------------ the rear

    void tail(Part& out) {

        // --- a deck between the wings, over the edge and down between the lamps
        static const Skin skin([] {
            const Rows half{{{0.f, 1.078f, -1.585f}, {0.f, 1.062f, -1.665f}, {0.f, 1.040f, -1.728f}, {0.f, 1.022f, -1.744f}, {0.f, 0.965f, -1.750f}, {0.f, 0.912f, -1.742f}},
                            {{0.205f, 1.078f, -1.585f}, {0.203f, 1.062f, -1.665f}, {0.202f, 1.040f, -1.727f}, {0.2015f, 1.022f, -1.743f}, {0.200f, 0.965f, -1.749f}, {0.200f, 0.912f, -1.741f}},
                            {{0.400f, 1.077f, -1.586f}, {0.385f, 1.0605f, -1.665f}, {0.365f, 1.036f, -1.7255f}, {0.363f, 1.018f, -1.741f}, {0.362f, 0.962f, -1.746f}, {0.360f, 0.910f, -1.738f}},
                            {{0.499f, 1.076f, -1.588f}, {0.462f, 1.055f, -1.664f}, {0.4185f, 1.030f, -1.7235f}, {0.4165f, 1.011f, -1.738f}, {0.414f, 0.958f, -1.743f}, {0.412f, 0.908f, -1.735f}}};
            Rows rows;
            for (std::size_t i = half.size(); i-- > 1;) {
                Path row;
                for (const auto& p : half[i]) row.push_back(other(p));
                rows.push_back(std::move(row));
            }
            rows.insert(rows.end(), half.begin(), half.end());
            return rows; }(), {2, 3});
        const Panel deck{skin, lines(0.f, {{2.f, 7}, {3.f, 1}, {5.f, 5}}), lines(0.f, {{6.f, 18}}), {0.f, 1.f, -1.f}, Slot::Paint, {{0.f, 2.f, Slot::Plastic}}};
        out.add(deck.solid(), deck.choice(), kRound, kCrease);
        for (int i = 0; i < 5; ++i) out.add(box({-0.120f + 0.06f * static_cast<float>(i), 0.978f, -1.7490f}, {0.044f, 0.014f, 0.007f}), Slot::TailLed, 0.002f);

        out.both(tube({0.340f, 0.742f, -1.632f}, {0.330f, 1.058f, -1.662f}, 0.010f, 10), Slot::Frame);

        // --- lamps under the wings' lips
        const auto stern = [](float x, float y, float in) {
            const float k = std::max(0.f, x - 0.50f);
            return Vector3(x, y, -1.733f + 0.95f * k * k + 0.10f * (1.01f - y) + in);
        };
        const std::vector<Vector2> lamp{{0.421f, 1.012f}, {0.543f, 1.034f}, {0.677f, 1.0265f}, {0.777f, 0.955f}, {0.752f, 0.902f}, {0.690f, 0.866f}, {0.590f, 0.836f}, {0.440f, 0.820f}, {0.421f, 0.838f}};
        const auto on = [&](std::size_t i, float shrink, float in) { return stern(0.570f + (lamp[i].x - 0.570f) * shrink, 0.930f + (lamp[i].y - 0.930f) * shrink, in); };
        const auto loop = [&](float shrink, float in) {
            Path r;
            for (std::size_t i = 0; i < lamp.size(); ++i) r.push_back(on(i, shrink, in));
            return r;
        };
        out.both(loft({loop(0.86f, 0.055f), loop(1.f, 0.012f), loop(0.99f, 0.f), loop(0.90f, 0.f), loop(0.865f, 0.014f)}), Slot::Plastic, 0.002f, 25.f);
        const Outline strip = roundedRect(0.012f, 0.014f, 0.004f);
        out.both(swept(bent({on(2, 0.77f, 0.009f), on(1, 0.77f, 0.009f), on(0, 0.79f, 0.009f), on(8, 0.79f, 0.009f), on(7, 0.77f, 0.009f), on(6, 0.77f, 0.009f)}, 0.016f, 3), strip, false, kY), Slot::TailLed);
        out.both(swept(bent({on(2, 0.45f, 0.009f), on(1, 0.45f, 0.009f), on(0, 0.52f, 0.009f), on(8, 0.40f, 0.009f)}, 0.014f, 3), strip, false, kY), Slot::TailLed);
        out.both(box(stern(0.580f, 0.905f, 0.010f), {0.100f, 0.024f, 0.012f}), Slot::Reverse, 0.002f);
        out.both(tube({0.427f, 0.930f, -1.529f}, stern(0.500f, 0.925f, 0.050f), 0.009f, 10), Slot::Frame);

        out.both(box({0.420f, 0.964f, -1.716f}, {0.040f, 0.116f, 0.008f}), Slot::Plastic);// behind the joint with the deck

        // --- flaps under the flares' ends
        out.both(plate({{0.764f, 0.845f, -1.6965f}, {0.932f, 0.845f, -1.6965f}, {0.924f, 0.590f, -1.752f}, {0.774f, 0.590f, -1.752f}}, 0.006f), Slot::Rubber, 0.0015f);
    }

    // ------------------------------------------------------------------ the roof

    void roof(Part& out) {

        // black in the middle, painted and raised at the sides
        static const Skin skin(whole({
                                       {{0.f, 1.802f, 0.425f}, {0.238f, 1.800f, 0.420f}, {0.278f, 1.816f, 0.414f}, {0.480f, 1.805f, 0.388f}, {0.585f, 1.776f, 0.350f}},
                                       {{0.f, 1.842f, 0.300f}, {0.238f, 1.840f, 0.300f}, {0.280f, 1.858f, 0.300f}, {0.505f, 1.848f, 0.290f}, {0.622f, 1.808f, 0.270f}},
                                       {{0.f, 1.856f, -0.080f}, {0.240f, 1.854f, -0.080f}, {0.284f, 1.874f, -0.080f}, {0.525f, 1.862f, -0.080f}, {0.645f, 1.818f, -0.080f}},
                                       {{0.f, 1.848f, -0.460f}, {0.236f, 1.846f, -0.460f}, {0.280f, 1.866f, -0.460f}, {0.520f, 1.854f, -0.455f}, {0.642f, 1.814f, -0.450f}},
                                       {{0.f, 1.830f, -0.720f}, {0.228f, 1.828f, -0.720f}, {0.270f, 1.847f, -0.718f}, {0.500f, 1.836f, -0.700f}, {0.615f, 1.798f, -0.670f}},
                                       {{0.f, 1.838f, -0.830f}, {0.220f, 1.836f, -0.829f}, {0.262f, 1.855f, -0.824f}, {0.470f, 1.842f, -0.795f}, {0.575f, 1.804f, -0.750f}},
                               }),
                               {1, 2, 3, 5, 6, 7});
        const Panel top{skin, bothWays(4.f, lines(0.f, {{1.f, 3}, {2.f, 1}, {3.f, 4}, {4.f, 4}})), lines(0.f, {{5.f, 18}}), kY, Slot::Paint, {{4.f - 2.f, 4.f + 2.f, Slot::Plastic}}};
        out.add(top.solid(), top.choice(), kRound, kCrease);
        for (const float v : {1.25f, 2.60f, 3.45f}) {
            const Vector3 p = skin.at(4.f + 3.62f, v), n = skin.normal(4.f + 3.62f, v, kY);
            out.both(box({p.x, p.y - 0.024f, p.z}, {0.036f, 0.044f, 0.050f}), Slot::Plastic, 0.003f);
            for (const float side : {-1.f, 1.f}) out.bolt({side * p.x, p.y, p.z}, {side * n.x, n.y, n.z}, 0.0085f);
        }

        // --- its lamps, on two feet
        const Vector3 bar(0.f, 1.906f, 0.322f);
        const Outline housing{{-0.034f, -0.030f}, {0.030f, -0.034f}, {0.036f, -0.020f}, {0.036f, 0.028f}, {0.026f, 0.036f}, {-0.022f, 0.030f}, {-0.040f, 0.012f}};// (z, y)
        Path l, r;
        for (const auto& p : housing) {
            l.push_back(bar + Vector3(0.440f, p.y, p.x));
            r.push_back(bar + Vector3(-0.440f, p.y, p.x));
        }
        out.add(loft({l, r}), Slot::Plastic, 0.0025f, 25.f);
        for (int i = 0; i < 34; ++i) {// ribs down its back
            out.add(box(bar + Vector3(-0.4125f + 0.025f * static_cast<float>(i), 0.f, -0.0385f), {0.005f, 0.034f, 0.010f}), Slot::Plastic);
        }
        out.add(box(bar + Vector3(0.f, 0.003f, 0.0365f), {0.850f, 0.046f, 0.003f}), Slot::Grille);
        for (int i = 0; i < 16; ++i) {
            for (const float y : {-0.0085f, 0.0145f}) {
                out.add(box(bar + Vector3(-0.39375f + 0.0525f * static_cast<float>(i), y, 0.0375f), {0.044f, 0.0175f, 0.004f}), Slot::Led, 0.001f);
            }
        }
        out.both(plate({{0.360f, 1.880f, 0.348f}, {0.360f, 1.880f, 0.294f}, {0.360f, 1.838f, 0.266f}, {0.360f, 1.838f, 0.330f}}, 0.008f), Slot::Frame, 0.001f);
    }

    // ------------------------------------------------------------------ mirrors, belly

    void mirrors(Part& out) {

        const auto c = Buggy::cockpit();
        const Vector3 on = c.post + c.postAxis * 0.14f, axis = unit(Vector3(-0.22f, 0.05f, -1.f));
        const Vector3 middle = on + Vector3(0.156f, 0.062f, -0.004f);
        out.both(cylinder(0.031f, -0.016f, 0.016f, 20).moved(along(on, c.postAxis)), Slot::Plastic, 0.002f);
        out.both(tube(bent({on, on + Vector3(0.080f, 0.020f, 0.058f), middle - axis * 0.074f, middle - axis * 0.034f}, 0.03f), 0.008f, 10), Slot::Frame);
        const Matrix4 glass = along(middle, axis, kY);
        const Outline shape = roundedRect(0.150f, 0.090f, 0.026f, 4);
        const auto slice = [&](float y, float s) {
            Path p;
            for (const auto& q : shape) p.emplace_back(q.x * s, y, q.y * s);
            return p;
        };
        out.both(loft({slice(-0.040f, 0.55f), slice(-0.036f, 0.72f), slice(-0.024f, 0.91f), slice(-0.004f, 1.f), slice(0.004f, 0.97f)}).moved(glass), Slot::Plastic, 0.0015f, 34.f);
        out.both(loft({slice(0.002f, 0.90f), slice(0.0052f, 0.90f)}).moved(glass), Slot::Chrome);
    }

    void belly(Part& out) {

        // one plate from the chin to the engine, turned up to the rails at its sides
        const Rows rows = whole({{{0.f, 0.545f, 1.775f}, {0.120f, 0.545f, 1.768f}, {0.165f, 0.547f, 1.764f}},
                                 {{0.f, 0.480f, 1.755f}, {0.130f, 0.480f, 1.744f}, {0.185f, 0.484f, 1.738f}},
                                 {{0.f, 0.372f, 1.480f}, {0.155f, 0.373f, 1.480f}, {0.204f, 0.394f, 1.480f}},
                                 {{0.f, 0.362f, 1.000f}, {0.155f, 0.363f, 1.000f}, {0.206f, 0.383f, 0.990f}},
                                 {{0.f, 0.366f, 0.720f}, {0.540f, 0.374f, 0.700f}, {0.606f, 0.397f, 0.722f}},
                                 {{0.f, 0.366f, 0.580f}, {0.595f, 0.375f, 0.570f}, {0.656f, 0.398f, 0.578f}},
                                 {{0.f, 0.366f, -0.560f}, {0.595f, 0.375f, -0.550f}, {0.656f, 0.398f, -0.572f}},
                                 {{0.f, 0.372f, -0.880f}, {0.350f, 0.392f, -0.880f}, {0.410f, 0.418f, -0.868f}}});
        out.add(sheet(rows, 0.005f, [](const Vector3& p) { return Vector3(0.f, -1.f, p.z > 1.4f ? 1.f : 0.f); }), Slot::Aluminium, 0.001f, 6.f);
        for (const float z : {0.450f, 0.150f, -0.150f, -0.450f}) {// what holds it
            for (const float x : {-0.500f, -0.170f, 0.170f, 0.500f}) out.bolt({x, 0.3685f + 0.011f * std::abs(x), z}, {0.f, -1.f, 0.f}, 0.009f);
        }
    }

}// namespace

Vector3 parts::bonnetEdge(float x) {

    float a = 0.f, b = 6.f;
    for (int i = 0; i < 16; ++i) {
        const float m = 0.5f * (a + b);
        (bonnetAt(6.f + m, 0.f).x < std::abs(x) ? a : b) = m;
    }
    const Vector3 p = bonnetAt(6.f + a, 0.f);
    return {x, p.y, p.z};
}

build::Part parts::shell(const Buggy::Params& params) {

    Part out;
    nose(out);
    sides(out);
    tail(out);
    flare(out, kFront, 1.25f, 1.f, 0.640f);
    flare(out, kRear, -1.25f, -1.f, 0.660f);
    if (params.roof) roof(out);
    mirrors(out);
    belly(out);
    return out;
}
