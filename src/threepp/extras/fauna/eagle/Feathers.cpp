#include "Feathers.hpp"

#include "threepp/textures/DataTexture.hpp"
#include "threepp/utils/ThreadPool.hpp"

using namespace threepp;
using namespace threepp::fauna::eagle;

namespace {

    constexpr int kWide = 256, kLong = 1024, kKinds = static_cast<int>(Feather::count);

    // How long it is for the width of its picture, which sets the slant of the barbs; how many of those there are down the
    // shaft; how ragged its outline is, how often it is split, and how thick its shaft.
    struct Plan {
        float aspect;
        int barbs;
        float rag, split, shaft;
    };
    constexpr std::array<Plan, kKinds> kPlans{{{7.5f, 210, 0.05f, 0.035f, 0.050f},
                                               {5.0f, 170, 0.06f, 0.040f, 0.045f},
                                               {5.0f, 150, 0.05f, 0.030f, 0.040f},
                                               {2.6f, 90, 0.13f, 0.070f, 0.050f},
                                               {2.8f, 64, 0.26f, 0.160f, 0.045f},
                                               {2.8f, 58, 0.32f, 0.200f, 0.040f},
                                               {4.5f, 52, 0.44f, 0.220f, 0.070f},
                                               {2.4f, 46, 0.45f, 0.300f, 0.030f}}};
    const Plan& planOf(Feather kind) { return kPlans[static_cast<std::size_t>(kind)]; }

    // 1 as far as `start`, then a rounded closing to 0 at the tip.
    float closing(float u, float start, float power) { return std::sqrt(saturate(1.f - std::pow(saturate((u - start) / (1.f - start)), power))); }

    // Where the shaft is and how wide the vanes on either side of it are, in halves of the picture's width.
    struct Outline {
        float shaft, left, right;
    };
    Outline outlineOf(Feather kind, float u) {
        const float base = ramp(0.03f, 0.22f, u);
        const auto even = [](float shaft, float vane) { return Outline{shaft, vane, vane}; };
        switch (kind) {
            case Feather::Primary: {
                const float notch = ramp(0.52f, 0.70f, u), tip = closing(u, 0.84f, 1.8f);// the vanes narrow into the "finger"
                return {-0.16f + 0.05f * u, (0.46f - 0.20f * notch) * base * tip, (0.98f - 0.38f * notch) * base * tip};
            }
            case Feather::Secondary: return {-0.10f + 0.04f * u, 0.74f * base * closing(u, 0.84f, 2.4f), 0.98f * base * closing(u, 0.86f, 2.4f)};
            case Feather::Tail: return even(0.f, 0.92f * base * closing(u, 0.72f, 1.7f));
            case Feather::Covert: return even(0.02f, (0.45f + 0.50f * ramp(0.f, 0.5f, u)) * ramp(0.02f, 0.18f, u) * closing(u, 0.66f, 2.f));
            case Feather::Contour:
            case Feather::ContourDark: return even(kind == Feather::Contour ? 0.03f : -0.04f, (0.55f + 0.42f * ramp(0.05f, 0.5f, u)) * ramp(0.f, 0.12f, u) * closing(u, 0.50f, 1.7f));
            case Feather::Hackle: return even(0.f, 0.92f * ramp(0.f, 0.2f, u) * saturate(1.f - std::pow(saturate((u - 0.3f) / 0.7f), 1.5f)));
            default: return even(0.f, 0.95f * ramp(0.f, 0.15f, u) * closing(u, 0.40f, 1.4f));
        }
    }

    Pictures::Picture painted(Feather kind, std::uint64_t seed) {
        const Plan& plan = planOf(kind);
        constexpr int kTable = 16384;
        Dice dice(seed);
        const auto numbers = [&](float from, float to) {
            std::vector<float> out(kTable);
            for (auto& v : out) v = dice.in(from, to);
            return out;
        };
        const auto tone = blurred(numbers(-1.f, 1.f), 0.6f), edges = blurred(numbers(-1.8f, 1.8f), 1.2f), splits = numbers(0.f, 1.f), splitFrom = numbers(0.f, 1.f);
        const bool soft = kind == Feather::Contour || kind == Feather::ContourDark || kind == Feather::Fluff || kind == Feather::Hackle;
        const float slope = 1.f / (2.f * plan.aspect * 0.62f), px = 2.f / kWide;// the barbs leave the shaft at about 35 degrees

        Pictures::Picture out{kLong, kWide, std::vector<Pictures::Texel>(static_cast<std::size_t>(kLong) * kWide)};
        for (int row = 0; row < kLong; ++row) {
            const float u = (static_cast<float>(row) + 0.5f) / kLong;
            const Outline outline = outlineOf(kind, u);
            for (int column = 0; column < kWide; ++column) {
                const float side = (static_cast<float>(column) + 0.5f) / kWide * 2.f - 1.f - outline.shaft, d = std::abs(side);
                const float width = side < 0.f ? outline.left : outline.right;
                const float barb = (u - d * slope * (0.75f + 0.45f * d) + 1.f) * static_cast<float>(plan.barbs), frac = barb - std::floor(barb);
                const auto k = static_cast<std::size_t>((static_cast<int>(std::floor(barb)) + (side < 0.f ? 0 : 4096)) % kTable);

                const float edge = width * (1.f + plan.rag * std::clamp(edges[k], -1.f, 1.f));
                float alpha = ramp(-1.4f * px, 1.4f * px, edge - d);
                if (splits[k] < plan.split && d > width * (0.25f + 0.5f * splitFrom[k]) && frac < 0.62f) alpha = 0.f;
                if (soft) {// the barbs fray apart toward the outline
                    const float fray = std::max(ramp(0.45f, 1.f, d / std::max(edge, 1e-3f)), 1.f - ramp(0.05f, 0.30f, u));
                    alpha *= 1.f - fray * ramp(0.55f, 0.9f, std::abs(frac - 0.5f) * 2.f);
                }

                float m = 1.f + 0.10f * tone[k] + (std::abs(frac - 0.5f) < 0.2f ? 0.05f : 0.f);
                const float rel = std::clamp(d / std::max(width, 1e-3f), 0.f, 1.3f);
                Vector3 tint(1.f, 1.f, 1.f);
                float shaftTone = 0.55f;
                switch (kind) {
                    case Feather::Primary:
                    case Feather::Secondary:
                        m *= 1.f - 0.18f * ramp(0.55f, 1.f, u);
                        if (side > 0.f) m *= 1.f + 0.22f * ramp(0.65f, 1.f, rel);// a worn, paler edge behind
                        if (kind == Feather::Secondary) m *= 1.f + 0.55f * ramp(0.93f, 0.995f, u);
                        shaftTone = u < 0.55f ? 2.3f : 2.3f - 1.7f * ramp(0.55f, 0.9f, u);
                        break;
                    case Feather::Tail: {
                        const float stain = 1.f - ramp(0.34f, 0.50f, u + 0.08f * tone[k]);
                        m *= 1.f - 0.93f * stain;
                        tint.y *= 1.f - 0.14f * stain, tint.z *= 1.f - 0.30f * stain;
                        m *= 1.f - 0.26f * ramp(0.55f, 1.f, rel);// shaded off toward its edges, so that a closed tail still shows its feathers
                        shaftTone = 0.60f;
                        break;
                    }
                    case Feather::Covert: {
                        const float margin = std::max(ramp(0.55f, 0.92f, rel), ramp(0.74f, 0.93f, u));
                        m *= (0.44f + 0.62f * margin) * (1.f - 0.25f * (1.f - ramp(0.15f, 0.55f, u)));
                        tint.z *= 1.f - 0.08f * margin;
                        shaftTone = 0.22f;
                        break;
                    }
                    case Feather::Contour:
                    case Feather::ContourDark: {
                        const float margin = std::max(ramp(0.40f, 0.95f, rel), ramp(0.78f, 0.96f, u));
                        m *= (0.52f + 0.52f * margin) * (0.55f + 0.45f * ramp(0.1f, 0.45f, u));
                        shaftTone = kind == Feather::Contour ? 0.40f : 1.35f;
                        break;
                    }
                    case Feather::Hackle:
                        m *= (0.76f + 0.26f * ramp(0.15f, 0.7f, rel)) * (0.42f + 0.58f * ramp(0.10f, 0.88f, u));// dark at the root, bleached at the tip
                        shaftTone = 0.50f;
                        break;
                    default:
                        m *= 0.7f + 0.3f * ramp(0.1f, 0.8f, u);
                        shaftTone = 0.8f;
                }
                const float thick = plan.shaft * (1.f - 0.86f * u), shaft = u < 0.96f ? ramp(px, -px, d - thick) : 0.f;
                m = mix(m, shaftTone, shaft);
                alpha = std::max(alpha, shaft * ramp(0.f, 0.03f, u));
                const float height = (1.f - std::abs(2.f * frac - 1.f)) * 0.55f * ramp(0.f, 0.05f, d - thick) + 2.2f * std::exp(-square(d / std::max(1.2f * thick, 0.012f))) * (1.f - 0.7f * u);
                out.texels[static_cast<std::size_t>(row) * kWide + static_cast<std::size_t>(column)] = {saturate(m * tint.x), saturate(m * tint.y), saturate(m * tint.z), alpha, height};
            }
        }
        return out;
    }

    Pictures::Picture halved(const Pictures::Picture& p) {
        Pictures::Picture out{p.rows / 2, p.columns / 2, {}};
        out.texels.reserve(p.texels.size() / 4);
        const auto at = [&](int i, int j) -> const Pictures::Texel& { return p.texels[static_cast<std::size_t>(i) * static_cast<std::size_t>(p.columns) + static_cast<std::size_t>(j)]; };
        for (int i = 0; i < out.rows; ++i) {
            for (int j = 0; j < out.columns; ++j) {
                Pictures::Texel t;
                for (std::size_t c = 0; c < t.size(); ++c) t[c] = 0.25f * (at(2 * i, 2 * j)[c] + at(2 * i + 1, 2 * j)[c] + at(2 * i, 2 * j + 1)[c] + at(2 * i + 1, 2 * j + 1)[c]);
                out.texels.push_back(t);
            }
        }
        return out;
    }

    unsigned char byte(float v) { return static_cast<unsigned char>(saturate(v) * 255.f + 0.5f); }
    float encoded(float v) { return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.f / 2.4f) - 0.055f; }

    std::shared_ptr<DataTexture> textureOf(std::vector<unsigned char> pixels, bool srgb) {
        auto t = DataTexture::create(ImageData(std::move(pixels)), kWide * kKinds, kLong);
        t->colorSpace = srgb ? ColorSpace::sRGB : ColorSpace::Linear;
        t->magFilter = Filter::Linear, t->minFilter = Filter::LinearMipmapLinear;
        t->generateMipmaps = true;
        t->wrapS = t->wrapT = TextureWrapping::ClampToEdge;
        t->needsUpdate();
        return t;
    }

}// namespace

Pictures::Pictures(std::uint64_t seed) {
    ThreadPool::shared().parallelFor(0, kKinds, [&](int k) {
        auto& levels = levels_[static_cast<std::size_t>(k)];
        levels.push_back(painted(static_cast<Feather>(k), seed * 16u + static_cast<std::uint64_t>(k)));
        while (levels.back().columns > 16) levels.push_back(halved(levels.back()));
    });
}

const Pictures::Picture& Pictures::of(Feather kind, float rows) const {
    const auto& levels = levels_[static_cast<std::size_t>(kind)];
    const int level = static_cast<int>(std::floor(std::log2(std::max(static_cast<float>(kLong) / std::max(rows, 1.f), 1.f)) + 0.35f));
    return levels[static_cast<std::size_t>(std::clamp(level, 0, static_cast<int>(levels.size()) - 1))];
}

std::shared_ptr<DataTexture> Pictures::colour() const {
    std::vector<unsigned char> pixels(static_cast<std::size_t>(kLong) * kWide * kKinds * 4);
    ThreadPool::shared().parallelFor(0, kLong, [&](int row) {
        for (int k = 0; k < kKinds; ++k) {
            for (int c = 0; c < kWide; ++c) {
                const Texel& t = levels_[static_cast<std::size_t>(k)][0].texels[static_cast<std::size_t>(row) * kWide + static_cast<std::size_t>(c)];
                unsigned char* to = &pixels[4 * (static_cast<std::size_t>(row) * kWide * kKinds + static_cast<std::size_t>(k * kWide + c))];
                for (std::size_t a = 0; a < 3; ++a) to[a] = byte(encoded(t[a]));
                to[3] = byte(t[3]);
            }
        }
    });
    return textureOf(std::move(pixels), true);
}

std::shared_ptr<DataTexture> Pictures::normals() const {
    std::vector<unsigned char> pixels(static_cast<std::size_t>(kLong) * kWide * kKinds * 4);
    ThreadPool::shared().parallelFor(0, kLong, [&](int row) {
        for (int k = 0; k < kKinds; ++k) {
            const auto& texels = levels_[static_cast<std::size_t>(k)][0].texels;
            const auto height = [&](int i, int j) { return texels[static_cast<std::size_t>(i) * kWide + static_cast<std::size_t>(j)][4]; };
            for (int c = 0; c < kWide; ++c) {
                const int l = std::max(c - 1, 0), r = std::min(c + 1, kWide - 1), a = std::max(row - 1, 0), b = std::min(row + 1, kLong - 1);
                const Vector3 n = unit({-1.6f * (height(row, r) - height(row, l)) / static_cast<float>(r - l), -1.6f * (height(b, c) - height(a, c)) / static_cast<float>(b - a), 1.f});
                unsigned char* to = &pixels[4 * (static_cast<std::size_t>(row) * kWide * kKinds + static_cast<std::size_t>(k * kWide + c))];
                to[0] = byte(0.5f + 0.5f * n.x), to[1] = byte(0.5f + 0.5f * n.y), to[2] = byte(0.5f + 0.5f * n.z), to[3] = 255;
            }
        }
    });
    return textureOf(std::move(pixels), false);
}

Vector3 Sheet::root() const {
    Vector3 sum;
    for (int j = 0; j < columns; ++j) sum += at[static_cast<std::size_t>(j)];
    return sum * (1.f / static_cast<float>(columns));
}

std::vector<unsigned int> Sheet::triangles() const {
    std::vector<unsigned int> out;
    out.reserve(static_cast<std::size_t>(6 * (rows - 1) * (columns - 1)));
    for (int i = 0; i + 1 < rows; ++i) {
        for (int j = 0; j + 1 < columns; ++j) {
            const auto a = static_cast<unsigned int>(i * columns + j), b = a + static_cast<unsigned int>(columns), c = b + 1, d = a + 1;
            if (turned) out.insert(out.end(), {c, b, a, d, c, a});
            else out.insert(out.end(), {a, b, c, a, c, d});
        }
    }
    return out;
}

void Sheet::greyer(float amount) {
    for (auto& c : colour) c = eagle::greyer(c, amount);
}

Sheet threepp::fauna::eagle::sheetOf(int rows, int columns, std::vector<Vector3> at, std::vector<Vector2> uv, const std::vector<Vector3>& outward, const Vector3& colour) {
    Sheet s;
    s.rows = rows, s.columns = columns;
    const auto place = [&](int i, int j) -> const Vector3& { return at[static_cast<std::size_t>(i * columns + j)]; };
    std::vector<Vector3> facing;
    facing.reserve(at.size());
    float along = 0.f;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < columns; ++j) {
            const Vector3 down = place(std::min(i + 1, rows - 1), j) - place(std::max(i - 1, 0), j), over = place(i, std::min(j + 1, columns - 1)) - place(i, std::max(j - 1, 0));
            facing.push_back(cross(down, over));
            along += facing.back().dot(outward[facing.size() - 1]);
        }
    }
    s.turned = along < 0.f;
    for (std::size_t i = 0; i < facing.size(); ++i) facing[i] = unit(s.turned ? facing[i] * -1.f : facing[i], unit(outward[i]));
    s.at = std::move(at), s.facing = std::move(facing), s.uv = std::move(uv);
    s.colour.assign(s.at.size(), colour);
    return s;
}

Sheet threepp::fauna::eagle::card(const std::vector<Vector3>& spine, const std::vector<Vector3>& facing, const std::vector<float>& half, Feather kind, const Vector3& colour, const CardShape& shape) {
    const int rows = static_cast<int>(spine.size()), columns = shape.columns;
    std::vector<Vector3> at, outward;
    std::vector<Vector2> uv;
    const float c = std::cos(shape.roll), s = std::sin(shape.roll);
    for (int i = 0; i < rows; ++i) {
        const auto k = static_cast<std::size_t>(i);
        const Vector3 t = unit(spine[static_cast<std::size_t>(std::min(i + 1, rows - 1))] - spine[static_cast<std::size_t>(std::max(i - 1, 0))]);
        const Vector3 up = unit(facing[k] - t * facing[k].dot(t)), over = unit(cross(t, up));
        const Vector3 side = over * c + up * s, n = up * c - over * s;
        for (int j = 0; j < columns; ++j) {
            const float v = 2.f * static_cast<float>(j) / static_cast<float>(columns - 1) - 1.f;
            at.push_back(spine[k] + side * (v * half[k]) - n * (shape.camber * half[k] * v * v));
            outward.push_back(n);
            uv.emplace_back((static_cast<float>(kind) + 0.015f + 0.485f * (v + 1.f)) / kKinds, mix(0.002f, 0.998f, static_cast<float>(i) / static_cast<float>(rows - 1)));
        }
    }
    return sheetOf(rows, columns, std::move(at), std::move(uv), outward, saturate(colour));
}

Vector2 threepp::fauna::eagle::middleOf(Feather kind) { return {(static_cast<float>(kind) + 0.5f) / kKinds, 0.5f}; }

Chart::Chart(const Pictures& pictures, float from, float to, float step, const Vector3& base, const std::function<float(float)>& radius)
    : pictures_(&pictures), from_(from), left_(0.f), step_(step), round_(true) {
    const int rows = static_cast<int>((to - from) / step) + 1;
    for (int i = 0; i < rows; ++i) radius_.push_back(radius(from + step * static_cast<float>(i)));
    columns_ = static_cast<int>(2.f * PI * *std::max_element(radius_.begin(), radius_.end()) / step);
    unit_ = 2.f * PI / static_cast<float>(columns_);
    texels_.assign(radius_.size() * static_cast<std::size_t>(columns_), {base.x, base.y, base.z, 0.f});
}

Chart::Chart(const Pictures& pictures, float from, float to, float left, float right, float step, const Vector3& base)
    : pictures_(&pictures), from_(from), left_(left), step_(step), unit_(step), round_(false), columns_(static_cast<int>((right - left) / step) + 1),
      radius_(static_cast<std::size_t>((to - from) / step) + 1, 1.f) {
    texels_.assign(radius_.size() * static_cast<std::size_t>(columns_), {base.x, base.y, base.z, 0.f});
}

void Chart::lay(float down, float across, float length, float width, float yaw, Feather kind, const Vector3& colour, float rise) {
    const int rows = static_cast<int>(radius_.size());
    const float r0 = (down - from_) / step_, c0 = (across - left_) / unit_, cs = std::cos(yaw), sn = std::sin(yaw);
    const float R = radius_[static_cast<std::size_t>(std::clamp(static_cast<int>(r0 + 0.5f * length / step_), 0, rows - 1))];
    const int i0 = std::max(static_cast<int>(r0 - width * std::abs(sn) / step_) - 1, 0), i1 = std::min(static_cast<int>(r0 + (length + width * std::abs(sn)) / step_) + 2, rows);
    const float reach = (0.55f * width + length * std::abs(sn)) / (R * unit_) + 1.f;
    const int j0 = static_cast<int>(std::floor(c0 - reach)), j1 = std::min(static_cast<int>(std::ceil(c0 + reach)) + 1, j0 + columns_);
    const auto& picture = pictures_->of(kind, length / step_);
    const float barb = std::min(length / static_cast<float>(planOf(kind).barbs), 0.9f);
    for (int i = i0; i < i1; ++i) {
        const float a = (static_cast<float>(i) - r0) * step_;
        for (int j = j0; j < j1; ++j) {
            const int column = round_ ? ((j % columns_) + columns_) % columns_ : j;
            if (column < 0 || column >= columns_) continue;
            const float b = (static_cast<float>(j) - c0) * unit_ * R, u = (a * cs + b * sn) / length, v = (b * cs - a * sn) / (0.5f * width);
            if (u <= 0.f || u >= 1.f || std::abs(v) >= 1.f) continue;
            const int pi = std::min(static_cast<int>(u * static_cast<float>(picture.rows)), picture.rows - 1), pj = std::min(static_cast<int>((0.485f * v + 0.5f) * static_cast<float>(picture.columns)), picture.columns - 1);
            const auto& look = picture.texels[static_cast<std::size_t>(pi) * static_cast<std::size_t>(picture.columns) + static_cast<std::size_t>(pj)];
            const float share = ramp(0.25f, 0.70f, look[3]) * ramp(0.f, 0.10f, u);
            if (share <= 0.f) continue;
            auto& to = texels_[static_cast<std::size_t>(i) * static_cast<std::size_t>(columns_) + static_cast<std::size_t>(column)];
            to[0] = mix(to[0], look[0] * colour.x, share), to[1] = mix(to[1], look[1] * colour.y, share), to[2] = mix(to[2], look[2] * colour.z, share);
            to[3] = mix(to[3], rise * length * u * (1.f - 0.30f * v * v) + 0.13f * barb * look[4], share);
        }
    }
}

void Chart::fill(Dice& dice, const Rows& rows) {
    int row = 0;
    for (float t = rows.stop; t > rows.start; ++row) {
        const Vector2 apart = rows.spacing(t);
        const float R = radius_[static_cast<std::size_t>(std::clamp((t - from_) / step_, 0.f, static_cast<float>(radius_.size() - 1)))];
        const float span = round_ ? 2.f * PI : static_cast<float>(columns_) * unit_;
        const int n = std::max(static_cast<int>(span * R / apart.y), 3);
        for (const int i : dice.shuffled(n)) {
            const float across = left_ + (static_cast<float>(i) + (row % 2 ? 0.5f : 0.f) + dice.in(-0.22f, 0.22f)) * span / static_cast<float>(n);
            const float down = t + dice.in(-0.3f, 0.3f) * apart.x;
            const Vector2 size = rows.size(down);
            const float tone = 1.f + dice.in(-rows.spread, rows.spread) + (dice.chance(rows.pale) ? dice.in(0.4f, 1.f) : 0.f);
            const float yaw = dice.normal(0.10f) + (rows.turn ? rows.turn(down, across) : 0.f);
            lay(down, across, size.x * dice.in(0.85f, 1.2f), size.y * dice.in(0.88f, 1.15f), yaw, rows.kinds[static_cast<std::size_t>(dice.below(static_cast<int>(rows.kinds.size())))],
                saturate(rows.colour(down, across) * tone), rows.rise * dice.in(0.6f, 1.5f));
        }
        t -= apart.x;
    }
}

Chart::Look Chart::at(float down, float across) const {
    const float a = std::clamp((down - from_) / step_, 0.f, static_cast<float>(radius_.size() - 1));
    float b = (across - left_) / unit_;
    if (round_) b -= std::floor(b / static_cast<float>(columns_)) * static_cast<float>(columns_);
    else b = std::clamp(b, 0.f, static_cast<float>(columns_ - 1));
    const auto i = static_cast<std::size_t>(a), j = std::min(static_cast<std::size_t>(b), static_cast<std::size_t>(columns_ - 1));
    const std::size_t i1 = std::min(i + 1, radius_.size() - 1), j1 = j + 1 < static_cast<std::size_t>(columns_) ? j + 1 : round_ ? 0 : j;
    const float s = a - static_cast<float>(i), t = b - static_cast<float>(j);
    const auto w = static_cast<std::size_t>(columns_);
    const auto &p = texels_[i * w + j], &q = texels_[i * w + j1], &r = texels_[i1 * w + j], &v = texels_[i1 * w + j1];
    const auto c = [&](std::size_t k) { return mix(mix(p[k], q[k], t), mix(r[k], v[k], t), s); };
    return {{c(0), c(1), c(2)}, c(3)};
}
