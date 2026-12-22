
#include "threepp/extras/industrial/Pallet.hpp"

#include "SolidBuilder.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cmath>
#include <mutex>

using namespace threepp;
using namespace threepp::industrial;

namespace {

    using industrial::build::SolidBuilder;

    Color shade(const Color& c, float by) {

        return Color(c.r * by, c.g * by, c.b * by);
    }

    Color mixed(const Color& a, const Color& b, float t) {

        return Color(a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t);
    }

    // base * a shift and a turn about y through (x, y, z).
    Matrix4 placed(const Matrix4& base, float x, float y, float z, float yaw) {

        Matrix4 m, turn;
        m.makeTranslation(x, y, z);
        m.multiply(turn.makeRotationY(yaw));
        Matrix4 out;
        out.multiplyMatrices(base, m);
        return out;
    }

    // ------------------------------------------------------------------ pallet

    // What one repeat of the wood texture covers, in metres along and across the grain.
    constexpr float kWoodLength = 0.8f, kWoodWidth = 0.2f;

    constexpr float kBoard = 0.022f, kBlock = 0.078f;
    // The blocks' rows across the pallet and their places along it.
    constexpr float kBlockX[] = {-0.5275f, 0.f, 0.5275f}, kBlockLength = 0.145f;
    constexpr float kRowZ[] = {-0.35f, 0.f, 0.35f}, kRowWidth[] = {0.1f, 0.145f, 0.1f};

    void addPallet(SolidBuilder& b, math::Rng& rng) {

        constexpr float board = kBoard, block = kBlock;
        const float worn = rng.nextFloat();
        const Color wood = mixed(Color(0xcba87c), Color(0x948774), worn);
        const Matrix4 base = b.frame;

        b.uvScale.set(1.f / kWoodLength, 1.f / kWoodWidth);
        const auto piece = [&](const Vector3& centre, const Vector3& size, int grain, float loose) {
            b.colour = shade(wood, rng.nextFloat(0.84f, 1.1f));
            b.uvOffset.set(rng.nextFloat(), rng.nextFloat());
            b.frame = placed(base, centre.x + rng.nextFloatSpread(0.004f) * loose, centre.y,
                             centre.z + rng.nextFloatSpread(0.006f) * loose, rng.nextFloatSpread(0.008f) * loose);
            b.box({0, 0, 0}, size, 0.0025f, grain);
        };

        for (int r = 0; r < 3; ++r) {
            piece({0, board * 0.5f, kRowZ[r]}, {kPalletLength, board, kRowWidth[r]}, 0, 0.5f);
            for (const float x : kBlockX) {
                piece({x, board + block * 0.5f, kRowZ[r]}, {kBlockLength, block, kRowWidth[r]}, 0, 0.5f);
            }
        }
        for (const float x : kBlockX) {
            piece({x, board * 1.5f + block, 0}, {kBlockLength, board, kPalletWidth}, 2, 0.5f);
        }
        const float deckZ[] = {-0.3275f, -0.16375f, 0.f, 0.16375f, 0.3275f};
        const float deckWidth[] = {0.145f, 0.1f, 0.145f, 0.1f, 0.145f};
        for (int i = 0; i < 5; ++i) {
            piece({0, board * 2.5f + block, deckZ[i]}, {kPalletLength, board, deckWidth[i]}, 0, 1.f);
        }

        b.frame = base;
        b.uvScale.set(1.f, 1.f);
        b.uvOffset.set(0.f, 0.f);
    }

    // Sawn softwood, u along the grain, its texels square on the board: growth rings that wander and
    // part round knots, short fibres, and the marks of the saw across them. Near white; the boards'
    // own colour is in their vertices.
    std::shared_ptr<DataTexture> makeWoodTexture() {

        constexpr int width = 1024, height = 256;
        // Periodic value noise with its own cell count along each axis.
        struct Noise {
            int nu, nv;
            std::vector<float> cell;
            Noise(math::Rng& rng, int nu, int nv): nu(nu), nv(nv), cell(static_cast<std::size_t>(nu) * nv) {
                for (auto& c : cell) c = rng.nextFloat();
            }
            [[nodiscard]] float at(float u, float v) const {
                const float fu = noise::wrap01(u) * static_cast<float>(nu), fv = noise::wrap01(v) * static_cast<float>(nv);
                const int iu = static_cast<int>(fu), iv = static_cast<int>(fv);
                const float tu = noise::smooth(fu - static_cast<float>(iu)), tv = noise::smooth(fv - static_cast<float>(iv));
                const auto c = [&](int i, int j) { return cell[static_cast<std::size_t>(j % nv) * nu + i % nu]; };
                return noise::lerp(noise::lerp(c(iu, iv), c(iu + 1, iv), tu), noise::lerp(c(iu, iv + 1), c(iu + 1, iv + 1), tu), tv);
            }
        };
        math::Rng rng(11);
        const Noise wander(rng, 5, 5), stain(rng, 7, 4), fibre(rng, 60, 100), fine(rng, 260, 256), saw(rng, 170, 6), strength(rng, 6, 9);

        struct Knot {
            float u, v, radius;// the radius in metres
        };
        const Knot knots[] = {{0.17f, 0.31f, 0.0085f}, {0.52f, 0.78f, 0.011f}, {0.83f, 0.42f, 0.006f}};

        std::vector<unsigned char> px(static_cast<std::size_t>(width) * height * 4);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / width, v = (static_cast<float>(y) + 0.5f) / height;
                float across = v, dark = 0.f;
                for (const auto& k : knots) {
                    // The way to the nearest repeat of the knot, which is longer along the grain.
                    const float du = noise::wrap01(u - k.u + 0.5f) - 0.5f, dv = noise::wrap01(v - k.v + 0.5f) - 0.5f;
                    const float dx = du * kWoodLength / 1.35f, dy = dv * kWoodWidth;
                    const float d = std::sqrt(dx * dx + dy * dy) / k.radius;
                    across -= dv * 0.8f * std::exp(-d * d / 7.f);
                    const float rings = 0.8f + 0.2f * std::cos(d * 11.f);
                    dark = std::max(dark, std::clamp((1.15f - d) * 4.f, 0.f, 1.f) * rings);
                }
                // Pale early wood that darkens slowly to a sharp late edge, 20 mm apart on average and
                // unevenly: closer, wider or looped where the rings wander.
                const float ring = noise::wrap01(across * 10.f + 2.6f * wander.at(u, v));
                const float late = ring < 0.88f ? std::pow(ring / 0.88f, 3.f) : (1.f - ring) / 0.12f;
                const float value = 1.f - (0.05f + 0.12f * strength.at(u, v)) * late - 0.13f * stain.at(u, v) -
                                    0.1f * fibre.at(u, v) - 0.08f * fine.at(u, v) - 0.03f * saw.at(u, v) - 0.4f * dark;
                const float warm = 0.5f * late + 1.3f * dark;
                auto* p = &px[(static_cast<std::size_t>(y) * width + x) * 4];
                p[0] = noise::toByte(value);
                p[1] = noise::toByte(value * (0.99f - 0.05f * warm));
                p[2] = noise::toByte(value * (0.97f - 0.12f * warm));
                p[3] = 255;
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, width, height);
        texgen::finishTexture(t, true, true, 8);
        return t;
    }

    // One for every pallet in the program, for as long as a material holds it.
    std::shared_ptr<DataTexture> woodTexture() {

        static std::mutex mutex;
        static std::weak_ptr<DataTexture> made;
        const std::lock_guard lock(mutex);
        auto texture = made.lock();
        if (!texture) made = texture = makeWoodTexture();
        return texture;
    }

    // ------------------------------------------------------------------- goods

    using Colliders = std::vector<ColliderBox>;

    // Densities of the goods, their boxes counted as full. kg/m3.
    constexpr float kCartons = 250.f, kCrates = 200.f, kSacks = 930.f;
    // 25 kg over a pallet's outline.
    constexpr float kStackedPallets = 25.f / (kPalletLength * kPalletWidth * kPalletHeight);

    // A box of `size` with the middle of its underside at (x, y, z).
    void stand(Colliders& out, float x, float y, float z, const Vector3& size, float density) {

        out.push_back({{x, y + size.y * 0.5f, z}, size, Quaternion(), density});
    }

    // How many layers of `step` fit, a random share of them left out.
    int layersFor(math::Rng& rng, float maxHeight, float step, float least) {

        const int fit = static_cast<int>(maxHeight / step + 1e-3f);
        if (fit < 1) return 0;
        return std::clamp(static_cast<int>(std::lround(static_cast<float>(fit) * rng.nextFloat(least, 1.f))), 1, fit);
    }

    // `seed` deals out the box formats, prints and white board in turn, so seeds that follow each
    // other look different.
    void addCartons(SolidBuilder& b, math::Rng& rng, float maxHeight, std::uint64_t seed, Colliders& solids) {

        struct Format {
            float length, width;// along x and z
            int nx, nz;
        };
        constexpr Format formats[] = {
                {0.6f, 0.4f, 2, 2},
                {0.4f, 0.4f, 3, 2},
                {0.4f, 0.8f / 3.f, 3, 3},
                {0.3f, 0.4f, 4, 2}};
        constexpr float lowest = 0.18f;
        if (maxHeight < lowest) return;
        const auto& f = formats[seed % 4];
        const float tall = std::min(rng.nextFloat(lowest, 0.4f), maxHeight);
        const int layers = layersFor(rng, maxHeight, tall, 0.5f);
        if (layers == 0) return;
        const int left = rng.nextFloat() < 0.35f ? rng.nextInt(1, f.nx * f.nz - 1) : 0;// missing from the top layer

        const bool white = seed % 6 == 4;
        const Color board = white ? Color(0xd8d3c8) : mixed(Color(0xc9a272), Color(0x9c6f42), rng.nextFloat());
        const Color tape = white ? Color(0xc2b9a6) : shade(board, 0.62f);
        const Color inks[] = {Color(0x3d2a18), Color(0x1f3f73), Color(0x7d2320), Color(0x2c2c2c)};
        const Color ink = inks[rng.nextInt(0, 3)];
        const bool printed = seed % 3 != 0;

        constexpr float gap = 0.005f, lift = 0.0006f;
        const Vector3 size(f.length - gap, tall - 0.001f, f.width - gap);
        const Matrix4 base = b.frame;
        if (const int whole = left ? layers - 1 : layers; whole > 0) {
            stand(solids, 0, 0, 0, {f.length * static_cast<float>(f.nx), tall * static_cast<float>(whole), f.width * static_cast<float>(f.nz)}, kCartons);
        }
        for (int layer = 0; layer < layers; ++layer) {
            const bool top = layer == layers - 1;
            int skip = top ? left : 0;
            for (int i = 0; i < f.nx; ++i) {
                for (int k = 0; k < f.nz; ++k) {
                    if (skip > 0) {
                        --skip;
                        continue;
                    }
                    const float x = (static_cast<float>(i) - 0.5f * static_cast<float>(f.nx - 1)) * f.length;
                    const float z = (static_cast<float>(k) - 0.5f * static_cast<float>(f.nz - 1)) * f.width;
                    if (top && left) stand(solids, x, static_cast<float>(layer) * tall, z, size, kCartons);
                    b.frame = placed(base, x + rng.nextFloatSpread(0.007f), static_cast<float>(layer) * tall,
                                     z + rng.nextFloatSpread(0.007f), rng.nextFloatSpread(0.018f));
                    const float tone = rng.nextFloat(0.93f, 1.05f);
                    b.colour = shade(board, tone);
                    b.box({0, size.y * 0.5f, 0}, size, 0.004f);

                    // Tape over the flaps' seam and down the two ends, along the longer side.
                    const bool alongX = size.x >= size.z;
                    const float half = (alongX ? size.x : size.z) * 0.5f, side = (alongX ? size.z : size.x) * 0.5f;
                    const float drop = std::min(0.07f, size.y * 0.3f);
                    const auto axes = [&](float a, float y, float c) { return alongX ? Vector3(a, y, c) : Vector3(c, y, a); };
                    b.colour = shade(tape, tone);
                    b.patch(axes(-half + 0.003f, size.y + lift, -0.025f), axes(size.x >= size.z ? size.x - 0.006f : size.z - 0.006f, 0, 0),
                            axes(0, 0, 0.05f), {0, 1, 0});
                    for (const float s : {-1.f, 1.f}) {
                        b.patch(axes(s * (half + lift), size.y - drop, -0.025f), axes(0, 0, 0.05f), {0, drop - 0.003f, 0}, axes(s, 0, 0));
                        b.patch(axes(s * (half + lift), 0.003f, -0.025f), axes(0, 0, 0.05f), {0, drop - 0.003f, 0}, axes(s, 0, 0));
                    }

                    // The shipping label on both ends, the print on both long sides and, small, beside
                    // the label.
                    const float lw = std::min(0.1f, side * 0.8f), lh = std::min(0.07f, size.y * 0.35f);
                    for (const float s : {-1.f, 1.f}) {
                        b.colour = Color(0xe9e9e4);
                        b.patch(axes(s * (half + lift), size.y * 0.42f, s * side * 0.92f - (s > 0 ? lw : 0.f)),
                                axes(0, 0, lw), {0, lh, 0}, axes(s, 0, 0));
                        if (!printed) continue;
                        b.colour = mixed(shade(board, tone), ink, 0.75f);
                        const float mark = side * 0.62f;
                        b.patch(axes(s * (half + lift), size.y * 0.44f, -s * side * 0.88f + (s > 0 ? 0.f : -mark)),
                                axes(0, 0, mark), {0, size.y * 0.13f, 0}, axes(s, 0, 0));
                        b.patch(axes(-half * 0.45f, size.y * 0.52f, s * (side + lift)), axes(half * 0.9f, 0, 0),
                                {0, size.y * 0.16f, 0}, axes(0, 0, s));
                        b.patch(axes(-half * 0.45f, size.y * 0.4f, s * (side + lift)), axes(half * 0.55f, 0, 0),
                                {0, size.y * 0.05f, 0}, axes(0, 0, s));
                    }
                }
            }
        }
        b.frame = base;
    }

    // A stacking container, 600 x 400 mm, standing on y = 0. `open` shows its inside.
    void addCrate(SolidBuilder& b, const Color& colour, float tall, bool open) {

        constexpr float length = 0.596f, width = 0.396f, rim = 0.012f, wall = 0.003f, rimTall = 0.024f;
        const float bl = length - 2 * rim, bw = width - 2 * rim;
        const float body = tall - 0.004f;
        b.colour = colour;
        if (open) {
            b.box({0, 0.004f, 0}, {bl, 0.008f, bw});
            for (const float s : {-1.f, 1.f}) {
                b.box({0, body * 0.5f, s * (bw - wall) * 0.5f}, {bl, body, wall});
                b.box({s * (bl - wall) * 0.5f, body * 0.5f, 0}, {wall, body, bw - 2 * wall});
            }
        } else {
            b.box({0, body * 0.5f, 0}, {bl, body, bw});
        }
        const float rimY = body - rimTall * 0.5f, foot = 0.012f, ribTall = body - rimTall - foot;
        for (const float s : {-1.f, 1.f}) {
            b.box({0, rimY, s * (width - rim) * 0.5f}, {length, rimTall, rim}, 0.002f);
            b.box({s * (length - rim) * 0.5f, rimY, 0}, {rim, rimTall, width - 2 * rim}, 0.002f);
            for (const float x : {-0.27f, -0.14f, 0.f, 0.14f, 0.27f}) {
                b.box({x, foot + ribTall * 0.5f, s * (bw * 0.5f + rim * 0.35f)}, {0.006f, ribTall, rim * 0.7f});
            }
            b.box({0, tall * 0.45f, s * (bw * 0.5f + rim * 0.3f)}, {bl, 0.006f, rim * 0.6f});
            for (const float z : {-0.17f, -0.09f, 0.09f, 0.17f}) {
                b.box({s * (bl * 0.5f + rim * 0.35f), foot + ribTall * 0.5f, z}, {rim * 0.7f, ribTall, 0.006f});
            }
            // The handle: a frame with a dark opening.
            const float hy = body - rimTall - 0.03f;
            b.box({s * (bl * 0.5f + rim * 0.35f), hy, 0}, {rim * 0.7f, 0.048f, 0.15f}, 0.002f);
            b.colour = shade(colour, 0.12f);
            b.patch({s * (bl * 0.5f + rim * 0.7f + 0.0006f), hy - 0.014f, -0.055f}, {0, 0, 0.11f}, {0, 0.028f, 0}, {s, 0, 0});
            b.colour = colour;
        }
    }

    void addCrates(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids) {

        const Color colours[] = {Color(0x1f4f96), Color(0x7a8288), Color(0x2b7348), Color(0xa3322b)};
        const float tall = maxHeight >= 0.32f && rng.nextFloat() < 0.5f ? 0.32f : 0.22f;
        const int layers = layersFor(rng, maxHeight, tall, 0.65f);
        const int main = rng.nextInt(0, 3), other = rng.nextInt(0, 3);
        const float mix = rng.nextFloat() < 0.35f ? 0.3f : 0.f;
        const Matrix4 base = b.frame;
        for (const float x : {-0.3f, 0.3f}) {
            for (const float z : {-0.2f, 0.2f}) {
                const int count = std::min(layers, std::max(1, layers - (rng.nextFloat() < 0.3f ? 1 : 0)));
                if (count > 0) stand(solids, x, 0, z, {0.596f, tall * static_cast<float>(count), 0.396f}, kCrates);
                for (int layer = 0; layer < count; ++layer) {
                    b.frame = placed(base, x + rng.nextFloatSpread(0.003f), static_cast<float>(layer) * tall,
                                     z + rng.nextFloatSpread(0.003f), rng.nextFloatSpread(0.004f));
                    addCrate(b, colours[rng.nextFloat() < mix ? other : main], tall, layer == count - 1);
                }
            }
        }
        b.frame = base;
    }

    // A filled sack lying flat: a pillow with a seam round its edge, its middle at the origin.
    void addSack(SolidBuilder& b, math::Rng& rng, const Vector3& size, const Color& body, const Color& band) {

        constexpr int nu = 16, nv = 12;
        const float phase = rng.nextFloat(0.f, math::TWO_PI), lumps = rng.nextFloat(0.05f, 0.11f);
        const auto grid = [](int i, int n) { return std::sin((static_cast<float>(i) / static_cast<float>(n) * 2.f - 1.f) * math::PI * 0.5f); };
        const auto height = [&](float s, float t) {
            const float edge = std::pow(std::max(0.f, 1.f - std::pow(std::abs(s), 5.f)), 0.42f) *
                               std::pow(std::max(0.f, 1.f - std::pow(std::abs(t), 4.f)), 0.42f);
            return size.y * 0.5f * edge * (1.f + lumps * std::sin(3.1f * s + phase) * std::cos(2.3f * t - phase));
        };
        // The sides draw in between the corners.
        const auto place = [&](float s, float t) {
            return Vector2(s * size.x * 0.5f * (1.f - 0.035f * (1.f - t * t)), t * size.z * 0.5f * (1.f - 0.05f * (1.f - s * s)));
        };
        for (const float up : {1.f, -1.f}) {
            // Two columns of vertices per strip, so the band's edge is sharp.
            unsigned int id[2 * nu][nv + 1];
            for (int column = 0; column < 2 * nu; ++column) {
                const int strip = column / 2, i = strip + column % 2;
                b.colour = std::abs(grid(strip, nu) + grid(strip + 1, nu)) * 0.5f < 0.4f ? band : body;
                for (int j = 0; j <= nv; ++j) {
                    const float s = grid(i, nu), t = grid(j, nv);
                    const auto p = place(s, t);
                    Vector3 n;
                    if (i == 0 || i == nu || j == 0 || j == nv) {
                        n.set(i == 0 || i == nu ? s : 0.f, 0.25f * up, j == 0 || j == nv ? t : 0.f);
                    } else {
                        constexpr float e = 0.01f;
                        const float dx = (height(s + e, t) - height(s - e, t)) / (e * size.x);
                        const float dz = (height(s, t + e) - height(s, t - e)) / (e * size.z);
                        n.set(-dx, 1.f, -dz);
                        n.y *= up;
                    }
                    n.normalize();
                    id[column][j] = b.vertex({p.x, height(s, t) * up, p.y}, n, s, t);
                }
            }
            for (int i = 0; i < nu; ++i) {
                for (int j = 0; j < nv; ++j) b.quad(id[2 * i][j], id[2 * i + 1][j], id[2 * i + 1][j + 1], id[2 * i][j + 1]);
            }
        }
    }

    void addSacks(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids) {

        const bool paper = rng.nextFloat() < 0.5f;
        const Color body = paper ? Color(0xb9986c) : Color(0xd9d8d2);
        const Color bands[] = {Color(0x2f6b45), Color(0x27508c), Color(0xa53a2a)};
        const Color band = paper ? shade(body, 0.8f) : bands[rng.nextInt(0, 2)];
        constexpr float step = 0.112f;
        const int layers = std::min(layersFor(rng, maxHeight - 0.02f, step, 0.6f), 9);
        if (layers > 0) stand(solids, 0, 0, 0, {kPalletLength, step * static_cast<float>(layers) + 0.01f, kPalletWidth}, kSacks);
        const Matrix4 base = b.frame;
        for (int layer = 0; layer < layers; ++layer) {
            for (const float x : {-0.295f, 0.295f}) {
                for (const float z : {-0.195f, 0.195f}) {
                    b.frame = placed(base, x + rng.nextFloatSpread(0.03f), 0.062f + static_cast<float>(layer) * step,
                                     z + rng.nextFloatSpread(0.024f), rng.nextFloatSpread(0.07f));
                    const float tone = rng.nextFloat(0.9f, 1.04f);
                    addSack(b, rng, {0.6f, 0.13f, 0.41f}, shade(body, tone), shade(band, tone));
                }
            }
        }
        b.frame = base;
    }

    void addEmptyPallets(SolidBuilder& b, math::Rng& rng, float maxHeight, Colliders& solids) {

        const int count = std::min(layersFor(rng, maxHeight, kPalletHeight, 0.5f), 10);
        if (count > 0) stand(solids, 0, 0, 0, {kPalletLength, kPalletHeight * static_cast<float>(count), kPalletWidth}, kStackedPallets);
        const Matrix4 base = b.frame;
        for (int i = 0; i < count; ++i) {
            b.frame = placed(base, rng.nextFloatSpread(0.03f), static_cast<float>(i) * kPalletHeight,
                             rng.nextFloatSpread(0.03f), rng.nextFloatSpread(0.03f));
            addPallet(b, rng);
        }
        b.frame = base;
    }

}// namespace

std::shared_ptr<BufferGeometry> threepp::industrial::makePalletGeometry(std::uint64_t seed) {

    SolidBuilder b;
    math::Rng rng(seed);
    addPallet(b, rng);
    return b.build();
}

std::shared_ptr<BufferGeometry> threepp::industrial::makeLoadGeometry(LoadKind kind, float maxHeight, std::uint64_t seed,
                                                                      std::vector<ColliderBox>* colliders) {

    SolidBuilder b;
    Colliders solids;
    math::Rng rng = math::Rng(seed).fork(static_cast<std::uint64_t>(kind));
    switch (kind) {
        case LoadKind::None: break;
        case LoadKind::Cartons: addCartons(b, rng, maxHeight, seed, solids); break;
        case LoadKind::Crates: addCrates(b, rng, maxHeight, solids); break;
        case LoadKind::Sacks: addSacks(b, rng, maxHeight, solids); break;
        case LoadKind::EmptyPallets: addEmptyPallets(b, rng, maxHeight, solids); break;
    }
    if (colliders) *colliders = std::move(solids);
    return b.empty() ? nullptr : b.build();
}

std::shared_ptr<Material> threepp::industrial::makePalletMaterial() {

    auto m = MeshStandardMaterial::create();
    m->name = "pallet wood";
    m->vertexColors = true;
    m->map = woodTexture();
    m->roughness = 0.88f;
    m->metalness = 0.f;
    return m;
}

std::shared_ptr<Material> threepp::industrial::makeLoadMaterial(LoadKind kind) {

    if (kind == LoadKind::EmptyPallets) return makePalletMaterial();
    auto m = MeshStandardMaterial::create();
    m->name = kind == LoadKind::Crates ? "crate plastic" : kind == LoadKind::Sacks ? "sack" : "cardboard";
    m->vertexColors = true;
    m->roughness = kind == LoadKind::Crates ? 0.42f : kind == LoadKind::Sacks ? 0.7f : 0.82f;
    m->metalness = 0.f;
    return m;
}

std::shared_ptr<Group> threepp::industrial::createPallet(LoadKind kind, float maxHeight, std::uint64_t seed) {

    auto group = Group::create();
    group->name = "Pallet";
    auto pallet = Mesh::create(makePalletGeometry(seed), makePalletMaterial());
    pallet->name = "pallet";
    group->add(pallet);
    if (auto goods = makeLoadGeometry(kind, maxHeight, seed)) {
        auto load = Mesh::create(goods, makeLoadMaterial(kind));
        load->name = "load";
        load->position.y = kPalletHeight;
        group->add(load);
    }
    for (auto* child : group->children) child->castShadow = child->receiveShadow = true;
    return group;
}

std::vector<ColliderBox> threepp::industrial::palletColliders(LoadKind kind, float maxHeight, std::uint64_t seed) {

    Colliders out;
    const float deck = 2 * kBoard;
    stand(out, 0, kPalletHeight - deck, 0, {kPalletLength, deck, kPalletWidth}, 0.f);
    for (int r = 0; r < 3; ++r) {
        stand(out, 0, 0, kRowZ[r], {kPalletLength, kBoard, kRowWidth[r]}, 0.f);
        for (const float x : kBlockX) stand(out, x, kBoard, kRowZ[r], {kBlockLength, kBlock, kRowWidth[r]}, 0.f);
    }
    float volume = 0.f;
    for (const auto& box : out) volume += box.size.x * box.size.y * box.size.z;
    for (auto& box : out) box.density = 25.f / volume;

    Colliders goods;
    makeLoadGeometry(kind, maxHeight, seed, &goods);
    for (auto& box : goods) {
        box.center.y += kPalletHeight;
        out.push_back(box);
    }
    return out;
}
