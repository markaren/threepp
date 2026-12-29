#include "EmitterTexture.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/renderers/common/BCnDecode.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace threepp::vulkan {

    namespace {

        constexpr int   kMaxTexels     = 512;// side of the finest level a map is measured on
        constexpr int   kLiveTexels    = 128;// an edited map's, one texel read per block
        constexpr int   kMaxDepth      = 4;  // cuts of one triangle: up to 4^4 pieces
        constexpr int   kLiveDepth     = 2;
        constexpr int   kMaxSamplesPerEdge = 8;
        constexpr float kMinEdgeTexels = 8.f; // a piece this small is not cut further
        constexpr float kEvenSpread    = 0.25f;// (max - min) / max under which a piece is one lamp
        constexpr float kDark          = 1.f / 2048.f;// no channel's mean above this: no lamp
        constexpr std::size_t kMinPieceBudget = 1024;
        // A renderer that draws two scenes in turn walks them in turn.
        constexpr std::uint32_t kKeptWalks = 16;

        using Level = EmitterPieceCache::Level;

        // The pixels as the renderer uploads them (prepareMaterialImage): mono
        // replicated, floats clamped to [0, 1], BC blocks decoded, and decoded
        // from sRGB when the texture is tagged so. Box filtered to at most
        // maxSize a side; `point` reads one texel of each block instead.
        bool readBase(const Texture& tex, int maxSize, bool point, Level& out) {
            const auto& images = tex.images();
            if (images.empty()) return false;
            const Image* img = &images.front();
            if (img->compressedFormat) {
                // A level small enough, when the file carries its mips.
                for (const Image& mip : tex.mipmaps()) {
                    if (static_cast<int>(std::max(img->width(), img->height())) <= maxSize) break;
                    if (!mip.compressedFormat) break;
                    img = &mip;
                }
            }
            const int w = static_cast<int>(img->width());
            const int h = static_cast<int>(img->height());
            if (w <= 0 || h <= 0 || img->isHalfFloat()) return false;
            const std::size_t pixels = static_cast<std::size_t>(w) * h;

            std::vector<std::uint8_t> decoded;
            const std::uint8_t*       bytes    = nullptr;
            const float*              floats   = nullptr;
            std::size_t               channels = 0;
            if (img->compressedFormat) {
                const auto& blocks = img->data<unsigned char>();
                decoded = bcn::bcnDecompress(blocks.data(), w, h, *img->compressedFormat);
                if (decoded.size() < pixels * 4) return false;
                bytes    = decoded.data();
                channels = 4;
            } else if (img->isFloat()) {
                const auto& v = img->data<float>();
                if (v.empty() || v.size() % pixels != 0) return false;
                floats   = v.data();
                channels = v.size() / pixels;
            } else {
                const auto& v = img->data<unsigned char>();
                if (v.empty() || v.size() % pixels != 0) return false;
                bytes    = v.data();
                channels = v.size() / pixels;
            }
            if (channels < 1 || channels > 4) return false;

            float toLinear[256];
            const bool srgb = tex.colorSpace == ColorSpace::sRGB;
            for (int i = 0; i < 256; ++i) {
                const float c = static_cast<float>(i) / 255.f;
                toLinear[i] = !srgb ? c : c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
            }
            const auto texel = [&](std::size_t i, std::size_t c) {
                if (bytes) return toLinear[bytes[i * channels + c]];
                float v = floats[i * channels + c];
                v = v > 0.f ? std::min(v, 1.f) : 0.f;// NaN to 0
                return toLinear[static_cast<int>(v * 255.f + 0.5f)];
            };

            const int k = std::max(1, (std::max(w, h) + maxSize - 1) / maxSize);
            out.w = std::max(1, w / k);
            out.h = std::max(1, h / k);
            out.rgb.assign(static_cast<std::size_t>(out.w) * out.h * 3, 0.f);
            for (int y = 0; y < out.h; ++y) {
                int y0 = static_cast<int>(static_cast<long long>(y) * h / out.h);
                int y1 = std::max(y0 + 1, static_cast<int>(static_cast<long long>(y + 1) * h / out.h));
                if (point) {
                    y0 = (y0 + y1) / 2;
                    y1 = y0 + 1;
                }
                for (int x = 0; x < out.w; ++x) {
                    int x0 = static_cast<int>(static_cast<long long>(x) * w / out.w);
                    int x1 = std::max(x0 + 1, static_cast<int>(static_cast<long long>(x + 1) * w / out.w));
                    if (point) {
                        x0 = (x0 + x1) / 2;
                        x1 = x0 + 1;
                    }
                    float sum[3] = {0.f, 0.f, 0.f};
                    for (int sy = y0; sy < y1; ++sy) {
                        for (int sx = x0; sx < x1; ++sx) {
                            const std::size_t i = static_cast<std::size_t>(sy) * w + sx;
                            const float r = texel(i, 0);
                            sum[0] += r;
                            sum[1] += channels >= 2 ? texel(i, 1) : r;
                            sum[2] += channels >= 3 ? texel(i, 2) : (channels == 1 ? r : 0.f);
                        }
                    }
                    const float inv = 1.f / static_cast<float>((y1 - y0) * (x1 - x0));
                    float* d = &out.rgb[(static_cast<std::size_t>(y) * out.w + x) * 3];
                    d[0] = sum[0] * inv;
                    d[1] = sum[1] * inv;
                    d[2] = sum[2] * inv;
                }
            }
            return true;
        }

        Level halve(const Level& src) {
            Level out;
            out.w = std::max(1, src.w / 2);
            out.h = std::max(1, src.h / 2);
            out.rgb.resize(static_cast<std::size_t>(out.w) * out.h * 3);
            for (int y = 0; y < out.h; ++y) {
                const int y0 = std::min(2 * y, src.h - 1), y1 = std::min(2 * y + 1, src.h - 1);
                for (int x = 0; x < out.w; ++x) {
                    const int x0 = std::min(2 * x, src.w - 1), x1 = std::min(2 * x + 1, src.w - 1);
                    for (int c = 0; c < 3; ++c) {
                        const auto at = [&](int px, int py) {
                            return src.rgb[(static_cast<std::size_t>(py) * src.w + px) * 3 + c];
                        };
                        out.rgb[(static_cast<std::size_t>(y) * out.w + x) * 3 + c] =
                                0.25f * (at(x0, y0) + at(x1, y0) + at(x0, y1) + at(x1, y1));
                    }
                }
            }
            return out;
        }

        // Bilinear, wrapped as the sampler the renderer binds: clamp to edge
        // when both axes ask for it, else repeat.
        void sampleLevel(const Level& l, bool clamp, float u, float v, float (&out)[3]) {
            const auto bounded = [](float a) { return std::isfinite(a) ? std::clamp(a, -1e4f, 1e4f) : 0.f; };
            const float x  = bounded(u) * static_cast<float>(l.w) - 0.5f;
            const float y  = bounded(v) * static_cast<float>(l.h) - 0.5f;
            const float fx = x - std::floor(x), fy = y - std::floor(y);
            const auto wrap = [clamp](int i, int n) {
                if (clamp) return std::clamp(i, 0, n - 1);
                const int m = i % n;
                return m < 0 ? m + n : m;
            };
            const int x0 = wrap(static_cast<int>(std::floor(x)), l.w);
            const int x1 = wrap(static_cast<int>(std::floor(x)) + 1, l.w);
            const int y0 = wrap(static_cast<int>(std::floor(y)), l.h);
            const int y1 = wrap(static_cast<int>(std::floor(y)) + 1, l.h);
            const auto at = [&](int px, int py, int c) {
                return l.rgb[(static_cast<std::size_t>(py) * l.w + px) * 3 + c];
            };
            for (int c = 0; c < 3; ++c) {
                const float top = at(x0, y0, c) + (at(x1, y0, c) - at(x0, y0, c)) * fx;
                const float bot = at(x0, y1, c) + (at(x1, y1, c) - at(x0, y1, c)) * fx;
                out[c] = top + (bot - top) * fy;
            }
        }

        struct Cutter {
            const std::vector<Level>&  levels;
            bool                       clamp;
            const std::array<float, 9>& m;// the map's uv transform
            float                      corner[3][2];// the source triangle's uv
            std::uint32_t              tri;
            int                        maxDepth;
            std::vector<EmitterPiece>& out;

            struct Measured {
                EmitterPiece piece{};
                float        area = 0.f, longest = 0.f;// in texels, and the edge from corner `edge` on
                int          edge = 0;
                float        peak = 0.f, spread = 0.f;// of its texels

                // Worth cutting: not one lamp as it is.
                [[nodiscard]] bool uneven() const {
                    return longest > kMinEdgeTexels && peak >= kDark && spread > kEvenSpread * peak;
                }
                [[nodiscard]] bool lit() const {
                    return std::max({piece.mean[0], piece.mean[1], piece.mean[2]}) >= kDark;
                }
            };

            // `fine`: on the level that is right for the samples' share of the area even where they lie far apart along a long
            // thin piece. The coarser one of their distance mixes a strip lamp's bright middle into its dim sides.
            [[nodiscard]] Measured measure(const float (&bary)[3][2], bool fine = false) const {
                Measured found;
                EmitterPiece& p = found.piece;
                p.tri = tri;
                float t[3][2];// transformed uv
                for (int k = 0; k < 3; ++k) {
                    p.bary[k][0] = bary[k][0];
                    p.bary[k][1] = bary[k][1];
                    for (int a = 0; a < 2; ++a) {
                        p.uv[k][a] = corner[0][a] + (corner[1][a] - corner[0][a]) * bary[k][0] +
                                     (corner[2][a] - corner[0][a]) * bary[k][1];
                    }
                    t[k][0] = m[0] * p.uv[k][0] + m[3] * p.uv[k][1] + m[6];
                    t[k][1] = m[1] * p.uv[k][0] + m[4] * p.uv[k][1] + m[7];
                }
                const float W = static_cast<float>(levels.front().w);
                const float H = static_cast<float>(levels.front().h);
                const float ax = (t[1][0] - t[0][0]) * W, ay = (t[1][1] - t[0][1]) * H;
                const float bx = (t[2][0] - t[0][0]) * W, by = (t[2][1] - t[0][1]) * H;
                const float area    = 0.5f * std::abs(ax * by - ay * bx);
                const float longest = std::max({std::hypot(ax, ay), std::hypot(bx, by), std::hypot(bx - ax, by - ay)});

                // n^2 samples at the centroids of the piece's n^2 sub-triangles,
                // on the level whose texel is about one sample's footprint.
                const float wanted = std::max(area, longest);
                const int   n      = std::isfinite(wanted)
                                             ? std::clamp(static_cast<int>(std::ceil(std::sqrt(std::min(wanted, 4096.f)))),
                                                          1, kMaxSamplesPerEdge)
                                             : 1;
                const float side      = longest / static_cast<float>(2 * n);
                const float footprint = std::max(area / static_cast<float>(n * n), fine ? 0.f : side * side);
                const int   level     = std::isfinite(footprint)
                                                ? std::clamp(static_cast<int>(0.5f * std::log2(std::max(footprint, 1.f))),
                                                             0, static_cast<int>(levels.size()) - 1)
                                                : 0;

                float sum[3] = {0.f, 0.f, 0.f};
                float lo[3]  = {1.f, 1.f, 1.f};
                float hi[3]  = {0.f, 0.f, 0.f};
                const auto sample = [&](float b, float c) {
                    const float u = t[0][0] + (t[1][0] - t[0][0]) * b + (t[2][0] - t[0][0]) * c;
                    const float v = t[0][1] + (t[1][1] - t[0][1]) * b + (t[2][1] - t[0][1]) * c;
                    float s[3];
                    sampleLevel(levels[level], clamp, u, v, s);
                    for (int k = 0; k < 3; ++k) {
                        sum[k] += s[k];
                        lo[k] = std::min(lo[k], s[k]);
                        hi[k] = std::max(hi[k], s[k]);
                    }
                };
                const float step = 1.f / static_cast<float>(n);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; i + j < n; ++j) {
                        sample((static_cast<float>(i) + 1.f / 3.f) * step, (static_cast<float>(j) + 1.f / 3.f) * step);
                        if (i + j < n - 1) {
                            sample((static_cast<float>(i) + 2.f / 3.f) * step, (static_cast<float>(j) + 2.f / 3.f) * step);
                        }
                    }
                }
                for (int k = 0; k < 3; ++k) p.mean[k] = sum[k] / static_cast<float>(n * n);

                found.area    = area;
                found.longest = longest;
                found.edge    = longest == std::hypot(ax, ay) ? 0 : longest == std::hypot(bx, by) ? 2 : 1;
                found.peak    = std::max({hi[0], hi[1], hi[2]});
                found.spread  = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
                return found;
            }

            void cut(const float (&bary)[3][2], int depth) {
                const Measured p = measure(bary);
                if (depth < maxDepth && p.uneven()) {
                    float mid[3][2];// of the edges 01, 12, 20
                    for (int k = 0; k < 3; ++k) {
                        for (int a = 0; a < 2; ++a) mid[k][a] = 0.5f * (bary[k][a] + bary[(k + 1) % 3][a]);
                    }
                    // Each child keeps the parent's winding, which is its front.
                    const float child[4][3][2] = {
                            {{bary[0][0], bary[0][1]}, {mid[0][0], mid[0][1]}, {mid[2][0], mid[2][1]}},
                            {{mid[0][0], mid[0][1]}, {bary[1][0], bary[1][1]}, {mid[1][0], mid[1][1]}},
                            {{mid[2][0], mid[2][1]}, {mid[1][0], mid[1][1]}, {bary[2][0], bary[2][1]}},
                            {{mid[1][0], mid[1][1]}, {mid[2][0], mid[2][1]}, {mid[0][0], mid[0][1]}}};
                    for (const auto& c : child) cut(c, depth + 1);
                    return;
                }
                if (p.lit()) out.push_back(p.piece);
            }
        };

    }// namespace

    const EmitterPieces* EmitterPieceCache::pieces(const std::shared_ptr<Texture>& map, BufferGeometry& geometry,
                                                   const float (&uvTransform)[9]) {
        if (!map) return nullptr;
        const auto* uvAttr  = geometry.getAttribute("uv");
        const auto* idxAttr = geometry.getIndex();
        const auto* posAttr = geometry.getAttribute<float>("position");
        if (!posAttr) return nullptr;

        const Key key{map->id, uvAttr ? uvAttr->id : posAttr->id, idxAttr ? idxAttr->id : 0u};
        const unsigned int uvRevision    = uvAttr ? uvAttr->revision() : 0u;
        const unsigned int indexRevision = idxAttr ? idxAttr->revision() : 0u;
        std::array<float, 9> m{};
        std::copy(uvTransform, uvTransform + 9, m.begin());

        Entry& e = entries_[key];
        e.walk   = walk_;
        const bool seen = !e.map.expired();
        if (seen && e.mapVersion == map->version() && e.uvRevision == uvRevision &&
            e.indexRevision == indexRevision && e.uvTransform == m) {
            return e.readable ? &e.pieces : nullptr;
        }
        if (seen && e.mapVersion != map->version()) live_.insert(map->id);
        const bool live = live_.count(map->id) != 0;

        e.map           = map;
        e.mapVersion    = map->version();
        e.uvRevision    = uvRevision;
        e.indexRevision = indexRevision;
        e.uvTransform   = m;
        e.pieces.all.clear();
        e.pieces.few.clear();

        auto found = walkTexels_.find(map->id);
        if (found == walkTexels_.end()) {
            Texels texels;
            texels.clamp = map->wrapS == TextureWrapping::ClampToEdge && map->wrapT == TextureWrapping::ClampToEdge;
            Level base;
            if (readBase(*map, live ? kLiveTexels : kMaxTexels, live, base)) {
                texels.levels.push_back(std::move(base));
                while (texels.levels.back().w > 1 || texels.levels.back().h > 1) {
                    texels.levels.push_back(halve(texels.levels.back()));
                }
            }
            found = walkTexels_.emplace(map->id, std::move(texels)).first;
        }
        const Texels& texels = found->second;
        e.readable = !texels.levels.empty();
        if (!e.readable) return nullptr;

        const std::uint32_t vcount   = static_cast<std::uint32_t>(posAttr->count());
        const std::uint32_t triCount = idxAttr ? static_cast<std::uint32_t>(idxAttr->count() / 3) : vcount / 3;
        const auto* indices          = idxAttr ? idxAttr->array().data() : nullptr;
        // Float or packed (compressAttributes), as the G-buffer reads them.
        const FloatAttributeView uvs{uvAttr};
        const std::size_t uvStride = uvs && uvs.itemSize() >= 2 ? static_cast<std::size_t>(uvs.itemSize()) : 0u;
        const std::size_t uvCount  = uvStride != 0u ? uvs.size() / uvStride : 0u;

        const float whole[3][2] = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}};
        // The cutter on the geometry's triangle t. False: it has none.
        const auto turnTo = [&](Cutter& cutter, std::uint32_t t) {
            for (int k = 0; k < 3; ++k) {
                const auto i = indices ? static_cast<std::uint32_t>(indices[t * 3 + k]) : t * 3 + k;
                if (i >= vcount) return false;
                const bool has      = i < uvCount;
                cutter.corner[k][0] = has ? uvs.data()[i * uvStride + 0] : 0.f;
                cutter.corner[k][1] = has ? uvs.data()[i * uvStride + 1] : 0.f;
            }
            cutter.tri = t;
            return true;
        };

        std::vector<EmitterPiece>& all    = e.pieces.all;
        const std::size_t          budget = std::max<std::size_t>(kMinPieceBudget, std::size_t(triCount) * 2);
        for (int depth = live ? kLiveDepth : kMaxDepth;; --depth) {
            all.clear();
            Cutter cutter{texels.levels, texels.clamp, e.uvTransform, {}, 0u, depth, all};
            std::uint32_t t = 0;
            for (; t < triCount && (depth == 0 || all.size() <= budget); ++t) {
                if (turnTo(cutter, t)) cutter.cut(whole, 0);
            }
            if (depth == 0 || (t == triCount && all.size() <= budget)) break;
        }

        // A few parts of it: the triangles it lights, and in turn the one of them that is the most uneven for its size cut in
        // two across its longest edge.
        std::vector<std::uint32_t> lit;
        for (const EmitterPiece& p : all) {
            if (lit.empty() || lit.back() != p.tri) lit.push_back(p.tri);
            if (lit.size() > kEmitterParts) break;
        }
        if (all.size() > kEmitterParts && lit.size() <= kEmitterParts) {
            Cutter cutter{texels.levels, texels.clamp, e.uvTransform, {}, 0u, 0, all};
            std::vector<Cutter::Measured> parts;
            for (const std::uint32_t t : lit) {
                if (turnTo(cutter, t)) parts.push_back(cutter.measure(whole, true));
            }
            const auto worth = [](const Cutter::Measured& p) { return p.uneven() ? p.area * p.spread : 0.f; };
            while (parts.size() < kEmitterParts) {
                const auto most = std::max_element(parts.begin(), parts.end(),
                                                   [&](const auto& a, const auto& b) { return worth(a) < worth(b); });
                if (!(worth(*most) > 0.f)) break;
                const Cutter::Measured old = *most;
                parts.erase(most);
                turnTo(cutter, old.piece.tri);
                const auto& b = old.piece.bary;
                const int   i = old.edge, j = (i + 1) % 3, k = (i + 2) % 3;
                const float mid[2] = {0.5f * (b[i][0] + b[j][0]), 0.5f * (b[i][1] + b[j][1])};
                const float half[2][3][2] = {{{b[i][0], b[i][1]}, {mid[0], mid[1]}, {b[k][0], b[k][1]}},
                                             {{mid[0], mid[1]}, {b[j][0], b[j][1]}, {b[k][0], b[k][1]}}};
                for (const auto& h : half) {
                    const Cutter::Measured part = cutter.measure(h, true);
                    if (part.lit()) parts.push_back(part);
                }
                if (parts.empty()) break;
            }
            for (const Cutter::Measured& p : parts) e.pieces.few.push_back(p.piece);
        }
        return &e.pieces;
    }

    void emitterFacing(const float (&faces)[6], float area, float (&m)[6]) {
        // The mean over an even spiral of directions; w and -w give the same, so half
        // a sphere does.
        constexpr int kDirs = 64;
        static const auto dirs = [] {
            std::array<std::array<float, 3>, kDirs> d{};
            for (int i = 0; i < kDirs; ++i) {
                const float z = (static_cast<float>(i) + 0.5f) / kDirs;
                const float r = std::sqrt(1.f - z * z), a = 2.39996323f * static_cast<float>(i);
                d[i] = {r * std::cos(a), r * std::sin(a), z};
            }
            return d;
        }();
        for (int i = 0; i < 6; ++i) m[i] = 0.5f * faces[i];
        float mean = 0.f;
        for (const auto& w : dirs) {
            const float x = m[0] * w[0] + m[3] * w[1] + m[4] * w[2];
            const float y = m[3] * w[0] + m[1] * w[1] + m[5] * w[2];
            const float z = m[4] * w[0] + m[5] * w[1] + m[2] * w[2];
            mean += std::sqrt(x * x + y * y + z * z) / kDirs;
        }
        // Never under 1: |M w| is at most the area it stands for.
        const float scale = mean > 0.f ? std::max(0.25f * area / mean, 1.f) : 0.f;
        for (float& v : m) v *= scale;
    }

    bool emitterBall(std::span<const float> records, const EmitterBlock& block) {
        if (records.empty()) return false;
        float c[3], r = 0.f;
        for (int a = 0; a < 3; ++a) {
            c[a] = 0.5f * (block.boxMin[a] + block.boxMax[a]);
            r    = std::max(r, 0.5f * (block.boxMax[a] - block.boxMin[a]));
        }
        // A sphere of 8 by 6 segments has 0.92 of the area, a box 1.9. Few lamps get past this.
        const float full = 4.f * math::PI * r * r;
        if (block.area < 0.9f * full || block.area > 1.02f * full) return false;
        double volume = 0;// six times it, over 0 with the fronts outward
        for (std::size_t t = 0; t < records.size(); t += 16) {
            float p[3][3];
            for (int k = 0; k < 3; ++k) {
                for (int a = 0; a < 3; ++a) p[k][a] = records[t + 4u * k + a] - c[a];
                const float d2 = p[k][0] * p[k][0] + p[k][1] * p[k][1] + p[k][2] * p[k][2];
                if (std::abs(d2 - r * r) > 0.04f * r * r) return false;
            }
            volume += p[0][0] * (p[1][1] * p[2][2] - p[1][2] * p[2][1]) + p[0][1] * (p[1][2] * p[2][0] - p[1][0] * p[2][2]) +
                      p[0][2] * (p[1][0] * p[2][1] - p[1][1] * p[2][0]);
        }
        const auto sides = static_cast<std::uint32_t>(records[15]) & 3u;
        return sides == 3u || (sides == 1u && volume > 0) || (sides == 2u && volume < 0);
    }

    void EmitterPieceCache::endWalk() {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.map.expired() || walk_ - it->second.walk >= kKeptWalks) it = entries_.erase(it);
            else ++it;
        }
        walkTexels_.clear();
        ++walk_;
    }

    bool EmitterPieceCache::stale() const {
        for (const auto& [key, e] : entries_) {
            if (e.walk + 1 != walk_) continue;// not one of the last walk's
            const auto map = e.map.lock();
            if (!map || map->version() != e.mapVersion) return true;
        }
        return false;
    }

}// namespace threepp::vulkan
