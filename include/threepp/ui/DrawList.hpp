// What the UI hands to a renderer: a flat list of primitives in pixels, drawn in
// order, every one a rectangle whose shape (rounded box, blurred shadow, glyph,
// line, arc) is evaluated per pixel.
//
// Both renderers draw it with one small pipeline (Renderer::renderUi), and
// rasterize() evaluates the same shapes on the CPU, for a panel that lives in
// the 3D scene as a texture and for tests that have no GPU.

#ifndef THREEPP_UI_DRAWLIST_HPP
#define THREEPP_UI_DRAWLIST_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace threepp {
    class Texture;
}

namespace threepp::ui {

    class GlyphAtlas;
    class FontFace;

    struct Rect {

        float x{}, y{}, w{}, h{};

        [[nodiscard]] float right() const { return x + w; }
        [[nodiscard]] float bottom() const { return y + h; }
        [[nodiscard]] Vector2 center() const { return {x + w * 0.5f, y + h * 0.5f}; }
        [[nodiscard]] bool contains(const Vector2& p) const {
            return p.x >= x && p.x < x + w && p.y >= y && p.y < y + h;
        }
        [[nodiscard]] Rect intersect(const Rect& o) const;
        [[nodiscard]] Rect inset(float by) const;

        bool operator==(const Rect&) const = default;
    };

    // A colour as it is shown: sRGB-encoded channels in 0..1 and straight alpha.
    // threepp::Color is linear; the conversion is explicit so that the colour a
    // stylesheet names is the one on screen.
    struct Rgba {

        float r{}, g{}, b{}, a{};

        Rgba() = default;
        Rgba(float r, float g, float b, float a = 1.f): r(r), g(g), b(b), a(a) {}

        // From a scene colour (linear working space).
        static Rgba fromColor(const Color& color, float alpha = 1.f);
        // The scene colour that shows as this one.
        [[nodiscard]] Color toColor() const;

        // 0xRRGGBB
        static Rgba hex(std::uint32_t rgb, float alpha = 1.f);
        // "#rgb", "#rgba", "#rrggbb", "#rrggbbaa", "rgb(..)", "rgba(..)",
        // "hsl(..)", "color-mix(in srgb, a 30%, b)", "transparent" or a CSS colour name.
        static std::optional<Rgba> parse(std::string_view text);

        [[nodiscard]] Rgba withAlpha(float alpha) const { return {r, g, b, alpha}; }
        [[nodiscard]] Rgba faded(float by) const { return {r, g, b, a * by}; }
        [[nodiscard]] Rgba mix(const Rgba& other, float t) const;
        // 0xAABBGGRR, the byte order RGBA8 has in memory.
        [[nodiscard]] std::uint32_t packed() const;

        bool operator==(const Rgba&) const = default;
    };

    // Corner radii, clockwise from the top left.
    using Radii = std::array<float, 4>;

    // One instance of the UI pipelines. The layout is the vertex buffer's: six
    // attributes of four components each.
    struct Primitive {

        enum Kind {
            Box = 0,   // rounded box: two-stop fill, border
            Shadow = 1,// rounded box blurred by `softness`, left out inside the box uv.xy to uv.zw
            Glyph = 2, // coverage from the glyph atlas, uv.xy its first texel
            Image = 3, // the command's texture, rounded, uv.xy to uv.zw across it
            Line = 4,  // round-capped segment from uv.xy to uv.zw, its colour going from the
                       // first to the second; cut off at each end by the line that has
                       // the normal radii.yz, and (radii.w, params.y); 0: not cut
            Arc = 5,   // ring sector, angles uv.x to uv.y, clockwise from +x
            Area = 6,  // between a segment whose ends are at heights uv.x and uv.y and one
                       // at uv.z and uv.w; the two fills are met at heights radii.x and
                       // radii.y; params.y = 1: x for y
            Triangle = 7,// uv.xy, uv.zw and radii.xy, clockwise as seen
            Mark = 8   // the Marker uv.x of radius uv.y, with a ring uv.z wide outside it
        };

        float rect[4]{};  // x, y, w, h
        float clip[4]{};  // x0, y0, x1, y1
        float radii[4]{}; // corner radii; Line and Arc: x = thickness
        float uv[4]{};    // Box: gradient direction over its length; others as their kind says
        float params[4]{};// kind, border width (Shadow: spread), softness, clip radius
        std::uint32_t colors[4]{};// fill, second fill, border; Image: whether it is sRGB
    };
    static_assert(sizeof(Primitive) == 96);

    struct DrawCommand {
        std::uint32_t first{};
        std::uint32_t count{};
        std::shared_ptr<Texture> image;// what the Image primitives of this range sample
    };

    struct DrawList {

        float width{};// pixels
        float height{};
        std::vector<Primitive> primitives;
        std::vector<DrawCommand> commands;
        std::shared_ptr<GlyphAtlas> atlas;
        // Goes up when the content changes.
        std::uint64_t version{};

        void clear();

        // Draws the list over `rgba` (width x height pixels, row 0 at the top,
        // straight alpha): the same shapes the GPU pipelines draw.
        void rasterize(std::vector<unsigned char>& rgba, int width, int height) const;
    };

    // The shapes of the points of a plot. `radius` is that of a circle of about the
    // same area.
    enum class Marker { Circle,
                        Square,
                        Diamond,
                        TriangleUp,
                        TriangleDown,
                        Plus,
                        Cross,
                        Star,
                        Hexagon };

    struct BoxPaint {
        Rgba fill;
        std::optional<Rgba> fill2;// with it, a linear gradient from fill
        float angle{3.14159265f}; // of the gradient, as CSS: 0 up, clockwise
        Rgba border;
        float borderWidth{};
        Radii radii{};
    };

    // Draws into a DrawList in the UI's own units: the document's scale, the
    // clip and the opacity in force are applied here. What Element::paint gets.
    class Painter {

    public:
        Painter(DrawList& list, float scale);

        void box(const Rect& rect, const BoxPaint& paint);
        void fill(const Rect& rect, const Rgba& color, float radius = 0.f);
        // What `rect` casts, drawn outside it only, as CSS draws a box-shadow.
        void shadow(const Rect& rect, const Radii& radii, float offsetX, float offsetY, float blur, float spread,
                    const Rgba& color);
        void image(const Rect& rect, const std::shared_ptr<Texture>& texture, const Radii& radii = {},
                   const Rgba& tint = {1.f, 1.f, 1.f, 1.f}, const std::array<float, 4>& uv = {0.f, 0.f, 1.f, 1.f});
        void line(const Vector2& from, const Vector2& to, float thickness, const Rgba& color);
        // Segments that are joined: where one ends the next takes over, so a
        // translucent line is as translucent at its corners.
        void polyline(const std::vector<Vector2>& points, float thickness, const Rgba& color);
        // With a colour for each point.
        void polyline(const std::vector<Vector2>& points, float thickness, const std::vector<Rgba>& colors);
        // `ring` is drawn around it, outside `radius`.
        void marker(Marker shape, const Vector2& center, float radius, const Rgba& fill, float ring = 0.f, const Rgba& ringColor = {});
        // Ring sector about `center`; angles in radians, clockwise from +x.
        void arc(const Vector2& center, float radius, float thickness, float from, float to, const Rgba& color);
        void triangle(const Vector2& a, const Vector2& b, const Vector2& c, const Rgba& color);
        // Fills from a polyline (x ascending) down to `baseline`.
        void area(const std::vector<Vector2>& points, float baseline, const Rgba& top, const Rgba& bottom);
        // Fills from one polyline down to another with the same x (ascending). The
        // colour goes from the first at the height between.first to the second at
        // between.second. `upright`: the same with x and y exchanged, from the left
        // one to the right one.
        void band(const std::vector<Vector2>& above, const std::vector<Vector2>& below, const std::pair<float, float>& between,
                  const Rgba& first, const Rgba& second, bool upright = false);
        // One line of UTF-8 text from `x`, its baseline at `baseline`. Returns
        // where the next character would start.
        float text(std::string_view text, float x, float baseline, const FontFace& face, float size,
                   const Rgba& color, float letterSpacing = 0.f);
        // The same, reading upwards from (x, y), with its baseline along x.
        void textUp(std::string_view text, float x, float y, const FontFace& face, float size, const Rgba& color);

        // Everything until popClip() is also cut to `rect`.
        void pushClip(const Rect& rect, float radius = 0.f);
        void popClip();
        // The clip in force.
        [[nodiscard]] Rect clip() const;

        void pushOpacity(float opacity);
        void popOpacity();

        // Pixels per UI unit.
        [[nodiscard]] float scale() const { return scale_; }

    private:
        struct Clip {
            Rect rect;// pixels
            float radius{};
        };

        DrawList& list_;
        float scale_;
        std::vector<Clip> clips_;
        std::vector<float> opacities_{1.f};

        void polyline(const std::vector<Vector2>& points, float thickness, const std::uint32_t* colors, size_t stride);
        Primitive& push(Primitive::Kind kind, const Rect& pixels, const std::shared_ptr<Texture>& image = nullptr);
        [[nodiscard]] Rect snapped(const Rect& rect) const;
        [[nodiscard]] std::uint32_t color(const Rgba& c) const;
    };

}// namespace threepp::ui

#endif//THREEPP_UI_DRAWLIST_HPP
