// A car's windscreen seen from the seat: the glass, the rain on it, and the
// wipers that clear it.
//
// Why it is not a glass material. What a clear pane shows is traced again
// for every pixel behind it, and from a moving camera that trace has no
// history to average over (thin-pane fill, 2026-10): a camera behind a
// modelled windscreen saw the road crawl with grain. Here the view through
// the glass IS the primary view. VulkanRenderer draws the pane after the
// temporal filter as a tint, and every drop on it as a small water lens: the
// drop's curved face bends the eye's ray, and the finished picture is read
// where the bent ray points (where that falls on the cabin or off the frame,
// the nearest point of the view out along the way). Nothing behind the glass
// is traced twice, so a drop costs a few texture reads and the road stays as
// clean as it is without glass. GLRenderer draws the pane as its transparent
// material and no drops.
//
// The rain is simulated, not painted. Drops land at the rate a rain of
// `rain.rate` mm/h meets a glass moving at the car's velocity (Marshall-Palmer
// sizes, Atlas fall speeds), splash when they hit hard enough, merge where
// they touch, and slide once gravity and the airflow over the glass beat the
// surface tension that pins them (Furmidge's retention force). Each wiper
// sweeps an arc and pushes what it gathers to the ends of its stroke. The
// simulation is deterministic for a given seed and sequence of step() calls.
//
// Water that comes by the litre (splash(): a puddle's sheet, a wave over the
// bow) lies on the glass as a film. It is carried by lumps that keep their
// water and their way: the air drives them along the glass and gravity pulls
// on them, each at the speed a laminar film of its depth takes; a blade
// ploughs them ahead of it; what they leave behind and what they end as are
// drops. Their depths summed on a grid are the film's surface, whose slopes
// bend the view out as the drops' faces do.
//
// Frame. The pane's local frame has its origin at the centre of the glass,
// +x to the right as seen from the seat, +y up the glass (bottom edge to top
// edge) and +z toward the seat. The outer face, where the rain lands, faces
// -z. place() sets the frame from two points on the car's glass.
//
//   auto screen = Windscreen::create();
//   screen->place({0, 1.05f, -0.55f}, {0, 1.38f, -0.05f}, {1, 0, 0});// in the car's frame
//   car->add(screen);
//   ...
//   screen->step(dt, carVelocity);// every frame, before render()
//
// The wipers are children of the pane (opaque meshes on the outer face) unless
// `Wiper::drawn` is false, for a car model that animates its own from
// wiperAngle().

#ifndef THREEPP_WINDSCREEN_HPP
#define THREEPP_WINDSCREEN_HPP

#include "threepp/math/Color.hpp"
#include "threepp/math/Vector2.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/objects/Mesh.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace threepp {

    class Windscreen: public Mesh {

    public:
        // The glass's outline and curvature, in metres.
        struct Shape {
            float width        = 1.40f;// the bottom edge
            float topWidth     = 1.20f;// the top edge
            float height       = 0.75f;// bottom edge to top edge, along the glass
            float cornerRadius = 0.06f;
            float bendRadius   = 4.0f; // across the glass (x); 0 = flat
            float bendRadiusY  = 0.0f; // along the glass (y); 0 = flat
        };

        struct Rain {
            float   rate = 2.f;     // mm/h at the ground: 1 drizzle, 4 moderate, 10+ heavy; 0 = dry
            Vector3 wind;           // world m/s the rain drifts with
            float   smallest = 0.4f;// mm: lighter drops are not simulated (they land as sub-pixel dots)
            // Canopy drip, mm/h: under trees much of the rain reaches the road
            // as drops shed from the branches, far larger than raindrops
            // (around dripSize mm, lognormal), and it keeps falling for a
            // while after the rain. 0 in the open.
            float   drip     = 0.f;
            float   dripSize = 3.5f;// mm, the drips' median diameter
        };

        struct Surface {
            // Degrees: the angle a resting drop meets the glass at. Clean glass
            // ~30, a windscreen's usual film 40-50, wax 60-80, a rain repellent
            // coating 100+.
            float contactAngle = 45.f;
            // cos(receding angle) - cos(advancing angle): how hard the glass
            // pins a drop (Furmidge). Lower = drops run sooner.
            float hysteresis = 0.25f;
            // The share of the car's speed the air keeps right at the glass,
            // inside the boundary layer the drops sit in.
            float airflow = 0.4f;
            // Relative humidity: how slowly the glass dries.
            float humidity = 0.95f;
        };

        // One wiper: an arm turning about `pivot`, its blade the outer
        // bladeLength of the arm. Angles are radians in the pane's x/y plane,
        // 0 along +x, counter-clockwise positive.
        struct Wiper {
            Vector2 pivot{0.15f, -0.40f};// pane-local metres (usually just below the bottom edge)
            float   length      = 0.62f; // pivot to the blade's far end
            float   bladeLength = 0.50f;
            float   parkAngle   = 3.04f; // where it rests
            float   sweep       = -2.75f;// how far it turns from park (negative = clockwise)
            float   period      = 1.1f;  // seconds for one stroke out and back
            float   pause       = 0.f;   // seconds parked between strokes (interval wiping)
            bool    on          = true;
            bool    drawn       = true;  // build a blade and arm mesh on the glass
        };

        // A drop as the renderer reads it: 32 bytes, std430-compatible.
        struct Drop {
            float x = 0, y = 0;   // pane-local metres
            float radius = 0;     // contact radius, metres
            float elongation = 1; // >1 while it runs: stretched along (dirX, dirY)
            float dirX = 0, dirY = 1;
            float speed = 0;      // m/s along the glass
            float age   = 0;      // seconds on the glass
        };

        // Two of each instead of `shape = {}`: GCC and Clang refuse a nested
        // struct's member defaults in a default argument of its own class.
        Windscreen();
        explicit Windscreen(const Shape& shape);

        static std::shared_ptr<Windscreen> create();
        static std::shared_ptr<Windscreen> create(const Shape& shape);

        [[nodiscard]] const std::string& type() const override;

        // Put the pane's frame on the car's glass: the middle of its bottom
        // edge, the middle of its top edge, and the car's right, all in the
        // coordinates of the object the pane is added to. Sets the position,
        // the rotation and shape.height.
        void place(const Vector3& bottomCentre, const Vector3& topCentre, const Vector3& right);

        [[nodiscard]] const Shape& shape() const { return shape_; }
        void setShape(const Shape& shape);// rebuilds the glass and wiper meshes; keeps drops that still fit

        Rain                rain;
        Surface             surface;
        // Free to change: step() and clear() redraw the wipers whose count, size
        // or `drawn` moved.
        std::vector<Wiper>  wipers{Wiper{}};

        // What the glass lets through, as a factor on the finished picture.
        Color tint{0.90f, 0.93f, 0.91f};
        // What a drop shows where its face reflects the cabin back at the eye
        // (its rim, past the critical angle), as a picture value.
        Color cabin{0.1f, 0.1f, 0.1f};
        // Extra blur on what the drops show (mip levels): they sit closer than
        // the camera's focus.
        float dropBlur = 0.75f;

        // The most drops kept on the glass; new rain is dropped past it.
        std::size_t maxDrops = 12000;

        // Water thrown at the glass: `litres` of it land within `seconds` over
        // an ellipse of half axes `size` round `centre`, and run on along the
        // glass at about `velocity` (pane-local metres and m/s). Several can
        // be landing at once.
        void splash(const Vector2& centre, const Vector2& size, const Vector2& velocity,
                    float litres, float seconds = 0.2f);

        // Advance the water and the wipers by dt seconds. `velocity` is the
        // glass's own world velocity (the car's), m/s. Reads the pane's world
        // rotation, so call it after the car has been moved for the frame.
        void step(float dt, const Vector3& velocity);

        // Dry glass; the wipers back at park, and drawn as `wipers` has them.
        void clear();

        [[nodiscard]] const std::vector<Drop>& drops() const { return drops_; }
        // The film for the renderer: filmColumns() x filmRows() cells over the
        // glass's bounding rectangle, the first row at the bottom edge. A cell
        // packs the depth of the water (bits 0-15, 0 to kFilmDeepest) and how
        // white it is with air (bits 16-23). Empty while no film lies there.
        static constexpr float kFilmDeepest = 8.0e-3f;// m
        [[nodiscard]] const std::vector<std::uint32_t>& film() const { return film_; }
        [[nodiscard]] int filmColumns() const { return filmNx_; }
        [[nodiscard]] int filmRows() const { return filmNy_; }
        // The film's depth at (x, y), metres.
        [[nodiscard]] float filmDepth(float x, float y) const;

        // Moves on every step() that changed the drops.
        [[nodiscard]] std::uint64_t dropsVersion() const { return dropsVersion_; }

        [[nodiscard]] float wiperAngle(std::size_t i) const;

        // The glass surface: its local z at (x, y), and the signed distance
        // from (x, y) to the outline (negative inside).
        [[nodiscard]] float surfaceZ(float x, float y) const;
        [[nodiscard]] float outline(float x, float y) const;

        void setSeed(std::uint32_t seed);

        // The water on the glass, litres (for tests and HUDs).
        [[nodiscard]] float water() const;

        // The settings, the water on the glass and where the wipers are: the
        // copy carries on as the source would.
        void copy(const Object3D& source, bool recursive = true) override;

        // The wipers drawn on the glass.
        [[nodiscard]] bool isOwnPart(const Object3D& child) const override;

        ~Windscreen() override;

    protected:
        std::shared_ptr<Object3D> createDefault() override;

    private:
        struct Body;  // a drop as the simulation keeps it
        struct Parcel;// a lump of the film's water
        struct Pour;  // a splash still landing
        struct WiperState {
            float time = 0;    // into the current stroke + pause
            float u = 0;       // stroke phase at the last step: 0 park, 0.5 far end, 1 back
            float angle = 0;
            float gathered = 0;// m^3 pushed along since the last end of stroke
            std::shared_ptr<Object3D> mesh;
            // What `mesh` was built from.
            float length = 0, bladeLength = 0;
            bool  drawn = false;
        };

        void rebuildGeometry();
        void rebuildWiperMeshes();
        void syncWiperMeshes();// rebuilds them where they no longer match `wipers`
        void land(float dt, const Vector3& vLocal, const Vector3& windLocal, const Vector3& downLocal);
        void move(float dt, const Vector3& vLocal, const Vector3& gLocal, const Vector3& windLocal);
        void wipe(float dt);
        void merge();
        void pour(float dt);
        void flow(float dt, const Vector3& vLocal, const Vector3& gLocal, const Vector3& windLocal);
        void layFilm();
        void addParcel(float x, float y, float vx, float vy, float volume, float air);
        void addBody(float x, float y, float volume, float age = 0.f);
        void publish();

        Shape shape_;
        std::vector<Body> bodies_;
        std::vector<Drop> drops_;
        std::vector<WiperState> wiperState_;
        std::vector<int> grid_, next_;// merge hash
        std::vector<Parcel> parcels_;
        std::vector<Pour> pours_;
        std::vector<float> filmDepth_, filmAir_;// metres; metres of water times its share of air
        std::vector<std::uint32_t> film_;
        int filmNx_ = 0, filmNy_ = 0;
        std::uint64_t dropsVersion_ = 0;
        std::uint64_t rng_ = 0x9E3779B97F4A7C15ull;
    };

}// namespace threepp

#endif//THREEPP_WINDSCREEN_HPP
