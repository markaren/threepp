// ============================================================================
//  FPS demo — what is on the screen
//  Included inside namespace {} in main.cpp — not a standalone header.
//  Requires: fps_constants.hpp, threepp/ui/ui.hpp
//
//  Text and bars are elements with a stylesheet. The crosshair, the scope and
//  the marks round them are one element that draws itself, every frame.
//  None of it takes the pointer, which the game has, until the end panel.
// ============================================================================

const char* kHudStyle = R"css(
    root > * { pointer-events: none }
    .sight { position: absolute; inset: 0 }

    .card { padding: 11px 15px; border-radius: 8px; background: rgba(12, 20, 30, 0.42) }
    .health { position: absolute; left: 24px; bottom: 24px; width: 270px; gap: 7px }
    .health > .number { font-size: 34px; font-weight: bold; color: white; line-height: 1 }
    .health > .track { height: 8px; border-radius: 4px; background: rgba(6, 12, 20, 0.6); overflow: hidden }
    .health .lost { position: absolute; left: 0; top: 0; bottom: 0; background: rgba(255, 190, 110, 0.75) }
    .health .left { position: absolute; left: 0; top: 0; bottom: 0; background: #47e07a }
    .health.low .left { background: #ff4d4d }
    .health.low > .number { color: #ff6b6b }

    .ammo { position: absolute; right: 24px; bottom: 24px; align-items: flex-end; gap: 4px }
    .ammo > .number { font-size: 46px; font-weight: bold; color: white; line-height: 1 }
    .ammo > .note { font-size: 15px; color: #d5e6f1 }
    .ammo.low > .number { color: #ff6b6b }

    .score { position: absolute; left: 24px; top: 22px; gap: 2px }
    .score > .number { font-size: 30px; font-weight: bold; color: white; line-height: 1 }
    .wave { position: absolute; right: 24px; top: 22px; align-items: flex-end; gap: 2px }
    .wave > .number { font-size: 30px; font-weight: bold; color: white; line-height: 1 }
    .small { font-size: 15px; color: #d5e6f1 }

    .banner { position: absolute; left: 0; right: 0; top: 21%; align-items: center; gap: 4px; opacity: 0; transition: 250ms }
    .banner.on { opacity: 1 }
    .banner > .big { font-size: 54px; font-weight: bold; color: white; line-height: 1.05 }
    .banner > .what { font-size: 19px; color: white }

    .told { position: absolute; left: 50%; top: 50%; translate: 34px 22px; opacity: 0; transition: 120ms; white-space: nowrap }
    .told.on { opacity: 1 }
    .told > .points { font-size: 20px; font-weight: bold; color: #ffd27a; line-height: 1.1 }
    .told > .why { font-size: 14px; color: white }

    .keys { position: absolute; left: 50%; top: 22px; translate: -50% 0; opacity: 0; transition: 600ms;
            font-size: 15px; color: white; white-space: nowrap }
    .keys.on { opacity: 1 }

    .end { position: absolute; inset: 0; align-items: center; justify-content: center; background: rgba(6, 10, 16, 0.6);
           pointer-events: all }
    .end > .box { width: 380px; padding: 28px 30px; gap: 12px; border-radius: 10px; background: rgba(14, 24, 36, 0.95); align-items: stretch }
    .end .title { font-size: 30px; font-weight: bold; color: white }
    .end .line { font-size: 16px; color: #c4d6e2 }
    .end button { height: 44px; font-size: 17px; margin-top: 8px }
)css";

// Crosshair, scope, hit marks, where harm comes from and where drones are that
// are out of view.
class Sight: public ui::Element {

public:
    float spread = 6.f;// px, of the crosshair
    float aim = 0.f;
    bool scoped = false;
    float health = 100.f;
    float hurt = 0.f;// 1 as it is hit, down to 0
    float sway = 0.f;// px, the reticle's kick

    struct Mark {
        float age = 1.f;
        bool kill = false;
    } mark;
    struct Harm {
        float left = 0.f, bearing = 0.f;// world, rad
    };
    std::array<Harm, 4> harms;
    float yaw = 0.f;// of the view

    struct Threat {
        float angle;// on the screen, rad from up, clockwise
        bool urgent;
    };
    std::vector<Threat> threats;

    Sight(): Element("div") { addClass("sight"); }

    void hit(bool kill) {
        if (!kill && mark.kill && mark.age < 0.12f) return;
        mark = {0.f, kill};
    }
    void harmed(float bearing) {
        harms[nextHarm_] = {1.f, bearing};
        nextHarm_ = (nextHarm_ + 1) % harms.size();
        hurt = 1.f;
    }
    void advance(float dt) {
        mark.age += dt;
        hurt = std::max(0.f, hurt - dt * 2.2f);
        for (auto& h : harms) h.left = std::max(0.f, h.left - dt * 0.9f);
        markForPaint();
    }

    void paint(ui::Painter& p, const ui::Rect& r) override {
        const Vector2 c = r.center();
        const auto white = [](float a) { return ui::Rgba(1.f, 1.f, 1.f, a); };
        const auto shade = [](float a) { return ui::Rgba(0.f, 0.f, 0.f, a); };
        const auto red = [](float a) { return ui::Rgba::hex(kHudWarn, a); };
        const auto around = [&](float angle, float radius) {
            return Vector2(c.x + std::sin(angle) * radius, c.y - std::cos(angle) * radius);
        };

        if (scoped) {
            paintScope(p, r, c);
        } else {
            const float a = 0.9f * (1.f - aim);
            if (a > 0.02f) {
                const std::array<Vector2, 4> ways{Vector2(0, -1), Vector2(0, 1), Vector2(-1, 0), Vector2(1, 0)};
                for (const auto& w : ways) {
                    const Vector2 from(c.x + w.x * spread, c.y + w.y * spread);
                    const Vector2 to(c.x + w.x * (spread + 9.f), c.y + w.y * (spread + 9.f));
                    p.line(from, to, 4.f, shade(0.6f * a));
                    p.line(from, to, 2.f, white(a));
                }
                p.marker(ui::Marker::Circle, c, 1.6f, white(a), 1.f, shade(0.6f * a));
            }
        }

        // a round told: four short strokes that spring outward
        const float life = mark.kill ? 0.34f : 0.16f;
        if (mark.age < life) {
            const float u = mark.age / life;
            const float from = (mark.kill ? 9.f : 7.f) + 5.f * (1.f - (1.f - u) * (1.f - u));
            const float length = mark.kill ? 12.f : 8.f;
            const float a = 1.f - u * u;
            for (int i = 0; i < 4; ++i) {
                const float angle = math::PI * (0.25f + 0.5f * static_cast<float>(i));
                p.line(around(angle, from), around(angle, from + length), mark.kill ? 5.f : 4.f, shade(0.4f * a));
                p.line(around(angle, from), around(angle, from + length), mark.kill ? 3.f : 2.f, mark.kill ? red(a) : white(a));
            }
        }

        for (const auto& h : harms) {
            if (h.left <= 0.f) continue;
            // bearing and yaw both turn left for more; the screen turns right
            const float middle = wrapPi(yaw - h.bearing) - math::PI / 2;
            p.arc(c, 92.f, 9.f, middle - 0.36f, middle + 0.36f, red(0.85f * std::min(1.f, h.left * 1.6f)));
        }

        const float ring = 0.42f * std::min(r.w, r.h);
        for (const auto& t : threats) {
            const float s = t.urgent ? 13.f : 9.f;
            p.triangle(around(t.angle, ring + s), around(t.angle + s / ring, ring - s * 0.5f), around(t.angle - s / ring, ring - s * 0.5f),
                       t.urgent ? red(0.95f) : ui::Rgba::hex(kHudAmber, 0.75f));
        }

        const float a = std::clamp(std::max(hurt * 0.34f, (40.f - health) / 40.f * 0.4f), 0.f, 0.4f);
        if (a > 0.01f) {
            const float w = r.w * 0.11f, h = r.h * 0.14f;
            const auto edge = [&](const ui::Rect& box, float angle) {
                ui::BoxPaint b;
                b.fill = red(a);
                b.fill2 = red(0.f);
                b.angle = angle;
                p.box(box, b);
            };
            edge({r.x, r.y, w, r.h}, math::PI / 2);
            edge({r.right() - w, r.y, w, r.h}, -math::PI / 2);
            edge({r.x, r.y, r.w, h}, math::PI);
            edge({r.x, r.bottom() - h, r.w, h}, 0.f);
        }
    }

private:
    size_t nextHarm_ = 0;

    // Black with a hole in it whose edge is soft, as of a tube that is out of
    // focus.
    static constexpr float kTubeEdge = 1.06f;// half its side, in radii of the hole
    std::shared_ptr<Texture> tube_ = [] {
        const int N = 512;
        std::vector<unsigned char> px(static_cast<size_t>(N) * N * 4, 0);
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f) / (N * 0.5f) - 1.f, dy = (static_cast<float>(y) + 0.5f) / (N * 0.5f) - 1.f;
                const float d = std::sqrt(dx * dx + dy * dy) * kTubeEdge;
                const float shade = std::clamp((d - 0.80f) / 0.19f, 0.f, 1.f);
                px[(static_cast<size_t>(y) * N + x) * 4 + 3] = static_cast<unsigned char>(255.f * std::min(1.f, 0.82f * shade * shade + (d > 0.985f ? 1.f : 0.f)));
            }
        }
        auto t = DataTexture::create(ImageData{std::move(px)}, static_cast<unsigned int>(N), static_cast<unsigned int>(N));
        t->magFilter = Filter::Linear;
        t->minFilter = Filter::Linear;
        return t;
    }();

    void paintScope(ui::Painter& p, const ui::Rect& r, const Vector2& middle) const {
        const float radius = 0.44f * r.h;
        const Vector2 c(middle.x, middle.y + sway);
        const auto black = [](float a) { return ui::Rgba(0.f, 0.f, 0.f, a); };
        // the tube, and the dark on both sides of it
        const ui::Rect tube{c.x - radius * kTubeEdge, c.y - radius * kTubeEdge, 2.f * radius * kTubeEdge, 2.f * radius * kTubeEdge};
        p.image(tube, tube_);
        p.fill({r.x, r.y, tube.x - r.x + 1.f, r.h}, black(1.f));
        p.fill({tube.right() - 1.f, r.y, r.right() - tube.right() + 1.f, r.h}, black(1.f));
        p.fill({r.x, r.y - 40.f, r.w, tube.y - r.y + 41.f}, black(1.f));
        p.fill({r.x, tube.bottom() - 1.f, r.w, r.bottom() - tube.bottom() + 41.f}, black(1.f));
        const float in = radius * 0.955f;
        const auto ink = black(0.85f);
        p.line({c.x - in, c.y}, {c.x - radius * 0.42f, c.y}, 4.f, ink);
        p.line({c.x + radius * 0.42f, c.y}, {c.x + in, c.y}, 4.f, ink);
        p.line({c.x, c.y + radius * 0.42f}, {c.x, c.y + in}, 4.f, ink);
        p.line({c.x - radius * 0.42f, c.y}, {c.x - radius * 0.05f, c.y}, 1.2f, ink);
        p.line({c.x + radius * 0.05f, c.y}, {c.x + radius * 0.42f, c.y}, 1.2f, ink);
        p.line({c.x, c.y + radius * 0.05f}, {c.x, c.y + radius * 0.42f}, 1.2f, ink);
        for (int i = 1; i <= 4; ++i) {
            const float at = radius * 0.1f * static_cast<float>(i);
            const float half = i % 2 ? 4.f : 7.f;
            p.line({c.x - at, c.y - half}, {c.x - at, c.y + half}, 1.2f, ink);
            p.line({c.x + at, c.y - half}, {c.x + at, c.y + half}, 1.2f, ink);
            p.line({c.x - half, c.y + at}, {c.x + half, c.y + at}, 1.2f, ink);
        }
        // a lit chevron, its tip where the round goes
        const auto lit = ui::Rgba::hex(0xff3b30);
        p.line(c, {c.x - 7.f, c.y + 9.f}, 2.6f, lit);
        p.line(c, {c.x + 7.f, c.y + 9.f}, 2.6f, lit);
    }
};

// The magazine, a stroke for every round in it.
class Magazine: public ui::Element {

public:
    float filled = 0.f;// rounds; between whole ones while it is being changed
    bool low = false;

    Magazine(): Element("div") {}
    ui::Size measure(float) override { return {kMagSize * 6.f, 16.f}; }
    void paint(ui::Painter& p, const ui::Rect& r) override {
        for (int i = 0; i < kMagSize; ++i) {
            const bool there = static_cast<float>(i) < filled;
            const auto color = !there ? ui::Rgba(0.04f, 0.08f, 0.13f, 0.5f)
                               : low  ? ui::Rgba::hex(kHudWarn)
                                      : ui::Rgba(1.f, 1.f, 1.f, 0.95f);
            p.fill({r.right() - 6.f * static_cast<float>(i) - 3.5f, r.y, 3.5f, r.h}, color, 1.f);
        }
    }
};

class Hud {

public:
    Sight* sight;
    std::function<void()> onRestart;

    explicit Hud(Canvas& canvas): ui_(canvas) {
        ui_.addStyleSheet(kHudStyle);

        sight = &ui_.add<Sight>();

        health_ = &ui_.add<ui::Element>();
        health_->addClass("health card");
        healthNumber_ = &text(*health_, "number", "100");
        auto& track = health_->add<ui::Element>();
        track.addClass("track");
        lost_ = &track.add<ui::Element>();
        lost_->addClass("lost");
        left_ = &track.add<ui::Element>();
        left_->addClass("left");

        ammo_ = &ui_.add<ui::Element>();
        ammo_->addClass("ammo card");
        ammoNote_ = &text(*ammo_, "note", "");
        ammoNumber_ = &text(*ammo_, "number", "");
        magazine_ = &ammo_->add<Magazine>();

        auto& score = ui_.add<ui::Element>();
        score.addClass("score card");
        score_ = &text(score, "number", "0");
        best_ = &text(score, "small", "");
        auto& wave = ui_.add<ui::Element>();
        wave.addClass("wave card");
        wave_ = &text(wave, "number", "");
        drones_ = &text(wave, "small", "");

        banner_ = &ui_.add<ui::Element>();
        banner_->addClass("banner");
        bannerBig_ = &text(*banner_, "big", "");
        bannerWhat_ = &text(*banner_, "what", "");

        told_ = &ui_.add<ui::Element>();
        told_->addClass("told");
        toldPoints_ = &text(*told_, "points", "");
        toldWhy_ = &text(*told_, "why", "");

        keys_ = &ui_.add<ui::Element>();
        keys_->addClass("keys card on");
        keys_->add<ui::Label>("WASD move    Shift run    Space jump    Left button fire    Right button scope    R reload");

        end_ = &ui_.add<ui::Element>();
        end_->addClass("end");
        auto& box = end_->add<ui::Element>();
        box.addClass("box");
        endTitle_ = &text(box, "title", "");
        endLine_ = &text(box, "line", "");
        endMore_ = &text(box, "line", "");
        auto& again = box.add<ui::Button>("Play again (Enter)");
        again.addClass("primary");
        again.onClick([this] {
            if (onRestart) onRestart();
        });
        end_->setVisible(false);
    }

    void banner(const std::string& big, const std::string& what, float seconds) {
        bannerBig_->setText(big);
        bannerWhat_->setText(what);
        bannerTime_ = seconds;
    }
    void tell(int points, const std::string& why) {
        toldPoints_->setText("+" + std::to_string(points));
        toldWhy_->setText(why);
        toldTime_ = 1.1f;
    }
    void showEnd(bool on, const std::string& title = {}, const std::string& line = {}, const std::string& more = {}) {
        end_->setVisible(on);
        endTitle_->setText(title);
        endLine_->setText(line);
        endMore_->setText(more);
    }

    struct Numbers {
        int health, ammo, score, best, wave, drones;
        float reload;// 0 to 1 while it is under way, below 0 otherwise
    };
    void render(Renderer& renderer, const Numbers& n, float dt) {
        put(healthNumber_, std::to_string(n.health));
        health_->setClass("low", n.health <= 35);
        shown_ = std::max(static_cast<float>(n.health), shown_ - dt * 45.f);
        width(left_, static_cast<float>(n.health), leftWas_);
        width(lost_, shown_, lostWas_);

        const bool reloading = n.reload >= 0.f;
        const bool low = !reloading && n.ammo <= kLowAmmo;
        put(ammoNumber_, std::to_string(n.ammo));
        put(ammoNote_, reloading ? "Reloading" : n.ammo == 0 ? "Empty, press R" : low ? "Low" : "AK-12");
        ammo_->setClass("low", low);
        const float filled = reloading ? std::floor(n.reload * kMagSize) : static_cast<float>(n.ammo);
        if (filled != magazine_->filled || low != magazine_->low) {
            magazine_->filled = filled;
            magazine_->low = low;
            magazine_->markForPaint();
        }

        put(score_, std::to_string(n.score));
        put(best_, n.best > 0 ? "Best " + std::to_string(n.best) : "Points");
        put(wave_, "Wave " + std::to_string(std::max(1, n.wave)));
        put(drones_, n.drones == 1 ? "1 drone left" : n.drones > 0 ? std::to_string(n.drones) + " drones left" : "");

        bannerTime_ -= dt;
        banner_->setClass("on", bannerTime_ > 0.f);
        toldTime_ -= dt;
        told_->setClass("on", toldTime_ > 0.f);
        keysTime_ -= dt;
        keys_->setClass("on", keysTime_ > 0.f);
        sight->advance(dt);
        ui_.render(renderer, dt);
    }

private:
    ui::Document ui_;
    ui::Element *health_, *healthNumber_, *lost_, *left_;
    ui::Element *ammo_, *ammoNumber_, *ammoNote_;
    Magazine* magazine_;
    ui::Element *score_, *best_, *wave_, *drones_;
    ui::Element *banner_, *bannerBig_, *bannerWhat_;
    ui::Element *told_, *toldPoints_, *toldWhy_;
    ui::Element *keys_, *end_, *endTitle_, *endLine_, *endMore_;
    float shown_ = 100.f, leftWas_ = -1.f, lostWas_ = -1.f;
    float bannerTime_ = 0.f, toldTime_ = 0.f, keysTime_ = 12.f;

    static ui::Element& text(ui::Element& in, const char* name, const std::string& s) {
        auto& e = in.add<ui::Label>(s);
        e.addClass(name);
        return e;
    }
    static void put(ui::Element* e, const std::string& s) {
        if (e->text() != s) e->setText(s);
    }
    static void width(ui::Element* e, float percent, float& was) {
        percent = std::round(std::clamp(percent, 0.f, 100.f) * 2.f) / 2.f;
        if (percent == was) return;
        was = percent;
        e->setStyle("width", std::to_string(percent) + "%");
    }
};
