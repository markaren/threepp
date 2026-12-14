// ============================================================================
//  FPS demo — command line, waves, and the drones' bolts
//  Included inside namespace {} in main.cpp — not a standalone header.
//  Requires: fps_constants.hpp, fps_fx.hpp, fps_drones.hpp
// ============================================================================

// fps_demo [--api gl|vulkan] [--timing] [--wave n] [--seed n]
//          [--shot name.png [--size 1280x800] [--frames n] [--every n [--from n]] [--bot] [--fire] [--aim] [--look yaw pitch]]
//
// --shot plays without a window, at 60 frames a second of game time whatever it
// takes, and writes the last frame to aaa_caps/, or with --every all the n-th
// ones, from a frame on. --bot has the game play itself, --timing prints what each frame took.
struct Options {
    std::optional<GraphicsAPI> api;
    std::string shot;
    WindowSize size{1280, 800};
    int frames = 180, every = 0, from = 0, wave = 1;
    bool timing = false, bot = false, fire = false, aim = false;
    std::optional<float> yaw, pitch;
    std::optional<std::uint32_t> seed;

    Options(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
            const auto number = [&] { return std::strtof(next().c_str(), nullptr); };
            if (a == "--shot") shot = next();
            else if (a == "--size") {
                const auto v = next();
                const auto x = v.find('x');
                if (x != std::string::npos) size = {std::stoi(v.substr(0, x)), std::stoi(v.substr(x + 1))};
            } else if (a == "--frames") frames = static_cast<int>(number());
            else if (a == "--every") every = static_cast<int>(number());
            else if (a == "--from") from = static_cast<int>(number());
            else if (a == "--wave") wave = std::max(1, static_cast<int>(number()));
            else if (a == "--seed") seed = static_cast<std::uint32_t>(number());
            else if (a == "--timing") timing = true;
            else if (a == "--bot") bot = true;
            else if (a == "--fire") fire = true;
            else if (a == "--aim") aim = true;
            else if (a == "--look") {
                yaw = number();
                pitch = number();
            } else if (a == "--api") {
                const auto v = next();
                if (v == "gl") api = GraphicsAPI::OpenGL;
                else if (v == "vulkan" || v == "vk") api = GraphicsAPI::Vulkan;
            }
        }
    }
    [[nodiscard]] bool capturing() const { return !shot.empty(); }
};

// Which drones come, and when.
struct Waves {
    int number = 0;
    std::vector<bool> coming;// those still to be launched: true for a diver
    float timer = 0.f;
    bool resting = true;

    void reset(int first) {
        number = first - 1;
        coming.clear();
        resting = true;
        timer = 2.2f;
    }
    void begin() {
        ++number;
        resting = false;
        timer = 0.f;
        const int gunners = std::min(1 + number, 12);
        const int divers = std::min(number - 1, 10);
        coming.assign(static_cast<size_t>(gunners), false);
        for (int i = 0; i < divers; ++i) {
            const auto at = static_cast<std::ptrdiff_t>(frand(0.f, static_cast<float>(coming.size()) - 0.01f));
            coming.insert(coming.begin() + at, true);// they leave from the back: a gunner leads
        }
    }
    [[nodiscard]] std::string what() const {
        const auto divers = std::count(coming.begin(), coming.end(), true);
        const auto gunners = static_cast<std::ptrdiff_t>(coming.size()) - divers;
        std::string s = std::to_string(gunners) + " gunners";
        if (divers) s += ", " + std::to_string(divers) + (divers == 1 ? " diver" : " divers");
        return s;
    }
};

// The bolts of the drones. Unlike the player's rounds they take their time, so
// they can be seen coming.
struct Bolts {
    struct Bolt {
        Vector3 pos, dir;
        float left = 0.f;// m
    };
    Instances instances;
    std::vector<Bolt> bolts;

    Bolts(Scene& scene, size_t n)
        : instances(scene, CapsuleGeometry::create(0.5f, 6.f, 8, 18), glowing(Color(1.f, 0.035f, 0.006f), 3.2f), n, false), bolts(n) {}

    void add(const Vector3& from, const Vector3& dir) { bolts[instances.take()] = {from, dir, 70.f}; }

    // `meets` is asked about every step of every bolt, and says whether it ends there.
    void update(float dt, const Vector3& eye, const std::function<bool(const Vector3& from, const Vector3& dir, float length)>& meets) {
        for (size_t i = 0; i < bolts.size(); ++i) {
            auto& b = bolts[i];
            if (b.left <= 0.f) continue;
            const float step = kBoltSpeed * dt;
            if (meets(b.pos, b.dir, step)) b.left = 0.f;
            b.pos += b.dir * step;
            b.left -= step;
            if (b.left <= 0.f) {
                instances.park(i);
                continue;
            }
            Quaternion q;
            q.setFromUnitVectors(Vector3(0, 1, 0), b.dir);
            Matrix4 m;
            // thinner as it goes past the eye, where it would fill the screen
            const float along = std::clamp((eye - b.pos).dot(b.dir), -0.4f, 0.4f);
            const float thick = 0.042f * std::clamp((b.pos + b.dir * along - eye).length() * 0.45f, 0.12f, 1.f);
            m.compose(b.pos, q, Vector3(thick, 0.12f, thick));
            instances.set(i, m);
        }
        instances.upload();
    }
    void clear() {
        for (size_t i = 0; i < bolts.size(); ++i) {
            bolts[i].left = 0.f;
            instances.park(i);
        }
    }
};
