// A pelican rides a bicycle round an island, and everything in the picture is made here in code: the steel roadster with
// its running chain, the bird in its feathers, the catch in the basket, the road, the rocks, the grass, the light of the
// sky. Nothing is loaded.
//
// The bird pedals up the hill on the north side, lets go of the bars at the top and runs down with its wings out. Its
// pouch and the mackerel in the basket are soft bodies (SoftMesh), solved on the GPU as the machine shakes them; the
// feathers of the wings are a rig of their own (Wings.hpp); the sea is threepp's Ocean and finds the shore by itself.
//
//   Left alone, the camera cuts from shot to shot. Drag to look round yourself, 1 .. 9: fixed views, C: the camera again.
//   Space or P: pause.
//
//   PelicanBike [--gl]                  Vulkan where there is a device for it, OpenGL otherwise or when asked
//   PelicanBike --shot out.png [--view name] [--eye a,u,r] [--look a,u,r] [--fov deg] [--at metres] [--time s] [--size WxH]
//                              [--freewheel 0..1] [--exposure E] [--pathtrace SPP] [--bench N]
//                              several views (--view side,wing,basket) make out_0.png, out_1.png .., --then N frames apart
//   PelicanBike --film out.mp4 [--fps F] [--seconds S]                 the ride over the top, cut as a film (ffmpeg on the PATH;
//                                                                      a folder instead of a file: numbered frames)

#include "threepp/threepp.hpp"

#include "threepp/extras/fauna/Flock.hpp"
#include "threepp/extras/terrain/MountainBackdrop.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/postprocessing/EffectComposer.hpp"
#include "threepp/postprocessing/GTAOPass.hpp"
#include "threepp/postprocessing/OutputPass.hpp"
#include "threepp/postprocessing/RenderPass.hpp"
#include "threepp/renderers/VulkanRenderer.hpp"
#include "threepp/ui/ui.hpp"

#include "Air.hpp"
#include "Cover.hpp"
#include "Director.hpp"
#include "Fish.hpp"
#include "Pelican.hpp"
#include "Ride.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

using namespace threepp;

namespace {

    const std::array<const char*, 9> viewKeys{"hero", "side", "front", "face", "wing", "legs", "basket", "behind", "wide"};

    struct Stopwatch {
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        double lap() {
            const auto t = std::chrono::steady_clock::now();
            const double s = std::chrono::duration<double>(t - t0).count();
            t0 = t;
            return s;
        }
    };

    struct Options {
        std::string shot, film, view = "hero";
        bool gl = false, freeEye = false, freeLook = false;
        Vector3 eye, look;
        float fov = 0, at = 190.f, time = 1.2f, freewheel = -1.f, exposure = 0.f, seconds = 0.f, fps = 60.f;
        int width = 1600, height = 1000, samples = 0, bench = 0, then = 40;

        Options(int argc, char** argv) {
            for (int i = 1; i < argc; ++i) {
                const std::string a = argv[i];
                const auto more = [&] { return i + 1 < argc; };
                if (a == "--gl") gl = true;
                else if (a == "--shot" && more()) shot = argv[++i];
                else if (a == "--film" && more()) film = argv[++i];
                else if (a == "--view" && more()) view = argv[++i];
                else if (a == "--eye" && more()) freeEye = std::sscanf(argv[++i], "%f,%f,%f", &eye.x, &eye.y, &eye.z) == 3;
                else if (a == "--look" && more()) freeLook = std::sscanf(argv[++i], "%f,%f,%f", &look.x, &look.y, &look.z) == 3;
                else if (a == "--fov" && more()) fov = std::stof(argv[++i]);
                else if (a == "--at" && more()) at = std::stof(argv[++i]);
                else if (a == "--time" && more()) time = std::stof(argv[++i]);
                else if (a == "--freewheel" && more()) freewheel = std::stof(argv[++i]);
                else if (a == "--exposure" && more()) exposure = std::stof(argv[++i]);
                else if (a == "--seconds" && more()) seconds = std::stof(argv[++i]);
                else if (a == "--fps" && more()) fps = std::stof(argv[++i]);
                else if (a == "--size" && more()) std::sscanf(argv[++i], "%dx%d", &width, &height);
                else if (a == "--then" && more()) then = std::max(1, std::atoi(argv[++i]));
                else if (a == "--bench" && more()) bench = std::max(1, std::atoi(argv[++i]));
                else if (a == "--pathtrace" && more()) samples = std::max(1, std::atoi(argv[++i]));
            }
        }
        [[nodiscard]] bool headless() const { return !shot.empty() || !film.empty(); }
    };

    // the film, frame by frame down a pipe to ffmpeg
    struct Video {
        std::FILE* pipe = nullptr;
        bool open(const std::string& to, int w, int h, float fps, bool bottomUp) {
            const std::string size = std::to_string(w) + "x" + std::to_string(h);
            const std::string run = "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s " + size + " -r " + std::to_string(fps) + " -i - " + (bottomUp ? "-vf vflip " : "") +
                                    "-c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -movflags +faststart \"" + to + "\"";
#ifdef _WIN32
            pipe = _popen(run.c_str(), "wb");
#else
            pipe = popen(run.c_str(), "w");
#endif
            return pipe != nullptr;
        }
        [[nodiscard]] bool add(const std::vector<unsigned char>& rgb) const { return std::fwrite(rgb.data(), 1, rgb.size(), pipe) == rgb.size(); }
        // whether ffmpeg was content
        bool close() {
            if (!pipe) return true;
#ifdef _WIN32
            const int code = _pclose(pipe);
#else
            const int code = pclose(pipe);
#endif
            pipe = nullptr;
            return code == 0;
        }
    };

    // the weather: a light evening breeze off the sea, the sun ten degrees up
    constexpr float windSpeed = 5.0f, windTo = -0.45f;
    const Vector3 toSun = Vector3(0.50f, 0.19f, 0.84f).normalize();

}// namespace

int main(int argc, char** argv) {

    const Options opt(argc, argv);
    Stopwatch watch;

    Canvas canvas(Canvas::Parameters().title("A pelican on a bicycle").size(opt.width, opt.height).antialiasing(4).vsync(false).headless(opt.headless()));
    std::unique_ptr<Renderer> owner;
    VulkanRenderer* vk = nullptr;
    GLRenderer* gl = nullptr;
#ifdef THREEPP_WITH_VULKAN
    if (!opt.gl) {
        try {
            auto r = std::make_unique<VulkanRenderer>(canvas);
            vk = r.get();
            owner = std::move(r);
        } catch (const std::exception& e) {
            std::cerr << "no Vulkan here (" << e.what() << "): running on OpenGL" << std::endl;
        }
    }
#endif
    if (!vk) {
        auto r = std::make_unique<GLRenderer>(canvas);
        r->shadowMap().enabled = true;
        r->shadowMap().type = ShadowMap::PFC;
        gl = r.get();
        owner = std::move(r);
    }
    Renderer& renderer = *owner;
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.toneMappingExposure = opt.exposure > 0 ? opt.exposure : 0.80f;

    // ---- light ---------------------------------------------------------------------------------------------------------
    auto scene = Scene::create();
    const auto day = pb::daylight(toSun, 1.7f, 7.5f, gl ? 0.8f : 0.35f);
    scene->background = std::shared_ptr<Texture>(day.sky);
    scene->environment = std::shared_ptr<Texture>(day.sky);
    auto sun = DirectionalLight::create(Color(day.sun.r, day.sun.g, day.sun.b), day.intensity);
    sun->castShadow = true;
    sun->shadow->mapSize.set(4096, 4096);
    sun->shadow->bias = -0.0002f;
    sun->shadow->normalBias = 0.012f;
    if (auto* c = sun->shadow->camera->as<OrthographicCamera>()) {
        c->left = c->bottom = -9.f;
        c->right = c->top = 9.f;
        c->nearPlane = 1.f;
        c->farPlane = 120.f;
        c->updateProjectionMatrix();
    }
    auto sunTarget = Object3D::create();
    scene->add(sunTarget);
    sun->setTarget(*sunTarget);
    scene->add(sun);
    std::cout << "sky " << watch.lap() << " s" << std::endl;

    // ---- the island, the sea, the far shore ------------------------------------------------------------------------------
    const pb::Island island;
    scene->add(island.land(vk != nullptr));
    auto asphalt = pb::asphaltTexture(5).material(1.f);
    scene->add(pb::roadMesh(island.road, asphalt));
    scene->add(pb::stones(island));
    std::cout << "island " << watch.lap() << " s, a road of " << island.road.length << " m" << std::endl;
    const pb::Cover cover(island);
    scene->add(cover.root);
    std::cout << "grass " << watch.lap() << " s, " << cover.patches << " m2 of it, " << cover.plants << " plants" << std::endl;
    {
        auto floor = Mesh::create(PlaneGeometry::create(6000.f, 6000.f), pb::standard(pb::lin(28, 44, 40), 1.f));
        floor->rotation.x = -pb::PI / 2.f;
        floor->position.y = -14.5f;
        scene->add(floor);
    }
    Ocean::Options water;
    water.horizon = true;
    water.size = 1000.f;
    water.windSpeed = windSpeed;
    water.windTheta = windTo;
    water.fetch = 20'000.f;
    auto ocean = Ocean::create(water);
    ocean->params.swellHeight = 0.55f;
    ocean->params.swellPeriod = 9.f;
    ocean->params.swellTheta = windTo - 0.35f;
    if (auto m = std::dynamic_pointer_cast<MeshPhysicalMaterial>(ocean->material())) {
        m->attenuationColor = Color(0.16f, 0.50f, 0.47f);// cold, clear, a little green
        m->attenuationDistance = 4.2f;
        m->thickness = 7.f;
    }
    scene->add(ocean);
    {
        terrain::MountainBackdropOptions r;
        r.ground = [](float, float) { return -30.f; };
        r.sunDirection = toSun;
        r.hazeColor = Color(day.horizon[0].r, day.horizon[0].g, day.horizon[0].b);
        r.hazeSunColor = Color(day.horizon[1].r, day.horizon[1].g, day.horizon[1].b);
        r.hazeDistance = 5200.f;
        r.innerRadius = 3600.f;
        r.fullRadius = 8200.f;
        r.outerRadius = 15000.f;
        r.height = 600.f;
        r.seed = 23;
        r.featureScale = 1500.f;
        r.crestHeight = 330.f;
        r.snowSlope = 0.05f;
        r.snowColor = Color(0.105f, 0.112f, 0.082f);// summer: what lies on the gentle ground up there is heath
        r.rockColor = Color(0.040f, 0.043f, 0.046f);
        r.rockBandColor = Color(0.085f, 0.082f, 0.078f);
        r.shading = vk ? terrain::MountainBackdropOptions::Shading::Textured : terrain::MountainBackdropOptions::Shading::PerPixel;
        scene->add(terrain::MountainBackdrop::create(r));
    }
    std::vector<std::shared_ptr<Flock>> gulls;
    for (const auto& [x, y, z, roam] : {std::array<float, 4>{-30, 13, 74, 30}, {40, 16, 66, 32}, {10, 22, 8, 34}, {-96, 12, -30, 28}, {84, 21, -30, 30}, {-50, 15, 60, 26}}) {
        Flock::Params p;
        p.seed = 300u + 7u * static_cast<unsigned>(gulls.size());
        p.birdCount = 2;
        p.home.set(x, y, z);
        p.roamRadius = roam;
        p.cruiseAltitude = y;
        p.perching = false;
        p.cruiseSpeed = 10.5f;
        p.maxSpeed = 19.f;
        p.massKg = 0.95f;
        p.shape.bodyLength = 0.58f;
        p.shape.bodyRadius = 0.075f;
        p.shape.wingSpan = 1.42f;
        p.shape.tailFork = 0.15f;
        p.plumage.back = Color(0.48f, 0.52f, 0.57f);
        p.plumage.belly = Color(0.88f, 0.88f, 0.86f);
        p.plumage.cap = Color(0.80f, 0.78f, 0.72f);
        p.plumage.leg = Color(0.85f, 0.62f, 0.22f);
        p.plumage.wingtipDark = 0.22f;
        gulls.push_back(Flock::create(p));
        scene->add(gulls.back());
    }
    std::cout << "sea, mountains and gulls " << watch.lap() << " s" << std::endl;

    // ---- the machine and its rider ---------------------------------------------------------------------------------------
    pb::Bicycle bike;
    scene->add(bike.root);
    pb::Ride ride(island.road);
    ride.s = opt.at;
    if (opt.freewheel > 0.5f) ride.rolling = true, ride.freewheel = opt.freewheel, ride.v = 7.5f;
    bike.pose(0.f, 0.f, 0.f);
    bike.root->updateMatrixWorld(true);
    pb::Pelican bird;
    bird.mount(bike, Vector3(0.2f, 0.800f, 0.f), 0.14f, 1.1f);
    bike.root->add(bird.root);
    scene->add(bird.pouch);
    pb::Catch fish(vk != nullptr);
    scene->add(fish.fish);
    bike.basket->add(fish.ice);
    std::cout << "bicycle and bird " << watch.lap() << " s" << std::endl;

    // ---- the lens -----------------------------------------------------------------------------------------------------------
    auto camera = PerspectiveCamera::create(36.f, float(opt.width) / float(opt.height), 0.08f, 22000.f);
    std::unique_ptr<EffectComposer> composer;
    if (gl) {
        EffectComposer::Options o;
        o.samples = 4;
        composer = std::make_unique<EffectComposer>(*gl, o);
        composer->addPass(std::make_shared<RenderPass>(*scene, *camera));
        GTAOParameters ao;
        ao.radius = 0.35f;
        ao.screenSpaceRadius = false;
        PoissonDenoiseParameters pd;
        pd.radius = 4.f;
        auto gtao = std::make_shared<GTAOPass>(*scene, *camera, opt.width, opt.height, ao, pd);
        gtao->blendIntensity = 0.8f;
        composer->addPass(gtao);
        composer->addPass(std::make_shared<OutputPass>());
    }
#ifdef THREEPP_WITH_VULKAN
    if (vk) {
        if (opt.headless() && opt.bench == 0) vk->setRenderScale(1.f);// a picture at full resolution; the clock on what one rides with
        vk->setSunAngularRadius(0.27f);
        vk->setProbeCascades(3);
        VulkanRenderer::CloudSettings clouds;
        clouds.coverage = 0.38f;
        clouds.density = 0.9f;
        clouds.bottomY = 900.f;
        clouds.topY = 2100.f;
        clouds.wind.set(7.f * std::cos(windTo), 0.f, 7.f * std::sin(windTo));
        vk->setClouds(clouds);
        VulkanRenderer::HeightFogSettings air;
        air.density = 0.00034f;
        air.baseY = 0.f;
        air.falloff = 220.f;
        air.noiseAmount = 0.f;
        vk->setHeightFog(air);
        vk->setFogWaterSurfaceY(0.f);
        vk->setBloomIntensity(0.08f);
        vk->setBloomThreshold(1.1f);
        vk->setBloomClamp(20.f);
        VulkanRenderer::ColorGrade grade;
        grade.contrast = 1.04f;
        grade.saturation = 1.03f;
        vk->setColorGrade(grade);
        vk->setDepthOfField(true);
    }
#endif
    // focus on the bird, and enough of the ground round it: the aperture opens as the camera backs off
    const auto focus = [&](float distance) {
#ifdef THREEPP_WITH_VULKAN
        if (!vk) return;
        vk->setFocusDistance(distance);
        vk->setCameraExposure(distance < 2.2f ? 5.6f : 2.8f, 1.f / 125.f, 100.f);
#endif
        (void) distance;
    };

    pb::Director director(island);
    OrbitControls controls(*camera, canvas);
    controls.minDistance = 0.4f;
    controls.maxDistance = 60.f;
    // several views in one go, "side,face,legs": a picture of each, `then` frames apart
    std::vector<std::string> pictures;
    for (std::stringstream list(opt.view); list.good();) std::getline(list, pictures.emplace_back(), ',');
    std::size_t picture = 0;
    const auto viewOf = [&](const std::string& name) {
        const auto known = pb::views().find(name);
        pb::View v = known != pb::views().end() ? known->second : pb::views().at("hero");
        if (opt.freeEye) v.eye = opt.eye;
        if (opt.freeLook) v.target = opt.look;
        if (opt.fov > 0) v.fov = opt.fov;
        return v;
    };
    pb::View fixed = viewOf(pictures.front());
    director.on = opt.shot.empty();

    // riding along under the hand: the camera keeps its place in the bicycle's frame, and its aim
    Matrix4 frameWas = director.frame(ride.s);
    const auto carry = [&] {
        const Matrix4 now = director.frame(ride.s), back = Matrix4(frameWas).invert();
        camera->position.applyMatrix4(back).applyMatrix4(now);
        controls.target.applyMatrix4(back).applyMatrix4(now);
        frameWas = now;
        controls.update();
    };

    bool paused = false;
    std::unique_ptr<ui::Document> ui;
    if (!opt.headless()) {
        ui = std::make_unique<ui::Document>(canvas);
        auto& panel = ui->add<ui::Panel>("A pelican on a bicycle");
        panel.setStyle("left: 10px; top: 10px; width: 300px");
        panel.slider("effort", ride.effort, 0.3f, 2.f, 0.05f);
        panel.body().add<ui::Label>([&] {
            char text[96];
            std::snprintf(text, sizeof text, "%.0f km/h, %s", ride.v * 3.6f, ride.rolling ? "hands off" : (std::to_string(int(ride.cadence())) + " rpm").c_str());
            return std::string(text);
        });
        panel.checkbox("camera cuts by itself (C)", director.on);
        panel.checkbox("pause (space)", paused);
        panel.label("drag: look round   1-9: views");
    }
    canvas.onKeyPressed([&](KeyEvent e) {
        if (e.key == Key::SPACE || e.key == Key::P) paused = !paused;
        else if (e.key == Key::C) director.on = !director.on, director.t = 0.f;
        else if (e.key >= Key::NUM_1 && e.key <= Key::NUM_9) {
            director.on = false;
            frameWas = director.frame(ride.s);
            focus(director.take(*camera, pb::views().at(viewKeys[static_cast<std::size_t>(int(e.key) - int(Key::NUM_1))]), ride.s, &controls.target));
        }
    });
    canvas.onMouseDown([&](int, const Vector2&) {
        if (ui && ui->wantsPointer()) return;
        director.on = false;
    });
    canvas.onWindowResize([&](WindowSize size) {
        camera->aspect = size.aspect();
        camera->updateProjectionMatrix();
        renderer.setSize(size);
        if (composer) composer->setSize(size.width(), size.height());
    });

    const auto advance = [&](float dt) {
        ride.step(dt);
        if (opt.freewheel >= 0.f && !opt.shot.empty()) ride.freewheel = opt.freewheel;
        ride.place(bike);
        bird.pose(bike, ride, dt);
        fish.step(*bike.basket, Vector3(1, 0, 0).transformDirection(*bike.root->matrixWorld) * ride.v, dt);
        for (auto& g : gulls) g->update(dt);
        scene->wind = SceneWind{Vector2(std::cos(windTo), std::sin(windTo)), std::min(windSpeed / 12.f, 1.f), ride.time};
    };
    const auto draw = [&](float dt) {
        const Vector3 at = bike.root->position.clone();
        sunTarget->position.copy(at);
        sun->position.copy(toSun).multiplyScalar(60.f).add(at);
        cover.update(camera->position);
        if (composer) composer->render(dt);
        else renderer.render(*scene, *camera);
    };
    renderer.setSimTime(0.0);

    Video video;
    if (!opt.film.empty()) {
        director.filming = true;
        if (opt.film.size() > 4 && opt.film.substr(opt.film.size() - 4) == ".mp4" && !video.open(opt.film, opt.width, opt.height, opt.fps, !vk)) {
            std::cerr << "ffmpeg could not be started" << std::endl;
            return 1;
        }
    }

    std::cout << "ready" << std::endl;
    Clock clock;
    int frame = 0, settle = opt.film.empty() ? 0 : 12;
    int warm = opt.shot.empty() ? 0 : std::max(1, int(std::lround(opt.time * 60.f)));
    double benchFrom = 0.0;
    Stopwatch total;
    canvas.animate([&] {
        const float dt = !opt.film.empty() ? 1.f / opt.fps : opt.headless() ? 1.f / 60.f : std::min(clock.getDelta(), 0.05f);
        const bool still = settle > 0;// a film's cut: the world waits while the new view's lighting gathers
        if (!paused && !still) advance(dt);
        renderer.setSimTime(ride.time);

        if (!opt.shot.empty()) focus(director.take(*camera, fixed, ride.s, &controls.target));
        else if (director.on) {
            if (still) --settle;
            else if (!paused && director.step(dt, ride.freewheel > 0.5f)) {
                if (director.filming) settle = 12;
#ifdef THREEPP_WITH_VULKAN
                if (vk) vk->resetTemporalHistory();// a cut: nothing of the last view belongs in this one
#endif
            }
            focus(director.take(*camera, director.now(), ride.s, &controls.target));
            frameWas = director.frame(ride.s);
        } else {
            carry();
            focus(camera->position.distanceTo(controls.target));
        }
        draw(dt);
        if (ui) ui->render(renderer);
        if (settle > 0) return;
        ++frame;

        if (!opt.film.empty()) {
            const float seconds = opt.seconds > 0.f ? opt.seconds : director.filmSeconds();
            if (video.pipe) {
                if (!video.add(renderer.readRGBPixels())) {
                    std::cerr << "ffmpeg stopped taking frames" << std::endl;
                    video.close();
                    std::exit(1);
                }
            } else {
                char name[32];
                std::snprintf(name, sizeof name, "/f_%05d.png", frame - 1);
                renderer.writeFramebuffer(opt.film + name);
            }
            if (frame >= int(seconds * opt.fps)) std::exit(video.close() ? 0 : 1);
        }
        if (opt.shot.empty() || frame < warm) return;
        if (opt.bench > 0) {
            if (frame == warm) benchFrom = (total.lap(), 0.0);
            if (frame < warm + opt.bench) return;
            std::cout << "bench " << opt.bench << " frames: " << 1000.0 * (total.lap() + benchFrom) / opt.bench << " ms a frame" << std::endl;
        }
#ifdef THREEPP_WITH_VULKAN
        if (vk && opt.samples > 0) {
            VulkanRenderer::PathTraceParams params;
            params.samplesPerFrame = 16;
            params.maxBounces = 6;
            params.fireflyClamp = 20.f;
            vk->pathTraceToFile(*scene, *camera, opt.shot, static_cast<uint32_t>(opt.samples), params);
            std::exit(0);
        }
#endif
        std::string name = opt.shot;
        if (pictures.size() > 1) name.insert(name.rfind('.'), "_" + std::to_string(picture));
        renderer.writeFramebuffer(name);
        std::cout << "wrote " << name << std::endl;
        if (++picture == pictures.size()) std::exit(0);
        fixed = viewOf(pictures[picture]);
        warm = frame + opt.then;
    });
}
