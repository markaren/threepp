// The pelican: its skin and bill, eyes, legs, wings and plumage on the bicycle, and what it does there. It pedals and
// steers with its wings on the bars; its head stays level and looks about; at the top of the hill it lets go and spreads
// its wings. The pouch under the bill is a SoftMesh, held along the two bones of the lower bill and by nothing else.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_PELICAN_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_PELICAN_HPP

#include "Bicycle.hpp"
#include "Legs.hpp"
#include "Neck.hpp"
#include "PelicanBody.hpp"
#include "Plumage.hpp"
#include "Ride.hpp"
#include "Wings.hpp"

#include "threepp/objects/SoftMesh.hpp"

#include <iostream>

namespace pb {

    // the horn of the bill: fine grooves along it, scuffs, a mottling under the surface (u round it, v along)
    inline TexSet hornTexture(uint32_t seed) {
        const int N = 512;
        Maps m(N, N, 0.09f, 0.17f);
        mill::forRows(N, [&](int y) {
            const float v = (float(y) + 0.5f) / N;
            for (int x = 0; x < N; ++x) {
                const float u = (float(x) + 0.5f) / N;
                const std::size_t i = m.at(x, y);
                const float groove = fbm2(u * 46.f, v * 3.f, 4, seed, 46, 3), mottle = fbm2(u * 7.f, v * 9.f, 5, seed + 1, 7, 9), fleck = fbm2(u * 60.f, v * 50.f, 3, seed + 2, 60, 50);
                const float scuff = smooth(0.38f, 0.5f, fbm2(u * 30.f, v * 7.f, 4, seed + 3, 30, 7));
                const float g = 0.90f + 0.16f * mottle + 0.16f * groove + 0.08f * fleck - 0.16f * scuff;
                m.albedo[i] = V3(g, g * (1.f + 0.03f * mottle), g * (1.f + 0.08f * mottle));
                m.height[i] = 0.00030f * groove + 0.00004f * fleck - 0.00006f * scuff;
                m.rough[i] = 0.44f + 0.10f * mottle + 0.22f * scuff + 0.05f * groove;
            }
        });
        return m.finish(1.f, true, false);
    }

    // the pouch's skin (u along the bill, v across): folds that run along it, blood vessels branching up from the middle
    inline TexSet pouchTexture(uint32_t seed) {
        const int W = 1024, H = 512;
        Maps m(W, H, 0.37f, 0.16f);
        std::vector<float> vein(std::size_t(W) * H, 0.f);
        Rng rng(seed);
        const std::function<void(float, float, float, float, int)> grow = [&](float x, float y, float a, float r, int depth) {
            const int steps = int(rng.range(0.10f, 0.26f) * W);
            for (int i = 0; i < steps && r > 0.35f; ++i) {
                x += std::cos(a), y += std::sin(a);
                a += 0.10f * rng.normal();
                r *= 0.997f;
                const int R = int(r) + 2;
                for (int dy = -R; dy <= R; ++dy)
                    for (int dx = -R; dx <= R; ++dx) {
                        const int px = int(x) + dx, py = int(y) + dy;
                        if (px < 0 || py < 0 || px >= W || py >= H) continue;
                        float& t = vein[std::size_t(py) * W + px];
                        t = std::max(t, smooth(r + 1.2f, r - 0.6f, std::hypot(float(dx), float(dy))) * std::min(1.f, 0.35f + 0.25f * r));
                    }
                if (depth > 0 && rng() < 0.022f) grow(x, y, a + (rng() < 0.5f ? 0.55f : -0.55f), r * 0.68f, depth - 1);
            }
        };
        for (float s : {1.f, -1.f})
            for (int i = 0; i < 9; ++i) grow(rng.range(0.02f, 0.6f) * W, H * (0.5f + s * rng.range(0.24f, 0.44f)), rng.range(-0.45f, 0.45f) - s * 0.25f, rng.range(1.9f, 3.0f), 3);
        mill::forRows(H, [&](int y) {
            const float v = (float(y) + 0.5f) / H;
            for (int x = 0; x < W; ++x) {
                const float u = (float(x) + 0.5f) / W;
                const std::size_t i = m.at(x, y);
                const float fold = fbm2(u * 5.f + 0.4f * v, v * 26.f, 4, seed + 1), soft = fbm2(u * 6.f, v * 4.f, 4, seed + 2), pore = fbm2(u * 130.f, v * 60.f, 2, seed + 3);
                V3 c = mill::mix(V3(1.f, 0.97f, 0.92f), V3(1.f, 0.80f, 0.66f), smooth(-0.35f, 0.4f, soft));
                c = mill::mix(c, V3(0.86f, 0.36f, 0.30f), 0.62f * vein[i]);
                m.albedo[i] = c * (0.96f + 0.10f * fold);
                m.height[i] = 0.0007f * fold + 0.0003f * vein[i] + 0.00006f * pore;
                m.rough[i] = 0.44f + 0.12f * soft + 0.08f * pore;
            }
        });
        return m.finish(1.f, false, false);
    }

    struct Pelican {
        PelicanBody anatomy;
        Neck neck{anatomy};
        Plumage plumage;
        Wings wings;
        Leg legs[2];   // 0 right, 1 left
        std::shared_ptr<Group> root = Group::create();
        std::shared_ptr<Group> head = Group::create();// what goes with the skull, in the bird's frame at rest
        std::array<std::shared_ptr<Object3D>, 2> lids;
        std::shared_ptr<SoftMesh> pouch;              // in the world, not on the bird: the frame it is held in moves it
        int jaw = 0;

        std::shared_ptr<MeshStandardMaterial> skinMat = standard(Color(1, 1, 1), 0.92f);
        std::shared_ptr<MeshStandardMaterial> lidMat = standard(lin(236, 152, 58), 0.6f);
        std::shared_ptr<MeshStandardMaterial> legBall = standard(lin(230, 126, 44), 0.55f);
        std::shared_ptr<MeshStandardMaterial> thighWhite = standard(lin(214, 209, 199), 0.92f);
        std::shared_ptr<MeshStandardMaterial> legMat = standard(Color(1, 1, 1), 0.55f);
        std::shared_ptr<MeshStandardMaterial> footMat = standard(Color(1, 1, 1), 0.6f);
        std::shared_ptr<MeshStandardMaterial> webMat = standard(Color(1, 1, 1), 0.55f);

        Pelican() {
            skinMat->vertexColors = legMat->vertexColors = footMat->vertexColors = webMat->vertexColors = true;
            webMat->side = Side::Double;
            webMat->translucency = 0.5f;
            webMat->translucencyColor = lin(255, 120, 40);
            root->add(neck.skin(anatomy, skinMat));
            root->add(head);
            head->matrixAutoUpdate = false;
            buildBill();
            for (int i = 0; i < 2; ++i) buildEye(i);
            for (int i = 0; i < 2; ++i) {
                legs[i].side = i == 0 ? 1.f : -1.f;
                legs[i].hip = Vector3(-0.04f, 0.02f, legs[i].side * 0.085f);   // deep in the belly: the thigh comes out through the plumage
                legs[i].build(legMat, footMat, webMat, legBall, thighWhite);
                root->add(legs[i].root);
            }
            dress();
        }

        // set the bird on the bike (bike frame position, pitch about z, scale)
        void mount(const Bicycle& bike, const Vector3& position, float pitch, float scale) {
            seat = position;
            lean = pitch;
            size = scale;
            root->position.copy(position);
            root->rotation.z = pitch;
            root->scale.set(scale, scale, scale);
            (void) bike;
            buildPouch();
        }

        void pose(const Bicycle& bike, const Ride& ride, float dt) {
            const float w = ride.freewheel, on = 1.f - w, t = ride.time;
            // the hips rock over the pedals; letting it run, it sits up into the wind
            root->position.set(seat.x, seat.y + 0.0045f * on * std::sin(2.f * ride.crank + 0.6f) + 0.006f * w, seat.z);
            root->rotation.set(0.030f * on * std::sin(ride.crank + 0.3f), 0.022f * on * std::cos(ride.crank), lean + 0.05f * w + 0.010f * on * std::sin(2.f * ride.crank));
            root->updateMatrixWorld(true);
            const Matrix4& world = *root->matrixWorld;
            const Matrix4 inv = Matrix4(world).invert();
            const Matrix4& bikeWorld = *bike.root->matrixWorld;

            // the head: level with the road ahead whatever the body does, looking where it wants to
            look(dt, t, w);
            {
                Vector3 p, s;
                Quaternion now, road, tilt, yaw, pitch;
                world.decompose(p, now, s);
                Vector3 f = Vector3(1, 0, 0).transformDirection(bikeWorld);
                f.y *= 0.4f;
                f.normalize();
                const Vector3 r = Vector3(-f.z, 0.f, f.x).normalize();
                Matrix4 m;
                m.makeBasis(f, Vector3(r).cross(f), r);
                road.setFromRotationMatrix(m);
                yaw.setFromAxisAngle(Vector3(0, 1, 0), gaze.x);
                pitch.setFromAxisAngle(Vector3(0, 0, 1), gaze.y);
                tilt.setFromAxisAngle(Vector3(0, 0, 1), lean);
                Quaternion want = road;
                want.multiply(yaw).multiply(pitch).multiply(tilt);
                Quaternion turn = Quaternion(now).invert();
                turn.multiply(want);
                // it rides out the bumps: the neck gives by what the body rises
                const float rise = 0.0045f * on * std::sin(2.f * ride.crank + 0.6f) + 0.8f * ride.bump;
                // sitting up it draws its neck in a little
                neck.pose(turn, Vector3(-0.012f * w, -rise / size - 0.012f * w, 0.f));
            }
            head->matrix->copy(neck.head());
            head->matrixWorldNeedsUpdate = true;
            plumage.neck.follow(neck);
            plumage.crest.follow(neck);

            // blinking: down and up in an eighth of a second, now and then twice
            blink -= dt;
            if (blink < -0.13f) blink = 0.4f + 5.f * mill::hash2f(int(t * 60.f), 3, 9);
            const float shut = blink < 0.f ? std::sin(PI * std::min(-blink / 0.13f, 1.f)) : 0.f;
            for (auto& l : lids) l->rotation.x = -2.5f * (1.f - shut), l->visible = shut > 0.05f;

            // the wings
            std::array<Vector3, 2> grip;
            std::array<float, 2> open{}, bank{};
            for (int i = 0; i < 2; ++i) {
                const Vector3 at = i == 0 ? bike.gripR : bike.gripL;
                // the bars turn with the steering
                grip[i] = Vector3(at.x, at.y + 0.020f, at.z).applyMatrix4(*bike.steering->matrix).applyMatrix4(bikeWorld).applyMatrix4(inv);
                // one lets go a moment before the other
                open[i] = clamp01((w - 0.06f * float(i)) / 0.94f);
                // balancing: the wing on the low side reaches out and up
                bank[i] = (i == 0 ? 1.f : -1.f) * (0.35f * ride.lean + 0.05f * std::sin(1.1f * t + 0.4f)) * w;
            }
            wings.pose(grip, open, 0.05f * std::sin(1.7f * t) + 0.03f * std::sin(0.63f * t + 1.f), bank, ride.v + 2.f, t);

            // the legs, from where the pedals are (the bike's frame is carried into the bird's through the world)
            for (int i = 0; i < 2; ++i) {
                const int side = i == 0 ? 1 : -1;
                const Vector3 pedal = bike.pedalCentre(side, ride.crank);
                const Vector3 target = Vector3(pedal.x - 0.012f, pedal.y + 0.0125f + 0.018f, pedal.z).applyMatrix4(bikeWorld).applyMatrix4(inv);
                // the ankle works too: folded at the top of the stroke, stretched at the bottom
                const float heel = (46.f + 16.f * std::sin(ride.crank + (i == 0 ? 0.f : PI))) * PI / 180.f;
                const auto dir = [&](const Vector3& v) { return Vector3(v).transformDirection(bikeWorld).transformDirection(inv); };
                legs[i].solve(target, dir(Vector3(-std::cos(heel), std::sin(heel), 0.f)), dir(Vector3(1.f, 0.f, 0.f)), dir(Vector3(0.f, 1.f, 0.f)));
            }

            // the pouch goes where the jaw goes, and catches the wind of the ride
            Matrix4 at = Matrix4(world).multiply(neck.head());
            at.multiply(Matrix4().makeScale(1.f / size, 1.f / size, 1.f / size));
            pouch->setFrame(jaw, at);
            const Vector3 ahead = Vector3(1, 0, 0).transformDirection(bikeWorld);
            if (!hung) {
                pouch->place(at, -1, ahead * ride.v);
                pouch->step(0.f);// it starts from here, on the move
                hung = true;
                return;
            }
            pouch->wind = ahead * (-0.35f * ride.v) + Vector3(std::cos(-0.45f), 0.f, std::sin(-0.45f)) * 1.5f + ahead * ride.v;
            pouch->step(dt);
        }

    private:
        Vector3 seat;
        float lean = 0.f, size = 1.f, blink = 1.2f;
        bool hung = false;
        Vector2 gaze, aim;
        float hold = 1.5f;
        int glance = 0;

        // where it looks: down the road mostly; out to sea, back at the camera's side, down at the fish
        void look(float dt, float t, float w) {
            hold -= dt;
            if (hold < 0.f) {
                static constexpr std::array<std::array<float, 3>, 8> list{{{0.f, 0.f, 2.6f}, {-0.62f, 0.02f, 1.5f}, {0.05f, 0.f, 2.2f}, {0.10f, -0.42f, 1.2f}, {0.f, 0.04f, 2.8f}, {0.58f, 0.05f, 1.6f}, {-0.05f, 0.f, 2.0f}, {-0.35f, 0.16f, 1.4f}}};
                const auto& g = list[std::size_t(++glance) % list.size()];
                aim.set(g[0], g[1]);
                hold = g[2];
            }
            // quick turns between long stares
            const float k = 1.f - std::exp(-dt * 7.f);
            const Vector2 to(aim.x * (1.f - 0.5f * w), aim.y * (1.f - 0.6f * w) + 0.10f * w);
            gaze.x += (to.x - gaze.x) * k;
            gaze.y += (to.y - gaze.y) * k;
            (void) t;
        }

        void buildBill() {
            auto horn = physical(Color(1, 1, 1), 0.34f);
            const auto tex = hornTexture(51);
            horn->map = tex.albedo;
            horn->normalMap = tex.normal;
            horn->roughnessMap = tex.orm;
            horn->roughness = 1.f;
            horn->vertexColors = true;
            horn->clearcoat = 0.12f;
            horn->clearcoatRoughness = 0.4f;
            MeshBuild bill;
            anatomy.buildUpperMesh(bill);
            anatomy.buildLowerMesh(bill);
            head->add(bill.mesh(horn));
        }

        // An eyeball seen through its wet front: pupil, a pale iris with its dark rim, the ring of bare skin round it,
        // and a lid that comes down over it.
        void buildEye(int i) {
            const float s = i == 0 ? 1.f : -1.f, R = 0.0098f;
            const Vector3 at = anatomy.eyePosition(i == 0 ? 1 : -1), out = Vector3(0.28f, 0.10f, s).normalize();
            auto eye = Group::create();
            eye->position.copy(at - out * 0.0040f);
            Vector3 up = Vector3(0, 1, 0) - out * out.y;
            up.normalize();
            Matrix4 m;
            m.makeBasis(Vector3(up).cross(out), up, out);
            eye->quaternion.setFromRotationMatrix(m);
            // rings about the way it looks
            MeshBuild mb;
            const int n = 40, around = 48;
            for (int j = 0; j <= n; ++j)
                for (int k = 0; k <= around; ++k) {
                    const float a = 2.0f * float(j) / n, b = TAU * float(k) / around;// polar angle
                    const float fibre = 0.5f + 0.5f * fbm2(float(k % around) * 0.9f, a * 5.f, 3, 88);
                    V3 c = mill::mix(srgb(118, 96, 74), srgb(196, 184, 156), clamp01(0.25f + 0.9f * fibre) * smooth(0.36f, 0.62f, a));
                    c = mill::mix(c, srgb(30, 22, 18), smooth(0.80f, 0.92f, a));
                    c = mill::mix(V3(0.004f, 0.004f, 0.005f), c, smooth(0.40f, 0.44f, a));
                    const float bulge = 1.f + 0.10f * smooth(0.95f, 0.f, a);// the cornea
                    const Vector3 d(std::sin(a) * std::cos(b), std::sin(a) * std::sin(b), std::cos(a));
                    mb.vertex(d * (R * bulge), d, 0.f, 0.f, c);
                }
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < around; ++k) {
                    const unsigned a = j * (around + 1) + k, b = a + 1, c = a + around + 1, d = c + 1;
                    mb.index.insert(mb.index.end(), {a, c, b, b, c, d});
                }
            mb.smoothNormals();
            auto wet = physical(Color(1, 1, 1), 0.10f);
            wet->vertexColors = true;
            wet->clearcoat = 1.f;
            wet->clearcoatRoughness = 0.02f;
            eye->add(mb.mesh(wet));
            // the ring
            auto ring = finish(Mesh::create(TorusGeometry::create(0.0102f, 0.0020f, 14, 40), lidMat));
            ring->position.z = 0.0036f;
            ring->scale.set(1.08f, 0.94f, 0.8f);
            eye->add(ring);
            // the lid: half a shell just over the ball, rolled up under the brow until it is wanted
            lids[i] = Group::create();
            auto shell = finish(Mesh::create(SphereGeometry::create(R * 1.13f, 28, 14, 0.f, PI, 0.f, PI), lidMat));
            lidMat->side = Side::Double;
            lids[i]->add(shell);
            eye->add(lids[i]);
            head->add(eye);
        }

        void dress() {
            const auto contour = featherMaterial(featherTexture(FeatherKind::Contour, 384, 512, 11)), covert = featherMaterial(featherTexture(FeatherKind::Covert, 384, 768, 12));
            const auto primary = featherMaterial(featherTexture(FeatherKind::Primary, 192, 1536, 13)), secondary = featherMaterial(featherTexture(FeatherKind::Secondary, 256, 1280, 14));
            const auto crest = featherMaterial(featherTexture(FeatherKind::Crest, 64, 512, 15)), tail = featherMaterial(featherTexture(FeatherKind::Tail, 256, 768, 16));
            // a low sun comes through a feather
            for (const auto& m : {covert, tail, crest}) m->translucency = 0.40f, m->translucencyColor = lin(255, 238, 206);
            for (const auto& m : {primary, secondary}) m->translucency = 0.16f, m->translucencyColor = lin(150, 104, 70);

            plumage.layContour(anatomy, neck, 21);
            plumage.layTail(anatomy, 22);
            plumage.layCrest(anatomy, neck, 23);
            const auto card = featherCard(0.04f, 0.13f, 4, 8), stiff = featherCard(0.06f, 0.10f, 4, 16), plush = featherCard(0.05f, 0.13f, 2, 4);
            for (auto& leg : legs) leg.addFeathers(card, contour, 41u + static_cast<uint32_t>(leg.side > 0 ? 0 : 7));
            root->add(plumage.body.build(card, contour));
            root->add(plumage.tail.build(stiff, tail));
            plumage.layScapulars(anatomy, 24);
            root->add(plumage.scapulars.build(card, covert));
            plumage.neck.build(plush, contour);
            plumage.crest.build(card, crest);
            root->add(plumage.neck.mesh);
            root->add(plumage.crest.mesh);
            wings.build(anatomy, 31);
            wings.meshes({primary, secondary, covert, contour}, skinMat);
            root->add(wings.root);
            std::cout << "feathers: body " << plumage.body.m.size() << ", neck and head " << plumage.neck.rest.m.size() << ", wings " << wings.quills.size() << std::endl;
        }

        // Built at the bird's own size, so that a frame without scale can hold it.
        void buildPouch() {
            MeshBuild mb;
            anatomy.buildPouchMesh(mb, true);
            for (auto& v : mb.pos) v *= size;
            const auto tex = pouchTexture(71);
            auto mat = physical(Color(1, 1, 1), 1.f);
            mat->map = tex.albedo;
            mat->normalMap = tex.normal;
            mat->roughnessMap = tex.orm;
            mat->vertexColors = true;
            mat->side = Side::Double;
            mat->clearcoat = 0.25f;
            mat->clearcoatRoughness = 0.35f;
            mat->translucency = 0.75f;// the evening shines through it
            mat->translucencyColor = lin(255, 120, 62);
            SoftMesh::Params p;
            p.cells = 24;
            p.hollow = true;
            p.youngsModulus = 1.1e4f;
            p.poissonRatio = 0.40f;
            p.density = 420.f;// skin a few millimetres thick in cells of sixteen
            p.damping = 1.2f;
            p.viscosity = 0.004f;
            p.drag = 0.6f;
            pouch = SoftMesh::create(mb.mesh(mat)->geometry(), mat, p);
            pouch->castShadow = pouch->receiveShadow = true;
            pouch->frustumCulled = false;
            // held along the two rami, at the throat and at the tip
            std::vector<Vector3> rim;
            const auto on = [&](float u, float v) { rim.push_back(anatomy.toBird(anatomy.pouchPoint(u, v)) * size); };
            for (int i = 0; i <= 120; ++i) on(float(i) / 120.f, 1.f), on(float(i) / 120.f, -1.f);
            for (int i = 0; i <= 20; ++i) on(0.f, float(i) / 10.f - 1.f), on(1.f, float(i) / 10.f - 1.f);
            jaw = pouch->pin([&](const Vector3& x) {
                for (const auto& r : rim)
                    if (r.distanceToSquared(x) < 0.007f * 0.007f) return true;
                return false;
            });
        }
    };

}// namespace pb

#endif
