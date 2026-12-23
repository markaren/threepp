// Garden, farm and boundary fences, and their gates.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/terrain/Fence.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

using namespace threepp;
using threepp::terrain::Fence;
using Catch::Matchers::WithinAbs;
using threepp::industrial::ColliderBox;
using Gate = Fence::Gate;
using Params = Fence::Params;
using Style = Fence::Style;

namespace {

    const std::vector<Style>& styles() {

        // The wood's textures are baked once for as long as a fence that has them is alive.
        static const auto painted = Fence::create(Params::of(Style::Picket)), bare = Fence::create(Params::of(Style::Board));
        static const std::vector<Style> all{Style::Picket, Style::Board, Style::Ranch, Style::Roundpole, Style::Iron, Style::ChainLink};
        return all;
    }

    Vector3 row(const std::vector<float>& from, unsigned int i) {

        return {from[i * 3], from[i * 3 + 1], from[i * 3 + 2]};
    }

    // Every triangle of the object's meshes as seen from close by, with the name of its mesh.
    void eachTriangle(Object3D& object, const std::function<void(const std::string&, const Vector3&, const Vector3&, const Vector3&)>& f) {

        object.updateMatrixWorld(true);
        object.traverseType<Mesh>([&](Mesh& mesh) {
            if (mesh.name == "wires from afar") return;
            const auto& p = mesh.geometry()->getAttribute<float>("position")->array();
            const auto& index = mesh.geometry()->getIndex()->array();
            auto* many = mesh.as<InstancedMesh>();
            for (std::size_t k = 0; k < (many ? many->count() : 1); ++k) {
                Matrix4 at;
                if (many) many->getMatrixAt(k, at);
                at.premultiply(*mesh.matrixWorld);
                for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                    f(mesh.name, row(p, index[i]).applyMatrix4(at), row(p, index[i + 1]).applyMatrix4(at), row(p, index[i + 2]).applyMatrix4(at));
                }
            }
        });
    }

    // Triangles whose winding disagrees with their vertices' normals, normals not of unit length, and
    // numbers that are none.
    std::size_t badTriangles(Object3D& object) {

        std::size_t bad = 0;
        object.traverseType<Mesh>([&](Mesh& mesh) {
            const auto& p = mesh.geometry()->getAttribute<float>("position")->array();
            const auto& n = mesh.geometry()->getAttribute<float>("normal")->array();
            const auto& uv = mesh.geometry()->getAttribute<float>("uv")->array();
            const auto& index = mesh.geometry()->getIndex()->array();
            bad += static_cast<std::size_t>(std::count_if(uv.begin(), uv.end(), [](float v) { return !std::isfinite(v); }));
            for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                const auto a = row(p, index[i]);
                Vector3 face;
                face.crossVectors(row(p, index[i + 1]).sub(a), row(p, index[i + 2]).sub(a));
                auto sum = row(n, index[i]);
                sum.add(row(n, index[i + 1])).add(row(n, index[i + 2]));
                const bool sound = std::isfinite(face.length()) && std::abs(row(n, index[i]).length() - 1.f) < 1e-3f;
                if (!sound || (face.length() > 1e-9f && face.dot(sum) <= 0.f)) ++bad;
            }
        });
        return bad;
    }

    // Pieces that are inside out, a piece being what hangs together. The builder turns each triangle the way
    // its corners' normals point, so in such a piece these agree too, and only its volume tells.
    std::size_t insideOut(Object3D& object) {

        std::size_t bad = 0;
        object.traverseType<Mesh>([&](Mesh& mesh) {
            if (mesh.name == "wires from afar") return;
            const auto& p = mesh.geometry()->getAttribute<float>("position")->array();
            const auto& index = mesh.geometry()->getIndex()->array();

            // Vertices at the same place are one, and those of a triangle belong together.
            std::unordered_map<std::uint64_t, unsigned int> places;
            std::vector<unsigned int> of(p.size() / 3);
            for (unsigned int i = 0; i < of.size(); ++i) {
                std::uint64_t key = 0;
                for (int k = 0; k < 3; ++k) key = key << 21 | static_cast<std::uint64_t>(std::lround((p[i * 3 + k] + 16.f) * 5e4f));
                of[i] = places.try_emplace(key, i).first->second;
            }
            const auto piece = [&](unsigned int i) {
                while (of[i] != i) i = of[i] = of[of[i]];
                return i;
            };
            for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                for (const int k : {1, 2}) of[piece(index[i + k])] = piece(index[i]);
            }

            // From a point of its own, about which one that is open at an end has a volume too.
            std::map<unsigned int, Vector3> sum;
            std::map<unsigned int, float> count, volume;
            for (const auto i : index) {
                sum[piece(i)].add(row(p, i));
                count[piece(i)] += 1.f;
            }
            for (std::size_t i = 0; i + 2 < index.size(); i += 3) {
                const auto which = piece(index[i]);
                const Vector3 middle = sum[which] / count[which], a = row(p, index[i]) - middle, b = row(p, index[i + 1]) - middle, c = row(p, index[i + 2]) - middle;
                Vector3 across;
                volume[which] += across.crossVectors(a, b).dot(c) / 6.f;
            }
            bad += static_cast<std::size_t>(std::count_if(volume.begin(), volume.end(), [](const auto& each) { return each.second < -1e-9f; }));
        });
        return bad;
    }

    Box3 bounds(Object3D& object) {

        Box3 out;
        out.makeEmpty();
        eachTriangle(object, [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
            for (const auto& v : {a, b, c}) out.expandByPoint(v);
        });
        return out;
    }

    // An opening's own axes: x along the fence from its middle, towards the later corner, and z to the front.
    struct Opening {
        Vector2 at, way;
        float half;

        Opening(const Params& p, const Gate& g): half(0.5f * g.width) {
            const auto &a = p.path[static_cast<std::size_t>(g.side)], &b = p.path[(static_cast<std::size_t>(g.side) + 1) % p.path.size()];
            const float length = a.distanceTo(b);
            way.set((b.x - a.x) / length, (b.y - a.y) / length);
            at.set(a.x + way.x * g.at, a.y + way.y * g.at);
        }
        [[nodiscard]] Vector3 local(const Vector3& v) const {
            const float dx = v.x - at.x, dz = v.z - at.y;
            return {dx * way.x + dz * way.y, v.y, dz * way.x - dx * way.y};
        }
    };

    std::vector<Object3D*> leaves(Object3D& fence) {

        std::vector<Object3D*> out;
        fence.traverse([&](Object3D& child) {
            if (child.name == "gate leaf") out.push_back(&child);
        });
        return out;
    }

    Object3D* latchOf(Object3D& leaf) {

        Object3D* out = nullptr;
        leaf.traverse([&](Object3D& child) {
            if (child.name == "gate latch") out = &child;
        });
        return out;
    }

    float distance(const Vector2& p, const Vector2& from, const Vector2& to) {

        const Vector2 way = to - from;
        return p.distanceTo(from + way * std::clamp((p - from).dot(way) / way.dot(way), 0.f, 1.f));
    }

    // Of a point in the fence's frame, in a collider's.
    Vector3 within(const ColliderBox& box, const Vector3& v) {

        Quaternion back = box.rotation;
        back.invert();
        return (v - box.center).applyQuaternion(back);
    }

    // The bounds, in a collider's frame, of what is in it of the triangles that `points` are the corners of.
    Box3 filled(const ColliderBox& box, const std::vector<Vector3>& points) {

        Box3 out;
        out.makeEmpty();
        const Vector3 half = box.size * 0.5f;
        Vector3 v[3];
        for (std::size_t i = 0; i + 2 < points.size(); i += 3) {
            for (std::size_t k = 0; k < 3; ++k) v[k] = within(box, points[i + k]);
            for (std::size_t k = 0; k < 3; ++k) {
                const Vector3 &a = v[k], way = v[(k + 1) % 3] - a;
                float from = 0.f, to = 1.f;
                for (unsigned int n = 0; n < 3; ++n) {
                    if (std::abs(way[n]) < 1e-9f) {
                        if (std::abs(a[n]) > half[n]) to = -1.f;
                        continue;
                    }
                    const float one = (-half[n] - a[n]) / way[n], other = (half[n] - a[n]) / way[n];
                    from = std::max(from, std::min(one, other));
                    to = std::min(to, std::max(one, other));
                }
                if (from <= to) out.expandByPoint(a + way * from).expandByPoint(a + way * to);
            }
        }
        return out;
    }

    // How far the colliders in one list are from those in the other.
    float apart(const std::vector<ColliderBox>& a, const std::vector<ColliderBox>& b) {

        if (a.empty() || a.size() != b.size()) return 9.f;
        float out = 0.f;
        for (std::size_t i = 0; i < a.size(); ++i) {
            out = std::max({out, a[i].center.distanceTo(b[i].center), a[i].size.distanceTo(b[i].size), a[i].rotation.angleTo(b[i].rotation)});
        }
        return out;
    }

    // One side with a single gate, a flipped one and a double one, which bends both ways after that.
    Params gated(Style style, float open = 0.f) {

        auto p = Params::of(style);
        p.path = {{0.f, 0.f}, {12.f, 0.f}, {12.f, -4.f}, {14.f, -4.f}, {15.f, -2.f}};
        p.gates = {{0, 2.f, 1.f, false, open}, {0, 5.f, 0.9f, false, open, true}, {0, 8.5f, 2.6f, true, open}, {1, 2.f, 1.1f, false, open}};
        p.seed = 3;
        return p;
    }

}// namespace

TEST_CASE("fences of every style are sound, stand in the ground and are as high as they say") {

    for (const auto style : styles()) {
        for (const auto top : {Fence::Top::Pointed, Fence::Top::Round, Fence::Top::Flat}) {
            if (top != Fence::Top::Pointed && style != Style::Picket && style != Style::Iron) continue;// the same
            for (const float height : {0.f, 0.6f, 2.4f}) {
                auto p = gated(style, 0.3f);
                p.top = top;
                if (height > 0.f) p.height = height;
                const auto fence = Fence::create(p);
                INFO("style " << static_cast<int>(style) << ", top " << static_cast<int>(top) << ", height " << p.height);
                CHECK(badTriangles(*fence) == 0);
                CHECK(insideOut(*fence) == 0);
                REQUIRE(leaves(*fence).size() == 5);
                const auto box = bounds(*fence);
                CHECK_THAT(box.min().y, WithinAbs(-0.3, 0.02));
                CHECK(box.max().y > p.height - 1e-4f);
                // The stakes of a skigard are left long.
                CHECK(box.max().y < p.height + (style == Style::Roundpole ? 0.5f : 0.18f));
                for (auto* leaf : leaves(*fence)) CHECK_THAT(bounds(*leaf).max().y, WithinAbs(p.height, 0.05));
            }
        }
    }
}

TEST_CASE("corners may be close to each other") {

    for (const auto style : styles()) {
        for (const float apart : {0.05f, 0.09f, 0.16f, 0.4f}) {
            auto p = Params::of(style);
            p.path = {{0.f, 0.f}, {4.f, 0.f}, {4.f, apart}, {8.f, apart}, {8.f + apart, 0.f}};
            const auto fence = Fence::create(p);
            INFO("style " << static_cast<int>(style) << ", " << apart << " apart");
            CHECK(fence->params().path.size() == 5);
            CHECK(badTriangles(*fence) == 0);
            CHECK(insideOut(*fence) == 0);
        }

        // Closer ones are left out, and the gates stay where they are.
        auto p = Params::of(style);
        p.path = {{0.f, 0.f}, {2.f, 0.f}, {2.02f, 0.f}, {6.f, 0.f}, {6.f, -3.f}};
        p.gates = {{1, 0.f, 1.f}, {3, 1.4f, 1.f}};
        const auto fence = Fence::create(p);
        CHECK(fence->params().path.size() == 4);
        REQUIRE(fence->params().gates.size() == 1);
        CHECK(fence->params().gates[0].side == 2);
        CHECK_THAT(fence->params().gates[0].at, WithinAbs(1.4, 1e-4));

        p.path = {{0.f, 0.f}, {4.f, 0.f}, {4.f, -4.f}, {0.f, 0.02f}};
        p.closed = true;
        p.gates = {{2, 2.f, 1.f}, {3, 0.f, 1.f}};
        const auto closed = Fence::gates(p);
        REQUIRE(closed.size() == 1);
        CHECK(closed[0].side == 2);
    }
}

TEST_CASE("a fence's posts are at its corners, beside its gates and no farther apart than asked") {

    for (const auto style : styles()) {
        const auto p = gated(style);
        const auto fence = Fence::create(p);
        const auto& posts = fence->posts();
        const auto near = [&](const Vector2& at, float reach) {
            return std::any_of(posts.begin(), posts.end(), [&](const Vector2& v) { return v.distanceTo(at) < reach; });
        };
        INFO("style " << static_cast<int>(style));
        for (const auto& c : p.path) CHECK(near(c, 1e-3f));
        for (std::size_t i = 0; i < posts.size(); ++i) {
            for (std::size_t j = i + 1; j < posts.size(); ++j) CHECK(posts[i].distanceTo(posts[j]) > 0.2f);
        }
        for (const auto& g : fence->params().gates) {
            const Opening o(p, g);
            for (const float s : {-1.f, 1.f}) CHECK(near({o.at.x + s * o.way.x * (o.half + 0.05f), o.at.y + s * o.way.y * (o.half + 0.05f)}, 0.05f));
        }
        // Along the first side, but for the gates.
        std::vector<float> along;
        for (const auto& v : posts) {
            if (std::abs(v.y) < 1e-3f) along.push_back(v.x);
        }
        std::sort(along.begin(), along.end());
        for (std::size_t i = 0; i + 1 < along.size(); ++i) {
            const float middle = 0.5f * (along[i] + along[i + 1]);
            const bool gate = std::any_of(p.gates.begin(), p.gates.end(), [&](const Gate& g) { return g.side == 0 && std::abs(g.at - middle) < 0.01f; });
            if (!gate) CHECK(along[i + 1] - along[i] < p.postSpacing + 1e-3f);
        }
    }
}

TEST_CASE("gates are placed where there is room") {

    auto p = Params::of(Style::Picket);
    p.path = {{0.f, 0.f}, {4.f, 0.f}};

    p.gates = {{0, -5.f, 1.f}};
    REQUIRE(Fence::gates(p).size() == 1);
    CHECK(Fence::gates(p)[0].at > 0.5f);
    CHECK(Fence::gates(p)[0].at < 0.6f);

    p.gates = {{0, 2.f, 1.f}, {0, 2.2f, 1.f}};
    const auto two = Fence::gates(p);
    REQUIRE(two.size() == 2);
    CHECK(two[1].at - two[0].at > 1.f);

    p.gates = {{0, 2.f, 6.f}, {3, 1.f, 1.f}};
    CHECK(Fence::gates(p).empty());

    p.gates = {{0, 2.f, 0.1f, false, 3.f}};
    CHECK(Fence::gates(p)[0].width >= 0.6f);
    CHECK(Fence::gates(p)[0].open == 1.f);
    CHECK(Fence::create(p)->params().gates == Fence::gates(p));

    // A little way from a corner if the side is long enough, and right at the end of a fence.
    p.path = {{0.f, 0.f}, {4.f, 0.f}, {4.f, -4.f}};
    p.gates = {{0, 0.f, 1.f}, {0, 4.f, 1.f}, {1, 0.f, 1.f}, {1, 4.f, 1.f}};
    const auto four = Fence::gates(p);
    REQUIRE(four.size() == 4);
    CHECK(four[0].at < 0.6f);
    CHECK(four[1].at < 4.f - 0.9f);
    CHECK(four[2].at > 0.9f);
    CHECK(four[3].at > 4.f - 0.6f);

    // They stay where they were put.
    for (const auto style : styles()) {
        for (const float length : {1.2f, 1.6f, 2.f, 5.f}) {
            auto q = Params::plot(style, length, 4.f);
            q.gates = {{0, 0.f, 1.f}, {1, 1.f, 1.f, false, 0.f, true}, {1, 3.f, 1.4f, true}, {2, length, 1.f}};
            const auto once = Fence::gates(q);
            REQUIRE(once.size() == 4);
            q.gates = once;
            const auto again = Fence::gates(q);
            REQUIRE(again.size() == 4);
            for (std::size_t i = 0; i < 4; ++i) {
                CHECK_THAT(again[i].at, WithinAbs(once[i].at, 1e-4));
                CHECK_THAT(again[i].width, WithinAbs(once[i].width, 1e-4));
            }
        }
    }
}

TEST_CASE("a gate that is shut fills its opening, and one that is open can be walked through") {

    for (const auto style : styles()) {
        for (const bool open : {false, true}) {
            const auto fence = Fence::create(gated(style, open ? 1.f : 0.f));
            for (const auto& g : fence->params().gates) {
                const Opening o(fence->params(), g);
                Box3 way({-o.half + 0.15f, 0.2f, -0.04f}, {o.half - 0.15f, 1.7f, 0.04f});
                int hit = 0;
                eachTriangle(*fence, [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
                    Box3 t;
                    t.makeEmpty();
                    for (const auto& v : {a, b, c}) t.expandByPoint(o.local(v));
                    if (t.intersectsBox(way)) ++hit;
                });
                INFO("style " << static_cast<int>(style) << ", gate on side " << g.side << " at " << g.at << (open ? ", open" : ", shut"));
                CHECK((hit == 0) == open);
            }
        }

        // From post to post, at the height of a knee, where there are no latches.
        const auto fence = Fence::create(gated(style));
        const auto all = leaves(*fence);
        const auto reach = [&](std::size_t leaf, std::size_t gate) {
            const Opening o(fence->params(), fence->params().gates[gate]);
            Vector2 out(9.f, -9.f);
            eachTriangle(*all[leaf], [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
                for (const auto& v : {a, b, c}) {
                    const auto at = o.local(v);
                    if (at.y < 0.5f * fence->params().height && at.z > -0.04f) out.set(std::min(out.x, at.x + o.half), std::max(out.y, at.x - o.half));
                }
            });
            return out;// how far its edges are from the earlier post and from the later one
        };
        INFO("style " << static_cast<int>(style));
        for (const auto& [leaf, gate] : {std::pair<std::size_t, std::size_t>{0, 0}, {1, 1}, {4, 3}}) {
            const auto at = reach(leaf, gate);
            INFO("leaf " << leaf);
            CHECK(at.x > -1e-3f);
            CHECK(at.x < 0.05f);
            CHECK(at.y < 1e-3f);
            CHECK(at.y > -0.05f);
        }
        const auto one = reach(2, 2), other = reach(3, 2);
        const float width = fence->params().gates[2].width;
        CHECK(one.x > -1e-3f);
        CHECK(one.x < 0.05f);
        CHECK(other.y < 1e-3f);
        CHECK(other.y > -0.05f);
        CHECK(other.x - (one.y + width) < 0.05f);// between the two
        CHECK(one.y + width < 0.5f * width + 0.05f);

        // Hung on the earlier post, but on the later one if it is flipped, and two leaves on one each.
        const std::size_t gateOf[] = {0, 1, 2, 2, 3};
        const float hung[] = {-1.f, 1.f, -1.f, 1.f, -1.f};
        for (std::size_t k = 0; k < 5; ++k) {
            const Opening o(fence->params(), fence->params().gates[gateOf[k]]);
            CHECK_THAT(o.local(all[k]->position).x, WithinAbs(hung[k] * o.half, 0.1));
        }
    }
}

TEST_CASE("a gate swings clear of its posts, towards the back") {

    for (const auto style : styles()) {
        const auto fence = Fence::create(gated(style));
        const auto all = leaves(*fence);
        const std::size_t gateOf[] = {0, 1, 2, 2, 3};
        for (int step = 0; step <= 20; ++step) {
            const float open = 0.04f + 0.96f * static_cast<float>(step) / 20.f;// once the latch is drawn
            for (std::size_t i = 0; i < 4; ++i) fence->swing(i, open);
            for (std::size_t k = 0; k < all.size(); ++k) {
                const auto& g = fence->params().gates[gateOf[k]];
                const Opening o(fence->params(), g);
                // Half as thick as the posts beside the opening are.
                float half = 9.f;
                for (const auto& v : fence->posts()) {
                    const auto at = o.local({v.x, 0.f, v.y});
                    if (std::abs(at.z) < 1e-3f && std::abs(at.x) > o.half) half = std::min(half, std::abs(at.x) - o.half);
                }
                const bool round = style == Style::Roundpole || style == Style::ChainLink;
                float in = 0.f, front = 0.f;// how far it goes into either post, and past its place
                eachTriangle(*all[k], [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
                    for (const auto& v : {a, b, c}) {
                        const auto at = o.local(v);
                        if (open == 1.f) front = std::max(front, at.z);
                        const float dx = std::abs(std::abs(at.x) - o.half - half), dz = std::abs(at.z);
                        in = std::max(in, half - (round ? std::hypot(dx, dz) : std::max(dx, dz)));
                    }
                });
                INFO("style " << static_cast<int>(style) << ", leaf " << k << ", open " << open);
                CHECK(in < 1e-3f);
                CHECK(front < 0.13f);
            }
        }
    }
}

TEST_CASE("swinging a gate moves it to where it would have been built") {

    for (const auto style : styles()) {
        const auto swung = Fence::create(gated(style)), built = Fence::create(gated(style, 0.7f));
        for (std::size_t i = 0; i < 4; ++i) swung->swing(i, 0.7f);
        CHECK(swung->params() == built->params());
        const auto a = leaves(*swung), b = leaves(*built);
        for (std::size_t k = 0; k < a.size(); ++k) {
            const auto one = bounds(*a[k]), other = bounds(*b[k]);
            CHECK(one.min().distanceTo(other.min()) < 1e-4f);
            CHECK(one.max().distanceTo(other.max()) < 1e-4f);
        }
    }
}

TEST_CASE("a latch is drawn before its leaf moves, which goes ahead of the other one") {

    for (const auto style : styles()) {
        const auto fence = Fence::create(gated(style));
        const auto all = leaves(*fence);
        const std::size_t gateOf[] = {0, 1, 2, 2, 3};
        const auto swing = [&](float open) {
            for (std::size_t i = 0; i < 4; ++i) fence->swing(i, open);
        };
        std::vector<float> shut, turned;
        std::vector<Vector3> at;
        for (auto* leaf : all) {
            shut.push_back(leaf->rotation.y);
            const auto* latch = latchOf(*leaf);
            at.push_back(latch ? latch->position : Vector3());
            turned.push_back(latch ? static_cast<float>(latch->rotation.z) : 0.f);
        }
        const auto angle = [&](std::size_t k) { return std::abs(all[k]->rotation.y - shut[k]); };
        INFO("style " << static_cast<int>(style));

        swing(0.04f);
        for (std::size_t k = 0; k < all.size(); ++k) {
            CHECK(angle(k) == 0.f);
            const auto* latch = latchOf(*all[k]);
            const bool second = k > 0 && gateOf[k] == gateOf[k - 1];
            CHECK((latch == nullptr) == second);
            if (latch) CHECK(at[k].distanceTo(latch->position) + std::abs(latch->rotation.z - turned[k]) > 0.02f);
        }
        swing(0.08f);
        for (const std::size_t k : {0, 1, 2, 4}) CHECK(angle(k) > 0.f);
        CHECK(angle(3) == 0.f);
        swing(0.5f);
        CHECK(angle(2) > angle(3) + 0.05f);
        swing(1.f);
        for (std::size_t k = 0; k < all.size(); ++k) CHECK_THAT(angle(k), WithinAbs(100. * math::DEG2RAD, 1e-3));
        swing(0.f);
        for (std::size_t k = 0; k < all.size(); ++k) CHECK(angle(k) == 0.f);
    }
}

TEST_CASE("the fence round a plot faces outwards and its gates open inwards") {

    for (const auto style : styles()) {
        auto p = Params::plot(style, 10.f, 8.f);
        for (int side = 0; side < 4; ++side) p.gates.push_back({side, 3.f, 1.f, false, 1.f});
        const auto fence = Fence::create(p);
        INFO("style " << static_cast<int>(style));
        CHECK(fence->params().path[0].distanceTo({-5.f, 4.f}) < 1e-4f);
        for (auto* leaf : leaves(*fence)) {
            const auto middle = bounds(*leaf).getCenter();
            CHECK(std::abs(middle.x) < 4.7f);
            CHECK(std::abs(middle.z) < 3.7f);
        }
        for (std::size_t i = 0; i < 4; ++i) fence->swing(i, 0.f);
        const auto box = bounds(*fence);
        CHECK(box.max().x > (style == Style::Ranch ? 5.08f : 5.f));// whose boards are on the posts' front
        CHECK(box.max().x < 5.2f);
        CHECK_THAT(box.max().x + box.min().x, WithinAbs(0., 0.05));
        CHECK_THAT(box.max().z + box.min().z, WithinAbs(0., 0.05));
    }
}

TEST_CASE("a gate near a corner opens until it is near the next side") {

    // The least angle it opens by, and what is left then between it and the sides at the corners.
    const auto check = [](const Params& p, float least) {
        const auto fence = Fence::create(p);
        const auto& path = fence->params().path;
        const auto& g = fence->params().gates.at(0);
        const bool skigard = p.style == Style::Roundpole;
        CHECK(badTriangles(*fence) == 0);
        CHECK(insideOut(*fence) == 0);
        for (auto* leaf : leaves(*fence)) {
            fence->swing(0, 0.f);
            const float shut = leaf->rotation.y;
            fence->swing(0, 1.f);
            CHECK(std::abs(leaf->rotation.y - shut) * math::RAD2DEG > least);
            float clear = 9.f;
            const Vector2 pin(leaf->position.x, leaf->position.z);
            eachTriangle(*leaf, [&](const std::string&, const Vector3& a, const Vector3& b, const Vector3& c) {
                for (const auto& v : {a, b, c}) {
                    const Vector2 at(v.x, v.z);
                    if (at.distanceTo(pin) < 0.12f) continue;
                    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
                        if (static_cast<int>(i) != g.side) clear = std::min(clear, distance(at, path[i], path[i + 1]));
                    }
                }
            });
            CHECK(clear > (skigard ? 0.095f : 0.03f));
        }
    };

    for (const auto style : styles()) {
        for (const float inner : {60.f, 90.f, 135.f, 225.f, 270.f}) {// between the sides, behind the fence
            const Vector2 next(1.4f * std::cos(inner * math::DEG2RAD), -1.4f * std::sin(inner * math::DEG2RAD));
            for (const bool flipped : {false, true}) {
                INFO("style " << static_cast<int>(style) << ", " << inner << " degrees" << (flipped ? ", flipped" : ""));
                auto p = Params::of(style);
                p.path = {next, {0.f, 0.f}, {2.6f, 0.f}, {2.6f - next.x, next.y}};
                for (const float at : {0.f, 2.6f}) {
                    p.gates = {{1, at, 1.f, false, 0.f, flipped}};
                    check(p, inner < 90.f ? 75.f : 99.f);
                }
                if (inner < 90.f) continue;
                // One that fills a side between two others.
                p.path = {next, {0.f, 0.f}, {1.16f, 0.f}, {1.16f - next.x, next.y}};
                p.gates = {{1, 0.5f, 1.f, false, 0.f, flipped}};
                check(p, inner > 90.f ? 95.f : style == Style::Roundpole ? 60.f : 80.f);
            }
        }
    }
}

TEST_CASE("the gates on both sides of a post, or of a corner, do not meet") {

    for (const auto style : styles()) {
        for (const bool corner : {false, true}) {
            INFO("style " << static_cast<int>(style) << (corner ? ", at a corner" : ", on one post"));
            auto p = Params::of(style);
            p.path = {{0.f, 0.f}, {10.f, 0.f}, {10.f, -8.f}};
            if (corner) p.gates = {{0, 10.f, 1.2f, false, 0.f, true}, {1, 0.f, 1.f}};
            else p.gates = {{0, 3.f, 3.f, true}, {0, 5.05f, 1.f}};
            const auto fence = Fence::create(p);
            REQUIRE(fence->params().gates.size() == 2);
            const auto all = leaves(*fence);
            Object3D* pair[] = {all[all.size() - 2], all.back()};
            const Vector2 a(pair[0]->position.x, pair[0]->position.z), b(pair[1]->position.x, pair[1]->position.z);
            const Vector2 middle = (a + b) * 0.5f, across = (b - a) * (1.f / a.distanceTo(b));
            const float shut[] = {pair[0]->rotation.y, pair[1]->rotation.y};
            for (int step = 0; step <= 20; ++step) {
                for (std::size_t i = 0; i < 2; ++i) fence->swing(i, static_cast<float>(step) / 20.f);
                for (std::size_t k = 0; k < 2; ++k) {
                    // How far it comes over the line halfway between the hinges.
                    float over = -9.f;
                    eachTriangle(*pair[k], [&](const std::string&, const Vector3& u, const Vector3& v, const Vector3& w) {
                        for (const auto& each : {u, v, w}) over = std::max(over, (k == 0 ? 1.f : -1.f) * (Vector2(each.x, each.z) - middle).dot(across));
                    });
                    CHECK(over < -0.01f);
                }
            }
            for (std::size_t k = 0; k < 2; ++k) CHECK(std::abs(pair[k]->rotation.y - shut[k]) * math::RAD2DEG > (corner ? 50.f : 88.f));
        }
    }
}

TEST_CASE("the colliders are where the fence is, and as large") {

    for (const auto style : styles()) {
        const auto fence = Fence::create(gated(style, 0.6f));
        const auto boxes = fence->colliders();
        std::vector<Vector3> points;
        eachTriangle(*fence, [&](const std::string& name, const Vector3& a, const Vector3& b, const Vector3& c) {
            if (name == "fence" || name == "bars" || name == "rings" || name == "wires") points.insert(points.end(), {a, b, c});
        });
        const bool crooked = style == Style::Roundpole;
        INFO("style " << static_cast<int>(style));

        float smaller = 0.f;
        for (const auto& box : boxes) {
            const auto in = filled(box, points);
            const Vector3 low = in.min() + box.size * 0.5f, high = box.size * 0.5f - in.max();
            smaller = std::max({smaller, float(low.x), float(low.y), float(low.z), float(high.x), float(high.y), float(high.z)});
        }
        CHECK(smaller < (crooked ? 0.06f : 0.003f));

        // What is above the ground and in none: fittings, braces, caps, and the ends of a skigard's stakes and poles.
        float beside = 0.f, over = 0.f;
        for (std::size_t i = 0; i < points.size(); i += 5) {
            if (points[i].y < 0.f) continue;
            Vector3 nearest(9.f, 9.f, 9.f);
            for (const auto& box : boxes) {
                Vector3 out = within(box, points[i]);
                for (unsigned int n = 0; n < 3; ++n) out[n] = std::max(std::abs(out[n]) - 0.5f * box.size[n], 0.f);
                if (out.length() < nearest.length()) nearest = out;
            }
            beside = std::max(beside, std::hypot(nearest.x, nearest.z));
            over = std::max(over, float(nearest.y));
        }
        CHECK(beside < (crooked ? 0.17f : 0.055f));
        CHECK(over < (crooked ? 0.35f : 0.08f));
    }
}

TEST_CASE("the colliders of parameters are those of the fence they give, and a gate takes its own along") {

    for (const auto style : styles()) {
        INFO("style " << static_cast<int>(style));
        auto plot = Params::plot(style, 7.f, 5.f);
        plot.gates = {{0, 0.f, 1.f, false, 1.f}, {1, 5.f, 1.4f, true, 0.6f}, {2, 3.f, 1.f, false, 0.f, true}};
        for (const auto& p : {gated(style), gated(style, 0.6f), plot}) CHECK(apart(Fence::colliders(p), Fence::create(p)->colliders()) < 1e-5f);

        const auto fence = Fence::create(gated(style));
        for (std::size_t i = 0; i < 4; ++i) fence->swing(i, 0.6f);
        CHECK(apart(fence->colliders(), Fence::colliders(gated(style, 0.6f))) < 1e-5f);
        CHECK(apart(fence->colliders(), Fence::colliders(gated(style))) > 0.3f);
    }
}

TEST_CASE("an iron fence stores one bar and one ring for all it has") {

    auto p = Params::of(Style::Iron);
    p.path = {{0.f, 0.f}, {40.f, 0.f}};
    const auto fence = Fence::create(p);
    int stored = 0, drawn = 0;
    fence->traverseType<Mesh>([&](Mesh& mesh) { stored += mesh.geometry()->getAttribute<float>("position")->count(); });
    eachTriangle(*fence, [&](const std::string&, const Vector3&, const Vector3&, const Vector3&) { ++drawn; });
    INFO(stored << " vertices, " << drawn << " triangles");
    CHECK(drawn > 100000);
    CHECK(stored < 40000);
}

TEST_CASE("the same parameters give the same fence, and another seed another one") {

    const auto colours = [](Object3D& object) {
        std::vector<float> out;
        object.traverseType<Mesh>([&](Mesh& mesh) {
            for (const auto* name : {"position", "color"}) {
                if (!mesh.geometry()->hasAttribute(name)) continue;
                const auto& from = mesh.geometry()->getAttribute<float>(name)->array();
                out.insert(out.end(), from.begin(), from.end());
            }
            if (auto* many = mesh.as<InstancedMesh>()) {
                const auto& places = many->instanceMatrix()->array();
                out.insert(out.end(), places.begin(), places.end());
            }
        });
        return out;
    };
    for (const auto style : styles()) {
        auto p = gated(style, 0.4f);
        const auto once = colours(*Fence::create(p)), again = colours(*Fence::create(p));
        CHECK(once == again);
        p.seed = 4;
        const bool wooden = style != Style::Iron && style != Style::ChainLink;
        CHECK((once != colours(*Fence::create(p))) == wooden);
    }
}
