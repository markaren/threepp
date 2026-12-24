// MatrixWorldWalk::update is updateMatrixWorld() of a scene, from a list of its nodes. Whatever happens to the scene
// between two frames, it must leave every matrix of it as the recursion does, bit for bit: two copies of one scene are
// edited alike, one is updated by each, and all their matrices are compared after every frame.

#include "threepp/core/MatrixWorldWalk.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/lights/PointLight.hpp"
#include "threepp/lights/SpotLight.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/scenes/Scene.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace threepp;

namespace {

    // Takes children in while it is updated, as an AsyncGroup does when its
    // model has loaded.
    class Loader: public Group {
    public:
        int due = 0;

        void updateMatrixWorld(bool force = false) override {
            for (; due > 0; --due) {
                auto child = Group::create();
                child->position.x = float(due);
                add(child);
            }
            Group::updateMatrixWorld(force);
        }
    };

    struct Copy {
        std::shared_ptr<Scene> scene = Scene::create();
        std::vector<std::shared_ptr<Object3D>> nodes;// by the order they were made in

        std::shared_ptr<Object3D> make(unsigned kind) {
            switch (kind % 8u) {
                case 0: return Group::create();
                case 1: return Object3D::create();
                case 2: return PointLight::create(Color(0xffffff));
                case 3: return SpotLight::create(Color(0xffffff));
                case 4: return PerspectiveCamera::create();
                case 5: return std::make_shared<Loader>();
                default: return Mesh::create();
            }
        }
        Object3D& at(size_t i) { return i == 0u ? static_cast<Object3D&>(*scene) : *nodes[i - 1u]; }
        [[nodiscard]] size_t size() const { return nodes.size() + 1u; }
    };

    void compare(const Object3D& a, const Object3D& b) {
        REQUIRE(a.children.size() == b.children.size());
        REQUIRE(std::memcmp(a.matrix->elements.data(), b.matrix->elements.data(), sizeof(a.matrix->elements)) == 0);
        REQUIRE(std::memcmp(a.matrixWorld->elements.data(), b.matrixWorld->elements.data(), sizeof(a.matrixWorld->elements)) == 0);
        REQUIRE(a.matrixWorldNeedsUpdate == b.matrixWorldNeedsUpdate);
        for (size_t i = 0; i < a.children.size(); ++i) compare(*a.children[i], *b.children[i]);
    }

    // One random edit, the same in both copies: `what`, or any.
    void edit(Copy (&copies)[2], std::mt19937& rng, int which = -1) {
        const unsigned what = which < 0 ? rng() % 16u : unsigned(which), kind = rng();
        const size_t node = rng() % copies[0].size(), other = rng() % copies[0].size();
        const float v = float(rng() % 1000u) * 0.01f - 5.f;
        for (Copy& c : copies) {
            Object3D& o = c.at(node);
            switch (what) {
                case 0: {
                    auto made = c.make(kind);
                    made->position.set(v, 1.f, -v);
                    o.add(made);
                    c.nodes.push_back(made);
                    break;
                }
                case 1:
                    if (node != 0u) o.removeFromParent();
                    break;
                case 2: {
                    // Back in, or somewhere else: not below itself.
                    Object3D& to = c.at(other);
                    bool below = node == 0u;
                    for (const Object3D* p = &to; p; p = p->parent) below = below || p == &o;
                    if (!below) to.add(c.nodes[node - 1u]);
                    break;
                }
                case 3: o.matrixAutoUpdate = !o.matrixAutoUpdate; break;
                case 4: o.matrix->makeTranslation(v, v, 2.f); break;
                case 5: o.matrixWorldNeedsUpdate = true; break;
                case 6: o.visible = !o.visible; break;
                case 7: o.updateMatrixWorld(true); break;
                case 8:
                    if (auto* loader = dynamic_cast<Loader*>(&o)) loader->due = 1 + int(kind % 3u);
                    break;
                case 9: o.rotation.y = v; break;
                case 10: o.quaternion.set(0.f, 0.6f, 0.f, 0.8f); break;
                case 11: o.scale.set(1.f, v, 1.f); break;
                default: o.position.y = v; break;
            }
        }
    }

}// namespace

TEST_CASE("the matrix walk leaves what updateMatrixWorld leaves") {
    for (unsigned seed = 0; seed < 60; ++seed) {
        CAPTURE(seed);
        std::mt19937 rng(seed);
        Copy copies[2];
        MatrixWorldWalk walk;
        for (int k = 0; k < 40; ++k) edit(copies, rng, 0);// a tree of 40 nodes
        for (int k = 0; k < 20; ++k) edit(copies, rng);
        for (int frame = 0; frame < 60; ++frame) {
            CAPTURE(frame);
            // Any edits on one frame in five; then a quiet one, for the list to
            // be made, and three with edits that leave the tree as it is (but
            // for what a Loader takes in while it is updated).
            if (frame % 5 == 0)
                for (unsigned k = rng() % 4u; k > 0u; --k) edit(copies, rng);
            else if (frame % 5 != 1)
                for (unsigned k = rng() % 6u; k > 0u; --k) edit(copies, rng, 3 + int(rng() % 13u));
            walk.update(*copies[0].scene);
            copies[1].scene->updateMatrixWorld();
            compare(*copies[0].scene, *copies[1].scene);
        }
    }
}

TEST_CASE("the matrix walk lets go of the children a moved-from object lost") {
    // The scene owns the object, so it stays where it is and the new one takes its children along: they are out of the
    // scene, and gone with the new one.
    Scene scene;
    auto source = Group::create();
    source->add(Group::create());
    scene.add(source);
    MatrixWorldWalk walk;
    for (int i = 0; i < 3; ++i) walk.update(scene);
    const auto before = scene.structureVersion();
    Object3D* child = source->children.front();
    {
        const Object3D taken(std::move(static_cast<Object3D&>(*source)));
        CHECK(scene.structureVersion() != before);
        CHECK(source->children.empty());
        REQUIRE(taken.children.size() == 1u);
        child->position.x = 1.f;
        walk.update(scene);
        walk.update(scene);
        CHECK(child->matrixWorld->elements[12] == 0.f);// not the scene's to update
    }
    walk.update(scene);
}

TEST_CASE("one matrix walk may serve several scenes") {
    MatrixWorldWalk walk;
    auto a = Scene::create(), b = Scene::create();
    auto inA = Group::create(), inB = Group::create();
    a->add(inA);
    b->add(inB);
    for (int frame = 1; frame < 8; ++frame) {
        inA->position.x = float(frame);
        inB->position.x = float(-frame);
        for (int again = 0; again < frame % 3; ++again) walk.update(*a);
        walk.update(*a);
        walk.update(*b);
        CHECK(inA->matrixWorld->elements[12] == float(frame));
        CHECK(inB->matrixWorld->elements[12] == float(-frame));
    }
    // A scene at a freed one's address is another scene.
    for (int k = 0; k < 20; ++k) {
        auto c = Scene::create();
        auto inC = Group::create();
        c->add(inC);
        for (int frame = 0; frame < 3; ++frame) {
            inC->position.z = float(k * 10 + frame);
            walk.update(*c);
            CHECK(inC->matrixWorld->elements[14] == float(k * 10 + frame));
        }
    }
}
