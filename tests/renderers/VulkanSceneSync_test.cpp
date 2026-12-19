// Every edit of a scene is drawn as a renderer that walks the scene anew draws it.
//
// The Vulkan renderer keeps its own copy of the scene and brings it up to date
// by one of several paths: a check of the recorded nodes, a replay of the walk,
// an edit of the entry slots, or a rebuild. Each edit below is made on a settled
// scene, alone and together with a mesh or a line added in the same frame (which
// sends the frame down the other paths), and what the camera then sees is
// compared with what the same renderer makes of the scene after it has drawn
// another one and come back: the G-buffer for the raster side and, where the
// device traces rays, a grid of lidar beams for the acceleration structure.

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/LineBasicMaterial.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/PointsMaterial.hpp"
#include "threepp/extras/vegetation/GrassTiles.hpp"
#include "threepp/objects/Bone.hpp"
#include "threepp/objects/GrassMesh.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/ParticleField.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/Skeleton.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "vulkan_test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr int kW = 96, kH = 96;
    constexpr int kRays = 48;// lidar beams along each axis of the view

    // `inverted` swaps the dark and light cells: as different a map as there is
    // with the same edges.
    std::shared_ptr<Texture> checker(int cells, unsigned char low, bool inverted = false) {
        constexpr int N = 16;
        std::vector<unsigned char> data(N * N * 4, 255);
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x)
                if (((x * cells / N) + (y * cells / N)) % 2 == (inverted ? 0 : 1))
                    for (int c = 0; c < 3; ++c) data[(y * N + x) * 4 + c] = low;
        Image img{std::move(data), N, N, 0};
        auto tex = Texture::create(img);
        tex->format = Format::RGBA;
        tex->colorSpace = ColorSpace::sRGB;
        tex->needsUpdate();
        return tex;
    }

    std::shared_ptr<MeshStandardMaterial> paint(unsigned int hex) {
        auto m = MeshStandardMaterial::create();
        m->color = Color(hex);
        m->roughness = 1.f;
        return m;
    }

    // What an edit works on. The subject is left of centre, the witness right
    // of it; either may be replaced by a case's setup.
    struct Stage {
        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Group> group = Group::create();
        std::shared_ptr<Mesh> subject;
        std::shared_ptr<Mesh> witness;
        std::shared_ptr<InstancedMesh> instances;
        std::shared_ptr<SkinnedMesh> skinned;
        std::shared_ptr<Bone> bone;
        std::shared_ptr<GrassMesh> grass;
        std::shared_ptr<ParticleField> field;
        std::shared_ptr<DataTexture> tetNodes;
        std::shared_ptr<MeshStandardMaterial> material = paint(0xff4020);
        std::shared_ptr<BufferGeometry> geometry = PlaneGeometry::create(1.6f, 1.6f, 2, 2);

        Stage() {
            scene->background = Color(0x000000);
            scene->add(group);
        }

        void addSubject() {
            subject = Mesh::create(geometry, material);
            subject->position.x = -1.f;
            group->add(subject);
        }

        // The subject as a SkinnedMesh that follows one bone.
        void addSkinned(bool bound = true) {
            geometry->translate(-1.f, 0.f, 0.f);
            const int n = geometry->getAttribute<float>("position")->count();
            std::vector<float> indices(n * 4, 0.f), weights(n * 4, 0.f);
            for (int i = 0; i < n; ++i) weights[i * 4] = 1.f;
            geometry->setAttribute("skinIndex", FloatBufferAttribute::create(std::move(indices), 4));
            geometry->setAttribute("skinWeight", FloatBufferAttribute::create(std::move(weights), 4));
            skinned = SkinnedMesh::create(geometry, material);
            group->add(skinned);
            bone = Bone::create();
            bone->position.x = -1.f;
            scene->add(bone);
            scene->updateMatrixWorld(true);
            if (bound) bind();
        }

        void bind() {
            Matrix4 inverse(*bone->matrixWorld);
            inverse.invert();
            skinned->bind(Skeleton::create({bone}, {inverse}), Matrix4());
        }

        // Seven blades as tall as the view, still (no wind).
        static std::shared_ptr<BufferGeometry> blades(float height) {
            std::vector<vegetation::GrassBlade> list;
            for (int i = 0; i < 7; ++i) {
                vegetation::GrassBlade b;
                b.position.set(-2.f + 0.35f * static_cast<float>(i), -1.4f, 0.f);
                b.scale.set(1.f, height, 1.f);
                list.push_back(b);
            }
            vegetation::GrassBladeStyle style;
            style.halfWidthBase = 0.2f;
            return vegetation::buildGrassGeometry(list, style);
        }

        void addGrass() {
            material->side = Side::Double;
            grass = GrassMesh::create(blades(2.4f), material);
            grass->params.windStrength = 0.f;
            group->add(grass);
        }

        // A plane held in one tetrahedron, as a PhysX soft body's visual mesh
        // is: the nodes in world space in a float texture, each vertex a
        // barycentric blend of them.
        void addTet(bool skinned = true) {
            const std::vector<Vector3> rest{{-3.f, -2.f, 0.f}, {1.f, -2.f, 0.f}, {-1.f, 3.f, 0.f}, {-1.f, 0.f, 2.f}};
            geometry->translate(-1.f, 0.f, 0.f);
            auto* p = geometry->getAttribute<float>("position");
            std::vector<float> indices, weights, inv0, inv1, inv2;
            Matrix3 dr;
            const Vector3 e1 = rest[1] - rest[0], e2 = rest[2] - rest[0], e3 = rest[3] - rest[0];
            dr.set(e1.x, e2.x, e3.x, e1.y, e2.y, e3.y, e1.z, e2.z, e3.z);
            dr.invert();
            const auto& e = dr.elements;
            for (int i = 0; i < p->count(); ++i) {
                const float b = (p->getY(i) + 2.f) / 5.f;
                const float a = (p->getX(i) + 3.f - 2.f * b) / 4.f;
                indices.insert(indices.end(), {0.f, 1.f, 2.f, 3.f});
                weights.insert(weights.end(), {1.f - a - b, a, b, 0.f});
                inv0.insert(inv0.end(), {e[0], e[1], e[2]});
                inv1.insert(inv1.end(), {e[3], e[4], e[5]});
                inv2.insert(inv2.end(), {e[6], e[7], e[8]});
            }
            geometry->setAttribute("tetIndex", FloatBufferAttribute::create(std::move(indices), 4));
            geometry->setAttribute("tetWeight", FloatBufferAttribute::create(std::move(weights), 4));
            geometry->setAttribute("tetRestInv0", FloatBufferAttribute::create(std::move(inv0), 3));
            geometry->setAttribute("tetRestInv1", FloatBufferAttribute::create(std::move(inv1), 3));
            geometry->setAttribute("tetRestInv2", FloatBufferAttribute::create(std::move(inv2), 3));
            tetNodes = DataTexture::create<float>(4, 2, 2);
            tetNodes->type = Type::Float;
            auto& data = tetNodes->image().data<float>();
            for (size_t n = 0; n < 4; ++n) {
                data[n * 4 + 0] = rest[n].x;
                data[n * 4 + 1] = rest[n].y;
                data[n * 4 + 2] = rest[n].z;
                data[n * 4 + 3] = 1.f;
            }
            tetNodes->needsUpdate();
            material->tetTexture = tetNodes;
            material->tetTextureSize = 2;
            material->tetSkinning = skinned;
            subject = Mesh::create(geometry, material);
            group->add(subject);
        }

        // The nodes moved, as a simulation step moves them.
        void moveTet(float dx, float dy) {
            auto& data = tetNodes->image().data<float>();
            for (size_t n = 0; n < 4; ++n) {
                data[n * 4 + 0] += dx;
                data[n * 4 + 1] += dy * (n == 2 ? 1.f : 0.2f);
            }
            tetNodes->needsUpdate();
        }

        // Five boxes that a particle field draws at its particles.
        void addField(std::uint32_t live = 5) {
            ParticleField::Config cfg{};
            cfg.capacity = 5;
            cfg.ownership = ParticleField::Ownership::HostRing;
            cfg.wSemantic = ParticleField::WSemantic::Radius;
            cfg.uniformRadius = 0.25f;
            field = ParticleField::create(cfg);
            field->setMeshRepr(BoxGeometry::create(0.5f, 0.5f, 0.5f), material);
            submitField(0.f);
            field->setLiveCount(live);
            scene->add(field);
        }

        void submitField(float lift) {
            std::vector<float> pos;
            for (int i = 0; i < 5; ++i)
                pos.insert(pos.end(), {-2.f + 0.5f * static_cast<float>(i), -1.f + 0.45f * static_cast<float>(i) + lift,
                                       0.f, 0.25f});
            field->submit(pos.data(), 5);
        }

        void addMorphed() {
            auto* p = geometry->getAttribute<float>("position");
            std::vector<float> target;
            for (int i = 0; i < p->count(); ++i)
                target.insert(target.end(), {p->getX(i) * 0.4f, p->getY(i) * 0.4f, 0.f});
            geometry->getOrCreateMorphAttribute("position")->emplace_back(
                    FloatBufferAttribute::create(std::move(target), 3));
            addSubject();
            subject->morphTargetInfluences() = {0.f};
        }

        void addInstances(int count, int capacity) {
            instances = InstancedMesh::create(PlaneGeometry::create(0.6f, 0.6f), material, capacity);
            Matrix4 m;
            for (int i = 0; i < capacity; ++i) {
                m.makeTranslation(-1.5f + 0.75f * static_cast<float>(i % 3),
                                  0.8f - 0.75f * static_cast<float>(i / 3), 0.f);
                instances->setMatrixAt(i, m);
            }
            instances->setCount(count);
            group->add(instances);
        }
    };

    struct Edit {
        const char* name;
        std::function<void(Stage&)> setup;// null: the plain subject
        std::function<void(Stage&)> edit;
    };

    std::shared_ptr<BufferGeometry> smaller() { return PlaneGeometry::create(0.7f, 0.7f); }

    std::vector<Edit> edits() {
        const auto plain = [](Stage& s) { s.addSubject(); };
        const auto mapped = [](Stage& s) {
            s.material->map = checker(2, 20);
            s.addSubject();
        };
        std::vector<Edit> out;
        const auto add = [&](const char* name, std::function<void(Stage&)> setup, std::function<void(Stage&)> edit) {
            out.push_back({name, std::move(setup), std::move(edit)});
        };

        add("position", plain, [](Stage& s) { s.subject->position.y = 0.8f; });
        add("parent position", plain, [](Stage& s) { s.group->position.y = 0.8f; });
        add("scale", plain, [](Stage& s) { s.subject->scale.set(0.5f, 0.5f, 1.f); });
        add("hide", plain, [](Stage& s) { s.subject->visible = false; });
        add("show", [](Stage& s) { s.addSubject(); s.subject->visible = false; },
            [](Stage& s) { s.subject->visible = true; });
        add("hide parent", plain, [](Stage& s) { s.group->visible = false; });
        add("hide material", plain, [](Stage& s) { s.material->visible = false; });
        add("colour", plain, [](Stage& s) {
            s.material->color = Color(0x2060ff);
            s.material->needsUpdate();
        });
        add("colour, unmarked", plain, [](Stage& s) { s.material->color = Color(0x2060ff); });
        add("map added", plain, [](Stage& s) {
            s.material->map = checker(2, 20);
            s.material->needsUpdate();
        });
        add("map swapped", mapped, [](Stage& s) {
            s.material->map = checker(1, 20);
            s.material->needsUpdate();
        });
        add("map removed", mapped, [](Stage& s) {
            s.material->map = nullptr;
            s.material->needsUpdate();
        });
        add("map repeat", mapped, [](Stage& s) {
            s.material->map->repeat.set(0.5f, 0.5f);
            s.material->map->wrapS = s.material->map->wrapT = TextureWrapping::Repeat;
            s.material->map->needsUpdate();
        });
        add("detail map added", plain, [](Stage& s) {
            s.material->detailMap = checker(2, 20);
            s.material->detailRepeat = 1.f;
            s.material->detailStrength = 1.f;
            s.material->needsUpdate();
        });
        add("material replaced", plain, [](Stage& s) { s.subject->setMaterial(paint(0x20ff60)); });
        add("geometry replaced", plain, [](Stage& s) { s.subject->setGeometry(smaller()); });
        add("mesh copy", plain, [](Stage& s) {
            auto other = Mesh::create(smaller(), paint(0x20ff60));
            other->position.x = -1.f;
            s.subject->copy(*other, false);
        });
        add("positions edited", plain, [](Stage& s) {
            auto* p = s.geometry->getAttribute<float>("position");
            for (int i = 0; i < p->count(); ++i) p->setXY(i, p->getX(i) * 0.5f, p->getY(i) * 0.5f);
            p->needsUpdate();
            s.geometry->computeBoundingSphere();
        });
        add("positions replaced", plain, [](Stage& s) {
            std::vector<float> data;
            for (int y = 0; y < 3; ++y)
                for (int x = 0; x < 3; ++x)
                    data.insert(data.end(), {0.35f * static_cast<float>(x - 1), 0.35f * static_cast<float>(1 - y), 0.f});
            s.geometry->setAttribute("position", FloatBufferAttribute::create(std::move(data), 3));
            s.geometry->computeBoundingSphere();
        });
        add("index replaced", plain, [](Stage& s) {
            s.geometry->setIndex(std::vector<unsigned int>{0, 3, 1, 3, 4, 1});
        });
        add("draw range", plain, [](Stage& s) { s.geometry->setDrawRange(0, 6); });
        add("vertex colours", [](Stage& s) {
            const int n = s.geometry->getAttribute<float>("position")->count();
            std::vector<float> data;
            for (int i = 0; i < n; ++i) data.insert(data.end(), {0.f, 1.f, 1.f});
            s.geometry->setAttribute("color", FloatBufferAttribute::create(std::move(data), 3));
            s.addSubject();
        }, [](Stage& s) {
            s.material->vertexColors = true;
            s.material->needsUpdate();
        });
        add("wireframe", plain, [](Stage& s) {
            s.material->wireframe = true;
            s.material->needsUpdate();
        });
        add("side", [](Stage& s) { s.addSubject(); s.subject->rotation.y = math::PI; }, [](Stage& s) {
            s.material->side = Side::Double;
            s.material->needsUpdate();
        });
        add("mesh added", plain, [](Stage& s) {
            auto m = Mesh::create(smaller(), paint(0x20ff60));
            m->position.set(-1.f, 1.3f, 0.f);
            s.group->add(m);
        });
        add("mesh removed", plain, [](Stage& s) { s.subject->removeFromParent(); });
        add("reparented", plain, [](Stage& s) {
            auto g = Group::create();
            g->position.y = 0.8f;
            s.scene->add(g);
            g->add(s.subject);
        });
        add("removed and remade", plain, [](Stage& s) {
            s.subject->removeFromParent();
            s.subject.reset();
            s.geometry = smaller();
            s.material = paint(0x20ff60);
            s.addSubject();
        });
        add("shared geometry, one replaced", [](Stage& s) {
            s.addSubject();
            auto twin = Mesh::create(s.geometry, s.material);
            twin->position.set(0.6f, -1.2f, 0.f);
            twin->scale.set(0.5f, 0.5f, 1.f);
            s.group->add(twin);
        }, [](Stage& s) { s.subject->setGeometry(smaller()); });
        add("instance matrix", [](Stage& s) { s.addInstances(4, 6); }, [](Stage& s) {
            Matrix4 m;
            m.makeTranslation(0.f, -1.4f, 0.f);
            s.instances->setMatrixAt(0, m);
            s.instances->instanceMatrix()->needsUpdate();
        });
        add("instance count up", [](Stage& s) { s.addInstances(2, 6); },
            [](Stage& s) { s.instances->setCount(6); });
        add("instance count down", [](Stage& s) { s.addInstances(6, 6); },
            [](Stage& s) { s.instances->setCount(2); });
        add("instance colours added", [](Stage& s) { s.addInstances(4, 6); }, [](Stage& s) {
            for (int i = 0; i < 6; ++i) s.instances->setColorAt(i, Color(0x2060ff));
            s.instances->instanceColor()->needsUpdate();
        });
        add("instance colour edited", [](Stage& s) {
            s.addInstances(4, 6);
            for (int i = 0; i < 6; ++i) s.instances->setColorAt(i, Color(0xffffff));
        }, [](Stage& s) {
            s.instances->setColorAt(0, Color(0x2060ff));
            s.instances->instanceColor()->needsUpdate();
        });
        const auto morphed = [](Stage& s) { s.addMorphed(); };
        add("morph weight", morphed, [](Stage& s) { s.subject->morphTargetInfluences()[0] = 1.f; });
        add("morphed geometry replaced", morphed, [](Stage& s) { s.subject->setGeometry(smaller()); });
        add("morphed mesh removed", morphed, [](Stage& s) { s.subject->removeFromParent(); });
        const auto skinned = [](Stage& s) { s.addSkinned(); };
        add("bone moved", skinned, [](Stage& s) { s.bone->position.y = 0.8f; });
        add("skinned geometry replaced", skinned, [](Stage& s) { s.skinned->setGeometry(smaller()); });
        add("skinned mesh removed", skinned, [](Stage& s) { s.skinned->removeFromParent(); });
        add("skinned mesh added", plain, [](Stage& s) {
            s.subject->removeFromParent();
            s.geometry = smaller();
            s.addSkinned();
        });
        add("skeleton bound later", [](Stage& s) { s.addSkinned(false); }, [](Stage& s) {
            s.bind();
            s.bone->position.y = 0.8f;
        });
        add("detail map swapped", [](Stage& s) {
            s.material->detailMap = checker(2, 20);
            s.material->detailRepeat = 1.f;
            s.material->detailStrength = 1.f;
            s.addSubject();
        }, [](Stage& s) {
            s.material->detailMap = checker(2, 20, true);
            s.material->needsUpdate();
        });
        add("detail normal map swapped", [](Stage& s) {
            s.material->detailNormalMap = checker(2, 20);
            s.material->detailRepeat = 1.f;
            s.material->detailNormalScale = 1.f;
            s.addSubject();
        }, [](Stage& s) {
            s.material->detailNormalMap = checker(2, 20, true);
            s.material->needsUpdate();
        });
        add("displacement map added", [](Stage& s) {
            s.geometry = PlaneGeometry::create(1.6f, 1.6f, 16, 16);
            s.addSubject();
        }, [](Stage& s) {
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 0.6f;
            s.material->needsUpdate();
        });
        add("displacement scale", [](Stage& s) {
            s.geometry = PlaneGeometry::create(1.6f, 1.6f, 16, 16);
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 0.2f;
            s.addSubject();
        }, [](Stage& s) { s.material->displacementScale = 1.2f; });
        add("displacement map removed", [](Stage& s) {
            s.geometry = PlaneGeometry::create(1.6f, 1.6f, 16, 16);
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 1.2f;
            s.addSubject();
        }, [](Stage& s) {
            s.material->displacementMap = nullptr;
            s.material->needsUpdate();
        });
        add("turned transparent overlay", [](Stage& s) {
            s.subject = Mesh::create(s.geometry, MeshBasicMaterial::create());
            s.subject->position.x = -1.f;
            s.group->add(s.subject);
        }, [](Stage& s) {
            s.subject->material()->transparent = true;
            s.subject->material()->needsUpdate();
        });
        add("turned opaque again", [](Stage& s) {
            auto m = MeshBasicMaterial::create();
            m->transparent = true;
            s.subject = Mesh::create(s.geometry, m);
            s.subject->position.x = -1.f;
            s.group->add(s.subject);
        }, [](Stage& s) {
            s.subject->material()->transparent = false;
            s.subject->material()->needsUpdate();
        });
        add("wireframe off", [](Stage& s) {
            s.material->wireframe = true;
            s.addSubject();
        }, [](Stage& s) {
            s.material->wireframe = false;
            s.material->needsUpdate();
        });
        add("sensor-only layer", plain, [](Stage& s) { s.subject->layers.set(VulkanRenderer::kSensorOnlyLayer); });
        // A deformer changing layer is not taken by the delta, which leaves
        // it to the compare of the fingerprints.
        add("sensor-only layer, morphed", [](Stage& s) { s.addMorphed(); },
            [](Stage& s) { s.subject->layers.set(VulkanRenderer::kSensorOnlyLayer); });
        add("sensor-only layer, skinned", [](Stage& s) { s.addSkinned(); },
            [](Stage& s) { s.skinned->layers.set(VulkanRenderer::kSensorOnlyLayer); });
        add("back from the sensor-only layer, tet", [](Stage& s) {
            s.addTet();
            s.subject->layers.set(VulkanRenderer::kSensorOnlyLayer);
        }, [](Stage& s) { s.subject->layers.set(0); });
        add("alpha test", [](Stage& s) {
            auto tex = checker(2, 20);
            auto& data = tex->image().data<unsigned char>();
            for (size_t i = 0; i < data.size(); i += 4)
                if (data[i] < 128) data[i + 3] = 0;
            s.material->map = tex;
            s.addSubject();
        }, [](Stage& s) {
            s.material->alphaTest = 0.5f;
            s.material->needsUpdate();
        });
        add("normals edited", plain, [](Stage& s) {
            auto* n = s.geometry->getAttribute<float>("normal");
            for (int i = 0; i < n->count(); ++i) n->setXYZ(i, 0.7f, 0.f, 0.7f);
            n->needsUpdate();
        });
        add("uvs edited", mapped, [](Stage& s) {
            auto* uv = s.geometry->getAttribute<float>("uv");
            for (int i = 0; i < uv->count(); ++i) uv->setXY(i, uv->getX(i) * 0.4f, uv->getY(i) * 0.4f);
            uv->needsUpdate();
        });
        add("vertex count changed", plain, [](Stage& s) {
            s.geometry->setAttribute("position", FloatBufferAttribute::create(
                    std::vector<float>{-0.8f, -0.8f, 0.f, 0.8f, -0.8f, 0.f, 0.f, 0.5f, 0.f}, 3));
            s.geometry->setAttribute("normal", FloatBufferAttribute::create(
                    std::vector<float>{0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f}, 3));
            s.geometry->setAttribute("uv", FloatBufferAttribute::create(std::vector<float>{0, 0, 1, 0, 0.5f, 1}, 2));
            s.geometry->setIndex(std::vector<unsigned int>{0, 1, 2});
            s.geometry->computeBoundingSphere();
        });
        add("instanced mesh added", plain, [](Stage& s) {
            s.subject->removeFromParent();
            s.addInstances(4, 6);
        });
        add("instanced mesh removed", [](Stage& s) { s.addInstances(4, 6); },
            [](Stage& s) { s.instances->removeFromParent(); });
        add("instanced mesh hidden", [](Stage& s) { s.addInstances(4, 6); },
            [](Stage& s) { s.instances->visible = false; });
        add("instanced mesh moved", [](Stage& s) { s.addInstances(4, 6); },
            [](Stage& s) { s.instances->position.y = -0.6f; });
        add("instanced geometry replaced", [](Stage& s) { s.addInstances(4, 6); },
            [](Stage& s) { s.instances->setGeometry(PlaneGeometry::create(0.2f, 0.2f)); });
        add("instanced material replaced", [](Stage& s) { s.addInstances(4, 6); },
            [](Stage& s) { s.instances->setMaterial(paint(0x20ff60)); });
        add("instanced count from zero", [](Stage& s) { s.addInstances(0, 6); },
            [](Stage& s) { s.instances->setCount(5); });
        add("instanced count to zero", [](Stage& s) { s.addInstances(5, 6); },
            [](Stage& s) { s.instances->setCount(0); });
        add("instances over a removed mesh", [](Stage& s) {
            s.addSubject();
            s.addInstances(2, 6);
        }, [](Stage& s) {
            s.subject->removeFromParent();
            s.instances->setCount(6);
        });
        add("resident, then hidden", plain, [](Stage& s) {
            s.subject->resident = true;
            s.subject->visible = false;
        });
        // Two meshes on one displaced geometry: its record is shared, so an
        // edit of the displacement has to reach both.
        const auto pair = [](Stage& s, bool mapped) {
            s.geometry = PlaneGeometry::create(1.1f, 1.1f, 8, 8);
            if (mapped) s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 0.3f;
            s.addSubject();
            auto twin = Mesh::create(s.geometry, s.material);
            twin->position.set(0.5f, 0.9f, 0.f);
            s.group->add(twin);
        };
        add("shared displacement scale", [pair](Stage& s) { pair(s, true); },
            [](Stage& s) { s.material->displacementScale = 1.2f; });
        add("shared displacement added", [pair](Stage& s) { pair(s, false); }, [](Stage& s) {
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 1.2f;
            s.material->needsUpdate();
        });
        add("shared displacement, one hidden", [pair](Stage& s) { pair(s, true); }, [](Stage& s) {
            s.material->displacementScale = 1.2f;
            s.subject->visible = false;
        });
        add("shared displacement, one removed", [pair](Stage& s) { pair(s, true); }, [](Stage& s) {
            s.material->displacementScale = 1.2f;
            s.subject->removeFromParent();
        });
        add("displacement added, other shown", [](Stage& s) {
            s.geometry = PlaneGeometry::create(1.6f, 1.6f, 8, 8);
            s.addSubject();
            s.witness->material()->visible = false;
        }, [](Stage& s) {
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 0.8f;
            s.material->needsUpdate();
            s.witness->material()->visible = true;
        });
        add("shared displacement added, a geometry swapped", [pair](Stage& s) { pair(s, false); }, [](Stage& s) {
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 1.2f;
            s.material->needsUpdate();
            s.witness->setGeometry(BoxGeometry::create(0.5f, 0.5f, 0.5f));
        });
        add("displacement added, a geometry swapped", [](Stage& s) {
            s.geometry = PlaneGeometry::create(1.6f, 1.6f, 8, 8);
            s.addSubject();
        }, [](Stage& s) {
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 0.8f;
            s.material->needsUpdate();
            s.witness->setGeometry(BoxGeometry::create(0.5f, 0.5f, 0.5f));
        });
        add("displacement removed, a geometry swapped", [pair](Stage& s) {
            pair(s, true);
            s.material->displacementScale = 1.2f;
        }, [](Stage& s) {
            s.material->displacementMap = nullptr;
            s.material->needsUpdate();
            s.witness->setGeometry(BoxGeometry::create(0.5f, 0.5f, 0.5f));
        });
        // Terrain splat maps and the detail normal map: not in the fingerprint's
        // texture set, so only the material watch can see them change.
        const auto splat = [](unsigned char r, unsigned char g) {
            std::vector<unsigned char> data(4 * 4 * 4, 0);
            for (size_t i = 0; i < data.size(); i += 4) {
                data[i] = r;
                data[i + 1] = g;
                data[i + 3] = 0;
            }
            Image img{std::move(data), 4, 4, 0};
            auto tex = Texture::create(img);
            tex->format = Format::RGBA;
            tex->needsUpdate();
            return tex;
        };
        const auto terrain = [splat](Stage& s) {
            s.material->terrainWeightMap = splat(255, 0);
            s.material->terrainBandAlbedo[0] = checker(2, 20);
            s.material->terrainBandAlbedo[1] = checker(1, 20);
            s.material->terrainBandRepeat = {0.8f, 1.7f, 0.8f, 0.8f};
            s.addSubject();
        };
        add("terrain maps added", plain, [splat](Stage& s) {
            s.material->terrainWeightMap = splat(255, 0);
            s.material->terrainBandAlbedo[0] = checker(2, 20);
            s.material->terrainBandRepeat = {0.8f, 0.8f, 0.8f, 0.8f};
            s.material->needsUpdate();
        });
        add("terrain band map swapped", terrain, [](Stage& s) {
            s.material->terrainBandAlbedo[0] = checker(2, 20, true);
            s.material->needsUpdate();
        });
        add("terrain weight map swapped", terrain, [splat](Stage& s) {
            s.material->terrainWeightMap = splat(0, 255);
            s.material->needsUpdate();
        });
        add("terrain band map swapped, unmarked", terrain,
            [](Stage& s) { s.material->terrainBandAlbedo[0] = checker(2, 20, true); });
        add("terrain normal map swapped", [](Stage& s) {
            s.material->terrainNormalMap = checker(2, 20);
            s.addSubject();
        }, [](Stage& s) {
            s.material->terrainNormalMap = checker(2, 20, true);
            s.material->needsUpdate();
        });
        add("terrain maps removed", terrain, [](Stage& s) {
            s.material->terrainWeightMap = nullptr;
            s.material->needsUpdate();
        });
        const auto grassy = [](Stage& s) { s.addGrass(); };
        add("grass added", plain, [](Stage& s) {
            s.subject->removeFromParent();
            s.addGrass();
        });
        add("grass removed", grassy, [](Stage& s) { s.grass->removeFromParent(); });
        add("grass hidden", grassy, [](Stage& s) { s.grass->visible = false; });
        add("grass shown", [](Stage& s) { s.addGrass(); s.grass->visible = false; },
            [](Stage& s) { s.grass->visible = true; });
        add("grass moved", grassy, [](Stage& s) { s.grass->position.y = 0.6f; });
        add("grass geometry replaced", grassy, [](Stage& s) { s.grass->setGeometry(Stage::blades(1.2f)); });
        add("grass material replaced", grassy, [](Stage& s) { s.grass->setMaterial(paint(0x20ff60)); });
        const auto tet = [](Stage& s) { s.addTet(); };
        add("tet nodes moved", tet, [](Stage& s) { s.moveTet(0.2f, 0.9f); });
        add("tet added", plain, [](Stage& s) {
            s.subject->removeFromParent();
            s.geometry = smaller();
            s.addTet();
            s.moveTet(0.f, 0.9f);
        });
        add("tet removed", tet, [](Stage& s) { s.subject->removeFromParent(); });
        add("tet hidden", tet, [](Stage& s) { s.subject->visible = false; });
        add("tet skinning on", [](Stage& s) { s.addTet(false); s.moveTet(0.f, 0.9f); }, [](Stage& s) {
            s.material->tetSkinning = true;
            s.material->needsUpdate();
        });
        add("tet skinning off", [](Stage& s) { s.addTet(); s.moveTet(0.f, 0.9f); }, [](Stage& s) {
            s.material->tetSkinning = false;
            s.material->needsUpdate();
        });
        add("tet geometry replaced", tet, [](Stage& s) {
            auto material = s.material;
            auto nodes = s.tetNodes;
            auto old = s.subject;
            s.geometry = smaller();
            s.addTet();
            old->setGeometry(s.geometry);
            old->setMaterial(s.material);
            s.subject->removeFromParent();
            s.subject = old;
        });
        add("tet material replaced", tet, [](Stage& s) {
            auto m = paint(0x20ff60);
            m->tetSkinning = true;
            m->tetTexture = s.tetNodes;
            m->tetTextureSize = 2;
            s.subject->setMaterial(m);
            s.moveTet(0.f, 0.9f);
        });
        const auto particles = [](Stage& s) { s.addField(); };
        add("particle field added", plain, [](Stage& s) {
            s.subject->removeFromParent();
            s.addField();
        });
        add("particle field removed", particles, [](Stage& s) { s.field->removeFromParent(); });
        add("particle field hidden", particles, [](Stage& s) { s.field->visible = false; });
        add("particle field shown", [](Stage& s) { s.addField(); s.field->visible = false; },
            [](Stage& s) { s.field->visible = true; });
        add("particle live count", particles, [](Stage& s) { s.field->setLiveCount(2); });
        add("particles resubmitted", particles, [](Stage& s) { s.submitField(0.5f); });
        add("particle proxy material", particles, [](Stage& s) {
            s.field->setMeshRepr(s.field->meshRepr().geometry, paint(0x20ff60));
        });
        add("particle proxy geometry", particles, [](Stage& s) {
            s.field->setMeshRepr(BoxGeometry::create(0.25f, 0.25f, 0.25f), s.material);
        });
        // A texture swapped elsewhere sends the frame down the full compare,
        // which stops at the first difference it finds.
        add("displacement added, a texture swapped", [pair](Stage& s) {
            auto* m = dynamic_cast<MeshStandardMaterial*>(s.witness->material().get());
            m->map = checker(2, 20);
            pair(s, false);
        }, [](Stage& s) {
            auto* m = dynamic_cast<MeshStandardMaterial*>(s.witness->material().get());
            m->map = checker(1, 20);
            m->needsUpdate();
            s.material->displacementMap = checker(2, 0);
            s.material->displacementScale = 1.2f;
            s.material->needsUpdate();
        });
        return out;
    }

    struct Shot {
        std::vector<std::uint8_t> depth, albedo, normal;
        std::vector<LidarReturn> rays;
    };

    float half(const std::uint8_t* p) {
        const unsigned h = p[0] | (p[1] << 8);
        const int e = (h >> 10) & 0x1f;
        const float m = static_cast<float>(h & 0x3ff);
        const float v = e == 0 ? std::ldexp(m, -24) : std::ldexp(m + 1024.f, e - 25);
        return (h & 0x8000) != 0 ? -v : v;
    }

    // `tolerance` scales the depth and normal thresholds: 1 to find the edges,
    // more to compare two pictures, since one pixel's step on a steep displaced
    // face changes both by about that much and the camera jitters.
    bool samePixel(const Shot& a, int i, const Shot& b, int j, float tolerance = 1.f) {
        float za, zb;
        std::memcpy(&za, a.depth.data() + i * 4, 4);
        std::memcpy(&zb, b.depth.data() + j * 4, 4);
        if (std::abs(za - zb) > 0.01f * tolerance * std::max(std::abs(za), std::abs(zb))) return false;
        for (int c = 0; c < 4; ++c) {
            if (std::abs(int(a.albedo[i * 4 + c]) - int(b.albedo[j * 4 + c])) > 6) return false;
            if (za > 0.f && std::abs(half(&a.normal[i * 8 + c * 2]) - half(&b.normal[j * 8 + c * 2])) > 0.05f * tolerance)
                return false;
        }
        return true;
    }

    // On a silhouette or a seam of the picture: the camera jitters from frame
    // to frame, so such a pixel may fall on either side.
    bool onEdge(const Shot& s, int x, int y) {
        const int i = y * kW + x;
        return (x > 0 && !samePixel(s, i, s, i - 1)) || (x + 1 < kW && !samePixel(s, i, s, i + 1)) ||
               (y > 0 && !samePixel(s, i, s, i - kW)) || (y + 1 < kH && !samePixel(s, i, s, i + kW));
    }

    // The share of pixels, edges aside, at which the two pictures differ.
    float differ(const Shot& a, const Shot& b) {
        int count = 0;
        for (int y = 0; y < kH; ++y)
            for (int x = 0; x < kW; ++x) {
                const int i = y * kW + x;
                if (!samePixel(a, i, b, i, 2.5f) && !(onEdge(a, x, y) || onEdge(b, x, y))) ++count;
            }
        return static_cast<float>(count) / (kW * kH);
    }

    bool sameRay(const LidarReturn& a, const LidarReturn& b) {
        return a.hitInstanceId == b.hitInstanceId && (a.returnNo > 0) == (b.returnNo > 0) &&
               std::abs(a.distance - b.distance) <= 0.01f;
    }

    // A beam whose neighbour met something else: the two scans' range noise or
    // a silhouette may put it on either side.
    bool onRayEdge(const Shot& s, int x, int y) {
        const int i = y * kRays + x;
        const auto differs = [&](int j) {
            return s.rays[i].hitInstanceId != s.rays[j].hitInstanceId ||
                   std::abs(s.rays[i].distance - s.rays[j].distance) > 0.2f;
        };
        return (x > 0 && differs(i - 1)) || (x + 1 < kRays && differs(i + 1)) || (y > 0 && differs(i - kRays)) ||
               (y + 1 < kRays && differs(i + kRays));
    }

    // The share of beams, edges aside, that met something else.
    float differRays(const Shot& a, const Shot& b) {
        if (a.rays.empty() || b.rays.empty()) return 0.f;// no ray tracing
        int count = 0;
        for (int y = 0; y < kRays; ++y)
            for (int x = 0; x < kRays; ++x) {
                const int i = y * kRays + x;
                if (!sameRay(a.rays[i], b.rays[i]) && !(onRayEdge(a, x, y) || onRayEdge(b, x, y))) ++count;
            }
        return static_cast<float>(count) / (kRays * kRays);
    }

    struct Bench {
        vktest::HeadlessVulkan gpu = vktest::openHeadlessVulkan("VulkanSceneSync_test", kW, kH);
        PerspectiveCamera camera{60.f, 1.f, 0.1f, 100.f};
        std::shared_ptr<Scene> elsewhere = Scene::create();

        Bench() {
            if (gpu) vktest::pinNativeOutput(*gpu.renderer);
            camera.position.z = 4.f;
        }

        void frames(Scene& scene, int n) {
            for (int i = 0; i < n; ++i) gpu.canvas->animateOnce([&] { gpu.renderer->render(scene, camera); });
        }

        Shot shot(Scene& scene) {
            frames(scene, 3);
            std::vector<VulkanRenderer::AOVReadback> aovs;
            REQUIRE(gpu.renderer->readGBufferAOVs({VulkanRenderer::GBufferAOV::Depth,
                                                   VulkanRenderer::GBufferAOV::Albedo,
                                                   VulkanRenderer::GBufferAOV::Normal},
                                                  aovs));
            Shot s;
            for (auto& a : aovs) {
                if (a.aov == VulkanRenderer::GBufferAOV::Depth) s.depth = std::move(a.data);
                if (a.aov == VulkanRenderer::GBufferAOV::Albedo) s.albedo = std::move(a.data);
                if (a.aov == VulkanRenderer::GBufferAOV::Normal) s.normal = std::move(a.data);
            }
            REQUIRE(s.depth.size() == size_t(kW) * kH * 4);
            if (!gpu.renderer->rayTracingSupported()) return s;
            const float half = std::tan(0.5f * camera.fov * math::DEG2RAD);
            std::vector<LidarBeam> beams;
            for (int y = 0; y < kRays; ++y)
                for (int x = 0; x < kRays; ++x) {
                    Vector3 d(half * ((2.f * x + 1.f) / kRays - 1.f), half * (1.f - (2.f * y + 1.f) / kRays), -1.f);
                    beams.push_back({camera.position, d.normalize()});
                }
            LidarParams params;
            params.detectorThreshold = 0.f;// every surface hit counts
            gpu.renderer->scanLidar(beams, s.rays, params);
            REQUIRE(s.rays.size() == beams.size());
            return s;
        }
    };

    enum class With { Nothing, Mesh,
                      Line };

}// namespace

TEST_CASE("Vulkan: an edit is drawn as a new walk of the scene draws it") {

    Bench bench;
    if (!bench.gpu) SKIP("no Vulkan device");

    const char* only = std::getenv("SCENESYNC_ONLY");// a part of an edit's name
    for (const Edit& edit : edits()) {
        if (only && std::strstr(edit.name, only) == nullptr) continue;
        for (const With with : {With::Nothing, With::Mesh, With::Line}) {
            const char* company = with == With::Nothing ? "" : with == With::Mesh ? " + mesh"
                                                                                 : " + line";
            INFO(edit.name << company);

            Stage stage;
            stage.witness = Mesh::create(BoxGeometry::create(0.8f, 0.8f, 0.8f), paint(0xffffff));
            stage.witness->position.set(1.4f, -0.6f, 0.f);
            stage.witness->rotation.set(0.5f, 0.6f, 0.f);
            stage.scene->add(stage.witness);
            edit.setup(stage);

            const Shot before = bench.shot(*stage.scene);
            const auto stats = bench.gpu.renderer->tlasStats();

            edit.edit(stage);
            // Behind the camera: in the scene, on no pixel.
            if (with == With::Mesh) {
                auto m = Mesh::create(smaller(), paint(0x808080));
                m->position.z = 50.f;
                stage.scene->add(m);
            } else if (with == With::Line) {
                auto g = BufferGeometry::create();
                g->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{0, 0, 50, 1, 0, 50}, 3));
                stage.scene->add(Line::create(g, LineBasicMaterial::create()));
            }
            const Shot edited = bench.shot(*stage.scene);
            const auto after = bench.gpu.renderer->tlasStats();

            bench.frames(*bench.elsewhere, 2);
            const Shot anew = bench.shot(*stage.scene);

            const float wrong = differ(edited, anew);
            const float changed = differ(before, anew);
            // A scan that meets nothing would agree with any other.
            if (bench.gpu.renderer->rayTracingSupported())
                CHECK(std::count_if(anew.rays.begin(), anew.rays.end(),
                                    [](const LidarReturn& r) { return r.returnNo > 0; }) > 20);
            const float wrongRays = differRays(edited, anew);
            const float raysChanged = differRays(before, anew);
            std::printf("%-32s%-8s changed %5.1f %%  wrong %5.2f %%  rays %5.2f %% of %5.1f %%  rebuild %d slot %d delta %d flat %d\n",
                        edit.name, company, changed * 100.f, wrong * 100.f, wrongRays * 100.f, raysChanged * 100.f,
                        int(after.structuralRebuilds - stats.structuralRebuilds), int(after.slotEdits - stats.slotEdits),
                        int(after.slotDeltas - stats.slotDeltas), int(after.flatChecks - stats.flatChecks));
            // An edit that shows nothing proves nothing about how it is drawn.
            CHECK(changed > 0.01f);
            CHECK(wrong < 0.001f);
            CHECK(wrongRays < 0.001f);
        }
    }
}

// Many edits to one long-lived scene, a few at a time between pictures: what a
// single edit leaves behind in the slots, the tables and the caches.
TEST_CASE("Vulkan: a long run of edits is drawn as a new walk of the scene draws it") {

    Bench bench;
    if (!bench.gpu) SKIP("no Vulkan device");

    auto scene = Scene::create();
    scene->background = Color(0x000000);
    auto group = Group::create();
    scene->add(group);

    const unsigned seed = GENERATE(20261219u, 1u, 2u, 3u, 4u, 5u);
    std::mt19937 rng(seed);
    const auto upTo = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    const auto at = [&](int i) { return Vector3(-1.6f + 0.8f * static_cast<float>(i % 5), 1.6f - 0.8f * static_cast<float>(i / 5), 0.f); };

    std::vector<std::shared_ptr<BufferGeometry>> geometries{PlaneGeometry::create(0.6f, 0.6f),
                                                            PlaneGeometry::create(0.4f, 0.4f),
                                                            BoxGeometry::create(0.4f, 0.4f, 0.4f)};
    std::vector<std::shared_ptr<MeshStandardMaterial>> materials{paint(0xff4020), paint(0x20ff60), paint(0x2060ff),
                                                                 paint(0xffffff)};
    materials[3]->map = checker(2, 20);
    materials.push_back(paint(0xffff40));// drawn displaced
    materials[4]->displacementMap = checker(2, 0);
    materials[4]->displacementScale = 0.3f;
    // A line in the scene, or one added in a frame, takes the full walk.
    auto lineGeometry = BufferGeometry::create();
    lineGeometry->setAttribute("position", FloatBufferAttribute::create(std::vector<float>{0, 0, 50, 1, 0, 50}, 3));
    auto line = Line::create(lineGeometry, LineBasicMaterial::create());
    std::vector<std::shared_ptr<Mesh>> cells(25);
    auto instances = InstancedMesh::create(PlaneGeometry::create(0.2f, 0.2f), materials[1], 16);
    for (int i = 0; i < 16; ++i) {
        Matrix4 m;
        m.makeTranslation(-1.6f + 0.21f * static_cast<float>(i), -2.f, 0.f);
        instances->setMatrixAt(i, m);
    }
    instances->setCount(4);
    scene->add(instances);

    // A displaced mesh has a geometry to itself. One that two transforms share
    // is tessellated for one of them (the last noted), which a new walk may
    // choose otherwise.
    const auto geometryFor = [&](int material) -> std::shared_ptr<BufferGeometry> {
        if (material == 4) return PlaneGeometry::create(0.6f, 0.6f, 4, 4);
        return geometries[static_cast<size_t>(upTo(3))];
    };

    std::string log;
    bench.frames(*scene, 3);

    for (int step = 0; step < 240; ++step) {
        const int edits = 1 + upTo(4);
        log = "seed " + std::to_string(seed) + " step " + std::to_string(step) + ":";
        for (int k = 0; k < edits; ++k) {
            const int i = upTo(25);
            const int op = upTo(16);
            auto& m = cells[static_cast<size_t>(i)];
            log += " " + std::to_string(op) + "@" + std::to_string(i);
            if (!m) {
                const int mi = upTo(5);
                m = Mesh::create(geometryFor(mi), materials[static_cast<size_t>(mi)]);
                m->position.copy(at(i));
                (upTo(2) ? static_cast<Object3D&>(*group) : *scene).add(m);
                continue;
            }
            switch (op) {
                case 0: m->removeFromParent(); m.reset(); break;
                case 1: m->visible = !m->visible; break;
                case 2:
                    if (m->material() != materials[4]) m->setGeometry(geometries[static_cast<size_t>(upTo(3))]);
                    break;
                case 3: {
                    const int mi = upTo(5);
                    m->setMaterial(materials[static_cast<size_t>(mi)]);
                    m->setGeometry(geometryFor(mi));
                    break;
                }
                case 4: m->position.z = 0.1f * static_cast<float>(upTo(8)); break;
                case 5: instances->setCount(static_cast<size_t>(upTo(17))); break;
                case 6: group->visible = !group->visible; break;
                case 7: {
                    // a geometry of its own, freed with the mesh
                    if (m->material() != materials[4])
                        m->setGeometry(PlaneGeometry::create(0.3f + 0.05f * static_cast<float>(upTo(8)), 0.5f));
                    break;
                }
                case 8: materials[upTo(4)]->visible = !materials[0]->visible; break;
                case 9: {
                    auto& mat = materials[upTo(4)];
                    mat->map = mat->map ? nullptr : checker(2, static_cast<unsigned char>(20 + upTo(100)));
                    mat->needsUpdate();
                    break;
                }
                case 10: materials[upTo(4)]->color = Color(static_cast<unsigned int>(rng() & 0xffffff)); break;
                case 11:
                    if (line->parent) line->removeFromParent();
                    else scene->add(line);
                    break;
                case 12: {
                    materials[4]->displacementScale = 0.1f * static_cast<float>(1 + upTo(6));
                    if (upTo(2)) materials[4]->needsUpdate();
                    break;
                }
                case 13: {
                    materials[4]->displacementMap = materials[4]->displacementMap ? nullptr : checker(2, 0);
                    materials[4]->needsUpdate();
                    break;
                }
                case 14: {
                    auto& g = geometries[static_cast<size_t>(upTo(2))];
                    auto* p = g->getAttribute<float>("position");
                    const float f = upTo(2) ? 1.1f : 0.9f;
                    for (int v = 0; v < p->count(); ++v) p->setXY(v, p->getX(v) * f, p->getY(v) * f);
                    p->needsUpdate();
                    g->computeBoundingSphere();
                    break;
                }
                default: group->position.y = 0.1f * static_cast<float>(upTo(5)); break;
            }
        }
        // No picture after some steps, so that edits also land on unsettled ones.
        bench.frames(*scene, 1);
        if (step % 3 != 2) continue;

        const Shot edited = bench.shot(*scene);
        bench.frames(*bench.elsewhere, 2);
        const Shot anew = bench.shot(*scene);
        const float wrong = differ(edited, anew);
        const float wrongRays = differRays(edited, anew);
        if (wrong >= 0.001f || wrongRays >= 0.001f)
            std::printf("%s wrong %.2f %%, rays %.2f %%\n", log.c_str(), wrong * 100.f, wrongRays * 100.f);
        INFO(log);
        REQUIRE(wrong < 0.001f);
        REQUIRE(wrongRays < 0.001f);
    }
}

// A mesh that shares a displaced mesh's geometry without displacing it: an edit
// of its material is no change to the record, so it must not rebuild the scene
// each time.
TEST_CASE("Vulkan: editing a mesh that shares a displaced geometry does not rebuild each time") {

    Bench bench;
    if (!bench.gpu) SKIP("no Vulkan device");

    Stage stage;
    stage.geometry = PlaneGeometry::create(1.1f, 1.1f, 8, 8);
    stage.material->displacementMap = checker(2, 0);
    stage.material->displacementScale = 0.5f;
    stage.addSubject();
    const auto plain = paint(0x20ff60);
    auto other = Mesh::create(stage.geometry, plain);
    other->position.set(0.8f, 0.9f, 0.f);
    stage.scene->add(other);
    bench.frames(*stage.scene, 3);

    const auto rebuildsOfAnEdit = [&](unsigned int colour) {
        const auto before = bench.gpu.renderer->tlasStats().structuralRebuilds;
        plain->color = Color(colour);
        plain->needsUpdate();
        bench.frames(*stage.scene, 3);
        return bench.gpu.renderer->tlasStats().structuralRebuilds - before;
    };
    rebuildsOfAnEdit(0x2060ff);// the first may still settle the shared record
    CHECK(rebuildsOfAnEdit(0xff4020) == 0u);
    CHECK(rebuildsOfAnEdit(0xffffff) == 0u);
}

namespace {

    std::shared_ptr<BufferGeometry> rowOf(float y, int n = 2) {
        std::vector<float> data;
        for (int i = 0; i < n; ++i)
            data.insert(data.end(), {-2.f + 2.f * static_cast<float>(i) / static_cast<float>(n - 1), y, 0.f});
        auto g = BufferGeometry::create();
        g->setAttribute("position", FloatBufferAttribute::create(std::move(data), 3));
        return g;
    }

    struct Lines {
        std::shared_ptr<Scene> scene = Scene::create();
        std::shared_ptr<Group> group = Group::create();
        std::shared_ptr<LineBasicMaterial> green = LineBasicMaterial::create();
        std::shared_ptr<Line> line;
        std::shared_ptr<Points> points;

        Lines() {
            scene->background = Color(0x000000);
            scene->add(group);
            green->color = Color(0x00ff00);
        }

        void addLine(float y = 0.6f) {
            line = Line::create(rowOf(y), green);
            group->add(line);
        }

        void addPoints() {
            auto m = PointsMaterial::create();
            m->color = Color(0x00ff00);
            points = Points::create(rowOf(-0.6f, 24), m);
            group->add(points);
        }
    };

    struct LineEdit {
        const char* name;
        std::function<void(Lines&)> setup;
        std::function<void(Lines&)> edit;
    };

    // The frame's green pixels: where the lines and points are.
    std::vector<bool> greenOf(Bench& bench) {
        const std::vector<unsigned char> rgb = bench.gpu.renderer->readRGBPixels();
        REQUIRE(rgb.size() == size_t(kW) * kH * 3);
        std::vector<bool> out(size_t(kW) * kH);
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = rgb[i * 3 + 1] > 100 && rgb[i * 3] < rgb[i * 3 + 1] / 2 && rgb[i * 3 + 2] < rgb[i * 3 + 1] / 2;
        return out;
    }

    int apart(const std::vector<bool>& a, const std::vector<bool>& b) {
        int n = 0;
        for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1 : 0;
        return n;
    }

}// namespace

// Lines and points are drawn over the finished picture, so no G-buffer holds
// them: the frame itself is compared. The first frame after the edit is read,
// since a list brought up to date a frame late shows only there.
TEST_CASE("Vulkan: lines and points are drawn as a new walk of the scene draws them") {

    Bench bench;
    if (!bench.gpu) SKIP("no Vulkan device");

    const auto none = [](Lines&) {};
    const auto one = [](Lines& s) { s.addLine(); };
    const std::vector<LineEdit> list{
            {"line added", none, one},
            {"line removed", one, [](Lines& s) { s.line->removeFromParent(); }},
            {"line moved", one, [](Lines& s) { s.line->position.y = -1.2f; }},
            {"line parent moved", one, [](Lines& s) { s.group->position.y = -1.2f; }},
            {"line hidden", one, [](Lines& s) { s.line->visible = false; }},
            {"line shown", [](Lines& s) { s.addLine(); s.line->visible = false; },
             [](Lines& s) { s.line->visible = true; }},
            {"line group hidden", one, [](Lines& s) { s.group->visible = false; }},
            {"line geometry replaced", one, [](Lines& s) { s.line->setGeometry(rowOf(-0.9f)); }},
            {"line material hidden", one, [](Lines& s) { s.green->visible = false; }},
            {"line positions edited", one,
             [](Lines& s) {
                 auto* p = s.line->geometry()->getAttribute<float>("position");
                 for (int i = 0; i < p->count(); ++i) p->setY(i, -0.9f);
                 p->needsUpdate();
             }},
            {"line swapped for another", one,
             [](Lines& s) {
                 s.line->removeFromParent();
                 s.line.reset();
                 s.addLine(-0.9f);
             }},
            {"line reparented", one,
             [](Lines& s) {
                 auto g = Group::create();
                 g->position.y = -1.2f;
                 s.scene->add(g);
                 g->add(s.line);
             }},
            {"line group removed", one, [](Lines& s) { s.group->removeFromParent(); }},
            {"points added", one, [](Lines& s) { s.addPoints(); }},
            {"points removed", [](Lines& s) { s.addPoints(); }, [](Lines& s) { s.points->removeFromParent(); }},
            {"points moved", [](Lines& s) { s.addPoints(); }, [](Lines& s) { s.points->position.y = 1.2f; }},
    };

    for (const LineEdit& edit : list) {
        for (const With with : {With::Nothing, With::Mesh, With::Line}) {
            const char* company = with == With::Nothing ? "" : with == With::Mesh ? " + mesh"
                                                                                 : " + line";
            INFO(edit.name << company);

            Lines stage;
            auto witness = Mesh::create(BoxGeometry::create(0.8f, 0.8f, 0.8f), paint(0xff0000));
            witness->position.set(1.4f, -0.6f, 0.f);
            stage.scene->add(witness);
            edit.setup(stage);

            bench.frames(*stage.scene, 3);
            const auto before = greenOf(bench);

            edit.edit(stage);
            if (with == With::Mesh) {
                auto m = Mesh::create(smaller(), paint(0x808080));
                m->position.z = 50.f;
                stage.scene->add(m);
            } else if (with == With::Line) {
                stage.scene->add(Line::create(rowOf(40.f), stage.green));
            }
            bench.frames(*stage.scene, 1);
            const auto edited = greenOf(bench);

            bench.frames(*bench.elsewhere, 2);
            bench.frames(*stage.scene, 3);
            const auto anew = greenOf(bench);

            const int wrong = apart(edited, anew);
            const int changed = apart(before, anew);
            std::printf("%-32s%-8s changed %4d px  wrong %4d px\n", edit.name, company, changed, wrong);
            CHECK(changed > 10);
            CHECK(wrong == 0);
        }
    }
}

// Many edits to lines and points in nested groups, among meshes coming and
// going: the list a delta leaves against a new walk's, step by step.
TEST_CASE("Vulkan: a long run of line edits is drawn as a new walk of the scene draws it") {

    Bench bench;
    if (!bench.gpu) SKIP("no Vulkan device");

    auto scene = Scene::create();
    scene->background = Color(0x000000);
    std::vector<std::shared_ptr<Group>> groups;
    for (int i = 0; i < 3; ++i) {
        groups.push_back(Group::create());
        (i == 2 ? static_cast<Object3D&>(*groups[0]) : *scene).add(groups.back());
    }
    auto green = LineBasicMaterial::create();
    green->color = Color(0x00ff00);
    auto dots = PointsMaterial::create();
    dots->color = Color(0x00ff00);

    const unsigned seed = GENERATE(20261219u, 1u, 2u, 3u);
    std::mt19937 rng(seed);
    const auto upTo = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };

    // one row of the picture to each slot, so that no two cover each other
    std::vector<std::shared_ptr<Object3D>> lines(8);
    std::vector<std::shared_ptr<Mesh>> meshes(6);
    const auto rowY = [](int i) { return -1.75f + 0.5f * static_cast<float>(i); };

    std::string log;
    int drawn = 0;
    bench.frames(*scene, 3);

    for (int step = 0; step < 150; ++step) {
        const int edits = 1 + upTo(3);
        log = "seed " + std::to_string(seed) + " step " + std::to_string(step) + ":";
        for (int k = 0; k < edits; ++k) {
            const int i = upTo(8);
            const int op = upTo(12);
            log += " " + std::to_string(op) + "@" + std::to_string(i);
            auto& l = lines[static_cast<size_t>(i)];
            if (op == 0) {// a mesh comes or goes: the frame takes the delta
                auto& m = meshes[static_cast<size_t>(upTo(6))];
                if (m) {
                    m->removeFromParent();
                    m.reset();
                } else {
                    m = Mesh::create(smaller(), paint(0xff0000));
                    m->position.z = -1.f - static_cast<float>(upTo(4));
                    groups[static_cast<size_t>(upTo(3))]->add(m);
                }
                continue;
            }
            if (!l) {
                if (upTo(3) == 0) l = Points::create(rowOf(rowY(i), 24), dots);
                else l = Line::create(rowOf(rowY(i)), green);
                groups[static_cast<size_t>(upTo(3))]->add(l);
                continue;
            }
            switch (op) {
                case 1: l->removeFromParent(); l.reset(); break;
                case 2: l->visible = !l->visible; break;
                case 3: groups[static_cast<size_t>(upTo(3))]->add(l); break;
                case 4: l->position.x = 0.2f * static_cast<float>(upTo(8)); break;
                case 5: groups[static_cast<size_t>(upTo(3))]->position.x = 0.1f * static_cast<float>(upTo(8)); break;
                case 6: groups[static_cast<size_t>(upTo(3))]->visible = upTo(3) != 0; break;
                case 7: green->visible = upTo(3) != 0; break;
                case 8:
                    if (auto* line = dynamic_cast<Line*>(l.get())) line->setGeometry(rowOf(rowY(i), 2 + upTo(3)));
                    break;
                case 9: l->removeFromParent(); break;// kept, added again by 3
                case 10: l->visible = true; break;
                default: break;
            }
        }
        bench.frames(*scene, 1);
        const auto edited = greenOf(bench);
        bench.frames(*bench.elsewhere, 2);
        bench.frames(*scene, 2);
        const auto anew = greenOf(bench);
        drawn = std::max(drawn, static_cast<int>(std::count(anew.begin(), anew.end(), true)));
        const int wrong = apart(edited, anew);
        if (wrong != 0) std::printf("%s wrong %d px\n", log.c_str(), wrong);
        INFO(log);
        REQUIRE(wrong == 0);
    }
    CHECK(drawn > 40);// a run that never showed a line proves nothing
}

