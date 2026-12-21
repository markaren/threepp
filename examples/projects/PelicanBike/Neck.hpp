// The neck: five joints from the chest to the back of the head, along the spine the body is lofted on. The skin is a
// SkinnedMesh on them and the neck's feathers go with the same joints, so the head can look about, and stay level and
// still while the rest of the bird rocks, as a bird's does.

#ifndef THREEPP_EXAMPLE_PELICANBIKE_NECK_HPP
#define THREEPP_EXAMPLE_PELICANBIKE_NECK_HPP

#include "Feathers.hpp"
#include "PelicanBody.hpp"

#include "threepp/objects/SkinnedMesh.hpp"

namespace pb {

    struct Neck {
        static constexpr int joints = 5;
        std::array<Vector3, joints> at;      // at rest, in the bird's frame
        std::array<float, joints> t{};       // where on the spine
        std::array<Matrix4, joints + 1> bone;// 0: the body itself; each takes a point at rest to where it is now
        std::vector<std::shared_ptr<Bone>> bones;

        explicit Neck(const PelicanBody& a) {
            for (int i = 0; i < joints; ++i) {
                at[i] = a.ctrl[std::size_t(5 + i)];
                float best = 1e9f;
                for (std::size_t k = 0; k < a.body.spine.p.size(); ++k) {
                    const float d = a.body.spine.p[k].distanceTo(at[i]);
                    if (d < best) best = d, t[i] = a.body.spine.s[k];
                }
            }
        }

        // the joints a place on the spine goes with: lower one, and the share of the next
        [[nodiscard]] std::pair<int, float> share(float s) const {
            if (s <= t[0] - 0.05f) return {0, 0.f};
            if (s >= t[joints - 1]) return {joints - 1, 1.f};
            if (s < t[0]) return {0, 0.5f * smooth(t[0] - 0.05f, t[0], s)};
            int i = 0;
            while (i + 2 < joints && s >= t[i + 1]) ++i;
            // halfway between two joints the skin belongs to the lower one alone; at a joint it is shared evenly
            const float u = (s - t[i]) / (t[i + 1] - t[i]);
            if (u < 0.5f) return {i, 0.5f + 0.5f * smooth(0.f, 0.5f, u)};
            return {i + 1, 0.5f * smooth(0.5f, 1.f, u)};
        }

        [[nodiscard]] std::shared_ptr<SkinnedMesh> skin(const PelicanBody& a, const std::shared_ptr<Material>& mat) {
            MeshBuild mb;
            a.buildBodyMesh(mb);
            auto g = mb.mesh(mat)->geometry();
            const int n = g->getAttribute<float>("position")->count(), row = a.body.around + 1;
            std::vector<float> index, weight;
            for (int i = 0; i < n; ++i) {
                const float s = i < row * (a.body.rings + 1) ? float(i / row) / float(a.body.rings) : (i < row * (a.body.rings + 1) + row + 1 ? 0.f : 1.f);
                const auto [k, w] = share(s);
                index.insert(index.end(), {float(k), float(k + 1), 0.f, 0.f});
                weight.insert(weight.end(), {1.f - w, w, 0.f, 0.f});
            }
            g->setAttribute("skinIndex", FloatBufferAttribute::create(index, 4));
            g->setAttribute("skinWeight", FloatBufferAttribute::create(weight, 4));
            auto mesh = SkinnedMesh::create(g, mat);
            for (int i = 0; i <= joints; ++i) {
                bones.push_back(Bone::create());
                bones.back()->matrixAutoUpdate = false;
                mesh->add(bones.back());
            }
            mesh->bind(Skeleton::create(bones));
            mesh->castShadow = mesh->receiveShadow = true;
            mesh->frustumCulled = false;
            return mesh;
        }

        // turn the head by `turn` and move it by `shift` (both in the bird's frame), the neck sharing it out
        void pose(const Quaternion& turn, const Vector3& shift) {
            static constexpr std::array<float, joints> part{0.08f, 0.14f, 0.20f, 0.26f, 0.32f};
            Matrix4 m;
            bone[0] = Matrix4();
            for (int i = 0; i < joints; ++i) {
                Quaternion q;
                q.slerp(turn, part[i]);
                Matrix4 r;
                r.makeRotationFromQuaternion(q);
                r.setPosition(Vector3(at[i]) - Vector3(at[i]).applyQuaternion(q));
                m.multiply(r);
                Matrix4 out;
                const Vector3 s = shift * smooth(0.f, 1.f, float(i + 1) / joints);
                out.makeTranslation(s.x, s.y, s.z);
                bone[i + 1] = out.multiply(m);
            }
            for (int i = 0; i <= joints; ++i) bones[i]->matrix->copy(bone[i]);
        }

        [[nodiscard]] const Matrix4& head() const { return bone[joints]; }
    };

    // Feathers that move: laid once, with the joints each goes with, and carried along every frame.
    struct LiveFeathers {
        FeatherSet rest;
        std::vector<std::pair<int, float>> on;
        std::shared_ptr<InstancedMesh> mesh;
        std::vector<float> now;

        void build(const std::shared_ptr<BufferGeometry>& g, const std::shared_ptr<Material>& m) {
            mesh = rest.build(g, m);
            now.resize(rest.m.size() * 16);
        }

        void follow(const Neck& neck) {
            for (std::size_t i = 0; i < rest.m.size(); ++i) {
                const auto [k, w] = on[i];
                const auto &a = neck.bone[k].elements, &b = neck.bone[std::min(k + 1, Neck::joints)].elements;
                Matrix4 j;
                for (int e = 0; e < 16; ++e) j.elements[e] = a[e] * (1.f - w) + b[e] * w;
                j.multiply(rest.m[i]);
                std::copy(j.elements.begin(), j.elements.end(), &now[16 * i]);
            }
            mesh->setMatrices(0, rest.m.size(), now.data());
        }
    };

}// namespace pb

#endif
