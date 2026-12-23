#include "Steelwork.hpp"

#include "threepp/extras/core/TextureBake.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/Rng.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"

#include <mutex>

using namespace threepp;
using namespace threepp::industrial;

std::shared_ptr<DataTexture> industrial::build::zincTexture() {

    static std::mutex mutex;
    static std::weak_ptr<DataTexture> made;
    const std::lock_guard lock(mutex);
    if (auto t = made.lock()) return t;

    constexpr int size = 256, cells = 20;
    math::Rng rng(5);
    std::vector<Vector3> seeds;// place in the cell, and shade
    for (int i = 0; i < cells * cells; ++i) {
        const float x = rng.nextFloat(), y = rng.nextFloat();
        seeds.emplace_back(x, y, rng.nextFloat());
    }
    const auto cloud = texgen::noiseLattice(rng, 5);
    std::vector<unsigned char> px(static_cast<std::size_t>(size) * size * 4);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / size, v = (static_cast<float>(y) + 0.5f) / size;
            const float fu = u * cells, fv = v * cells;
            const int iu = static_cast<int>(fu), iv = static_cast<int>(fv);
            float nearest = 1e9f, shade = 0.f;
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    const auto& s = seeds[static_cast<std::size_t>((iv + j + cells) % cells) * cells + (iu + i + cells) % cells];
                    const float dx = static_cast<float>(iu + i) + s.x - fu, dy = static_cast<float>(iv + j) + s.y - fv;
                    const float d = dx * dx + dy * dy;
                    if (d < nearest) {
                        nearest = d;
                        shade = s.z;
                    }
                }
            }
            const float value = 0.86f + 0.09f * shade + 0.05f * texgen::sampleLattice(cloud, 5, u, v);
            auto* p = &px[(static_cast<std::size_t>(y) * size + x) * 4];
            p[0] = p[1] = p[2] = noise::toByte(value);
            p[3] = 255;
        }
    }
    auto t = DataTexture::create(ImageData{std::move(px)}, size, size);
    texgen::finishTexture(t, true, true, 4);
    made = t;
    return t;
}

std::shared_ptr<MeshStandardMaterial> build::finish(const char* name, const Color& colour, float roughness, float metalness) {

    auto m = MeshStandardMaterial::create();
    m->name = name;
    m->color = colour;
    m->roughness = roughness;
    m->metalness = metalness;
    m->vertexColors = true;
    return m;
}

std::shared_ptr<MeshStandardMaterial> build::galvanised(const Color& colour) {

    auto m = finish("galvanised steel", colour, 0.5f, 0.35f);
    m->map = zincTexture();
    return m;
}

void build::addSolid(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material) {

    if (b.empty()) return;
    auto mesh = Mesh::create(b.build(), material);
    mesh->name = name;
    mesh->castShadow = mesh->receiveShadow = true;
    to.add(mesh);
}

void build::addMany(Object3D& to, const char* name, const SolidBuilder& b, const std::shared_ptr<Material>& material, const std::vector<Matrix4>& where) {

    if (b.empty() || where.empty()) return;
    auto mesh = InstancedMesh::create(b.build(), material, where.size());
    mesh->name = name;
    for (std::size_t i = 0; i < where.size(); ++i) mesh->setMatrixAt(i, where[i]);
    mesh->instanceMatrix()->needsUpdate();
    mesh->computeBoundingSphere();
    mesh->castShadow = mesh->receiveShadow = true;
    to.add(mesh);
}

void build::anchor(SolidBuilder& b, const Vector3& at, float across) {

    b.prism(at, across, across * 0.16f, 20, true);
    b.prism({at.x, at.y + across * 0.16f, at.z}, across * 0.8f, across * 0.62f, 6);
    b.prism({at.x, at.y + across * 0.78f, at.z}, across * 0.42f, across * 0.45f, 12, true);
}

void build::hexBolt(SolidBuilder& b, const Vector3& at, float across) {

    const Matrix4 was = b.frame;
    Matrix4 m, turn;
    m.makeTranslation(at.x, at.y, at.z);
    b.frame.multiply(m.multiply(turn.makeRotationX(math::PI * 0.5f)));
    b.prism({0, 0, 0}, across, across * 0.16f, 16, true);
    b.prism({0, across * 0.16f, 0}, across * 0.8f, across * 0.62f, 6);
    b.frame = was;
}

std::vector<Vector3> build::rounded(const std::vector<Vector3>& points, float bend, int steps) {

    std::vector<Vector3> out{points.front()};
    for (std::size_t i = 1; i + 1 < points.size(); ++i) {
        const float before = points[i].distanceTo(points[i - 1]), after = points[i].distanceTo(points[i + 1]);
        const Vector3 a = (points[i] - points[i - 1]) / std::max(before, 1e-6f), b = (points[i + 1] - points[i]) / std::max(after, 1e-6f);
        const float turn = std::acos(std::clamp(a.dot(b), -1.f, 1.f));
        if (turn < 1e-3f || turn > 3.1f) {
            out.push_back(points[i]);
            continue;
        }
        const float slope = std::tan(turn * 0.5f), r = std::min(bend, 0.45f * std::min(before, after) / slope), cut = r * slope;
        const Vector3 in = (b - a * a.dot(b)).normalize();// from the arc's start to its centre
        const Vector3 centre = points[i] - a * cut + in * r;
        for (int k = 0; k <= steps; ++k) {
            const float t = turn * static_cast<float>(k) / static_cast<float>(steps);
            out.push_back(centre - in * (r * std::cos(t)) + a * (r * std::sin(t)));
        }
    }
    out.push_back(points.back());
    return out;
}

std::vector<Vector2> build::tidied(const std::vector<Vector2>& path, bool closed, std::vector<int>* became) {

    std::vector<Vector2> out;
    std::vector<int> now;
    for (const auto& p : path) {
        if (out.empty() || p.distanceTo(out.back()) >= 0.05f) out.push_back(p);
        now.push_back(static_cast<int>(out.size()) - 1);
    }
    while (closed && out.size() > 1 && out.front().distanceTo(out.back()) < 0.05f) out.pop_back();
    for (auto& i : now) {
        if (i >= static_cast<int>(out.size())) i = 0;
    }
    if (became) *became = std::move(now);
    return out;
}

std::vector<build::Leg> build::sidesOf(const std::vector<Vector2>& path, bool closed) {

    std::vector<Leg> out;
    const std::size_t n = path.size();
    for (std::size_t i = 0; i + (closed && n > 2 ? 0 : 1) < n; ++i) {
        Leg s;
        s.from = path[i];
        s.to = path[(i + 1) % n];
        s.length = s.from.distanceTo(s.to);
        s.way.set((s.to.x - s.from.x) / s.length, (s.to.y - s.from.y) / s.length);
        s.front.set(-s.way.y, s.way.x);
        out.push_back(s);
    }
    return out;
}
