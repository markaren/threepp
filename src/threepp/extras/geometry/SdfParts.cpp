#include "threepp/extras/geometry/SdfParts.hpp"

#include "threepp/core/BufferGeometry.hpp"

#include <array>
#include <numeric>
#include <stdexcept>

using namespace threepp;
using namespace threepp::sdf;

namespace {

    constexpr float kNothing = 1e9f;// how far it is from a solid that nothing is part of yet
    constexpr std::size_t kBlock = 256;

    // Whatever is all in a box is no nearer than this; below 0 inside, where it can be as deep as the box is.
    float atLeast(const Box3& box, const Vector3& p) {
        const Vector3 &low = box.min(), &high = box.max();
        const float x = std::max(low.x - p.x, p.x - high.x), y = std::max(low.y - p.y, p.y - high.y), z = std::max(low.z - p.z, p.z - high.z);
        const float out = std::max({x, y, z});
        if (out <= 0.f) return out;
        const float a = std::max(x, 0.f), b = std::max(y, 0.f), c = std::max(z, 0.f);
        return std::sqrt(a * a + b * b + c * c);
    }

    Vector3 left(const Vector3& p) { return {std::abs(p.x), p.y, p.z}; }

    // From 0 to 1 while `out` goes from half of `wide` below 0 to half of it above.
    float over(float out, float wide) {
        const float t = wide > 0.f ? std::clamp(out / wide + 0.5f, 0.f, 1.f) : (out > 0.f ? 1.f : (out < 0.f ? 0.f : 0.5f));
        return t * t * (3.f - 2.f * t);
    }

    std::vector<Vector3> placesOf(const BufferGeometry& skin) {
        const auto* position = skin.getAttribute<float>("position");
        if (!position) throw std::invalid_argument("sdf::Parts: the skin has no positions");
        std::vector<Vector3> points(static_cast<std::size_t>(position->count()));
        for (std::size_t i = 0; i < points.size(); ++i) points[i].set(position->getX(i), position->getY(i), position->getZ(i));
        return points;
    }

    std::string listed(const std::vector<std::string>& names) {
        std::string all;
        for (const auto& name : names) all += (all.empty() ? "" : ", ") + name;
        return all;
    }

    template<class Fn>
    void blocks(std::size_t count, const Fn& fn) {
        ThreadPool::shared().parallelFor(0, static_cast<int>((count + kBlock - 1) / kBlock), [&](int b) {
            const std::size_t from = static_cast<std::size_t>(b) * kBlock;
            fn(from, std::min(from + kBlock, count));
        });
    }

}// namespace

Box3 Parts::everywhere() {
    constexpr float far = Infinity<float>;
    return {{-far, -far, -far}, {far, far, far}};
}

Part& Parts::operator[](const std::string& name) {
    const auto it = std::find(names_.begin(), names_.end(), name);
    if (it != names_.end()) return parts_[static_cast<std::size_t>(it - names_.begin())];
    names_.push_back(name);
    return parts_.emplace_back();
}

std::size_t Parts::number(const std::string& name) const {
    const auto it = std::find(names_.begin(), names_.end(), name);
    if (it != names_.end()) return static_cast<std::size_t>(it - names_.begin());
    throw std::invalid_argument("sdf::Parts: there is no part '" + name + "', only " + (names_.empty() ? "an empty solid" : listed(names_)));
}

// What is said of a part without a shape is said of nothing: its name must have been spelt in two ways.
void Parts::check() const {
    std::vector<std::string> with, without;
    for (std::size_t k = 0; k < parts_.size(); ++k)
        (std::any_of(shapes_.begin(), shapes_.end(), [&](const Shape& s) { return s.part == k; }) ? with : without).push_back(names_[k]);
    if (!without.empty()) throw std::invalid_argument("sdf::Parts: no shape is of '" + without.front() + "'" + (with.empty() ? "" : ", only of " + listed(with)));
}

const Part& Parts::at(const std::string& name) const { return parts_[number(name)]; }

Parts& Parts::add(const std::string& part, How how, Distances distance, bool anywhere, const Box3& box, float blend) {
    if (!distance) throw std::invalid_argument("sdf::Parts: a shape of '" + part + "' has no function");
    if (!(blend >= 0.f) || !std::isfinite(blend)) throw std::invalid_argument("sdf::Parts: a shape of '" + part + "' runs into the others over a length that is none");
    if (box.isEmpty()) throw std::invalid_argument("sdf::Parts: a shape of '" + part + "' has an empty box");
    (*this)[part];
    shapes_.push_back({number(part), how, box, blend, std::move(distance), anywhere});
    return *this;
}

// How near a place can be to each shape at the least, and which is likely to be the nearest: the one whose box it is deepest
// in.
std::size_t Parts::bounds(const Vector3& p, float* least) const {
    const Vector3 other = left(p);
    std::size_t first = shapes_.size();
    for (std::size_t k = 0; k < shapes_.size(); ++k) {
        const Shape& s = shapes_[k];
        least[k] = s.how == How::Mark ? Infinity<float> : atLeast(s.box, parts_[s.part].mirrored ? other : p);
        if (s.how == How::Join && (first == shapes_.size() || least[k] < least[first])) first = k;
    }
    return first;
}

// That one is asked first, and is `own` away. Whatever is there before it is joined makes no difference from `reach` on, as it
// is too far off to run into it. So a shape that can't come nearer than that needn't be asked.
void Parts::passOver(float* least, std::size_t first, float own) const {
    float reach = own + shapes_[first].blend;
    for (std::size_t k = first; k-- > 0;) {
        if (shapes_[k].how != How::Join) continue;
        // Where two run into each other it is nearer than either of them, by up to a quarter of the blend.
        const float most = reach + 1.25f * shapes_[k].blend;
        if (least[k] >= most) least[k] = Infinity<float>;
        else
            reach = most;
    }
}

float Parts::operator()(const Vector3& p) const {
    const std::size_t n = shapes_.size();
    std::array<float, 64> few;
    std::vector<float> many(n > few.size() ? n : 0);
    float* const least = many.empty() ? few.data() : many.data();
    const auto ask = [&](const Shape& s) {
        const Vector3 q = parts_[s.part].mirrored ? left(p) : p;
        float own = 0.f;
        s.distance(&q, &own, 1);
        return own;
    };

    const std::size_t first = bounds(p, least);
    const float own = first < n ? ask(shapes_[first]) : 0.f;
    if (first < n) passOver(least, first, own);
    float d = kNothing;
    for (std::size_t k = 0; k < n; ++k) {
        const Shape& s = shapes_[k];
        const bool joins = s.how == How::Join;
        if (least[k] >= (joins ? d : -d) + s.blend) continue;
        const float to = k == first ? own : ask(s);
        d = joins ? sdf::join(d, to, s.blend) : sdf::cut(d, to, s.blend);
    }
    return d;
}

void Parts::operator()(const Vector3* points, float* distances, std::size_t count) const {
    if (std::all_of(shapes_.begin(), shapes_.end(), [](const Shape& s) { return s.anywhere; })) {
        blocks(count, [&](std::size_t a, std::size_t b) {
            for (std::size_t i = a; i < b; ++i) distances[i] = (*this)(points[i]);
        });
        return;
    }

    // The same shape by shape: one that takes many points at once gets all that there are for it, in two calls at most.
    const std::size_t n = shapes_.size();
    std::vector<float> least(n * count), own(count), found;
    std::vector<std::size_t> first(count), which;
    std::vector<Vector3> near;
    const auto ask = [&](const Shape& s) {// about the places in `which`
        near.clear();
        for (const std::size_t i : which) near.push_back(parts_[s.part].mirrored ? left(points[i]) : points[i]);
        found.resize(near.size());
        if (s.anywhere) blocks(near.size(), [&](std::size_t a, std::size_t b) { s.distance(near.data() + a, found.data() + a, b - a); });
        else if (!near.empty())
            s.distance(near.data(), found.data(), near.size());
    };

    blocks(count, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) first[i] = bounds(points[i], &least[i * n]);
    });
    for (std::size_t k = 0; k < n; ++k) {
        which.clear();
        for (std::size_t i = 0; i < count; ++i)
            if (first[i] == k) which.push_back(i);
        ask(shapes_[k]);
        for (std::size_t j = 0; j < which.size(); ++j) own[which[j]] = found[j], passOver(&least[which[j] * n], k, found[j]);
    }
    std::fill_n(distances, count, kNothing);
    for (std::size_t k = 0; k < n; ++k) {
        const Shape& s = shapes_[k];
        const bool joins = s.how == How::Join;
        which.clear();
        for (std::size_t i = 0; i < count; ++i) {
            if (least[i * n + k] >= (joins ? distances[i] : -distances[i]) + s.blend) continue;
            if (first[i] == k) distances[i] = sdf::join(distances[i], own[i], s.blend);
            else
                which.push_back(i);
        }
        ask(s);
        for (std::size_t j = 0; j < which.size(); ++j) {
            float& d = distances[which[j]];
            d = joins ? sdf::join(d, found[j], s.blend) : sdf::cut(d, found[j], s.blend);
        }
    }
}

// One row for each point, with a number for each part: how much of it is there. Each shape is laid over what was there before
// it: where it stands out of that the skin is its own, and where it is under it nothing is. A part that `counts` says no to
// leaves everything as it was.
template<class Counts>
std::vector<float> Parts::shares(const std::vector<Vector3>& points, const Counts& counts) const {
    const std::size_t n = points.size(), columns = parts_.size();
    std::vector<float> all(n * columns, 0.f), d(n, kNothing), own;
    std::vector<std::size_t> which;
    std::vector<Vector3> near;
    for (const Shape& s : shapes_) {
        const Part& part = parts_[s.part];
        const bool joins = s.how == How::Join, marks = s.how == How::Mark;
        const float give = part.give >= 0.f ? part.give : s.blend, far = std::max(marks ? 0.f : s.blend, 0.5f * give);
        const auto here = [&](std::size_t i) { return marks ? 0.f : joins ? d[i] : -d[i]; };
        which.clear(), near.clear();
        for (std::size_t i = 0; i < n; ++i) {
            const Vector3 q = part.mirrored ? left(points[i]) : points[i];
            if (atLeast(s.box, q) < here(i) + far) near.push_back(q), which.push_back(i);
        }
        own.resize(near.size());
        if (s.anywhere) blocks(near.size(), [&](std::size_t a, std::size_t b) { s.distance(near.data() + a, own.data() + a, b - a); });
        else if (!near.empty())
            s.distance(near.data(), own.data(), near.size());
        for (std::size_t k = 0; k < near.size(); ++k) {
            const std::size_t i = which[k];
            const float cover = over(here(i) - own[k], give);
            if (!marks) d[i] = joins ? sdf::join(d[i], own[k], s.blend) : sdf::cut(d[i], own[k], s.blend);
            if (cover <= 0.f || !counts(part)) continue;
            float* const row = &all[i * columns];
            for (std::size_t c = 0; c < columns; ++c) row[c] *= 1.f - cover;
            row[s.part] += cover;
        }
    }
    return all;
}

std::vector<float> Parts::share(const std::string& name, const std::vector<Vector3>& points) const {
    const std::size_t part = number(name);
    const auto all = shares(points, [](const Part&) { return true; });
    std::vector<float> out(points.size());
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = std::min(all[i * parts_.size() + part], 1.f);
    return out;
}

std::vector<float> Parts::share(const std::string& name, const BufferGeometry& skin) const { return share(name, placesOf(skin)); }

std::vector<float> Parts::detail(const std::vector<Vector3>& points) const {
    check();
    std::vector<float> out(points.size(), 1.f);
    if (std::all_of(parts_.begin(), parts_.end(), [](const Part& p) { return !(p.detail > 0.f); })) return out;
    const auto all = shares(points, [](const Part& p) { return p.detail > 0.f; });
    for (std::size_t i = 0; i < out.size(); ++i) {
        const auto row = all.begin() + static_cast<std::ptrdiff_t>(i * parts_.size()), end = row + static_cast<std::ptrdiff_t>(parts_.size());
        const auto most = std::max_element(row, end);
        // The rest of it is of parts that say nothing and sit on none that does.
        if (*most > 1.f - std::accumulate(row, end, 0.f)) out[i] = parts_[static_cast<std::size_t>(most - row)].detail;
    }
    return out;
}

std::vector<float> Parts::detail(const BufferGeometry& skin) const { return detail(placesOf(skin)); }

std::vector<SkinPart> Parts::held(const std::vector<Vector3>& points) const {
    check();
    const auto all = shares(points, [](const Part& p) { return !p.bones.empty(); });
    std::vector<SkinPart> out;
    for (std::size_t k = 0; k < parts_.size(); ++k) {
        if (parts_[k].bones.empty()) continue;
        auto& piece = out.emplace_back(SkinPart{parts_[k].bones, std::vector<float>(points.size()), parts_[k].soft});
        for (std::size_t i = 0; i < points.size(); ++i) piece.share[i] = all[i * parts_.size() + k];
    }
    return out;
}

std::vector<SkinPart> Parts::held(const BufferGeometry& skin) const { return held(placesOf(skin)); }

std::vector<Finer> Parts::finer() const {
    check();
    std::vector<Finer> out;
    for (const Shape& s : shapes_) {
        const Part& part = parts_[s.part];
        if (!(part.cell > 0.f)) continue;
        out.push_back({s.box, part.cell});
        if (part.mirrored) out.push_back({{{-s.box.max().x, s.box.min().y, s.box.min().z}, {-s.box.min().x, s.box.max().y, s.box.max().z}}, part.cell});
    }
    return out;
}

Surface sdf::mesh(const Parts& parts, const Box3& box, float cell, const MeshOptions& options, std::size_t batch) {
    MeshOptions all = options;
    const auto own = parts.finer();
    all.finer.insert(all.finer.end(), own.begin(), own.end());
    return meshInBatches(std::cref(parts), box, cell, all, batch);
}
