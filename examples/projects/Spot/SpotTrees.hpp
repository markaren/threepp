// The card trees of threepp_data (models/fjord/trees): Poly Haven's scanned
// fir_tree_01, pine_tree_01 and tree_small_02 (all CC0), rebuilt as card
// trees: the trunk and the thick limbs kept as decimated wood, the foliage
// gathered into clusters, each cluster a card showing a rendered image of real
// needles or leaves. Three variants per species, about 1400 leaf triangles each.
//
// <species>.tree holds every mesh of a species quantised (16-bit positions and
// UVs, 8-bit normals and baked canopy occlusion); the atlases and bark are
// lossy WebP beside it. README.md in threepp_data/models/fjord has the sources
// and the licence.

#ifndef THREEPP_EXAMPLES_SPOT_TREES_HPP
#define THREEPP_EXAMPLES_SPOT_TREES_HPP

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/extras/vegetation/CanopyForest.hpp"
#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/utils/BufferGeometryUtils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace spot::flora {

    namespace detail {

        // Every mesh of one species, by its name in the file ("card0_leaf",
        // "card2_trunk", "card1_wood1", ...).
        using TreeMeshes = std::unordered_map<std::string, std::shared_ptr<threepp::BufferGeometry>>;

        struct Reader {
            const std::vector<char>& b;
            size_t at = 0;

            template<class T>
            T get() {
                if (at + sizeof(T) > b.size()) throw std::runtime_error("tree file truncated");
                T v;
                std::memcpy(&v, b.data() + at, sizeof(T));
                at += sizeof(T);
                return v;
            }
            template<class T>
            void array(std::vector<T>& out, size_t n) {
                if (at + n * sizeof(T) > b.size()) throw std::runtime_error("tree file truncated");
                out.resize(n);
                std::memcpy(out.data(), b.data() + at, n * sizeof(T));
                at += n * sizeof(T);
            }
        };

        // Reads <species>.tree (format "TRE1"). Positions in metres, y up, the
        // tree standing on the origin.
        inline TreeMeshes loadTreeFile(const std::filesystem::path& path) {
            using namespace threepp;
            std::ifstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("cannot open " + path.string());
            std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            Reader r{bytes};
            char magic[4];
            for (char& c : magic) c = r.get<char>();
            if (std::memcmp(magic, "TRE1", 4) != 0) throw std::runtime_error("not a TRE1 file: " + path.string());

            TreeMeshes out;
            const auto meshCount = r.get<uint32_t>();
            for (uint32_t m = 0; m < meshCount; ++m) {
                const auto nameLen = r.get<uint8_t>();
                std::string name(nameLen, '\0');
                for (auto& c : name) c = r.get<char>();
                const auto nv = r.get<uint32_t>();
                const auto nt = r.get<uint32_t>();
                const auto flags = r.get<uint8_t>();
                float pmin[3], pmax[3], uvmin[2], uvmax[2];
                for (float& v : pmin) v = r.get<float>();
                for (float& v : pmax) v = r.get<float>();
                for (float& v : uvmin) v = r.get<float>();
                for (float& v : uvmax) v = r.get<float>();

                std::vector<uint16_t> qp, qu;
                std::vector<int8_t> qn;
                std::vector<uint8_t> qc;
                r.array(qp, size_t(nv) * 3);
                r.array(qn, size_t(nv) * 4);
                r.array(qu, size_t(nv) * 2);
                if (flags & 1u) r.array(qc, size_t(nv) * 4);

                std::vector<unsigned int> index(size_t(nt) * 3);
                if (flags & 2u) {
                    std::vector<uint32_t> i32;
                    r.array(i32, index.size());
                    for (size_t i = 0; i < index.size(); ++i) index[i] = i32[i];
                } else {
                    std::vector<uint16_t> i16;
                    r.array(i16, index.size());
                    for (size_t i = 0; i < index.size(); ++i) index[i] = i16[i];
                }

                std::vector<float> pos(size_t(nv) * 3), nrm(size_t(nv) * 3), uv(size_t(nv) * 2);
                for (size_t i = 0; i < nv; ++i) {
                    for (int k = 0; k < 3; ++k) {
                        pos[i * 3 + k] = pmin[k] + (pmax[k] - pmin[k]) * (float(qp[i * 3 + k]) / 65535.f);
                    }
                    float n[3];
                    for (int k = 0; k < 3; ++k) n[k] = std::max(-1.f, float(qn[i * 4 + k]) / 127.f);
                    const float l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                    for (int k = 0; k < 3; ++k) nrm[i * 3 + k] = l > 1e-6f ? n[k] / l : (k == 1 ? 1.f : 0.f);
                    for (int k = 0; k < 2; ++k) {
                        uv[i * 2 + k] = uvmin[k] + (uvmax[k] - uvmin[k]) * (float(qu[i * 2 + k]) / 65535.f);
                    }
                }

                auto geo = BufferGeometry::create();
                geo->setIndex(index);
                geo->setAttribute("position", FloatBufferAttribute::create(pos, 3));
                geo->setAttribute("normal", FloatBufferAttribute::create(nrm, 3));
                geo->setAttribute("uv", FloatBufferAttribute::create(uv, 2));
                if (flags & 1u) {
                    std::vector<float> col(size_t(nv) * 3);
                    for (size_t i = 0; i < nv; ++i)
                        for (int k = 0; k < 3; ++k) col[i * 3 + k] = float(qc[i * 4 + k]) / 255.f;
                    geo->setAttribute("color", FloatBufferAttribute::create(col, 3));
                }
                geo->computeBoundingBox();
                geo->computeBoundingSphere();
                out[name] = geo;
            }
            if (r.at != bytes.size()) {
                std::cerr << "[trees] " << path.filename().string() << ": " << (bytes.size() - r.at)
                          << " trailing bytes" << std::endl;
            }
            return out;
        }

        // The trunk and the thick limbs as one geometry, so they draw together.
        inline std::shared_ptr<threepp::BufferGeometry> foldLimbs(
                const std::shared_ptr<threepp::BufferGeometry>& trunk,
                const std::shared_ptr<threepp::BufferGeometry>& limbs) {
            using namespace threepp;
            // Every vertex carries a colour the bark multiplies: white on the
            // trunk, the limbs' own wood colour on the limbs. The limbs have no
            // unwrap (every UV is (0,1)), so they get the mean of their wood
            // texture instead.
            const auto paint = [](const std::shared_ptr<BufferGeometry>& g, const Color& c) {
                auto out = g->clone();
                const auto n = static_cast<size_t>(out->getAttribute<float>("position")->count());
                std::vector<float> col(n * 3);
                for (size_t i = 0; i < n; ++i) {
                    col[i * 3] = c.r;
                    col[i * 3 + 1] = c.g;
                    col[i * 3 + 2] = c.b;
                }
                out->setAttribute("color", FloatBufferAttribute::create(col, 3));
                return out;
            };
            auto t = paint(trunk, Color(1.f, 1.f, 1.f));
            if (!limbs) return t;
            auto l = paint(limbs, Color(0.42f, 0.36f, 0.31f));
            if (auto* uv = l->getAttribute<float>("uv")) {
                auto& a = uv->array();
                for (size_t i = 0; i + 1 < a.size(); i += 2) {// a quiet grey patch of the bark
                    a[i] = 0.31f;
                    a[i + 1] = 0.47f;
                }
            }
            auto merged = mergeBufferGeometries(std::vector<std::shared_ptr<BufferGeometry>>{t, l});
            if (!merged) return trunk;
            merged->computeBoundingBox();
            merged->computeBoundingSphere();
            return merged;
        }

        inline float topOf(const std::shared_ptr<threepp::BufferGeometry>& g) {
            if (!g) return 0.f;
            g->computeBoundingBox();
            return g->boundingBox->max().y;
        }

    }// namespace detail

    // One species' variants. `name` is the file stem in `dir`, `barkRepeat` the
    // trunk material's base colour tiling.
    inline threepp::vegetation::SpeciesVariants loadSpecies(const std::filesystem::path& dir,
                                                            const std::string& name,
                                                            const threepp::Vector2& barkRepeat) {
        using namespace threepp;
        const detail::TreeMeshes meshes = detail::loadTreeFile(dir / (name + ".tree"));
        TextureLoader tl;

        auto bark = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.92f).metalness(0.f));
        // The UVs are glTF-style (v runs down the image), so every image is
        // decoded without the flip. Bark tiling is the glb's texture transform:
        // scale (sx, sy) about the image's top edge.
        bark->map = tl.load(dir / (name + "_bark.webp"), ColorSpace::sRGB, false);
        bark->normalMap = tl.load(dir / (name + "_bark_n.webp"), ColorSpace::Linear, false);
        bark->normalScale.set(0.6f, 0.6f);// the WebP normals are soft; keep them a hint
        bark->vertexColors = true;         // limbs tinted, trunk white (foldLimbs)
        for (auto* t : {bark->map.get(), bark->normalMap.get()}) {
            if (!t) continue;
            t->wrapS = t->wrapT = TextureWrapping::Repeat;
            t->repeat.copy(barkRepeat);
            t->offset.set(0.f, 1.f - barkRepeat.y);
        }

        auto leaves = MeshStandardMaterial::create(
                MeshStandardMaterial::Params{}.color(Color::white).roughness(0.85f).metalness(0.f));
        leaves->map = tl.load(dir / (name + "_card.webp"), ColorSpace::sRGB, false);
        // The atlases pad every card with alpha just under 0.4, so a lower
        // cut-off shows the cards as rectangles.
        leaves->alphaTest = 0.4f;
        leaves->side = Side::Double;
        leaves->vertexColors = true;// the baked canopy occlusion
        leaves->translucency = 0.5f;
        leaves->translucencyColor = Color(0.50f, 0.80f, 0.28f);

        vegetation::SpeciesVariants sv;
        for (int v = 0; v < 3; ++v) {
            const std::string p = "card" + std::to_string(v) + "_";
            const auto leaf = meshes.find(p + "leaf");
            const auto trunk = meshes.find(p + "trunk");
            if (leaf == meshes.end() || trunk == meshes.end()) continue;
            const auto limbs = meshes.find(p + "wood1");
            vegetation::TreeVariant tv;
            tv.leafGeo = leaf->second;
            tv.trunkGeo = detail::foldLimbs(trunk->second, limbs == meshes.end() ? nullptr : limbs->second);
            tv.barkMat = bark;
            tv.leafMat = leaves;
            tv.height = std::max(detail::topOf(tv.leafGeo), detail::topOf(tv.trunkGeo));
            sv.near.push_back(tv);
        }
        return sv;
    }

}// namespace spot::flora

#endif// THREEPP_EXAMPLES_SPOT_TREES_HPP
