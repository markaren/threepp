
#ifndef THREEPP_TEXT_HPP
#define THREEPP_TEXT_HPP

#include "threepp/geometries/ExtrudeTextGeometry.hpp"
#include "threepp/geometries/TextGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/objects/Mesh.hpp"

namespace threepp {

    class Text2D: public Mesh {

    public:
        Text2D(const TextGeometry::Options& opts, const std::string& str = "", const std::shared_ptr<Material>& material = nullptr)
            : Mesh(TextGeometry::create(str, opts), material ? material : SpriteMaterial::create()), options(opts) {}

        void setColor(const Color& color) {

            if (auto m = materials_.front()->as<MaterialWithColor>()) {
                m->color = color;
            }
        }

        void setText(const std::string& str) {

            auto geometry = TextGeometry::create(str, options);
            setGeometry(geometry);
        }

        void setText(const std::string& str, const TextGeometry::Options& opts) {

            auto geometry = TextGeometry::create(str, opts);
            setGeometry(geometry);
        }

        static std::shared_ptr<Text2D> create(const TextGeometry::Options& opts, const std::string& str = "", const std::shared_ptr<Material>& material = nullptr) {

            return std::make_shared<Text2D>(opts, str, material);
        }

        void copy(const Object3D& source, bool recursive = true) override {

            Mesh::copy(source, recursive);

            if (const auto text = dynamic_cast<const Text2D*>(&source)) options = text->options;
        }

    protected:
        std::shared_ptr<Object3D> createDefault() override {

            return create(options);
        }

    private:
        TextGeometry::Options options;
    };

    class Text3D: public Mesh {

    public:
        Text3D(const ExtrudeTextGeometry::Options& opts, const std::string& str = "", const std::shared_ptr<Material>& material = nullptr)
            : Mesh(ExtrudeTextGeometry::create(str, opts), material ? material : MeshBasicMaterial::create()) {}

        void setColor(const Color& color) {

            if (auto m = materials_.front()->as<MaterialWithColor>()) {
                m->color = color;
            }
        }

        void setText(const std::string& str, const ExtrudeTextGeometry::Options& opts) {

            auto geometry = ExtrudeTextGeometry::create(str, opts);
            setGeometry(geometry);
        }

        static std::shared_ptr<Text3D> create(const ExtrudeTextGeometry::Options& opts, const std::string& str = "", const std::shared_ptr<Material>& material = nullptr) {

            return std::make_shared<Text3D>(opts, str, material);
        }

    protected:
        std::shared_ptr<Object3D> createDefault() override {

            // The options name their font by reference, so none are kept: the
            // copy takes the geometry as it is.
            return std::shared_ptr<Text3D>(new Text3D(geometry_, material()));
        }

    private:
        Text3D(const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& material)
            : Mesh(geometry, material) {}
    };

}// namespace threepp

#endif//THREEPP_TEXT_HPP
