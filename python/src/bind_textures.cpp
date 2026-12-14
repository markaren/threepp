// Textures and their enums. Texture derives from EventDispatcher (no virtual
// base), so it binds straightforwardly. Registered before materials so their
// texture-map slots resolve.
#include "bindings.hpp"

#include "threepp/constants.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "threepp/textures/Texture.hpp"

#include <pybind11/numpy.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace threepp;

namespace threepp_py {

    using Pixels = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

    // `data` as 8-bit pixels. Anything that is not a whole number from 0 to 255 would become another colour.
    static Pixels to_pixels(const py::object& data, const std::string& what) {
        const auto a = py::array::ensure(data);
        if (!a) throw py::type_error(what + ": expected a (height, width, channels) array");
        const char kind = a.dtype().kind();
        if (kind != 'u' && kind != 'i') {
            throw py::value_error(what + ": the pixels must be uint8, not " + std::string(py::str(a.dtype())) +
                                  "; for a float image in 0 to 1: (image * 255 + 0.5).astype(np.uint8)");
        }
        if (kind != 'u' || a.itemsize() != 1) {
            const auto wide = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(a);
            if (!std::all_of(wide.data(), wide.data() + wide.size(), [](std::int64_t v) { return v >= 0 && v <= 255; })) {
                throw py::value_error(what + ": the pixels must be 0 to 255");
            }
        }
        return Pixels::ensure(a);
    }

    void init_textures(py::module_& m) {

        py::enum_<TextureWrapping>(m, "TextureWrapping")
                .value("Repeat", TextureWrapping::Repeat)
                .value("ClampToEdge", TextureWrapping::ClampToEdge)
                .value("MirroredRepeat", TextureWrapping::MirroredRepeat);

        py::enum_<Filter>(m, "Filter")
                .value("Nearest", Filter::Nearest)
                .value("NearestMipmapNearest", Filter::NearestMipmapNearest)
                .value("NearestMipmapLinear", Filter::NearestMipmapLinear)
                .value("Linear", Filter::Linear)
                .value("LinearMipmapNearest", Filter::LinearMipmapNearest)
                .value("LinearMipmapLinear", Filter::LinearMipmapLinear);

        py::enum_<Mapping>(m, "Mapping")
                .value("UV", Mapping::UV)
                .value("CubeReflection", Mapping::CubeReflection)
                .value("CubeRefraction", Mapping::CubeRefraction)
                .value("EquirectangularReflection", Mapping::EquirectangularReflection)
                .value("EquirectangularRefraction", Mapping::EquirectangularRefraction);

        py::enum_<ColorSpace>(m, "ColorSpace")
                .value("NoColorSpace", ColorSpace::NoColorSpace)
                .value("Linear", ColorSpace::Linear)
                .value("SRGB", ColorSpace::sRGB);

        py::class_<Texture, std::shared_ptr<Texture>>(m, "Texture")
                .def(py::init([] { return Texture::create(); }))
                .def_readwrite("name", &Texture::name)
                .def_readwrite("wrap_s", &Texture::wrapS)
                .def_readwrite("wrap_t", &Texture::wrapT)
                .def_readwrite("mag_filter", &Texture::magFilter)
                .def_readwrite("min_filter", &Texture::minFilter)
                .def_readwrite("anisotropy", &Texture::anisotropy)
                .def_readwrite("offset", &Texture::offset)
                .def_readwrite("repeat", &Texture::repeat)
                .def_readwrite("center", &Texture::center)
                .def_readwrite("rotation", &Texture::rotation)
                .def_readwrite("mapping", &Texture::mapping)
                .def_readwrite("generate_mipmaps", &Texture::generateMipmaps)
                .def_readwrite("color_space", &Texture::colorSpace)
                // Which UV set the texture samples: 0 = "uv", 1 = "uv2", 2 = "uv3"
                // (three.js Texture.channel).
                .def_readwrite("channel", &Texture::channel)
                // In-place re-bake of a float_texture's pixels: same allocation,
                // same Texture object, new radiance. The point is the ping-pong
                // a moving sun needs — write the BACK texture, then swap
                // scene.environment onto it — without churning two allocations
                // per bake. Shape must match what the texture was created at.
                .def("update_float",
                     [](Texture& t, py::array_t<float, py::array::c_style | py::array::forcecast> data) {
                         if (t.images().empty() || !t.image().isFloat())
                             throw std::runtime_error("update_float: not a float texture (see tp.float_texture)");
                         if (data.ndim() != 3)
                             throw std::runtime_error("update_float: expected a 3-D (height, width, channels) array");
                         auto& img = t.image();
                         const auto h = static_cast<unsigned int>(data.shape(0));
                         const auto w = static_cast<unsigned int>(data.shape(1));
                         const auto c = static_cast<unsigned int>(data.shape(2));
                         if (w != img.width() || h != img.height())
                             throw std::runtime_error("update_float: shape does not match the texture "
                                                      "(it is never resized — make a new one instead)");
                         if (c != 3 && c != 4)
                             throw std::runtime_error("update_float: channels must be 3 (RGB) or 4 (RGBA)");
                         auto& dst = img.data<float>();
                         const size_t texels = static_cast<size_t>(w) * h;
                         if (dst.size() != texels * 4) dst.resize(texels * 4);
                         const float* src = data.data();
                         if (c == 4) {
                             std::copy_n(src, texels * 4, dst.data());
                         } else {
                             for (size_t i = 0; i < texels; ++i) {
                                 dst[i * 4 + 0] = src[i * 3 + 0];
                                 dst[i * 4 + 1] = src[i * 3 + 1];
                                 dst[i * 4 + 2] = src[i * 3 + 2];
                                 dst[i * 4 + 3] = 1.f;
                             }
                         }
                         // No longer the picture of the file it came from
                         t.sourceFile.clear();
                         t.encodedSource = {};
                         t.needsUpdate();
                     },
                     py::arg("data"),
                     "Rewrite a float texture's pixels in place from a (height, width, 3|4) float32 "
                     "array of the SAME size, and mark it dirty. For ping-ponging a procedural sky.")
                // The uint8 sibling of update_float, for textures that change
                // every frame (a sensor readout panel, a live minimap). Same
                // contract: same allocation, same Texture object, new pixels.
                .def("update_data",
                     [](Texture& t, const py::object& pixels) {
                         const auto data = to_pixels(pixels, "update_data");
                         if (t.images().empty() || t.image().isFloat() || t.image().isHalfFloat())
                             throw std::runtime_error("update_data: not a uint8 texture (see tp.data_texture)");
                         if (data.ndim() != 3)
                             throw std::runtime_error("update_data: expected a 3-D (height, width, channels) array");
                         auto& img = t.image();
                         const auto h = static_cast<unsigned int>(data.shape(0));
                         const auto w = static_cast<unsigned int>(data.shape(1));
                         const auto c = static_cast<unsigned int>(data.shape(2));
                         if (w != img.width() || h != img.height())
                             throw std::runtime_error("update_data: shape does not match the texture "
                                                      "(it is never resized — make a new one instead)");
                         if (c != 3 && c != 4)
                             throw std::runtime_error("update_data: channels must be 3 (RGB) or 4 (RGBA)");
                         auto& dst = img.data<unsigned char>();
                         const size_t texels = static_cast<size_t>(w) * h;
                         if (dst.size() != texels * 4) dst.resize(texels * 4);
                         const std::uint8_t* src = data.data();
                         if (c == 4) {
                             std::copy_n(src, texels * 4, dst.data());
                         } else {
                             for (size_t i = 0; i < texels; ++i) {
                                 dst[i * 4 + 0] = src[i * 3 + 0];
                                 dst[i * 4 + 1] = src[i * 3 + 1];
                                 dst[i * 4 + 2] = src[i * 3 + 2];
                                 dst[i * 4 + 3] = 255;
                             }
                         }
                         t.sourceFile.clear();
                         t.encodedSource = {};
                         t.needsUpdate();
                     },
                     py::arg("data"),
                     "Rewrite a uint8 texture's pixels in place from a (height, width, 3|4) uint8 "
                     "array of the SAME size, and mark it dirty. For per-frame panels "
                     "(sensor readouts) without churning texture allocations. Raises ValueError for "
                     "pixels that are not whole numbers from 0 to 255.")
                // update_data's counterpart: the pixels of a uint8 texture as a copy.
                // The procedural bakers (TreeTextures, make_bark_textures) hand back a
                // Texture; this is how their pixels reach a file or an asset builder.
                .def("to_numpy",
                     [](const Texture& t) {
                         if (t.images().empty() || t.image().isFloat() || t.image().isHalfFloat())
                             throw std::runtime_error("to_numpy: not a uint8 texture");
                         const auto& img = t.image();
                         const auto& src = img.data<unsigned char>();
                         const auto h = static_cast<py::ssize_t>(img.height());
                         const auto w = static_cast<py::ssize_t>(img.width());
                         if (h == 0 || w == 0 || src.size() % static_cast<size_t>(h * w) != 0)
                             throw std::runtime_error("to_numpy: the image has no whole number of channels");
                         const auto c = static_cast<py::ssize_t>(src.size() / static_cast<size_t>(h * w));
                         py::array_t<std::uint8_t> out({h, w, c});
                         std::memcpy(out.mutable_data(), src.data(), src.size());
                         return out;
                     },
                     "A copy of a uint8 texture's pixels as a (height, width, channels) uint8 array, "
                     "rows in the texture's own order.")
                .def("needs_update", &Texture::needsUpdate)
                .def("update_matrix", &Texture::updateMatrix)
                .def("dispose", &Texture::dispose)
                .def("__repr__", [](const Texture& t) { return "<threepp.Texture name='" + t.name + "'>"; });

        // ── Textures authored in Python ───────────────────────────────────────
        // The counterpart to BufferGeometry.set_attribute: geometry could already
        // be built from numpy, but every texture had to arrive through a LOADER or
        // a purpose-built baker (TerrainGenerator.bake_splat_texture,
        // TreeTextures), so a procedural material was not expressible from Python
        // at all. RGB or RGBA uint8, row-major, row 0 is v = 0.
        m.def("data_texture",
              [](const py::object& pixels, bool srgb) -> std::shared_ptr<Texture> {
                  const auto data = to_pixels(pixels, "data_texture");
                  if (data.ndim() != 3)
                      throw std::runtime_error("data_texture: expected a 3-D (height, width, channels) array");
                  const auto h = static_cast<unsigned int>(data.shape(0));
                  const auto w = static_cast<unsigned int>(data.shape(1));
                  const auto c = static_cast<unsigned int>(data.shape(2));
                  if (c != 3 && c != 4)
                      throw std::runtime_error("data_texture: channels must be 3 (RGB) or 4 (RGBA)");
                  if (w == 0 || h == 0)
                      throw std::runtime_error("data_texture: zero-sized image");
                  // The image is stored RGBA regardless: a 3-channel source is
                  // widened here rather than at every sampling site downstream.
                  std::vector<unsigned char> buf(static_cast<size_t>(w) * h * 4, 255);
                  const std::uint8_t* src = data.data();
                  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                      buf[i * 4 + 0] = src[i * c + 0];
                      buf[i * 4 + 1] = src[i * c + 1];
                      buf[i * 4 + 2] = src[i * c + 2];
                      if (c == 4) buf[i * 4 + 3] = src[i * c + 3];
                  }
                  auto tex = DataTexture::create(ImageData(std::move(buf)), w, h);
                  // sRGB for anything the eye reads as a colour (albedo, emissive);
                  // Linear for data maps (roughness, metalness, AO) -- tagging a
                  // roughness map sRGB silently gamma-curves the values.
                  tex->colorSpace = srgb ? ColorSpace::sRGB : ColorSpace::Linear;
                  tex->magFilter = Filter::Linear;
                  tex->minFilter = Filter::LinearMipmapLinear;
                  tex->wrapS = TextureWrapping::Repeat;
                  tex->wrapT = TextureWrapping::Repeat;
                  tex->needsUpdate();
                  return tex;
              },
              py::arg("data"), py::arg("srgb") = true,
              "Build a Texture from a (height, width, 3|4) uint8 numpy array. "
              "srgb=True for colour maps (map, emissive_map); srgb=False for data "
              "maps (roughness_map, metalness_map, ao_map). Raises ValueError for pixels that "
              "are not whole numbers from 0 to 255, a float image among them.");

        // ── HDR environments authored in Python ───────────────────────────────
        // data_texture above is uint8, which cannot carry a sky: an equirect env
        // spans a sun disc at ~10^4 and a night horizon at ~10^-3, and 8 bits
        // quantises both to nothing. This is the float sibling — the same buffer
        // C++ builds by hand for a procedural sky (examples/vulkan/vulkan_fjord),
        // so a numpy sky model can drive scene.environment / scene.background
        // and, on Vulkan, the IBL that lights the scene.
        //
        // Re-assigning scene.environment is NOT cheap (re-upload + PMREM +
        // device idle + a cold ReSTIR start), so a day/night cycle should
        // ping-pong two of these and re-bake on a throttle, not every frame.
        m.def("float_texture",
              [](py::array_t<float, py::array::c_style | py::array::forcecast> data) -> std::shared_ptr<Texture> {
                  if (data.ndim() != 3)
                      throw std::runtime_error("float_texture: expected a 3-D (height, width, channels) array");
                  const auto h = static_cast<unsigned int>(data.shape(0));
                  const auto w = static_cast<unsigned int>(data.shape(1));
                  const auto c = static_cast<unsigned int>(data.shape(2));
                  if (c != 3 && c != 4)
                      throw std::runtime_error("float_texture: channels must be 3 (RGB) or 4 (RGBA)");
                  if (w == 0 || h == 0)
                      throw std::runtime_error("float_texture: zero-sized image");
                  // Stored RGBA regardless, like data_texture: the upload path
                  // wants four channels and widening here beats widening at
                  // every sampling site.
                  std::vector<float> buf(static_cast<size_t>(w) * h * 4, 1.f);
                  const float* src = data.data();
                  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                      buf[i * 4 + 0] = src[i * c + 0];
                      buf[i * 4 + 1] = src[i * c + 1];
                      buf[i * 4 + 2] = src[i * c + 2];
                      if (c == 4) buf[i * 4 + 3] = src[i * c + 3];
                  }
                  auto tex = Texture::create(Image(std::move(buf), w, h));
                  tex->format = Format::RGBA;
                  tex->type = Type::Float;
                  // Linear, always: an HDR buffer IS radiance. Tagging it sRGB
                  // would gamma-curve values that are already linear.
                  tex->colorSpace = ColorSpace::Linear;
                  // The one mapping a sky wants; harmless on a plain map slot,
                  // where the material's own UVs are used instead.
                  tex->mapping = Mapping::EquirectangularReflection;
                  tex->needsUpdate();
                  return tex;
              },
              py::arg("data"),
              "Build a float (HDR) Texture from a (height, width, 3|4) float32 numpy array: "
              "RGBA, linear, equirectangular. This is the sky/IBL texture type — assign it to "
              "scene.environment and scene.background. Row 0 is the NADIR (elevation -90 deg) "
              "and the last row the zenith, so row i sits at elevation "
              "((i + 0.5) / height - 0.5) * 180 deg; column 0 is u = 0. This is the reverse "
              "of a Radiance .hdr file, whose first row is the zenith: an array read from "
              "one (demo_common.read_radiance_hdr) needs [::-1] before it comes here. Use "
              "Texture.update_float to re-bake one in place.");
    }

}// namespace threepp_py
