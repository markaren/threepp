
#include "threepp/utils/WebDownload.hpp"

#ifdef __EMSCRIPTEN__

#include <emscripten.h>

#include <cstddef>
#include <fstream>
#include <iterator>
#include <vector>

EM_JS_DEPS(threepp_webdownload, "$UTF8ToString");

// JS strings in double quotes only: the C preprocessor mangles the others. The bytes
// are copied out, as the memory they lie in may move when it grows.
EM_JS(void, threepp_offer_download, (const char* name, const void* data, size_t size), {
    const blob = new Blob([HEAPU8.slice(data, data + size)], {type: "application/octet-stream"});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = UTF8ToString(name);
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
});

bool threepp::web::offerDownload(const std::filesystem::path& file) {

    std::ifstream in(file, std::ios::binary);
    if (!in) return false;

    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    threepp_offer_download(file.filename().string().c_str(), bytes.data(), bytes.size());

    return true;
}

#endif
