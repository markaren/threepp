// A web page has no disk of its own: what a program writes there goes to a file
// system in the page's memory, where nobody else sees it and where it is gone with
// the page. This hands such a file to the visitor. Web builds only.

#ifndef THREEPP_WEBDOWNLOAD_HPP
#define THREEPP_WEBDOWNLOAD_HPP

#ifdef __EMSCRIPTEN__

#include <filesystem>

namespace threepp::web {

    // Has the browser download `file` under its own name. Returns false if the file
    // cannot be read; what the browser then does with it, the page is not told.
    bool offerDownload(const std::filesystem::path& file);

}// namespace threepp::web

#endif

#endif//THREEPP_WEBDOWNLOAD_HPP
