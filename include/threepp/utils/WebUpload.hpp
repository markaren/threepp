// A web page has no disk of its own: what a program reads there comes from a file
// system in the page's memory, which starts empty. This brings the visitor's files
// into it, through the browser's own file picker. Web builds only.

#ifndef THREEPP_WEBUPLOAD_HPP
#define THREEPP_WEBUPLOAD_HPP

#ifdef __EMSCRIPTEN__

#include <filesystem>
#include <vector>

namespace threepp::web {

    // Opens the browser's file picker, where several files can be chosen. They are
    // written into `folder` a little later, as reading them is asynchronous. Returns
    // the number to ask takeUploaded() with. A browser opens the picker only shortly
    // after a click or a key press.
    int requestUpload(const std::filesystem::path& folder);

    // The files that request `upload` wrote, all of them at once, in the order they
    // were chosen. Empty while they are being read, afterwards, and when the picker
    // was closed without a choice.
    [[nodiscard]] std::vector<std::filesystem::path> takeUploaded(int upload);

}// namespace threepp::web

#endif

#endif//THREEPP_WEBUPLOAD_HPP
