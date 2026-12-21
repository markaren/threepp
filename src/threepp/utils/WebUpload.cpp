#include "threepp/utils/WebUpload.hpp"

#ifdef __EMSCRIPTEN__

#include <emscripten.h>

#include <cstdlib>
#include <sstream>
#include <string>

EM_JS_DEPS(threepp_webupload, "$FS,$UTF8ToString,$stringToNewUTF8");

// JS strings in double quotes only: the C preprocessor mangles the others.
//
// The picker is a hidden <input type=file> made on demand. Each chosen file is read
// whole and written into the folder; a failed read is reported in the console and
// skipped. The paths are handed over together once every file is written, so that a
// .gltf is never taken before its .bin is there.
EM_JS(void, threepp_request_upload, (int upload, const char* folder), {
    const dir = UTF8ToString(folder);
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    input.style.display = "none";
    input.addEventListener("change", async () => {
        const paths = [];
        for (const file of Array.from(input.files)) {
            try {
                const data = new Uint8Array(await file.arrayBuffer());
                const path = (dir.endsWith("/") ? dir : dir + "/") + file.name;
                FS.writeFile(path, data);
                paths.push(path);
            } catch (e) {
                console.error("upload of " + file.name + " failed: " + e);
            }
        }
        input.remove();
        Module.threeppUploads = Module.threeppUploads || {};
        Module.threeppUploads[upload] = paths;
    });
    input.addEventListener("cancel", () => input.remove());
    document.body.appendChild(input);
    input.click();
});

// Newline-joined paths, or null when nothing has arrived. Caller frees.
EM_JS(char*, threepp_take_uploads, (int upload), {
    const uploads = Module.threeppUploads;
    if (!uploads || !uploads[upload]) return 0;
    const paths = uploads[upload];
    delete uploads[upload];
    return stringToNewUTF8(paths.join(String.fromCharCode(10)));
});

int threepp::web::requestUpload(const std::filesystem::path& folder) {

    static int count = 0;
    const int upload = ++count;
    threepp_request_upload(upload, folder.generic_string().c_str());
    return upload;
}

std::vector<std::filesystem::path> threepp::web::takeUploaded(int upload) {

    std::vector<std::filesystem::path> paths;
    char* joined = threepp_take_uploads(upload);
    if (!joined) return paths;

    std::istringstream lines(joined);
    std::free(joined);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty()) paths.emplace_back(line);
    }
    return paths;
}

#endif
