
#ifndef THREEPP_URITEXT_HPP
#define THREEPP_URITEXT_HPP

#include "threepp/utils/PathText.hpp"

#include <cctype>
#include <filesystem>
#include <string>

namespace threepp::detail {

    // Percent-decode a URI (RFC 3986): a name with a space arrives as "Base%20Color.jpg".
    // Not for data URIs.
    inline std::string percentDecode(const std::string& uri) {
        std::string out;
        out.reserve(uri.size());
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + c - 'a';
            if (c >= 'A' && c <= 'F') return 10 + c - 'A';
            return -1;
        };
        for (size_t i = 0; i < uri.size(); ++i) {
            if (uri[i] == '%' && i + 2 < uri.size()) {
                int hi = hex(uri[i + 1]);
                int lo = hex(uri[i + 2]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back(static_cast<char>((hi << 4) | lo));
                    i += 2;
                    continue;
                }
            }
            out.push_back(uri[i]);
        }
        return out;
    }

    inline bool isFileUri(const std::string& uri) {
        return uri.starts_with("file://");
    }

    // The path a file: URI names: /home/a.stl for file:///home/a.stl, and C:/a.stl for
    // file:///C:/a.stl as well as for file://C:/a.stl, which ROS tools write.
    inline std::filesystem::path pathFromFileUri(const std::string& uri) {
        auto path = percentDecode(uri.substr(7));
        if (path.starts_with("localhost/")) path.erase(0, 9);
        if (path.size() > 2 && path[0] == '/' && std::isalpha(static_cast<unsigned char>(path[1])) && path[2] == ':') path.erase(0, 1);
        return utils::pathFromUtf8(path);
    }

}// namespace threepp::detail

#endif//THREEPP_URITEXT_HPP
