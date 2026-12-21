#include "threepp/ui/FileDialog.hpp"

#include "threepp/ui/Document.hpp"
#include "threepp/ui/Svg.hpp"
#include "threepp/ui/Table.hpp"
#include "threepp/ui/Widgets.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>

#ifdef __EMSCRIPTEN__
#include "threepp/utils/WebDownload.hpp"
#include "threepp/utils/WebUpload.hpp"

#include <optional>
#include <utility>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace threepp;
using namespace threepp::ui;

namespace fs = std::filesystem;

namespace {

    // Where the last one was left, for the next to begin there.
    fs::path& lastFolder() {
        static fs::path folder;
        return folder;
    }

    std::string lower(std::string text) {
        for (auto& c : text) c = (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
        return text;
    }

    std::string trimmed(const std::string& text) {
        const auto from = text.find_first_not_of(" \t\r\n");
        if (from == std::string::npos) return {};
        return text.substr(from, text.find_last_not_of(" \t\r\n") - from + 1);
    }

    bool hasExtension(const fs::path& file, const std::vector<std::string>& extensions) {
        if (extensions.empty()) return true;
        return std::ranges::find(extensions, lower(FileDialog::utf8(file.extension()))) != extensions.end();
    }

    std::string sizeText(std::uintmax_t bytes) {
        if (bytes < 1024) return std::to_string(bytes) + " B";
        const char* units[] = {"KB", "MB", "GB", "TB"};
        double size = static_cast<double>(bytes);
        int unit = -1;
        while (size >= 1024.0 && unit < 3) {
            size /= 1024.0;
            ++unit;
        }
        char text[32];
        std::snprintf(text, sizeof(text), size < 10.0 ? "%.1f %s" : "%.0f %s", size, units[unit]);
        return text;
    }

    std::string timeText(fs::file_time_type time) {
        if (time == fs::file_time_type{}) return {};
        // The clock of files is not the clock of the calendar everywhere: through now.
        const auto at = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                time - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
        const std::time_t t = std::chrono::system_clock::to_time_t(at);
        std::tm local{};
#ifdef _WIN32
        localtime_s(&local, &t);
#else
        localtime_r(&t, &local);
#endif
        char text[32];
        std::strftime(text, sizeof(text), "%Y-%m-%d %H:%M", &local);
        return text;
    }

#ifdef __EMSCRIPTEN__
    // When a file was last written and how large it is, to tell whether it just was.
    std::optional<std::pair<fs::file_time_type, std::uintmax_t>> stamp(const fs::path& file) {
        std::error_code ec;
        const auto size = fs::file_size(file, ec);
        if (ec) return std::nullopt;
        const auto time = fs::last_write_time(file, ec);
        if (ec) return std::nullopt;
        return std::pair{time, size};
    }
#endif

    const char* kFolderIcon =R"(<svg viewBox="0 0 16 16"><path d="M1.5 3.5h4.2l1.6 1.6h7.2v8.4h-13z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></svg>)";
    const char* kFileIcon = R"(<svg viewBox="0 0 16 16"><path d="M3.5 1.5h6l3 3v10h-9z M9.5 1.5v3h3" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></svg>)";

}// namespace

std::string FileDialog::utf8(const fs::path& path) {
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

fs::path FileDialog::fromUtf8(const std::string& text) {
    return std::u8string(text.begin(), text.end());
}

std::vector<FileDialog::Entry> FileDialog::list(const fs::path& folder, const std::vector<std::string>& extensions,
                                                bool hidden, std::error_code& error) {

    std::vector<Entry> entries;
    fs::directory_iterator it(folder, fs::directory_options::skip_permission_denied, error);
    if (error) return entries;

    // increment(ec) and not a range-for, whose ++ throws.
    for (std::error_code step; it != fs::directory_iterator(); it.increment(step)) {
        if (step) break;
        try {
            const auto name = it->path().filename();
            if (!hidden && utf8(name).starts_with(".")) continue;
            std::error_code ec;
            Entry entry{name, it->is_directory(ec)};
            if (ec) continue;
            if (!entry.folder) {
                if (!hasExtension(name, extensions)) continue;
                entry.size = it->file_size(ec);
                if (ec) entry.size = 0;
            }
            entry.modified = it->last_write_time(ec);
            if (ec) entry.modified = {};
            entries.push_back(std::move(entry));
        } catch (const std::exception&) {
            // A name the platform cannot describe costs that entry, not the folder.
        }
    }

    std::ranges::sort(entries, [](const Entry& a, const Entry& b) {
        if (a.folder != b.folder) return a.folder;
        return Table::compareText(utf8(a.name), utf8(b.name)) < 0;
    });
    return entries;
}

FileDialog& FileDialog::open(Document& document, std::string title, Options options,
                             std::function<void(const fs::path&)> chosen) {
    auto dialog = std::make_shared<FileDialog>(std::move(title), std::move(options), std::move(chosen));
    document.openDialog(dialog);
    return *dialog;
}

FileDialog::FileDialog(std::string title, Options options, std::function<void(const fs::path&)> chosen)
    : Dialog(std::move(title)), options_(std::move(options)), chosen_(std::move(chosen)),
      folderIcon_(Svg::parse(kFolderIcon)), fileIcon_(Svg::parse(kFileIcon)) {

    addClass("ui-file-dialog");
    for (auto& extension : options_.extensions) {
        extension = lower(extension);
        if (!extension.empty() && extension.front() != '.') extension.insert(extension.begin(), '.');
    }

    auto& rows = body();
#ifdef __EMSCRIPTEN__
    // The page's disk is in its memory and starts empty: what there is to open comes
    // from the visitor's computer, and what is saved goes back to it.
    if (options_.mode == Mode::Open) {
        auto& upload = rows.add<Element>().addClass("ui-upload-row");
        upload.add<Button>("Upload from your computer...", [this] { upload_ = web::requestUpload(folder_); });
        upload.add<Label>("Files are kept in this page until it is closed").addClass("muted");
    } else {
        rows.add<Label>("Saving also downloads the file to your computer").addClass("muted");
    }
#endif
    crumbs_ = &rows.add<Element>().addClass("ui-crumbs");
    table_ = &rows.add<Table>();
    table_->addColumn("Name", [this](size_t i) { return utf8(entries_[i].name); })
            .setGrow(1)
            .setContent([this](size_t i, Element& cell) {
                cell.clear();
                cell.add<ImageView>(entries_[i].folder ? folderIcon_ : fileIcon_).addClass("ui-icon");
                cell.add<Label>(utf8(entries_[i].name));
            });
    table_->addColumn("Size", [this](size_t i) { return entries_[i].folder ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(entries_[i].size); }, 0)
            .setWidth(84)
            .setContent([this](size_t i, Element& cell) {
                cell.clear();
                if (!entries_[i].folder) cell.add<Label>(sizeText(entries_[i].size));
            });
    table_->addColumn("Modified", [this](size_t i) { return timeText(entries_[i].modified); }).setWidth(140);
    table_->setRowClass([this](size_t i) { return entries_[i].folder ? "ui-folder" : ""; });
    table_->onSelect([this](size_t i) {
        if (!entries_[i].folder) name_->setText(utf8(entries_[i].name));
    });
    table_->onActivate([this](size_t i) {
        const auto& entry = entries_[i];
        if (entry.folder) {
            show(folder_ / entry.name);
        } else {
            take(folder_ / entry.name);
        }
    });

    note_ = &rows.add<Label>("");
    note_->addClass("muted").setVisible(false);

    auto& below = rows.add<Element>().addClass("ui-name-row");
    name_ = &below.add<TextField>(options_.name, options_.mode == Mode::Save ? "Name" : "Name or path");
    name_->onSubmit([this](const std::string&) { accept(); });
    if (!options_.extensions.empty()) {
        std::string these;
        for (const auto& extension : options_.extensions) these += (these.empty() ? "" : ", ") + extension;
        filter_ = &below.add<Select>(std::vector<std::string>{these, "All files"});
        filter_->onChange([this](int index) {
            all_ = index == 1;
            fill();
        });
    }

    action("Cancel");
    auto& go = foot().add<Button>(options_.mode == Mode::Save ? "Save" : "Open", [this] { accept(); });
    setPrimary(go);

    // Where it begins: what it was given, the folder of a file it was given, or where the
    // last one was left; and up from a folder that is not there to one that is.
    std::error_code ec;
    fs::path start = !options_.folder.empty()   ? options_.folder
                     : !lastFolder().empty() ? lastFolder()
                                             : fs::current_path(ec);
    std::string chosenName;
    if (fs::is_regular_file(start, ec)) {
        chosenName = utf8(start.filename());
        if (options_.name.empty()) name_->setText(chosenName);
        start = start.parent_path();
    }
    start = fs::absolute(start, ec);
    while (!start.empty() && !fs::is_directory(start, ec) && start.has_parent_path() && start.parent_path() != start) {
        start = start.parent_path();
    }
    show(start);
    for (size_t i = 0; i < entries_.size() && !chosenName.empty(); ++i) {
        if (utf8(entries_[i].name) == chosenName) {
            table_->setSelected(i);
            table_->scrollToRow(i);
        }
    }
}

void FileDialog::show(const fs::path& folder) {
    std::error_code ec;
    fs::path at = fs::weakly_canonical(fs::absolute(folder, ec), ec);
    if (ec || at.empty()) at = folder;
    // "C:\models\" and "C:\models" are one folder, and the first has an empty last part.
    if (!at.has_filename() && at.has_relative_path()) at = at.parent_path();
    folder_ = at;
    path();
    fill();
}

void FileDialog::path() {

    crumbs_->clear();
    std::vector<fs::path> steps;
    for (fs::path at = folder_; !at.empty(); at = at.parent_path()) {
        steps.push_back(at);
        if (at.parent_path() == at) break;
    }
    std::ranges::reverse(steps);

#ifdef _WIN32
    // The drives, where the path begins.
    std::vector<std::string> drives;
    const DWORD present = GetLogicalDrives();
    for (int i = 0; i < 26; ++i) {
        if (present & (1u << i)) drives.push_back(std::string(1, static_cast<char>('A' + i)) + ":");
    }
    const std::string drive = lower(utf8(folder_.root_name()));
    int index = -1;
    for (size_t i = 0; i < drives.size(); ++i) {
        if (lower(drives[i]) == drive) index = static_cast<int>(i);
    }
    if (index >= 0) {
        auto& select = crumbs_->add<Select>(drives, index);
        select.addClass("ui-drive");
        select.onChange([this, drives](int i) { show(fromUtf8(drives[static_cast<size_t>(i)] + "\\")); });
        if (!steps.empty()) steps.erase(steps.begin());// the drive is the root
    }
#endif

    // Between two folders a "/", and none after the root, which is "/" itself.
    bool separate = !crumbs_->children().empty();
    for (size_t i = 0; i < steps.size(); ++i) {
        const fs::path& step = steps[i];
        const bool root = !step.has_relative_path();
        const std::string text = root ? utf8(step) : utf8(step.filename());
        if (text.empty()) continue;
        if (separate) crumbs_->add<Label>("/").addClass("muted").addClass("ui-sep");
        auto& button = crumbs_->add<Button>(text, [this, step] { show(step); });
        button.addClass("flat");
        if (i + 1 == steps.size()) button.addClass("ui-here");
        separate = !root;
    }
}

void FileDialog::fill() {
    std::error_code ec;
    static const std::vector<std::string> every;
    entries_ = list(folder_, all_ ? every : options_.extensions, options_.hidden, ec);
    note_->setVisible(false);
    if (ec) say(utf8(folder_) + " cannot be read: " + ec.message());
    else if (entries_.empty()) say("Nothing here" + std::string(all_ || options_.extensions.empty() ? "" : " of the kind shown"));
    table_->setSelected(std::nullopt);
    table_->setCount(entries_.size());
    table_->refresh();
    if (!entries_.empty()) table_->scrollToRow(0);
}

void FileDialog::up() {
    if (!folder_.has_parent_path() || folder_.parent_path() == folder_) return;
    const auto from = folder_.filename();
    show(folder_.parent_path());
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].folder && entries_[i].name == from) {
            table_->setSelected(i);
            table_->scrollToRow(i);
        }
    }
}

void FileDialog::uploaded(const std::vector<fs::path>& files) {

    show(files.front().parent_path());
    static const std::vector<std::string> every;
    std::vector<fs::path> fitting;
    for (const auto& file : files) {
        if (hasExtension(file, all_ ? every : options_.extensions)) fitting.push_back(file);
    }
    // One file, of the kind asked for: what was meant, taken as a double click would.
    if (files.size() == 1 && fitting.size() == 1) {
        take(fitting.front());
        return;
    }
    if (fitting.empty()) {
        say(files.size() == 1 ? utf8(files.front().filename()) + " is not of the kind shown"
                              : "None of the files uploaded is of the kind shown");
        return;
    }
    // Several, such as a .gltf with its .bin: the first that fits is chosen, to open.
    const auto name = fitting.front().filename();
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!entries_[i].folder && entries_[i].name == name) {
            table_->setSelected(i);
            table_->scrollToRow(i);
        }
    }
    name_->setText(utf8(name));
}

void FileDialog::accept() {

    const std::string typed = trimmed(name_->text());
    if (typed.empty()) {
        if (const auto row = table_->selected(); row && *row < entries_.size()) {
            const auto& entry = entries_[*row];
            if (entry.folder) show(folder_ / entry.name);
            else take(folder_ / entry.name);
        }
        return;
    }
    fs::path named = fromUtf8(typed);
    if (named.is_relative()) named = folder_ / named;
    std::error_code ec;
    if (fs::is_directory(named, ec)) {
        name_->setText("");
        show(named);
        return;
    }
    take(named);
}

void FileDialog::take(fs::path file) {

    std::error_code ec;
    if (options_.mode == Mode::Open) {
        // "alpine" for alpine.json.
        if (!fs::exists(file, ec) && !file.has_extension()) {
            for (const auto& extension : options_.extensions) {
                if (fs::path with = file; fs::is_regular_file(with += fromUtf8(extension), ec)) {
                    file = with;
                    break;
                }
            }
        }
        if (!fs::is_regular_file(file, ec)) {
            say("There is no file " + utf8(file.filename()) + " in " + utf8(file.parent_path()));
            return;
        }
        done(file);
        return;
    }

    if (!file.has_extension() && !options_.extensions.empty()) file += fromUtf8(options_.extensions.front());
    if (!fs::is_directory(file.parent_path(), ec)) {
        say("There is no folder " + utf8(file.parent_path()));
        return;
    }
    if (fs::is_directory(file, ec)) {
        show(file);
        return;
    }
    if (fs::exists(file, ec) && document()) {
        auto& ask = document()->openDialog("Replace " + utf8(file.filename()) + "?");
        ask.label(utf8(file.filename()) + " is there already. Saving replaces it.");
        ask.action("Cancel");
        ask.action("Replace", [self = std::weak_ptr<Element>(weak_from_this()), file] {
            if (const auto alive = std::dynamic_pointer_cast<FileDialog>(self.lock())) alive->done(file);
        }, true);
        return;
    }
    done(file);
}

void FileDialog::done(const fs::path& file) {
    const auto keep = shared_from_this();
    lastFolder() = file.parent_path();
    close();
#ifdef __EMSCRIPTEN__
    // A file saved before the program returns goes to the visitor as a download. One
    // it writes later, it hands over itself.
    const auto before = stamp(file);
    if (chosen_) chosen_(file);
    if (options_.mode == Mode::Save) {
        if (const auto after = stamp(file); after && after != before) web::offerDownload(file);
    }
#else
    if (chosen_) chosen_(file);
#endif
}

void FileDialog::say(const std::string& text) {
    note_->setText(text);
    note_->setVisible(true);
}

void FileDialog::handle(InputEvent& event) {

    if (event.type == InputEvent::Type::KeyDown && !event.handled) {
        const Element* focused = document() ? document()->focused() : nullptr;
        const bool typing = focused && focused->takesText();
        if ((event.key == Key::BACKSPACE && !typing) || (event.key == Key::UP && (event.mods & InputEvent::Alt))) {
            up();
            event.handled = true;
            return;
        }
    }
    Dialog::handle(event);
}

void FileDialog::update(float dt) {

    Dialog::update(dt);
#ifdef __EMSCRIPTEN__
    if (upload_ != 0) {
        if (const auto files = web::takeUploaded(upload_); !files.empty()) {
            upload_ = 0;
            uploaded(files);
        }
    }
#endif
}
