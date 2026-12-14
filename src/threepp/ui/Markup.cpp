
#include "threepp/ui/Markup.hpp"

#include "threepp/ui/TextArea.hpp"

#include "threepp/loaders/TextureLoader.hpp"
#include "threepp/ui/Document.hpp"
#include "threepp/ui/Widgets.hpp"
#include "threepp/utils/Log.hpp"
#include "threepp/utils/NumberText.hpp"
#include "threepp/utils/StringUtils.hpp"

#include <cctype>
#include <cstdlib>
#include <map>

using namespace threepp;
using namespace threepp::ui;

namespace {

    constinit log::Category kLog{"ui"};

    using Attributes = std::map<std::string, std::string>;

    // std::isspace goes by the locale, where a byte of a UTF-8 letter may be a space.
    bool isSpace(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

    bool isName(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_'; }

    void appendUtf8(std::string& out, unsigned long c) {
        if (c < 0x80) out += static_cast<char>(c);
        else if (c < 0x800) {
            out += static_cast<char>(0xC0 | c >> 6);
            out += static_cast<char>(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            out += static_cast<char>(0xE0 | c >> 12);
            out += static_cast<char>(0x80 | (c >> 6 & 0x3F));
            out += static_cast<char>(0x80 | (c & 0x3F));
        }
    }

    // Character references resolved and, outside attributes, white space run together.
    std::string decode(std::string_view text, bool collapse) {
        static const std::map<std::string_view, unsigned long> names{
                {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", 0xA0}, {"deg", 0xB0}, {"plusmn", 0xB1}, {"micro", 0xB5}, {"middot", 0xB7}, {"times", 0xD7}, {"ndash", 0x2013}, {"hellip", 0x2026}, {"larr", 0x2190}, {"uarr", 0x2191}, {"rarr", 0x2192}, {"darr", 0x2193}};
        std::string out;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == '&') {
                const auto end = text.find(';', i);
                if (end != std::string_view::npos && end - i <= 10) {
                    const auto name = text.substr(i + 1, end - i - 1);
                    if (!name.empty() && name[0] == '#') {
                        const bool hex = name.size() > 1 && (name[1] == 'x' || name[1] == 'X');
                        appendUtf8(out, std::strtoul(std::string(name.substr(hex ? 2 : 1)).c_str(), nullptr, hex ? 16 : 10));
                        i = end;
                        continue;
                    }
                    if (const auto it = names.find(name); it != names.end()) {
                        appendUtf8(out, it->second);
                        i = end;
                        continue;
                    }
                }
            }
            if (collapse && text[i] == '\x01') {// a <br>
                while (!out.empty() && out.back() == ' ') out.pop_back();
                out += '\n';
            } else if (collapse && isSpace(text[i])) {
                if (out.empty() || (out.back() != ' ' && out.back() != '\n')) out += ' ';
            } else {
                out += text[i];
            }
        }
        return out;
    }

    float number(const Attributes& a, const std::string& name, float otherwise) {
        const auto it = a.find(name);
        if (it == a.end()) return otherwise;
        std::string_view text = it->second;
        while (!text.empty() && isSpace(text.front())) text.remove_prefix(1);
        float v = 0.f;
        utils::readNumber(text, v);
        return v;
    }

    std::string text(const Attributes& a, const std::string& name, const std::string& otherwise = "") {
        const auto it = a.find(name);
        return it == a.end() ? otherwise : it->second;
    }

    std::shared_ptr<Element> make(const std::string& tag, const Attributes& a) {

        if (tag == "span" || tag == "label") return std::make_shared<Label>();
        if (tag == "button") return std::make_shared<Button>();
        if (tag == "progress") return std::make_shared<Progress>(number(a, "value", 0.f) / number(a, "max", 1.f));
        if (tag == "switch") return std::make_shared<Switch>("", a.contains("checked"));
        if (tag == "checkbox") return std::make_shared<Checkbox>("", a.contains("checked"));
        if (tag == "sparkline") return std::make_shared<Sparkline>(static_cast<size_t>(std::max(2.f, number(a, "capacity", 120.f))));
        if (tag == "plot") {
            ui::Plot::Options options;
            options.title = text(a, "title");
            options.xLabel = text(a, "xlabel");
            options.yLabel = text(a, "ylabel");
            options.window = number(a, "window", 0.f);
            return std::make_shared<ui::Plot>(options);
        }
        if (tag == "panel") return std::make_shared<Panel>(text(a, "title"));
        if (tag == "section") return std::make_shared<Section>(text(a, "title"), !a.contains("closed"));
        if (tag == "img") {
            auto view = std::make_shared<ImageView>();
            const auto src = text(a, "src");
            if (utils::toLower(src).ends_with(".svg")) {
                view->setSvg(Svg::load(src));
            } else if (!src.empty()) {
                auto texture = TextureLoader().load(src, ColorSpace::sRGB);
                if (!texture) {
                    THREEPP_LOG(kLog, Warn) << "<img>: '" << src << "' cannot be read";
                }
                view->setTexture(std::move(texture));
            }
            return view;
        }
        if (tag == "input") {
            const std::string type = text(a, "type", "text");
            if (type == "checkbox") return std::make_shared<Checkbox>("", a.contains("checked"));
            if (type == "range") {
                const float min = number(a, "min", 0.f), max = number(a, "max", 100.f);
                return std::make_shared<Slider>(min, max, number(a, "value", (min + max) * 0.5f), number(a, "step", 0.f));
            }
            if (type == "number") {
                auto field = std::make_shared<NumberField>(number(a, "value", 0.f), number(a, "step", 1.f));
                field->setRange(a.contains("min") ? number(a, "min", 0.f) : -std::numeric_limits<double>::infinity(),
                                a.contains("max") ? number(a, "max", 0.f) : std::numeric_limits<double>::infinity());
                return field;
            }
            if (type == "color") return std::make_shared<ColorField>(Rgba::parse(text(a, "value", "#ffffff")).value_or(Rgba{1.f, 1.f, 1.f, 1.f}).toColor());
            return std::make_shared<TextField>(text(a, "value"), text(a, "placeholder"));
        }
        return std::make_shared<Element>(tag);
    }

    class Parser {

    public:
        explicit Parser(std::string_view html): html_(html) {}

        std::string css;

        // Reads the content of `parent` up to its closing tag, or the end.
        void content(Element& parent, const std::string& closing) {

            // Where a widget keeps its content apart from itself.
            Element* into = &parent;
            if (auto* fields = dynamic_cast<Fields*>(&parent)) into = &fields->body();

            std::string run;// of text
            bool elements = false;
            const auto flush = [&](bool last) {
                const std::string words = decode(run, true);
                run.clear();
                if (words.empty() || words == " ") return;
                const size_t from = words.front() == ' ' ? 1 : 0;
                const std::string trimmed = words.substr(from, words.size() - from - (words.size() > from && words.back() == ' ' ? 1 : 0));
                if (trimmed.empty()) return;
                if (last && !elements && into == &parent) parent.setText(trimmed);
                else into->add<Label>(trimmed);
            };

            while (at_ < html_.size()) {
                if (html_[at_] != '<') {
                    run += html_[at_++];
                    continue;
                }
                if (html_.substr(at_).starts_with("<!--")) {
                    const auto end = html_.find("-->", at_);
                    at_ = end == std::string_view::npos ? html_.size() : end + 3;
                    continue;
                }
                if (html_.substr(at_).starts_with("<!")) {// a doctype
                    skipTo('>');
                    continue;
                }
                if (html_.substr(at_).starts_with("</")) {
                    at_ += 2;
                    const std::string tag = name();
                    skipTo('>');
                    if (tag == closing) {
                        flush(true);
                        return;
                    }
                    THREEPP_LOG(kLog, Warn) << "markup: </" << tag << "> closes nothing" << (closing.empty() ? "" : ", <" + closing + "> is open");
                    continue;
                }
                const size_t start = at_++;
                const std::string tag = name();
                if (tag.empty()) {
                    run += '<';
                    continue;
                }
                bool alone = false;
                const Attributes a = attributes(alone);

                if (tag == "br") {
                    run += '\x01';// see decode()
                    continue;
                }
                if (tag == "style") {
                    const auto end = html_.find("</style>", at_);
                    css += std::string(html_.substr(at_, end == std::string_view::npos ? end : end - at_)) + "\n";
                    at_ = end == std::string_view::npos ? html_.size() : end + 8;
                    continue;
                }
                flush(false);
                elements = true;
                if (tag == "select") {
                    into->append(finish(select(a), a, tag));
                    continue;
                }
                if (tag == "textarea") {
                    // Its text as it stands, spaces and all; a first line break is not part of it.
                    const auto end = alone ? at_ : std::min(html_.find("</textarea", at_), html_.size());
                    std::string inside(html_.substr(at_, end - at_));
                    if (inside.starts_with("\r\n")) inside.erase(0, 2);
                    else if (inside.starts_with('\n')) inside.erase(0, 1);
                    at_ = end;
                    if (!alone) skipTo('>');
                    const auto area = std::make_shared<TextArea>(decode(inside, false), text(a, "placeholder"));
                    area->setCode(a.contains("code"));
                    into->append(finish(area, a, tag));
                    continue;
                }
                if (tag == "svg") {
                    if (!alone) skipSvg();
                    into->append(finish(std::make_shared<ImageView>(Svg::parse(std::string(html_.substr(start, at_ - start))), tag), a, tag));
                    continue;
                }
                const bool empty = alone || tag == "input" || tag == "img" || tag == "hr";
                const auto element = make(tag, a);
                if (!empty) content(*element, tag);
                into->append(finish(element, a, tag));
            }
            flush(true);
            if (!closing.empty()) {
                THREEPP_LOG(kLog, Warn) << "markup: <" << closing << "> is not closed";
            }
        }

    private:
        std::string_view html_;
        size_t at_{0};

        void skipTo(char c) {
            while (at_ < html_.size() && html_[at_] != c) ++at_;
            if (at_ < html_.size()) ++at_;
        }

        // Past the </svg> of the <svg> that has just been opened.
        void skipSvg() {
            for (int open = 1; open > 0;) {
                const auto next = std::min(html_.find("<svg", at_), html_.find("</svg", at_));
                if (next == std::string_view::npos) {
                    at_ = html_.size();
                    return;
                }
                at_ = next + 2;
                skipTo('>');
                if (html_[next + 1] == '/') --open;
                else if (html_.substr(0, at_).ends_with("/>")) continue;// in one piece
                else ++open;
            }
        }

        std::string name() {
            std::string out;
            while (at_ < html_.size() && isName(html_[at_])) out += static_cast<char>(std::tolower(static_cast<unsigned char>(html_[at_++])));
            return out;
        }

        Attributes attributes(bool& alone) {
            Attributes out;
            while (at_ < html_.size()) {
                const char c = html_[at_];
                if (c == '>') {
                    ++at_;
                    return out;
                }
                if (c == '/') alone = true;
                if (!isName(c)) {
                    ++at_;
                    continue;
                }
                alone = false;
                const std::string key = name();
                std::string value;
                size_t next = at_;
                while (next < html_.size() && isSpace(html_[next])) ++next;
                if (next < html_.size() && html_[next] == '=') {
                    at_ = next + 1;
                    while (at_ < html_.size() && isSpace(html_[at_])) ++at_;
                    const char quote = at_ < html_.size() ? html_[at_] : '>';
                    if (quote == '"' || quote == '\'') {
                        const auto end = html_.find(quote, ++at_);
                        value = std::string(html_.substr(at_, end == std::string_view::npos ? end : end - at_));
                        at_ = end == std::string_view::npos ? html_.size() : end + 1;
                    } else {
                        while (at_ < html_.size() && !isSpace(html_[at_]) && html_[at_] != '>') value += html_[at_++];
                    }
                }
                out[key] = decode(value, false);
            }
            return out;
        }

        std::shared_ptr<Element> select(const Attributes&) {
            std::vector<std::string> options;
            int chosen = 0;
            while (at_ < html_.size()) {
                skipTo('<');
                const bool end = at_ < html_.size() && html_[at_] == '/';
                if (end) ++at_;
                const std::string tag = name();
                bool alone = false;
                const Attributes a = attributes(alone);
                if (end && tag == "select") break;
                if (end || tag != "option") continue;
                if (a.contains("selected")) chosen = static_cast<int>(options.size());
                const auto close = html_.find('<', at_);
                std::string label = decode(html_.substr(at_, close == std::string_view::npos ? close : close - at_), true);
                while (!label.empty() && label.front() == ' ') label.erase(0, 1);
                while (!label.empty() && label.back() == ' ') label.pop_back();
                options.push_back(std::move(label));
                at_ = close == std::string_view::npos ? html_.size() : close;
            }
            return std::make_shared<Select>(std::move(options), chosen);
        }

        static std::shared_ptr<Element> finish(std::shared_ptr<Element> element, const Attributes& a, const std::string& tag) {
            if (const auto id = text(a, "id"); !id.empty()) element->setId(id);
            element->addClass(text(a, "class"));
            element->setStyle(text(a, "style"));
            if (tag != "panel" && tag != "section" && tag != "plot") element->setTooltip(text(a, "title"));
            if (a.contains("disabled")) element->setDisabled(true);
            if (a.contains("hidden")) element->setVisible(false);
            if (a.contains("movable")) {
                if (auto* panel = dynamic_cast<Panel*>(element.get())) panel->setMovable();
            }
            return element;
        }
    };

}// namespace

std::string threepp::ui::appendMarkup(Element& parent, std::string_view html) {

    Parser parser(html);
    parser.content(parent, "");
    return parser.css;
}

void Document::load(std::string_view html) {

    const std::string css = appendMarkup(*root_, html);
    if (!css.empty()) addStyleSheet(css);
}
