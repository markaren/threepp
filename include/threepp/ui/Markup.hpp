// Elements written as HTML.
//
//   ui.load(R"(
//       <style> #hud { position: absolute; left: 24px; bottom: 24px } </style>
//       <div id="hud">
//           <h2 id="speed">0 km/h</h2>
//           <button id="brake" class="danger">Brake</button>
//       </div>)");
//   ui.find("brake")->onClick([&] { ... });
//
// Known by name are the elements below; any other name makes a plain box that a
// stylesheet can address by that name (<hud>, <gauge>, ...).
//
//   div span p label h1 h2 h3 hr br img     button progress switch panel section
//   plot (title, xlabel, ylabel, window) sparkline
//   svg, with the picture in it; img shows a file of that kind too
//   input   type = text (default), number, checkbox, range, color
//   select with option children             textarea (code: for a program)
//
// and the attributes id, class, style, title (a tooltip; of a panel or section
// its heading), hidden, disabled, value, min, max, step, checked, placeholder, src.

#ifndef THREEPP_UI_MARKUP_HPP
#define THREEPP_UI_MARKUP_HPP

#include "threepp/ui/Element.hpp"

#include <string>
#include <string_view>

namespace threepp::ui {

    // Appends what `html` describes to `parent`. Returns the rules of its <style>
    // elements, which Document::load adds to the document.
    std::string appendMarkup(Element& parent, std::string_view html);

}// namespace threepp::ui

#endif//THREEPP_UI_MARKUP_HPP
