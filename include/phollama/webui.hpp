#pragma once

#include <string>

namespace phollama {

// Embedded zero-dependency Web Studio UI served at GET / and GET /ui.
const std::string& webui_index_html();

// Embedded inline SVG favicon served at GET /favicon.svg.
const std::string& webui_favicon_svg();

} // namespace phollama
