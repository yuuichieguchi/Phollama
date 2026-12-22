#pragma once

#include <string>

namespace phollama {

// Embedded zero-dependency Web Studio UI served at GET / and GET /ui.
const std::string& webui_index_html();

// Embedded inline SVG favicon (dark logo) served at GET /favicon.svg.
const std::string& webui_favicon_svg();

// Embedded inline SVG light logo served at GET /logo-light.svg.
const std::string& webui_logo_light_svg();

} // namespace phollama
