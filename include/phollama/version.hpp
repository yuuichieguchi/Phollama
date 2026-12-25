#pragma once

#include <string_view>

namespace phollama {

std::string_view version_string() noexcept;
std::string_view git_sha_string() noexcept;

} // namespace phollama
