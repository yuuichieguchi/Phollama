#pragma once

#include <string_view>

#ifndef PHOLLAMA_VERSION
#define PHOLLAMA_VERSION "0.3.0"
#endif

#ifndef PHOLLAMA_GIT_SHA
#define PHOLLAMA_GIT_SHA "unknown"
#endif

namespace phollama {

inline std::string_view version_string() noexcept {
    return PHOLLAMA_VERSION;
}

inline std::string_view git_sha_string() noexcept {
    return PHOLLAMA_GIT_SHA;
}

} // namespace phollama
