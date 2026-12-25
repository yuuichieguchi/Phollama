#include "phollama/version.hpp"

#ifndef PHOLLAMA_VERSION
#define PHOLLAMA_VERSION "0.3.0"
#endif

#ifndef PHOLLAMA_GIT_SHA
#define PHOLLAMA_GIT_SHA "unknown"
#endif

namespace phollama {

std::string_view version_string() noexcept {
    return PHOLLAMA_VERSION;
}

std::string_view git_sha_string() noexcept {
    return PHOLLAMA_GIT_SHA;
}

} // namespace phollama
