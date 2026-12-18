#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace phollama {

struct SemVer {
    uint32_t major = 0;
    uint32_t minor = 0;
    uint32_t patch = 0;
    std::string prerelease;
};

bool parse_semver(std::string_view s, SemVer& out);
int compare_semver(const SemVer& a, const SemVer& b);

std::string sha256_file_hex(const std::string& path);
std::string parse_sha256sums_for_file(std::string_view sums_text, std::string_view filename);
std::string resolve_self_executable_path();

struct UpdateOptions {
    std::string repo = "yuuichieguchi/Phollama";
    std::string requested_version;   // Optional tag/version (empty = latest)
    std::string target_path;         // Empty = current executable
    std::string api_base_url;        // Empty = https://api.github.com/repos/<repo>/releases/latest
    std::string download_base_url;   // Empty = https://github.com/<repo>/releases/download/<tag>
    bool check_only = false;
    bool force = false;
    int timeout_sec = 0;             // 0 = default timeout; >0 = explicit connect/total cap
    const std::atomic<bool>* cancel_flag = nullptr;
};

struct UpdateResult {
    std::string current_version;
    std::string latest_version;
    std::string release_url;
    std::string target_path;
    bool update_available = false;
    bool updated = false;
};

UpdateResult check_for_update(
    const UpdateOptions& opts = {},
    const std::function<void(std::string_view)>& on_status = nullptr);

UpdateResult run_self_update(
    const UpdateOptions& opts = {},
    const std::function<void(std::string_view)>& on_status = nullptr);

} // namespace phollama
