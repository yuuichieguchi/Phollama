#include "phollama/disk_cache_guard.hpp"

#include "phollama/json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>

#ifdef _WIN32
#include <io.h>
#define PHOLLAMA_ISATTY _isatty
#define PHOLLAMA_STDIN_FD 0
#define PHOLLAMA_STDERR_FD 2
#else
#include <sys/stat.h>
#include <unistd.h>
#define PHOLLAMA_ISATTY ::isatty
#define PHOLLAMA_STDIN_FD STDIN_FILENO
#define PHOLLAMA_STDERR_FD STDERR_FILENO
#endif

namespace phollama {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kSystemDriveAlertThresholdBytes = 1ULL << 30; // 1 GiB

std::mutex g_policy_mtx;
DiskCachePolicy g_runtime_policy;
bool g_has_runtime_policy = false;
std::atomic<bool> g_prompts_suspended{false};

std::mutex g_confirm_mtx;
DiskCacheConfirmCallback g_confirm_cb;

std::string get_home_dir() {
#ifdef _WIN32
    if (const char* h = std::getenv("USERPROFILE"); h && *h) return h;
#else
    if (const char* h = std::getenv("HOME"); h && *h) return h;
#endif
    return "";
}

std::string to_lower_trim(std::string s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    s = s.substr(b, e - b);
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool parse_gib_string(const char* raw, uint64_t& out_bytes) {
    if (!raw || !*raw) return false;
    char* end = nullptr;
    const double val = std::strtod(raw, &end);
    if (end == raw || !std::isfinite(val) || val < 0.0) return false;
    out_bytes = static_cast<uint64_t>(std::llround(val * static_cast<double>(kGiB)));
    return true;
}

bool parse_prompt_policy_str(const std::string& raw, CachePromptPolicy& out) {
    const std::string s = to_lower_trim(raw);
    if (s == "ask" || s == "prompt") {
        out = CachePromptPolicy::Ask;
        return true;
    }
    if (s == "yes" || s == "y" || s == "auto" || s == "allow") {
        out = CachePromptPolicy::Yes;
        return true;
    }
    if (s == "no" || s == "n" || s == "deny" || s == "skip") {
        out = CachePromptPolicy::No;
        return true;
    }
    return false;
}

const char* prompt_policy_name(CachePromptPolicy p) {
    switch (p) {
        case CachePromptPolicy::Ask: return "ask";
        case CachePromptPolicy::Yes: return "yes";
        case CachePromptPolicy::No: return "no";
    }
    return "ask";
}

std::string resolve_existing_ancestor(const std::string& path) {
    if (path.empty()) return ".";
    std::error_code ec;
    fs::path p(path);
    while (!p.empty() && !fs::exists(p, ec)) {
        fs::path parent = p.parent_path();
        if (parent == p) break;
        p = parent;
    }
    return p.empty() ? std::string(".") : p.string();
}

bool is_subpath_of(const std::string& target_dir, const std::string& root_dir) {
    if (target_dir.empty() || root_dir.empty()) return false;
    std::error_code ec;
    fs::path t = fs::weakly_canonical(fs::path(target_dir), ec);
    if (ec) t = fs::path(target_dir).lexically_normal();
    ec.clear();
    fs::path r = fs::weakly_canonical(fs::path(root_dir), ec);
    if (ec) r = fs::path(root_dir).lexically_normal();
    auto ti = t.begin();
    auto ri = r.begin();
    for (; ri != r.end(); ++ri, ++ti) {
        if (ti == t.end() || *ti != *ri) return false;
    }
    return true;
}

std::string format_unix_date(int64_t ts) {
    if (ts <= 0) return "unknown";
    std::time_t tt = static_cast<std::time_t>(ts);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &tm_buf) == 0) {
        return "unknown";
    }
    return std::string(buf);
}

int64_t file_last_write_unix(const fs::path& p) {
    std::error_code ec;
    auto ft = fs::last_write_time(p, ec);
    if (ec) return 0;
    auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
    return std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count();
}

void remove_cache_file_with_sidecars(const CacheFileEntry& entry) {
    std::error_code ec;
    fs::remove(fs::path(entry.path), ec);
    if (entry.category == "moe") {
        fs::remove(fs::path(entry.path + ".freq"), ec);
        fs::remove(fs::path(entry.path + ".freq.tmp"), ec);
    }
}

bool is_same_file_target(const CacheFileEntry& e, const std::string& target_dir, const std::string& target_filename) {
    if (target_filename.empty()) return false;
    fs::path ep(e.path);
    if (ep.filename().string() != target_filename) return false;
    if (target_dir.empty()) return true;
    std::error_code ec;
    fs::path td = fs::weakly_canonical(fs::path(target_dir), ec);
    fs::path ed = fs::weakly_canonical(ep.parent_path(), ec);
    return (!ec && td == ed) || ep.parent_path().lexically_normal() == fs::path(target_dir).lexically_normal();
}

// Offer to delete oldest unused cache files to reclaim `bytes_needed`.
// NEVER deletes anything without explicit user confirmation via [y/N].
bool offer_prune_old_caches(const std::string& cache_root,
                            const CacheWriteRequest& req,
                            uint64_t bytes_needed,
                            const std::string& reason_line,
                            const DiskCachePolicy& policy,
                            uint64_t& reclaimed_out) {
    reclaimed_out = 0;
    if (bytes_needed == 0 || cache_root.empty()) return false;

    CacheDirectorySummary summary = scan_cache_directory(cache_root);
    std::vector<CacheFileEntry> candidates;
    for (const auto& f : summary.files) {
        if (is_same_file_target(f, req.target_dir, req.target_filename)) continue;
        candidates.push_back(f);
    }
    if (candidates.empty()) return false;

    // Sort oldest-first (LRU by last write time).
    std::sort(candidates.begin(), candidates.end(), [](const CacheFileEntry& a, const CacheFileEntry& b) {
        if (a.last_used_unix != b.last_used_unix) return a.last_used_unix < b.last_used_unix;
        return a.size_bytes > b.size_bytes;
    });

    std::vector<CacheFileEntry> selected;
    uint64_t reclaimable = 0;
    for (const auto& c : candidates) {
        selected.push_back(c);
        reclaimable += c.size_bytes;
        if (reclaimable >= bytes_needed) break;
    }
    if (selected.empty() || reclaimable == 0) return false;

    std::ostringstream oss;
    oss << "\n[Phollama Disk Cache Alert]\n"
        << "  Reason       : " << reason_line << "\n"
        << "  Cache root   : " << cache_root << " (current usage: " << format_gib_human(summary.total_bytes) << ")\n"
        << "  Need to free : " << format_gib_human(bytes_needed) << "\n"
        << "  Oldest unused cache file(s) eligible for deletion (reclaims " << format_gib_human(reclaimable) << "):\n";
    const size_t show_lim = std::min<size_t>(selected.size(), 10);
    for (size_t i = 0; i < show_lim; ++i) {
        const auto& f = selected[i];
        oss << "    - [" << f.category << "] " << fs::path(f.path).filename().string()
            << " (" << format_gib_human(f.size_bytes) << ", modified " << format_unix_date(f.last_used_unix) << ")\n";
    }
    if (selected.size() > show_lim) {
        oss << "    ... and " << (selected.size() - show_lim) << " more file(s)\n";
    }

    std::ostringstream q;
    q << "Delete these " << selected.size() << " old cache file(s) to reclaim "
      << format_gib_human(reclaimable) << " and continue?";
    if (!prompt_disk_cache_confirm(oss.str(), q.str(), policy.prompt_policy)) {
        return false;
    }

    for (const auto& f : selected) {
        remove_cache_file_with_sidecars(f);
        reclaimed_out += f.size_bytes;
    }
    std::cerr << "[phollama] Removed " << selected.size() << " old cache file(s), reclaimed "
              << format_gib_human(reclaimed_out) << ".\n";
    return reclaimed_out > 0;
}

} // namespace

std::string format_gib_human(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed;
    if (bytes >= kGiB) {
        oss << std::setprecision(2) << (static_cast<double>(bytes) / static_cast<double>(kGiB)) << " GiB";
    } else if (bytes >= kMiB) {
        oss << std::setprecision(1) << (static_cast<double>(bytes) / static_cast<double>(kMiB)) << " MiB";
    } else if (bytes >= 1024ULL) {
        oss << std::setprecision(1) << (static_cast<double>(bytes) / 1024.0) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

std::string default_cache_config_path() {
    if (const char* env = std::getenv("PHOLLAMA_CACHE_CONFIG"); env && *env) {
        return std::string(env);
    }
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg) {
        return (fs::path(xdg) / "phollama" / "cache.json").string();
    }
    const std::string home = get_home_dir();
    if (!home.empty()) {
        return (fs::path(home) / ".config" / "phollama" / "cache.json").string();
    }
    return ".phollama_cache_config.json";
}

std::string default_user_cache_root() {
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        return (fs::path(xdg) / "phollama").string();
    }
    const std::string home = get_home_dir();
    if (!home.empty()) {
        return (fs::path(home) / ".cache" / "phollama").string();
    }
    return ".phollama_cache";
}

DiskCachePolicy load_persisted_disk_cache_policy(bool* found_file) {
    DiskCachePolicy p;
    if (found_file) *found_file = false;
    const std::string path = default_cache_config_path();
    std::ifstream ifs(path);
    if (!ifs) return p;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    try {
        JsonValue root = JsonValue::parse(ss.str());
        if (!root.is_object()) return p;
        if (found_file) *found_file = true;

        auto read_gib = [&](const char* key, uint64_t& dst, bool& flag) {
            const JsonValue& v = root.at_or_null(key);
            if (v.is_number()) {
                double g = v.as_double(-1.0);
                if (std::isfinite(g) && g >= 0.0) {
                    dst = static_cast<uint64_t>(std::llround(g * static_cast<double>(kGiB)));
                    flag = true;
                }
            }
        };
        read_gib("system_reserve_gib", p.system_reserve_bytes, p.has_system_reserve_override);
        read_gib("external_reserve_gib", p.external_reserve_bytes, p.has_external_reserve_override);
        read_gib("total_cache_max_gib", p.total_cache_max_bytes, p.has_total_cache_max_override);
        read_gib("moe_file_max_gib", p.moe_file_max_bytes, p.has_moe_file_max_override);

        const JsonValue& pv = root.at_or_null("prompt_policy");
        if (pv.is_string()) {
            CachePromptPolicy parsed = CachePromptPolicy::Ask;
            if (parse_prompt_policy_str(pv.as_string(), parsed)) {
                p.prompt_policy = parsed;
                p.has_prompt_policy_override = true;
            }
        }
    } catch (...) {
        // Malformed config file: safely fall back to defaults.
    }
    return p;
}

bool save_persisted_disk_cache_policy(const DiskCachePolicy& policy, std::string* err_out) {
    const fs::path cfg_path(default_cache_config_path());
    std::error_code ec;
    if (cfg_path.has_parent_path()) {
        fs::create_directories(cfg_path.parent_path(), ec);
        if (ec) {
            if (err_out) *err_out = "Failed to create config directory: " + ec.message();
            return false;
        }
    }

    JsonObject obj;
    obj["system_reserve_gib"] = static_cast<double>(policy.system_reserve_bytes) / static_cast<double>(kGiB);
    obj["external_reserve_gib"] = static_cast<double>(policy.external_reserve_bytes) / static_cast<double>(kGiB);
    obj["total_cache_max_gib"] = static_cast<double>(policy.total_cache_max_bytes) / static_cast<double>(kGiB);
    obj["moe_file_max_gib"] = static_cast<double>(policy.moe_file_max_bytes) / static_cast<double>(kGiB);
    obj["prompt_policy"] = std::string(prompt_policy_name(policy.prompt_policy));

    const fs::path tmp = cfg_path.string() + ".tmp";
    std::ofstream ofs(tmp, std::ios::trunc);
    if (!ofs) {
        if (err_out) *err_out = "Cannot open config file for writing: " + cfg_path.string();
        return false;
    }
    ofs << JsonValue(std::move(obj)).dump(2) << "\n";
    ofs.flush();
    if (!ofs) {
        ofs.close();
        fs::remove(tmp, ec);
        if (err_out) *err_out = "Failed to write config file: " + cfg_path.string();
        return false;
    }
    ofs.close();
    fs::rename(tmp, cfg_path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        if (err_out) *err_out = "Failed to commit config file: " + ec.message();
        return false;
    }
    return true;
}

bool reset_persisted_disk_cache_policy(std::string* err_out) {
    std::error_code ec;
    const fs::path cfg_path(default_cache_config_path());
    if (fs::exists(cfg_path, ec)) {
        fs::remove(cfg_path, ec);
        if (ec) {
            if (err_out) *err_out = "Failed to remove config file: " + ec.message();
            return false;
        }
    }
    return true;
}

void set_runtime_disk_cache_policy(const DiskCachePolicy& policy) {
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    g_runtime_policy = policy;
    g_has_runtime_policy = true;
}

void clear_runtime_disk_cache_policy() {
    std::lock_guard<std::mutex> lk(g_policy_mtx);
    g_runtime_policy = DiskCachePolicy{};
    g_has_runtime_policy = false;
}

DiskCachePolicy effective_disk_cache_policy() {
    DiskCachePolicy p = load_persisted_disk_cache_policy();

    // Environment overrides
    uint64_t parsed = 0;
    if (parse_gib_string(std::getenv("PHOLLAMA_DISK_RESERVE_GIB"), parsed)) {
        p.system_reserve_bytes = parsed;
        p.has_system_reserve_override = true;
    }
    if (parse_gib_string(std::getenv("PHOLLAMA_DISK_RESERVE_EXTERNAL_GIB"), parsed)) {
        p.external_reserve_bytes = parsed;
        p.has_external_reserve_override = true;
    }
    if (parse_gib_string(std::getenv("PHOLLAMA_CACHE_MAX_GIB"), parsed)) {
        p.total_cache_max_bytes = parsed;
        p.has_total_cache_max_override = true;
    }
    if (parse_gib_string(std::getenv("PHOLLAMA_MOE_CACHE_MAX_GIB"), parsed)) {
        p.moe_file_max_bytes = parsed;
        p.has_moe_file_max_override = true;
    }
    if (const char* ep = std::getenv("PHOLLAMA_CACHE_PROMPT"); ep && *ep) {
        CachePromptPolicy pp = CachePromptPolicy::Ask;
        if (parse_prompt_policy_str(ep, pp)) {
            p.prompt_policy = pp;
            p.has_prompt_policy_override = true;
        }
    }

    // Explicit CLI runtime overrides win over persisted & env defaults.
    {
        std::lock_guard<std::mutex> lk(g_policy_mtx);
        if (g_has_runtime_policy) {
            if (g_runtime_policy.has_system_reserve_override) {
                p.system_reserve_bytes = g_runtime_policy.system_reserve_bytes;
                p.has_system_reserve_override = true;
            }
            if (g_runtime_policy.has_external_reserve_override) {
                p.external_reserve_bytes = g_runtime_policy.external_reserve_bytes;
                p.has_external_reserve_override = true;
            }
            if (g_runtime_policy.has_total_cache_max_override) {
                p.total_cache_max_bytes = g_runtime_policy.total_cache_max_bytes;
                p.has_total_cache_max_override = true;
            }
            if (g_runtime_policy.has_moe_file_max_override) {
                p.moe_file_max_bytes = g_runtime_policy.moe_file_max_bytes;
                p.has_moe_file_max_override = true;
            }
            if (g_runtime_policy.has_prompt_policy_override) {
                p.prompt_policy = g_runtime_policy.prompt_policy;
                p.has_prompt_policy_override = true;
            }
        }
    }

    return p;
}

void set_disk_cache_prompts_suspended(bool suspended) {
    g_prompts_suspended.store(suspended, std::memory_order_release);
}

bool disk_cache_prompts_suspended() {
    return g_prompts_suspended.load(std::memory_order_acquire);
}

void set_disk_cache_confirm_handler(DiskCacheConfirmCallback cb) {
    std::lock_guard<std::mutex> lk(g_confirm_mtx);
    g_confirm_cb = std::move(cb);
}

bool is_system_volume_path(const std::string& path) {
    const std::string probe = resolve_existing_ancestor(path);
#ifdef _WIN32
    const char* sys_drive = std::getenv("SystemDrive");
    std::string sd = (sys_drive && *sys_drive) ? std::string(sys_drive) : "C:";
    std::error_code ec;
    fs::path abs_p = fs::absolute(fs::path(probe), ec);
    std::string ps = ec ? probe : abs_p.string();
    if (ps.size() >= 2 && ps[1] == ':' && sd.size() >= 1) {
        return std::tolower(static_cast<unsigned char>(ps[0])) ==
               std::tolower(static_cast<unsigned char>(sd[0]));
    }
    return true;
#else
    struct stat st_target{};
    if (::stat(probe.c_str(), &st_target) != 0) {
        return true; // Conservative default when stat fails
    }
    struct stat st_root{};
    if (::stat("/", &st_root) == 0 && st_target.st_dev == st_root.st_dev) {
        return true;
    }
#if defined(__APPLE__)
    // On macOS Catalina+ APFS, the boot drive is split into SSV (/) and Data (/System/Volumes/Data).
    // Treat both as the system (boot) volume.
    struct stat st_data{};
    if (::stat("/System/Volumes/Data", &st_data) == 0 && st_target.st_dev == st_data.st_dev) {
        return true;
    }
#endif
    return false;
#endif
}

bool query_volume_space(const std::string& path, uint64_t& free_bytes, uint64_t& capacity_bytes) {
    free_bytes = 0;
    capacity_bytes = 0;
    const std::string probe = resolve_existing_ancestor(path);
    std::error_code ec;
    auto sp = fs::space(probe, ec);
    if (ec) return false;
    free_bytes = static_cast<uint64_t>(sp.available);
    capacity_bytes = static_cast<uint64_t>(sp.capacity);
    return true;
}

uint64_t reserve_bytes_for_path(const std::string& path, const DiskCachePolicy& policy) {
    const bool sys = is_system_volume_path(path);
    uint64_t r = sys ? policy.system_reserve_bytes : policy.external_reserve_bytes;
    return std::max<uint64_t>(r, policy.hard_min_free_bytes);
}

CacheDirectorySummary scan_cache_directory(const std::string& root_dir_in) {
    CacheDirectorySummary out;
    out.root_dir = root_dir_in.empty() ? default_user_cache_root() : root_dir_in;
    out.is_system_volume = is_system_volume_path(out.root_dir);
    query_volume_space(out.root_dir, out.volume_free_bytes, out.volume_capacity_bytes);

    struct SubSpec {
        const char* sub;
        const char* ext;
    };
    static constexpr SubSpec kSpecs[] = {
        {"moe", ".phmc"},
        {"gguf", ".gguf"},
        {"dense", ".phdc"},
        {"kv", ".kvcache"},
    };

    std::error_code ec;
    for (const auto& sp : kSpecs) {
        fs::path dir = fs::path(out.root_dir) / sp.sub;
        if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
            ec.clear();
            continue;
        }
        for (const auto& ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const fs::path& p = ent.path();
            if (p.extension().string() != sp.ext) continue;
            uint64_t sz = ent.file_size(ec);
            if (ec) {
                ec.clear();
                continue;
            }
            CacheFileEntry item;
            item.path = p.string();
            item.category = sp.sub;
            item.size_bytes = sz;
            item.last_used_unix = file_last_write_unix(p);
            out.total_bytes += sz;
            if (item.category == "moe") out.moe_bytes += sz;
            else if (item.category == "gguf") out.gguf_bytes += sz;
            else if (item.category == "dense") out.dense_bytes += sz;
            else if (item.category == "kv") out.kv_bytes += sz;
            out.files.push_back(std::move(item));
        }
    }

    std::sort(out.files.begin(), out.files.end(), [](const CacheFileEntry& a, const CacheFileEntry& b) {
        return a.size_bytes > b.size_bytes;
    });
    return out;
}

bool prompt_disk_cache_confirm(const std::string& alert_text,
                               const std::string& question_line,
                               CachePromptPolicy policy) {
    const std::string full_prompt = alert_text + question_line + " [y/N]: ";
    {
        std::lock_guard<std::mutex> lk(g_confirm_mtx);
        if (g_confirm_cb) {
            return g_confirm_cb(full_prompt);
        }
    }

    if (policy == CachePromptPolicy::Yes) {
        std::cerr << alert_text << "[phollama] Auto-approved (" << question_line << ") via cache prompt policy=yes.\n";
        return true;
    }
    if (policy == CachePromptPolicy::No) {
        std::cerr << alert_text << "[phollama] Declined (" << question_line << ") via cache prompt policy=no.\n";
        return false;
    }

    const bool interactive = !disk_cache_prompts_suspended() &&
                             (PHOLLAMA_ISATTY(PHOLLAMA_STDIN_FD) != 0) &&
                             (PHOLLAMA_ISATTY(PHOLLAMA_STDERR_FD) != 0);
    if (!interactive) {
        std::cerr << alert_text
                  << "[phollama] Non-interactive session (or TUI active): defaulting to 'No' for safety.\n"
                  << "           Configure limits with `Phollama cache config` or override with `--cache-yes` / `--disk-reserve-gib`.\n";
        return false;
    }

    std::cerr << full_prompt << std::flush;
    std::string line;
    if (!std::getline(std::cin, line)) {
        std::cerr << "\n[phollama] No input received; defaulting to 'No'.\n";
        return false;
    }
    const std::string ans = to_lower_trim(line);
    return (ans == "y" || ans == "yes");
}

CacheWriteDecision evaluate_disk_cache_write(const CacheWriteRequest& req,
                                             const DiskCachePolicy* policy_override) {
    const DiskCachePolicy policy = policy_override ? *policy_override : effective_disk_cache_policy();
    CacheWriteDecision dec;
    dec.on_system_volume = is_system_volume_path(req.target_dir);
    dec.reserve_bytes = reserve_bytes_for_path(req.target_dir, policy);

    uint64_t cap = 0;
    if (!query_volume_space(req.target_dir, dec.free_bytes_before, cap)) {
        dec.verdict = CacheWriteVerdict::Declined;
        dec.message = "Unable to query free disk space for '" + req.target_dir + "'";
        return dec;
    }

    const std::string user_root = default_user_cache_root();
    const bool in_user_cache_root = is_subpath_of(req.target_dir, user_root);

    // 1. Check total cache budget inside ~/.cache/phollama (never silently delete old caches).
    if (in_user_cache_root && policy.total_cache_max_bytes > 0) {
        CacheDirectorySummary sum = scan_cache_directory(user_root);
        if (sum.total_bytes + req.estimated_bytes > policy.total_cache_max_bytes) {
            const uint64_t overage = (sum.total_bytes + req.estimated_bytes) - policy.total_cache_max_bytes;
            uint64_t reclaimed = 0;
            std::ostringstream reason;
            reason << "Adding " << req.cache_kind << " (~" << format_gib_human(req.estimated_bytes)
                   << ") exceeds your total cache budget of " << format_gib_human(policy.total_cache_max_bytes);
            if (offer_prune_old_caches(user_root, req, overage, reason.str(), policy, reclaimed)) {
                dec.deleted_old_caches = true;
                dec.reclaimed_bytes += reclaimed;
                query_volume_space(req.target_dir, dec.free_bytes_before, cap);
                sum = scan_cache_directory(user_root);
            }
            if (sum.total_bytes + req.estimated_bytes > policy.total_cache_max_bytes) {
                std::ostringstream alert;
                alert << "\n[Phollama Disk Cache Alert]\n"
                      << "  Action       : Create " << req.cache_kind << "\n"
                      << "  Target       : " << (fs::path(req.target_dir) / req.target_filename).string() << "\n"
                      << "  Estimated    : " << format_gib_human(req.estimated_bytes) << "\n"
                      << "  Cache usage  : " << format_gib_human(sum.total_bytes) << " -> "
                      << format_gib_human(sum.total_bytes + req.estimated_bytes)
                      << " (configured cap: " << format_gib_human(policy.total_cache_max_bytes) << ")\n"
                      << "  Volume free  : " << format_gib_human(dec.free_bytes_before)
                      << (dec.on_system_volume ? " [SYSTEM DRIVE]\n" : "\n");
                if (!req.skip_hint.empty()) {
                    alert << "  Note         : " << req.skip_hint << "\n";
                }
                if (!prompt_disk_cache_confirm(alert.str(),
                                               "Exceed your configured cache cap and continue?",
                                               policy.prompt_policy)) {
                    dec.verdict = CacheWriteVerdict::Declined;
                    dec.message = "User declined exceeding configured disk cache cap (" +
                                  format_gib_human(policy.total_cache_max_bytes) + ").";
                    return dec;
                }
            }
        }
    }

    // 2. Check safety free-space floor (offer pruning old caches first if inside user cache root).
    const uint64_t need_with_floor = req.estimated_bytes + dec.reserve_bytes;
    if (dec.free_bytes_before < need_with_floor) {
        if (in_user_cache_root) {
            const uint64_t deficit = need_with_floor - dec.free_bytes_before;
            uint64_t reclaimed = 0;
            std::ostringstream reason;
            reason << "Writing " << req.cache_kind << " (~" << format_gib_human(req.estimated_bytes)
                   << ") would drop free space below your " << format_gib_human(dec.reserve_bytes) << " safety floor";
            if (offer_prune_old_caches(user_root, req, deficit, reason.str(), policy, reclaimed)) {
                dec.deleted_old_caches = true;
                dec.reclaimed_bytes += reclaimed;
                query_volume_space(req.target_dir, dec.free_bytes_before, cap);
            }
        }
    }

    // Hard physical crash guard: NEVER allow free space to drop below hard_min_free_bytes (2 GiB).
    if (dec.free_bytes_before < req.estimated_bytes + policy.hard_min_free_bytes) {
        std::ostringstream msg;
        msg << "\n[Phollama Disk Cache Alert - BLOCKED]\n"
            << "  Action       : Create " << req.cache_kind << "\n"
            << "  Target       : " << (fs::path(req.target_dir) / req.target_filename).string() << "\n"
            << "  Estimated    : " << format_gib_human(req.estimated_bytes) << "\n"
            << "  Volume free  : " << format_gib_human(dec.free_bytes_before)
            << (dec.on_system_volume ? " [SYSTEM DRIVE]\n" : "\n")
            << "  Hard floor   : " << format_gib_human(policy.hard_min_free_bytes)
            << " (minimum OS survival margin; write refused to prevent system instability)\n";
        std::cerr << msg.str();
        dec.verdict = CacheWriteVerdict::HardBlocked;
        dec.message = "Refused disk cache write: would breach hard OS safety floor (" +
                      format_gib_human(policy.hard_min_free_bytes) + ").";
        return dec;
    }

    const uint64_t free_after = dec.free_bytes_before - req.estimated_bytes;
    if (free_after < dec.reserve_bytes) {
        std::ostringstream alert;
        alert << "\n[Phollama Disk Cache Alert]\n"
              << "  Action       : Create " << req.cache_kind << "\n"
              << "  Target       : " << (fs::path(req.target_dir) / req.target_filename).string() << "\n"
              << "  Estimated    : " << format_gib_human(req.estimated_bytes) << "\n"
              << "  Volume free  : " << format_gib_human(dec.free_bytes_before)
              << " -> " << format_gib_human(free_after)
              << (dec.on_system_volume ? " [SYSTEM DRIVE]\n" : "\n")
              << "  Safety floor : " << format_gib_human(dec.reserve_bytes)
              << " (configurable via `Phollama cache config --disk-reserve-gib <n>`)\n";
        if (!req.skip_hint.empty()) {
            alert << "  If you choose 'n': " << req.skip_hint << "\n";
        }
        if (!prompt_disk_cache_confirm(alert.str(),
                                       "Free space will drop below your safety floor. Proceed anyway?",
                                       policy.prompt_policy)) {
            dec.verdict = CacheWriteVerdict::Declined;
            dec.message = "User declined crossing disk safety floor (" +
                          format_gib_human(dec.reserve_bytes) + ").";
            return dec;
        }
        dec.verdict = CacheWriteVerdict::Allow;
        dec.allowed_budget_bytes = req.estimated_bytes;
        return dec;
    }

    // 3. Even when within the safety floor, NEVER silently place an external model's cache
    //    or a large (>= 1 GiB) new cache onto the user's system (boot) drive without asking!
    if (dec.on_system_volume &&
        (req.is_auto_tier_or_fallback || req.estimated_bytes >= kSystemDriveAlertThresholdBytes)) {
        std::ostringstream alert;
        alert << "\n[Phollama Disk Cache Alert]\n"
              << "  Action       : Create " << req.cache_kind << " on your system (boot) drive\n"
              << "  Target       : " << (fs::path(req.target_dir) / req.target_filename).string() << "\n"
              << "  Estimated    : up to " << format_gib_human(req.estimated_bytes) << "\n"
              << "  System free  : " << format_gib_human(dec.free_bytes_before)
              << " -> at least " << format_gib_human(free_after)
              << " remaining (safety floor: " << format_gib_human(dec.reserve_bytes) << ")\n";
        if (req.is_auto_tier_or_fallback) {
            alert << "  Why here     : Model resides on a slower or non-writable drive; caching on the local SSD speeds up inference.\n";
        }
        if (!req.skip_hint.empty()) {
            alert << "  If you choose 'n': " << req.skip_hint << "\n";
        }
        if (!prompt_disk_cache_confirm(alert.str(),
                                       "Create this cache on your system drive?",
                                       policy.prompt_policy)) {
            dec.verdict = CacheWriteVerdict::Declined;
            dec.message = "User declined creating cache on the system drive.";
            return dec;
        }
    }

    dec.verdict = CacheWriteVerdict::Allow;
    dec.allowed_budget_bytes = dec.free_bytes_before > dec.reserve_bytes
                                   ? (dec.free_bytes_before - dec.reserve_bytes)
                                   : 0;
    return dec;
}

bool check_runtime_disk_floor(const std::string& dir,
                              uint64_t additional_bytes,
                              uint64_t* out_free_bytes,
                              uint64_t* out_reserve_bytes) {
    const DiskCachePolicy policy = effective_disk_cache_policy();
    const uint64_t reserve = reserve_bytes_for_path(dir, policy);
    uint64_t free_b = 0;
    uint64_t cap_b = 0;
    if (!query_volume_space(dir, free_b, cap_b)) {
        if (out_free_bytes) *out_free_bytes = 0;
        if (out_reserve_bytes) *out_reserve_bytes = reserve;
        return false;
    }
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_reserve_bytes) *out_reserve_bytes = reserve;
    return free_b >= additional_bytes + reserve;
}

int run_cache_cli(int argc, char** argv) {
    const std::string sub = (argc >= 1) ? std::string(argv[0]) : "status";

    if (sub == "-h" || sub == "--help" || sub == "help") {
        std::cout << R"(Phollama cache - Inspect, configure, and prune Phollama disk caches

Usage:
  Phollama cache status
  Phollama cache config [--disk-reserve-gib <gib>] [--external-reserve-gib <gib>]
                        [--cache-max-gib <gib>] [--moe-disk-cache-max-gib <gib>]
                        [--prompt <ask|yes|no>] [--reset]
  Phollama cache prune [--all | --moe | --gguf | --dense | --kv] [--yes]
)";
        return 0;
    }

    if (sub == "status") {
        bool has_cfg = false;
        (void)load_persisted_disk_cache_policy(&has_cfg);
        const DiskCachePolicy pol = effective_disk_cache_policy();
        const CacheDirectorySummary sum = scan_cache_directory();

        std::cout << "Phollama Disk Cache Status\n"
                  << "  Cache root          : " << sum.root_dir
                  << (sum.is_system_volume ? " [system drive]\n" : " [external volume]\n")
                  << "  Volume free / total : " << format_gib_human(sum.volume_free_bytes)
                  << " / " << format_gib_human(sum.volume_capacity_bytes) << "\n"
                  << "  Total cached        : " << format_gib_human(sum.total_bytes)
                  << " (" << sum.files.size() << " file(s))\n"
                  << "    - MoE (.phmc)     : " << format_gib_human(sum.moe_bytes) << "\n"
                  << "    - GGUF (.gguf)    : " << format_gib_human(sum.gguf_bytes) << "\n"
                  << "    - Dense (.phdc)   : " << format_gib_human(sum.dense_bytes) << "\n"
                  << "    - KV (.kvcache)   : " << format_gib_human(sum.kv_bytes) << "\n"
                  << "\nSafety Policy (" << default_cache_config_path()
                  << (has_cfg ? ", custom" : ", defaults") << ")\n"
                  << "  System reserve floor   : " << format_gib_human(pol.system_reserve_bytes) << "\n"
                  << "  External reserve floor : " << format_gib_human(pol.external_reserve_bytes) << "\n"
                  << "  Hard OS crash floor    : " << format_gib_human(pol.hard_min_free_bytes) << "\n"
                  << "  Total cache cap        : "
                  << (pol.total_cache_max_bytes > 0 ? format_gib_human(pol.total_cache_max_bytes) : "unlimited") << "\n"
                  << "  MoE .phmc per-file cap : "
                  << (pol.moe_file_max_bytes > 0 ? format_gib_human(pol.moe_file_max_bytes) : "bounded by reserve floor") << "\n"
                  << "  Confirmation prompt    : " << prompt_policy_name(pol.prompt_policy) << "\n";

        if (!sum.files.empty()) {
            std::cout << "\nLargest Cached Files:\n";
            const size_t lim = std::min<size_t>(sum.files.size(), 15);
            for (size_t i = 0; i < lim; ++i) {
                const auto& f = sum.files[i];
                std::cout << "  [" << std::left << std::setw(5) << f.category << "] "
                          << std::right << std::setw(10) << format_gib_human(f.size_bytes)
                          << "  " << format_unix_date(f.last_used_unix)
                          << "  " << fs::path(f.path).filename().string() << "\n";
            }
            if (sum.files.size() > lim) {
                std::cout << "  ... and " << (sum.files.size() - lim) << " more file(s)\n";
            }
        }
        return 0;
    }

    if (sub == "config") {
        DiskCachePolicy pol = load_persisted_disk_cache_policy();
        bool changed = false;
        bool do_reset = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--reset") {
                do_reset = true;
            } else if (arg == "--disk-reserve-gib" && i + 1 < argc) {
                uint64_t b = 0;
                if (!parse_gib_string(argv[++i], b)) throw std::runtime_error("Invalid --disk-reserve-gib value");
                pol.system_reserve_bytes = b;
                changed = true;
            } else if (arg == "--external-reserve-gib" && i + 1 < argc) {
                uint64_t b = 0;
                if (!parse_gib_string(argv[++i], b)) throw std::runtime_error("Invalid --external-reserve-gib value");
                pol.external_reserve_bytes = b;
                changed = true;
            } else if (arg == "--cache-max-gib" && i + 1 < argc) {
                uint64_t b = 0;
                if (!parse_gib_string(argv[++i], b)) throw std::runtime_error("Invalid --cache-max-gib value");
                pol.total_cache_max_bytes = b;
                changed = true;
            } else if (arg == "--moe-disk-cache-max-gib" && i + 1 < argc) {
                uint64_t b = 0;
                if (!parse_gib_string(argv[++i], b)) throw std::runtime_error("Invalid --moe-disk-cache-max-gib value");
                pol.moe_file_max_bytes = b;
                changed = true;
            } else if (arg == "--prompt" && i + 1 < argc) {
                CachePromptPolicy pp = CachePromptPolicy::Ask;
                if (!parse_prompt_policy_str(argv[++i], pp)) {
                    throw std::runtime_error("Invalid --prompt value (expected ask, yes, or no)");
                }
                pol.prompt_policy = pp;
                changed = true;
            } else {
                throw std::runtime_error("Unknown argument for cache config: " + arg);
            }
        }

        if (do_reset) {
            std::string err;
            if (!reset_persisted_disk_cache_policy(&err)) {
                throw std::runtime_error(err);
            }
            std::cout << "Reset cache policy to defaults (" << default_cache_config_path() << " removed).\n";
            return 0;
        }

        if (changed) {
            std::string err;
            if (!save_persisted_disk_cache_policy(pol, &err)) {
                throw std::runtime_error(err);
            }
            std::cout << "Saved cache policy to " << default_cache_config_path() << "\n";
        }

        const DiskCachePolicy eff = effective_disk_cache_policy();
        std::cout << "  system_reserve_gib   : " << format_gib_human(eff.system_reserve_bytes) << "\n"
                  << "  external_reserve_gib : " << format_gib_human(eff.external_reserve_bytes) << "\n"
                  << "  total_cache_max_gib  : "
                  << (eff.total_cache_max_bytes > 0 ? format_gib_human(eff.total_cache_max_bytes) : "unlimited") << "\n"
                  << "  moe_file_max_gib     : "
                  << (eff.moe_file_max_bytes > 0 ? format_gib_human(eff.moe_file_max_bytes) : "bounded by reserve floor") << "\n"
                  << "  prompt_policy        : " << prompt_policy_name(eff.prompt_policy) << "\n";
        return 0;
    }

    if (sub == "prune") {
        bool want_moe = false, want_gguf = false, want_dense = false, want_kv = false;
        bool want_all = false;
        bool auto_yes = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--all") want_all = true;
            else if (arg == "--moe") want_moe = true;
            else if (arg == "--gguf") want_gguf = true;
            else if (arg == "--dense") want_dense = true;
            else if (arg == "--kv") want_kv = true;
            else if (arg == "--yes" || arg == "-y") auto_yes = true;
            else throw std::runtime_error("Unknown argument for cache prune: " + arg);
        }
        if (!want_moe && !want_gguf && !want_dense && !want_kv) {
            want_all = true;
        }

        const CacheDirectorySummary sum = scan_cache_directory();
        std::vector<CacheFileEntry> targets;
        uint64_t total_del = 0;
        for (const auto& f : sum.files) {
            bool match = want_all ||
                         (want_moe && f.category == "moe") ||
                         (want_gguf && f.category == "gguf") ||
                         (want_dense && f.category == "dense") ||
                         (want_kv && f.category == "kv");
            if (match) {
                targets.push_back(f);
                total_del += f.size_bytes;
            }
        }
        if (targets.empty()) {
            std::cout << "No matching cache files found in " << sum.root_dir << ".\n";
            return 0;
        }

        std::ostringstream alert;
        alert << "\n[Phollama Disk Cache Prune]\n"
              << "  Cache root : " << sum.root_dir << "\n"
              << "  Files      : " << targets.size() << " file(s), total " << format_gib_human(total_del) << "\n";
        const size_t show_lim = std::min<size_t>(targets.size(), 20);
        for (size_t i = 0; i < show_lim; ++i) {
            const auto& f = targets[i];
            alert << "    - [" << f.category << "] " << fs::path(f.path).filename().string()
                  << " (" << format_gib_human(f.size_bytes) << ", modified " << format_unix_date(f.last_used_unix) << ")\n";
        }
        if (targets.size() > show_lim) {
            alert << "    ... and " << (targets.size() - show_lim) << " more file(s)\n";
        }

        const CachePromptPolicy pp = auto_yes ? CachePromptPolicy::Yes : CachePromptPolicy::Ask;
        if (!prompt_disk_cache_confirm(alert.str(),
                                       "Permanently delete these " + std::to_string(targets.size()) +
                                           " cache file(s) (" + format_gib_human(total_del) + ")?",
                                       pp)) {
            std::cout << "Aborted. No cache files were deleted.\n";
            return 0;
        }

        for (const auto& f : targets) {
            remove_cache_file_with_sidecars(f);
        }
        std::cout << "Deleted " << targets.size() << " cache file(s), freed " << format_gib_human(total_del) << ".\n";
        return 0;
    }

    throw std::runtime_error("Unknown cache subcommand '" + sub + "' (expected status, config, or prune)");
}

} // namespace phollama
