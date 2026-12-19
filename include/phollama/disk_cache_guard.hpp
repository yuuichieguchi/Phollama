#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace phollama {

enum class CachePromptPolicy {
    Ask, // Prompt [y/N] on interactive TTY (safe default: reject when non-interactive / TUI)
    Yes, // Auto-approve cache alerts (explicit opt-in via --cache-yes or PHOLLAMA_CACHE_PROMPT=yes)
    No   // Auto-decline cache alerts (non-interactive safe mode via --cache-no or PHOLLAMA_CACHE_PROMPT=no)
};

struct DiskCachePolicy {
    // Minimum free space that must remain on the system (boot) volume after cache writes.
    // Default: 20 GiB. User-configurable via config file, env, or --disk-reserve-gib.
    uint64_t system_reserve_bytes = 20ULL << 30;

    // Minimum free space that must remain on non-system (external/secondary) volumes.
    // Default: 8 GiB.
    uint64_t external_reserve_bytes = 8ULL << 30;

    // Hard absolute floor that Phollama will NEVER cross even if the user answers 'y'
    // (protects the OS from immediate crash/swap starvation).
    uint64_t hard_min_free_bytes = 2ULL << 30;

    // Total budget across ~/.cache/phollama/{moe,gguf,dense,kv} before alerting & offering
    // to delete old cache files (0 = no total cap). Default: 64 GiB.
    uint64_t total_cache_max_bytes = 64ULL << 30;

    // Per-file cap for .phmc MoE expert disk cache (0 = bounded only by reserve floor).
    // Default: 32 GiB.
    uint64_t moe_file_max_bytes = 32ULL << 30;

    // Interactive confirmation mode.
    CachePromptPolicy prompt_policy = CachePromptPolicy::Ask;

    bool has_system_reserve_override = false;
    bool has_external_reserve_override = false;
    bool has_total_cache_max_override = false;
    bool has_moe_file_max_override = false;
    bool has_prompt_policy_override = false;
};

struct CacheFileEntry {
    std::string path;
    std::string category; // "moe", "gguf", "dense", "kv"
    uint64_t size_bytes = 0;
    int64_t last_used_unix = 0;
};

struct CacheDirectorySummary {
    std::string root_dir;
    uint64_t total_bytes = 0;
    uint64_t moe_bytes = 0;
    uint64_t gguf_bytes = 0;
    uint64_t dense_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t volume_free_bytes = 0;
    uint64_t volume_capacity_bytes = 0;
    bool is_system_volume = false;
    std::vector<CacheFileEntry> files;
};

enum class CacheWriteVerdict {
    Allow,        // Safe to proceed (either within policy or explicitly approved by user)
    Declined,     // User declined (or non-interactive safe default) -> skip cache or abort cleanly
    HardBlocked   // Below hard OS crash floor -> refuse write unconditionally
};

struct CacheWriteRequest {
    std::string cache_kind;          // e.g. "GGUF mmap cache (.gguf)", "Dense quant cache (.phdc)", "MoE expert cache (.phmc)", "KV disk cache (.kvcache)"
    std::string target_dir;          // Directory where cache file will be written
    std::string target_filename;     // File name (for display & excluding from prune candidates)
    uint64_t estimated_bytes = 0;    // Expected size / growth of the cache file
    bool is_auto_tier_or_fallback = false; // True when placing an external model's cache on system drive
    bool allow_skip_hint = true;     // True if declining still lets inference proceed without disk cache
    std::string skip_hint;           // Optional extra hint printed when declined
};

struct CacheWriteDecision {
    CacheWriteVerdict verdict = CacheWriteVerdict::Declined;
    uint64_t free_bytes_before = 0;
    uint64_t reserve_bytes = 0;
    uint64_t allowed_budget_bytes = 0; // Safe budget for bounded caches like .phmc
    bool on_system_volume = false;
    bool deleted_old_caches = false;
    uint64_t reclaimed_bytes = 0;
    std::string message;
};

// Path to user's persistent cache policy config (~/.config/phollama/cache.json).
std::string default_cache_config_path();

// Root directory for local user caches (~/.cache/phollama).
std::string default_user_cache_root();

// Load persisted config file (~/.config/phollama/cache.json), then overlay environment variables,
// then overlay any explicit runtime overrides set via set_runtime_disk_cache_policy().
DiskCachePolicy effective_disk_cache_policy();

// Load only the persisted JSON file (returns defaults if missing/unreadable).
DiskCachePolicy load_persisted_disk_cache_policy(bool* found_file = nullptr);

// Save persistent policy JSON file.
bool save_persisted_disk_cache_policy(const DiskCachePolicy& policy, std::string* err_out = nullptr);

// Reset (delete) the persistent policy JSON file.
bool reset_persisted_disk_cache_policy(std::string* err_out = nullptr);

// Apply process-wide runtime overrides from CLI flags (EngineLoadOptions).
void set_runtime_disk_cache_policy(const DiskCachePolicy& policy);
void clear_runtime_disk_cache_policy();

// Suspend interactive [y/N] stdin prompts while TUI or --stdio owns the terminal.
void set_disk_cache_prompts_suspended(bool suspended);
bool disk_cache_prompts_suspended();

// Unit-test hook: override interactive [y/N] confirmation prompt.
// Receives the full formatted alert text and returns true for 'y', false for 'n'.
using DiskCacheConfirmCallback = std::function<bool(const std::string& alert_text)>;
void set_disk_cache_confirm_handler(DiskCacheConfirmCallback cb);

// Volume helpers.
bool is_system_volume_path(const std::string& path);
bool query_volume_space(const std::string& path, uint64_t& free_bytes, uint64_t& capacity_bytes);
uint64_t reserve_bytes_for_path(const std::string& path, const DiskCachePolicy& policy);

// Scan ~/.cache/phollama (or custom root) for all known Phollama disk cache files.
CacheDirectorySummary scan_cache_directory(const std::string& root_dir = "");

// Main gate before creating or extending a disk cache file.
// Never silently deletes old caches and never silently violates the safety floor:
// - If total cache usage exceeds total_cache_max_bytes or free space is below reserve floor,
//   lists oldest unused cache files and asks [y/N] before deleting anything.
// - If writing to the system drive (via auto-tiering/fallback or large cache) or crossing the
//   user's reserve floor, displays an alert with exact disk numbers and asks [y/N].
CacheWriteDecision evaluate_disk_cache_write(const CacheWriteRequest& req,
                                             const DiskCachePolicy* policy_override = nullptr);

// Fast runtime check (used during incremental .phmc / .kvcache writes):
// returns true if writing `additional_bytes` keeps free space >= reserve floor (no stdin prompt).
bool check_runtime_disk_floor(const std::string& dir,
                              uint64_t additional_bytes,
                              uint64_t* out_free_bytes = nullptr,
                              uint64_t* out_reserve_bytes = nullptr);

// Ask a direct [y/N] confirmation question (respecting prompt_policy, TTY/TUI state, and test hook).
bool prompt_disk_cache_confirm(const std::string& alert_text,
                               const std::string& question_line,
                               CachePromptPolicy policy);

// Format bytes concisely for alerts (e.g. "20.0 GiB", "512.0 MiB").
std::string format_gib_human(uint64_t bytes);

// CLI handler for `Phollama cache [status|config|prune]`.
int run_cache_cli(int argc, char** argv);

} // namespace phollama
