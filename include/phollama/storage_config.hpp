#pragma once

#include "phollama/json.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace phollama {

struct AppStorageConfig {
    std::string models_dir;
    std::string cache_dir;
    bool setup_completed = false;
    std::string default_model;
    uint32_t context_size = 0;               // 0 = auto, or [2048, 1048576]
    std::string kv_virtual_mode = "auto";    // "auto" | "on" | "off"
    std::string kv_virtual_quant = "hq4_0";  // "hq4_0" | "q8_0" | "asym"
    uint32_t kv_virtual_hot_tokens = 512;    // [64, 16384]
    size_t kv_virtual_max_mib = 16384;       // [256, 1048576]
    std::string kv_virtual_dir;              // empty = default ~/.cache/phollama/vkv
    uint32_t n_parallel = 0;                 // 0 = auto, or [1, 16] concurrent slots
    float moe_cache_bias = 0.30f;            // Decode-only L1-resident MoE tie-break bias (0 = exact, default 0.30)
};

struct StorageVolumeInfo {
    std::string name;
    std::string mount_path;
    std::string suggested_models_dir;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    bool is_external = false;
    bool writable = false;
};

struct MoveModelsOptions {
    std::string src_dir;
    std::string dst_dir;
    std::string model_target;   // model filename, stem, or absolute path (ignored if move_all=true)
    bool move_all = false;
    bool overwrite = false;
    bool set_default_dir = false;
    uint64_t reserve_bytes = 1ULL << 30; // keep at least 1 GiB free on target volume
};

struct MoveModelsProgress {
    std::string status;         // "scanning", "moving", "verifying", "cleaning", "done"
    std::string model_name;
    size_t model_index = 0;
    size_t model_count = 0;
    uint64_t completed_bytes = 0;
    uint64_t total_bytes = 0;
};

struct MovedModelEntry {
    std::string name;
    std::string old_path;
    std::string new_path;
    uint64_t bytes = 0;
    bool cross_device = false;
};

struct MoveModelsResult {
    bool ok = false;
    std::vector<MovedModelEntry> moved;
    uint64_t total_bytes = 0;
    std::string error;
};

// Path to persistent app storage config (PHOLLAMA_CONFIG_PATH or ~/.config/phollama/config.json).
std::string default_app_config_path();

// Load/save persistent storage config (atomic temp-file write + rename).
AppStorageConfig load_app_storage_config(bool* found_file = nullptr);
bool save_app_storage_config(const AppStorageConfig& cfg, std::string* err_out = nullptr);

// Discover mounted writable storage volumes suitable for model storage.
std::vector<StorageVolumeInfo> list_storage_volumes(const std::string& extra_dir = "");
JsonValue storage_volume_to_json(const StorageVolumeInfo& v);

// Compute total byte size and regular file count of a file or directory tree.
bool measure_path_tree(const std::string& path,
                       uint64_t& bytes_out,
                       uint64_t& files_out,
                       std::string* err_out = nullptr);

// Safely move one or all models between directories.
// Invariants:
// - Rejects self-move and descendant cycles (dst inside src).
// - Rejects insufficient target free space (needed + reserve_bytes).
// - Rejects overwriting an existing destination unless overwrite=true.
// - Same-device moves use atomic rename().
// - Cross-device moves copy into a temporary sibling, verify exact byte and file
//   counts, atomically rename into place, and only then remove the source.
MoveModelsResult move_models(
    const MoveModelsOptions& opts,
    const std::function<bool(const MoveModelsProgress&)>& on_progress = nullptr);

} // namespace phollama
