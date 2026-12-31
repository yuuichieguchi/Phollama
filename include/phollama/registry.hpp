#pragma once

#include "phollama/engine.hpp"
#include "phollama/telemetry.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace phollama {

class ModelNotFoundError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct RegisteredModelInfo {
    std::string id;
    std::string path;
    ModelMetadata meta;
    bool loaded = false;
    bool evictable = true;
    uint64_t last_used_tick = 0;
};

class ModelRegistry {
public:
    explicit ModelRegistry(EngineLoadOptions default_opts = {}, size_t max_loaded_models = 2);

    std::string register_model(const std::string& path,
                               const std::string& alias = "",
                               bool preload = false,
                               bool smart_defaults_applied = false);

    std::string register_external_engine(std::shared_ptr<InferenceEngine> engine,
                                         const std::string& alias = "",
                                         bool make_default = false);

    bool unregister_model(const std::string& requested_model);
    void ensure_min_loaded_capacity(size_t min_loaded);

    size_t scan_directory(const std::string& dir_path, bool recursive = true);

    std::shared_ptr<InferenceEngine> acquire(const std::string& requested_model = "");

    bool get_model_info(const std::string& requested_model, RegisteredModelInfo& out) const;
    std::vector<RegisteredModelInfo> list_models() const;
    std::vector<RegisteredModelInfo> list_loaded_models() const;
    std::vector<std::shared_ptr<InferenceEngine>> loaded_engines() const;
    ModelLoadProgress load_progress() const;
    void run_with_load_progress(const std::string& label, const std::function<void()>& fn);

    std::string default_model_id() const;
    bool has_model(const std::string& requested_model) const;
    size_t model_count() const;
    size_t loaded_count() const;

    void request_shutdown_all();

    const EngineLoadOptions& default_load_options() const { return default_opts_; }
    EngineLoadOptions default_load_options_copy() const;
    std::vector<std::string> update_engine_config_and_unload(
        uint32_t context_size,
        const std::string& kv_virtual_mode,
        const std::string& kv_virtual_quant,
        uint32_t kv_virtual_hot_tokens,
        size_t kv_virtual_max_mib,
        const std::string& kv_virtual_dir = "",
        uint32_t n_parallel = 0,
        float moe_cache_bias = 0.30f);

private:
    struct Entry {
        std::string id;
        std::string path;
        std::string stem;
        ModelMetadata meta;
        std::shared_ptr<InferenceEngine> engine;
        bool evictable = true;
        bool smart_defaults_applied = false;
        uint64_t last_used_tick = 0;
    };

    EngineLoadOptions default_opts_;
    size_t max_loaded_models_ = 2;
    mutable std::mutex mutex_;
    mutable std::mutex load_mutex_;
    ModelLoadProgress load_progress_;
    std::vector<Entry> entries_;
    uint64_t tick_ = 0;

    int resolve_index_locked(const std::string& requested_model) const;
    std::string make_unique_id_locked(const std::string& desired) const;
    void evict_if_needed_locked(int protected_idx);
    std::string register_model_with_meta(const std::string& path,
                                         ModelMetadata probed,
                                         bool preload,
                                         bool smart_defaults_applied);
};

} // namespace phollama
