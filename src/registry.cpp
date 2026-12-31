#include "phollama/registry.hpp"
#include "phollama/safetensors_gguf.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "posix_compat.hpp"

namespace phollama {

namespace {

std::string strip_latest_tag(const std::string& s) {
    const std::string suffix = ":latest";
    if (s.size() > suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
        return s.substr(0, s.size() - suffix.size());
    }
    return s;
}

std::string path_stem(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) return base.substr(0, dot);
    return base;
}

std::string path_basename(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    return (slash == std::string::npos) ? path : path.substr(slash + 1);
}

bool is_auxiliary_companion_arch(std::string_view arch) {
    return arch == "dflash" || arch == "clip";
}

std::unique_ptr<InferenceEngine> load_with_smart_defaults(const std::string& path,
                                                          const ModelMetadata& meta,
                                                          const EngineLoadOptions& base_opts,
                                                          const std::string& alias_id,
                                                          size_t registered_count = 1) {
    EngineLoadOptions opts = base_opts;
    opts.model_alias = alias_id;
    const EngineLoadOptions def;
    ExplicitEngineOptions eo;
    eo.context_size = (base_opts.context_size != def.context_size);
    eo.n_batch = (base_opts.n_batch != def.n_batch);
    eo.n_parallel = base_opts.n_parallel_explicit || (base_opts.n_parallel != def.n_parallel);
    eo.cache_type_k = (base_opts.cache_type_k != def.cache_type_k);
    eo.cache_type_v = (base_opts.cache_type_v != def.cache_type_v);
    eo.moe_quant = (base_opts.moe_quant != def.moe_quant);
    eo.dense_quant = (base_opts.dense_quant != def.dense_quant);
    eo.hyper_fast = base_opts.hyper_fast;
    eo.draft_model_path = !base_opts.draft_model_path.empty();
    eo.spec_draft_max = base_opts.spec_draft_max_explicit || (base_opts.spec_draft_max != def.spec_draft_max);
    eo.enable_mtp = (base_opts.enable_mtp != def.enable_mtp);
    eo.lazy_mode = (base_opts.lazy_mode != def.lazy_mode);
    eo.cpu_moe = (base_opts.cpu_moe != def.cpu_moe);
    eo.n_cpu_moe = (base_opts.n_cpu_moe != def.n_cpu_moe);
    eo.moe_cache_mib = (base_opts.moe_cache_mib != def.moe_cache_mib);
    eo.moe_cache_aware = (base_opts.moe_cache_aware != def.moe_cache_aware);
    eo.moe_cache_bias = (base_opts.moe_cache_bias != def.moe_cache_bias);
    eo.moe_cache_cpu_share = (base_opts.moe_cache_cpu_share != def.moe_cache_cpu_share);
    eo.tensor_buft_overrides = (base_opts.tensor_buft_overrides != def.tensor_buft_overrides);
    eo.kv_virtual_mode = (base_opts.kv_virtual_mode != def.kv_virtual_mode);
    eo.kv_virtual_quant = (base_opts.kv_virtual_quant != def.kv_virtual_quant);
    eo.kv_virtual_hot_tokens = (base_opts.kv_virtual_hot_tokens != def.kv_virtual_hot_tokens);
    eo.kv_virtual_max_mib = (base_opts.kv_virtual_max_mib != def.kv_virtual_max_mib);
    eo.kv_virtual_dir = !base_opts.kv_virtual_dir.empty();

    const ModelFormat fmt = detect_model_format(path);
    const bool is_st = (fmt == ModelFormat::SafeTensors) ||
                       (fmt == ModelFormat::OllamaManifest && meta.format == "safetensors");
    uint64_t avail_ram = 0, total_ram = 0;
    query_system_ram_bytes(avail_ram, total_ram);
    SmartLoadModelHints hints;
    hints.has_moe_info = true;
    hints.avail_ram_bytes = avail_ram;
    const DiscreteGpuMemoryInfo gpu_mem = query_discrete_gpu_memory(&opts);
    if (gpu_mem.has_discrete_gpu) {
        hints.discrete_gpu_vram_total_bytes = gpu_mem.total_vram_bytes;
        hints.discrete_gpu_vram_free_bytes = gpu_mem.free_vram_bytes;
    }
    if (auto it = meta.extra_details.find("is_moe"); it != meta.extra_details.end()) {
        hints.is_moe = it->second.as_bool(false);
    }
    if (auto it = meta.extra_details.find("is_compact_quant"); it != meta.extra_details.end()) {
        hints.is_compact_quant = it->second.as_bool(false);
    }
    if (auto it = meta.extra_details.find("ple_weight_bytes"); it != meta.extra_details.end()) {
        const int64_t pb = it->second.as_int(0);
        if (pb > 0) hints.ple_weight_bytes = static_cast<uint64_t>(pb);
    }
    if (auto it = meta.extra_details.find("moe_weight_bytes"); it != meta.extra_details.end()) {
        const int64_t mb = it->second.as_int(0);
        if (mb > 0) hints.moe_weight_bytes = static_cast<uint64_t>(mb);
    }
    if (auto it = meta.extra_details.find("kv_q8_bytes_per_token"); it != meta.extra_details.end()) {
        const int64_t kb = it->second.as_int(0);
        if (kb > 0) hints.kv_q8_bytes_per_token = static_cast<uint64_t>(kb);
    }
    if (!is_st && (fmt == ModelFormat::Gguf || fmt == ModelFormat::OllamaManifest) && (!eo.moe_cache_aware || !eo.moe_cache_cpu_share)) {
        hints.backing_read_mbps = probe_model_uncached_read_mbps(path);
    }
    if (registered_count >= 2 && !eo.n_parallel) {
        opts.n_parallel = 1u;
    }
    auto tr = apply_smart_load_defaults(opts, eo, fmt, is_st, meta.weight_bytes, total_ram, meta.architecture, hints);
    if (registered_count >= 2 && !eo.context_size && opts.context_size == 0) {
        const bool vkv_off = (opts.kv_virtual_mode == "off" || opts.kv_virtual_mode == "0" || opts.kv_virtual_mode == "false");
        if (!(meta.architecture == "qwen4exp" && !vkv_off)) {
            opts.context_size = 4096u;
        }
    }
    if (tr.applied && opts.verbose) {
        std::cerr << tr.summary << "\n";
    }
    return load_engine(path, opts);
}

void collect_model_files(const std::string& dir_path, bool recursive, std::vector<std::string>& out) {
    const bool is_ollama_root = is_ollama_models_root(dir_path);
    if (is_ollama_root) {
        for (const auto& m : discover_ollama_models(dir_path)) {
            out.push_back(m.manifest_path);
        }
    }
    if (is_huggingface_safetensors_dir(dir_path)) {
        out.push_back(dir_path);
        return;
    }

    std::vector<std::string> subdirs;
    std::vector<std::string> files;

    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(std::filesystem::path(dir_path), ec)) {
        if (ec) break;
        std::string name = ent.path().filename().string();
        if (name == "." || name == ".." || (!name.empty() && name[0] == '.')) continue;
        if (is_ollama_root &&
            (name == "blobs" || name == "manifests" || name == "manifests-v2" || name == "metadata")) {
            continue;
        }
        std::string full = dir_path;
        if (!full.empty() && full.back() != '/' && full.back() != '\\') full.push_back('/');
        full += name;

        PhollamaStat st {};
        if (phollama_stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (is_ollama_models_root(full) || is_huggingface_safetensors_dir(full)) {
                subdirs.push_back(full);
            } else if (recursive) {
                subdirs.push_back(full);
            }
        } else if (S_ISREG(st.st_mode)) {
            ModelFormat fmt = detect_model_format(full);
            if (fmt == ModelFormat::Phuf || fmt == ModelFormat::Gguf) {
                files.push_back(full);
            }
        }
    }

    std::sort(files.begin(), files.end());
    std::sort(subdirs.begin(), subdirs.end());

    // Collapse split GGUF shard sequences (*-00001-of-NNNNN.gguf) into their first shard
    for (const auto& f : files) {
        const size_t slash = f.find_last_of("/\\");
        const std::string fname = (slash == std::string::npos) ? f : f.substr(slash + 1);
        bool keep = true;
        if (fname.size() >= 20 && fname.compare(fname.size() - 5, 5, ".gguf") == 0) {
            const std::string stem = fname.substr(0, fname.size() - 5);
            if (stem.size() > 15 && stem.compare(stem.size() - 9, 4, "-of-") == 0 &&
                stem[stem.size() - 15] == '-') {
                const std::string s_idx = stem.substr(stem.size() - 14, 5);
                const std::string s_tot = stem.substr(stem.size() - 5, 5);
                auto is_5 = [](const std::string& v) {
                    if (v.size() != 5) return false;
                    for (char c : v) if (c < '0' || c > '9') return false;
                    return true;
                };
                if (is_5(s_idx) && is_5(s_tot) && std::stoul(s_tot) > 1 && s_idx != "00001") {
                    keep = false;
                }
            }
        }
        if (keep) out.push_back(f);
    }
    for (const auto& sd : subdirs) collect_model_files(sd, recursive, out);
}

} // namespace

ModelRegistry::ModelRegistry(EngineLoadOptions default_opts, size_t max_loaded_models)
    : default_opts_(std::move(default_opts)),
      max_loaded_models_(std::max<size_t>(1, max_loaded_models)) {}

std::string ModelRegistry::make_unique_id_locked(const std::string& desired) const {
    std::string base = desired.empty() ? "model" : desired;
    auto exists = [&](const std::string& cand) {
        for (const auto& e : entries_) {
            if (e.id == cand) return true;
        }
        return false;
    };
    if (!exists(base)) return base;
    for (size_t n = 2; n < 10000; ++n) {
        std::string cand = base + "-" + std::to_string(n);
        if (!exists(cand)) return cand;
    }
    return base;
}

int ModelRegistry::resolve_index_locked(const std::string& requested_model) const {
    if (entries_.empty()) return -1;
    if (requested_model.empty()) return 0;

    std::string req_no_ollama = requested_model;
    if (req_no_ollama.rfind("ollama/", 0) == 0) {
        req_no_ollama = req_no_ollama.substr(7);
    }
    std::string stripped = strip_latest_tag(requested_model);
    std::string stripped_no_ollama = strip_latest_tag(req_no_ollama);

    for (size_t i = 0; i < entries_.size(); ++i) {
        const std::string& id = entries_[i].id;
        if (id == requested_model || id == stripped ||
            id == req_no_ollama || id == stripped_no_ollama) {
            return static_cast<int>(i);
        }
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!entries_[i].stem.empty() &&
            (entries_[i].stem == requested_model || entries_[i].stem == stripped ||
             entries_[i].stem == req_no_ollama || entries_[i].stem == stripped_no_ollama)) {
            return static_cast<int>(i);
        }
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        if (!entries_[i].path.empty() &&
            (entries_[i].path == requested_model || path_basename(entries_[i].path) == requested_model)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

void ModelRegistry::evict_if_needed_locked(int protected_idx) {
    auto count_loaded = [&]() {
        size_t c = 0;
        for (const auto& e : entries_) {
            if (e.engine && e.evictable) ++c;
        }
        return c;
    };

    while (count_loaded() >= max_loaded_models_) {
        int victim = -1;
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (static_cast<int>(i) == protected_idx) continue;
            if (!entries_[i].engine || !entries_[i].evictable) continue;
            if (entries_[i].last_used_tick < oldest_tick) {
                oldest_tick = entries_[i].last_used_tick;
                victim = static_cast<int>(i);
            }
        }
        if (victim < 0) break;
        entries_[static_cast<size_t>(victim)].engine.reset();
    }
}

std::string ModelRegistry::register_model(const std::string& path,
                                          const std::string& alias,
                                          bool preload,
                                          bool smart_defaults_applied) {
    return register_model_with_meta(path, probe_model_metadata(path, alias), preload, smart_defaults_applied);
}

std::string ModelRegistry::register_model_with_meta(const std::string& path,
                                                    ModelMetadata probed,
                                                    bool preload,
                                                    bool smart_defaults_applied) {
    std::lock_guard<std::mutex> lock(mutex_);

    for (const auto& e : entries_) {
        if (e.path == path) {
            return e.id;
        }
    }

    Entry entry;
    entry.path = path;
    entry.stem = path_stem(path);
    entry.id = make_unique_id_locked(probed.model_name);
    probed.model_name = entry.id;
    auto is_moe_it = probed.extra_details.find("is_moe");
    if (is_moe_it != probed.extra_details.end() && is_moe_it->second.as_bool(false) &&
        is_low_bit_moe_quant(default_opts_.moe_quant)) {
        apply_low_bit_moe_sampling_guard(probed.default_sampling, default_opts_.moe_quant);
    }
    entry.meta = std::move(probed);
    entry.evictable = true;
    entry.smart_defaults_applied = smart_defaults_applied;

    if (preload) {
        evict_if_needed_locked(-1);
        std::shared_ptr<InferenceEngine> eng;
        if (smart_defaults_applied) {
            EngineLoadOptions opts = default_opts_;
            opts.model_alias = entry.id;
            eng.reset(load_engine(path, opts).release());
        } else {
            eng.reset(load_with_smart_defaults(path, entry.meta, default_opts_, entry.id, entries_.size() + 1).release());
        }
        entry.meta = eng->metadata();
        entry.engine = std::move(eng);
        entry.last_used_tick = ++tick_;
    }

    entries_.push_back(std::move(entry));
    return entries_.back().id;
}

std::string ModelRegistry::register_external_engine(std::shared_ptr<InferenceEngine> engine,
                                                    const std::string& alias,
                                                    bool make_default) {
    if (!engine) throw std::runtime_error("Cannot register null InferenceEngine");
    std::lock_guard<std::mutex> lock(mutex_);

    Entry entry;
    entry.meta = engine->metadata();
    if (!alias.empty()) {
        entry.meta.model_name = alias;
    }
    entry.id = make_unique_id_locked(entry.meta.model_name);
    entry.meta.model_name = entry.id;
    entry.path = entry.meta.path;
    entry.stem = entry.path.empty() ? entry.id : path_stem(entry.path);
    entry.engine = std::move(engine);
    entry.evictable = false;
    entry.last_used_tick = ++tick_;
    if (make_default) {
        entries_.insert(entries_.begin(), std::move(entry));
        return entries_.front().id;
    }
    entries_.push_back(std::move(entry));
    return entries_.back().id;
}

bool ModelRegistry::unregister_model(const std::string& requested_model) {
    if (requested_model.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    int idx = resolve_index_locked(requested_model);
    if (idx < 0) return false;
    entries_.erase(entries_.begin() + idx);
    return true;
}

void ModelRegistry::ensure_min_loaded_capacity(size_t min_loaded) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (min_loaded > max_loaded_models_) {
        max_loaded_models_ = min_loaded;
    }
}

size_t ModelRegistry::scan_directory(const std::string& dir_path, bool recursive) {
    PhollamaStat st {};
    if (phollama_stat(dir_path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        throw std::runtime_error("Models directory does not exist: " + dir_path);
    }

    std::vector<std::string> files;
    collect_model_files(dir_path, recursive, files);

    size_t added = 0;
    for (const auto& f : files) {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            bool dup = false;
            for (const auto& e : entries_) {
                if (e.path == f) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
        } catch (...) {
        }
        try {
            ModelMetadata probed = probe_model_metadata(f, "");
            if (is_auxiliary_companion_arch(probed.architecture)) {
                continue;
            }
            if (auto it = probed.extra_details.find("is_mtp_only_draft");
                it != probed.extra_details.end() && it->second.as_bool(false)) {
                continue;
            }
            register_model_with_meta(f, std::move(probed), false, false);
            ++added;
        } catch (...) {
            // Skip unreadable/corrupt candidate files during directory scan
        }
    }
    return added;
}

std::shared_ptr<InferenceEngine> ModelRegistry::acquire(const std::string& requested_model) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        int idx = resolve_index_locked(requested_model);
        if (idx < 0) {
            throw ModelNotFoundError("Model not found: " +
                                     (requested_model.empty() ? "<default>" : requested_model));
        }
        Entry& entry = entries_[static_cast<size_t>(idx)];
        if (entry.engine) {
            entry.last_used_tick = ++tick_;
            return entry.engine;
        }
    }

    std::lock_guard<std::mutex> load_lock(load_mutex_);
    std::unique_lock<std::mutex> lock(mutex_);
    int idx = resolve_index_locked(requested_model);
    if (idx < 0) {
        throw ModelNotFoundError("Model not found: " +
                                 (requested_model.empty() ? "<default>" : requested_model));
    }
    if (entries_[static_cast<size_t>(idx)].engine) {
        entries_[static_cast<size_t>(idx)].last_used_tick = ++tick_;
        return entries_[static_cast<size_t>(idx)].engine;
    }

    evict_if_needed_locked(idx);
    const std::string load_path = entries_[static_cast<size_t>(idx)].path;
    const ModelMetadata load_meta = entries_[static_cast<size_t>(idx)].meta;
    const std::string load_id = entries_[static_cast<size_t>(idx)].id;
    const bool load_smart_applied = entries_[static_cast<size_t>(idx)].smart_defaults_applied;
    const EngineLoadOptions load_opts = default_opts_;
    const size_t reg_count = entries_.size();
    load_progress_ = ModelLoadProgress{true, load_id, "preparing", 0.0};
    lock.unlock();

    std::shared_ptr<InferenceEngine> loaded;
    {
        struct LoadProgressResetGuard {
            std::mutex& mtx;
            ModelLoadProgress& lp;
            ~LoadProgressResetGuard() {
                std::lock_guard<std::mutex> lk(mtx);
                lp = ModelLoadProgress{};
            }
        } lp_reset_guard{mutex_, load_progress_};

        ScopedLoadProgressSink lp_sink([&](std::string_view stage, double progress) {
            std::lock_guard<std::mutex> lk(mutex_);
            if (load_progress_.active && load_progress_.model_id == load_id) {
                load_progress_.stage = std::string(stage);
                load_progress_.progress = std::clamp(progress, 0.0, 1.0);
            }
        });

        if (load_smart_applied) {
            EngineLoadOptions opts = load_opts;
            opts.model_alias = load_id;
            loaded.reset(load_engine(load_path, opts).release());
        } else {
            loaded.reset(
                load_with_smart_defaults(load_path, load_meta, load_opts, load_id, reg_count).release());
        }
    }

    lock.lock();
    idx = resolve_index_locked(load_id);
    if (idx >= 0) {
        Entry& entry = entries_[static_cast<size_t>(idx)];
        entry.meta = loaded->metadata();
        entry.meta.model_name = entry.id;
        entry.engine = loaded;
        entry.last_used_tick = ++tick_;
    }
    return loaded;
}

bool ModelRegistry::get_model_info(const std::string& requested_model, RegisteredModelInfo& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    int idx = resolve_index_locked(requested_model);
    if (idx < 0) return false;
    const Entry& e = entries_[static_cast<size_t>(idx)];
    out.id = e.id;
    out.path = e.path;
    out.meta = e.meta;
    out.loaded = static_cast<bool>(e.engine);
    if (e.engine) {
        out.meta.supports_vision = e.engine->supports_vision();
    }
    out.evictable = e.evictable;
    out.last_used_tick = e.last_used_tick;
    return true;
}

std::vector<RegisteredModelInfo> ModelRegistry::list_models() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<RegisteredModelInfo> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_) {
        RegisteredModelInfo info;
        info.id = e.id;
        info.path = e.path;
        info.meta = e.meta;
        info.loaded = static_cast<bool>(e.engine);
        if (e.engine) {
            info.meta.supports_vision = e.engine->supports_vision();
        }
        info.evictable = e.evictable;
        info.last_used_tick = e.last_used_tick;
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<RegisteredModelInfo> ModelRegistry::list_loaded_models() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<RegisteredModelInfo> out;
    for (const auto& e : entries_) {
        if (!e.engine) continue;
        RegisteredModelInfo info;
        info.id = e.id;
        info.path = e.path;
        info.meta = e.meta;
        info.loaded = true;
        info.evictable = e.evictable;
        info.last_used_tick = e.last_used_tick;
        out.push_back(std::move(info));
    }
    return out;
}

std::vector<std::shared_ptr<InferenceEngine>> ModelRegistry::loaded_engines() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::shared_ptr<InferenceEngine>> out;
    for (const auto& e : entries_) {
        if (e.engine) {
            out.push_back(e.engine);
        }
    }
    return out;
}

ModelLoadProgress ModelRegistry::load_progress() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return load_progress_;
}

void ModelRegistry::run_with_load_progress(const std::string& label, const std::function<void()>& fn) {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        load_progress_ = ModelLoadProgress{true, label, "preparing merge", 0.0};
    }
    struct ResetGuard {
        std::mutex& mtx;
        ModelLoadProgress& lp;
        ~ResetGuard() {
            std::lock_guard<std::mutex> lk(mtx);
            lp = ModelLoadProgress{};
        }
    } reset_guard{mutex_, load_progress_};

    ScopedLoadProgressSink lp_sink([&](std::string_view stage, double progress) {
        std::lock_guard<std::mutex> lk(mutex_);
        if (load_progress_.active) {
            load_progress_.stage = std::string(stage);
            load_progress_.progress = std::clamp(progress, 0.0, 1.0);
        }
    });
    fn();
}

std::string ModelRegistry::default_model_id() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.empty()) return "";
    return entries_.front().id;
}

bool ModelRegistry::has_model(const std::string& requested_model) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resolve_index_locked(requested_model) >= 0;
}

size_t ModelRegistry::model_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

size_t ModelRegistry::loaded_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t c = 0;
    for (const auto& e : entries_) {
        if (e.engine) ++c;
    }
    return c;
}

void ModelRegistry::request_shutdown_all() {
    std::vector<std::shared_ptr<InferenceEngine>> active;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& e : entries_) {
            if (e.engine) {
                active.push_back(e.engine);
            }
        }
    }
    for (const auto& eng : active) {
        eng->request_shutdown();
    }
}

EngineLoadOptions ModelRegistry::default_load_options_copy() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return default_opts_;
}

std::vector<std::string> ModelRegistry::update_engine_config_and_unload(
    uint32_t context_size,
    const std::string& kv_virtual_mode,
    const std::string& kv_virtual_quant,
    uint32_t kv_virtual_hot_tokens,
    size_t kv_virtual_max_mib,
    const std::string& kv_virtual_dir,
    uint32_t n_parallel,
    float moe_cache_bias) {
    // Lock ordering invariant: always lock load_mutex_ before mutex_ (matches acquire()).
    std::lock_guard<std::mutex> load_lock(load_mutex_);
    std::lock_guard<std::mutex> lock(mutex_);
    default_opts_.context_size = context_size;
    default_opts_.kv_virtual_mode = kv_virtual_mode;
    default_opts_.kv_virtual_quant = kv_virtual_quant;
    default_opts_.kv_virtual_hot_tokens = kv_virtual_hot_tokens;
    default_opts_.kv_virtual_max_mib = kv_virtual_max_mib;
    default_opts_.kv_virtual_dir = kv_virtual_dir;
    default_opts_.moe_cache_bias = std::clamp(moe_cache_bias, 0.0f, 5.0f);
    if (n_parallel == 0u) {
        default_opts_.n_parallel = 4u;
        default_opts_.n_parallel_explicit = false;
    } else {
        default_opts_.n_parallel = n_parallel;
        default_opts_.n_parallel_explicit = true;
    }

    std::vector<std::string> unloaded;
    for (auto& e : entries_) {
        if (!e.evictable) continue;
        if (e.engine) {
            unloaded.push_back(e.id);
            e.engine.reset();
        }
        e.smart_defaults_applied = false;
    }
    return unloaded;
}

} // namespace phollama
