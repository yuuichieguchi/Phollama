#include "phollama/catalog.hpp"
#include "phollama/chat.hpp"
#include "phollama/connect.hpp"
#include "phollama/daemon.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/engine.hpp"
#include "phollama/fusion.hpp"
#include "phollama/json.hpp"
#include "phollama/llama_engine.hpp"
#include "phollama/mcp_server.hpp"
#include "phollama/nvme_kv_store.hpp"
#include "phollama/photon.hpp"
#include "phollama/phuf.hpp"
#include "phollama/planner.hpp"
#include "phollama/profiles.hpp"
#include "phollama/pull.hpp"
#include "phollama/registry.hpp"
#include "phollama/remote.hpp"
#include "phollama/safetensors_gguf.hpp"
#include "phollama/security.hpp"
#include "phollama/server.hpp"
#include "phollama/storage_config.hpp"
#include "phollama/tui.hpp"
#include "phollama/updater.hpp"
#include "phollama/version.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include "posix_compat.hpp"
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#include <vector>

namespace {

std::atomic<phollama::HttpServer*> g_active_server{nullptr};
std::atomic<phollama::InferenceEngine*> g_active_run_engine{nullptr};
std::atomic<int> g_received_signal{0};
std::atomic<int> g_signal_count{0};
#ifdef _WIN32
void (*g_prev_sigint)(int) = nullptr;
void (*g_prev_sigterm)(int) = nullptr;
#else
struct sigaction g_prev_sigint{};
struct sigaction g_prev_sigterm{};
bool g_sigint_saved = false;
bool g_sigterm_saved = false;
#endif
void handle_signal(int sig) {
    g_received_signal.store(sig, std::memory_order_relaxed);
    const int count = g_signal_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count >= 2) {
        ::_exit(128 + sig);
    }
    if (auto* srv = g_active_server.load(std::memory_order_relaxed)) {
        srv->request_stop_async_safe();
    }
    if (auto* eng = g_active_run_engine.load(std::memory_order_relaxed)) {
        eng->request_abort_async_safe();
    }
}

void install_signal_handlers() {
    g_received_signal.store(0, std::memory_order_relaxed);
    g_signal_count.store(0, std::memory_order_relaxed);
#ifdef _WIN32
    g_prev_sigint = std::signal(SIGINT, handle_signal);
    g_prev_sigterm = std::signal(SIGTERM, handle_signal);
#else
    struct sigaction sa{};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // Explicitly omit SA_RESTART so blocking syscalls wake cleanly
    g_sigint_saved = (::sigaction(SIGINT, &sa, &g_prev_sigint) == 0);
    g_sigterm_saved = (::sigaction(SIGTERM, &sa, &g_prev_sigterm) == 0);
#endif

}

void restore_signal_handlers() {
#ifdef _WIN32
    if (g_prev_sigint != SIG_ERR) std::signal(SIGINT, g_prev_sigint);
    if (g_prev_sigterm != SIG_ERR) std::signal(SIGTERM, g_prev_sigterm);
#else
    if (g_sigint_saved) {
        ::sigaction(SIGINT, &g_prev_sigint, nullptr);
        g_sigint_saved = false;
    }
    if (g_sigterm_saved) {
        ::sigaction(SIGTERM, &g_prev_sigterm, nullptr);
        g_sigterm_saved = false;
    }
#endif

}

struct ActiveServerGuard {
    explicit ActiveServerGuard(phollama::HttpServer* srv) {
        g_active_server.store(srv, std::memory_order_release);
        install_signal_handlers();
    }
    ~ActiveServerGuard() {
        g_active_server.store(nullptr, std::memory_order_release);
        restore_signal_handlers();
    }
    ActiveServerGuard(const ActiveServerGuard&) = delete;
    ActiveServerGuard& operator=(const ActiveServerGuard&) = delete;
};

struct ActiveRunGuard {
    explicit ActiveRunGuard(phollama::InferenceEngine* eng) {
        g_active_run_engine.store(eng, std::memory_order_release);
        install_signal_handlers();
    }
    ~ActiveRunGuard() {
        g_active_run_engine.store(nullptr, std::memory_order_release);
        restore_signal_handlers();
    }
    ActiveRunGuard(const ActiveRunGuard&) = delete;
    ActiveRunGuard& operator=(const ActiveRunGuard&) = delete;
};

phollama::DType parse_dtype(const std::string& s) {
    if (s == "f32" || s == "F32") return phollama::DType::F32;
    if (s == "f16" || s == "F16") return phollama::DType::F16;
    if (s == "q8_0" || s == "Q8_0") return phollama::DType::Q8_0;
    throw std::runtime_error("Unsupported quantization dtype '" + s + "' (expected f32, f16, or q8_0)");
}

phollama::InferenceMode parse_mode(const std::string& s) {
    if (s == "recgen") return phollama::InferenceMode::RecGen;
    if (s == "hiergen") return phollama::InferenceMode::HierGen;
    throw std::runtime_error("Unsupported mode '" + s + "' (expected recgen or hiergen)");
}

void parse_url_host_port(std::string u, std::string& host, uint16_t& port) {
    if (u.rfind("http://", 0) == 0) u = u.substr(7);
    else if (u.rfind("https://", 0) == 0) u = u.substr(8);
    size_t slash = u.find('/');
    if (slash != std::string::npos) u = u.substr(0, slash);
    size_t colon = u.rfind(':');
    if (colon != std::string::npos) {
        host = u.substr(0, colon);
        port = static_cast<uint16_t>(std::stoi(u.substr(colon + 1)));
    } else if (!u.empty()) {
        host = u;
    }
}

struct ExplicitSamplingOptions {
    bool temperature = false;
    bool top_p = false;
    bool top_k = false;
    bool min_p = false;
    bool repeat_penalty = false;
    bool presence_penalty = false;
    bool frequency_penalty = false;
};

bool try_parse_chat_sampling_opt(int& i,
                                 int argc,
                                 char** argv,
                                 phollama::ChatSessionOptions& copts,
                                 bool& max_tokens_explicit,
                                 ExplicitSamplingOptions* explicit_sampling = nullptr) {
    std::string arg = argv[i];
    if (arg == "--system" && i + 1 < argc) {
        copts.system_prompt = argv[++i];
        return true;
    }
    if (arg == "--mode" && i + 1 < argc) {
        copts.sampling.mode = parse_mode(argv[++i]);
        return true;
    }
    if (arg == "--max-tokens" && i + 1 < argc) {
        copts.sampling.max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        max_tokens_explicit = true;
        return true;
    }
    if (arg == "--reasoning-budget" && i + 1 < argc) {
        copts.sampling.reasoning_budget_tokens = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--no-think") {
        copts.sampling.reasoning_budget_tokens = 0;
        return true;
    }
    if (arg == "--hide-think") {
        copts.show_thinking = false;
        return true;
    }
    if (arg == "--answer-room") {
        copts.sampling.enable_answer_room = true;
        return true;
    }
    if (arg == "--no-answer-room") {
        copts.sampling.enable_answer_room = false;
        copts.sampling.answer_room_tokens = 0;
        return true;
    }
    if (arg == "--answer-room-tokens" && i + 1 < argc) {
        uint32_t n = static_cast<uint32_t>(std::stoul(argv[++i]));
        copts.sampling.enable_answer_room = (n > 0);
        copts.sampling.answer_room_tokens = n;
        return true;
    }
    if (arg == "--temp" && i + 1 < argc) {
        copts.sampling.temperature = std::stof(argv[++i]);
        if (explicit_sampling) explicit_sampling->temperature = true;
        return true;
    }
    if (arg == "--top-p" && i + 1 < argc) {
        copts.sampling.top_p = std::stof(argv[++i]);
        if (explicit_sampling) explicit_sampling->top_p = true;
        return true;
    }
    if (arg == "--top-k" && i + 1 < argc) {
        copts.sampling.top_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        if (explicit_sampling) explicit_sampling->top_k = true;
        return true;
    }
    if (arg == "--min-p" && i + 1 < argc) {
        copts.sampling.min_p = std::stof(argv[++i]);
        if (explicit_sampling) explicit_sampling->min_p = true;
        return true;
    }
    if (arg == "--repeat-penalty" && i + 1 < argc) {
        copts.sampling.repeat_penalty = std::stof(argv[++i]);
        if (explicit_sampling) explicit_sampling->repeat_penalty = true;
        return true;
    }
    if (arg == "--presence-penalty" && i + 1 < argc) {
        copts.sampling.presence_penalty = std::stof(argv[++i]);
        if (explicit_sampling) explicit_sampling->presence_penalty = true;
        return true;
    }
    if (arg == "--frequency-penalty" && i + 1 < argc) {
        copts.sampling.frequency_penalty = std::stof(argv[++i]);
        if (explicit_sampling) explicit_sampling->frequency_penalty = true;
        return true;
    }
    if (arg == "--seed" && i + 1 < argc) {
        copts.sampling.seed = std::stoull(argv[++i]);
        return true;
    }
    if (arg == "--no-stats") {
        copts.show_stats = false;
        return true;
    }
    return false;
}

phollama::DiskCachePolicy g_cli_cache_policy;

uint64_t parse_cli_gib_bytes(const char* raw, const char* opt_name) {
    char* end = nullptr;
    const double val = std::strtod(raw, &end);
    if (end == raw || !std::isfinite(val) || val < 0.0) {
        throw std::runtime_error(std::string("Invalid value for ") + opt_name + ": " + raw);
    }
    return static_cast<uint64_t>(std::llround(val * 1024.0 * 1024.0 * 1024.0));
}

bool try_parse_engine_opt(int& i,
                          int argc,
                          char** argv,
                          phollama::EngineLoadOptions& lopts,
                          phollama::ExplicitEngineOptions* explicit_opts = nullptr) {
    std::string arg = argv[i];
    if (arg == "--ctx-size" && i + 1 < argc) {
        lopts.context_size = static_cast<uint32_t>(std::stoul(argv[++i]));
        if (explicit_opts) explicit_opts->context_size = true;
        return true;
    }
    if (arg == "--gpu-layers" && i + 1 < argc) {
        lopts.n_gpu_layers = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--threads" && i + 1 < argc) {
        lopts.n_threads = static_cast<uint32_t>(std::stoul(argv[++i]));
        return true;
    }
    if (arg == "--batch-size" && i + 1 < argc) {
        lopts.n_batch = static_cast<uint32_t>(std::stoul(argv[++i]));
        if (explicit_opts) explicit_opts->n_batch = true;
        return true;
    }
    if (arg == "--parallel" && i + 1 < argc) {
        lopts.n_parallel = std::max<uint32_t>(1, static_cast<uint32_t>(std::stoul(argv[++i])));
        lopts.n_parallel_explicit = true;
        if (explicit_opts) explicit_opts->n_parallel = true;
        return true;
    }
    if (arg == "--no-prefix-cache") {
        lopts.enable_prefix_cache = false;
        return true;
    }
    if (arg == "--no-flash-attn") {
        lopts.flash_attn = false;
        return true;
    }
    if (arg == "--no-mmap") {
        lopts.use_mmap = false;
        return true;
    }
    if (arg == "--cache-type-k" && i + 1 < argc) {
        lopts.cache_type_k = argv[++i];
        if (lopts.cache_type_k == "hq4_0" || lopts.cache_type_k == "q4_0_h") {
            lopts.kv_hadamard = 1;
        }
        if (explicit_opts) explicit_opts->cache_type_k = true;
        return true;
    }
    if (arg == "--cache-type-v" && i + 1 < argc) {
        lopts.cache_type_v = argv[++i];
        if (lopts.cache_type_v == "hq4_0" || lopts.cache_type_v == "q4_0_h") {
            lopts.kv_hadamard = 1;
        }
        if (explicit_opts) explicit_opts->cache_type_v = true;
        return true;
    }
    if (arg == "--radix-seqs" && i + 1 < argc) {
        lopts.radix_cache_sequences = static_cast<uint32_t>(std::stoul(argv[++i]));
        return true;
    }
    if (arg == "--spec-ngram") {
        lopts.spec_ngram = true;
        return true;
    }
    if (arg == "--no-spec-ngram") {
        lopts.spec_ngram = false;
        return true;
    }
    if (arg == "--no-mtp") {
        lopts.enable_mtp = false;
        if (explicit_opts) explicit_opts->enable_mtp = true;
        return true;
    }
    if (arg == "--spec-draft-max" && i + 1 < argc) {
        lopts.spec_draft_max = static_cast<uint32_t>(std::stoul(argv[++i]));
        lopts.spec_draft_max_explicit = true;
        if (explicit_opts) explicit_opts->spec_draft_max = true;
        return true;
    }
    if (arg == "--spec-ngram-min" && i + 1 < argc) {
        lopts.spec_ngram_min = static_cast<uint32_t>(std::stoul(argv[++i]));
        return true;
    }
    if (arg == "--spec-ngram-max" && i + 1 < argc) {
        lopts.spec_ngram_max = static_cast<uint32_t>(std::stoul(argv[++i]));
        return true;
    }
    if (arg == "--draft-model" && i + 1 < argc) {
        lopts.draft_model_path = argv[++i];
        if (explicit_opts) explicit_opts->draft_model_path = true;
        return true;
    }
    if (arg == "--draft-gpu-layers" && i + 1 < argc) {
        lopts.draft_gpu_layers = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--cpu-moe") {
        lopts.cpu_moe = true;
        if (explicit_opts) explicit_opts->cpu_moe = true;
        return true;
    }
    if (arg == "--n-cpu-moe" && i + 1 < argc) {
        lopts.n_cpu_moe = std::stoi(argv[++i]);
        if (explicit_opts) explicit_opts->n_cpu_moe = true;
        return true;
    }
    if (arg == "--moe-cache-mib" && i + 1 < argc) {
        lopts.moe_cache_mib = static_cast<size_t>(std::stoull(argv[++i]));
        if (explicit_opts) explicit_opts->moe_cache_mib = true;
        return true;
    }
    if (arg == "--moe-cache-aware") {
        lopts.moe_cache_aware = true;
        if (explicit_opts) explicit_opts->moe_cache_aware = true;
        return true;
    }
    if (arg == "--no-moe-cache-aware") {
        lopts.moe_cache_aware = false;
        if (explicit_opts) explicit_opts->moe_cache_aware = true;
        return true;
    }
    if (arg == "--moe-cache-bias" && i + 1 < argc) {
        lopts.moe_cache_bias = std::clamp(std::stof(argv[++i]), 0.0f, 5.0f);
        if (explicit_opts) explicit_opts->moe_cache_bias = true;
        return true;
    }
    if (arg == "--no-moe-cache-bias") {
        lopts.moe_cache_bias = 0.0f;
        if (explicit_opts) explicit_opts->moe_cache_bias = true;
        return true;
    }
    if (arg == "--moe-cache-cpu-share" && i + 1 < argc) {
        lopts.moe_cache_cpu_share = std::stof(argv[++i]);
        if (explicit_opts) explicit_opts->moe_cache_cpu_share = true;
        return true;
    }
    if (arg == "--moe-quant" && i + 1 < argc) {
        lopts.moe_quant = argv[++i];
        if (explicit_opts) explicit_opts->moe_quant = true;
        return true;
    }
    if (arg == "--dense-quant" && i + 1 < argc) {
        lopts.dense_quant = argv[++i];
        if (explicit_opts) explicit_opts->dense_quant = true;
        return true;
    }
    if (arg == "--imatrix" && i + 1 < argc) {
        lopts.imatrix_path = argv[++i];
        return true;
    }
    if (arg == "--no-imatrix") {
        lopts.imatrix_path = "none";
        return true;
    }
    if (arg == "--imatrix-auto-fetch") {
        lopts.imatrix_auto_fetch = true;
        return true;
    }
    if (arg == "--moe-bpw" && i + 1 < argc) {
        lopts.moe_target_bpw = std::stof(argv[++i]);
        return true;
    }
    if (arg == "--sensitivity-profile" && i + 1 < argc) {
        lopts.sensitivity_profile = argv[++i];
        return true;
    }
    if (arg == "--fast") {
        if (!explicit_opts || !explicit_opts->dense_quant) {
            lopts.dense_quant = "q4_0";
        }
        if (explicit_opts) explicit_opts->dense_quant = true;
        if ((!explicit_opts || !explicit_opts->moe_quant) &&
            (lopts.moe_quant.empty() || lopts.moe_quant == "none")) {
            lopts.moe_quant = "auto";
        }
        return true;
    }
    if (arg == "--hyper-fast") {
        lopts.hyper_fast = true;
        if (explicit_opts) explicit_opts->hyper_fast = true;
        if (!explicit_opts || !explicit_opts->dense_quant) {
            lopts.dense_quant = "q4_0";
        }
        if (explicit_opts) explicit_opts->dense_quant = true;
        if ((!explicit_opts || !explicit_opts->moe_quant) &&
            (lopts.moe_quant.empty() || lopts.moe_quant == "none")) {
            lopts.moe_quant = "auto";
        }
        return true;
    }
    if (arg == "--override-tensor" && i + 1 < argc) {
        lopts.tensor_buft_overrides.emplace_back(argv[++i]);
        if (explicit_opts) explicit_opts->tensor_buft_overrides = true;
        return true;
    }
    if (arg == "--load-mode" && i + 1 < argc) {
        lopts.load_mode = argv[++i];
        return true;
    }
    if (arg == "--lazy-mode" && i + 1 < argc) {
        lopts.lazy_mode = argv[++i];
        if (explicit_opts) explicit_opts->lazy_mode = true;
        return true;
    }
    if (arg == "--gguf-cache-dir" && i + 1 < argc) {
        lopts.gguf_cache_dir = argv[++i];
        return true;
    }
    if (arg == "--no-gguf-cache") {
        lopts.use_gguf_cache = false;
        return true;
    }
    if (arg == "--kv-cache-dir" && i + 1 < argc) {
        lopts.kv_cache_dir = argv[++i];
        return true;
    }
    if (arg == "--no-modular-kv") {
        lopts.enable_modular_kv = false;
        return true;
    }
    if (arg == "--kv-blend-ratio" && i + 1 < argc) {
        lopts.kv_blend_recompute_ratio = std::clamp(std::stof(argv[++i]), 0.0f, 0.5f);
        return true;
    }
    if (arg == "--no-idle-daemon") {
        lopts.enable_kvzip_daemon = false;
        return true;
    }
    if (arg == "--kvzip-ratio" && i + 1 < argc) {
        lopts.kvzip_retain_ratio = std::clamp(std::stof(argv[++i]), 0.1f, 1.0f);
        return true;
    }
    if (arg == "--kvzip-min-tokens" && i + 1 < argc) {
        lopts.kvzip_min_tokens = static_cast<size_t>(std::max<unsigned long long>(32ull, std::stoull(argv[++i])));
        return true;
    }
    if (arg == "--kv-cache-max-mib" && i + 1 < argc) {
        lopts.kv_cache_max_mib = static_cast<size_t>(std::stoull(argv[++i]));
        return true;
    }
    if (arg == "--no-persist-kv") {
        lopts.persist_kv_cache = false;
        return true;
    }
    if (arg == "--disk-reserve-gib" && i + 1 < argc) {
        g_cli_cache_policy.system_reserve_bytes = parse_cli_gib_bytes(argv[++i], "--disk-reserve-gib");
        g_cli_cache_policy.has_system_reserve_override = true;
        phollama::set_runtime_disk_cache_policy(g_cli_cache_policy);
        return true;
    }
    if (arg == "--external-reserve-gib" && i + 1 < argc) {
        g_cli_cache_policy.external_reserve_bytes = parse_cli_gib_bytes(argv[++i], "--external-reserve-gib");
        g_cli_cache_policy.has_external_reserve_override = true;
        phollama::set_runtime_disk_cache_policy(g_cli_cache_policy);
        return true;
    }
    if (arg == "--cache-max-gib" && i + 1 < argc) {
        g_cli_cache_policy.total_cache_max_bytes = parse_cli_gib_bytes(argv[++i], "--cache-max-gib");
        g_cli_cache_policy.has_total_cache_max_override = true;
        phollama::set_runtime_disk_cache_policy(g_cli_cache_policy);
        return true;
    }
    if (arg == "--moe-disk-cache-max-gib" && i + 1 < argc) {
        g_cli_cache_policy.moe_file_max_bytes = parse_cli_gib_bytes(argv[++i], "--moe-disk-cache-max-gib");
        g_cli_cache_policy.has_moe_file_max_override = true;
        phollama::set_runtime_disk_cache_policy(g_cli_cache_policy);
        return true;
    }
    if (arg == "--cache-yes") {
        g_cli_cache_policy.prompt_policy = phollama::CachePromptPolicy::Yes;
        g_cli_cache_policy.has_prompt_policy_override = true;
        phollama::set_runtime_disk_cache_policy(g_cli_cache_policy);
        return true;
    }
    if (arg == "--cache-no") {
        g_cli_cache_policy.prompt_policy = phollama::CachePromptPolicy::No;
        g_cli_cache_policy.has_prompt_policy_override = true;
        phollama::set_runtime_disk_cache_policy(g_cli_cache_policy);
        return true;
    }
    if (arg == "--warmup") {
        lopts.warmup = true;
        return true;
    }
    if (arg == "--verbose") {
        lopts.verbose = true;
        return true;
    }
    if (arg == "--mmproj" && i + 1 < argc) {
        lopts.mmproj_path = argv[++i];
        return true;
    }
    if (arg == "--vision" && i + 1 < argc) {
        lopts.vision_mode = argv[++i];
        return true;
    }
    if (arg == "--image-min-tokens" && i + 1 < argc) {
        lopts.image_min_tokens = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--image-max-tokens" && i + 1 < argc) {
        lopts.image_max_tokens = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--split-mode" && i + 1 < argc) {
        lopts.split_mode = argv[++i];
        return true;
    }
    if (arg == "--main-gpu" && i + 1 < argc) {
        lopts.main_gpu = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--gpus" && i + 1 < argc) {
        lopts.gpu_indices.clear();
        std::stringstream ss(argv[++i]);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) lopts.gpu_indices.push_back(std::stoi(tok));
        }
        return true;
    }
    if (arg == "--layer-split" && i + 1 < argc) {
        lopts.layer_split_spec = argv[++i];
        return true;
    }
    if (arg == "--tensor-split" && i + 1 < argc) {
        lopts.tensor_split.clear();
        std::stringstream ss(argv[++i]);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) lopts.tensor_split.push_back(std::stof(tok));
        }
        return true;
    }
    if (arg == "--peer-device") {
        lopts.enable_peer_device = true;
        return true;
    }
    if (arg == "--pipeline-windows" && i + 1 < argc) {
        lopts.pipeline_windows = std::max<uint32_t>(1u, static_cast<uint32_t>(std::stoul(argv[++i])));
        return true;
    }
    if (arg == "--prefill-gpu" && i + 1 < argc) {
        lopts.prefill_gpu = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--decode-gpu" && i + 1 < argc) {
        lopts.decode_gpu = std::stoi(argv[++i]);
        return true;
    }
    if (arg == "--tier" && i + 1 < argc) {
        std::string terr;
        if (!phollama::apply_tier_preset(
                argv[++i], lopts,
                explicit_opts && explicit_opts->moe_quant,
                explicit_opts && explicit_opts->dense_quant,
                explicit_opts && explicit_opts->cache_type_k,
                explicit_opts && explicit_opts->cache_type_v,
                explicit_opts && explicit_opts->moe_cache_aware,
                terr)) {
            throw std::runtime_error(terr);
        }
        return true;
    }
    if (arg == "--provider" && i + 1 < argc) {
        lopts.provider = argv[++i];
        return true;
    }
    if (arg == "--kv-spill-dir" && i + 1 < argc) {
        lopts.kv_spill_dir = argv[++i];
        return true;
    }
    if (arg == "--kv-spill-max-mib" && i + 1 < argc) {
        lopts.kv_spill_max_mib = static_cast<size_t>(std::stoull(argv[++i]));
        return true;
    }
    if (arg == "--kv-streaming") {
        lopts.kv_streaming = true;
        return true;
    }
    if (arg == "--kv-resident" && i + 1 < argc) {
        lopts.kv_streaming = true;
        lopts.kv_resident_layers = std::max(0, std::stoi(argv[++i]));
        return true;
    }
    if (arg == "--kv-grow") {
        lopts.kv_grow = true;
        return true;
    }
    if (arg == "--kv-grow-init" && i + 1 < argc) {
        lopts.kv_grow = true;
        lopts.kv_grow_init = static_cast<uint32_t>(std::max(256, std::stoi(argv[++i])));
        return true;
    }
    if (arg == "--kv-hadamard") {
        lopts.kv_hadamard = 1;
        if (!explicit_opts || !explicit_opts->cache_type_k) lopts.cache_type_k = "q4_0";
        if (!explicit_opts || !explicit_opts->cache_type_v) lopts.cache_type_v = "q4_0";
        return true;
    }
    if (arg == "--no-kv-hadamard") {
        lopts.kv_hadamard = 0;
        return true;
    }
    if (arg == "--kv-virtual" && i + 1 < argc) {
        lopts.kv_virtual_mode = argv[++i];
        if (explicit_opts) explicit_opts->kv_virtual_mode = true;
        return true;
    }
    if (arg == "--kv-virtual-dir" && i + 1 < argc) {
        lopts.kv_virtual_dir = argv[++i];
        if (explicit_opts) explicit_opts->kv_virtual_dir = true;
        return true;
    }
    if (arg == "--kv-virtual-max-mib" && i + 1 < argc) {
        lopts.kv_virtual_max_mib = static_cast<size_t>(std::stoull(argv[++i]));
        if (explicit_opts) explicit_opts->kv_virtual_max_mib = true;
        return true;
    }
    if (arg == "--kv-virtual-hot-tokens" && i + 1 < argc) {
        lopts.kv_virtual_hot_tokens = static_cast<uint32_t>(std::max(64, std::stoi(argv[++i])));
        if (explicit_opts) explicit_opts->kv_virtual_hot_tokens = true;
        return true;
    }
    if (arg == "--kv-virtual-quant" && i + 1 < argc) {
        lopts.kv_virtual_quant = argv[++i];
        if (explicit_opts) explicit_opts->kv_virtual_quant = true;
        return true;
    }
    if (arg == "--kv-virtual-jaccard" && i + 1 < argc) {
        lopts.kv_virtual_jaccard = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
        return true;
    }
    if (arg == "--moe-adapt-mid") {
        lopts.moe_adapt_mid = true;
        return true;
    }
    if (arg == "--moe-arena-pin-gib" && i + 1 < argc) {
        lopts.moe_arena_pin_gib = std::stof(argv[++i]);
        return true;
    }
    if (arg == "--no-moe-coactivation") {
        lopts.moe_coactivation_prefetch = false;
        return true;
    }
    if (arg == "--moe-coactivation-path" && i + 1 < argc) {
        lopts.moe_coactivation_path = argv[++i];
        return true;
    }
    if (arg == "--prefill-skip-tail-layers" && i + 1 < argc) {
        lopts.prefill_skip_tail_layers = static_cast<uint32_t>(std::stoul(argv[++i]));
        return true;
    }
    if (arg == "--set" && i + 1 < argc) {
        std::string kverr;
        if (!phollama::parse_and_apply_set_kv(argv[++i], lopts, nullptr, kverr)) {
            throw std::runtime_error(kverr);
        }
        return true;
    }
    return false;
}

struct FusionCliOptions {
    phollama::FusionConfig cfg;
    bool active = false;
};

bool try_parse_fusion_opt(int& i, int argc, char** argv, FusionCliOptions& fopts) {
    std::string arg = argv[i];
    if (arg == "--fusion" && i + 1 < argc) {
        fopts.cfg.mode = phollama::parse_fusion_mode(argv[++i]);
        fopts.active = (fopts.cfg.mode != phollama::FusionMode::None);
        return true;
    }
    if (arg == "--merge-method" && i + 1 < argc) {
        fopts.cfg.merge_method = argv[++i];
        return true;
    }
    if (arg == "--slerp-t" && i + 1 < argc) {
        fopts.cfg.slerp_t = std::stof(argv[++i]);
        fopts.cfg.slerp_t_explicit = true;
        return true;
    }
    if (arg == "--fusion-weights" && i + 1 < argc) {
        std::string raw = argv[++i];
        fopts.cfg.weights.clear();
        std::stringstream ss(raw);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) fopts.cfg.weights.push_back(std::stof(tok));
        }
        return true;
    }
    if (arg == "--proxy-alpha" && i + 1 < argc) {
        fopts.cfg.proxy_alpha = std::stof(argv[++i]);
        return true;
    }
    if (arg == "--raw-logits") {
        fopts.cfg.normalize_logprobs = false;
        return true;
    }
    if (arg == "--moa-aggregator" && i + 1 < argc) {
        fopts.cfg.aggregator_model = argv[++i];
        return true;
    }
    if (arg == "--moa-proposer-tokens" && i + 1 < argc) {
        fopts.cfg.moa_proposer_max_tokens = static_cast<uint32_t>(std::stoul(argv[++i]));
        return true;
    }
    if (arg == "--fusion-alias" && i + 1 < argc) {
        fopts.cfg.alias = argv[++i];
        return true;
    }
    return false;
}

void apply_cli_smart_tuning(const std::string& model_path,
                            phollama::EngineLoadOptions& lopts,
                            const phollama::ExplicitEngineOptions& explicit_opts) {
    phollama::ModelFormat fmt = phollama::detect_model_format(model_path);
    bool is_safetensors_origin = false;
    uint64_t weight_bytes = 0;
    std::string probed_arch;

    phollama::SmartLoadModelHints hints;
    try {
        if (fmt == phollama::ModelFormat::OllamaManifest) {
            phollama::OllamaManifestInfo mi;
            if (phollama::parse_ollama_manifest(model_path, mi, nullptr)) {
                is_safetensors_origin = !mi.is_gguf;
                weight_bytes = mi.total_weight_bytes;
                const auto pm = (mi.is_gguf && !mi.gguf_blob_path.empty())
                    ? phollama::probe_model_metadata(mi.gguf_blob_path)
                    : phollama::probe_ollama_manifest_metadata(model_path);
                if (weight_bytes == 0) weight_bytes = pm.weight_bytes;
                probed_arch = pm.architecture;
                hints.has_moe_info = true;
                if (auto it = pm.extra_details.find("is_moe"); it != pm.extra_details.end()) hints.is_moe = it->second.as_bool(false);
                if (auto it = pm.extra_details.find("is_compact_quant"); it != pm.extra_details.end()) hints.is_compact_quant = it->second.as_bool(false);
                if (auto it = pm.extra_details.find("ple_weight_bytes"); it != pm.extra_details.end()) {
                    const int64_t pb = it->second.as_int(0);
                    if (pb > 0) hints.ple_weight_bytes = static_cast<uint64_t>(pb);
                }
                if (auto it = pm.extra_details.find("moe_weight_bytes"); it != pm.extra_details.end()) {
                    const int64_t mb = it->second.as_int(0);
                    if (mb > 0) hints.moe_weight_bytes = static_cast<uint64_t>(mb);
                }
                if (auto it = pm.extra_details.find("kv_q8_bytes_per_token"); it != pm.extra_details.end()) {
                    const int64_t kb = it->second.as_int(0);
                    if (kb > 0) hints.kv_q8_bytes_per_token = static_cast<uint64_t>(kb);
                }
                if (mi.is_gguf && (!explicit_opts.moe_cache_aware || !explicit_opts.moe_cache_cpu_share)) {
                    const std::string& probe_path = !mi.gguf_blob_path.empty() ? mi.gguf_blob_path : model_path;
                    hints.backing_read_mbps = phollama::probe_model_uncached_read_mbps(probe_path);
                }
            }
        } else if (fmt == phollama::ModelFormat::SafeTensors || fmt == phollama::ModelFormat::Gguf) {
            is_safetensors_origin = (fmt == phollama::ModelFormat::SafeTensors);
            const auto pm = phollama::probe_model_metadata(model_path);
            weight_bytes = pm.weight_bytes;
            probed_arch = pm.architecture;
            hints.has_moe_info = true;
            if (auto it = pm.extra_details.find("is_moe"); it != pm.extra_details.end()) hints.is_moe = it->second.as_bool(false);
            if (auto it = pm.extra_details.find("is_compact_quant"); it != pm.extra_details.end()) hints.is_compact_quant = it->second.as_bool(false);
            if (auto it = pm.extra_details.find("ple_weight_bytes"); it != pm.extra_details.end()) {
                const int64_t pb = it->second.as_int(0);
                if (pb > 0) hints.ple_weight_bytes = static_cast<uint64_t>(pb);
            }
            if (auto it = pm.extra_details.find("moe_weight_bytes"); it != pm.extra_details.end()) {
                const int64_t mb = it->second.as_int(0);
                if (mb > 0) hints.moe_weight_bytes = static_cast<uint64_t>(mb);
            }
            if (auto it = pm.extra_details.find("kv_q8_bytes_per_token"); it != pm.extra_details.end()) {
                const int64_t kb = it->second.as_int(0);
                if (kb > 0) hints.kv_q8_bytes_per_token = static_cast<uint64_t>(kb);
            }
            if (!is_safetensors_origin && fmt == phollama::ModelFormat::Gguf && (!explicit_opts.moe_cache_aware || !explicit_opts.moe_cache_cpu_share)) {
                hints.backing_read_mbps = phollama::probe_model_uncached_read_mbps(model_path);
            }
        } else {
            return;
        }
    } catch (...) {
        return;
    }

    uint64_t avail_ram = 0;
    uint64_t total_ram = 0;
    phollama::query_system_ram_bytes(avail_ram, total_ram);
    hints.avail_ram_bytes = avail_ram;
    const auto gpu_mem = phollama::query_discrete_gpu_memory(&lopts);
    if (gpu_mem.has_discrete_gpu) {
        hints.discrete_gpu_vram_total_bytes = gpu_mem.total_vram_bytes;
        hints.discrete_gpu_vram_free_bytes = gpu_mem.free_vram_bytes;
    }

    auto res = phollama::apply_smart_load_defaults(
        lopts, explicit_opts, fmt, is_safetensors_origin, weight_bytes, total_ram, probed_arch, hints);
    if (res.applied) {
        std::cerr << res.summary << "\n";
    }
}

void print_usage() {
    std::cout << R"(Phollama - Unified Next-Gen Local LLM Runtime (Native PHOTON + llama.cpp GGUF/SafeTensors)
Supports PHOTON (.phuf), GGUF, HuggingFace SafeTensors directories, and Ollama manifests (GGUF & SafeTensors/MLX).

Usage:
  Phollama doctor [--json] [--models-dir <dir>]
  Phollama plan <model|alias> [engine opts] [--json]
  Phollama setup [--family <alias>] [--tier compact|balanced|ultra] [--ctx-size <n>] [--vision auto|on|off|gpu|cpu] [--save-profile <name>] [--yes]
  Phollama status [--json] [--include-auth]
  Phollama stop [--timeout-ms 5000]
  Phollama remote <list|add|remove|connect|disconnect|status|stop> [options]
  Phollama mcp-server [--url http://127.0.0.1:11435] [--api-key <token>] [--models-dir <dir>] [--computer-use] [--computer-use-only]
  Phollama cache [status | config [--disk-reserve-gib <gib>] [--cache-max-gib <gib>] [--moe-disk-cache-max-gib <gib>] [--prompt ask|yes|no] [--reset] | prune [--all|--moe|--gguf|--dense|--kv] [--yes]]
  Phollama connect [<tool>] [--url http://127.0.0.1:11435] [--remote <name|target>] [--model <id>] [--api-key <token>]
  Phollama serve [<path> | --model <path> [--model <path> ...] | --models-dir <dir>]
                 [--host 127.0.0.1] [--port 11435] [--access local|lan] [--cors-origin <origin>] [--no-ui]
                 [--socket <uds.sock>] [--stdio] [--tui] [--desktop] [--ollama-compat]
                 [--api-key <token>] [--reasoning-budget <n>] [--answer-room | --no-answer-room] [--answer-room-tokens <n>]
                 [--mode recgen|hiergen] [--ctx-size <n>] [--gpu-layers <n>] [--threads <n>]
                 [--batch-size <n>] [--parallel <n>] [--max-loaded-models <n>]
                 [--cache-type-k <dtype>] [--cache-type-v <dtype>] [--radix-seqs <n>]
                 [--spec-ngram] [--no-spec-ngram] [--no-mtp] [--draft-model <path>] [--spec-draft-max <n>]
                 [--cpu-moe] [--n-cpu-moe <n>] [--moe-cache-mib <mib>] [--moe-cache-aware] [--moe-cache-bias <0..5>] [--no-moe-cache-bias] [--moe-cache-cpu-share <0..1>]
                 [--moe-quant <none|auto|mixed|q4_0|iq3_xxs|q2_k|q3_k|iq2_s|iq2_xs|iq2_xxs|q2_0>]
                 [--dense-quant <none|q4_0|q4_k|q8_0>] [--fast] [--hyper-fast]
                 [--imatrix <path|auto|none>] [--no-imatrix] [--imatrix-auto-fetch] [--moe-bpw <float>] [--sensitivity-profile <id|path>]
                 [--override-tensor <regex=buft>] [--load-mode <mode>] [--lazy-mode <auto|on|off>]
                 [--fusion <weight_merge|logit_ensemble|proxy_tuning|moa|think_relay>]
                 [--merge-method <linear|slerp>] [--slerp-t <0..1>] [--fusion-weights <w1,w2,...>]
                 [--proxy-alpha <f>] [--raw-logits] [--moa-aggregator <model>] [--moa-proposer-tokens <n>]
                 [--fusion-alias <name>]
                 [--gguf-cache-dir <dir>] [--no-gguf-cache]
                 [--kv-cache-dir <dir>] [--kv-cache-max-mib <mib>] [--no-persist-kv]
                 [--disk-reserve-gib <gib>] [--cache-max-gib <gib>] [--moe-disk-cache-max-gib <gib>] [--cache-yes | --cache-no]
                 [--warmup] [--no-prefix-cache] [--no-flash-attn] [--verbose]
                 [--no-web-tools] [--web-search-url <url>]
                 [--enable-local-tools] [--no-local-tools] [--tools-workdir <dir>] [--tools-root <dir>] [--no-shell-tool]
                 [--enable-computer-use] [--no-computer-use]
                 [--no-entity-grounding] [--no-spec-tools] [--no-modular-kv] [--kv-blend-ratio <0..0.5>]
                 [--no-idle-daemon] [--kvzip-ratio <0.1..1.0>] [--kvzip-min-tokens <n>] [--idle-grace-ms <ms>]
                 [--verify-code] [--max-code-rewinds <n>] [--code-verifier-cmd <cmd>] [--lsp-cmd <cmd>]
                 [--soft-thinking] [--soft-thinking-topk <1..64>] [--soft-thinking-entropy <f>]
                 [--enable-mcp-stdio] [--no-mcp] [--mcp-config <path>] [--tool-timeout-ms <ms>]
                 [--mmproj <path>] [--vision <auto|on|off|gpu|cpu>] [--image <path>] [--image-min-tokens <n>] [--image-max-tokens <n>]
                 [--image-gen-bin <path>] [--image-gen-model <path>] [--image-gen-dir <dir>] [--image-gen-steps <n>] [--image-gen-cfg <f>]
                 [--gpus <ids>] [--split-mode <layer|row|none>] [--main-gpu <id>] [--layer-split <auto|cuts>]
                 [--tensor-split <f1,f2,...>] [--peer-device] [--pipeline-windows <n>] [--prefill-gpu <id>] [--decode-gpu <id>]
                 [--tier <compact|balanced|ultra>] [--provider <auto|unsloth|official|bartowski|mlx>]
                 [--kv-spill-dir <dir>] [--kv-spill-max-mib <mib>]
                 [--kv-streaming] [--kv-resident <n>] [--kv-grow] [--kv-grow-init <n>] [--kv-hadamard | --no-kv-hadamard]
                 [--kv-virtual <auto|on|off>] [--kv-virtual-dir <dir>] [--kv-virtual-max-mib <mib>] [--kv-virtual-hot-tokens <n>] [--kv-virtual-quant <hq4_0|q8_0|asym>] [--kv-virtual-jaccard <0..1>]
                 [--moe-adapt-mid] [--moe-arena-pin-gib <gib>] [--moe-coactivation-path <file.phca>] [--no-moe-coactivation]
                 [--prefill-skip-tail-layers <n>]
                 [--sessions-dir <dir>] [--auto-compact] [--compact-threshold <0.5..0.98>] [--compact-reasoning-effort <off|low|medium|high>]
                 [--skills-dir <dir>] [--auto-skills] [--no-skills] [--safety-gate <path>] [--safety-gate-timeout-ms <ms>]
                 [--profile <name|path>] [--save-profile <name>] [--set <KEY=VALUE>] [--plan] [--json] [--daemon] [--log-file <path>]
  Phollama top [--url http://127.0.0.1:11435] [--remote <name|target>] [--host 127.0.0.1] [--port 11435]
               [--socket <uds.sock>] [--api-key <token>] [--interval-ms 250]
  Phollama chat [--url http://127.0.0.1:11435] [--remote <name|target>] [--session <id>|--resume]
                [--ssh-config <file>] [--identity <key>] [--no-bootstrap]
                [--host 127.0.0.1] [--port 11435]
                [--socket <uds.sock>] [--api-key <token>] [--model <id>] [--system <text>]
                [--max-tokens <n>] [--reasoning-budget <n>] [--no-think] [--hide-think] [--no-stats]
                [--answer-room | --no-answer-room] [--answer-room-tokens <n>]
                [--temp <f>] [--top-p <f>] [--top-k <n>] [--min-p <f>] [--repeat-penalty <f>]
                [--presence-penalty <f>] [--frequency-penalty <f>] [--seed <n>]
  Phollama run <model> [-p <prompt>] [--interactive] [--chat] [--system <text>] [--mode recgen|hiergen]
               [--max-tokens <n>] [--reasoning-budget <n>] [--no-think] [--hide-think] [--no-stats]
               [--answer-room | --no-answer-room] [--answer-room-tokens <n>]
               [--temp <f>] [--top-p <f>] [--top-k <n>] [--min-p <f>] [--repeat-penalty <f>]
               [--presence-penalty <f>] [--frequency-penalty <f>] [--seed <n>]
               [--cache-type-k <dtype>] [--cache-type-v <dtype>] [--spec-ngram] [--no-spec-ngram] [--no-mtp] [--draft-model <path>]
               [--kv-streaming] [--kv-resident <n>] [--kv-grow] [--kv-grow-init <n>] [--kv-hadamard | --no-kv-hadamard]
               [--kv-virtual <auto|on|off>] [--kv-virtual-dir <dir>] [--kv-virtual-max-mib <mib>] [--kv-virtual-hot-tokens <n>] [--kv-virtual-quant <hq4_0|q8_0|asym>] [--kv-virtual-jaccard <0..1>]
               [--cpu-moe] [--n-cpu-moe <n>] [--moe-cache-mib <mib>] [--moe-cache-aware] [--moe-cache-bias <0..5>] [--no-moe-cache-bias] [--moe-quant <mode>]
               [--dense-quant <none|q4_0|q4_k|q8_0>] [--fast] [--hyper-fast]
               [--imatrix <path|auto|none>] [--no-imatrix] [--imatrix-auto-fetch] [--moe-bpw <float>] [--sensitivity-profile <id|path>]
               [--gguf-cache-dir <dir>] [--no-gguf-cache]
               [--kv-cache-dir <dir>] [--kv-cache-max-mib <mib>] [--no-persist-kv]
               [--disk-reserve-gib <gib>] [--cache-max-gib <gib>] [--moe-disk-cache-max-gib <gib>] [--cache-yes | --cache-no]
               [--ctx-size <n>] [--gpu-layers <n>]
               [--tools-root <dir>] [--no-entity-grounding]
               [--soft-thinking] [--soft-thinking-topk <1..64>] [--soft-thinking-entropy <f>]
  Phollama pull <spec|alias> [--models-dir <dir>] [--out <path>] [--token <hf_token>] [--no-resume]
  Phollama inspect <model> [--cache-type-k <dtype>] [--cache-type-v <dtype>] [--cpu-moe] [--moe-quant <mode>] [--fast] [--hyper-fast]
                   [--kv-streaming] [--kv-resident <n>] [--kv-grow] [--kv-grow-init <n>] [--kv-hadamard | --no-kv-hadamard]
                   [--kv-virtual <auto|on|off>] [--kv-virtual-dir <dir>] [--kv-virtual-max-mib <mib>] [--kv-virtual-hot-tokens <n>] [--kv-virtual-quant <hq4_0|q8_0|asym>] [--kv-virtual-jaccard <0..1>]
  Phollama models [--models-dir <dir>] [<dir>]
  Phollama models dir [<new_dir>]
  Phollama models move <model|--all> --to <dst_dir> [--from <src_dir>] [--set-default] [--overwrite]
  Phollama count-tokens --model <model> [-q]
  Phollama bench --model <model> [--prompt-tokens <n>] [--gen-tokens <n>] [--json] [--save <path.json>] ...
  Phollama bench compare <baseline.json> <candidate.json> [--json]
  Phollama imatrix <model> -f <text_file> -o <out.gguf> [--chunk-size <n>] [--chunks <n>] [--dense-quant <mode>] [--moe-quant <mode>]
  Phollama ppl <model> -f <text_file> [--chunk-size <n>] [--chunks <n>] [--save-logits <path>] [--ref-logits <path>] [--dense-quant <mode>] [--moe-quant <mode>]
                 [--cache-type-v <dtype>] [--spec-ngram] [--no-spec-ngram] [--no-mtp] [--draft-model <path>] [--cpu-moe] [--moe-quant <mode>]
                 [--moe-cache-mib <mib>] [--moe-cache-aware] [--moe-cache-bias <0..5>] [--no-moe-cache-bias] [--dense-quant <none|q4_0|q4_k|q8_0>] [--fast] [--hyper-fast]
  Phollama convert --in <safetensors_dir> --out <model.phuf> [--quant f32|f16|q8_0]
  Phollama init-toy --out <model.phuf> [--quant f32|f16|q8_0] [--seed <n>]
  Phollama update [--check] [--version <tag>] [--force] [--target <path>]
  Phollama --version

Endpoints served by `Phollama serve`:
  GET  / , /ui                     Embedded Phollama Web UI (Chat, Live Code Preview, Telemetry HUD)
  GET  /health , /ready            Readiness, version, uptime, active backends & loaded model counts
  GET  /metrics                    Prometheus OpenMetrics text exposition (tok/s, KV, MoE, MTP, RSS)
  GET  /v1/telemetry               Live runtime telemetry (slots, KV/Radix/Disk/MoE/MTP, memory, requests)
  POST /v1/cache/clear             Clear in-memory Radix prefix KV cache
  POST /v1/cancel                  Cancel active inference requests (all or targeted request_id)
  GET  /v1/requests/active         List active streaming requests, X-Request-Id, and phase state
  POST /v1/interject               Hot-splice live user update into an active <think> KV stream
  GET  /v1/kv/daemon               Inspect idle KVzip compression & workspace watcher daemon state
  POST /v1/kv/compress             Trigger query-agnostic KVzip sequence compression on demand
  GET/POST /v1/kv/branches         Zero-copy Git-style KV context branches (/fork, /rewind, /squash-merge)
  GET  /v1/models                  OpenAI-compatible model list (PHUF & GGUF)
  POST /v1/models/pull             Download & live-register a model into the running server
  POST /v1/models/fusion           Create & register a fused model (weight_merge, logit_ensemble, proxy_tuning, moa, think_relay)
  POST /v1/models/fusion/delete    Unregister a fused model by id (also DELETE /v1/models/<id>)
  POST /v1/chat/completions        OpenAI Chat Completions (SSE, reasoning_content, GBNF tools, Radix KV, Speculative)
  POST /v1/responses               OpenAI Responses API (Codex CLI compatible: instructions, function_call, SSE)
  POST /v1/messages                Anthropic Messages API (Claude Code compatible: thinking, tool_use, SSE)
  POST /v1/messages/count_tokens   Anthropic Messages token counting endpoint
  POST /v1/completions             OpenAI-compatible text completions
  POST /v1/tokenize                Token count & token IDs
  GET  /v1/tools                   List Web, Local Workspace, and MCP tool definitions + capabilities
  POST /v1/tools/execute           Execute a server-side Web, Local Workspace, Shell, or MCP tool
  GET  /v1/skills                  List discovered local SKILL.md catalogs
  POST /v1/skills/match            Rank matching skills for a prompt
  GET/POST /v1/sessions            List or create disk-backed chat sessions (also GET/DELETE /v1/sessions/<id>)
  POST /v1/sessions/<id>/branch    Fork a new session branch from an existing session
  POST /v1/compact                 Summarize earlier turns to free context (alias /v1/sessions/compact)
  GET  /v1/workspace/files         List workspace files and deliverables
  GET  /v1/workspace/file          Read a workspace file preview
  POST /v1/images/generations      Generate an image via configured image-gen backend
  GET  /v1/artifacts/<name>        Serve generated image/artifact files
  GET/POST /v1/mcp/servers         List or connect MCP servers (Streamable HTTP/SSE & stdio)
  POST /v1/mcp/servers/<id>/refresh  Refresh tools from a connected MCP server
  DELETE /v1/mcp/servers/<id>      Disconnect and remove an MCP server
  (+ with --ollama-compat: /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/pull)
)";
}

} // namespace

static void raise_nofile_limit() {
#if !defined(_WIN32)
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) {
        const rlim_t cap = 8192;
        const rlim_t target = (rl.rlim_max == RLIM_INFINITY) ? cap : std::min<rlim_t>(rl.rlim_max, cap);
        if (rl.rlim_cur < target) {
            rl.rlim_cur = target;
            ::setrlimit(RLIMIT_NOFILE, &rl);
        }
    }
#endif
}

int main(int argc, char** argv) {
    raise_nofile_limit();
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }
        std::string cmd = argv[1];
        if (cmd == "-h" || cmd == "--help" || cmd == "help") {
            print_usage();
            return 0;
        }
        if (cmd == "-v" || cmd == "--version" || cmd == "version") {
            std::cout << "Phollama v" << phollama::version_string()
                      << " (" << phollama::git_sha_string() << ")\n";
            return 0;
        }

        if (cmd == "doctor") {
            return phollama::run_doctor_cli(argc - 2, argv + 2);
        }

        if (cmd == "plan") {
            std::string model_spec;
            bool json_out = false;
            std::string profile_name;
            phollama::EngineLoadOptions lopts;
            phollama::ExplicitEngineOptions explicit_opts;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--json") { json_out = true; continue; }
                if (a == "--profile" && i + 1 < argc) { profile_name = argv[++i]; continue; }
                if (try_parse_engine_opt(i, argc, argv, lopts, &explicit_opts)) continue;
                if (a[0] != '-') model_spec = a;
                else throw std::runtime_error("Unknown argument for plan: " + a);
            }
            if (!profile_name.empty()) {
                phollama::ModelProfile prof;
                std::string perr;
                if (!phollama::load_model_profile(profile_name, prof, perr)) throw std::runtime_error(perr);
                lopts = prof.engine_opts;
                if (model_spec.empty()) model_spec = prof.model;
            }
            if (model_spec.empty()) throw std::runtime_error("Usage: Phollama plan <model|alias> [options] [--json]");
            auto hw = phollama::detect_hardware();
            auto plan = phollama::compute_launch_plan(model_spec, lopts, hw);
            std::cout << (json_out ? (phollama::launch_plan_to_json(plan).dump() + "\n")
                                   : phollama::format_launch_plan_text(plan));
            return 0;
        }

        if (cmd == "setup") {
            return phollama::run_setup_wizard_cli(argc, argv);
        }

        if (cmd == "status") {
            return phollama::run_status_cli(argc, argv);
        }

        if (cmd == "stop") {
            return phollama::run_stop_cli(argc, argv);
        }

        if (cmd == "remote") {
            return phollama::run_remote_cli(argc, argv);
        }

        if (cmd == "mcp-server") {
            return phollama::run_mcp_server_cli(argc, argv);
        }

        if (cmd == "cache") {
            return phollama::run_cache_cli(argc - 2, argv + 2);
        }

        if (cmd == "connect") {
            std::string remote_spec, ssh_cfg, id_file;
            bool auto_boot = true;
            std::vector<char*> pass_args;
            pass_args.reserve(static_cast<size_t>(argc));
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--remote" && i + 1 < argc) remote_spec = argv[++i];
                else if (arg == "--ssh-config" && i + 1 < argc) ssh_cfg = argv[++i];
                else if (arg == "--identity" && i + 1 < argc) id_file = argv[++i];
                else if (arg == "--no-bootstrap") auto_boot = false;
                else pass_args.push_back(argv[i]);
            }
            std::string url_str, key_str;
            if (!remote_spec.empty()) {
                phollama::RemoteTunnelRecord trec;
                std::string rerr;
                if (!phollama::ensure_cli_remote_tunnel(
                        remote_spec, ssh_cfg, id_file, auto_boot, 0, trec,
                        [](const std::string& l) { std::cerr << l << "\n"; }, rerr)) {
                    throw std::runtime_error(rerr);
                }
                url_str = "http://127.0.0.1:" + std::to_string(trec.local_port);
                key_str = trec.api_key;
                pass_args.push_back(const_cast<char*>("--url"));
                pass_args.push_back(const_cast<char*>(url_str.c_str()));
                if (!key_str.empty()) {
                    pass_args.push_back(const_cast<char*>("--api-key"));
                    pass_args.push_back(const_cast<char*>(key_str.c_str()));
                }
            }
            return phollama::run_connect_cli(static_cast<int>(pass_args.size()), pass_args.data());
        }

        if (cmd == "update") {
            phollama::UpdateOptions uopts;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--check") uopts.check_only = true;
                else if (arg == "--force") uopts.force = true;
                else if (arg == "--version" && i + 1 < argc) uopts.requested_version = argv[++i];
                else if (arg == "--target" && i + 1 < argc) uopts.target_path = argv[++i];
                else throw std::runtime_error("Unknown argument for update: " + arg);
            }
            auto res = phollama::run_self_update(uopts, [](std::string_view msg) {
                std::cerr << msg << "\n";
            });
            if (uopts.check_only) {
                if (res.update_available) {
                    std::cout << "Update available: " << res.current_version
                              << " -> " << res.latest_version << "\n"
                              << "Run `Phollama update` to install.\n";
                } else {
                    std::cout << "Phollama is already up to date (" << res.current_version << ").\n";
                }
            } else if (res.updated) {
                std::cout << "Updated Phollama: " << res.current_version
                          << " -> " << res.latest_version
                          << " (" << res.target_path << ")\n";
            } else {
                std::cout << "Phollama is already up to date (" << res.current_version << ").\n";
            }
            return 0;
        }

        if (cmd == "top") {
            phollama::RemoteTuiConfig tcfg;
            std::string remote_spec, ssh_cfg, id_file;
            bool auto_boot = true;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--host" && i + 1 < argc) tcfg.host = argv[++i];
                else if (arg == "--port" && i + 1 < argc) tcfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
                else if (arg == "--socket" && i + 1 < argc) tcfg.socket_path = argv[++i];
                else if (arg == "--api-key" && i + 1 < argc) tcfg.api_key = argv[++i];
                else if (arg == "--interval-ms" && i + 1 < argc) tcfg.refresh_ms = std::stoi(argv[++i]);
                else if (arg == "--remote" && i + 1 < argc) remote_spec = argv[++i];
                else if (arg == "--ssh-config" && i + 1 < argc) ssh_cfg = argv[++i];
                else if (arg == "--identity" && i + 1 < argc) id_file = argv[++i];
                else if (arg == "--no-bootstrap") auto_boot = false;
                else if (arg == "--url" && i + 1 < argc) {
                    parse_url_host_port(argv[++i], tcfg.host, tcfg.port);
                } else {
                    throw std::runtime_error("Unknown argument for top: " + arg);
                }
            }
            if (!remote_spec.empty()) {
                phollama::RemoteTunnelRecord trec;
                std::string rerr;
                if (!phollama::ensure_cli_remote_tunnel(
                        remote_spec, ssh_cfg, id_file, auto_boot, 0, trec,
                        [](const std::string& l) { std::cerr << l << "\n"; }, rerr)) {
                    throw std::runtime_error(rerr);
                }
                tcfg.host = "127.0.0.1";
                tcfg.port = trec.local_port;
                if (tcfg.api_key.empty()) tcfg.api_key = trec.api_key;
            }
            return phollama::run_remote_tui(tcfg);
        }

        if (cmd == "chat") {
            phollama::RemoteChatConfig rcfg;
            phollama::ChatSessionOptions copts;
            copts.sampling.max_tokens = 2048;
            bool max_tokens_explicit = false;
            std::string remote_spec, ssh_cfg, id_file;
            bool auto_boot = true;
            ExplicitSamplingOptions explicit_sampling;
            for (int i = 2; i < argc; ++i) {
                if (try_parse_chat_sampling_opt(i, argc, argv, copts, max_tokens_explicit, &explicit_sampling)) continue;
                std::string arg = argv[i];
                if (arg == "--host" && i + 1 < argc) rcfg.host = argv[++i];
                else if (arg == "--port" && i + 1 < argc) rcfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
                else if (arg == "--socket" && i + 1 < argc) rcfg.socket_path = argv[++i];
                else if (arg == "--api-key" && i + 1 < argc) rcfg.api_key = argv[++i];
                else if (arg == "--model" && i + 1 < argc) rcfg.model = argv[++i];
                else if (arg == "--session" && i + 1 < argc) rcfg.session_id = argv[++i];
                else if (arg == "--resume") rcfg.resume_latest = true;
                else if (arg == "--remote" && i + 1 < argc) remote_spec = argv[++i];
                else if (arg == "--ssh-config" && i + 1 < argc) ssh_cfg = argv[++i];
                else if (arg == "--identity" && i + 1 < argc) id_file = argv[++i];
                else if (arg == "--no-bootstrap") auto_boot = false;
                else if (arg == "--url" && i + 1 < argc) {
                    parse_url_host_port(argv[++i], rcfg.host, rcfg.port);
                } else if (rcfg.model.empty() && arg[0] != '-') {
                    rcfg.model = arg;
                } else {
                    throw std::runtime_error("Unknown argument for chat: " + arg);
                }
            }
            if (!remote_spec.empty()) {
                phollama::RemoteTunnelRecord trec;
                std::string rerr;
                if (!phollama::ensure_cli_remote_tunnel(
                        remote_spec, ssh_cfg, id_file, auto_boot, 0, trec,
                        [](const std::string& l) { std::cerr << l << "\n"; }, rerr)) {
                    throw std::runtime_error(rerr);
                }
                rcfg.host = "127.0.0.1";
                rcfg.port = trec.local_port;
                rcfg.remote_label = trec.name;
                if (rcfg.api_key.empty()) rcfg.api_key = trec.api_key;
            }
            copts.sampling.omit_top_p = !explicit_sampling.top_p;
            copts.sampling.omit_top_k = !explicit_sampling.top_k;
            copts.interactive_tty = (phollama::phollama_isatty(STDIN_FILENO) != 0 && phollama::phollama_isatty(STDOUT_FILENO) != 0);
            copts.use_color = (phollama::phollama_isatty(STDOUT_FILENO) != 0 && std::getenv("NO_COLOR") == nullptr);
            auto backend = phollama::make_remote_chat_backend(rcfg);
            return phollama::run_chat_repl(*backend, copts);
        }

        if (cmd == "init-toy") {
            std::string out_path = "photon-toy.phuf";
            phollama::DType quant = phollama::DType::F32;
            uint32_t seed = 42;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (arg == "--quant" && i + 1 < argc) quant = parse_dtype(argv[++i]);
                else if (arg == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::stoul(argv[++i]));
                else throw std::runtime_error("Unknown argument for init-toy: " + arg);
            }
            phollama::create_toy_phuf_model(out_path, quant, seed);
            std::cout << "Created runnable PHOTON PHUF model: " << out_path
                      << " (dtype=" << phollama::dtype_name(quant) << ")\n";
            return 0;
        }

        if (cmd == "convert") {
            std::string in_dir;
            std::string out_path;
            phollama::DType quant = phollama::DType::Q8_0;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--in" && i + 1 < argc) in_dir = argv[++i];
                else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
                else if (arg == "--quant" && i + 1 < argc) quant = parse_dtype(argv[++i]);
                else throw std::runtime_error("Unknown argument for convert: " + arg);
            }
            if (in_dir.empty() || out_path.empty()) {
                throw std::runtime_error("Usage: Phollama convert --in <safetensors_dir> --out <model.phuf> [--quant f32|f16|q8_0]");
            }
            phollama::convert_safetensors_dir_to_phuf(in_dir, out_path, quant);
            std::cout << "Converted SafeTensors directory '" << in_dir << "' -> '" << out_path
                      << "' (dtype=" << phollama::dtype_name(quant) << ")\n";
            return 0;
        }

        if (cmd == "pull") {
            std::string spec;
            phollama::PullOptions popts;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--models-dir" && i + 1 < argc) popts.models_dir = argv[++i];
                else if (arg == "--out" && i + 1 < argc) popts.output_path = argv[++i];
                else if (arg == "--token" && i + 1 < argc) popts.hf_token = argv[++i];
                else if (arg == "--no-resume") popts.allow_resume = false;
                else if (spec.empty() && arg[0] != '-') spec = arg;
                else throw std::runtime_error("Unknown argument for pull: " + arg);
            }
            if (spec.empty()) {
                throw std::runtime_error("Usage: Phollama pull <spec|alias> [--models-dir <dir>] [--out <path>]");
            }

            const std::string resolved_spec = phollama::resolve_model_alias(spec);
            if (resolved_spec != spec) {
                std::cerr << "Resolved alias '" << spec << "' -> " << resolved_spec << "\n";
                spec = resolved_spec;
            }

            const bool is_tty = (phollama::phollama_isatty(STDERR_FILENO) != 0);
            auto get_stderr_cols = []() -> size_t {
#ifndef _WIN32
                struct winsize ws{};
                if (::ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40) {
                    return static_cast<size_t>(ws.ws_col);
                }
#endif
                return 80;
            };
            auto truncate_label = [](const std::string& s, size_t max_len) -> std::string {
                if (s.size() <= max_len) return s;
                if (max_len <= 3) return s.substr(0, max_len);
                const size_t head = (max_len - 3) / 2;
                const size_t tail = (max_len - 3) - head;
                return s.substr(0, head) + "..." + s.substr(s.size() - tail);
            };

            uint64_t last_pct = 999;
            std::string active_file;
            uint64_t start_bytes = 0;
            auto t_file_start = std::chrono::steady_clock::now();
            auto t_last_draw = std::chrono::steady_clock::time_point{};
            bool tty_line_active = false;

            phollama::PullResult res;
            try {
                res = phollama::pull_model(spec, popts, [&](const phollama::PullProgress& p) {
                    if (!is_tty) {
                        if (p.status == "resolving") {
                            std::cerr << "Resolving " << p.filename << "...\n";
                        } else if (p.status == "downloading" && p.total_bytes > 0) {
                            uint64_t pct = (p.completed_bytes * 100ULL) / p.total_bytes;
                            if (pct != last_pct && (pct % 10 == 0 || pct == 100)) {
                                last_pct = pct;
                                std::cerr << "Downloading " << p.filename << ": " << pct << "% ("
                                          << phollama::format_bytes_human(p.completed_bytes) << " / "
                                          << phollama::format_bytes_human(p.total_bytes) << ")\n";
                            }
                        } else if (p.status == "verifying") {
                            std::cerr << "Verifying " << p.filename << "...\n";
                        }
                        return true;
                    }

                    const size_t max_cols = std::max<size_t>(20, get_stderr_cols() - 1);
                    auto write_tty_line = [&](std::string line) {
                        if (line.size() > max_cols) {
                            line.resize(max_cols);
                        }
                        std::cerr << "\r\x1b[2K" << line << std::flush;
                        tty_line_active = true;
                    };

                    if (p.status == "resolving") {
                        write_tty_line("Resolving " + truncate_label(p.filename, max_cols > 16 ? max_cols - 16 : 8) + "...");
                    } else if (p.status == "downloading" && p.total_bytes > 0) {
                        const auto now = std::chrono::steady_clock::now();
                        const bool file_changed = (p.filename != active_file);
                        if (file_changed) {
                            active_file = p.filename;
                            start_bytes = p.completed_bytes;
                            t_file_start = now;
                        }
                        const bool is_done = (p.completed_bytes >= p.total_bytes);
                        if (!file_changed && !is_done && t_last_draw.time_since_epoch().count() != 0 &&
                            std::chrono::duration_cast<std::chrono::milliseconds>(now - t_last_draw).count() < 80) {
                            return true;
                        }
                        t_last_draw = now;

                        const uint64_t clamped_done = std::min(p.completed_bytes, p.total_bytes);
                        const double ratio = static_cast<double>(clamped_done) / static_cast<double>(p.total_bytes);
                        const int pct = static_cast<int>(ratio * 100.0);
                        constexpr int kBarW = 20;
                        const int filled = std::clamp(static_cast<int>(ratio * kBarW), 0, kBarW);
                        std::string bar;
                        bar.reserve(kBarW + 2);
                        bar.push_back('[');
                        for (int b = 0; b < kBarW; ++b) {
                            if (b < filled) bar.push_back('=');
                            else if (b == filled && filled < kBarW) bar.push_back('>');
                            else bar.push_back(' ');
                        }
                        bar.push_back(']');

                        const double elapsed_s = std::chrono::duration<double>(now - t_file_start).count();
                        std::ostringstream stats;
                        stats << " " << std::setw(3) << pct << "% "
                              << phollama::format_bytes_human(clamped_done) << " / "
                              << phollama::format_bytes_human(p.total_bytes);
                        if (elapsed_s >= 0.3 && clamped_done > start_bytes) {
                            const double bps = static_cast<double>(clamped_done - start_bytes) / elapsed_s;
                            const double mib_s = bps / (1024.0 * 1024.0);
                            stats << " " << std::fixed << std::setprecision(1) << mib_s << " MiB/s";
                            if (!is_done && bps > 1.0) {
                                const uint64_t eta_s = static_cast<uint64_t>(
                                    static_cast<double>(p.total_bytes - clamped_done) / bps);
                                stats << " ETA " << eta_s << "s";
                            }
                        }
                        const std::string suffix = " " + bar + stats.str();
                        const size_t name_budget = (max_cols > suffix.size() + 4) ? (max_cols - suffix.size()) : 0;
                        if (name_budget >= 8) {
                            write_tty_line(truncate_label(p.filename, name_budget) + suffix);
                        } else {
                            write_tty_line(bar + stats.str());
                        }
                    } else if (p.status == "verifying") {
                        write_tty_line("Verifying " + truncate_label(p.filename, max_cols > 16 ? max_cols - 16 : 8) + "...");
                    }
                    return true;
                });
            } catch (...) {
                if (tty_line_active) {
                    std::cerr << "\n" << std::flush;
                }
                throw;
            }
            if (tty_line_active) {
                std::cerr << "\r\x1b[2K" << std::flush;
            }

            std::cout << "Pulled " << res.filename << " (" << phollama::format_bytes_human(res.total_bytes)
                      << ") -> " << res.saved_path << "\n";
            return 0;
        }

        if (cmd == "inspect") {
            if (argc < 3) throw std::runtime_error("Usage: Phollama inspect <model>");
            phollama::EngineLoadOptions lopts;
            phollama::ExplicitEngineOptions explicit_opts;
            lopts.n_parallel = 1;
            FusionCliOptions fopts;
            std::vector<std::string> model_paths;
            for (int i = 2; i < argc; ++i) {
                if (try_parse_engine_opt(i, argc, argv, lopts, &explicit_opts)) continue;
                if (try_parse_fusion_opt(i, argc, argv, fopts)) continue;
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_paths.push_back(argv[++i]);
                else if (arg[0] != '-') model_paths.push_back(arg);
                else throw std::runtime_error("Unknown argument for inspect: " + arg);
            }
            if (model_paths.empty()) throw std::runtime_error("Usage: Phollama inspect <model>");
            if (!fopts.active) {
                apply_cli_smart_tuning(model_paths.front(), lopts, explicit_opts);
            }
            std::shared_ptr<phollama::InferenceEngine> eng;
            if (fopts.active) {
                fopts.cfg.models = model_paths;
                eng = phollama::create_standalone_fusion_engine(fopts.cfg, lopts);
            } else {
                eng.reset(phollama::load_engine(model_paths.front(), lopts).release());
            }
            std::cout << eng->inspect_report();
            return 0;
        }

        if (cmd == "models") {
            if (argc >= 3 && std::string(argv[2]) == "dir") {
                if (argc == 3) {
                    std::cout << phollama::default_models_dir() << "\n";
                    return 0;
                }
                if (argc == 4) {
                    std::filesystem::path dp(argv[3]);
                    std::error_code ec;
                    std::filesystem::create_directories(dp, ec);
                    if (ec) {
                        throw std::runtime_error("Failed to create models directory '" + std::string(argv[3]) + "': " + ec.message());
                    }
                    std::filesystem::path canon = std::filesystem::weakly_canonical(dp, ec);
                    phollama::AppStorageConfig sc = phollama::load_app_storage_config();
                    sc.models_dir = (!ec && !canon.empty()) ? canon.string() : std::string(argv[3]);
                    std::string serr;
                    if (!phollama::save_app_storage_config(sc, &serr)) throw std::runtime_error(serr);
                    std::cout << "Updated default models directory: " << sc.models_dir << "\n";
                    return 0;
                }
                throw std::runtime_error("Usage: Phollama models dir [<new_dir>]");
            }
            if (argc >= 3 && std::string(argv[2]) == "move") {
                phollama::MoveModelsOptions mopts;
                mopts.src_dir = phollama::default_models_dir();
                for (int i = 3; i < argc; ++i) {
                    std::string arg = argv[i];
                    if (arg == "--all") mopts.move_all = true;
                    else if (arg == "--to" && i + 1 < argc) mopts.dst_dir = argv[++i];
                    else if (arg == "--from" && i + 1 < argc) mopts.src_dir = argv[++i];
                    else if (arg == "--set-default") mopts.set_default_dir = true;
                    else if (arg == "--overwrite") mopts.overwrite = true;
                    else if (arg[0] != '-' && mopts.model_target.empty()) mopts.model_target = arg;
                    else throw std::runtime_error("Unknown argument for models move: " + arg);
                }
                if (mopts.dst_dir.empty() || (!mopts.move_all && mopts.model_target.empty())) {
                    throw std::runtime_error("Usage: Phollama models move <model|--all> --to <dst_dir> [--from <src_dir>] [--set-default] [--overwrite]");
                }
                const auto mr = phollama::move_models(mopts, [](const phollama::MoveModelsProgress& p) {
                    if (p.status == "moving" && p.total_bytes > 0) {
                        const double pct = std::min(100.0, 100.0 * static_cast<double>(p.completed_bytes) / static_cast<double>(p.total_bytes));
                        std::cerr << "\rMoving " << p.model_name << " (" << static_cast<int>(pct) << "%)..." << std::flush;
                    } else if (p.status == "verifying") {
                        std::cerr << "\rVerifying " << p.model_name << "...      " << std::flush;
                    } else if (p.status == "done") {
                        std::cerr << "\rMove complete.                    \n";
                    }
                    return true;
                });
                if (!mr.ok) throw std::runtime_error(mr.error);
                std::cout << "Moved " << mr.moved.size() << " model(s) ("
                          << phollama::format_bytes_human(mr.total_bytes) << ") -> " << mopts.dst_dir << "\n";
                for (const auto& e : mr.moved) {
                    std::cout << "  " << e.name << " (" << (e.cross_device ? "copied+verified" : "renamed") << ")\n";
                }
                return 0;
            }
            std::string dir_path = phollama::default_models_dir();
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--models-dir" && i + 1 < argc) dir_path = argv[++i];
                else if (arg[0] != '-') dir_path = arg;
                else throw std::runtime_error("Unknown argument for models: " + arg);
            }
            phollama::ModelRegistry reg;
            reg.scan_directory(dir_path, true);
            auto models = reg.list_models();
            if (models.empty()) {
                std::cout << "No PHUF, GGUF, SafeTensors, or Ollama models found in '" << dir_path << "'.\n";
                return 0;
            }
            size_t id_col_w = 28;
            for (const auto& m : models) {
                id_col_w = std::max<size_t>(id_col_w, m.id.size() + 2);
            }
            std::cout << std::left
                      << std::setw(static_cast<int>(id_col_w)) << "MODEL ID"
                      << std::setw(14) << "ARCH"
                      << std::setw(14) << "FORMAT"
                      << std::setw(12) << "QUANT"
                      << std::setw(10) << "CTX"
                      << std::setw(12) << "SIZE"
                      << "PATH\n";
            for (const auto& m : models) {
                std::cout << std::left
                          << std::setw(static_cast<int>(id_col_w)) << m.id
                          << std::setw(14) << m.meta.architecture
                          << std::setw(14) << m.meta.format
                          << std::setw(12) << m.meta.quantization
                          << std::setw(10) << m.meta.max_context_tokens
                          << std::setw(12) << phollama::format_bytes_human(m.meta.weight_bytes)
                          << m.path << "\n";
            }
            return 0;
        }

        if (cmd == "count-tokens") {
            std::string model_path;
            phollama::EngineLoadOptions lopts;
            lopts.n_gpu_layers = 0;
            lopts.n_parallel = 1;
            for (int i = 2; i < argc; ++i) {
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                else if (arg == "-q") continue;
                else if (model_path.empty() && arg[0] != '-') model_path = arg;
                else throw std::runtime_error("Unknown argument for count-tokens: " + arg);
            }
            if (model_path.empty()) throw std::runtime_error("Usage: Phollama count-tokens --model <model> [-q]");
            auto eng = phollama::load_engine(model_path, lopts);
            std::ostringstream oss;
            oss << std::cin.rdbuf();
            auto ids = eng->tokenize(oss.str(), false);
            std::cout << ids.size() << "\n";
            return 0;
        }

        if (cmd == "serve") {
            std::vector<std::string> model_paths;
            std::string models_dir;
            phollama::ServerConfig scfg;
            phollama::EngineLoadOptions lopts;
            phollama::ExplicitEngineOptions explicit_opts;
            FusionCliOptions fopts;
            size_t max_loaded = 2;
            bool enable_tui = false;
            bool host_explicit = false;
            std::string access_mode = "local";
            bool generated_lan_key = false;
            bool explicit_local_tools = false;
            bool disable_local_tools = false;
            bool disable_shell_tool = false;
            bool dry_run_plan = false;
            bool plan_json = false;
            bool daemon_mode = false;
            std::string daemon_log_file;
            std::string profile_name;
            std::string save_profile_name;

            for (int i = 2; i < argc; ++i) {
                if (try_parse_engine_opt(i, argc, argv, lopts, &explicit_opts)) continue;
                if (try_parse_fusion_opt(i, argc, argv, fopts)) continue;
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_paths.push_back(argv[++i]);
                else if (arg == "--plan") dry_run_plan = true;
                else if (arg == "--json") plan_json = true;
                else if (arg == "--daemon") daemon_mode = true;
                else if (arg == "--daemon-child") {
                    scfg.is_daemon_process = true;
                    enable_tui = false;
                }
                else if (arg == "--log-file" && i + 1 < argc) daemon_log_file = argv[++i];
                else if (arg == "--profile" && i + 1 < argc) {
                    profile_name = argv[++i];
                    phollama::ModelProfile prof;
                    std::string perr;
                    if (!phollama::load_model_profile(profile_name, prof, perr)) throw std::runtime_error(perr);
                    lopts = prof.engine_opts;
                    if (model_paths.empty() && !prof.model.empty()) model_paths.push_back(prof.model);
                }
                else if (arg == "--save-profile" && i + 1 < argc) save_profile_name = argv[++i];
                else if (arg == "--image-gen-bin" && i + 1 < argc) scfg.image_gen.bin_path = argv[++i];
                else if (arg == "--image-gen-model" && i + 1 < argc) scfg.image_gen.model_path = argv[++i];
                else if (arg == "--image-gen-dir" && i + 1 < argc) scfg.image_gen.output_dir = argv[++i];
                else if (arg == "--image-gen-steps" && i + 1 < argc) scfg.image_gen.default_steps = static_cast<uint32_t>(std::stoul(argv[++i]));
                else if (arg == "--image-gen-cfg" && i + 1 < argc) scfg.image_gen.default_cfg = std::stof(argv[++i]);
                else if (arg == "--sessions-dir" && i + 1 < argc) scfg.sessions_dir = argv[++i];
                else if (arg == "--auto-compact") scfg.auto_compact = true;
                else if (arg == "--compact-threshold" && i + 1 < argc) scfg.compact_threshold = std::clamp(std::stof(argv[++i]), 0.5f, 0.98f);
                else if (arg == "--compact-reasoning-effort" && i + 1 < argc) scfg.compaction_reasoning_effort = argv[++i];
                else if (arg == "--skills-dir" && i + 1 < argc) scfg.skills_dir = argv[++i];
                else if (arg == "--no-skills") scfg.enable_skills = false;
                else if (arg == "--auto-skills") scfg.auto_skills = true;
                else if (arg == "--safety-gate" && i + 1 < argc) scfg.safety_gate_path = argv[++i];
                else if (arg == "--safety-gate-timeout-ms" && i + 1 < argc) scfg.safety_gate_timeout_ms = static_cast<uint32_t>(std::stoul(argv[++i]));
                else if (arg == "--models-dir" && i + 1 < argc) {
                    models_dir = argv[++i];
                    scfg.models_dir = models_dir;
                }
                else if (arg == "--host" && i + 1 < argc) {
                    scfg.host = argv[++i];
                    host_explicit = true;
                }
                else if (arg == "--port" && i + 1 < argc) scfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
                else if (arg == "--access" && i + 1 < argc) {
                    access_mode = argv[++i];
                    if (access_mode != "local" && access_mode != "lan") {
                        throw std::runtime_error("Invalid --access value '" + access_mode + "' (expected local or lan)");
                    }
                }
                else if (arg == "--cors-origin" && i + 1 < argc) scfg.cors_origin = argv[++i];
                else if (arg == "--no-ui") scfg.enable_webui = false;
                else if (arg == "--desktop") {
                    scfg.desktop_mode = true;
                    scfg.enable_webui = true;
                }
                else if (arg == "--socket" && i + 1 < argc) scfg.unix_socket_path = argv[++i];
                else if (arg == "--stdio") {
                    scfg.stdio_mode = true;
                    phollama::set_disk_cache_prompts_suspended(true);
                }
                else if (arg == "--tui") enable_tui = true;
                else if (arg == "--ollama-compat") scfg.ollama_compat = true;
                else if (arg == "--mode" && i + 1 < argc) scfg.default_mode = parse_mode(argv[++i]);
                else if (arg == "--max-loaded-models" && i + 1 < argc) max_loaded = std::max<size_t>(1, std::stoull(argv[++i]));
                else if (arg == "--reasoning-budget" && i + 1 < argc) scfg.default_reasoning_budget = std::stoi(argv[++i]);
                else if (arg == "--answer-room") scfg.default_answer_room = true;
                else if (arg == "--no-answer-room") {
                    scfg.default_answer_room = false;
                    scfg.default_answer_room_tokens = 0;
                }
                else if (arg == "--answer-room-tokens" && i + 1 < argc) {
                    uint32_t n = static_cast<uint32_t>(std::stoul(argv[++i]));
                    scfg.default_answer_room = (n > 0);
                    scfg.default_answer_room_tokens = n;
                }
                else if (arg == "--api-key" && i + 1 < argc) scfg.api_key = argv[++i];
                else if (arg == "--no-claude-fallback") scfg.anthropic_model_fallback = false;
                else if (arg == "--no-web-tools") scfg.enable_web_tools = false;
                else if (arg == "--web-search-url" && i + 1 < argc) scfg.web_search_url = argv[++i];
                else if (arg == "--enable-local-tools") {
                    explicit_local_tools = true;
                }
                else if (arg == "--no-local-tools") {
                    disable_local_tools = true;
                }
                else if (arg == "--enable-computer-use") {
                    scfg.enable_computer_use = true;
                }
                else if (arg == "--no-computer-use") {
                    scfg.enable_computer_use = false;
                }
                else if (arg == "--tools-workdir" && i + 1 < argc) {
                    scfg.tools_workdir = argv[++i];
                    explicit_local_tools = true;
                }
                else if (arg == "--tools-root" && i + 1 < argc) {
                    scfg.tools_workdir = argv[++i];
                    explicit_local_tools = true;
                }
                else if (arg == "--no-entity-grounding") scfg.enable_entity_grounding = false;
                else if (arg == "--no-spec-tools") scfg.enable_speculative_tools = false;
                else if (arg == "--idle-grace-ms" && i + 1 < argc) {
                    scfg.idle_grace_ms = static_cast<uint32_t>(std::max<unsigned long>(50ul, std::stoul(argv[++i])));
                }
                else if (arg == "--verify-code") scfg.enable_code_verifier = true;
                else if (arg == "--max-code-rewinds" && i + 1 < argc) {
                    scfg.max_code_rewinds = static_cast<uint32_t>(std::stoul(argv[++i]));
                }
                else if (arg == "--code-verifier-cmd" && i + 1 < argc) {
                    scfg.code_verifier_cmd = argv[++i];
                    scfg.enable_code_verifier = true;
                }
                else if (arg == "--lsp-cmd" && i + 1 < argc) {
                    scfg.lsp_cmd = argv[++i];
                    scfg.enable_code_verifier = true;
                }
                else if (arg == "--soft-thinking") scfg.default_soft_thinking = true;
                else if (arg == "--soft-thinking-topk" && i + 1 < argc) {
                    scfg.soft_thinking_max_topk = static_cast<uint32_t>(std::clamp(std::stoi(argv[++i]), 1, 64));
                }
                else if (arg == "--soft-thinking-entropy" && i + 1 < argc) {
                    scfg.soft_thinking_entropy_threshold = std::max(0.0f, std::stof(argv[++i]));
                }
                else if (arg == "--no-shell-tool") disable_shell_tool = true;
                else if (arg == "--enable-mcp-stdio") scfg.enable_mcp_stdio = true;
                else if (arg == "--no-mcp") scfg.enable_mcp = false;
                else if (arg == "--mcp-config" && i + 1 < argc) {
                    scfg.mcp_config_path = argv[++i];
                    scfg.enable_mcp_stdio = true;
                }
                else if (arg == "--tool-timeout-ms" && i + 1 < argc) {
                    scfg.tool_timeout_ms = std::max<uint32_t>(1000, static_cast<uint32_t>(std::stoul(argv[++i])));
                }
                else if (arg[0] != '-') model_paths.push_back(arg);
                else throw std::runtime_error("Unknown argument for serve: " + arg);
            }
            if (access_mode == "lan") {
                if (!host_explicit) scfg.host = "0.0.0.0";
                if (scfg.api_key.empty()) {
                    scfg.api_key = phollama::generate_api_key();
                    generated_lan_key = true;
                }
            } else if (!phollama::is_loopback_host(scfg.host) && scfg.api_key.empty() && scfg.unix_socket_path.empty() && !scfg.stdio_mode) {
                std::cerr << "Warning: binding to non-loopback host '" << scfg.host
                          << "' without --api-key. Consider using '--access lan' for automatic API key protection.\n";
            }
            const bool is_local_only = !scfg.unix_socket_path.empty() || scfg.stdio_mode ||
                                       (access_mode != "lan" && phollama::is_loopback_host(scfg.host));
            if (disable_local_tools) {
                scfg.enable_local_tools = false;
                scfg.enable_shell_tool = false;
                scfg.enable_mcp_stdio = false;
            } else if (explicit_local_tools || is_local_only) {
                scfg.enable_local_tools = true;
                scfg.enable_shell_tool = true;
                scfg.enable_mcp_stdio = true;
            }
            if (disable_shell_tool) {
                scfg.enable_shell_tool = false;
            }
            if (scfg.enable_local_tools && scfg.tools_workdir.empty()) {
                scfg.tools_workdir = std::filesystem::current_path().string();
            }
            // Propagate engine-level F5 KVzip flags parsed by try_parse_engine_opt into ServerConfig.
            scfg.enable_idle_daemon = lopts.enable_kvzip_daemon;
            scfg.kvzip_retain_ratio = lopts.kvzip_retain_ratio;
            scfg.kvzip_min_tokens = lopts.kvzip_min_tokens;
            if (model_paths.empty() && models_dir.empty()) {
                models_dir = phollama::default_models_dir();
                scfg.models_dir = models_dir;
            }
            if (scfg.safety_gate_path.empty()) {
                if (const char* eg = std::getenv("PHOLLAMA_SAFETY_GATE")) {
                    if (*eg != '\0') scfg.safety_gate_path = eg;
                }
            }
            if (!save_profile_name.empty()) {
                phollama::ModelProfile prof;
                prof.name = save_profile_name;
                prof.model = model_paths.empty() ? "" : model_paths.front();
                prof.tier = lopts.tier;
                prof.provider = lopts.provider;
                prof.engine_opts = lopts;
                std::string spath, serr;
                if (!phollama::save_model_profile(prof, spath, serr)) throw std::runtime_error(serr);
                std::cerr << "Saved profile '" << prof.name << "' -> " << spath << "\n";
            }
            if (dry_run_plan) {
                auto hw = phollama::detect_hardware(models_dir);
                std::string target = model_paths.empty() ? "" : model_paths.front();
                auto plan = phollama::compute_launch_plan(target, lopts, hw);
                std::cout << (plan_json ? (phollama::launch_plan_to_json(plan).dump() + "\n")
                                        : phollama::format_launch_plan_text(plan));
                return 0;
            }
            if (daemon_mode) {
                std::string log_path = daemon_log_file;
                if (log_path.empty()) {
#if defined(_WIN32)
                    const char* home = std::getenv("USERPROFILE");
#else
                    const char* home = std::getenv("HOME");
#endif
                    std::filesystem::path ldir = (home && *home)
                        ? (std::filesystem::path(home) / ".phollama" / "logs")
                        : std::filesystem::temp_directory_path();
                    std::error_code ec;
                    std::filesystem::create_directories(ldir, ec);
                    log_path = (ldir / "daemon.log").string();
                }
                phollama::DaemonState st;
                st.pid = 0;
                st.host = scfg.host;
                st.port = scfg.port;
                st.unix_socket = scfg.unix_socket_path;
                st.model = model_paths.empty() ? "" : model_paths.front();
                st.log_file = log_path;
                st.api_key = scfg.api_key;
                st.started_at_epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                std::string derr;
                if (!phollama::write_daemon_state(st, derr)) throw std::runtime_error(derr);

                int64_t child_pid = 0;
                std::string serr;
#if defined(_WIN32)
                if (!phollama::spawn_windows_detached_daemon(argc, argv, log_path, child_pid, serr)) {
                    throw std::runtime_error(serr);
                }
#else
                if (!phollama::spawn_posix_detached_daemon(argc, argv, log_path, child_pid, serr)) {
                    throw std::runtime_error(serr);
                }
#endif
                phollama::DaemonState cur;
                if (phollama::read_daemon_state(cur) && cur.pid == child_pid && cur.port > 0) {
                    st = cur;
                } else {
                    st.pid = child_pid;
                    if (!phollama::write_daemon_state(st, derr)) throw std::runtime_error(derr);
                }
                const bool ready = phollama::wait_for_daemon_ready(st, 60000);
                phollama::DaemonState final_st = st;
                (void)phollama::read_daemon_state(final_st);
                std::cout << "Phollama daemon started (PID " << child_pid << ", port " << final_st.port
                          << ", ready=" << (ready ? "yes" : "pending") << ", log=" << log_path << ")\n";
                return ready ? 0 : 1;
            }

            if (scfg.desktop_mode) {
                const phollama::AppStorageConfig sc = phollama::load_app_storage_config();
                if (!explicit_opts.context_size) lopts.context_size = sc.context_size;
                if (!explicit_opts.kv_virtual_mode) lopts.kv_virtual_mode = sc.kv_virtual_mode;
                if (!explicit_opts.kv_virtual_quant) lopts.kv_virtual_quant = sc.kv_virtual_quant;
                if (!explicit_opts.kv_virtual_hot_tokens) lopts.kv_virtual_hot_tokens = sc.kv_virtual_hot_tokens;
                if (!explicit_opts.kv_virtual_max_mib) lopts.kv_virtual_max_mib = sc.kv_virtual_max_mib;
                if (!explicit_opts.kv_virtual_dir) lopts.kv_virtual_dir = sc.kv_virtual_dir;
                if (!explicit_opts.moe_cache_bias) lopts.moe_cache_bias = sc.moe_cache_bias;
                if (!explicit_opts.n_parallel && sc.n_parallel > 0u) {
                    lopts.n_parallel = sc.n_parallel;
                    lopts.n_parallel_explicit = true;
                    explicit_opts.n_parallel = true;
                }
            }
            (void)phollama::NvmeKvStore::cleanup_orphaned_files(phollama::default_user_cache_root() + "/vkv");
            if (!lopts.kv_virtual_dir.empty()) {
                (void)phollama::NvmeKvStore::cleanup_orphaned_files(lopts.kv_virtual_dir);
            }

            bool cli_smart_tuned = false;
            if (model_paths.size() == 1 && models_dir.empty() && !fopts.active) {
                apply_cli_smart_tuning(model_paths[0], lopts, explicit_opts);
                cli_smart_tuned = true;
            } else if (model_paths.size() >= 2 || !models_dir.empty() || fopts.active) {
                if (!explicit_opts.n_parallel) {
                    lopts.n_parallel = 1u;
                }
                if (fopts.active && !explicit_opts.context_size) {
                    lopts.context_size = 4096u;
                }
            }

            phollama::ModelRegistry registry(lopts, max_loaded);
            std::vector<std::string> registered_ids;
            const bool fusion_preload_stage1 =
                fopts.active &&
                (fopts.cfg.mode == phollama::FusionMode::ThinkRelay ||
                 fopts.cfg.mode == phollama::FusionMode::MoA);
            for (size_t i = 0; i < model_paths.size(); ++i) {
                const bool preload =
                    (!fopts.active && model_paths.size() == 1 && models_dir.empty()) ||
                    (fusion_preload_stage1 && i == 0 && max_loaded >= 1);
                registered_ids.push_back(registry.register_model(model_paths[i], "", preload, cli_smart_tuned && preload));
            }
            if (!models_dir.empty()) {
                std::error_code ec;
                if (!std::filesystem::exists(models_dir, ec)) {
                    std::filesystem::create_directories(models_dir, ec);
                    if (ec) {
                        throw std::runtime_error("Failed to create models directory '" + models_dir + "': " + ec.message());
                    }
                }
                registry.scan_directory(models_dir, true);
            }
            if (fopts.active) {
                if (fopts.cfg.models.empty()) fopts.cfg.models = registered_ids;
                auto fused_eng = phollama::create_registry_fusion_engine(registry, fopts.cfg, lopts);
                std::string fid = registry.register_external_engine(fused_eng, fopts.cfg.alias, /*make_default=*/true);
                std::cerr << "Registered fused model '" << fid << "' (mode="
                          << phollama::fusion_mode_name(fopts.cfg.mode) << ")\n";
            }
            if (registry.model_count() == 0 && model_paths.empty()) {
                const char* ollama_env = std::getenv("OLLAMA_MODELS");
#ifdef _WIN32
                const char* home = std::getenv("USERPROFILE");
#else
                const char* home = std::getenv("HOME");
#endif
                std::string ollama_dir = (ollama_env && *ollama_env)
                                             ? std::string(ollama_env)
                                             : ((home && *home) ? (std::string(home) + "/.ollama/models") : "");
                std::error_code ec;
                if (!ollama_dir.empty() && std::filesystem::is_directory(ollama_dir, ec)) {
                    registry.scan_directory(ollama_dir, true);
                }
            }
            if (registry.model_count() == 0 && !model_paths.empty()) {
                throw std::runtime_error("No valid PHUF, GGUF, SafeTensors, or Ollama models registered");
            }
            if (registry.model_count() == 0 && !scfg.stdio_mode) {
                std::cerr << "Note: 0 local models found in '" << models_dir
                          << "'. Pull one via `Phollama pull qwen4:35b-a3b` or POST /v1/models/pull.\n";
            }

            if (enable_tui && scfg.stdio_mode) {
                throw std::runtime_error("--tui cannot be combined with --stdio");
            }

            if (enable_tui && (!phollama::phollama_isatty(STDIN_FILENO) || !phollama::phollama_isatty(STDOUT_FILENO))) {
                std::cerr << "Warning: --tui ignored because stdin/stdout is not an interactive TTY.\n";
                enable_tui = false;
            }

            phollama::HttpServer server(registry, scfg);
            ActiveServerGuard server_guard(&server);

            if (enable_tui) {
                server.bind_listener();
                std::thread srv_thread([&server]() { server.run(); });
                int rc = phollama::run_server_tui(server);
                server.stop();
                if (srv_thread.joinable()) srv_thread.join();
                return rc;
            }

            if (!scfg.stdio_mode) {
                server.bind_listener();
                if (scfg.is_daemon_process) {
                    phollama::DaemonState dst;
                    (void)phollama::read_daemon_state(dst);
#if defined(_WIN32)
                    dst.pid = static_cast<int64_t>(GetCurrentProcessId());
#else
                    dst.pid = static_cast<int64_t>(::getpid());
#endif
                    dst.host = scfg.host;
                    dst.port = server.bound_port();
                    dst.unix_socket = scfg.unix_socket_path;
                    if (dst.model.empty() && !model_paths.empty()) dst.model = model_paths.front();
                    if (dst.log_file.empty()) dst.log_file = daemon_log_file;
                    dst.api_key = scfg.api_key;
                    if (dst.started_at_epoch_ms <= 0) {
                        dst.started_at_epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
                    }
                    std::string derr;
                    (void)phollama::write_daemon_state(dst, derr);
                }
                std::string def_id = registry.default_model_id();
                std::string endpoint_desc = !scfg.unix_socket_path.empty()
                                                ? ("unix:" + scfg.unix_socket_path)
                                                : ("http://" + scfg.host + ":" + std::to_string(server.bound_port()));
                auto snap = server.telemetry_snapshot();
                const uint32_t shown_parallel =
                    (snap.models_loaded > 0 && snap.engine.n_slots > 0) ? snap.engine.n_slots : lopts.n_parallel;
                std::string gpu_info;
                if (snap.models_loaded > 0 && !snap.engine.is_photon) {
                    if (snap.engine.n_gpu_layers <= 0) {
                        gpu_info = ", gpu_layers=0 (CPU)";
                    } else if (snap.engine.n_gpu_layers >= 999) {
                        gpu_info = ", gpu_layers=all";
                    } else {
                        gpu_info = ", gpu_layers=" + std::to_string(snap.engine.n_gpu_layers);
                    }
                }
                std::cerr << "Phollama serving " << registry.model_count() << " model(s) (default='" << def_id
                          << "', parallel=" << shown_parallel
                          << ", kv=" << lopts.cache_type_k << "/" << lopts.cache_type_v
                          << gpu_info
                          << ") on " << endpoint_desc << " [backends: ";
                auto backends = phollama::supported_backends();
                for (size_t i = 0; i < backends.size(); ++i) {
                    if (i > 0) std::cerr << ", ";
                    std::cerr << backends[i];
                }
                std::cerr << "]" << std::endl;
                if (scfg.unix_socket_path.empty()) {
                    if (scfg.enable_webui) {
                        std::cerr << "  Web UI     : " << endpoint_desc << "/\n";
                    }
                    std::cerr << "  Metrics    : " << endpoint_desc << "/metrics\n";
                    std::cerr << "  Connect    : Phollama connect --url " << endpoint_desc << "\n";
                    std::cerr << "  Tools      : web=" << (scfg.enable_web_tools ? "on" : "off")
                              << ", local=" << (scfg.enable_local_tools ? ("on (" + scfg.tools_workdir + ", shell=" + (scfg.enable_shell_tool ? "on" : "off") + ")") : "off (use --enable-local-tools)")
                              << ", computer_use=" << (scfg.enable_computer_use ? "on" : "off")
                              << ", mcp=" << (scfg.enable_mcp ? (scfg.enable_mcp_stdio ? "http+stdio" : "http") : "off")
                              << "\n";
                }
                if (generated_lan_key) {
                    std::cerr << "  LAN API Key: " << scfg.api_key
                              << " (auto-generated for --access lan; send via Authorization: Bearer <key>)\n";
                }
            }
            server.run();
            return 0;
        }

        if (cmd == "run") {
            std::vector<std::string> model_paths;
            std::vector<std::string> image_paths;
            std::string prompt = "Hello Phollama!";
            bool has_prompt = false;
            bool chat_mode = false;
            bool force_interactive = false;
            bool max_tokens_explicit = false;
            phollama::ChatSessionOptions copts;
            copts.sampling.max_tokens = 64;
            ExplicitSamplingOptions explicit_sampling;
            phollama::EngineLoadOptions lopts;
            phollama::ExplicitEngineOptions explicit_opts;
            FusionCliOptions fopts;
            lopts.n_parallel = 1;

            for (int i = 2; i < argc; ++i) {
                if (try_parse_engine_opt(i, argc, argv, lopts, &explicit_opts)) continue;
                if (try_parse_fusion_opt(i, argc, argv, fopts)) continue;
                if (try_parse_chat_sampling_opt(i, argc, argv, copts, max_tokens_explicit, &explicit_sampling)) continue;
                std::string arg = argv[i];
                if ((arg == "-p" || arg == "--prompt") && i + 1 < argc) {
                    prompt = argv[++i];
                    has_prompt = true;
                } else if (arg == "--image" && i + 1 < argc) {
                    image_paths.push_back(argv[++i]);
                } else if (arg == "--model" && i + 1 < argc) {
                    model_paths.push_back(argv[++i]);
                } else if (arg == "--chat") chat_mode = true;
                else if (arg == "--interactive") force_interactive = true;
                else if ((arg == "--tools-root" || arg == "--tools-workdir") && i + 1 < argc) {
                    copts.sampling.tools_root = argv[++i];
                } else if (arg == "--no-entity-grounding") {
                    copts.sampling.enable_entity_grounding = false;
                } else if (arg == "--soft-thinking") {
                    copts.sampling.enable_soft_thinking = true;
                } else if (arg == "--soft-thinking-topk" && i + 1 < argc) {
                    copts.sampling.soft_thinking_max_topk = static_cast<uint32_t>(std::clamp(std::stoi(argv[++i]), 1, 64));
                } else if (arg == "--soft-thinking-entropy" && i + 1 < argc) {
                    copts.sampling.soft_thinking_entropy_threshold = std::max(0.0f, std::stof(argv[++i]));
                }
                else if (arg[0] != '-') model_paths.push_back(arg);
                else throw std::runtime_error("Unknown argument for run: " + arg);
            }
            if (model_paths.empty()) throw std::runtime_error("Usage: Phollama run <model> [-p <prompt>]");

            std::shared_ptr<phollama::InferenceEngine> eng;
            if (fopts.active) {
                fopts.cfg.models = model_paths;
                eng = phollama::create_standalone_fusion_engine(fopts.cfg, lopts);
            } else {
                apply_cli_smart_tuning(model_paths.front(), lopts, explicit_opts);
                eng.reset(phollama::load_engine(model_paths.front(), lopts).release());
            }
            {
                const auto& ds = eng->metadata().default_sampling;
                if (!explicit_sampling.temperature && ds.has_temperature) copts.sampling.temperature = ds.temperature;
                if (!explicit_sampling.top_p && ds.has_top_p) copts.sampling.top_p = ds.top_p;
                if (!explicit_sampling.top_k && ds.has_top_k) copts.sampling.top_k = ds.top_k;
                if (!explicit_sampling.min_p && ds.has_min_p) copts.sampling.min_p = ds.min_p;
                if (!explicit_sampling.repeat_penalty && ds.has_repeat_penalty) copts.sampling.repeat_penalty = ds.repeat_penalty;
                if (!explicit_sampling.presence_penalty && ds.has_presence_penalty) copts.sampling.presence_penalty = ds.presence_penalty;
                if (!explicit_sampling.frequency_penalty && ds.has_frequency_penalty) copts.sampling.frequency_penalty = ds.frequency_penalty;
            }
            const bool stdin_is_tty = (phollama::phollama_isatty(STDIN_FILENO) != 0);
            const bool stdout_is_tty = (phollama::phollama_isatty(STDOUT_FILENO) != 0);
            if (force_interactive || (!has_prompt && stdin_is_tty)) {
                if (!max_tokens_explicit) {
                    copts.sampling.max_tokens = 2048;
                }
                copts.interactive_tty = (stdin_is_tty && stdout_is_tty);
                copts.use_color = (stdout_is_tty && std::getenv("NO_COLOR") == nullptr);
                auto backend = phollama::make_local_chat_backend(*eng);
                return phollama::run_chat_repl(*backend, copts);
            }

            if (!has_prompt && !stdin_is_tty) {
                std::ostringstream stdin_oss;
                stdin_oss << std::cin.rdbuf();
                std::string piped = stdin_oss.str();
                while (!piped.empty() && (piped.back() == '\n' || piped.back() == '\r')) {
                    piped.pop_back();
                }
                if (!piped.empty()) {
                    prompt = std::move(piped);
                }
            }

            phollama::SamplingParams sp = copts.sampling;
            const std::string& system_prompt = copts.system_prompt;
            phollama::GenerationResult res;
            if (!image_paths.empty()) {
                std::vector<phollama::MediaAttachment> media;
                media.reserve(image_paths.size());
                for (const auto& ip : image_paths) {
                    std::ifstream imf(ip, std::ios::binary);
                    if (!imf) {
                        throw std::runtime_error("Failed to open image file: " + ip);
                    }
                    phollama::MediaAttachment ma;
                    ma.bytes.assign((std::istreambuf_iterator<char>(imf)), std::istreambuf_iterator<char>());
                    if (ma.bytes.empty()) {
                        throw std::runtime_error("Image file is empty: " + ip);
                    }
                    media.push_back(std::move(ma));
                }
                std::string user_text = prompt;
                size_t marker_count = 0;
                size_t mpos = 0;
                const std::string marker = "<__media__>";
                while ((mpos = user_text.find(marker, mpos)) != std::string::npos) {
                    ++marker_count;
                    mpos += marker.size();
                }
                if (marker_count < media.size()) {
                    std::string prefix;
                    for (size_t k = marker_count; k < media.size(); ++k) {
                        prefix += marker + "\n";
                    }
                    user_text = prefix + user_text;
                }
                std::string formatted = user_text;
                if (chat_mode || !system_prompt.empty()) {
                    std::vector<phollama::ChatMessage> msgs;
                    if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, "", {}});
                    msgs.push_back({"user", user_text, "", {}});
                    formatted = eng->format_chat(msgs, {}, true);
                    for (const auto& ds : eng->default_stop_sequences()) {
                        sp.stop_sequences.push_back(ds);
                    }
                }
                size_t last_open = formatted.rfind("<think>");
                size_t last_close = formatted.rfind("</think>");
                if (last_open != std::string::npos && (last_close == std::string::npos || last_open > last_close)) {
                    if (sp.reasoning_budget_tokens == 0) {
                        formatted += "</think>\n\n";
                        sp.prompt_opens_think = false;
                    } else {
                        sp.prompt_opens_think = true;
                    }
                }
                ActiveRunGuard run_guard(eng.get());
                try {
                    res = eng->generate_multimodal(formatted, media, sp, [](uint32_t, std::string_view piece) {
                        if (g_received_signal.load(std::memory_order_relaxed) != 0) {
                            return false;
                        }
                        std::cout << piece << std::flush;
                        return true;
                    });
                } catch (const std::exception&) {
                    int sig = g_received_signal.load(std::memory_order_relaxed);
                    if (sig != 0) {
                        std::cout << "\n";
                        return 128 + sig;
                    }
                    throw;
                }
            } else if (eng->uses_chat_orchestration() && (chat_mode || !system_prompt.empty())) {
                std::vector<phollama::ChatMessage> msgs;
                if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, "", {}});
                msgs.push_back({"user", prompt, "", {}});
                ActiveRunGuard run_guard(eng.get());
                try {
                    res = eng->generate_chat(msgs, {}, sp, [](uint32_t, std::string_view piece) {
                        if (g_received_signal.load(std::memory_order_relaxed) != 0) {
                            return false;
                        }
                        std::cout << piece << std::flush;
                        return true;
                    });
                } catch (const std::exception&) {
                    int sig = g_received_signal.load(std::memory_order_relaxed);
                    if (sig != 0) {
                        std::cout << "\n";
                        return 128 + sig;
                    }
                    throw;
                }
            } else {
                std::string formatted = prompt;
                if (chat_mode || !system_prompt.empty()) {
                    std::vector<phollama::ChatMessage> msgs;
                    if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, "", {}});
                    msgs.push_back({"user", prompt, "", {}});
                    formatted = eng->format_chat(msgs, {}, true);
                    for (const auto& ds : eng->default_stop_sequences()) {
                        sp.stop_sequences.push_back(ds);
                    }
                }

                size_t last_open = formatted.rfind("<think>");
                size_t last_close = formatted.rfind("</think>");
                if (last_open != std::string::npos && (last_close == std::string::npos || last_open > last_close)) {
                    if (sp.reasoning_budget_tokens == 0) {
                        formatted += "</think>\n\n";
                        sp.prompt_opens_think = false;
                    } else {
                        sp.prompt_opens_think = true;
                    }
                } else if (sp.reasoning_budget_tokens == 0) {
                    constexpr std::string_view kChatMlAss = "<|im_start|>assistant\n";
                    if (formatted.size() >= kChatMlAss.size() &&
                        formatted.compare(formatted.size() - kChatMlAss.size(), kChatMlAss.size(), kChatMlAss) == 0 &&
                        eng->metadata().chat_template_has_think &&
                        eng->tokenize("<think></think>", false).size() == 2) {
                        formatted += "<think>\n\n</think>\n\n";
                    }
                }

                auto ids = eng->tokenize(formatted, true);
                ActiveRunGuard run_guard(eng.get());
                try {
                    res = eng->generate(ids, sp, [](uint32_t, std::string_view piece) {
                        if (g_received_signal.load(std::memory_order_relaxed) != 0) {
                            return false;
                        }
                        std::cout << piece << std::flush;
                        return true;
                    });
                } catch (const std::exception&) {
                    int sig = g_received_signal.load(std::memory_order_relaxed);
                    if (sig != 0) {
                        std::cout << "\n";
                        return 128 + sig;
                    }
                    throw;
                }
            }
            if (int sig = g_received_signal.load(std::memory_order_relaxed); sig != 0) {
                std::cout << "\n";
                return 128 + sig;
            }

            if (eng->metadata().is_photon) {
                std::cout << "\n\n[" << (sp.mode == phollama::InferenceMode::RecGen ? "RecGen" : "HierGen")
                          << " | prefill " << std::fixed << std::setprecision(2) << res.stats.prefill_ms << " ms"
                          << " | decode " << res.stats.tokens_per_sec() << " tok/s"
                          << " | global KV " << phollama::format_bytes_human(res.stats.global_kv_bytes)
                          << " + local KV " << phollama::format_bytes_human(res.stats.local_kv_bytes)
                          << " (" << std::setprecision(1) << res.stats.kv_reduction_ratio << "x vs Vanilla)]\n";
            } else {
                std::cout << "\n\n[" << eng->metadata().architecture << " / " << res.stats.backend
                          << " | prefill " << std::fixed << std::setprecision(2) << res.stats.prefill_ms << " ms"
                          << " | cached " << res.stats.cached_prompt_tokens << "/" << res.stats.prompt_tokens << " tok"
                          << (res.stats.disk_kv_cache_hit ? " (disk)" : "")
                          << (res.stats.modular_kv_cache_hit
                                  ? (" (modular " + std::to_string(res.stats.modular_kv_chunks_matched) + " chunks)")
                                  : std::string())
                          << " | decode " << res.stats.tokens_per_sec() << " tok/s"
                          << " | KV(" << res.stats.kv_cache_type_k << "/" << res.stats.kv_cache_type_v << ") "
                          << phollama::format_bytes_human(res.stats.global_kv_bytes);
                if (res.stats.drafted_tokens > 0) {
                    std::cout << " | spec " << res.stats.accepted_draft_tokens << "/" << res.stats.drafted_tokens
                              << " (" << std::setprecision(1) << (res.stats.draft_acceptance_rate() * 100.0) << "%)";
                }
                if (res.stats.thinking_tokens > 0 || res.stats.thinking_budget_forced_close) {
                    std::cout << " | think " << res.stats.thinking_tokens << " tok"
                              << (res.stats.thinking_budget_forced_close ? " (budget-closed)" : "");
                }
                std::cout << "]\n";
            }
            return 0;
        }

        if (cmd == "bench") {
            if (argc >= 3 && std::string(argv[2]) == "compare") {
                bool json_out = false;
                std::vector<std::string> files;
                for (int i = 3; i < argc; ++i) {
                    std::string a = argv[i];
                    if (a == "--json") json_out = true;
                    else files.push_back(a);
                }
                if (files.size() != 2) {
                    throw std::runtime_error("Usage: Phollama bench compare <baseline.json> <candidate.json> [--json]");
                }
                auto load_j = [](const std::string& p) {
                    std::ifstream ifs(p);
                    if (!ifs) throw std::runtime_error("Cannot open bench file: " + p);
                    std::ostringstream oss; oss << ifs.rdbuf();
                    return phollama::JsonValue::parse(oss.str());
                };
                auto jb = load_j(files[0]);
                auto jc = load_j(files[1]);
                double b_pref = jb.at_or_null("prefill_ms").as_double(0.0);
                double c_pref = jc.at_or_null("prefill_ms").as_double(0.0);
                double b_tps = jb.at_or_null("decode_tps").as_double(0.0);
                double c_tps = jc.at_or_null("decode_tps").as_double(0.0);
                double b_spec = jb.at_or_null("spec_rate").as_double(0.0);
                double c_spec = jc.at_or_null("spec_rate").as_double(0.0);
                double tps_delta = c_tps - b_tps;
                double tps_speedup = (b_tps > 0.001) ? (c_tps / b_tps) : 1.0;
                double pref_speedup = (c_pref > 0.001) ? (b_pref / c_pref) : 1.0;
                if (json_out) {
                    phollama::JsonObject o;
                    o["baseline"] = files[0];
                    o["candidate"] = files[1];
                    o["baseline_prefill_ms"] = b_pref;
                    o["candidate_prefill_ms"] = c_pref;
                    o["prefill_speedup"] = pref_speedup;
                    o["baseline_decode_tps"] = b_tps;
                    o["candidate_decode_tps"] = c_tps;
                    o["decode_tps_delta"] = tps_delta;
                    o["decode_speedup"] = tps_speedup;
                    o["baseline_spec_rate"] = b_spec;
                    o["candidate_spec_rate"] = c_spec;
                    std::cout << phollama::JsonValue(std::move(o)).dump() << "\n";
                } else {
                    std::cout << "=== Phollama Benchmark Comparison ===\n"
                              << "Baseline  : " << files[0] << "\n"
                              << "Candidate : " << files[1] << "\n"
                              << std::fixed << std::setprecision(2)
                              << "Prefill   : " << b_pref << " ms -> " << c_pref << " ms (" << pref_speedup << "x)\n"
                              << "Decode    : " << b_tps << " tok/s -> " << c_tps << " tok/s ("
                              << (tps_delta >= 0 ? "+" : "") << tps_delta << " tok/s, " << tps_speedup << "x)\n"
                              << "Spec Rate : " << (b_spec * 100.0) << "% -> " << (c_spec * 100.0) << "%\n";
                }
                return 0;
            }
            std::vector<std::string> model_paths;
            size_t prompt_len = 64;
            uint32_t gen_len = 64;
            bool json_out = false;
            std::string save_path;
            phollama::EngineLoadOptions lopts;
            phollama::ExplicitEngineOptions explicit_opts;
            FusionCliOptions fopts;
            lopts.n_parallel = 1;
            for (int i = 2; i < argc; ++i) {
                if (try_parse_engine_opt(i, argc, argv, lopts, &explicit_opts)) continue;
                if (try_parse_fusion_opt(i, argc, argv, fopts)) continue;
                std::string arg = argv[i];
                if (arg == "--model" && i + 1 < argc) model_paths.push_back(argv[++i]);
                else if (arg == "--prompt-tokens" && i + 1 < argc) prompt_len = std::stoull(argv[++i]);
                else if (arg == "--gen-tokens" && i + 1 < argc) gen_len = static_cast<uint32_t>(std::stoul(argv[++i]));
                else if (arg == "--json") json_out = true;
                else if (arg == "--save" && i + 1 < argc) save_path = argv[++i];
                else if (arg[0] != '-') model_paths.push_back(arg);
                else throw std::runtime_error("Unknown argument for bench: " + arg);
            }
            if (model_paths.empty()) throw std::runtime_error("Usage: Phollama bench --model <model>");

            std::shared_ptr<phollama::InferenceEngine> eng;
            if (fopts.active) {
                fopts.cfg.models = model_paths;
                eng = phollama::create_standalone_fusion_engine(fopts.cfg, lopts);
            } else {
                apply_cli_smart_tuning(model_paths.front(), lopts, explicit_opts);
                eng.reset(phollama::load_engine(model_paths.front(), lopts).release());
            }

            if (eng->metadata().is_photon) {
                std::vector<uint32_t> prompt(prompt_len);
                for (size_t idx = 0; idx < prompt_len; ++idx) {
                    prompt[idx] = static_cast<uint32_t>(40 + (idx % 8));
                }
                phollama::GenerationResult last_res;
                for (auto mode : {phollama::InferenceMode::HierGen, phollama::InferenceMode::RecGen}) {
                    phollama::SamplingParams sp;
                    sp.mode = mode;
                    sp.temperature = 0.0f;
                    sp.max_tokens = gen_len;
                    auto res = eng->generate(prompt, sp);
                    last_res = res;
                    if (!json_out) {
                        std::cout << (mode == phollama::InferenceMode::RecGen ? "RecGen " : "HierGen")
                                  << " | Prefill: " << std::fixed << std::setprecision(2) << res.stats.prefill_ms << " ms"
                                  << " | Decode: " << res.stats.decode_ms << " ms (" << res.stats.tokens_per_sec() << " tok/s)"
                                  << " | Global KV: " << phollama::format_bytes_human(res.stats.global_kv_bytes)
                                  << " | Local KV: " << phollama::format_bytes_human(res.stats.local_kv_bytes)
                                  << " | KV Reduction: " << std::setprecision(1) << res.stats.kv_reduction_ratio << "x\n";
                    }
                }
                phollama::JsonObject bj;
                bj["model"] = eng->metadata().model_name;
                bj["architecture"] = eng->metadata().architecture;
                bj["prefill_ms"] = last_res.stats.prefill_ms;
                bj["decode_ms"] = last_res.stats.decode_ms;
                bj["decode_tps"] = last_res.stats.tokens_per_sec();
                bj["spec_rate"] = last_res.stats.draft_acceptance_rate();
                std::string jstr = phollama::JsonValue(std::move(bj)).dump();
                if (!save_path.empty()) {
                    std::ofstream ofs(save_path, std::ios::trunc);
                    ofs << jstr << "\n";
                }
                if (json_out) std::cout << jstr << "\n";
            } else {
                // Build a realistic structured C++20 code-refactoring prompt of exact length `prompt_len` tokens
                const std::string kCodeCorpus =
                    "Rewrite the following C++20 struct in-place, adding `bool active = true;` and keeping all "
                    "existing field names, types, defaults, and methods verbatim:\n"
                    "```cpp\n"
                    "struct InferenceSlotConfig {\n"
                    "    uint32_t slot_id = 0;\n"
                    "    uint32_t max_context_tokens = 8192;\n"
                    "    uint32_t radix_prefix_branches = 16;\n"
                    "    float temperature = 0.0f;\n"
                    "    bool enable_flash_attention = true;\n"
                    "    bool enable_speculative_decode = true;\n"
                    "    constexpr bool valid() const noexcept { return max_context_tokens >= 32; }\n"
                    "};\n"
                    "```\n"
                    "Updated C++20 code:\n```cpp\n";
                std::vector<uint32_t> seed_toks = eng->tokenize(kCodeCorpus, true);
                if (seed_toks.empty()) {
                    seed_toks = {1u};
                }
                std::vector<uint32_t> prompt;
                prompt.reserve(prompt_len);
                while (prompt.size() < prompt_len) {
                    size_t take = std::min<size_t>(prompt_len - prompt.size(), seed_toks.size());
                    prompt.insert(prompt.end(), seed_toks.begin(), seed_toks.begin() + static_cast<ptrdiff_t>(take));
                }

                bool has_mtp = false;
                if (eng->metadata().extra_details.count("mtp_enabled") &&
                    eng->metadata().extra_details.at("mtp_enabled").is_bool()) {
                    has_mtp = eng->metadata().extra_details.at("mtp_enabled").as_bool(false);
                }
                const bool spec_configured = has_mtp || lopts.spec_ngram || !lopts.draft_model_path.empty();

                phollama::SamplingParams sp;
                sp.temperature = 0.0f;
                sp.max_tokens = gen_len;
                sp.enable_speculative = spec_configured;
                auto cold = eng->generate(prompt, sp);
                std::cout << "Cold Prefill   | Prefill: " << std::fixed << std::setprecision(2) << cold.stats.prefill_ms << " ms"
                          << " (cached " << cold.stats.cached_prompt_tokens << "/" << cold.stats.prompt_tokens << ")"
                          << " | Decode: " << cold.stats.decode_ms << " ms (" << cold.stats.tokens_per_sec() << " tok/s)"
                          << " | KV(" << cold.stats.kv_cache_type_k << "/" << cold.stats.kv_cache_type_v << "): "
                          << phollama::format_bytes_human(cold.stats.global_kv_bytes)
                          << " (" << std::setprecision(2) << cold.stats.kv_reduction_ratio << "x vs F16)";
                if (cold.stats.drafted_tokens > 0) {
                    std::cout << " | Spec Accepted: " << cold.stats.accepted_draft_tokens << "/" << cold.stats.drafted_tokens
                              << " (" << std::setprecision(1) << (cold.stats.draft_acceptance_rate() * 100.0) << "%)";
                }
                std::cout << "\n";

                std::vector<uint32_t> suffix = eng->tokenize("struct InferenceSlotConfig {\n", false);
                if (suffix.empty()) suffix = {prompt.back()};
                std::vector<uint32_t> prompt2 = prompt;
                prompt2.insert(prompt2.end(), suffix.begin(), suffix.end());
                auto warm = eng->generate(prompt2, sp);
                double prefill_speedup = (warm.stats.prefill_ms > 0.01)
                                             ? (cold.stats.prefill_ms / warm.stats.prefill_ms)
                                             : 1.0;
                std::cout << "Prefix Cached  | Prefill: " << std::fixed << std::setprecision(2) << warm.stats.prefill_ms << " ms"
                          << " (cached " << warm.stats.cached_prompt_tokens << "/" << warm.stats.prompt_tokens
                          << ", " << std::setprecision(1) << prefill_speedup << "x faster)"
                          << " | Decode: " << std::setprecision(2) << warm.stats.decode_ms << " ms (" << warm.stats.tokens_per_sec() << " tok/s)"
                          << " | KV(" << warm.stats.kv_cache_type_k << "/" << warm.stats.kv_cache_type_v << "): "
                          << phollama::format_bytes_human(warm.stats.global_kv_bytes);
                if (warm.stats.drafted_tokens > 0) {
                    std::cout << " | Spec Accepted: " << warm.stats.accepted_draft_tokens << "/" << warm.stats.drafted_tokens
                              << " (" << std::setprecision(1) << (warm.stats.draft_acceptance_rate() * 100.0) << "%)";
                }
                std::cout << "\n";

                if (spec_configured && gen_len > 0) {
                    phollama::SamplingParams sp_base = sp;
                    sp_base.enable_speculative = false;
                    auto base_warm = eng->generate(prompt2, sp_base);
                    double base_tps = base_warm.stats.tokens_per_sec();
                    double spec_tps = warm.stats.tokens_per_sec();
                    double spec_speedup = (base_tps > 0.01) ? (spec_tps / base_tps) : 1.0;
                    std::cout << "No-Spec Base   | Prefill: " << std::fixed << std::setprecision(2) << base_warm.stats.prefill_ms << " ms"
                              << " (cached " << base_warm.stats.cached_prompt_tokens << "/" << base_warm.stats.prompt_tokens << ")"
                              << " | Decode: " << base_warm.stats.decode_ms << " ms (" << base_tps << " tok/s)"
                              << " | Spec Speedup: " << std::setprecision(2) << spec_speedup << "x\n";
                }
                phollama::JsonObject bj;
                bj["model"] = eng->metadata().model_name;
                bj["architecture"] = eng->metadata().architecture;
                bj["prefill_ms"] = cold.stats.prefill_ms;
                bj["decode_ms"] = cold.stats.decode_ms;
                bj["decode_tps"] = cold.stats.tokens_per_sec();
                bj["spec_rate"] = cold.stats.draft_acceptance_rate();
                std::string jstr = phollama::JsonValue(std::move(bj)).dump();
                if (!save_path.empty()) {
                    std::ofstream ofs(save_path, std::ios::trunc);
                    ofs << jstr << "\n";
                }
                if (json_out) std::cout << jstr << "\n";
            }
            return 0;
        }

        if (cmd == "imatrix") {
            std::string model_path;
            std::string text_path;
            std::string out_path;
            int32_t chunk_size = 512;
            int32_t max_chunks = 0;
            phollama::EngineLoadOptions lopts;
            lopts.n_parallel = 1;
            lopts.persist_kv_cache = false;
            for (int i = 2; i < argc; ++i) {
                if (try_parse_engine_opt(i, argc, argv, lopts)) continue;
                std::string arg = argv[i];
                if ((arg == "-f" || arg == "--file") && i + 1 < argc) text_path = argv[++i];
                else if ((arg == "-o" || arg == "--out" || arg == "--output") && i + 1 < argc) out_path = argv[++i];
                else if (arg == "--chunk-size" && i + 1 < argc) chunk_size = std::stoi(argv[++i]);
                else if (arg == "--chunks" && i + 1 < argc) max_chunks = std::stoi(argv[++i]);
                else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                else if (arg[0] != '-' && model_path.empty()) model_path = arg;
                else throw std::runtime_error("Unknown argument for imatrix: " + arg);
            }
            if (model_path.empty() || text_path.empty() || out_path.empty()) {
                throw std::runtime_error("Usage: Phollama imatrix <model> -f <text_file> -o <out.gguf> [--chunk-size <n>] [--chunks <n>]");
            }
            if (lopts.context_size == 0) lopts.context_size = static_cast<uint32_t>(chunk_size);
            if (lopts.n_batch == 0) lopts.n_batch = static_cast<uint32_t>(chunk_size);
            std::ifstream tf(text_path, std::ios::binary);
            if (!tf) throw std::runtime_error("Failed to open calibration text file: " + text_path);
            std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            auto eng = std::make_unique<phollama::LlamaEngine>(model_path, lopts);
            const std::string ds_label = std::filesystem::path(text_path).filename().string();
            const auto res = eng->collect_imatrix_to_gguf(text, out_path, ds_label, chunk_size, max_chunks);
            std::cout << "imatrix saved: " << out_path
                      << " | tensors=" << res.n_tensors
                      << " (moe=" << res.n_moe_tensors << ")"
                      << " | chunks=" << res.chunks_processed
                      << " | calib_ppl=" << std::fixed << std::setprecision(4) << res.ppl << "\n";
            return 0;
        }

        if (cmd == "ppl") {
            std::string model_path;
            std::string text_path;
            std::string save_logits_path;
            std::string ref_logits_path;
            int32_t chunk_size = 512;
            int32_t max_chunks = 0;
            bool json_out = false;
            phollama::EngineLoadOptions lopts;
            phollama::ExplicitEngineOptions explicit_opts;
            lopts.n_parallel = 1;
            lopts.persist_kv_cache = false;
            for (int i = 2; i < argc; ++i) {
                if (try_parse_engine_opt(i, argc, argv, lopts, &explicit_opts)) continue;
                std::string arg = argv[i];
                if ((arg == "-f" || arg == "--file") && i + 1 < argc) text_path = argv[++i];
                else if (arg == "--chunk-size" && i + 1 < argc) chunk_size = std::stoi(argv[++i]);
                else if (arg == "--chunks" && i + 1 < argc) max_chunks = std::stoi(argv[++i]);
                else if (arg == "--save-logits" && i + 1 < argc) save_logits_path = argv[++i];
                else if (arg == "--ref-logits" && i + 1 < argc) ref_logits_path = argv[++i];
                else if (arg == "--json") json_out = true;
                else if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
                else if (arg[0] != '-' && model_path.empty()) model_path = arg;
                else throw std::runtime_error("Unknown argument for ppl: " + arg);
            }
            if (model_path.empty() || text_path.empty()) {
                throw std::runtime_error("Usage: Phollama ppl <model> -f <text_file> [--chunk-size <n>] [--chunks <n>] [--save-logits <path>] [--ref-logits <path>] [--json]");
            }
            if (lopts.context_size == 0) lopts.context_size = static_cast<uint32_t>(chunk_size);
            if (lopts.n_batch == 0) lopts.n_batch = static_cast<uint32_t>(chunk_size);
            apply_cli_smart_tuning(model_path, lopts, explicit_opts);
            std::ifstream tf(text_path, std::ios::binary);
            if (!tf) throw std::runtime_error("Failed to open evaluation text file: " + text_path);
            std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            auto eng = std::make_unique<phollama::LlamaEngine>(model_path, lopts);
            const auto res = eng->evaluate_perplexity(text, chunk_size, max_chunks, save_logits_path, ref_logits_path);
            if (json_out) {
                phollama::JsonObject pj;
                pj["model"] = eng->metadata().model_name;
                pj["moe_quant"] = eng->metadata().extra_details.count("moe_quant")
                    ? eng->metadata().extra_details.at("moe_quant").as_string() : "";
                pj["dense_quant"] = eng->metadata().extra_details.count("dense_quant")
                    ? eng->metadata().extra_details.at("dense_quant").as_string() : "";
                pj["imatrix_source"] = eng->metadata().extra_details.count("imatrix_source")
                    ? eng->metadata().extra_details.at("imatrix_source").as_string() : "";
                pj["imatrix_matched_tensors"] = eng->metadata().extra_details.count("imatrix_matched_tensors")
                    ? eng->metadata().extra_details.at("imatrix_matched_tensors").as_int(0) : 0;
                pj["moe_effective_bpw"] = eng->metadata().extra_details.count("moe_effective_bpw")
                    ? eng->metadata().extra_details.at("moe_effective_bpw").as_double(0.0) : 0.0;
                pj["ppl"] = res.ppl;
                pj["mean_nll"] = res.mean_nll;
                pj["mean_kld"] = res.mean_kld;
                pj["top1_match_pct"] = res.top1_match_pct;
                pj["evaluated_tokens"] = static_cast<int64_t>(res.evaluated_tokens);
                pj["chunks"] = static_cast<int64_t>(res.chunks_processed);
                pj["elapsed_sec"] = res.elapsed_sec;
                std::cout << phollama::JsonValue(std::move(pj)).dump() << "\n";
            } else {
                std::cout << std::fixed << std::setprecision(4)
                          << "ppl=" << res.ppl
                          << " | nll=" << res.mean_nll;
                if (res.mean_kld >= 0.0) {
                    std::cout << std::setprecision(6) << " | kld=" << res.mean_kld
                              << std::setprecision(2) << " | top1=" << res.top1_match_pct << "%";
                }
                std::cout << " | eval_tok=" << res.evaluated_tokens
                          << " | chunks=" << res.chunks_processed
                          << std::setprecision(2) << " | time=" << res.elapsed_sec << "s\n";
            }
            return 0;
        }

        throw std::runtime_error("Unknown command: " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
