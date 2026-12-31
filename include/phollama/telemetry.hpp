#pragma once

#include "phollama/json.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace phollama {

enum class SlotPhase {
    Idle,
    Prefill,
    Decode,
};

inline const char* slot_phase_name(SlotPhase p) noexcept {
    switch (p) {
        case SlotPhase::Idle: return "idle";
        case SlotPhase::Prefill: return "prefill";
        case SlotPhase::Decode: return "decode";
    }
    return "idle";
}

inline SlotPhase parse_slot_phase(std::string_view s) noexcept {
    if (s == "prefill" || s == "PREFILL") return SlotPhase::Prefill;
    if (s == "decode" || s == "DECODE") return SlotPhase::Decode;
    return SlotPhase::Idle;
}

struct DiskKvEntrySummary {
    std::string filename;
    size_t token_count = 0;
    uint64_t file_bytes = 0;
    bool is_hybrid_recurrent = false;
};

struct SlotTelemetry {
    int32_t seq_id = 0;
    SlotPhase phase = SlotPhase::Idle;
    size_t prompt_tokens = 0;
    size_t cached_prompt_tokens = 0;
    size_t prefill_done_tokens = 0;
    size_t n_pos = 0;
    uint32_t n_ctx_slot = 0;
    uint32_t generated_tokens = 0;
    uint32_t max_tokens = 0;
    size_t thinking_tokens = 0;
    bool disk_kv_hit = false;
    bool radix_hit = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double current_tok_per_sec = 0.0;
    size_t drafted_tokens = 0;
    size_t accepted_draft_tokens = 0;
    uint32_t decoded_tokens = 0;
};

struct EngineTelemetry {
    std::string model_name;
    std::string architecture;
    std::string backend;
    std::string quantization;
    bool is_photon = false;

    uint32_t n_slots = 1;
    uint32_t active_slots = 0;
    size_t pending_requests = 0;
    uint32_t n_ctx_per_slot = 0;
    uint32_t n_threads = 0;
    int32_t n_gpu_layers = 0;

    std::string cache_type_k = "f16";
    std::string cache_type_v = "f16";
    size_t kv_bytes = 0;

    size_t radix_entries = 0;
    size_t radix_capacity = 0;

    bool disk_kv_enabled = false;
    std::string disk_kv_dir;
    size_t disk_kv_entries = 0;
    size_t disk_kv_bytes = 0;
    size_t disk_kv_max_bytes = 0;

    uint64_t kv_spill_writes = 0;
    uint64_t kv_spill_reads = 0;
    size_t kv_spill_bytes = 0;
    bool vkv_enabled = false;
    uint64_t vkv_gpu_bytes = 0;
    uint64_t vkv_nvme_bytes = 0;
    uint64_t vkv_cold_blocks = 0;
    uint64_t vkv_refresh_hits = 0;
    uint64_t vkv_refresh_misses = 0;
    double vkv_pread_ms = 0.0;
    uint64_t vkv_recall_events = 0;
    uint64_t vkv_recall_blocks = 0;
    uint64_t vkv_recall_us = 0;
    bool vision_enabled = false;
    int32_t active_gpu_count = 1;

    bool moe_offload_active = false;
    size_t moe_cache_bytes = 0;
    float moe_cache_bias = 0.0f;
    std::string moe_quant = "none";
    std::string dense_quant = "none";

    bool mtp_enabled = false;
    bool spec_ngram = false;
    bool draft_model_enabled = false;

    uint64_t total_requests = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_tokens = 0;
    uint64_t total_disk_kv_hits = 0;
    uint64_t total_radix_hits = 0;
    uint64_t total_completion_tokens = 0;
    uint64_t total_drafted_tokens = 0;
    uint64_t total_accepted_draft_tokens = 0;

    double last_prefill_tps = 0.0;
    double last_prefill_ms = 0.0;
    double last_decode_tps = 0.0;

    std::vector<SlotTelemetry> slots;
    std::vector<DiskKvEntrySummary> disk_kv_list;
};

struct RequestLogEntry {
    uint64_t id = 0;
    int64_t timestamp_epoch_ms = 0;
    std::string method;
    std::string path;
    std::string model;
    int http_status = 200;
    size_t prompt_tokens = 0;
    size_t cached_prompt_tokens = 0;
    size_t completion_tokens = 0;
    size_t thinking_tokens = 0;
    bool disk_kv_hit = false;
    bool radix_hit = false;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    double decode_tok_per_sec = 0.0;
    size_t drafted_tokens = 0;
    size_t accepted_draft_tokens = 0;
    std::string finish_reason;
    std::string error_summary;
    size_t decode_tokens = 0;
};

struct ModelSummary {
    std::string id;
    std::string architecture;
    std::string format;
    std::string quantization;
    uint32_t max_context_tokens = 0;
    uint64_t weight_bytes = 0;
    bool loaded = false;
    std::string path;
};

struct SystemMetrics {
    uint64_t phys_footprint_bytes = 0;
    uint64_t rss_bytes = 0;
    uint64_t sys_mem_total_bytes = 0;
    uint64_t sys_mem_used_bytes = 0;
    uint64_t vm_swapouts_total = 0;
    uint64_t vm_swapouts_delta = 0;
    uint64_t disk_read_bytes_total = 0;
    double disk_read_mb_per_sec = 0.0;
};

struct ModelLoadProgress {
    bool active = false;
    std::string model_id;
    std::string stage;
    double progress = 0.0;
};

struct ServerTelemetrySnapshot {
    std::string version;
    std::string git_sha;
    std::string endpoint;
    std::string default_model;
    double uptime_sec = 0.0;
    bool ollama_compat = false;
    std::vector<std::string> backends;
    size_t models_registered = 0;
    size_t models_loaded = 0;
    uint32_t active_http_connections = 0;

    SystemMetrics system;
    ModelLoadProgress loading;
    EngineTelemetry engine;
    std::vector<ModelSummary> models;
    std::vector<RequestLogEntry> recent_requests;
    std::vector<double> decode_tps_history;
    std::vector<std::string> recent_logs;
};

JsonValue telemetry_to_json(const ServerTelemetrySnapshot& snap);
ServerTelemetrySnapshot telemetry_from_json(const JsonValue& val);

class SystemMetricsSampler {
public:
    SystemMetrics sample();

private:
    std::mutex mutex_;
    bool initialized_ = false;
    uint64_t initial_swapouts_ = 0;
    uint64_t prev_disk_read_bytes_ = 0;
    double smoothed_read_mb_s_ = 0.0;
    std::chrono::steady_clock::time_point prev_time_{};
    SystemMetrics cached_metrics_{};
    std::chrono::steady_clock::time_point last_sample_time_{};
};

void set_log_capture_enabled(bool enabled);
bool is_log_capture_enabled();
void push_engine_log(std::string_view text);
std::vector<std::string> snapshot_engine_logs(size_t max_lines = 100);
void clear_engine_logs();

class ScopedStderrCapture {
public:
    ScopedStderrCapture();
    ~ScopedStderrCapture();

    ScopedStderrCapture(const ScopedStderrCapture&) = delete;
    ScopedStderrCapture& operator=(const ScopedStderrCapture&) = delete;

private:
    int saved_stderr_fd_ = -1;
    int pipe_read_fd_ = -1;
    bool active_ = false;
    std::thread reader_thread_;
};

} // namespace phollama
