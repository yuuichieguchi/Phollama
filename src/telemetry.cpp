#include "phollama/telemetry.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <sstream>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/task_info.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

#include "posix_compat.hpp"
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#endif

namespace phollama {
namespace {

constexpr size_t kMaxEngineLogLines = 200;

std::atomic<bool> g_log_capture_enabled{false};
std::mutex g_log_mutex;
std::deque<std::string> g_log_lines;

std::string format_local_hms() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now{};
#if defined(_WIN32)
    localtime_s(&tm_now, &tt);
#else
    localtime_r(&tt, &tm_now);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
    return std::string(buf);
}

std::string sanitize_log_line(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(raw[i]);
        if (c == '\x1b') {
            // Strip ANSI CSI / OSC / 2-byte escapes
            if (i + 1 < raw.size() && raw[i + 1] == '[') {
                i += 2;
                while (i < raw.size()) {
                    unsigned char ec = static_cast<unsigned char>(raw[i]);
                    if (ec >= 0x40 && ec <= 0x7e) break;
                    ++i;
                }
            } else if (i + 1 < raw.size()) {
                ++i;
            }
            continue;
        }
        if (c == '\r' || c == '\0') continue;
        if (c == '\t') {
            out += "  ";
            continue;
        }
        if (c < 0x20) continue;
        out.push_back(static_cast<char>(c));
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

void append_sanitized_line_locked(std::string_view line) {
    std::string clean = sanitize_log_line(line);
    if (clean.empty()) return;
    // Avoid duplicating timestamp if line already starts with HH:MM:SS
    bool has_ts = clean.size() >= 9 &&
                  std::isdigit(static_cast<unsigned char>(clean[0])) &&
                  std::isdigit(static_cast<unsigned char>(clean[1])) &&
                  clean[2] == ':' &&
                  std::isdigit(static_cast<unsigned char>(clean[3])) &&
                  std::isdigit(static_cast<unsigned char>(clean[4])) &&
                  clean[5] == ':' &&
                  std::isdigit(static_cast<unsigned char>(clean[6])) &&
                  std::isdigit(static_cast<unsigned char>(clean[7])) &&
                  clean[8] == ' ';
    if (!has_ts) {
        clean = format_local_hms() + " " + clean;
    }
    g_log_lines.push_back(std::move(clean));
    while (g_log_lines.size() > kMaxEngineLogLines) {
        g_log_lines.pop_front();
    }
}

JsonObject slot_to_json(const SlotTelemetry& s) {
    JsonObject o;
    o["seq_id"] = static_cast<int64_t>(s.seq_id);
    o["phase"] = std::string(slot_phase_name(s.phase));
    o["prompt_tokens"] = s.prompt_tokens;
    o["cached_prompt_tokens"] = s.cached_prompt_tokens;
    o["prefill_done_tokens"] = s.prefill_done_tokens;
    o["n_pos"] = s.n_pos;
    o["n_ctx_slot"] = static_cast<uint64_t>(s.n_ctx_slot);
    o["generated_tokens"] = static_cast<uint64_t>(s.generated_tokens);
    o["decoded_tokens"] = static_cast<uint64_t>(s.decoded_tokens);
    o["max_tokens"] = static_cast<uint64_t>(s.max_tokens);
    o["thinking_tokens"] = s.thinking_tokens;
    o["disk_kv_hit"] = s.disk_kv_hit;
    o["radix_hit"] = s.radix_hit;
    o["prefill_ms"] = s.prefill_ms;
    o["decode_ms"] = s.decode_ms;
    o["current_tok_per_sec"] = s.current_tok_per_sec;
    o["drafted_tokens"] = s.drafted_tokens;
    o["accepted_draft_tokens"] = s.accepted_draft_tokens;
    return o;
}

SlotTelemetry slot_from_json(const JsonValue& v) {
    SlotTelemetry s;
    s.seq_id = static_cast<int32_t>(v.at_or_null("seq_id").as_int(0));
    s.phase = parse_slot_phase(v.at_or_null("phase").as_string_or("idle"));
    s.prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("prompt_tokens").as_int(0)));
    s.cached_prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("cached_prompt_tokens").as_int(0)));
    s.prefill_done_tokens = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("prefill_done_tokens").as_int(0)));
    s.n_pos = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("n_pos").as_int(0)));
    s.n_ctx_slot = static_cast<uint32_t>(std::max<int64_t>(0, v.at_or_null("n_ctx_slot").as_int(0)));
    s.generated_tokens = static_cast<uint32_t>(std::max<int64_t>(0, v.at_or_null("generated_tokens").as_int(0)));
    s.decoded_tokens = static_cast<uint32_t>(std::max<int64_t>(0, v.at_or_null("decoded_tokens").as_int(0)));
    s.max_tokens = static_cast<uint32_t>(std::max<int64_t>(0, v.at_or_null("max_tokens").as_int(0)));
    s.thinking_tokens = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("thinking_tokens").as_int(0)));
    s.disk_kv_hit = v.at_or_null("disk_kv_hit").as_bool(false);
    s.radix_hit = v.at_or_null("radix_hit").as_bool(false);
    s.prefill_ms = v.at_or_null("prefill_ms").as_double(0.0);
    s.decode_ms = v.at_or_null("decode_ms").as_double(0.0);
    s.current_tok_per_sec = v.at_or_null("current_tok_per_sec").as_double(0.0);
    s.drafted_tokens = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("drafted_tokens").as_int(0)));
    s.accepted_draft_tokens = static_cast<size_t>(std::max<int64_t>(0, v.at_or_null("accepted_draft_tokens").as_int(0)));
    return s;
}

} // namespace

JsonValue telemetry_to_json(const ServerTelemetrySnapshot& snap) {
    JsonObject root;
    root["version"] = snap.version;
    root["git_sha"] = snap.git_sha;
    root["endpoint"] = snap.endpoint;
    root["default_model"] = snap.default_model;
    root["uptime_sec"] = snap.uptime_sec;
    root["ollama_compat"] = snap.ollama_compat;
    JsonArray backends_arr;
    for (const auto& b : snap.backends) backends_arr.emplace_back(b);
    root["backends"] = std::move(backends_arr);
    root["models_registered"] = snap.models_registered;
    root["models_loaded"] = snap.models_loaded;
    root["active_http_connections"] = static_cast<uint64_t>(snap.active_http_connections);

    JsonObject sys;
    sys["phys_footprint_bytes"] = snap.system.phys_footprint_bytes;
    sys["rss_bytes"] = snap.system.rss_bytes;
    sys["sys_mem_total_bytes"] = snap.system.sys_mem_total_bytes;
    sys["sys_mem_used_bytes"] = snap.system.sys_mem_used_bytes;
    sys["vm_swapouts_total"] = snap.system.vm_swapouts_total;
    sys["vm_swapouts_delta"] = snap.system.vm_swapouts_delta;
    sys["disk_read_bytes_total"] = snap.system.disk_read_bytes_total;
    sys["disk_read_mb_per_sec"] = snap.system.disk_read_mb_per_sec;
    root["system"] = std::move(sys);

    JsonObject lo;
    lo["active"] = snap.loading.active;
    lo["model"] = snap.loading.model_id;
    lo["stage"] = snap.loading.stage;
    lo["progress"] = snap.loading.progress;
    root["loading"] = std::move(lo);

    const auto& eng = snap.engine;
    JsonObject eo;
    eo["model_name"] = eng.model_name;
    eo["architecture"] = eng.architecture;
    eo["backend"] = eng.backend;
    eo["quantization"] = eng.quantization;
    eo["is_photon"] = eng.is_photon;
    eo["n_slots"] = static_cast<uint64_t>(eng.n_slots);
    eo["active_slots"] = static_cast<uint64_t>(eng.active_slots);
    eo["pending_requests"] = eng.pending_requests;
    eo["n_ctx_per_slot"] = static_cast<uint64_t>(eng.n_ctx_per_slot);
    eo["n_threads"] = static_cast<uint64_t>(eng.n_threads);
    eo["n_gpu_layers"] = static_cast<int64_t>(eng.n_gpu_layers);
    eo["cache_type_k"] = eng.cache_type_k;
    eo["cache_type_v"] = eng.cache_type_v;
    eo["kv_bytes"] = eng.kv_bytes;
    eo["radix_entries"] = eng.radix_entries;
    eo["radix_capacity"] = eng.radix_capacity;
    eo["disk_kv_enabled"] = eng.disk_kv_enabled;
    eo["disk_kv_dir"] = eng.disk_kv_dir;
    eo["disk_kv_entries"] = eng.disk_kv_entries;
    eo["disk_kv_bytes"] = eng.disk_kv_bytes;
    eo["disk_kv_max_bytes"] = eng.disk_kv_max_bytes;
    eo["kv_spill_writes"] = eng.kv_spill_writes;
    eo["kv_spill_reads"] = eng.kv_spill_reads;
    eo["kv_spill_bytes"] = eng.kv_spill_bytes;
    eo["vkv_enabled"] = eng.vkv_enabled;
    eo["vkv_gpu_mib"] = static_cast<double>(eng.vkv_gpu_bytes) / (1024.0 * 1024.0);
    eo["vkv_nvme_mib"] = static_cast<double>(eng.vkv_nvme_bytes) / (1024.0 * 1024.0);
    eo["vkv_cold_blocks"] = eng.vkv_cold_blocks;
    eo["vkv_refresh_hits"] = eng.vkv_refresh_hits;
    eo["vkv_refresh_misses"] = eng.vkv_refresh_misses;
    eo["vkv_pread_ms"] = eng.vkv_pread_ms;
    eo["vkv_recall_events"] = eng.vkv_recall_events;
    eo["vkv_recall_blocks"] = eng.vkv_recall_blocks;
    eo["vkv_recall_us"] = eng.vkv_recall_us;
    eo["vision_enabled"] = eng.vision_enabled;
    eo["active_gpu_count"] = static_cast<int64_t>(eng.active_gpu_count);
    eo["moe_offload_active"] = eng.moe_offload_active;
    eo["moe_cache_bytes"] = eng.moe_cache_bytes;
    eo["moe_cache_bias"] = static_cast<double>(eng.moe_cache_bias);
    eo["moe_quant"] = eng.moe_quant;
    eo["dense_quant"] = eng.dense_quant;
    eo["mtp_enabled"] = eng.mtp_enabled;
    eo["spec_ngram"] = eng.spec_ngram;
    eo["draft_model_enabled"] = eng.draft_model_enabled;
    eo["total_requests"] = eng.total_requests;
    eo["total_prompt_tokens"] = eng.total_prompt_tokens;
    eo["total_cached_tokens"] = eng.total_cached_tokens;
    eo["total_disk_kv_hits"] = eng.total_disk_kv_hits;
    eo["total_radix_hits"] = eng.total_radix_hits;
    eo["total_completion_tokens"] = eng.total_completion_tokens;
    eo["total_drafted_tokens"] = eng.total_drafted_tokens;
    eo["total_accepted_draft_tokens"] = eng.total_accepted_draft_tokens;
    eo["last_prefill_tps"] = eng.last_prefill_tps;
    eo["last_prefill_ms"] = eng.last_prefill_ms;
    eo["last_decode_tps"] = eng.last_decode_tps;

    JsonArray slots_arr;
    for (const auto& s : eng.slots) slots_arr.emplace_back(slot_to_json(s));
    eo["slots"] = std::move(slots_arr);

    JsonArray dkv_arr;
    for (const auto& d : eng.disk_kv_list) {
        JsonObject do_obj;
        do_obj["filename"] = d.filename;
        do_obj["token_count"] = d.token_count;
        do_obj["file_bytes"] = d.file_bytes;
        do_obj["is_hybrid_recurrent"] = d.is_hybrid_recurrent;
        dkv_arr.emplace_back(std::move(do_obj));
    }
    eo["disk_kv_list"] = std::move(dkv_arr);
    root["engine"] = std::move(eo);

    JsonArray models_arr;
    for (const auto& m : snap.models) {
        JsonObject mo;
        mo["id"] = m.id;
        mo["architecture"] = m.architecture;
        mo["format"] = m.format;
        mo["quantization"] = m.quantization;
        mo["max_context_tokens"] = static_cast<uint64_t>(m.max_context_tokens);
        mo["weight_bytes"] = m.weight_bytes;
        mo["loaded"] = m.loaded;
        mo["path"] = m.path;
        models_arr.emplace_back(std::move(mo));
    }
    root["models"] = std::move(models_arr);

    JsonArray reqs_arr;
    for (const auto& r : snap.recent_requests) {
        JsonObject ro;
        ro["id"] = r.id;
        ro["timestamp_epoch_ms"] = r.timestamp_epoch_ms;
        ro["method"] = r.method;
        ro["path"] = r.path;
        ro["model"] = r.model;
        ro["http_status"] = static_cast<int64_t>(r.http_status);
        ro["prompt_tokens"] = r.prompt_tokens;
        ro["cached_prompt_tokens"] = r.cached_prompt_tokens;
        ro["completion_tokens"] = r.completion_tokens;
        ro["decode_tokens"] = r.decode_tokens;
        ro["thinking_tokens"] = r.thinking_tokens;
        ro["disk_kv_hit"] = r.disk_kv_hit;
        ro["radix_hit"] = r.radix_hit;
        ro["prefill_ms"] = r.prefill_ms;
        ro["decode_ms"] = r.decode_ms;
        ro["total_ms"] = r.total_ms;
        ro["decode_tok_per_sec"] = r.decode_tok_per_sec;
        ro["drafted_tokens"] = r.drafted_tokens;
        ro["accepted_draft_tokens"] = r.accepted_draft_tokens;
        ro["finish_reason"] = r.finish_reason;
        ro["error_summary"] = r.error_summary;
        reqs_arr.emplace_back(std::move(ro));
    }
    root["recent_requests"] = std::move(reqs_arr);

    JsonArray hist_arr;
    for (double x : snap.decode_tps_history) hist_arr.emplace_back(x);
    root["decode_tps_history"] = std::move(hist_arr);

    JsonArray logs_arr;
    for (const auto& l : snap.recent_logs) logs_arr.emplace_back(l);
    root["recent_logs"] = std::move(logs_arr);

    return JsonValue(std::move(root));
}

ServerTelemetrySnapshot telemetry_from_json(const JsonValue& val) {
    ServerTelemetrySnapshot snap;
    snap.version = val.at_or_null("version").as_string_or("");
    snap.git_sha = val.at_or_null("git_sha").as_string_or("");
    snap.endpoint = val.at_or_null("endpoint").as_string_or("");
    snap.default_model = val.at_or_null("default_model").as_string_or("");
    snap.uptime_sec = val.at_or_null("uptime_sec").as_double(0.0);
    snap.ollama_compat = val.at_or_null("ollama_compat").as_bool(false);
    for (const auto& b : val.at_or_null("backends").as_array()) {
        if (b.is_string()) snap.backends.push_back(b.as_string());
    }
    snap.models_registered = static_cast<size_t>(std::max<int64_t>(0, val.at_or_null("models_registered").as_int(0)));
    snap.models_loaded = static_cast<size_t>(std::max<int64_t>(0, val.at_or_null("models_loaded").as_int(0)));
    snap.active_http_connections = static_cast<uint32_t>(std::max<int64_t>(0, val.at_or_null("active_http_connections").as_int(0)));

    const auto& sys = val.at_or_null("system");
    if (sys.is_object()) {
        snap.system.phys_footprint_bytes = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("phys_footprint_bytes").as_int(0)));
        snap.system.rss_bytes = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("rss_bytes").as_int(0)));
        snap.system.sys_mem_total_bytes = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("sys_mem_total_bytes").as_int(0)));
        snap.system.sys_mem_used_bytes = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("sys_mem_used_bytes").as_int(0)));
        snap.system.vm_swapouts_total = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("vm_swapouts_total").as_int(0)));
        snap.system.vm_swapouts_delta = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("vm_swapouts_delta").as_int(0)));
        snap.system.disk_read_bytes_total = static_cast<uint64_t>(std::max<int64_t>(0, sys.at_or_null("disk_read_bytes_total").as_int(0)));
        snap.system.disk_read_mb_per_sec = sys.at_or_null("disk_read_mb_per_sec").as_double(0.0);
    }

    const auto& lo = val.at_or_null("loading");
    if (lo.is_object()) {
        snap.loading.active = lo.at_or_null("active").as_bool(false);
        snap.loading.model_id = lo.at_or_null("model").as_string_or("");
        snap.loading.stage = lo.at_or_null("stage").as_string_or("");
        snap.loading.progress = std::clamp(lo.at_or_null("progress").as_double(0.0), 0.0, 1.0);
    }

    const auto& eo = val.at_or_null("engine");
    if (eo.is_object()) {
        auto& eng = snap.engine;
        eng.model_name = eo.at_or_null("model_name").as_string_or("");
        eng.architecture = eo.at_or_null("architecture").as_string_or("");
        eng.backend = eo.at_or_null("backend").as_string_or("");
        eng.quantization = eo.at_or_null("quantization").as_string_or("");
        eng.is_photon = eo.at_or_null("is_photon").as_bool(false);
        eng.n_slots = static_cast<uint32_t>(std::max<int64_t>(0, eo.at_or_null("n_slots").as_int(0)));
        eng.active_slots = static_cast<uint32_t>(std::max<int64_t>(0, eo.at_or_null("active_slots").as_int(0)));
        eng.pending_requests = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("pending_requests").as_int(0)));
        eng.n_ctx_per_slot = static_cast<uint32_t>(std::max<int64_t>(0, eo.at_or_null("n_ctx_per_slot").as_int(0)));
        eng.n_threads = static_cast<uint32_t>(std::max<int64_t>(0, eo.at_or_null("n_threads").as_int(0)));
        eng.n_gpu_layers = static_cast<int32_t>(eo.at_or_null("n_gpu_layers").as_int(0));
        eng.cache_type_k = eo.at_or_null("cache_type_k").as_string_or("f16");
        eng.cache_type_v = eo.at_or_null("cache_type_v").as_string_or("f16");
        eng.kv_bytes = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("kv_bytes").as_int(0)));
        eng.radix_entries = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("radix_entries").as_int(0)));
        eng.radix_capacity = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("radix_capacity").as_int(0)));
        eng.disk_kv_enabled = eo.at_or_null("disk_kv_enabled").as_bool(false);
        eng.disk_kv_dir = eo.at_or_null("disk_kv_dir").as_string_or("");
        eng.disk_kv_entries = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("disk_kv_entries").as_int(0)));
        eng.disk_kv_bytes = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("disk_kv_bytes").as_int(0)));
        eng.disk_kv_max_bytes = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("disk_kv_max_bytes").as_int(0)));
        eng.kv_spill_writes = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("kv_spill_writes").as_int(0)));
        eng.kv_spill_reads = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("kv_spill_reads").as_int(0)));
        eng.kv_spill_bytes = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("kv_spill_bytes").as_int(0)));
        eng.vkv_enabled = eo.at_or_null("vkv_enabled").as_bool(false);
        eng.vkv_gpu_bytes = static_cast<uint64_t>(std::max(0.0, eo.at_or_null("vkv_gpu_mib").as_double(0.0) * 1024.0 * 1024.0));
        eng.vkv_nvme_bytes = static_cast<uint64_t>(std::max(0.0, eo.at_or_null("vkv_nvme_mib").as_double(0.0) * 1024.0 * 1024.0));
        eng.vkv_cold_blocks = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("vkv_cold_blocks").as_int(0)));
        eng.vkv_refresh_hits = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("vkv_refresh_hits").as_int(0)));
        eng.vkv_refresh_misses = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("vkv_refresh_misses").as_int(0)));
        eng.vkv_pread_ms = std::max(0.0, eo.at_or_null("vkv_pread_ms").as_double(0.0));
        eng.vkv_recall_events = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("vkv_recall_events").as_int(0)));
        eng.vkv_recall_blocks = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("vkv_recall_blocks").as_int(0)));
        eng.vkv_recall_us = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("vkv_recall_us").as_int(0)));
        eng.vision_enabled = eo.at_or_null("vision_enabled").as_bool(false);
        eng.active_gpu_count = static_cast<int32_t>(eo.at_or_null("active_gpu_count").as_int(1));
        eng.moe_offload_active = eo.at_or_null("moe_offload_active").as_bool(false);
        eng.moe_cache_bytes = static_cast<size_t>(std::max<int64_t>(0, eo.at_or_null("moe_cache_bytes").as_int(0)));
        eng.moe_cache_bias = static_cast<float>(std::max(0.0, eo.at_or_null("moe_cache_bias").as_double(0.0)));
        eng.moe_quant = eo.at_or_null("moe_quant").as_string_or("none");
        eng.dense_quant = eo.at_or_null("dense_quant").as_string_or("none");
        eng.mtp_enabled = eo.at_or_null("mtp_enabled").as_bool(false);
        eng.spec_ngram = eo.at_or_null("spec_ngram").as_bool(false);
        eng.draft_model_enabled = eo.at_or_null("draft_model_enabled").as_bool(false);
        eng.total_requests = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_requests").as_int(0)));
        eng.total_prompt_tokens = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_prompt_tokens").as_int(0)));
        eng.total_cached_tokens = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_cached_tokens").as_int(0)));
        eng.total_disk_kv_hits = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_disk_kv_hits").as_int(0)));
        eng.total_radix_hits = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_radix_hits").as_int(0)));
        eng.total_completion_tokens = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_completion_tokens").as_int(0)));
        eng.total_drafted_tokens = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_drafted_tokens").as_int(0)));
        eng.total_accepted_draft_tokens = static_cast<uint64_t>(std::max<int64_t>(0, eo.at_or_null("total_accepted_draft_tokens").as_int(0)));
        eng.last_prefill_tps = eo.at_or_null("last_prefill_tps").as_double(0.0);
        eng.last_prefill_ms = eo.at_or_null("last_prefill_ms").as_double(0.0);
        eng.last_decode_tps = eo.at_or_null("last_decode_tps").as_double(0.0);

        for (const auto& sv : eo.at_or_null("slots").as_array()) {
            if (sv.is_object()) eng.slots.push_back(slot_from_json(sv));
        }
        for (const auto& dv : eo.at_or_null("disk_kv_list").as_array()) {
            if (!dv.is_object()) continue;
            DiskKvEntrySummary ds;
            ds.filename = dv.at_or_null("filename").as_string_or("");
            ds.token_count = static_cast<size_t>(std::max<int64_t>(0, dv.at_or_null("token_count").as_int(0)));
            ds.file_bytes = static_cast<uint64_t>(std::max<int64_t>(0, dv.at_or_null("file_bytes").as_int(0)));
            ds.is_hybrid_recurrent = dv.at_or_null("is_hybrid_recurrent").as_bool(false);
            eng.disk_kv_list.push_back(std::move(ds));
        }
    }

    for (const auto& mv : val.at_or_null("models").as_array()) {
        if (!mv.is_object()) continue;
        ModelSummary ms;
        ms.id = mv.at_or_null("id").as_string_or("");
        ms.architecture = mv.at_or_null("architecture").as_string_or("");
        ms.format = mv.at_or_null("format").as_string_or("");
        ms.quantization = mv.at_or_null("quantization").as_string_or("");
        ms.max_context_tokens = static_cast<uint32_t>(std::max<int64_t>(0, mv.at_or_null("max_context_tokens").as_int(0)));
        ms.weight_bytes = static_cast<uint64_t>(std::max<int64_t>(0, mv.at_or_null("weight_bytes").as_int(0)));
        ms.loaded = mv.at_or_null("loaded").as_bool(false);
        ms.path = mv.at_or_null("path").as_string_or("");
        snap.models.push_back(std::move(ms));
    }

    for (const auto& rv : val.at_or_null("recent_requests").as_array()) {
        if (!rv.is_object()) continue;
        RequestLogEntry r;
        r.id = static_cast<uint64_t>(std::max<int64_t>(0, rv.at_or_null("id").as_int(0)));
        r.timestamp_epoch_ms = rv.at_or_null("timestamp_epoch_ms").as_int(0);
        r.method = rv.at_or_null("method").as_string_or("");
        r.path = rv.at_or_null("path").as_string_or("");
        r.model = rv.at_or_null("model").as_string_or("");
        r.http_status = static_cast<int>(rv.at_or_null("http_status").as_int(200));
        r.prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("prompt_tokens").as_int(0)));
        r.cached_prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("cached_prompt_tokens").as_int(0)));
        r.completion_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("completion_tokens").as_int(0)));
        r.decode_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("decode_tokens").as_int(0)));
        r.thinking_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("thinking_tokens").as_int(0)));
        r.disk_kv_hit = rv.at_or_null("disk_kv_hit").as_bool(false);
        r.radix_hit = rv.at_or_null("radix_hit").as_bool(false);
        r.prefill_ms = rv.at_or_null("prefill_ms").as_double(0.0);
        r.decode_ms = rv.at_or_null("decode_ms").as_double(0.0);
        r.total_ms = rv.at_or_null("total_ms").as_double(0.0);
        r.decode_tok_per_sec = rv.at_or_null("decode_tok_per_sec").as_double(0.0);
        r.drafted_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("drafted_tokens").as_int(0)));
        r.accepted_draft_tokens = static_cast<size_t>(std::max<int64_t>(0, rv.at_or_null("accepted_draft_tokens").as_int(0)));
        r.finish_reason = rv.at_or_null("finish_reason").as_string_or("");
        r.error_summary = rv.at_or_null("error_summary").as_string_or("");
        snap.recent_requests.push_back(std::move(r));
    }

    for (const auto& hv : val.at_or_null("decode_tps_history").as_array()) {
        if (hv.is_number()) snap.decode_tps_history.push_back(hv.as_double(0.0));
    }
    for (const auto& lv : val.at_or_null("recent_logs").as_array()) {
        if (lv.is_string()) snap.recent_logs.push_back(lv.as_string());
    }

    return snap;
}

SystemMetrics SystemMetricsSampler::sample() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    if (initialized_ && (now - last_sample_time_) < std::chrono::milliseconds(1000)) {
        return cached_metrics_;
    }

    SystemMetrics m;

#if defined(__APPLE__)
    task_vm_info_data_t vm_info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) == KERN_SUCCESS) {
        m.phys_footprint_bytes = static_cast<uint64_t>(vm_info.phys_footprint);
        m.rss_bytes = static_cast<uint64_t>(vm_info.resident_size);
    }

    static const uint64_t s_mem_total = []() {
        uint64_t mem_total = 0;
        size_t sz = sizeof(mem_total);
        if (::sysctlbyname("hw.memsize", &mem_total, &sz, nullptr, 0) == 0) {
            return mem_total;
        }
        return uint64_t{0};
    }();
    m.sys_mem_total_bytes = s_mem_total;

    static const vm_size_t s_page_size = []() {
        vm_size_t page_size = 4096;
        ::host_page_size(mach_host_self(), &page_size);
        return page_size;
    }();
    vm_statistics64_data_t host_vm{};
    mach_msg_type_number_t host_count = HOST_VM_INFO64_COUNT;
    if (::host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&host_vm), &host_count) == KERN_SUCCESS) {
        uint64_t used_pages = static_cast<uint64_t>(host_vm.active_count) +
                              static_cast<uint64_t>(host_vm.wire_count) +
                              static_cast<uint64_t>(host_vm.compressor_page_count);
        m.sys_mem_used_bytes = used_pages * static_cast<uint64_t>(s_page_size);
        m.vm_swapouts_total = static_cast<uint64_t>(host_vm.swapouts);
    }

    rusage_info_v4 ru{};
    if (::proc_pid_rusage(::getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&ru)) == 0) {
        m.disk_read_bytes_total = static_cast<uint64_t>(ru.ri_diskio_bytesread);
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS process{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &process, sizeof(process))) {
        m.rss_bytes = process.WorkingSetSize;
        m.phys_footprint_bytes = m.rss_bytes;
    }
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory)) {
        m.sys_mem_total_bytes = memory.ullTotalPhys;
        m.sys_mem_used_bytes = memory.ullTotalPhys - memory.ullAvailPhys;
    }
#elif defined(__linux__)
    {
        std::ifstream statm("/proc/self/statm");
        uint64_t size_pages = 0, resident_pages = 0;
        if (statm >> size_pages >> resident_pages) {
            long ps = ::sysconf(_SC_PAGESIZE);
            uint64_t page_bytes = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ULL;
            m.rss_bytes = resident_pages * page_bytes;
            m.phys_footprint_bytes = m.rss_bytes;
        }
    }
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string line;
        uint64_t total_kb = 0, avail_kb = 0;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                iss >> total_kb;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                iss >> avail_kb;
            }
        }
        m.sys_mem_total_bytes = total_kb * 1024ULL;
        if (total_kb >= avail_kb) {
            m.sys_mem_used_bytes = (total_kb - avail_kb) * 1024ULL;
        }
    }
#endif

    if (!initialized_) {
        initialized_ = true;
        initial_swapouts_ = m.vm_swapouts_total;
        prev_disk_read_bytes_ = m.disk_read_bytes_total;
        prev_time_ = now;
        m.vm_swapouts_delta = 0;
        m.disk_read_mb_per_sec = 0.0;
    } else {
        m.vm_swapouts_delta = (m.vm_swapouts_total >= initial_swapouts_)
                                  ? (m.vm_swapouts_total - initial_swapouts_)
                                  : 0;
        double dt = std::chrono::duration<double>(now - prev_time_).count();
        if (dt >= 0.05) {
            uint64_t dbytes = (m.disk_read_bytes_total >= prev_disk_read_bytes_)
                                  ? (m.disk_read_bytes_total - prev_disk_read_bytes_)
                                  : 0;
            double inst_mb_s = (static_cast<double>(dbytes) / (1024.0 * 1024.0)) / dt;
            smoothed_read_mb_s_ = 0.5 * inst_mb_s + 0.5 * smoothed_read_mb_s_;
            prev_disk_read_bytes_ = m.disk_read_bytes_total;
            prev_time_ = now;
        }
        m.disk_read_mb_per_sec = smoothed_read_mb_s_;
    }

    last_sample_time_ = now;
    cached_metrics_ = m;
    return m;
}

void set_log_capture_enabled(bool enabled) {
    g_log_capture_enabled.store(enabled, std::memory_order_release);
}

bool is_log_capture_enabled() {
    return g_log_capture_enabled.load(std::memory_order_acquire);
}

void push_engine_log(std::string_view text) {
    if (text.empty()) return;
    std::lock_guard<std::mutex> lock(g_log_mutex);
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        if (nl == std::string_view::npos) {
            append_sanitized_line_locked(text.substr(start));
            break;
        }
        append_sanitized_line_locked(text.substr(start, nl - start));
        start = nl + 1;
    }
}

std::vector<std::string> snapshot_engine_logs(size_t max_lines) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    std::vector<std::string> out;
    if (g_log_lines.empty() || max_lines == 0) return out;
    size_t start = (g_log_lines.size() > max_lines) ? (g_log_lines.size() - max_lines) : 0;
    out.reserve(g_log_lines.size() - start);
    for (size_t i = start; i < g_log_lines.size(); ++i) {
        out.push_back(g_log_lines[i]);
    }
    return out;
}

void clear_engine_logs() {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log_lines.clear();
}

ScopedStderrCapture::ScopedStderrCapture() {
    int pipefd[2] = {-1, -1};
#ifdef _WIN32
    if (::_pipe(pipefd, 4096, _O_BINARY | _O_NOINHERIT) != 0) {
#else
    if (::pipe(pipefd) != 0) {
#endif
        return;
    }
#ifdef _WIN32
    saved_stderr_fd_ = ::_dup(STDERR_FILENO);
    if (saved_stderr_fd_ < 0) {
        ::_close(pipefd[0]);
        ::_close(pipefd[1]);
        return;
    }
    std::fflush(stderr);
    if (::_dup2(pipefd[1], STDERR_FILENO) < 0) {
        ::_close(saved_stderr_fd_);
        saved_stderr_fd_ = -1;
        ::_close(pipefd[0]);
        ::_close(pipefd[1]);
        return;
    }
    ::_close(pipefd[1]);
#else
    saved_stderr_fd_ = ::dup(STDERR_FILENO);
    if (saved_stderr_fd_ < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return;
    }
    std::fflush(stderr);
    if (::dup2(pipefd[1], STDERR_FILENO) < 0) {
        ::close(saved_stderr_fd_);
        saved_stderr_fd_ = -1;
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return;
    }
    ::close(pipefd[1]);
#endif
    pipe_read_fd_ = pipefd[0];
    active_ = true;
    set_log_capture_enabled(true);

    reader_thread_ = std::thread([rfd = pipe_read_fd_]() {
        std::string partial;
        char buf[1024];
        while (true) {
#ifdef _WIN32
            ssize_t n = ::_read(rfd, buf, sizeof(buf));
#else
            ssize_t n = ::read(rfd, buf, sizeof(buf));
#endif
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) {
                break;
            }
            partial.append(buf, static_cast<size_t>(n));
            size_t pos = 0;
            while (true) {
                size_t nl = partial.find('\n', pos);
                if (nl == std::string::npos) {
                    if (pos > 0) partial.erase(0, pos);
                    break;
                }
                push_engine_log(std::string_view(partial).substr(pos, nl - pos));
                pos = nl + 1;
            }
        }
        if (!partial.empty()) {
            push_engine_log(partial);
        }
#ifdef _WIN32
        ::_close(rfd);
#else
        ::close(rfd);
#endif
    });
}

ScopedStderrCapture::~ScopedStderrCapture() {
    set_log_capture_enabled(false);
    if (active_) {
        std::fflush(stderr);
        if (saved_stderr_fd_ >= 0) {
#ifdef _WIN32
            ::_dup2(saved_stderr_fd_, STDERR_FILENO);
            ::_close(saved_stderr_fd_);
#else
            ::dup2(saved_stderr_fd_, STDERR_FILENO);
            ::close(saved_stderr_fd_);
#endif
            saved_stderr_fd_ = -1;
        }
        if (reader_thread_.joinable()) {
            reader_thread_.join();
        }
        active_ = false;
    }
}

} // namespace phollama
