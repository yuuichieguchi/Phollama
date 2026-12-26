#include "phollama/security.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

#if defined(__APPLE__)
#include <stdlib.h>
#endif

namespace phollama {

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

std::string extract_hostname(std::string_view host_hdr) {
    std::string s = trim_ascii(host_hdr);
    if (s.empty()) return "";
    if (s.front() == '[') {
        size_t close = s.find(']');
        if (close != std::string::npos) {
            return to_lower_ascii(s.substr(1, close - 1));
        }
        return to_lower_ascii(s);
    }
    size_t colon = s.rfind(':');
    if (colon != std::string::npos && s.find(':') == colon) {
        return to_lower_ascii(s.substr(0, colon));
    }
    return to_lower_ascii(s);
}

std::string escape_prom_label(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else out.push_back(c);
    }
    return out;
}

} // namespace

std::string generate_api_key() {
    std::array<uint8_t, 16> raw{};
#if defined(__APPLE__)
    ::arc4random_buf(raw.data(), raw.size());
#else
    bool filled = false;
    {
        std::ifstream ur("/dev/urandom", std::ios::binary);
        if (ur.good()) {
            ur.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            filled = (ur.gcount() == static_cast<std::streamsize>(raw.size()));
        }
    }
    if (!filled) {
        std::random_device rd;
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = static_cast<uint8_t>(rd() & 0xFFu);
        }
    }
#endif
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(4 + raw.size() * 2);
    out += "phk_";
    for (uint8_t b : raw) {
        out.push_back(kHex[(b >> 4) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

bool constant_time_equals(const std::string& a, const std::string& b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(ca ^ cb));
    }
    return diff == 0u;
}

bool is_loopback_host(const std::string& host) {
    const std::string h = extract_hostname(host);
    return h == "127.0.0.1" || h == "localhost" || h == "::1";
}

bool is_allowed_host_header(const std::string& host_header,
                            const std::string& bound_host,
                            uint16_t bound_port) {
    (void)bound_port;
    const std::string trimmed = trim_ascii(host_header);
    if (trimmed.empty()) return true; // HTTP/1.0 or unix-socket local clients

    const std::string req_host = extract_hostname(trimmed);
    if (req_host.empty()) return false;
    if (req_host == "localhost" || req_host == "127.0.0.1" || req_host == "::1") {
        return true;
    }

    const std::string bhost = extract_hostname(bound_host);
    if (bhost == "0.0.0.0" || bhost == "::" || bhost == "*") {
        return true;
    }
    if (!bhost.empty() && req_host == bhost) {
        return true;
    }
    return false;
}

std::string sanitize_cors_origin(const std::string& request_origin,
                                 const std::string& allowed_cors_origin) {
    const std::string allowed = trim_ascii(allowed_cors_origin);
    if (allowed.empty()) return "";
    if (allowed == "*") return "*";

    const std::string req = trim_ascii(request_origin);
    if (req.empty()) return "";

    size_t start = 0;
    while (start <= allowed.size()) {
        size_t comma = allowed.find(',', start);
        std::string_view token = (comma == std::string::npos)
            ? std::string_view(allowed).substr(start)
            : std::string_view(allowed).substr(start, comma - start);
        if (trim_ascii(token) == req) {
            return req;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return "";
}

std::string format_prometheus_metrics(const ServerTelemetrySnapshot& snap) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);

    const std::string model_lbl = escape_prom_label(
        snap.engine.model_name.empty() ? snap.default_model : snap.engine.model_name);
    const std::string ver_lbl = escape_prom_label(snap.version);

    oss << "# HELP phollama_info Phollama server build information.\n"
        << "# TYPE phollama_info gauge\n"
        << "phollama_info{version=\"" << ver_lbl << "\",model=\"" << model_lbl << "\"} 1\n"
        << "# HELP phollama_uptime_seconds Server uptime in seconds.\n"
        << "# TYPE phollama_uptime_seconds gauge\n"
        << "phollama_uptime_seconds " << snap.uptime_sec << "\n"
        << "# HELP phollama_active_connections Active HTTP connections.\n"
        << "# TYPE phollama_active_connections gauge\n"
        << "phollama_active_connections " << snap.active_http_connections << "\n"
        << "# HELP phollama_models_registered Registered model count.\n"
        << "# TYPE phollama_models_registered gauge\n"
        << "phollama_models_registered " << snap.models_registered << "\n"
        << "# HELP phollama_models_loaded Loaded model count.\n"
        << "# TYPE phollama_models_loaded gauge\n"
        << "phollama_models_loaded " << snap.models_loaded << "\n"
        << "# HELP phollama_slots_total Total configured inference slots.\n"
        << "# TYPE phollama_slots_total gauge\n"
        << "phollama_slots_total " << snap.engine.n_slots << "\n"
        << "# HELP phollama_slots_active Currently active inference slots.\n"
        << "# TYPE phollama_slots_active gauge\n"
        << "phollama_slots_active " << snap.engine.active_slots << "\n"
        << "# HELP phollama_requests_total Total completed inference requests.\n"
        << "# TYPE phollama_requests_total counter\n"
        << "phollama_requests_total " << snap.engine.total_requests << "\n"
        << "# HELP phollama_prompt_tokens_total Total prompt tokens processed.\n"
        << "# TYPE phollama_prompt_tokens_total counter\n"
        << "phollama_prompt_tokens_total " << snap.engine.total_prompt_tokens << "\n"
        << "# HELP phollama_cached_tokens_total Total prompt tokens served from KV cache.\n"
        << "# TYPE phollama_cached_tokens_total counter\n"
        << "phollama_cached_tokens_total " << snap.engine.total_cached_tokens << "\n"
        << "# HELP phollama_completion_tokens_total Total generated completion tokens.\n"
        << "# TYPE phollama_completion_tokens_total counter\n"
        << "phollama_completion_tokens_total " << snap.engine.total_completion_tokens << "\n"
        << "# HELP phollama_radix_cache_hits_total Total in-memory Radix KV cache hits.\n"
        << "# TYPE phollama_radix_cache_hits_total counter\n"
        << "phollama_radix_cache_hits_total " << snap.engine.total_radix_hits << "\n"
        << "# HELP phollama_disk_kv_cache_hits_total Total persistent disk KV cache hits.\n"
        << "# TYPE phollama_disk_kv_cache_hits_total counter\n"
        << "phollama_disk_kv_cache_hits_total " << snap.engine.total_disk_kv_hits << "\n"
        << "# HELP phollama_kv_spill_writes_total Total evicted session KV snapshots written to spill store.\n"
        << "# TYPE phollama_kv_spill_writes_total counter\n"
        << "phollama_kv_spill_writes_total " << snap.engine.kv_spill_writes << "\n"
        << "# HELP phollama_kv_spill_reads_total Total session KV snapshots restored from spill store.\n"
        << "# TYPE phollama_kv_spill_reads_total counter\n"
        << "phollama_kv_spill_reads_total " << snap.engine.kv_spill_reads << "\n"
        << "# HELP phollama_kv_spill_bytes Current bytes stored in active KV spill directory.\n"
        << "# TYPE phollama_kv_spill_bytes gauge\n"
        << "phollama_kv_spill_bytes " << snap.engine.kv_spill_bytes << "\n"
        << "# HELP phollama_vkv_nvme_bytes Current cold bytes in NVMe Virtual KV store.\n"
        << "# TYPE phollama_vkv_nvme_bytes gauge\n"
        << "phollama_vkv_nvme_bytes " << snap.engine.vkv_nvme_bytes << "\n"
        << "# HELP phollama_vkv_cold_blocks Current live cold blocks in NVMe Virtual KV store.\n"
        << "# TYPE phollama_vkv_cold_blocks gauge\n"
        << "phollama_vkv_cold_blocks " << snap.engine.vkv_cold_blocks << "\n"
        << "# HELP phollama_vkv_refresh_hits_total Adaptive Jaccard working-set cache hits.\n"
        << "# TYPE phollama_vkv_refresh_hits_total counter\n"
        << "phollama_vkv_refresh_hits_total " << snap.engine.vkv_refresh_hits << "\n"
        << "# HELP phollama_vkv_refresh_misses_total Adaptive Jaccard delta-fetch refreshes.\n"
        << "# TYPE phollama_vkv_refresh_misses_total counter\n"
        << "phollama_vkv_refresh_misses_total " << snap.engine.vkv_refresh_misses << "\n"
        << "# HELP phollama_vision_enabled Whether a vision projector (mmproj) is loaded (1/0).\n"
        << "# TYPE phollama_vision_enabled gauge\n"
        << "phollama_vision_enabled " << (snap.engine.vision_enabled ? 1 : 0) << "\n"
        << "# HELP phollama_active_gpu_count Number of active GPU devices used by the loaded engine.\n"
        << "# TYPE phollama_active_gpu_count gauge\n"
        << "phollama_active_gpu_count " << snap.engine.active_gpu_count << "\n"
        << "# HELP phollama_last_prefill_tokens_per_second Last measured prefill speed in tok/s.\n"
        << "# TYPE phollama_last_prefill_tokens_per_second gauge\n"
        << "phollama_last_prefill_tokens_per_second " << snap.engine.last_prefill_tps << "\n"
        << "# HELP phollama_last_decode_tokens_per_second Last measured decode speed in tok/s.\n"
        << "# TYPE phollama_last_decode_tokens_per_second gauge\n"
        << "phollama_last_decode_tokens_per_second " << snap.engine.last_decode_tps << "\n"
        << "# HELP phollama_speculative_acceptance_ratio Speculative decoding draft acceptance ratio (0..1).\n"
        << "# TYPE phollama_speculative_acceptance_ratio gauge\n"
        << "phollama_speculative_acceptance_ratio "
        << (snap.engine.total_drafted_tokens > 0
                ? (static_cast<double>(snap.engine.total_accepted_draft_tokens) /
                   static_cast<double>(snap.engine.total_drafted_tokens))
                : 0.0)
        << "\n"
        << "# HELP phollama_process_memory_bytes Process physical memory footprint in bytes.\n"
        << "# TYPE phollama_process_memory_bytes gauge\n"
        << "phollama_process_memory_bytes " << snap.system.phys_footprint_bytes << "\n"
        << "# HELP phollama_process_rss_bytes Process resident set size in bytes.\n"
        << "# TYPE phollama_process_rss_bytes gauge\n"
        << "phollama_process_rss_bytes " << snap.system.rss_bytes << "\n"
        << "# HELP phollama_vm_swapouts_delta System VM swapout delta since server start.\n"
        << "# TYPE phollama_vm_swapouts_delta counter\n"
        << "phollama_vm_swapouts_delta " << snap.system.vm_swapouts_delta << "\n";

    return oss.str();
}

} // namespace phollama
