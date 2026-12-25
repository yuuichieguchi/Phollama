#pragma once

#include "phollama/json.hpp"
#include "phollama/mcp.hpp"
#include "phollama/server.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace phollama {

struct ToolDefinition {
    std::string name;
    std::string display_name;
    std::string description;
    std::string category; // "web", "local_read", "local_write", "local_exec", "mcp"
    std::string source;   // "builtin" or "mcp:<id>"
    bool requires_approval = false;
    bool enabled = true;
    std::string disabled_reason;
    JsonObject parameters;
};

struct ToolImageOutput {
    std::string mime_type = "image/png";
    std::string data_base64;
};

struct ToolExecutionResult {
    bool ok = false;
    std::string content;
    std::string error;
    int http_status = 200; // 200 on execution outcome, 400/403/404 on request/policy rejection
    double duration_ms = 0.0;
    bool truncated = false;
    std::vector<ToolImageOutput> images;
};

// Pure helpers exposed for unit testing.
bool is_ssrf_blocked_ip(const std::string& ip_str);

// Workspace inspection helpers built on the same path jail as the local file tools
// (rejects NUL bytes, '..' escapes and symlinks). Used by entity-grounded decoding.
std::filesystem::path resolve_workspace_jailed_path(const std::string& workdir_str,
                                                    const std::string& user_path,
                                                    std::string& err_out);
std::vector<std::string> list_workspace_editable_files(const std::string& workdir_str,
                                                       size_t max_files = 4096,
                                                       size_t max_file_bytes = 4 * 1024 * 1024);
bool read_workspace_text_file_exact(const std::string& workdir_str,
                                    const std::string& user_path,
                                    std::string& out_content,
                                    uint64_t* out_mtime_ns,
                                    std::string& err_out,
                                    size_t max_bytes = 4 * 1024 * 1024);
bool validate_public_http_url(const std::string& url,
                              std::string& err_out,
                              bool allow_private_for_test = false);
std::string html_to_readable_text(std::string_view html, std::string* title_out = nullptr);
JsonArray parse_duckduckgo_html_results(std::string_view html, size_t max_results);

// F3: counters for speculative (PASTE / SWAN) read-only tool execution and next-turn KV pre-prefill.
struct SpeculativeToolStats {
    uint64_t paste_enqueued = 0;
    uint64_t paste_hits = 0;
    uint64_t paste_rejected_unsafe = 0;
    uint64_t swan_prefetches = 0;
    uint64_t swan_hits = 0;
    uint64_t kv_pre_prefills = 0;
    uint64_t kv_pre_prefill_aborts = 0;
};

struct SafetyGateVerdict {
    std::string decision = "allow"; // allow | readonly | require_approval | deny
    std::string reason;
    bool ok = true; // false when gate execution failed (fail-closed)
};

// Invoke an external safety gate executable/script with JSON on stdin and parse {decision, reason}.
SafetyGateVerdict run_safety_gate_process(const std::string& gate_path,
                                          const std::string& tool_name,
                                          const JsonObject& args,
                                          const std::string& workdir,
                                          const std::string& category,
                                          uint32_t timeout_ms);

class ToolRuntime {
public:
    explicit ToolRuntime(const ServerConfig& cfg);
    ~ToolRuntime();

    ToolRuntime(const ToolRuntime&) = delete;
    ToolRuntime& operator=(const ToolRuntime&) = delete;

    JsonValue list_tools_json() const;
    ToolExecutionResult execute_tool(const std::string& name, const JsonValue& arguments_val);

    JsonValue list_mcp_servers_json() const;
    McpServerStatus add_mcp_server(const JsonValue& body);
    McpServerStatus refresh_mcp_server(const std::string& id);
    bool remove_mcp_server(const std::string& id);

    // F3: hard safety gate. True only for side-effect-free tools (built-in read-only tools and MCP
    // tools annotated readOnlyHint=true without destructiveHint). Never true for write_file,
    // edit_file, run_shell or non-read-only MCP tools.
    bool is_speculatable_readonly_tool(const std::string& name) const;
    // PASTE: start a read-only tool in the background as soon as its arguments are final.
    void speculate_readonly_tool(const std::string& name, const JsonValue& arguments_val);
    // SWAN: widely pre-load a referenced workspace file (or directory listing) into memory.
    void speculate_swan_path(const std::string& candidate_path);
    bool wait_for_speculated_result(const std::string& name,
                                    const JsonValue& arguments_val,
                                    uint32_t max_wait_ms,
                                    ToolExecutionResult& out);
    void record_kv_pre_prefill(bool aborted);
    SpeculativeToolStats speculative_stats() const;

private:
    ToolExecutionResult exec_web_fetch(const JsonObject& args);
    ToolExecutionResult exec_web_search(const JsonObject& args);
    ToolExecutionResult exec_list_dir(const JsonObject& args);
    ToolExecutionResult exec_read_file(const JsonObject& args);
    ToolExecutionResult exec_search_files(const JsonObject& args);
    ToolExecutionResult exec_write_file(const JsonObject& args);
    ToolExecutionResult exec_edit_file(const JsonObject& args);
    ToolExecutionResult exec_run_shell(const JsonObject& args);

    ToolExecutionResult dispatch_tool_object(const std::string& name, const JsonObject& args);
    SafetyGateVerdict evaluate_safety_gate(const std::string& name,
                                           const JsonObject& args,
                                           const std::string& category) const;
    void invalidate_speculative_caches();
    bool enqueue_spec_task(std::function<void()> fn);
    void spec_worker_loop();

    struct SwanFile {
        std::string canonical_path;
        uint64_t mtime_ns = 0;
        uint64_t file_size = 0;
        uint64_t epoch = 0;
        std::vector<std::string> lines;
        size_t approx_bytes = 0;
        uint64_t last_used_tick = 0;
    };
    std::shared_ptr<const SwanFile> swan_lookup(const std::filesystem::path& target);

    struct PasteEntry {
        uint64_t epoch = 0;
        bool in_flight = false;
        bool ready = false;
        ToolExecutionResult result;
        std::chrono::steady_clock::time_point created{};
        std::chrono::steady_clock::time_point ready_tp{};
    };

    std::vector<ToolDefinition> build_builtin_definitions() const;

    ServerConfig cfg_;
    std::unique_ptr<McpManager> mcp_;

    // F3 state
    std::atomic<uint64_t> mutation_epoch_{1};
    mutable std::mutex paste_mu_;
    std::condition_variable paste_cv_;
    std::map<std::string, PasteEntry> paste_cache_;
    std::mutex swan_mu_;
    std::map<std::string, std::shared_ptr<SwanFile>> swan_cache_;
    std::set<std::string> swan_inflight_;
    uint64_t swan_tick_ = 0;
    size_t swan_bytes_ = 0;
    std::mutex spec_q_mu_;
    std::condition_variable spec_q_cv_;
    std::deque<std::function<void()>> spec_q_;
    bool spec_stop_ = false;
    std::vector<std::thread> spec_workers_;
    std::atomic<uint64_t> paste_enqueued_{0};
    std::atomic<uint64_t> paste_hits_{0};
    std::atomic<uint64_t> paste_rejected_unsafe_{0};
    std::atomic<uint64_t> swan_prefetches_{0};
    std::atomic<uint64_t> swan_hits_{0};
    std::atomic<uint64_t> kv_pre_prefills_{0};
    std::atomic<uint64_t> kv_pre_prefill_aborts_{0};
};

} // namespace phollama
