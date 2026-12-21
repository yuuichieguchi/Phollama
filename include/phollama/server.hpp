#pragma once

#include "phollama/engine.hpp"
#include "phollama/image_gen.hpp"
#include "phollama/photon.hpp"
#include "phollama/registry.hpp"
#include "phollama/sessions.hpp"
#include "phollama/skills.hpp"
#include "phollama/telemetry.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace phollama {

class ToolRuntime;

#ifdef _WIN32
using StreamHandle = std::intptr_t;
#else
using StreamHandle = int;
#endif

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string unix_socket_path; // If non-empty, listens on Unix domain socket instead of TCP
    std::string models_dir; // Directory where pulled models are stored & registered (empty = default_models_dir())
    bool stdio_mode = false;      // If true, serves HTTP/1.1 requests sequentially over stdin/stdout pipes
    bool ollama_compat = false;   // If true, also exposes /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/pull
    InferenceMode default_mode = InferenceMode::RecGen;
    uint32_t max_concurrency = 8;

    // Thinking Budget, Anthropic/OpenAI Agent Compatibility & Optional Auth
    int32_t default_reasoning_budget = -1; // -1 = unrestricted, 0 = disabled, >0 = default max thinking tokens
    bool default_answer_room = false;      // Default answer-room reservation on reasoning requests
    uint32_t default_answer_room_tokens = 0;
    bool anthropic_model_fallback = true;  // Route unregistered claude-* model names to default registered model
    std::string api_key;                   // Optional Bearer / x-api-key authentication token (empty = disabled)
    std::string cors_origin;               // Optional explicit CORS origin (empty = CORS headers disabled)
    bool enable_webui = true;              // Serve embedded Phollama Web UI at GET / and GET /ui

    // WebUI / Server Tool Calling & MCP Client
    bool enable_web_tools = true;          // Built-in web_search & web_fetch (SSRF-guarded)
    bool enable_local_tools = false;       // Opt-in local workspace tools (list_dir, read_file, write_file, edit_file, search_files)
    bool enable_shell_tool = false;        // Opt-in run_shell inside tools_workdir
    std::string tools_workdir;             // Root workspace directory for local tools (empty = cwd when enabled)
    std::string web_search_url;            // Optional SearXNG JSON endpoint (empty = DuckDuckGo HTML fallback)
    bool enable_mcp = true;                // Allow HTTP/SSE MCP server connections
    bool enable_mcp_stdio = false;         // Opt-in stdio subprocess MCP servers
    std::string mcp_config_path;           // Optional JSON config file of MCP servers to auto-load
    uint32_t tool_timeout_ms = 30000;      // Timeout for web, shell, and MCP calls
    size_t tool_max_output_bytes = 65536;  // Max response bytes returned by any tool
    bool allow_private_web_urls_for_test = false; // Internal test-only bypass for loopback fixtures
    bool enable_update_check = true;       // Background version check for /v1/update and Web UI
    bool enable_entity_grounding = true;   // F2: suffix-automaton grounded edit-tool arguments (needs local tools)
    bool enable_speculative_tools = true;  // F3: PASTE/SWAN read-only tool speculation + next-turn KV pre-prefill
    std::string update_check_url;          // Optional override URL for update check (empty = GitHub Releases)

    // Disk sessions, context compaction, image generation, skills & safety gate
    std::string sessions_dir;              // Directory for disk-persisted sessions (empty = ~/.phollama/sessions)
    bool auto_compact = false;             // Automatically compact long chat prompts above threshold
    float compact_threshold = 0.85f;       // Fraction of context size triggering auto-compaction
    std::string compaction_reasoning_effort = "off"; // off | low | medium | high
    ImageGenConfig image_gen;              // Optional external sd-cli / diffusion backend
    std::string skills_dir;                // Explicit SKILL.md directory override
    bool enable_skills = true;             // Discover SKILL.md catalogs
    bool auto_skills = false;              // Automatically inject matched skills into chat system context
    std::string safety_gate_path;          // Optional external safety gate script/binary (--safety-gate)
    uint32_t safety_gate_timeout_ms = 5000;
};

class HttpServer {
public:
    HttpServer(ModelRegistry& registry, ServerConfig cfg);
    HttpServer(const PhotonEngine& engine, ServerConfig cfg);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    void bind_listener();
    void run();
    bool serve_stream(StreamHandle in_fd, StreamHandle out_fd, bool keep_alive = false) const;
    void stop();

    // Async-signal-safe: safe to call from a POSIX signal handler (SIGINT/SIGTERM).
    void request_stop_async_safe() noexcept;

    uint16_t bound_port() const { return bound_port_; }
    const std::string& unix_socket_path() const { return cfg_.unix_socket_path; }
    std::string endpoint_description() const;
    bool is_stop_requested() const noexcept { return stop_requested_.load(std::memory_order_acquire); }

    ServerTelemetrySnapshot telemetry_snapshot() const;
    void clear_all_prefix_caches() const;
    void cancel_active_inference() const;

private:
    // F3: next-turn KV pre-prefill (runs only while no foreground generation is active).
    struct PrePrefillJob {
        std::weak_ptr<InferenceEngine> engine;
        std::vector<ChatMessage> base_messages;
        JsonArray tools;
        std::string assistant_content;
        JsonArray tool_calls;
        SamplingParams base_sp;
    };
    void schedule_next_turn_kv_pre_prefill(const std::shared_ptr<InferenceEngine>& engine,
                                           const std::vector<ChatMessage>& messages,
                                           const JsonArray& tools,
                                           const SamplingParams& sp,
                                           const std::string& gen_text,
                                           bool prompt_opens_think) const;
    void pre_prefill_worker_loop() const;
    void run_pre_prefill_job(PrePrefillJob& job) const;
    void stop_pre_prefill_worker() const;

    mutable std::atomic<uint32_t> active_foreground_generations_{0};
    mutable std::mutex pre_prefill_mutex_;
    mutable std::condition_variable pre_prefill_cv_;
    mutable std::shared_ptr<std::atomic<bool>> active_pre_prefill_cancel_;
    mutable std::unique_ptr<PrePrefillJob> pending_pre_prefill_;
    mutable bool pre_prefill_stop_ = false;
    mutable std::thread pre_prefill_thread_;

    struct WorkerEntry {
        StreamHandle client_fd = -1;
        std::atomic<bool> finished{false};
        std::thread thread;
    };

    void record_request_telemetry(std::string method,
                                  std::string path,
                                  std::string model,
                                  int http_status,
                                  const GenerationStats& stats,
                                  double total_ms,
                                  std::string finish_reason,
                                  std::string error_summary = "") const;

    void init_wake_pipe();
    void close_wake_pipe();
    void close_listener();
    void reap_finished_workers();
    void shutdown_active_clients();
    void join_all_workers();

    std::unique_ptr<ModelRegistry> owned_registry_;
    ModelRegistry& registry_;
    ServerConfig cfg_;
    std::mutex listener_mutex_;
    StreamHandle listen_fd_ = -1;
    bool unix_socket_bound_ = false;
    uint16_t bound_port_ = 0;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> ever_ran_{false};
    int wake_read_fd_ = -1;
    std::atomic<int> wake_write_fd_{-1};
    mutable std::mutex workers_mutex_;
    std::vector<std::unique_ptr<WorkerEntry>> workers_;

    std::chrono::steady_clock::time_point start_time_;
    mutable std::atomic<uint32_t> active_connections_{0};
    mutable std::mutex telemetry_mutex_;
    mutable std::deque<RequestLogEntry> recent_requests_;
    mutable std::deque<double> decode_tps_history_;
    mutable std::atomic<uint64_t> next_request_id_{1};
    mutable std::mutex transient_engines_mutex_;
    mutable std::vector<std::weak_ptr<InferenceEngine>> transient_engines_;
    mutable SystemMetricsSampler sys_sampler_;
    std::unique_ptr<ToolRuntime> tool_runtime_;
    std::unique_ptr<SessionStore> session_store_;
    SkillCatalog skill_catalog_;

    struct UpdateCacheState {
        bool checked = false;
        bool checking = false;
        bool update_available = false;
        std::string latest_version;
        std::string release_url;
        std::string error;
        std::chrono::steady_clock::time_point last_checked{};
    };
    JsonValue get_update_status_json(bool force_refresh = false) const;
    mutable std::mutex update_mutex_;
    mutable UpdateCacheState update_cache_;
    mutable std::thread update_thread_;
};

} // namespace phollama
