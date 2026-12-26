#pragma once

#include "phollama/engine.hpp"
#include "phollama/json.hpp"
#include "phollama/registry.hpp"
#include "phollama/server.hpp"
#include "phollama/sessions.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace phollama {

class ToolRuntime;

enum class SessionRunStatus {
    Idle,
    Running,
    WaitingApproval,
    Completed,
    Cancelled,
    Error,
};

std::string session_run_status_name(SessionRunStatus st);

struct SessionRunSummary {
    std::string run_id;
    std::string session_id;
    SessionRunStatus status = SessionRunStatus::Idle;
    std::string model;
    std::string request_id;
    bool in_think = false;
    bool think_closed = false;
    std::string pending_tool_call_id;
    std::string pending_tool_name;
    uint64_t last_seq = 0;
    int64_t created_at_ms = 0;
    int64_t updated_at_ms = 0;
    std::string error;
};

JsonObject session_run_summary_to_json(const SessionRunSummary& s);

struct SessionRunParams {
    std::string session_id;
    std::string title;
    std::string model;
    std::string system_prompt;
    bool has_messages_override = false;
    JsonArray messages_override;
    bool has_append_user_message = false;
    JsonObject append_user_message;
    SamplingParams sampling;
    bool has_explicit_temperature = false;
    bool has_explicit_top_p = false;
    bool has_explicit_top_k = false;
    bool has_explicit_min_p = false;
    bool has_explicit_repeat_penalty = false;
    bool has_explicit_presence_penalty = false;
    bool has_explicit_frequency_penalty = false;
    bool auto_compact = false;
    std::string compaction_reasoning_effort = "off";
    bool verify_code = false;
    bool tools_enabled = false;
    std::vector<std::string> enabled_tools;
    std::map<std::string, std::string> tool_policies; // name -> "auto" | "ask"
    uint32_t max_tool_steps = 16;
    bool skip_initial_assistant_if_waiting = false;
};

struct SessionRunHooks {
    std::function<void(int delta)> on_foreground_gen_delta;
    std::function<void(const std::string& req_id,
                       const std::string& model,
                       const std::shared_ptr<std::atomic<bool>>& cancel_flag,
                       const std::shared_ptr<LiveRequestControl>& live_control)> register_stream;
    std::function<void(const std::string& req_id)> unregister_stream;
    std::function<void(std::string method,
                       std::string path,
                       std::string model,
                       int http_status,
                       const GenerationStats& stats,
                       double total_ms,
                       std::string finish_reason,
                       std::string error_summary)> record_telemetry;
};

class SessionRunManager {
public:
    SessionRunManager(ModelRegistry& registry,
                      SessionStore& session_store,
                      ToolRuntime* tool_runtime,
                      const ServerConfig& cfg,
                      SessionRunHooks hooks = {});
    ~SessionRunManager();

    SessionRunManager(const SessionRunManager&) = delete;
    SessionRunManager& operator=(const SessionRunManager&) = delete;

    // Starts a detached server-side run for params.session_id.
    // Returns false with http_status_out == 409 if an active run already exists (I1).
    bool start_run(SessionRunParams params,
                   SessionRunSummary& out,
                   std::string& err_out,
                   int& http_status_out);

    // Explicit cancel of the active run for session_id (optionally scoped to run_id).
    bool cancel_run(const std::string& session_id,
                    const std::string& run_id,
                    std::string& err_out);

    // Approve or deny a pending tool call on a waiting_approval run.
    bool approve_tool_call(const std::string& session_id,
                           const std::string& tool_call_id,
                           bool approved,
                           std::string& err_out);

    // Lookup current/most-recent run summary for a session.
    bool get_session_status(const std::string& session_id, SessionRunSummary& out) const;

    // List all active runs keyed by session_id.
    std::unordered_map<std::string, SessionRunSummary> active_summaries() const;

    // Return live in-memory SessionRecord snapshot if an active run exists for session_id.
    bool get_live_session_record(const std::string& session_id,
                                 SessionRecord& out_rec,
                                 SessionRunSummary& out_summary) const;

    // Stream SSE events for a session run starting after `after_seq`.
    // Client socket write errors simply detach WITHOUT cancelling the run (I2).
    // Returns false only if no in-memory run exists for (session_id, run_id).
    bool stream_events_sse(const std::string& session_id,
                           const std::string& run_id,
                           uint64_t after_seq,
                           StreamHandle out_fd,
                           const std::atomic<bool>& server_stop_flag,
                           std::string_view cors_origin) const;

    // Stop and join all background run threads cleanly (called on HttpServer shutdown).
    void stop_all();

private:
    struct RunEvent {
        uint64_t seq = 0;
        std::string type;
        std::string json_line; // pre-serialized JSON object (without "data: " prefix or trailing "\n\n")
        size_t approx_bytes = 0;
    };

    struct RunContext {
        std::string run_id;
        std::string session_id;
        SessionRunParams params;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        std::shared_ptr<LiveRequestControl> live_control;

        mutable std::mutex mtx;
        std::condition_variable cv;
        SessionRunSummary summary;
        SessionRecord record;
        std::deque<RunEvent> events;
        uint64_t base_seq = 0;
        uint64_t last_seq = 0;
        size_t events_bytes = 0;
        bool approval_decided = false;
        bool approval_granted = false;
        std::string approval_target_tc_id;
        bool finished = false;
        std::thread worker;
    };

    static int64_t now_epoch_ms();
    static bool is_active_status(SessionRunStatus st);
    std::string generate_run_id();
    void append_event_locked(RunContext& ctx, const std::string& type, JsonObject payload);
    void persist_record_snapshot(RunContext& ctx);
    void finalize_run_locked(RunContext& ctx, SessionRunStatus status, const std::string& err);
    void execute_run_loop(std::shared_ptr<RunContext> ctx);
    void prune_completed_runs_locked();
    void join_detached_workers();

    ModelRegistry& registry_;
    SessionStore& session_store_;
    ToolRuntime* tool_runtime_;
    const ServerConfig& cfg_;
    SessionRunHooks hooks_;

    std::atomic<uint64_t> run_seq_{1};
    std::atomic<bool> shutting_down_{false};

    mutable std::mutex mgr_mtx_;
    std::unordered_map<std::string, std::shared_ptr<RunContext>> runs_by_id_;
    std::unordered_map<std::string, std::string> active_by_session_;
    std::unordered_map<std::string, std::string> latest_by_session_;
    std::deque<std::string> completed_order_;
    std::vector<std::thread> retired_workers_;
};

} // namespace phollama
