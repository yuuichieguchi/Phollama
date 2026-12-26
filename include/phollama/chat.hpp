#pragma once

#include "phollama/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

struct RemoteChatConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string socket_path;
    std::string api_key;
    std::string model;
    std::string session_id;
    std::string remote_label;
    bool resume_latest = false;
    bool prefer_detached_runs = true;

    std::string endpoint_description() const;
};

struct ChatSessionInfo {
    std::string id;
    std::string title;
    std::string model;
    std::string run_status; // "idle", "running", "waiting_approval"
    std::string active_run_id;
    size_t message_count = 0;
};

struct ChatSessionOptions {
    std::string system_prompt;
    SamplingParams sampling;
    bool show_thinking = true;
    bool show_stats = true;
    bool use_color = true;
    bool interactive_tty = false;
};

struct ChatTurnStats {
    std::string backend;
    std::string architecture;
    bool is_photon = false;
    InferenceMode mode = InferenceMode::RecGen;
    size_t prompt_tokens = 0;
    size_t cached_prompt_tokens = 0;
    size_t completion_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double tokens_per_sec = 0.0;
    bool radix_cache_hit = false;
    bool disk_kv_cache_hit = false;
    std::string kv_cache_type_k;
    std::string kv_cache_type_v;
    size_t global_kv_bytes = 0;
    size_t local_kv_bytes = 0;
    double kv_reduction_ratio = 1.0;
    size_t drafted_tokens = 0;
    size_t accepted_draft_tokens = 0;
    size_t thinking_tokens = 0;
    bool thinking_budget_forced_close = false;
    std::string finish_reason;
    bool cancelled = false;
};

struct ChatTurnResult {
    std::string content;
    std::string reasoning;
    ChatTurnStats stats;
    bool cancelled = false;
    std::string error;
};

struct ChatStreamCallbacks {
    std::function<void(std::string_view)> on_reasoning;
    std::function<void(std::string_view)> on_content;
    std::function<void()> on_think_end;
};

class ThinkStreamSplitter {
public:
    explicit ThinkStreamSplitter(bool starts_in_think = false);

    void feed(std::string_view piece, const ChatStreamCallbacks& cb);
    void finish(const ChatStreamCallbacks& cb);

private:
    void emit_content(std::string_view text, const ChatStreamCallbacks& cb);

    bool in_think_ = false;
    bool just_entered_think_ = false;
    bool just_exited_think_ = false;
    std::string buf_;
};

class SseLineParser {
public:
    void feed(std::string_view chunk, const std::function<void(std::string_view data)>& on_data);
    void finish(const std::function<void(std::string_view data)>& on_data);

private:
    void process_line(std::string_view line, const std::function<void(std::string_view data)>& on_data);

    std::string buf_;
};

class ChatBackend {
public:
    virtual ~ChatBackend() = default;

    virtual std::string display_label() const = 0;
    virtual std::string current_model() const = 0;
    virtual bool supports_model_switch() const { return false; }
    virtual std::vector<std::string> list_models(std::string& err_out) {
        err_out.clear();
        std::string cur = current_model();
        return cur.empty() ? std::vector<std::string>{} : std::vector<std::string>{cur};
    }
    virtual bool switch_model(const std::string& model_id, std::string& err_out) {
        (void)model_id;
        err_out = "Model switching is only supported when attached to `Phollama serve`.";
        return false;
    }
    virtual bool clear_cache(std::string& err_out) = 0;
    virtual bool supports_detached_sessions() const { return false; }
    virtual std::string active_session_id() const { return {}; }
    virtual void set_active_session_id(const std::string&) {}
    virtual bool resume_latest_requested() const { return false; }
    virtual std::vector<ChatSessionInfo> list_sessions(std::string& err_out) {
        err_out = "Sessions are only supported when attached to `Phollama serve`.";
        return {};
    }
    virtual bool load_session(const std::string& session_id,
                              std::vector<ChatMessage>& out_history,
                              std::string& out_run_status,
                              std::string& out_run_id,
                              std::string& err_out) {
        (void)session_id;
        (void)out_history;
        (void)out_run_status;
        (void)out_run_id;
        err_out = "Sessions are only supported when attached to `Phollama serve`.";
        return false;
    }
    virtual ChatTurnResult attach_session_events(
        const std::string& session_id,
        const std::string& run_id,
        const ChatStreamCallbacks& cb,
        std::shared_ptr<std::atomic<bool>> cancel_flag) {
        (void)session_id;
        (void)run_id;
        (void)cb;
        (void)cancel_flag;
        ChatTurnResult r;
        r.error = "Detached session streaming is not supported on this backend.";
        return r;
    }
    virtual bool approve_pending_tool(bool approved, std::string& err_out) {
        (void)approved;
        err_out = "Tool approval is only supported on detached server sessions.";
        return false;
    }
    virtual ChatTurnResult generate_turn(
        const std::vector<ChatMessage>& history,
        const SamplingParams& sp,
        const ChatStreamCallbacks& cb,
        std::shared_ptr<std::atomic<bool>> cancel_flag) = 0;
};

std::unique_ptr<ChatBackend> make_local_chat_backend(InferenceEngine& engine);
std::unique_ptr<ChatBackend> make_remote_chat_backend(const RemoteChatConfig& cfg);

std::string format_chat_turn_stats(const ChatTurnStats& st);

enum class ChatLineStatus {
    Submitted,
    Interrupted,
    Eof,
};

struct ChatLineEditorState {
    std::string buf;
    size_t cursor = 0;
    std::vector<std::string> history;
    size_t history_idx = 0;
    std::string draft_backup;
    bool in_bracketed_paste = false;
};

bool chat_line_editor_apply_bytes(ChatLineEditorState& st,
                                  std::string& pending_in,
                                  ChatLineStatus& status_out,
                                  bool allow_incomplete_esc = false);

int run_chat_repl(ChatBackend& backend,
                  ChatSessionOptions opts,
                  std::istream& in = std::cin,
                  std::ostream& out = std::cout,
                  std::ostream& err = std::cerr);

} // namespace phollama
