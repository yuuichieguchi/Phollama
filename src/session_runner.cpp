#include "phollama/session_runner.hpp"

#include "phollama/chat.hpp"
#include "phollama/tools.hpp"
#include "socket_io.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace phollama {

namespace {

constexpr size_t kMaxEventBufferBytes = 4ULL * 1024ULL * 1024ULL;
constexpr size_t kMaxCompletedRunsRetained = 32;
constexpr const char* kCorsAllowHeadersLocal =
    "Content-Type, Authorization, X-Api-Key, Anthropic-Version, Anthropic-Beta, OpenAI-Beta";

bool write_all_stream(StreamHandle fd, std::string_view data) {
    size_t written = 0;
    while (written < data.size()) {
        ssize_t n = stream_write(fd, data.data() + written, data.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

int base64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::vector<uint8_t> decode_base64(std::string_view b64) {
    std::vector<uint8_t> out;
    out.reserve((b64.size() * 3) / 4);
    int val = 0;
    int bits = -8;
    for (unsigned char c : b64) {
        if (c == '=' || std::isspace(c)) continue;
        int d = base64_val(c);
        if (d < 0) continue;
        val = (val << 6) + d;
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

bool decode_data_url_bytes(std::string_view url, std::vector<uint8_t>& out_bytes) {
    if (url.rfind("data:", 0) != 0) return false;
    size_t comma = url.find(',');
    if (comma == std::string_view::npos) return false;
    std::string_view meta = url.substr(5, comma - 5);
    std::string_view payload = url.substr(comma + 1);
    if (meta.find(";base64") != std::string_view::npos) {
        out_bytes = decode_base64(payload);
        return !out_bytes.empty();
    }
    return false;
}

void prepare_prompt_for_thinking_local(std::string& prompt_str,
                                       SamplingParams& sp,
                                       const InferenceEngine* engine) {
    size_t last_open = prompt_str.rfind("<think>");
    size_t last_close = prompt_str.rfind("</think>");
    if (last_open != std::string::npos && (last_close == std::string::npos || last_open > last_close)) {
        if (sp.reasoning_budget_tokens == 0) {
            prompt_str += "</think>\n\n";
            sp.prompt_opens_think = false;
        } else {
            sp.prompt_opens_think = true;
        }
        return;
    }
    if (sp.reasoning_budget_tokens == 0 && engine) {
        constexpr std::string_view kChatMlAss = "<|im_start|>assistant\n";
        if (prompt_str.size() >= kChatMlAss.size() &&
            prompt_str.compare(prompt_str.size() - kChatMlAss.size(), kChatMlAss.size(), kChatMlAss) == 0 &&
            engine->metadata().chat_template_has_think &&
            engine->tokenize("<think></think>", false).size() == 2) {
            prompt_str += "<think>\n\n</think>\n\n";
        }
    }
    sp.prompt_opens_think = false;
}

std::vector<ChatMessage> build_chat_messages_from_session(const SessionRecord& rec,
                                                          const std::string& extra_system_prompt,
                                                          std::vector<MediaAttachment>& out_media,
                                                          bool& has_media_out) {
    std::vector<ChatMessage> msgs;
    out_media.clear();
    has_media_out = false;

    const std::string sys = !extra_system_prompt.empty() ? extra_system_prompt : rec.system_prompt;
    if (!sys.empty()) {
        ChatMessage sm;
        sm.role = "system";
        sm.content = sys;
        msgs.push_back(std::move(sm));
    }

    int64_t last_user_idx = -1;
    for (size_t i = 0; i < rec.messages.size(); ++i) {
        if (!rec.messages[i].is_object()) continue;
        if (rec.messages[i].at_or_null("role").as_string() == "user") {
            last_user_idx = static_cast<int64_t>(i);
        }
    }

    for (size_t i = 0; i < rec.messages.size(); ++i) {
        const auto& m = rec.messages[i];
        if (!m.is_object()) continue;
        const std::string role = m.at_or_null("role").as_string();
        if (role == "arena") {
            const auto& a = m.at_or_null("a");
            if (a.is_object() && !a.at_or_null("content").as_string().empty()) {
                ChatMessage cm;
                cm.role = "assistant";
                cm.content = a.at_or_null("content").as_string();
                msgs.push_back(std::move(cm));
            }
            continue;
        }
        if (role == "tool") {
            const std::string st = m.at_or_null("status").as_string();
            if (st == "pending_approval" || st == "running") continue;
            ChatMessage cm;
            cm.role = "tool";
            cm.tool_call_id = m.at_or_null("tool_call_id").as_string_or("call_0");
            cm.content = m.at_or_null("content").as_string();
            msgs.push_back(std::move(cm));
            continue;
        }
        ChatMessage cm;
        cm.role = role;
        cm.content = m.at_or_null("content").as_string();
        if (role == "user" && m.at_or_null("images").is_array()) {
            const auto& imgs = m.at_or_null("images").as_array();
            size_t added_here = 0;
            for (const auto& img_v : imgs) {
                std::string url;
                if (img_v.is_string()) {
                    url = img_v.as_string();
                } else if (img_v.is_object()) {
                    url = img_v.at_or_null("url").as_string();
                }
                std::vector<uint8_t> raw;
                if (decode_data_url_bytes(url, raw)) {
                    MediaAttachment ma;
                    ma.bytes = std::move(raw);
                    out_media.push_back(std::move(ma));
                    ++added_here;
                    has_media_out = true;
                }
            }
            if (added_here > 0) {
                std::string prefix;
                for (size_t k = 0; k < added_here; ++k) {
                    prefix += "<__media__>\n";
                }
                cm.content = prefix + cm.content;
            }
        }
        if (role == "assistant") {
            if (static_cast<int64_t>(i) > last_user_idx) {
                std::string rc = m.at_or_null("reasoning").as_string();
                if (rc.empty()) rc = m.at_or_null("reasoning_content").as_string();
                if (!rc.empty()) {
                    cm.content = cm.content.empty()
                        ? ("<think>\n" + rc + "\n</think>")
                        : ("<think>\n" + rc + "\n</think>\n" + cm.content);
                }
            }
            if (m.at_or_null("tool_calls").is_array()) {
                cm.tool_calls = m.at_or_null("tool_calls").as_array();
            }
        }
        if (role == "system" && cm.content.empty()) continue;
        msgs.push_back(std::move(cm));
    }
    return msgs;
}

std::string format_duration_metrics(const GenerationStats& st, bool is_length, bool hit_ctx) {
    char buf[160];
    const double sec = std::max(0.01, st.decode_ms / 1000.0);
    const double tps = st.tokens_per_sec();
    if (tps > 0.0) {
        std::snprintf(buf, sizeof(buf), "%.2fs · %.1f tok/s", sec, tps);
    } else {
        std::snprintf(buf, sizeof(buf), "%.2fs · %zu tok", sec, st.completion_tokens);
    }
    std::string out(buf);
    if (is_length) {
        out += hit_ctx ? " · ctx_limit" : " · max_tokens";
    }
    return out;
}

JsonObject make_metrics_json_local(const GenerationStats& st) {
    JsonObject m;
    m["backend"] = st.backend;
    m["architecture"] = st.architecture;
    m["is_photon"] = st.is_photon;
    m["mode"] = st.is_photon ? ((st.mode == InferenceMode::RecGen) ? "recgen" : "hiergen") : "standard";
    m["prefill_ms"] = st.prefill_ms;
    m["decode_ms"] = st.decode_ms;
    m["tokens_per_sec"] = st.tokens_per_sec();
    m["prompt_tokens"] = static_cast<int64_t>(st.prompt_tokens);
    m["cached_prompt_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);
    m["completion_tokens"] = static_cast<int64_t>(st.completion_tokens);
    m["radix_cache_hit"] = st.radix_cache_hit;
    m["disk_kv_cache_hit"] = st.disk_kv_cache_hit;
    m["kv_cache_type_k"] = st.kv_cache_type_k;
    m["kv_cache_type_v"] = st.kv_cache_type_v;
    m["global_kv_bytes"] = static_cast<int64_t>(st.global_kv_bytes);
    m["local_kv_bytes"] = static_cast<int64_t>(st.local_kv_bytes);
    m["kv_reduction_ratio"] = st.kv_reduction_ratio;
    m["drafted_tokens"] = static_cast<int64_t>(st.drafted_tokens);
    m["accepted_draft_tokens"] = static_cast<int64_t>(st.accepted_draft_tokens);
    m["thinking_tokens"] = static_cast<int64_t>(st.thinking_tokens);
    m["thinking_budget_forced_close"] = st.thinking_budget_forced_close;
    m["hit_context_limit"] = st.hit_context_limit;
    m["interjections_applied"] = static_cast<int64_t>(st.interjections_applied);
    return m;
}

void build_active_openai_tools(ToolRuntime* tool_runtime,
                               const SessionRunParams& params,
                               JsonArray& out_openai_tools,
                               std::map<std::string, bool>& out_requires_approval,
                               std::map<std::string, bool>& out_known_enabled) {
    out_openai_tools.clear();
    out_requires_approval.clear();
    out_known_enabled.clear();
    if (!tool_runtime || !params.tools_enabled) return;

    JsonValue list_val = tool_runtime->list_tools_json();
    const JsonValue& arr_v = list_val.at_or_null("tools");
    if (!arr_v.is_array()) return;

    const bool filter_list = !params.enabled_tools.empty();
    for (const auto& t : arr_v.as_array()) {
        if (!t.is_object()) continue;
        if (!t.at_or_null("enabled").as_bool(false)) continue;
        const std::string name = t.at_or_null("name").as_string();
        if (name.empty()) continue;
        if (filter_list &&
            std::find(params.enabled_tools.begin(), params.enabled_tools.end(), name) == params.enabled_tools.end()) {
            continue;
        }
        bool req_app = t.at_or_null("requires_approval").as_bool(false);
        out_requires_approval[name] = req_app;
        out_known_enabled[name] = true;

        JsonObject fn;
        fn["name"] = name;
        fn["description"] = t.at_or_null("description").as_string();
        if (t.at_or_null("parameters").is_object()) {
            fn["parameters"] = t.at_or_null("parameters").as_object();
        } else {
            fn["parameters"] = JsonObject{};
        }
        JsonObject wrap;
        wrap["type"] = "function";
        wrap["function"] = std::move(fn);
        out_openai_tools.emplace_back(std::move(wrap));
    }
}

std::string resolve_tool_policy(const std::string& name,
                                const std::map<std::string, bool>& requires_approval_map,
                                const std::map<std::string, std::string>& user_policies) {
    auto pit = user_policies.find(name);
    if (pit != user_policies.end() && !pit->second.empty()) {
        const std::string low = to_lower_ascii(pit->second);
        if (low == "auto" || low == "ask") return low;
    }
    auto rit = requires_approval_map.find(name);
    if (rit != requires_approval_map.end() && rit->second) return "ask";
    return "auto";
}

} // namespace

std::string session_run_status_name(SessionRunStatus st) {
    switch (st) {
        case SessionRunStatus::Idle: return "idle";
        case SessionRunStatus::Running: return "running";
        case SessionRunStatus::WaitingApproval: return "waiting_approval";
        case SessionRunStatus::Completed: return "completed";
        case SessionRunStatus::Cancelled: return "cancelled";
        case SessionRunStatus::Error: return "error";
    }
    return "idle";
}

JsonObject session_run_summary_to_json(const SessionRunSummary& s) {
    JsonObject o;
    o["run_id"] = s.run_id;
    o["session_id"] = s.session_id;
    o["status"] = session_run_status_name(s.status);
    o["model"] = s.model;
    o["request_id"] = s.request_id;
    o["in_think"] = s.in_think;
    o["think_closed"] = s.think_closed;
    o["pending_tool_call_id"] = s.pending_tool_call_id;
    o["pending_tool_name"] = s.pending_tool_name;
    o["last_seq"] = static_cast<int64_t>(s.last_seq);
    o["created_at_ms"] = s.created_at_ms;
    o["updated_at_ms"] = s.updated_at_ms;
    o["error"] = s.error;
    return o;
}

SessionRunManager::SessionRunManager(ModelRegistry& registry,
                                     SessionStore& session_store,
                                     ToolRuntime* tool_runtime,
                                     const ServerConfig& cfg,
                                     SessionRunHooks hooks)
    : registry_(registry),
      session_store_(session_store),
      tool_runtime_(tool_runtime),
      cfg_(cfg),
      hooks_(std::move(hooks)) {}

SessionRunManager::~SessionRunManager() {
    stop_all();
}

int64_t SessionRunManager::now_epoch_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

bool SessionRunManager::is_active_status(SessionRunStatus st) {
    return st == SessionRunStatus::Running || st == SessionRunStatus::WaitingApproval;
}

std::string SessionRunManager::generate_run_id() {
    const int64_t ts = now_epoch_ms();
    const uint64_t seq = run_seq_.fetch_add(1, std::memory_order_relaxed);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "run_%lld_%llu",
                  static_cast<long long>(ts),
                  static_cast<unsigned long long>(seq));
    return buf;
}

void SessionRunManager::append_event_locked(RunContext& ctx, const std::string& type, JsonObject payload) {
    const uint64_t seq = ++ctx.last_seq;
    payload["seq"] = static_cast<int64_t>(seq);
    payload["type"] = type;
    payload["run_id"] = ctx.run_id;
    payload["session_id"] = ctx.session_id;
    std::string dumped = JsonValue(std::move(payload)).dump();

    RunEvent ev;
    ev.seq = seq;
    ev.type = type;
    ev.approx_bytes = dumped.size();
    ev.json_line = std::move(dumped);

    ctx.events_bytes += ev.approx_bytes;
    ctx.events.push_back(std::move(ev));
    ctx.summary.last_seq = seq;
    ctx.summary.updated_at_ms = now_epoch_ms();

    // Compact old delta events if buffer grows past kMaxEventBufferBytes (I3).
    // Subscribers with after_seq < base_seq receive a consistent snapshot instead.
    if (ctx.events_bytes > kMaxEventBufferBytes && ctx.events.size() > 1) {
        size_t keep_floor = ctx.events_bytes / 2;
        while (ctx.events.size() > 1 && ctx.events_bytes > keep_floor) {
            const auto& front = ctx.events.front();
            ctx.base_seq = front.seq;
            ctx.events_bytes -= std::min(ctx.events_bytes, front.approx_bytes);
            ctx.events.pop_front();
        }
    }
}

void SessionRunManager::persist_record_snapshot(RunContext& ctx) {
    SessionRecord copy;
    {
        std::lock_guard<std::mutex> lk(ctx.mtx);
        copy = ctx.record;
    }
    SessionRecord saved;
    std::string err;
    (void)session_store_.save_session(std::move(copy), saved, err);
}

void SessionRunManager::finalize_run_locked(RunContext& ctx, SessionRunStatus status, const std::string& err) {
    ctx.summary.status = status;
    ctx.summary.error = err;
    ctx.summary.in_think = false;
    ctx.summary.think_closed = false;
    ctx.summary.pending_tool_call_id.clear();
    ctx.summary.pending_tool_name.clear();
    ctx.summary.updated_at_ms = now_epoch_ms();
    ctx.finished = true;

    // Never leave an assistant message stuck with "Streaming..." meta after termination.
    for (auto& mv : ctx.record.messages) {
        if (!mv.is_object()) continue;
        auto& mo = mv.as_object_mut();
        auto mit = mo.find("meta");
        if (mit != mo.end() && mit->second.is_string() && mit->second.as_string() == "Streaming...") {
            if (status == SessionRunStatus::Cancelled) mit->second = "Stopped";
            else if (status == SessionRunStatus::Error) mit->second = "Error";
            else mit->second = "";
        }
    }
}

void SessionRunManager::prune_completed_runs_locked() {
    while (completed_order_.size() > kMaxCompletedRunsRetained) {
        const std::string oldest_id = completed_order_.front();
        completed_order_.pop_front();
        auto it = runs_by_id_.find(oldest_id);
        if (it == runs_by_id_.end()) continue;
        std::shared_ptr<RunContext> old = it->second;
        runs_by_id_.erase(it);
        auto lit = latest_by_session_.find(old->session_id);
        if (lit != latest_by_session_.end() && lit->second == oldest_id) {
            latest_by_session_.erase(lit);
        }
        if (old->worker.joinable()) {
            retired_workers_.push_back(std::move(old->worker));
        }
    }
}

void SessionRunManager::join_detached_workers() {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        to_join.swap(retired_workers_);
    }
    for (auto& t : to_join) {
        if (t.joinable()) t.join();
    }
}

bool SessionRunManager::start_run(SessionRunParams params,
                                  SessionRunSummary& out,
                                  std::string& err_out,
                                  int& http_status_out) {
    err_out.clear();
    http_status_out = 200;

    if (!is_valid_session_id(params.session_id)) {
        err_out = "Invalid session id (must match [a-zA-Z0-9_-]{1,96}).";
        http_status_out = 400;
        return false;
    }
    if (shutting_down_.load(std::memory_order_acquire)) {
        err_out = "Server is shutting down.";
        http_status_out = 503;
        return false;
    }

    join_detached_workers();

    // Load or create base SessionRecord outside locks.
    SessionRecord base_rec;
    if (!session_store_.get_session(params.session_id, base_rec)) {
        base_rec.id = params.session_id;
        base_rec.title = params.title;
        base_rec.model = params.model;
        base_rec.system_prompt = params.system_prompt;
        base_rec.created_at_ms = now_epoch_ms();
    }
    if (!params.title.empty()) base_rec.title = params.title;
    if (!params.model.empty()) base_rec.model = params.model;
    if (!params.system_prompt.empty()) base_rec.system_prompt = params.system_prompt;
    if (params.has_messages_override) {
        base_rec.messages = params.messages_override;
    }
    if (params.has_append_user_message) {
        base_rec.messages.emplace_back(params.append_user_message);
    }

    // Reserve session slot atomically (I1).
    std::shared_ptr<RunContext> ctx = std::make_shared<RunContext>();
    ctx->run_id = generate_run_id();
    ctx->session_id = params.session_id;
    ctx->params = std::move(params);
    ctx->cancel_flag = std::make_shared<std::atomic<bool>>(false);
    ctx->live_control = std::make_shared<LiveRequestControl>();

    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        auto ait = active_by_session_.find(ctx->session_id);
        if (ait != active_by_session_.end()) {
            auto rit = runs_by_id_.find(ait->second);
            if (rit != runs_by_id_.end()) {
                std::lock_guard<std::mutex> rlk(rit->second->mtx);
                if (is_active_status(rit->second->summary.status)) {
                    out = rit->second->summary;
                    err_out = "A run is already active for this session.";
                    http_status_out = 409;
                    return false;
                }
            }
            active_by_session_.erase(ait);
        }

        const int64_t now = now_epoch_ms();
        ctx->record = std::move(base_rec);
        ctx->summary.run_id = ctx->run_id;
        ctx->summary.session_id = ctx->session_id;
        ctx->summary.status = SessionRunStatus::Running;
        ctx->summary.model = ctx->params.model;
        ctx->summary.created_at_ms = now;
        ctx->summary.updated_at_ms = now;

        runs_by_id_[ctx->run_id] = ctx;
        active_by_session_[ctx->session_id] = ctx->run_id;
        latest_by_session_[ctx->session_id] = ctx->run_id;
        out = ctx->summary;
    }

    // Persist initial state with user message before starting background worker.
    persist_record_snapshot(*ctx);

    {
        std::lock_guard<std::mutex> rlk(ctx->mtx);
        JsonObject start_ev;
        start_ev["status"] = "running";
        start_ev["model"] = ctx->summary.model;
        append_event_locked(*ctx, "run_started", std::move(start_ev));
        out = ctx->summary;
    }

    ctx->worker = std::thread([this, ctx]() {
        execute_run_loop(ctx);
    });
    return true;
}

bool SessionRunManager::cancel_run(const std::string& session_id,
                                   const std::string& run_id,
                                   std::string& err_out) {
    err_out.clear();
    std::shared_ptr<RunContext> ctx;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        std::string target_run = run_id;
        if (target_run.empty()) {
            auto ait = active_by_session_.find(session_id);
            if (ait == active_by_session_.end()) {
                err_out = "No active run for session: " + session_id;
                return false;
            }
            target_run = ait->second;
        }
        auto rit = runs_by_id_.find(target_run);
        if (rit == runs_by_id_.end() || rit->second->session_id != session_id) {
            err_out = "Run not found for session: " + session_id;
            return false;
        }
        ctx = rit->second;
    }
    ctx->cancel_flag->store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> rlk(ctx->mtx);
        ctx->approval_decided = true;
        ctx->approval_granted = false;
    }
    ctx->cv.notify_all();
    return true;
}

bool SessionRunManager::approve_tool_call(const std::string& session_id,
                                          const std::string& tool_call_id,
                                          bool approved,
                                          std::string& err_out) {
    err_out.clear();
    std::shared_ptr<RunContext> ctx;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        auto ait = active_by_session_.find(session_id);
        if (ait == active_by_session_.end()) {
            err_out = "No active run awaiting approval for session: " + session_id;
            return false;
        }
        auto rit = runs_by_id_.find(ait->second);
        if (rit == runs_by_id_.end()) {
            err_out = "Active run state missing for session: " + session_id;
            return false;
        }
        ctx = rit->second;
    }
    {
        std::lock_guard<std::mutex> rlk(ctx->mtx);
        if (ctx->summary.status != SessionRunStatus::WaitingApproval) {
            err_out = "Run is not currently awaiting tool approval.";
            return false;
        }
        if (!tool_call_id.empty() && !ctx->approval_target_tc_id.empty() &&
            tool_call_id != ctx->approval_target_tc_id) {
            err_out = "Tool call id mismatch (expected " + ctx->approval_target_tc_id + ").";
            return false;
        }
        ctx->approval_decided = true;
        ctx->approval_granted = approved;
    }
    ctx->cv.notify_all();
    return true;
}

bool SessionRunManager::get_session_status(const std::string& session_id, SessionRunSummary& out) const {
    std::shared_ptr<RunContext> ctx;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        auto ait = active_by_session_.find(session_id);
        if (ait != active_by_session_.end()) {
            auto rit = runs_by_id_.find(ait->second);
            if (rit != runs_by_id_.end()) ctx = rit->second;
        }
        if (!ctx) {
            auto lit = latest_by_session_.find(session_id);
            if (lit != latest_by_session_.end()) {
                auto rit = runs_by_id_.find(lit->second);
                if (rit != runs_by_id_.end()) ctx = rit->second;
            }
        }
    }
    if (!ctx) return false;
    std::lock_guard<std::mutex> rlk(ctx->mtx);
    out = ctx->summary;
    return true;
}

std::unordered_map<std::string, SessionRunSummary> SessionRunManager::active_summaries() const {
    std::vector<std::shared_ptr<RunContext>> list;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        list.reserve(active_by_session_.size());
        for (const auto& kv : active_by_session_) {
            auto rit = runs_by_id_.find(kv.second);
            if (rit != runs_by_id_.end()) list.push_back(rit->second);
        }
    }
    std::unordered_map<std::string, SessionRunSummary> out;
    for (const auto& ctx : list) {
        std::lock_guard<std::mutex> rlk(ctx->mtx);
        if (is_active_status(ctx->summary.status)) {
            out[ctx->session_id] = ctx->summary;
        }
    }
    return out;
}

bool SessionRunManager::get_live_session_record(const std::string& session_id,
                                                SessionRecord& out_rec,
                                                SessionRunSummary& out_summary) const {
    std::shared_ptr<RunContext> ctx;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        auto ait = active_by_session_.find(session_id);
        if (ait == active_by_session_.end()) return false;
        auto rit = runs_by_id_.find(ait->second);
        if (rit == runs_by_id_.end()) return false;
        ctx = rit->second;
    }
    std::lock_guard<std::mutex> rlk(ctx->mtx);
    if (!is_active_status(ctx->summary.status)) return false;
    out_rec = ctx->record;
    out_summary = ctx->summary;
    return true;
}

bool SessionRunManager::stream_events_sse(const std::string& session_id,
                                          const std::string& run_id,
                                          uint64_t after_seq,
                                          StreamHandle out_fd,
                                          const std::atomic<bool>& server_stop_flag,
                                          std::string_view cors_origin) const {
    std::shared_ptr<RunContext> ctx;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        std::string target_id = run_id;
        if (target_id.empty()) {
            auto ait = active_by_session_.find(session_id);
            if (ait != active_by_session_.end()) {
                target_id = ait->second;
            } else {
                auto lit = latest_by_session_.find(session_id);
                if (lit != latest_by_session_.end()) target_id = lit->second;
            }
        }
        if (target_id.empty()) return false;
        auto rit = runs_by_id_.find(target_id);
        if (rit == runs_by_id_.end() || rit->second->session_id != session_id) return false;
        ctx = rit->second;
    }

    std::ostringstream hdr;
    hdr << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "X-Run-Id: " << ctx->run_id << "\r\n";
    if (!cors_origin.empty()) {
        hdr << "Access-Control-Allow-Origin: " << cors_origin << "\r\n"
            << "Access-Control-Allow-Headers: " << kCorsAllowHeadersLocal << "\r\n"
            << "Access-Control-Expose-Headers: X-Request-Id, X-Run-Id\r\n";
    }
    hdr << "Connection: close\r\n\r\n";
    // I2: write failure simply returns without touching ctx->cancel_flag.
    if (!write_all_stream(out_fd, hdr.str())) {
        return true;
    }

    uint64_t cur_seq = after_seq;
    bool sent_initial_snapshot = false;

    while (!server_stop_flag.load(std::memory_order_acquire)) {
        std::string snap_wire;
        std::vector<std::string> batch;
        bool is_finished = false;
        bool timed_out = false;

        {
            std::unique_lock<std::mutex> lk(ctx->mtx);
            if (!sent_initial_snapshot && (cur_seq == 0 || cur_seq < ctx->base_seq)) {
                JsonObject snap;
                snap["seq"] = static_cast<int64_t>(ctx->last_seq);
                snap["type"] = "snapshot";
                snap["run_id"] = ctx->run_id;
                snap["session_id"] = ctx->session_id;
                snap["run"] = session_run_summary_to_json(ctx->summary);
                snap["messages"] = ctx->record.messages;
                snap_wire = "data: " + JsonValue(std::move(snap)).dump() + "\n\n";
                cur_seq = ctx->last_seq;
                sent_initial_snapshot = true;
            } else {
                sent_initial_snapshot = true;
                if (ctx->last_seq <= cur_seq && !ctx->finished) {
                    timed_out = !ctx->cv.wait_for(lk, std::chrono::milliseconds(1000), [&]() {
                        return ctx->last_seq > cur_seq || ctx->finished ||
                               server_stop_flag.load(std::memory_order_acquire);
                    });
                }
                if (!timed_out) {
                    if (cur_seq < ctx->base_seq) {
                        JsonObject snap;
                        snap["seq"] = static_cast<int64_t>(ctx->last_seq);
                        snap["type"] = "snapshot";
                        snap["run_id"] = ctx->run_id;
                        snap["session_id"] = ctx->session_id;
                        snap["run"] = session_run_summary_to_json(ctx->summary);
                        snap["messages"] = ctx->record.messages;
                        snap_wire = "data: " + JsonValue(std::move(snap)).dump() + "\n\n";
                        cur_seq = ctx->last_seq;
                    } else {
                        for (const auto& ev : ctx->events) {
                            if (ev.seq > cur_seq) {
                                batch.push_back("data: " + ev.json_line + "\n\n");
                                cur_seq = ev.seq;
                            }
                        }
                    }
                }
                is_finished = ctx->finished && (cur_seq >= ctx->last_seq);
            }
        }

        if (!snap_wire.empty()) {
            if (!write_all_stream(out_fd, snap_wire)) return true; // I2: detach cleanly
        }
        for (const auto& wire : batch) {
            if (!write_all_stream(out_fd, wire)) return true; // I2: detach cleanly
        }
        if (timed_out && snap_wire.empty() && batch.empty()) {
            if (!write_all_stream(out_fd, ": keep-alive\n\n")) return true; // I2: detach cleanly
        }
        if (is_finished) {
            (void)write_all_stream(out_fd, "data: [DONE]\n\n");
            return true;
        }
    }
    return true;
}

void SessionRunManager::stop_all() {
    shutting_down_.store(true, std::memory_order_release);
    std::vector<std::shared_ptr<RunContext>> to_join;
    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        for (auto& kv : runs_by_id_) {
            auto& ctx = kv.second;
            ctx->cancel_flag->store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> rlk(ctx->mtx);
                ctx->approval_decided = true;
                ctx->approval_granted = false;
            }
            ctx->cv.notify_all();
            to_join.push_back(ctx);
        }
    }
    for (auto& ctx : to_join) {
        if (ctx->worker.joinable()) {
            ctx->worker.join();
        }
    }
    join_detached_workers();
}

void SessionRunManager::execute_run_loop(std::shared_ptr<RunContext> ctx) {
    SessionRunStatus final_status = SessionRunStatus::Completed;
    std::string final_error;

    try {
        const uint32_t max_steps = std::clamp<uint32_t>(ctx->params.max_tool_steps, 1u, 40u);
        for (uint32_t step = 0; step < max_steps; ++step) {
            if (ctx->cancel_flag->load(std::memory_order_acquire) ||
                shutting_down_.load(std::memory_order_acquire)) {
                final_status = SessionRunStatus::Cancelled;
                break;
            }

            const auto step_t0 = std::chrono::steady_clock::now();
            auto elapsed_ms = [&step_t0]() -> double {
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
            };

            // Acquire engine outside all SessionRunManager/RunContext locks.
            std::shared_ptr<InferenceEngine> engine = registry_.acquire(ctx->params.model);
            const auto& mmeta = engine->metadata();
            const std::string model_name = mmeta.model_name.empty() ? ctx->params.model : mmeta.model_name;

            SamplingParams sp = ctx->params.sampling;
            {
                const auto& ds = mmeta.default_sampling;
                if (!ctx->params.has_explicit_temperature && ds.has_temperature) sp.temperature = ds.temperature;
                if (!ctx->params.has_explicit_top_p && ds.has_top_p) sp.top_p = ds.top_p;
                if (!ctx->params.has_explicit_top_k && ds.has_top_k) sp.top_k = ds.top_k;
                if (!ctx->params.has_explicit_min_p && ds.has_min_p) sp.min_p = ds.min_p;
                if (!ctx->params.has_explicit_repeat_penalty && ds.has_repeat_penalty) sp.repeat_penalty = ds.repeat_penalty;
                if (!ctx->params.has_explicit_presence_penalty && ds.has_presence_penalty) sp.presence_penalty = ds.presence_penalty;
                if (!ctx->params.has_explicit_frequency_penalty && ds.has_frequency_penalty) sp.frequency_penalty = ds.frequency_penalty;
            }
            if (sp.max_tokens == 0) sp.max_tokens = 4096;
            sp.mode = cfg_.default_mode;
            sp.cancel_flag = ctx->cancel_flag;
            sp.live_control = std::make_shared<LiveRequestControl>();
            (void)ctx->params.verify_code;

            JsonArray openai_tools;
            std::map<std::string, bool> requires_approval_map;
            std::map<std::string, bool> known_enabled_map;
            build_active_openai_tools(tool_runtime_, ctx->params, openai_tools, requires_approval_map, known_enabled_map);

            SessionRecord rec_copy;
            {
                std::lock_guard<std::mutex> rlk(ctx->mtx);
                rec_copy = ctx->record;
                ctx->summary.status = SessionRunStatus::Running;
                ctx->summary.model = model_name;
            }

            std::vector<MediaAttachment> media;
            bool has_media = false;
            std::vector<ChatMessage> messages = build_chat_messages_from_session(
                rec_copy, ctx->params.system_prompt, media, has_media);
            if (messages.empty()) {
                final_status = SessionRunStatus::Completed;
                break;
            }

            const bool is_orch = engine->uses_chat_orchestration();
            std::string prompt_str;
            std::vector<uint32_t> prompt_ids;
            if (!is_orch) {
                prompt_str = engine->format_chat(messages, openai_tools, true);
                prepare_prompt_for_thinking_local(prompt_str, sp, engine.get());
                prompt_ids = engine->tokenize(prompt_str, true);
                const size_t max_logical_ctx =
                    cfg_.enable_idle_daemon ? (static_cast<size_t>(mmeta.max_context_tokens) * 4u)
                                            : static_cast<size_t>(mmeta.max_context_tokens);
                if (!has_media && mmeta.max_context_tokens > 0 && prompt_ids.size() >= max_logical_ctx) {
                    throw std::runtime_error("Prompt length (" + std::to_string(prompt_ids.size()) +
                                             ") exceeds model maximum context window (" +
                                             std::to_string(mmeta.max_context_tokens) + ").");
                }
                for (const auto& ds : engine->default_stop_sequences()) {
                    sp.stop_sequences.push_back(ds);
                }
            } else {
                sp.prompt_opens_think = false;
            }

            sp.live_control->in_think.store(sp.prompt_opens_think, std::memory_order_release);
            sp.live_control->think_closed.store(false, std::memory_order_release);
            const std::string req_id = ctx->run_id + "-s" + std::to_string(step);

            // Append placeholder assistant message for this step.
            size_t ass_idx = 0;
            {
                JsonObject ass_msg;
                ass_msg["role"] = "assistant";
                ass_msg["model"] = model_name;
                ass_msg["content"] = "";
                ass_msg["reasoning"] = "";
                ass_msg["meta"] = "Streaming...";
                ass_msg["requestId"] = req_id;
                std::lock_guard<std::mutex> rlk(ctx->mtx);
                ass_idx = ctx->record.messages.size();
                ctx->record.messages.emplace_back(std::move(ass_msg));
                ctx->summary.request_id = req_id;
                ctx->summary.in_think = sp.prompt_opens_think;
                ctx->summary.think_closed = false;
                JsonObject ev;
                ev["step"] = static_cast<int64_t>(step);
                ev["message_index"] = static_cast<int64_t>(ass_idx);
                ev["model"] = model_name;
                ev["request_id"] = req_id;
                ev["in_think"] = sp.prompt_opens_think;
                append_event_locked(*ctx, "step_started", std::move(ev));
            }
            ctx->cv.notify_all();
            persist_record_snapshot(*ctx);

            struct ScopedHooks {
                const SessionRunHooks& hooks;
                std::string rid;
                bool fg_engaged = false;
                ~ScopedHooks() {
                    if (hooks.unregister_stream) hooks.unregister_stream(rid);
                    if (fg_engaged && hooks.on_foreground_gen_delta) hooks.on_foreground_gen_delta(-1);
                }
            } scoped{hooks_, req_id, false};

            if (hooks_.on_foreground_gen_delta) {
                hooks_.on_foreground_gen_delta(1);
                scoped.fg_engaged = true;
            }
            if (hooks_.register_stream) {
                hooks_.register_stream(req_id, model_name, ctx->cancel_flag, sp.live_control);
            }

            std::string acc_reasoning;
            std::string acc_content;
            auto last_checkpoint = std::chrono::steady_clock::now();

            ThinkStreamSplitter splitter(sp.prompt_opens_think);
            ChatStreamCallbacks scb;
            scb.on_reasoning = [&](std::string_view piece) {
                if (piece.empty()) return;
                acc_reasoning.append(piece);
                bool need_persist = false;
                {
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    if (ass_idx < ctx->record.messages.size() && ctx->record.messages[ass_idx].is_object()) {
                        ctx->record.messages[ass_idx].as_object_mut()["reasoning"] = acc_reasoning;
                    }
                    ctx->summary.in_think = true;
                    ctx->summary.think_closed = false;
                    JsonObject ev;
                    ev["message_index"] = static_cast<int64_t>(ass_idx);
                    ev["delta"] = std::string(piece);
                    append_event_locked(*ctx, "reasoning_delta", std::move(ev));
                }
                ctx->cv.notify_all();
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_checkpoint).count() >= 1000) {
                    last_checkpoint = now;
                    need_persist = true;
                }
                if (need_persist) persist_record_snapshot(*ctx);
            };
            scb.on_think_end = [&]() {
                if (sp.live_control) {
                    sp.live_control->in_think.store(false, std::memory_order_release);
                    sp.live_control->think_closed.store(true, std::memory_order_release);
                }
                {
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    ctx->summary.in_think = false;
                    ctx->summary.think_closed = true;
                    JsonObject ev;
                    ev["message_index"] = static_cast<int64_t>(ass_idx);
                    append_event_locked(*ctx, "think_closed", std::move(ev));
                }
                ctx->cv.notify_all();
            };
            scb.on_content = [&](std::string_view piece) {
                if (piece.empty()) return;
                if (sp.live_control) {
                    sp.live_control->in_think.store(false, std::memory_order_release);
                    sp.live_control->think_closed.store(true, std::memory_order_release);
                }
                acc_content.append(piece);
                bool need_persist = false;
                {
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    if (ass_idx < ctx->record.messages.size() && ctx->record.messages[ass_idx].is_object()) {
                        ctx->record.messages[ass_idx].as_object_mut()["content"] = acc_content;
                    }
                    ctx->summary.in_think = false;
                    ctx->summary.think_closed = true;
                    JsonObject ev;
                    ev["message_index"] = static_cast<int64_t>(ass_idx);
                    ev["delta"] = std::string(piece);
                    append_event_locked(*ctx, "content_delta", std::move(ev));
                }
                ctx->cv.notify_all();
                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_checkpoint).count() >= 1000) {
                    last_checkpoint = now;
                    need_persist = true;
                }
                if (need_persist) persist_record_snapshot(*ctx);
            };

            auto token_cb = [&](uint32_t, std::string_view piece) -> bool {
                if (ctx->cancel_flag->load(std::memory_order_acquire)) return false;
                splitter.feed(piece, scb);
                return true;
            };

            // I2: No ClientDisconnectWatcher is attached to detached session runs.
            GenerationResult gen;
            if (has_media) {
                gen = engine->generate_multimodal(prompt_str, media, sp, token_cb);
            } else if (is_orch) {
                gen = engine->generate_chat(messages, openai_tools, sp, token_cb);
            } else {
                gen = run_engine_with_budget_guard(*engine, prompt_ids, sp, token_cb);
            }
            if (!ctx->cancel_flag->load(std::memory_order_acquire)) {
                splitter.finish(scb);
            }

            const bool cancelled = ctx->cancel_flag->load(std::memory_order_acquire) ||
                                   gen.finish_reason == "cancelled";
            if (cancelled) {
                {
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    if (ass_idx < ctx->record.messages.size() && ctx->record.messages[ass_idx].is_object()) {
                        ctx->record.messages[ass_idx].as_object_mut()["meta"] = "Stopped";
                    }
                }
                if (hooks_.record_telemetry) {
                    hooks_.record_telemetry("POST", "/v1/sessions/" + ctx->session_id + "/runs",
                                            model_name, 499, gen.stats, elapsed_ms(), "cancelled", "Run cancelled");
                }
                final_status = SessionRunStatus::Cancelled;
                break;
            }

            // Parse full output for structured tool_calls / cleaned reasoning & content.
            std::string parse_input = sp.prompt_opens_think ? ("<think>" + gen.text) : gen.text;
            ParsedAssistantReply parsed = engine->parse_assistant_output(parse_input);
            JsonArray tool_calls = openai_tools.empty() ? JsonArray{} : parsed.tool_calls;
            std::string final_content = tool_calls.empty() ? parsed.content : parsed.content;
            if (final_content.empty() && !acc_content.empty() && tool_calls.empty()) {
                final_content = acc_content;
            }
            std::string final_reasoning = parsed.reasoning_content.empty() ? acc_reasoning : parsed.reasoning_content;
            std::string finish_reason = tool_calls.empty() ? gen.finish_reason : "tool_calls";
            std::string meta = format_duration_metrics(gen.stats, finish_reason == "length", gen.stats.hit_context_limit);
            if (!tool_calls.empty() && step + 1 == max_steps) {
                meta += " · max_tool_steps";
            }

            {
                std::lock_guard<std::mutex> rlk(ctx->mtx);
                if (ass_idx < ctx->record.messages.size() && ctx->record.messages[ass_idx].is_object()) {
                    auto& ao = ctx->record.messages[ass_idx].as_object_mut();
                    ao["content"] = final_content;
                    ao["reasoning"] = final_reasoning;
                    ao["meta"] = meta;
                    if (!tool_calls.empty()) ao["tool_calls"] = tool_calls;
                }
                ctx->summary.in_think = false;
                ctx->summary.think_closed = false;
                JsonObject done_ev;
                done_ev["message_index"] = static_cast<int64_t>(ass_idx);
                done_ev["content"] = final_content;
                done_ev["reasoning"] = final_reasoning;
                done_ev["tool_calls"] = tool_calls;
                done_ev["meta"] = meta;
                done_ev["finish_reason"] = finish_reason;
                done_ev["metrics"] = make_metrics_json_local(gen.stats);
                append_event_locked(*ctx, "assistant_done", std::move(done_ev));
            }
            ctx->cv.notify_all();
            persist_record_snapshot(*ctx);

            if (hooks_.record_telemetry) {
                hooks_.record_telemetry("POST", "/v1/sessions/" + ctx->session_id + "/runs",
                                        model_name, 200, gen.stats, elapsed_ms(), finish_reason, "");
            }

            if (tool_calls.empty() || !tool_runtime_ || !ctx->params.tools_enabled) {
                final_status = SessionRunStatus::Completed;
                break;
            }

            // Execute each tool call server-side (persisting each result before next step).
            for (const auto& tc : tool_calls) {
                if (ctx->cancel_flag->load(std::memory_order_acquire) ||
                    shutting_down_.load(std::memory_order_acquire)) {
                    final_status = SessionRunStatus::Cancelled;
                    break;
                }
                const JsonValue& fn = tc.at_or_null("function");
                const std::string tname = fn.at_or_null("name").as_string_or("unknown");
                const std::string tc_id = tc.at_or_null("id").as_string_or("call_0");
                const std::string raw_args = fn.at_or_null("arguments").as_string_or("{}");

                size_t tool_idx = 0;
                {
                    JsonObject tmsg;
                    tmsg["role"] = "tool";
                    tmsg["tool_call_id"] = tc_id;
                    tmsg["name"] = tname;
                    tmsg["arguments"] = raw_args;
                    tmsg["content"] = "";
                    tmsg["status"] = "running";
                    tmsg["meta"] = "Running...";
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    tool_idx = ctx->record.messages.size();
                    ctx->record.messages.emplace_back(std::move(tmsg));
                }

                if (!known_enabled_map.count(tname)) {
                    std::string err_json = "{\"error\":\"Tool is not enabled or unknown: " + tname + "\"}";
                    {
                        std::lock_guard<std::mutex> rlk(ctx->mtx);
                        auto& to = ctx->record.messages[tool_idx].as_object_mut();
                        to["status"] = "error";
                        to["content"] = err_json;
                        to["meta"] = "Unavailable";
                        JsonObject tev;
                        tev["message_index"] = static_cast<int64_t>(tool_idx);
                        tev["tool_call_id"] = tc_id;
                        tev["name"] = tname;
                        tev["status"] = "error";
                        tev["content"] = err_json;
                        tev["meta"] = "Unavailable";
                        append_event_locked(*ctx, "tool_done", std::move(tev));
                    }
                    ctx->cv.notify_all();
                    persist_record_snapshot(*ctx);
                    continue;
                }

                JsonValue parsed_args = JsonObject{};
                bool args_ok = true;
                std::string args_err;
                try {
                    parsed_args = raw_args.empty() ? JsonValue(JsonObject{}) : JsonValue::parse(raw_args);
                    if (!parsed_args.is_object()) {
                        args_ok = false;
                        args_err = "Arguments must be a JSON object";
                    }
                } catch (const std::exception& e) {
                    args_ok = false;
                    args_err = e.what();
                }

                if (!args_ok) {
                    JsonObject ej;
                    ej["error"] = "Invalid JSON arguments: " + args_err;
                    std::string err_json = JsonValue(std::move(ej)).dump();
                    {
                        std::lock_guard<std::mutex> rlk(ctx->mtx);
                        auto& to = ctx->record.messages[tool_idx].as_object_mut();
                        to["status"] = "error";
                        to["content"] = err_json;
                        to["meta"] = "Invalid args";
                        JsonObject tev;
                        tev["message_index"] = static_cast<int64_t>(tool_idx);
                        tev["tool_call_id"] = tc_id;
                        tev["name"] = tname;
                        tev["status"] = "error";
                        tev["content"] = err_json;
                        tev["meta"] = "Invalid args";
                        append_event_locked(*ctx, "tool_done", std::move(tev));
                    }
                    ctx->cv.notify_all();
                    persist_record_snapshot(*ctx);
                    continue;
                }

                const std::string policy = resolve_tool_policy(tname, requires_approval_map, ctx->params.tool_policies);
                if (policy == "ask") {
                    {
                        std::lock_guard<std::mutex> rlk(ctx->mtx);
                        ctx->record.messages[tool_idx].as_object_mut()["status"] = "pending_approval";
                        ctx->record.messages[tool_idx].as_object_mut()["meta"] = "Awaiting approval";
                        ctx->summary.status = SessionRunStatus::WaitingApproval;
                        ctx->summary.pending_tool_call_id = tc_id;
                        ctx->summary.pending_tool_name = tname;
                        ctx->approval_decided = false;
                        ctx->approval_granted = false;
                        ctx->approval_target_tc_id = tc_id;

                        JsonObject aev;
                        aev["message_index"] = static_cast<int64_t>(tool_idx);
                        aev["tool_call_id"] = tc_id;
                        aev["name"] = tname;
                        aev["arguments"] = raw_args;
                        append_event_locked(*ctx, "tool_approval_required", std::move(aev));
                    }
                    ctx->cv.notify_all();
                    persist_record_snapshot(*ctx);

                    bool granted = false;
                    bool cancelled_wait = false;
                    {
                        std::unique_lock<std::mutex> rlk(ctx->mtx);
                        ctx->cv.wait(rlk, [&]() {
                            return ctx->approval_decided ||
                                   ctx->cancel_flag->load(std::memory_order_acquire) ||
                                   shutting_down_.load(std::memory_order_acquire);
                        });
                        cancelled_wait = ctx->cancel_flag->load(std::memory_order_acquire) ||
                                         shutting_down_.load(std::memory_order_acquire);
                        granted = ctx->approval_granted;
                        ctx->approval_decided = false;
                        ctx->approval_target_tc_id.clear();
                        ctx->summary.pending_tool_call_id.clear();
                        ctx->summary.pending_tool_name.clear();
                        if (!cancelled_wait) {
                            ctx->summary.status = SessionRunStatus::Running;
                        }
                    }

                    if (cancelled_wait) {
                        std::lock_guard<std::mutex> rlk(ctx->mtx);
                        ctx->record.messages[tool_idx].as_object_mut()["status"] = "denied";
                        ctx->record.messages[tool_idx].as_object_mut()["content"] = "{\"aborted\":true}";
                        ctx->record.messages[tool_idx].as_object_mut()["meta"] = "Cancelled";
                        final_status = SessionRunStatus::Cancelled;
                        break;
                    }
                    if (!granted) {
                        std::string denied_json = "{\"error\":\"User denied tool execution\"}";
                        {
                            std::lock_guard<std::mutex> rlk(ctx->mtx);
                            auto& to = ctx->record.messages[tool_idx].as_object_mut();
                            to["status"] = "denied";
                            to["content"] = denied_json;
                            to["meta"] = "Denied";
                            JsonObject tev;
                            tev["message_index"] = static_cast<int64_t>(tool_idx);
                            tev["tool_call_id"] = tc_id;
                            tev["name"] = tname;
                            tev["status"] = "denied";
                            tev["content"] = denied_json;
                            tev["meta"] = "Denied";
                            append_event_locked(*ctx, "tool_done", std::move(tev));
                        }
                        ctx->cv.notify_all();
                        persist_record_snapshot(*ctx);
                        continue;
                    }
                }

                {
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    ctx->record.messages[tool_idx].as_object_mut()["status"] = "running";
                    ctx->record.messages[tool_idx].as_object_mut()["meta"] = "Running...";
                    JsonObject sev;
                    sev["message_index"] = static_cast<int64_t>(tool_idx);
                    sev["tool_call_id"] = tc_id;
                    sev["name"] = tname;
                    sev["arguments"] = raw_args;
                    append_event_locked(*ctx, "tool_start", std::move(sev));
                }
                ctx->cv.notify_all();

                ToolExecutionResult tres = tool_runtime_->execute_tool(tname, parsed_args);
                std::string tstatus = tres.ok ? "done" : "error";
                std::string tcontent;
                if (tres.ok) {
                    tcontent = tres.content;
                } else {
                    JsonObject ej;
                    ej["error"] = tres.error.empty() ? "Tool execution failed" : tres.error;
                    if (!tres.content.empty()) ej["output"] = tres.content;
                    tcontent = JsonValue(std::move(ej)).dump();
                }
                char mbuf[64];
                std::snprintf(mbuf, sizeof(mbuf), "%d ms%s",
                              static_cast<int>(tres.duration_ms + 0.5),
                              tres.truncated ? " · truncated" : "");
                std::string tmeta(mbuf);

                {
                    std::lock_guard<std::mutex> rlk(ctx->mtx);
                    auto& to = ctx->record.messages[tool_idx].as_object_mut();
                    to["status"] = tstatus;
                    to["content"] = tcontent;
                    to["meta"] = tmeta;
                    JsonObject tev;
                    tev["message_index"] = static_cast<int64_t>(tool_idx);
                    tev["tool_call_id"] = tc_id;
                    tev["name"] = tname;
                    tev["status"] = tstatus;
                    tev["content"] = tcontent;
                    tev["meta"] = tmeta;
                    append_event_locked(*ctx, "tool_done", std::move(tev));
                }
                ctx->cv.notify_all();
                persist_record_snapshot(*ctx);
            }

            if (final_status == SessionRunStatus::Cancelled) {
                break;
            }
            if (step + 1 == max_steps) {
                final_status = SessionRunStatus::Completed;
            }
        }
    } catch (const std::exception& e) {
        if (ctx->cancel_flag->load(std::memory_order_acquire) ||
            shutting_down_.load(std::memory_order_acquire)) {
            final_status = SessionRunStatus::Cancelled;
        } else {
            final_status = SessionRunStatus::Error;
            final_error = e.what();
        }
    } catch (...) {
        final_status = SessionRunStatus::Error;
        final_error = "Unknown server error during detached session run.";
    }

    // I4: persist final SessionRecord BEFORE emitting run_finished.
    {
        std::lock_guard<std::mutex> rlk(ctx->mtx);
        if (final_status == SessionRunStatus::Error && !final_error.empty()) {
            JsonObject emsg;
            emsg["role"] = "assistant";
            emsg["model"] = ctx->summary.model;
            emsg["content"] = "Error: " + final_error;
            emsg["meta"] = "Error";
            if (!ctx->record.messages.empty() && ctx->record.messages.back().is_object() &&
                ctx->record.messages.back().at_or_null("role").as_string() == "assistant" &&
                ctx->record.messages.back().at_or_null("content").as_string().empty()) {
                ctx->record.messages.back() = std::move(emsg);
            } else {
                ctx->record.messages.emplace_back(std::move(emsg));
            }
        }
        finalize_run_locked(*ctx, final_status, final_error);
    }
    persist_record_snapshot(*ctx);

    {
        std::lock_guard<std::mutex> rlk(ctx->mtx);
        JsonObject fin_ev;
        fin_ev["status"] = session_run_status_name(final_status);
        fin_ev["error"] = final_error;
        fin_ev["run"] = session_run_summary_to_json(ctx->summary);
        append_event_locked(*ctx, "run_finished", std::move(fin_ev));
    }
    ctx->cv.notify_all();

    {
        std::lock_guard<std::mutex> lk(mgr_mtx_);
        auto ait = active_by_session_.find(ctx->session_id);
        if (ait != active_by_session_.end() && ait->second == ctx->run_id) {
            active_by_session_.erase(ait);
        }
        completed_order_.push_back(ctx->run_id);
        prune_completed_runs_locked();
    }
}

} // namespace phollama
