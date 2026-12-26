#include "phollama/chat.hpp"
#include "phollama/json.hpp"
#include "phollama/tokenizer.hpp"
#include "phollama/tui.hpp"
#include "phollama/version.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#if !defined(_WIN32)
#include <netinet/tcp.h>
#endif
#include <sstream>
#include <stdexcept>
#include "socket_io.hpp"
#include "console_io.hpp"

namespace phollama {
namespace {

std::atomic<std::atomic<bool>*> g_chat_active_cancel{nullptr};
std::atomic<bool> g_chat_sigint_idle{false};

void handle_chat_sigint(int) {
    if (auto* cf = g_chat_active_cancel.load(std::memory_order_relaxed)) {
        cf->store(true, std::memory_order_relaxed);
    } else {
        g_chat_sigint_idle.store(true, std::memory_order_relaxed);
    }
}

class ScopedChatSigintHandler {
public:
    explicit ScopedChatSigintHandler(bool enable) {
        if (!enable) return;
        g_chat_sigint_idle.store(false, std::memory_order_relaxed);
#ifdef _WIN32
        prev_ = std::signal(SIGINT, handle_chat_sigint);
        installed_ = prev_ != SIG_ERR;
#else
        struct sigaction sa{};
        sa.sa_handler = handle_chat_sigint;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0; // Omit SA_RESTART so blocking stdin reads wake on Ctrl-C
        installed_ = (::sigaction(SIGINT, &sa, &prev_) == 0);
#endif
    }

    ~ScopedChatSigintHandler() {
        if (installed_) {
#ifdef _WIN32
            std::signal(SIGINT, prev_);
#else
            ::sigaction(SIGINT, &prev_, nullptr);
#endif
        }
    }

    ScopedChatSigintHandler(const ScopedChatSigintHandler&) = delete;
    ScopedChatSigintHandler& operator=(const ScopedChatSigintHandler&) = delete;

private:
#ifdef _WIN32
    void (*prev_)(int) = nullptr;
#else
    struct sigaction prev_{};
#endif
    bool installed_ = false;
};

struct ActiveCancelPublishGuard {
    explicit ActiveCancelPublishGuard(std::atomic<bool>* flag) {
        g_chat_active_cancel.store(flag, std::memory_order_release);
    }
    ~ActiveCancelPublishGuard() {
        g_chat_active_cancel.store(nullptr, std::memory_order_release);
    }
    ActiveCancelPublishGuard(const ActiveCancelPublishGuard&) = delete;
    ActiveCancelPublishGuard& operator=(const ActiveCancelPublishGuard&) = delete;
};

std::string trim_ws(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) ++start;
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) --end;
    return std::string(sv.substr(start, end - start));
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

size_t trailing_tag_prefix_len(std::string_view buf, std::string_view tag) {
    const size_t max_check = std::min(buf.size(), tag.size() - 1);
    for (size_t len = max_check; len > 0; --len) {
        if (buf.substr(buf.size() - len) == tag.substr(0, len)) {
            return len;
        }
    }
    return 0;
}

Socket connect_remote_socket(const RemoteChatConfig& cfg, bool set_short_timeouts, std::string& err_out) {
    init_sockets();
    Socket fd = -1;
    if (!cfg.socket_path.empty()) {
        fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            err_out = "socket(AF_UNIX) failed";
            return -1;
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (cfg.socket_path.size() >= sizeof(addr.sun_path)) {
            close_socket(fd);
            err_out = "Unix socket path too long";
            return -1;
        }
        std::strncpy(addr.sun_path, cfg.socket_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            err_out = std::string("connect failed: ") + std::strerror(errno);
            close_socket(fd);
            return -1;
        }
    } else {
        struct addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        struct addrinfo* res = nullptr;
        std::string port_str = std::to_string(cfg.port);
        int gai = ::getaddrinfo(cfg.host.c_str(), port_str.c_str(), &hints, &res);
        if (gai != 0 || !res) {
            err_out = std::string("resolve failed: ") + gai_strerror(gai);
            return -1;
        }
        for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (fd < 0) continue;
#ifdef SO_NOSIGPIPE
            int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            set_timeout(fd, SO_SNDTIMEO, 2);
            if (set_short_timeouts) {
                set_timeout(fd, SO_RCVTIMEO, 2);
            }
            if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
#if !defined(_WIN32) && defined(TCP_NODELAY)
                int nodelay = 1;
                ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
                break;
            }
            close_socket(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (fd < 0) {
            err_out = "cannot connect to " + cfg.host + ":" + port_str;
            return -1;
        }
    }

    if (set_short_timeouts) {
        set_timeout(fd, SO_RCVTIMEO, 3);
    }
    return fd;
}

bool send_all_fd(Socket fd, std::string_view data, std::string& err_out) {
    size_t sent = 0;
    while (sent < data.size()) {
#ifdef MSG_NOSIGNAL
        int flags = MSG_NOSIGNAL;
#else
        int flags = 0;
#endif
        ssize_t n = socket_send(fd, data.data() + sent, data.size() - sent, flags);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            err_out = std::string("send failed: ") + std::strerror(errno);
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

class ChunkedBodyDecoder {
public:
    void feed(std::string_view input, const std::function<void(std::string_view)>& on_bytes) {
        buf_.append(input);
        while (!done_) {
            if (state_ == State::ReadSize) {
                size_t crlf = buf_.find("\r\n");
                if (crlf == std::string::npos) return;
                std::string size_line = buf_.substr(0, crlf);
                buf_.erase(0, crlf + 2);
                size_t semi = size_line.find(';');
                if (semi != std::string::npos) size_line.resize(semi);
                size_line = trim_ws(size_line);
                if (size_line.empty()) {
                    done_ = true;
                    return;
                }
                char* endp = nullptr;
                unsigned long chunk_sz = std::strtoul(size_line.c_str(), &endp, 16);
                if (endp == size_line.c_str()) {
                    done_ = true;
                    return;
                }
                remaining_ = static_cast<size_t>(chunk_sz);
                if (remaining_ == 0) {
                    state_ = State::Done;
                    done_ = true;
                    return;
                }
                state_ = State::ReadData;
            } else if (state_ == State::ReadData) {
                if (buf_.empty()) return;
                size_t take = std::min(remaining_, buf_.size());
                if (take > 0) {
                    on_bytes(std::string_view(buf_.data(), take));
                    buf_.erase(0, take);
                    remaining_ -= take;
                }
                if (remaining_ == 0) {
                    state_ = State::ReadDataCrlf;
                }
            } else if (state_ == State::ReadDataCrlf) {
                if (buf_.size() < 2) return;
                if (buf_[0] == '\r' && buf_[1] == '\n') {
                    buf_.erase(0, 2);
                } else if (buf_[0] == '\n') {
                    buf_.erase(0, 1);
                }
                state_ = State::ReadSize;
            } else {
                done_ = true;
                return;
            }
        }
    }

    bool done() const noexcept { return done_; }

private:
    enum class State { ReadSize, ReadData, ReadDataCrlf, Done };
    State state_ = State::ReadSize;
    size_t remaining_ = 0;
    bool done_ = false;
    std::string buf_;
};

bool headers_indicate_chunked(std::string_view hdr) {
    std::string lower = to_lower_ascii(hdr);
    size_t pos = lower.find("transfer-encoding:");
    if (pos == std::string::npos) return false;
    size_t eol = lower.find('\n', pos);
    std::string_view val = (eol == std::string::npos)
                               ? std::string_view(lower).substr(pos)
                               : std::string_view(lower).substr(pos, eol - pos);
    return val.find("chunked") != std::string_view::npos;
}

bool http_request_simple(const RemoteChatConfig& cfg,
                         std::string_view method,
                         std::string_view path,
                         std::string_view body,
                         int& status_out,
                         std::string& resp_body_out,
                         std::string& err_out) {
    status_out = 0;
    resp_body_out.clear();
    err_out.clear();

    Socket fd = connect_remote_socket(cfg, true, err_out);
    if (fd < 0) return false;

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: " << (cfg.socket_path.empty() ? cfg.host : "localhost") << "\r\n"
        << "Connection: close\r\n";
    if (!cfg.api_key.empty()) {
        req << "Authorization: Bearer " << cfg.api_key << "\r\n";
    }
    if (!body.empty() || method == "POST" || method == "PUT") {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "\r\n";
    if (!body.empty()) req << body;

    if (!send_all_fd(fd, req.str(), err_out)) {
        close_socket(fd);
        return false;
    }

    std::string raw;
    char buf[8192];
    while (true) {
        ssize_t n = socket_recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 8ULL * 1024ULL * 1024ULL) break;
    }
    close_socket(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    size_t sep_len = 4;
    if (hdr_end == std::string::npos) {
        hdr_end = raw.find("\n\n");
        sep_len = 2;
    }
    if (hdr_end == std::string::npos) {
        err_out = "invalid HTTP response from " + cfg.endpoint_description();
        return false;
    }
    std::string hdr = raw.substr(0, hdr_end);
    std::string raw_body = raw.substr(hdr_end + sep_len);
    size_t sp1 = hdr.find(' ');
    if (sp1 != std::string::npos) {
        status_out = std::atoi(hdr.c_str() + sp1 + 1);
    }
    if (headers_indicate_chunked(hdr)) {
        ChunkedBodyDecoder dec;
        dec.feed(raw_body, [&](std::string_view bytes) { resp_body_out.append(bytes); });
    } else {
        resp_body_out = std::move(raw_body);
    }
    return true;
}

class LocalEngineChatBackend final : public ChatBackend {
public:
    explicit LocalEngineChatBackend(InferenceEngine& engine) : engine_(engine) {}

    std::string display_label() const override {
        const auto& m = engine_.metadata();
        std::string label = m.model_name.empty() ? "local-model" : m.model_name;
        if (!m.architecture.empty()) {
            label += " (local, " + m.architecture + ")";
        } else {
            label += " (local)";
        }
        return label;
    }

    std::string current_model() const override {
        return engine_.metadata().model_name;
    }

    bool clear_cache(std::string& err_out) override {
        err_out.clear();
        engine_.clear_prefix_cache();
        return true;
    }

    ChatTurnResult generate_turn(const std::vector<ChatMessage>& history,
                                 const SamplingParams& sp,
                                 const ChatStreamCallbacks& cb,
                                 std::shared_ptr<std::atomic<bool>> cancel_flag) override {
        ChatTurnResult out;
        try {
            if (engine_.uses_chat_orchestration()) {
                SamplingParams turn_sp = sp;
                turn_sp.cancel_flag = cancel_flag;
                turn_sp.prompt_opens_think = false;
                ThinkStreamSplitter splitter(false);
                ChatStreamCallbacks accum_cb;
                accum_cb.on_reasoning = [&](std::string_view sv) {
                    out.reasoning.append(sv);
                    if (cb.on_reasoning) cb.on_reasoning(sv);
                };
                accum_cb.on_content = [&](std::string_view sv) {
                    out.content.append(sv);
                    if (cb.on_content) cb.on_content(sv);
                };
                GenerationResult gen = engine_.generate_chat(
                    history, {}, turn_sp,
                    [&](uint32_t, std::string_view piece) -> bool {
                        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                            return false;
                        }
                        splitter.feed(piece, accum_cb);
                        return true;
                    });
                bool was_cancelled = (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) ||
                                     gen.finish_reason == "cancelled";
                if (!was_cancelled) {
                    splitter.finish(accum_cb);
                }
                out.cancelled = was_cancelled;
                out.stats.backend = gen.stats.backend;
                out.stats.architecture = gen.stats.architecture;
                out.stats.is_photon = gen.stats.is_photon;
                out.stats.prompt_tokens = gen.stats.prompt_tokens;
                out.stats.completion_tokens = gen.stats.completion_tokens;
                out.stats.prefill_ms = gen.stats.prefill_ms;
                out.stats.decode_ms = gen.stats.decode_ms;
                out.stats.tokens_per_sec = gen.stats.tokens_per_sec();
                out.stats.thinking_tokens = gen.stats.thinking_tokens;
                out.stats.finish_reason = gen.finish_reason;
                out.stats.cancelled = was_cancelled;
                return out;
            }
            std::string formatted = engine_.format_chat(history, {}, true);
            SamplingParams turn_sp = sp;
            turn_sp.cancel_flag = cancel_flag;
            for (const auto& ds : engine_.default_stop_sequences()) {
                if (std::find(turn_sp.stop_sequences.begin(), turn_sp.stop_sequences.end(), ds) ==
                    turn_sp.stop_sequences.end()) {
                    turn_sp.stop_sequences.push_back(ds);
                }
            }

            size_t last_open = formatted.rfind("<think>");
            size_t last_close = formatted.rfind("</think>");
            if (last_open != std::string::npos && (last_close == std::string::npos || last_open > last_close)) {
                if (turn_sp.reasoning_budget_tokens == 0) {
                    formatted += "</think>\n\n";
                    turn_sp.prompt_opens_think = false;
                } else {
                    turn_sp.prompt_opens_think = true;
                }
            }

            auto prompt_ids = engine_.tokenize(formatted, true);
            ThinkStreamSplitter splitter(turn_sp.prompt_opens_think);
            ChatStreamCallbacks accum_cb;
            accum_cb.on_reasoning = [&](std::string_view sv) {
                out.reasoning.append(sv);
                if (cb.on_reasoning) cb.on_reasoning(sv);
            };
            accum_cb.on_content = [&](std::string_view sv) {
                out.content.append(sv);
                if (cb.on_content) cb.on_content(sv);
            };

            GenerationResult gen = engine_.generate(
                prompt_ids, turn_sp,
                [&](uint32_t, std::string_view piece) -> bool {
                    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                        return false;
                    }
                    splitter.feed(piece, accum_cb);
                    return true;
                });

            bool was_cancelled = (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) ||
                                 gen.finish_reason == "cancelled";
            if (!was_cancelled) {
                splitter.finish(accum_cb);
            }

            out.cancelled = was_cancelled;
            out.stats.backend = gen.stats.backend;
            out.stats.architecture = gen.stats.architecture;
            out.stats.is_photon = gen.stats.is_photon;
            out.stats.mode = gen.stats.mode;
            out.stats.prompt_tokens = gen.stats.prompt_tokens;
            out.stats.cached_prompt_tokens = gen.stats.cached_prompt_tokens;
            out.stats.completion_tokens = gen.stats.completion_tokens;
            out.stats.prefill_ms = gen.stats.prefill_ms;
            out.stats.decode_ms = gen.stats.decode_ms;
            out.stats.tokens_per_sec = gen.stats.tokens_per_sec();
            out.stats.radix_cache_hit = gen.stats.radix_cache_hit;
            out.stats.disk_kv_cache_hit = gen.stats.disk_kv_cache_hit;
            out.stats.kv_cache_type_k = gen.stats.kv_cache_type_k;
            out.stats.kv_cache_type_v = gen.stats.kv_cache_type_v;
            out.stats.global_kv_bytes = gen.stats.global_kv_bytes;
            out.stats.local_kv_bytes = gen.stats.local_kv_bytes;
            out.stats.kv_reduction_ratio = gen.stats.kv_reduction_ratio;
            out.stats.drafted_tokens = gen.stats.drafted_tokens;
            out.stats.accepted_draft_tokens = gen.stats.accepted_draft_tokens;
            out.stats.thinking_tokens = gen.stats.thinking_tokens;
            out.stats.thinking_budget_forced_close = gen.stats.thinking_budget_forced_close;
            out.stats.finish_reason = gen.finish_reason;
            out.stats.cancelled = was_cancelled;
        } catch (const std::exception& e) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                out.cancelled = true;
                out.stats.cancelled = true;
            } else {
                out.error = e.what();
            }
        }
        return out;
    }

private:
    InferenceEngine& engine_;
};

class RemoteChatBackend final : public ChatBackend {
public:
    explicit RemoteChatBackend(RemoteChatConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.model.empty()) {
            std::string err;
            auto models = fetch_models_internal(err, /*prefer_loaded=*/true);
            if (!err.empty()) {
                throw std::runtime_error("Cannot connect to " + cfg_.endpoint_description() + ": " + err);
            }
            if (models.empty()) {
                throw std::runtime_error("No models registered on " + cfg_.endpoint_description());
            }
            active_model_ = models.front();
        } else {
            active_model_ = cfg_.model;
        }
        active_session_id_ = cfg_.session_id;
    }

    std::string display_label() const override {
        if (!cfg_.remote_label.empty()) {
            return active_model_ + " @ remote:" + cfg_.remote_label + " (" + cfg_.endpoint_description() + ")";
        }
        return active_model_ + " @ " + cfg_.endpoint_description();
    }

    bool supports_detached_sessions() const override {
        return cfg_.prefer_detached_runs;
    }

    std::string active_session_id() const override {
        return active_session_id_;
    }

    void set_active_session_id(const std::string& sid) override {
        active_session_id_ = sid;
    }

    bool resume_latest_requested() const override {
        return cfg_.resume_latest;
    }

    std::vector<ChatSessionInfo> list_sessions(std::string& err_out) override {
        int status = 0;
        std::string body;
        std::vector<ChatSessionInfo> out;
        if (!http_request_simple(cfg_, "GET", "/v1/sessions", "", status, body, err_out)) {
            return out;
        }
        if (status != 200) {
            err_out = "GET /v1/sessions returned HTTP " + std::to_string(status);
            return out;
        }
        try {
            JsonValue j = JsonValue::parse(body);
            const JsonValue& arr = j.at_or_null("sessions");
            if (arr.is_array()) {
                for (const auto& sv : arr.as_array()) {
                    if (!sv.is_object()) continue;
                    ChatSessionInfo info;
                    info.id = sv.at_or_null("id").as_string();
                    info.title = sv.at_or_null("title").as_string();
                    info.model = sv.at_or_null("model").as_string();
                    info.run_status = sv.at_or_null("run_status").as_string_or("idle");
                    info.active_run_id = sv.at_or_null("active_run_id").as_string();
                    info.message_count = static_cast<size_t>(std::max<int64_t>(0, sv.at_or_null("message_count").as_int(0)));
                    if (!info.id.empty()) out.push_back(std::move(info));
                }
            }
        } catch (const std::exception& e) {
            err_out = e.what();
        }
        return out;
    }

    bool load_session(const std::string& session_id,
                      std::vector<ChatMessage>& out_history,
                      std::string& out_run_status,
                      std::string& out_run_id,
                      std::string& err_out) override {
        out_history.clear();
        out_run_status = "idle";
        out_run_id.clear();
        int status = 0;
        std::string body;
        if (!http_request_simple(cfg_, "GET", "/v1/sessions/" + session_id, "", status, body, err_out)) {
            return false;
        }
        if (status != 200) {
            err_out = "GET /v1/sessions/" + session_id + " returned HTTP " + std::to_string(status);
            return false;
        }
        try {
            JsonValue j = JsonValue::parse(body);
            const JsonValue& msgs = j.at_or_null("messages");
            if (msgs.is_array()) {
                for (const auto& mv : msgs.as_array()) {
                    if (!mv.is_object()) continue;
                    std::string role = mv.at_or_null("role").as_string();
                    if (role == "user" || role == "assistant" || role == "system") {
                        ChatMessage cm;
                        cm.role = role;
                        cm.content = mv.at_or_null("content").as_string();
                        out_history.push_back(std::move(cm));
                    }
                }
            }
            const JsonValue& ar = j.at_or_null("active_run");
            if (ar.is_object()) {
                out_run_status = ar.at_or_null("status").as_string_or("idle");
                out_run_id = ar.at_or_null("run_id").as_string();
            }
            active_session_id_ = session_id;
            return true;
        } catch (const std::exception& e) {
            err_out = e.what();
            return false;
        }
    }

    bool approve_pending_tool(bool approved, std::string& err_out) override {
        if (active_session_id_.empty()) {
            err_out = "No active session.";
            return false;
        }
        JsonObject body_obj;
        body_obj["approved"] = approved;
        int status = 0;
        std::string resp;
        if (!http_request_simple(cfg_, "POST", "/v1/sessions/" + active_session_id_ + "/runs/approve",
                                 JsonValue(std::move(body_obj)).dump(), status, resp, err_out)) {
            return false;
        }
        if (status != 200) {
            err_out = "Approve failed (HTTP " + std::to_string(status) + "): " + resp;
            return false;
        }
        return true;
    }

    ChatTurnResult attach_session_events(
        const std::string& session_id,
        const std::string& run_id,
        const ChatStreamCallbacks& cb,
        std::shared_ptr<std::atomic<bool>> cancel_flag) override {
        ChatTurnResult out;
        out.stats.backend = "remote";
        std::string conn_err;
        Socket fd = connect_remote_socket(cfg_, /*set_short_timeouts=*/false, conn_err);
        if (fd < 0) {
            out.error = conn_err;
            return out;
        }
        std::string path = "/v1/sessions/" + session_id + "/events?after_seq=0";
        if (!run_id.empty()) path += "&run_id=" + run_id;

        std::ostringstream req;
        req << "GET " << path << " HTTP/1.1\r\n"
            << "Host: " << (cfg_.socket_path.empty() ? cfg_.host : "localhost") << "\r\n"
            << "Accept: text/event-stream\r\n"
            << "Connection: close\r\n";
        if (!cfg_.api_key.empty()) {
            req << "Authorization: Bearer " << cfg_.api_key << "\r\n";
        }
        req << "\r\n";
        if (!send_all_fd(fd, req.str(), conn_err)) {
            close_socket(fd);
            out.error = conn_err;
            return out;
        }

        bool headers_done = false;
        int http_status = 0;
        bool is_chunked = false;
        bool stream_done = false;
        bool cancel_sent = false;
        std::string raw_buf;
        std::string non200_body;
        SseLineParser sse;
        ChunkedBodyDecoder chunk_dec;

        auto handle_ev = [&](std::string_view data) {
            if (data == "[DONE]") {
                stream_done = true;
                return;
            }
            try {
                JsonValue ev = JsonValue::parse(data);
                if (!ev.is_object()) return;
                std::string type = ev.at_or_null("type").as_string();
                if (type == "snapshot") {
                    const JsonValue& msgs = ev.at_or_null("messages");
                    if (msgs.is_array() && !msgs.as_array().empty()) {
                        const JsonValue& last = msgs.as_array().back();
                        if (last.is_object() && last.at_or_null("role").as_string() == "assistant") {
                            std::string r = last.at_or_null("reasoning").as_string();
                            std::string c = last.at_or_null("content").as_string();
                            if (!r.empty()) { out.reasoning = r; if (cb.on_reasoning) cb.on_reasoning(r); }
                            if (!c.empty()) { out.content = c; if (cb.on_content) cb.on_content(c); }
                        }
                    }
                    const JsonValue& run = ev.at_or_null("run");
                    if (run.is_object()) {
                        std::string st = run.at_or_null("status").as_string();
                        if (st == "waiting_approval") {
                            std::string tn = run.at_or_null("pending_tool_name").as_string();
                            if (cb.on_content) cb.on_content("\n[awaiting approval for tool '" + tn + "': type /approve or /deny]\n");
                        }
                    }
                } else if (type == "reasoning_delta") {
                    std::string d = ev.at_or_null("delta").as_string();
                    if (!d.empty()) {
                        out.reasoning.append(d);
                        if (cb.on_reasoning) cb.on_reasoning(d);
                    }
                } else if (type == "think_closed") {
                    if (cb.on_think_end) cb.on_think_end();
                } else if (type == "content_delta") {
                    std::string d = ev.at_or_null("delta").as_string();
                    if (!d.empty()) {
                        out.content.append(d);
                        if (cb.on_content) cb.on_content(d);
                    }
                } else if (type == "tool_approval_required") {
                    std::string tn = ev.at_or_null("name").as_string();
                    if (cb.on_content) cb.on_content("\n[awaiting approval for tool '" + tn + "': type /approve or /deny]\n");
                } else if (type == "tool_start") {
                    std::string tn = ev.at_or_null("name").as_string();
                    if (cb.on_content) cb.on_content("\n[tool: " + tn + " running...]\n");
                } else if (type == "tool_done") {
                    std::string tn = ev.at_or_null("name").as_string();
                    std::string st = ev.at_or_null("status").as_string();
                    if (cb.on_content) cb.on_content("[tool: " + tn + " " + st + "]\n");
                } else if (type == "assistant_done") {
                    std::string c = ev.at_or_null("content").as_string();
                    if (!c.empty()) out.content = c;
                    std::string r = ev.at_or_null("reasoning").as_string();
                    if (!r.empty()) out.reasoning = r;
                    const JsonValue& m = ev.at_or_null("metrics");
                    if (m.is_object()) {
                        out.stats.backend = m.at_or_null("backend").as_string_or(out.stats.backend);
                        out.stats.architecture = m.at_or_null("architecture").as_string();
                        out.stats.is_photon = m.at_or_null("is_photon").as_bool(out.stats.is_photon);
                        std::string mstr = m.at_or_null("mode").as_string();
                        if (mstr == "recgen") out.stats.mode = InferenceMode::RecGen;
                        else if (mstr == "hiergen") out.stats.mode = InferenceMode::HierGen;
                        out.stats.prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("prompt_tokens").as_int(0)));
                        out.stats.cached_prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("cached_prompt_tokens").as_int(0)));
                        out.stats.completion_tokens = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("completion_tokens").as_int(0)));
                        out.stats.prefill_ms = m.at_or_null("prefill_ms").as_double(0.0);
                        out.stats.decode_ms = m.at_or_null("decode_ms").as_double(0.0);
                        out.stats.tokens_per_sec = m.at_or_null("tokens_per_sec").as_double(0.0);
                        out.stats.radix_cache_hit = m.at_or_null("radix_cache_hit").as_bool(false);
                        out.stats.disk_kv_cache_hit = m.at_or_null("disk_kv_cache_hit").as_bool(false);
                        if (m.at_or_null("kv_cache_type_k").is_string()) {
                            out.stats.kv_cache_type_k = m.at_or_null("kv_cache_type_k").as_string();
                        }
                        if (m.at_or_null("kv_cache_type_v").is_string()) {
                            out.stats.kv_cache_type_v = m.at_or_null("kv_cache_type_v").as_string();
                        }
                        out.stats.global_kv_bytes = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("global_kv_bytes").as_int(0)));
                        out.stats.local_kv_bytes = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("local_kv_bytes").as_int(0)));
                        out.stats.kv_reduction_ratio = m.at_or_null("kv_reduction_ratio").as_double(1.0);
                        out.stats.drafted_tokens = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("drafted_tokens").as_int(0)));
                        out.stats.accepted_draft_tokens = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("accepted_draft_tokens").as_int(0)));
                        out.stats.thinking_tokens = static_cast<size_t>(std::max<int64_t>(0, m.at_or_null("thinking_tokens").as_int(0)));
                        out.stats.thinking_budget_forced_close = m.at_or_null("thinking_budget_forced_close").as_bool(false);
                    }
                    out.stats.finish_reason = ev.at_or_null("finish_reason").as_string();
                } else if (type == "run_finished") {
                    std::string st = ev.at_or_null("status").as_string();
                    if (st == "cancelled") {
                        out.cancelled = true;
                        out.stats.cancelled = true;
                    } else if (st == "error") {
                        out.error = ev.at_or_null("error").as_string_or("Remote run failed");
                    }
                    stream_done = true;
                }
            } catch (...) {}
        };

        auto feed = [&](std::string_view bytes) {
            if (http_status != 200) {
                if (non200_body.size() < 65536) non200_body.append(bytes);
                return;
            }
            if (is_chunked) {
                chunk_dec.feed(bytes, [&](std::string_view d) { sse.feed(d, handle_ev); });
                if (chunk_dec.done()) stream_done = true;
            } else {
                sse.feed(bytes, handle_ev);
            }
        };

        char rbuf[8192];
        while (!stream_done) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                if (!cancel_sent) {
                    cancel_sent = true;
                    int cst = 0;
                    std::string cbod, cerr;
                    JsonObject co;
                    if (!run_id.empty()) co["run_id"] = run_id;
                    (void)http_request_simple(cfg_, "POST", "/v1/sessions/" + session_id + "/runs/cancel",
                                              JsonValue(std::move(co)).dump(), cst, cbod, cerr);
                }
                out.cancelled = true;
                out.stats.cancelled = true;
                break;
            }
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = poll_sockets(&pfd, 1, 50);
            if (pr < 0) {
                if (errno == EINTR) continue;
                out.error = std::string("poll failed: ") + std::strerror(errno);
                break;
            }
            if (pr == 0) continue;
            ssize_t n = socket_recv(fd, rbuf, sizeof(rbuf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                out.error = std::string("recv failed: ") + std::strerror(errno);
                break;
            }
            if (n == 0) {
                sse.finish(handle_ev);
                break;
            }
            if (!headers_done) {
                raw_buf.append(rbuf, static_cast<size_t>(n));
                size_t hend = raw_buf.find("\r\n\r\n");
                size_t slen = 4;
                if (hend == std::string::npos) { hend = raw_buf.find("\n\n"); slen = 2; }
                if (hend != std::string::npos) {
                    headers_done = true;
                    std::string hdr = raw_buf.substr(0, hend);
                    std::string rest = raw_buf.substr(hend + slen);
                    raw_buf.clear();
                    size_t sp1 = hdr.find(' ');
                    if (sp1 != std::string::npos) http_status = std::atoi(hdr.c_str() + sp1 + 1);
                    is_chunked = headers_indicate_chunked(hdr);
                    if (!rest.empty()) feed(rest);
                }
            } else {
                feed(std::string_view(rbuf, static_cast<size_t>(n)));
            }
        }
        close_socket(fd);
        if (!out.cancelled && out.error.empty() && http_status != 200) {
            out.error = "HTTP " + std::to_string(http_status) + (non200_body.empty() ? "" : (": " + trim_ws(non200_body)));
        }
        return out;
    }

    std::string current_model() const override {
        return active_model_;
    }

    bool supports_model_switch() const override {
        return true;
    }

    std::vector<std::string> list_models(std::string& err_out) override {
        return fetch_models_internal(err_out, /*prefer_loaded=*/false);
    }

    bool switch_model(const std::string& model_id, std::string& err_out) override {
        err_out.clear();
        if (model_id.empty()) {
            err_out = "Model id cannot be empty.";
            return false;
        }
        std::string list_err;
        auto models = fetch_models_internal(list_err, /*prefer_loaded=*/false);
        if (!list_err.empty()) {
            err_out = list_err;
            return false;
        }
        if (!models.empty() &&
            std::find(models.begin(), models.end(), model_id) == models.end()) {
            err_out = "Model '" + model_id + "' not found on server (run /models to list).";
            return false;
        }
        active_model_ = model_id;
        return true;
    }

    bool clear_cache(std::string& err_out) override {
        int status = 0;
        std::string body;
        if (!http_request_simple(cfg_, "POST", "/v1/cache/clear", "", status, body, err_out)) {
            return false;
        }
        if (status != 200) {
            err_out = "HTTP " + std::to_string(status);
            return false;
        }
        return true;
    }

    ChatTurnResult generate_turn(const std::vector<ChatMessage>& history,
                                 const SamplingParams& sp,
                                 const ChatStreamCallbacks& cb,
                                 std::shared_ptr<std::atomic<bool>> cancel_flag) override {
        if (cfg_.prefer_detached_runs) {
            if (active_session_id_.empty()) {
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                active_session_id_ = "sess_" + std::to_string(ms);
            }
            JsonObject payload;
            payload["model"] = active_model_;
            payload["max_tokens"] = static_cast<int64_t>(sp.max_tokens);
            payload["temperature"] = static_cast<double>(sp.temperature);
            payload["top_p"] = static_cast<double>(sp.top_p);
            payload["top_k"] = static_cast<int64_t>(sp.top_k);
            if (sp.min_p > 0.0f) payload["min_p"] = static_cast<double>(sp.min_p);
            if (sp.repeat_penalty != 1.0f) payload["repeat_penalty"] = static_cast<double>(sp.repeat_penalty);
            if (sp.presence_penalty != 0.0f) payload["presence_penalty"] = static_cast<double>(sp.presence_penalty);
            if (sp.frequency_penalty != 0.0f) payload["frequency_penalty"] = static_cast<double>(sp.frequency_penalty);
            if (sp.reasoning_budget_tokens >= 0) payload["reasoning_budget_tokens"] = static_cast<int64_t>(sp.reasoning_budget_tokens);
            if (sp.enable_answer_room) {
                payload["answer_room"] = true;
                if (sp.answer_room_tokens > 0) payload["answer_room_tokens"] = static_cast<int64_t>(sp.answer_room_tokens);
            }
            if (sp.seed != 12345) payload["seed"] = static_cast<int64_t>(sp.seed);
            JsonArray msgs;
            for (const auto& m : history) {
                JsonObject mj;
                mj["role"] = m.role;
                mj["content"] = m.content;
                msgs.emplace_back(std::move(mj));
            }
            payload["messages"] = std::move(msgs);

            int rstatus = 0;
            std::string rbody, rerr;
            bool ok = http_request_simple(cfg_, "POST", "/v1/sessions/" + active_session_id_ + "/runs",
                                          JsonValue(std::move(payload)).dump(), rstatus, rbody, rerr);
            if (ok && rstatus == 200) {
                std::string run_id;
                try {
                    JsonValue rj = JsonValue::parse(rbody);
                    run_id = rj.at_or_null("run_id").as_string();
                } catch (...) {}
                return attach_session_events(active_session_id_, run_id, cb, cancel_flag);
            }
            if (ok && rstatus == 409) {
                std::string active_rid;
                try {
                    JsonValue rj = JsonValue::parse(rbody);
                    active_rid = rj.at_or_null("active_run").at_or_null("run_id").as_string();
                } catch (...) {}
                return attach_session_events(active_session_id_, active_rid, cb, cancel_flag);
            }
            if (!ok || rstatus != 404) {
                // Fall back to direct streaming only on 404 (older server).
                if (ok && rstatus >= 400) {
                    ChatTurnResult er;
                    er.error = "HTTP " + std::to_string(rstatus) + ": " + trim_ws(rbody);
                    return er;
                }
            }
        }
        ChatTurnResult out;
        out.stats.backend = "remote";

        JsonObject payload;
        payload["model"] = active_model_;
        payload["stream"] = true;
        JsonObject stream_opts;
        stream_opts["include_usage"] = true;
        payload["stream_options"] = std::move(stream_opts);
        payload["max_tokens"] = static_cast<int64_t>(sp.max_tokens);
        payload["temperature"] = static_cast<double>(sp.temperature);
        if (!sp.omit_top_p) payload["top_p"] = static_cast<double>(sp.top_p);
        if (!sp.omit_top_k) payload["top_k"] = static_cast<int64_t>(sp.top_k);
        if (sp.min_p > 0.0f) payload["min_p"] = static_cast<double>(sp.min_p);
        if (sp.repeat_penalty != 1.0f) payload["repeat_penalty"] = static_cast<double>(sp.repeat_penalty);
        if (sp.presence_penalty != 0.0f) payload["presence_penalty"] = static_cast<double>(sp.presence_penalty);
        if (sp.frequency_penalty != 0.0f) payload["frequency_penalty"] = static_cast<double>(sp.frequency_penalty);
        if (sp.reasoning_budget_tokens >= 0) {
            payload["reasoning_budget_tokens"] = static_cast<int64_t>(sp.reasoning_budget_tokens);
        }
        if (sp.enable_answer_room) {
            payload["answer_room"] = true;
            if (sp.answer_room_tokens > 0) {
                payload["answer_room_tokens"] = static_cast<int64_t>(sp.answer_room_tokens);
            }
        }
        if (sp.seed != 12345) {
            payload["seed"] = static_cast<int64_t>(sp.seed);
        }

        JsonArray msgs;
        for (const auto& m : history) {
            JsonObject mj;
            mj["role"] = m.role;
            mj["content"] = m.content;
            msgs.emplace_back(std::move(mj));
        }
        payload["messages"] = std::move(msgs);

        std::string req_body = JsonValue(std::move(payload)).dump();

        std::string conn_err;
        Socket fd = connect_remote_socket(cfg_, /*set_short_timeouts=*/false, conn_err);
        if (fd < 0) {
            out.error = conn_err;
            return out;
        }

        std::ostringstream req;
        req << "POST /v1/chat/completions HTTP/1.1\r\n"
            << "Host: " << (cfg_.socket_path.empty() ? cfg_.host : "localhost") << "\r\n"
            << "Content-Type: application/json\r\n"
            << "Accept: text/event-stream\r\n"
            << "Connection: close\r\n"
            << "Content-Length: " << req_body.size() << "\r\n";
        if (!cfg_.api_key.empty()) {
            req << "Authorization: Bearer " << cfg_.api_key << "\r\n";
        }
        req << "\r\n" << req_body;

        if (!send_all_fd(fd, req.str(), conn_err)) {
            close_socket(fd);
            out.error = conn_err;
            return out;
        }

        const auto t_start = std::chrono::steady_clock::now();
        bool first_token_seen = false;
        auto t_first = t_start;

        bool headers_done = false;
        int http_status = 0;
        bool is_chunked = false;
        std::string raw_buf;
        std::string non200_body;

        SseLineParser sse;
        ChunkedBodyDecoder chunk_dec;
        bool stream_done = false;
        bool got_server_metrics = false;

        auto handle_sse_event = [&](std::string_view data) {
            if (data == "[DONE]") {
                stream_done = true;
                return;
            }
            try {
                JsonValue ev = JsonValue::parse(data);
                if (!ev.is_object()) return;

                if (ev.at_or_null("model").is_string() && out.stats.architecture.empty()) {
                    // Fallback architecture hint only if metrics omit it
                }

                const JsonValue& choices = ev.at_or_null("choices");
                if (choices.is_array() && !choices.as_array().empty()) {
                    const JsonValue& c0 = choices.as_array()[0];
                    const JsonValue& delta = c0.at_or_null("delta");
                    if (delta.is_object()) {
                        const JsonValue& rc = delta.at_or_null("reasoning_content");
                        if (rc.is_string() && !rc.as_string().empty()) {
                            if (!first_token_seen) {
                                first_token_seen = true;
                                t_first = std::chrono::steady_clock::now();
                            }
                            out.reasoning.append(rc.as_string());
                            if (cb.on_reasoning) cb.on_reasoning(rc.as_string());
                        }
                        const JsonValue& ct = delta.at_or_null("content");
                        if (ct.is_string() && !ct.as_string().empty()) {
                            if (!first_token_seen) {
                                first_token_seen = true;
                                t_first = std::chrono::steady_clock::now();
                            }
                            out.content.append(ct.as_string());
                            if (cb.on_content) cb.on_content(ct.as_string());
                        }
                    }
                    if (c0.at_or_null("finish_reason").is_string()) {
                        out.stats.finish_reason = c0.at_or_null("finish_reason").as_string();
                    }
                }

                const JsonValue& usage = ev.at_or_null("usage");
                if (usage.is_object()) {
                    out.stats.prompt_tokens = static_cast<size_t>(std::max<int64_t>(0, usage.at_or_null("prompt_tokens").as_int(0)));
                    out.stats.completion_tokens = static_cast<size_t>(std::max<int64_t>(0, usage.at_or_null("completion_tokens").as_int(0)));
                    const JsonValue& pd = usage.at_or_null("prompt_tokens_details");
                    if (pd.is_object() && pd.contains("cached_tokens")) {
                        out.stats.cached_prompt_tokens = static_cast<size_t>(
                            std::max<int64_t>(0, pd.at_or_null("cached_tokens").as_int(0)));
                    }
                    const JsonValue& cd = usage.at_or_null("completion_tokens_details");
                    if (cd.is_object() && cd.contains("reasoning_tokens")) {
                        out.stats.thinking_tokens = static_cast<size_t>(
                            std::max<int64_t>(0, cd.at_or_null("reasoning_tokens").as_int(0)));
                    }
                }

                const JsonValue& pm = ev.at_or_null("x_phollama_metrics");
                if (pm.is_object()) {
                    got_server_metrics = true;
                    if (pm.at_or_null("backend").is_string()) {
                        out.stats.backend = pm.at_or_null("backend").as_string();
                    }
                    if (pm.at_or_null("architecture").is_string()) {
                        out.stats.architecture = pm.at_or_null("architecture").as_string();
                    }
                    out.stats.prefill_ms = pm.at_or_null("prefill_ms").as_double(out.stats.prefill_ms);
                    out.stats.decode_ms = pm.at_or_null("decode_ms").as_double(out.stats.decode_ms);
                    out.stats.tokens_per_sec = pm.at_or_null("tokens_per_sec").as_double(out.stats.tokens_per_sec);
                    if (pm.contains("cached_prompt_tokens")) {
                        out.stats.cached_prompt_tokens = static_cast<size_t>(
                            std::max<int64_t>(0, pm.at_or_null("cached_prompt_tokens").as_int(0)));
                    }
                    out.stats.radix_cache_hit = pm.at_or_null("radix_cache_hit").as_bool(out.stats.radix_cache_hit);
                    out.stats.disk_kv_cache_hit = pm.at_or_null("disk_kv_cache_hit").as_bool(out.stats.disk_kv_cache_hit);
                    if (pm.at_or_null("kv_cache_type_k").is_string()) {
                        out.stats.kv_cache_type_k = pm.at_or_null("kv_cache_type_k").as_string();
                    }
                    if (pm.at_or_null("kv_cache_type_v").is_string()) {
                        out.stats.kv_cache_type_v = pm.at_or_null("kv_cache_type_v").as_string();
                    }
                    out.stats.global_kv_bytes = static_cast<size_t>(
                        std::max<int64_t>(0, pm.at_or_null("global_kv_bytes").as_int(0)));
                    out.stats.local_kv_bytes = static_cast<size_t>(
                        std::max<int64_t>(0, pm.at_or_null("local_kv_bytes").as_int(0)));
                    out.stats.kv_reduction_ratio = pm.at_or_null("kv_reduction_ratio").as_double(out.stats.kv_reduction_ratio);
                    out.stats.drafted_tokens = static_cast<size_t>(
                        std::max<int64_t>(0, pm.at_or_null("drafted_tokens").as_int(0)));
                    out.stats.accepted_draft_tokens = static_cast<size_t>(
                        std::max<int64_t>(0, pm.at_or_null("accepted_draft_tokens").as_int(0)));
                    if (pm.contains("thinking_tokens")) {
                        out.stats.thinking_tokens = static_cast<size_t>(
                            std::max<int64_t>(0, pm.at_or_null("thinking_tokens").as_int(0)));
                    }
                    out.stats.thinking_budget_forced_close =
                        pm.at_or_null("thinking_budget_forced_close").as_bool(out.stats.thinking_budget_forced_close);
                    std::string mstr = pm.at_or_null("mode").as_string();
                    if (mstr == "recgen") out.stats.mode = InferenceMode::RecGen;
                    else if (mstr == "hiergen") out.stats.mode = InferenceMode::HierGen;
                }

                if (ev.at_or_null("x_photon_metrics").is_object()) {
                    out.stats.is_photon = true;
                }
            } catch (const std::exception&) {
            }
        };

        auto feed_body_bytes = [&](std::string_view bytes) {
            if (http_status != 200) {
                if (non200_body.size() < 65536) {
                    non200_body.append(bytes);
                }
                return;
            }
            if (is_chunked) {
                chunk_dec.feed(bytes, [&](std::string_view decoded) {
                    sse.feed(decoded, handle_sse_event);
                });
                if (chunk_dec.done()) stream_done = true;
            } else {
                sse.feed(bytes, handle_sse_event);
            }
        };

        char rbuf[8192];
        while (!stream_done) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                out.cancelled = true;
                out.stats.cancelled = true;
                break;
            }

            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            int pr = poll_sockets(&pfd, 1, 50);
            if (pr < 0) {
                if (errno == EINTR) continue;
                out.error = std::string("poll failed: ") + std::strerror(errno);
                break;
            }
            if (pr == 0) continue;

            ssize_t n = socket_recv(fd, rbuf, sizeof(rbuf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                out.error = std::string("recv failed: ") + std::strerror(errno);
                break;
            }
            if (n == 0) {
                sse.finish(handle_sse_event);
                break;
            }

            if (!headers_done) {
                raw_buf.append(rbuf, static_cast<size_t>(n));
                size_t hdr_end = raw_buf.find("\r\n\r\n");
                size_t sep_len = 4;
                if (hdr_end == std::string::npos) {
                    hdr_end = raw_buf.find("\n\n");
                    sep_len = 2;
                }
                if (hdr_end != std::string::npos) {
                    headers_done = true;
                    std::string hdr = raw_buf.substr(0, hdr_end);
                    std::string rest = raw_buf.substr(hdr_end + sep_len);
                    raw_buf.clear();

                    size_t sp1 = hdr.find(' ');
                    if (sp1 != std::string::npos) {
                        http_status = std::atoi(hdr.c_str() + sp1 + 1);
                    }
                    is_chunked = headers_indicate_chunked(hdr);
                    if (!rest.empty()) {
                        feed_body_bytes(rest);
                    }
                }
            } else {
                feed_body_bytes(std::string_view(rbuf, static_cast<size_t>(n)));
            }
        }

        close_socket(fd);

        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            out.cancelled = true;
            out.stats.cancelled = true;
        }

        if (!out.cancelled && out.error.empty() && http_status != 200) {
            std::string msg = "HTTP " + std::to_string(http_status);
            if (!non200_body.empty()) {
                try {
                    JsonValue err_j = JsonValue::parse(non200_body);
                    const JsonValue& eo = err_j.at_or_null("error");
                    if (eo.is_object() && eo.at_or_null("message").is_string()) {
                        msg += ": " + eo.at_or_null("message").as_string();
                    }
                } catch (...) {
                    msg += ": " + trim_ws(non200_body);
                }
            }
            out.error = std::move(msg);
            return out;
        }

        const auto t_end = std::chrono::steady_clock::now();
        if (!got_server_metrics) {
            if (out.stats.prefill_ms <= 0.0 && first_token_seen) {
                out.stats.prefill_ms =
                    std::chrono::duration<double, std::milli>(t_first - t_start).count();
            }
            if (first_token_seen && out.stats.completion_tokens > 1) {
                if (out.stats.decode_ms <= 0.0) {
                    out.stats.decode_ms =
                        std::chrono::duration<double, std::milli>(t_end - t_first).count();
                }
                if (out.stats.tokens_per_sec <= 0.0 && out.stats.decode_ms > 0.0) {
                    out.stats.tokens_per_sec =
                        static_cast<double>(out.stats.completion_tokens - 1) * 1000.0 / out.stats.decode_ms;
                }
            }
        }

        return out;
    }

private:
    std::vector<std::string> fetch_models_internal(std::string& err_out, bool prefer_loaded) const {
        int status = 0;
        std::string body;
        std::vector<std::string> models;
        if (!http_request_simple(cfg_, "GET", "/v1/models", "", status, body, err_out)) {
            return models;
        }
        if (status != 200) {
            err_out = "GET /v1/models returned HTTP " + std::to_string(status);
            return models;
        }
        try {
            JsonValue root = JsonValue::parse(body);
            const JsonValue& data = root.at_or_null("data");
            if (data.is_array()) {
                std::string loaded_first;
                for (const auto& item : data.as_array()) {
                    std::string id = item.at_or_null("id").as_string();
                    if (id.empty()) continue;
                    if (prefer_loaded && loaded_first.empty() && item.at_or_null("loaded").as_bool(false)) {
                        loaded_first = id;
                    }
                    models.push_back(std::move(id));
                }
                if (prefer_loaded && !loaded_first.empty()) {
                    auto it = std::find(models.begin(), models.end(), loaded_first);
                    if (it != models.end() && it != models.begin()) {
                        std::rotate(models.begin(), it, it + 1);
                    }
                }
            }
        } catch (const std::exception& e) {
            err_out = std::string("failed to parse /v1/models JSON: ") + e.what();
        }
        return models;
    }

    RemoteChatConfig cfg_;
    std::string active_model_;
    std::string active_session_id_;
};

std::string fmt_ms_metric(double ms) {
    char buf[32];
    if (ms >= 10000.0) {
        std::snprintf(buf, sizeof(buf), "%.1f s", ms / 1000.0);
    } else if (ms >= 1000.0) {
        std::snprintf(buf, sizeof(buf), "%.2f s", ms / 1000.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f ms", ms);
    }
    return std::string(buf);
}

void print_chat_help(std::ostream& out, const ChatBackend& backend) {
    out << "Chat commands:\n"
        << "  /help                 Show this help\n"
        << "  /clear, /reset        Clear conversation history and prefix KV cache\n"
        << "  /compact [off|low|medium|high]  Summarize earlier turns to free context\n"
        << "  /system [text|off]    Show, set, or clear system prompt (resets history)\n"
        << "  /think [on|off|hide]  Show, disable budget, or hide <think> output\n"
        << "  /temp <value>         Set sampling temperature\n"
        << "  /max-tokens <n>       Set max completion tokens per turn\n"
        << "  /stats [on|off]       Show session summary or toggle per-turn stats\n"
        << "  /models               List available models\n";
    if (backend.supports_model_switch()) {
        out << "  /model <id>           Switch active remote model (resets history)\n";
    }
    if (backend.supports_detached_sessions()) {
        out << "  /sessions             List server sessions and background run status\n"
            << "  /attach [id|latest]   Attach to a server session (resumes live stream)\n"
            << "  /new                  Start a fresh server session\n"
            << "  /approve | /deny      Approve or deny a waiting remote tool call\n"
            << "  /detach               Exit chat without stopping remote runs\n";
    }
    out << "  /exit, /quit          Exit chat (or Ctrl-D; Ctrl-C cancels generation)\n"
        << "  \"\"\"                   Start/end multi-line input (or Shift+Enter / line ending with \\)\n";
}

size_t utf8_prev_cp(const std::string& s, size_t pos) noexcept {
    if (pos == 0) return 0;
    size_t p = std::min(pos, s.size()) - 1;
    while (p > 0 && (static_cast<unsigned char>(s[p]) & 0xC0u) == 0x80u) {
        --p;
    }
    return p;
}

size_t utf8_next_cp(const std::string& s, size_t pos) noexcept {
    if (pos >= s.size()) return s.size();
    size_t p = pos + 1;
    while (p < s.size() && (static_cast<unsigned char>(s[p]) & 0xC0u) == 0x80u) {
        ++p;
    }
    return p;
}

size_t utf8_expected_len(unsigned char b0) noexcept {
    if ((b0 & 0x80u) == 0u) return 1;
    if ((b0 & 0xE0u) == 0xC0u) return 2;
    if ((b0 & 0xF0u) == 0xE0u) return 3;
    if ((b0 & 0xF8u) == 0xF0u) return 4;
    return 1;
}

void editor_history_up(ChatLineEditorState& st) {
    if (st.history.empty() || st.history_idx == 0) return;
    if (st.history_idx >= st.history.size()) {
        st.draft_backup = st.buf;
        st.history_idx = st.history.size();
    }
    --st.history_idx;
    st.buf = st.history[st.history_idx];
    st.cursor = st.buf.size();
}

void editor_history_down(ChatLineEditorState& st) {
    if (st.history_idx >= st.history.size()) return;
    ++st.history_idx;
    if (st.history_idx == st.history.size()) {
        st.buf = st.draft_backup;
    } else {
        st.buf = st.history[st.history_idx];
    }
    st.cursor = st.buf.size();
}

void editor_erase_prev_word(ChatLineEditorState& st) {
    if (st.cursor == 0) return;
    size_t p = st.cursor;
    while (p > 0 && std::isspace(static_cast<unsigned char>(st.buf[p - 1]))) {
        --p;
    }
    while (p > 0 && !std::isspace(static_cast<unsigned char>(st.buf[p - 1]))) {
        --p;
    }
    st.buf.erase(p, st.cursor - p);
    st.cursor = p;
}

void editor_insert_paste_normalized(ChatLineEditorState& st, std::string_view raw) {
    std::string norm;
    norm.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        char c = raw[i];
        if (c == '\r') {
            if (i + 1 < raw.size() && raw[i + 1] == '\n') ++i;
            norm.push_back('\n');
        } else if (c == '\n' || c == '\t' || static_cast<unsigned char>(c) >= 0x20u) {
            norm.push_back(c);
        }
    }
    if (!norm.empty()) {
        st.buf.insert(st.cursor, norm);
        st.cursor += norm.size();
    }
}

class ScopedChatRawInput {
public:
    ScopedChatRawInput() {
        if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) return;
#ifdef _WIN32
        if (!console_.enable()) return;
#else
        if (::tcgetattr(STDIN_FILENO, &orig_) != 0) return;

        termios raw = orig_;
        raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO | ISIG | IEXTEN);
        raw.c_iflag &= ~static_cast<tcflag_t>(IXON | ICRNL | INLCR | IGNCR);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return;
#endif
        active_ = true;
        const char* bp_on = "\x1b[?2004h";
        (void)::write(STDOUT_FILENO, bp_on, std::strlen(bp_on));
    }

    ~ScopedChatRawInput() {
        if (!active_) return;
        const char* bp_off = "\x1b[?2004l";
        (void)::write(STDOUT_FILENO, bp_off, std::strlen(bp_off));
#ifndef _WIN32
        ::tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_);
#endif
        active_ = false;
    }

    bool active() const noexcept { return active_; }

    ScopedChatRawInput(const ScopedChatRawInput&) = delete;
    ScopedChatRawInput& operator=(const ScopedChatRawInput&) = delete;

private:
#ifdef _WIN32
    WindowsConsole console_;
#else
    termios orig_{};
#endif
    bool active_ = false;
};

int query_tty_cols() {
#ifdef _WIN32
    int cols = 80, rows = 24;
    console_size(cols, rows);
    return cols;
#else
    struct winsize ws{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        return std::max<int>(20, static_cast<int>(ws.ws_col));
    }
    return 80;
#endif

}

void write_stdout_fd_all(std::string_view s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::write(STDOUT_FILENO, s.data() + sent, s.size() - sent);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        sent += static_cast<size_t>(n);
    }
}

struct RenderedPromptLayout {
    int cursor_row = 0;
    int cursor_col = 0;
    int end_row = 0;
    std::string ansi_body;
};

RenderedPromptLayout build_prompt_layout(const ChatLineEditorState& st,
                                         std::string_view first_prompt,
                                         std::string_view cont_prompt,
                                         bool color,
                                         int cols) {
    RenderedPromptLayout layout;
    const int wrap_limit = std::max(10, cols - 1);
    std::string out;
    int row = 0;
    int col = 0;
    bool cursor_set = false;

    auto emit_prompt_str = [&](std::string_view p) {
        if (color) out += "\x1b[1;36m";
        out.append(p);
        if (color) out += "\x1b[0m";
        col += static_cast<int>(utf8_display_width(p));
    };

    emit_prompt_str(first_prompt);

    const std::string& b = st.buf;
    size_t i = 0;
    while (i < b.size()) {
        if (!cursor_set && i == st.cursor) {
            layout.cursor_row = row;
            layout.cursor_col = col;
            cursor_set = true;
        }

        if (b[i] == '\n') {
            out.push_back('\n');
            ++row;
            col = 0;
            emit_prompt_str(cont_prompt);
            ++i;
            continue;
        }

        if (b[i] == '\t') {
            if (col + 2 > wrap_limit) {
                out.push_back('\n');
                ++row;
                col = 0;
            }
            out += "  ";
            col += 2;
            ++i;
            continue;
        }

        size_t len = utf8_expected_len(static_cast<unsigned char>(b[i]));
        if (i + len > b.size()) len = 1;
        std::string_view glyph(b.data() + i, len);
        int gw = std::max(1, static_cast<int>(utf8_display_width(glyph)));
        if (col + gw > wrap_limit) {
            out.push_back('\n');
            ++row;
            col = 0;
        }
        out.append(glyph);
        col += gw;
        i += len;
    }

    if (!cursor_set) {
        layout.cursor_row = row;
        layout.cursor_col = col;
    }
    layout.end_row = row;
    layout.ansi_body = std::move(out);
    return layout;
}

void redraw_tty_line(const ChatLineEditorState& st,
                     std::string_view first_prompt,
                     std::string_view cont_prompt,
                     bool color,
                     int& prev_cursor_row,
                     int& last_end_row,
                     int& last_cursor_row) {
    int cols = query_tty_cols();
    RenderedPromptLayout layout = build_prompt_layout(st, first_prompt, cont_prompt, color, cols);

    std::string seq;
    if (prev_cursor_row > 0) {
        seq += "\x1b[" + std::to_string(prev_cursor_row) + "A";
    }
    seq += "\r\x1b[J";
    seq += layout.ansi_body;

    if (layout.end_row > layout.cursor_row) {
        seq += "\x1b[" + std::to_string(layout.end_row - layout.cursor_row) + "A";
    }
    seq += "\r";
    if (layout.cursor_col > 0) {
        seq += "\x1b[" + std::to_string(layout.cursor_col) + "C";
    }

    write_stdout_fd_all(seq);
    prev_cursor_row = layout.cursor_row;
    last_cursor_row = layout.cursor_row;
    last_end_row = layout.end_row;
}

ChatLineStatus read_tty_line(std::string& line_out,
                             const std::vector<std::string>& input_history,
                             bool need_more_lines,
                             bool color) {
    const std::string_view first_prompt = need_more_lines ? "... " : ">>> ";
    const std::string_view cont_prompt = "... ";

    ScopedChatRawInput raw_guard;
    ChatLineEditorState st;
    st.history = input_history;
    st.history_idx = st.history.size();

    int prev_cursor_row = 0;
    int last_end_row = 0;
    int last_cursor_row = 0;
    redraw_tty_line(st, first_prompt, cont_prompt, color, prev_cursor_row, last_end_row, last_cursor_row);

    std::string pending;
    ChatLineStatus status = ChatLineStatus::Submitted;
    bool finished = false;

    while (!finished) {
        const int timeout_ms = pending.empty() ? -1 : 25;
        int pr = wait_console(timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            status = ChatLineStatus::Eof;
            finished = true;
            break;
        }
        if (pr == 0) {
            if (!pending.empty()) {
                finished = chat_line_editor_apply_bytes(st, pending, status, /*allow_incomplete_esc=*/false);
                redraw_tty_line(st, first_prompt, cont_prompt, color, prev_cursor_row, last_end_row, last_cursor_row);
            }
            continue;
        }

        char rbuf[256];
        ssize_t n = read_console(rbuf, sizeof(rbuf));
        if (n < 0) {
            if (errno == EINTR) continue;
            status = ChatLineStatus::Eof;
            finished = true;
            break;
        }
        if (n == 0) {
            status = ChatLineStatus::Eof;
            finished = true;
            break;
        }
        pending.append(rbuf, static_cast<size_t>(n));
        finished = chat_line_editor_apply_bytes(st, pending, status, /*allow_incomplete_esc=*/true);
        redraw_tty_line(st, first_prompt, cont_prompt, color, prev_cursor_row, last_end_row, last_cursor_row);
    }

    if (last_end_row > last_cursor_row) {
        write_stdout_fd_all("\x1b[" + std::to_string(last_end_row - last_cursor_row) + "B");
    }
    write_stdout_fd_all("\r\n");
    line_out = std::move(st.buf);
    return status;
}

} // namespace

bool chat_line_editor_apply_bytes(ChatLineEditorState& st,
                                  std::string& pending_in,
                                  ChatLineStatus& status_out,
                                  bool allow_incomplete_esc) {
    while (!pending_in.empty()) {
        if (st.in_bracketed_paste) {
            size_t end_pos = pending_in.find("\x1b[201~");
            if (end_pos != std::string::npos) {
                editor_insert_paste_normalized(st, std::string_view(pending_in.data(), end_pos));
                pending_in.erase(0, end_pos + 6);
                st.in_bracketed_paste = false;
                continue;
            }
            size_t hold = allow_incomplete_esc ? trailing_tag_prefix_len(pending_in, "\x1b[201~") : 0;
            size_t take = pending_in.size() - hold;
            if (take > 0) {
                editor_insert_paste_normalized(st, std::string_view(pending_in.data(), take));
                pending_in.erase(0, take);
            }
            return false;
        }

        unsigned char b0 = static_cast<unsigned char>(pending_in[0]);
        if (b0 == '\r' || b0 == '\n') {
            pending_in.erase(0, 1);
            if (b0 == '\r' && !pending_in.empty() && pending_in[0] == '\n') {
                pending_in.erase(0, 1);
            }
            status_out = ChatLineStatus::Submitted;
            return true;
        }
        if (b0 == 0x03) { // Ctrl-C
            pending_in.erase(0, 1);
            st.buf.clear();
            st.cursor = 0;
            status_out = ChatLineStatus::Interrupted;
            return true;
        }
        if (b0 == 0x04) { // Ctrl-D
            pending_in.erase(0, 1);
            if (st.buf.empty()) {
                status_out = ChatLineStatus::Eof;
                return true;
            }
            if (st.cursor < st.buf.size()) {
                size_t nxt = utf8_next_cp(st.buf, st.cursor);
                st.buf.erase(st.cursor, nxt - st.cursor);
            }
            continue;
        }
        if (b0 == 0x7F || b0 == 0x08) { // Backspace
            pending_in.erase(0, 1);
            if (st.cursor > 0) {
                size_t prev = utf8_prev_cp(st.buf, st.cursor);
                st.buf.erase(prev, st.cursor - prev);
                st.cursor = prev;
            }
            continue;
        }
        if (b0 == 0x01) { // Ctrl-A
            pending_in.erase(0, 1);
            st.cursor = 0;
            continue;
        }
        if (b0 == 0x05) { // Ctrl-E
            pending_in.erase(0, 1);
            st.cursor = st.buf.size();
            continue;
        }
        if (b0 == 0x0B) { // Ctrl-K
            pending_in.erase(0, 1);
            st.buf.erase(st.cursor);
            continue;
        }
        if (b0 == 0x15) { // Ctrl-U
            pending_in.erase(0, 1);
            st.buf.erase(0, st.cursor);
            st.cursor = 0;
            continue;
        }
        if (b0 == 0x17) { // Ctrl-W
            pending_in.erase(0, 1);
            editor_erase_prev_word(st);
            continue;
        }
        if (b0 == 0x1B) { // Escape sequence
            if (pending_in.size() == 1) {
                if (allow_incomplete_esc) return false;
                pending_in.erase(0, 1);
                continue;
            }
            unsigned char b1 = static_cast<unsigned char>(pending_in[1]);
            if (b1 == '[') {
                size_t final_idx = std::string::npos;
                for (size_t idx = 2; idx < pending_in.size(); ++idx) {
                    unsigned char ch = static_cast<unsigned char>(pending_in[idx]);
                    if (ch >= 0x40u && ch <= 0x7Eu) {
                        final_idx = idx;
                        break;
                    }
                }
                if (final_idx == std::string::npos) {
                    if (allow_incomplete_esc && pending_in.size() < 32) return false;
                    pending_in.erase(0, 2);
                    continue;
                }
                std::string seq = pending_in.substr(0, final_idx + 1);
                pending_in.erase(0, final_idx + 1);

                if (seq == "\x1b[200~") {
                    st.in_bracketed_paste = true;
                } else if (seq == "\x1b[13u" || seq == "\x1b[13;1u") {
                    status_out = ChatLineStatus::Submitted;
                    return true;
                } else if (seq == "\x1b[13;2u" || seq == "\x1b[13;3u") {
                    st.buf.insert(st.cursor, 1, '\n');
                    ++st.cursor;
                } else if (seq == "\x1b[D") {
                    st.cursor = utf8_prev_cp(st.buf, st.cursor);
                } else if (seq == "\x1b[C") {
                    st.cursor = utf8_next_cp(st.buf, st.cursor);
                } else if (seq == "\x1b[H" || seq == "\x1b[1~") {
                    st.cursor = 0;
                } else if (seq == "\x1b[F" || seq == "\x1b[4~") {
                    st.cursor = st.buf.size();
                } else if (seq == "\x1b[3~") {
                    if (st.cursor < st.buf.size()) {
                        size_t nxt = utf8_next_cp(st.buf, st.cursor);
                        st.buf.erase(st.cursor, nxt - st.cursor);
                    }
                } else if (seq == "\x1b[A") {
                    editor_history_up(st);
                } else if (seq == "\x1b[B") {
                    editor_history_down(st);
                }
                continue;
            }
            if (b1 == 'O') {
                if (pending_in.size() < 3) {
                    if (allow_incomplete_esc) return false;
                    pending_in.clear();
                    return false;
                }
                char code = pending_in[2];
                pending_in.erase(0, 3);
                if (code == 'M') {
                    status_out = ChatLineStatus::Submitted;
                    return true;
                } else if (code == 'D') {
                    st.cursor = utf8_prev_cp(st.buf, st.cursor);
                } else if (code == 'C') {
                    st.cursor = utf8_next_cp(st.buf, st.cursor);
                } else if (code == 'H') {
                    st.cursor = 0;
                } else if (code == 'F') {
                    st.cursor = st.buf.size();
                } else if (code == 'A') {
                    editor_history_up(st);
                } else if (code == 'B') {
                    editor_history_down(st);
                }
                continue;
            }
            if (b1 == '\r' || b1 == '\n') {
                pending_in.erase(0, 2);
                st.buf.insert(st.cursor, 1, '\n');
                ++st.cursor;
                continue;
            }
            pending_in.erase(0, 2);
            continue;
        }

        if (b0 >= 0x20u || b0 == '\t') {
            size_t len = utf8_expected_len(b0);
            if (len > pending_in.size()) {
                if (allow_incomplete_esc) return false;
                len = pending_in.size();
            }
            st.buf.insert(st.cursor, pending_in.data(), len);
            st.cursor += len;
            pending_in.erase(0, len);
            continue;
        }

        // Ignore unhandled control bytes
        pending_in.erase(0, 1);
    }
    return false;
}

std::string RemoteChatConfig::endpoint_description() const {
    if (!socket_path.empty()) return "unix:" + socket_path;
    return "http://" + host + ":" + std::to_string(port);
}

ThinkStreamSplitter::ThinkStreamSplitter(bool starts_in_think)
    : in_think_(starts_in_think) {}

void ThinkStreamSplitter::emit_content(std::string_view text, const ChatStreamCallbacks& cb) {
    if (text.empty()) return;
    if (just_exited_think_) {
        size_t i = 0;
        while (i < text.size() && (text[i] == '\n' || text[i] == '\r')) ++i;
        if (i > 0) text.remove_prefix(i);
        if (!text.empty()) just_exited_think_ = false;
    }
    if (!text.empty() && cb.on_content) {
        cb.on_content(text);
    }
}

void ThinkStreamSplitter::feed(std::string_view piece, const ChatStreamCallbacks& cb) {
    if (piece.empty()) return;
    buf_.append(piece);

    while (!buf_.empty()) {
        if (!in_think_) {
            const ThinkTagMatch om = find_earliest_think_open(buf_);
            const ThinkTagMatch sm = find_earliest_marker(
                buf_, kStripAssistantMarkers, std::size(kStripAssistantMarkers));
            if (om.pos != std::string::npos && (sm.pos == std::string::npos || om.pos <= sm.pos)) {
                emit_content(std::string_view(buf_.data(), om.pos), cb);
                buf_.erase(0, om.pos + om.len);
                in_think_ = true;
                just_entered_think_ = true;
                just_exited_think_ = false;
            } else if (sm.pos != std::string::npos) {
                emit_content(std::string_view(buf_.data(), sm.pos), cb);
                buf_.erase(0, sm.pos + sm.len);
            } else {
                size_t hold = 0;
                for (const auto& pair : kThinkTagPairs) {
                    hold = std::max(hold, trailing_tag_prefix_len(buf_, pair.open));
                }
                for (std::string_view m : kStripAssistantMarkers) {
                    hold = std::max(hold, trailing_tag_prefix_len(buf_, m));
                }
                size_t emit_len = buf_.size() - hold;
                if (emit_len > 0) {
                    emit_content(std::string_view(buf_.data(), emit_len), cb);
                    buf_.erase(0, emit_len);
                }
                break;
            }
        } else {
            if (just_entered_think_) {
                size_t i = 0;
                while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
                if (i > 0) buf_.erase(0, i);
                if (buf_.empty()) break;
                just_entered_think_ = false;
            }
            ThinkTagMatch cm = find_earliest_think_close(buf_);
            const ThinkTagMatch imp = find_earliest_marker(
                buf_, kMuseImplicitThinkCloseMarkers, std::size(kMuseImplicitThinkCloseMarkers));
            if (imp.pos != std::string::npos && (cm.pos == std::string::npos || imp.pos < cm.pos)) {
                cm = imp;
            }
            if (cm.pos != std::string::npos) {
                if (cm.pos > 0 && cb.on_reasoning) {
                    cb.on_reasoning(std::string_view(buf_.data(), cm.pos));
                }
                buf_.erase(0, cm.pos + cm.len);
                in_think_ = false;
                just_entered_think_ = false;
                just_exited_think_ = true;
                if (cb.on_think_end) {
                    cb.on_think_end();
                }
            } else {
                size_t hold = 0;
                for (const auto& pair : kThinkTagPairs) {
                    hold = std::max(hold, trailing_tag_prefix_len(buf_, pair.close));
                }
                for (std::string_view m : kMuseImplicitThinkCloseMarkers) {
                    hold = std::max(hold, trailing_tag_prefix_len(buf_, m));
                }
                size_t emit_len = buf_.size() - hold;
                if (emit_len > 0 && cb.on_reasoning) {
                    cb.on_reasoning(std::string_view(buf_.data(), emit_len));
                }
                buf_.erase(0, emit_len);
                break;
            }
        }
    }
}

void ThinkStreamSplitter::finish(const ChatStreamCallbacks& cb) {
    if (buf_.empty()) return;
    if (in_think_) {
        if (just_entered_think_) {
            size_t i = 0;
            while (i < buf_.size() && (buf_[i] == '\n' || buf_[i] == '\r')) ++i;
            if (i > 0) buf_.erase(0, i);
            just_entered_think_ = false;
        }
        if (!buf_.empty() && cb.on_reasoning) cb.on_reasoning(buf_);
    } else {
        emit_content(buf_, cb);
    }
    buf_.clear();
}

void SseLineParser::process_line(std::string_view line, const std::function<void(std::string_view data)>& on_data) {
    if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
    }
    if (line.empty() || line.front() == ':') return;
    if (line.rfind("data:", 0) == 0) {
        std::string_view payload = line.substr(5);
        if (!payload.empty() && payload.front() == ' ') {
            payload.remove_prefix(1);
        }
        on_data(payload);
    }
}

void SseLineParser::feed(std::string_view chunk, const std::function<void(std::string_view data)>& on_data) {
    if (chunk.empty()) return;
    buf_.append(chunk);
    while (true) {
        size_t nl = buf_.find('\n');
        if (nl == std::string::npos) break;
        process_line(std::string_view(buf_.data(), nl), on_data);
        buf_.erase(0, nl + 1);
    }
}

void SseLineParser::finish(const std::function<void(std::string_view data)>& on_data) {
    if (!buf_.empty()) {
        process_line(buf_, on_data);
        buf_.clear();
    }
}

std::unique_ptr<ChatBackend> make_local_chat_backend(InferenceEngine& engine) {
    return std::make_unique<LocalEngineChatBackend>(engine);
}

std::unique_ptr<ChatBackend> make_remote_chat_backend(const RemoteChatConfig& cfg) {
    return std::make_unique<RemoteChatBackend>(cfg);
}

std::string format_chat_turn_stats(const ChatTurnStats& st) {
    std::ostringstream oss;
    if (st.is_photon) {
        oss << "[" << (st.mode == InferenceMode::RecGen ? "RecGen" : "HierGen")
            << " | prefill " << fmt_ms_metric(st.prefill_ms)
            << " | decode " << std::fixed << std::setprecision(2) << st.tokens_per_sec << " tok/s"
            << " | global KV " << format_bytes_human(st.global_kv_bytes)
            << " + local KV " << format_bytes_human(st.local_kv_bytes)
            << " (" << std::setprecision(1) << st.kv_reduction_ratio << "x vs Vanilla)";
        if (st.cancelled) oss << " | cancelled";
        oss << "]";
        return oss.str();
    }

    oss << "[";
    bool has_part = false;
    auto sep = [&]() {
        if (has_part) oss << " | ";
        has_part = true;
    };

    if (!st.architecture.empty() && !st.backend.empty()) {
        sep();
        oss << st.architecture << " / " << st.backend;
    } else if (!st.backend.empty()) {
        sep();
        oss << st.backend;
    }

    sep();
    oss << "prefill " << fmt_ms_metric(st.prefill_ms);

    if (st.prompt_tokens > 0) {
        sep();
        oss << "cached " << st.cached_prompt_tokens << "/" << st.prompt_tokens << " tok"
            << (st.disk_kv_cache_hit ? " (disk)" : "");
    }

    sep();
    oss << "decode " << std::fixed << std::setprecision(2) << st.tokens_per_sec << " tok/s";
    if (st.completion_tokens > 0) {
        oss << " (" << st.completion_tokens << " tok)";
    }

    if (!st.kv_cache_type_k.empty() || st.global_kv_bytes > 0) {
        sep();
        oss << "KV("
            << (st.kv_cache_type_k.empty() ? "?" : st.kv_cache_type_k) << "/"
            << (st.kv_cache_type_v.empty() ? "?" : st.kv_cache_type_v) << ")";
        if (st.global_kv_bytes > 0) {
            oss << " " << format_bytes_human(st.global_kv_bytes);
        }
    }

    if (st.drafted_tokens > 0) {
        double pct = (static_cast<double>(st.accepted_draft_tokens) * 100.0) /
                     static_cast<double>(st.drafted_tokens);
        sep();
        oss << "spec " << st.accepted_draft_tokens << "/" << st.drafted_tokens
            << " (" << std::fixed << std::setprecision(1) << pct << "%)";
    }

    if (st.thinking_tokens > 0 || st.thinking_budget_forced_close) {
        sep();
        oss << "think " << st.thinking_tokens << " tok"
            << (st.thinking_budget_forced_close ? " (budget-closed)" : "");
    }

    if (st.cancelled) {
        sep();
        oss << "cancelled";
    }

    oss << "]";
    return oss.str();
}

int run_chat_repl(ChatBackend& backend,
                  ChatSessionOptions opts,
                  std::istream& in,
                  std::ostream& out,
                  std::ostream& err) {
    const bool install_sigint = opts.interactive_tty && (&in == &std::cin);
    ScopedChatSigintHandler sigint_guard(install_sigint);

    const bool color = opts.use_color && opts.interactive_tty;
    auto c_dim = [&](std::string_view s) {
        if (color) out << "\x1b[2m" << s << "\x1b[0m";
        else out << s;
    };

    out << "Phollama v" << version_string() << " Chat | " << backend.display_label() << "\n";
    if (opts.interactive_tty) {
        c_dim("Commands: /help /clear /system /think /stats /model /exit (\"\"\" multiline, Ctrl-C cancels)\n");
    }

    std::vector<ChatMessage> history;
    std::vector<std::string> input_history;
    size_t session_turns = 0;
    size_t session_prompt_tokens = 0;
    size_t session_cached_tokens = 0;
    size_t session_completion_tokens = 0;
    ChatTurnStats last_stats;
    bool has_last_stats = false;

    auto attach_and_print = [&](const std::string& sid, const std::string& rid) {
        auto cf = std::make_shared<std::atomic<bool>>(false);
        std::unique_ptr<ActiveCancelPublishGuard> cpub;
        if (install_sigint) cpub = std::make_unique<ActiveCancelPublishGuard>(cf.get());
        ChatStreamCallbacks acb;
        acb.on_reasoning = [&](std::string_view p) { if (opts.show_thinking) out << p << std::flush; };
        acb.on_content = [&](std::string_view p) { out << p << std::flush; };
        ChatTurnResult ar = backend.attach_session_events(sid, rid, acb, cf);
        out << "\n";
        if (!ar.error.empty()) {
            err << "Attach error: " << ar.error << "\n";
        } else if (!ar.cancelled && !ar.content.empty()) {
            if (history.empty() || history.back().role != "assistant" || history.back().content != ar.content) {
                history.push_back({"assistant", ar.content, "", {}});
            }
            if (opts.show_stats && ar.stats.completion_tokens > 0) {
                c_dim(format_chat_turn_stats(ar.stats) + "\n");
            }
        }
    };

    // Resume / attach to existing server session on startup when requested.
    if (backend.supports_detached_sessions()) {
        std::string init_sid = backend.active_session_id();
        if (init_sid.empty() && backend.resume_latest_requested()) {
            std::string lerr;
            auto slist = backend.list_sessions(lerr);
            if (!slist.empty()) init_sid = slist.front().id;
        }
        if (!init_sid.empty()) {
            std::string rstatus, rid, lerr;
            if (backend.load_session(init_sid, history, rstatus, rid, lerr)) {
                c_dim("Attached to session '" + init_sid + "' (" + std::to_string(history.size()) +
                      " msgs, status=" + rstatus + ")\n");
                if (rstatus == "running" || rstatus == "waiting_approval") {
                    attach_and_print(init_sid, rid);
                }
            }
        }
    }

    while (true) {
        std::string user_text;
        bool in_triple_quote = false;
        bool need_more_lines = false;
        bool got_eof = false;

        while (true) {
            std::string line;
            if (install_sigint) {
                out << std::flush;
                err << std::flush;
                ChatLineStatus lstat = read_tty_line(line, input_history, need_more_lines, color);
                if (lstat == ChatLineStatus::Interrupted) {
                    if (need_more_lines) {
                        user_text.clear();
                        in_triple_quote = false;
                        need_more_lines = false;
                        continue;
                    }
                    c_dim("Use /exit or Ctrl-D to quit.\n");
                    continue;
                }
                if (lstat == ChatLineStatus::Eof) {
                    got_eof = true;
                    break;
                }
            } else {
                if (opts.interactive_tty) {
                    if (color) out << "\x1b[1;36m" << (need_more_lines ? "... " : ">>> ") << "\x1b[0m" << std::flush;
                    else out << (need_more_lines ? "... " : ">>> ") << std::flush;
                }

                if (!std::getline(in, line)) {
                    got_eof = true;
                    break;
                }
            }

            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            if (!need_more_lines) {
                std::string trimmed = trim_ws(line);
                if (trimmed.rfind("\"\"\"", 0) == 0) {
                    size_t open_pos = line.find("\"\"\"");
                    std::string after_open = line.substr(open_pos + 3);
                    size_t close_pos = after_open.find("\"\"\"");
                    if (close_pos != std::string::npos) {
                        user_text = after_open.substr(0, close_pos);
                        break;
                    }
                    user_text = after_open;
                    in_triple_quote = true;
                    need_more_lines = true;
                    continue;
                }
                if (!line.empty() && line.back() == '\\') {
                    line.pop_back();
                    user_text = line + "\n";
                    need_more_lines = true;
                    continue;
                }
                user_text = line;
                break;
            } else if (in_triple_quote) {
                size_t close_pos = line.find("\"\"\"");
                if (close_pos != std::string::npos) {
                    if (!user_text.empty()) user_text += "\n";
                    user_text += line.substr(0, close_pos);
                    in_triple_quote = false;
                    need_more_lines = false;
                    break;
                }
                if (!user_text.empty()) user_text += "\n";
                user_text += line;
                continue;
            } else {
                if (!line.empty() && line.back() == '\\') {
                    line.pop_back();
                    user_text += line + "\n";
                    continue;
                }
                user_text += line;
                need_more_lines = false;
                break;
            }
        }

        if (got_eof) {
            if (need_more_lines && !trim_ws(user_text).empty()) {
                // Process trailing accumulated input before EOF
            } else {
                if (opts.interactive_tty) out << "\n";
                break;
            }
        }

        std::string trimmed = trim_ws(user_text);
        if (trimmed.empty()) {
            if (got_eof) break;
            continue;
        }

        if (input_history.empty() || input_history.back() != user_text) {
            input_history.push_back(user_text);
            if (input_history.size() > 500) {
                input_history.erase(input_history.begin());
            }
        }

        if (trimmed.front() == '/') {
            size_t sp_pos = trimmed.find_first_of(" \t");
            std::string cmd_name = to_lower_ascii(sp_pos == std::string::npos ? trimmed : trimmed.substr(0, sp_pos));
            std::string arg_str = (sp_pos == std::string::npos) ? "" : trim_ws(trimmed.substr(sp_pos + 1));

            if (cmd_name == "/exit" || cmd_name == "/quit" || cmd_name == "/bye" || cmd_name == "/detach") {
                if (cmd_name == "/detach") {
                    c_dim("Detached. Remote daemon and active runs continue in the background.\n");
                }
                break;
            }
            if (cmd_name == "/sessions") {
                std::string serr;
                auto list = backend.list_sessions(serr);
                if (!serr.empty()) {
                    err << "Error: " << serr << "\n";
                } else if (list.empty()) {
                    out << "(no saved sessions)\n";
                } else {
                    for (const auto& s : list) {
                        std::string tag = (s.run_status == "running") ? "[RUNNING] "
                                          : (s.run_status == "waiting_approval") ? "[APPROVAL] "
                                          : "[IDLE] ";
                        out << (s.id == backend.active_session_id() ? "* " : "  ")
                            << tag << s.id << " (" << s.message_count << " msgs) " << s.title << "\n";
                    }
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/new") {
                history.clear();
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                backend.set_active_session_id("sess_" + std::to_string(ms));
                out << "Started new session '" << backend.active_session_id() << "'.\n";
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/attach") {
                std::string target = arg_str;
                if (target.empty() || target == "latest") {
                    std::string serr;
                    auto list = backend.list_sessions(serr);
                    if (!list.empty()) target = list.front().id;
                }
                if (target.empty()) {
                    err << "No session available to attach.\n";
                } else {
                    std::string rstatus, rid, lerr;
                    if (!backend.load_session(target, history, rstatus, rid, lerr)) {
                        err << "Error: " << lerr << "\n";
                    } else {
                        out << "Attached to '" << target << "' (" << history.size() << " msgs, status=" << rstatus << ").\n";
                        if (rstatus == "running" || rstatus == "waiting_approval") {
                            attach_and_print(target, rid);
                        }
                    }
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/approve" || cmd_name == "/deny") {
                std::string aerr;
                if (backend.approve_pending_tool(cmd_name == "/approve", aerr)) {
                    out << (cmd_name == "/approve" ? "Tool call approved.\n" : "Tool call denied.\n");
                } else {
                    err << "Error: " << aerr << "\n";
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/help" || cmd_name == "/?") {
                print_chat_help(out, backend);
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/clear" || cmd_name == "/reset") {
                history.clear();
                std::string cerr_msg;
                if (backend.clear_cache(cerr_msg)) {
                    out << "Cleared conversation history and prefix KV cache.\n";
                } else {
                    out << "Cleared conversation history (cache clear note: " << cerr_msg << ").\n";
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/compact") {
                std::string effort = arg_str.empty() ? "off" : to_lower_ascii(arg_str);
                if (effort != "off" && effort != "low" && effort != "medium" && effort != "high") {
                    out << "Usage: /compact [off|low|medium|high]\n";
                    if (got_eof) break;
                    continue;
                }
                static constexpr const char kCompMarker[] = "[Compacted conversation summary]";
                auto is_comp_sum = [&](const ChatMessage& cm) {
                    return cm.role == "system" && cm.content.rfind(kCompMarker, 0) == 0;
                };
                size_t sys_end = 0;
                while (sys_end < history.size() &&
                       history[sys_end].role == "system" &&
                       !is_comp_sum(history[sys_end])) {
                    ++sys_end;
                }
                size_t non_sys = 0;
                for (size_t i = sys_end; i < history.size(); ++i) {
                    if (!is_comp_sum(history[i])) ++non_sys;
                }
                const size_t body_len = history.size() - sys_end;
                if (body_len < 3 && non_sys < 3) {
                    out << "Conversation is short (" << non_sys << " non-system messages); nothing to compact.\n";
                    if (got_eof) break;
                    continue;
                }
                const size_t keep = std::min<size_t>(4, std::max<size_t>(1, non_sys > 2 ? non_sys - 2 : 1));
                const size_t tail_start = (body_len > keep) ? (history.size() - keep) : history.size();
                if (tail_start <= sys_end) {
                    out << "Conversation is already compact.\n";
                    if (got_eof) break;
                    continue;
                }
                const size_t old_cnt = tail_start - sys_end;
                std::ostringstream old_hist;
                for (size_t i = sys_end; i < tail_start; ++i) {
                    if (is_comp_sum(history[i])) {
                        size_t p = std::strlen(kCompMarker);
                        while (p < history[i].content.size() &&
                               (history[i].content[p] == '\n' || history[i].content[p] == '\r' || history[i].content[p] == ' ')) {
                            ++p;
                        }
                        old_hist << "Earlier summary: " << history[i].content.substr(p) << "\n";
                    } else {
                        old_hist << history[i].role << ": " << history[i].content << "\n";
                    }
                }
                std::vector<ChatMessage> sum_msgs;
                sum_msgs.push_back({"system", "Summarize the earlier conversation concisely, preserving key facts, decisions, file paths, and open tasks.", "", {}, {}});
                sum_msgs.push_back({"user", old_hist.str(), "", {}, {}});
                SamplingParams csp;
                csp.temperature = 0.0f;
                csp.max_tokens = 384;
                csp.reasoning_budget_tokens = (effort == "off") ? 0 : (effort == "low") ? 256 : (effort == "medium") ? 1024 : 4096;
                auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
                csp.cancel_flag = cancel_flag;

                const auto c_t0 = std::chrono::steady_clock::now();
                const bool is_tty = opts.interactive_tty;
                size_t prog_toks = 0;
                auto last_prog_print = c_t0;
                out << "Compacting " << old_cnt << " earlier messages (effort=" << effort << ")...";
                if (is_tty) out << "\n";
                out.flush();

                auto update_prog = [&](std::string_view) {
                    ++prog_toks;
                    const auto now = std::chrono::steady_clock::now();
                    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_prog_print).count() >= 150) {
                        last_prog_print = now;
                        const double sec = std::chrono::duration<double>(now - c_t0).count();
                        if (is_tty) {
                            std::ostringstream line;
                            line << "\rCompacting... " << prog_toks << " tok (" << std::fixed << std::setprecision(1) << sec << "s)";
                            out << line.str();
                        } else {
                            out << ".";
                        }
                        out.flush();
                    }
                };

                std::string summary;
                bool cancelled = false;
                try {
                    ActiveCancelPublishGuard cancel_guard(cancel_flag.get());
                    ChatStreamCallbacks prog_cb;
                    prog_cb.on_content = update_prog;
                    prog_cb.on_reasoning = update_prog;
                    auto cres = backend.generate_turn(sum_msgs, csp, prog_cb, nullptr);
                    cancelled = cancel_flag->load(std::memory_order_acquire);
                    summary = cres.content;
                } catch (...) {
                    cancelled = cancel_flag->load(std::memory_order_acquire);
                    if (!cancelled) {
                        summary = "Compacted " + std::to_string(old_cnt) + " earlier messages.";
                    }
                }
                if (is_tty && prog_toks > 0) {
                    out << "\r\x1b[2K";
                } else if (!is_tty) {
                    out << "\n";
                }
                if (cancelled) {
                    out << "Compaction cancelled.\n";
                    if (got_eof) break;
                    continue;
                }

                const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - c_t0).count();
                std::vector<ChatMessage> next_hist;
                for (size_t i = 0; i < sys_end; ++i) {
                    next_hist.push_back(std::move(history[i]));
                }
                ChatMessage sm;
                sm.role = "system";
                sm.content = "[Compacted conversation summary]\n" + summary;
                next_hist.push_back(std::move(sm));
                for (size_t i = tail_start; i < history.size(); ++i) {
                    next_hist.push_back(std::move(history[i]));
                }
                history = std::move(next_hist);
                out << "Compacted " << old_cnt << " earlier messages in "
                    << std::fixed << std::setprecision(1) << elapsed_s
                    << "s (effort=" << effort << ", history now " << history.size() << " messages).\n";
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/system") {
                if (arg_str.empty()) {
                    if (opts.system_prompt.empty()) {
                        out << "System prompt: (none)\n";
                    } else {
                        out << "System prompt: " << opts.system_prompt << "\n";
                    }
                } else if (to_lower_ascii(arg_str) == "off" || to_lower_ascii(arg_str) == "clear") {
                    opts.system_prompt.clear();
                    history.clear();
                    std::string cerr_msg;
                    (void)backend.clear_cache(cerr_msg);
                    out << "Cleared system prompt and conversation history.\n";
                } else {
                    opts.system_prompt = arg_str;
                    history.clear();
                    std::string cerr_msg;
                    (void)backend.clear_cache(cerr_msg);
                    out << "Updated system prompt and reset conversation history.\n";
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/temp") {
                if (arg_str.empty()) {
                    out << "Temperature: " << opts.sampling.temperature << "\n";
                } else {
                    try {
                        opts.sampling.temperature = std::stof(arg_str);
                        out << "Temperature set to " << opts.sampling.temperature << "\n";
                    } catch (...) {
                        err << "Invalid temperature value: " << arg_str << "\n";
                    }
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/max-tokens") {
                if (arg_str.empty()) {
                    out << "Max tokens: " << opts.sampling.max_tokens << "\n";
                } else {
                    try {
                        unsigned long v = std::stoul(arg_str);
                        if (v == 0) throw std::invalid_argument("zero");
                        opts.sampling.max_tokens = static_cast<uint32_t>(v);
                        out << "Max tokens set to " << opts.sampling.max_tokens << "\n";
                    } catch (...) {
                        err << "Invalid max-tokens value: " << arg_str << "\n";
                    }
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/think") {
                std::string mode = to_lower_ascii(arg_str);
                if (mode.empty()) {
                    out << "Thinking display=" << (opts.show_thinking ? "on" : "hide")
                        << ", budget=" << opts.sampling.reasoning_budget_tokens << "\n";
                } else if (mode == "on") {
                    opts.show_thinking = true;
                    if (opts.sampling.reasoning_budget_tokens == 0) {
                        opts.sampling.reasoning_budget_tokens = -1;
                    }
                    out << "Thinking enabled (budget=" << opts.sampling.reasoning_budget_tokens << ").\n";
                } else if (mode == "off") {
                    opts.sampling.reasoning_budget_tokens = 0;
                    out << "Thinking disabled (reasoning_budget_tokens=0).\n";
                } else if (mode == "hide") {
                    opts.show_thinking = false;
                    if (opts.sampling.reasoning_budget_tokens == 0) {
                        opts.sampling.reasoning_budget_tokens = -1;
                    }
                    out << "Thinking hidden in terminal output.\n";
                } else {
                    err << "Usage: /think [on|off|hide]\n";
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/stats") {
                std::string sub = to_lower_ascii(arg_str);
                if (sub == "on") {
                    opts.show_stats = true;
                    out << "Per-turn stats display: on\n";
                } else if (sub == "off") {
                    opts.show_stats = false;
                    out << "Per-turn stats display: off\n";
                } else if (sub.empty()) {
                    out << "Session: turns=" << session_turns
                        << ", prompt_tokens=" << session_prompt_tokens
                        << ", cached_tokens=" << session_cached_tokens
                        << ", completion_tokens=" << session_completion_tokens << "\n";
                    if (has_last_stats) {
                        out << "Last turn: " << format_chat_turn_stats(last_stats) << "\n";
                    }
                } else {
                    err << "Usage: /stats [on|off]\n";
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/models") {
                std::string merr;
                auto models = backend.list_models(merr);
                if (!merr.empty()) {
                    err << "Error listing models: " << merr << "\n";
                } else if (models.empty()) {
                    out << "(no models returned)\n";
                } else {
                    std::string cur = backend.current_model();
                    for (const auto& m : models) {
                        out << (m == cur ? "* " : "  ") << m << "\n";
                    }
                }
                if (got_eof) break;
                continue;
            }
            if (cmd_name == "/model") {
                if (arg_str.empty()) {
                    out << "Current model: " << backend.current_model() << "\n";
                } else {
                    std::string serr;
                    if (backend.switch_model(arg_str, serr)) {
                        history.clear();
                        out << "Switched model to " << backend.current_model()
                            << " (history reset).\n";
                    } else {
                        err << serr << "\n";
                    }
                }
                if (got_eof) break;
                continue;
            }

            out << "Unknown command: " << cmd_name << " (type /help)\n";
            if (got_eof) break;
            continue;
        }

        std::vector<ChatMessage> turn_messages;
        if (!opts.system_prompt.empty()) {
            turn_messages.push_back({"system", opts.system_prompt, "", {}});
        }
        for (const auto& m : history) {
            turn_messages.push_back(m);
        }
        turn_messages.push_back({"user", user_text, "", {}});

        auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
        std::unique_ptr<ActiveCancelPublishGuard> cancel_pub;
        if (install_sigint) {
            cancel_pub = std::make_unique<ActiveCancelPublishGuard>(cancel_flag.get());
        }

        bool in_reasoning_print = false;
        bool showed_hidden_indicator = false;
        bool printed_anything = false;
        char last_printed_char = '\0';

        auto close_reasoning_print = [&]() {
            if (in_reasoning_print) {
                if (color) {
                    out << "\x1b[0m\n\n";
                } else {
                    if (last_printed_char != '\n') out << "\n";
                    out << "</think>\n\n";
                }
                last_printed_char = '\n';
                in_reasoning_print = false;
            }
            if (showed_hidden_indicator) {
                if (color) {
                    out << "\r\x1b[2K";
                }
                showed_hidden_indicator = false;
            }
        };

        ChatStreamCallbacks cb;
        cb.on_reasoning = [&](std::string_view piece) {
            if (piece.empty()) return;
            if (!opts.show_thinking) {
                if (!showed_hidden_indicator && opts.interactive_tty) {
                    if (color) out << "\x1b[2m[thinking...]\x1b[0m" << std::flush;
                    else out << "[thinking...]\n" << std::flush;
                    showed_hidden_indicator = true;
                }
                return;
            }
            if (!in_reasoning_print) {
                if (color) {
                    out << "\x1b[2m";
                } else {
                    out << "<think>\n";
                }
                in_reasoning_print = true;
            }
            out << piece << std::flush;
            last_printed_char = piece.back();
            printed_anything = true;
        };
        cb.on_content = [&](std::string_view piece) {
            if (piece.empty()) return;
            close_reasoning_print();
            out << piece << std::flush;
            last_printed_char = piece.back();
            printed_anything = true;
        };

        ChatTurnResult res = backend.generate_turn(turn_messages, opts.sampling, cb, cancel_flag);
        cancel_pub.reset();
        g_chat_sigint_idle.store(false, std::memory_order_relaxed);

        if (in_reasoning_print) {
            if (color) out << "\x1b[0m";
            else {
                if (last_printed_char != '\n') out << "\n";
                out << "</think>";
            }
            in_reasoning_print = false;
        }
        if (showed_hidden_indicator && color) {
            out << "\r\x1b[2K";
            showed_hidden_indicator = false;
        }
        if (printed_anything && last_printed_char != '\n') {
            out << "\n";
        }

        if (!res.error.empty()) {
            err << "Error: " << res.error << "\n";
        } else if (res.cancelled) {
            c_dim("[cancelled]\n");
        } else {
            history.push_back({"user", user_text, "", {}});
            history.push_back({"assistant", res.content, "", {}});
            ++session_turns;
            session_prompt_tokens += res.stats.prompt_tokens;
            session_cached_tokens += res.stats.cached_prompt_tokens;
            session_completion_tokens += res.stats.completion_tokens;
            last_stats = res.stats;
            has_last_stats = true;

            if (opts.show_stats) {
                c_dim(format_chat_turn_stats(res.stats) + "\n");
            }
        }

        if (got_eof) break;
    }

    return 0;
}

} // namespace phollama
