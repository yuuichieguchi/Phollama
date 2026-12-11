#include "phollama/chat.hpp"
#include "phollama/json.hpp"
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
#include <netdb.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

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
        struct sigaction sa{};
        sa.sa_handler = handle_chat_sigint;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0; // Omit SA_RESTART so blocking stdin reads wake on Ctrl-C
        installed_ = (::sigaction(SIGINT, &sa, &prev_) == 0);
    }

    ~ScopedChatSigintHandler() {
        if (installed_) {
            ::sigaction(SIGINT, &prev_, nullptr);
        }
    }

    ScopedChatSigintHandler(const ScopedChatSigintHandler&) = delete;
    ScopedChatSigintHandler& operator=(const ScopedChatSigintHandler&) = delete;

private:
    struct sigaction prev_{};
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

int connect_remote_socket(const RemoteChatConfig& cfg, bool set_short_timeouts, std::string& err_out) {
    int fd = -1;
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
            ::close(fd);
            err_out = "Unix socket path too long";
            return -1;
        }
        std::strncpy(addr.sun_path, cfg.socket_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            err_out = std::string("connect failed: ") + std::strerror(errno);
            ::close(fd);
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
            timeval tv{};
            tv.tv_sec = 2;
            tv.tv_usec = 0;
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            if (set_short_timeouts) {
                ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            }
            if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
                break;
            }
            ::close(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (fd < 0) {
            err_out = "cannot connect to " + cfg.host + ":" + port_str;
            return -1;
        }
    }

    if (set_short_timeouts) {
        timeval tv{};
        tv.tv_sec = 3;
        tv.tv_usec = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    return fd;
}

bool send_all_fd(int fd, std::string_view data, std::string& err_out) {
    size_t sent = 0;
    while (sent < data.size()) {
#ifdef MSG_NOSIGNAL
        int flags = MSG_NOSIGNAL;
#else
        int flags = 0;
#endif
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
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

    int fd = connect_remote_socket(cfg, true, err_out);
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
        ::close(fd);
        return false;
    }

    std::string raw;
    char buf[8192];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 8ULL * 1024ULL * 1024ULL) break;
    }
    ::close(fd);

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
    }

    std::string display_label() const override {
        return active_model_ + " @ " + cfg_.endpoint_description();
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
        payload["top_p"] = static_cast<double>(sp.top_p);
        payload["top_k"] = static_cast<int64_t>(sp.top_k);
        if (sp.min_p > 0.0f) payload["min_p"] = static_cast<double>(sp.min_p);
        if (sp.repeat_penalty != 1.0f) payload["repeat_penalty"] = static_cast<double>(sp.repeat_penalty);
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
        int fd = connect_remote_socket(cfg_, /*set_short_timeouts=*/false, conn_err);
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
            ::close(fd);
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

            struct pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 50);
            if (pr < 0) {
                if (errno == EINTR) continue;
                out.error = std::string("poll failed: ") + std::strerror(errno);
                break;
            }
            if (pr == 0) continue;

            ssize_t n = ::recv(fd, rbuf, sizeof(rbuf), 0);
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

        ::close(fd);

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
        if (out.stats.prefill_ms <= 0.0 && first_token_seen) {
            out.stats.prefill_ms =
                std::chrono::duration<double, std::milli>(t_first - t_start).count();
        }
        if (out.stats.decode_ms <= 0.0 && first_token_seen) {
            out.stats.decode_ms =
                std::chrono::duration<double, std::milli>(t_end - t_first).count();
        }
        if (out.stats.tokens_per_sec <= 0.0 && out.stats.decode_ms > 0.0 && out.stats.completion_tokens > 0) {
            out.stats.tokens_per_sec =
                static_cast<double>(out.stats.completion_tokens) * 1000.0 / out.stats.decode_ms;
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
        << "  /system [text|off]    Show, set, or clear system prompt (resets history)\n"
        << "  /think [on|off|hide]  Show, disable budget, or hide <think> output\n"
        << "  /temp <value>         Set sampling temperature\n"
        << "  /max-tokens <n>       Set max completion tokens per turn\n"
        << "  /stats [on|off]       Show session summary or toggle per-turn stats\n"
        << "  /models               List available models\n";
    if (backend.supports_model_switch()) {
        out << "  /model <id>           Switch active remote model (resets history)\n";
    }
    out << "  /exit, /quit          Exit chat (or Ctrl-D; Ctrl-C cancels generation)\n"
        << "  \"\"\"                   Start/end multi-line input (or end line with \\)\n";
}

} // namespace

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
            size_t pos = buf_.find("<think>");
            if (pos != std::string::npos) {
                emit_content(std::string_view(buf_.data(), pos), cb);
                buf_.erase(0, pos + 7);
                in_think_ = true;
                just_exited_think_ = false;
            } else {
                size_t hold = trailing_tag_prefix_len(buf_, "<think>");
                size_t emit_len = buf_.size() - hold;
                if (emit_len > 0) {
                    emit_content(std::string_view(buf_.data(), emit_len), cb);
                    buf_.erase(0, emit_len);
                }
                break;
            }
        } else {
            size_t pos = buf_.find("</think>");
            if (pos != std::string::npos) {
                if (pos > 0 && cb.on_reasoning) {
                    cb.on_reasoning(std::string_view(buf_.data(), pos));
                }
                buf_.erase(0, pos + 8);
                in_think_ = false;
                just_exited_think_ = true;
            } else {
                size_t hold = trailing_tag_prefix_len(buf_, "</think>");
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
        if (cb.on_reasoning) cb.on_reasoning(buf_);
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
    size_t session_turns = 0;
    size_t session_prompt_tokens = 0;
    size_t session_cached_tokens = 0;
    size_t session_completion_tokens = 0;
    ChatTurnStats last_stats;
    bool has_last_stats = false;

    while (true) {
        std::string user_text;
        bool in_triple_quote = false;
        bool need_more_lines = false;
        bool got_eof = false;

        while (true) {
            if (opts.interactive_tty) {
                if (color) out << "\x1b[1;36m" << (need_more_lines ? "... " : ">>> ") << "\x1b[0m" << std::flush;
                else out << (need_more_lines ? "... " : ">>> ") << std::flush;
            }

            std::string line;
            if (!std::getline(in, line)) {
                if (install_sigint && g_chat_sigint_idle.exchange(false, std::memory_order_relaxed)) {
                    in.clear();
                    if (opts.interactive_tty) out << "\n";
                    if (need_more_lines) {
                        user_text.clear();
                        in_triple_quote = false;
                        need_more_lines = false;
                        continue;
                    }
                    c_dim("Use /exit or Ctrl-D to quit.\n");
                    continue;
                }
                got_eof = true;
                break;
            }

            if (install_sigint && g_chat_sigint_idle.exchange(false, std::memory_order_relaxed)) {
                if (need_more_lines) {
                    user_text.clear();
                    in_triple_quote = false;
                    need_more_lines = false;
                    continue;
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

        if (trimmed.front() == '/') {
            size_t sp_pos = trimmed.find_first_of(" \t");
            std::string cmd_name = to_lower_ascii(sp_pos == std::string::npos ? trimmed : trimmed.substr(0, sp_pos));
            std::string arg_str = (sp_pos == std::string::npos) ? "" : trim_ws(trimmed.substr(sp_pos + 1));

            if (cmd_name == "/exit" || cmd_name == "/quit" || cmd_name == "/bye") {
                break;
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
