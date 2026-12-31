#include "phollama/server.hpp"
#include "phollama/catalog.hpp"
#include "phollama/code_verifier.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/fusion.hpp"
#include "phollama/grammar.hpp"
#include "phollama/image_gen.hpp"
#include "phollama/json.hpp"
#include "phollama/mcp.hpp"
#include "phollama/model_chat_profile.hpp"
#include "phollama/nvme_kv_store.hpp"
#include "phollama/pull.hpp"
#include "phollama/remote.hpp"
#include "phollama/security.hpp"
#include "phollama/session_runner.hpp"
#include "phollama/sessions.hpp"
#include "phollama/skills.hpp"
#include "phollama/storage_config.hpp"
#include "phollama/tools.hpp"
#include "phollama/updater.hpp"
#include "phollama/version.hpp"
#include "phollama/webui.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#if defined(__APPLE__)
#include <sys/event.h>
#endif
#include <thread>
#include "socket_io.hpp"

namespace phollama {

namespace {

constexpr const char* kCorsAllowHeaders =
    "Content-Type, Authorization, X-Api-Key, Anthropic-Version, Anthropic-Beta, OpenAI-Beta";

bool write_all(Socket fd, std::string_view data) {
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

class AsyncSseWriter {
public:
    AsyncSseWriter(Socket out_fd,
                   std::mutex& write_mtx,
                   std::shared_ptr<std::atomic<bool>> cancel_flag)
        : out_fd_(out_fd),
          write_mtx_(write_mtx),
          cancel_flag_(std::move(cancel_flag)) {
        writer_thread_ = std::thread([this]() { run_loop(); });
    }

    ~AsyncSseWriter() {
        finish();
    }

    AsyncSseWriter(const AsyncSseWriter&) = delete;
    AsyncSseWriter& operator=(const AsyncSseWriter&) = delete;

    bool enqueue(std::string wire) {
        if (failed_.load(std::memory_order_acquire)) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            if (closed_) {
                return false;
            }
            queue_.push_back(std::move(wire));
        }
        cv_.notify_one();
        return true;
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            if (!closed_) {
                closed_ = true;
            }
        }
        cv_.notify_all();
        if (writer_thread_.joinable()) {
            writer_thread_.join();
        }
    }

private:
    void run_loop() {
        std::deque<std::string> local;
        std::string batch;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                cv_.wait(lk, [this]() { return !queue_.empty() || closed_; });
                if (queue_.empty() && closed_) {
                    break;
                }
                local.swap(queue_);
            }
            batch.clear();
            for (const auto& s : local) {
                batch += s;
            }
            local.clear();
            if (batch.empty()) continue;

            std::lock_guard<std::mutex> wlk(write_mtx_);
            if (!write_all(out_fd_, batch)) {
                failed_.store(true, std::memory_order_release);
                if (cancel_flag_) {
                    cancel_flag_->store(true, std::memory_order_release);
                }
                break;
            }
        }
    }

    Socket out_fd_ = -1;
    std::mutex& write_mtx_;
    std::shared_ptr<std::atomic<bool>> cancel_flag_;
    std::mutex q_mtx_;
    std::condition_variable cv_;
    std::deque<std::string> queue_;
    bool closed_ = false;
    std::atomic<bool> failed_{false};
    std::thread writer_thread_;
};

class ClientDisconnectWatcher {
public:
    ClientDisconnectWatcher(Socket in_fd,
                            Socket out_fd,
                            std::shared_ptr<std::atomic<bool>> cancel_flag,
                            std::mutex* out_mtx = nullptr,
                            std::atomic<bool>* first_token_seen = nullptr,
                            bool sse_keepalive = false)
        : in_fd_(in_fd),
          out_fd_(out_fd),
          cancel_flag_(std::move(cancel_flag)),
          out_mtx_(out_mtx),
          first_token_seen_(first_token_seen),
          sse_keepalive_(sse_keepalive) {
        if (in_fd_ >= 0 && in_fd_ == out_fd_ && in_fd_ != STDIN_FILENO && cancel_flag_) {
            struct sockaddr_storage ss{};
            socklen_t sslen = sizeof(ss);
            if (::getsockname(in_fd_, reinterpret_cast<struct sockaddr*>(&ss), &sslen) == 0) {
                is_unix_sock_ = (ss.ss_family == AF_UNIX);
#ifdef SO_NOSIGPIPE
                int one = 1;
                ::setsockopt(in_fd_, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
                th_ = std::thread([this]() { run(); });
            }
        }
    }

    ~ClientDisconnectWatcher() { stop(); }

    void stop() {
        stop_.store(true, std::memory_order_release);
        if (th_.joinable()) {
            th_.join();
        }
    }

private:
    bool send_keepalive_if_due(std::chrono::steady_clock::time_point& last_ka) {
        if (!sse_keepalive_ || !out_mtx_ || !first_token_seen_ ||
            first_token_seen_->load(std::memory_order_acquire)) {
            return true;
        }
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_ka).count() < 1000) {
            return true;
        }
        std::lock_guard<std::mutex> lk(*out_mtx_);
        if (!stop_.load(std::memory_order_acquire) &&
            !first_token_seen_->load(std::memory_order_acquire) &&
            !write_all(out_fd_, ": keep-alive\n\n")) {
            cancel_flag_->store(true, std::memory_order_release);
            return false;
        }
        last_ka = now;
        return true;
    }

    void run() {
        auto last_ka = std::chrono::steady_clock::now();
        if (is_unix_sock_) {
#if defined(__APPLE__)
            int kq = ::kqueue();
            while (!stop_.load(std::memory_order_acquire) &&
                   !cancel_flag_->load(std::memory_order_relaxed)) {
                if (kq >= 0) {
                    struct kevent reg_ev{};
                    EV_SET(&reg_ev, static_cast<uintptr_t>(in_fd_), EVFILT_WRITE,
                           EV_ADD | EV_ONESHOT, 0, 0, nullptr);
                    struct kevent out_ev{};
                    struct timespec ts{0, 0};
                    int n = ::kevent(kq, &reg_ev, 1, &out_ev, 1, &ts);
                    if (n > 0 && (out_ev.flags & EV_EOF) != 0) {
                        cancel_flag_->store(true, std::memory_order_release);
                        break;
                    }
                }
                if (!send_keepalive_if_due(last_ka)) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (kq >= 0) {
                ::close(kq);
            }
#else
            while (!stop_.load(std::memory_order_acquire) &&
                   !cancel_flag_->load(std::memory_order_relaxed)) {
                pollfd pfd{};
                pfd.fd = in_fd_;
                pfd.events = 0;
                if (poll_sockets(&pfd, 1, 100) > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) {
                    cancel_flag_->store(true, std::memory_order_release);
                    break;
                }
                if (!send_keepalive_if_due(last_ka)) {
                    break;
                }
            }
#endif
            return;
        }

        bool saw_peer_fin = false;
        auto has_socket_error = [](Socket fd) -> bool {
            int err = 0;
#ifdef _WIN32
            int len = static_cast<int>(sizeof(err));
            return ::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len) == 0 && err != 0;
#else
            socklen_t len = sizeof(err);
            return ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err != 0;
#endif
        };
        while (!stop_.load(std::memory_order_acquire) &&
               !cancel_flag_->load(std::memory_order_relaxed)) {
            if (!saw_peer_fin) {
                pollfd pfd{};
                pfd.fd = in_fd_;
                pfd.events = POLLIN;
                int pr = poll_sockets(&pfd, 1, 200);
                if (pr > 0) {
                    if ((pfd.revents & (POLLERR | POLLNVAL)) != 0 || has_socket_error(in_fd_)) {
                        cancel_flag_->store(true, std::memory_order_release);
                        break;
                    }
                    if ((pfd.revents & (POLLIN | POLLHUP)) != 0) {
                        char b = 0;
                        ssize_t r = socket_recv(in_fd_, &b, 1, peek_flags);
                        if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                            cancel_flag_->store(true, std::memory_order_release);
                            break;
                        }
                        if (r == 0) {
                            if (has_socket_error(in_fd_)) {
                                cancel_flag_->store(true, std::memory_order_release);
                                break;
                            }
                            if (sse_keepalive_ && out_mtx_) {
                                {
                                    std::lock_guard<std::mutex> lk(*out_mtx_);
                                    if (!stop_.load(std::memory_order_acquire) &&
                                        !write_all(out_fd_, ": keep-alive\n\n")) {
                                        cancel_flag_->store(true, std::memory_order_release);
                                        break;
                                    }
                                }
                                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                                {
                                    std::lock_guard<std::mutex> lk(*out_mtx_);
                                    if (!stop_.load(std::memory_order_acquire) &&
                                        !write_all(out_fd_, ": keep-alive\n\n")) {
                                        cancel_flag_->store(true, std::memory_order_release);
                                        break;
                                    }
                                }
                                saw_peer_fin = true;
                                last_ka = std::chrono::steady_clock::now();
                            } else {
                                // Peer FIN (r == 0 with SO_ERROR == 0) on non-SSE connections can be a
                                // legitimate TCP half-close (shutdown(SHUT_WR)), not a cancelled client.
                                saw_peer_fin = true;
                            }
                        } else if (r > 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        }
                    }
                }
            } else {
                pollfd pfd{};
                pfd.fd = in_fd_;
                pfd.events = 0;
                int pr = poll_sockets(&pfd, 1, 200);
                if (pr > 0 && ((pfd.revents & (POLLERR | POLLNVAL)) != 0 || has_socket_error(in_fd_))) {
                    cancel_flag_->store(true, std::memory_order_release);
                    break;
                }
            }
            if (!send_keepalive_if_due(last_ka)) {
                break;
            }
        }
    }

    Socket in_fd_ = -1;
    Socket out_fd_ = -1;
    bool is_unix_sock_ = false;
    std::shared_ptr<std::atomic<bool>> cancel_flag_;
    std::mutex* out_mtx_ = nullptr;
    std::atomic<bool>* first_token_seen_ = nullptr;
    bool sse_keepalive_ = false;
    std::atomic<bool> stop_{false};
    std::thread th_;
};

std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string trim_ws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::map<std::string, std::string> headers;
    std::string body;
};

bool read_http_request(Socket fd,
                       Socket out_fd,
                       std::string& carry_buf,
                       HttpRequest& req,
                       const std::atomic<bool>* stop_flag) {
    constexpr size_t kMaxHttpBodyBytes = 64 * 1024 * 1024;
    char tmp[4096];
    auto append_chunk_from_fd = [&]() -> bool {
        while (true) {
            ssize_t n = stream_read(fd, tmp, sizeof(tmp));
            if (n < 0) {
                if (errno == EINTR) {
                    if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return false;
                    continue;
                }
                return false;
            }
            if (n == 0) return false;
            carry_buf.append(tmp, static_cast<size_t>(n));
            return true;
        }
    };

    size_t header_end = carry_buf.find("\r\n\r\n");
    while (header_end == std::string::npos) {
        if (!append_chunk_from_fd()) return false;
        if (carry_buf.size() > 16 * 1024 * 1024) return false;
        header_end = carry_buf.find("\r\n\r\n");
    }

    std::string header_block = carry_buf.substr(0, header_end);
    std::istringstream iss(header_block);
    std::string request_line;
    if (!std::getline(iss, request_line)) return false;
    if (!request_line.empty() && request_line.back() == '\r') request_line.pop_back();

    {
        std::istringstream rls(request_line);
        std::string raw_target;
        if (!(rls >> req.method >> raw_target)) return false;
        size_t qpos = raw_target.find('?');
        req.path = (qpos == std::string::npos) ? raw_target : raw_target.substr(0, qpos);
        req.query = (qpos == std::string::npos) ? std::string{} : raw_target.substr(qpos + 1);
    }

    req.headers.clear();
    req.body.clear();
    size_t content_length = 0;
    bool is_chunked = false;
    bool expect_100_continue = false;
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = to_lower(line.substr(0, colon));
        size_t val_start = colon + 1;
        while (val_start < line.size() && (line[val_start] == ' ' || line[val_start] == '\t')) ++val_start;
        std::string val = line.substr(val_start);
        req.headers[key] = val;
        if (key == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
        } else if (key == "transfer-encoding") {
            if (to_lower(val).find("chunked") != std::string::npos) {
                is_chunked = true;
            }
        } else if (key == "expect") {
            if (to_lower(val).find("100-continue") != std::string::npos) {
                expect_100_continue = true;
            }
        }
    }

    if (expect_100_continue && out_fd >= 0) {
        if (!write_all(out_fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
            return false;
        }
    }

    carry_buf.erase(0, header_end + 4);

    if (is_chunked) {
        while (true) {
            size_t line_end = carry_buf.find("\r\n");
            while (line_end == std::string::npos) {
                if (carry_buf.size() > 4096) return false;
                if (!append_chunk_from_fd()) return false;
                line_end = carry_buf.find("\r\n");
            }
            std::string size_str = carry_buf.substr(0, line_end);
            size_t semi = size_str.find(';');
            if (semi != std::string::npos) size_str.resize(semi);
            size_str = trim_ws(size_str);
            if (size_str.empty()) return false;

            char* endptr = nullptr;
            errno = 0;
            unsigned long long chunk_len_ull = std::strtoull(size_str.c_str(), &endptr, 16);
            if (errno != 0 || endptr == size_str.c_str() || *endptr != '\0') {
                return false;
            }
            size_t chunk_len = static_cast<size_t>(chunk_len_ull);
            carry_buf.erase(0, line_end + 2);

            if (chunk_len == 0) {
                // Consume empty line terminating optional trailers.
                while (true) {
                    if (carry_buf.size() >= 2 && carry_buf[0] == '\r' && carry_buf[1] == '\n') {
                        carry_buf.erase(0, 2);
                        break;
                    }
                    size_t tr_end = carry_buf.find("\r\n\r\n");
                    if (tr_end != std::string::npos) {
                        carry_buf.erase(0, tr_end + 4);
                        break;
                    }
                    if (carry_buf.size() > 64 * 1024) return false;
                    if (!append_chunk_from_fd()) return false;
                }
                return true;
            }

            if (chunk_len > kMaxHttpBodyBytes || req.body.size() + chunk_len > kMaxHttpBodyBytes) {
                return false;
            }
            while (carry_buf.size() < chunk_len + 2) {
                if (!append_chunk_from_fd()) return false;
            }
            if (carry_buf[chunk_len] != '\r' || carry_buf[chunk_len + 1] != '\n') {
                return false;
            }
            req.body.append(carry_buf, 0, chunk_len);
            carry_buf.erase(0, chunk_len + 2);
        }
    }

    if (content_length > kMaxHttpBodyBytes) return false;
    while (carry_buf.size() < content_length) {
        if (!append_chunk_from_fd()) return false;
    }

    req.body = carry_buf.substr(0, content_length);
    carry_buf.erase(0, content_length);
    return true;
}

void send_raw_response(Socket fd, int status, std::string_view status_text,
                       std::string_view content_type, const std::string& body,
                       bool keep_alive, std::string_view cors_origin = "",
                       bool no_store = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "X-Content-Type-Options: nosniff\r\n";
    if (no_store) {
        oss << "Cache-Control: no-store\r\n";
    }
    if (!cors_origin.empty()) {
        oss << "Access-Control-Allow-Origin: " << cors_origin << "\r\n"
            << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n"
            << "Access-Control-Expose-Headers: X-Request-Id\r\n"
            << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
            << "Vary: Origin\r\n";
    }
    oss << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
        << "Content-Length: " << body.size() << "\r\n\r\n"
        << body;
    write_all(fd, oss.str());
}

void send_json_response(Socket fd, int status, std::string_view status_text,
                        const JsonValue& payload, bool keep_alive,
                        std::string_view cors_origin = "") {
    send_raw_response(fd, status, status_text, "application/json; charset=utf-8",
                      payload.dump(), keep_alive, cors_origin);
}

void send_openai_error(Socket fd, int status, std::string_view status_text,
                       std::string_view message, std::string_view type,
                       std::string_view code, bool keep_alive,
                       std::string_view cors_origin = "") {
    JsonObject err;
    err["message"] = std::string(message);
    err["type"] = std::string(type);
    err["code"] = std::string(code);
    JsonObject root;
    root["error"] = std::move(err);
    send_json_response(fd, status, status_text, JsonValue(std::move(root)), keep_alive, cors_origin);
}

void send_model_acquire_error(Socket fd, const std::exception& e, bool keep_alive,
                              std::string_view cors_origin = "") {
    if (dynamic_cast<const ModelNotFoundError*>(&e) != nullptr) {
        send_openai_error(fd, 404, "Not Found", e.what(),
                          "invalid_request_error", "model_not_found", keep_alive, cors_origin);
        return;
    }
    send_openai_error(fd, 500, "Internal Server Error", e.what(),
                      "server_error", "model_load_failed", keep_alive, cors_origin);
}

void send_anthropic_error(Socket fd, int status, std::string_view status_text,
                          std::string_view message, std::string_view err_type,
                          bool keep_alive, std::string_view cors_origin = "") {
    JsonObject err;
    err["type"] = std::string(err_type);
    err["message"] = std::string(message);
    JsonObject root;
    root["type"] = "error";
    root["error"] = std::move(err);
    send_json_response(fd, status, status_text, JsonValue(std::move(root)), keep_alive, cors_origin);
}

bool check_api_key_authorized(const HttpRequest& req, const ServerConfig& cfg) {
    if (cfg.api_key.empty()) return true;
    auto xit = req.headers.find("x-api-key");
    if (xit != req.headers.end() && constant_time_equals(trim_ws(xit->second), cfg.api_key)) {
        return true;
    }
    auto ait = req.headers.find("authorization");
    if (ait != req.headers.end()) {
        std::string val = trim_ws(ait->second);
        if (constant_time_equals(val, cfg.api_key)) return true;
        if (val.size() > 7 && to_lower(val.substr(0, 7)) == "bearer ") {
            if (constant_time_equals(trim_ws(std::string_view(val).substr(7)), cfg.api_key)) {
                return true;
            }
        }
    }
    return false;
}

std::shared_ptr<InferenceEngine> acquire_engine_with_fallback(ModelRegistry& registry,
                                                              const std::string& req_model,
                                                              bool allow_claude_fallback,
                                                              const ServerConfig& cfg) {
    try {
        return registry.acquire(req_model);
    } catch (...) {
        if (allow_claude_fallback && cfg.anthropic_model_fallback) {
            std::string low = to_lower(req_model);
            if (low.empty() || low == "default" || low.rfind("claude", 0) == 0 || low.rfind("anthropic/", 0) == 0) {
                return registry.acquire("");
            }
        }
        throw;
    }
}

bool parse_data_uri_media(const std::string& url, MediaAttachment& out) {
    if (url.rfind("data:", 0) != 0) return false;
    size_t comma = url.find(',');
    if (comma == std::string::npos) return false;
    std::string meta = url.substr(5, comma - 5);
    size_t semi = meta.find(';');
    if (semi == std::string::npos || meta.substr(semi).find("base64") == std::string::npos) {
        return false;
    }
    out.mime_type = meta.substr(0, semi);
    return base64_decode(url.substr(comma + 1), out.bytes) && !out.bytes.empty();
}

std::string extract_message_text_and_media(const JsonValue& content_val,
                                           std::vector<MediaAttachment>* media_out) {
    if (content_val.is_string()) return content_val.as_string();
    if (content_val.is_array()) {
        std::string out;
        for (const auto& part : content_val.as_array()) {
            if (part.is_string()) {
                out += part.as_string();
            } else if (part.is_object()) {
                std::string ptype = part.at_or_null("type").as_string();
                if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                    out += part.at_or_null("text").as_string();
                } else if ((ptype == "image_url" || ptype == "input_image") && media_out) {
                    const auto& iu = part.at_or_null("image_url");
                    std::string url = iu.is_object() ? iu.at_or_null("url").as_string()
                                                     : (iu.is_string() ? iu.as_string() : "");
                    MediaAttachment ma;
                    if (parse_data_uri_media(url, ma)) {
                        media_out->push_back(std::move(ma));
                        out += "<__media__>";
                    }
                } else if (ptype == "image" && media_out) {
                    const auto& src = part.at_or_null("source");
                    if (src.is_object() && src.at_or_null("type").as_string() == "base64") {
                        MediaAttachment ma;
                        ma.mime_type = src.at_or_null("media_type").as_string_or("image/png");
                        if (base64_decode(src.at_or_null("data").as_string(), ma.bytes) && !ma.bytes.empty()) {
                            media_out->push_back(std::move(ma));
                            out += "<__media__>";
                        }
                    }
                }
            }
        }
        return out;
    }
    return "";
}

std::string extract_message_text(const JsonValue& content_val) {
    return extract_message_text_and_media(content_val, nullptr);
}

void strip_tool_only_media_if_no_vision(std::vector<ChatMessage>& messages, bool supports_vision) {
    if (supports_vision) return;
    bool has_non_tool_media = false;
    bool has_tool_media = false;
    for (const auto& cm : messages) {
        if (!cm.media.empty()) {
            if (cm.role == "tool") has_tool_media = true;
            else has_non_tool_media = true;
        }
    }
    if (!has_tool_media || has_non_tool_media) return;
    constexpr std::string_view kMarker = "<__media__>";
    constexpr std::string_view kNote =
        "[screenshot captured; active model has no vision projector, inspect UI via computer_inspect ax_tree/list_windows]";
    for (auto& cm : messages) {
        if (cm.role != "tool" || cm.media.empty()) continue;
        cm.media.clear();
        size_t pos = 0;
        while ((pos = cm.content.find(kMarker, pos)) != std::string::npos) {
            cm.content.replace(pos, kMarker.size(), kNote);
            pos += kNote.size();
        }
    }
}

std::vector<MediaAttachment> collect_all_media(const std::vector<ChatMessage>& messages) {
    std::vector<MediaAttachment> out;
    for (const auto& cm : messages) {
        for (const auto& ma : cm.media) out.push_back(ma);
    }
    return out;
}

int32_t compaction_effort_to_budget(const std::string& effort) {
    std::string e = to_lower(effort);
    if (e == "off" || e == "none" || e == "0") return 0;
    if (e == "low") return 256;
    if (e == "medium") return 1024;
    if (e == "high") return 4096;
    return 0;
}

std::string query_param_value(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string pair = query.substr(pos, (amp == std::string::npos) ? std::string::npos : (amp - pos));
        size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key) {
            std::string raw = pair.substr(eq + 1);
            std::string decoded;
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] == '+') {
                    decoded.push_back(' ');
                } else if (raw[i] == '%' && i + 2 < raw.size()) {
                    try {
                        int val = std::stoi(raw.substr(i + 1, 2), nullptr, 16);
                        decoded.push_back(static_cast<char>(val));
                        i += 2;
                    } catch (...) {
                        decoded.push_back(raw[i]);
                    }
                } else {
                    decoded.push_back(raw[i]);
                }
            }
            return decoded;
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

std::string mime_type_for_extension(const std::string& path) {
    std::string low = to_lower(path);
    auto ends = [&](const char* suf) {
        size_t n = std::strlen(suf);
        return low.size() >= n && low.compare(low.size() - n, n, suf) == 0;
    };
    if (ends(".png")) return "image/png";
    if (ends(".jpg") || ends(".jpeg")) return "image/jpeg";
    if (ends(".webp")) return "image/webp";
    if (ends(".gif")) return "image/gif";
    if (ends(".svg")) return "image/svg+xml";
    if (ends(".html") || ends(".htm")) return "text/html; charset=utf-8";
    if (ends(".json")) return "application/json; charset=utf-8";
    if (ends(".md")) return "text/markdown; charset=utf-8";
    return "text/plain; charset=utf-8";
}

bool is_compacted_summary_message(const ChatMessage& m) {
    static constexpr const char kMarker[] = "[Compacted conversation summary]";
    return m.role == "system" && m.content.rfind(kMarker, 0) == 0;
}

std::string strip_compacted_summary_marker(const std::string& content) {
    static constexpr const char kMarker[] = "[Compacted conversation summary]";
    if (content.rfind(kMarker, 0) != 0) return content;
    size_t pos = std::strlen(kMarker);
    while (pos < content.size() && (content[pos] == '\r' || content[pos] == '\n' || content[pos] == ' ')) {
        ++pos;
    }
    return content.substr(pos);
}

bool execute_compaction(const std::shared_ptr<InferenceEngine>& engine,
                        const std::vector<ChatMessage>& messages,
                        size_t keep_recent,
                        const std::string& effort,
                        uint32_t max_summary_tokens,
                        std::vector<ChatMessage>& out_compacted,
                        std::string& out_summary,
                        size_t& out_orig_tokens,
                        size_t& out_comp_tokens,
                        bool* out_did_compact = nullptr,
                        const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr,
                        const std::function<bool(std::string_view, size_t)>& on_token = nullptr) {
    out_compacted.clear();
    out_summary.clear();
    out_orig_tokens = 0;
    out_comp_tokens = 0;
    if (out_did_compact) *out_did_compact = false;
    if (!engine || messages.empty()) return false;

    const std::string orig_fmt = engine->format_chat(messages, {}, false);
    out_orig_tokens = engine->tokenize(orig_fmt, false).size();

    // Preserve genuine leading system prompts, stopping at any prior compacted summary.
    size_t sys_end = 0;
    while (sys_end < messages.size() &&
           messages[sys_end].role == "system" &&
           !is_compacted_summary_message(messages[sys_end])) {
        ++sys_end;
    }
    const size_t tail_start = (messages.size() > sys_end + keep_recent)
                                  ? (messages.size() - keep_recent)
                                  : messages.size();
    bool has_new_content = false;
    size_t prior_summary_count = 0;
    for (size_t i = sys_end; i < tail_start; ++i) {
        if (is_compacted_summary_message(messages[i])) ++prior_summary_count;
        else has_new_content = true;
    }
    if (tail_start <= sys_end || (!has_new_content && prior_summary_count <= 1)) {
        out_compacted = messages;
        out_comp_tokens = out_orig_tokens;
        if (out_did_compact) *out_did_compact = false;
        return true;
    }

    std::ostringstream hist;
    for (size_t i = sys_end; i < tail_start; ++i) {
        if (is_compacted_summary_message(messages[i])) {
            hist << "Earlier summary: " << strip_compacted_summary_marker(messages[i].content) << "\n";
        } else {
            hist << messages[i].role << ": " << messages[i].content << "\n";
        }
    }
    std::string hist_str = hist.str();
    if (hist_str.size() > 16000) hist_str.resize(16000);

    std::vector<ChatMessage> sum_msgs;
    sum_msgs.push_back({"system", "Summarize the earlier conversation accurately and concisely, preserving key facts, decisions, file paths, and open tasks.", "", {}, {}});
    sum_msgs.push_back({"user", "Conversation to summarize:\n\n" + hist_str, "", {}, {}});

    SamplingParams csp;
    csp.temperature = 0.0f;
    csp.max_tokens = std::max<uint32_t>(64u, max_summary_tokens);
    csp.reasoning_budget_tokens = compaction_effort_to_budget(effort);
    csp.cancel_flag = cancel_flag;

    size_t gen_tokens = 0;
    std::function<bool(uint32_t, std::string_view)> tok_cb;
    if (on_token || cancel_flag) {
        tok_cb = [&](uint32_t, std::string_view piece) -> bool {
            if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) return false;
            ++gen_tokens;
            if (on_token && !on_token(piece, gen_tokens)) return false;
            return true;
        };
    }

    GenerationResult gres;
    try {
        gres = engine->generate_chat(sum_msgs, {}, csp, tok_cb);
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return false;
        }
        ParsedAssistantReply parsed = engine->parse_assistant_output(gres.text);
        out_summary = parsed.content.empty() ? gres.text : parsed.content;
    } catch (...) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
            return false;
        }
        // Fallback deterministic truncation summary if generation fails
        out_summary = "Summary of " + std::to_string(tail_start - sys_end) + " earlier messages: " +
                      hist_str.substr(0, std::min<size_t>(512, hist_str.size()));
    }

    for (size_t i = 0; i < sys_end; ++i) out_compacted.push_back(messages[i]);
    ChatMessage sm;
    sm.role = "system";
    sm.content = "[Compacted conversation summary]\n" + out_summary;
    out_compacted.push_back(std::move(sm));
    for (size_t i = tail_start; i < messages.size(); ++i) out_compacted.push_back(messages[i]);

    const std::string comp_fmt = engine->format_chat(out_compacted, {}, false);
    out_comp_tokens = engine->tokenize(comp_fmt, false).size();
    if (out_did_compact) *out_did_compact = true;
    return true;
}

JsonObject make_photon_metrics_json(const GenerationStats& st) {
    JsonObject m;
    m["mode"] = (st.mode == InferenceMode::RecGen) ? "recgen" : "hiergen";
    m["prefill_ms"] = st.prefill_ms;
    m["decode_ms"] = st.decode_ms;
    m["decode_tokens"] = static_cast<int64_t>(st.effective_decode_tokens());
    m["tokens_per_sec"] = st.tokens_per_sec();
    m["global_kv_bytes"] = static_cast<int64_t>(st.global_kv_bytes);
    m["local_kv_bytes"] = static_cast<int64_t>(st.local_kv_bytes);
    m["vanilla_equivalent_kv_bytes"] = static_cast<int64_t>(st.vanilla_equivalent_kv_bytes);
    m["kv_reduction_ratio"] = st.kv_reduction_ratio;
    return m;
}

JsonObject make_phollama_metrics_json(const GenerationStats& st) {
    JsonObject m;
    m["backend"] = st.backend;
    m["architecture"] = st.architecture;
    m["mode"] = st.is_photon ? ((st.mode == InferenceMode::RecGen) ? "recgen" : "hiergen") : "standard";
    m["prefill_ms"] = st.prefill_ms;
    m["decode_ms"] = st.decode_ms;
    m["decode_tokens"] = static_cast<int64_t>(st.effective_decode_tokens());
    m["tokens_per_sec"] = st.tokens_per_sec();
    m["cached_prompt_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);
    m["radix_cache_hit"] = st.radix_cache_hit;
    m["disk_kv_cache_hit"] = st.disk_kv_cache_hit;
    m["kv_cache_type_k"] = st.kv_cache_type_k;
    m["kv_cache_type_v"] = st.kv_cache_type_v;
    m["global_kv_bytes"] = static_cast<int64_t>(st.global_kv_bytes);
    m["local_kv_bytes"] = static_cast<int64_t>(st.local_kv_bytes);
    m["kv_reduction_ratio"] = st.kv_reduction_ratio;
    m["drafted_tokens"] = static_cast<int64_t>(st.drafted_tokens);
    m["accepted_draft_tokens"] = static_cast<int64_t>(st.accepted_draft_tokens);
    m["draft_steps"] = static_cast<int64_t>(st.draft_steps);
    m["draft_acceptance_rate"] = st.draft_acceptance_rate();
    m["thinking_tokens"] = static_cast<int64_t>(st.thinking_tokens);
    m["thinking_budget_forced_close"] = st.thinking_budget_forced_close;
    m["hit_context_limit"] = st.hit_context_limit;
    m["modular_kv_cache_hit"] = st.modular_kv_cache_hit;
    m["modular_kv_chunks_matched"] = static_cast<int64_t>(st.modular_kv_chunks_matched);
    m["modular_kv_reused_tokens"] = static_cast<int64_t>(st.modular_kv_reused_tokens);
    m["modular_kv_recomputed_tokens"] = static_cast<int64_t>(st.modular_kv_recomputed_tokens);
    m["interjections_applied"] = static_cast<int64_t>(st.interjections_applied);
    m["interjected_tokens"] = static_cast<int64_t>(st.interjected_tokens);
    m["kvzip_compressed_hit"] = st.kvzip_compressed_hit;
    m["kvzip_physical_cells"] = static_cast<int64_t>(st.kvzip_physical_cells);
    m["code_rewinds"] = static_cast<int64_t>(st.code_rewinds);
    m["code_rewind_tokens_discarded"] = static_cast<int64_t>(st.code_rewind_tokens_discarded);
    m["code_checks_run"] = static_cast<int64_t>(st.code_checks_run);
    m["code_verified"] = st.code_verified;
    m["kv_branch_hit"] = st.kv_branch_hit;
    if (!st.kv_branch_id.empty()) m["kv_branch_id"] = st.kv_branch_id;
    m["soft_thinking_steps"] = static_cast<int64_t>(st.soft_thinking_steps);
    m["soft_thinking_mean_entropy"] = st.soft_thinking_mean_entropy;
    m["soft_thinking_converged"] = st.soft_thinking_converged;
    return m;
}

SamplingParams resolve_model_default_sampling(const ModelMetadata& meta) {
    SamplingParams sp;
    const ModelSamplingDefaults& d = meta.default_sampling;
    if (d.has_temperature) sp.temperature = d.temperature;
    if (d.has_top_p) sp.top_p = d.top_p;
    if (d.has_top_k) sp.top_k = d.top_k;
    if (d.has_min_p) sp.min_p = d.min_p;
    if (d.has_repeat_penalty) sp.repeat_penalty = d.repeat_penalty;
    if (d.has_presence_penalty) sp.presence_penalty = d.presence_penalty;
    if (d.has_frequency_penalty) sp.frequency_penalty = d.frequency_penalty;
    return sp;
}

JsonObject make_model_entry_json(const RegisteredModelInfo& info) {
    JsonObject model_entry;
    model_entry["id"] = info.id;
    model_entry["object"] = "model";
    model_entry["created"] = static_cast<int64_t>(1765000000);
    model_entry["owned_by"] = "Phollama";
    model_entry["architecture"] = info.meta.architecture;
    model_entry["format"] = info.meta.format;
    model_entry["quantization"] = info.meta.quantization;
    const int64_t ctx_len = static_cast<int64_t>(info.meta.max_context_tokens);
    model_entry["context_window"] = ctx_len;
    model_entry["context_length"] = ctx_len;
    model_entry["max_model_len"] = ctx_len;
    model_entry["max_context_length"] = ctx_len;
    JsonObject meta_obj;
    meta_obj["n_ctx_train"] = ctx_len;
    model_entry["meta"] = std::move(meta_obj);
    const SamplingParams ds = resolve_model_default_sampling(info.meta);
    JsonObject ds_obj;
    ds_obj["temperature"] = static_cast<double>(ds.temperature);
    ds_obj["top_p"] = static_cast<double>(ds.top_p);
    ds_obj["top_k"] = static_cast<int64_t>(ds.top_k);
    ds_obj["min_p"] = static_cast<double>(ds.min_p);
    ds_obj["repeat_penalty"] = static_cast<double>(ds.repeat_penalty);
    ds_obj["presence_penalty"] = static_cast<double>(ds.presence_penalty);
    ds_obj["frequency_penalty"] = static_cast<double>(ds.frequency_penalty);
    model_entry["default_sampling"] = std::move(ds_obj);
    model_entry["supports_vision"] = info.meta.supports_vision;
    model_entry["loaded"] = info.loaded;
    auto fit = info.meta.extra_details.find("fusion");
    if (fit != info.meta.extra_details.end()) {
        model_entry["fusion"] = fit->second;
    }
    if (info.meta.is_photon) {
        model_entry["photon"] = info.meta.extra_details;
    } else {
        model_entry["gguf"] = info.meta.extra_details;
    }
    return model_entry;
}

JsonObject make_usage_json(const GenerationStats& st) {
    JsonObject p_details;
    p_details["cached_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);

    JsonObject c_details;
    c_details["reasoning_tokens"] = static_cast<int64_t>(st.thinking_tokens);

    JsonObject usage;
    usage["prompt_tokens"] = static_cast<int64_t>(st.prompt_tokens);
    usage["completion_tokens"] = static_cast<int64_t>(st.completion_tokens);
    usage["total_tokens"] = static_cast<int64_t>(st.prompt_tokens + st.completion_tokens);
    usage["prompt_tokens_details"] = std::move(p_details);
    usage["completion_tokens_details"] = std::move(c_details);
    return usage;
}

int32_t effort_to_budget_tokens(std::string_view raw_effort) {
    std::string e = to_lower(trim_ws(raw_effort));
    if (e == "none" || e == "minimal" || e == "disabled" || e == "off") return 0;
    if (e == "low") return 1024;
    if (e == "medium") return 4096;
    if (e == "high" || e == "max") return 16384;
    return -1;
}

SamplingParams parse_sampling_params(const JsonValue& body_json,
                                     const JsonValue& opts,
                                     const ServerConfig& cfg,
                                     const InferenceEngine& engine,
                                     uint32_t default_max_tokens = 4096) {
    SamplingParams sp = resolve_model_default_sampling(engine.metadata());
    sp.mode = cfg.default_mode;
    sp.reasoning_budget_tokens = cfg.default_reasoning_budget;
    sp.enable_answer_room = cfg.default_answer_room;
    sp.answer_room_tokens = cfg.default_answer_room_tokens;

    if (body_json.contains("x_photon_mode")) {
        std::string mstr = to_lower(body_json.at_or_null("x_photon_mode").as_string());
        if (mstr == "hiergen") sp.mode = InferenceMode::HierGen;
        else if (mstr == "recgen") sp.mode = InferenceMode::RecGen;
    }

    if (opts.contains("temperature")) sp.temperature = static_cast<float>(opts.at_or_null("temperature").as_double(sp.temperature));
    if (opts.contains("top_p")) sp.top_p = static_cast<float>(opts.at_or_null("top_p").as_double(sp.top_p));
    if (opts.contains("top_k")) sp.top_k = static_cast<uint32_t>(std::max<int64_t>(0, opts.at_or_null("top_k").as_int(sp.top_k)));
    if (opts.contains("min_p")) sp.min_p = static_cast<float>(opts.at_or_null("min_p").as_double(sp.min_p));
    if (opts.contains("repeat_penalty")) sp.repeat_penalty = static_cast<float>(opts.at_or_null("repeat_penalty").as_double(sp.repeat_penalty));
    if (opts.contains("presence_penalty")) sp.presence_penalty = static_cast<float>(opts.at_or_null("presence_penalty").as_double(sp.presence_penalty));
    if (opts.contains("frequency_penalty")) sp.frequency_penalty = static_cast<float>(opts.at_or_null("frequency_penalty").as_double(sp.frequency_penalty));

    if (body_json.contains("max_output_tokens")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, body_json.at_or_null("max_output_tokens").as_int(default_max_tokens)));
    } else if (body_json.contains("max_completion_tokens")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, body_json.at_or_null("max_completion_tokens").as_int(default_max_tokens)));
    } else if (body_json.contains("max_tokens")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, body_json.at_or_null("max_tokens").as_int(default_max_tokens)));
    } else if (opts.contains("num_predict")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, opts.at_or_null("num_predict").as_int(default_max_tokens)));
    } else {
        sp.max_tokens = default_max_tokens;
    }

    if (opts.contains("seed")) {
        sp.seed = static_cast<uint64_t>(opts.at_or_null("seed").as_int(12345));
    }

    // F2: per-request override of entity-grounded edit-tool decoding
    sp.enable_entity_grounding = cfg.enable_entity_grounding;
    for (const char* gk : {"entity_grounding", "x_entity_grounding"}) {
        if (body_json.at_or_null(gk).is_bool()) {
            sp.enable_entity_grounding = body_json.at_or_null(gk).as_bool(sp.enable_entity_grounding);
        }
    }

    if (body_json.contains("grammar") && body_json.at_or_null("grammar").is_string()) {
        sp.grammar = body_json.at_or_null("grammar").as_string();
    }

    // Reasoning / Thinking Budget controls (OpenAI, Anthropic, vLLM/SGLang, and Phollama formats)
    if (body_json.at_or_null("reasoning_effort").is_string()) {
        int32_t eb = effort_to_budget_tokens(body_json.at_or_null("reasoning_effort").as_string());
        if (eb >= 0) sp.reasoning_budget_tokens = eb;
    }
    const JsonValue& out_cfg = body_json.at_or_null("output_config");
    if (out_cfg.is_object() && out_cfg.at_or_null("effort").is_string()) {
        int32_t eb = effort_to_budget_tokens(out_cfg.at_or_null("effort").as_string());
        if (eb >= 0) sp.reasoning_budget_tokens = eb;
    }
    const JsonValue& reasoning_obj = body_json.at_or_null("reasoning");
    if (reasoning_obj.is_object()) {
        if (reasoning_obj.at_or_null("effort").is_string()) {
            int32_t eb = effort_to_budget_tokens(reasoning_obj.at_or_null("effort").as_string());
            if (eb >= 0) sp.reasoning_budget_tokens = eb;
        }
        if (reasoning_obj.contains("budget_tokens")) {
            sp.reasoning_budget_tokens = static_cast<int32_t>(
                std::max<int64_t>(-1, reasoning_obj.at_or_null("budget_tokens").as_int(-1)));
        }
    }
    const JsonValue& chat_kw = body_json.at_or_null("chat_template_kwargs");
    if (chat_kw.is_object() && chat_kw.contains("enable_thinking") &&
        chat_kw.at_or_null("enable_thinking").is_bool() &&
        !chat_kw.at_or_null("enable_thinking").as_bool(true)) {
        sp.reasoning_budget_tokens = 0;
    }
    const JsonValue& thinking_obj = body_json.at_or_null("thinking");
    if (thinking_obj.is_object()) {
        std::string ttype = to_lower(thinking_obj.at_or_null("type").as_string());
        if (ttype == "disabled" || ttype == "none") {
            sp.reasoning_budget_tokens = 0;
        } else if (ttype == "enabled" || ttype == "adaptive") {
            if (thinking_obj.contains("budget_tokens")) {
                sp.reasoning_budget_tokens = static_cast<int32_t>(
                    std::max<int64_t>(0, thinking_obj.at_or_null("budget_tokens").as_int(1024)));
            }
            if (!body_json.contains("answer_room") && !body_json.contains("answer_room_tokens")) {
                sp.enable_answer_room = true;
            }
        }
    }
    if (body_json.contains("thinking_budget_tokens")) {
        sp.reasoning_budget_tokens = static_cast<int32_t>(
            std::max<int64_t>(-1, body_json.at_or_null("thinking_budget_tokens").as_int(-1)));
    }
    if (body_json.contains("reasoning_budget_tokens")) {
        sp.reasoning_budget_tokens = static_cast<int32_t>(
            std::max<int64_t>(-1, body_json.at_or_null("reasoning_budget_tokens").as_int(-1)));
    }
    if (body_json.at_or_null("reasoning_budget_message").is_string()) {
        sp.reasoning_budget_message = body_json.at_or_null("reasoning_budget_message").as_string();
    }

    // Answer Room reservation controls
    if (body_json.contains("answer_room")) {
        const JsonValue& ar = body_json.at_or_null("answer_room");
        if (ar.is_bool()) {
            sp.enable_answer_room = ar.as_bool(false);
            if (!sp.enable_answer_room) sp.answer_room_tokens = 0;
        } else if (ar.is_number()) {
            int64_t n = ar.as_int(0);
            sp.enable_answer_room = (n > 0);
            sp.answer_room_tokens = (n > 0) ? static_cast<uint32_t>(n) : 0u;
        }
    }
    if (body_json.contains("answer_room_tokens")) {
        int64_t n = body_json.at_or_null("answer_room_tokens").as_int(0);
        sp.enable_answer_room = (n > 0);
        sp.answer_room_tokens = (n > 0) ? static_cast<uint32_t>(n) : 0u;
    }

    // Per-request Speculative Decoding overrides
    const JsonValue& spec_val = body_json.contains("speculative")
                                    ? body_json.at_or_null("speculative")
                                    : body_json.at_or_null("x_speculative");
    if (spec_val.is_bool()) {
        bool en = spec_val.as_bool(true);
        sp.enable_speculative = en;
        if (en) sp.spec_ngram_override = true;
        else sp.spec_n_draft = 0;
    } else if (spec_val.is_object()) {
        if (spec_val.contains("enabled")) {
            sp.enable_speculative = spec_val.at_or_null("enabled").as_bool(true);
        }
        if (spec_val.contains("ngram")) {
            sp.spec_ngram_override = spec_val.at_or_null("ngram").as_bool(false);
        }
        if (spec_val.contains("n_draft")) {
            sp.spec_n_draft = static_cast<int32_t>(spec_val.at_or_null("n_draft").as_int(-1));
        }
    }

    // F9: Soft Thinking continuous concept space controls
    sp.enable_soft_thinking = cfg.default_soft_thinking;
    sp.soft_thinking_max_topk = cfg.soft_thinking_max_topk;
    sp.soft_thinking_entropy_threshold = cfg.soft_thinking_entropy_threshold;
    const JsonValue& st_val = body_json.contains("soft_thinking")
                                  ? body_json.at_or_null("soft_thinking")
                                  : body_json.at_or_null("x_soft_thinking");
    if (st_val.is_bool()) {
        sp.enable_soft_thinking = st_val.as_bool(false);
    } else if (st_val.is_object()) {
        if (st_val.contains("enabled")) sp.enable_soft_thinking = st_val.at_or_null("enabled").as_bool(true);
        else sp.enable_soft_thinking = true;
        if (st_val.contains("max_topk")) {
            sp.soft_thinking_max_topk = static_cast<uint32_t>(
                std::clamp<int64_t>(st_val.at_or_null("max_topk").as_int(8), 1, 64));
        }
        if (st_val.contains("top_p")) {
            sp.soft_thinking_top_p = static_cast<float>(std::clamp(st_val.at_or_null("top_p").as_double(0.95), 0.05, 1.0));
        }
        if (st_val.contains("min_p")) {
            sp.soft_thinking_min_p = static_cast<float>(std::clamp(st_val.at_or_null("min_p").as_double(0.005), 0.0, 1.0));
        }
        if (st_val.contains("temperature")) {
            sp.soft_thinking_temperature = static_cast<float>(std::max(0.05, st_val.at_or_null("temperature").as_double(0.6)));
        }
        if (st_val.contains("entropy_threshold")) {
            sp.soft_thinking_entropy_threshold = static_cast<float>(
                std::max(0.0, st_val.at_or_null("entropy_threshold").as_double(0.05)));
        }
        if (st_val.contains("cold_stop_patience")) {
            sp.soft_thinking_cold_stop_patience = static_cast<uint32_t>(
                std::clamp<int64_t>(st_val.at_or_null("cold_stop_patience").as_int(3), 0, 64));
        }
        if (st_val.contains("cold_stop_close")) {
            sp.soft_thinking_cold_stop_close = st_val.at_or_null("cold_stop_close").as_bool(false);
        }
    }
    // Also honor flat top-level soft_thinking_* overrides.
    if (body_json.contains("soft_thinking_max_topk")) {
        sp.soft_thinking_max_topk = static_cast<uint32_t>(
            std::clamp<int64_t>(body_json.at_or_null("soft_thinking_max_topk").as_int(sp.soft_thinking_max_topk), 1, 64));
    }
    if (body_json.contains("soft_thinking_top_p")) {
        sp.soft_thinking_top_p = static_cast<float>(
            std::clamp(body_json.at_or_null("soft_thinking_top_p").as_double(sp.soft_thinking_top_p), 0.05, 1.0));
    }
    if (body_json.contains("soft_thinking_min_p")) {
        sp.soft_thinking_min_p = static_cast<float>(
            std::clamp(body_json.at_or_null("soft_thinking_min_p").as_double(sp.soft_thinking_min_p), 0.0, 1.0));
    }
    if (body_json.contains("soft_thinking_temperature")) {
        sp.soft_thinking_temperature = static_cast<float>(
            std::max(0.05, body_json.at_or_null("soft_thinking_temperature").as_double(sp.soft_thinking_temperature)));
    }
    if (body_json.contains("soft_thinking_entropy_threshold")) {
        sp.soft_thinking_entropy_threshold = static_cast<float>(
            std::max(0.0, body_json.at_or_null("soft_thinking_entropy_threshold").as_double(sp.soft_thinking_entropy_threshold)));
    }
    if (body_json.contains("soft_thinking_cold_stop_patience")) {
        sp.soft_thinking_cold_stop_patience = static_cast<uint32_t>(
            std::clamp<int64_t>(body_json.at_or_null("soft_thinking_cold_stop_patience").as_int(sp.soft_thinking_cold_stop_patience), 0, 64));
    }
    if (body_json.contains("soft_thinking_cold_stop_close")) {
        sp.soft_thinking_cold_stop_close = body_json.at_or_null("soft_thinking_cold_stop_close").as_bool(sp.soft_thinking_cold_stop_close);
    }

    // F7: optional Git-style KV branch binding
    if (body_json.at_or_null("kv_branch").is_string()) {
        sp.kv_branch_id = body_json.at_or_null("kv_branch").as_string();
    } else if (body_json.at_or_null("x_kv_branch").is_string()) {
        sp.kv_branch_id = body_json.at_or_null("x_kv_branch").as_string();
    }

    auto add_stops_from = [&](const JsonValue& sval) {
        if (sval.is_string()) {
            sp.stop_sequences.push_back(sval.as_string());
        } else if (sval.is_array()) {
            for (const auto& s : sval.as_array()) {
                if (s.is_string()) sp.stop_sequences.push_back(s.as_string());
            }
        }
    };
    add_stops_from(body_json.at_or_null("stop"));
    add_stops_from(body_json.at_or_null("stop_sequences"));
    if (&opts != &body_json) {
        add_stops_from(opts.at_or_null("stop"));
    }
    for (const auto& ds : engine.default_stop_sequences()) {
        if (std::find(sp.stop_sequences.begin(), sp.stop_sequences.end(), ds) == sp.stop_sequences.end()) {
            sp.stop_sequences.push_back(ds);
        }
    }
    return sp;
}

// Normalize tools array across OpenAI Chat, OpenAI Responses, and Anthropic Messages schemas
JsonArray normalize_tools_array(const JsonValue& tools_val) {
    JsonArray out;
    if (!tools_val.is_array()) return out;
    for (const auto& t : tools_val.as_array()) {
        if (!t.is_object()) continue;
        if (t.at_or_null("function").is_object()) {
            out.push_back(t);
            continue;
        }
        std::string name = t.at_or_null("name").as_string();
        if (name.empty()) continue;
        JsonObject fn;
        fn["name"] = std::move(name);
        if (t.at_or_null("description").is_string()) {
            fn["description"] = t.at_or_null("description").as_string();
        }
        if (t.at_or_null("parameters").is_object()) {
            fn["parameters"] = t.at_or_null("parameters");
        } else if (t.at_or_null("input_schema").is_object()) {
            fn["parameters"] = t.at_or_null("input_schema");
        } else {
            JsonObject empty_obj;
            empty_obj["type"] = "object";
            fn["parameters"] = std::move(empty_obj);
        }
        JsonObject wrapped;
        wrapped["type"] = "function";
        wrapped["function"] = std::move(fn);
        out.emplace_back(std::move(wrapped));
    }
    return out;
}

void apply_response_format_and_tools_grammar(const JsonValue& body_json,
                                             JsonArray& tools,
                                             SamplingParams& sp,
                                             ToolCallFormat tool_format = ToolCallFormat::Json,
                                             const ServerConfig* cfg = nullptr) {
    // Support both OpenAI Chat `response_format` and OpenAI Responses `text.format`
    JsonValue rf = body_json.at_or_null("response_format");
    if (!rf.is_object()) {
        const JsonValue& text_obj = body_json.at_or_null("text");
        if (text_obj.is_object() && text_obj.at_or_null("format").is_object()) {
            rf = text_obj.at_or_null("format");
        }
    }
    if (rf.is_object() && sp.grammar.empty()) {
        std::string rtype = rf.at_or_null("type").as_string();
        if (rtype == "json_object") {
            sp.grammar = generic_json_object_gbnf();
            sp.grammar_root = "root";
        } else if (rtype == "json_schema") {
            const JsonValue& js_wrap = rf.at_or_null("json_schema");
            const JsonValue& schema = js_wrap.is_object() && js_wrap.contains("schema")
                                          ? js_wrap.at_or_null("schema")
                                          : rf.at_or_null("schema");
            if (!schema.is_object()) {
                throw std::runtime_error("response_format 'json_schema' requires a 'schema' object");
            }
            sp.grammar = json_schema_to_gbnf(schema);
            sp.grammar_root = "root";
        }
    }

    if (tools.empty()) return;

    const JsonValue& tc_val = body_json.at_or_null("tool_choice");
    std::string mode = "auto";
    std::string forced_fn;
    if (tc_val.is_string()) {
        mode = to_lower(tc_val.as_string());
    } else if (tc_val.is_object()) {
        std::string tctype = to_lower(tc_val.at_or_null("type").as_string());
        if (tctype == "auto") {
            mode = "auto";
        } else if (tctype == "any" || tctype == "required") {
            mode = "required";
        } else if (tctype == "none") {
            mode = "none";
        } else if (tctype == "tool" || tctype == "function" || tctype.empty()) {
            mode = "function";
            forced_fn = tc_val.at_or_null("function").at_or_null("name").as_string();
            if (forced_fn.empty()) {
                forced_fn = tc_val.at_or_null("name").as_string();
            }
        }
    }

    if (mode == "none") {
        tools.clear();
        return;
    }

    // F2: activate entity-grounded decoding only when an edit-capable tool is offered, so ordinary
    // chat keeps the fast greedy path. Must run before the Qwen XML `auto` early return below.
    if (sp.enable_entity_grounding && cfg != nullptr && cfg->enable_entity_grounding &&
        cfg->enable_local_tools && !cfg->tools_workdir.empty()) {
        static const char* const kBuiltinEditNames[] = {"edit_file", "str_replace_editor", "str_replace",
                                                        "replace_in_file", "str_replace_based_edit_tool"};
        std::vector<std::string> edit_names;
        for (const auto& t : tools) {
            const JsonValue& fn = t.at_or_null("function");
            if (!fn.is_object()) continue;
            const std::string fname = fn.at_or_null("name").as_string();
            bool builtin = false;
            for (const char* b : kBuiltinEditNames) {
                if (fname == b) builtin = true;
            }
            if (!fname.empty() && (builtin || tool_schema_is_edit_capable(fn))) {
                edit_names.push_back(fname);
            }
        }
        if (!edit_names.empty()) {
            sp.tools_root = cfg->tools_workdir;
            sp.forced_tool_name = forced_fn;
            sp.grounded_edit_tools = std::move(edit_names);
        }
    }

    if (sp.grammar.empty()) {
        // For XML-native models in `auto` mode, let the model emit its native structured
        // tool-call tags without lazy grammar interference; enforce grammar when required/forced.
        // DSML-native models use lazy grammar triggered on `<｜DSML｜ calls>\s*<｜DSML｜ invoke`.
        if (tool_format == ToolCallFormat::QwenXml && mode == "auto") {
            return;
        }
        bool lazy = (mode == "auto");
        ToolGrammarResult tg = tools_to_gbnf(tools, forced_fn, lazy, tool_format);
        if (!tg.grammar.empty()) {
            sp.grammar = std::move(tg.grammar);
            sp.grammar_root = std::move(tg.root);
            sp.grammar_trigger_patterns = std::move(tg.trigger_patterns);
        }
    }
}

void prepare_prompt_for_thinking(std::string& prompt_str,
                                 SamplingParams& sp,
                                 const InferenceEngine* engine = nullptr) {
    size_t last_open = prompt_str.rfind("<think>");
    size_t last_close = prompt_str.rfind("</think>");
    bool ends_in_open_think =
        (last_open != std::string::npos) &&
        (last_close == std::string::npos || last_open > last_close);

    bool has_strict_nonlazy_grammar = !sp.grammar.empty() && sp.grammar_trigger_patterns.empty();
    if (!ends_in_open_think) {
        constexpr std::string_view kChatMlAss = "<|im_start|>assistant\n";
        const bool ends_with_chatml_ass =
            prompt_str.size() >= kChatMlAss.size() &&
            prompt_str.compare(prompt_str.size() - kChatMlAss.size(), kChatMlAss.size(), kChatMlAss) == 0;
        if ((sp.reasoning_budget_tokens == 0 || has_strict_nonlazy_grammar) &&
            ends_with_chatml_ass &&
            engine != nullptr &&
            engine->metadata().chat_template_has_think &&
            engine->tokenize("<think></think>", false).size() == 2) {
            prompt_str += "<think>\n\n</think>\n\n";
        }
        sp.prompt_opens_think = false;
        return;
    }

    if (sp.reasoning_budget_tokens == 0 || has_strict_nonlazy_grammar) {
        constexpr std::string_view kDsEffortHdr =
            "<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
        size_t hdr_pos = prompt_str.find(kDsEffortHdr);
        if (hdr_pos != std::string::npos) {
            prompt_str.erase(hdr_pos + 12, kDsEffortHdr.size() - 12); // keep "<｜System｜>" if followed by system text
            constexpr std::string_view kEmptySysBeforeUser = "<｜System｜><｜User｜>";
            size_t empty_sys = prompt_str.find(kEmptySysBeforeUser);
            if (empty_sys != std::string::npos) {
                prompt_str.erase(empty_sys, 12); // erase "<｜System｜>"
            }
        }
        constexpr std::string_view kDsAssThink = "<｜Assistant｜><think>";
        if (prompt_str.size() >= kDsAssThink.size() &&
            prompt_str.compare(prompt_str.size() - kDsAssThink.size(), kDsAssThink.size(), kDsAssThink) == 0) {
            prompt_str.replace(prompt_str.size() - 7, 7, "</think>");
        } else {
            prompt_str += "</think>\n\n";
        }
        sp.prompt_opens_think = false;
    } else {
        sp.prompt_opens_think = true;
    }
}

} // namespace

// Executes generation while providing a universal Thinking Budget & Answer Room safety guard:
// - Native engines (LlamaEngine, PhotonEngine) inject forced wrap-up tokens inside their own KV loop
//   at exact `thinking_tokens == budget` with zero re-prefill.
// - Any external/custom InferenceEngine implementation that ignores `sp.reasoning_budget_tokens`
//   is seamlessly intercepted on token `budget + 1`, closed with `</think>`, and continued for the answer!
GenerationResult run_engine_with_budget_guard(
    const InferenceEngine& engine,
    const std::vector<uint32_t>& prompt_ids,
    const SamplingParams& sp,
    const std::function<bool(uint32_t, std::string_view)>& downstream_cb) {

    bool guard_active =
        (sp.reasoning_budget_tokens >= 0 || sp.enable_answer_room || sp.answer_room_tokens > 0);
    if (!guard_active) {
        return engine.generate(prompt_ids, sp, downstream_cb);
    }

    const auto& chat_prof = get_model_chat_profile(engine.metadata().architecture);
    const std::string close_tag(chat_prof.close_think_tag());
    const std::string close_suffix(chat_prof.post_think_close_suffix());
    std::string wrap_str = sp.reasoning_budget_message.empty()
                               ? ("\n" + close_tag + close_suffix)
                               : ("\n" + sp.reasoning_budget_message + "\n" + close_tag + close_suffix);
    const std::string native_wrap_str =
        sp.reasoning_budget_message.empty()
            ? ("\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n" + close_tag + close_suffix)
            : wrap_str;
    std::vector<uint32_t> wrap_toks = engine.tokenize(wrap_str, false);
    size_t wrap_len = std::max<size_t>(1, wrap_toks.size());

    const size_t max_ctx = engine.metadata().max_context_tokens;
    const size_t ctx_gen_cap = (max_ctx > prompt_ids.size() + 2)
                                   ? (max_ctx - prompt_ids.size() - 2)
                                   : 0;
    const size_t eff_max_tokens = (max_ctx > 0)
                                      ? std::min<size_t>(sp.max_tokens, ctx_gen_cap)
                                      : static_cast<size_t>(sp.max_tokens);

    size_t desired_room = compute_desired_answer_room_tokens(
        sp.enable_answer_room,
        sp.answer_room_tokens,
        sp.reasoning_budget_tokens,
        eff_max_tokens,
        sp.max_tokens,
        wrap_len);
    size_t effective_reserve = (desired_room > 0) ? (wrap_len + desired_room) : 0;

    bool saw_open = sp.prompt_opens_think;
    bool in_think = sp.prompt_opens_think;
    bool closed = false;
    size_t open_end_offset = 0;
    size_t observed_think_toks = 0;
    size_t observed_total_toks = 0;
    bool guard_intervened = false;
    bool downstream_aborted = false;
    std::string accumulated;
    std::vector<uint32_t> kept_toks;

    GenerationResult gen1 = engine.generate(prompt_ids, sp, [&](uint32_t tid, std::string_view piece) {
        std::string next_acc = accumulated;
        next_acc.append(piece.data(), piece.size());

        bool next_saw_open = saw_open;
        bool next_in_think = in_think;
        bool next_closed = closed;
        size_t next_open_end = open_end_offset;

        if (!next_closed) {
            if (!next_saw_open) {
                const ThinkTagMatch om = find_earliest_think_open(next_acc);
                if (om.pos != std::string::npos) {
                    next_saw_open = true;
                    next_in_think = true;
                    next_open_end = om.pos + om.len;
                }
            }
            if (next_in_think) {
                const ThinkTagMatch cm = find_earliest_think_close(next_acc, next_open_end);
                if (cm.pos != std::string::npos) {
                    next_in_think = false;
                    next_closed = true;
                }
            }
        }

        size_t next_think_cnt = observed_think_toks;
        if (next_in_think && !next_closed && (next_acc.size() > next_open_end || sp.prompt_opens_think)) {
            ++next_think_cnt;
        }
        size_t next_total_cnt = observed_total_toks + 1;

        auto matches_wrap_prefix = [](const std::string& acc, const std::string& target) -> bool {
            if (target.empty() || acc.empty()) return false;
            const size_t min_start = (acc.size() > target.size()) ? (acc.size() - target.size()) : 0;
            for (size_t pos = acc.size(); pos > min_start; --pos) {
                if (acc[pos - 1] == '\n') {
                    const size_t suffix_len = acc.size() - (pos - 1);
                    if (suffix_len <= target.size() &&
                        target.compare(0, suffix_len, acc, pos - 1, suffix_len) == 0) {
                        return true;
                    }
                }
            }
            return false;
        };
        const bool in_native_wrapup =
            matches_wrap_prefix(next_acc, native_wrap_str) ||
            matches_wrap_prefix(next_acc, wrap_str);

        // Native engines inject wrap-up after token `budget`, so token `budget + 1` is already `</think>`
        // or inside `wrap_str` / `native_wrap_str`. Only an engine that ignored `reasoning_budget_tokens`
        // exceeds `budget` while still `next_in_think && !next_closed` without starting `</` or wrap-up!
        bool over_budget =
            next_in_think && !next_closed && !in_native_wrapup &&
            (sp.reasoning_budget_tokens >= 0) &&
            (next_think_cnt > static_cast<size_t>(sp.reasoning_budget_tokens)) &&
            (piece.find('<') == std::string::npos) &&
            (piece.find('/') == std::string::npos) &&
            (piece.find('[') == std::string::npos);

        const size_t spliced_extra =
            sp.live_control ? sp.live_control->spliced_tokens.load(std::memory_order_acquire) : 0;
        const size_t step_eff_max_tokens =
            (max_ctx > 0) ? std::min<size_t>(static_cast<size_t>(sp.max_tokens) + spliced_extra, ctx_gen_cap)
                          : (static_cast<size_t>(sp.max_tokens) + spliced_extra);
        const bool native_rewound =
            sp.rewind_control && sp.rewind_control->rewind_count.load(std::memory_order_acquire) > 0;

        bool over_room =
            !native_rewound && next_in_think && !next_closed && !in_native_wrapup &&
            (effective_reserve > 0 && step_eff_max_tokens > effective_reserve) &&
            (next_total_cnt + effective_reserve > step_eff_max_tokens) &&
            (piece.find('<') == std::string::npos) &&
            (piece.find('/') == std::string::npos) &&
            (piece.find('[') == std::string::npos);

        if (over_budget || over_room) {
            guard_intervened = true;
            return false; // Stop first pass and run continuation with injected `</think>`!
        }

        accumulated = std::move(next_acc);
        saw_open = next_saw_open;
        in_think = next_in_think;
        closed = next_closed;
        open_end_offset = next_open_end;
        observed_think_toks = next_think_cnt;
        observed_total_toks = next_total_cnt;
        kept_toks.push_back(tid);

        if (downstream_cb) {
            if (!downstream_cb(tid, piece)) {
                downstream_aborted = true;
                return false;
            }
        }
        return true;
    });

    if (!guard_intervened) {
        if (gen1.stats.thinking_tokens == 0 && observed_think_toks > 0) {
            gen1.stats.thinking_tokens = observed_think_toks;
        }
        return gen1;
    }

    if (sp.live_control) {
        sp.live_control->in_think.store(false, std::memory_order_release);
        sp.live_control->think_closed.store(true, std::memory_order_release);
    }

    // Fallback continuation path for custom/mock InferenceEngine subclasses
    if (!downstream_aborted && downstream_cb) {
        uint32_t w_tid = wrap_toks.empty() ? 0u : wrap_toks.back();
        if (!downstream_cb(w_tid, wrap_str)) {
            downstream_aborted = true;
        }
    }

    std::string prefix_text = accumulated + wrap_str;
    std::vector<uint32_t> cont_prompt = prompt_ids;
    cont_prompt.insert(cont_prompt.end(), kept_toks.begin(), kept_toks.end());
    cont_prompt.insert(cont_prompt.end(), wrap_toks.begin(), wrap_toks.end());

    size_t used = kept_toks.size() + wrap_toks.size();
    GenerationResult combined = std::move(gen1);
    size_t combined_decode_toks = combined.stats.effective_decode_tokens();
    combined.text = prefix_text;
    combined.token_ids = std::move(kept_toks);
    combined.token_ids.insert(combined.token_ids.end(), wrap_toks.begin(), wrap_toks.end());
    combined.stats.thinking_tokens = observed_think_toks;
    combined.stats.thinking_budget_forced_close = true;

    if (!downstream_aborted && used < eff_max_tokens &&
        cont_prompt.size() < engine.metadata().max_context_tokens) {
        SamplingParams sp2 = sp;
        sp2.max_tokens = static_cast<uint32_t>(eff_max_tokens - used);
        sp2.reasoning_budget_tokens = -1;
        sp2.enable_answer_room = false;
        sp2.answer_room_tokens = 0;
        sp2.prompt_opens_think = false;

        GenerationResult gen2 = engine.generate(cont_prompt, sp2, downstream_cb);
        combined.text += gen2.text;
        combined.token_ids.insert(combined.token_ids.end(), gen2.token_ids.begin(), gen2.token_ids.end());
        combined.finish_reason = gen2.finish_reason;
        combined.stats.decode_ms += gen2.stats.decode_ms;
        combined_decode_toks += gen2.stats.effective_decode_tokens();
        if (gen2.stats.hit_context_limit || (gen2.finish_reason == "length" && eff_max_tokens < sp.max_tokens)) {
            combined.stats.hit_context_limit = true;
        }
    } else if (used >= eff_max_tokens) {
        combined.finish_reason = "length";
        if (eff_max_tokens < sp.max_tokens) {
            combined.stats.hit_context_limit = true;
        }
    }
    combined.stats.completion_tokens = combined.token_ids.size();
    combined.stats.decode_tokens = combined_decode_toks;
    combined.stats.has_decode_tokens = true;
    return combined;
}

namespace {

void prepare_prompt_for_thinking(std::string& prompt_str,
                                 SamplingParams& sp,
                                 const InferenceEngine* engine);

// ---------------------------------------------------------------------------
// F3: streaming observer that starts SWAN path prefetches and PASTE read-only tool executions
// while the model is still generating.
// ---------------------------------------------------------------------------
class SpeculativeToolTap {
public:
    explicit SpeculativeToolTap(ToolRuntime* rt) : rt_(rt) {}

    void begin(bool prompt_opens_think) {
        text_.clear();
        proc_pos_ = word_pos_ = scan_pos_ = 0;
        in_think_ = prompt_opens_think;
        opens_think_ = prompt_opens_think;
        swan_seen_.clear();
        capped_ = false;
        has_result_ = false;
    }

    void feed(std::string_view piece) {
        if (!rt_ || piece.empty() || capped_) return;
        text_.append(piece);
        if (text_.size() > (1u << 20)) {
            capped_ = true;
            return;
        }
        advance();
    }

    void record_result(const std::string& text) {
        result_text_ = text;
        has_result_ = true;
    }
    bool has_result() const { return has_result_; }
    const std::string& result_text() const { return result_text_; }
    bool opens_think() const { return opens_think_; }

private:
    static size_t find_any(const std::string& s, size_t from,
                           std::initializer_list<std::string_view> pats, size_t& len) {
        size_t best = std::string::npos;
        for (std::string_view p : pats) {
            const size_t q = s.find(p, from);
            if (q != std::string::npos && (best == std::string::npos || q < best)) {
                best = q;
                len = p.size();
            }
        }
        return best;
    }

    static bool is_delim(char c) {
        if (std::isspace(static_cast<unsigned char>(c))) return true;
        switch (c) {
            case '"': case '\'': case '`': case '(': case ')': case '[': case ']': case '{': case '}':
            case '<': case '>': case ',': case ';': case '|': case '*': case ':':
                return true;
            default:
                return false;
        }
    }

    static bool looks_like_path(std::string& tok) {
        while (!tok.empty() && (tok.back() == '.' || tok.back() == '!' || tok.back() == '?')) tok.pop_back();
        if (tok.size() < 3 || tok.size() > 160) return false;
        if (tok.find("://") != std::string::npos || tok.find("..") != std::string::npos) return false;
        if (tok[0] == '-' || tok.rfind("//", 0) == 0) return false;
        bool alnum = false;
        for (char c : tok) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (std::isalnum(u)) alnum = true;
            else if (c != '.' && c != '_' && c != '/' && c != '-' && c != '+' && c != '@') return false;
        }
        if (!alnum) return false;
        if (tok.find('/') != std::string::npos) return true;
        static const char* const kExts[] = {".cpp", ".hpp", ".h", ".c", ".cc", ".py", ".rs", ".go", ".ts", ".tsx",
                                            ".js", ".json", ".md", ".txt", ".toml", ".yaml", ".yml", ".cmake", ".sh"};
        for (const char* e : kExts) {
            const size_t n = std::strlen(e);
            if (tok.size() > n && tok.compare(tok.size() - n, n, e) == 0) return true;
        }
        return false;
    }

    void consider_path(std::string tok) {
        if (swan_seen_.size() >= 8) return;
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        if (!looks_like_path(tok)) return;
        if (!swan_seen_.insert(tok).second) return;
        rt_->speculate_swan_path(tok);
    }

    void scan_think_words(size_t limit, bool final_flush) {
        size_t start = word_pos_;
        for (size_t i = word_pos_; i < limit; ++i) {
            if (is_delim(text_[i])) {
                if (i > start) consider_path(text_.substr(start, i - start));
                start = i + 1;
            }
        }
        if (final_flush && limit > start) {
            consider_path(text_.substr(start, limit - start));
            start = limit;
        }
        word_pos_ = start;
    }

    static size_t dsml_find(std::string_view sv, size_t from, bool close, std::string_view word, size_t* after) {
        const std::string_view base = close ? std::string_view("</｜DSML｜") : std::string_view("<｜DSML｜");
        size_t pos = from;
        while (pos < sv.size()) {
            const size_t p = sv.find(base, pos);
            if (p == std::string_view::npos) return std::string_view::npos;
            size_t q = p + base.size();
            while (q < sv.size() && sv[q] == ' ') ++q;
            if (q + word.size() < sv.size() && sv.compare(q, word.size(), word) == 0) {
                const size_t a = q + word.size();
                const char c = sv[a];
                if (close ? (c == '>') : (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '>')) {
                    if (after) *after = close ? a + 1 : a;
                    return p;
                }
            }
            pos = p + base.size();
        }
        return std::string_view::npos;
    }

    // Early path detection inside a (possibly still open) tool call.
    void scan_partial_paths(std::string_view region) {
        for (std::string_view key : {std::string_view("\"path\""), std::string_view("\"file_path\""),
                                     std::string_view("\"filepath\"")}) {
            size_t p = 0;
            while ((p = region.find(key, p)) != std::string_view::npos) {
                size_t q = p + key.size();
                while (q < region.size() && std::isspace(static_cast<unsigned char>(region[q]))) ++q;
                if (q < region.size() && region[q] == ':') {
                    ++q;
                    while (q < region.size() && std::isspace(static_cast<unsigned char>(region[q]))) ++q;
                    if (q < region.size() && region[q] == '"') {
                        const size_t e = region.find('"', q + 1);
                        if (e != std::string_view::npos) {
                            std::string_view v = region.substr(q + 1, e - q - 1);
                            if (v.find('\\') == std::string_view::npos) consider_path(std::string(v));
                        }
                    }
                }
                p += key.size();
            }
        }
        for (std::string_view key : {std::string_view("<parameter=path>"), std::string_view("<parameter=file_path>"),
                                     std::string_view("<parameter=filepath>")}) {
            size_t p = 0;
            while ((p = region.find(key, p)) != std::string_view::npos) {
                const size_t vs = p + key.size();
                const size_t e = region.find("</parameter>", vs);
                if (e != std::string_view::npos) consider_path(std::string(region.substr(vs, e - vs)));
                p = vs;
            }
        }
        for (std::string_view key : {std::string_view("name=\"path\""), std::string_view("name=\"file_path\""),
                                     std::string_view("name=\"filepath\"")}) {
            size_t p = 0;
            while ((p = region.find(key, p)) != std::string_view::npos) {
                const size_t gt = region.find('>', p + key.size());
                if (gt == std::string_view::npos) break;
                const size_t e = region.find("</", gt + 1);
                if (e != std::string_view::npos) consider_path(std::string(region.substr(gt + 1, e - gt - 1)));
                p = gt + 1;
            }
        }
    }

    void process_payload(std::string_view payload) {
        std::vector<ParsedToolCallItem> items;
        if (!parse_tool_calls_payload(payload, items)) return;
        for (auto& item : items) {
            if (!rt_->is_speculatable_readonly_tool(item.name)) continue;
            JsonValue args;
            try {
                args = JsonValue::parse(item.arguments_json.empty() ? std::string("{}") : item.arguments_json);
            } catch (...) {
                continue;
            }
            rt_->speculate_readonly_tool(item.name, args);
        }
    }

    void scan_tools(size_t limit) {
        const std::string_view region(text_.data(), limit);
        while (scan_pos_ < limit) {
            struct Cand {
                size_t pos;
                int kind;
            };
            Cand best{std::string_view::npos, 0};
            auto consider = [&](size_t p, int kind) {
                if (p != std::string_view::npos && (best.pos == std::string_view::npos || p < best.pos)) best = {p, kind};
            };
            consider(region.find("<tool_call>", scan_pos_), 1);
            consider(region.find("<function=", scan_pos_), 2);
            size_t ds_after = 0;
            consider(dsml_find(region, scan_pos_, false, "invoke", &ds_after), 3);
            consider(region.find("[TOOL_CALLS]", scan_pos_), 4);
            if (best.pos == std::string_view::npos) return;

            size_t end = std::string_view::npos;
            size_t inner_start = best.pos;
            size_t inner_end = std::string_view::npos;
            switch (best.kind) {
                case 1: {
                    const size_t e = region.find("</tool_call>", best.pos + 11);
                    if (e != std::string_view::npos) {
                        end = e + 12;
                        inner_start = best.pos + 11;
                        inner_end = e;
                    }
                    break;
                }
                case 2: {
                    const size_t e = region.find("</function>", best.pos + 10);
                    if (e != std::string_view::npos) end = e + 11;
                    break;
                }
                case 3: {
                    size_t after_close = 0;
                    size_t after_open = 0;
                    dsml_find(region, best.pos, false, "invoke", &after_open);
                    if (dsml_find(region, after_open, true, "invoke", &after_close) != std::string_view::npos) {
                        end = after_close;
                    }
                    break;
                }
                default: {
                    const size_t args = region.find("[ARGS]", best.pos + 12);
                    if (args == std::string_view::npos) break;
                    const size_t brace = region.find('{', args + 6);
                    if (brace == std::string_view::npos) break;
                    int depth = 0;
                    bool in_str = false;
                    bool esc = false;
                    for (size_t i = brace; i < region.size(); ++i) {
                        const char c = region[i];
                        if (in_str) {
                            if (esc) esc = false;
                            else if (c == '\\') esc = true;
                            else if (c == '"') in_str = false;
                        } else if (c == '"') {
                            in_str = true;
                        } else if (c == '{') {
                            ++depth;
                        } else if (c == '}' && --depth == 0) {
                            end = i + 1;
                            break;
                        }
                    }
                    break;
                }
            }
            if (end == std::string_view::npos) {
                scan_partial_paths(region.substr(best.pos));
                return;
            }
            const std::string_view span = region.substr(best.pos, end - best.pos);
            const std::string_view payload =
                (inner_end != std::string_view::npos) ? region.substr(inner_start, inner_end - inner_start) : span;
            scan_partial_paths(span);
            process_payload(payload);
            scan_pos_ = end;
        }
    }

    void advance() {
        for (int guard = 0; guard < 64; ++guard) {
            size_t len = 0;
            if (in_think_) {
                const size_t close = find_any(text_, proc_pos_, {"</think>", "[/THINK]"}, len);
                const size_t limit = (close == std::string::npos) ? text_.size() : close;
                scan_think_words(limit, close != std::string::npos);
                if (close == std::string::npos) return;
                proc_pos_ = close + len;
                word_pos_ = scan_pos_ = proc_pos_;
                in_think_ = false;
            } else {
                const size_t open = find_any(text_, proc_pos_, {"<think>", "[THINK]"}, len);
                const size_t limit = (open == std::string::npos) ? text_.size() : open;
                scan_tools(limit);
                if (open == std::string::npos) return;
                proc_pos_ = open + len;
                word_pos_ = scan_pos_ = proc_pos_;
                in_think_ = true;
            }
        }
    }

    ToolRuntime* rt_ = nullptr;
    std::string text_;
    size_t proc_pos_ = 0;
    size_t word_pos_ = 0;
    size_t scan_pos_ = 0;
    bool in_think_ = false;
    bool opens_think_ = false;
    bool capped_ = false;
    bool has_result_ = false;
    std::string result_text_;
    std::set<std::string> swan_seen_;
};

thread_local SpeculativeToolTap* t_spec_tap = nullptr;

// Binds a SpeculativeToolTap to the current request thread. On scope exit, if the generation
// finished normally, `on_complete` may schedule the next-turn KV pre-prefill.
class ScopedSpecTap {
public:
    ScopedSpecTap(ToolRuntime* rt, bool enabled) : prev_(t_spec_tap) {
        if (rt != nullptr && enabled) {
            tap_ = std::make_unique<SpeculativeToolTap>(rt);
            t_spec_tap = tap_.get();
        }
    }
    ~ScopedSpecTap() {
        t_spec_tap = prev_;
        if (tap_ && on_complete && tap_->has_result()) {
            try {
                on_complete(tap_->result_text(), tap_->opens_think());
            } catch (...) {
            }
        }
    }
    ScopedSpecTap(const ScopedSpecTap&) = delete;
    ScopedSpecTap& operator=(const ScopedSpecTap&) = delete;
    bool active() const { return tap_ != nullptr; }

    std::function<void(const std::string&, bool)> on_complete;

private:
    SpeculativeToolTap* prev_ = nullptr;
    std::unique_ptr<SpeculativeToolTap> tap_;
};

bool request_enables_spec_tools(const JsonValue& body_json, const ServerConfig& cfg) {
    bool en = cfg.enable_speculative_tools;
    for (const char* k : {"x_speculative_tools", "speculative_tools"}) {
        if (body_json.at_or_null(k).is_bool()) en = body_json.at_or_null(k).as_bool(en);
    }
    return en;
}

ServerConfig normalize_server_config(ServerConfig cfg) {
    if (cfg.enable_local_tools && cfg.tools_workdir.empty()) {
        std::error_code ec;
        cfg.tools_workdir = std::filesystem::current_path(ec).string();
    }
    return cfg;
}

std::vector<std::string> split_cmdline_simple(const std::string& cmd) {
    std::vector<std::string> out;
    std::string cur;
    bool in_sq = false, in_dq = false, esc = false;
    for (char c : cmd) {
        if (esc) { cur.push_back(c); esc = false; continue; }
        if (c == '\\' && !in_sq) { esc = true; continue; }
        if (c == '\'' && !in_dq) { in_sq = !in_sq; continue; }
        if (c == '"' && !in_sq) { in_dq = !in_dq; continue; }
        if (std::isspace(static_cast<unsigned char>(c)) && !in_sq && !in_dq) {
            if (!cur.empty()) { out.push_back(std::move(cur)); cur.clear(); }
            continue;
        }
        cur.push_back(c);
    }
    if (!cur.empty()) out.push_back(std::move(cur));
    return out;
}

CodeVerifierOptions parse_code_verifier_options(const JsonValue& body_json, const ServerConfig& cfg) {
    CodeVerifierOptions opts;
    opts.enabled = cfg.enable_code_verifier;
    opts.workdir = cfg.tools_workdir;
    opts.max_rewinds = cfg.max_code_rewinds;
    opts.timeout_ms = std::clamp<uint32_t>(cfg.tool_timeout_ms, 500u, 15000u);
    if (!cfg.code_verifier_cmd.empty()) opts.custom_verifier_argv = split_cmdline_simple(cfg.code_verifier_cmd);
    if (!cfg.lsp_cmd.empty()) opts.lsp_argv = split_cmdline_simple(cfg.lsp_cmd);

    const JsonValue& vc = body_json.contains("verify_code")
                              ? body_json.at_or_null("verify_code")
                              : body_json.at_or_null("x_verify_code");
    if (vc.is_bool()) {
        opts.enabled = vc.as_bool(opts.enabled);
    } else if (vc.is_object()) {
        if (vc.contains("enabled")) opts.enabled = vc.at_or_null("enabled").as_bool(true);
        else opts.enabled = true;
        if (vc.at_or_null("language").is_string()) opts.language = vc.at_or_null("language").as_string();
        if (vc.at_or_null("workdir").is_string()) opts.workdir = vc.at_or_null("workdir").as_string();
        if (vc.contains("max_rewinds")) {
            opts.max_rewinds = static_cast<uint32_t>(std::clamp<int64_t>(vc.at_or_null("max_rewinds").as_int(3), 0, 10));
        }
        if (vc.contains("timeout_ms")) {
            opts.timeout_ms = static_cast<uint32_t>(std::clamp<int64_t>(vc.at_or_null("timeout_ms").as_int(4000), 200, 15000));
        }
        if (vc.at_or_null("verifier_cmd").is_string()) {
            opts.custom_verifier_argv = split_cmdline_simple(vc.at_or_null("verifier_cmd").as_string());
        } else if (vc.at_or_null("verifier_cmd").is_array()) {
            opts.custom_verifier_argv.clear();
            for (const auto& a : vc.at_or_null("verifier_cmd").as_array()) {
                if (a.is_string()) opts.custom_verifier_argv.push_back(a.as_string());
            }
        }
        if (vc.at_or_null("lsp_cmd").is_string()) {
            opts.lsp_argv = split_cmdline_simple(vc.at_or_null("lsp_cmd").as_string());
        } else if (vc.at_or_null("lsp_cmd").is_array()) {
            opts.lsp_argv.clear();
            for (const auto& a : vc.at_or_null("lsp_cmd").as_array()) {
                if (a.is_string()) opts.lsp_argv.push_back(a.as_string());
            }
        }
        if (vc.contains("verify_in_think")) opts.verify_in_think = vc.at_or_null("verify_in_think").as_bool(false);
    }
    return opts;
}

thread_local CodeVerifierOptions* t_code_verifier_opts = nullptr;

struct ScopedCodeVerifier {
    CodeVerifierOptions* prev = nullptr;
    CodeVerifierOptions opts;
    explicit ScopedCodeVerifier(CodeVerifierOptions o) : prev(t_code_verifier_opts), opts(std::move(o)) {
        if (opts.enabled) t_code_verifier_opts = &opts;
    }
    ~ScopedCodeVerifier() { t_code_verifier_opts = prev; }
    ScopedCodeVerifier(const ScopedCodeVerifier&) = delete;
    ScopedCodeVerifier& operator=(const ScopedCodeVerifier&) = delete;
};

GenerationResult run_engine_watched(
    const InferenceEngine& engine,
    const std::vector<uint32_t>& prompt_ids,
    SamplingParams& sp,
    Socket in_fd,
    Socket out_fd,
    bool* cancelled_out = nullptr,
    std::mutex* out_mtx = nullptr,
    std::atomic<bool>* first_token_seen = nullptr,
    bool sse_keepalive = false,
    const std::function<bool(uint32_t, std::string_view)>& downstream_cb = nullptr) {
    if (!sp.cancel_flag) {
        sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }
    std::unique_ptr<IncrementalCodeStreamVerifier> cv_ptr;
    std::string verified_out;
    if (t_code_verifier_opts && t_code_verifier_opts->enabled) {
        if (!sp.rewind_control) {
            sp.rewind_control = std::make_shared<InTurnRewindController>();
            sp.rewind_control->max_rewinds = t_code_verifier_opts->max_rewinds;
        }
        auto cv_downstream = [&verified_out, &downstream_cb](uint32_t id, std::string_view piece) -> bool {
            verified_out.append(piece);
            return downstream_cb ? downstream_cb(id, piece) : true;
        };
        CodeVerifierOptions cv_opts = *t_code_verifier_opts;
        cv_opts.prompt_opens_think = sp.prompt_opens_think;
        cv_ptr = std::make_unique<IncrementalCodeStreamVerifier>(
            std::move(cv_opts), sp.rewind_control, cv_downstream);
    }
    SpeculativeToolTap* tap = t_spec_tap;
    std::function<bool(uint32_t, std::string_view)> tapped_cb;
    if (tap || cv_ptr) {
        if (tap) tap->begin(sp.prompt_opens_think);
        tapped_cb = [tap, cv = cv_ptr.get(), &downstream_cb](uint32_t id, std::string_view piece) {
            if (tap) tap->feed(piece);
            if (cv) return cv->on_token(id, piece);
            return downstream_cb ? downstream_cb(id, piece) : true;
        };
    }
    const std::function<bool(uint32_t, std::string_view)>& eff_cb = (tap || cv_ptr) ? tapped_cb : downstream_cb;
    ClientDisconnectWatcher watcher(in_fd, out_fd, sp.cancel_flag, out_mtx, first_token_seen, sse_keepalive);
    try {
        GenerationResult gen = run_engine_with_budget_guard(engine, prompt_ids, sp, eff_cb);
        watcher.stop();
        if (cv_ptr) {
            (void)cv_ptr->finish();
            gen.stats.code_checks_run = cv_ptr->checks_run();
            gen.stats.code_verified = cv_ptr->all_verified();
            if (cv_ptr->rewinds_requested() > 0 || cv_ptr->saw_code_region()) {
                gen.text = std::move(verified_out);
            }
        }
        if (cancelled_out && sp.cancel_flag->load(std::memory_order_acquire)) {
            *cancelled_out = true;
        } else if (tap) {
            tap->record_result(gen.text);
        }
        return gen;
    } catch (const std::exception&) {
        watcher.stop();
        if (cancelled_out && sp.cancel_flag->load(std::memory_order_acquire)) {
            *cancelled_out = true;
            return GenerationResult{};
        }
        throw;
    }
}

GenerationResult run_chat_engine_watched(
    const InferenceEngine& engine,
    const std::vector<ChatMessage>& messages,
    const JsonArray& tools,
    SamplingParams& sp,
    Socket in_fd,
    Socket out_fd,
    bool* cancelled_out = nullptr,
    std::mutex* out_mtx = nullptr,
    std::atomic<bool>* first_token_seen = nullptr,
    bool sse_keepalive = false,
    const std::function<bool(uint32_t, std::string_view)>& downstream_cb = nullptr) {
    if (!sp.cancel_flag) {
        sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
    }
    std::unique_ptr<IncrementalCodeStreamVerifier> cv_ptr;
    std::string verified_out;
    if (t_code_verifier_opts && t_code_verifier_opts->enabled) {
        if (!sp.rewind_control) {
            sp.rewind_control = std::make_shared<InTurnRewindController>();
            sp.rewind_control->max_rewinds = t_code_verifier_opts->max_rewinds;
        }
        auto cv_downstream = [&verified_out, &downstream_cb](uint32_t id, std::string_view piece) -> bool {
            verified_out.append(piece);
            return downstream_cb ? downstream_cb(id, piece) : true;
        };
        CodeVerifierOptions cv_opts = *t_code_verifier_opts;
        cv_opts.prompt_opens_think = sp.prompt_opens_think;
        cv_ptr = std::make_unique<IncrementalCodeStreamVerifier>(
            std::move(cv_opts), sp.rewind_control, cv_downstream);
    }
    SpeculativeToolTap* tap = t_spec_tap;
    std::function<bool(uint32_t, std::string_view)> tapped_cb;
    if (tap || cv_ptr) {
        if (tap) tap->begin(sp.prompt_opens_think);
        tapped_cb = [tap, cv = cv_ptr.get(), &downstream_cb](uint32_t id, std::string_view piece) {
            if (tap) tap->feed(piece);
            if (cv) return cv->on_token(id, piece);
            return downstream_cb ? downstream_cb(id, piece) : true;
        };
    }
    const std::function<bool(uint32_t, std::string_view)>& eff_cb = (tap || cv_ptr) ? tapped_cb : downstream_cb;
    ClientDisconnectWatcher watcher(in_fd, out_fd, sp.cancel_flag, out_mtx, first_token_seen, sse_keepalive);
    try {
        GenerationResult gen = engine.generate_chat(messages, tools, sp, eff_cb);
        watcher.stop();
        if (cv_ptr) {
            (void)cv_ptr->finish();
            gen.stats.code_checks_run = cv_ptr->checks_run();
            gen.stats.code_verified = cv_ptr->all_verified();
            if (cv_ptr->rewinds_requested() > 0 || cv_ptr->saw_code_region()) {
                gen.text = std::move(verified_out);
            }
        }
        if (cancelled_out && sp.cancel_flag->load(std::memory_order_acquire)) {
            *cancelled_out = true;
        } else if (tap) {
            tap->record_result(gen.text);
        }
        return gen;
    } catch (const std::exception&) {
        watcher.stop();
        if (cancelled_out && sp.cancel_flag->load(std::memory_order_acquire)) {
            *cancelled_out = true;
            return GenerationResult{};
        }
        throw;
    }
}

void parse_anthropic_request_payload(const JsonValue& body_json,
                                     std::vector<ChatMessage>& messages_out,
                                     JsonArray& tools_out) {
    messages_out.clear();
    tools_out = normalize_tools_array(body_json.at_or_null("tools"));

    // 1. Top-level `system` (string or array of content blocks)
    const JsonValue& sys_val = body_json.at_or_null("system");
    std::string sys_text = extract_message_text(sys_val);
    if (!sys_text.empty()) {
        messages_out.push_back({"system", std::move(sys_text), "", {}});
    }

    // 2. `messages` array (`user` and `assistant` turns with rich blocks)
    const JsonValue& msgs_val = body_json.at_or_null("messages");
    if (!msgs_val.is_array() || msgs_val.as_array().empty()) {
        throw std::runtime_error("'messages' must be a non-empty array");
    }

    for (const auto& item : msgs_val.as_array()) {
        if (!item.is_object()) continue;
        std::string role = item.at_or_null("role").as_string_or("user");
        const JsonValue& content = item.at_or_null("content");

        if (content.is_string()) {
            messages_out.push_back({role, content.as_string(), "", {}});
            continue;
        }
        if (!content.is_array()) {
            messages_out.push_back({role, "", "", {}});
            continue;
        }

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            std::string thinking_acc;
            std::string text_acc;

            for (const auto& blk : content.as_array()) {
                if (!blk.is_object()) continue;
                std::string btype = blk.at_or_null("type").as_string();
                if (btype == "thinking") {
                    std::string th = blk.at_or_null("thinking").as_string();
                    if (!th.empty()) {
                        thinking_acc += th;
                    }
                } else if (btype == "text") {
                    text_acc += blk.at_or_null("text").as_string();
                } else if (btype == "tool_use") {
                    JsonObject fn;
                    fn["name"] = blk.at_or_null("name").as_string();
                    const JsonValue& inp = blk.at_or_null("input");
                    fn["arguments"] = inp.is_string() ? inp.as_string() : (inp.is_object() ? inp.dump() : "{}");

                    JsonObject tc;
                    tc["id"] = blk.at_or_null("id").as_string_or("toolu_0");
                    tc["type"] = "function";
                    tc["function"] = std::move(fn);
                    cm.tool_calls.emplace_back(std::move(tc));
                }
            }
            if (!thinking_acc.empty()) {
                cm.content = "<think>" + thinking_acc + "</think>\n" + text_acc;
            } else {
                cm.content = std::move(text_acc);
            }
            messages_out.push_back(std::move(cm));
        } else {
            // `user` turn: interleave text blocks and `tool_result` blocks cleanly
            std::string pending_user_text;
            bool emitted_any_for_turn = false;

            auto flush_user_text = [&]() {
                if (!pending_user_text.empty()) {
                    messages_out.push_back({"user", std::move(pending_user_text), "", {}});
                    pending_user_text.clear();
                    emitted_any_for_turn = true;
                }
            };

            for (const auto& blk : content.as_array()) {
                if (blk.is_string()) {
                    pending_user_text += blk.as_string();
                    continue;
                }
                if (!blk.is_object()) continue;
                std::string btype = blk.at_or_null("type").as_string();
                if (btype == "text") {
                    pending_user_text += blk.at_or_null("text").as_string();
                } else if (btype == "image") {
                    const JsonValue& src = blk.at_or_null("source");
                    if (src.is_object() && src.at_or_null("type").as_string() == "base64") {
                        MediaAttachment ma;
                        ma.mime_type = src.at_or_null("media_type").as_string_or("image/png");
                        if (base64_decode(src.at_or_null("data").as_string(), ma.bytes) && !ma.bytes.empty()) {
                            flush_user_text();
                            ChatMessage img_cm;
                            img_cm.role = "user";
                            img_cm.content = "<__media__>";
                            img_cm.media.push_back(std::move(ma));
                            messages_out.push_back(std::move(img_cm));
                            emitted_any_for_turn = true;
                        }
                    }
                } else if (btype == "tool_result") {
                    flush_user_text();
                    std::string tool_use_id = blk.at_or_null("tool_use_id").as_string();
                    const JsonValue& tr_content = blk.at_or_null("content");
                    std::vector<MediaAttachment> tr_media;
                    std::string tr_text = tr_content.is_null() ? "" : extract_message_text_and_media(tr_content, &tr_media);
                    if (tr_text.empty() && tr_content.is_object()) {
                        tr_text = tr_content.dump();
                    }
                    ChatMessage tr_cm;
                    tr_cm.role = "tool";
                    tr_cm.content = std::move(tr_text);
                    tr_cm.tool_call_id = std::move(tool_use_id);
                    tr_cm.media = std::move(tr_media);
                    messages_out.push_back(std::move(tr_cm));
                    emitted_any_for_turn = true;
                }
            }
            flush_user_text();
            if (!emitted_any_for_turn) {
                messages_out.push_back({"user", "", "", {}});
            }
        }
    }
}

void parse_openai_responses_payload(const JsonValue& body_json,
                                    std::vector<ChatMessage>& messages_out,
                                    JsonArray& tools_out) {
    messages_out.clear();
    tools_out = normalize_tools_array(body_json.at_or_null("tools"));

    if (body_json.at_or_null("instructions").is_string()) {
        std::string inst = body_json.at_or_null("instructions").as_string();
        if (!inst.empty()) {
            messages_out.push_back({"system", std::move(inst), "", {}});
        }
    }

    const JsonValue& input_val = body_json.at_or_null("input");
    if (input_val.is_string()) {
        messages_out.push_back({"user", input_val.as_string(), "", {}});
    } else if (input_val.is_array()) {
        for (const auto& item : input_val.as_array()) {
            if (item.is_string()) {
                messages_out.push_back({"user", item.as_string(), "", {}});
                continue;
            }
            if (!item.is_object()) continue;
            std::string itype = item.at_or_null("type").as_string();

            if (itype == "function_call") {
                JsonObject fn;
                fn["name"] = item.at_or_null("name").as_string();
                const JsonValue& args = item.at_or_null("arguments");
                fn["arguments"] = args.is_string() ? args.as_string() : (args.is_object() ? args.dump() : "{}");

                JsonObject tc;
                tc["id"] = item.at_or_null("call_id").as_string_or(item.at_or_null("id").as_string_or("call_0"));
                tc["type"] = "function";
                tc["function"] = std::move(fn);

                ChatMessage cm;
                cm.role = "assistant";
                cm.tool_calls.emplace_back(std::move(tc));
                messages_out.push_back(std::move(cm));
            } else if (itype == "computer_call") {
                JsonObject fn;
                fn["name"] = "computer";
                const JsonValue& act = item.at_or_null("action");
                fn["arguments"] = act.is_string() ? act.as_string() : (act.is_object() ? act.dump() : "{}");

                JsonObject tc;
                tc["id"] = item.at_or_null("call_id").as_string_or(item.at_or_null("id").as_string_or("call_0"));
                tc["type"] = "function";
                tc["function"] = std::move(fn);

                ChatMessage cm;
                cm.role = "assistant";
                cm.tool_calls.emplace_back(std::move(tc));
                messages_out.push_back(std::move(cm));
            } else if (itype == "function_call_output" || itype == "computer_call_output") {
                std::string call_id = item.at_or_null("call_id").as_string();
                const JsonValue& out_v = item.at_or_null("output");
                std::vector<MediaAttachment> out_media;
                std::string out_txt;
                if (out_v.is_string()) {
                    out_txt = out_v.as_string();
                } else if (out_v.is_array()) {
                    out_txt = extract_message_text_and_media(out_v, &out_media);
                } else if (out_v.is_object()) {
                    std::string otype = out_v.at_or_null("type").as_string();
                    if (otype == "input_image" || otype == "computer_screenshot" || otype == "image_url") {
                        std::string url = out_v.at_or_null("image_url").is_object()
                                              ? out_v.at_or_null("image_url").at_or_null("url").as_string()
                                              : out_v.at_or_null("image_url").as_string();
                        MediaAttachment ma;
                        if (parse_data_uri_media(url, ma)) {
                            out_media.push_back(std::move(ma));
                            out_txt = "<__media__>";
                        } else {
                            out_txt = out_v.dump();
                        }
                    } else {
                        out_txt = out_v.dump();
                    }
                } else {
                    out_txt = out_v.dump();
                }
                ChatMessage cm;
                cm.role = "tool";
                cm.content = std::move(out_txt);
                cm.tool_call_id = std::move(call_id);
                cm.media = std::move(out_media);
                messages_out.push_back(std::move(cm));
            } else if (itype == "message" || item.contains("role")) {
                std::string role = item.at_or_null("role").as_string_or("user");
                if (role == "developer") role = "system";
                std::vector<MediaAttachment> msg_media;
                std::string txt = extract_message_text_and_media(item.at_or_null("content"), &msg_media);
                ChatMessage cm;
                cm.role = std::move(role);
                cm.content = std::move(txt);
                cm.media = std::move(msg_media);
                messages_out.push_back(std::move(cm));
            } else if (itype == "input_image" || itype == "image_url") {
                std::string url = item.at_or_null("image_url").is_object()
                                      ? item.at_or_null("image_url").at_or_null("url").as_string()
                                      : item.at_or_null("image_url").as_string();
                MediaAttachment ma;
                if (parse_data_uri_media(url, ma)) {
                    ChatMessage cm;
                    cm.role = "user";
                    cm.content = "<__media__>";
                    cm.media.push_back(std::move(ma));
                    messages_out.push_back(std::move(cm));
                }
            } else if (itype == "input_text" || itype == "text") {
                messages_out.push_back({"user", item.at_or_null("text").as_string(), "", {}});
            }
        }
    } else if (body_json.at_or_null("messages").is_array()) {
        for (const auto& item : body_json.at_or_null("messages").as_array()) {
            if (!item.is_object()) continue;
            std::string role = item.at_or_null("role").as_string_or("user");
            if (role == "developer") role = "system";
            messages_out.push_back({role, extract_message_text(item.at_or_null("content")), "", {}});
        }
    }

    if (messages_out.empty()) {
        throw std::runtime_error("Responses API request requires non-empty 'input' or 'instructions'");
    }
}

size_t longest_suffix_prefix_len(std::string_view text, std::string_view target) {
    if (target.size() <= 1 || text.empty()) return 0;
    size_t max_check = std::min(text.size(), target.size() - 1);
    for (size_t k = max_check; k > 0; --k) {
        if (text.compare(text.size() - k, k, target.substr(0, k)) == 0) {
            return k;
        }
    }
    return 0;
}

enum class StreamSection { Normal, InThinkLeadingNl, InThink, InToolCall, InBareFn, InDsmlCalls };

inline constexpr std::pair<std::string_view, std::string_view> kStreamDsmlBlocks[] = {
    {"<｜DSML｜ calls>", "</｜DSML｜ calls>"},
    {"<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"},
    {"<｜DSML｜function_calls>", "</｜DSML｜function_calls>"},
};

inline std::pair<size_t, size_t> find_earliest_stream_dsml(std::string_view sv) {
    size_t best_pos = std::string_view::npos;
    size_t best_idx = std::string_view::npos;
    for (size_t i = 0; i < std::size(kStreamDsmlBlocks); ++i) {
        size_t p = sv.find(kStreamDsmlBlocks[i].first);
        if (p != std::string_view::npos && (best_pos == std::string_view::npos || p < best_pos)) {
            best_pos = p;
            best_idx = i;
        }
    }
    return {best_pos, best_idx};
}

template <typename EmitText, typename EmitThink, typename OnThinkEnd, typename EmitTool>
bool process_stream_sections(std::string& buf,
                             StreamSection& state,
                             bool has_tools,
                             bool flush_eof,
                             bool& just_exited_think,
                             EmitText&& emit_text,
                             EmitThink&& emit_think,
                             OnThinkEnd&& on_think_end,
                             EmitTool&& emit_tool) {
    auto emit_parsed_or_fallback = [&](std::string_view payload, std::string fallback_raw) -> bool {
        std::vector<ParsedToolCallItem> items;
        if (parse_tool_calls_payload(payload, items)) {
            for (auto& item : items) {
                if (!emit_tool(std::move(item.name), std::move(item.arguments_json))) return false;
            }
            return true;
        }
        return emit_text(std::move(fallback_raw));
    };

    if (flush_eof) {
        if (buf.empty()) return true;
        if (state == StreamSection::InThinkLeadingNl) {
            size_t i = 0;
            while (i < buf.size() && (buf[i] == '\n' || buf[i] == '\r')) ++i;
            if (i > 0) buf.erase(0, i);
            if (!buf.empty() && !emit_think(std::move(buf))) return false;
        } else if (state == StreamSection::InThink) {
            if (!emit_think(std::move(buf))) return false;
        } else if (state == StreamSection::InToolCall) {
            if (!emit_parsed_or_fallback(buf, "<tool_call>" + buf)) return false;
        } else if (state == StreamSection::InBareFn || state == StreamSection::InDsmlCalls) {
            if (!emit_parsed_or_fallback(buf, buf)) return false;
        } else {
            if (!emit_text(std::move(buf))) return false;
        }
        buf.clear();
        return true;
    }

    auto trim_dsml_leading_nl = [](std::string& s) {
        if (s.size() >= 2 && s.compare(s.size() - 2, 2, "\n\n") == 0) {
            s.erase(s.size() - 2);
        } else if (!s.empty() && s.back() == '\n') {
            s.pop_back();
        }
    };

    while (!buf.empty()) {
        if (state == StreamSection::Normal) {
            const ThinkTagMatch tm = find_earliest_think_open(buf);
            const ThinkTagMatch sm = find_earliest_marker(
                buf, kStripAssistantMarkers, std::size(kStripAssistantMarkers));
            size_t t_pos = tm.pos;
            size_t tc_pos = has_tools ? buf.find("<tool_call>") : std::string::npos;
            size_t fn_pos = has_tools ? buf.find("<function=") : std::string::npos;
            auto [ds_pos, ds_idx] = has_tools ? find_earliest_stream_dsml(buf)
                                              : std::pair<size_t, size_t>{std::string::npos, std::string::npos};

            size_t best_pos = std::string::npos;
            int kind = 0; // 1 = think, 2 = tool_call, 3 = bare function, 4 = DSML calls, 5 = strip marker
            if (t_pos != std::string::npos) {
                best_pos = t_pos;
                kind = 1;
            }
            if (sm.pos != std::string::npos && (best_pos == std::string::npos || sm.pos < best_pos)) {
                best_pos = sm.pos;
                kind = 5;
            }
            if (tc_pos != std::string::npos && (best_pos == std::string::npos || tc_pos < best_pos)) {
                best_pos = tc_pos;
                kind = 2;
            }
            if (fn_pos != std::string::npos && (best_pos == std::string::npos || fn_pos < best_pos)) {
                best_pos = fn_pos;
                kind = 3;
            }
            if (ds_pos != std::string::npos && (best_pos == std::string::npos || ds_pos < best_pos)) {
                best_pos = ds_pos;
                kind = 4;
            }

            if (kind == 1) {
                if (!emit_text(buf.substr(0, best_pos))) return false;
                buf.erase(0, best_pos + tm.len);
                state = StreamSection::InThinkLeadingNl;
            } else if (kind == 5) {
                if (!emit_text(buf.substr(0, best_pos))) return false;
                buf.erase(0, best_pos + sm.len);
                // Hold if a compound header like `<|start|>assistant` might be followed by
                // ` to=user<|message|>`, `<|channel|>final<|message|>`, or `<|channel|>analysis<|message|>`.
                if (sm.len == std::string_view("<|start|>assistant").size()) {
                    constexpr std::string_view kSuffixes[] = {
                        " to=user<|message|>",
                        "<|channel|>final<|message|>",
                        "<|channel|>analysis<|message|>",
                    };
                    bool could_match = false;
                    for (std::string_view suf : kSuffixes) {
                        if (buf.size() < suf.size() && suf.rfind(buf, 0) == 0) {
                            could_match = true;
                            break;
                        }
                    }
                    if (could_match) break;
                }
            } else if (kind == 2) {
                if (!emit_text(buf.substr(0, best_pos))) return false;
                buf.erase(0, best_pos + 11);
                state = StreamSection::InToolCall;
            } else if (kind == 3) {
                if (!emit_text(buf.substr(0, best_pos))) return false;
                buf.erase(0, best_pos);
                state = StreamSection::InBareFn;
            } else if (kind == 4) {
                std::string pre = buf.substr(0, best_pos);
                trim_dsml_leading_nl(pre);
                if (!pre.empty() && !emit_text(std::move(pre))) return false;
                buf.erase(0, best_pos);
                state = StreamSection::InDsmlCalls;
            } else {
                size_t hold = 0;
                for (const auto& pair : kThinkTagPairs) {
                    hold = std::max(hold, longest_suffix_prefix_len(buf, pair.open));
                }
                for (std::string_view m : kStripAssistantMarkers) {
                    hold = std::max(hold, longest_suffix_prefix_len(buf, m));
                }
                if (has_tools) {
                    hold = std::max(hold, longest_suffix_prefix_len(buf, "<tool_call>"));
                    hold = std::max(hold, longest_suffix_prefix_len(buf, "<function="));
                    for (const auto& delim : kStreamDsmlBlocks) {
                        hold = std::max(hold, longest_suffix_prefix_len(buf, delim.first));
                    }
                }
                size_t emit_len = buf.size() - hold;
                if (emit_len > 0) {
                    std::string safe = buf.substr(0, emit_len);
                    buf.erase(0, emit_len);
                    if (!emit_text(std::move(safe))) return false;
                }
                break;
            }
        } else if (state == StreamSection::InThinkLeadingNl) {
            size_t i = 0;
            while (i < buf.size() && (buf[i] == '\n' || buf[i] == '\r')) ++i;
            if (i > 0) buf.erase(0, i);
            if (buf.empty()) break;
            state = StreamSection::InThink;
            continue;
        } else if (state == StreamSection::InThink) {
            ThinkTagMatch cm = find_earliest_think_close(buf);
            const ThinkTagMatch imp = find_earliest_marker(
                buf, kMuseImplicitThinkCloseMarkers, std::size(kMuseImplicitThinkCloseMarkers));
            if (imp.pos != std::string::npos && (cm.pos == std::string::npos || imp.pos < cm.pos)) {
                cm = imp;
            }
            size_t end_pos = cm.pos;
            auto [ds_pos, ds_idx] = has_tools ? find_earliest_stream_dsml(buf)
                                              : std::pair<size_t, size_t>{std::string::npos, std::string::npos};
            if (ds_pos != std::string::npos && (end_pos == std::string::npos || ds_pos < end_pos)) {
                if (!emit_think(buf.substr(0, ds_pos))) return false;
                if (!on_think_end()) return false;
                buf.erase(0, ds_pos);
                just_exited_think = true;
                state = StreamSection::InDsmlCalls;
            } else if (end_pos != std::string::npos) {
                if (!emit_think(buf.substr(0, end_pos))) return false;
                if (!on_think_end()) return false;
                buf.erase(0, end_pos + cm.len);
                just_exited_think = true;
                state = StreamSection::Normal;
            } else {
                size_t hold = 0;
                for (const auto& pair : kThinkTagPairs) {
                    hold = std::max(hold, longest_suffix_prefix_len(buf, pair.close));
                }
                for (std::string_view m : kMuseImplicitThinkCloseMarkers) {
                    hold = std::max(hold, longest_suffix_prefix_len(buf, m));
                }
                if (has_tools) {
                    for (const auto& delim : kStreamDsmlBlocks) {
                        hold = std::max(hold, longest_suffix_prefix_len(buf, delim.first));
                    }
                }
                size_t emit_len = buf.size() - hold;
                if (emit_len > 0) {
                    std::string safe = buf.substr(0, emit_len);
                    buf.erase(0, emit_len);
                    if (!emit_think(std::move(safe))) return false;
                }
                break;
            }
        } else if (state == StreamSection::InToolCall) {
            size_t end_pos = buf.find("</tool_call>");
            if (end_pos == std::string::npos) break;

            std::string_view payload(buf.data(), end_pos);
            if (!emit_parsed_or_fallback(payload, "<tool_call>" + std::string(payload) + "</tool_call>")) {
                return false;
            }
            buf.erase(0, end_pos + 12);
            state = StreamSection::Normal;
        } else if (state == StreamSection::InBareFn) {
            size_t end_pos = buf.find("</function>");
            if (end_pos == std::string::npos) break;

            std::string_view payload(buf.data(), end_pos + 11);
            if (!emit_parsed_or_fallback(payload, std::string(payload))) {
                return false;
            }
            buf.erase(0, end_pos + 11);
            state = StreamSection::Normal;
        } else { // StreamSection::InDsmlCalls
            std::string_view close_tag;
            size_t open_len = 0;
            for (const auto& delim : kStreamDsmlBlocks) {
                if (buf.compare(0, delim.first.size(), delim.first) == 0) {
                    open_len = delim.first.size();
                    close_tag = delim.second;
                    break;
                }
            }
            if (close_tag.empty()) {
                state = StreamSection::Normal;
                continue;
            }
            size_t end_pos = buf.find(close_tag, open_len);
            if (end_pos == std::string::npos) break;

            size_t block_len = end_pos + close_tag.size();
            std::string_view payload(buf.data(), block_len);
            if (!emit_parsed_or_fallback(payload, std::string(payload))) {
                return false;
            }
            buf.erase(0, block_len);
            state = StreamSection::Normal;
        }
    }
    return true;
}

std::string query_param_value(std::string_view query, std::string_view key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string_view pair = (amp == std::string_view::npos)
                                    ? query.substr(pos)
                                    : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string_view::npos && pair.substr(0, eq) == key) {
            return std::string(pair.substr(eq + 1));
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
    return {};
}

bool proxy_http_to_loopback(Socket in_fd,
                            Socket out_fd,
                            const HttpRequest& req,
                            uint16_t tunnel_port,
                            const std::string& remote_api_key,
                            const std::atomic<bool>& stop_flag,
                            std::string_view cors_origin) {
    init_sockets();
    Socket tfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (tfd < 0) {
        send_openai_error(out_fd, 502, "Bad Gateway", "Failed to create loopback proxy socket",
                          "server_error", "remote_proxy_error", false, cors_origin);
        return false;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(tunnel_port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(tfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(tfd);
        send_openai_error(out_fd, 502, "Bad Gateway",
                          "Remote tunnel endpoint unreachable (127.0.0.1:" + std::to_string(tunnel_port) + ")",
                          "server_error", "remote_tunnel_unreachable", false, cors_origin);
        return false;
    }
#ifdef SO_NOSIGPIPE
    int one = 1;
    ::setsockopt(tfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    std::ostringstream out_req;
    out_req << req.method << " " << req.path;
    if (!req.query.empty()) out_req << "?" << req.query;
    out_req << " HTTP/1.1\r\n"
            << "Host: 127.0.0.1:" << tunnel_port << "\r\n"
            << "Connection: close\r\n";
    for (const auto& kv : req.headers) {
        std::string lk = to_lower(kv.first);
        if (lk == "host" || lk == "connection" || lk == "content-length" ||
            lk == "transfer-encoding" || lk == "keep-alive") {
            continue;
        }
        if ((lk == "authorization" || lk == "x-api-key") && !remote_api_key.empty()) {
            continue;
        }
        out_req << kv.first << ": " << kv.second << "\r\n";
    }
    if (!remote_api_key.empty()) {
        out_req << "Authorization: Bearer " << remote_api_key << "\r\n";
    }
    if (!req.body.empty() || req.method == "POST" || req.method == "PUT") {
        out_req << "Content-Length: " << req.body.size() << "\r\n";
    }
    out_req << "\r\n";
    const std::string hdr = out_req.str();
    if (!write_all(tfd, hdr) || (!req.body.empty() && !write_all(tfd, req.body))) {
        close_socket(tfd);
        send_openai_error(out_fd, 502, "Bad Gateway", "Failed to forward request to remote tunnel",
                          "server_error", "remote_proxy_write_error", false, cors_origin);
        return false;
    }

    char buf[16384];
    bool client_half_closed = false;
    while (!stop_flag.load(std::memory_order_acquire)) {
        pollfd pfds[2]{};
        pfds[0].fd = tfd;
        pfds[0].events = POLLIN;
        unsigned nfds = 1;
        if (in_fd >= 0 && !client_half_closed) {
            pfds[1].fd = in_fd;
            pfds[1].events = POLLIN;
            nfds = 2;
        }
        int pr = poll_sockets(pfds, nfds, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        if (nfds == 2 && (pfds[1].revents & (POLLERR | POLLNVAL))) {
            break;
        }
        if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP))) {
            char p = 0;
#ifdef _WIN32
            ssize_t r = socket_recv(in_fd, &p, 1, MSG_PEEK);
#else
            ssize_t r = socket_recv(in_fd, &p, 1, MSG_PEEK | MSG_DONTWAIT);
#endif
            if (r == 0) {
                client_half_closed = true;
            } else if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                break;
            }
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
            ssize_t n = socket_recv(tfd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            if (!write_all(out_fd, std::string_view(buf, static_cast<size_t>(n)))) {
                break;
            }
        }
    }
    close_socket(tfd);
    return true;
}

} // namespace

HttpServer::HttpServer(ModelRegistry& registry, ServerConfig cfg)
    : registry_(registry),
      cfg_(normalize_server_config(std::move(cfg))),
      active_models_dir_(cfg_.models_dir.empty() ? default_models_dir() : cfg_.models_dir),
      start_time_(std::chrono::steady_clock::now()),
      tool_runtime_(std::make_unique<ToolRuntime>(cfg_)),
      session_store_(std::make_unique<SessionStore>(cfg_.sessions_dir)),
      remote_mgr_(std::make_unique<RemoteManager>()) {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    SessionRunHooks run_hooks;
    run_hooks.on_foreground_gen_delta = [this](int delta) {
        if (delta > 0) active_foreground_generations_.fetch_add(static_cast<uint32_t>(delta), std::memory_order_acq_rel);
        else if (delta < 0) active_foreground_generations_.fetch_sub(static_cast<uint32_t>(-delta), std::memory_order_acq_rel);
    };
    run_hooks.register_stream = [this](const std::string& req_id,
                                       const std::string& model,
                                       const std::shared_ptr<std::atomic<bool>>& cancel_flag,
                                       const std::shared_ptr<LiveRequestControl>& live_control) {
        register_active_stream(req_id, model, cancel_flag, live_control);
    };
    run_hooks.unregister_stream = [this](const std::string& req_id) {
        unregister_active_stream(req_id);
    };
    run_hooks.record_telemetry = [this](std::string method,
                                        std::string path,
                                        std::string model,
                                        int http_status,
                                        const GenerationStats& stats,
                                        double total_ms,
                                        std::string finish_reason,
                                        std::string error_summary) {
        record_request_telemetry(std::move(method), std::move(path), std::move(model),
                                 http_status, stats, total_ms, std::move(finish_reason), std::move(error_summary));
    };
    session_run_mgr_ = std::make_unique<SessionRunManager>(
        registry_, *session_store_, tool_runtime_.get(), cfg_, std::move(run_hooks));
    if (cfg_.enable_skills) {
        skill_catalog_.load_from_directories(default_skill_search_dirs(cfg_.skills_dir, cfg_.tools_workdir));
    }
    init_wake_pipe();
    start_idle_daemon();
}

HttpServer::HttpServer(const PhotonEngine& engine, ServerConfig cfg)
    : owned_registry_(std::make_unique<ModelRegistry>()),
      registry_(*owned_registry_),
      cfg_(normalize_server_config(std::move(cfg))),
      active_models_dir_(cfg_.models_dir.empty() ? default_models_dir() : cfg_.models_dir),
      start_time_(std::chrono::steady_clock::now()),
      tool_runtime_(std::make_unique<ToolRuntime>(cfg_)),
      session_store_(std::make_unique<SessionStore>(cfg_.sessions_dir)),
      remote_mgr_(std::make_unique<RemoteManager>()) {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    SessionRunHooks run_hooks;
    run_hooks.on_foreground_gen_delta = [this](int delta) {
        if (delta > 0) active_foreground_generations_.fetch_add(static_cast<uint32_t>(delta), std::memory_order_acq_rel);
        else if (delta < 0) active_foreground_generations_.fetch_sub(static_cast<uint32_t>(-delta), std::memory_order_acq_rel);
    };
    run_hooks.register_stream = [this](const std::string& req_id,
                                       const std::string& model,
                                       const std::shared_ptr<std::atomic<bool>>& cancel_flag,
                                       const std::shared_ptr<LiveRequestControl>& live_control) {
        register_active_stream(req_id, model, cancel_flag, live_control);
    };
    run_hooks.unregister_stream = [this](const std::string& req_id) {
        unregister_active_stream(req_id);
    };
    run_hooks.record_telemetry = [this](std::string method,
                                        std::string path,
                                        std::string model,
                                        int http_status,
                                        const GenerationStats& stats,
                                        double total_ms,
                                        std::string finish_reason,
                                        std::string error_summary) {
        record_request_telemetry(std::move(method), std::move(path), std::move(model),
                                 http_status, stats, total_ms, std::move(finish_reason), std::move(error_summary));
    };
    session_run_mgr_ = std::make_unique<SessionRunManager>(
        registry_, *session_store_, tool_runtime_.get(), cfg_, std::move(run_hooks));
    if (cfg_.enable_skills) {
        skill_catalog_.load_from_directories(default_skill_search_dirs(cfg_.skills_dir, cfg_.tools_workdir));
    }
    init_wake_pipe();
    std::shared_ptr<InferenceEngine> non_owning(
        const_cast<PhotonEngine*>(&engine),
        [](InferenceEngine*) {});
    registry_.register_external_engine(std::move(non_owning));
    start_idle_daemon();
}

std::string HttpServer::get_active_models_dir() const {
    std::lock_guard<std::mutex> lk(models_dir_mutex_);
    if (!active_models_dir_.empty()) return active_models_dir_;
    return default_models_dir();
}

void HttpServer::set_active_models_dir(const std::string& dir) const {
    std::lock_guard<std::mutex> lk(models_dir_mutex_);
    active_models_dir_ = dir;
}

JsonValue HttpServer::build_setup_status_json() const {
    const std::string mdir = get_active_models_dir();
    const AppStorageConfig sc = load_app_storage_config();
    const auto hw = detect_hardware(mdir);
    const auto recs = recommend_models(hw);
    const auto local = discover_local_models(mdir);
    const auto reg_models = registry_.list_models();

    JsonObject hw_obj;
    hw_obj["os"] = hw.os_name;
    hw_obj["arch"] = hw.arch;
    hw_obj["cpu_brand"] = hw.cpu_brand;
    hw_obj["cpu_cores"] = static_cast<int64_t>(hw.cpu_cores);
    hw_obj["total_ram_bytes"] = static_cast<int64_t>(hw.total_ram_bytes);
    hw_obj["available_ram_bytes"] = static_cast<int64_t>(hw.available_ram_bytes);
    hw_obj["has_metal"] = hw.has_metal;
    hw_obj["has_cuda"] = hw.has_cuda;
    hw_obj["has_hip"] = hw.has_hip;
    hw_obj["has_sycl"] = hw.has_sycl;
    hw_obj["has_vulkan"] = hw.has_vulkan;
    hw_obj["is_unified_memory"] = hw.is_unified_memory;
    hw_obj["gpu_name"] = hw.gpu_name;
    hw_obj["gpu_vram_bytes"] = static_cast<int64_t>(hw.gpu_vram_bytes);
    hw_obj["free_disk_bytes"] = static_cast<int64_t>(hw.free_disk_bytes);

    JsonArray vol_arr;
    for (const auto& v : list_storage_volumes(mdir)) {
        vol_arr.emplace_back(storage_volume_to_json(v));
    }

    std::vector<LocalModelInfo> combined_local = local;
    struct LocalEntryItem {
        std::string id;
        std::string name;
        std::string path;
        uint64_t size_bytes = 0;
        std::string format;
    };
    std::vector<LocalEntryItem> local_items;
    std::set<std::string> seen_canon_paths;
    std::set<std::string> seen_ids;
    for (const auto& m : combined_local) {
        std::string resolved_id;
        std::error_code ec;
        const auto m_canon = std::filesystem::weakly_canonical(m.path, ec);
        const std::string m_canon_str = (!ec && !m_canon.empty()) ? m_canon.string() : m.path;
        for (const auto& rm : reg_models) {
            std::error_code rec;
            const auto r_canon = std::filesystem::weakly_canonical(rm.path, rec);
            if (rm.path == m.path || (!ec && !rec && m_canon == r_canon)) {
                resolved_id = rm.id;
                break;
            }
        }
        if (resolved_id.empty()) {
            const std::string m_stem = std::filesystem::path(m.path).stem().string();
            for (const auto& rm : reg_models) {
                if (rm.id == m.name || (!m_stem.empty() && rm.id == m_stem)) {
                    resolved_id = rm.id;
                    break;
                }
            }
        }
        LocalEntryItem item;
        item.id = resolved_id.empty() ? m.name : resolved_id;
        item.name = m.name;
        item.path = m.path;
        item.size_bytes = m.size_bytes;
        item.format = m.format;
        seen_canon_paths.insert(m_canon_str);
        seen_ids.insert(item.id);
        local_items.push_back(std::move(item));
    }

    // Include registered models inside active models_dir that discover_local_models()
    // does not enumerate directly (for example Ollama manifest models).
    {
        std::error_code dec;
        const auto mdir_canon_p = std::filesystem::weakly_canonical(mdir, dec);
        std::string mdir_canon_str = (!dec && !mdir_canon_p.empty()) ? mdir_canon_p.string() : mdir;
        while (mdir_canon_str.size() > 1 &&
               (mdir_canon_str.back() == '/' || mdir_canon_str.back() == '\\')) {
            mdir_canon_str.pop_back();
        }
        for (const auto& rm : reg_models) {
            if (rm.path.empty()) continue;
            std::error_code rec;
            const auto r_canon_p = std::filesystem::weakly_canonical(rm.path, rec);
            const std::string r_canon_str = (!rec && !r_canon_p.empty()) ? r_canon_p.string() : rm.path;
            if (seen_canon_paths.count(r_canon_str) || seen_ids.count(rm.id)) continue;
            const bool inside_mdir =
                !mdir_canon_str.empty() &&
                (r_canon_str == mdir_canon_str ||
                 (r_canon_str.size() > mdir_canon_str.size() &&
                  r_canon_str.compare(0, mdir_canon_str.size(), mdir_canon_str) == 0 &&
                  (r_canon_str[mdir_canon_str.size()] == '/' || r_canon_str[mdir_canon_str.size()] == '\\')));
            if (!inside_mdir) continue;
            LocalEntryItem item;
            item.id = rm.id;
            item.name = rm.id;
            item.path = rm.path;
            item.size_bytes = rm.meta.weight_bytes;
            item.format = rm.meta.format;
            seen_canon_paths.insert(r_canon_str);
            seen_ids.insert(item.id);
            local_items.push_back(std::move(item));
        }
    }

    std::sort(local_items.begin(), local_items.end(),
              [](const LocalEntryItem& a, const LocalEntryItem& b) {
                  return a.size_bytes > b.size_bytes;
              });

    JsonArray local_arr;
    for (const auto& item : local_items) {
        JsonObject o;
        o["id"] = item.id;
        o["name"] = item.name;
        o["path"] = item.path;
        o["size_bytes"] = static_cast<int64_t>(item.size_bytes);
        o["format"] = item.format;
        local_arr.emplace_back(std::move(o));
    }

    JsonArray rec_arr;
    for (const auto& r : recs) {
        JsonObject o;
        o["alias"] = r.entry.alias;
        o["display_name"] = r.entry.display_name;
        o["category"] = r.entry.category;
        o["disk_gib"] = r.entry.disk_gib;
        o["min_ram_gib"] = r.entry.min_ram_gib;
        o["fit"] = fit_level_to_string(r.fit);
        o["reason"] = r.reason;
        o["description"] = r.entry.notes;
        o["is_moe"] = r.entry.is_moe;
        o["supports_mtp"] = r.entry.supports_mtp;
        rec_arr.emplace_back(std::move(o));
    }

    JsonObject root;
    root["setup_completed"] = sc.setup_completed;
    root["is_desktop"] = cfg_.desktop_mode;
    root["models_dir"] = mdir;
    root["cache_dir"] = sc.cache_dir;
    root["default_model"] = sc.default_model.empty() ? registry_.default_model_id() : sc.default_model;
    root["model_count"] = static_cast<int64_t>(local_arr.size());
    root["hardware"] = std::move(hw_obj);
    root["volumes"] = std::move(vol_arr);
    root["local_models"] = std::move(local_arr);
    root["recommendations"] = std::move(rec_arr);
    return JsonValue(std::move(root));
}

JsonValue HttpServer::build_engine_config_json() const {
    const EngineLoadOptions opts = registry_.default_load_options_copy();
    const ServerTelemetrySnapshot snap = telemetry_snapshot();
    const std::string default_vkv_dir = default_user_cache_root() + "/vkv";
    JsonObject root;
    root["context_size"] = static_cast<int64_t>(opts.context_size);
    root["kv_virtual_mode"] = opts.kv_virtual_mode.empty() ? "auto" : opts.kv_virtual_mode;
    root["kv_virtual_quant"] = opts.kv_virtual_quant.empty() ? "hq4_0" : opts.kv_virtual_quant;
    root["kv_virtual_hot_tokens"] = static_cast<int64_t>(opts.kv_virtual_hot_tokens);
    root["kv_virtual_max_mib"] = static_cast<int64_t>(opts.kv_virtual_max_mib);
    root["kv_virtual_dir"] = opts.kv_virtual_dir;
    root["kv_virtual_dir_effective"] = opts.kv_virtual_dir.empty() ? default_vkv_dir : opts.kv_virtual_dir;
    root["n_parallel"] = static_cast<int64_t>(opts.n_parallel_explicit ? opts.n_parallel : 0u);
    root["moe_cache_bias"] = static_cast<double>(std::clamp(opts.moe_cache_bias, 0.0f, 5.0f));
    root["moe_cache_routing"] = (opts.moe_cache_bias > 0.0f) ? "on" : "off";
    root["active_n_parallel"] = static_cast<int64_t>(snap.engine.n_slots);
    JsonArray varr;
    for (const auto& v : list_storage_volumes(opts.kv_virtual_dir)) {
        if (!v.writable) continue;
        JsonObject vo;
        vo["name"] = v.name;
        vo["mount_path"] = v.mount_path;
        vo["free_bytes"] = static_cast<int64_t>(v.free_bytes);
        vo["total_bytes"] = static_cast<int64_t>(v.total_bytes);
        vo["is_external"] = v.is_external;
        vo["writable"] = v.writable;
        vo["suggested_vkv_dir"] = v.is_external
                                      ? (std::filesystem::path(v.mount_path) / "phollama-vkv").string()
                                      : default_vkv_dir;
        varr.emplace_back(std::move(vo));
    }
    root["volumes"] = std::move(varr);
    root["active_n_ctx"] = static_cast<int64_t>(snap.engine.n_ctx_per_slot);
    root["vkv_enabled"] = snap.engine.vkv_enabled;
    root["vkv_gpu_mib"] = static_cast<double>(snap.engine.vkv_gpu_bytes) / (1024.0 * 1024.0);
    root["vkv_nvme_mib"] = static_cast<double>(snap.engine.vkv_nvme_bytes) / (1024.0 * 1024.0);
    root["vkv_cold_blocks"] = static_cast<int64_t>(snap.engine.vkv_cold_blocks);
    root["is_desktop"] = cfg_.desktop_mode;
    return JsonValue(std::move(root));
}

void HttpServer::register_active_stream(const std::string& req_id,
                                        const std::string& model,
                                        const std::shared_ptr<std::atomic<bool>>& cancel_flag,
                                        const std::shared_ptr<LiveRequestControl>& live_control) const {
    if (req_id.empty()) return;
    std::lock_guard<std::mutex> lk(active_streams_mutex_);
    active_streams_[req_id] = ActiveStreamEntry{req_id, model, cancel_flag, live_control};
}

void HttpServer::unregister_active_stream(const std::string& req_id) const {
    if (req_id.empty()) return;
    std::lock_guard<std::mutex> lk(active_streams_mutex_);
    active_streams_.erase(req_id);
}

void HttpServer::start_idle_daemon() const {
    if (!cfg_.enable_idle_daemon) return;
    {
        std::lock_guard<std::mutex> lk(idle_mutex_);
        idle_stop_ = false;
        if (!idle_daemon_thread_.joinable()) {
            idle_daemon_thread_ = std::thread([this]() { idle_daemon_loop(); });
        }
    }
    if (!cfg_.tools_workdir.empty()) {
        file_watcher_ = std::make_unique<WorkspaceFileWatcher>(
            cfg_.tools_workdir,
            [this](const std::string& rel_path) {
                watcher_events_.fetch_add(1u, std::memory_order_relaxed);
                EntityGroundingCache::instance().clear();
                {
                    std::lock_guard<std::mutex> lk(idle_mutex_);
                    if (dirty_workspace_files_.size() < 64) {
                        if (std::find(dirty_workspace_files_.begin(), dirty_workspace_files_.end(), rel_path) ==
                            dirty_workspace_files_.end()) {
                            dirty_workspace_files_.push_back(rel_path);
                        }
                    }
                    // Yield any active background KVzip compression so workspace prewarm runs first.
                    if (active_compress_cancel_) {
                        active_compress_cancel_->store(true, std::memory_order_release);
                    }
                }
                idle_cv_.notify_all();
            });
        (void)file_watcher_->start();
    }
}

void HttpServer::stop_idle_daemon() const {
    if (file_watcher_) {
        file_watcher_->stop();
        file_watcher_.reset();
    }
    std::thread t;
    {
        std::lock_guard<std::mutex> lk(idle_mutex_);
        idle_stop_ = true;
        dirty_workspace_files_.clear();
        if (active_idle_cancel_) active_idle_cancel_->store(true, std::memory_order_release);
        if (active_compress_cancel_) active_compress_cancel_->store(true, std::memory_order_release);
        t = std::move(idle_daemon_thread_);
    }
    idle_cv_.notify_all();
    if (t.joinable()) t.join();
}

void HttpServer::trigger_idle_daemon_notify() const {
    idle_cv_.notify_all();
}

void HttpServer::idle_daemon_loop() const {
    while (true) {
        {
            std::unique_lock<std::mutex> lk(idle_mutex_);
            idle_cv_.wait(lk, [this]() {
                return idle_stop_ ||
                       (active_foreground_generations_.load(std::memory_order_acquire) == 0 &&
                        !dirty_workspace_files_.empty());
            });
            if (idle_stop_) return;
        }
        // Grace period so bursts of foreground requests do not thrash idle work.
        std::this_thread::sleep_for(std::chrono::milliseconds(std::min<uint32_t>(cfg_.idle_grace_ms, 5000u)));
        if (active_foreground_generations_.load(std::memory_order_acquire) > 0) continue;

        auto cancel = std::make_shared<std::atomic<bool>>(false);
        std::vector<std::string> files;
        {
            std::lock_guard<std::mutex> lk(idle_mutex_);
            if (idle_stop_) return;
            if (active_foreground_generations_.load(std::memory_order_acquire) > 0) continue;
            active_idle_cancel_ = cancel;
            while (!dirty_workspace_files_.empty()) {
                files.push_back(std::move(dirty_workspace_files_.front()));
                dirty_workspace_files_.pop_front();
            }
        }

        auto engines = registry_.loaded_engines();
        if (!engines.empty()) {
            // 1. Prewarm edited workspace files into modular KV chunks.
            for (size_t fi = 0; fi < files.size(); ++fi) {
                if (cancel->load(std::memory_order_acquire) ||
                    active_foreground_generations_.load(std::memory_order_acquire) > 0) {
                    std::lock_guard<std::mutex> lk(idle_mutex_);
                    for (size_t rj = files.size(); rj-- > fi;) {
                        if (std::find(dirty_workspace_files_.begin(), dirty_workspace_files_.end(), files[rj]) ==
                            dirty_workspace_files_.end()) {
                            dirty_workspace_files_.push_front(files[rj]);
                        }
                    }
                    idle_preemptions_.fetch_add(1u, std::memory_order_relaxed);
                    break;
                }
                const auto& rel = files[fi];
                std::string content, err;
                if (!read_workspace_text_file_exact(cfg_.tools_workdir, rel, content, nullptr, err) || content.empty()) {
                    continue;
                }
                bool file_preempted = false;
                for (const auto& eng : engines) {
                    if (!eng || eng->metadata().is_photon) continue;
                    if (cancel->load(std::memory_order_acquire) ||
                        active_foreground_generations_.load(std::memory_order_acquire) > 0) {
                        file_preempted = true;
                        break;
                    }
                    auto toks = eng->tokenize(content, false);
                    if (toks.size() >= 48) {
                        const size_t warmed = eng->prewarm_workspace_tokens(toks, cancel);
                        if (cancel->load(std::memory_order_acquire) ||
                            active_foreground_generations_.load(std::memory_order_acquire) > 0) {
                            file_preempted = true;
                            break;
                        }
                        if (warmed > 0) {
                            idle_prewarm_files_.fetch_add(1u, std::memory_order_relaxed);
                            idle_prewarm_chunks_.fetch_add(warmed, std::memory_order_relaxed);
                        }
                    }
                }
                if (file_preempted) {
                    std::lock_guard<std::mutex> lk(idle_mutex_);
                    for (size_t rj = files.size(); rj-- > fi;) {
                        if (std::find(dirty_workspace_files_.begin(), dirty_workspace_files_.end(), files[rj]) ==
                            dirty_workspace_files_.end()) {
                            dirty_workspace_files_.push_front(files[rj]);
                        }
                    }
                    break;
                }
            }
            // 2. Run autonomous KVzip compression on idle resident sequences.
            if (!cancel->load(std::memory_order_acquire) &&
                active_foreground_generations_.load(std::memory_order_acquire) == 0) {
                auto compress_cancel = std::make_shared<std::atomic<bool>>(false);
                {
                    std::lock_guard<std::mutex> lk(idle_mutex_);
                    if (!dirty_workspace_files_.empty() || idle_stop_) {
                        compress_cancel->store(true, std::memory_order_release);
                    } else {
                        active_compress_cancel_ = compress_cancel;
                    }
                }
                if (!compress_cancel->load(std::memory_order_acquire)) {
                    for (const auto& eng : engines) {
                        if (!eng || eng->metadata().is_photon) continue;
                        if (active_foreground_generations_.load(std::memory_order_acquire) > 0 ||
                            cancel->load(std::memory_order_acquire)) {
                            compress_cancel->store(true, std::memory_order_release);
                        }
                        const IdleKvCompressResult cr = eng->compress_idle_kv(
                            cfg_.kvzip_retain_ratio, cfg_.kvzip_min_tokens, compress_cancel);
                        if (cr.preempted &&
                            (cancel->load(std::memory_order_acquire) ||
                             active_foreground_generations_.load(std::memory_order_acquire) > 0)) {
                            idle_preemptions_.fetch_add(1u, std::memory_order_relaxed);
                        }
                        if (cr.sequences_compressed > 0) {
                            idle_compress_runs_.fetch_add(cr.sequences_compressed, std::memory_order_relaxed);
                            if (cr.cells_before > cr.cells_after) {
                                idle_cells_saved_.fetch_add(cr.cells_before - cr.cells_after, std::memory_order_relaxed);
                            }
                            idle_bytes_saved_.fetch_add(cr.bytes_saved, std::memory_order_relaxed);
                        }
                        if (compress_cancel->load(std::memory_order_acquire)) break;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(idle_mutex_);
                    if (active_compress_cancel_ == compress_cancel) active_compress_cancel_.reset();
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(idle_mutex_);
            if (active_idle_cancel_ == cancel) active_idle_cancel_.reset();
        }
    }
}

std::string HttpServer::endpoint_description() const {
    if (cfg_.stdio_mode) return "stdio";
    if (!cfg_.unix_socket_path.empty()) return "unix:" + cfg_.unix_socket_path;
    uint16_t port = (bound_port_ != 0) ? bound_port_ : cfg_.port;
    return "http://" + cfg_.host + ":" + std::to_string(port);
}

void HttpServer::clear_all_prefix_caches() const {
    for (const auto& eng : registry_.loaded_engines()) {
        if (eng) eng->clear_prefix_cache();
    }
    push_engine_log("[tui] cleared prefix KV cache");
}

void HttpServer::cancel_active_inference() const {
    for (const auto& eng : registry_.loaded_engines()) {
        if (eng) eng->cancel_active_requests();
    }
    push_engine_log("[tui] requested cancellation of active inference");
}

void HttpServer::record_request_telemetry(std::string method,
                                          std::string path,
                                          std::string model,
                                          int http_status,
                                          const GenerationStats& stats,
                                          double total_ms,
                                          std::string finish_reason,
                                          std::string error_summary) const {
    RequestLogEntry entry;
    entry.id = next_request_id_.fetch_add(1, std::memory_order_relaxed);
    entry.timestamp_epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::system_clock::now().time_since_epoch())
                                   .count();
    entry.method = std::move(method);
    entry.path = std::move(path);
    entry.model = std::move(model);
    entry.http_status = http_status;
    entry.prompt_tokens = stats.prompt_tokens;
    entry.cached_prompt_tokens = stats.cached_prompt_tokens;
    entry.completion_tokens = stats.completion_tokens;
    entry.decode_tokens = stats.effective_decode_tokens();
    entry.thinking_tokens = stats.thinking_tokens;
    entry.disk_kv_hit = stats.disk_kv_cache_hit;
    entry.radix_hit = stats.radix_cache_hit;
    entry.prefill_ms = stats.prefill_ms;
    entry.decode_ms = stats.decode_ms;
    entry.total_ms = total_ms;
    entry.decode_tok_per_sec = stats.tokens_per_sec();
    entry.drafted_tokens = stats.drafted_tokens;
    entry.accepted_draft_tokens = stats.accepted_draft_tokens;
    entry.finish_reason = std::move(finish_reason);
    entry.error_summary = std::move(error_summary);

    std::lock_guard<std::mutex> lock(telemetry_mutex_);
    recent_requests_.push_front(std::move(entry));
    while (recent_requests_.size() > 64) {
        recent_requests_.pop_back();
    }
    if (stats.tokens_per_sec() > 0.0) {
        decode_tps_history_.push_back(stats.tokens_per_sec());
        while (decode_tps_history_.size() > 60) {
            decode_tps_history_.pop_front();
        }
    }
}

ServerTelemetrySnapshot HttpServer::telemetry_snapshot() const {
    ServerTelemetrySnapshot snap;
    snap.version = std::string(version_string());
    snap.git_sha = std::string(git_sha_string());
    snap.endpoint = endpoint_description();
    snap.default_model = registry_.default_model_id();
    snap.uptime_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
    snap.ollama_compat = cfg_.ollama_compat;
    snap.backends = supported_backends();
    snap.models_registered = registry_.model_count();
    snap.models_loaded = registry_.loaded_count();
    snap.active_http_connections = active_connections_.load(std::memory_order_relaxed);

    snap.system = sys_sampler_.sample();
    snap.loading = registry_.load_progress();

    auto loaded = registry_.loaded_engines();
    {
        std::lock_guard<std::mutex> lk(transient_engines_mutex_);
        auto it = transient_engines_.begin();
        while (it != transient_engines_.end()) {
            if (auto sp = it->lock()) {
                loaded.push_back(std::move(sp));
                ++it;
            } else {
                it = transient_engines_.erase(it);
            }
        }
    }
    bool found_active = false;
    if (!loaded.empty()) {
        std::vector<EngineTelemetry> snaps;
        snaps.reserve(loaded.size());
        for (const auto& eng : loaded) {
            if (eng) snaps.push_back(eng->telemetry_snapshot());
        }
        if (!snaps.empty()) {
            std::string latest_model;
            {
                std::lock_guard<std::mutex> lock(telemetry_mutex_);
                if (!recent_requests_.empty()) latest_model = recent_requests_.front().model;
            }
            size_t primary_idx = 0;
            for (size_t i = 0; i < snaps.size(); ++i) {
                if (snaps[i].active_slots > 0 && snaps[i].backend.rfind("fusion:", 0) == 0) {
                    primary_idx = i;
                    found_active = true;
                    break;
                }
            }
            if (!found_active) {
                for (size_t i = 0; i < snaps.size(); ++i) {
                    if (snaps[i].active_slots > 0) {
                        primary_idx = i;
                        found_active = true;
                        break;
                    }
                }
            }
            if (!found_active && !latest_model.empty()) {
                for (size_t i = 0; i < snaps.size(); ++i) {
                    if (snaps[i].model_name == latest_model) {
                        primary_idx = i;
                        break;
                    }
                }
            }
            const bool primary_is_active_fusion =
                (found_active && snaps[primary_idx].backend.rfind("fusion:", 0) == 0);
            snap.engine = snaps[primary_idx];
            if (snaps.size() > 1) {
                uint32_t sum_active = 0;
                size_t sum_pending = 0;
                size_t sum_kv_bytes = 0;
                size_t sum_radix = 0;
                size_t sum_disk_entries = 0;
                size_t sum_disk_bytes = 0;
                uint64_t sum_reqs = 0;
                uint64_t sum_prompt = 0;
                uint64_t sum_cached = 0;
                uint64_t sum_disk_hits = 0;
                uint64_t sum_radix_hits = 0;
                uint64_t sum_comp = 0;
                uint64_t sum_drafted = 0;
                uint64_t sum_accepted = 0;
                std::vector<SlotTelemetry> active_slots_extra;
                for (size_t i = 0; i < snaps.size(); ++i) {
                    const auto& s = snaps[i];
                    sum_active += s.active_slots;
                    sum_pending += s.pending_requests;
                    sum_kv_bytes += s.kv_bytes;
                    sum_radix += s.radix_entries;
                    sum_disk_entries += s.disk_kv_entries;
                    sum_disk_bytes += s.disk_kv_bytes;
                    sum_reqs += s.total_requests;
                    sum_prompt += s.total_prompt_tokens;
                    sum_cached += s.total_cached_tokens;
                    sum_disk_hits += s.total_disk_kv_hits;
                    sum_radix_hits += s.total_radix_hits;
                    sum_comp += s.total_completion_tokens;
                    sum_drafted += s.total_drafted_tokens;
                    sum_accepted += s.total_accepted_draft_tokens;
                    if (!primary_is_active_fusion && i != primary_idx && s.active_slots > 0) {
                        for (const auto& sl : s.slots) {
                            if (sl.phase != SlotPhase::Idle) active_slots_extra.push_back(sl);
                        }
                    }
                }
                snap.engine.active_slots = primary_is_active_fusion ? snaps[primary_idx].active_slots : sum_active;
                snap.engine.pending_requests = sum_pending;
                snap.engine.kv_bytes = sum_kv_bytes;
                snap.engine.radix_entries = sum_radix;
                snap.engine.disk_kv_entries = sum_disk_entries;
                snap.engine.disk_kv_bytes = sum_disk_bytes;
                snap.engine.total_requests = sum_reqs;
                snap.engine.total_prompt_tokens = sum_prompt;
                snap.engine.total_cached_tokens = sum_cached;
                snap.engine.total_disk_kv_hits = sum_disk_hits;
                snap.engine.total_radix_hits = sum_radix_hits;
                snap.engine.total_completion_tokens = sum_comp;
                snap.engine.total_drafted_tokens = sum_drafted;
                snap.engine.total_accepted_draft_tokens = sum_accepted;
                if (!active_slots_extra.empty()) {
                    for (auto& sl : active_slots_extra) snap.engine.slots.push_back(std::move(sl));
                }
            }
        }
    } else if (!snap.default_model.empty()) {
        RegisteredModelInfo def_info;
        if (registry_.get_model_info(snap.default_model, def_info)) {
            const EngineLoadOptions dopts = registry_.default_load_options_copy();
            snap.engine.model_name = def_info.id;
            snap.engine.architecture = def_info.meta.architecture;
            snap.engine.quantization = def_info.meta.quantization;
            snap.engine.is_photon = def_info.meta.is_photon;
            snap.engine.n_ctx_per_slot = def_info.meta.max_context_tokens;
#if defined(__APPLE__) || defined(PHOLLAMA_HAS_CUDA) || defined(PHOLLAMA_HAS_HIP) || defined(PHOLLAMA_HAS_SYCL) || defined(PHOLLAMA_HAS_VULKAN)
            snap.engine.n_gpu_layers = (dopts.n_gpu_layers < 0) ? 999 : dopts.n_gpu_layers;
#else
            snap.engine.n_gpu_layers = 0;
#endif
            std::string vm = dopts.kv_virtual_mode;
            std::transform(vm.begin(), vm.end(), vm.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            snap.engine.vkv_enabled = !(vm == "off" || vm == "0" || vm == "false");
        }
    }

    for (const auto& info : registry_.list_models()) {
        ModelSummary ms;
        ms.id = info.id;
        ms.architecture = info.meta.architecture;
        ms.format = info.meta.format;
        ms.quantization = info.meta.quantization;
        ms.max_context_tokens = info.meta.max_context_tokens;
        ms.weight_bytes = info.meta.weight_bytes;
        ms.loaded = info.loaded;
        ms.path = info.path;
        snap.models.push_back(std::move(ms));
    }

    {
        std::lock_guard<std::mutex> lock(telemetry_mutex_);
        const uint64_t next_id = next_request_id_.load(std::memory_order_relaxed);
        if (next_id > 1) {
            snap.engine.total_requests = std::max<uint64_t>(snap.engine.total_requests, next_id - 1);
        }
        if (!found_active && !recent_requests_.empty()) {
            const auto& last_req = recent_requests_.front();
            if (last_req.decode_tok_per_sec > 0.0) {
                snap.engine.last_decode_tps = last_req.decode_tok_per_sec;
            } else if (last_req.decode_ms > 0.0 && last_req.decode_tokens > 0) {
                snap.engine.last_decode_tps =
                    static_cast<double>(last_req.decode_tokens) * 1000.0 / last_req.decode_ms;
            }
            if (last_req.prefill_ms > 0.0) {
                snap.engine.last_prefill_ms = last_req.prefill_ms;
            }
            if (last_req.prefill_ms > 0.0 && last_req.prompt_tokens > last_req.cached_prompt_tokens) {
                snap.engine.last_prefill_tps =
                    static_cast<double>(last_req.prompt_tokens - last_req.cached_prompt_tokens) * 1000.0 /
                    last_req.prefill_ms;
            }
        }
        double live_decode_tps = 0.0;
        for (const auto& sl : snap.engine.slots) {
            if (sl.phase == SlotPhase::Decode && sl.current_tok_per_sec > 0.0) {
                live_decode_tps += sl.current_tok_per_sec;
            }
        }
        if (live_decode_tps > 0.0) {
            decode_tps_history_.push_back(live_decode_tps);
            while (decode_tps_history_.size() > 60) {
                decode_tps_history_.pop_front();
            }
        }
        snap.recent_requests.assign(recent_requests_.begin(), recent_requests_.end());
        snap.decode_tps_history.assign(decode_tps_history_.begin(), decode_tps_history_.end());
    }

    snap.recent_logs = snapshot_engine_logs(100);
    return snap;
}

void HttpServer::schedule_next_turn_kv_pre_prefill(const std::shared_ptr<InferenceEngine>& engine,
                                                   const std::vector<ChatMessage>& messages,
                                                   const JsonArray& tools,
                                                   const SamplingParams& sp,
                                                   const std::string& gen_text,
                                                   bool prompt_opens_think) const {
    if (!cfg_.enable_speculative_tools || !tool_runtime_ || !engine ||
        stop_requested_.load(std::memory_order_acquire)) {
        return;
    }
    const ModelMetadata& meta = engine->metadata();
    if (meta.is_photon || engine->uses_chat_orchestration() || !meta.supports_prefix_cache) return;
    ParsedAssistantReply parsed =
        engine->parse_assistant_output(prompt_opens_think ? ("<think>" + gen_text) : gen_text);
    if (parsed.tool_calls.empty() || parsed.tool_calls.size() > 8) return;

    std::vector<std::pair<std::string, JsonValue>> calls;
    for (const auto& tc : parsed.tool_calls) {
        const JsonValue& fn = tc.at_or_null("function");
        const std::string name = fn.at_or_null("name").as_string();
        if (name.empty() || !tool_runtime_->is_speculatable_readonly_tool(name)) return;
        JsonValue args;
        try {
            const std::string a = fn.at_or_null("arguments").as_string();
            args = JsonValue::parse(a.empty() ? std::string("{}") : a);
        } catch (...) {
            return;
        }
        calls.emplace_back(name, std::move(args));
    }
    for (const auto& [name, args] : calls) {
        tool_runtime_->speculate_readonly_tool(name, args);
    }

    auto job = std::make_unique<PrePrefillJob>();
    job->engine = engine;
    job->base_messages = messages;
    job->tools = tools;
    job->assistant_content = parsed.content;
    job->tool_calls = parsed.tool_calls;
    job->base_sp = sp;
    job->base_sp.cancel_flag.reset();
    {
        std::lock_guard<std::mutex> lk(pre_prefill_mutex_);
        if (pre_prefill_stop_) return;
        pending_pre_prefill_ = std::move(job);
        if (!pre_prefill_thread_.joinable()) {
            pre_prefill_thread_ = std::thread([this]() { pre_prefill_worker_loop(); });
        }
    }
    pre_prefill_cv_.notify_all();
}

void HttpServer::pre_prefill_worker_loop() const {
    while (true) {
        std::unique_ptr<PrePrefillJob> job;
        {
            std::unique_lock<std::mutex> lk(pre_prefill_mutex_);
            pre_prefill_cv_.wait(lk, [this]() {
                return pre_prefill_stop_ ||
                       (pending_pre_prefill_ != nullptr &&
                        active_foreground_generations_.load(std::memory_order_acquire) == 0);
            });
            if (pre_prefill_stop_) return;
            job = std::move(pending_pre_prefill_);
        }
        if (job) {
            try {
                run_pre_prefill_job(*job);
            } catch (...) {
            }
        }
    }
}

void HttpServer::run_pre_prefill_job(PrePrefillJob& job) const {
    std::shared_ptr<InferenceEngine> eng = job.engine.lock();
    if (!eng || !tool_runtime_) return;
    auto should_abort = [this]() {
        std::lock_guard<std::mutex> lk(pre_prefill_mutex_);
        return pre_prefill_stop_ || active_foreground_generations_.load(std::memory_order_acquire) > 0;
    };

    std::vector<ChatMessage> next_msgs = job.base_messages;
    {
        ChatMessage ass;
        ass.role = "assistant";
        ass.content = job.assistant_content;
        ass.tool_calls = job.tool_calls;
        next_msgs.push_back(std::move(ass));
    }
    size_t ti = 0;
    for (const auto& tc : job.tool_calls) {
        if (should_abort()) return;
        const JsonValue& fn = tc.at_or_null("function");
        const std::string name = fn.at_or_null("name").as_string();
        JsonValue args;
        try {
            const std::string a = fn.at_or_null("arguments").as_string();
            args = JsonValue::parse(a.empty() ? std::string("{}") : a);
        } catch (...) {
            return;
        }
        ToolExecutionResult res;
        if (!tool_runtime_->wait_for_speculated_result(name, args, 1500, res) || !res.ok) return;
        const std::string id = tc.at_or_null("id").as_string_or("call_photon_" + std::to_string(ti));
        next_msgs.push_back({"tool", res.content, id, {}});
        ++ti;
    }
    if (should_abort()) return;

    SamplingParams psp = job.base_sp;
    psp.max_tokens = 0;
    psp.enable_speculative = false;
    psp.enable_entity_grounding = false;
    psp.tools_root.clear();
    psp.forced_tool_name.clear();
    psp.grounded_edit_tools.clear();
    psp.grammar.clear();
    psp.grammar_trigger_patterns.clear();
    std::string next_prompt = eng->format_chat(next_msgs, job.tools, true);
    prepare_prompt_for_thinking(next_prompt, psp, eng.get());
    std::vector<uint32_t> next_ids = eng->tokenize(next_prompt, true);
    if (next_ids.empty() || next_ids.size() >= eng->metadata().max_context_tokens) return;

    auto cancel = std::make_shared<std::atomic<bool>>(false);
    {
        std::lock_guard<std::mutex> lk(pre_prefill_mutex_);
        if (pre_prefill_stop_ || active_foreground_generations_.load(std::memory_order_acquire) > 0) {
            cancel->store(true, std::memory_order_release);
        }
        active_pre_prefill_cancel_ = cancel;
    }
    psp.cancel_flag = cancel;
    bool aborted = cancel->load(std::memory_order_acquire);
    if (!aborted) {
        try {
            (void)eng->generate(next_ids, psp);
        } catch (...) {
            aborted = true;
        }
    }
    {
        std::lock_guard<std::mutex> lk(pre_prefill_mutex_);
        if (active_pre_prefill_cancel_ == cancel) active_pre_prefill_cancel_.reset();
    }
    aborted = aborted || cancel->load(std::memory_order_acquire);
    tool_runtime_->record_kv_pre_prefill(aborted);
}

void HttpServer::stop_pre_prefill_worker() const {
    std::thread t;
    {
        std::lock_guard<std::mutex> lk(pre_prefill_mutex_);
        pre_prefill_stop_ = true;
        pending_pre_prefill_.reset();
        if (active_pre_prefill_cancel_) active_pre_prefill_cancel_->store(true, std::memory_order_release);
        t = std::move(pre_prefill_thread_);
    }
    pre_prefill_cv_.notify_all();
    if (t.joinable()) t.join();
}

HttpServer::~HttpServer() {
    stop();
    join_all_workers();
    if (session_run_mgr_) session_run_mgr_->stop_all();
    if (remote_mgr_) remote_mgr_->shutdown_local_tunnels();
    stop_idle_daemon();
    stop_pre_prefill_worker();
    std::thread pending_upd;
    {
        std::lock_guard<std::mutex> lk(update_mutex_);
        pending_upd = std::move(update_thread_);
    }
    if (pending_upd.joinable()) {
        pending_upd.join();
    }
    close_listener();
    close_wake_pipe();
}

JsonValue HttpServer::get_update_status_json(bool force_refresh) const {
    const bool enabled = cfg_.enable_update_check && []() {
        const char* dis = std::getenv("PHOLLAMA_DISABLE_UPDATE_CHECK");
        return dis == nullptr || std::string_view(dis) != "1";
    }();

    std::thread prev_thread;
    bool need_spawn = false;
    std::string api_override;
    {
        std::lock_guard<std::mutex> lk(update_mutex_);
        const auto now = std::chrono::steady_clock::now();
        const auto ttl = update_cache_.error.empty()
                             ? std::chrono::seconds(21600)
                             : std::chrono::seconds(900);
        const bool expired = !update_cache_.checked || ((now - update_cache_.last_checked) >= ttl);
        if (enabled && !stop_requested_.load(std::memory_order_acquire) &&
            !update_cache_.checking && (force_refresh || expired)) {
            if (update_thread_.joinable()) {
                prev_thread = std::move(update_thread_);
            }
            need_spawn = true;
            api_override = cfg_.update_check_url;
        }
    }
    if (prev_thread.joinable()) {
        prev_thread.join();
    }
    if (need_spawn) {
        std::lock_guard<std::mutex> lk(update_mutex_);
        if (!stop_requested_.load(std::memory_order_acquire) && !update_cache_.checking) {
            update_cache_.checking = true;
            update_thread_ = std::thread([this, api_override]() {
                UpdateCacheState next;
                next.checked = true;
                next.checking = false;
                try {
                    UpdateOptions uopts;
                    uopts.api_base_url = api_override;
                    uopts.check_only = true;
                    uopts.timeout_sec = 8;
                    uopts.cancel_flag = &stop_requested_;
                    const UpdateResult ur = check_for_update(uopts);
                    next.update_available = ur.update_available;
                    next.latest_version = ur.latest_version;
                    next.release_url = ur.release_url;
                } catch (const std::exception& e) {
                    next.error = e.what();
                } catch (...) {
                    next.error = "Update check failed";
                }
                next.last_checked = std::chrono::steady_clock::now();
                std::lock_guard<std::mutex> lk2(update_mutex_);
                update_cache_ = std::move(next);
            });
        }
    }

    UpdateCacheState snap;
    {
        std::lock_guard<std::mutex> lk(update_mutex_);
        snap = update_cache_;
    }

    JsonObject out;
    out["current_version"] = "v" + std::string(version_string());
    out["git_sha"] = std::string(git_sha_string());
    out["enabled"] = enabled;
    out["checked"] = snap.checked;
    out["checking"] = snap.checking;
    out["update_available"] = snap.update_available;
    out["latest_version"] = snap.latest_version;
    out["release_url"] = snap.release_url;
#ifdef _WIN32
    out["update_command"] = "irm https://raw.githubusercontent.com/yuuichieguchi/Phollama/main/scripts/install.ps1 | iex";
#else
    out["update_command"] = "Phollama update";
#endif
    out["error"] = snap.error;
    return JsonValue(std::move(out));
}

void HttpServer::init_wake_pipe() {
#ifdef _WIN32
    // WSAPoll cannot wait on a pipe. The accept loop checks the stop flag every 100 ms.
#else
    int fds[2] = {-1, -1};
    if (::pipe(fds) == 0) {
        for (int fd : fds) {
            int flags = ::fcntl(fd, F_GETFL, 0);
            if (flags >= 0) {
                (void)::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
            }
            int fd_flags = ::fcntl(fd, F_GETFD, 0);
            if (fd_flags >= 0) {
                (void)::fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
            }
        }
        wake_read_fd_ = fds[0];
        wake_write_fd_.store(fds[1], std::memory_order_release);
    }
#endif

}

void HttpServer::close_wake_pipe() {
#ifndef _WIN32
    int wfd = wake_write_fd_.exchange(-1, std::memory_order_acq_rel);
    if (wfd >= 0) {
        ::close(wfd);
    }
    if (wake_read_fd_ >= 0) {
        ::close(wake_read_fd_);
        wake_read_fd_ = -1;
    }
#endif
}

void HttpServer::close_listener() {
    std::lock_guard<std::mutex> lock(listener_mutex_);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, shutdown_both);
        close_socket(listen_fd_);
        listen_fd_ = -1;
    }
    if (unix_socket_bound_ && !cfg_.unix_socket_path.empty()) {
        ::unlink(cfg_.unix_socket_path.c_str());
        unix_socket_bound_ = false;
    }
}

void HttpServer::reap_finished_workers() {
    std::vector<std::unique_ptr<WorkerEntry>> reaped;
    {
        std::lock_guard<std::mutex> lock(workers_mutex_);
        auto it = workers_.begin();
        while (it != workers_.end()) {
            if ((*it)->finished.load(std::memory_order_acquire)) {
                reaped.push_back(std::move(*it));
                it = workers_.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& w : reaped) {
        if (w->thread.joinable()) {
            w->thread.join();
        }
    }
}

void HttpServer::shutdown_active_clients() {
    std::lock_guard<std::mutex> lock(workers_mutex_);
    for (const auto& w : workers_) {
        if (w && w->client_fd >= 0) {
            ::shutdown(w->client_fd, shutdown_both);
        }
    }
}

void HttpServer::join_all_workers() {
    while (true) {
        std::vector<std::unique_ptr<WorkerEntry>> local;
        {
            std::lock_guard<std::mutex> lock(workers_mutex_);
            if (workers_.empty()) break;
            local.swap(workers_);
        }
        for (auto& w : local) {
            if (w && w->thread.joinable()) {
                w->thread.join();
            }
        }
    }
}

void HttpServer::bind_listener() {
    std::lock_guard<std::mutex> lock(listener_mutex_);
    if (cfg_.stdio_mode || listen_fd_ >= 0) return;

    init_sockets();
    if (!cfg_.unix_socket_path.empty()) {
        ::unlink(cfg_.unix_socket_path.c_str());
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error("socket(AF_UNIX) failed");
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (cfg_.unix_socket_path.size() >= sizeof(addr.sun_path)) {
            close_socket(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("Unix socket path too long: " + cfg_.unix_socket_path);
        }
        std::strncpy(addr.sun_path, cfg_.unix_socket_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_socket(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("bind(AF_UNIX) failed on " + cfg_.unix_socket_path);
        }
        unix_socket_bound_ = true;
    } else {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error("socket(AF_INET) failed");
        }
        int opt = 1;
#ifdef _WIN32
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg_.port);
        if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
            close_socket(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("Invalid IPv4 bind address: " + cfg_.host);
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            close_socket(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("bind(AF_INET) failed on " + cfg_.host + ":" + std::to_string(cfg_.port));
        }
        sockaddr_in bound{};
        socklen_t len = sizeof(bound);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
            bound_port_ = ntohs(bound.sin_port);
        } else {
            bound_port_ = cfg_.port;
        }
    }

    if (::listen(listen_fd_, 64) != 0) {
        close_socket(listen_fd_);
        listen_fd_ = -1;
        if (unix_socket_bound_ && !cfg_.unix_socket_path.empty()) {
            ::unlink(cfg_.unix_socket_path.c_str());
            unix_socket_bound_ = false;
        }
        throw std::runtime_error("listen() failed");
    }
}

void HttpServer::run() {
    ever_ran_.store(true, std::memory_order_release);
    if (stop_requested_.load(std::memory_order_acquire)) {
        close_listener();
        return;
    }

    running_.store(true, std::memory_order_release);
    if (cfg_.stdio_mode) {
#ifdef _WIN32
        _setmode(STDIN_FILENO, _O_BINARY);
        _setmode(STDOUT_FILENO, _O_BINARY);
#endif
        serve_stream(STDIN_FILENO, STDOUT_FILENO, /*keep_alive=*/true);
        running_.store(false, std::memory_order_release);
        return;
    }

    bind_listener();
    while (!stop_requested_.load(std::memory_order_acquire)) {
        reap_finished_workers();

        Socket lfd = -1;
        {
            std::lock_guard<std::mutex> lock(listener_mutex_);
            lfd = listen_fd_;
        }
        if (lfd < 0) break;

        pollfd pfds[2]{};
        pfds[0].fd = lfd;
        pfds[0].events = POLLIN;
        unsigned nfds = 1;
        if (wake_read_fd_ >= 0) {
            pfds[1].fd = wake_read_fd_;
            pfds[1].events = POLLIN;
            nfds = 2;
        }

        int pr = poll_sockets(pfds, nfds, nfds == 2 ? -1 : 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }

        if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
#ifndef _WIN32
            char drain[64];
            while (::read(wake_read_fd_, drain, sizeof(drain)) > 0) {}
#endif
            if (stop_requested_.load(std::memory_order_acquire)) break;
        }

        if ((pfds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
            break;
        }
        if ((pfds[0].revents & POLLIN) == 0) {
            continue;
        }

        Socket client_fd = ::accept(lfd, nullptr, nullptr);
        if (client_fd < 0) {
            if (stop_requested_.load(std::memory_order_acquire)) break;
            continue;
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
#if !defined(_WIN32) && defined(TCP_NODELAY)
        if (cfg_.unix_socket_path.empty()) {
            int nodelay = 1;
            ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        }
#endif
        std::lock_guard<std::mutex> lock(workers_mutex_);
        if (stop_requested_.load(std::memory_order_acquire)) {
            close_socket(client_fd);
            break;
        }
        auto entry = std::make_unique<WorkerEntry>();
        entry->client_fd = client_fd;
        WorkerEntry* raw = entry.get();
        workers_.push_back(std::move(entry));
        raw->thread = std::thread([this, raw, client_fd]() {
            try {
                this->serve_stream(client_fd, client_fd, /*keep_alive=*/false);
            } catch (...) {
            }
            {
                std::lock_guard<std::mutex> lk(workers_mutex_);
                raw->client_fd = -1;
            }
            close_socket(client_fd);
            raw->finished.store(true, std::memory_order_release);
        });
    }

    running_.store(false, std::memory_order_release);
    close_listener();
    registry_.request_shutdown_all();
    shutdown_active_clients();
    join_all_workers();
}

void HttpServer::request_stop_async_safe() const noexcept {
    stop_requested_.store(true, std::memory_order_relaxed);
    running_.store(false, std::memory_order_relaxed);
#ifndef _WIN32
    int wfd = wake_write_fd_.load(std::memory_order_relaxed);
    if (wfd >= 0) {
        char b = 1;
        ssize_t ignored = ::write(wfd, &b, 1);
        (void)ignored;
    }
#endif
}

void HttpServer::stop() {
    request_stop_async_safe();
    bool has_workers = false;
    {
        std::lock_guard<std::mutex> lock(workers_mutex_);
        has_workers = !workers_.empty();
    }
    if (ever_ran_.load(std::memory_order_acquire) || has_workers) {
        registry_.request_shutdown_all();
        shutdown_active_clients();
    }
    if (!running_.load(std::memory_order_acquire)) {
        close_listener();
    }
    if (remote_mgr_) {
        remote_mgr_->shutdown_local_tunnels();
    }
    stop_pre_prefill_worker();
}

bool HttpServer::serve_stream(Socket in_fd, Socket out_fd, bool keep_alive) const {
    struct ScopedActiveConn {
        std::atomic<uint32_t>& counter;
        explicit ScopedActiveConn(std::atomic<uint32_t>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_relaxed);
        }
        ~ScopedActiveConn() {
            counter.fetch_sub(1, std::memory_order_relaxed);
        }
    };
    ScopedActiveConn conn_guard(active_connections_);

    std::string carry_buf;
    bool handled_any = false;

    do {
        HttpRequest req;
        if (!read_http_request(in_fd, out_fd, carry_buf, req, &stop_requested_)) {
            break;
        }
        handled_any = true;
        const auto req_t0 = std::chrono::steady_clock::now();
        auto elapsed_ms = [&req_t0]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req_t0).count();
        };

        auto conn_it = req.headers.find("connection");
        bool req_wants_close = (conn_it != req.headers.end() && to_lower(conn_it->second) == "close");
        bool stay_alive = keep_alive && !req_wants_close;

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) {
            req_origin = oit->second;
        }
        const std::string allowed_cors = sanitize_cors_origin(req_origin, cfg_.cors_origin);

        // F3/F5: a foreground generation immediately preempts background pre-prefill and idle KVzip/prewarm work.
        struct ScopedFgGen {
            const HttpServer* s;
            explicit ScopedFgGen(const HttpServer* h) : s(h) {
                s->active_foreground_generations_.fetch_add(1, std::memory_order_acq_rel);
                {
                    std::lock_guard<std::mutex> lk(s->pre_prefill_mutex_);
                    if (s->active_pre_prefill_cancel_) {
                        s->active_pre_prefill_cancel_->store(true, std::memory_order_release);
                    }
                    s->pending_pre_prefill_.reset();
                }
                {
                    std::lock_guard<std::mutex> ilk(s->idle_mutex_);
                    bool any_cancelled = false;
                    if (s->active_idle_cancel_ && !s->active_idle_cancel_->exchange(true, std::memory_order_acq_rel)) {
                        any_cancelled = true;
                    }
                    if (s->active_compress_cancel_ && !s->active_compress_cancel_->exchange(true, std::memory_order_acq_rel)) {
                        any_cancelled = true;
                    }
                    if (any_cancelled) {
                        s->idle_preemptions_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
            ~ScopedFgGen() {
                s->active_foreground_generations_.fetch_sub(1, std::memory_order_acq_rel);
                {
                    std::lock_guard<std::mutex> lk(s->pre_prefill_mutex_);
                    s->pre_prefill_cv_.notify_all();
                }
                s->idle_cv_.notify_all();
            }
            ScopedFgGen(const ScopedFgGen&) = delete;
            ScopedFgGen& operator=(const ScopedFgGen&) = delete;
        };
        std::optional<ScopedFgGen> fg_guard;
        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/v1/messages" || req.path == "/v1/responses" ||
             req.path == "/api/chat" || req.path == "/v1/completions" || req.path == "/api/generate")) {
            fg_guard.emplace(this);
        }

        // DNS-rebinding defense for TCP listeners
        if (!cfg_.stdio_mode && cfg_.unix_socket_path.empty()) {
            if (auto hit = req.headers.find("host"); hit != req.headers.end()) {
                const uint16_t eff_port = bound_port_ ? bound_port_ : cfg_.port;
                if (!is_allowed_host_header(hit->second, cfg_.host, eff_port)) {
                    send_openai_error(out_fd, 403, "Forbidden",
                                      "Host header rejected by DNS-rebinding protection",
                                      "invalid_request_error", "invalid_host", false);
                    break;
                }
            }
        }

        if (req.method == "OPTIONS") {
            std::ostringstream oss;
            oss << "HTTP/1.1 204 No Content\r\n";
            if (!allowed_cors.empty()) {
                oss << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                    << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n"
                    << "Access-Control-Expose-Headers: X-Request-Id\r\n"
                    << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                    << "Vary: Origin\r\n";
            }
            oss << "Connection: close\r\n\r\n";
            write_all(out_fd, oss.str());
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.enable_webui && req.method == "GET" && (req.path == "/" || req.path == "/ui")) {
            send_raw_response(out_fd, 200, "OK", "text/html; charset=utf-8",
                              webui_index_html(), stay_alive, allowed_cors, /*no_store=*/true);
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.enable_webui && req.method == "GET" && req.path == "/favicon.svg") {
            send_raw_response(out_fd, 200, "OK", "image/svg+xml",
                              webui_favicon_svg(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.enable_webui && req.method == "GET" && req.path == "/logo-light.svg") {
            send_raw_response(out_fd, 200, "OK", "image/svg+xml",
                              webui_logo_light_svg(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/ready")) {
            if (remote_mgr_) {
                std::string rtarget, rstep, rerr, rkey;
                RemoteConnState rstate = RemoteConnState::Local;
                uint16_t tport = 0;
                if (remote_mgr_->get_proxy_endpoint(rtarget, rstate, tport, rkey, rstep, rerr)) {
                    if (rstate == RemoteConnState::Connected && tport > 0) {
                        proxy_http_to_loopback(in_fd, out_fd, req, tport, rkey, stop_requested_, allowed_cors);
                        break;
                    }
                    JsonObject rh;
                    rh["status"] = "remote_connecting";
                    rh["remote_target"] = rtarget;
                    rh["remote_state"] = remote_conn_state_name(rstate);
                    rh["step_label"] = rstep;
                    rh["error"] = rerr;
                    send_json_response(out_fd, 503, "Service Unavailable",
                                       JsonValue(std::move(rh)), stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
            }
            JsonArray backends;
            for (const auto& b : supported_backends()) backends.emplace_back(b);
            JsonArray capabilities;
            for (const auto& c : supported_capabilities()) capabilities.emplace_back(c);

            RegisteredModelInfo def_info;
            std::string def_id = registry_.default_model_id();
            std::string def_arch = "photon";
            if (!def_id.empty() && registry_.get_model_info(def_id, def_info)) {
                def_arch = def_info.meta.architecture;
            }

            JsonArray apis;
            apis.emplace_back("openai_chat_completions");
            apis.emplace_back("openai_responses");
            apis.emplace_back("anthropic_messages");
            if (cfg_.ollama_compat) apis.emplace_back("ollama");

            JsonObject h;
            h["status"] = "ok";
            h["ready"] = true;
            h["engine"] = "Phollama";
            h["version"] = std::string(version_string());
            h["git_sha"] = std::string(git_sha_string());
            h["uptime_sec"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
            h["backends"] = std::move(backends);
            h["capabilities"] = std::move(capabilities);
            h["apis"] = std::move(apis);
            h["architecture"] = def_arch;
            h["model"] = def_id;
            h["default_mode"] = (cfg_.default_mode == InferenceMode::RecGen) ? "recgen" : "hiergen";
            h["models_registered"] = static_cast<int64_t>(registry_.model_count());
            h["models_loaded"] = static_cast<int64_t>(registry_.loaded_count());
            h["pull_supported"] = has_pull_support();
            h["webui_enabled"] = cfg_.enable_webui;
            h["desktop_mode"] = cfg_.desktop_mode;
            h["auth_required"] = !cfg_.api_key.empty();
            h["web_tools_enabled"] = cfg_.enable_web_tools;
            h["local_tools_enabled"] = cfg_.enable_local_tools;
            h["shell_tool_enabled"] = (cfg_.enable_local_tools && cfg_.enable_shell_tool);
            h["mcp_enabled"] = cfg_.enable_mcp;
            h["mcp_stdio_enabled"] = (cfg_.enable_mcp && cfg_.enable_mcp_stdio);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(h)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (!check_api_key_authorized(req, cfg_)) {
            if (req.path.rfind("/v1/messages", 0) == 0) {
                send_anthropic_error(out_fd, 401, "Unauthorized",
                                     "Invalid or missing API key", "authentication_error", stay_alive, allowed_cors);
            } else {
                send_openai_error(out_fd, 401, "Unauthorized",
                                  "Invalid or missing API key",
                                  "authentication_error", "invalid_api_key", stay_alive, allowed_cors);
            }
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/metrics") {
            send_raw_response(out_fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                              format_prometheus_metrics(telemetry_snapshot()), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/telemetry") {
            send_json_response(out_fd, 200, "OK", telemetry_to_json(telemetry_snapshot()), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/update") {
            const bool force_refresh = (req.query.find("refresh=1") != std::string::npos);
            send_json_response(out_fd, 200, "OK", get_update_status_json(force_refresh), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- Always-Local Daemon Shutdown (Windows / cross-platform stop) ----
        if (req.method == "POST" && req.path == "/v1/daemon/shutdown") {
            if (!cfg_.is_daemon_process) {
                send_openai_error(out_fd, 403, "Forbidden",
                                  "Shutdown endpoint is only enabled in --daemon mode.",
                                  "invalid_request_error", "forbidden", false, allowed_cors);
                break;
            }
            JsonObject resp;
            resp["stopping"] = true;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), false, allowed_cors);
            request_stop_async_safe();
            break;
        }

        // ---- Always-Local Remote SSH Control Plane ----
        if (remote_mgr_ && req.path == "/v1/remotes" && req.method == "GET") {
            send_json_response(out_fd, 200, "OK",
                               JsonValue(remote_status_to_json(remote_mgr_->status(), /*include_api_key=*/false)),
                               stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (remote_mgr_ && req.path == "/v1/remotes" && req.method == "POST") {
            JsonValue bj;
            try {
                bj = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            RemoteHostConfig rcfg = remote_host_from_json(bj);
            if (rcfg.name.empty() && !rcfg.host.empty()) {
                RemoteHostConfig parsed;
                std::string perr;
                if (parse_remote_spec(rcfg.host, parsed, perr)) {
                    rcfg.name = parsed.name;
                    rcfg.host = parsed.host;
                    if (rcfg.user.empty()) rcfg.user = parsed.user;
                    if (rcfg.ssh_port == 0) rcfg.ssh_port = parsed.ssh_port;
                }
            }
            std::string uerr;
            if (!remote_mgr_->upsert_remote(rcfg, uerr)) {
                send_openai_error(out_fd, 400, "Bad Request", uerr,
                                  "invalid_request_error", "invalid_remote", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            send_json_response(out_fd, 200, "OK",
                               JsonValue(remote_status_to_json(remote_mgr_->status(), false)),
                               stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (remote_mgr_ && req.path == "/v1/remotes/select" && req.method == "POST") {
            JsonValue bj;
            try {
                bj = req.body.empty() ? JsonValue(JsonObject{}) : JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string target = bj.at_or_null("target").as_string_or("local");
            const bool auto_boot = bj.at_or_null("auto_bootstrap").as_bool(true);
            std::string serr;
            if (!remote_mgr_->select_target_async(target, auto_boot, serr)) {
                send_openai_error(out_fd, 404, "Not Found", serr,
                                  "invalid_request_error", "remote_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            send_json_response(out_fd, 200, "OK",
                               JsonValue(remote_status_to_json(remote_mgr_->status(), false)),
                               stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (remote_mgr_ && req.path == "/v1/remotes/disconnect" && req.method == "POST") {
            remote_mgr_->disconnect();
            send_json_response(out_fd, 200, "OK",
                               JsonValue(remote_status_to_json(remote_mgr_->status(), false)),
                               stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (remote_mgr_ && req.path == "/v1/remotes/stop-daemon" && req.method == "POST") {
            std::string target;
            if (!req.body.empty()) {
                try {
                    JsonValue bj = JsonValue::parse(req.body);
                    target = bj.at_or_null("name").as_string();
                } catch (...) {}
            }
            if (target.empty()) target = remote_mgr_->active_target();
            std::string serr;
            if (!remote_mgr_->stop_remote_daemon(target, serr)) {
                send_openai_error(out_fd, 500, "Internal Server Error", serr,
                                  "server_error", "remote_stop_failed", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            send_json_response(out_fd, 200, "OK",
                               JsonValue(remote_status_to_json(remote_mgr_->status(), false)),
                               stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (remote_mgr_ && req.path.rfind("/v1/remotes/", 0) == 0 && req.method == "DELETE") {
            const std::string rname = req.path.substr(std::strlen("/v1/remotes/"));
            std::string rerr;
            if (!remote_mgr_->remove_remote(rname, rerr)) {
                send_openai_error(out_fd, 404, "Not Found", rerr,
                                  "invalid_request_error", "remote_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            send_json_response(out_fd, 200, "OK",
                               JsonValue(remote_status_to_json(remote_mgr_->status(), false)),
                               stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- Transparent Proxy to Remote SSH Tunnel (data-plane routes) ----
        if (remote_mgr_) {
            std::string rtarget, rstep, rerr, rkey;
            RemoteConnState rstate = RemoteConnState::Local;
            uint16_t tport = 0;
            if (remote_mgr_->get_proxy_endpoint(rtarget, rstate, tport, rkey, rstep, rerr)) {
                if (rstate == RemoteConnState::Connected && tport > 0) {
                    proxy_http_to_loopback(in_fd, out_fd, req, tport, rkey, stop_requested_, allowed_cors);
                    break;
                }
                send_openai_error(out_fd, 503, "Service Unavailable",
                                  "Remote '" + rtarget + "' is " + remote_conn_state_name(rstate) +
                                      (rerr.empty() ? (" (" + rstep + ")") : (": " + rerr)),
                                  "server_error", "remote_not_ready", false, allowed_cors);
                break;
            }
        }

        if (req.method == "GET" && req.path == "/v1/catalog") {
            const std::string mdir = get_active_models_dir();
            const auto hw = detect_hardware(mdir);
            const auto recs = recommend_models(hw);
            const std::string body = format_doctor_report(hw, recs, {}, true);
            send_raw_response(out_fd, 200, "OK", "application/json; charset=utf-8", body, stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/setup/status") {
            send_json_response(out_fd, 200, "OK", build_setup_status_json(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/engine/config") {
            send_json_response(out_fd, 200, "OK", build_engine_config_json(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/engine/config") {
            JsonValue body_json;
            try {
                body_json = req.body.empty() ? JsonValue(JsonObject{}) : JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_openai_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            auto lower_str = [](std::string s) {
                std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                return s;
            };
            const EngineLoadOptions cur = registry_.default_load_options_copy();
            uint32_t new_ctx = cur.context_size;
            std::string new_mode = cur.kv_virtual_mode.empty() ? "auto" : lower_str(cur.kv_virtual_mode);
            std::string new_quant = cur.kv_virtual_quant.empty() ? "hq4_0" : lower_str(cur.kv_virtual_quant);
            uint32_t new_hot = cur.kv_virtual_hot_tokens;
            size_t new_max_mib = cur.kv_virtual_max_mib;
            std::string new_dir = cur.kv_virtual_dir;
            uint32_t new_parallel = cur.n_parallel_explicit ? cur.n_parallel : 0u;
            float new_moe_bias = std::clamp(cur.moe_cache_bias, 0.0f, 5.0f);

            if (body_json.contains("context_size")) {
                const JsonValue& v = body_json.at_or_null("context_size");
                if (!v.is_number()) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "context_size must be 0 (auto) or an integer in [2048, 1048576]",
                                      "invalid_request_error", "invalid_context_size", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                const int64_t cs = v.as_int(-1);
                if (!(cs == 0 || (cs >= 2048 && cs <= 1048576))) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "context_size must be 0 (auto) or in [2048, 1048576]",
                                      "invalid_request_error", "invalid_context_size", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_ctx = static_cast<uint32_t>(cs);
            }
            if (body_json.contains("kv_virtual_mode")) {
                const std::string m = lower_str(body_json.at_or_null("kv_virtual_mode").as_string());
                if (m != "auto" && m != "on" && m != "off") {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "kv_virtual_mode must be 'auto', 'on', or 'off'",
                                      "invalid_request_error", "invalid_kv_virtual_mode", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_mode = m;
            }
            if (body_json.contains("kv_virtual_quant")) {
                const std::string q = lower_str(body_json.at_or_null("kv_virtual_quant").as_string());
                if (q != "hq4_0" && q != "q8_0" && q != "asym") {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "kv_virtual_quant must be 'hq4_0', 'q8_0', or 'asym'",
                                      "invalid_request_error", "invalid_kv_virtual_quant", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_quant = q;
            }
            if (body_json.contains("kv_virtual_hot_tokens")) {
                const int64_t ht = body_json.at_or_null("kv_virtual_hot_tokens").as_int(-1);
                if (ht < 64 || ht > 16384) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "kv_virtual_hot_tokens must be in [64, 16384]",
                                      "invalid_request_error", "invalid_kv_virtual_hot_tokens", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_hot = static_cast<uint32_t>(ht);
            }
            if (body_json.contains("kv_virtual_max_mib")) {
                const int64_t mm = body_json.at_or_null("kv_virtual_max_mib").as_int(-1);
                if (mm < 256 || mm > 1048576) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "kv_virtual_max_mib must be in [256, 1048576]",
                                      "invalid_request_error", "invalid_kv_virtual_max_mib", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_max_mib = static_cast<size_t>(mm);
            }
            if (body_json.contains("kv_virtual_dir")) {
                const JsonValue& dv = body_json.at_or_null("kv_virtual_dir");
                if (!dv.is_string()) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "kv_virtual_dir must be a string path (or empty string for default)",
                                      "invalid_request_error", "invalid_kv_virtual_dir", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                std::string dir = dv.as_string();
                auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
                while (!dir.empty() && is_ws(static_cast<unsigned char>(dir.front()))) dir.erase(dir.begin());
                while (!dir.empty() && is_ws(static_cast<unsigned char>(dir.back()))) dir.pop_back();
                if (dir.empty()) {
                    new_dir.clear();
                } else {
                    std::error_code ec;
                    std::filesystem::path dp(dir);
                    std::filesystem::create_directories(dp, ec);
                    if (ec) {
                        send_openai_error(out_fd, 400, "Bad Request",
                                          "Failed to create kv_virtual_dir '" + dir + "': " + ec.message(),
                                          "invalid_request_error", "invalid_kv_virtual_dir", stay_alive, allowed_cors);
                        if (!stay_alive) break;
                        continue;
                    }
                    const std::filesystem::path probe = dp / ".phollama_vkv_probe";
                    {
                        std::ofstream ofs(probe, std::ios::binary | std::ios::trunc);
                        if (!ofs || !(ofs << "ok")) {
                            send_openai_error(out_fd, 400, "Bad Request",
                                              "kv_virtual_dir '" + dir + "' is not writable",
                                              "invalid_request_error", "invalid_kv_virtual_dir", stay_alive, allowed_cors);
                            if (!stay_alive) break;
                            continue;
                        }
                    }
                    std::filesystem::remove(probe, ec);
                    ec.clear();
                    std::filesystem::path canon = std::filesystem::weakly_canonical(dp, ec);
                    new_dir = (!ec && !canon.empty()) ? canon.string() : dir;
                }
            }
            if (body_json.contains("n_parallel")) {
                const JsonValue& pv = body_json.at_or_null("n_parallel");
                if (!pv.is_number()) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "n_parallel must be 0 (auto) or an integer in [1, 16]",
                                      "invalid_request_error", "invalid_n_parallel", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                const int64_t np = pv.as_int(-1);
                if (!(np == 0 || (np >= 1 && np <= 16))) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "n_parallel must be 0 (auto) or in [1, 16]",
                                      "invalid_request_error", "invalid_n_parallel", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_parallel = static_cast<uint32_t>(np);
            }
            if (body_json.contains("moe_cache_routing")) {
                const std::string mr = lower_str(body_json.at_or_null("moe_cache_routing").as_string());
                if (mr != "on" && mr != "off") {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "moe_cache_routing must be 'on' or 'off'",
                                      "invalid_request_error", "invalid_moe_cache_routing", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_moe_bias = (mr == "on") ? 0.30f : 0.0f;
            }
            if (body_json.contains("moe_cache_bias")) {
                const JsonValue& bv = body_json.at_or_null("moe_cache_bias");
                if (!bv.is_number()) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "moe_cache_bias must be a number in [0.0, 5.0]",
                                      "invalid_request_error", "invalid_moe_cache_bias", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                const double b = bv.as_double(-1.0);
                if (b < 0.0 || b > 5.0) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "moe_cache_bias must be in [0.0, 5.0]",
                                      "invalid_request_error", "invalid_moe_cache_bias", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                new_moe_bias = static_cast<float>(b);
            }

            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(active_streams_mutex_);
                busy = !active_streams_.empty();
            }
            if (!busy) {
                for (const auto& eng : registry_.loaded_engines()) {
                    if (eng && eng->telemetry_snapshot().active_slots > 0) {
                        busy = true;
                        break;
                    }
                }
            }
            if (busy) {
                send_openai_error(out_fd, 409, "Conflict",
                                  "Cannot update engine config while generation is active",
                                  "invalid_request_error", "generation_in_progress", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }

            const std::string old_eff_dir =
                cur.kv_virtual_dir.empty() ? (default_user_cache_root() + "/vkv") : cur.kv_virtual_dir;
            const std::string new_eff_dir =
                new_dir.empty() ? (default_user_cache_root() + "/vkv") : new_dir;
            const std::vector<std::string> unloaded = registry_.update_engine_config_and_unload(
                new_ctx, new_mode, new_quant, new_hot, new_max_mib, new_dir, new_parallel, new_moe_bias);
            if (old_eff_dir != new_eff_dir) {
                (void)NvmeKvStore::cleanup_orphaned_files(old_eff_dir);
                (void)NvmeKvStore::cleanup_orphaned_files(new_eff_dir);
            }

            const bool persist = body_json.contains("persist")
                                     ? body_json.at_or_null("persist").as_bool(cfg_.desktop_mode)
                                     : cfg_.desktop_mode;
            if (persist) {
                AppStorageConfig sc = load_app_storage_config();
                sc.context_size = new_ctx;
                sc.kv_virtual_mode = new_mode;
                sc.kv_virtual_quant = new_quant;
                sc.kv_virtual_hot_tokens = new_hot;
                sc.kv_virtual_max_mib = new_max_mib;
                sc.kv_virtual_dir = new_dir;
                sc.n_parallel = new_parallel;
                sc.moe_cache_bias = new_moe_bias;
                std::string serr;
                if (!save_app_storage_config(sc, &serr)) {
                    send_openai_error(out_fd, 500, "Internal Server Error", serr,
                                      "server_error", "config_save_failed", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
            }

            const bool do_reload = body_json.at_or_null("reload").as_bool(false);
            bool reloaded = false;
            if (do_reload) {
                std::string target = body_json.at_or_null("model").as_string();
                if (target.empty() && !unloaded.empty()) target = unloaded.front();
                if (!target.empty() && registry_.has_model(target)) {
                    try {
                        (void)registry_.acquire(target);
                        reloaded = true;
                    } catch (const std::exception& e) {
                        send_openai_error(out_fd, 500, "Internal Server Error",
                                          std::string("Updated config, but failed to reload model: ") + e.what(),
                                          "server_error", "model_reload_failed", stay_alive, allowed_cors);
                        if (!stay_alive) break;
                        continue;
                    }
                }
            }

            JsonValue out_val = build_engine_config_json();
            JsonObject resp = out_val.as_object();
            resp["status"] = "ok";
            resp["reloaded"] = reloaded;
            JsonArray uarr;
            for (const auto& uid : unloaded) uarr.emplace_back(uid);
            resp["unloaded_models"] = std::move(uarr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/storage/volumes") {
            const std::string mdir = get_active_models_dir();
            const AppStorageConfig sc = load_app_storage_config();
            JsonArray varr;
            for (const auto& v : list_storage_volumes(mdir)) {
                varr.emplace_back(storage_volume_to_json(v));
            }
            JsonObject resp;
            resp["models_dir"] = mdir;
            resp["cache_dir"] = sc.cache_dir;
            resp["volumes"] = std::move(varr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/storage/config") {
            JsonValue body_json;
            try {
                body_json = req.body.empty() ? JsonValue(JsonObject{}) : JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            AppStorageConfig sc = load_app_storage_config();
            std::string requested_dir;
            if (body_json.contains("models_dir")) {
                requested_dir = body_json.at_or_null("models_dir").as_string();
                if (!requested_dir.empty()) {
                    std::error_code ec;
                    std::filesystem::path dp(requested_dir);
                    std::filesystem::create_directories(dp, ec);
                    if (ec) {
                        send_openai_error(out_fd, 400, "Bad Request",
                                          "Failed to create models_dir '" + requested_dir + "': " + ec.message(),
                                          "invalid_request_error", "invalid_models_dir", stay_alive, allowed_cors);
                        if (!stay_alive) break;
                        continue;
                    }
                    std::filesystem::path canon = std::filesystem::weakly_canonical(dp, ec);
                    sc.models_dir = (!ec && !canon.empty()) ? canon.string() : requested_dir;
                }
            }
            if (body_json.contains("cache_dir")) {
                const std::string cd = body_json.at_or_null("cache_dir").as_string();
                if (!cd.empty()) {
                    std::error_code ec;
                    std::filesystem::create_directories(cd, ec);
                    if (ec) {
                        send_openai_error(out_fd, 400, "Bad Request",
                                          "Failed to create cache_dir '" + cd + "': " + ec.message(),
                                          "invalid_request_error", "invalid_cache_dir", stay_alive, allowed_cors);
                        if (!stay_alive) break;
                        continue;
                    }
                    sc.cache_dir = cd;
                }
            }
            if (body_json.contains("setup_completed")) {
                sc.setup_completed = body_json.at_or_null("setup_completed").as_bool(sc.setup_completed);
            }
            if (body_json.contains("default_model")) {
                sc.default_model = body_json.at_or_null("default_model").as_string();
            }
            std::string serr;
            if (!save_app_storage_config(sc, &serr)) {
                send_openai_error(out_fd, 500, "Internal Server Error", serr,
                                  "server_error", "config_save_failed", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (!sc.models_dir.empty()) {
                set_active_models_dir(sc.models_dir);
                registry_.scan_directory(sc.models_dir, true);
            }
            send_json_response(out_fd, 200, "OK", build_setup_status_json(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/models/move") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            MoveModelsOptions mopts;
            mopts.src_dir = body_json.at_or_null("src_dir").as_string();
            if (mopts.src_dir.empty()) mopts.src_dir = get_active_models_dir();
            mopts.dst_dir = body_json.at_or_null("dst_dir").as_string();
            if (mopts.dst_dir.empty()) mopts.dst_dir = body_json.at_or_null("to").as_string();
            mopts.model_target = body_json.at_or_null("model").as_string();
            if (mopts.model_target.empty()) mopts.model_target = body_json.at_or_null("name").as_string();
            mopts.move_all = body_json.at_or_null("all").as_bool(false) || (mopts.model_target == "--all");
            if (mopts.model_target == "--all") mopts.model_target.clear();
            mopts.overwrite = body_json.at_or_null("overwrite").as_bool(false);
            mopts.set_default_dir = body_json.at_or_null("set_default").as_bool(false);
            if (body_json.contains("reserve_bytes")) {
                const int64_t rb = body_json.at_or_null("reserve_bytes").as_int(-1);
                if (rb >= 0) mopts.reserve_bytes = static_cast<uint64_t>(rb);
            }
            if (mopts.dst_dir.empty() || (!mopts.move_all && mopts.model_target.empty())) {
                send_openai_error(out_fd, 400, "Bad Request",
                                  "Expected 'dst_dir' and either 'model' or 'all': true",
                                  "invalid_request_error", "invalid_request", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (!mopts.move_all && !mopts.model_target.empty()) {
                RegisteredModelInfo rinfo;
                if (registry_.get_model_info(mopts.model_target, rinfo) && !rinfo.path.empty()) {
                    mopts.model_target = rinfo.path;
                }
            }

            const bool stream = body_json.at_or_null("stream").as_bool(false);
            auto sync_registry_after_move = [&](const MoveModelsResult& mr) {
                const auto existing = registry_.list_models();
                for (const auto& entry : mr.moved) {
                    for (const auto& ex : existing) {
                        std::error_code ec;
                        const auto p_ex = std::filesystem::weakly_canonical(ex.path, ec);
                        const auto p_old = std::filesystem::weakly_canonical(entry.old_path, ec);
                        if (ex.path == entry.old_path || (!ec && p_ex == p_old)) {
                            registry_.unregister_model(ex.id);
                        }
                    }
                    try {
                        registry_.register_model(entry.new_path, "", false);
                    } catch (...) {
                    }
                }
                if (mopts.set_default_dir) {
                    set_active_models_dir(mopts.dst_dir);
                    registry_.scan_directory(mopts.dst_dir, true);
                }
            };

            if (!stream) {
                const MoveModelsResult mr = move_models(mopts);
                if (!mr.ok) {
                    send_openai_error(out_fd, 400, "Bad Request", mr.error,
                                      "invalid_request_error", "move_failed", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                sync_registry_after_move(mr);
                JsonArray marr;
                for (const auto& e : mr.moved) {
                    JsonObject o;
                    o["name"] = e.name;
                    o["old_path"] = e.old_path;
                    o["new_path"] = e.new_path;
                    o["bytes"] = static_cast<int64_t>(e.bytes);
                    o["cross_device"] = e.cross_device;
                    marr.emplace_back(std::move(o));
                }
                JsonObject resp;
                resp["status"] = "ok";
                resp["moved"] = std::move(marr);
                resp["total_bytes"] = static_cast<int64_t>(mr.total_bytes);
                resp["models_dir"] = get_active_models_dir();
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }

            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/x-ndjson\r\n"
                "Connection: close\r\n\r\n";
            if (!write_all(out_fd, hdr)) break;
            const MoveModelsResult mr = move_models(mopts, [&](const MoveModelsProgress& p) {
                JsonObject ev;
                ev["status"] = p.status;
                ev["model"] = p.model_name;
                ev["model_index"] = static_cast<int64_t>(p.model_index);
                ev["model_count"] = static_cast<int64_t>(p.model_count);
                ev["completed"] = static_cast<int64_t>(p.completed_bytes);
                ev["total"] = static_cast<int64_t>(p.total_bytes);
                return write_all(out_fd, JsonValue(std::move(ev)).dump() + "\n");
            });
            if (!mr.ok) {
                JsonObject err;
                err["error"] = mr.error;
                write_all(out_fd, JsonValue(std::move(err)).dump() + "\n");
            } else {
                sync_registry_after_move(mr);
                JsonObject done;
                done["status"] = "done";
                done["moved_count"] = static_cast<int64_t>(mr.moved.size());
                done["total_bytes"] = static_cast<int64_t>(mr.total_bytes);
                done["models_dir"] = get_active_models_dir();
                write_all(out_fd, JsonValue(std::move(done)).dump() + "\n");
            }
            break;
        }

        if (req.method == "POST" && req.path == "/v1/models/select") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string model_id = body_json.at_or_null("model").as_string();
            const bool preload = body_json.at_or_null("preload").as_bool(false);
            if (model_id.empty()) {
                send_openai_error(out_fd, 400, "Bad Request", "Missing 'model'",
                                  "invalid_request_error", "invalid_request", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            try {
                RegisteredModelInfo rinfo;
                std::string resolved_id = model_id;
                bool found = registry_.get_model_info(resolved_id, rinfo);
                if (!found) {
                    std::error_code ec;
                    const auto req_canon = std::filesystem::weakly_canonical(model_id, ec);
                    for (const auto& rm : registry_.list_models()) {
                        std::error_code rec;
                        const auto r_canon = std::filesystem::weakly_canonical(rm.path, rec);
                        if (rm.path == model_id || (!ec && !rec && req_canon == r_canon)) {
                            resolved_id = rm.id;
                            rinfo = rm;
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    std::error_code ec;
                    if (std::filesystem::exists(model_id, ec)) {
                        resolved_id = registry_.register_model(model_id, "", false);
                        found = registry_.get_model_info(resolved_id, rinfo);
                    }
                }
                if (!found) {
                    throw ModelNotFoundError("Model not found: " + model_id);
                }
                std::string arch = rinfo.meta.architecture;
                if (preload) {
                    auto eng = registry_.acquire(resolved_id);
                    arch = eng->metadata().architecture;
                }
                AppStorageConfig sc = load_app_storage_config();
                sc.default_model = resolved_id;
                save_app_storage_config(sc, nullptr);
                JsonObject resp;
                resp["status"] = "ok";
                resp["model"] = resolved_id;
                resp["architecture"] = arch;
                resp["preloaded"] = preload;
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            } catch (const ModelNotFoundError& e) {
                send_openai_error(out_fd, 404, "Not Found", e.what(),
                                  "invalid_request_error", "model_not_found", stay_alive, allowed_cors);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 500, "Internal Server Error", e.what(),
                                  "server_error", "model_load_failed", stay_alive, allowed_cors);
            }
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/cache/clear") {
            clear_all_prefix_caches();
            JsonObject resp;
            resp["status"] = "ok";
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/cancel") {
            std::string target_id;
            if (!req.body.empty()) {
                try {
                    JsonValue bj = JsonValue::parse(req.body);
                    if (bj.is_object()) {
                        target_id = bj.at_or_null("request_id").as_string();
                        if (target_id.empty()) target_id = bj.at_or_null("id").as_string();
                    }
                } catch (...) {
                }
            }
            if (!target_id.empty()) {
                bool found = false;
                {
                    std::lock_guard<std::mutex> lk(active_streams_mutex_);
                    auto it = active_streams_.find(target_id);
                    if (it != active_streams_.end() && it->second.cancel_flag) {
                        it->second.cancel_flag->store(true, std::memory_order_release);
                        found = true;
                    }
                }
                if (!found) {
                    send_openai_error(out_fd, 404, "Not Found",
                                      "Active request not found: " + target_id,
                                      "invalid_request_error", "request_not_found", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                JsonObject resp;
                resp["status"] = "ok";
                resp["request_id"] = target_id;
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            cancel_active_inference();
            JsonObject resp;
            resp["status"] = "ok";
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // F4: list active streaming requests for live <think> interjection.
        if (req.method == "GET" && req.path == "/v1/requests/active") {
            JsonArray arr;
            {
                std::lock_guard<std::mutex> lk(active_streams_mutex_);
                for (const auto& [rid, entry] : active_streams_) {
                    if (!entry.live_control || !entry.live_control->active.load(std::memory_order_acquire)) {
                        continue;
                    }
                    JsonObject obj;
                    obj["request_id"] = rid;
                    obj["model"] = entry.model;
                    obj["in_think"] = entry.live_control->in_think.load(std::memory_order_acquire);
                    obj["think_closed"] = entry.live_control->think_closed.load(std::memory_order_acquire);
                    obj["queued_interjections"] = static_cast<int64_t>(entry.live_control->queued_count.load(std::memory_order_acquire));
                    obj["applied_interjections"] = static_cast<int64_t>(entry.live_control->applied_count.load(std::memory_order_acquire));
                    obj["spliced_tokens"] = static_cast<int64_t>(entry.live_control->spliced_tokens.load(std::memory_order_acquire));
                    arr.emplace_back(std::move(obj));
                }
            }
            JsonObject resp;
            resp["requests"] = std::move(arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // F4: live <think> interjection (KV cache hot-splice without cancelling the SSE stream).
        if (req.method == "POST" && req.path == "/v1/interject") {
            JsonValue bj;
            try {
                bj = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (!bj.is_object()) {
                send_openai_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                  "invalid_request_error", "invalid_request", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::string text = bj.at_or_null("text").as_string();
            if (text.empty()) text = bj.at_or_null("message").as_string();
            if (text.empty()) {
                send_openai_error(out_fd, 400, "Bad Request", "Missing non-empty 'text' field",
                                  "invalid_request_error", "missing_text", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::string target_id = bj.at_or_null("request_id").as_string();
            if (target_id.empty()) target_id = bj.at_or_null("id").as_string();
            const bool raw = bj.at_or_null("raw").as_bool(false);
            const bool close_think = bj.at_or_null("close_think").as_bool(false);
            const bool allow_outside = bj.at_or_null("allow_outside_think").as_bool(false);

            std::shared_ptr<LiveRequestControl> target_lc;
            std::string resolved_id;
            int err_code = 0;
            std::string err_msg;
            {
                std::lock_guard<std::mutex> lk(active_streams_mutex_);
                if (!target_id.empty()) {
                    auto it = active_streams_.find(target_id);
                    if (it == active_streams_.end() || !it->second.live_control) {
                        err_code = 404;
                        err_msg = "Active request not found: " + target_id;
                    } else {
                        target_lc = it->second.live_control;
                        resolved_id = it->first;
                    }
                } else {
                    std::vector<std::pair<std::string, std::shared_ptr<LiveRequestControl>>> cands;
                    std::vector<std::pair<std::string, std::shared_ptr<LiveRequestControl>>> think_cands;
                    for (const auto& [rid, entry] : active_streams_) {
                        if (!entry.live_control || !entry.live_control->active.load(std::memory_order_acquire)) continue;
                        cands.emplace_back(rid, entry.live_control);
                        if (entry.live_control->in_think.load(std::memory_order_acquire)) {
                            think_cands.emplace_back(rid, entry.live_control);
                        }
                    }
                    if (think_cands.size() == 1) {
                        resolved_id = think_cands[0].first;
                        target_lc = think_cands[0].second;
                    } else if (cands.size() == 1) {
                        resolved_id = cands[0].first;
                        target_lc = cands[0].second;
                    } else if (cands.empty()) {
                        err_code = 404;
                        err_msg = "No active streaming request to interject";
                    } else {
                        err_code = 409;
                        err_msg = "Multiple active requests; specify 'request_id'";
                    }
                }
            }
            if (err_code != 0 || !target_lc) {
                send_openai_error(out_fd, err_code ? err_code : 404,
                                  (err_code == 409) ? "Conflict" : "Not Found", err_msg,
                                  "invalid_request_error",
                                  (err_code == 409) ? "ambiguous_request" : "request_not_found",
                                  stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (target_lc->think_closed.load(std::memory_order_acquire) && !allow_outside) {
                send_openai_error(out_fd, 409, "Conflict",
                                  "Thinking block is already closed for request " + resolved_id +
                                      "; set allow_outside_think=true to interject outside <think>",
                                  "invalid_request_error", "think_already_closed", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            target_lc->enqueue(InterjectionItem{text, raw, close_think, allow_outside});
            JsonObject resp;
            resp["status"] = "queued";
            resp["request_id"] = resolved_id;
            resp["queued_interjections"] = static_cast<int64_t>(target_lc->queued_count.load(std::memory_order_acquire));
            resp["in_think"] = target_lc->in_think.load(std::memory_order_acquire);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // F5: idle KVzip compression & workspace prewarm daemon status.
        if (req.method == "GET" && req.path == "/v1/kv/daemon") {
            JsonObject resp;
            resp["enabled"] = cfg_.enable_idle_daemon;
            resp["watcher_active"] = (file_watcher_ && file_watcher_->is_running());
            resp["watcher_backend"] = file_watcher_ ? std::string(file_watcher_->backend_name()) : std::string("none");
            resp["workdir"] = cfg_.tools_workdir;
            resp["retain_ratio"] = static_cast<double>(cfg_.kvzip_retain_ratio);
            resp["min_tokens"] = static_cast<int64_t>(cfg_.kvzip_min_tokens);
            resp["idle_grace_ms"] = static_cast<int64_t>(cfg_.idle_grace_ms);
            resp["compress_runs"] = static_cast<int64_t>(idle_compress_runs_.load(std::memory_order_relaxed));
            resp["cells_saved"] = static_cast<int64_t>(idle_cells_saved_.load(std::memory_order_relaxed));
            resp["bytes_saved"] = static_cast<int64_t>(idle_bytes_saved_.load(std::memory_order_relaxed));
            resp["prewarm_files"] = static_cast<int64_t>(idle_prewarm_files_.load(std::memory_order_relaxed));
            resp["prewarm_chunks"] = static_cast<int64_t>(idle_prewarm_chunks_.load(std::memory_order_relaxed));
            resp["preemptions"] = static_cast<int64_t>(idle_preemptions_.load(std::memory_order_relaxed));
            resp["watcher_events"] = static_cast<int64_t>(watcher_events_.load(std::memory_order_relaxed));
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // F5: on-demand KVzip compression trigger (preemptible if foreground work arrives).
        if (req.method == "POST" && req.path == "/v1/kv/compress") {
            float ratio = cfg_.kvzip_retain_ratio;
            size_t min_toks = cfg_.kvzip_min_tokens;
            std::string req_model;
            if (!req.body.empty()) {
                try {
                    JsonValue bj = JsonValue::parse(req.body);
                    if (bj.is_object()) {
                        if (bj.contains("retain_ratio")) {
                            ratio = static_cast<float>(std::clamp(bj.at_or_null("retain_ratio").as_double(ratio), 0.10, 1.0));
                        }
                        if (bj.contains("min_tokens")) {
                            min_toks = static_cast<size_t>(std::max<int64_t>(32, bj.at_or_null("min_tokens").as_int(static_cast<int64_t>(min_toks))));
                        }
                        req_model = bj.at_or_null("model").as_string();
                    }
                } catch (...) {
                }
            }
            size_t seqs = 0, before = 0, after = 0, saved = 0;
            bool preempted = false;
            auto cancel = std::make_shared<std::atomic<bool>>(false);
            std::vector<std::shared_ptr<InferenceEngine>> targets;
            if (!req_model.empty()) {
                try { targets.push_back(registry_.acquire(req_model)); } catch (...) {}
            } else {
                targets = registry_.loaded_engines();
            }
            for (const auto& eng : targets) {
                if (!eng) continue;
                const IdleKvCompressResult cr = eng->compress_idle_kv(ratio, min_toks, cancel);
                seqs += cr.sequences_compressed;
                before += cr.cells_before;
                after += cr.cells_after;
                saved += cr.bytes_saved;
                preempted = preempted || cr.preempted;
            }
            if (seqs > 0) {
                idle_compress_runs_.fetch_add(seqs, std::memory_order_relaxed);
                if (before > after) idle_cells_saved_.fetch_add(before - after, std::memory_order_relaxed);
                idle_bytes_saved_.fetch_add(saved, std::memory_order_relaxed);
            }
            JsonObject resp;
            resp["status"] = "ok";
            resp["sequences_compressed"] = static_cast<int64_t>(seqs);
            resp["cells_before"] = static_cast<int64_t>(before);
            resp["cells_after"] = static_cast<int64_t>(after);
            resp["bytes_saved"] = static_cast<int64_t>(saved);
            resp["preempted"] = preempted;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // F7: Git-style KV context branching API.
        auto branch_info_to_json = [](const KvBranchSnapshotInfo& info) {
            JsonObject o;
            o["branch_id"] = info.branch_id;
            o["parent_branch"] = info.parent_branch;
            o["model"] = info.model_id;
            o["fork_cursor"] = static_cast<int64_t>(info.fork_cursor);
            o["token_count"] = static_cast<int64_t>(info.token_count);
            o["physical_kv_cells"] = static_cast<int64_t>(info.physical_kv_cells);
            o["resident_in_vram"] = info.resident_in_vram;
            o["seq_id"] = static_cast<int64_t>(info.seq_id);
            return o;
        };

        if (req.method == "GET" && req.path == "/v1/kv/branches") {
            JsonArray arr;
            for (const auto& eng : registry_.loaded_engines()) {
                if (!eng) continue;
                for (const auto& info : eng->kv_branch_list()) {
                    arr.emplace_back(branch_info_to_json(info));
                }
            }
            JsonObject resp;
            resp["branches"] = std::move(arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/kv/branches") {
            JsonValue bj;
            try { bj = JsonValue::parse(req.body); }
            catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::string branch_id = bj.at_or_null("branch_id").as_string();
            if (branch_id.empty()) branch_id = "branch_" + std::to_string(stream_seq_.fetch_add(1));
            std::shared_ptr<InferenceEngine> eng;
            try { eng = registry_.acquire(bj.at_or_null("model").as_string()); }
            catch (const std::exception& e) { send_model_acquire_error(out_fd, e, stay_alive); if (!stay_alive) break; continue; }

            std::vector<uint32_t> toks;
            if (bj.at_or_null("tokens").is_array()) {
                for (const auto& tv : bj.at_or_null("tokens").as_array()) {
                    toks.push_back(static_cast<uint32_t>(tv.as_int(0)));
                }
            } else if (bj.at_or_null("messages").is_array()) {
                std::vector<ChatMessage> msgs;
                for (const auto& item : bj.at_or_null("messages").as_array()) {
                    if (!item.is_object()) continue;
                    msgs.push_back({item.at_or_null("role").as_string_or("user"),
                                    extract_message_text(item.at_or_null("content")),
                                    item.at_or_null("tool_call_id").as_string(), {}});
                }
                const JsonArray tools = normalize_tools_array(bj.at_or_null("tools"));
                const std::string fmt = eng->format_chat(msgs, tools, bj.at_or_null("add_generation_prompt").as_bool(true));
                toks = eng->tokenize(fmt, true);
            } else if (bj.at_or_null("prompt").is_string()) {
                toks = eng->tokenize(bj.at_or_null("prompt").as_string(), true);
            }
            std::string berr;
            if (!eng->kv_branch_create(branch_id, toks, &berr)) {
                send_openai_error(out_fd, 400, "Bad Request", berr, "invalid_request_error", "kv_branch_error", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            KvBranchSnapshotInfo info;
            eng->kv_branch_get(branch_id, info);
            JsonObject resp;
            resp["status"] = "ok";
            resp["branch"] = branch_info_to_json(info);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/kv/branches/fork") {
            JsonValue bj;
            try { bj = JsonValue::parse(req.body); }
            catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string parent_id = bj.at_or_null("parent_branch").as_string();
            std::string child_id = bj.at_or_null("branch_id").as_string();
            if (child_id.empty()) child_id = parent_id + "_fork_" + std::to_string(stream_seq_.fetch_add(1));
            const int64_t at_tok = bj.contains("at_token") ? bj.at_or_null("at_token").as_int(-1) : -1;
            std::shared_ptr<InferenceEngine> eng;
            try { eng = registry_.acquire(bj.at_or_null("model").as_string()); }
            catch (const std::exception& e) { send_model_acquire_error(out_fd, e, stay_alive); if (!stay_alive) break; continue; }

            KvBranchSnapshotInfo p_before, child_info;
            const bool have_parent = eng->kv_branch_get(parent_id, p_before);
            std::string berr;
            if (!eng->kv_branch_fork(parent_id, child_id, at_tok, &child_info, &berr)) {
                send_openai_error(out_fd, 404, "Not Found", berr, "invalid_request_error", "kv_branch_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonObject resp;
            resp["status"] = "ok";
            resp["zero_copy"] = (have_parent && p_before.resident_in_vram && child_info.resident_in_vram);
            resp["branch"] = branch_info_to_json(child_info);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/kv/branches/rewind") {
            JsonValue bj;
            try { bj = JsonValue::parse(req.body); }
            catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string branch_id = bj.at_or_null("branch_id").as_string();
            std::shared_ptr<InferenceEngine> eng;
            try { eng = registry_.acquire(bj.at_or_null("model").as_string()); }
            catch (const std::exception& e) { send_model_acquire_error(out_fd, e, stay_alive); if (!stay_alive) break; continue; }

            KvBranchSnapshotInfo cur_info;
            if (!eng->kv_branch_get(branch_id, cur_info)) {
                send_openai_error(out_fd, 404, "Not Found", "KV branch not found: " + branch_id,
                                  "invalid_request_error", "kv_branch_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            size_t to_token = cur_info.token_count;
            if (bj.contains("to_token")) {
                const int64_t raw_to = bj.at_or_null("to_token").as_int(-1);
                if (raw_to < 0 || static_cast<size_t>(raw_to) > cur_info.token_count) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "to_token (" + std::to_string(raw_to) + ") is out of range [0, " +
                                          std::to_string(cur_info.token_count) + "]",
                                      "invalid_request_error", "kv_branch_rewind_out_of_range",
                                      stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                to_token = static_cast<size_t>(raw_to);
            } else if (bj.contains("drop_tokens")) {
                const int64_t raw_drop = bj.at_or_null("drop_tokens").as_int(-1);
                if (raw_drop < 0) {
                    send_openai_error(out_fd, 400, "Bad Request", "drop_tokens must be >= 0",
                                      "invalid_request_error", "kv_branch_rewind_out_of_range",
                                      stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                const size_t drop = static_cast<size_t>(raw_drop);
                to_token = (cur_info.token_count > drop) ? (cur_info.token_count - drop) : 0;
            } else if (bj.at_or_null("to_fork").as_bool(false)) {
                to_token = cur_info.fork_cursor;
            }
            size_t new_toks = 0;
            std::string berr;
            if (!eng->kv_branch_rewind(branch_id, to_token, &new_toks, &berr)) {
                send_openai_error(out_fd, 400, "Bad Request", berr, "invalid_request_error", "kv_branch_error", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            eng->kv_branch_get(branch_id, cur_info);
            JsonObject resp;
            resp["status"] = "ok";
            resp["token_count"] = static_cast<int64_t>(new_toks);
            resp["branch"] = branch_info_to_json(cur_info);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/kv/branches/squash-merge") {
            JsonValue bj;
            try { bj = JsonValue::parse(req.body); }
            catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string src_id = bj.at_or_null("source_branch").as_string();
            const std::string tgt_id = bj.at_or_null("target_branch").as_string();
            const bool del_src = bj.at_or_null("delete_source").as_bool(true);
            const bool prefill_now = bj.at_or_null("prefill_now").as_bool(true);
            std::shared_ptr<InferenceEngine> eng;
            try { eng = registry_.acquire(bj.at_or_null("model").as_string()); }
            catch (const std::exception& e) { send_model_acquire_error(out_fd, e, stay_alive); if (!stay_alive) break; continue; }

            std::vector<uint32_t> summary_toks;
            if (bj.at_or_null("summary_tokens").is_array()) {
                for (const auto& tv : bj.at_or_null("summary_tokens").as_array()) {
                    summary_toks.push_back(static_cast<uint32_t>(tv.as_int(0)));
                }
            } else {
                const std::string summary = bj.at_or_null("summary").as_string();
                summary_toks = eng->tokenize(summary, false);
            }
            const KvSquashMergeResult mr = eng->kv_branch_squash_merge(
                src_id, tgt_id, summary_toks, del_src, prefill_now);
            if (!mr.ok) {
                send_openai_error(out_fd, 404, "Not Found", mr.error, "invalid_request_error", "kv_branch_merge_error", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonObject resp;
            resp["status"] = "ok";
            resp["source_branch"] = src_id;
            resp["target_branch"] = tgt_id;
            resp["target_cursor_before"] = static_cast<int64_t>(mr.target_cursor_before);
            resp["target_cursor_after"] = static_cast<int64_t>(mr.target_cursor_after);
            resp["spliced_summary_tokens"] = static_cast<int64_t>(mr.spliced_summary_tokens);
            resp["discarded_intermediate_tokens"] = static_cast<int64_t>(mr.discarded_intermediate_tokens);
            resp["recomputed_parent_tokens"] = static_cast<int64_t>(mr.recomputed_parent_tokens);
            resp["source_deleted"] = mr.source_deleted;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "DELETE" && req.path.rfind("/v1/kv/branches/", 0) == 0) {
            const std::string bid = req.path.substr(16);
            bool deleted = false;
            for (const auto& eng : registry_.loaded_engines()) {
                if (eng && eng->kv_branch_delete(bid)) deleted = true;
            }
            if (!deleted) {
                send_openai_error(out_fd, 404, "Not Found", "KV branch not found: " + bid,
                                  "invalid_request_error", "kv_branch_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonObject resp;
            resp["status"] = "ok";
            resp["deleted"] = bid;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/tools") {
            send_json_response(out_fd, 200, "OK", tool_runtime_->list_tools_json(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- Skills catalog & matching ----
        if (req.method == "GET" && req.path == "/v1/skills") {
            send_json_response(out_fd, 200, "OK", skill_catalog_.to_json(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (req.method == "POST" && req.path == "/v1/skills/match") {
            JsonValue bj;
            try {
                bj = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string q = bj.at_or_null("query").as_string();
            const size_t top_k = static_cast<size_t>(std::clamp<int64_t>(bj.at_or_null("top_k").as_int(3), 1, 16));
            auto matches = skill_catalog_.match(q, top_k);
            JsonArray marr;
            for (const auto& m : matches) {
                JsonObject mo;
                mo["id"] = m.skill.id;
                mo["name"] = m.skill.name;
                mo["description"] = m.skill.description;
                mo["score"] = m.score;
                mo["instructions"] = m.skill.instructions;
                marr.emplace_back(std::move(mo));
            }
            JsonObject resp;
            resp["matches"] = std::move(marr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- OpenAI-compatible Image Generation ----
        if (req.method == "POST" && req.path == "/v1/images/generations") {
            JsonValue bj;
            try {
                bj = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            ImageGenRequest ireq;
            ireq.prompt = bj.at_or_null("prompt").as_string();
            ireq.negative_prompt = bj.at_or_null("negative_prompt").as_string();
            if (bj.at_or_null("size").is_string()) {
                uint32_t w = 1024, h = 1024;
                if (parse_image_size(bj.at_or_null("size").as_string(), w, h)) {
                    ireq.width = w;
                    ireq.height = h;
                }
            }
            if (bj.at_or_null("n").is_number()) ireq.n = static_cast<uint32_t>(std::max<int64_t>(1, bj.at_or_null("n").as_int(1)));
            if (bj.at_or_null("seed").is_number()) ireq.seed = bj.at_or_null("seed").as_int(-1);
            if (bj.at_or_null("steps").is_number()) ireq.steps = static_cast<uint32_t>(std::max<int64_t>(1, bj.at_or_null("steps").as_int(0)));
            if (bj.at_or_null("cfg_scale").is_number()) ireq.cfg_scale = static_cast<float>(bj.at_or_null("cfg_scale").as_double(-1.0));
            if (bj.at_or_null("response_format").is_string()) ireq.response_format = bj.at_or_null("response_format").as_string();

            ImageGenResult ires = generate_images_via_subprocess(cfg_.image_gen, ireq);
            if (!ires.ok) {
                const char* st_txt = (ires.http_status == 501) ? "Not Implemented"
                                   : (ires.http_status == 400) ? "Bad Request"
                                   : (ires.http_status == 504) ? "Gateway Timeout"
                                                               : "Internal Server Error";
                send_openai_error(out_fd, ires.http_status, st_txt, ires.error,
                                  "server_error", "image_gen_error", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonArray data;
            for (const auto& item : ires.data) {
                JsonObject o;
                if (!item.b64_json.empty()) o["b64_json"] = item.b64_json;
                if (!item.url.empty()) o["url"] = item.url;
                o["revised_prompt"] = item.revised_prompt;
                o["filename"] = item.filename;
                o["seed"] = item.seed;
                data.emplace_back(std::move(o));
            }
            JsonObject resp;
            resp["created"] = ires.created;
            resp["data"] = std::move(data);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- Generated image artifacts ----
        if (req.method == "GET" && req.path.rfind("/v1/artifacts/", 0) == 0) {
            std::string fname = req.path.substr(std::strlen("/v1/artifacts/"));
            if (!is_valid_artifact_filename(fname)) {
                send_openai_error(out_fd, 400, "Bad Request", "Invalid artifact filename",
                                  "invalid_request_error", "invalid_artifact", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::filesystem::path dir = cfg_.image_gen.output_dir.empty()
                                            ? (std::filesystem::temp_directory_path() / "phollama-images")
                                            : std::filesystem::path(cfg_.image_gen.output_dir);
            std::filesystem::path full = dir / fname;
            std::ifstream ifs(full, std::ios::binary);
            if (!ifs) {
                send_openai_error(out_fd, 404, "Not Found", "Artifact not found",
                                  "invalid_request_error", "not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            send_raw_response(out_fd, 200, "OK", mime_type_for_extension(fname), oss.str(), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- Disk-persisted Sessions CRUD, Branching & Detached Runs (3A) ----
        if (req.method == "GET" && req.path == "/v1/sessions") {
            auto list = session_store_->list_sessions();
            auto active_map = session_run_mgr_ ? session_run_mgr_->active_summaries()
                                               : std::unordered_map<std::string, SessionRunSummary>{};
            std::set<std::string> seen;
            JsonArray arr;
            for (const auto& s : list) {
                seen.insert(s.id);
                JsonObject obj = session_summary_to_json(s);
                auto ait = active_map.find(s.id);
                if (ait != active_map.end()) {
                    obj["run_status"] = session_run_status_name(ait->second.status);
                    obj["active_run_id"] = ait->second.run_id;
                    obj["last_seq"] = static_cast<int64_t>(ait->second.last_seq);
                    obj["updated_at_ms"] = std::max(s.updated_at_ms, ait->second.updated_at_ms);
                } else {
                    obj["run_status"] = "idle";
                    obj["active_run_id"] = "";
                    obj["last_seq"] = static_cast<int64_t>(0);
                }
                arr.emplace_back(std::move(obj));
            }
            for (const auto& kv : active_map) {
                if (seen.count(kv.first)) continue;
                JsonObject obj;
                obj["id"] = kv.first;
                obj["title"] = "Running chat";
                obj["model"] = kv.second.model;
                obj["parent_id"] = "";
                obj["branch_index"] = static_cast<int64_t>(-1);
                obj["created_at_ms"] = kv.second.created_at_ms;
                obj["updated_at_ms"] = kv.second.updated_at_ms;
                obj["message_count"] = static_cast<int64_t>(1);
                obj["run_status"] = session_run_status_name(kv.second.status);
                obj["active_run_id"] = kv.second.run_id;
                obj["last_seq"] = static_cast<int64_t>(kv.second.last_seq);
                arr.emplace_back(std::move(obj));
            }
            JsonObject resp;
            resp["sessions"] = std::move(arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (req.method == "POST" && req.path == "/v1/sessions") {
            JsonValue bj;
            try {
                bj = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            SessionRecord rec = session_record_from_json(bj);
            SessionRecord saved;
            std::string serr;
            if (!session_store_->save_session(std::move(rec), saved, serr)) {
                send_openai_error(out_fd, 400, "Bad Request", serr,
                                  "invalid_request_error", "session_save_failed", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            send_json_response(out_fd, 200, "OK", JsonValue(session_record_to_json(saved)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (req.path.rfind("/v1/sessions/", 0) == 0 && req.path != "/v1/sessions/compact") {
            const std::string rest = req.path.substr(std::strlen("/v1/sessions/"));
            const std::string branch_suf = "/branch";
            const std::string runs_suf = "/runs";
            const std::string runs_cancel_suf = "/runs/cancel";
            const std::string runs_approve_suf = "/runs/approve";
            const std::string events_suf = "/events";

            if (session_run_mgr_ && req.method == "POST" && rest.size() > runs_cancel_suf.size() &&
                rest.compare(rest.size() - runs_cancel_suf.size(), runs_cancel_suf.size(), runs_cancel_suf) == 0) {
                const std::string sid = rest.substr(0, rest.size() - runs_cancel_suf.size());
                std::string run_id;
                if (!req.body.empty()) {
                    try {
                        JsonValue bj = JsonValue::parse(req.body);
                        if (bj.is_object()) run_id = bj.at_or_null("run_id").as_string();
                    } catch (...) {}
                }
                std::string cerr;
                if (!session_run_mgr_->cancel_run(sid, run_id, cerr)) {
                    send_openai_error(out_fd, 404, "Not Found", cerr,
                                      "invalid_request_error", "run_not_found", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                JsonObject resp;
                resp["status"] = "cancelling";
                resp["session_id"] = sid;
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (session_run_mgr_ && req.method == "POST" && rest.size() > runs_approve_suf.size() &&
                rest.compare(rest.size() - runs_approve_suf.size(), runs_approve_suf.size(), runs_approve_suf) == 0) {
                const std::string sid = rest.substr(0, rest.size() - runs_approve_suf.size());
                std::string tc_id;
                bool approved = false;
                try {
                    JsonValue bj = req.body.empty() ? JsonValue(JsonObject{}) : JsonValue::parse(req.body);
                    tc_id = bj.at_or_null("tool_call_id").as_string();
                    approved = bj.at_or_null("approved").as_bool(false);
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                std::string aerr;
                if (!session_run_mgr_->approve_tool_call(sid, tc_id, approved, aerr)) {
                    send_openai_error(out_fd, 409, "Conflict", aerr,
                                      "invalid_request_error", "approval_failed", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                JsonObject resp;
                resp["status"] = "ok";
                resp["approved"] = approved;
                resp["session_id"] = sid;
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (session_run_mgr_ && req.method == "POST" && rest.size() > runs_suf.size() &&
                rest.compare(rest.size() - runs_suf.size(), runs_suf.size(), runs_suf) == 0) {
                const std::string sid = rest.substr(0, rest.size() - runs_suf.size());
                JsonValue bj;
                try {
                    bj = req.body.empty() ? JsonValue(JsonObject{}) : JsonValue::parse(req.body);
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                SessionRunParams rp;
                rp.session_id = sid;
                rp.title = bj.at_or_null("title").as_string();
                rp.model = bj.at_or_null("model").as_string();
                rp.system_prompt = bj.at_or_null("system_prompt").as_string();
                if (bj.at_or_null("messages").is_array()) {
                    rp.has_messages_override = true;
                    rp.messages_override = bj.at_or_null("messages").as_array();
                }
                if (bj.at_or_null("append_user_message").is_object()) {
                    rp.has_append_user_message = true;
                    rp.append_user_message = bj.at_or_null("append_user_message").as_object();
                }
                rp.sampling.mode = cfg_.default_mode;
                rp.sampling.reasoning_budget_tokens = cfg_.default_reasoning_budget;
                rp.sampling.enable_answer_room = cfg_.default_answer_room;
                rp.sampling.answer_room_tokens = cfg_.default_answer_room_tokens;
                rp.sampling.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, bj.at_or_null("max_tokens").as_int(4096)));
                if (bj.contains("temperature")) {
                    rp.has_explicit_temperature = true;
                    rp.sampling.temperature = static_cast<float>(bj.at_or_null("temperature").as_double(rp.sampling.temperature));
                }
                if (bj.contains("top_p")) {
                    rp.has_explicit_top_p = true;
                    rp.sampling.top_p = static_cast<float>(bj.at_or_null("top_p").as_double(rp.sampling.top_p));
                }
                if (bj.contains("top_k")) {
                    rp.has_explicit_top_k = true;
                    rp.sampling.top_k = static_cast<uint32_t>(std::max<int64_t>(0, bj.at_or_null("top_k").as_int(rp.sampling.top_k)));
                }
                if (bj.contains("min_p")) {
                    rp.has_explicit_min_p = true;
                    rp.sampling.min_p = static_cast<float>(bj.at_or_null("min_p").as_double(rp.sampling.min_p));
                }
                if (bj.contains("repeat_penalty")) {
                    rp.has_explicit_repeat_penalty = true;
                    rp.sampling.repeat_penalty = static_cast<float>(bj.at_or_null("repeat_penalty").as_double(rp.sampling.repeat_penalty));
                }
                if (bj.contains("presence_penalty")) {
                    rp.has_explicit_presence_penalty = true;
                    rp.sampling.presence_penalty = static_cast<float>(bj.at_or_null("presence_penalty").as_double(rp.sampling.presence_penalty));
                }
                if (bj.contains("frequency_penalty")) {
                    rp.has_explicit_frequency_penalty = true;
                    rp.sampling.frequency_penalty = static_cast<float>(bj.at_or_null("frequency_penalty").as_double(rp.sampling.frequency_penalty));
                }
                if (bj.contains("reasoning_budget_tokens")) {
                    rp.sampling.reasoning_budget_tokens = static_cast<int32_t>(bj.at_or_null("reasoning_budget_tokens").as_int(-1));
                }
                if (bj.contains("answer_room")) {
                    const JsonValue& ar = bj.at_or_null("answer_room");
                    if (ar.is_bool()) {
                        rp.sampling.enable_answer_room = ar.as_bool(false);
                        if (!rp.sampling.enable_answer_room) rp.sampling.answer_room_tokens = 0;
                    } else if (ar.is_number()) {
                        int64_t n = ar.as_int(0);
                        rp.sampling.enable_answer_room = (n > 0);
                        rp.sampling.answer_room_tokens = (n > 0) ? static_cast<uint32_t>(n) : 0u;
                    }
                }
                if (bj.contains("answer_room_tokens")) {
                    int64_t n = bj.at_or_null("answer_room_tokens").as_int(0);
                    rp.sampling.enable_answer_room = (n > 0);
                    rp.sampling.answer_room_tokens = (n > 0) ? static_cast<uint32_t>(n) : 0u;
                }
                if (bj.contains("seed")) {
                    rp.sampling.seed = static_cast<uint64_t>(std::max<int64_t>(0, bj.at_or_null("seed").as_int(12345)));
                }
                if (bj.contains("soft_thinking")) {
                    rp.sampling.enable_soft_thinking = bj.at_or_null("soft_thinking").as_bool(cfg_.default_soft_thinking);
                }
                rp.auto_compact = bj.at_or_null("x_auto_compact").as_bool(cfg_.auto_compact);
                rp.compaction_reasoning_effort = bj.at_or_null("x_compaction_reasoning_effort").as_string_or(cfg_.compaction_reasoning_effort);
                rp.verify_code = bj.at_or_null("verify_code").as_bool(false);
                rp.tools_enabled = bj.at_or_null("tools_enabled").as_bool(false);
                rp.max_tool_steps = static_cast<uint32_t>(std::clamp<int64_t>(bj.at_or_null("max_tool_steps").as_int(16), 1, 40));
                if (bj.at_or_null("enabled_tools").is_array()) {
                    for (const auto& tv : bj.at_or_null("enabled_tools").as_array()) {
                        if (tv.is_string() && !tv.as_string().empty()) rp.enabled_tools.push_back(tv.as_string());
                    }
                }
                if (bj.at_or_null("tool_policies").is_object()) {
                    for (const auto& kv : bj.at_or_null("tool_policies").as_object()) {
                        if (kv.second.is_string()) rp.tool_policies[kv.first] = kv.second.as_string();
                    }
                }
                SessionRunSummary sum;
                std::string rerr;
                int status_code = 200;
                if (!session_run_mgr_->start_run(std::move(rp), sum, rerr, status_code)) {
                    JsonObject resp;
                    resp["error"] = JsonObject{{"message", rerr}, {"type", "invalid_request_error"}, {"code", status_code == 409 ? "run_already_active" : "run_start_failed"}};
                    if (status_code == 409) {
                        resp["active_run"] = session_run_summary_to_json(sum);
                    }
                    send_json_response(out_fd, status_code, status_code == 409 ? "Conflict" : "Bad Request",
                                       JsonValue(std::move(resp)), stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                JsonObject resp = session_run_summary_to_json(sum);
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (session_run_mgr_ && req.method == "GET" && rest.size() > events_suf.size() &&
                rest.compare(rest.size() - events_suf.size(), events_suf.size(), events_suf) == 0) {
                const std::string sid = rest.substr(0, rest.size() - events_suf.size());
                const std::string run_id = query_param_value(req.query, "run_id");
                const std::string after_s = query_param_value(req.query, "after_seq");
                const uint64_t after_seq = after_s.empty() ? 0 : static_cast<uint64_t>(std::strtoull(after_s.c_str(), nullptr, 10));
                if (session_run_mgr_->stream_events_sse(sid, run_id, after_seq, out_fd, stop_requested_, allowed_cors)) {
                    break;
                }
                // Run aged out of memory: emit a single disk snapshot + run_finished + [DONE] (I3).
                SessionRecord disk_rec;
                if (!session_store_->get_session(sid, disk_rec)) {
                    send_openai_error(out_fd, 404, "Not Found", "Session not found",
                                      "invalid_request_error", "not_found", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream; charset=utf-8\r\n"
                    << "Cache-Control: no-cache\r\n";
                if (!allowed_cors.empty()) {
                    hdr << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                        << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n";
                }
                hdr << "Connection: close\r\n\r\n";
                JsonObject snap;
                snap["seq"] = static_cast<int64_t>(1);
                snap["type"] = "snapshot";
                snap["session_id"] = sid;
                snap["run"] = JsonObject{{"status", "completed"}};
                snap["messages"] = disk_rec.messages;
                JsonObject fin;
                fin["seq"] = static_cast<int64_t>(2);
                fin["type"] = "run_finished";
                fin["session_id"] = sid;
                fin["status"] = "completed";
                std::string body = hdr.str() +
                                   "data: " + JsonValue(std::move(snap)).dump() + "\n\n" +
                                   "data: " + JsonValue(std::move(fin)).dump() + "\n\n" +
                                   "data: [DONE]\n\n";
                (void)write_all(out_fd, body);
                break;
            }
            if (req.method == "POST" && rest.size() > branch_suf.size() &&
                rest.compare(rest.size() - branch_suf.size(), branch_suf.size(), branch_suf) == 0) {
                const std::string src_id = rest.substr(0, rest.size() - branch_suf.size());
                int64_t at_index = -1;
                std::string new_title;
                if (!req.body.empty()) {
                    try {
                        JsonValue bj = JsonValue::parse(req.body);
                        if (bj.is_object()) {
                            at_index = bj.at_or_null("at_index").as_int(-1);
                            new_title = bj.at_or_null("title").as_string();
                        }
                    } catch (...) {
                    }
                }
                SessionRecord branched;
                std::string berr;
                if (!session_store_->branch_session(src_id, at_index, new_title, branched, berr)) {
                    send_openai_error(out_fd, 404, "Not Found", berr,
                                      "invalid_request_error", "branch_failed", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                send_json_response(out_fd, 200, "OK", JsonValue(session_record_to_json(branched)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (req.method == "GET") {
                SessionRecord rec;
                SessionRunSummary active_sum;
                bool has_live = session_run_mgr_ && session_run_mgr_->get_live_session_record(rest, rec, active_sum);
                if (!has_live && !session_store_->get_session(rest, rec)) {
                    send_openai_error(out_fd, 404, "Not Found", "Session not found",
                                      "invalid_request_error", "not_found", stay_alive, allowed_cors);
                    if (!stay_alive) break;
                    continue;
                }
                JsonObject obj = session_record_to_json(rec);
                if (has_live) {
                    obj["active_run"] = session_run_summary_to_json(active_sum);
                } else {
                    obj["active_run"] = JsonValue(nullptr);
                }
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(obj)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (req.method == "DELETE") {
                bool ok = session_store_->delete_session(rest);
                JsonObject resp;
                resp["deleted"] = ok;
                resp["id"] = rest;
                send_json_response(out_fd, ok ? 200 : 404, ok ? "OK" : "Not Found",
                                   JsonValue(std::move(resp)), stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
        }

        // ---- Context Compaction ----
        if (req.method == "POST" && (req.path == "/v1/compact" || req.path == "/v1/sessions/compact")) {
            JsonValue bj;
            try {
                bj = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::string req_model = bj.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            try {
                engine = registry_.acquire(req_model);
            } catch (const std::exception& e) {
                send_model_acquire_error(out_fd, e, stay_alive);
                if (!stay_alive) break;
                continue;
            }
            std::vector<ChatMessage> in_msgs;
            const JsonValue& mval = bj.at_or_null("messages");
            if (mval.is_array()) {
                for (const auto& item : mval.as_array()) {
                    if (!item.is_object()) continue;
                    ChatMessage cm;
                    cm.role = item.at_or_null("role").as_string_or("user");
                    cm.content = extract_message_text(item.at_or_null("content"));
                    in_msgs.push_back(std::move(cm));
                }
            }
            if (in_msgs.empty()) {
                send_openai_error(out_fd, 400, "Bad Request", "'messages' must be a non-empty array",
                                  "invalid_request_error", "invalid_messages", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            size_t keep_recent = static_cast<size_t>(std::clamp<int64_t>(bj.at_or_null("keep_recent").as_int(4), 0, 64));
            std::string effort = bj.at_or_null("reasoning_effort").as_string_or(cfg_.compaction_reasoning_effort);
            uint32_t max_sum_toks = static_cast<uint32_t>(std::clamp<int64_t>(bj.at_or_null("max_summary_tokens").as_int(512), 64, 4096));
            const bool stream_compact = bj.at_or_null("stream").as_bool(false);

            size_t sys_end = 0;
            while (sys_end < in_msgs.size() &&
                   in_msgs[sys_end].role == "system" &&
                   !is_compacted_summary_message(in_msgs[sys_end])) {
                ++sys_end;
            }
            const size_t summarizing_messages = (in_msgs.size() > sys_end + keep_recent)
                                                    ? (in_msgs.size() - keep_recent - sys_end)
                                                    : 0;
            const auto compact_t0 = std::chrono::steady_clock::now();

            auto sanitize_utf8_stream = [](std::string& pending, std::string_view chunk, bool flush) -> std::string {
                pending.append(chunk);
                std::string out;
                out.reserve(pending.size());
                size_t i = 0;
                const size_t n = pending.size();
                while (i < n) {
                    const unsigned char c = static_cast<unsigned char>(pending[i]);
                    if (c < 0x80) {
                        out.push_back(static_cast<char>(c));
                        ++i;
                        continue;
                    }
                    size_t seq_len = 0;
                    if ((c & 0xE0) == 0xC0 && c >= 0xC2) seq_len = 2;
                    else if ((c & 0xF0) == 0xE0) seq_len = 3;
                    else if ((c & 0xF8) == 0xF0 && c <= 0xF4) seq_len = 4;
                    else {
                        out.append("\xEF\xBF\xBD", 3);
                        ++i;
                        continue;
                    }
                    if (i + seq_len > n) {
                        if (!flush) break;
                        out.append("\xEF\xBF\xBD", 3);
                        ++i;
                        continue;
                    }
                    bool valid = true;
                    for (size_t k = 1; k < seq_len; ++k) {
                        if ((static_cast<unsigned char>(pending[i + k]) & 0xC0) != 0x80) {
                            valid = false;
                            break;
                        }
                    }
                    if (valid && seq_len == 3) {
                        const unsigned char c1 = static_cast<unsigned char>(pending[i + 1]);
                        if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) valid = false;
                    } else if (valid && seq_len == 4) {
                        const unsigned char c1 = static_cast<unsigned char>(pending[i + 1]);
                        if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) valid = false;
                    }
                    if (valid) {
                        out.append(pending, i, seq_len);
                        i += seq_len;
                    } else {
                        out.append("\xEF\xBF\xBD", 3);
                        ++i;
                    }
                }
                pending.erase(0, i);
                return out;
            };
            auto sanitize_utf8_full = [&](std::string_view sv) -> std::string {
                std::string p;
                return sanitize_utf8_stream(p, sv, true);
            };

            auto build_compact_done_obj = [&](const std::vector<ChatMessage>& out_msgs,
                                              const std::string& summary,
                                              size_t orig_toks,
                                              size_t comp_toks,
                                              bool did_compact) {
                const double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - compact_t0).count();
                JsonArray out_arr;
                for (const auto& m : out_msgs) {
                    JsonObject mo;
                    mo["role"] = m.role;
                    mo["content"] = sanitize_utf8_full(m.content);
                    out_arr.emplace_back(std::move(mo));
                }
                JsonObject resp;
                resp["messages"] = std::move(out_arr);
                resp["summary"] = sanitize_utf8_full(summary);
                resp["did_compact"] = did_compact;
                resp["reasoning_effort"] = effort;
                resp["original_messages"] = static_cast<int64_t>(in_msgs.size());
                resp["compacted_messages"] = static_cast<int64_t>(out_msgs.size());
                resp["original_tokens"] = static_cast<int64_t>(orig_toks);
                resp["compacted_tokens"] = static_cast<int64_t>(comp_toks);
                resp["elapsed_ms"] = elapsed_ms;
                return resp;
            };

            if (stream_compact) {
                std::ostringstream sse_hdr;
                sse_hdr << "HTTP/1.1 200 OK\r\n"
                        << "Content-Type: text/event-stream; charset=utf-8\r\n"
                        << "Cache-Control: no-cache\r\n";
                if (!allowed_cors.empty()) {
                    sse_hdr << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                            << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n";
                }
                sse_hdr << "Connection: close\r\n\r\n";
                if (!write_all(out_fd, sse_hdr.str())) break;

                auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
                std::mutex sse_mtx;
                std::atomic<bool> first_tok{false};
                std::string utf8_pending;
                auto send_compact_sse = [&](JsonObject obj) -> bool {
                    std::string wire = "data: " + JsonValue(std::move(obj)).dump() + "\n\n";
                    std::lock_guard<std::mutex> lk(sse_mtx);
                    if (!write_all(out_fd, wire)) {
                        cancel_flag->store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                };

                {
                    JsonObject prog;
                    prog["type"] = "progress";
                    prog["stage"] = "summarizing";
                    prog["original_messages"] = static_cast<int64_t>(in_msgs.size());
                    prog["summarizing_messages"] = static_cast<int64_t>(summarizing_messages);
                    prog["keep_recent"] = static_cast<int64_t>(keep_recent);
                    prog["reasoning_effort"] = effort;
                    if (!send_compact_sse(std::move(prog))) break;
                }

                ClientDisconnectWatcher watcher(in_fd, out_fd, cancel_flag, &sse_mtx, &first_tok, true);
                std::vector<ChatMessage> out_msgs;
                std::string summary;
                size_t orig_toks = 0, comp_toks = 0;
                bool did_compact = false;
                bool ok = execute_compaction(
                    engine, in_msgs, keep_recent, effort, max_sum_toks,
                    out_msgs, summary, orig_toks, comp_toks, &did_compact, cancel_flag,
                    [&](std::string_view piece, size_t gen_count) -> bool {
                        first_tok.store(true, std::memory_order_release);
                        std::string clean_piece = sanitize_utf8_stream(utf8_pending, piece, false);
                        JsonObject delta;
                        delta["type"] = "delta";
                        delta["delta"] = std::move(clean_piece);
                        delta["generated_tokens"] = static_cast<int64_t>(gen_count);
                        return send_compact_sse(std::move(delta));
                    });
                watcher.stop();

                const bool cancelled = cancel_flag->load(std::memory_order_acquire);
                if (!ok || cancelled) {
                    JsonObject err_ev;
                    err_ev["type"] = "error";
                    err_ev["error"] = cancelled ? "Compaction cancelled" : "Compaction failed";
                    err_ev["cancelled"] = cancelled;
                    send_compact_sse(std::move(err_ev));
                } else {
                    if (!utf8_pending.empty()) {
                        std::string tail = sanitize_utf8_stream(utf8_pending, "", true);
                        if (!tail.empty()) {
                            JsonObject delta;
                            delta["type"] = "delta";
                            delta["delta"] = std::move(tail);
                            send_compact_sse(std::move(delta));
                        }
                    }
                    JsonObject done_ev = build_compact_done_obj(out_msgs, summary, orig_toks, comp_toks, did_compact);
                    done_ev["type"] = "done";
                    send_compact_sse(std::move(done_ev));
                }
                break;
            }

            std::vector<ChatMessage> out_msgs;
            std::string summary;
            size_t orig_toks = 0, comp_toks = 0;
            bool did_compact = false;
            execute_compaction(engine, in_msgs, keep_recent, effort, max_sum_toks,
                               out_msgs, summary, orig_toks, comp_toks, &did_compact);
            JsonObject resp = build_compact_done_obj(out_msgs, summary, orig_toks, comp_toks, did_compact);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        // ---- Workspace files & generated deliverables sidebar ----
        if (req.method == "GET" && req.path == "/v1/workspace/files") {
            JsonArray files_arr;
            if (!cfg_.tools_workdir.empty()) {
                for (const auto& rel : list_workspace_editable_files(cfg_.tools_workdir, 512, 4 * 1024 * 1024)) {
                    JsonObject f;
                    f["path"] = rel;
                    f["source"] = "workspace";
                    f["kind"] = "file";
                    files_arr.emplace_back(std::move(f));
                }
            }
            std::filesystem::path art_dir = cfg_.image_gen.output_dir.empty()
                                                ? (std::filesystem::temp_directory_path() / "phollama-images")
                                                : std::filesystem::path(cfg_.image_gen.output_dir);
            std::error_code ec;
            if (std::filesystem::exists(art_dir, ec) && std::filesystem::is_directory(art_dir, ec)) {
                for (const auto& de : std::filesystem::directory_iterator(art_dir, ec)) {
                    if (ec || !de.is_regular_file()) continue;
                    std::string fn = de.path().filename().string();
                    if (!is_valid_artifact_filename(fn)) continue;
                    JsonObject f;
                    f["path"] = fn;
                    f["source"] = "artifact";
                    f["kind"] = "image";
                    f["url"] = "/v1/artifacts/" + fn;
                    files_arr.emplace_back(std::move(f));
                }
            }
            JsonObject resp;
            resp["files"] = std::move(files_arr);
            resp["workdir"] = cfg_.tools_workdir;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }
        if (req.method == "GET" && req.path == "/v1/workspace/file") {
            std::string rel = query_param_value(req.query, "path");
            if (rel.empty() || cfg_.tools_workdir.empty()) {
                send_openai_error(out_fd, cfg_.tools_workdir.empty() ? 403 : 400,
                                  cfg_.tools_workdir.empty() ? "Forbidden" : "Bad Request",
                                  cfg_.tools_workdir.empty() ? "Workspace root not configured (--tools-root)" : "Missing query param 'path'",
                                  "invalid_request_error", "workspace_error", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::string content, jerr;
            uint64_t mtime = 0;
            if (!read_workspace_text_file_exact(cfg_.tools_workdir, rel, content, &mtime, jerr, 2 * 1024 * 1024)) {
                send_openai_error(out_fd, 404, "Not Found", jerr,
                                  "invalid_request_error", "workspace_file_error", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            (void)mtime;
            send_raw_response(out_fd, 200, "OK", mime_type_for_extension(rel), content, stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/tools/execute") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_openai_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                  "invalid_request_error", "invalid_request", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            std::string tool_name = body_json.at_or_null("name").as_string();
            if (tool_name.empty()) {
                send_openai_error(out_fd, 400, "Bad Request", "Missing required field 'name'",
                                  "invalid_request_error", "missing_tool_name", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            ToolExecutionResult tres = tool_runtime_->execute_tool(tool_name, body_json.at_or_null("arguments"));
            if (tres.http_status != 200) {
                const char* st_text = (tres.http_status == 403) ? "Forbidden"
                                    : (tres.http_status == 404) ? "Not Found"
                                                                : "Bad Request";
                const char* err_code = (tres.http_status == 403) ? "tool_forbidden"
                                     : (tres.http_status == 404) ? "tool_not_found"
                                                                 : "invalid_tool_arguments";
                send_openai_error(out_fd, tres.http_status, st_text, tres.error,
                                  "invalid_request_error", err_code, stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonObject resp;
            resp["ok"] = tres.ok;
            resp["name"] = tool_name;
            resp["content"] = std::move(tres.content);
            resp["error"] = std::move(tres.error);
            resp["duration_ms"] = tres.duration_ms;
            resp["truncated"] = tres.truncated;
            if (!tres.images.empty()) {
                JsonArray imgs_arr;
                for (const auto& img : tres.images) {
                    JsonObject io;
                    io["mime_type"] = img.mime_type;
                    io["data"] = img.data_base64;
                    imgs_arr.emplace_back(std::move(io));
                }
                resp["images"] = std::move(imgs_arr);
            }
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/mcp/servers") {
            JsonObject resp;
            resp["servers"] = tool_runtime_->list_mcp_servers_json();
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/mcp/servers") {
            if (!cfg_.enable_mcp) {
                send_openai_error(out_fd, 403, "Forbidden", "MCP support is disabled (--no-mcp)",
                                  "invalid_request_error", "mcp_disabled", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            try {
                McpServerStatus st = tool_runtime_->add_mcp_server(body_json);
                JsonObject resp;
                resp["status"] = "ok";
                resp["server"] = server_status_to_json(st);
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            } catch (const std::exception& e) {
                std::string msg = e.what();
                int code = 502;
                const char* st_text = "Bad Gateway";
                if (msg.find("disabled") != std::string::npos) {
                    code = 403;
                    st_text = "Forbidden";
                } else if (msg.find("must ") != std::string::npos || msg.find("requires ") != std::string::npos) {
                    code = 400;
                    st_text = "Bad Request";
                }
                send_openai_error(out_fd, code, st_text, msg,
                                  "invalid_request_error", "mcp_connect_failed", stay_alive, allowed_cors);
            }
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path.rfind("/v1/mcp/servers/", 0) == 0) {
            constexpr std::string_view kPrefix = "/v1/mcp/servers/";
            constexpr std::string_view kSuffix = "/refresh";
            if (req.path.size() > kPrefix.size() + kSuffix.size() &&
                req.path.compare(req.path.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
                std::string sid = req.path.substr(kPrefix.size(), req.path.size() - kPrefix.size() - kSuffix.size());
                if (!sid.empty() && sid.find('/') == std::string::npos) {
                    try {
                        McpServerStatus st = tool_runtime_->refresh_mcp_server(sid);
                        JsonObject resp;
                        resp["status"] = "ok";
                        resp["server"] = server_status_to_json(st);
                        send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                    } catch (const std::exception& e) {
                        std::string msg = e.what();
                        int code = (msg.find("Unknown MCP server") != std::string::npos) ? 404 : 502;
                        const char* st_text = (code == 404) ? "Not Found" : "Bad Gateway";
                        send_openai_error(out_fd, code, st_text, msg,
                                          "invalid_request_error", "mcp_refresh_failed", stay_alive, allowed_cors);
                    }
                    if (!stay_alive) break;
                    continue;
                }
            }
        }

        if (req.method == "DELETE" && req.path.rfind("/v1/mcp/servers/", 0) == 0) {
            constexpr std::string_view kPrefix = "/v1/mcp/servers/";
            std::string sid = req.path.substr(kPrefix.size());
            if (!sid.empty() && sid.find('/') == std::string::npos) {
                if (tool_runtime_->remove_mcp_server(sid)) {
                    JsonObject resp;
                    resp["status"] = "ok";
                    resp["id"] = sid;
                    send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
                } else {
                    send_openai_error(out_fd, 404, "Not Found", "Unknown MCP server id: " + sid,
                                      "invalid_request_error", "mcp_not_found", stay_alive, allowed_cors);
                }
                if (!stay_alive) break;
                continue;
            }
        }

        if (req.method == "GET" && req.path == "/props") {
            RegisteredModelInfo def_info;
            std::string def_id = registry_.default_model_id();
            int64_t n_ctx = 0;
            std::string model_path;
            if (!def_id.empty() && registry_.get_model_info(def_id, def_info)) {
                n_ctx = static_cast<int64_t>(def_info.meta.max_context_tokens);
                model_path = def_info.path;
            }
            JsonObject gen_settings;
            gen_settings["n_ctx"] = n_ctx;
            JsonObject root;
            root["default_generation_settings"] = std::move(gen_settings);
            root["model_alias"] = def_id;
            root["model_path"] = model_path;
            root["total_slots"] = static_cast<int64_t>(1);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            JsonArray data_arr;
            for (const auto& info : registry_.list_models()) {
                data_arr.emplace_back(make_model_entry_json(info));
            }

            JsonObject root;
            root["object"] = "list";
            root["data"] = std::move(data_arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/models/fusion") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            try {
                FusionConfig fcfg = parse_fusion_config_json(body_json);
                EngineLoadOptions mopts = registry_.default_load_options();
                if (!fcfg.dense_quant.empty()) mopts.dense_quant = fcfg.dense_quant;
                if (!fcfg.moe_quant.empty()) mopts.moe_quant = fcfg.moe_quant;
                auto eng = create_registry_fusion_engine(registry_, fcfg, mopts);
                const std::string reg_id = registry_.register_external_engine(eng, fcfg.alias);
                RegisteredModelInfo info;
                registry_.get_model_info(reg_id, info);
                JsonObject resp;
                resp["status"] = "ok";
                resp["id"] = reg_id;
                resp["model"] = make_model_entry_json(info);
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "fusion_create_failed", stay_alive, allowed_cors);
            }
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/models/fusion/delete") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            const std::string del_id = body_json.at_or_null("id").as_string();
            if (del_id.empty() || !registry_.unregister_model(del_id)) {
                send_openai_error(out_fd, 404, "Not Found",
                                  "Model not found: " + del_id,
                                  "invalid_request_error", "model_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonObject resp;
            resp["status"] = "ok";
            resp["deleted"] = del_id;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "DELETE" && req.path.rfind("/v1/models/", 0) == 0) {
            const std::string del_id = req.path.substr(11);
            if (del_id.empty() || !registry_.unregister_model(del_id)) {
                send_openai_error(out_fd, 404, "Not Found",
                                  "The model '" + del_id + "' does not exist",
                                  "invalid_request_error", "model_not_found", stay_alive, allowed_cors);
                if (!stay_alive) break;
                continue;
            }
            JsonObject resp;
            resp["status"] = "ok";
            resp["deleted"] = del_id;
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive, allowed_cors);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path.rfind("/v1/models/", 0) == 0) {
            std::string req_id = req.path.substr(11);
            RegisteredModelInfo info;
            if (!registry_.get_model_info(req_id, info)) {
                send_openai_error(out_fd, 404, "Not Found",
                                  "The model '" + req_id + "' does not exist",
                                  "invalid_request_error", "model_not_found", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            send_json_response(out_fd, 200, "OK", JsonValue(make_model_entry_json(info)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/models/pull" || (cfg_.ollama_compat && req.path == "/api/pull"))) {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            std::string spec = body_json.at_or_null("name").as_string();
            if (spec.empty()) spec = body_json.at_or_null("model").as_string();
            if (spec.empty()) spec = body_json.at_or_null("url").as_string();
            if (spec.empty()) {
                send_openai_error(out_fd, 400, "Bad Request",
                                  "Missing 'name' or 'model' pull specification",
                                  "invalid_request_error", "invalid_request", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            spec = resolve_model_alias(spec);

            PullOptions popts;
            popts.models_dir = get_active_models_dir();
            if (body_json.contains("token")) popts.hf_token = body_json.at_or_null("token").as_string();
            if (body_json.contains("resume")) popts.allow_resume = body_json.at_or_null("resume").as_bool(true);
            bool stream = body_json.at_or_null("stream").as_bool(req.path == "/api/pull");

            if (!stream) {
                try {
                    PullResult pres = pull_model(spec, popts);
                    std::string reg_id = registry_.register_model(pres.saved_path, "", false);
                    JsonObject resp;
                    resp["status"] = "success";
                    resp["model"] = reg_id;
                    resp["filename"] = pres.filename;
                    resp["saved_path"] = pres.saved_path;
                    resp["total"] = static_cast<int64_t>(pres.total_bytes);
                    send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive);
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 500, "Internal Server Error", e.what(),
                                      "server_error", "pull_failed", stay_alive);
                }
                if (!stay_alive) break;
                continue;
            }

            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/x-ndjson\r\n"
                "Connection: close\r\n\r\n";
            if (!write_all(out_fd, hdr)) break;

            uint64_t last_reported = 0;
            try {
                PullResult pres = pull_model(spec, popts, [&](const PullProgress& p) {
                    if (p.status == "downloading" && p.completed_bytes > 0 &&
                        p.total_bytes > 0 && p.completed_bytes < p.total_bytes &&
                        (p.completed_bytes - last_reported) < 1024ULL * 1024ULL) {
                        return true;
                    }
                    last_reported = p.completed_bytes;
                    if (p.status == "success") return true;
                    JsonObject ev;
                    ev["status"] = p.status;
                    ev["digest"] = p.filename;
                    ev["completed"] = static_cast<int64_t>(p.completed_bytes);
                    ev["total"] = static_cast<int64_t>(p.total_bytes);
                    return write_all(out_fd, JsonValue(std::move(ev)).dump() + "\n");
                });
                std::string reg_id = registry_.register_model(pres.saved_path, "", false);
                JsonObject done;
                done["status"] = "success";
                done["model"] = reg_id;
                done["saved_path"] = pres.saved_path;
                done["completed"] = static_cast<int64_t>(pres.total_bytes);
                done["total"] = static_cast<int64_t>(pres.total_bytes);
                write_all(out_fd, JsonValue(std::move(done)).dump() + "\n");
            } catch (const std::exception& e) {
                JsonObject err;
                err["error"] = std::string(e.what());
                write_all(out_fd, JsonValue(std::move(err)).dump() + "\n");
            }
            break;
        }

        if (cfg_.ollama_compat && req.method == "GET" && req.path == "/api/tags") {
            JsonArray arr;
            for (const auto& info : registry_.list_models()) {
                JsonObject details;
                details["family"] = info.meta.architecture;
                details["format"] = info.meta.format;
                details["quantization_level"] = info.meta.quantization;

                std::string tag_name = (info.id.find(':') == std::string::npos) ? (info.id + ":latest") : info.id;
                JsonObject m;
                m["name"] = tag_name;
                m["model"] = tag_name;
                m["size"] = static_cast<int64_t>(info.meta.weight_bytes);
                m["context_length"] = static_cast<int64_t>(info.meta.max_context_tokens);
                m["details"] = std::move(details);
                arr.emplace_back(std::move(m));
            }
            JsonObject root;
            root["models"] = std::move(arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.ollama_compat && req.method == "GET" && req.path == "/api/ps") {
            JsonArray arr;
            for (const auto& info : registry_.list_loaded_models()) {
                JsonObject details;
                details["family"] = info.meta.architecture;
                details["format"] = info.meta.format;
                details["quantization_level"] = info.meta.quantization;

                std::string tag_name = (info.id.find(':') == std::string::npos) ? (info.id + ":latest") : info.id;
                JsonObject m;
                m["name"] = tag_name;
                m["model"] = tag_name;
                m["size"] = static_cast<int64_t>(info.meta.weight_bytes);
                m["context_length"] = static_cast<int64_t>(info.meta.max_context_tokens);
                m["details"] = std::move(details);
                arr.emplace_back(std::move(m));
            }
            JsonObject root;
            root["models"] = std::move(arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.ollama_compat && req.method == "POST" && req.path == "/api/show") {
            std::string req_model;
            if (!req.body.empty()) {
                try {
                    JsonValue bj = JsonValue::parse(req.body);
                    req_model = bj.at_or_null("model").as_string();
                    if (req_model.empty()) req_model = bj.at_or_null("name").as_string();
                } catch (...) {
                }
            }
            RegisteredModelInfo info;
            if (!registry_.get_model_info(req_model, info)) {
                send_openai_error(out_fd, 404, "Not Found",
                                  "Model not found: " + req_model,
                                  "invalid_request_error", "model_not_found", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            JsonObject info_obj;
            info_obj["general.architecture"] = info.meta.architecture;
            info_obj[info.meta.architecture + ".context_length"] = static_cast<int64_t>(info.meta.max_context_tokens);
            JsonArray caps;
            caps.emplace_back("completion");
            caps.emplace_back("tools");
            caps.emplace_back("thinking");

            JsonObject root;
            root["model_info"] = std::move(info_obj);
            root["capabilities"] = std::move(caps);
            root["parameters"] = "num_ctx " + std::to_string(info.meta.max_context_tokens);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "POST" && req.path == "/v1/tokenize") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            std::string req_model = body_json.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            try {
                engine = registry_.acquire(req_model);
            } catch (const std::exception& e) {
                send_model_acquire_error(out_fd, e, stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string text = body_json.at_or_null("text").as_string();
            bool add_bos = body_json.at_or_null("add_bos").as_bool(false);
            auto ids = engine->tokenize(text, add_bos);

            JsonArray tok_arr;
            tok_arr.reserve(ids.size());
            for (uint32_t id : ids) tok_arr.emplace_back(static_cast<int64_t>(id));

            JsonObject root;
            root["model"] = engine->metadata().model_name;
            root["count"] = static_cast<int64_t>(ids.size());
            root["tokens"] = std::move(tok_arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        // =========================================================================
        // Anthropic Messages Token Counting: POST /v1/messages/count_tokens
        // =========================================================================
        if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_anthropic_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                     "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string req_model = body_json.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            try {
                engine = acquire_engine_with_fallback(registry_, req_model, true, cfg_);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 404, "Not Found", e.what(), "not_found_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::vector<ChatMessage> messages;
            JsonArray tools;
            try {
                parse_anthropic_request_payload(body_json, messages, tools);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string prompt_str = engine->format_chat(messages, tools, true);
            auto prompt_ids = engine->tokenize(prompt_str, true);

            JsonObject root;
            root["input_tokens"] = static_cast<int64_t>(prompt_ids.size());
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        // =========================================================================
        // Anthropic Messages API: POST /v1/messages (Claude Code & Anthropic SDKs)
        // =========================================================================
        if (req.method == "POST" && req.path == "/v1/messages") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_anthropic_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                     "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string req_model = body_json.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            try {
                engine = acquire_engine_with_fallback(registry_, req_model, true, cfg_);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 404, "Not Found", e.what(), "not_found_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            const ModelMetadata& mmeta = engine->metadata();
            std::string echoed_model = req_model.empty() ? mmeta.model_name : req_model;

            std::vector<ChatMessage> messages;
            JsonArray tools;
            try {
                parse_anthropic_request_payload(body_json, messages, tools);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            SamplingParams sp = parse_sampling_params(body_json, body_json, cfg_, *engine, /*default_max_tokens=*/4096);
            if (sp.kv_branch_id.empty()) {
                if (auto bit = req.headers.find("x-phollama-kv-branch"); bit != req.headers.end() && !bit->second.empty()) {
                    sp.kv_branch_id = bit->second;
                }
            }
            ScopedCodeVerifier code_ver_scope(parse_code_verifier_options(body_json, cfg_));
            try {
                apply_response_format_and_tools_grammar(body_json, tools, sp, mmeta.tool_call_format, &cfg_);
            } catch (const std::exception& e) {
                send_anthropic_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            ScopedSpecTap spec_scope(tool_runtime_.get(), request_enables_spec_tools(body_json, cfg_) && !tools.empty());
            if (spec_scope.active()) {
                spec_scope.on_complete = [this, engine, &messages, &tools, &sp](const std::string& text, bool opens_think) {
                    schedule_next_turn_kv_pre_prefill(engine, messages, tools, sp, text, opens_think);
                };
            }

            bool stream = body_json.at_or_null("stream").as_bool(false);
            strip_tool_only_media_if_no_vision(messages, engine->supports_vision());
            const std::vector<MediaAttachment> anth_media = collect_all_media(messages);
            const bool is_orch = engine->uses_chat_orchestration();
            std::string prompt_str;
            std::vector<uint32_t> prompt_ids;
            if (!is_orch) {
                prompt_str = engine->format_chat(messages, tools, true);
                prepare_prompt_for_thinking(prompt_str, sp, engine.get());
                prompt_ids = engine->tokenize(prompt_str, true);

                const size_t max_logical_ctx =
                    cfg_.enable_idle_daemon ? (static_cast<size_t>(mmeta.max_context_tokens) * 4u)
                                            : static_cast<size_t>(mmeta.max_context_tokens);
                if (prompt_ids.size() >= max_logical_ctx) {
                    send_anthropic_error(out_fd, 400, "Bad Request",
                                         "Prompt length (" + std::to_string(prompt_ids.size()) +
                                             ") exceeds context window (" +
                                             std::to_string(mmeta.max_context_tokens) + ").",
                                         "invalid_request_error", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            } else {
                sp.prompt_opens_think = false;
            }

            auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count();
            std::string msg_id = "msg_phollama_" + std::to_string(now_ms) + "-" +
                                 std::to_string(stream_seq_.fetch_add(1, std::memory_order_relaxed));
            if (body_json.at_or_null("request_id").is_string() && !body_json.at_or_null("request_id").as_string().empty()) {
                msg_id = body_json.at_or_null("request_id").as_string();
            } else if (auto xit = req.headers.find("x-request-id"); xit != req.headers.end() && !xit->second.empty()) {
                msg_id = xit->second;
            }

            if (!stream) {
                GenerationResult gen;
                bool req_cancelled = false;
                try {
                    gen = !anth_media.empty()
                              ? engine->generate_multimodal(prompt_str, anth_media, sp)
                              : (is_orch
                                     ? run_chat_engine_watched(*engine, messages, tools, sp, in_fd, out_fd, &req_cancelled)
                                     : run_engine_watched(*engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled));
                } catch (const std::exception& e) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 400,
                                             GenerationStats{}, elapsed_ms(), "error", e.what());
                    send_anthropic_error(out_fd, 400, "Bad Request", e.what(), "invalid_request_error", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
                if (req_cancelled) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                             gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                    break;
                }

                std::string parse_input = sp.prompt_opens_think ? ("<think>" + gen.text) : gen.text;
                ParsedAssistantReply parsed = engine->parse_assistant_output(parse_input);

                JsonArray content_blocks;
                if (!parsed.reasoning_content.empty()) {
                    JsonObject tb;
                    tb["type"] = "thinking";
                    tb["thinking"] = parsed.reasoning_content;
                    tb["signature"] = "phollama-thinking-v1";
                    content_blocks.emplace_back(std::move(tb));
                }
                if (!parsed.content.empty() || (parsed.tool_calls.empty() && content_blocks.empty())) {
                    JsonObject txtb;
                    txtb["type"] = "text";
                    txtb["text"] = parsed.content;
                    content_blocks.emplace_back(std::move(txtb));
                }
                for (size_t ti = 0; ti < parsed.tool_calls.size(); ++ti) {
                    const JsonValue& tc = parsed.tool_calls[ti];
                    const JsonValue& fn = tc.at_or_null("function");
                    std::string args_str = fn.at_or_null("arguments").as_string();
                    JsonValue input_json;
                    try {
                        input_json = JsonValue::parse(args_str);
                    } catch (...) {
                        input_json = JsonObject{};
                    }
                    if (!input_json.is_object()) {
                        JsonObject wrap;
                        wrap["value"] = std::move(input_json);
                        input_json = std::move(wrap);
                    }

                    JsonObject tub;
                    tub["type"] = "tool_use";
                    tub["id"] = "toolu_phollama_" + std::to_string(ti);
                    tub["name"] = fn.at_or_null("name").as_string();
                    tub["input"] = std::move(input_json);
                    content_blocks.emplace_back(std::move(tub));
                }

                std::string stop_reason = "end_turn";
                if (!parsed.tool_calls.empty()) {
                    stop_reason = "tool_use";
                } else if (gen.finish_reason == "length") {
                    stop_reason = "max_tokens";
                }

                JsonObject usage;
                usage["input_tokens"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                usage["cache_creation_input_tokens"] = static_cast<int64_t>(0);
                usage["cache_read_input_tokens"] = static_cast<int64_t>(gen.stats.cached_prompt_tokens);
                usage["output_tokens"] = static_cast<int64_t>(gen.stats.completion_tokens);

                JsonObject metrics = make_phollama_metrics_json(gen.stats);
                metrics["resolved_model"] = mmeta.model_name;

                JsonObject root;
                root["id"] = msg_id;
                root["type"] = "message";
                root["role"] = "assistant";
                root["model"] = echoed_model;
                root["content"] = std::move(content_blocks);
                root["stop_reason"] = stop_reason;
                root["stop_sequence"] = nullptr;
                root["usage"] = std::move(usage);
                root["x_phollama_metrics"] = std::move(metrics);

                send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
                record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                         gen.stats, elapsed_ms(), stop_reason);
                if (!stay_alive) break;
                continue;
            }

            // Anthropic Messages SSE stream
            std::ostringstream hdr_oss;
            hdr_oss << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream; charset=utf-8\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "X-Request-Id: " << msg_id << "\r\n";
            if (!allowed_cors.empty()) {
                hdr_oss << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                        << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n"
                        << "Access-Control-Expose-Headers: X-Request-Id\r\n";
            }
            hdr_oss << "Connection: close\r\n\r\n";
            if (!write_all(out_fd, hdr_oss.str())) break;

            if (!sp.cancel_flag) {
                sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
            }
            if (!sp.live_control) {
                sp.live_control = std::make_shared<LiveRequestControl>();
            }
            sp.live_control->in_think.store(sp.prompt_opens_think, std::memory_order_release);
            struct ScopedStreamReg {
                const HttpServer* srv;
                std::string rid;
                ~ScopedStreamReg() { srv->unregister_active_stream(rid); }
            } stream_reg{this, msg_id};
            register_active_stream(msg_id, mmeta.model_name, sp.cancel_flag, sp.live_control);
            std::mutex sse_write_mtx;
            std::atomic<bool> first_token_seen{false};

            auto send_anth_sse = [&](std::string_view ev_name, JsonObject data_obj) -> bool {
                std::string wire = "event: " + std::string(ev_name) + "\ndata: " +
                                   JsonValue(std::move(data_obj)).dump() + "\n\n";
                std::lock_guard<std::mutex> lk(sse_write_mtx);
                if (!write_all(out_fd, wire)) {
                    sp.cancel_flag->store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };

            {
                JsonObject init_usage;
                init_usage["input_tokens"] = static_cast<int64_t>(prompt_ids.size());
                init_usage["cache_creation_input_tokens"] = static_cast<int64_t>(0);
                init_usage["cache_read_input_tokens"] = static_cast<int64_t>(0);
                init_usage["output_tokens"] = static_cast<int64_t>(0);

                JsonObject init_msg;
                init_msg["id"] = msg_id;
                init_msg["type"] = "message";
                init_msg["role"] = "assistant";
                init_msg["model"] = echoed_model;
                init_msg["content"] = JsonArray{};
                init_msg["stop_reason"] = nullptr;
                init_msg["stop_sequence"] = nullptr;
                init_msg["usage"] = std::move(init_usage);

                JsonObject ev;
                ev["type"] = "message_start";
                ev["message"] = std::move(init_msg);
                if (!send_anth_sse("message_start", std::move(ev))) break;
            }

            enum class AnthBlockKind { None, Thinking, Text };
            AnthBlockKind open_block = AnthBlockKind::None;
            int next_block_idx = 0;
            int current_block_idx = -1;
            int emitted_blocks_total = 0;
            int tool_idx = 0;
            bool emitted_tool_use = false;

            auto close_open_block = [&]() -> bool {
                if (open_block == AnthBlockKind::None) return true;
                if (open_block == AnthBlockKind::Thinking) {
                    if (sp.live_control) {
                        sp.live_control->in_think.store(false, std::memory_order_release);
                        sp.live_control->think_closed.store(true, std::memory_order_release);
                    }
                    JsonObject sig_delta;
                    sig_delta["type"] = "signature_delta";
                    sig_delta["signature"] = "phollama-thinking-v1";
                    JsonObject sig_ev;
                    sig_ev["type"] = "content_block_delta";
                    sig_ev["index"] = current_block_idx;
                    sig_ev["delta"] = std::move(sig_delta);
                    if (!send_anth_sse("content_block_delta", std::move(sig_ev))) return false;
                }
                JsonObject stop_ev;
                stop_ev["type"] = "content_block_stop";
                stop_ev["index"] = current_block_idx;
                open_block = AnthBlockKind::None;
                current_block_idx = -1;
                return send_anth_sse("content_block_stop", std::move(stop_ev));
            };

            auto ensure_open_block = [&](AnthBlockKind kind) -> bool {
                if (open_block == kind) return true;
                if (!close_open_block()) return false;
                current_block_idx = next_block_idx++;
                ++emitted_blocks_total;
                open_block = kind;

                JsonObject cb;
                if (kind == AnthBlockKind::Thinking) {
                    cb["type"] = "thinking";
                    cb["thinking"] = "";
                } else {
                    cb["type"] = "text";
                    cb["text"] = "";
                }
                JsonObject start_ev;
                start_ev["type"] = "content_block_start";
                start_ev["index"] = current_block_idx;
                start_ev["content_block"] = std::move(cb);
                return send_anth_sse("content_block_start", std::move(start_ev));
            };

            StreamSection state = sp.prompt_opens_think ? StreamSection::InThink : StreamSection::Normal;
            bool has_tools = !tools.empty();
            bool just_exited_think = false;
            std::string stream_buf;

            auto emit_anth_text = [&](std::string txt) -> bool {
                if (just_exited_think) {
                    size_t i = 0;
                    while (i < txt.size() && (txt[i] == '\n' || txt[i] == '\r')) ++i;
                    if (i > 0) txt.erase(0, i);
                    if (!txt.empty()) just_exited_think = false;
                }
                if (txt.empty()) return true;
                if (!ensure_open_block(AnthBlockKind::Text)) return false;
                JsonObject delta;
                delta["type"] = "text_delta";
                delta["text"] = std::move(txt);
                JsonObject ev;
                ev["type"] = "content_block_delta";
                ev["index"] = current_block_idx;
                ev["delta"] = std::move(delta);
                return send_anth_sse("content_block_delta", std::move(ev));
            };

            auto emit_anth_thinking = [&](std::string txt) -> bool {
                if (txt.empty()) return true;
                if (!ensure_open_block(AnthBlockKind::Thinking)) return false;
                JsonObject delta;
                delta["type"] = "thinking_delta";
                delta["thinking"] = std::move(txt);
                JsonObject ev;
                ev["type"] = "content_block_delta";
                ev["index"] = current_block_idx;
                ev["delta"] = std::move(delta);
                return send_anth_sse("content_block_delta", std::move(ev));
            };

            auto emit_anth_tool = [&](std::string tname, std::string args_json) -> bool {
                if (!close_open_block()) return false;
                int bidx = next_block_idx++;
                ++emitted_blocks_total;

                JsonObject cb;
                cb["type"] = "tool_use";
                cb["id"] = "toolu_phollama_" + std::to_string(tool_idx++);
                cb["name"] = std::move(tname);
                cb["input"] = JsonObject{};

                JsonObject start_ev;
                start_ev["type"] = "content_block_start";
                start_ev["index"] = bidx;
                start_ev["content_block"] = std::move(cb);
                if (!send_anth_sse("content_block_start", std::move(start_ev))) return false;

                JsonObject delta;
                delta["type"] = "input_json_delta";
                delta["partial_json"] = std::move(args_json);
                JsonObject delta_ev;
                delta_ev["type"] = "content_block_delta";
                delta_ev["index"] = bidx;
                delta_ev["delta"] = std::move(delta);
                if (!send_anth_sse("content_block_delta", std::move(delta_ev))) return false;

                JsonObject stop_ev;
                stop_ev["type"] = "content_block_stop";
                stop_ev["index"] = bidx;
                if (!send_anth_sse("content_block_stop", std::move(stop_ev))) return false;

                emitted_tool_use = true;
                return true;
            };

            bool req_cancelled = false;
            auto anth_stream_cb = [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                first_token_seen.store(true, std::memory_order_release);
                stream_buf += piece;
                return process_stream_sections(
                    stream_buf, state, has_tools, /*flush_eof=*/false, just_exited_think,
                    emit_anth_text, emit_anth_thinking, close_open_block, emit_anth_tool);
            };
            GenerationResult gen;
            try {
                if (!anth_media.empty()) {
                    ClientDisconnectWatcher mm_watcher(in_fd, out_fd, sp.cancel_flag, &sse_write_mtx, &first_token_seen, true);
                    gen = engine->generate_multimodal(prompt_str, anth_media, sp, anth_stream_cb);
                    mm_watcher.stop();
                    if (sp.cancel_flag->load(std::memory_order_acquire)) req_cancelled = true;
                } else if (is_orch) {
                    gen = run_chat_engine_watched(
                        *engine, messages, tools, sp, in_fd, out_fd, &req_cancelled,
                        &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                        anth_stream_cb);
                } else {
                    gen = run_engine_watched(
                        *engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled,
                        &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                        anth_stream_cb);
                }
            } catch (const std::exception& e) {
                JsonObject err_inner;
                err_inner["type"] = "api_error";
                err_inner["message"] = std::string(e.what());
                JsonObject err_ev;
                err_ev["type"] = "error";
                err_ev["error"] = std::move(err_inner);
                send_anth_sse("error", std::move(err_ev));
                record_request_telemetry(req.method, req.path, mmeta.model_name, 500,
                                         GenerationStats{}, elapsed_ms(), "error", e.what());
                break;
            }

            if (req_cancelled || sp.cancel_flag->load(std::memory_order_acquire)) {
                record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                         gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                break;
            }

            if (!stream_buf.empty()) {
                process_stream_sections(
                    stream_buf, state, has_tools, /*flush_eof=*/true, just_exited_think,
                    emit_anth_text, emit_anth_thinking, close_open_block, emit_anth_tool);
            }

            if (emitted_blocks_total == 0) {
                ensure_open_block(AnthBlockKind::Text);
            }
            close_open_block();

            std::string stop_reason = "end_turn";
            if (emitted_tool_use) stop_reason = "tool_use";
            else if (gen.finish_reason == "length") stop_reason = "max_tokens";

            {
                JsonObject mdelta;
                mdelta["stop_reason"] = stop_reason;
                mdelta["stop_sequence"] = nullptr;

                JsonObject udelta;
                udelta["output_tokens"] = static_cast<int64_t>(gen.stats.completion_tokens);
                udelta["cache_read_input_tokens"] = static_cast<int64_t>(gen.stats.cached_prompt_tokens);

                JsonObject ev;
                ev["type"] = "message_delta";
                ev["delta"] = std::move(mdelta);
                ev["usage"] = std::move(udelta);
                send_anth_sse("message_delta", std::move(ev));
            }
            record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                     gen.stats, elapsed_ms(), stop_reason);
            {
                JsonObject ev;
                ev["type"] = "message_stop";
                send_anth_sse("message_stop", std::move(ev));
            }
            break;
        }

        // =========================================================================
        // OpenAI Responses API: POST /v1/responses (Codex CLI & OpenAI Responses SDK)
        // =========================================================================
        if (req.method == "POST" && req.path == "/v1/responses") {
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_openai_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                  "invalid_request_error", "invalid_request", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string req_model = body_json.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            if (body_json.contains("fusion") && body_json.at_or_null("fusion").is_object()) {
                try {
                    FusionConfig inline_cfg = parse_fusion_config_json(body_json.at_or_null("fusion"));
                    if (inline_cfg.mode == FusionMode::WeightMerge) {
                        send_openai_error(
                            out_fd, 400, "Bad Request",
                            "Inline per-request 'weight_merge' is not supported; create the merged model once via POST /v1/models/fusion and pass its returned 'id' as 'model'.",
                            "invalid_request_error", "fusion_inline_unsupported", stay_alive);
                        if (!stay_alive) break;
                        continue;
                    }
                    engine = create_registry_fusion_engine(registry_, inline_cfg, registry_.default_load_options());
                    {
                        std::lock_guard<std::mutex> lk(transient_engines_mutex_);
                        transient_engines_.push_back(engine);
                    }
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "fusion_error", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            } else {
                try {
                    engine = registry_.acquire(req_model);
                } catch (const std::exception& e) {
                    send_model_acquire_error(out_fd, e, stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            }
            const ModelMetadata& mmeta = engine->metadata();

            std::vector<ChatMessage> messages;
            JsonArray tools;
            try {
                parse_openai_responses_payload(body_json, messages, tools);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_input", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            SamplingParams sp = parse_sampling_params(body_json, body_json, cfg_, *engine, /*default_max_tokens=*/4096);
            if (sp.kv_branch_id.empty()) {
                if (auto bit = req.headers.find("x-phollama-kv-branch"); bit != req.headers.end() && !bit->second.empty()) {
                    sp.kv_branch_id = bit->second;
                }
            }
            ScopedCodeVerifier code_ver_scope(parse_code_verifier_options(body_json, cfg_));
            try {
                apply_response_format_and_tools_grammar(body_json, tools, sp, mmeta.tool_call_format, &cfg_);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_schema_or_tools", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            ScopedSpecTap spec_scope(tool_runtime_.get(), request_enables_spec_tools(body_json, cfg_) && !tools.empty());
            if (spec_scope.active()) {
                spec_scope.on_complete = [this, engine, &messages, &tools, &sp](const std::string& text, bool opens_think) {
                    schedule_next_turn_kv_pre_prefill(engine, messages, tools, sp, text, opens_think);
                };
            }

            bool stream = body_json.at_or_null("stream").as_bool(false);
            strip_tool_only_media_if_no_vision(messages, engine->supports_vision());
            const std::vector<MediaAttachment> resp_media = collect_all_media(messages);
            const bool is_orch = engine->uses_chat_orchestration();
            std::string prompt_str;
            std::vector<uint32_t> prompt_ids;
            if (!is_orch) {
                prompt_str = engine->format_chat(messages, tools, true);
                prepare_prompt_for_thinking(prompt_str, sp, engine.get());
                prompt_ids = engine->tokenize(prompt_str, true);

                const size_t max_logical_ctx =
                    cfg_.enable_idle_daemon ? (static_cast<size_t>(mmeta.max_context_tokens) * 4u)
                                            : static_cast<size_t>(mmeta.max_context_tokens);
                if (prompt_ids.size() >= max_logical_ctx) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "Prompt length (" + std::to_string(prompt_ids.size()) +
                                          ") exceeds context window (" +
                                          std::to_string(mmeta.max_context_tokens) + ").",
                                      "invalid_request_error", "context_length_exceeded", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            } else {
                sp.prompt_opens_think = false;
            }

            int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count();
            std::string resp_id = "resp_phollama_" + std::to_string(now_ms) + "-" +
                                  std::to_string(stream_seq_.fetch_add(1, std::memory_order_relaxed));
            if (body_json.at_or_null("request_id").is_string() && !body_json.at_or_null("request_id").as_string().empty()) {
                resp_id = body_json.at_or_null("request_id").as_string();
            } else if (auto xit = req.headers.find("x-request-id"); xit != req.headers.end() && !xit->second.empty()) {
                resp_id = xit->second;
            }
            std::string msg_item_id = "msg_phollama_" + std::to_string(now_ms);
            std::string rs_item_id = "rs_phollama_" + std::to_string(now_ms);

            auto build_responses_usage = [](const GenerationStats& st) {
                JsonObject in_det;
                in_det["cached_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);
                JsonObject out_det;
                out_det["reasoning_tokens"] = static_cast<int64_t>(st.thinking_tokens);

                JsonObject u;
                u["input_tokens"] = static_cast<int64_t>(st.prompt_tokens);
                u["input_tokens_details"] = std::move(in_det);
                u["output_tokens"] = static_cast<int64_t>(st.completion_tokens);
                u["output_tokens_details"] = std::move(out_det);
                u["total_tokens"] = static_cast<int64_t>(st.prompt_tokens + st.completion_tokens);
                return u;
            };

            auto build_response_object = [&](const GenerationResult& gen,
                                             const ParsedAssistantReply& parsed,
                                             std::string_view status_str) {
                JsonArray output_arr;
                if (!parsed.reasoning_content.empty()) {
                    JsonObject sum_part;
                    sum_part["type"] = "summary_text";
                    sum_part["text"] = parsed.reasoning_content;
                    JsonArray sum_arr;
                    sum_arr.emplace_back(std::move(sum_part));

                    JsonObject rs_item;
                    rs_item["id"] = rs_item_id;
                    rs_item["type"] = "reasoning";
                    rs_item["summary"] = std::move(sum_arr);
                    output_arr.emplace_back(std::move(rs_item));
                }

                if (!parsed.content.empty() || parsed.tool_calls.empty()) {
                    JsonObject out_txt;
                    out_txt["type"] = "output_text";
                    out_txt["text"] = parsed.content;
                    out_txt["annotations"] = JsonArray{};
                    JsonArray content_arr;
                    content_arr.emplace_back(std::move(out_txt));

                    JsonObject msg_item;
                    msg_item["id"] = msg_item_id;
                    msg_item["type"] = "message";
                    msg_item["status"] = "completed";
                    msg_item["role"] = "assistant";
                    msg_item["content"] = std::move(content_arr);
                    output_arr.emplace_back(std::move(msg_item));
                }

                for (size_t ti = 0; ti < parsed.tool_calls.size(); ++ti) {
                    const JsonValue& tc = parsed.tool_calls[ti];
                    const JsonValue& fn = tc.at_or_null("function");
                    JsonObject fc_item;
                    fc_item["id"] = "fc_phollama_" + std::to_string(ti);
                    fc_item["type"] = "function_call";
                    fc_item["status"] = "completed";
                    fc_item["call_id"] = "call_phollama_" + std::to_string(ti);
                    fc_item["name"] = fn.at_or_null("name").as_string();
                    fc_item["arguments"] = fn.at_or_null("arguments").as_string();
                    output_arr.emplace_back(std::move(fc_item));
                }

                JsonObject root;
                root["id"] = resp_id;
                root["object"] = "response";
                root["created_at"] = created_ts;
                root["status"] = std::string(status_str);
                root["model"] = mmeta.model_name;
                root["output"] = std::move(output_arr);
                root["output_text"] = parsed.content;
                root["usage"] = build_responses_usage(gen.stats);
                root["x_phollama_metrics"] = make_phollama_metrics_json(gen.stats);
                return root;
            };

            if (!stream) {
                GenerationResult gen;
                bool req_cancelled = false;
                try {
                    if (!resp_media.empty()) {
                        if (!sp.cancel_flag) sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
                        ClientDisconnectWatcher mm_watcher(in_fd, out_fd, sp.cancel_flag, nullptr, nullptr, false);
                        gen = engine->generate_multimodal(prompt_str, resp_media, sp);
                        mm_watcher.stop();
                        if (sp.cancel_flag->load(std::memory_order_acquire)) req_cancelled = true;
                    } else if (is_orch) {
                        gen = run_chat_engine_watched(*engine, messages, tools, sp, in_fd, out_fd, &req_cancelled);
                    } else {
                        gen = run_engine_watched(*engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled);
                    }
                } catch (const std::exception& e) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 400,
                                             GenerationStats{}, elapsed_ms(), "error", e.what());
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "generation_failed", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
                if (req_cancelled) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                             gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                    break;
                }

                std::string parse_input = sp.prompt_opens_think ? ("<think>" + gen.text) : gen.text;
                ParsedAssistantReply parsed = engine->parse_assistant_output(parse_input);
                JsonObject root = build_response_object(gen, parsed, "completed");
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
                record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                         gen.stats, elapsed_ms(),
                                         parsed.tool_calls.empty() ? gen.finish_reason : "tool_calls");
                if (!stay_alive) break;
                continue;
            }

            // OpenAI Responses SSE streaming
            std::ostringstream hdr_oss;
            hdr_oss << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream; charset=utf-8\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "X-Request-Id: " << resp_id << "\r\n";
            if (!allowed_cors.empty()) {
                hdr_oss << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                        << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n"
                        << "Access-Control-Expose-Headers: X-Request-Id\r\n";
            }
            hdr_oss << "Connection: close\r\n\r\n";
            if (!write_all(out_fd, hdr_oss.str())) break;

            if (!sp.cancel_flag) {
                sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
            }
            if (!sp.live_control) {
                sp.live_control = std::make_shared<LiveRequestControl>();
            }
            sp.live_control->in_think.store(sp.prompt_opens_think, std::memory_order_release);
            struct ScopedStreamReg {
                const HttpServer* srv;
                std::string rid;
                ~ScopedStreamReg() { srv->unregister_active_stream(rid); }
            } stream_reg{this, resp_id};
            register_active_stream(resp_id, mmeta.model_name, sp.cancel_flag, sp.live_control);
            std::mutex sse_write_mtx;
            std::atomic<bool> first_token_seen{false};

            int seq_num = 0;
            auto send_resp_sse = [&](std::string_view ev_type, JsonObject payload) -> bool {
                std::lock_guard<std::mutex> lk(sse_write_mtx);
                payload["type"] = std::string(ev_type);
                payload["sequence_number"] = seq_num++;
                std::string wire = "event: " + std::string(ev_type) + "\ndata: " +
                                   JsonValue(std::move(payload)).dump() + "\n\n";
                if (!write_all(out_fd, wire)) {
                    sp.cancel_flag->store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };

            {
                JsonObject init_resp;
                init_resp["id"] = resp_id;
                init_resp["object"] = "response";
                init_resp["created_at"] = created_ts;
                init_resp["status"] = "in_progress";
                init_resp["model"] = mmeta.model_name;
                init_resp["output"] = JsonArray{};

                JsonObject ev1;
                ev1["response"] = init_resp;
                if (!send_resp_sse("response.created", std::move(ev1))) break;

                JsonObject ev2;
                ev2["response"] = std::move(init_resp);
                if (!send_resp_sse("response.in_progress", std::move(ev2))) break;
            }

            StreamSection state = sp.prompt_opens_think ? StreamSection::InThink : StreamSection::Normal;
            bool has_tools = !tools.empty();
            bool just_exited_think = false;
            std::string stream_buf;

            int next_out_idx = 0;
            int rs_out_idx = -1;
            int msg_out_idx = -1;
            int fc_count = 0;
            std::string full_reasoning;
            std::string full_text;

            auto ensure_reasoning_item = [&]() -> bool {
                if (rs_out_idx >= 0) return true;
                rs_out_idx = next_out_idx++;
                JsonObject item;
                item["id"] = rs_item_id;
                item["type"] = "reasoning";
                item["summary"] = JsonArray{};
                JsonObject ev;
                ev["output_index"] = rs_out_idx;
                ev["item"] = std::move(item);
                return send_resp_sse("response.output_item.added", std::move(ev));
            };

            auto ensure_message_item = [&]() -> bool {
                if (msg_out_idx >= 0) return true;
                msg_out_idx = next_out_idx++;
                JsonObject item;
                item["id"] = msg_item_id;
                item["type"] = "message";
                item["status"] = "in_progress";
                item["role"] = "assistant";
                item["content"] = JsonArray{};
                JsonObject ev;
                ev["output_index"] = msg_out_idx;
                ev["item"] = std::move(item);
                if (!send_resp_sse("response.output_item.added", std::move(ev))) return false;

                JsonObject part;
                part["type"] = "output_text";
                part["text"] = "";
                part["annotations"] = JsonArray{};
                JsonObject pev;
                pev["item_id"] = msg_item_id;
                pev["output_index"] = msg_out_idx;
                pev["content_index"] = 0;
                pev["part"] = std::move(part);
                return send_resp_sse("response.content_part.added", std::move(pev));
            };

            auto emit_resp_text = [&](std::string txt) -> bool {
                if (just_exited_think) {
                    size_t i = 0;
                    while (i < txt.size() && (txt[i] == '\n' || txt[i] == '\r')) ++i;
                    if (i > 0) txt.erase(0, i);
                    if (!txt.empty()) just_exited_think = false;
                }
                if (txt.empty()) return true;
                if (!ensure_message_item()) return false;
                full_text += txt;
                JsonObject ev;
                ev["item_id"] = msg_item_id;
                ev["output_index"] = msg_out_idx;
                ev["content_index"] = 0;
                ev["delta"] = std::move(txt);
                return send_resp_sse("response.output_text.delta", std::move(ev));
            };

            auto emit_resp_reasoning = [&](std::string txt) -> bool {
                if (txt.empty()) return true;
                if (!ensure_reasoning_item()) return false;
                full_reasoning += txt;
                JsonObject ev;
                ev["item_id"] = rs_item_id;
                ev["output_index"] = rs_out_idx;
                ev["summary_index"] = 0;
                ev["delta"] = std::move(txt);
                return send_resp_sse("response.reasoning_summary_text.delta", std::move(ev));
            };

            auto emit_resp_tool = [&](std::string fn_name, std::string args_str) -> bool {
                int fc_idx = next_out_idx++;
                std::string fc_id = "fc_phollama_" + std::to_string(fc_count);
                std::string call_id = "call_phollama_" + std::to_string(fc_count);
                ++fc_count;

                JsonObject added_item;
                added_item["id"] = fc_id;
                added_item["type"] = "function_call";
                added_item["status"] = "in_progress";
                added_item["call_id"] = call_id;
                added_item["name"] = fn_name;
                added_item["arguments"] = "";

                JsonObject aev;
                aev["output_index"] = fc_idx;
                aev["item"] = std::move(added_item);
                if (!send_resp_sse("response.output_item.added", std::move(aev))) return false;

                JsonObject dev;
                dev["item_id"] = fc_id;
                dev["output_index"] = fc_idx;
                dev["delta"] = args_str;
                if (!send_resp_sse("response.function_call_arguments.delta", std::move(dev))) return false;

                JsonObject done_arg_ev;
                done_arg_ev["item_id"] = fc_id;
                done_arg_ev["output_index"] = fc_idx;
                done_arg_ev["arguments"] = args_str;
                if (!send_resp_sse("response.function_call_arguments.done", std::move(done_arg_ev))) return false;

                JsonObject done_item;
                done_item["id"] = fc_id;
                done_item["type"] = "function_call";
                done_item["status"] = "completed";
                done_item["call_id"] = call_id;
                done_item["name"] = std::move(fn_name);
                done_item["arguments"] = std::move(args_str);

                JsonObject diev;
                diev["output_index"] = fc_idx;
                diev["item"] = std::move(done_item);
                return send_resp_sse("response.output_item.done", std::move(diev));
            };

            auto mark_think_end = [&sp]() {
                if (sp.live_control) {
                    sp.live_control->in_think.store(false, std::memory_order_release);
                    sp.live_control->think_closed.store(true, std::memory_order_release);
                }
                return true;
            };

            bool req_cancelled = false;
            auto resp_stream_cb = [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                first_token_seen.store(true, std::memory_order_release);
                stream_buf += piece;
                return process_stream_sections(
                    stream_buf, state, has_tools, /*flush_eof=*/false, just_exited_think,
                    emit_resp_text, emit_resp_reasoning, mark_think_end, emit_resp_tool);
            };
            GenerationResult gen;
            try {
                if (!resp_media.empty()) {
                    ClientDisconnectWatcher mm_watcher(in_fd, out_fd, sp.cancel_flag, &sse_write_mtx, &first_token_seen, true);
                    gen = engine->generate_multimodal(prompt_str, resp_media, sp, resp_stream_cb);
                    mm_watcher.stop();
                    if (sp.cancel_flag->load(std::memory_order_acquire)) req_cancelled = true;
                } else if (is_orch) {
                    gen = run_chat_engine_watched(
                        *engine, messages, tools, sp, in_fd, out_fd, &req_cancelled,
                        &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                        resp_stream_cb);
                } else {
                    gen = run_engine_watched(
                        *engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled,
                        &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                        resp_stream_cb);
                }
            } catch (const std::exception& e) {
                JsonObject err_ev;
                err_ev["code"] = "server_error";
                err_ev["message"] = std::string(e.what());
                send_resp_sse("error", std::move(err_ev));
                record_request_telemetry(req.method, req.path, mmeta.model_name, 500,
                                         GenerationStats{}, elapsed_ms(), "error", e.what());
                break;
            }

            if (req_cancelled || sp.cancel_flag->load(std::memory_order_acquire)) {
                record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                         gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                break;
            }

            if (!stream_buf.empty()) {
                process_stream_sections(
                    stream_buf, state, has_tools, /*flush_eof=*/true, just_exited_think,
                    emit_resp_text, emit_resp_reasoning, mark_think_end, emit_resp_tool);
            }

            if (rs_out_idx >= 0) {
                JsonObject rdone;
                rdone["item_id"] = rs_item_id;
                rdone["output_index"] = rs_out_idx;
                rdone["summary_index"] = 0;
                rdone["text"] = full_reasoning;
                send_resp_sse("response.reasoning_summary_text.done", std::move(rdone));

                JsonObject sum_part;
                sum_part["type"] = "summary_text";
                sum_part["text"] = full_reasoning;
                JsonArray sum_arr;
                sum_arr.emplace_back(std::move(sum_part));
                JsonObject rs_item;
                rs_item["id"] = rs_item_id;
                rs_item["type"] = "reasoning";
                rs_item["summary"] = std::move(sum_arr);
                JsonObject idone;
                idone["output_index"] = rs_out_idx;
                idone["item"] = std::move(rs_item);
                send_resp_sse("response.output_item.done", std::move(idone));
            }

            if (msg_out_idx >= 0) {
                JsonObject tdone;
                tdone["item_id"] = msg_item_id;
                tdone["output_index"] = msg_out_idx;
                tdone["content_index"] = 0;
                tdone["text"] = full_text;
                send_resp_sse("response.output_text.done", std::move(tdone));

                JsonObject out_txt;
                out_txt["type"] = "output_text";
                out_txt["text"] = full_text;
                out_txt["annotations"] = JsonArray{};

                JsonObject pdone;
                pdone["item_id"] = msg_item_id;
                pdone["output_index"] = msg_out_idx;
                pdone["content_index"] = 0;
                pdone["part"] = out_txt;
                send_resp_sse("response.content_part.done", std::move(pdone));

                JsonArray content_arr;
                content_arr.emplace_back(std::move(out_txt));
                JsonObject msg_item;
                msg_item["id"] = msg_item_id;
                msg_item["type"] = "message";
                msg_item["status"] = "completed";
                msg_item["role"] = "assistant";
                msg_item["content"] = std::move(content_arr);

                JsonObject idone;
                idone["output_index"] = msg_out_idx;
                idone["item"] = std::move(msg_item);
                send_resp_sse("response.output_item.done", std::move(idone));
            }

            std::string parse_input = sp.prompt_opens_think ? ("<think>" + gen.text) : gen.text;
            ParsedAssistantReply final_parsed = engine->parse_assistant_output(parse_input);
            record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                     gen.stats, elapsed_ms(),
                                     final_parsed.tool_calls.empty() ? gen.finish_reason : "tool_calls");
            JsonObject final_resp = build_response_object(gen, final_parsed, "completed");
            JsonObject comp_ev;
            comp_ev["response"] = std::move(final_resp);
            send_resp_sse("response.completed", std::move(comp_ev));
            break;
        }

        if (req.method == "POST" &&
            (req.path == "/v1/completions" || (cfg_.ollama_compat && req.path == "/api/generate"))) {
            bool is_ollama_gen = (req.path == "/api/generate");
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_openai_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                  "invalid_request_error", "invalid_request", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string req_model = body_json.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            if (body_json.contains("fusion") && body_json.at_or_null("fusion").is_object()) {
                try {
                    FusionConfig inline_cfg = parse_fusion_config_json(body_json.at_or_null("fusion"));
                    if (inline_cfg.mode == FusionMode::WeightMerge) {
                        send_openai_error(
                            out_fd, 400, "Bad Request",
                            "Inline per-request 'weight_merge' is not supported; create the merged model once via POST /v1/models/fusion and pass its returned 'id' as 'model'.",
                            "invalid_request_error", "fusion_inline_unsupported", stay_alive);
                        if (!stay_alive) break;
                        continue;
                    }
                    engine = create_registry_fusion_engine(registry_, inline_cfg, registry_.default_load_options());
                    {
                        std::lock_guard<std::mutex> lk(transient_engines_mutex_);
                        transient_engines_.push_back(engine);
                    }
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "fusion_error", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            } else {
                try {
                    engine = registry_.acquire(req_model);
                } catch (const std::exception& e) {
                    send_model_acquire_error(out_fd, e, stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            }
            const ModelMetadata& mmeta = engine->metadata();

            std::string prompt = body_json.at_or_null("prompt").as_string();
            const JsonValue& opts = is_ollama_gen ? body_json.at_or_null("options") : body_json;
            SamplingParams sp = parse_sampling_params(body_json, opts, cfg_, *engine);
            if (sp.kv_branch_id.empty()) {
                if (auto bit = req.headers.find("x-phollama-kv-branch"); bit != req.headers.end() && !bit->second.empty()) {
                    sp.kv_branch_id = bit->second;
                }
            }
            prepare_prompt_for_thinking(prompt, sp, engine.get());
            bool stream = body_json.at_or_null("stream").as_bool(is_ollama_gen);

            std::vector<uint32_t> prompt_ids = engine->tokenize(prompt, true);
            const size_t max_logical_ctx =
                cfg_.enable_idle_daemon ? (static_cast<size_t>(mmeta.max_context_tokens) * 4u)
                                        : static_cast<size_t>(mmeta.max_context_tokens);
            if (prompt_ids.size() >= max_logical_ctx) {
                send_openai_error(out_fd, 400, "Bad Request",
                                  "Prompt length (" + std::to_string(prompt_ids.size()) +
                                      ") exceeds context window (" +
                                      std::to_string(mmeta.max_context_tokens) + ").",
                                  "invalid_request_error", "context_length_exceeded", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            std::string completion_id = "cmpl-phollama-" + std::to_string(created_ts);

            if (is_ollama_gen) {
                if (!stream) {
                    bool req_cancelled = false;
                    GenerationResult gen = run_engine_watched(*engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled);
                    if (req_cancelled) {
                        record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                                 gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                        break;
                    }
                    JsonObject resp;
                    resp["model"] = mmeta.model_name;
                    resp["response"] = gen.text;
                    resp["done"] = true;
                    resp["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                    resp["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                    send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive);
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                             gen.stats, elapsed_ms(), gen.finish_reason);
                    if (!stay_alive) break;
                    continue;
                }

                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/x-ndjson\r\n"
                    "Connection: close\r\n\r\n";
                if (!write_all(out_fd, hdr)) break;
                if (!sp.cancel_flag) {
                    sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
                }
                bool req_cancelled = false;
                GenerationResult gen = run_engine_watched(
                    *engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled,
                    nullptr, nullptr, false,
                    [&](uint32_t, std::string_view piece) {
                    JsonObject chunk;
                    chunk["model"] = mmeta.model_name;
                    chunk["response"] = std::string(piece);
                    chunk["done"] = false;
                    if (!write_all(out_fd, JsonValue(std::move(chunk)).dump() + "\n")) {
                        sp.cancel_flag->store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                });
                if (req_cancelled || sp.cancel_flag->load(std::memory_order_acquire)) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                             gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                    break;
                }
                JsonObject done_obj;
                done_obj["model"] = mmeta.model_name;
                done_obj["response"] = "";
                done_obj["done"] = true;
                done_obj["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                done_obj["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                write_all(out_fd, JsonValue(std::move(done_obj)).dump() + "\n");
                record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                         gen.stats, elapsed_ms(), gen.finish_reason);
                break;
            }

            if (!stream) {
                bool req_cancelled = false;
                GenerationResult gen = run_engine_watched(*engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled);
                if (req_cancelled) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                             gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                    break;
                }
                JsonObject choice;
                choice["index"] = 0;
                choice["text"] = gen.text;
                choice["finish_reason"] = gen.finish_reason;
                JsonArray choices;
                choices.emplace_back(std::move(choice));

                JsonObject root;
                root["id"] = completion_id;
                root["object"] = "text_completion";
                root["created"] = created_ts;
                root["model"] = mmeta.model_name;
                root["choices"] = std::move(choices);
                root["usage"] = make_usage_json(gen.stats);
                root["x_phollama_metrics"] = make_phollama_metrics_json(gen.stats);
                if (mmeta.is_photon) {
                    root["x_photon_metrics"] = make_photon_metrics_json(gen.stats);
                }
                send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
                record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                         gen.stats, elapsed_ms(), gen.finish_reason);
                if (!stay_alive) break;
                continue;
            }

            std::ostringstream sse_hdr;
            sse_hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream; charset=utf-8\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "X-Request-Id: " << completion_id << "\r\n";
            if (!allowed_cors.empty()) {
                sse_hdr << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                        << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n"
                        << "Access-Control-Expose-Headers: X-Request-Id\r\n";
            }
            sse_hdr << "Connection: close\r\n\r\n";
            if (!write_all(out_fd, sse_hdr.str())) break;

            if (!sp.cancel_flag) {
                sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
            }
            if (!sp.live_control) {
                sp.live_control = std::make_shared<LiveRequestControl>();
            }
            sp.live_control->in_think.store(sp.prompt_opens_think, std::memory_order_release);
            struct ScopedStreamReg {
                const HttpServer* srv;
                std::string rid;
                ~ScopedStreamReg() { srv->unregister_active_stream(rid); }
            } stream_reg{this, completion_id};
            register_active_stream(completion_id, mmeta.model_name, sp.cancel_flag, sp.live_control);
            std::mutex sse_write_mtx;
            std::atomic<bool> first_token_seen{false};

            auto send_cmpl_chunk = [&](const std::string& text, const JsonValue& finish_reason,
                                       const JsonValue& usage_val = JsonValue(nullptr)) -> bool {
                JsonArray choices;
                if (!text.empty() || !finish_reason.is_null()) {
                    JsonObject c;
                    c["index"] = 0;
                    c["text"] = text;
                    c["finish_reason"] = finish_reason;
                    choices.emplace_back(std::move(c));
                }
                JsonObject ev;
                ev["id"] = completion_id;
                ev["object"] = "text_completion";
                ev["created"] = created_ts;
                ev["model"] = mmeta.model_name;
                ev["choices"] = std::move(choices);
                if (!usage_val.is_null()) ev["usage"] = usage_val;
                std::lock_guard<std::mutex> lk(sse_write_mtx);
                if (!write_all(out_fd, "data: " + JsonValue(std::move(ev)).dump() + "\n\n")) {
                    sp.cancel_flag->store(true, std::memory_order_release);
                    return false;
                }
                return true;
            };

            bool req_cancelled = false;
            GenerationResult gen = run_engine_watched(
                *engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled,
                &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                first_token_seen.store(true, std::memory_order_release);
                return send_cmpl_chunk(std::string(piece), JsonValue(nullptr));
            });
            if (req_cancelled || sp.cancel_flag->load(std::memory_order_acquire)) break;
            send_cmpl_chunk("", JsonValue(gen.finish_reason), JsonValue(make_usage_json(gen.stats)));
            record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                     gen.stats, elapsed_ms(), gen.finish_reason);
            write_all(out_fd, "data: [DONE]\n\n");
            break;
        }

        if (req.method == "POST" && (req.path == "/v1/chat/completions" || (cfg_.ollama_compat && req.path == "/api/chat"))) {
            bool is_ollama_chat = (req.path == "/api/chat");
            JsonValue body_json;
            try {
                body_json = JsonValue::parse(req.body);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_json", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            if (!body_json.is_object()) {
                send_openai_error(out_fd, 400, "Bad Request", "Request body must be a JSON object",
                                  "invalid_request_error", "invalid_request", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string req_model = body_json.at_or_null("model").as_string();
            std::shared_ptr<InferenceEngine> engine;
            if (body_json.contains("fusion") && body_json.at_or_null("fusion").is_object()) {
                try {
                    FusionConfig inline_cfg = parse_fusion_config_json(body_json.at_or_null("fusion"));
                    if (inline_cfg.mode == FusionMode::WeightMerge) {
                        send_openai_error(
                            out_fd, 400, "Bad Request",
                            "Inline per-request 'weight_merge' is not supported; create the merged model once via POST /v1/models/fusion and pass its returned 'id' as 'model'.",
                            "invalid_request_error", "fusion_inline_unsupported", stay_alive);
                        if (!stay_alive) break;
                        continue;
                    }
                    engine = create_registry_fusion_engine(registry_, inline_cfg, registry_.default_load_options());
                    {
                        std::lock_guard<std::mutex> lk(transient_engines_mutex_);
                        transient_engines_.push_back(engine);
                    }
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "fusion_error", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            } else {
                try {
                    engine = registry_.acquire(req_model);
                } catch (const std::exception& e) {
                    send_model_acquire_error(out_fd, e, stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            }
            const ModelMetadata& mmeta = engine->metadata();

            const JsonValue& msgs_val = body_json.at_or_null("messages");
            if (!msgs_val.is_array() || msgs_val.as_array().empty()) {
                send_openai_error(out_fd, 400, "Bad Request", "'messages' must be a non-empty array",
                                  "invalid_request_error", "invalid_messages", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::vector<ChatMessage> messages;
            std::vector<MediaAttachment> collected_media;
            std::string last_user_query;
            for (const auto& item : msgs_val.as_array()) {
                if (!item.is_object()) continue;
                ChatMessage cm;
                cm.role = item.at_or_null("role").as_string_or("user");
                if (cm.role == "developer") cm.role = "system";
                cm.content = extract_message_text_and_media(item.at_or_null("content"), &cm.media);
                for (const auto& ma : cm.media) collected_media.push_back(ma);
                if (cm.role == "user") last_user_query = cm.content;
                if (cm.role == "assistant" && item.at_or_null("reasoning_content").is_string()) {
                    std::string rc = item.at_or_null("reasoning_content").as_string();
                    if (!rc.empty()) {
                        cm.content = cm.content.empty()
                            ? ("<think>\n" + rc + "\n</think>")
                            : ("<think>\n" + rc + "\n</think>\n" + cm.content);
                    }
                }
                cm.tool_call_id = item.at_or_null("tool_call_id").as_string();
                if (item.at_or_null("tool_calls").is_array()) {
                    cm.tool_calls = item.at_or_null("tool_calls").as_array();
                }
                messages.push_back(std::move(cm));
            }
            strip_tool_only_media_if_no_vision(messages, engine->supports_vision());
            const std::vector<MediaAttachment> chat_media = collect_all_media(messages);
            const bool has_media = !chat_media.empty();
            const bool use_skills = body_json.at_or_null("x_enable_skills").as_bool(cfg_.auto_skills);
            if (use_skills && skill_catalog_.size() > 0 && !last_user_query.empty()) {
                auto matched_skills = skill_catalog_.match(last_user_query, 3);
                if (!matched_skills.empty()) {
                    std::string inj = skill_catalog_.format_system_injection(matched_skills);
                    if (!messages.empty() && messages.front().role == "system") {
                        messages.front().content += "\n\n" + inj;
                    } else {
                        messages.insert(messages.begin(), {"system", std::move(inj), "", {}, {}});
                    }
                }
            }

            JsonArray tools = normalize_tools_array(body_json.at_or_null("tools"));

            const JsonValue& opts = is_ollama_chat ? body_json.at_or_null("options") : body_json;
            SamplingParams sp = parse_sampling_params(body_json, opts, cfg_, *engine);

            try {
                apply_response_format_and_tools_grammar(body_json, tools, sp, mmeta.tool_call_format, &cfg_);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_schema_or_tools", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            ScopedSpecTap spec_scope(tool_runtime_.get(), request_enables_spec_tools(body_json, cfg_) && !tools.empty());
            if (spec_scope.active()) {
                spec_scope.on_complete = [this, engine, &messages, &tools, &sp](const std::string& text, bool opens_think) {
                    schedule_next_turn_kv_pre_prefill(engine, messages, tools, sp, text, opens_think);
                };
            }

            bool stream = body_json.at_or_null("stream").as_bool(is_ollama_chat);
            bool include_usage_chunk = body_json.at_or_null("stream_options")
                                           .at_or_null("include_usage")
                                           .as_bool(true);

            const bool is_orch = engine->uses_chat_orchestration();
            if (cfg_.enable_computer_use && !messages.empty() && messages.back().role == "user") {
                computer_use::shared_computer_use_driver().reset_turn_cursor_baseline();
            }
            const bool req_auto_compact = body_json.at_or_null("x_auto_compact").as_bool(cfg_.auto_compact);
            const std::string req_compact_effort =
                body_json.at_or_null("x_compaction_reasoning_effort").as_string_or(cfg_.compaction_reasoning_effort);
            bool did_auto_compact = false;
            std::string prompt_str;
            std::vector<uint32_t> prompt_ids;
            if (!is_orch) {
                prompt_str = engine->format_chat(messages, tools, true);
                prepare_prompt_for_thinking(prompt_str, sp, engine.get());
                prompt_ids = engine->tokenize(prompt_str, true);

                if (req_auto_compact && !has_media && mmeta.max_context_tokens > 0 &&
                    static_cast<double>(prompt_ids.size()) >=
                        static_cast<double>(mmeta.max_context_tokens) * static_cast<double>(cfg_.compact_threshold)) {
                    std::vector<ChatMessage> comp_msgs;
                    std::string comp_sum;
                    size_t ot = 0, ct = 0;
                    bool comp_did = false;
                    if (execute_compaction(engine, messages, 4, req_compact_effort, 512,
                                           comp_msgs, comp_sum, ot, ct, &comp_did) &&
                        comp_did && !comp_msgs.empty()) {
                        messages = std::move(comp_msgs);
                        prompt_str = engine->format_chat(messages, tools, true);
                        prepare_prompt_for_thinking(prompt_str, sp, engine.get());
                        prompt_ids = engine->tokenize(prompt_str, true);
                        did_auto_compact = true;
                    }
                }

                const size_t max_logical_ctx =
                    cfg_.enable_idle_daemon ? (static_cast<size_t>(mmeta.max_context_tokens) * 4u)
                                            : static_cast<size_t>(mmeta.max_context_tokens);
                if (!has_media && prompt_ids.size() >= max_logical_ctx) {
                    send_openai_error(out_fd, 400, "Bad Request",
                                      "This session's prompt length (" + std::to_string(prompt_ids.size()) +
                                          ") exceeds the model's maximum context window (" +
                                          std::to_string(mmeta.max_context_tokens) + ").",
                                      "invalid_request_error", "context_length_exceeded", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
            } else {
                sp.prompt_opens_think = false;
            }

            int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            std::string completion_id = "chatcmpl-photon-" + std::to_string(created_ts) + "-" +
                                          std::to_string(stream_seq_.fetch_add(1, std::memory_order_relaxed));
            if (body_json.at_or_null("request_id").is_string() && !body_json.at_or_null("request_id").as_string().empty()) {
                completion_id = body_json.at_or_null("request_id").as_string();
            } else if (auto xit = req.headers.find("x-request-id"); xit != req.headers.end() && !xit->second.empty()) {
                completion_id = xit->second;
            }
            if (sp.kv_branch_id.empty()) {
                if (auto bit = req.headers.find("x-phollama-kv-branch"); bit != req.headers.end() && !bit->second.empty()) {
                    sp.kv_branch_id = bit->second;
                }
            }
            ScopedCodeVerifier code_ver_scope(parse_code_verifier_options(body_json, cfg_));

            if (is_ollama_chat) {
                auto build_ollama_tool_entry = [](const std::string& tname, const std::string& args_json) {
                    JsonObject ofn;
                    ofn["name"] = tname;
                    try {
                        ofn["arguments"] = JsonValue::parse(args_json);
                    } catch (...) {
                        ofn["arguments"] = JsonObject{};
                    }
                    JsonObject otc;
                    otc["function"] = std::move(ofn);
                    return otc;
                };

                if (!stream) {
                    bool req_cancelled = false;
                    GenerationResult gen = is_orch
                                               ? run_chat_engine_watched(*engine, messages, tools, sp, in_fd, out_fd, &req_cancelled)
                                               : run_engine_watched(*engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled);
                    if (req_cancelled) {
                        record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                                 gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                        break;
                    }
                    std::string parse_input = sp.prompt_opens_think ? ("<think>" + gen.text) : gen.text;
                    ParsedAssistantReply parsed = engine->parse_assistant_output(parse_input);
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = parsed.content;
                    if (!parsed.reasoning_content.empty()) {
                        msg["thinking"] = parsed.reasoning_content;
                    }
                    if (!parsed.tool_calls.empty()) {
                        JsonArray ollama_tcs;
                        for (const auto& tc : parsed.tool_calls) {
                            const JsonValue& fn = tc.at_or_null("function");
                            ollama_tcs.emplace_back(build_ollama_tool_entry(
                                fn.at_or_null("name").as_string(),
                                fn.at_or_null("arguments").as_string()));
                        }
                        msg["tool_calls"] = std::move(ollama_tcs);
                        gen.finish_reason = "tool_calls";
                    }
                    JsonObject resp;
                    resp["model"] = mmeta.model_name;
                    resp["message"] = std::move(msg);
                    resp["done"] = true;
                    resp["done_reason"] = gen.finish_reason;
                    resp["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                    resp["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                    send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive);
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                             gen.stats, elapsed_ms(), gen.finish_reason);
                    if (!stay_alive) break;
                    continue;
                }

                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/x-ndjson\r\n"
                    "Connection: close\r\n\r\n";
                if (!write_all(out_fd, hdr)) break;
                if (!sp.cancel_flag) {
                    sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
                }

                StreamSection state = sp.prompt_opens_think ? StreamSection::InThink : StreamSection::Normal;
                bool has_tools = !tools.empty();
                bool just_exited_think = false;
                std::string stream_buf;
                bool emitted_any_tool_call = false;

                auto send_ollama_msg = [&](JsonObject msg) -> bool {
                    JsonObject chunk;
                    chunk["model"] = mmeta.model_name;
                    chunk["message"] = std::move(msg);
                    chunk["done"] = false;
                    if (!write_all(out_fd, JsonValue(std::move(chunk)).dump() + "\n")) {
                        sp.cancel_flag->store(true, std::memory_order_release);
                        return false;
                    }
                    return true;
                };
                auto emit_ollama_text = [&](std::string txt) -> bool {
                    if (just_exited_think) {
                        size_t i = 0;
                        while (i < txt.size() && (txt[i] == '\n' || txt[i] == '\r')) ++i;
                        if (i > 0) txt.erase(0, i);
                        if (!txt.empty()) just_exited_think = false;
                    }
                    if (txt.empty()) return true;
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = std::move(txt);
                    return send_ollama_msg(std::move(msg));
                };
                auto emit_ollama_think = [&](std::string txt) -> bool {
                    if (txt.empty()) return true;
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = "";
                    msg["thinking"] = std::move(txt);
                    return send_ollama_msg(std::move(msg));
                };
                auto emit_ollama_tool = [&](std::string tname, std::string args_json) -> bool {
                    JsonArray ollama_tcs;
                    ollama_tcs.emplace_back(build_ollama_tool_entry(tname, args_json));
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = "";
                    msg["tool_calls"] = std::move(ollama_tcs);
                    emitted_any_tool_call = true;
                    return send_ollama_msg(std::move(msg));
                };
                auto mark_think_end = [&sp]() {
                    if (sp.live_control) {
                        sp.live_control->in_think.store(false, std::memory_order_release);
                        sp.live_control->think_closed.store(true, std::memory_order_release);
                    }
                    return true;
                };

                bool req_cancelled = false;
                auto ollama_stream_cb = [&](uint32_t, std::string_view piece) {
                    if (piece.empty()) return true;
                    stream_buf += piece;
                    return process_stream_sections(
                        stream_buf, state, has_tools, /*flush_eof=*/false, just_exited_think,
                        emit_ollama_text, emit_ollama_think, mark_think_end, emit_ollama_tool);
                };
                GenerationResult gen;
                try {
                    gen = is_orch
                              ? run_chat_engine_watched(
                                    *engine, messages, tools, sp, in_fd, out_fd, &req_cancelled,
                                    nullptr, nullptr, false, ollama_stream_cb)
                              : run_engine_watched(
                                    *engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled,
                                    nullptr, nullptr, false, ollama_stream_cb);
                } catch (const std::exception& e) {
                    JsonObject err_obj;
                    err_obj["error"] = std::string(e.what());
                    err_obj["done"] = true;
                    write_all(out_fd, JsonValue(std::move(err_obj)).dump() + "\n");
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 500,
                                             GenerationStats{}, elapsed_ms(), "error", e.what());
                    break;
                }
                if (req_cancelled || sp.cancel_flag->load(std::memory_order_acquire)) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                             gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                    break;
                }
                if (!stream_buf.empty()) {
                    process_stream_sections(
                        stream_buf, state, has_tools, /*flush_eof=*/true, just_exited_think,
                        emit_ollama_text, emit_ollama_think, mark_think_end, emit_ollama_tool);
                }
                if (emitted_any_tool_call) {
                    gen.finish_reason = "tool_calls";
                }

                JsonObject final_msg;
                final_msg["role"] = "assistant";
                final_msg["content"] = "";
                JsonObject done_obj;
                done_obj["model"] = mmeta.model_name;
                done_obj["message"] = std::move(final_msg);
                done_obj["done"] = true;
                done_obj["done_reason"] = gen.finish_reason;
                done_obj["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                done_obj["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                write_all(out_fd, JsonValue(std::move(done_obj)).dump() + "\n");
                record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                         gen.stats, elapsed_ms(), gen.finish_reason);
                break;
            }

            if (!stream) {
                GenerationResult gen;
                bool req_cancelled = false;
                try {
                    if (has_media) {
                        if (!sp.cancel_flag) sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
                        ClientDisconnectWatcher mm_watcher(in_fd, out_fd, sp.cancel_flag, nullptr, nullptr, false);
                        gen = engine->generate_multimodal(prompt_str, chat_media, sp);
                        mm_watcher.stop();
                        if (sp.cancel_flag->load(std::memory_order_acquire)) req_cancelled = true;
                    } else if (is_orch) {
                        gen = run_chat_engine_watched(*engine, messages, tools, sp, in_fd, out_fd, &req_cancelled);
                    } else {
                        gen = run_engine_watched(*engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled);
                    }
                } catch (const std::exception& e) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 400,
                                             GenerationStats{}, elapsed_ms(), "error", e.what());
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "generation_failed", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
                if (req_cancelled) {
                    record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                             gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                    break;
                }
                std::string parse_input = sp.prompt_opens_think ? ("<think>" + gen.text) : gen.text;
                ParsedAssistantReply parsed = engine->parse_assistant_output(parse_input);

                JsonObject message_obj;
                message_obj["role"] = "assistant";
                if (!parsed.reasoning_content.empty()) {
                    message_obj["reasoning_content"] = parsed.reasoning_content;
                }
                if (!parsed.tool_calls.empty()) {
                    message_obj["content"] = parsed.content.empty() ? JsonValue(nullptr) : JsonValue(parsed.content);
                    message_obj["tool_calls"] = parsed.tool_calls;
                    gen.finish_reason = "tool_calls";
                } else {
                    message_obj["content"] = parsed.content;
                }

                JsonObject choice;
                choice["index"] = 0;
                choice["message"] = std::move(message_obj);
                choice["finish_reason"] = gen.finish_reason;

                JsonArray choices;
                choices.emplace_back(std::move(choice));

                JsonObject root;
                root["id"] = completion_id;
                root["object"] = "chat.completion";
                root["created"] = created_ts;
                root["model"] = mmeta.model_name;
                root["choices"] = std::move(choices);
                root["usage"] = make_usage_json(gen.stats);
                JsonObject phollama_metrics = make_phollama_metrics_json(gen.stats);
                if (did_auto_compact) phollama_metrics["auto_compacted"] = true;
                root["x_phollama_metrics"] = std::move(phollama_metrics);
                if (mmeta.is_photon) {
                    root["x_photon_metrics"] = make_photon_metrics_json(gen.stats);
                }

                send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
                record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                         gen.stats, elapsed_ms(), gen.finish_reason);
                if (!stay_alive) break;
                continue;
            }

            std::ostringstream sse_hdr;
            sse_hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: text/event-stream; charset=utf-8\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "X-Request-Id: " << completion_id << "\r\n";
            if (!allowed_cors.empty()) {
                sse_hdr << "Access-Control-Allow-Origin: " << allowed_cors << "\r\n"
                        << "Access-Control-Allow-Headers: " << kCorsAllowHeaders << "\r\n"
                        << "Access-Control-Expose-Headers: X-Request-Id\r\n";
            }
            sse_hdr << "Connection: close\r\n\r\n";
            if (!write_all(out_fd, sse_hdr.str())) break;

            if (!sp.cancel_flag) {
                sp.cancel_flag = std::make_shared<std::atomic<bool>>(false);
            }
            if (!sp.live_control) {
                sp.live_control = std::make_shared<LiveRequestControl>();
            }
            sp.live_control->in_think.store(sp.prompt_opens_think, std::memory_order_release);
            struct ScopedStreamReg {
                const HttpServer* srv;
                std::string rid;
                ~ScopedStreamReg() { srv->unregister_active_stream(rid); }
            } stream_reg{this, completion_id};
            register_active_stream(completion_id, mmeta.model_name, sp.cancel_flag, sp.live_control);
            std::mutex sse_write_mtx;
            std::atomic<bool> first_token_seen{false};
            AsyncSseWriter sse_writer(out_fd, sse_write_mtx, sp.cancel_flag);

            auto send_sse_chunk = [&](JsonObject delta, const JsonValue& finish_reason,
                                      const JsonValue& usage_val = JsonValue(nullptr),
                                      const JsonValue& photon_metrics = JsonValue(nullptr),
                                      const JsonValue& phollama_metrics = JsonValue(nullptr),
                                      bool think_closed_ev = false) -> bool {
                JsonArray choices;
                if (!delta.empty() || !finish_reason.is_null()) {
                    JsonObject c;
                    c["index"] = 0;
                    c["delta"] = std::move(delta);
                    c["finish_reason"] = finish_reason;
                    choices.emplace_back(std::move(c));
                }
                JsonObject ev;
                ev["id"] = completion_id;
                ev["object"] = "chat.completion.chunk";
                ev["created"] = created_ts;
                ev["model"] = mmeta.model_name;
                ev["choices"] = std::move(choices);
                if (!usage_val.is_null()) ev["usage"] = usage_val;
                if (!photon_metrics.is_null()) ev["x_photon_metrics"] = photon_metrics;
                if (!phollama_metrics.is_null()) ev["x_phollama_metrics"] = phollama_metrics;
                if (think_closed_ev) ev["x_phollama_think_closed"] = true;

                std::string wire = "data: " + JsonValue(std::move(ev)).dump() + "\n\n";
                return sse_writer.enqueue(std::move(wire));
            };

            {
                JsonObject role_delta;
                role_delta["role"] = "assistant";
                role_delta["content"] = "";
                if (!send_sse_chunk(std::move(role_delta), JsonValue(nullptr))) break;
            }

            StreamSection state = sp.prompt_opens_think ? StreamSection::InThink : StreamSection::Normal;
            bool has_tools = !tools.empty();
            bool just_exited_think = false;
            std::string stream_buf;
            int tool_idx = 0;
            bool emitted_any_tool_call = false;

            auto emit_text_delta = [&](std::string txt) -> bool {
                if (just_exited_think) {
                    size_t i = 0;
                    while (i < txt.size() && (txt[i] == '\n' || txt[i] == '\r')) ++i;
                    if (i > 0) txt.erase(0, i);
                    if (!txt.empty()) just_exited_think = false;
                }
                if (txt.empty()) return true;
                JsonObject delta;
                delta["content"] = std::move(txt);
                return send_sse_chunk(std::move(delta), JsonValue(nullptr));
            };

            auto emit_reasoning_delta = [&](std::string txt) -> bool {
                if (txt.empty()) return true;
                JsonObject delta;
                delta["reasoning_content"] = std::move(txt);
                return send_sse_chunk(std::move(delta), JsonValue(nullptr));
            };

            auto emit_openai_tool = [&](std::string tname, std::string args_json) -> bool {
                JsonObject fn;
                fn["name"] = std::move(tname);
                fn["arguments"] = std::move(args_json);

                JsonObject tc;
                tc["index"] = tool_idx;
                tc["id"] = "call_photon_" + std::to_string(tool_idx);
                tc["type"] = "function";
                tc["function"] = JsonValue(std::move(fn));

                JsonArray tc_arr;
                tc_arr.emplace_back(std::move(tc));
                JsonObject delta;
                delta["tool_calls"] = std::move(tc_arr);
                if (!send_sse_chunk(std::move(delta), JsonValue(nullptr))) return false;

                ++tool_idx;
                emitted_any_tool_call = true;
                return true;
            };

            auto mark_think_end = [&sp, &send_sse_chunk]() {
                if (sp.live_control) {
                    sp.live_control->in_think.store(false, std::memory_order_release);
                    sp.live_control->think_closed.store(true, std::memory_order_release);
                }
                return send_sse_chunk(JsonObject{}, JsonValue(nullptr), JsonValue(nullptr),
                                      JsonValue(nullptr), JsonValue(nullptr), /*think_closed_ev=*/true);
            };

            bool req_cancelled = false;
            auto openai_stream_cb = [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                first_token_seen.store(true, std::memory_order_release);
                stream_buf += piece;
                return process_stream_sections(
                    stream_buf, state, has_tools, /*flush_eof=*/false, just_exited_think,
                    emit_text_delta, emit_reasoning_delta, mark_think_end, emit_openai_tool);
            };
            GenerationResult gen;
            try {
                if (has_media) {
                    ClientDisconnectWatcher mm_watcher(in_fd, out_fd, sp.cancel_flag, &sse_write_mtx, &first_token_seen, true);
                    gen = engine->generate_multimodal(prompt_str, chat_media, sp, openai_stream_cb);
                    mm_watcher.stop();
                    if (sp.cancel_flag->load(std::memory_order_acquire)) req_cancelled = true;
                } else if (is_orch) {
                    gen = run_chat_engine_watched(
                        *engine, messages, tools, sp, in_fd, out_fd, &req_cancelled,
                        &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                        openai_stream_cb);
                } else {
                    gen = run_engine_watched(
                        *engine, prompt_ids, sp, in_fd, out_fd, &req_cancelled,
                        &sse_write_mtx, &first_token_seen, /*sse_keepalive=*/true,
                        openai_stream_cb);
                }
            } catch (const std::exception& e) {
                JsonObject err_inner;
                err_inner["message"] = std::string(e.what());
                err_inner["type"] = "server_error";
                JsonObject err_ev;
                err_ev["error"] = std::move(err_inner);
                sse_writer.enqueue("data: " + JsonValue(std::move(err_ev)).dump() + "\n\n");
                sse_writer.enqueue("data: [DONE]\n\n");
                sse_writer.finish();
                record_request_telemetry(req.method, req.path, mmeta.model_name, 500,
                                         GenerationStats{}, elapsed_ms(), "error", e.what());
                break;
            }

            if (req_cancelled || sp.cancel_flag->load(std::memory_order_acquire)) {
                sse_writer.finish();
                record_request_telemetry(req.method, req.path, mmeta.model_name, 499,
                                         gen.stats, elapsed_ms(), "cancelled", "Client disconnected or cancelled");
                break;
            }

            if (!stream_buf.empty()) {
                process_stream_sections(
                    stream_buf, state, has_tools, /*flush_eof=*/true, just_exited_think,
                    emit_text_delta, emit_reasoning_delta, mark_think_end, emit_openai_tool);
            }

            if (emitted_any_tool_call) {
                gen.finish_reason = "tool_calls";
            }

            send_sse_chunk(JsonObject{}, JsonValue(gen.finish_reason));

            if (include_usage_chunk) {
                JsonValue photon_m = mmeta.is_photon ? JsonValue(make_photon_metrics_json(gen.stats))
                                                     : JsonValue(nullptr);
                JsonObject phollama_metrics = make_phollama_metrics_json(gen.stats);
                if (did_auto_compact) phollama_metrics["auto_compacted"] = true;
                send_sse_chunk(JsonObject{}, JsonValue(nullptr),
                               JsonValue(make_usage_json(gen.stats)),
                               photon_m,
                               JsonValue(std::move(phollama_metrics)));
            }

            record_request_telemetry(req.method, req.path, mmeta.model_name, 200,
                                     gen.stats, elapsed_ms(), gen.finish_reason);
            sse_writer.enqueue("data: [DONE]\n\n");
            sse_writer.finish();
            break;
        }

        send_openai_error(out_fd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path,
                          "invalid_request_error", "not_found", stay_alive);
        if (!stay_alive) break;
    } while (keep_alive && running_.load());

    return handled_any;
}

} // namespace phollama
