#include "phollama/mcp.hpp"
#include "phollama/version.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef PHOLLAMA_HAS_CURL
#include <curl/curl.h>
#endif

#if !defined(_WIN32)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace phollama {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return std::string(sv.substr(b, e - b));
}

std::string sanitize_ident(std::string_view raw, const std::string& fallback) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '_' || c == '-') {
            out.push_back(c);
        } else if (!out.empty() && out.back() != '_') {
            out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    while (!out.empty() && out.front() == '_') out.erase(out.begin());
    return out.empty() ? fallback : out;
}

uint32_t fnv1a_32(std::string_view sv) {
    uint32_t h = 2166136261u;
    for (unsigned char c : sv) {
        h ^= c;
        h *= 16777619u;
    }
    return h;
}

std::string make_exposed_tool_name(const std::string& server_id, const std::string& orig_name) {
    std::string s_id = sanitize_ident(server_id, "srv");
    std::string t_id = sanitize_ident(orig_name, "tool");
    std::string full = "mcp__" + s_id + "__" + t_id;
    if (full.size() <= 64) {
        return full;
    }
    char hex_buf[16];
    uint32_t h = fnv1a_32(server_id + ":" + orig_name);
    std::snprintf(hex_buf, sizeof(hex_buf), "_%04x", static_cast<unsigned>(h & 0xFFFFu));
    size_t keep = 64 - std::strlen(hex_buf);
    return full.substr(0, keep) + hex_buf;
}

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

std::string format_mcp_tool_content(const JsonValue& result_val,
                                    bool& is_error_out,
                                    size_t max_bytes,
                                    bool& truncated,
                                    std::vector<McpManager::McpImageContent>* images_out = nullptr) {
    is_error_out = false;
    truncated = false;
    if (images_out) images_out->clear();
    if (!result_val.is_object()) {
        std::string dumped = result_val.dump();
        if (dumped.size() > max_bytes) {
            dumped.resize(max_bytes);
            truncated = true;
        }
        return dumped;
    }
    is_error_out = result_val.at_or_null("isError").as_bool(false);
    const JsonValue& content_val = result_val.at_or_null("content");
    std::ostringstream oss;
    if (content_val.is_array()) {
        bool first = true;
        for (const auto& block : content_val.as_array()) {
            if (!block.is_object()) continue;
            if (!first) oss << "\n";
            first = false;
            std::string type = block.at_or_null("type").as_string_or("text");
            if (type == "text") {
                oss << block.at_or_null("text").as_string();
            } else if (type == "image") {
                std::string mime = block.at_or_null("mimeType").as_string_or("image/png");
                const std::string& b64 = block.at_or_null("data").as_string();
                if (images_out && !b64.empty()) {
                    images_out->push_back({mime, b64});
                }
                oss << "[image: " << mime << ", base64_len=" << b64.size() << "]";
            } else if (type == "resource") {
                const JsonValue& res = block.at_or_null("resource");
                std::string uri = res.at_or_null("uri").as_string();
                std::string rtxt = res.at_or_null("text").as_string();
                if (!uri.empty()) oss << "[resource: " << uri << "]\n";
                if (!rtxt.empty()) oss << rtxt;
            } else {
                oss << block.dump();
            }
        }
    } else if (!result_val.at_or_null("structuredContent").is_null()) {
        oss << result_val.at_or_null("structuredContent").dump(2);
    } else {
        oss << result_val.dump(2);
    }
    std::string out = oss.str();
    if (out.size() > max_bytes) {
        out.resize(max_bytes);
        truncated = true;
    }
    return out;
}

#ifdef PHOLLAMA_HAS_CURL
std::once_flag g_mcp_curl_init_once;
void ensure_mcp_curl_init() {
    std::call_once(g_mcp_curl_init_once, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

struct CurlRespCapture {
    std::string body;
    std::string content_type;
    std::string session_id;
    size_t max_bytes = 4 * 1024 * 1024;
    bool overflow = false;
};

size_t mcp_curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* cap = static_cast<CurlRespCapture*>(userdata);
    size_t bytes = size * nmemb;
    if (cap->body.size() + bytes > cap->max_bytes) {
        size_t take = (cap->max_bytes > cap->body.size()) ? (cap->max_bytes - cap->body.size()) : 0;
        if (take > 0) cap->body.append(ptr, take);
        cap->overflow = true;
        return 0;
    }
    cap->body.append(ptr, bytes);
    return bytes;
}

size_t mcp_curl_header_cb(char* buffer, size_t size, size_t nitems, void* userdata) {
    auto* cap = static_cast<CurlRespCapture*>(userdata);
    size_t bytes = size * nitems;
    std::string_view sv(buffer, bytes);
    size_t colon = sv.find(':');
    if (colon != std::string_view::npos) {
        std::string key = to_lower_ascii(trim_ascii(sv.substr(0, colon)));
        std::string val = trim_ascii(sv.substr(colon + 1));
        if (key == "content-type") {
            cap->content_type = val;
        } else if (key == "mcp-session-id") {
            cap->session_id = val;
        }
    }
    return bytes;
}
#endif

} // namespace

JsonValue parse_mcp_http_response_body(std::string_view content_type,
                                       std::string_view body,
                                       int64_t expected_id) {
    std::string ct_lower = to_lower_ascii(content_type);
    std::string trimmed = trim_ascii(body);
    bool is_sse = (ct_lower.find("text/event-stream") != std::string::npos);
    if (!is_sse && !trimmed.empty() && trimmed.front() != '{' && trimmed.front() != '[') {
        if (trimmed.rfind("data:", 0) == 0 || trimmed.rfind("event:", 0) == 0) {
            is_sse = true;
        }
    }
    if (!is_sse) {
        if (trimmed.empty()) return JsonValue(nullptr);
        return JsonValue::parse(trimmed);
    }

    std::vector<JsonValue> candidates;
    std::string cur_data;
    std::istringstream iss{std::string(body)};
    std::string line;
    auto flush_event = [&]() {
        std::string d = trim_ascii(cur_data);
        cur_data.clear();
        if (d.empty() || d == "[DONE]") return;
        try {
            candidates.push_back(JsonValue::parse(d));
        } catch (...) {
        }
    };
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            flush_event();
            continue;
        }
        if (line.rfind("data:", 0) == 0) {
            std::string_view payload(line.data() + 5, line.size() - 5);
            if (!payload.empty() && payload.front() == ' ') payload.remove_prefix(1);
            if (!cur_data.empty()) cur_data.push_back('\n');
            cur_data.append(payload);
        }
    }
    flush_event();

    if (candidates.empty()) {
        throw std::runtime_error("MCP SSE response contained no valid JSON-RPC frames");
    }
    if (expected_id >= 0) {
        for (const auto& c : candidates) {
            if (c.is_object() && c.at_or_null("id").is_number() && c.at_or_null("id").as_int(-1) == expected_id) {
                return c;
            }
        }
    }
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
        if (it->is_object() && (it->contains("result") || it->contains("error"))) {
            return *it;
        }
    }
    return candidates.back();
}

JsonValue server_status_to_json(const McpServerStatus& s) {
    JsonObject cfg_obj;
    cfg_obj["id"] = s.config.id;
    cfg_obj["name"] = s.config.name;
    cfg_obj["transport"] = s.config.transport;
    if (!s.config.url.empty()) cfg_obj["url"] = s.config.url;
    if (!s.config.headers.empty()) {
        JsonObject red_headers;
        for (const auto& [k, v] : s.config.headers) {
            (void)v;
            red_headers[k] = "***";
        }
        cfg_obj["headers"] = std::move(red_headers);
    }
    if (!s.config.command.empty()) cfg_obj["command"] = s.config.command;
    if (!s.config.args.empty()) {
        JsonArray args_arr;
        for (const auto& a : s.config.args) args_arr.emplace_back(a);
        cfg_obj["args"] = std::move(args_arr);
    }
    if (!s.config.env.empty()) {
        JsonObject red_env;
        for (const auto& [k, v] : s.config.env) {
            (void)v;
            red_env[k] = "***";
        }
        cfg_obj["env"] = std::move(red_env);
    }
    cfg_obj["timeout_ms"] = static_cast<int64_t>(s.config.timeout_ms);

    JsonArray tools_arr;
    for (const auto& t : s.tools) {
        JsonObject to;
        to["server_id"] = t.server_id;
        to["original_name"] = t.original_name;
        to["exposed_name"] = t.exposed_name;
        to["description"] = t.description;
        to["input_schema"] = t.input_schema;
        to["read_only"] = t.read_only;
        tools_arr.emplace_back(std::move(to));
    }

    JsonObject out;
    out["id"] = s.config.id;
    out["name"] = s.config.name;
    out["transport"] = s.config.transport;
    out["status"] = s.status;
    out["last_error"] = s.last_error;
    out["tool_count"] = static_cast<int64_t>(s.tools.size());
    out["config"] = std::move(cfg_obj);
    out["tools"] = std::move(tools_arr);
    return JsonValue(std::move(out));
}

struct McpManager::ServerEntry {
    McpServerConfig config;
    std::string status = "disconnected";
    std::string last_error;
    std::vector<McpToolInfo> tools;

    std::mutex io_mtx;
    std::atomic<int64_t> next_rpc_id{1};

    // HTTP state
    std::string session_id;

    // POSIX stdio child state
#if !defined(_WIN32)
    pid_t pid = -1;
    int stdin_fd = -1;
    int stdout_fd = -1;
    std::string read_buf;
#endif
};

McpManager::McpManager(bool enable_stdio, uint32_t default_timeout_ms, size_t max_output_bytes)
    : enable_stdio_(enable_stdio),
      default_timeout_ms_(default_timeout_ms > 0 ? default_timeout_ms : 30000),
      max_output_bytes_(max_output_bytes > 0 ? max_output_bytes : 65536) {}

McpManager::~McpManager() {
    std::vector<std::shared_ptr<ServerEntry>> copy;
    {
        std::lock_guard<std::mutex> lk(mu_);
        copy = servers_;
        servers_.clear();
        exposed_to_target_.clear();
    }
    for (const auto& entry : copy) {
        close_entry_transport(entry);
    }
}

std::string McpManager::make_unique_id_locked(const std::string& candidate) const {
    std::string base = sanitize_ident(candidate, "mcp");
    if (base.size() > 20) base.resize(20);
    auto exists = [&](const std::string& id) {
        for (const auto& s : servers_) {
            if (s->config.id == id) return true;
        }
        return false;
    };
    if (!exists(base)) return base;
    for (int i = 2; i < 1000; ++i) {
        std::string c = base + "_" + std::to_string(i);
        if (!exists(c)) return c;
    }
    return base + "_" + std::to_string(servers_.size() + 1);
}

void McpManager::close_entry_transport(const std::shared_ptr<ServerEntry>& entry) {
    if (!entry) return;
    std::lock_guard<std::mutex> io_lk(entry->io_mtx);
#if !defined(_WIN32)
    if (entry->stdin_fd >= 0) {
        ::close(entry->stdin_fd);
        entry->stdin_fd = -1;
    }
    if (entry->stdout_fd >= 0) {
        ::close(entry->stdout_fd);
        entry->stdout_fd = -1;
    }
    if (entry->pid > 0) {
        pid_t pid = entry->pid;
        entry->pid = -1;
        ::kill(-pid, SIGTERM);
        int status = 0;
        bool reaped = false;
        for (int i = 0; i < 15; ++i) {
            pid_t r = ::waitpid(pid, &status, WNOHANG);
            if (r == pid || r < 0) {
                reaped = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!reaped) {
            ::kill(-pid, SIGKILL);
            ::waitpid(pid, &status, 0);
        }
    }
    entry->read_buf.clear();
#endif
}

namespace {

#if !defined(_WIN32)
void ensure_stdio_child_started(const McpServerConfig& cfg,
                                pid_t& pid_out,
                                int& stdin_fd_out,
                                int& stdout_fd_out,
                                std::string& read_buf) {
    if (pid_out > 0) {
        int st = 0;
        pid_t r = ::waitpid(pid_out, &st, WNOHANG);
        if (r == 0) return; // still running
        if (stdin_fd_out >= 0) { ::close(stdin_fd_out); stdin_fd_out = -1; }
        if (stdout_fd_out >= 0) { ::close(stdout_fd_out); stdout_fd_out = -1; }
        pid_out = -1;
        read_buf.clear();
    }

    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0) {
        throw std::runtime_error(std::string("Failed to create stdin pipe: ") + std::strerror(errno));
    }
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        throw std::runtime_error(std::string("Failed to create stdout pipe: ") + std::strerror(errno));
    }

    std::vector<std::string> argv_storage;
    argv_storage.push_back(cfg.command);
    for (const auto& a : cfg.args) argv_storage.push_back(a);
    std::vector<char*> argv_ptrs;
    argv_ptrs.reserve(argv_storage.size() + 1);
    for (auto& s : argv_storage) argv_ptrs.push_back(s.data());
    argv_ptrs.push_back(nullptr);

    std::vector<std::pair<std::string, std::string>> env_pairs(cfg.env.begin(), cfg.env.end());

    int close_limit = 8192;
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        close_limit = static_cast<int>(std::clamp<rlim_t>(rl.rlim_cur, 256, 65536));
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        throw std::runtime_error(std::string("fork() failed for MCP stdio server: ") + std::strerror(errno));
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
        }
        for (int fd = 3; fd < close_limit; ++fd) {
            ::close(fd);
        }

        for (const auto& kv : env_pairs) {
            ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }

        ::execvp(cfg.command.c_str(), argv_ptrs.data());
        _exit(127);
    }

    ::setpgid(pid, pid);
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    (void)::fcntl(in_pipe[1], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(out_pipe[0], F_SETFD, FD_CLOEXEC);
    int fl = ::fcntl(out_pipe[0], F_GETFL, 0);
    if (fl >= 0) (void)::fcntl(out_pipe[0], F_SETFL, fl | O_NONBLOCK);

    pid_out = pid;
    stdin_fd_out = in_pipe[1];
    stdout_fd_out = out_pipe[0];
    read_buf.clear();
}

bool write_all_fd(int fd, std::string_view data) {
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

JsonValue stdio_rpc_call(const McpServerConfig& cfg,
                         pid_t& pid,
                         int& stdin_fd,
                         int& stdout_fd,
                         std::string& read_buf,
                         int64_t req_id,
                         const std::string& method,
                         const JsonValue& params,
                         bool is_notification) {
    ensure_stdio_child_started(cfg, pid, stdin_fd, stdout_fd, read_buf);

    JsonObject req;
    req["jsonrpc"] = "2.0";
    if (!is_notification) req["id"] = req_id;
    req["method"] = method;
    if (!params.is_null()) req["params"] = params;

    std::string line_out = JsonValue(std::move(req)).dump() + "\n";
    if (!write_all_fd(stdin_fd, line_out)) {
        throw std::runtime_error("Failed writing JSON-RPC request to MCP stdio server");
    }
    if (is_notification) {
        return JsonValue(nullptr);
    }

    const uint32_t timeout_ms = cfg.timeout_ms > 0 ? cfg.timeout_ms : 30000;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    while (true) {
        size_t nl = read_buf.find('\n');
        while (nl != std::string::npos) {
            std::string line = read_buf.substr(0, nl);
            read_buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string t = trim_ascii(line);
            if (!t.empty() && t.front() == '{') {
                try {
                    JsonValue msg = JsonValue::parse(t);
                    if (msg.is_object() && msg.at_or_null("id").is_number() &&
                        msg.at_or_null("id").as_int(-1) == req_id) {
                        return msg;
                    }
                } catch (...) {
                    // Ignore non-JSON or unrelated stdout log lines
                }
            }
            nl = read_buf.find('\n');
        }

        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            throw std::runtime_error("MCP stdio call '" + method + "' timed out after " + std::to_string(timeout_ms) + " ms");
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{};
        pfd.fd = stdout_fd;
        pfd.events = POLLIN | POLLHUP;
        int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("poll() error on MCP stdio stdout: ") + std::strerror(errno));
        }
        if (pr == 0) {
            throw std::runtime_error("MCP stdio call '" + method + "' timed out");
        }
        char buf[4096];
        ssize_t n = ::read(stdout_fd, buf, sizeof(buf));
        if (n > 0) {
            read_buf.append(buf, static_cast<size_t>(n));
            if (read_buf.size() > 8 * 1024 * 1024) {
                throw std::runtime_error("MCP stdio response exceeded 8 MiB buffer");
            }
        } else if (n == 0) {
            throw std::runtime_error("MCP stdio server closed stdout unexpectedly");
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            throw std::runtime_error(std::string("read() error on MCP stdio stdout: ") + std::strerror(errno));
        }
    }
}
#endif

JsonValue http_rpc_call(const McpServerConfig& cfg,
                        std::string& session_id,
                        int64_t req_id,
                        const std::string& method,
                        const JsonValue& params,
                        bool is_notification) {
#ifndef PHOLLAMA_HAS_CURL
    (void)cfg;
    (void)session_id;
    (void)req_id;
    (void)method;
    (void)params;
    (void)is_notification;
    throw std::runtime_error("MCP HTTP transport requires libcurl (PHOLLAMA_HAS_CURL)");
#else
    ensure_mcp_curl_init();
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("curl_easy_init failed");

    JsonObject req;
    req["jsonrpc"] = "2.0";
    if (!is_notification) req["id"] = req_id;
    req["method"] = method;
    if (!params.is_null()) req["params"] = params;
    std::string req_body = JsonValue(std::move(req)).dump();

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Accept: application/json, text/event-stream");
    if (!session_id.empty()) {
        std::string sh = "Mcp-Session-Id: " + session_id;
        headers = curl_slist_append(headers, sh.c_str());
    }
    for (const auto& [k, v] : cfg.headers) {
        std::string kl = to_lower_ascii(k);
        if (kl == "content-type" || kl == "accept" || kl == "mcp-session-id") continue;
        std::string hline = k + ": " + v;
        headers = curl_slist_append(headers, hline.c_str());
    }

    CurlRespCapture cap;
    const long timeout_ms = static_cast<long>(cfg.timeout_ms > 0 ? cfg.timeout_ms : 30000);
    curl_easy_setopt(curl, CURLOPT_URL, cfg.url.c_str());
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, req_body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(req_body.size()));
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeout_ms);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, std::min<long>(timeout_ms, 10000L));
    const std::string ua = "Phollama-MCP/" + std::string(version_string());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, ua.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, mcp_curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &cap);
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, mcp_curl_header_cb);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &cap);

    CURLcode res = curl_easy_perform(curl);
    long status_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status_code);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        if (is_notification) return JsonValue(nullptr);
        throw std::runtime_error(std::string("MCP HTTP request failed: ") + curl_easy_strerror(res));
    }
    if (!cap.session_id.empty()) {
        session_id = cap.session_id;
    }
    if (is_notification) {
        return JsonValue(nullptr);
    }
    if (status_code < 200 || status_code >= 300) {
        std::string snippet = trim_ascii(cap.body);
        if (snippet.size() > 300) snippet.resize(300);
        throw std::runtime_error("MCP HTTP " + std::to_string(status_code) + (snippet.empty() ? "" : (": " + snippet)));
    }
    return parse_mcp_http_response_body(cap.content_type, cap.body, req_id);
#endif
}

JsonValue dispatch_entry_rpc(const McpServerConfig& cfg,
                             std::string& session_id,
#if !defined(_WIN32)
                             pid_t& pid,
                             int& stdin_fd,
                             int& stdout_fd,
                             std::string& read_buf,
#endif
                             std::atomic<int64_t>& next_id,
                             const std::string& method,
                             const JsonValue& params,
                             bool is_notification) {
    int64_t req_id = is_notification ? -1 : next_id.fetch_add(1, std::memory_order_relaxed);
    JsonValue resp;
    if (cfg.transport == "http") {
        resp = http_rpc_call(cfg, session_id, req_id, method, params, is_notification);
    } else if (cfg.transport == "stdio") {
#if defined(_WIN32)
        throw std::runtime_error("MCP stdio transport is not supported on Windows");
#else
        resp = stdio_rpc_call(cfg, pid, stdin_fd, stdout_fd, read_buf, req_id, method, params, is_notification);
#endif
    } else {
        throw std::runtime_error("Unsupported MCP transport: " + cfg.transport);
    }

    if (is_notification) return JsonValue(nullptr);
    if (!resp.is_object()) {
        throw std::runtime_error("Invalid JSON-RPC response from MCP server");
    }
    const JsonValue& err = resp.at_or_null("error");
    if (!err.is_null()) {
        std::string msg = err.is_object() ? err.at_or_null("message").as_string_or(err.dump()) : err.dump();
        throw std::runtime_error("MCP error (" + method + "): " + msg);
    }
    return resp.at_or_null("result");
}

} // namespace

McpServerStatus McpManager::connect_and_list(const std::shared_ptr<ServerEntry>& entry) {
    std::vector<McpToolInfo> discovered;
    {
        std::lock_guard<std::mutex> io_lk(entry->io_mtx);
        entry->session_id.clear();

        JsonObject client_info;
        client_info["name"] = "Phollama";
        client_info["version"] = std::string(version_string());

        JsonObject init_params;
        init_params["protocolVersion"] = "2025-03-26";
        init_params["capabilities"] = JsonObject{};
        init_params["clientInfo"] = std::move(client_info);

        auto rpc = [&](const std::string& method, const JsonValue& params, bool is_notif) {
            return dispatch_entry_rpc(
                entry->config, entry->session_id,
#if !defined(_WIN32)
                entry->pid, entry->stdin_fd, entry->stdout_fd, entry->read_buf,
#endif
                entry->next_rpc_id, method, params, is_notif);
        };

        (void)rpc("initialize", JsonValue(std::move(init_params)), false);
        try {
            (void)rpc("notifications/initialized", JsonValue(JsonObject{}), true);
        } catch (...) {
            // Best-effort notification
        }

        std::string cursor;
        for (int page = 0; page < 16; ++page) {
            JsonObject list_params;
            if (!cursor.empty()) list_params["cursor"] = cursor;
            JsonValue res = rpc("tools/list", JsonValue(std::move(list_params)), false);
            if (res.is_object()) {
                const JsonValue& arr = res.at_or_null("tools");
                if (arr.is_array()) {
                    for (const auto& t : arr.as_array()) {
                        if (!t.is_object()) continue;
                        std::string orig_name = t.at_or_null("name").as_string();
                        if (orig_name.empty()) continue;
                        McpToolInfo info;
                        info.server_id = entry->config.id;
                        info.original_name = orig_name;
                        info.exposed_name = make_exposed_tool_name(entry->config.id, orig_name);
                        info.description = t.at_or_null("description").as_string();
                        {
                            // MCP tool annotations: only an explicit readOnlyHint without destructiveHint
                            // makes a tool eligible for speculative execution.
                            const JsonValue& ann = t.at_or_null("annotations");
                            if (ann.is_object()) {
                                info.read_only = ann.at_or_null("readOnlyHint").as_bool(false) &&
                                                 !ann.at_or_null("destructiveHint").as_bool(false);
                            } else if (t.contains("readOnlyHint")) {
                                info.read_only = t.at_or_null("readOnlyHint").as_bool(false) &&
                                                 !t.at_or_null("destructiveHint").as_bool(false);
                            }
                        }
                        const JsonValue& schema = t.at_or_null("inputSchema");
                        if (schema.is_object()) {
                            info.input_schema = schema.as_object();
                        } else {
                            JsonObject def_schema;
                            def_schema["type"] = "object";
                            def_schema["properties"] = JsonObject{};
                            info.input_schema = std::move(def_schema);
                        }
                        discovered.push_back(std::move(info));
                    }
                }
                cursor = res.at_or_null("nextCursor").as_string();
                if (cursor.empty()) break;
            } else {
                break;
            }
        }
    }

    McpServerStatus st;
    st.config = entry->config;
    st.status = "connected";
    st.tools = std::move(discovered);
    return st;
}

McpServerStatus McpManager::add_server(McpServerConfig cfg) {
    cfg.transport = to_lower_ascii(trim_ascii(cfg.transport));
    if (cfg.transport.empty()) {
        if (!cfg.url.empty()) cfg.transport = "http";
        else if (!cfg.command.empty()) cfg.transport = "stdio";
    }
    if (cfg.transport != "http" && cfg.transport != "stdio") {
        throw std::runtime_error("MCP transport must be 'http' or 'stdio'");
    }
    if (cfg.transport == "http") {
        cfg.url = trim_ascii(cfg.url);
        if (!starts_with_ci(cfg.url, "http://") && !starts_with_ci(cfg.url, "https://")) {
            throw std::runtime_error("MCP HTTP server URL must start with http:// or https://");
        }
    } else {
        if (!enable_stdio_) {
            throw std::runtime_error("MCP stdio servers are disabled; restart Phollama serve with --enable-mcp-stdio");
        }
#if defined(_WIN32)
        throw std::runtime_error("MCP stdio transport is not supported on Windows");
#else
        cfg.command = trim_ascii(cfg.command);
        if (cfg.command.empty()) {
            throw std::runtime_error("MCP stdio server requires a non-empty 'command'");
        }
#endif
    }
    if (cfg.timeout_ms == 0) cfg.timeout_ms = default_timeout_ms_;

    {
        std::lock_guard<std::mutex> lk(mu_);
        std::string seed = !cfg.id.empty() ? cfg.id : (!cfg.name.empty() ? cfg.name : (cfg.transport == "http" ? "http" : cfg.command));
        cfg.id = make_unique_id_locked(seed);
        if (cfg.name.empty()) cfg.name = cfg.id;
    }

    auto entry = std::make_shared<ServerEntry>();
    entry->config = cfg;

    McpServerStatus st;
    try {
        st = connect_and_list(entry);
    } catch (...) {
        close_entry_transport(entry);
        throw;
    }

    entry->status = st.status;
    entry->last_error.clear();
    entry->tools = st.tools;

    {
        std::lock_guard<std::mutex> lk(mu_);
        // Guard against duplicate exposed names across servers
        for (auto& t : entry->tools) {
            if (exposed_to_target_.find(t.exposed_name) != exposed_to_target_.end()) {
                for (int k = 2; k < 100; ++k) {
                    std::string alt = t.exposed_name;
                    std::string suffix = "_" + std::to_string(k);
                    if (alt.size() + suffix.size() > 64) alt.resize(64 - suffix.size());
                    alt += suffix;
                    if (exposed_to_target_.find(alt) == exposed_to_target_.end()) {
                        t.exposed_name = alt;
                        break;
                    }
                }
            }
            exposed_to_target_[t.exposed_name] = {entry->config.id, t.original_name};
        }
        st.tools = entry->tools;
        servers_.push_back(entry);
    }
    return st;
}

McpServerStatus McpManager::refresh_server(const std::string& id) {
    std::shared_ptr<ServerEntry> entry;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& s : servers_) {
            if (s->config.id == id) {
                entry = s;
                break;
            }
        }
    }
    if (!entry) {
        throw std::runtime_error("Unknown MCP server id: " + id);
    }

    McpServerStatus st;
    try {
        st = connect_and_list(entry);
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu_);
        entry->status = "error";
        entry->last_error = e.what();
        throw;
    }

    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = exposed_to_target_.begin(); it != exposed_to_target_.end();) {
        if (it->second.first == id) it = exposed_to_target_.erase(it);
        else ++it;
    }
    for (auto& t : st.tools) {
        if (exposed_to_target_.find(t.exposed_name) != exposed_to_target_.end()) {
            for (int k = 2; k < 100; ++k) {
                std::string alt = t.exposed_name;
                std::string suffix = "_" + std::to_string(k);
                if (alt.size() + suffix.size() > 64) alt.resize(64 - suffix.size());
                alt += suffix;
                if (exposed_to_target_.find(alt) == exposed_to_target_.end()) {
                    t.exposed_name = alt;
                    break;
                }
            }
        }
        exposed_to_target_[t.exposed_name] = {id, t.original_name};
    }
    entry->status = "connected";
    entry->last_error.clear();
    entry->tools = st.tools;
    return st;
}

bool McpManager::remove_server(const std::string& id) {
    std::shared_ptr<ServerEntry> removed;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = servers_.begin(); it != servers_.end(); ++it) {
            if ((*it)->config.id == id) {
                removed = *it;
                servers_.erase(it);
                break;
            }
        }
        if (!removed) return false;
        for (auto it = exposed_to_target_.begin(); it != exposed_to_target_.end();) {
            if (it->second.first == id) it = exposed_to_target_.erase(it);
            else ++it;
        }
    }
    close_entry_transport(removed);
    return true;
}

std::vector<McpServerStatus> McpManager::list_servers() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<McpServerStatus> out;
    out.reserve(servers_.size());
    for (const auto& s : servers_) {
        McpServerStatus st;
        st.config = s->config;
        st.status = s->status;
        st.last_error = s->last_error;
        st.tools = s->tools;
        out.push_back(std::move(st));
    }
    return out;
}

std::vector<McpToolInfo> McpManager::all_tools() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<McpToolInfo> out;
    for (const auto& s : servers_) {
        for (const auto& t : s->tools) out.push_back(t);
    }
    return out;
}

bool McpManager::has_tool(const std::string& exposed_name) const {
    std::lock_guard<std::mutex> lk(mu_);
    return exposed_to_target_.find(exposed_name) != exposed_to_target_.end();
}

bool McpManager::is_read_only_tool(const std::string& exposed_name) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& s : servers_) {
        for (const auto& t : s->tools) {
            if (t.exposed_name == exposed_name) return t.read_only;
        }
    }
    return false;
}

McpManager::CallResult McpManager::call_tool(const std::string& exposed_name, const JsonObject& arguments) {
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&t0]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };

    std::shared_ptr<ServerEntry> entry;
    std::string orig_name;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = exposed_to_target_.find(exposed_name);
        if (it == exposed_to_target_.end()) {
            return {false, "", "Unknown MCP tool: " + exposed_name, elapsed(), false};
        }
        orig_name = it->second.second;
        for (const auto& s : servers_) {
            if (s->config.id == it->second.first) {
                entry = s;
                break;
            }
        }
    }
    if (!entry) {
        return {false, "", "MCP server for tool '" + exposed_name + "' is no longer connected", elapsed(), false};
    }

    try {
        JsonObject call_params;
        call_params["name"] = orig_name;
        call_params["arguments"] = arguments;

        JsonValue res;
        {
            std::lock_guard<std::mutex> io_lk(entry->io_mtx);
            res = dispatch_entry_rpc(
                entry->config, entry->session_id,
#if !defined(_WIN32)
                entry->pid, entry->stdin_fd, entry->stdout_fd, entry->read_buf,
#endif
                entry->next_rpc_id, "tools/call", JsonValue(std::move(call_params)), false);
        }

        bool is_err = false;
        bool truncated = false;
        std::vector<McpImageContent> images;
        std::string txt = format_mcp_tool_content(res, is_err, max_output_bytes_, truncated, &images);
        return {!is_err, txt, is_err ? txt : "", elapsed(), truncated, std::move(images)};
    } catch (const std::exception& e) {
        return {false, "", e.what(), elapsed(), false};
    }
}

void McpManager::load_config_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.good()) {
        throw std::runtime_error("Cannot open MCP config file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    JsonValue root = JsonValue::parse(oss.str());
    if (!root.is_object()) {
        throw std::runtime_error("MCP config file must contain a JSON object");
    }

    auto load_one = [&](const std::string& default_name, const JsonObject& obj) {
        if (obj.count("disabled") && obj.at("disabled").as_bool(false)) return;
        McpServerConfig cfg;
        cfg.name = obj.count("name") ? obj.at("name").as_string_or(default_name) : default_name;
        cfg.id = obj.count("id") ? obj.at("id").as_string() : default_name;
        cfg.transport = obj.count("transport") ? obj.at("transport").as_string() : "";
        cfg.url = obj.count("url") ? obj.at("url").as_string() : "";
        cfg.command = obj.count("command") ? obj.at("command").as_string() : "";
        if (obj.count("timeout_ms")) {
            cfg.timeout_ms = static_cast<uint32_t>(std::max<int64_t>(1000, obj.at("timeout_ms").as_int(30000)));
        }
        if (obj.count("headers") && obj.at("headers").is_object()) {
            for (const auto& [hk, hv] : obj.at("headers").as_object()) {
                if (hv.is_string()) cfg.headers[hk] = hv.as_string();
            }
        }
        if (obj.count("args") && obj.at("args").is_array()) {
            for (const auto& a : obj.at("args").as_array()) {
                if (a.is_string()) cfg.args.push_back(a.as_string());
            }
        }
        if (obj.count("env") && obj.at("env").is_object()) {
            for (const auto& [ek, ev] : obj.at("env").as_object()) {
                if (ev.is_string()) cfg.env[ek] = ev.as_string();
            }
        }
        try {
            (void)add_server(std::move(cfg));
        } catch (const std::exception& e) {
            std::cerr << "[mcp] Warning: failed to load server '" << default_name << "': " << e.what() << "\n";
        }
    };

    const JsonValue& servers_map = root.at_or_null("mcpServers");
    if (servers_map.is_object()) {
        for (const auto& [name, val] : servers_map.as_object()) {
            if (val.is_object()) load_one(name, val.as_object());
        }
    }
    const JsonValue& servers_arr = root.at_or_null("servers");
    if (servers_arr.is_array()) {
        int idx = 1;
        for (const auto& val : servers_arr.as_array()) {
            if (val.is_object()) load_one("server_" + std::to_string(idx++), val.as_object());
        }
    }
}

} // namespace phollama
