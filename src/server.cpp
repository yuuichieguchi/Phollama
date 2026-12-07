#include "phollama/server.hpp"
#include "phollama/grammar.hpp"
#include "phollama/json.hpp"
#include "phollama/pull.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <ctime>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace phollama {

namespace {

bool write_all(int fd, std::string_view data) {
    size_t written = 0;
    while (written < data.size()) {
        ssize_t n = ::write(fd, data.data() + written, data.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        written += static_cast<size_t>(n);
    }
    return true;
}

std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

bool read_http_request(int fd, std::string& carry_buf, HttpRequest& req) {
    char tmp[4096];
    size_t header_end = carry_buf.find("\r\n\r\n");

    while (header_end == std::string::npos) {
        ssize_t n = ::read(fd, tmp, sizeof(tmp));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        carry_buf.append(tmp, static_cast<size_t>(n));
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
    }

    req.headers.clear();
    std::string line;
    size_t content_length = 0;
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
        }
    }

    if (content_length > 64 * 1024 * 1024) return false;
    size_t body_offset = header_end + 4;
    while (carry_buf.size() < body_offset + content_length) {
        ssize_t n = ::read(fd, tmp, sizeof(tmp));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        carry_buf.append(tmp, static_cast<size_t>(n));
    }

    req.body = carry_buf.substr(body_offset, content_length);
    carry_buf.erase(0, body_offset + content_length);
    return true;
}

void send_json_response(int fd, int status, std::string_view status_text,
                        const JsonValue& payload, bool keep_alive) {
    std::string body = payload.dump();
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n"
        << "Content-Length: " << body.size() << "\r\n\r\n"
        << body;
    write_all(fd, oss.str());
}

void send_openai_error(int fd, int status, std::string_view status_text,
                       std::string_view message, std::string_view type,
                       std::string_view code, bool keep_alive) {
    JsonObject err;
    err["message"] = std::string(message);
    err["type"] = std::string(type);
    err["code"] = std::string(code);
    JsonObject root;
    root["error"] = std::move(err);
    send_json_response(fd, status, status_text, JsonValue(std::move(root)), keep_alive);
}

std::string extract_message_text(const JsonValue& content_val) {
    if (content_val.is_string()) return content_val.as_string();
    if (content_val.is_array()) {
        std::string out;
        for (const auto& part : content_val.as_array()) {
            if (part.is_object() && part.at_or_null("type").as_string() == "text") {
                out += part.at_or_null("text").as_string();
            }
        }
        return out;
    }
    return "";
}

JsonObject make_photon_metrics_json(const GenerationStats& st) {
    JsonObject m;
    m["mode"] = (st.mode == InferenceMode::RecGen) ? "recgen" : "hiergen";
    m["prefill_ms"] = st.prefill_ms;
    m["decode_ms"] = st.decode_ms;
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
    m["tokens_per_sec"] = st.tokens_per_sec();
    m["cached_prompt_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);
    m["global_kv_bytes"] = static_cast<int64_t>(st.global_kv_bytes);
    m["local_kv_bytes"] = static_cast<int64_t>(st.local_kv_bytes);
    m["kv_reduction_ratio"] = st.kv_reduction_ratio;
    return m;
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
    model_entry["context_window"] = static_cast<int64_t>(info.meta.max_context_tokens);
    model_entry["loaded"] = info.loaded;
    if (info.meta.is_photon) {
        model_entry["photon"] = info.meta.extra_details;
    } else {
        model_entry["gguf"] = info.meta.extra_details;
    }
    return model_entry;
}

JsonObject make_usage_json(const GenerationStats& st) {
    JsonObject details;
    details["cached_tokens"] = static_cast<int64_t>(st.cached_prompt_tokens);

    JsonObject usage;
    usage["prompt_tokens"] = static_cast<int64_t>(st.prompt_tokens);
    usage["completion_tokens"] = static_cast<int64_t>(st.completion_tokens);
    usage["total_tokens"] = static_cast<int64_t>(st.prompt_tokens + st.completion_tokens);
    usage["prompt_tokens_details"] = std::move(details);
    return usage;
}

SamplingParams parse_sampling_params(const JsonValue& body_json,
                                     const JsonValue& opts,
                                     const ServerConfig& cfg,
                                     const InferenceEngine& engine) {
    SamplingParams sp;
    sp.mode = cfg.default_mode;
    if (body_json.contains("x_photon_mode")) {
        std::string mstr = to_lower(body_json.at_or_null("x_photon_mode").as_string());
        if (mstr == "hiergen") sp.mode = InferenceMode::HierGen;
        else if (mstr == "recgen") sp.mode = InferenceMode::RecGen;
    }

    if (opts.contains("temperature")) sp.temperature = static_cast<float>(opts.at_or_null("temperature").as_double(0.7));
    if (opts.contains("top_p")) sp.top_p = static_cast<float>(opts.at_or_null("top_p").as_double(0.9));
    if (opts.contains("top_k")) sp.top_k = static_cast<uint32_t>(std::max<int64_t>(0, opts.at_or_null("top_k").as_int(40)));
    if (opts.contains("min_p")) sp.min_p = static_cast<float>(opts.at_or_null("min_p").as_double(0.0));
    if (opts.contains("repeat_penalty")) sp.repeat_penalty = static_cast<float>(opts.at_or_null("repeat_penalty").as_double(1.0));
    if (opts.contains("presence_penalty")) sp.presence_penalty = static_cast<float>(opts.at_or_null("presence_penalty").as_double(0.0));
    if (opts.contains("frequency_penalty")) sp.frequency_penalty = static_cast<float>(opts.at_or_null("frequency_penalty").as_double(0.0));

    if (body_json.contains("max_completion_tokens")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, body_json.at_or_null("max_completion_tokens").as_int(128)));
    } else if (body_json.contains("max_tokens")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, body_json.at_or_null("max_tokens").as_int(128)));
    } else if (opts.contains("num_predict")) {
        sp.max_tokens = static_cast<uint32_t>(std::max<int64_t>(1, opts.at_or_null("num_predict").as_int(128)));
    } else {
        sp.max_tokens = 128;
    }

    if (opts.contains("seed")) {
        sp.seed = static_cast<uint64_t>(opts.at_or_null("seed").as_int(12345));
    }

    if (body_json.contains("grammar") && body_json.at_or_null("grammar").is_string()) {
        sp.grammar = body_json.at_or_null("grammar").as_string();
    }

    const JsonValue& stop_val = body_json.at_or_null("stop");
    if (stop_val.is_string()) {
        sp.stop_sequences.push_back(stop_val.as_string());
    } else if (stop_val.is_array()) {
        for (const auto& s : stop_val.as_array()) {
            if (s.is_string()) sp.stop_sequences.push_back(s.as_string());
        }
    }
    const JsonValue& opt_stop = opts.at_or_null("stop");
    if (&opt_stop != &stop_val) {
        if (opt_stop.is_string()) sp.stop_sequences.push_back(opt_stop.as_string());
        else if (opt_stop.is_array()) {
            for (const auto& s : opt_stop.as_array()) {
                if (s.is_string()) sp.stop_sequences.push_back(s.as_string());
            }
        }
    }
    for (const auto& ds : engine.default_stop_sequences()) {
        if (std::find(sp.stop_sequences.begin(), sp.stop_sequences.end(), ds) == sp.stop_sequences.end()) {
            sp.stop_sequences.push_back(ds);
        }
    }
    return sp;
}

void apply_response_format_and_tools_grammar(const JsonValue& body_json,
                                             JsonArray& tools,
                                             SamplingParams& sp) {
    const JsonValue& rf = body_json.at_or_null("response_format");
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
        mode = "function";
        forced_fn = tc_val.at_or_null("function").at_or_null("name").as_string();
        if (forced_fn.empty()) {
            forced_fn = tc_val.at_or_null("name").as_string();
        }
    }

    if (mode == "none") {
        tools.clear();
        return;
    }

    if (sp.grammar.empty()) {
        bool lazy = (mode == "auto");
        ToolGrammarResult tg = tools_to_gbnf(tools, forced_fn, lazy);
        if (!tg.grammar.empty()) {
            sp.grammar = std::move(tg.grammar);
            sp.grammar_root = std::move(tg.root);
            sp.grammar_trigger_patterns = std::move(tg.trigger_patterns);
        }
    }
}

size_t longest_suffix_prefix_len(std::string_view text, std::string_view target) {
    size_t max_check = std::min(text.size(), target.size() - 1);
    for (size_t k = max_check; k > 0; --k) {
        if (text.compare(text.size() - k, k, target.substr(0, k)) == 0) {
            return k;
        }
    }
    return 0;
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

} // namespace

HttpServer::HttpServer(ModelRegistry& registry, ServerConfig cfg)
    : registry_(registry), cfg_(std::move(cfg)) {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

HttpServer::HttpServer(const PhotonEngine& engine, ServerConfig cfg)
    : owned_registry_(std::make_unique<ModelRegistry>()),
      registry_(*owned_registry_),
      cfg_(std::move(cfg)) {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::shared_ptr<InferenceEngine> non_owning(
        const_cast<PhotonEngine*>(&engine),
        [](InferenceEngine*) {});
    registry_.register_external_engine(std::move(non_owning));
}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::bind_listener() {
    if (cfg_.stdio_mode || listen_fd_ >= 0) return;

    if (!cfg_.unix_socket_path.empty()) {
        ::unlink(cfg_.unix_socket_path.c_str());
        listen_fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error("socket(AF_UNIX) failed");
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (cfg_.unix_socket_path.size() >= sizeof(addr.sun_path)) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("Unix socket path too long: " + cfg_.unix_socket_path);
        }
        std::strncpy(addr.sun_path, cfg_.unix_socket_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("bind(AF_UNIX) failed on " + cfg_.unix_socket_path);
        }
    } else {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            throw std::runtime_error("socket(AF_INET) failed");
        }
        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg_.port);
        if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
            ::close(listen_fd_);
            listen_fd_ = -1;
            throw std::runtime_error("Invalid IPv4 bind address: " + cfg_.host);
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(listen_fd_);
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
        ::close(listen_fd_);
        listen_fd_ = -1;
        throw std::runtime_error("listen() failed");
    }
}

void HttpServer::run() {
    running_.store(true);
    if (cfg_.stdio_mode) {
        serve_stream(STDIN_FILENO, STDOUT_FILENO, /*keep_alive=*/true);
        running_.store(false);
        return;
    }

    bind_listener();
    while (running_.load()) {
        int client_fd = ::accept(listen_fd_, nullptr, nullptr);
        if (client_fd < 0) {
            if (!running_.load()) break;
            continue;
        }
#ifdef SO_NOSIGPIPE
        int one = 1;
        ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        std::thread([this, client_fd]() {
            this->serve_stream(client_fd, client_fd, /*keep_alive=*/false);
            ::close(client_fd);
        }).detach();
    }
}

void HttpServer::stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (!cfg_.unix_socket_path.empty()) {
        ::unlink(cfg_.unix_socket_path.c_str());
    }
}

bool HttpServer::serve_stream(int in_fd, int out_fd, bool keep_alive) const {
    std::string carry_buf;
    bool handled_any = false;

    do {
        HttpRequest req;
        if (!read_http_request(in_fd, carry_buf, req)) {
            break;
        }
        handled_any = true;

        auto conn_it = req.headers.find("connection");
        bool req_wants_close = (conn_it != req.headers.end() && to_lower(conn_it->second) == "close");
        bool stay_alive = keep_alive && !req_wants_close;

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Connection: close\r\n\r\n";
            write_all(out_fd, resp);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/health") {
            JsonArray backends;
            for (const auto& b : supported_backends()) backends.emplace_back(b);

            RegisteredModelInfo def_info;
            std::string def_id = registry_.default_model_id();
            std::string def_arch = "photon";
            if (!def_id.empty() && registry_.get_model_info(def_id, def_info)) {
                def_arch = def_info.meta.architecture;
            }

            JsonObject h;
            h["status"] = "ok";
            h["engine"] = "Phollama";
            h["backends"] = std::move(backends);
            h["architecture"] = def_arch;
            h["model"] = def_id;
            h["default_mode"] = (cfg_.default_mode == InferenceMode::RecGen) ? "recgen" : "hiergen";
            h["models_registered"] = static_cast<int64_t>(registry_.model_count());
            h["models_loaded"] = static_cast<int64_t>(registry_.loaded_count());
            h["pull_supported"] = has_pull_support();
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(h)), stay_alive);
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

            PullOptions popts;
            popts.models_dir = cfg_.models_dir.empty() ? "./models" : cfg_.models_dir;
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
                    if (p.status == "success") return true; // Emit final success with registered model ID below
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

                JsonObject m;
                m["name"] = info.id + ":latest";
                m["model"] = info.id + ":latest";
                m["size"] = static_cast<int64_t>(info.meta.weight_bytes);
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

                JsonObject m;
                m["name"] = info.id + ":latest";
                m["model"] = info.id + ":latest";
                m["size"] = static_cast<int64_t>(info.meta.weight_bytes);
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

            JsonObject root;
            root["model_info"] = std::move(info_obj);
            root["capabilities"] = std::move(caps);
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
                send_openai_error(out_fd, 404, "Not Found", e.what(),
                                  "invalid_request_error", "model_not_found", stay_alive);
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
            try {
                engine = registry_.acquire(req_model);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 404, "Not Found", e.what(),
                                  "invalid_request_error", "model_not_found", stay_alive);
                if (!stay_alive) break;
                continue;
            }
            const ModelMetadata& mmeta = engine->metadata();

            std::string prompt = body_json.at_or_null("prompt").as_string();
            const JsonValue& opts = is_ollama_gen ? body_json.at_or_null("options") : body_json;
            SamplingParams sp = parse_sampling_params(body_json, opts, cfg_, *engine);
            bool stream = body_json.at_or_null("stream").as_bool(is_ollama_gen);

            std::vector<uint32_t> prompt_ids = engine->tokenize(prompt, true);
            if (prompt_ids.size() >= mmeta.max_context_tokens) {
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
                    GenerationResult gen = engine->generate(prompt_ids, sp);
                    JsonObject resp;
                    resp["model"] = mmeta.model_name;
                    resp["response"] = gen.text;
                    resp["done"] = true;
                    resp["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                    resp["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                    send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive);
                    if (!stay_alive) break;
                    continue;
                }

                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/x-ndjson\r\n"
                    "Connection: close\r\n\r\n";
                if (!write_all(out_fd, hdr)) break;
                GenerationResult gen = engine->generate(prompt_ids, sp, [&](uint32_t, std::string_view piece) {
                    JsonObject chunk;
                    chunk["model"] = mmeta.model_name;
                    chunk["response"] = std::string(piece);
                    chunk["done"] = false;
                    return write_all(out_fd, JsonValue(std::move(chunk)).dump() + "\n");
                });
                JsonObject done_obj;
                done_obj["model"] = mmeta.model_name;
                done_obj["response"] = "";
                done_obj["done"] = true;
                done_obj["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                done_obj["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                write_all(out_fd, JsonValue(std::move(done_obj)).dump() + "\n");
                break;
            }

            if (!stream) {
                GenerationResult gen = engine->generate(prompt_ids, sp);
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
                if (!stay_alive) break;
                continue;
            }

            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!write_all(out_fd, sse_hdr)) break;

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
                return write_all(out_fd, "data: " + JsonValue(std::move(ev)).dump() + "\n\n");
            };

            GenerationResult gen = engine->generate(prompt_ids, sp, [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                return send_cmpl_chunk(std::string(piece), JsonValue(nullptr));
            });
            send_cmpl_chunk("", JsonValue(gen.finish_reason), JsonValue(make_usage_json(gen.stats)));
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
            try {
                engine = registry_.acquire(req_model);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 404, "Not Found", e.what(),
                                  "invalid_request_error", "model_not_found", stay_alive);
                if (!stay_alive) break;
                continue;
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
            for (const auto& item : msgs_val.as_array()) {
                if (!item.is_object()) continue;
                ChatMessage cm;
                cm.role = item.at_or_null("role").as_string_or("user");
                cm.content = extract_message_text(item.at_or_null("content"));
                cm.tool_call_id = item.at_or_null("tool_call_id").as_string();
                if (item.at_or_null("tool_calls").is_array()) {
                    cm.tool_calls = item.at_or_null("tool_calls").as_array();
                }
                messages.push_back(std::move(cm));
            }

            JsonArray tools;
            if (body_json.at_or_null("tools").is_array()) {
                tools = body_json.at_or_null("tools").as_array();
            }

            const JsonValue& opts = is_ollama_chat ? body_json.at_or_null("options") : body_json;
            SamplingParams sp = parse_sampling_params(body_json, opts, cfg_, *engine);

            try {
                apply_response_format_and_tools_grammar(body_json, tools, sp);
            } catch (const std::exception& e) {
                send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                  "invalid_request_error", "invalid_schema_or_tools", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            bool stream = body_json.at_or_null("stream").as_bool(is_ollama_chat);
            bool include_usage_chunk = body_json.at_or_null("stream_options")
                                           .at_or_null("include_usage")
                                           .as_bool(true);

            std::string prompt_str = engine->format_chat(messages, tools, true);
            std::vector<uint32_t> prompt_ids = engine->tokenize(prompt_str, true);

            if (prompt_ids.size() >= mmeta.max_context_tokens) {
                send_openai_error(out_fd, 400, "Bad Request",
                                  "This session's prompt length (" + std::to_string(prompt_ids.size()) +
                                      ") exceeds the model's maximum context window (" +
                                      std::to_string(mmeta.max_context_tokens) + ").",
                                  "invalid_request_error", "context_length_exceeded", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            std::string completion_id = "chatcmpl-photon-" + std::to_string(created_ts);

            if (is_ollama_chat) {
                if (!stream) {
                    GenerationResult gen = engine->generate(prompt_ids, sp);
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = gen.text;
                    JsonObject resp;
                    resp["model"] = mmeta.model_name;
                    resp["message"] = std::move(msg);
                    resp["done"] = true;
                    resp["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                    resp["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                    send_json_response(out_fd, 200, "OK", JsonValue(std::move(resp)), stay_alive);
                    if (!stay_alive) break;
                    continue;
                }

                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/x-ndjson\r\n"
                    "Connection: close\r\n\r\n";
                if (!write_all(out_fd, hdr)) break;

                GenerationResult gen = engine->generate(prompt_ids, sp, [&](uint32_t, std::string_view piece) {
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = std::string(piece);
                    JsonObject chunk;
                    chunk["model"] = mmeta.model_name;
                    chunk["message"] = std::move(msg);
                    chunk["done"] = false;
                    return write_all(out_fd, JsonValue(std::move(chunk)).dump() + "\n");
                });

                JsonObject final_msg;
                final_msg["role"] = "assistant";
                final_msg["content"] = "";
                JsonObject done_obj;
                done_obj["model"] = mmeta.model_name;
                done_obj["message"] = std::move(final_msg);
                done_obj["done"] = true;
                done_obj["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                done_obj["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                write_all(out_fd, JsonValue(std::move(done_obj)).dump() + "\n");
                break;
            }

            if (!stream) {
                GenerationResult gen;
                try {
                    gen = engine->generate(prompt_ids, sp);
                } catch (const std::exception& e) {
                    send_openai_error(out_fd, 400, "Bad Request", e.what(),
                                      "invalid_request_error", "generation_failed", stay_alive);
                    if (!stay_alive) break;
                    continue;
                }
                ParsedAssistantReply parsed = engine->parse_assistant_output(gen.text);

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
                root["x_phollama_metrics"] = make_phollama_metrics_json(gen.stats);
                if (mmeta.is_photon) {
                    root["x_photon_metrics"] = make_photon_metrics_json(gen.stats);
                }

                send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
                if (!stay_alive) break;
                continue;
            }

            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!write_all(out_fd, sse_hdr)) break;

            auto send_sse_chunk = [&](JsonObject delta, const JsonValue& finish_reason,
                                      const JsonValue& usage_val = JsonValue(nullptr),
                                      const JsonValue& photon_metrics = JsonValue(nullptr),
                                      const JsonValue& phollama_metrics = JsonValue(nullptr)) -> bool {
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

                std::string wire = "data: " + JsonValue(std::move(ev)).dump() + "\n\n";
                return write_all(out_fd, wire);
            };

            {
                JsonObject role_delta;
                role_delta["role"] = "assistant";
                role_delta["content"] = "";
                if (!send_sse_chunk(std::move(role_delta), JsonValue(nullptr))) break;
            }

            enum class StreamSection { Normal, InThink, InToolCall };
            StreamSection state = StreamSection::Normal;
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

            GenerationResult gen = engine->generate(prompt_ids, sp, [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                stream_buf += piece;

                while (!stream_buf.empty()) {
                    if (state == StreamSection::Normal) {
                        size_t t_pos = stream_buf.find("<think>");
                        size_t tc_pos = has_tools ? stream_buf.find("<tool_call>") : std::string::npos;

                        if (t_pos != std::string::npos && (tc_pos == std::string::npos || t_pos < tc_pos)) {
                            if (!emit_text_delta(stream_buf.substr(0, t_pos))) return false;
                            stream_buf.erase(0, t_pos + 7);
                            state = StreamSection::InThink;
                        } else if (tc_pos != std::string::npos) {
                            if (!emit_text_delta(stream_buf.substr(0, tc_pos))) return false;
                            stream_buf.erase(0, tc_pos + 11);
                            state = StreamSection::InToolCall;
                        } else {
                            size_t hold = longest_suffix_prefix_len(stream_buf, "<think>");
                            if (has_tools) {
                                hold = std::max(hold, longest_suffix_prefix_len(stream_buf, "<tool_call>"));
                            }
                            size_t emit_len = stream_buf.size() - hold;
                            if (emit_len > 0) {
                                std::string safe = stream_buf.substr(0, emit_len);
                                stream_buf.erase(0, emit_len);
                                if (!emit_text_delta(std::move(safe))) return false;
                            }
                            break;
                        }
                    } else if (state == StreamSection::InThink) {
                        size_t end_pos = stream_buf.find("</think>");
                        if (end_pos != std::string::npos) {
                            if (!emit_reasoning_delta(stream_buf.substr(0, end_pos))) return false;
                            stream_buf.erase(0, end_pos + 8);
                            just_exited_think = true;
                            state = StreamSection::Normal;
                        } else {
                            size_t hold = longest_suffix_prefix_len(stream_buf, "</think>");
                            size_t emit_len = stream_buf.size() - hold;
                            if (emit_len > 0) {
                                std::string safe = stream_buf.substr(0, emit_len);
                                stream_buf.erase(0, emit_len);
                                if (!emit_reasoning_delta(std::move(safe))) return false;
                            }
                            break;
                        }
                    } else { // StreamSection::InToolCall
                        size_t end_pos = stream_buf.find("</tool_call>");
                        if (end_pos == std::string::npos) {
                            break;
                        }
                        std::string payload = trim_ws(std::string_view(stream_buf).substr(0, end_pos));
                        bool parsed_ok = false;
                        try {
                            JsonValue parsed = JsonValue::parse(payload);
                            if (parsed.is_object() && parsed.contains("name")) {
                                JsonObject fn;
                                fn["name"] = parsed.at_or_null("name").as_string();
                                const JsonValue& args = parsed.at_or_null("arguments");
                                fn["arguments"] = args.is_string() ? args.as_string() : args.dump();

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
                                parsed_ok = true;
                            }
                        } catch (...) {
                        }
                        if (!parsed_ok) {
                            std::string raw_block = "<tool_call>" + stream_buf.substr(0, end_pos) + "</tool_call>";
                            if (!emit_text_delta(std::move(raw_block))) return false;
                        }
                        stream_buf.erase(0, end_pos + 12);
                        state = StreamSection::Normal;
                    }
                }
                return true;
            });

            if (!stream_buf.empty()) {
                if (state == StreamSection::InThink) {
                    emit_reasoning_delta(std::move(stream_buf));
                } else if (state == StreamSection::InToolCall) {
                    emit_text_delta("<tool_call>" + stream_buf);
                } else {
                    emit_text_delta(std::move(stream_buf));
                }
                stream_buf.clear();
            }

            if (emitted_any_tool_call) {
                gen.finish_reason = "tool_calls";
            }

            send_sse_chunk(JsonObject{}, JsonValue(gen.finish_reason));

            if (include_usage_chunk) {
                JsonValue photon_m = mmeta.is_photon ? JsonValue(make_photon_metrics_json(gen.stats))
                                                     : JsonValue(nullptr);
                send_sse_chunk(JsonObject{}, JsonValue(nullptr),
                               JsonValue(make_usage_json(gen.stats)),
                               photon_m,
                               JsonValue(make_phollama_metrics_json(gen.stats)));
            }

            write_all(out_fd, "data: [DONE]\n\n");
            break;
        }

        send_openai_error(out_fd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path,
                          "invalid_request_error", "not_found", stay_alive);
        if (!stay_alive) break;
    } while (keep_alive && running_.load());

    return handled_any;
}

} // namespace phollama
