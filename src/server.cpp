#include "phollama/server.hpp"
#include "phollama/json.hpp"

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

} // namespace

HttpServer::HttpServer(const PhotonEngine& engine, ServerConfig cfg)
    : engine_(engine), cfg_(std::move(cfg)) {
#ifdef SIGPIPE
    std::signal(SIGPIPE, SIG_IGN);
#endif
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

        const PhotonConfig& mcfg = engine_.config();

        if (req.method == "GET" && req.path == "/health") {
            JsonObject h;
            h["status"] = "ok";
            h["engine"] = "Phollama";
            h["architecture"] = "photon";
            h["model"] = mcfg.model_name;
            h["default_mode"] = (cfg_.default_mode == InferenceMode::RecGen) ? "recgen" : "hiergen";
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(h)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            JsonObject photon_meta;
            photon_meta["levels"] = static_cast<int64_t>(mcfg.num_levels());
            photon_meta["meta_context_size"] = static_cast<int64_t>(mcfg.meta_context_size());
            photon_meta["dtype"] = dtype_name(engine_.model_file().primary_dtype());

            JsonObject model_entry;
            model_entry["id"] = mcfg.model_name;
            model_entry["object"] = "model";
            model_entry["created"] = static_cast<int64_t>(1765000000);
            model_entry["owned_by"] = "Phollama";
            model_entry["context_window"] = static_cast<int64_t>(mcfg.max_context_tokens);
            model_entry["photon"] = std::move(photon_meta);

            JsonArray data_arr;
            data_arr.emplace_back(std::move(model_entry));

            JsonObject root;
            root["object"] = "list";
            root["data"] = std::move(data_arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.ollama_compat && req.method == "GET" && req.path == "/api/tags") {
            JsonObject details;
            details["family"] = "photon";
            details["format"] = "phuf";
            details["quantization_level"] = dtype_name(engine_.model_file().primary_dtype());

            JsonObject m;
            m["name"] = mcfg.model_name + ":latest";
            m["model"] = mcfg.model_name + ":latest";
            m["size"] = static_cast<int64_t>(engine_.model_file().total_weight_bytes());
            m["details"] = std::move(details);

            JsonArray arr;
            arr.emplace_back(std::move(m));
            JsonObject root;
            root["models"] = std::move(arr);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
        }

        if (cfg_.ollama_compat && req.method == "POST" && req.path == "/api/show") {
            JsonObject info;
            info["general.architecture"] = "photon";
            info["photon.context_length"] = static_cast<int64_t>(mcfg.max_context_tokens);
            JsonArray caps;
            caps.emplace_back("completion");
            caps.emplace_back("tools");

            JsonObject root;
            root["model_info"] = std::move(info);
            root["capabilities"] = std::move(caps);
            send_json_response(out_fd, 200, "OK", JsonValue(std::move(root)), stay_alive);
            if (!stay_alive) break;
            continue;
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

            SamplingParams sp;
            sp.mode = cfg_.default_mode;
            if (body_json.contains("x_photon_mode")) {
                std::string mstr = to_lower(body_json.at_or_null("x_photon_mode").as_string());
                if (mstr == "hiergen") sp.mode = InferenceMode::HierGen;
                else if (mstr == "recgen") sp.mode = InferenceMode::RecGen;
            }

            const JsonValue& opts = is_ollama_chat ? body_json.at_or_null("options") : body_json;
            if (opts.contains("temperature")) sp.temperature = static_cast<float>(opts.at_or_null("temperature").as_double(0.7));
            if (opts.contains("top_p")) sp.top_p = static_cast<float>(opts.at_or_null("top_p").as_double(0.9));
            if (opts.contains("top_k")) sp.top_k = static_cast<uint32_t>(opts.at_or_null("top_k").as_int(40));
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

            const JsonValue& stop_val = body_json.at_or_null("stop");
            if (stop_val.is_string()) {
                sp.stop_sequences.push_back(stop_val.as_string());
            } else if (stop_val.is_array()) {
                for (const auto& s : stop_val.as_array()) {
                    if (s.is_string()) sp.stop_sequences.push_back(s.as_string());
                }
            }
            sp.stop_sequences.push_back("<|im_end|>");

            bool stream = body_json.at_or_null("stream").as_bool(is_ollama_chat);
            bool include_usage_chunk = body_json.at_or_null("stream_options")
                                           .at_or_null("include_usage")
                                           .as_bool(true);

            std::string prompt_str = engine_.tokenizer().format_chat(messages, tools, true);
            std::vector<uint32_t> prompt_ids = engine_.tokenizer().encode(prompt_str, true);

            if (prompt_ids.size() > mcfg.max_context_tokens) {
                send_openai_error(out_fd, 400, "Bad Request",
                                  "This session's prompt length (" + std::to_string(prompt_ids.size()) +
                                      ") exceeds the model's maximum context window (" +
                                      std::to_string(mcfg.max_context_tokens) + ").",
                                  "invalid_request_error", "context_length_exceeded", stay_alive);
                if (!stay_alive) break;
                continue;
            }

            int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
            std::string completion_id = "chatcmpl-photon-" + std::to_string(created_ts);

            if (is_ollama_chat) {
                if (!stream) {
                    GenerationResult gen = engine_.generate(prompt_ids, sp);
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = gen.text;
                    JsonObject resp;
                    resp["model"] = mcfg.model_name;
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

                GenerationResult gen = engine_.generate(prompt_ids, sp, [&](uint32_t, std::string_view piece) {
                    JsonObject msg;
                    msg["role"] = "assistant";
                    msg["content"] = std::string(piece);
                    JsonObject chunk;
                    chunk["model"] = mcfg.model_name;
                    chunk["message"] = std::move(msg);
                    chunk["done"] = false;
                    return write_all(out_fd, JsonValue(std::move(chunk)).dump() + "\n");
                });

                JsonObject final_msg;
                final_msg["role"] = "assistant";
                final_msg["content"] = "";
                JsonObject done_obj;
                done_obj["model"] = mcfg.model_name;
                done_obj["message"] = std::move(final_msg);
                done_obj["done"] = true;
                done_obj["prompt_eval_count"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                done_obj["eval_count"] = static_cast<int64_t>(gen.stats.completion_tokens);
                write_all(out_fd, JsonValue(std::move(done_obj)).dump() + "\n");
                break;
            }

            if (!stream) {
                GenerationResult gen = engine_.generate(prompt_ids, sp);
                ParsedAssistantReply parsed = engine_.tokenizer().parse_assistant_output(gen.text);

                JsonObject message_obj;
                message_obj["role"] = "assistant";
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

                JsonObject usage;
                usage["prompt_tokens"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                usage["completion_tokens"] = static_cast<int64_t>(gen.stats.completion_tokens);
                usage["total_tokens"] = static_cast<int64_t>(gen.stats.prompt_tokens + gen.stats.completion_tokens);

                JsonObject root;
                root["id"] = completion_id;
                root["object"] = "chat.completion";
                root["created"] = created_ts;
                root["model"] = mcfg.model_name;
                root["choices"] = std::move(choices);
                root["usage"] = std::move(usage);
                root["x_photon_metrics"] = make_photon_metrics_json(gen.stats);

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
                                      const JsonValue& metrics_val = JsonValue(nullptr)) -> bool {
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
                ev["model"] = mcfg.model_name;
                ev["choices"] = std::move(choices);
                if (!usage_val.is_null()) ev["usage"] = usage_val;
                if (!metrics_val.is_null()) ev["x_photon_metrics"] = metrics_val;

                std::string wire = "data: " + JsonValue(std::move(ev)).dump() + "\n\n";
                return write_all(out_fd, wire);
            };

            {
                JsonObject role_delta;
                role_delta["role"] = "assistant";
                role_delta["content"] = "";
                if (!send_sse_chunk(std::move(role_delta), JsonValue(nullptr))) break;
            }

            GenerationResult gen = engine_.generate(prompt_ids, sp, [&](uint32_t, std::string_view piece) {
                if (piece.empty()) return true;
                JsonObject delta;
                delta["content"] = std::string(piece);
                return send_sse_chunk(std::move(delta), JsonValue(nullptr));
            });

            send_sse_chunk(JsonObject{}, JsonValue(gen.finish_reason));

            if (include_usage_chunk) {
                JsonObject usage;
                usage["prompt_tokens"] = static_cast<int64_t>(gen.stats.prompt_tokens);
                usage["completion_tokens"] = static_cast<int64_t>(gen.stats.completion_tokens);
                usage["total_tokens"] = static_cast<int64_t>(gen.stats.prompt_tokens + gen.stats.completion_tokens);
                send_sse_chunk(JsonObject{}, JsonValue(nullptr),
                               JsonValue(std::move(usage)),
                               JsonValue(make_photon_metrics_json(gen.stats)));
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
