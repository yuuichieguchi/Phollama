#pragma once

#include "phollama/engine.hpp"
#include "phollama/photon.hpp"
#include "phollama/registry.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace phollama {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string unix_socket_path; // If non-empty, listens on Unix domain socket instead of TCP
    std::string models_dir = "./models"; // Directory where pulled models are stored & registered
    bool stdio_mode = false;      // If true, serves HTTP/1.1 requests sequentially over stdin/stdout pipes
    bool ollama_compat = false;   // If true, also exposes /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/pull
    InferenceMode default_mode = InferenceMode::RecGen;
    uint32_t max_concurrency = 8;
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
    bool serve_stream(int in_fd, int out_fd, bool keep_alive = false) const;
    void stop();

    uint16_t bound_port() const { return bound_port_; }
    const std::string& unix_socket_path() const { return cfg_.unix_socket_path; }

private:
    std::unique_ptr<ModelRegistry> owned_registry_;
    ModelRegistry& registry_;
    ServerConfig cfg_;
    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
};

} // namespace phollama
