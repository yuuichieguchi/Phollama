#pragma once

#include "phollama/photon.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace phollama {

struct ServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string unix_socket_path; // If non-empty, listens on Unix domain socket instead of TCP
    bool stdio_mode = false;      // If true, serves HTTP/1.1 requests sequentially over stdin/stdout pipes
    bool ollama_compat = false;   // If true, also exposes /api/tags, /api/show, /api/chat
    InferenceMode default_mode = InferenceMode::RecGen;
    uint32_t max_concurrency = 8;
};

class HttpServer {
public:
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
    const PhotonEngine& engine_;
    ServerConfig cfg_;
    int listen_fd_ = -1;
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
};

} // namespace phollama
