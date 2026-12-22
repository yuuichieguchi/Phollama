#pragma once

#include <cstdint>
#include <string>

namespace phollama_desktop {

class ServerLauncher {
public:
    ServerLauncher() = default;
    ~ServerLauncher();

    ServerLauncher(const ServerLauncher&) = delete;
    ServerLauncher& operator=(const ServerLauncher&) = delete;

    // Locate sibling Phollama CLI binary next to PhollamaDesktop (or on PATH).
    static std::string find_phollama_binary();

    // Start `Phollama serve --host 127.0.0.1 --port <free_port> --desktop` and wait for /health 200 OK.
    bool start(std::string& err_out, int timeout_ms = 20000);

    // Stop child process cleanly (SIGTERM -> wait -> SIGKILL on POSIX; Job Object close on Windows).
    void stop();

    bool is_running() const;
    uint16_t port() const { return port_; }
    std::string base_url() const;
    std::string binary_path() const { return binary_path_; }

    // Simple loopback HTTP GET returning status code and body.
    static bool http_get_local(uint16_t port,
                               const std::string& path,
                               int& status_out,
                               std::string& body_out,
                               int timeout_ms = 2000);

    // Headless smoke test: launch bundled server, verify /health (desktop_mode: true) and /v1/setup/status,
    // shut down cleanly, and return 0 on success.
    static int run_smoke_test();

private:
    static uint16_t allocate_free_loopback_port();

    std::string binary_path_;
    uint16_t port_ = 0;
#if defined(_WIN32)
    void* proc_handle_ = nullptr;
    void* job_handle_ = nullptr;
#else
    int pid_ = -1;
#endif
};

} // namespace phollama_desktop
