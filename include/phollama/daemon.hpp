#pragma once

#include <cstdint>
#include <string>

namespace phollama {

struct DaemonState {
    int64_t pid = 0;
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string unix_socket;
    std::string model;
    std::string log_file;
    std::string api_key;
    int64_t started_at_epoch_ms = 0;
};

// State file path (respects PHOLLAMA_DAEMON_STATE env override, else ~/.phollama/daemon.json).
std::string daemon_state_file_path();

bool read_daemon_state(DaemonState& out);
bool write_daemon_state(const DaemonState& st, std::string& err_out);
void remove_daemon_state();

bool is_process_alive(int64_t pid);

// Wait until the daemon's /health endpoint responds 200 OK or timeout expires.
bool wait_for_daemon_ready(const DaemonState& st, uint32_t timeout_ms = 15000);

// CLI entrypoints: `Phollama status [--json]` and `Phollama stop [--timeout-ms N]`.
int run_status_cli(int argc, char** argv);
int run_stop_cli(int argc, char** argv);

} // namespace phollama
