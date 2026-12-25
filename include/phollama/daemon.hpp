#pragma once

#include <cstdint>
#include <string>
#include <vector>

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
// Returns false immediately if st.pid > 0 and the process exits.
bool wait_for_daemon_ready(const DaemonState& st, uint32_t timeout_ms = 60000);

// Pure helper (exposed for cross-platform unit tests): rebuild Windows CreateProcessW
// command line excluding --daemon / --tui and appending --daemon-child.
std::string build_windows_daemon_cmdline(const std::vector<std::string>& args);

// Spawn a detached background Phollama serve child process on Windows.
bool spawn_windows_detached_daemon(int argc, char** argv, const std::string& log_path,
                                   int64_t& out_pid, std::string& err_out);

// Spawn a detached background Phollama serve child process on POSIX via fork + setsid + execv
// so macOS Metal/XPC services start in a clean Mach task context.
bool spawn_posix_detached_daemon(int argc, char** argv, const std::string& log_path,
                                 int64_t& out_pid, std::string& err_out);

// CLI entrypoints: `Phollama status [--json] [--include-auth]` and `Phollama stop [--timeout-ms N]`.
int run_status_cli(int argc, char** argv);
int run_stop_cli(int argc, char** argv);

} // namespace phollama
