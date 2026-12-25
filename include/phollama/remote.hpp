#pragma once

#include "phollama/json.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace phollama {

struct RemoteHostConfig {
    std::string name;
    std::string host;
    std::string user;
    uint16_t ssh_port = 0; // 0 = ssh default / ~/.ssh/config
    std::string identity_file;
    std::string ssh_config_file;
    uint16_t remote_port = 11435;
    std::string remote_workdir;
    std::string remote_models_dir;
    std::string default_model;
    std::vector<std::string> extra_serve_args;
    bool auto_bootstrap = true;
};

struct RemotesFileState {
    std::string last_active_target = "local";
    bool auto_reconnect = false;
    std::vector<RemoteHostConfig> remotes;
};

struct RemoteTunnelRecord {
    std::string name;
    std::string ssh_target;
    int64_t tunnel_pid = 0;
    uint16_t local_port = 0;
    uint16_t remote_port = 11435;
    std::string api_key;
    std::string remote_bin;
    std::string remote_os;
    std::string remote_arch;
    std::string remote_version;
    int64_t started_at_epoch_ms = 0;
};

struct RemoteProbeInfo {
    bool ok = false;
    std::string os;        // "linux", "darwin", "windows"
    std::string arch;      // "x86_64", "arm64"
    std::string shell;     // "posix", "powershell", "cmd"
    std::string binary_path;
    std::string version;   // e.g. "0.17.0"
    std::string error;
};

struct RemoteDaemonInfo {
    bool ok = false;
    bool running = false;
    bool healthy = false;
    int64_t pid = 0;
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string model;
    std::string api_key;
    std::string raw_error;
};

enum class RemoteConnState {
    Local,
    Connecting,
    Bootstrapping,
    StartingDaemon,
    OpeningTunnel,
    Connected,
    Reconnecting,
    Error,
};

std::string remote_conn_state_name(RemoteConnState st);

struct RemoteStatusSnapshot {
    std::string active_target = "local";
    RemoteConnState state = RemoteConnState::Local;
    std::string step_label;
    std::string last_error;
    std::vector<std::string> progress_log;
    uint16_t local_tunnel_port = 0;
    uint16_t remote_daemon_port = 0;
    std::string remote_api_key;
    std::string remote_os;
    std::string remote_arch;
    std::string remote_version;
    std::string remote_bin;
    std::string remote_model;
    std::vector<RemoteHostConfig> remotes;
};

// Pure helpers (exposed for unit testing).
std::string remotes_config_path();
std::string remote_tunnels_state_path();
bool validate_remote_host_config(const RemoteHostConfig& cfg, std::string& err_out);
bool parse_remote_spec(std::string_view spec, RemoteHostConfig& out, std::string& err_out);
std::string remote_host_key(const RemoteHostConfig& cfg);

JsonObject remote_host_to_json(const RemoteHostConfig& cfg);
RemoteHostConfig remote_host_from_json(const JsonValue& v);
JsonObject remote_status_to_json(const RemoteStatusSnapshot& st, bool include_api_key = false);

bool load_remotes_file(RemotesFileState& out);
bool save_remotes_file(const RemotesFileState& st, std::string& err_out);
bool load_remote_tunnels(std::vector<RemoteTunnelRecord>& out);
bool save_remote_tunnels(const std::vector<RemoteTunnelRecord>& list, std::string& err_out);

std::vector<std::string> build_ssh_base_args(const RemoteHostConfig& cfg,
                                             bool batch_mode,
                                             const std::string& control_path = "");
std::string build_posix_bootstrap_script(const std::string& target_version);
std::string build_windows_bootstrap_script(const std::string& target_version);
std::string build_posix_daemon_start_cmd(const RemoteHostConfig& cfg, const std::string& remote_bin);
std::string build_windows_daemon_start_cmd(const RemoteHostConfig& cfg, const std::string& remote_bin);

struct SshCmdResult {
    int exit_code = -1;
    std::string stdout_str;
    std::string stderr_str;
    bool timed_out = false;
    bool spawn_failed = false;
};

SshCmdResult run_ssh_command(const RemoteHostConfig& cfg,
                             const std::string& remote_cmd,
                             const std::string& stdin_data = "",
                             bool batch_mode = true,
                             uint32_t timeout_ms = 30000);

RemoteProbeInfo probe_remote_host(const RemoteHostConfig& cfg, bool batch_mode = true);

bool bootstrap_remote_phollama(const RemoteHostConfig& cfg,
                               RemoteProbeInfo& probe,
                               bool batch_mode,
                               const std::function<void(const std::string&)>& on_log,
                               std::string& err_out);

RemoteDaemonInfo ensure_remote_daemon(const RemoteHostConfig& cfg,
                                      const RemoteProbeInfo& probe,
                                      bool batch_mode,
                                      const std::function<void(const std::string&)>& on_log,
                                      std::string& err_out);

bool stop_remote_daemon_ssh(const RemoteHostConfig& cfg,
                            const std::string& known_bin,
                            bool batch_mode,
                            std::string& err_out);

// Resolve a saved name or ad-hoc SSH target and ensure a live local port-forward tunnel.
bool ensure_cli_remote_tunnel(const std::string& target_spec,
                              const std::string& ssh_config_override,
                              const std::string& identity_override,
                              bool auto_bootstrap,
                              uint16_t requested_local_port,
                              RemoteTunnelRecord& out_rec,
                              const std::function<void(const std::string&)>& on_log,
                              std::string& err_out);

bool disconnect_cli_remote_tunnel(const std::string& target_or_all, std::string& err_out);

// Manager owned by HttpServer for Web UI / Desktop App remote host switching & proxy.
class RemoteManager {
public:
    RemoteManager();
    ~RemoteManager();

    RemoteManager(const RemoteManager&) = delete;
    RemoteManager& operator=(const RemoteManager&) = delete;

    RemoteStatusSnapshot status() const;
    std::string active_target() const;

    // Fast path used by HttpServer proxy for every incoming request.
    bool get_proxy_endpoint(std::string& target_out,
                            RemoteConnState& state_out,
                            uint16_t& local_port_out,
                            std::string& api_key_out,
                            std::string& step_out,
                            std::string& error_out) const;

    bool upsert_remote(RemoteHostConfig cfg, std::string& err_out);
    bool remove_remote(const std::string& name, std::string& err_out);

    // Trigger async switch to "local" or a saved remote host name.
    bool select_target_async(const std::string& target, bool auto_bootstrap, std::string& err_out);

    // Disconnect active local tunnel and revert target to "local" (NEVER stops remote daemon: R1).
    void disconnect();

    // Explicitly stop remote daemon over SSH, then disconnect local tunnel if active.
    bool stop_remote_daemon(const std::string& name, std::string& err_out);

    // Terminate local tunnel subprocesses and join worker/watchdog threads (R1, R2).
    void shutdown_local_tunnels();

private:
    struct TunnelProc {
#if defined(_WIN32)
        void* handle = nullptr;
        int64_t pid = 0;
#else
        int pid = -1;
#endif
        uint16_t local_port = 0;
        uint16_t remote_port = 0;
        std::string control_path;
        RemoteHostConfig cfg;
    };

    void push_log_locked(const std::string& msg);
    void set_state(RemoteConnState st, const std::string& step, const std::string& err = "");
    void kill_tunnel_locked(TunnelProc& tp);
    bool is_tunnel_alive_locked(const TunnelProc& tp) const;
    void connect_worker(uint64_t generation, RemoteHostConfig cfg, bool auto_bootstrap);
    void watchdog_loop();
    void stop_connect_thread();

    mutable std::mutex mtx_;
    RemoteStatusSnapshot snap_;
    TunnelProc tunnel_;
    std::atomic<uint64_t> connect_gen_{0};
    std::atomic<bool> shutting_down_{false};
    bool watchdog_started_ = false;
    std::mutex watchdog_mtx_;
    std::condition_variable watchdog_cv_;
    std::thread connect_thread_;
    std::thread watchdog_thread_;
};

// CLI entrypoint: `Phollama remote <list|add|remove|connect|disconnect|status|stop> ...`
int run_remote_cli(int argc, char** argv);

} // namespace phollama
