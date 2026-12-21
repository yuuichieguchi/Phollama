#include "phollama/daemon.hpp"

#include "phollama/json.hpp"

#ifdef PHOLLAMA_HAS_CURL
#include <curl/curl.h>
#endif

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <csignal>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace phollama {

namespace {

#ifdef PHOLLAMA_HAS_CURL
size_t write_cb(char* ptr, size_t sz, size_t nm, void* ud) {
    static_cast<std::string*>(ud)->append(ptr, sz * nm);
    return sz * nm;
}
#endif

bool daemon_http_get(const DaemonState& st, const std::string& path, long& status_out, std::string& body_out) {
    status_out = 0;
    body_out.clear();
#ifdef PHOLLAMA_HAS_CURL
    CURL* curl = curl_easy_init();
    if (!curl) return false;
    std::string host = (st.host == "0.0.0.0" || st.host.empty()) ? "127.0.0.1" : st.host;
    std::string url = "http://" + host + ":" + std::to_string(st.port) + path;
    struct curl_slist* hdrs = nullptr;
    if (!st.api_key.empty()) {
        hdrs = curl_slist_append(hdrs, ("Authorization: Bearer " + st.api_key).c_str());
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    }
    if (!st.unix_socket.empty()) {
        curl_easy_setopt(curl, CURLOPT_UNIX_SOCKET_PATH, st.unix_socket.c_str());
        url = "http://localhost" + path;
    }
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, 2000L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body_out);
    CURLcode rc = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status_out);
    if (hdrs) curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);
    return rc == CURLE_OK;
#else
    (void)st;
    (void)path;
    return false;
#endif
}

} // namespace

std::string daemon_state_file_path() {
    if (const char* env_p = std::getenv("PHOLLAMA_DAEMON_STATE")) {
        if (*env_p != '\0') return std::string(env_p);
    }
#if defined(_WIN32)
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (home && *home != '\0') {
        return (std::filesystem::path(home) / ".phollama" / "daemon.json").string();
    }
    return ".phollama/daemon.json";
}

bool read_daemon_state(DaemonState& out) {
    std::ifstream ifs(daemon_state_file_path());
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        JsonValue j = JsonValue::parse(oss.str());
        if (!j.is_object()) return false;
        out.pid = j.at_or_null("pid").as_int(0);
        out.host = j.at_or_null("host").as_string();
        if (out.host.empty()) out.host = "127.0.0.1";
        out.port = static_cast<uint16_t>(j.at_or_null("port").as_int(11435));
        out.unix_socket = j.at_or_null("unix_socket").as_string();
        out.model = j.at_or_null("model").as_string();
        out.log_file = j.at_or_null("log_file").as_string();
        out.api_key = j.at_or_null("api_key").as_string();
        out.started_at_epoch_ms = j.at_or_null("started_at_epoch_ms").as_int(0);
        return out.pid > 0;
    } catch (...) {
        return false;
    }
}

bool write_daemon_state(const DaemonState& st, std::string& err_out) {
    std::filesystem::path p(daemon_state_file_path());
    std::error_code ec;
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    JsonObject j;
    j["pid"] = st.pid;
    j["host"] = st.host;
    j["port"] = static_cast<int64_t>(st.port);
    j["unix_socket"] = st.unix_socket;
    j["model"] = st.model;
    j["log_file"] = st.log_file;
    j["api_key"] = st.api_key;
    j["started_at_epoch_ms"] = st.started_at_epoch_ms;
    std::ofstream ofs(p.string(), std::ios::trunc);
    if (!ofs) {
        err_out = "Failed to write daemon state file: " + p.string();
        return false;
    }
    ofs << JsonValue(std::move(j)).dump() << "\n";
    return static_cast<bool>(ofs);
}

void remove_daemon_state() {
    std::error_code ec;
    std::filesystem::remove(daemon_state_file_path(), ec);
}

bool is_process_alive(int64_t pid) {
    if (pid <= 0) return false;
#if defined(_WIN32)
    return false;
#else
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;
#endif
}

bool wait_for_daemon_ready(const DaemonState& st, uint32_t timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        long code = 0;
        std::string body;
        if (daemon_http_get(st, "/health", code, body) && code == 200) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

int run_status_cli(int argc, char** argv) {
    bool json_out = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") json_out = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: Phollama status [--json]\n";
            return 0;
        }
    }
    DaemonState st;
    bool has = read_daemon_state(st);
    bool alive = has && is_process_alive(st.pid);
    long health_code = 0;
    std::string health_body;
    bool healthy = alive && daemon_http_get(st, "/health", health_code, health_body) && health_code == 200;

    if (json_out) {
        JsonObject o;
        o["running"] = alive;
        o["healthy"] = healthy;
        o["pid"] = has ? st.pid : 0;
        o["host"] = has ? st.host : "";
        o["port"] = has ? static_cast<int64_t>(st.port) : 0;
        o["model"] = has ? st.model : "";
        o["log_file"] = has ? st.log_file : "";
        o["state_file"] = daemon_state_file_path();
        std::cout << JsonValue(std::move(o)).dump() << "\n";
    } else if (!has || !alive) {
        std::cout << "Phollama daemon is not running.\n";
    } else {
        std::cout << "Phollama daemon is running (PID " << st.pid << ", "
                  << (healthy ? "healthy" : "unreachable") << ")\n"
                  << "  Endpoint : http://" << st.host << ":" << st.port << "\n"
                  << (st.model.empty() ? "" : ("  Model    : " + st.model + "\n"))
                  << (st.log_file.empty() ? "" : ("  Log      : " + st.log_file + "\n"));
    }
    return alive ? 0 : 1;
}

int run_stop_cli(int argc, char** argv) {
    uint32_t timeout_ms = 5000;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--timeout-ms" && i + 1 < argc) timeout_ms = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: Phollama stop [--timeout-ms 5000]\n";
            return 0;
        }
    }
#if defined(_WIN32)
    std::cerr << "Daemon stop is not supported on Windows.\n";
    return 1;
#else
    DaemonState st;
    if (!read_daemon_state(st)) {
        std::cout << "Phollama daemon is not running.\n";
        return 0;
    }
    if (!is_process_alive(st.pid)) {
        remove_daemon_state();
        std::cout << "Cleaned up stale daemon state (PID " << st.pid << " not alive).\n";
        return 0;
    }
    ::kill(static_cast<pid_t>(st.pid), SIGTERM);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (is_process_alive(st.pid) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (is_process_alive(st.pid)) {
        ::kill(static_cast<pid_t>(st.pid), SIGKILL);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    remove_daemon_state();
    std::cout << "Stopped Phollama daemon (PID " << st.pid << ").\n";
    return 0;
#endif
}

} // namespace phollama
