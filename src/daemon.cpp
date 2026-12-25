#include "phollama/daemon.hpp"

#include "phollama/json.hpp"
#include "socket_io.hpp"

#ifdef PHOLLAMA_HAS_CURL
#include <curl/curl.h>
#endif

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace phollama {

namespace {

#ifdef PHOLLAMA_HAS_CURL
size_t write_cb(char* ptr, size_t sz, size_t nm, void* ud) {
    static_cast<std::string*>(ud)->append(ptr, sz * nm);
    return sz * nm;
}
#endif

bool daemon_http_request(const DaemonState& st,
                         const std::string& method,
                         const std::string& path,
                         long& status_out,
                         std::string& body_out) {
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
    if (method == "POST") {
        curl_easy_setopt(curl, CURLOPT_POST, 1L);
        curl_easy_setopt(curl, CURLOPT_POSTFIELDS, "");
        curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, 0L);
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
    if (!st.unix_socket.empty()) return false;
    init_sockets();
    std::string host = (st.host == "0.0.0.0" || st.host.empty()) ? "127.0.0.1" : st.host;
    Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
#if defined(_WIN32)
    DWORD tv = 2000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    struct timeval tv{};
    tv.tv_sec = 2;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(st.port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
        ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_socket(fd);
        return false;
    }
    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << st.port << "\r\n"
        << "Connection: close\r\n";
    if (!st.api_key.empty()) {
        req << "Authorization: Bearer " << st.api_key << "\r\n";
    }
    if (method == "POST") {
        req << "Content-Length: 0\r\n";
    }
    req << "\r\n";
    std::string req_s = req.str();
    size_t sent = 0;
    while (sent < req_s.size()) {
        ssize_t n = socket_send(fd, req_s.data() + sent, req_s.size() - sent, 0);
        if (n <= 0) {
            close_socket(fd);
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buf[2048];
    while (raw.size() < 65536) {
        ssize_t n = socket_recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    close_socket(fd);
    if (raw.empty()) return false;
    size_t sp = raw.find(' ');
    if (sp != std::string::npos) status_out = std::atoi(raw.c_str() + sp + 1);
    size_t hend = raw.find("\r\n\r\n");
    if (hend != std::string::npos) body_out = raw.substr(hend + 4);
    return status_out > 0;
#endif
}

bool daemon_http_get(const DaemonState& st, const std::string& path, long& status_out, std::string& body_out) {
    return daemon_http_request(st, "GET", path, status_out, body_out);
}

std::string quote_windows_arg(const std::string& arg) {
    if (arg.empty()) return "\"\"";
    bool need_quotes = false;
    for (char c : arg) {
        if (c == ' ' || c == '\t' || c == '"') {
            need_quotes = true;
            break;
        }
    }
    if (!need_quotes) return arg;
    std::string out;
    out.push_back('"');
    size_t backslashes = 0;
    for (char c : arg) {
        if (c == '\\') {
            ++backslashes;
        } else if (c == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
            backslashes = 0;
        } else {
            out.append(backslashes, '\\');
            backslashes = 0;
            out.push_back(c);
        }
    }
    out.append(backslashes * 2, '\\');
    out.push_back('"');
    return out;
}

} // namespace

std::string build_windows_daemon_cmdline(const std::vector<std::string>& args) {
    std::string out;
    bool has_daemon_child = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (i > 0 && (a == "--daemon" || a == "--tui")) {
            continue;
        }
        if (a == "--daemon-child") {
            has_daemon_child = true;
        }
        if (!out.empty()) out.push_back(' ');
        out += quote_windows_arg(a);
    }
    if (!has_daemon_child) {
        if (!out.empty()) out.push_back(' ');
        out += "--daemon-child";
    }
    return out;
}

bool spawn_windows_detached_daemon(int argc, char** argv, const std::string& log_path,
                                   int64_t& out_pid, std::string& err_out) {
#if defined(_WIN32)
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc) + 1);
    wchar_t exe_buf[MAX_PATH] = {};
    DWORD exe_len = GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
    if (exe_len > 0) {
        int utf8_len = WideCharToMultiByte(CP_UTF8, 0, exe_buf, static_cast<int>(exe_len), nullptr, 0, nullptr, nullptr);
        std::string exe_utf8(static_cast<size_t>(utf8_len > 0 ? utf8_len : 0), '\0');
        if (utf8_len > 0) {
            WideCharToMultiByte(CP_UTF8, 0, exe_buf, static_cast<int>(exe_len), exe_utf8.data(), utf8_len, nullptr, nullptr);
        }
        args.push_back(exe_utf8);
    } else if (argc > 0 && argv[0]) {
        args.push_back(argv[0]);
    }
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i] ? argv[i] : "");
    }
    const std::string cmd_utf8 = build_windows_daemon_cmdline(args);
    int wlen = MultiByteToWideChar(CP_UTF8, 0, cmd_utf8.c_str(), -1, nullptr, 0);
    if (wlen <= 0) {
        err_out = "Failed to convert daemon command line to UTF-16.";
        return false;
    }
    std::vector<wchar_t> cmd_w(static_cast<size_t>(wlen));
    MultiByteToWideChar(CP_UTF8, 0, cmd_utf8.c_str(), -1, cmd_w.data(), wlen);

    std::filesystem::path lp(log_path);
    std::error_code ec;
    if (lp.has_parent_path()) {
        std::filesystem::create_directories(lp.parent_path(), ec);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE h_log = CreateFileW(lp.wstring().c_str(), FILE_APPEND_DATA,
                               FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h_log == INVALID_HANDLE_VALUE) {
        if (h_nul != INVALID_HANDLE_VALUE) CloseHandle(h_nul);
        err_out = "Failed to open daemon log file: " + log_path;
        return false;
    }

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = (h_nul != INVALID_HANDLE_VALUE) ? h_nul : INVALID_HANDLE_VALUE;
    si.hStdOutput = h_log;
    si.hStdError = h_log;

    PROCESS_INFORMATION pi{};
    DWORD flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB;
    BOOL ok = CreateProcessW(nullptr, cmd_w.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr, &si, &pi);
    if (!ok && GetLastError() == ERROR_ACCESS_DENIED) {
        flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW;
        ok = CreateProcessW(nullptr, cmd_w.data(), nullptr, nullptr, TRUE, flags, nullptr, nullptr, &si, &pi);
    }

    if (h_nul != INVALID_HANDLE_VALUE) CloseHandle(h_nul);
    CloseHandle(h_log);

    if (!ok) {
        err_out = "CreateProcessW failed for --daemon (error " + std::to_string(GetLastError()) + ").";
        return false;
    }
    out_pid = static_cast<int64_t>(pi.dwProcessId);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
#else
    (void)argc;
    (void)argv;
    (void)log_path;
    (void)out_pid;
    err_out = "spawn_windows_detached_daemon is only available on Windows.";
    return false;
#endif
}

bool spawn_posix_detached_daemon(int argc, char** argv, const std::string& log_path,
                                 int64_t& out_pid, std::string& err_out) {
#if defined(_WIN32)
    (void)argc;
    (void)argv;
    (void)log_path;
    (void)out_pid;
    err_out = "spawn_posix_detached_daemon is only available on POSIX.";
    return false;
#else
    err_out.clear();
    std::string exe_path;
#if defined(__APPLE__)
    uint32_t sz = 0;
    (void)_NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            exe_path = buf.c_str();
        }
    }
#elif defined(__linux__)
    char buf[4096];
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        exe_path = buf;
    }
#endif
    if (exe_path.empty() && argc > 0 && argv && argv[0]) {
        exe_path = argv[0];
    }
    if (exe_path.empty()) {
        err_out = "Failed to resolve Phollama executable path for --daemon.";
        return false;
    }

    std::vector<std::string> child_args;
    child_args.reserve(static_cast<size_t>(argc) + 4);
    child_args.push_back(exe_path);
    bool has_daemon_child = false;
    bool has_log_file = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i] ? argv[i] : "";
        if (a == "--daemon" || a == "--tui") continue;
        if (a == "--daemon-child") has_daemon_child = true;
        if (a == "--log-file") has_log_file = true;
        child_args.push_back(std::move(a));
    }
    if (!has_daemon_child) {
        child_args.push_back("--daemon-child");
    }
    if (!has_log_file && !log_path.empty()) {
        child_args.push_back("--log-file");
        child_args.push_back(log_path);
    }

    if (!log_path.empty()) {
        std::filesystem::path lp(log_path);
        if (lp.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(lp.parent_path(), ec);
        }
    }

    int err_pipe[2] = {-1, -1};
    if (::pipe(err_pipe) != 0) {
        err_out = std::string("pipe() failed for --daemon: ") + std::strerror(errno);
        return false;
    }
    (void)::fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
    (void)::fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);

    pid_t pid = ::fork();
    if (pid < 0) {
        int fe = errno;
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        err_out = std::string("fork() failed for --daemon mode: ") + std::strerror(fe);
        return false;
    }
    if (pid == 0) {
        ::close(err_pipe[0]);
        ::setsid();
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        if (!log_path.empty()) {
            int lfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
            if (lfd >= 0) {
                ::dup2(lfd, STDOUT_FILENO);
                ::dup2(lfd, STDERR_FILENO);
                ::close(lfd);
            }
        }
        std::vector<char*> cargv;
        cargv.reserve(child_args.size() + 1);
        for (const auto& s : child_args) {
            cargv.push_back(const_cast<char*>(s.c_str()));
        }
        cargv.push_back(nullptr);
        ::execv(exe_path.c_str(), cargv.data());
        int err = errno;
        (void)::write(err_pipe[1], &err, sizeof(err));
        ::close(err_pipe[1]);
        ::_exit(127);
    }

    ::close(err_pipe[1]);
    int child_errno = 0;
    ssize_t nr = 0;
    while ((nr = ::read(err_pipe[0], &child_errno, sizeof(child_errno))) < 0 && errno == EINTR) {}
    ::close(err_pipe[0]);
    if (nr > 0) {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        err_out = std::string("execv() failed for --daemon: ") + std::strerror(child_errno);
        return false;
    }
    out_pid = static_cast<int64_t>(pid);
    return true;
#endif
}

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
    const std::string tmp_path = p.string() + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err_out = "Failed to write daemon state file: " + p.string();
            return false;
        }
        ofs << JsonValue(std::move(j)).dump() << "\n";
        ofs.flush();
        if (!ofs) {
            err_out = "Failed to flush daemon state file: " + p.string();
            return false;
        }
    }
#if !defined(_WIN32)
    (void)::chmod(tmp_path.c_str(), 0600);
#endif
    std::filesystem::rename(tmp_path, p, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        err_out = "Failed to atomically rename daemon state file: " + p.string();
        return false;
    }
#if !defined(_WIN32)
    (void)::chmod(p.c_str(), 0600);
#endif
    return true;
}

void remove_daemon_state() {
    std::error_code ec;
    std::filesystem::remove(daemon_state_file_path(), ec);
}

bool is_process_alive(int64_t pid) {
    if (pid <= 0) return false;
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        return GetLastError() == ERROR_ACCESS_DENIED;
    }
    DWORD code = 0;
    BOOL ok = GetExitCodeProcess(h, &code);
    CloseHandle(h);
    return ok && code == STILL_ACTIVE;
#else
    if (::kill(static_cast<pid_t>(pid), 0) != 0) {
        return errno == EPERM;
    }
#if defined(__linux__)
    std::ifstream st_ifs("/proc/" + std::to_string(pid) + "/status");
    if (st_ifs) {
        std::string line;
        while (std::getline(st_ifs, line)) {
            if (line.rfind("State:", 0) == 0) {
                size_t p = 6;
                while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
                if (p < line.size() && (line[p] == 'Z' || line[p] == 'X')) {
                    return false;
                }
                break;
            }
        }
    }
#endif
    return true;
#endif
}

bool wait_for_daemon_ready(const DaemonState& st, uint32_t timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
#if !defined(_WIN32)
        if (st.pid > 0) {
            int wstatus = 0;
            pid_t wr = ::waitpid(static_cast<pid_t>(st.pid), &wstatus, WNOHANG);
            if (wr == static_cast<pid_t>(st.pid)) {
                return false;
            }
        }
#endif
        if (st.pid > 0 && !is_process_alive(st.pid)) {
            return false;
        }
        DaemonState probe = st;
        DaemonState disk;
        if (read_daemon_state(disk) && (st.pid <= 0 || disk.pid == st.pid) && disk.port > 0) {
            probe.port = disk.port;
            if (!disk.host.empty()) probe.host = disk.host;
            if (!disk.api_key.empty()) probe.api_key = disk.api_key;
        }
        if (probe.port > 0 || !probe.unix_socket.empty()) {
            long code = 0;
            std::string body;
            if (daemon_http_get(probe, "/health", code, body) && code == 200) {
                return true;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

int run_status_cli(int argc, char** argv) {
    bool json_out = false;
    bool include_auth = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--json") json_out = true;
        else if (a == "--include-auth") include_auth = true;
        else if (a == "-h" || a == "--help") {
            std::cout << "Usage: Phollama status [--json] [--include-auth]\n";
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
        o["unix_socket"] = has ? st.unix_socket : "";
        o["model"] = has ? st.model : "";
        o["log_file"] = has ? st.log_file : "";
        o["state_file"] = daemon_state_file_path();
        if (include_auth && has) {
            o["api_key"] = st.api_key;
        }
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
#if defined(_WIN32)
    long code = 0;
    std::string body;
    (void)daemon_http_request(st, "POST", "/v1/daemon/shutdown", code, body);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (is_process_alive(st.pid) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (is_process_alive(st.pid)) {
        HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, static_cast<DWORD>(st.pid));
        if (h) {
            TerminateProcess(h, 0);
            WaitForSingleObject(h, 2000);
            CloseHandle(h);
        }
    }
#else
    ::kill(static_cast<pid_t>(st.pid), SIGTERM);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (is_process_alive(st.pid) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (is_process_alive(st.pid)) {
        ::kill(static_cast<pid_t>(st.pid), SIGKILL);
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
#endif
    remove_daemon_state();
    std::cout << "Stopped Phollama daemon (PID " << st.pid << ").\n";
    return 0;
}

} // namespace phollama
