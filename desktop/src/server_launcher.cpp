#include "server_launcher.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <sys/prctl.h>
#endif
#endif

namespace phollama_desktop {
namespace {

namespace fs = std::filesystem;

std::string executable_path() {
#if defined(_WIN32)
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return (n > 0) ? fs::path(std::wstring(buf, n)).string() : std::string();
#elif defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    std::string buf(sz + 1, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
        buf.resize(std::strlen(buf.c_str()));
        std::error_code ec;
        auto c = fs::weakly_canonical(buf, ec);
        return (!ec && !c.empty()) ? c.string() : buf;
    }
    return {};
#else
    char buf[4096] = {};
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
#endif
}

bool is_exec_file(const fs::path& p) {
    std::error_code ec;
    if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) return false;
#if defined(_WIN32)
    return true;
#else
    return ::access(p.c_str(), X_OK) == 0;
#endif
}

int parse_http_status(const std::string& raw) {
    size_t sp = raw.find(' ');
    if (sp == std::string::npos || sp + 4 > raw.size()) return 0;
    return std::atoi(raw.c_str() + sp + 1);
}

std::string parse_http_body(const std::string& raw) {
    size_t pos = raw.find("\r\n\r\n");
    if (pos == std::string::npos) return {};
    return raw.substr(pos + 4);
}

} // namespace

ServerLauncher::~ServerLauncher() {
    stop();
}

std::string ServerLauncher::find_phollama_binary() {
    if (const char* env_bin = std::getenv("PHOLLAMA_BIN"); env_bin && *env_bin != '\0') {
        if (is_exec_file(fs::path(env_bin))) return std::string(env_bin);
    }
    const fs::path self = executable_path();
    const fs::path self_dir = self.parent_path();
#if defined(_WIN32)
    const std::vector<fs::path> cands = {
        self_dir / "Phollama.exe",
        self_dir.parent_path() / "Phollama.exe",
    };
#else
#if defined(__APPLE__)
    const std::vector<fs::path> cands = {
        self_dir / "Phollama",
        self_dir.parent_path() / "Resources" / "Phollama",
        self_dir.parent_path() / "bin" / "Phollama",
        self_dir.parent_path().parent_path().parent_path() / "Phollama",
    };
#else
    const std::vector<fs::path> cands = {
        self_dir / "Phollama",
        self_dir.parent_path() / "Resources" / "Phollama",
        self_dir.parent_path() / "bin" / "Phollama",
    };
#endif
#endif
    for (const auto& c : cands) {
        if (is_exec_file(c)) return c.string();
    }
#if !defined(_WIN32)
    if (const char* path_env = std::getenv("PATH"); path_env && *path_env != '\0') {
        std::istringstream iss(path_env);
        std::string dir;
        while (std::getline(iss, dir, ':')) {
            if (dir.empty()) continue;
            fs::path c = fs::path(dir) / "Phollama";
            if (is_exec_file(c)) return c.string();
        }
    }
#endif
    return {};
}

uint16_t ServerLauncher::allocate_free_loopback_port() {
#if defined(_WIN32)
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return 0;
#else
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    uint16_t port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
#if defined(_WIN32)
    ::closesocket(fd);
#else
    ::close(fd);
#endif
    return port;
}

bool ServerLauncher::http_get_local(uint16_t port,
                                    const std::string& path,
                                    int& status_out,
                                    std::string& body_out,
                                    int timeout_ms) {
    status_out = 0;
    body_out.clear();
#if defined(_WIN32)
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
    SOCKET fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return false;
    DWORD tv = static_cast<DWORD>(timeout_ms);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
#if defined(_WIN32)
        ::closesocket(fd);
#else
        ::close(fd);
#endif
        return false;
    }
    const std::string req = "GET " + path + " HTTP/1.1\r\n"
                            "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                            "Connection: close\r\n\r\n";
    ::send(fd, req.data(), static_cast<int>(req.size()), 0);
    std::string raw;
    char buf[4096];
    while (true) {
        int n = static_cast<int>(::recv(fd, buf, sizeof(buf), 0));
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
#if defined(_WIN32)
    ::closesocket(fd);
#else
    ::close(fd);
#endif
    if (raw.empty()) return false;
    status_out = parse_http_status(raw);
    body_out = parse_http_body(raw);
    return status_out > 0;
}

std::string ServerLauncher::base_url() const {
    if (port_ == 0) return {};
    return "http://127.0.0.1:" + std::to_string(port_);
}

bool ServerLauncher::is_running() const {
#if defined(_WIN32)
    if (!proc_handle_) return false;
    DWORD code = 0;
    return GetExitCodeProcess(static_cast<HANDLE>(proc_handle_), &code) && code == STILL_ACTIVE;
#else
    if (pid_ <= 0) return false;
    int status = 0;
    pid_t r = ::waitpid(static_cast<pid_t>(pid_), &status, WNOHANG);
    return r == 0;
#endif
}

bool ServerLauncher::start(std::string& err_out, int timeout_ms) {
    stop();
    binary_path_ = find_phollama_binary();
    if (binary_path_.empty()) {
        err_out = "Could not locate bundled Phollama backend binary.";
        return false;
    }
    port_ = allocate_free_loopback_port();
    if (port_ == 0) {
        err_out = "Failed to allocate a free loopback TCP port.";
        return false;
    }

    const std::string port_str = std::to_string(port_);

#if defined(_WIN32)
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }
    std::string cmd = "\"" + binary_path_ + "\" serve --host 127.0.0.1 --port " + port_str + " --desktop";
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        if (job) CloseHandle(job);
        err_out = "CreateProcess failed for Phollama backend.";
        return false;
    }
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    CloseHandle(pi.hThread);
    proc_handle_ = pi.hProcess;
    job_handle_ = job;
#else
    pid_t child = ::fork();
    if (child < 0) {
        err_out = "fork() failed while starting Phollama backend.";
        return false;
    }
    if (child == 0) {
#if defined(__linux__)
        ::prctl(PR_SET_PDEATHSIG, SIGTERM);
#endif
        int dn = ::open("/dev/null", O_RDONLY);
        if (dn >= 0) {
            ::dup2(dn, STDIN_FILENO);
            ::close(dn);
        }
        ::execl(binary_path_.c_str(), binary_path_.c_str(),
                "serve", "--host", "127.0.0.1", "--port", port_str.c_str(),
                "--desktop", static_cast<char*>(nullptr));
        ::_exit(127);
    }
    pid_ = static_cast<int>(child);
#endif

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    int attempt = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!is_running()) {
            err_out = "Phollama backend exited prematurely during startup.";
            stop();
            return false;
        }
        int status = 0;
        std::string body;
        if (http_get_local(port_, "/health", status, body, 250) && status == 200) {
            return true;
        }
        const int sleep_ms = (attempt < 30) ? 15 : 50;
        ++attempt;
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    err_out = "Timed out waiting for Phollama backend /health on port " + port_str;
    stop();
    return false;
}

void ServerLauncher::stop() {
#if defined(_WIN32)
    if (job_handle_) {
        CloseHandle(static_cast<HANDLE>(job_handle_));
        job_handle_ = nullptr;
    }
    if (proc_handle_) {
        HANDLE h = static_cast<HANDLE>(proc_handle_);
        TerminateProcess(h, 0);
        WaitForSingleObject(h, 3000);
        CloseHandle(h);
        proc_handle_ = nullptr;
    }
#else
    if (pid_ > 0) {
        const pid_t p = static_cast<pid_t>(pid_);
        ::kill(p, SIGTERM);
        int status = 0;
        bool reaped = false;
        for (int i = 0; i < 40; ++i) {
            pid_t r = ::waitpid(p, &status, WNOHANG);
            if (r == p || r < 0) {
                reaped = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!reaped) {
            ::kill(p, SIGKILL);
            ::waitpid(p, &status, 0);
        }
        pid_ = -1;
    }
#endif
    port_ = 0;
}

int ServerLauncher::run_smoke_test() {
    ServerLauncher launcher;
    std::string err;
    if (!launcher.start(err, 20000)) {
        std::cerr << "[smoke-test] FAIL: " << err << "\n";
        return 1;
    }
    int st_health = 0;
    std::string body_health;
    if (!http_get_local(launcher.port(), "/health", st_health, body_health, 3000) ||
        st_health != 200 || body_health.find("\"desktop_mode\":true") == std::string::npos) {
        std::cerr << "[smoke-test] FAIL: /health status=" << st_health << " body=" << body_health << "\n";
        launcher.stop();
        return 2;
    }
    int st_setup = 0;
    std::string body_setup;
    if (!http_get_local(launcher.port(), "/v1/setup/status", st_setup, body_setup, 15000) ||
        st_setup != 200 || body_setup.find("\"volumes\"") == std::string::npos) {
        std::cerr << "[smoke-test] FAIL: /v1/setup/status status=" << st_setup << "\n";
        launcher.stop();
        return 3;
    }
    int st_cfg = 0;
    std::string body_cfg;
    if (!http_get_local(launcher.port(), "/v1/engine/config", st_cfg, body_cfg, 3000) ||
        st_cfg != 200 ||
        body_cfg.find("\"kv_virtual_mode\"") == std::string::npos ||
        body_cfg.find("\"moe_cache_routing\"") == std::string::npos) {
        std::cerr << "[smoke-test] FAIL: /v1/engine/config status=" << st_cfg << " body=" << body_cfg << "\n";
        launcher.stop();
        return 4;
    }
    int st_ui = 0;
    std::string body_ui;
    if (!http_get_local(launcher.port(), "/", st_ui, body_ui, 3000) ||
        st_ui != 200 ||
        body_ui.find("setupWizardModal") == std::string::npos ||
        body_ui.find("ctxSizeSelect") == std::string::npos ||
        body_ui.find("kvVirtualSelect") == std::string::npos ||
        body_ui.find("kvVirtualQuantSelect") == std::string::npos ||
        body_ui.find("moeCacheRoutingSelect") == std::string::npos ||
        body_ui.find("applyEngineCfgBtn") == std::string::npos ||
        body_ui.find("vkvHudRow") == std::string::npos) {
        std::cerr << "[smoke-test] FAIL: Web UI missing expected controls (status=" << st_ui << ")\n";
        launcher.stop();
        return 5;
    }
    std::cout << "[smoke-test] PASS: binary=" << launcher.binary_path()
              << " port=" << launcher.port()
              << " health=200 setup=200 engine_cfg=200 ui=200\n";
    launcher.stop();
    if (launcher.is_running()) {
        std::cerr << "[smoke-test] FAIL: backend still running after stop()\n";
        return 6;
    }
    return 0;
}

} // namespace phollama_desktop
