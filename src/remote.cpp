#include "phollama/remote.hpp"

#include "phollama/daemon.hpp"
#include "phollama/version.hpp"
#include "socket_io.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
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

namespace fs = std::filesystem;

constexpr size_t kMaxProgressLogLines = 80;

int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

std::string trim_s(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return std::string(sv);
}

std::string to_lower_s(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_allowed_chars(std::string_view s, const char* extra_chars) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c == '\0' || c < 0x20u || c == 0x7Fu) return false;
        if (std::isalnum(c)) continue;
        if (std::strchr(extra_chars, static_cast<char>(c)) != nullptr) continue;
        return false;
    }
    return true;
}

std::string shell_single_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('\'');
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

std::string ps_single_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('\'');
    for (char c : s) {
        if (c == '\'') out += "''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

std::string user_home_dir() {
#if defined(_WIN32)
    const char* h = std::getenv("USERPROFILE");
#else
    const char* h = std::getenv("HOME");
#endif
    return (h && *h != '\0') ? std::string(h) : std::string(".");
}

std::string resolve_ssh_binary() {
    if (const char* env_ssh = std::getenv("PHOLLAMA_SSH_BIN"); env_ssh && *env_ssh != '\0') {
        return std::string(env_ssh);
    }
    return "ssh";
}

std::string self_executable_path() {
    if (const char* env_bin = std::getenv("PHOLLAMA_BIN"); env_bin && *env_bin != '\0') {
        return std::string(env_bin);
    }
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

std::string local_os_name() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "darwin";
#else
    return "linux";
#endif
}

std::string local_arch_name() {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm64__)
    return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#else
    return "unknown";
#endif
}

std::string normalize_arch(std::string_view raw) {
    std::string low = to_lower_s(trim_s(raw));
    if (low == "x86_64" || low == "amd64" || low == "x64") return "x86_64";
    if (low == "aarch64" || low == "arm64") return "arm64";
    return low;
}

std::string parse_version_token(std::string_view text) {
    // Expected: "Phollama v0.17.0 (abc123)" or "0.17.0"
    size_t start = 0;
    while (start < text.size()) {
        if ((text[start] == 'v' || text[start] == 'V') && start + 1 < text.size() &&
            std::isdigit(static_cast<unsigned char>(text[start + 1]))) {
            ++start;
            break;
        }
        if (std::isdigit(static_cast<unsigned char>(text[start]))) {
            break;
        }
        ++start;
    }
    size_t end = start;
    while (end < text.size() &&
           (std::isdigit(static_cast<unsigned char>(text[end])) || text[end] == '.')) {
        ++end;
    }
    std::string v = std::string(text.substr(start, end - start));
    return (v.find('.') != std::string::npos) ? v : "";
}

int compare_simple_semver(const std::string& a, const std::string& b) {
    auto split3 = [](const std::string& s) {
        std::array<unsigned long, 3> out{0, 0, 0};
        size_t pos = 0;
        for (size_t i = 0; i < 3 && pos <= s.size(); ++i) {
            size_t dot = s.find('.', pos);
            std::string tok = (dot == std::string::npos) ? s.substr(pos) : s.substr(pos, dot - pos);
            if (!tok.empty()) out[i] = std::strtoul(tok.c_str(), nullptr, 10);
            if (dot == std::string::npos) break;
            pos = dot + 1;
        }
        return out;
    };
    auto pa = split3(a);
    auto pb = split3(b);
    for (size_t i = 0; i < 3; ++i) {
        if (pa[i] != pb[i]) return (pa[i] < pb[i]) ? -1 : 1;
    }
    return 0;
}

uint64_t fnv1a_64(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string make_control_path(const RemoteHostConfig& cfg) {
#if defined(_WIN32)
    (void)cfg;
    return {};
#else
    std::string dir = "/tmp/phollama-ssh-" + std::to_string(static_cast<unsigned long>(::getuid()));
    std::error_code ec;
    fs::create_directories(dir, ec);
    (void)::chmod(dir.c_str(), 0700);
    std::string key = cfg.user + "@" + cfg.host + ":" + std::to_string(cfg.ssh_port) + "|" + cfg.ssh_config_file;
    std::ostringstream oss;
    oss << dir << "/cm-" << std::hex << std::setfill('0') << std::setw(16) << fnv1a_64(key);
    return oss.str();
#endif
}

bool write_secure_file(const std::string& path, const std::string& content, std::string& err_out) {
    fs::path p(path);
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    const std::string tmp = path + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            err_out = "Failed to open temp file for writing: " + tmp;
            return false;
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs) {
            err_out = "Failed to write file: " + tmp;
            return false;
        }
    }
#if !defined(_WIN32)
    (void)::chmod(tmp.c_str(), 0600);
#endif
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(tmp, ec);
        err_out = "Failed to atomically replace file: " + path;
        return false;
    }
#if !defined(_WIN32)
    (void)::chmod(path.c_str(), 0600);
#endif
    return true;
}

uint16_t allocate_free_loopback_port() {
    init_sockets();
    Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;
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
    close_socket(fd);
    return port;
}

bool loopback_http_get(uint16_t port,
                       const std::string& path,
                       const std::string& api_key,
                       int& status_out,
                       std::string& body_out,
                       int timeout_ms = 1200) {
    status_out = 0;
    body_out.clear();
    if (port == 0) return false;
    init_sockets();
    Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
#if defined(_WIN32)
    DWORD tv = static_cast<DWORD>(timeout_ms);
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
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
        close_socket(fd);
        return false;
    }
    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Connection: close\r\n";
    if (!api_key.empty()) req << "Authorization: Bearer " << api_key << "\r\n";
    req << "\r\n";
    std::string rs = req.str();
    size_t sent = 0;
    while (sent < rs.size()) {
        ssize_t n = socket_send(fd, rs.data() + sent, rs.size() - sent, 0);
        if (n <= 0) {
            close_socket(fd);
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buf[4096];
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
}

#if defined(_WIN32)
std::string quote_win_arg(const std::string& arg) {
    if (arg.empty()) return "\"\"";
    bool q = false;
    for (char c : arg) {
        if (c == ' ' || c == '\t' || c == '"') { q = true; break; }
    }
    if (!q) return arg;
    std::string out = "\"";
    size_t bs = 0;
    for (char c : arg) {
        if (c == '\\') { ++bs; }
        else if (c == '"') { out.append(bs * 2 + 1, '\\'); out.push_back('"'); bs = 0; }
        else { out.append(bs, '\\'); bs = 0; out.push_back(c); }
    }
    out.append(bs * 2, '\\');
    out.push_back('"');
    return out;
}
#endif

SshCmdResult run_argv_with_timeout(const std::vector<std::string>& argv,
                                   const std::string& stdin_data,
                                   uint32_t timeout_ms) {
    SshCmdResult res;
    if (argv.empty()) {
        res.spawn_failed = true;
        res.stderr_str = "Empty argv";
        return res;
    }
#if defined(_WIN32)
    std::string cmdline;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i > 0) cmdline.push_back(' ');
        cmdline += quote_win_arg(argv[i]);
    }
    int wlen = MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wcmd(static_cast<size_t>(wlen > 0 ? wlen : 1), L'\0');
    if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, wcmd.data(), wlen);

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
    if (!CreatePipe(&in_r, &in_w, &sa, 0) ||
        !CreatePipe(&out_r, &out_w, &sa, 0) ||
        !CreatePipe(&err_r, &err_w, &sa, 0)) {
        res.spawn_failed = true;
        return res;
    }
    SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = in_r;
    si.hStdOutput = out_w;
    si.hStdError = err_w;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        CloseHandle(in_r); CloseHandle(in_w);
        CloseHandle(out_r); CloseHandle(out_w);
        CloseHandle(err_r); CloseHandle(err_w);
        res.spawn_failed = true;
        res.stderr_str = "CreateProcessW failed (" + std::to_string(GetLastError()) + ")";
        return res;
    }
    CloseHandle(in_r);
    CloseHandle(out_w);
    CloseHandle(err_w);

    std::thread stdin_thr([in_w, stdin_data]() {
        size_t off = 0;
        while (off < stdin_data.size()) {
            DWORD written = 0;
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(65536, stdin_data.size() - off));
            if (!WriteFile(in_w, stdin_data.data() + off, chunk, &written, nullptr) || written == 0) break;
            off += written;
        }
        CloseHandle(in_w);
    });
    std::thread out_thr([out_r, &res]() {
        char buf[4096];
        DWORD n = 0;
        while (ReadFile(out_r, buf, sizeof(buf), &n, nullptr) && n > 0) {
            if (res.stdout_str.size() < 4 * 1024 * 1024) res.stdout_str.append(buf, n);
        }
        CloseHandle(out_r);
    });
    std::thread err_thr([err_r, &res]() {
        char buf[4096];
        DWORD n = 0;
        while (ReadFile(err_r, buf, sizeof(buf), &n, nullptr) && n > 0) {
            if (res.stderr_str.size() < 1 * 1024 * 1024) res.stderr_str.append(buf, n);
        }
        CloseHandle(err_r);
    });

    DWORD wr = WaitForSingleObject(pi.hProcess, timeout_ms);
    if (wr == WAIT_TIMEOUT) {
        res.timed_out = true;
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 2000);
    }
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    res.exit_code = static_cast<int>(exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (stdin_thr.joinable()) stdin_thr.join();
    if (out_thr.joinable()) out_thr.join();
    if (err_thr.joinable()) err_thr.join();
    return res;
#else
    int in_p[2] = {-1, -1};
    int out_p[2] = {-1, -1};
    int err_p[2] = {-1, -1};
    if (::pipe(in_p) != 0 || ::pipe(out_p) != 0 || ::pipe(err_p) != 0) {
        if (in_p[0] >= 0) { ::close(in_p[0]); ::close(in_p[1]); }
        if (out_p[0] >= 0) { ::close(out_p[0]); ::close(out_p[1]); }
        if (err_p[0] >= 0) { ::close(err_p[0]); ::close(err_p[1]); }
        res.spawn_failed = true;
        res.stderr_str = "pipe() failed";
        return res;
    }
    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_p[0]); ::close(in_p[1]);
        ::close(out_p[0]); ::close(out_p[1]);
        ::close(err_p[0]); ::close(err_p[1]);
        res.spawn_failed = true;
        res.stderr_str = "fork() failed";
        return res;
    }
    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(in_p[0], STDIN_FILENO);
        ::dup2(out_p[1], STDOUT_FILENO);
        ::dup2(err_p[1], STDERR_FILENO);
        ::close(in_p[0]); ::close(in_p[1]);
        ::close(out_p[0]); ::close(out_p[1]);
        ::close(err_p[0]); ::close(err_p[1]);
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }

    ::close(in_p[0]);
    ::close(out_p[1]);
    ::close(err_p[1]);

    // Non-blocking fds so we can multiplex stdin/stdout/stderr with timeout.
    for (int fd : {in_p[1], out_p[0], err_p[0]}) {
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }

    size_t in_off = 0;
    int in_fd = in_p[1];
    int out_fd = out_p[0];
    int err_fd = err_p[0];
    if (stdin_data.empty()) {
        ::close(in_fd);
        in_fd = -1;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[8192];
    while (in_fd >= 0 || out_fd >= 0 || err_fd >= 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            res.timed_out = true;
            ::kill(-pid, SIGKILL);
            break;
        }
        int rem_ms = static_cast<int>(std::min<int64_t>(
            200, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        struct pollfd pfds[3]{};
        nfds_t nf = 0;
        int idx_in = -1, idx_out = -1, idx_err = -1;
        if (in_fd >= 0) { idx_in = static_cast<int>(nf); pfds[nf++] = {in_fd, POLLOUT, 0}; }
        if (out_fd >= 0) { idx_out = static_cast<int>(nf); pfds[nf++] = {out_fd, POLLIN, 0}; }
        if (err_fd >= 0) { idx_err = static_cast<int>(nf); pfds[nf++] = {err_fd, POLLIN, 0}; }
        int pr = ::poll(pfds, nf, std::max(1, rem_ms));
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (idx_in >= 0 && (pfds[idx_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            size_t chunk = std::min<size_t>(65536, stdin_data.size() - in_off);
            ssize_t w = (chunk > 0) ? ::write(in_fd, stdin_data.data() + in_off, chunk) : 0;
            if (w > 0) {
                in_off += static_cast<size_t>(w);
                if (in_off >= stdin_data.size()) { ::close(in_fd); in_fd = -1; }
            } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                // Retry next poll
            } else {
                ::close(in_fd);
                in_fd = -1;
            }
        }
        if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(out_fd, buf, sizeof(buf));
            if (r > 0) {
                if (res.stdout_str.size() < 4 * 1024 * 1024) res.stdout_str.append(buf, static_cast<size_t>(r));
            } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                ::close(out_fd);
                out_fd = -1;
            }
        }
        if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(err_fd, buf, sizeof(buf));
            if (r > 0) {
                if (res.stderr_str.size() < 1 * 1024 * 1024) res.stderr_str.append(buf, static_cast<size_t>(r));
            } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                ::close(err_fd);
                err_fd = -1;
            }
        }
    }
    if (in_fd >= 0) ::close(in_fd);
    if (out_fd >= 0) ::close(out_fd);
    if (err_fd >= 0) ::close(err_fd);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    else res.exit_code = -1;
    return res;
#endif
}

bool spawn_ssh_tunnel_proc(const RemoteHostConfig& cfg,
                           uint16_t local_port,
                           uint16_t remote_port,
                           bool batch_mode,
                           const std::string& control_path,
#if defined(_WIN32)
                           void*& out_handle,
#endif
                           int64_t& out_pid,
                           std::string& err_out) {
#if !defined(_WIN32)
    // If an OpenSSH ControlMaster mux socket is already active (e.g. from probe/daemon start),
    // attach the -L forward directly onto that mux master so we track the real mux master PID
    // instead of a transient mux-client slave that exits immediately with status 0.
    if (!control_path.empty()) {
        std::error_code ec;
        if (fs::exists(control_path, ec)) {
            std::vector<std::string> fwd_argv;
            fwd_argv.push_back(resolve_ssh_binary());
            if (!cfg.ssh_config_file.empty()) {
                fwd_argv.push_back("-F");
                fwd_argv.push_back(cfg.ssh_config_file);
            }
            fwd_argv.push_back("-S");
            fwd_argv.push_back(control_path);
            fwd_argv.push_back("-O");
            fwd_argv.push_back("forward");
            fwd_argv.push_back("-L");
            fwd_argv.push_back("127.0.0.1:" + std::to_string(local_port) + ":127.0.0.1:" + std::to_string(remote_port));
            fwd_argv.push_back("--");
            fwd_argv.push_back(cfg.host);
            SshCmdResult fwd_res = run_argv_with_timeout(fwd_argv, "", 5000);
            if (fwd_res.exit_code == 0) {
                std::vector<std::string> chk_argv;
                chk_argv.push_back(resolve_ssh_binary());
                if (!cfg.ssh_config_file.empty()) {
                    chk_argv.push_back("-F");
                    chk_argv.push_back(cfg.ssh_config_file);
                }
                chk_argv.push_back("-S");
                chk_argv.push_back(control_path);
                chk_argv.push_back("-O");
                chk_argv.push_back("check");
                chk_argv.push_back("--");
                chk_argv.push_back(cfg.host);
                SshCmdResult chk_res = run_argv_with_timeout(chk_argv, "", 5000);
                const std::string combined = chk_res.stderr_str + "\n" + chk_res.stdout_str;
                size_t pos = combined.find("pid=");
                if (pos != std::string::npos) {
                    pos += 4;
                    size_t end = pos;
                    while (end < combined.size() && std::isdigit(static_cast<unsigned char>(combined[end]))) {
                        ++end;
                    }
                    if (end > pos) {
                        int64_t mux_pid = std::strtoll(combined.substr(pos, end - pos).c_str(), nullptr, 10);
                        if (mux_pid > 0) {
                            out_pid = mux_pid;
                            return true;
                        }
                    }
                }
            }
        }
    }
#endif

    // Fallback: spawn a dedicated ssh -N -T -L child without ControlMaster/ControlPersist
    // so the forked child PID directly owns the tunnel.
    std::vector<std::string> argv = build_ssh_base_args(cfg, batch_mode, /*control_path=*/"");
    std::vector<std::string> full;
    full.reserve(argv.size() + 6);
    // Insert tunnel flags before "--" separator.
    auto sep = std::find(argv.begin(), argv.end(), "--");
    full.insert(full.end(), argv.begin(), sep);
    full.push_back("-N");
    full.push_back("-T");
    full.push_back("-o");
    full.push_back("ExitOnForwardFailure=yes");
    full.push_back("-L");
    full.push_back("127.0.0.1:" + std::to_string(local_port) + ":127.0.0.1:" + std::to_string(remote_port));
    full.insert(full.end(), sep, argv.end());

#if defined(_WIN32)
    std::string cmdline;
    for (size_t i = 0; i < full.size(); ++i) {
        if (i > 0) cmdline.push_back(' ');
        cmdline += quote_win_arg(full[i]);
    }
    int wlen = MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wcmd(static_cast<size_t>(wlen > 0 ? wlen : 1), L'\0');
    if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, cmdline.c_str(), -1, wcmd.data(), wlen);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, FALSE,
                        CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        err_out = "Failed to spawn ssh tunnel process (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    out_handle = pi.hProcess;
    out_pid = static_cast<int64_t>(pi.dwProcessId);
    return true;
#else
    pid_t pid = ::fork();
    if (pid < 0) {
        err_out = "fork() failed for ssh tunnel";
        return false;
    }
    if (pid == 0) {
        ::setsid();
        int dn = ::open("/dev/null", O_RDWR);
        if (dn >= 0) {
            ::dup2(dn, STDIN_FILENO);
            ::dup2(dn, STDOUT_FILENO);
            ::dup2(dn, STDERR_FILENO);
            ::close(dn);
        }
        std::vector<char*> cargv;
        cargv.reserve(full.size() + 1);
        for (const auto& s : full) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        ::_exit(127);
    }
    out_pid = static_cast<int64_t>(pid);
    return true;
#endif
}

void close_ssh_control_master(const RemoteHostConfig& cfg, const std::string& control_path) {
#if defined(_WIN32)
    (void)cfg;
    (void)control_path;
#else
    if (control_path.empty()) return;
    std::error_code ec;
    if (!fs::exists(control_path, ec)) return;
    std::vector<std::string> argv;
    argv.push_back(resolve_ssh_binary());
    if (!cfg.ssh_config_file.empty()) {
        argv.push_back("-F");
        argv.push_back(cfg.ssh_config_file);
    }
    argv.push_back("-S");
    argv.push_back(control_path);
    argv.push_back("-O");
    argv.push_back("exit");
    argv.push_back("--");
    argv.push_back(cfg.host);
    (void)run_argv_with_timeout(argv, "", 3000);
#endif
}

void kill_local_tunnel_pid(int64_t pid) {
    if (pid <= 0) return;
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (h) {
        TerminateProcess(h, 0);
        WaitForSingleObject(h, 2000);
        CloseHandle(h);
    }
#else
    ::kill(static_cast<pid_t>(pid), SIGTERM);
    for (int i = 0; i < 20; ++i) {
        int st = 0;
        if (::waitpid(static_cast<pid_t>(pid), &st, WNOHANG) != 0) return;
        if (!is_process_alive(pid)) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    ::kill(static_cast<pid_t>(pid), SIGKILL);
    int st = 0;
    (void)::waitpid(static_cast<pid_t>(pid), &st, WNOHANG);
#endif
}

bool wait_tunnel_healthy(uint16_t local_port,
                         const std::string& api_key,
                         int64_t tunnel_pid,
                         uint32_t timeout_ms,
                         std::string& err_out) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (tunnel_pid > 0 && !is_process_alive(tunnel_pid)) {
            err_out = "SSH tunnel process exited unexpectedly (check SSH auth or port conflict).";
            return false;
        }
        int status = 0;
        std::string body;
        if (loopback_http_get(local_port, "/health", api_key, status, body, 1000) && status == 200) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    err_out = "Timed out waiting for tunneled /health on 127.0.0.1:" + std::to_string(local_port);
    return false;
}

bool resolve_host_config_from_spec(const std::string& spec,
                                   const std::string& ssh_config_override,
                                   const std::string& identity_override,
                                   bool auto_bootstrap,
                                   RemoteHostConfig& out,
                                   std::string& err_out) {
    RemotesFileState st;
    (void)load_remotes_file(st);
    for (const auto& r : st.remotes) {
        if (r.name == spec) {
            out = r;
            if (!ssh_config_override.empty()) out.ssh_config_file = ssh_config_override;
            if (!identity_override.empty()) out.identity_file = identity_override;
            if (!auto_bootstrap) out.auto_bootstrap = false;
            return validate_remote_host_config(out, err_out);
        }
    }
    if (!parse_remote_spec(spec, out, err_out)) return false;
    if (!ssh_config_override.empty()) out.ssh_config_file = ssh_config_override;
    if (!identity_override.empty()) out.identity_file = identity_override;
    out.auto_bootstrap = auto_bootstrap;
    return validate_remote_host_config(out, err_out);
}

bool probe_remote_binary_posix(const RemoteHostConfig& cfg, RemoteProbeInfo& probe, bool batch_mode) {
    const std::string cmd =
        "for p in \"$HOME/.phollama/bin/Phollama\" \"$HOME/.local/bin/Phollama\" "
        "\"/usr/local/bin/Phollama\" \"/opt/homebrew/bin/Phollama\" "
        "\"/Applications/Phollama.app/Contents/MacOS/Phollama\"; do "
        "if [ -x \"$p\" ]; then printf 'BIN=%s\\n' \"$p\"; \"$p\" --version 2>/dev/null; exit 0; fi; "
        "done; "
        "p=$(command -v Phollama 2>/dev/null || true); "
        "if [ -n \"$p\" ]; then printf 'BIN=%s\\n' \"$p\"; \"$p\" --version 2>/dev/null; fi";
    auto r = run_ssh_command(cfg, cmd, "", batch_mode, 15000);
    if (r.exit_code == 0) {
        std::istringstream iss(r.stdout_str);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_s(line);
            if (line.rfind("BIN=", 0) == 0) {
                probe.binary_path = trim_s(line.substr(4));
            } else if (probe.version.empty()) {
                std::string v = parse_version_token(line);
                if (!v.empty()) probe.version = v;
            }
        }
    }
    return true;
}

bool probe_remote_binary_windows(const RemoteHostConfig& cfg, RemoteProbeInfo& probe, bool batch_mode) {
    const std::string ps =
        "$cands = @("
        "(Join-Path $env:LOCALAPPDATA 'Phollama\\bin\\Phollama.exe'),"
        "(Join-Path $env:LOCALAPPDATA 'Programs\\Phollama\\Phollama.exe')"
        "); "
        "$found = $null; "
        "foreach ($c in $cands) { if ($c -and (Test-Path -LiteralPath $c)) { $found = $c; break } }; "
        "if (-not $found) { $gc = Get-Command Phollama.exe -ErrorAction SilentlyContinue; if ($gc) { $found = $gc.Source } }; "
        "if ($found) { Write-Output ('BIN=' + $found); & $found --version }";
    const std::string cmd = "powershell -NoProfile -NonInteractive -Command \"" + ps + "\"";
    auto r = run_ssh_command(cfg, cmd, "", batch_mode, 20000);
    if (r.exit_code == 0) {
        std::istringstream iss(r.stdout_str);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_s(line);
            if (line.rfind("BIN=", 0) == 0) {
                probe.binary_path = trim_s(line.substr(4));
            } else if (probe.version.empty()) {
                std::string v = parse_version_token(line);
                if (!v.empty()) probe.version = v;
            }
        }
    }
    return true;
}

bool parse_daemon_status_json(const std::string& raw, RemoteDaemonInfo& out) {
    try {
        std::string s = trim_s(raw);
        size_t lb = s.find('{');
        size_t rb = s.rfind('}');
        if (lb == std::string::npos || rb == std::string::npos || rb < lb) return false;
        JsonValue j = JsonValue::parse(s.substr(lb, rb - lb + 1));
        if (!j.is_object()) return false;
        out.ok = true;
        out.running = j.at_or_null("running").as_bool(false);
        out.healthy = j.at_or_null("healthy").as_bool(false);
        out.pid = j.at_or_null("pid").as_int(0);
        out.host = j.at_or_null("host").as_string_or("127.0.0.1");
        out.port = static_cast<uint16_t>(j.at_or_null("port").as_int(11435));
        out.model = j.at_or_null("model").as_string();
        out.api_key = j.at_or_null("api_key").as_string();
        return true;
    } catch (...) {
        return false;
    }
}

std::string remote_status_cmd(const RemoteProbeInfo& probe, const std::string& bin) {
    if (probe.os == "windows") {
        return "powershell -NoProfile -NonInteractive -Command \"& " + ps_single_quote(bin) +
               " status --json --include-auth\"";
    }
    return shell_single_quote(bin) + " status --json --include-auth";
}

} // namespace

std::string remote_conn_state_name(RemoteConnState st) {
    switch (st) {
        case RemoteConnState::Local: return "local";
        case RemoteConnState::Connecting: return "connecting";
        case RemoteConnState::Bootstrapping: return "bootstrapping";
        case RemoteConnState::StartingDaemon: return "starting_daemon";
        case RemoteConnState::OpeningTunnel: return "opening_tunnel";
        case RemoteConnState::Connected: return "connected";
        case RemoteConnState::Reconnecting: return "reconnecting";
        case RemoteConnState::Error: return "error";
    }
    return "local";
}

std::string remotes_config_path() {
    if (const char* p = std::getenv("PHOLLAMA_REMOTES_CONFIG"); p && *p != '\0') {
        return std::string(p);
    }
    return (fs::path(user_home_dir()) / ".phollama" / "remotes.json").string();
}

std::string remote_tunnels_state_path() {
    if (const char* p = std::getenv("PHOLLAMA_REMOTE_TUNNELS_CONFIG"); p && *p != '\0') {
        return std::string(p);
    }
    return (fs::path(user_home_dir()) / ".phollama" / "remote_tunnels.json").string();
}

// R3: Strict allowlist validation to eliminate SSH option injection.
bool validate_remote_host_config(const RemoteHostConfig& cfg, std::string& err_out) {
    err_out.clear();
    if (cfg.name.empty() || cfg.name.size() > 64) {
        err_out = "Remote name must be 1 to 64 characters.";
        return false;
    }
    if (cfg.name == "local") {
        err_out = "Remote name 'local' is reserved.";
        return false;
    }
    if (cfg.name[0] == '-' || !is_allowed_chars(cfg.name, "._-")) {
        err_out = "Invalid remote name (use [a-zA-Z0-9._-], cannot start with '-').";
        return false;
    }
    if (cfg.host.empty() || cfg.host.size() > 255) {
        err_out = "Remote host must be 1 to 255 characters.";
        return false;
    }
    if (cfg.host[0] == '-' || !is_allowed_chars(cfg.host, "._:[]-")) {
        err_out = "Invalid remote host (use hostname/IP chars only, cannot start with '-').";
        return false;
    }
    if (!cfg.user.empty()) {
        if (cfg.user.size() > 64 || cfg.user[0] == '-' || !is_allowed_chars(cfg.user, "._@-")) {
            err_out = "Invalid SSH user (cannot start with '-' or contain spaces/special chars).";
            return false;
        }
    }
    if (cfg.remote_port == 0) {
        err_out = "Remote daemon port must be between 1 and 65535.";
        return false;
    }
    return true;
}

bool parse_remote_spec(std::string_view raw_spec, RemoteHostConfig& out, std::string& err_out) {
    err_out.clear();
    std::string s = trim_s(raw_spec);
    if (s.empty()) {
        err_out = "Empty remote SSH target.";
        return false;
    }
    if (s.rfind("ssh://", 0) == 0) {
        s = s.substr(6);
        size_t slash = s.find('/');
        if (slash != std::string::npos) s.resize(slash);
    }
    std::string user;
    size_t at = s.rfind('@');
    if (at != std::string::npos) {
        user = s.substr(0, at);
        s = s.substr(at + 1);
    }
    std::string host = s;
    uint16_t port = 0;
    if (!s.empty() && s.front() == '[') {
        size_t rb = s.find(']');
        if (rb == std::string::npos) {
            err_out = "Unclosed '[' in IPv6 host specification.";
            return false;
        }
        host = s.substr(1, rb - 1);
        if (rb + 1 < s.size() && s[rb + 1] == ':') {
            unsigned long p = std::strtoul(s.substr(rb + 2).c_str(), nullptr, 10);
            if (p == 0 || p > 65535) { err_out = "Invalid SSH port."; return false; }
            port = static_cast<uint16_t>(p);
        }
    } else {
        size_t colon = s.rfind(':');
        if (colon != std::string::npos && s.find(':') == colon) {
            std::string pstr = s.substr(colon + 1);
            bool all_digits = !pstr.empty();
            for (char c : pstr) {
                if (!std::isdigit(static_cast<unsigned char>(c))) { all_digits = false; break; }
            }
            if (all_digits) {
                unsigned long p = std::strtoul(pstr.c_str(), nullptr, 10);
                if (p == 0 || p > 65535) { err_out = "Invalid SSH port."; return false; }
                port = static_cast<uint16_t>(p);
                host = s.substr(0, colon);
            }
        }
    }

    out = RemoteHostConfig{};
    out.host = host;
    out.user = user;
    out.ssh_port = port;
    std::string derived = host;
    for (char& c : derived) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-')) c = '_';
    }
    if (!derived.empty() && derived[0] == '-') derived[0] = '_';
    if (derived.size() > 64) derived.resize(64);
    if (derived == "local") derived = "remote_local";
    out.name = derived;
    return validate_remote_host_config(out, err_out);
}

std::string remote_host_key(const RemoteHostConfig& cfg) {
    return (cfg.user.empty() ? "" : (cfg.user + "@")) + cfg.host +
           (cfg.ssh_port > 0 ? (":" + std::to_string(cfg.ssh_port)) : "");
}

JsonObject remote_host_to_json(const RemoteHostConfig& cfg) {
    JsonObject o;
    o["name"] = cfg.name;
    o["host"] = cfg.host;
    o["user"] = cfg.user;
    o["ssh_port"] = static_cast<int64_t>(cfg.ssh_port);
    o["identity_file"] = cfg.identity_file;
    o["ssh_config_file"] = cfg.ssh_config_file;
    o["remote_port"] = static_cast<int64_t>(cfg.remote_port);
    o["remote_workdir"] = cfg.remote_workdir;
    o["remote_models_dir"] = cfg.remote_models_dir;
    o["default_model"] = cfg.default_model;
    JsonArray args;
    for (const auto& a : cfg.extra_serve_args) args.emplace_back(a);
    o["extra_serve_args"] = std::move(args);
    o["auto_bootstrap"] = cfg.auto_bootstrap;
    return o;
}

RemoteHostConfig remote_host_from_json(const JsonValue& v) {
    RemoteHostConfig c;
    if (!v.is_object()) return c;
    c.name = v.at_or_null("name").as_string();
    c.host = v.at_or_null("host").as_string();
    c.user = v.at_or_null("user").as_string();
    c.ssh_port = static_cast<uint16_t>(std::clamp<int64_t>(v.at_or_null("ssh_port").as_int(0), 0, 65535));
    c.identity_file = v.at_or_null("identity_file").as_string();
    c.ssh_config_file = v.at_or_null("ssh_config_file").as_string();
    c.remote_port = static_cast<uint16_t>(std::clamp<int64_t>(v.at_or_null("remote_port").as_int(11435), 1, 65535));
    c.remote_workdir = v.at_or_null("remote_workdir").as_string();
    c.remote_models_dir = v.at_or_null("remote_models_dir").as_string();
    c.default_model = v.at_or_null("default_model").as_string();
    c.auto_bootstrap = v.at_or_null("auto_bootstrap").as_bool(true);
    if (v.at_or_null("extra_serve_args").is_array()) {
        for (const auto& a : v.at_or_null("extra_serve_args").as_array()) {
            if (a.is_string() && !a.as_string().empty()) c.extra_serve_args.push_back(a.as_string());
        }
    }
    return c;
}

JsonObject remote_status_to_json(const RemoteStatusSnapshot& st, bool include_api_key) {
    JsonObject o;
    o["active_target"] = st.active_target;
    o["state"] = remote_conn_state_name(st.state);
    o["step_label"] = st.step_label;
    o["last_error"] = st.last_error;
    JsonArray log_arr;
    for (const auto& l : st.progress_log) log_arr.emplace_back(l);
    o["progress_log"] = std::move(log_arr);
    o["local_tunnel_port"] = static_cast<int64_t>(st.local_tunnel_port);
    o["remote_daemon_port"] = static_cast<int64_t>(st.remote_daemon_port);
    o["remote_os"] = st.remote_os;
    o["remote_arch"] = st.remote_arch;
    o["remote_version"] = st.remote_version;
    o["remote_bin"] = st.remote_bin;
    o["remote_model"] = st.remote_model;
    if (include_api_key) o["remote_api_key"] = st.remote_api_key;
    JsonArray rarr;
    for (const auto& r : st.remotes) rarr.emplace_back(remote_host_to_json(r));
    o["remotes"] = std::move(rarr);
    return o;
}

bool load_remotes_file(RemotesFileState& out) {
    out = RemotesFileState{};
    std::ifstream ifs(remotes_config_path());
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        JsonValue j = JsonValue::parse(oss.str());
        if (!j.is_object()) return false;
        out.last_active_target = j.at_or_null("last_active_target").as_string_or("local");
        out.auto_reconnect = j.at_or_null("auto_reconnect").as_bool(false);
        if (j.at_or_null("remotes").is_array()) {
            for (const auto& rv : j.at_or_null("remotes").as_array()) {
                RemoteHostConfig c = remote_host_from_json(rv);
                std::string dummy;
                if (validate_remote_host_config(c, dummy)) {
                    out.remotes.push_back(std::move(c));
                }
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool save_remotes_file(const RemotesFileState& st, std::string& err_out) {
    JsonObject o;
    o["last_active_target"] = st.last_active_target;
    o["auto_reconnect"] = st.auto_reconnect;
    JsonArray arr;
    for (const auto& r : st.remotes) arr.emplace_back(remote_host_to_json(r));
    o["remotes"] = std::move(arr);
    return write_secure_file(remotes_config_path(), JsonValue(std::move(o)).dump() + "\n", err_out);
}

bool load_remote_tunnels(std::vector<RemoteTunnelRecord>& out) {
    out.clear();
    std::ifstream ifs(remote_tunnels_state_path());
    if (!ifs) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    try {
        JsonValue j = JsonValue::parse(oss.str());
        const JsonValue& arr = j.is_object() ? j.at_or_null("tunnels") : j;
        if (!arr.is_array()) return false;
        for (const auto& v : arr.as_array()) {
            if (!v.is_object()) continue;
            RemoteTunnelRecord r;
            r.name = v.at_or_null("name").as_string();
            r.ssh_target = v.at_or_null("ssh_target").as_string();
            r.tunnel_pid = v.at_or_null("tunnel_pid").as_int(0);
            r.local_port = static_cast<uint16_t>(v.at_or_null("local_port").as_int(0));
            r.remote_port = static_cast<uint16_t>(v.at_or_null("remote_port").as_int(11435));
            r.api_key = v.at_or_null("api_key").as_string();
            r.remote_bin = v.at_or_null("remote_bin").as_string();
            r.remote_os = v.at_or_null("remote_os").as_string();
            r.remote_arch = v.at_or_null("remote_arch").as_string();
            r.remote_version = v.at_or_null("remote_version").as_string();
            r.started_at_epoch_ms = v.at_or_null("started_at_epoch_ms").as_int(0);
            if (!r.name.empty()) out.push_back(std::move(r));
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool save_remote_tunnels(const std::vector<RemoteTunnelRecord>& list, std::string& err_out) {
    JsonArray arr;
    for (const auto& r : list) {
        JsonObject o;
        o["name"] = r.name;
        o["ssh_target"] = r.ssh_target;
        o["tunnel_pid"] = r.tunnel_pid;
        o["local_port"] = static_cast<int64_t>(r.local_port);
        o["remote_port"] = static_cast<int64_t>(r.remote_port);
        o["api_key"] = r.api_key;
        o["remote_bin"] = r.remote_bin;
        o["remote_os"] = r.remote_os;
        o["remote_arch"] = r.remote_arch;
        o["remote_version"] = r.remote_version;
        o["started_at_epoch_ms"] = r.started_at_epoch_ms;
        arr.emplace_back(std::move(o));
    }
    JsonObject root;
    root["tunnels"] = std::move(arr);
    return write_secure_file(remote_tunnels_state_path(), JsonValue(std::move(root)).dump() + "\n", err_out);
}

std::vector<std::string> build_ssh_base_args(const RemoteHostConfig& cfg,
                                             bool batch_mode,
                                             const std::string& control_path) {
    std::vector<std::string> args;
    args.push_back(resolve_ssh_binary());
    args.push_back("-o"); args.push_back("ConnectTimeout=10");
    args.push_back("-o"); args.push_back("ServerAliveInterval=15");
    args.push_back("-o"); args.push_back("ServerAliveCountMax=3");
    if (batch_mode) {
        args.push_back("-o"); args.push_back("BatchMode=yes");
    }
#if !defined(_WIN32)
    if (!control_path.empty()) {
        args.push_back("-o"); args.push_back("ControlMaster=auto");
        args.push_back("-o"); args.push_back("ControlPath=" + control_path);
        args.push_back("-o"); args.push_back("ControlPersist=yes");
    }
#else
    (void)control_path;
#endif
    if (!cfg.ssh_config_file.empty()) {
        args.push_back("-F");
        args.push_back(cfg.ssh_config_file);
    }
    if (!cfg.identity_file.empty()) {
        args.push_back("-i");
        args.push_back(cfg.identity_file);
    }
    if (cfg.ssh_port > 0) {
        args.push_back("-p");
        args.push_back(std::to_string(cfg.ssh_port));
    }
    if (!cfg.user.empty()) {
        args.push_back("-l");
        args.push_back(cfg.user);
    }
    args.push_back("--");
    args.push_back(cfg.host);
    return args;
}

std::string build_posix_bootstrap_script(const std::string& target_version) {
    const std::string req_ver = target_version.empty() ? std::string(version_string()) : target_version;
    std::ostringstream s;
    s << "set -eu\n"
      << "REPO='yuuichieguchi/Phollama'\n"
      << "OS=\"$(uname -s)\"\n"
      << "ARCH=\"$(uname -m)\"\n"
      << "detect_backend() {\n"
      << "  if command -v nvidia-smi >/dev/null 2>&1 || [ -e /dev/nvidia0 ]; then echo cuda; return; fi\n"
      << "  if command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 || [ -e /dev/kfd ]; then echo hip; return; fi\n"
      << "  if command -v sycl-ls >/dev/null 2>&1; then echo sycl; return; fi\n"
      << "  echo cuda\n"
      << "}\n"
      << "case \"${OS}:${ARCH}\" in\n"
      << "  Darwin:arm64) PLATFORM='darwin-arm64'; SUMS='SHA256SUMS.txt' ;;\n"
      << "  Linux:x86_64) BACKEND=\"$(detect_backend)\"; PLATFORM=\"linux-x86_64-${BACKEND}\"; SUMS='' ;;\n"
      << "  Linux:aarch64|Linux:arm64) PLATFORM='linux-aarch64-cuda'; SUMS='' ;;\n"
      << "  *) echo \"Unsupported remote platform: ${OS} ${ARCH}\" >&2; exit 2 ;;\n"
      << "esac\n"
      << "TRY_TAG='v" << req_ver << "'\n"
      << "TAG=\"$TRY_TAG\"\n"
      << "PKG=\"Phollama-${TAG}-${PLATFORM}.tar.gz\"\n"
      << "if ! curl -fsI \"https://github.com/${REPO}/releases/download/${TAG}/${PKG}\" >/dev/null 2>&1; then\n"
      << "  TAG=\"$(curl -fsSL \"https://api.github.com/repos/${REPO}/releases/latest\" | sed -n 's/.*\"tag_name\":[[:space:]]*\"\\([^\"]*\\)\".*/\\1/p' | head -n 1)\"\n"
      << "  PKG=\"Phollama-${TAG}-${PLATFORM}.tar.gz\"\n"
      << "fi\n"
      << "if [ -z \"$SUMS\" ]; then SUMS=\"${PKG}.sha256\"; fi\n"
      << "BASE=\"https://github.com/${REPO}/releases/download/${TAG}\"\n"
      << "TMP=\"$(mktemp -d)\"\n"
      << "trap 'rm -rf \"$TMP\"' EXIT INT TERM\n"
      << "echo \"Downloading ${PKG}...\"\n"
      << "curl -fsSL \"${BASE}/${PKG}\" -o \"${TMP}/${PKG}\"\n"
      << "curl -fsSL \"${BASE}/${SUMS}\" -o \"${TMP}/${SUMS}\"\n"
      << "if command -v sha256sum >/dev/null 2>&1; then (cd \"$TMP\" && sha256sum -c \"$SUMS\"); "
      << "elif command -v shasum >/dev/null 2>&1; then (cd \"$TMP\" && shasum -a 256 -c \"$SUMS\"); "
      << "else echo 'Missing sha256sum/shasum' >&2; exit 3; fi\n"
      << "tar -xzf \"${TMP}/${PKG}\" -C \"$TMP\"\n"
      << "BIN_DIR=\"$HOME/.phollama/bin\"\n"
      << "LIB_DIR=\"$HOME/.phollama/lib/phollama\"\n"
      << "mkdir -p \"$BIN_DIR\"\n"
      << "if [ -d \"${TMP}/lib\" ]; then mkdir -p \"$LIB_DIR\"; cp -f \"${TMP}/lib/\"*.so* \"$LIB_DIR/\" 2>/dev/null || true; fi\n"
      << "cp -f \"${TMP}/Phollama\" \"${BIN_DIR}/Phollama.tmp\"\n"
      << "chmod 755 \"${BIN_DIR}/Phollama.tmp\"\n"
      << "mv -f \"${BIN_DIR}/Phollama.tmp\" \"${BIN_DIR}/Phollama\"\n"
      << "echo \"BIN=${BIN_DIR}/Phollama\"\n"
      << "\"${BIN_DIR}/Phollama\" --version\n";
    return s.str();
}

std::string build_windows_bootstrap_script(const std::string& target_version) {
    const std::string req_ver = target_version.empty() ? std::string(version_string()) : target_version;
    std::ostringstream s;
    s << "$ErrorActionPreference = 'Stop'\n"
      << "$repo = 'yuuichieguchi/Phollama'\n"
      << "$installDir = Join-Path $env:LOCALAPPDATA 'Phollama\\bin'\n"
      << "$release = $null\n"
      << "try { $release = Invoke-RestMethod -Uri \"https://api.github.com/repos/$repo/releases/tags/v" << req_ver << "\" } catch {}\n"
      << "if (-not $release) { $release = Invoke-RestMethod -Uri \"https://api.github.com/repos/$repo/releases/latest\" }\n"
      << "$names = @($release.assets.name)\n"
      << "$base = \"https://github.com/$repo/releases/download/$($release.tag_name)\"\n"
      << "$cpuZip = 'phollama-windows-x86_64.zip'\n"
      << "$cudaZip = 'phollama-windows-x86_64-cuda.zip'\n"
      << "$hasNvidia = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue) -or (Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\\nvcuda.dll'))\n"
      << "$artifact = if ($hasNvidia -and ($names -contains $cudaZip)) { $cudaZip } else { $cpuZip }\n"
      << "$tmp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))\n"
      << "New-Item -ItemType Directory -Path $tmp | Out-Null\n"
      << "try {\n"
      << "  $zip = Join-Path $tmp $artifact\n"
      << "  Invoke-WebRequest -UseBasicParsing -Uri \"$base/$artifact.sha256\" -OutFile \"$zip.sha256\"\n"
      << "  $line = (Get-Content -Raw -LiteralPath \"$zip.sha256\").Trim()\n"
      << "  if ($line -notmatch ('^([0-9a-f]{64})  ' + [regex]::Escape($artifact) + '$')) { throw 'Invalid checksum file.' }\n"
      << "  $expected = $Matches[1]\n"
      << "  Invoke-WebRequest -UseBasicParsing -Uri \"$base/$artifact\" -OutFile $zip\n"
      << "  if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'SHA-256 mismatch.' }\n"
      << "  Expand-Archive -LiteralPath $zip -DestinationPath $tmp -Force\n"
      << "  New-Item -ItemType Directory -Force -Path $installDir | Out-Null\n"
      << "  Get-ChildItem -LiteralPath $tmp -Filter '*.dll' -File | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $installDir -Force }\n"
      << "  $dest = Join-Path $installDir 'Phollama.exe'\n"
      << "  Copy-Item -LiteralPath (Join-Path $tmp 'Phollama.exe') -Destination $dest -Force\n"
      << "  Write-Output ('BIN=' + $dest)\n"
      << "  & $dest --version\n"
      << "} finally { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }\n";
    return s.str();
}

std::string build_posix_daemon_start_cmd(const RemoteHostConfig& cfg, const std::string& remote_bin) {
    std::ostringstream cmd;
    cmd << shell_single_quote(remote_bin)
        << " serve --daemon --host 127.0.0.1 --port " << cfg.remote_port;
    if (!cfg.remote_models_dir.empty()) {
        cmd << " --models-dir " << shell_single_quote(cfg.remote_models_dir);
    }
    if (!cfg.remote_workdir.empty()) {
        cmd << " --enable-local-tools --tools-workdir " << shell_single_quote(cfg.remote_workdir);
    }
    if (!cfg.default_model.empty()) {
        cmd << " --model " << shell_single_quote(cfg.default_model);
    }
    for (const auto& a : cfg.extra_serve_args) {
        cmd << " " << shell_single_quote(a);
    }
    return cmd.str();
}

std::string build_windows_daemon_start_cmd(const RemoteHostConfig& cfg, const std::string& remote_bin) {
    std::ostringstream ps;
    ps << "& " << ps_single_quote(remote_bin)
       << " serve --daemon --host 127.0.0.1 --port " << cfg.remote_port;
    if (!cfg.remote_models_dir.empty()) {
        ps << " --models-dir " << ps_single_quote(cfg.remote_models_dir);
    }
    if (!cfg.remote_workdir.empty()) {
        ps << " --enable-local-tools --tools-workdir " << ps_single_quote(cfg.remote_workdir);
    }
    if (!cfg.default_model.empty()) {
        ps << " --model " << ps_single_quote(cfg.default_model);
    }
    for (const auto& a : cfg.extra_serve_args) {
        ps << " " << ps_single_quote(a);
    }
    return "powershell -NoProfile -NonInteractive -Command \"" + ps.str() + "\"";
}

SshCmdResult run_ssh_command(const RemoteHostConfig& cfg,
                             const std::string& remote_cmd,
                             const std::string& stdin_data,
                             bool batch_mode,
                             uint32_t timeout_ms) {
    std::string err;
    if (!validate_remote_host_config(cfg, err)) {
        SshCmdResult r;
        r.spawn_failed = true;
        r.stderr_str = err;
        return r;
    }
    const std::string cp = make_control_path(cfg);
    auto argv = build_ssh_base_args(cfg, batch_mode, cp);
    argv.push_back(remote_cmd);
    return run_argv_with_timeout(argv, stdin_data, timeout_ms);
}

RemoteProbeInfo probe_remote_host(const RemoteHostConfig& cfg, bool batch_mode) {
    RemoteProbeInfo info;
    std::string verr;
    if (!validate_remote_host_config(cfg, verr)) {
        info.error = verr;
        return info;
    }
    auto r = run_ssh_command(cfg, "uname -s && uname -m", "", batch_mode, 15000);
    if (r.exit_code == 0) {
        std::istringstream iss(r.stdout_str);
        std::string os_line, arch_line;
        std::getline(iss, os_line);
        std::getline(iss, arch_line);
        std::string os_low = to_lower_s(trim_s(os_line));
        if (os_low.find("linux") != std::string::npos) {
            info.os = "linux";
            info.shell = "posix";
            info.arch = normalize_arch(arch_line);
            info.ok = true;
            probe_remote_binary_posix(cfg, info, batch_mode);
            return info;
        }
        if (os_low.find("darwin") != std::string::npos) {
            info.os = "darwin";
            info.shell = "posix";
            info.arch = normalize_arch(arch_line);
            info.ok = true;
            probe_remote_binary_posix(cfg, info, batch_mode);
            return info;
        }
        if (os_low.find("mingw") != std::string::npos ||
            os_low.find("msys") != std::string::npos ||
            os_low.find("cygwin") != std::string::npos) {
            info.os = "windows";
            info.shell = "powershell";
            info.arch = normalize_arch(arch_line);
            info.ok = true;
            probe_remote_binary_windows(cfg, info, batch_mode);
            return info;
        }
    }

    // Fallback probe for Windows OpenSSH Server (cmd.exe or PowerShell DefaultShell).
    auto rw = run_ssh_command(
        cfg,
        "powershell -NoProfile -NonInteractive -Command \"Write-Output WINDOWS_NT; [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture\"",
        "", batch_mode, 20000);
    if (rw.exit_code == 0 && rw.stdout_str.find("WINDOWS_NT") != std::string::npos) {
        info.os = "windows";
        info.shell = "powershell";
        std::istringstream iss(rw.stdout_str);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_s(line);
            if (!line.empty() && line != "WINDOWS_NT") {
                info.arch = normalize_arch(line);
                break;
            }
        }
        if (info.arch.empty()) info.arch = "x86_64";
        info.ok = true;
        probe_remote_binary_windows(cfg, info, batch_mode);
        return info;
    }

    info.error = !r.stderr_str.empty() ? trim_s(r.stderr_str)
                 : (!rw.stderr_str.empty() ? trim_s(rw.stderr_str) : "SSH probe failed");
    return info;
}

bool bootstrap_remote_phollama(const RemoteHostConfig& cfg,
                               RemoteProbeInfo& probe,
                               bool batch_mode,
                               const std::function<void(const std::string&)>& on_log,
                               std::string& err_out) {
    err_out.clear();
    const std::string target_ver(version_string());
    const bool need_install = probe.binary_path.empty() ||
                              probe.version.empty() ||
                              compare_simple_semver(probe.version, target_ver) < 0;
    if (!need_install) {
        if (on_log) on_log("Remote Phollama v" + probe.version + " is up to date.");
        return true;
    }
    if (!cfg.auto_bootstrap) {
        err_out = probe.binary_path.empty()
                      ? "Phollama is not installed on remote host (auto_bootstrap is disabled)."
                      : ("Remote Phollama v" + probe.version + " is older than client v" + target_ver);
        return false;
    }

    // Path 1: Same OS & arch as local client binary -> stream directly over SSH stdin pipe.
    const bool same_platform = (probe.os == local_os_name() && probe.arch == local_arch_name());
    if (same_platform && probe.os != "windows") {
        std::string self_bin = self_executable_path();
        if (!self_bin.empty()) {
            std::ifstream ifs(self_bin, std::ios::binary);
            if (ifs) {
                std::string bin_data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                if (!bin_data.empty()) {
                    if (on_log) on_log("Uploading matching local Phollama binary (" +
                                       std::to_string(bin_data.size() / (1024 * 1024)) + " MiB) over SSH...");
                    const std::string upload_cmd =
                        "mkdir -p \"$HOME/.phollama/bin\" && "
                        "cat > \"$HOME/.phollama/bin/Phollama.tmp.$$\" && "
                        "chmod 755 \"$HOME/.phollama/bin/Phollama.tmp.$$\" && "
                        "mv -f \"$HOME/.phollama/bin/Phollama.tmp.$$\" \"$HOME/.phollama/bin/Phollama\" && "
                        "echo \"BIN=$HOME/.phollama/bin/Phollama\" && "
                        "\"$HOME/.phollama/bin/Phollama\" --version";
                    auto ur = run_ssh_command(cfg, upload_cmd, bin_data, batch_mode, 180000);
                    if (ur.exit_code == 0 && ur.stdout_str.find("BIN=") != std::string::npos) {
                        std::istringstream iss(ur.stdout_str);
                        std::string line;
                        while (std::getline(iss, line)) {
                            line = trim_s(line);
                            if (line.rfind("BIN=", 0) == 0) probe.binary_path = trim_s(line.substr(4));
                            else {
                                std::string v = parse_version_token(line);
                                if (!v.empty()) probe.version = v;
                            }
                        }
                        if (on_log) on_log("Installed remote Phollama at " + probe.binary_path + " (v" + probe.version + ")");
                        return true;
                    }
                    if (on_log) on_log("Direct upload failed, falling back to release installer script...");
                }
            }
        }
    }

    // Path 2: Cross-OS / cross-arch (or fallback) -> release download + SHA-256 verification.
    if (probe.os == "windows") {
        if (on_log) on_log("Bootstrapping Phollama on remote Windows host via PowerShell...");
        std::string script = build_windows_bootstrap_script(target_ver);
        auto r = run_ssh_command(cfg, "powershell -NoProfile -NonInteractive -Command -", script, batch_mode, 240000);
        if (r.exit_code != 0) {
            err_out = "Remote Windows bootstrap failed: " + trim_s(r.stderr_str.empty() ? r.stdout_str : r.stderr_str);
            return false;
        }
        std::istringstream iss(r.stdout_str);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim_s(line);
            if (line.rfind("BIN=", 0) == 0) probe.binary_path = trim_s(line.substr(4));
            else {
                std::string v = parse_version_token(line);
                if (!v.empty()) probe.version = v;
            }
        }
        if (probe.binary_path.empty()) {
            err_out = "Remote Windows bootstrap completed without reporting binary path.";
            return false;
        }
        if (on_log) on_log("Installed remote Phollama at " + probe.binary_path + " (v" + probe.version + ")");
        return true;
    }

    if (on_log) on_log("Bootstrapping Phollama on remote " + probe.os + "/" + probe.arch + " host...");
    std::string script = build_posix_bootstrap_script(target_ver);
    auto r = run_ssh_command(cfg, "sh -s", script, batch_mode, 240000);
    if (r.exit_code != 0) {
        err_out = "Remote bootstrap failed: " + trim_s(r.stderr_str.empty() ? r.stdout_str : r.stderr_str);
        return false;
    }
    std::istringstream iss(r.stdout_str);
    std::string line;
    while (std::getline(iss, line)) {
        line = trim_s(line);
        if (line.rfind("BIN=", 0) == 0) probe.binary_path = trim_s(line.substr(4));
        else {
            std::string v = parse_version_token(line);
            if (!v.empty()) probe.version = v;
        }
    }
    if (probe.binary_path.empty()) {
        err_out = "Remote bootstrap completed without reporting binary path.";
        return false;
    }
    if (on_log) on_log("Installed remote Phollama at " + probe.binary_path + " (v" + probe.version + ")");
    return true;
}

RemoteDaemonInfo ensure_remote_daemon(const RemoteHostConfig& cfg,
                                      const RemoteProbeInfo& probe,
                                      bool batch_mode,
                                      const std::function<void(const std::string&)>& on_log,
                                      std::string& err_out) {
    err_out.clear();
    RemoteDaemonInfo info;
    if (probe.binary_path.empty()) {
        err_out = "Remote Phollama binary path is unknown.";
        return info;
    }

    auto st_res = run_ssh_command(cfg, remote_status_cmd(probe, probe.binary_path), "", batch_mode, 15000);
    if (parse_daemon_status_json(st_res.stdout_str, info) && info.running && info.healthy && info.port > 0) {
        if (on_log) on_log("Reusing running remote daemon (PID " + std::to_string(info.pid) +
                           ", port " + std::to_string(info.port) + ").");
        return info;
    }

    if (on_log) on_log("Starting remote Phollama daemon on port " + std::to_string(cfg.remote_port) + "...");
    const std::string start_cmd = (probe.os == "windows")
                                      ? build_windows_daemon_start_cmd(cfg, probe.binary_path)
                                      : build_posix_daemon_start_cmd(cfg, probe.binary_path);
    auto sr = run_ssh_command(cfg, start_cmd, "", batch_mode, 90000);
    if (sr.exit_code != 0) {
        err_out = "Failed to start remote daemon: " + trim_s(sr.stderr_str.empty() ? sr.stdout_str : sr.stderr_str);
        return info;
    }

    auto st2 = run_ssh_command(cfg, remote_status_cmd(probe, probe.binary_path), "", batch_mode, 15000);
    if (!parse_daemon_status_json(st2.stdout_str, info) || !info.running || info.port == 0) {
        err_out = "Remote daemon started but status probe failed: " + trim_s(st2.stderr_str.empty() ? st2.stdout_str : st2.stderr_str);
        return info;
    }
    if (on_log) on_log("Remote daemon is ready (PID " + std::to_string(info.pid) +
                       ", port " + std::to_string(info.port) + ").");
    return info;
}

bool stop_remote_daemon_ssh(const RemoteHostConfig& cfg,
                            const std::string& known_bin,
                            bool batch_mode,
                            std::string& err_out) {
    err_out.clear();
    RemoteProbeInfo probe;
    std::string bin = known_bin;
    if (bin.empty()) {
        probe = probe_remote_host(cfg, batch_mode);
        if (!probe.ok || probe.binary_path.empty()) {
            err_out = probe.error.empty() ? "Phollama binary not found on remote host." : probe.error;
            return false;
        }
        bin = probe.binary_path;
    } else {
        probe = probe_remote_host(cfg, batch_mode);
    }
    const std::string cmd = (probe.os == "windows")
                                ? ("powershell -NoProfile -NonInteractive -Command \"& " + ps_single_quote(bin) + " stop\"")
                                : (shell_single_quote(bin) + " stop");
    auto r = run_ssh_command(cfg, cmd, "", batch_mode, 20000);
    if (r.exit_code != 0) {
        err_out = trim_s(r.stderr_str.empty() ? r.stdout_str : r.stderr_str);
        return false;
    }
    return true;
}

bool ensure_cli_remote_tunnel(const std::string& target_spec,
                              const std::string& ssh_config_override,
                              const std::string& identity_override,
                              bool auto_bootstrap,
                              uint16_t requested_local_port,
                              RemoteTunnelRecord& out_rec,
                              const std::function<void(const std::string&)>& on_log,
                              std::string& err_out) {
    err_out.clear();
    RemoteHostConfig cfg;
    if (!resolve_host_config_from_spec(target_spec, ssh_config_override, identity_override, auto_bootstrap, cfg, err_out)) {
        return false;
    }

    // Reuse existing healthy local tunnel if available.
    std::vector<RemoteTunnelRecord> tunnels;
    (void)load_remote_tunnels(tunnels);
    for (const auto& t : tunnels) {
        if ((t.name == cfg.name || t.ssh_target == remote_host_key(cfg)) &&
            t.tunnel_pid > 0 && is_process_alive(t.tunnel_pid) && t.local_port > 0) {
            int st = 0;
            std::string body;
            if (loopback_http_get(t.local_port, "/health", t.api_key, st, body, 1000) && st == 200) {
                out_rec = t;
                return true;
            }
        }
    }

    if (on_log) on_log("Probing remote host " + remote_host_key(cfg) + "...");
    RemoteProbeInfo probe = probe_remote_host(cfg, /*batch_mode=*/false);
    if (!probe.ok) {
        err_out = probe.error;
        return false;
    }
    if (on_log) on_log("Detected remote " + probe.os + "/" + probe.arch +
                       (probe.binary_path.empty() ? " (Phollama not installed)" : (" (v" + probe.version + ")")));

    if (!bootstrap_remote_phollama(cfg, probe, /*batch_mode=*/false, on_log, err_out)) {
        return false;
    }
    RemoteDaemonInfo dinfo = ensure_remote_daemon(cfg, probe, /*batch_mode=*/false, on_log, err_out);
    if (!dinfo.ok || !dinfo.running || dinfo.port == 0) {
        return false;
    }

    uint16_t local_port = (requested_local_port > 0) ? requested_local_port : allocate_free_loopback_port();
    if (local_port == 0) {
        err_out = "Failed to allocate local loopback port.";
        return false;
    }
    const std::string cp = make_control_path(cfg);
    int64_t tpid = 0;
#if defined(_WIN32)
    void* thandle = nullptr;
    if (!spawn_ssh_tunnel_proc(cfg, local_port, dinfo.port, false, cp, thandle, tpid, err_out)) return false;
    if (thandle) CloseHandle(static_cast<HANDLE>(thandle));
#else
    if (!spawn_ssh_tunnel_proc(cfg, local_port, dinfo.port, false, cp, tpid, err_out)) return false;
#endif
    if (!wait_tunnel_healthy(local_port, dinfo.api_key, tpid, 15000, err_out)) {
        kill_local_tunnel_pid(tpid);
        return false;
    }

    out_rec = RemoteTunnelRecord{};
    out_rec.name = cfg.name;
    out_rec.ssh_target = remote_host_key(cfg);
    out_rec.tunnel_pid = tpid;
    out_rec.local_port = local_port;
    out_rec.remote_port = dinfo.port;
    out_rec.api_key = dinfo.api_key;
    out_rec.remote_bin = probe.binary_path;
    out_rec.remote_os = probe.os;
    out_rec.remote_arch = probe.arch;
    out_rec.remote_version = probe.version;
    out_rec.started_at_epoch_ms = now_ms();

    // Remove any stale record for this name and save cleanly.
    std::vector<RemoteTunnelRecord> next;
    for (auto& t : tunnels) {
        if (t.name == out_rec.name) {
            if (t.tunnel_pid > 0 && t.tunnel_pid != tpid && is_process_alive(t.tunnel_pid)) {
                kill_local_tunnel_pid(t.tunnel_pid);
            }
            continue;
        }
        next.push_back(std::move(t));
    }
    next.push_back(out_rec);
    std::string serr;
    (void)save_remote_tunnels(next, serr);
    if (on_log) on_log("Tunnel ready: http://127.0.0.1:" + std::to_string(local_port) +
                       " -> " + out_rec.ssh_target + ":" + std::to_string(dinfo.port));
    return true;
}

bool disconnect_cli_remote_tunnel(const std::string& target_or_all, std::string& err_out) {
    err_out.clear();
    std::vector<RemoteTunnelRecord> tunnels;
    (void)load_remote_tunnels(tunnels);
    RemotesFileState rst;
    (void)load_remotes_file(rst);
    std::vector<RemoteTunnelRecord> kept;
    bool removed_any = false;
    for (auto& t : tunnels) {
        if (target_or_all == "--all" || target_or_all.empty() ||
            t.name == target_or_all || t.ssh_target == target_or_all) {
            RemoteHostConfig cfg;
            bool found_cfg = false;
            for (const auto& r : rst.remotes) {
                if (r.name == t.name) { cfg = r; found_cfg = true; break; }
            }
            if (!found_cfg) {
                std::string perr;
                found_cfg = parse_remote_spec(t.ssh_target, cfg, perr);
            }
            if (found_cfg) {
                close_ssh_control_master(cfg, make_control_path(cfg));
            }
            if (t.tunnel_pid > 0 && is_process_alive(t.tunnel_pid)) {
                kill_local_tunnel_pid(t.tunnel_pid);
            }
            removed_any = true;
        } else {
            kept.push_back(std::move(t));
        }
    }
    std::string serr;
    (void)save_remote_tunnels(kept, serr);
    if (!removed_any && target_or_all != "--all" && !target_or_all.empty()) {
        err_out = "No active local tunnel found for: " + target_or_all;
        return false;
    }
    return true;
}

// ============================================================================
// RemoteManager (owned by HttpServer)
// ============================================================================

RemoteManager::RemoteManager() {
    RemotesFileState st;
    (void)load_remotes_file(st);
    snap_.remotes = std::move(st.remotes);
    snap_.active_target = "local";
    snap_.state = RemoteConnState::Local;
    snap_.step_label = "Local";
}

RemoteManager::~RemoteManager() {
    shutdown_local_tunnels();
}

RemoteStatusSnapshot RemoteManager::status() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return snap_;
}

std::string RemoteManager::active_target() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return snap_.active_target;
}

bool RemoteManager::get_proxy_endpoint(std::string& target_out,
                                       RemoteConnState& state_out,
                                       uint16_t& local_port_out,
                                       std::string& api_key_out,
                                       std::string& step_out,
                                       std::string& error_out) const {
    std::lock_guard<std::mutex> lk(mtx_);
    target_out = snap_.active_target;
    state_out = snap_.state;
    local_port_out = snap_.local_tunnel_port;
    api_key_out = snap_.remote_api_key;
    step_out = snap_.step_label;
    error_out = snap_.last_error;
    return target_out != "local";
}

void RemoteManager::push_log_locked(const std::string& msg) {
    snap_.progress_log.push_back(msg);
    while (snap_.progress_log.size() > kMaxProgressLogLines) {
        snap_.progress_log.erase(snap_.progress_log.begin());
    }
}

void RemoteManager::set_state(RemoteConnState st, const std::string& step, const std::string& err) {
    std::lock_guard<std::mutex> lk(mtx_);
    snap_.state = st;
    snap_.step_label = step;
    snap_.last_error = err;
    if (!step.empty()) push_log_locked(step);
    if (!err.empty()) push_log_locked("ERROR: " + err);
}

bool RemoteManager::is_tunnel_alive_locked(const TunnelProc& tp) const {
#if defined(_WIN32)
    if (!tp.handle) return false;
    DWORD code = 0;
    return GetExitCodeProcess(static_cast<HANDLE>(tp.handle), &code) && code == STILL_ACTIVE;
#else
    if (tp.pid <= 0) return false;
    int status = 0;
    pid_t r = ::waitpid(static_cast<pid_t>(tp.pid), &status, WNOHANG);
    if (r == static_cast<pid_t>(tp.pid)) return false;
    if (r == 0) return true;
    // OpenSSH ControlMaster mux process may not be a direct child (ECHILD).
    return is_process_alive(tp.pid);
#endif
}

// R1 & R2: ONLY terminate local ssh tunnel process; NEVER stop the remote daemon.
void RemoteManager::kill_tunnel_locked(TunnelProc& tp) {
#if defined(_WIN32)
    if (tp.handle) {
        HANDLE h = static_cast<HANDLE>(tp.handle);
        TerminateProcess(h, 0);
        WaitForSingleObject(h, 2000);
        CloseHandle(h);
        tp.handle = nullptr;
    }
    tp.pid = 0;
#else
    if (!tp.control_path.empty()) {
        close_ssh_control_master(tp.cfg, tp.control_path);
    }
    if (tp.pid > 0 && is_process_alive(tp.pid)) {
        const pid_t p = static_cast<pid_t>(tp.pid);
        ::kill(p, SIGTERM);
        int status = 0;
        bool reaped = false;
        for (int i = 0; i < 20; ++i) {
            pid_t r = ::waitpid(p, &status, WNOHANG);
            if (r == p) { reaped = true; break; }
            if (r < 0 && !is_process_alive(tp.pid)) { reaped = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!reaped && is_process_alive(tp.pid)) {
            ::kill(p, SIGKILL);
            ::waitpid(p, &status, WNOHANG);
        }
    }
    tp.pid = -1;
#endif
    tp.local_port = 0;
    tp.remote_port = 0;
    tp.control_path.clear();
}

bool RemoteManager::upsert_remote(RemoteHostConfig cfg, std::string& err_out) {
    if (!validate_remote_host_config(cfg, err_out)) return false;
    RemotesFileState st;
    (void)load_remotes_file(st);
    bool updated = false;
    for (auto& r : st.remotes) {
        if (r.name == cfg.name) {
            r = cfg;
            updated = true;
            break;
        }
    }
    if (!updated) st.remotes.push_back(cfg);
    if (!save_remotes_file(st, err_out)) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    snap_.remotes = std::move(st.remotes);
    return true;
}

bool RemoteManager::remove_remote(const std::string& name, std::string& err_out) {
    err_out.clear();
    if (active_target() == name) {
        disconnect();
    }
    RemotesFileState st;
    (void)load_remotes_file(st);
    auto it = std::remove_if(st.remotes.begin(), st.remotes.end(),
                             [&name](const RemoteHostConfig& r) { return r.name == name; });
    if (it == st.remotes.end()) {
        err_out = "Remote host not found: " + name;
        return false;
    }
    st.remotes.erase(it, st.remotes.end());
    if (st.last_active_target == name) st.last_active_target = "local";
    if (!save_remotes_file(st, err_out)) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    snap_.remotes = std::move(st.remotes);
    return true;
}

void RemoteManager::stop_connect_thread() {
    std::thread old;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        old = std::move(connect_thread_);
    }
    if (old.joinable()) old.join();
}

bool RemoteManager::select_target_async(const std::string& target, bool auto_bootstrap, std::string& err_out) {
    err_out.clear();
    if (target == "local" || target.empty()) {
        disconnect();
        return true;
    }
    RemoteHostConfig chosen;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto& r : snap_.remotes) {
            if (r.name == target) { chosen = r; found = true; break; }
        }
    }
    if (!found) {
        RemotesFileState st;
        (void)load_remotes_file(st);
        for (const auto& r : st.remotes) {
            if (r.name == target) { chosen = r; found = true; break; }
        }
    }
    if (!found) {
        err_out = "Unknown remote host: " + target;
        return false;
    }

    const uint64_t gen = connect_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    stop_connect_thread();

    {
        std::lock_guard<std::mutex> lk(mtx_);
        kill_tunnel_locked(tunnel_);
        snap_.active_target = chosen.name;
        snap_.state = RemoteConnState::Connecting;
        snap_.step_label = "Connecting to " + remote_host_key(chosen) + "...";
        snap_.last_error.clear();
        snap_.progress_log.clear();
        push_log_locked(snap_.step_label);
        snap_.local_tunnel_port = 0;
        snap_.remote_daemon_port = 0;
        snap_.remote_api_key.clear();
        snap_.remote_os.clear();
        snap_.remote_arch.clear();
        snap_.remote_version.clear();
        snap_.remote_bin.clear();
        snap_.remote_model.clear();

        if (!watchdog_started_ && !shutting_down_.load(std::memory_order_acquire)) {
            watchdog_started_ = true;
            watchdog_thread_ = std::thread([this]() { watchdog_loop(); });
        }
        connect_thread_ = std::thread([this, gen, chosen, auto_bootstrap]() {
            connect_worker(gen, chosen, auto_bootstrap);
        });
    }
    return true;
}

void RemoteManager::connect_worker(uint64_t generation, RemoteHostConfig cfg, bool auto_bootstrap) {
    cfg.auto_bootstrap = auto_bootstrap && cfg.auto_bootstrap;
    auto cancelled = [this, generation]() {
        return shutting_down_.load(std::memory_order_acquire) ||
               connect_gen_.load(std::memory_order_acquire) != generation;
    };
    auto log_cb = [this, generation](const std::string& line) {
        if (connect_gen_.load(std::memory_order_acquire) != generation) return;
        std::lock_guard<std::mutex> lk(mtx_);
        push_log_locked(line);
    };

    RemoteProbeInfo probe = probe_remote_host(cfg, /*batch_mode=*/true);
    if (cancelled()) return;
    if (!probe.ok) {
        set_state(RemoteConnState::Error, "Probe failed", probe.error);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        snap_.remote_os = probe.os;
        snap_.remote_arch = probe.arch;
        snap_.remote_bin = probe.binary_path;
        snap_.remote_version = probe.version;
        push_log_locked("Detected " + probe.os + "/" + probe.arch +
                        (probe.binary_path.empty() ? " (Phollama missing)" : (" (Phollama v" + probe.version + ")")));
    }

    set_state(RemoteConnState::Bootstrapping, "Checking remote Phollama installation...");
    std::string err;
    if (!bootstrap_remote_phollama(cfg, probe, /*batch_mode=*/true, log_cb, err)) {
        if (cancelled()) return;
        set_state(RemoteConnState::Error, "Bootstrap failed", err);
        return;
    }
    if (cancelled()) return;

    set_state(RemoteConnState::StartingDaemon, "Ensuring remote Phollama daemon is running...");
    RemoteDaemonInfo dinfo = ensure_remote_daemon(cfg, probe, /*batch_mode=*/true, log_cb, err);
    if (cancelled()) return;
    if (!dinfo.ok || !dinfo.running || dinfo.port == 0) {
        set_state(RemoteConnState::Error, "Daemon start failed", err);
        return;
    }

    set_state(RemoteConnState::OpeningTunnel, "Opening SSH tunnel...");
    const uint16_t local_port = allocate_free_loopback_port();
    if (local_port == 0) {
        set_state(RemoteConnState::Error, "Tunnel failed", "Failed to allocate free loopback port.");
        return;
    }
    const std::string cp = make_control_path(cfg);
    int64_t tpid = 0;
#if defined(_WIN32)
    void* thandle = nullptr;
    if (!spawn_ssh_tunnel_proc(cfg, local_port, dinfo.port, true, cp, thandle, tpid, err)) {
        if (cancelled()) return;
        set_state(RemoteConnState::Error, "Tunnel failed", err);
        return;
    }
#else
    if (!spawn_ssh_tunnel_proc(cfg, local_port, dinfo.port, true, cp, tpid, err)) {
        if (cancelled()) return;
        set_state(RemoteConnState::Error, "Tunnel failed", err);
        return;
    }
#endif
    if (!wait_tunnel_healthy(local_port, dinfo.api_key, tpid, 15000, err)) {
        kill_local_tunnel_pid(tpid);
#if defined(_WIN32)
        if (thandle) CloseHandle(static_cast<HANDLE>(thandle));
#endif
        if (cancelled()) return;
        set_state(RemoteConnState::Error, "Tunnel health check failed", err);
        return;
    }

    if (cancelled()) {
        kill_local_tunnel_pid(tpid);
#if defined(_WIN32)
        if (thandle) CloseHandle(static_cast<HANDLE>(thandle));
#endif
        return;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        kill_tunnel_locked(tunnel_);
#if defined(_WIN32)
        tunnel_.handle = thandle;
#endif
        tunnel_.pid = static_cast<decltype(tunnel_.pid)>(tpid);
        tunnel_.local_port = local_port;
        tunnel_.remote_port = dinfo.port;
        tunnel_.control_path = cp;
        tunnel_.cfg = cfg;
        snap_.local_tunnel_port = local_port;
        snap_.remote_daemon_port = dinfo.port;
        snap_.remote_api_key = dinfo.api_key;
        snap_.remote_bin = probe.binary_path;
        snap_.remote_version = probe.version;
        snap_.remote_model = dinfo.model;
        snap_.state = RemoteConnState::Connected;
        snap_.step_label = "Connected to " + cfg.name;
        snap_.last_error.clear();
        push_log_locked("Connected via 127.0.0.1:" + std::to_string(local_port) +
                        " -> " + remote_host_key(cfg) + ":" + std::to_string(dinfo.port));
    }
}

void RemoteManager::watchdog_loop() {
    while (!shutting_down_.load(std::memory_order_acquire)) {
        {
            std::unique_lock<std::mutex> wl(watchdog_mtx_);
            watchdog_cv_.wait_for(wl, std::chrono::seconds(2), [this]() {
                return shutting_down_.load(std::memory_order_acquire);
            });
        }
        if (shutting_down_.load(std::memory_order_acquire)) break;

        RemoteHostConfig retry_cfg;
        bool need_reconnect = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (snap_.active_target != "local" && snap_.state == RemoteConnState::Connected) {
                if (!is_tunnel_alive_locked(tunnel_)) {
                    retry_cfg = tunnel_.cfg;
                    kill_tunnel_locked(tunnel_);
                    snap_.local_tunnel_port = 0;
                    snap_.state = RemoteConnState::Reconnecting;
                    snap_.step_label = "Tunnel dropped, reconnecting to " + retry_cfg.name + "...";
                    push_log_locked(snap_.step_label);
                    need_reconnect = true;
                }
            }
        }
        if (need_reconnect) {
            const uint64_t gen = connect_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
            connect_worker(gen, retry_cfg, retry_cfg.auto_bootstrap);
        }
    }
}

void RemoteManager::disconnect() {
    connect_gen_.fetch_add(1, std::memory_order_acq_rel);
    stop_connect_thread();
    RemoteHostConfig old_cfg;
    std::string old_cp;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        old_cfg = tunnel_.cfg;
        old_cp = tunnel_.control_path;
        kill_tunnel_locked(tunnel_);
        snap_.active_target = "local";
        snap_.state = RemoteConnState::Local;
        snap_.step_label = "Local";
        snap_.last_error.clear();
        snap_.local_tunnel_port = 0;
        snap_.remote_daemon_port = 0;
        snap_.remote_api_key.clear();
    }
    if (!old_cp.empty()) {
        close_ssh_control_master(old_cfg, old_cp);
    }
}

bool RemoteManager::stop_remote_daemon(const std::string& name, std::string& err_out) {
    err_out.clear();
    RemoteHostConfig cfg;
    std::string known_bin;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (snap_.active_target == name) known_bin = snap_.remote_bin;
        for (const auto& r : snap_.remotes) {
            if (r.name == name) { cfg = r; found = true; break; }
        }
    }
    if (!found) {
        RemotesFileState st;
        (void)load_remotes_file(st);
        for (const auto& r : st.remotes) {
            if (r.name == name) { cfg = r; found = true; break; }
        }
    }
    if (!found) {
        err_out = "Remote host not found: " + name;
        return false;
    }
    bool ok = stop_remote_daemon_ssh(cfg, known_bin, /*batch_mode=*/true, err_out);
    if (active_target() == name) {
        disconnect();
    }
    return ok;
}

void RemoteManager::shutdown_local_tunnels() {
    shutting_down_.store(true, std::memory_order_release);
    connect_gen_.fetch_add(1, std::memory_order_acq_rel);
    watchdog_cv_.notify_all();
    stop_connect_thread();
    std::thread wt;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        wt = std::move(watchdog_thread_);
    }
    if (wt.joinable()) wt.join();
    RemoteHostConfig old_cfg;
    std::string old_cp;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        old_cfg = tunnel_.cfg;
        old_cp = tunnel_.control_path;
        kill_tunnel_locked(tunnel_);
    }
    if (!old_cp.empty()) {
        close_ssh_control_master(old_cfg, old_cp);
    }
}

// ============================================================================
// CLI Entrypoint: `Phollama remote ...`
// ============================================================================

int run_remote_cli(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage:\n"
                  << "  Phollama remote list [--json]\n"
                  << "  Phollama remote add <name> <user@host[:port]|ssh://...> [--ssh-port <n>] [--identity <key>]\n"
                  << "                      [--ssh-config <file>] [--remote-port <n>] [--workdir <dir>]\n"
                  << "                      [--models-dir <dir>] [--model <id>] [--no-bootstrap]\n"
                  << "  Phollama remote remove <name>\n"
                  << "  Phollama remote connect <name|target> [--local-port <n>] [--ssh-config <file>]\n"
                  << "                          [--identity <key>] [--no-bootstrap] [--foreground]\n"
                  << "  Phollama remote disconnect [<name>|--all]\n"
                  << "  Phollama remote status [<name|target>] [--json]\n"
                  << "  Phollama remote stop <name|target>\n";
        return 1;
    }
    const std::string sub = argv[2];
    if (sub == "-h" || sub == "--help" || sub == "help") {
        std::cout << "Usage: Phollama remote <list|add|remove|connect|disconnect|status|stop> ...\n";
        return 0;
    }

    if (sub == "list" || sub == "ls") {
        bool json_out = false;
        for (int i = 3; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--json") json_out = true;
        }
        RemotesFileState st;
        (void)load_remotes_file(st);
        std::vector<RemoteTunnelRecord> tunnels;
        (void)load_remote_tunnels(tunnels);
        if (json_out) {
            JsonArray arr;
            for (const auto& r : st.remotes) {
                JsonObject o = remote_host_to_json(r);
                bool active = false;
                uint16_t lport = 0;
                for (const auto& t : tunnels) {
                    if (t.name == r.name && t.tunnel_pid > 0 && is_process_alive(t.tunnel_pid)) {
                        active = true;
                        lport = t.local_port;
                        break;
                    }
                }
                o["tunnel_active"] = active;
                o["local_port"] = static_cast<int64_t>(lport);
                arr.emplace_back(std::move(o));
            }
            JsonObject root;
            root["remotes"] = std::move(arr);
            std::cout << JsonValue(std::move(root)).dump() << "\n";
        } else if (st.remotes.empty()) {
            std::cout << "No saved remote hosts. Add one with:\n"
                      << "  Phollama remote add gpu-box user@host\n";
        } else {
            for (const auto& r : st.remotes) {
                std::string tinfo;
                for (const auto& t : tunnels) {
                    if (t.name == r.name && t.tunnel_pid > 0 && is_process_alive(t.tunnel_pid)) {
                        tinfo = " [tunnel 127.0.0.1:" + std::to_string(t.local_port) + "]";
                        break;
                    }
                }
                std::cout << "  " << r.name << "  " << remote_host_key(r)
                          << " (remote port " << r.remote_port << ")" << tinfo << "\n";
            }
        }
        return 0;
    }

    if (sub == "add") {
        if (argc < 5) throw std::runtime_error("Usage: Phollama remote add <name> <user@host[:port]> [options]");
        RemoteHostConfig cfg;
        std::string err;
        if (!parse_remote_spec(argv[4], cfg, err)) throw std::runtime_error(err);
        cfg.name = argv[3];
        for (int i = 5; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--ssh-port" && i + 1 < argc) cfg.ssh_port = static_cast<uint16_t>(std::stoul(argv[++i]));
            else if (a == "--identity" && i + 1 < argc) cfg.identity_file = argv[++i];
            else if (a == "--ssh-config" && i + 1 < argc) cfg.ssh_config_file = argv[++i];
            else if (a == "--remote-port" && i + 1 < argc) cfg.remote_port = static_cast<uint16_t>(std::stoul(argv[++i]));
            else if (a == "--workdir" && i + 1 < argc) cfg.remote_workdir = argv[++i];
            else if (a == "--models-dir" && i + 1 < argc) cfg.remote_models_dir = argv[++i];
            else if (a == "--model" && i + 1 < argc) cfg.default_model = argv[++i];
            else if (a == "--no-bootstrap") cfg.auto_bootstrap = false;
            else throw std::runtime_error("Unknown argument for remote add: " + a);
        }
        if (!validate_remote_host_config(cfg, err)) throw std::runtime_error(err);
        RemotesFileState st;
        (void)load_remotes_file(st);
        bool updated = false;
        for (auto& r : st.remotes) {
            if (r.name == cfg.name) { r = cfg; updated = true; break; }
        }
        if (!updated) st.remotes.push_back(cfg);
        if (!save_remotes_file(st, err)) throw std::runtime_error(err);
        std::cout << (updated ? "Updated" : "Added") << " remote '" << cfg.name << "' (" << remote_host_key(cfg) << ").\n";
        return 0;
    }

    if (sub == "remove" || sub == "rm") {
        if (argc < 4) throw std::runtime_error("Usage: Phollama remote remove <name>");
        std::string name = argv[3];
        std::string derr;
        (void)disconnect_cli_remote_tunnel(name, derr);
        RemotesFileState st;
        (void)load_remotes_file(st);
        auto it = std::remove_if(st.remotes.begin(), st.remotes.end(),
                                 [&name](const RemoteHostConfig& r) { return r.name == name; });
        if (it == st.remotes.end()) throw std::runtime_error("Remote host not found: " + name);
        st.remotes.erase(it, st.remotes.end());
        std::string serr;
        if (!save_remotes_file(st, serr)) throw std::runtime_error(serr);
        std::cout << "Removed remote '" << name << "'.\n";
        return 0;
    }

    if (sub == "connect") {
        if (argc < 4) throw std::runtime_error("Usage: Phollama remote connect <name|target> [options]");
        std::string spec = argv[3];
        std::string ssh_cfg, id_file;
        uint16_t local_port = 0;
        bool auto_boot = true;
        bool foreground = false;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--local-port" && i + 1 < argc) local_port = static_cast<uint16_t>(std::stoul(argv[++i]));
            else if (a == "--ssh-config" && i + 1 < argc) ssh_cfg = argv[++i];
            else if (a == "--identity" && i + 1 < argc) id_file = argv[++i];
            else if (a == "--no-bootstrap") auto_boot = false;
            else if (a == "--foreground") foreground = true;
            else throw std::runtime_error("Unknown argument for remote connect: " + a);
        }
        RemoteTunnelRecord rec;
        std::string err;
        bool ok = ensure_cli_remote_tunnel(
            spec, ssh_cfg, id_file, auto_boot, local_port, rec,
            [](const std::string& line) { std::cerr << line << "\n"; }, err);
        if (!ok) throw std::runtime_error(err);
        std::cout << "Connected to '" << rec.name << "' at http://127.0.0.1:" << rec.local_port << "\n";
        if (foreground) {
            std::cout << "Press Ctrl+C to disconnect (remote daemon keeps running).\n";
            while (is_process_alive(rec.tunnel_pid)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        }
        return 0;
    }

    if (sub == "disconnect") {
        std::string target = (argc >= 4) ? std::string(argv[3]) : "--all";
        std::string err;
        if (!disconnect_cli_remote_tunnel(target, err)) {
            std::cerr << err << "\n";
            return 1;
        }
        std::cout << "Disconnected local SSH tunnel(s). Remote Phollama daemon remains running.\n";
        return 0;
    }

    if (sub == "status") {
        bool json_out = false;
        std::string target;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--json") json_out = true;
            else if (target.empty()) target = a;
        }
        std::vector<RemoteTunnelRecord> tunnels;
        (void)load_remote_tunnels(tunnels);
        JsonArray tarr;
        for (const auto& t : tunnels) {
            if (!target.empty() && t.name != target && t.ssh_target != target) continue;
            bool alive = t.tunnel_pid > 0 && is_process_alive(t.tunnel_pid);
            int code = 0;
            std::string body;
            bool healthy = alive && loopback_http_get(t.local_port, "/health", t.api_key, code, body, 1000) && code == 200;
            JsonObject o;
            o["name"] = t.name;
            o["ssh_target"] = t.ssh_target;
            o["tunnel_pid"] = t.tunnel_pid;
            o["tunnel_alive"] = alive;
            o["healthy"] = healthy;
            o["local_port"] = static_cast<int64_t>(t.local_port);
            o["remote_port"] = static_cast<int64_t>(t.remote_port);
            o["remote_os"] = t.remote_os;
            o["remote_arch"] = t.remote_arch;
            o["remote_version"] = t.remote_version;
            tarr.emplace_back(std::move(o));
            if (!json_out) {
                std::cout << t.name << " (" << t.ssh_target << "): "
                          << (healthy ? "connected" : (alive ? "tunnel up, daemon unreachable" : "disconnected"))
                          << " | http://127.0.0.1:" << t.local_port
                          << (t.remote_os.empty() ? "" : (" | " + t.remote_os + "/" + t.remote_arch))
                          << (t.remote_version.empty() ? "" : (" v" + t.remote_version)) << "\n";
            }
        }
        if (json_out) {
            JsonObject root;
            root["tunnels"] = std::move(tarr);
            std::cout << JsonValue(std::move(root)).dump() << "\n";
        } else if (tarr.empty()) {
            std::cout << "No active remote tunnels.\n";
        }
        return 0;
    }

    if (sub == "stop") {
        if (argc < 4) throw std::runtime_error("Usage: Phollama remote stop <name|target>");
        std::string spec = argv[3];
        RemoteHostConfig cfg;
        std::string err;
        if (!resolve_host_config_from_spec(spec, "", "", false, cfg, err)) throw std::runtime_error(err);
        std::string known_bin;
        std::vector<RemoteTunnelRecord> tunnels;
        (void)load_remote_tunnels(tunnels);
        for (const auto& t : tunnels) {
            if (t.name == cfg.name) { known_bin = t.remote_bin; break; }
        }
        if (!stop_remote_daemon_ssh(cfg, known_bin, /*batch_mode=*/false, err)) {
            throw std::runtime_error("Failed to stop remote daemon: " + err);
        }
        std::string derr;
        (void)disconnect_cli_remote_tunnel(cfg.name, derr);
        std::cout << "Stopped remote Phollama daemon on '" << cfg.name << "' and closed local tunnel.\n";
        return 0;
    }

    throw std::runtime_error("Unknown remote subcommand: " + sub);
}

} // namespace phollama
