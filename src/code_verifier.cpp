#include "phollama/code_verifier.hpp"
#include "phollama/grammar.hpp"
#include "phollama/json.hpp"
#include "phollama/tools.hpp"
#include "posix_compat.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#if defined(__APPLE__)
#include <CoreServices/CoreServices.h>
#include <dispatch/dispatch.h>
#endif

#if defined(__linux__)
#include <sys/inotify.h>
#endif

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace phollama {
namespace {

std::atomic<uint64_t> g_tmp_counter{1};

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string trim_copy(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

bool should_ignore_rel_path(std::string_view rel) {
    if (rel.empty()) return true;
    static const char* const kSkipPrefixes[] = {
        ".git/", ".git", "build/", ".worktrees/", "node_modules/", ".cache/", "dist/"
    };
    for (const char* p : kSkipPrefixes) {
        const size_t n = std::strlen(p);
        if (rel == p) return true;
        if (rel.size() >= n && rel.compare(0, n, p) == 0 && p[n - 1] == '/') return true;
        const std::string mid = std::string("/") + p;
        if (rel.find(mid) != std::string_view::npos && p[n - 1] == '/') return true;
    }
    return false;
}

bool is_text_and_small(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
    const auto sz = fs::file_size(p, ec);
    if (ec || sz == 0 || sz > 512ULL * 1024ULL) return false;
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return false;
    char buf[1024];
    ifs.read(buf, sizeof(buf));
    const std::streamsize got = ifs.gcount();
    for (std::streamsize i = 0; i < got; ++i) {
        if (buf[i] == '\0') return false;
    }
    return true;
}

std::string find_executable_in_path(const std::string& bin) {
    if (bin.empty()) return "";
#if !defined(_WIN32)
    if (bin.find('/') != std::string::npos) {
        return (::access(bin.c_str(), X_OK) == 0) ? bin : "";
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return "";
    std::string ps(path_env);
    size_t start = 0;
    while (start <= ps.size()) {
        size_t end = ps.find(':', start);
        if (end == std::string::npos) end = ps.size();
        std::string dir = ps.substr(start, end - start);
        if (!dir.empty()) {
            std::string cand = dir + "/" + bin;
            if (::access(cand.c_str(), X_OK) == 0) return cand;
        }
        if (end == ps.size()) break;
        start = end + 1;
    }
#endif
    return "";
}

std::string first_nonempty_line(std::string_view s) {
    size_t start = 0;
    while (start < s.size()) {
        size_t nl = s.find('\n', start);
        std::string_view line = (nl == std::string_view::npos) ? s.substr(start) : s.substr(start, nl - start);
        std::string t = trim_copy(line);
        if (!t.empty()) {
            if (t.size() > 240) t.resize(240);
            return t;
        }
        if (nl == std::string_view::npos) break;
        start = nl + 1;
    }
    return "";
}

void parse_line_col_from_output(const std::string& raw, int& out_line, int& out_col, std::string& out_summary) {
    out_line = 0;
    out_col = 0;
    out_summary.clear();

    std::istringstream iss(raw);
    std::string line;
    std::string fallback;
    while (std::getline(iss, line)) {
        const std::string t = trim_copy(line);
        if (t.empty()) continue;
        if (fallback.empty()) fallback = t;

        // Pattern 1: <path>:<line>:<col>: error: <msg> (clang/gcc/tsc)
        const size_t err_pos = t.find(": error:");
        if (err_pos != std::string::npos) {
            int l = 0, c = 0;
            // Walk backwards from err_pos to find :line:col
            const size_t c_colon = t.rfind(':', err_pos - 1);
            if (c_colon != std::string::npos && c_colon > 0) {
                const size_t l_colon = t.rfind(':', c_colon - 1);
                if (l_colon != std::string::npos) {
                    try {
                        l = std::stoi(t.substr(l_colon + 1, c_colon - l_colon - 1));
                        c = std::stoi(t.substr(c_colon + 1, err_pos - c_colon - 1));
                    } catch (...) {
                    }
                }
            }
            if (l > 0) {
                out_line = l;
                out_col = c;
                out_summary = trim_copy(t.substr(err_pos + 2));
                // Join wrapped compiler continuation lines (e.g. clang++ "did you\n  mean 'X'?").
                while (out_summary.size() < 220 && std::getline(iss, line)) {
                    if (line.empty() || (!std::isspace(static_cast<unsigned char>(line[0])))) break;
                    const std::string cont = trim_copy(line);
                    if (cont.empty() || cont.find('|') != std::string::npos ||
                        cont[0] == '^' || cont[0] == '~') {
                        break;
                    }
                    out_summary += " ";
                    out_summary += cont;
                }
                if (out_summary.size() > 220) out_summary.resize(220);
                return;
            }
        }

        // Pattern 2: <path>(<line>,<col>): error TSxxxx: <msg> (tsc)
        const size_t paren_err = t.find("): error ");
        if (paren_err != std::string::npos) {
            const size_t open_p = t.rfind('(', paren_err);
            if (open_p != std::string::npos) {
                const size_t comma = t.find(',', open_p);
                if (comma != std::string::npos && comma < paren_err) {
                    try {
                        out_line = std::stoi(t.substr(open_p + 1, comma - open_p - 1));
                        out_col = std::stoi(t.substr(comma + 1, paren_err - comma - 1));
                        out_summary = trim_copy(t.substr(paren_err + 3));
                        if (out_summary.size() > 220) out_summary.resize(220);
                        return;
                    } catch (...) {
                    }
                }
            }
        }

        // Pattern 3: Python SyntaxError line: "line N"
        const size_t py_line = t.find(", line ");
        if (py_line != std::string::npos) {
            try {
                out_line = std::stoi(t.substr(py_line + 7));
            } catch (...) {
            }
        }
        if (t.find("SyntaxError") != std::string::npos || t.find("IndentationError") != std::string::npos) {
            out_summary = t;
            if (out_summary.size() > 220) out_summary.resize(220);
            if (out_line > 0) return;
        }

        // Pattern 4: node --check "<file>:<line>"
        if (out_line == 0) {
            const size_t col = t.rfind(':');
            if (col != std::string::npos && col + 1 < t.size()) {
                bool all_digits = true;
                for (size_t i = col + 1; i < t.size(); ++i) {
                    if (!std::isdigit(static_cast<unsigned char>(t[i]))) {
                        all_digits = false;
                        break;
                    }
                }
                if (all_digits) {
                    try {
                        out_line = std::stoi(t.substr(col + 1));
                    } catch (...) {
                    }
                }
            }
        }
    }

    out_summary = fallback.empty() ? "syntax/type check failed" : fallback;
    if (out_summary.size() > 220) out_summary.resize(220);
}

bool is_incomplete_eof_error(const std::string& raw, int error_line, int synthetic_start_line) {
    if (synthetic_start_line <= 0) return false;
    if (error_line >= synthetic_start_line) return true;
    const std::string lo = to_lower_ascii(raw);
    if (error_line == 0) {
        if (lo.find("expected '}'") != std::string::npos ||
            lo.find("expected '}' at end") != std::string::npos ||
            lo.find("unexpected end of") != std::string::npos ||
            lo.find("unterminated") != std::string::npos ||
            lo.find("eof") != std::string::npos) {
            return true;
        }
    }
    return false;
}

int run_subprocess_capture(const std::vector<std::string>& argv,
                           uint32_t timeout_ms,
                           std::string& out_combined,
                           bool& out_timed_out) {
    out_combined.clear();
    out_timed_out = false;
    if (argv.empty()) return -1;

#if !defined(_WIN32)
    int pipefd[2]{-1, -1};
    if (::pipe(pipefd) != 0) return -1;

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        _exit(127);
    }

    ::close(pipefd[1]);
    int flags = ::fcntl(pipefd[0], F_GETFL, 0);
    if (flags >= 0) ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[4096];
    bool eof = false;
    while (!eof) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            out_timed_out = true;
            ::kill(pid, SIGKILL);
            break;
        }
        const int wait_ms = static_cast<int>(
            std::min<int64_t>(100, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        struct pollfd pfd{};
        pfd.fd = pipefd[0];
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, std::max(1, wait_ms));
        if (pr > 0) {
            while (true) {
                const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
                if (n > 0) {
                    if (out_combined.size() < 65536) {
                        out_combined.append(buf, static_cast<size_t>(n));
                    }
                } else if (n == 0) {
                    eof = true;
                    break;
                } else {
                    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                    eof = true;
                    break;
                }
            }
        } else if (pr < 0 && errno != EINTR) {
            break;
        }
    }
    ::close(pipefd[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (out_timed_out) return -2;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
#else
    (void)timeout_ms;
    return 0;
#endif
}

std::string temp_ext_for_lang(const std::string& norm_lang) {
    if (norm_lang == "cpp") return ".cpp";
    if (norm_lang == "c") return ".c";
    if (norm_lang == "python") return ".py";
    if (norm_lang == "javascript") return ".mjs";
    if (norm_lang == "typescript") return ".ts";
    if (norm_lang == "json") return ".json";
    return ".txt";
}

int count_newlines_up_to(const std::string& s, size_t n) {
    int lines = 1;
    const size_t limit = std::min(n, s.size());
    for (size_t i = 0; i < limit; ++i) {
        if (s[i] == '\n') ++lines;
    }
    return lines;
}

std::string format_actionable_diagnostic(std::string s) {
    s = trim_copy(s);
    const std::string lo0 = to_lower_ascii(s);
    if (lo0.rfind("error:", 0) == 0) {
        s = trim_copy(s.substr(6));
    }
    const std::string lo = to_lower_ascii(s);
    const size_t dym = lo.find("; did you mean ");
    if (dym != std::string::npos) {
        std::string sugg = trim_copy(s.substr(dym + 15));
        if (!sugg.empty() && sugg.back() == '?') sugg.pop_back();
        sugg = trim_copy(sugg);
        if (!sugg.empty()) {
            s = s.substr(0, dym) + "; use " + sugg + " instead";
        }
    }
    return s;
}

bool extract_json_string_value(const JsonObject& obj,
                               std::initializer_list<const char*> keys,
                               std::string& out) {
    for (const char* k : keys) {
        auto it = obj.find(k);
        if (it != obj.end() && it->second.is_string()) {
            out = it->second.as_string();
            return true;
        }
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------
// F5: WorkspaceFileWatcher
// ---------------------------------------------------------------------------

WorkspaceFileWatcher::WorkspaceFileWatcher(std::string root_dir, ChangeCallback on_change)
    : root_dir_(std::move(root_dir)), on_change_(std::move(on_change)) {
    std::error_code ec;
    canonical_root_ = fs::weakly_canonical(fs::path(root_dir_), ec).string();
    if (ec || canonical_root_.empty()) {
        canonical_root_ = root_dir_;
    }
}

WorkspaceFileWatcher::~WorkspaceFileWatcher() {
    stop();
}

const char* WorkspaceFileWatcher::backend_name() const noexcept {
#if defined(__APPLE__)
    return "fsevents";
#elif defined(__linux__)
    return "inotify";
#else
    return "poll";
#endif
}

void WorkspaceFileWatcher::dispatch_path(const std::string& abs_or_rel_path) {
    if (!on_change_ || stop_requested_.load(std::memory_order_acquire)) return;
    std::string rel;
    std::error_code ec;
    fs::path p(abs_or_rel_path);
    if (p.is_absolute()) {
        fs::path wp = fs::weakly_canonical(p, ec);
        if (ec) return;
        const std::string ws = wp.string();
        if (ws.size() <= canonical_root_.size()) return;
        if (ws.compare(0, canonical_root_.size(), canonical_root_) != 0) return;
        if (ws[canonical_root_.size()] != '/') return;
        rel = ws.substr(canonical_root_.size() + 1);
    } else {
        rel = abs_or_rel_path;
    }
    if (should_ignore_rel_path(rel)) return;
    std::string err;
    fs::path jailed = resolve_workspace_jailed_path(canonical_root_, rel, err);
    if (jailed.empty() || !err.empty()) return;
    if (!is_text_and_small(jailed)) return;
    on_change_(rel);
}

bool WorkspaceFileWatcher::start() {
    if (running_.load(std::memory_order_acquire)) return true;
    std::error_code ec;
    if (root_dir_.empty() || !fs::is_directory(root_dir_, ec)) return false;
    stop_requested_.store(false, std::memory_order_release);

#if defined(__APPLE__)
    CFStringRef path_ref = CFStringCreateWithCString(
        kCFAllocatorDefault, canonical_root_.c_str(), kCFStringEncodingUTF8);
    if (!path_ref) return false;
    CFArrayRef paths = CFArrayCreate(
        kCFAllocatorDefault, reinterpret_cast<const void**>(&path_ref), 1, &kCFTypeArrayCallBacks);
    CFRelease(path_ref);
    if (!paths) return false;

    FSEventStreamContext ctx{};
    ctx.info = this;
    auto cb = [](ConstFSEventStreamRef,
                 void* client_info,
                 size_t num_events,
                 void* event_paths,
                 const FSEventStreamEventFlags event_flags[],
                 const FSEventStreamEventId[]) {
        auto* self = static_cast<WorkspaceFileWatcher*>(client_info);
        if (!self || self->stop_requested_.load(std::memory_order_acquire)) return;
        char** paths_c = static_cast<char**>(event_paths);
        for (size_t i = 0; i < num_events; ++i) {
            const FSEventStreamEventFlags fl = event_flags[i];
            if ((fl & kFSEventStreamEventFlagItemRemoved) != 0 &&
                (fl & kFSEventStreamEventFlagItemModified) == 0 &&
                (fl & kFSEventStreamEventFlagItemCreated) == 0 &&
                (fl & kFSEventStreamEventFlagItemRenamed) == 0) {
                continue;
            }
            if ((fl & kFSEventStreamEventFlagItemIsFile) == 0 &&
                (fl & kFSEventStreamEventFlagItemIsDir) != 0) {
                continue;
            }
            if (paths_c[i]) {
                self->dispatch_path(paths_c[i]);
            }
        }
    };

    FSEventStreamRef stream = FSEventStreamCreate(
        kCFAllocatorDefault,
        cb,
        &ctx,
        paths,
        kFSEventStreamEventIdSinceNow,
        0.05,
        kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer);
    CFRelease(paths);
    if (!stream) return false;

    dispatch_queue_t q = dispatch_queue_create("ai.phollama.fsevents", DISPATCH_QUEUE_SERIAL);
    if (!q) {
        FSEventStreamRelease(stream);
        return false;
    }
    FSEventStreamSetDispatchQueue(stream, q);
    if (!FSEventStreamStart(stream)) {
        FSEventStreamInvalidate(stream);
        FSEventStreamRelease(stream);
        dispatch_release(q);
        return false;
    }
    fsevents_stream_ = stream;
    dispatch_queue_ = q;
    running_.store(true, std::memory_order_release);
    return true;
#elif defined(__linux__)
    inotify_fd_ = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (inotify_fd_ < 0) return false;
    auto add_dir = [&](const fs::path& dir) {
        const std::string s = dir.string();
        int wd = ::inotify_add_watch(inotify_fd_, s.c_str(), IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE);
        if (wd >= 0) wd_to_dir_[wd] = s;
    };
    add_dir(canonical_root_);
    for (auto it = fs::recursive_directory_iterator(canonical_root_, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); ++it) {
        if (ec) break;
        if (!it->is_directory(ec)) continue;
        std::string rel = fs::relative(it->path(), canonical_root_, ec).string();
        if (should_ignore_rel_path(rel + "/")) {
            it.disable_recursion_pending();
            continue;
        }
        add_dir(it->path());
    }
    running_.store(true, std::memory_order_release);
    watch_thread_ = std::thread([this]() {
        alignas(struct inotify_event) char buf[8192];
        while (!stop_requested_.load(std::memory_order_acquire)) {
            struct pollfd pfd{};
            pfd.fd = inotify_fd_;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 100) <= 0) continue;
            const ssize_t n = ::read(inotify_fd_, buf, sizeof(buf));
            if (n <= 0) continue;
            ssize_t off = 0;
            while (off + static_cast<ssize_t>(sizeof(struct inotify_event)) <= n) {
                const auto* ev = reinterpret_cast<const struct inotify_event*>(buf + off);
                off += static_cast<ssize_t>(sizeof(struct inotify_event) + ev->len);
                if (ev->len == 0) continue;
                auto dit = wd_to_dir_.find(ev->wd);
                if (dit == wd_to_dir_.end()) continue;
                const std::string full = dit->second + "/" + ev->name;
                if ((ev->mask & IN_ISDIR) != 0) {
                    if ((ev->mask & IN_CREATE) != 0) {
                        int wd = ::inotify_add_watch(inotify_fd_, full.c_str(), IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE);
                        if (wd >= 0) wd_to_dir_[wd] = full;
                    }
                    continue;
                }
                dispatch_path(full);
            }
        }
    });
    return true;
#else
    running_.store(true, std::memory_order_release);
    watch_thread_ = std::thread([this]() {
        while (!stop_requested_.load(std::memory_order_acquire)) {
            std::error_code lec;
            for (const auto& ent : fs::recursive_directory_iterator(
                     canonical_root_, fs::directory_options::skip_permission_denied, lec)) {
                if (stop_requested_.load(std::memory_order_acquire) || lec) break;
                if (!ent.is_regular_file(lec)) continue;
                auto rel = fs::relative(ent.path(), canonical_root_, lec).string();
                if (should_ignore_rel_path(rel)) continue;
                auto ft = ent.last_write_time(lec);
                if (lec) continue;
                uint64_t ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(ft.time_since_epoch()).count());
                auto it = mtimes_.find(rel);
                if (it == mtimes_.end()) {
                    mtimes_[rel] = ns;
                } else if (it->second != ns) {
                    it->second = ns;
                    dispatch_path(rel);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    });
    return true;
#endif
}

void WorkspaceFileWatcher::stop() {
    stop_requested_.store(true, std::memory_order_release);
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;

#if defined(__APPLE__)
    if (fsevents_stream_) {
        auto stream = static_cast<FSEventStreamRef>(fsevents_stream_);
        FSEventStreamStop(stream);
        FSEventStreamInvalidate(stream);
        FSEventStreamRelease(stream);
        fsevents_stream_ = nullptr;
    }
    if (dispatch_queue_) {
        auto q = static_cast<dispatch_queue_t>(dispatch_queue_);
        dispatch_sync(q, ^{});
        dispatch_release(q);
        dispatch_queue_ = nullptr;
    }
#elif defined(__linux__)
    if (watch_thread_.joinable()) watch_thread_.join();
    if (inotify_fd_ >= 0) {
        ::close(inotify_fd_);
        inotify_fd_ = -1;
    }
    wd_to_dir_.clear();
#else
    if (watch_thread_.joinable()) watch_thread_.join();
#endif
}

// ---------------------------------------------------------------------------
// F6: LspStdioClient
// ---------------------------------------------------------------------------

LspStdioClient::LspStdioClient(std::vector<std::string> argv, std::string root_dir)
    : argv_(std::move(argv)), root_dir_(std::move(root_dir)) {}

LspStdioClient::~LspStdioClient() {
    stop();
}

bool LspStdioClient::start(std::string* err_out) {
#if !defined(_WIN32)
    std::lock_guard<std::mutex> lk(mu_);
    if (running_.load(std::memory_order_acquire)) return true;
    if (argv_.empty()) {
        if (err_out) *err_out = "LSP command argv is empty";
        return false;
    }
    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0) {
        if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
        if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
        if (err_out) *err_out = "pipe() failed for LSP client";
        return false;
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        if (err_out) *err_out = "fork() failed for LSP client";
        return false;
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        std::vector<char*> cargv;
        cargv.reserve(argv_.size() + 1);
        for (const auto& a : argv_) cargv.push_back(const_cast<char*>(a.c_str()));
        cargv.push_back(nullptr);
        ::execvp(cargv[0], cargv.data());
        _exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    stdin_fd_ = in_pipe[1];
    stdout_fd_ = out_pipe[0];
    pid_ = static_cast<int>(pid);
    read_buf_.clear();
    next_id_ = 1;
    doc_version_ = 1;
    current_uri_.clear();

    JsonObject init_params;
    init_params["processId"] = nullptr;
    init_params["rootUri"] = root_dir_.empty() ? JsonValue(nullptr) : JsonValue("file://" + root_dir_);
    init_params["capabilities"] = JsonObject{};
    JsonObject init_req;
    init_req["jsonrpc"] = "2.0";
    init_req["id"] = next_id_++;
    init_req["method"] = "initialize";
    init_req["params"] = std::move(init_params);
    if (!send_rpc(JsonValue(std::move(init_req)).dump())) {
        if (err_out) *err_out = "Failed to send LSP initialize";
        running_.store(true, std::memory_order_release);
        mu_.unlock();
        stop();
        mu_.lock();
        return false;
    }
    std::string resp;
    if (!recv_rpc(resp, 3000)) {
        if (err_out) *err_out = "Timed out waiting for LSP initialize response";
        running_.store(true, std::memory_order_release);
        mu_.unlock();
        stop();
        mu_.lock();
        return false;
    }
    JsonObject initialized;
    initialized["jsonrpc"] = "2.0";
    initialized["method"] = "initialized";
    initialized["params"] = JsonObject{};
    (void)send_rpc(JsonValue(std::move(initialized)).dump());
    running_.store(true, std::memory_order_release);
    return true;
#else
    if (err_out) *err_out = "LSP stdio client unsupported on Windows";
    return false;
#endif
}

void LspStdioClient::stop() {
#if !defined(_WIN32)
    std::lock_guard<std::mutex> lk(mu_);
    if (stdin_fd_ >= 0) {
        JsonObject sd;
        sd["jsonrpc"] = "2.0";
        sd["id"] = next_id_++;
        sd["method"] = "shutdown";
        (void)send_rpc(JsonValue(std::move(sd)).dump());
        JsonObject ex;
        ex["jsonrpc"] = "2.0";
        ex["method"] = "exit";
        (void)send_rpc(JsonValue(std::move(ex)).dump());
        ::close(stdin_fd_);
        stdin_fd_ = -1;
    }
    if (stdout_fd_ >= 0) {
        ::close(stdout_fd_);
        stdout_fd_ = -1;
    }
    if (pid_ > 0) {
        int status = 0;
        if (::waitpid(static_cast<pid_t>(pid_), &status, WNOHANG) == 0) {
            ::kill(static_cast<pid_t>(pid_), SIGTERM);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (::waitpid(static_cast<pid_t>(pid_), &status, WNOHANG) == 0) {
                ::kill(static_cast<pid_t>(pid_), SIGKILL);
                ::waitpid(static_cast<pid_t>(pid_), &status, 0);
            }
        }
        pid_ = -1;
    }
    running_.store(false, std::memory_order_release);
#endif
}

bool LspStdioClient::send_rpc(const std::string& json_body) {
#if !defined(_WIN32)
    if (stdin_fd_ < 0) return false;
    std::string wire = "Content-Length: " + std::to_string(json_body.size()) + "\r\n\r\n" + json_body;
    size_t sent = 0;
    while (sent < wire.size()) {
        const ssize_t n = ::write(stdin_fd_, wire.data() + sent, wire.size() - sent);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
#else
    (void)json_body;
    return false;
#endif
}

bool LspStdioClient::recv_rpc(std::string& out_body, uint32_t timeout_ms) {
#if !defined(_WIN32)
    out_body.clear();
    if (stdout_fd_ < 0) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[4096];
    while (true) {
        const size_t sep = read_buf_.find("\r\n\r\n");
        if (sep != std::string::npos) {
            size_t content_len = 0;
            const std::string hdr = read_buf_.substr(0, sep);
            const std::string lo = to_lower_ascii(hdr);
            const size_t cl_pos = lo.find("content-length:");
            if (cl_pos == std::string::npos) {
                read_buf_.erase(0, sep + 4);
                continue;
            }
            content_len = static_cast<size_t>(std::strtoull(hdr.c_str() + cl_pos + 15, nullptr, 10));
            const size_t frame_end = sep + 4 + content_len;
            if (read_buf_.size() >= frame_end) {
                out_body = read_buf_.substr(sep + 4, content_len);
                read_buf_.erase(0, frame_end);
                return true;
            }
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const int wait_ms = static_cast<int>(
            std::min<int64_t>(200, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count()));
        struct pollfd pfd{};
        pfd.fd = stdout_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, std::max(1, wait_ms));
        if (pr > 0) {
            const ssize_t n = ::read(stdout_fd_, buf, sizeof(buf));
            if (n <= 0) return false;
            read_buf_.append(buf, static_cast<size_t>(n));
        } else if (pr < 0 && errno != EINTR) {
            return false;
        }
    }
#else
    (void)out_body;
    (void)timeout_ms;
    return false;
#endif
}

CodeDiagnostic LspStdioClient::check_document(const std::string& language_id,
                                              const std::string& virtual_path,
                                              const std::string& content,
                                              uint32_t timeout_ms) {
    CodeDiagnostic diag;
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mu_);
    if (!running_.load(std::memory_order_acquire)) {
        diag.ok = true;
        return diag;
    }

    const std::string uri = (virtual_path.rfind("file://", 0) == 0)
                                ? virtual_path
                                : ("file://" + (virtual_path.empty() ? "/tmp/phollama_check.cpp" : virtual_path));
    if (uri != current_uri_) {
        if (!current_uri_.empty()) {
            JsonObject td;
            td["uri"] = current_uri_;
            JsonObject cp;
            cp["textDocument"] = std::move(td);
            JsonObject cl;
            cl["jsonrpc"] = "2.0";
            cl["method"] = "textDocument/didClose";
            cl["params"] = std::move(cp);
            (void)send_rpc(JsonValue(std::move(cl)).dump());
        }
        current_uri_ = uri;
        doc_version_ = 1;
        JsonObject td;
        td["uri"] = uri;
        td["languageId"] = language_id.empty() ? "cpp" : language_id;
        td["version"] = doc_version_;
        td["text"] = content;
        JsonObject op;
        op["textDocument"] = std::move(td);
        JsonObject note;
        note["jsonrpc"] = "2.0";
        note["method"] = "textDocument/didOpen";
        note["params"] = std::move(op);
        (void)send_rpc(JsonValue(std::move(note)).dump());
    } else {
        ++doc_version_;
        JsonObject td;
        td["uri"] = uri;
        td["version"] = doc_version_;
        JsonObject ch;
        ch["text"] = content;
        JsonArray chs;
        chs.emplace_back(std::move(ch));
        JsonObject cp;
        cp["textDocument"] = std::move(td);
        cp["contentChanges"] = std::move(chs);
        JsonObject note;
        note["jsonrpc"] = "2.0";
        note["method"] = "textDocument/didChange";
        note["params"] = std::move(cp);
        (void)send_rpc(JsonValue(std::move(note)).dump());
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                             deadline - std::chrono::steady_clock::now())
                             .count();
        if (rem <= 0) break;
        std::string msg_str;
        if (!recv_rpc(msg_str, static_cast<uint32_t>(rem))) break;
        JsonValue msg;
        try {
            msg = JsonValue::parse(msg_str);
        } catch (...) {
            continue;
        }
        if (msg.at_or_null("method").as_string() != "textDocument/publishDiagnostics") continue;
        const JsonValue& params = msg.at_or_null("params");
        if (params.at_or_null("uri").as_string() != uri) continue;
        if (params.contains("version") && params.at_or_null("version").as_int(-1) != doc_version_) continue;
        diag.raw_output = msg_str;
        for (const auto& d : params.at_or_null("diagnostics").as_array()) {
            const int64_t sev = d.at_or_null("severity").as_int(1);
            if (sev == 1) { // LSP DiagnosticSeverity::Error
                diag.ok = false;
                const JsonValue& start = d.at_or_null("range").at_or_null("start");
                diag.error_line = static_cast<int>(start.at_or_null("line").as_int(0)) + 1;
                diag.error_col = static_cast<int>(start.at_or_null("character").as_int(0)) + 1;
                diag.summary = first_nonempty_line(d.at_or_null("message").as_string_or("LSP error"));
                break;
            }
        }
        break;
    }
    diag.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return diag;
}

// ---------------------------------------------------------------------------
// F6: CodeVerifier
// ---------------------------------------------------------------------------

CodeVerifier::CodeVerifier(CodeVerifierOptions opts) : opts_(std::move(opts)) {
    if (!opts_.lsp_argv.empty()) {
        lsp_ = std::make_unique<LspStdioClient>(opts_.lsp_argv, opts_.workdir);
        std::string err;
        if (!lsp_->start(&err)) {
            lsp_.reset();
        }
    }
}

CodeVerifier::~CodeVerifier() = default;

std::string CodeVerifier::normalize_language(std::string_view lang) {
    const std::string l = to_lower_ascii(trim_copy(lang));
    if (l == "cpp" || l == "c++" || l == "cc" || l == "cxx" || l == "hpp" || l == "hh" || l == "hxx") return "cpp";
    if (l == "c" || l == "h") return "c";
    if (l == "python" || l == "py") return "python";
    if (l == "javascript" || l == "js" || l == "mjs" || l == "cjs") return "javascript";
    if (l == "typescript" || l == "ts" || l == "tsx") return "typescript";
    if (l == "json") return "json";
    return l;
}

std::string CodeVerifier::language_from_path(std::string_view path) {
    const size_t dot = path.find_last_of('.');
    if (dot == std::string_view::npos || dot + 1 >= path.size()) return "";
    return normalize_language(path.substr(dot + 1));
}

bool CodeVerifier::is_supported_language(std::string_view lang) {
    const std::string n = normalize_language(lang);
    return n == "cpp" || n == "c" || n == "python" || n == "javascript" || n == "typescript" || n == "json";
}

CodeDiagnostic CodeVerifier::verify(const std::string& lang_or_path,
                                    const std::string& code,
                                    int synthetic_suffix_start_line) {
    CodeDiagnostic diag;
    const auto t0 = std::chrono::steady_clock::now();
    std::string norm = normalize_language(lang_or_path);
    if (!is_supported_language(norm) && lang_or_path.find('.') != std::string::npos) {
        norm = language_from_path(lang_or_path);
    }
    if (norm.empty()) norm = normalize_language(opts_.language);
    if (opts_.custom_verifier_argv.empty() && !lsp_ && !is_supported_language(norm)) {
        return diag;
    }

    checks_run_.fetch_add(1u, std::memory_order_relaxed);

    // 1. Prefer persistent stdio LSP server if configured and running.
    if (lsp_ && lsp_->is_running()) {
        const fs::path base_dir = opts_.workdir.empty() ? fs::temp_directory_path() : fs::path(opts_.workdir);
        const std::string vpath = (base_dir / ("phollama_lsp_" + std::to_string(g_tmp_counter.fetch_add(1)) +
                                               temp_ext_for_lang(norm))).string();
        diag = lsp_->check_document(norm, vpath, code, opts_.timeout_ms);
        if (!diag.ok && is_incomplete_eof_error(diag.summary, diag.error_line, synthetic_suffix_start_line)) {
            diag.ok = true;
            diag.error_line = 0;
            diag.summary.clear();
        }
        return diag;
    }

    // 2. JSON in-process check.
    if (norm == "json" && opts_.custom_verifier_argv.empty()) {
        try {
            (void)JsonValue::parse(code);
        } catch (const std::exception& e) {
            diag.ok = false;
            diag.error_line = 1;
            diag.summary = first_nonempty_line(e.what());
            diag.raw_output = e.what();
        }
        diag.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return diag;
    }

    // 3. Write candidate source to scratch file (unlinked unconditionally on scope exit).
    const std::string tmp_path = (fs::temp_directory_path() /
                                  ("phollama_verify_" + std::to_string(phollama_getpid()) + "_" +
                                   std::to_string(g_tmp_counter.fetch_add(1)) +
                                   temp_ext_for_lang(norm)))
                                     .string();
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs << code;
    }
    struct TmpGuard {
        std::string path;
        ~TmpGuard() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } tmp_guard{tmp_path};

    std::vector<std::string> argv;
    if (!opts_.custom_verifier_argv.empty()) {
        argv = opts_.custom_verifier_argv;
        argv.push_back(tmp_path);
    } else if (norm == "cpp") {
        std::string exe = find_executable_in_path("clang++");
        if (exe.empty()) exe = find_executable_in_path("g++");
        if (exe.empty()) return diag;
        const bool is_clang = (exe.find("clang") != std::string::npos);
        if (is_clang) {
            argv = {exe, "-fsyntax-only", "-std=c++20", "-fno-color-diagnostics", "-fno-caret-diagnostics"};
        } else {
            argv = {exe, "-fsyntax-only", "-std=c++20", "-fno-diagnostics-color", "-fno-diagnostics-show-caret"};
        }
        if (synthetic_suffix_start_line > 0) {
            argv.push_back("-Wno-return-type");
        }
        if (!opts_.workdir.empty()) {
            argv.push_back("-I" + opts_.workdir);
            const std::string inc = opts_.workdir + "/include";
            std::error_code ec;
            if (fs::is_directory(inc, ec)) argv.push_back("-I" + inc);
        }
        argv.push_back(tmp_path);
    } else if (norm == "c") {
        std::string exe = find_executable_in_path("clang");
        if (exe.empty()) exe = find_executable_in_path("gcc");
        if (exe.empty()) return diag;
        const bool is_clang = (exe.find("clang") != std::string::npos);
        if (is_clang) {
            argv = {exe, "-fsyntax-only", "-fno-color-diagnostics", "-fno-caret-diagnostics"};
        } else {
            argv = {exe, "-fsyntax-only", "-fno-diagnostics-color", "-fno-diagnostics-show-caret"};
        }
        if (synthetic_suffix_start_line > 0) {
            argv.push_back("-Wno-return-type");
        }
        if (!opts_.workdir.empty()) {
            argv.push_back("-I" + opts_.workdir);
        }
        argv.push_back(tmp_path);
    } else if (norm == "python") {
        const std::string exe = find_executable_in_path("python3");
        if (exe.empty()) return diag;
        argv = {exe, "-B", "-c",
                "import ast,sys; ast.parse(open(sys.argv[1],'rb').read(), sys.argv[1])",
                tmp_path};
    } else if (norm == "javascript") {
        const std::string exe = find_executable_in_path("node");
        if (exe.empty()) return diag;
        argv = {exe, "--check", tmp_path};
    } else if (norm == "typescript") {
        const std::string exe = find_executable_in_path("tsc");
        if (exe.empty()) return diag;
        argv = {exe, "--noEmit", "--pretty", "false", tmp_path};
    } else {
        return diag;
    }

    bool timed_out = false;
    const int rc = run_subprocess_capture(argv, opts_.timeout_ms, diag.raw_output, timed_out);
    diag.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (timed_out) {
        diag.ok = false;
        diag.summary = "verifier timed out";
        return diag;
    }
    if (rc != 0) {
        parse_line_col_from_output(diag.raw_output, diag.error_line, diag.error_col, diag.summary);
        if (is_incomplete_eof_error(diag.raw_output, diag.error_line, synthetic_suffix_start_line)) {
            diag.ok = true;
            diag.error_line = 0;
            diag.summary.clear();
        } else {
            diag.ok = false;
        }
    }
    return diag;
}

// ---------------------------------------------------------------------------
// F6: IncrementalCodeStreamVerifier
// ---------------------------------------------------------------------------

std::string IncrementalCodeStreamVerifier::build_prefix_check_source(
    const std::string& lang,
    const std::string& code,
    int& out_synthetic_start_line,
    bool& out_at_safe_boundary) {
    out_synthetic_start_line = 0;
    out_at_safe_boundary = false;
    const std::string norm = CodeVerifier::normalize_language(lang);
    if (code.empty() || code.back() != '\n') return code;

    if (norm == "python") {
        out_at_safe_boundary = (code.size() >= 2 && code[code.size() - 2] == '\n');
        return code;
    }

    // Scan brace depth ignoring string/char literals and // or /* */ comments.
    int depth = 0;
    bool in_str = false;
    bool in_chr = false;
    bool in_line_cmt = false;
    bool in_blk_cmt = false;
    bool esc = false;
    for (size_t i = 0; i < code.size(); ++i) {
        const char c = code[i];
        const char next = (i + 1 < code.size()) ? code[i + 1] : '\0';
        if (in_line_cmt) {
            if (c == '\n') in_line_cmt = false;
        } else if (in_blk_cmt) {
            if (c == '*' && next == '/') {
                in_blk_cmt = false;
                ++i;
            }
        } else if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
        } else if (in_chr) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '\'') in_chr = false;
        } else {
            if (c == '/' && next == '/') {
                in_line_cmt = true;
                ++i;
            } else if (c == '/' && next == '*') {
                in_blk_cmt = true;
                ++i;
            } else if (c == '"') {
                in_str = true;
            } else if (c == '\'') {
                in_chr = true;
            } else if (c == '{') {
                ++depth;
            } else if (c == '}') {
                if (depth > 0) --depth;
            }
        }
    }
    if (in_str || in_chr || in_blk_cmt) {
        return code;
    }
    // Check if the trimmed line ending is a statement/block boundary (';' or '}').
    size_t back = code.size() - 1;
    while (back > 0 && (code[back - 1] == ' ' || code[back - 1] == '\t' ||
                        code[back - 1] == '\r' || code[back - 1] == '\n')) {
        --back;
    }
    const char prev = (back > 0) ? code[back - 1] : '\0';
    if (prev != ';' && prev != '}') {
        return code;
    }
    out_at_safe_boundary = true;
    if (depth <= 0) {
        return code;
    }
    out_synthetic_start_line = count_newlines_up_to(code, code.size());
    std::string padded = code;
    for (int d = 0; d < depth; ++d) {
        padded += "}\n";
    }
    return padded;
}

IncrementalCodeStreamVerifier::IncrementalCodeStreamVerifier(
    CodeVerifierOptions opts,
    std::shared_ptr<InTurnRewindController> rewind_ctrl,
    EmitFn downstream)
    : opts_(opts),
      verifier_(std::move(opts)),
      rewind_ctrl_(std::move(rewind_ctrl)),
      downstream_(std::move(downstream)) {
    in_think_ = !opts_.verify_in_think && opts_.prompt_opens_think;
}

IncrementalCodeStreamVerifier::~IncrementalCodeStreamVerifier() = default;

void IncrementalCodeStreamVerifier::reset_after_rewind() {
    in_fence_ = false;
    fence_lang_.clear();
    fence_open_header_.clear();
    fence_code_.clear();
    fence_committed_offset_ = 0;
    fence_header_emitted_ = false;
    fence_ckpts_.clear();
    awaiting_ckpt_first_tok_ = false;
    in_tool_hold_ = false;
    tool_hold_kind_ = 0;
    tool_buf_.clear();
    scan_buf_.clear();
}

void IncrementalCodeStreamVerifier::flush_region_prefix(size_t up_to_code_offset) {
    if (!downstream_) return;
    if (!fence_header_emitted_) {
        fence_header_emitted_ = true;
        downstream_(0u, fence_open_header_);
    }
    if (up_to_code_offset > fence_committed_offset_ && up_to_code_offset <= fence_code_.size()) {
        const std::string_view slice(
            fence_code_.data() + fence_committed_offset_,
            up_to_code_offset - fence_committed_offset_);
        downstream_(0u, slice);
        fence_committed_offset_ = up_to_code_offset;
    }
}

bool IncrementalCodeStreamVerifier::trigger_rewind(const CodeDiagnostic& diag,
                                                   const std::vector<CodeCheckpoint>& ckpts,
                                                   size_t fallback_gen_idx,
                                                   size_t fallback_kv_pos,
                                                   size_t fallback_raw_offset,
                                                   int32_t fallback_tok,
                                                   bool is_tool_call) {
    last_check_failed_ = true;
    if (!rewind_ctrl_ || rewinds_requested_ >= opts_.max_rewinds) {
        return false;
    }

    // Find latest checkpoint with line_number <= diag.error_line and code_byte_offset >= fence_committed_offset_.
    size_t target_gen = fallback_gen_idx;
    size_t target_kv = fallback_kv_pos;
    size_t chosen_raw_offset = fallback_raw_offset;
    size_t chosen_code_offset = fence_committed_offset_;
    int32_t banned = fallback_tok;
    for (size_t i = ckpts.size(); i-- > 0;) {
        if (ckpts[i].code_byte_offset < fence_committed_offset_) break;
        if (diag.error_line <= 0 || ckpts[i].line_number <= diag.error_line) {
            target_gen = ckpts[i].gen_idx;
            target_kv = ckpts[i].kv_pos;
            chosen_raw_offset = ckpts[i].raw_byte_offset;
            chosen_code_offset = ckpts[i].code_byte_offset;
            banned = ckpts[i].first_token_after_ckpt;
            break;
        }
    }
    const bool pre_fence_rewind = in_fence_ && chosen_code_offset == 0 && !fence_header_emitted_;
    const bool stay_in_fence = in_fence_ && !pre_fence_rewind;
    if (pre_fence_rewind) {
        chosen_raw_offset = (fence_start_raw_offset_ >= fence_open_header_.size())
                                ? (fence_start_raw_offset_ - fence_open_header_.size())
                                : 0;
    }
    size_t aligned_raw_bytes = chosen_raw_offset;
    int32_t mapped_tok = banned;
    if (rewind_ctrl_->lookup_by_raw_byte(chosen_raw_offset, target_gen, target_kv, mapped_tok, aligned_raw_bytes)) {
        if (mapped_tok >= 0) banned = mapped_tok;
    } else if (rewind_ctrl_->lookup_kv_pos(target_gen, target_kv, nullptr)) {
        // Reconciled exact recorded KV position from the engine.
    }

    std::ostringstream hint;
    if (stay_in_fence) {
        const std::string norm_l = CodeVerifier::normalize_language(fence_lang_);
        const char* cmt = (norm_l == "python") ? "# " : "// ";
        hint << cmt << "Fix compiler error: " << format_actionable_diagnostic(diag.summary) << ":\n";
    } else if (pre_fence_rewind) {
        hint << "[Compiler verification error against real workspace header (attempt "
             << (rewinds_requested_ + 1) << "): "
             << format_actionable_diagnostic(diag.summary)
             << ". Override any misspelled symbol from the prompt or earlier thoughts, "
                "apply this exact fix, and output ONLY the corrected fenced code block:]\n";
    } else if (is_tool_call) {
        hint << "[Compiler error in workspace header check: "
             << format_actionable_diagnostic(diag.summary)
             << ". Replace the invalid identifier in `content` and emit ONLY `<tool_call>...</tool_call>`:]\n";
    } else {
        hint << "\n[Fix compiler error: " << format_actionable_diagnostic(diag.summary) << "]\n";
    }

    std::string hint_str = hint.str();
    if (stay_in_fence && !hint_str.empty() && chosen_raw_offset > aligned_raw_bytes) {
        const size_t delta = chosen_raw_offset - aligned_raw_bytes;
        const std::string committed_full =
            fence_open_header_ + fence_code_.substr(0, std::min(chosen_code_offset, fence_code_.size()));
        if (delta <= committed_full.size()) {
            hint_str = committed_full.substr(committed_full.size() - delta) + hint_str;
        }
    }

    const bool has_hint = !hint_str.empty();
    InTurnRewindCommand cmd;
    cmd.target_gen_idx = target_gen;
    cmd.target_kv_pos = target_kv;
    cmd.diagnostic_hint = std::move(hint_str);
    cmd.banned_first_token = has_hint ? -1 : banned;

    if (!rewind_ctrl_->request_rewind(std::move(cmd))) {
        return false;
    }
    raw_byte_cursor_ = aligned_raw_bytes;
    skip_reemitted_bytes_ = (!has_hint && chosen_raw_offset > aligned_raw_bytes)
                                ? (chosen_raw_offset - aligned_raw_bytes)
                                : 0;
    ++rewinds_requested_;
    if (stay_in_fence) {
        // Stay inside the already-open fence so real LLMs continue emitting code lines cleanly.
        if (chosen_code_offset < fence_committed_offset_) {
            chosen_code_offset = fence_committed_offset_;
        }
        fence_code_.resize(std::min(fence_code_.size(), chosen_code_offset));
        while (fence_ckpts_.size() > 1 && fence_ckpts_.back().code_byte_offset > chosen_code_offset) {
            fence_ckpts_.pop_back();
        }
        awaiting_ckpt_first_tok_ = true;
        scan_buf_.clear();
        in_tool_hold_ = false;
        tool_hold_kind_ = 0;
        tool_buf_.clear();
    } else {
        reset_after_rewind();
    }
    return true;
}

bool IncrementalCodeStreamVerifier::verify_tool_call_span(const std::string& span,
                                                          size_t start_gen_idx,
                                                          size_t start_kv_pos,
                                                          size_t start_raw_offset) {
    std::string_view payload(span);
    constexpr std::string_view kOpenTc = "<tool_call>";
    constexpr std::string_view kCloseTc = "</tool_call>";
    if (payload.compare(0, kOpenTc.size(), kOpenTc) == 0) {
        payload.remove_prefix(kOpenTc.size());
        const size_t close_pos = payload.rfind(kCloseTc);
        if (close_pos != std::string_view::npos) {
            payload = payload.substr(0, close_pos);
        }
    }
    std::vector<ParsedToolCallItem> items;
    if (!parse_tool_calls_payload(payload, items) || items.empty()) {
        return true;
    }
    for (const auto& item : items) {
        const bool is_write = (item.name == "write_file");
        const bool is_edit = (item.name == "edit_file" || item.name == "replace_in_file" ||
                              item.name == "str_replace" || item.name == "str_replace_editor");
        if (!is_write && !is_edit) continue;
        JsonValue args_v;
        try {
            args_v = JsonValue::parse(item.arguments_json.empty() ? std::string("{}") : item.arguments_json);
        } catch (...) {
            continue;
        }
        if (!args_v.is_object()) continue;
        const auto& args = args_v.as_object();
        std::string fpath;
        if (!extract_json_string_value(args, {"path", "file_path", "filepath"}, fpath)) continue;
        const std::string lang = CodeVerifier::language_from_path(fpath);
        if (!CodeVerifier::is_supported_language(lang) && opts_.custom_verifier_argv.empty()) continue;

        std::string candidate;
        if (is_write) {
            if (!extract_json_string_value(args, {"content", "text", "file_text"}, candidate)) continue;
        } else {
            if (opts_.workdir.empty()) continue;
            std::string old_s, new_s, existing, err;
            if (!extract_json_string_value(args, {"old_text", "old_string", "old_str", "target"}, old_s)) continue;
            if (!extract_json_string_value(args, {"new_text", "new_string", "new_str", "replacement"}, new_s)) continue;
            if (!read_workspace_text_file_exact(opts_.workdir, fpath, existing, nullptr, err)) continue;
            const size_t pos = existing.find(old_s);
            if (pos == std::string::npos) continue;
            candidate = existing;
            candidate.replace(pos, old_s.size(), new_s);
        }

        saw_code_region_ = true;
        CodeDiagnostic diag = verifier_.verify(lang.empty() ? fpath : lang, candidate, 0);
        if (!diag.ok) {
            if (trigger_rewind(diag, {}, start_gen_idx, start_kv_pos, start_raw_offset, tool_first_tok_, /*is_tool_call=*/true)) {
                return false; // rewind requested; discard broken tool call bytes
            }
        } else {
            last_check_failed_ = false;
        }
    }
    return true;
}

bool IncrementalCodeStreamVerifier::on_token(uint32_t tok_id, std::string_view piece) {
    if (piece.empty()) return true;
    if (skip_reemitted_bytes_ > 0) {
        const size_t drop = std::min(skip_reemitted_bytes_, piece.size());
        skip_reemitted_bytes_ -= drop;
        raw_byte_cursor_ += drop;
        piece.remove_prefix(drop);
        if (piece.empty()) return true;
    }
    raw_byte_cursor_ += piece.size();
    const size_t piece_end_raw = raw_byte_cursor_;
    const size_t cur_gen = gen_idx_++;
    size_t cur_kv = 0;
    if (rewind_ctrl_) {
        (void)rewind_ctrl_->lookup_kv_pos(cur_gen, cur_kv, nullptr);
    }

    // Track <think>...</think> immunity unless explicitly opted in.
    if (!opts_.verify_in_think && !in_fence_ && !in_tool_hold_) {
        scan_buf_.append(piece);
        if (in_think_) {
            const ThinkTagMatch cm = find_earliest_think_close(scan_buf_);
            if (cm.pos != std::string::npos) {
                in_think_ = false;
                const std::string after_close = scan_buf_.substr(cm.pos + cm.len);
                scan_buf_.clear();
                const size_t pre_len =
                    (piece.size() >= after_close.size()) ? (piece.size() - after_close.size()) : piece.size();
                if (pre_len > 0 && downstream_) {
                    if (!downstream_(tok_id, piece.substr(0, pre_len))) return false;
                }
                if (after_close.empty()) return true;
                scan_buf_ = after_close;
            } else {
                if (downstream_ && !downstream_(tok_id, piece)) return false;
                if (scan_buf_.size() > 256) scan_buf_.erase(0, scan_buf_.size() - 64);
                return true;
            }
        } else {
            const ThinkTagMatch om = find_earliest_think_open(scan_buf_);
            if (om.pos != std::string::npos) {
                in_think_ = true;
                if (downstream_ && !downstream_(tok_id, scan_buf_)) return false;
                scan_buf_.clear();
                return true;
            }
        }
    } else if (!in_fence_ && !in_tool_hold_) {
        scan_buf_.append(piece);
    }

    // 1. Inside an active fenced code block: hold uncommitted bytes and check at block boundaries.
    if (in_fence_) {
        if (awaiting_ckpt_first_tok_) {
            if (!fence_ckpts_.empty()) {
                fence_ckpts_.back().first_token_after_ckpt = static_cast<int32_t>(tok_id);
            }
            awaiting_ckpt_first_tok_ = false;
        }
        fence_code_.append(piece);

        // If the model repeated an opening fence header (e.g. ```cpp\n) after an in-fence rewind,
        // strip the duplicate header so output stays a single well-formed fenced code block.
        if (rewinds_requested_ > 0 && fence_code_.size() >= fence_committed_offset_ + 3 &&
            fence_code_.compare(fence_committed_offset_, 3, "```") == 0) {
            const size_t nl0 = fence_code_.find('\n', fence_committed_offset_);
            if (nl0 != std::string::npos) {
                const std::string dup_lang = trim_copy(
                    fence_code_.substr(fence_committed_offset_ + 3, nl0 - (fence_committed_offset_ + 3)));
                if (!dup_lang.empty()) {
                    fence_code_.erase(fence_committed_offset_, nl0 + 1 - fence_committed_offset_);
                }
            } else if (fence_code_.size() - fence_committed_offset_ < 24) {
                // Wait for the rest of the potential duplicate header line before deciding.
                return true;
            }
        }

        // Scan every newly completed line in forward order (up to any closing fence) so multi-line chunks
        // flushed from stop-sequence holdback buffers record every valid function/statement checkpoint
        // before hitting a later broken line.
        size_t close_pos = fence_code_.find("\n```");
        bool starts_close = (fence_code_.rfind("```", 0) == 0);
        const size_t scan_limit =
            starts_close ? 0 : ((close_pos != std::string::npos) ? (close_pos + 1) : fence_code_.size());

        size_t search_from = fence_committed_offset_;
        while (search_from < scan_limit) {
            const size_t nl_pos = fence_code_.find('\n', search_from);
            if (nl_pos == std::string::npos || nl_pos >= scan_limit) break;
            size_t line_end = nl_pos + 1;
            while (line_end < scan_limit && fence_code_[line_end] == '\n') {
                ++line_end;
            }
            search_from = line_end;

            int synth_line = 0;
            bool safe_boundary = false;
            const std::string prefix_nl = fence_code_.substr(0, line_end);
            const std::string check_src =
                build_prefix_check_source(fence_lang_, prefix_nl, synth_line, safe_boundary);
            if (!safe_boundary) continue;

            CodeDiagnostic diag = verifier_.verify(fence_lang_, check_src, synth_line);
            if (!diag.ok) {
                if (trigger_rewind(diag, fence_ckpts_, fence_start_gen_idx_, fence_start_kv_pos_,
                                   fence_start_raw_offset_,
                                   fence_ckpts_.empty() ? -1 : fence_ckpts_.front().first_token_after_ckpt)) {
                    return true;
                }
            } else {
                last_check_failed_ = false;
                const size_t tail_bytes = fence_code_.size() - line_end;
                flush_region_prefix(line_end);
                CodeCheckpoint ck;
                ck.gen_idx = cur_gen + 1;
                ck.kv_pos = cur_kv + 1;
                ck.code_byte_offset = line_end;
                ck.raw_byte_offset = (piece_end_raw >= tail_bytes) ? (piece_end_raw - tail_bytes) : 0;
                ck.line_number = count_newlines_up_to(fence_code_, line_end);
                fence_ckpts_.push_back(ck);
                awaiting_ckpt_first_tok_ = true;
            }
        }

        // Check for closing fence ```
        close_pos = fence_code_.find("\n```");
        starts_close = (fence_code_.rfind("```", 0) == 0);
        if (close_pos != std::string::npos || starts_close) {
            const size_t body_end = starts_close ? 0 : (close_pos + 1);
            const std::string body = fence_code_.substr(0, body_end);
            const std::string tail = fence_code_.substr(body_end);
            if (body_end > fence_committed_offset_ || checks_run() == 0 || last_check_failed_) {
                CodeDiagnostic diag = verifier_.verify(fence_lang_, body, 0);
                if (!diag.ok) {
                    if (trigger_rewind(diag, fence_ckpts_, fence_start_gen_idx_, fence_start_kv_pos_,
                                       fence_start_raw_offset_,
                                       fence_ckpts_.empty() ? -1 : fence_ckpts_.front().first_token_after_ckpt)) {
                        return true; // rewind triggered; do not send broken code to SSE
                    }
                } else {
                    last_check_failed_ = false;
                }
            }
            flush_region_prefix(body_end);
            if (downstream_ && !tail.empty()) {
                if (!downstream_(tok_id, tail)) return false;
            }
            in_fence_ = false;
            fence_lang_.clear();
            fence_open_header_.clear();
            fence_code_.clear();
            fence_committed_offset_ = 0;
            fence_header_emitted_ = false;
            fence_ckpts_.clear();
            scan_buf_.clear();
            return true;
        }
        return true;
    }

    // 2. Inside a held tool-call region: verify on close tag.
    if (in_tool_hold_) {
        tool_buf_.append(piece);
        bool closed = false;
        if (tool_hold_kind_ == 1 && tool_buf_.find("</tool_call>") != std::string::npos) closed = true;
        else if (tool_hold_kind_ == 2 && tool_buf_.find("</function>") != std::string::npos) closed = true;
        else if (tool_hold_kind_ == 3 && tool_buf_.find("invoke>") != std::string::npos &&
                 tool_buf_.find("</") != std::string::npos) closed = true;
        else if (tool_hold_kind_ == 4) {
            const size_t ap = tool_buf_.find("[ARGS]");
            if (ap != std::string::npos) {
                const size_t br = tool_buf_.find('{', ap + 6);
                if (br != std::string::npos) {
                    int d = 0;
                    bool is = false, es = false;
                    for (size_t i = br; i < tool_buf_.size(); ++i) {
                        const char c = tool_buf_[i];
                        if (is) {
                            if (es) es = false;
                            else if (c == '\\') es = true;
                            else if (c == '"') is = false;
                        } else if (c == '"') is = true;
                        else if (c == '{') ++d;
                        else if (c == '}' && --d == 0) {
                            closed = true;
                            break;
                        }
                    }
                }
            }
        }
        if (closed) {
            const std::string span = std::move(tool_buf_);
            tool_buf_.clear();
            in_tool_hold_ = false;
            tool_hold_kind_ = 0;
            if (!verify_tool_call_span(span, tool_start_gen_idx_, tool_start_kv_pos_, tool_start_raw_offset_)) {
                return true; // rewind triggered; do not emit broken tool call
            }
            if (downstream_ && !downstream_(tok_id, span)) return false;
            scan_buf_.clear();
        }
        return true;
    }

    // 3. Outside active region: detect start of fenced code block or mutation tool call.
    const size_t fence_pos = scan_buf_.find("```");
    if (fence_pos != std::string::npos) {
        const size_t nl = scan_buf_.find('\n', fence_pos + 3);
        if (nl == std::string::npos) {
            // Hold briefly until the fence header line completes (e.g. ```cpp\n).
            if (fence_pos > 0 && downstream_) {
                if (!downstream_(tok_id, std::string_view(scan_buf_.data(), fence_pos))) return false;
                scan_buf_.erase(0, fence_pos);
            }
            return true;
        }
        const std::string lang = trim_copy(scan_buf_.substr(fence_pos + 3, nl - fence_pos - 3));
        if (CodeVerifier::is_supported_language(lang) || !opts_.custom_verifier_argv.empty()) {
            if (fence_pos > 0 && downstream_) {
                if (!downstream_(tok_id, std::string_view(scan_buf_.data(), fence_pos))) return false;
            }
            in_fence_ = true;
            saw_code_region_ = true;
            fence_lang_ = lang.empty() ? opts_.language : lang;
            fence_open_header_ = scan_buf_.substr(fence_pos, nl - fence_pos + 1);
            fence_code_ = scan_buf_.substr(nl + 1);
            fence_start_gen_idx_ = cur_gen + 1;
            fence_start_kv_pos_ = cur_kv + 1;
            fence_start_raw_offset_ = piece_end_raw - fence_code_.size();
            fence_committed_offset_ = 0;
            fence_header_emitted_ = false;
            fence_ckpts_.clear();
            CodeCheckpoint init_ck;
            init_ck.gen_idx = fence_start_gen_idx_;
            init_ck.kv_pos = fence_start_kv_pos_;
            init_ck.code_byte_offset = 0;
            init_ck.raw_byte_offset = fence_start_raw_offset_;
            init_ck.line_number = 1;
            fence_ckpts_.push_back(init_ck);
            awaiting_ckpt_first_tok_ = true;
            scan_buf_.clear();
            return true;
        }
    }

    // Detect start of tool call tags that may hold write_file/edit_file.
    struct TcTag { const char* pat; int kind; };
    static const TcTag kTags[] = {
        {"<tool_call>", 1},
        {"<function=", 2},
        {"<｜DSML｜", 3},
        {"[TOOL_CALLS]", 4},
    };
    for (const auto& tg : kTags) {
        const size_t tp = scan_buf_.find(tg.pat);
        if (tp != std::string::npos) {
            if (tp > 0 && downstream_) {
                if (!downstream_(tok_id, std::string_view(scan_buf_.data(), tp))) return false;
            }
            in_tool_hold_ = true;
            tool_hold_kind_ = tg.kind;
            tool_buf_ = scan_buf_.substr(tp);
            tool_start_gen_idx_ = cur_gen;
            tool_start_kv_pos_ = cur_kv;
            tool_start_raw_offset_ = piece_end_raw - tool_buf_.size();
            tool_first_tok_ = static_cast<int32_t>(tok_id);
            scan_buf_.clear();
            return true;
        }
    }

    // Hold short tail only if it could be a partial fence/tool opener; otherwise emit with 0-byte lag.
    size_t hold = 0;
    const char* partials[] = {"```", "<tool_call>", "<function=", "<｜DSML｜", "[TOOL_CALLS]"};
    for (const char* p : partials) {
        const size_t plen = std::strlen(p);
        const size_t max_k = std::min(plen - 1, scan_buf_.size());
        for (size_t k = max_k; k > 0; --k) {
            if (scan_buf_.compare(scan_buf_.size() - k, k, p, k) == 0) {
                hold = std::max(hold, k);
                break;
            }
        }
    }
    if (scan_buf_.size() > hold) {
        const size_t emit_len = scan_buf_.size() - hold;
        if (downstream_ && !downstream_(tok_id, std::string_view(scan_buf_.data(), emit_len))) {
            return false;
        }
        scan_buf_.erase(0, emit_len);
    }
    return true;
}

bool IncrementalCodeStreamVerifier::finish() {
    if (in_fence_) {
        if (!fence_code_.empty()) {
            CodeDiagnostic diag = verifier_.verify(fence_lang_, fence_code_, 0);
            if (!diag.ok && trigger_rewind(diag, fence_ckpts_, fence_start_gen_idx_, fence_start_kv_pos_,
                                           fence_start_raw_offset_,
                                           fence_ckpts_.empty() ? -1 : fence_ckpts_.front().first_token_after_ckpt)) {
                return false;
            }
            if (diag.ok) {
                last_check_failed_ = false;
            }
        }
        flush_region_prefix(fence_code_.size());
        in_fence_ = false;
        fence_code_.clear();
        fence_open_header_.clear();
    }
    if (in_tool_hold_) {
        const std::string span = std::move(tool_buf_);
        tool_buf_.clear();
        in_tool_hold_ = false;
        if (!verify_tool_call_span(span, tool_start_gen_idx_, tool_start_kv_pos_, tool_start_raw_offset_)) {
            return false;
        }
        if (downstream_ && !span.empty()) downstream_(0u, span);
    }
    if (!scan_buf_.empty()) {
        if (downstream_) downstream_(0u, scan_buf_);
        scan_buf_.clear();
    }
    return true;
}

} // namespace phollama
