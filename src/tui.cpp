#include "phollama/tui.hpp"
#include "phollama/disk_cache_guard.hpp"
#include "phollama/engine.hpp"
#include "phollama/json.hpp"
#include "phollama/server.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <sstream>
#include "socket_io.hpp"
#include "console_io.hpp"

namespace phollama {
namespace {

constexpr uint32_t kColText = tui_rgb(228, 234, 242);
constexpr uint32_t kColMuted = tui_rgb(122, 134, 154);
constexpr uint32_t kColBorder = tui_rgb(66, 82, 106);
constexpr uint32_t kColCyan = tui_rgb(76, 201, 240);
constexpr uint32_t kColGreen = tui_rgb(80, 216, 144);
constexpr uint32_t kColAmber = tui_rgb(245, 184, 65);
constexpr uint32_t kColRed = tui_rgb(244, 96, 108);
constexpr uint32_t kColHeaderBg = tui_rgb(22, 32, 46);
constexpr uint32_t kColTabActiveBg = tui_rgb(44, 78, 112);
constexpr uint32_t kColSelBg = tui_rgb(36, 52, 74);

#ifndef _WIN32
std::atomic<bool> g_tui_winch{false};

void handle_winch(int) {
    g_tui_winch.store(true, std::memory_order_relaxed);
}

#endif

int64_t steady_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

uint32_t decode_utf8(std::string_view sv, size_t& idx) noexcept {
    if (idx >= sv.size()) return 0;
    unsigned char b0 = static_cast<unsigned char>(sv[idx]);
    if (b0 < 0x80) {
        ++idx;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && idx + 1 < sv.size()) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(sv[idx + 1]) & 0x3Fu);
        idx += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && idx + 2 < sv.size()) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) |
                      ((static_cast<unsigned char>(sv[idx + 1]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(sv[idx + 2]) & 0x3Fu);
        idx += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && idx + 3 < sv.size()) {
        uint32_t cp = ((b0 & 0x07u) << 18) |
                      ((static_cast<unsigned char>(sv[idx + 1]) & 0x3Fu) << 12) |
                      ((static_cast<unsigned char>(sv[idx + 2]) & 0x3Fu) << 6) |
                      (static_cast<unsigned char>(sv[idx + 3]) & 0x3Fu);
        idx += 4;
        return cp;
    }
    ++idx;
    return 0xFFFDu;
}

void append_sgr(std::string& out, uint32_t fg, uint32_t bg, uint8_t attr) {
    out += "\x1b[0";
    if (attr & kTuiAttrBold) out += ";1";
    if (attr & kTuiAttrDim) out += ";2";
    if (attr & kTuiAttrReverse) out += ";7";
    if (fg & 0x01000000u) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), ";38;2;%u;%u;%u",
                      (fg >> 16) & 0xFFu, (fg >> 8) & 0xFFu, fg & 0xFFu);
        out += buf;
    }
    if (bg & 0x01000000u) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), ";48;2;%u;%u;%u",
                      (bg >> 16) & 0xFFu, (bg >> 8) & 0xFFu, bg & 0xFFu);
        out += buf;
    }
    out += "m";
}

std::string fmt_duration_hms(double sec_d) {
    if (sec_d < 0.0) sec_d = 0.0;
    uint64_t total = static_cast<uint64_t>(sec_d);
    uint64_t h = total / 3600ULL;
    uint64_t m = (total % 3600ULL) / 60ULL;
    uint64_t s = total % 60ULL;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu",
                  static_cast<unsigned long long>(h),
                  static_cast<unsigned long long>(m),
                  static_cast<unsigned long long>(s));
    return std::string(buf);
}

std::string fmt_epoch_hms(int64_t epoch_ms) {
    if (epoch_ms <= 0) return "--:--:--";
    std::time_t tt = static_cast<std::time_t>(epoch_ms / 1000);
    std::tm tm_now{};
#ifdef _WIN32
    localtime_s(&tm_now, &tt);
#else
    localtime_r(&tt, &tm_now);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
    return std::string(buf);
}

std::string fmt_ms_short(double ms) {
    char buf[32];
    if (ms >= 10000.0) {
        std::snprintf(buf, sizeof(buf), "%.1fs", ms / 1000.0);
    } else if (ms >= 1000.0) {
        std::snprintf(buf, sizeof(buf), "%.2fs", ms / 1000.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%.0fms", ms);
    }
    return std::string(buf);
}

std::string fmt_prefill_ms(double ms) {
    char buf[32];
    if (!(ms > 0.0)) {
        return "0 ms";
    }
    if (ms >= 1000.0) {
        std::snprintf(buf, sizeof(buf), "%.2f s", ms / 1000.0);
    } else {
        long rounded = std::lround(ms);
        if (rounded < 1) rounded = 1;
        if (rounded > 999) rounded = 999;
        std::snprintf(buf, sizeof(buf), "%ld ms", rounded);
    }
    return std::string(buf);
}

std::string fmt_tps(double tps) {
    char buf[32];
    if (tps >= 100.0) {
        std::snprintf(buf, sizeof(buf), "%.0f", tps);
    } else if (tps >= 10.0) {
        std::snprintf(buf, sizeof(buf), "%.1f", tps);
    } else {
        std::snprintf(buf, sizeof(buf), "%.2f", tps);
    }
    return std::string(buf);
}

std::string truncate_middle(std::string_view s, size_t max_chars) {
    if (s.size() <= max_chars || max_chars < 6) return std::string(s.substr(0, max_chars));
    size_t left = (max_chars - 3) / 2;
    size_t right = max_chars - 3 - left;
    return std::string(s.substr(0, left)) + "..." + std::string(s.substr(s.size() - right));
}

std::string pad_right_cols(std::string_view s, size_t target_w) {
    std::string out(s);
    size_t w = utf8_display_width(out);
    if (w < target_w) {
        out.append(target_w - w, ' ');
    }
    return out;
}

class ScopedTerminalMode {
public:
    ScopedTerminalMode() {
        if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) return;
#ifdef _WIN32
        if (!console_.enable()) return;
#else
        if (::tcgetattr(STDIN_FILENO, &orig_) != 0) return;

        termios raw = orig_;
        raw.c_lflag &= ~static_cast<tcflag_t>(ICANON | ECHO | ISIG);
        raw.c_iflag &= ~static_cast<tcflag_t>(IXON | ICRNL);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (::tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) return;

        struct sigaction sa{};
        sa.sa_handler = handle_winch;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        winch_saved_ = (::sigaction(SIGWINCH, &sa, &prev_winch_) == 0);
#endif
        active_ = true;
        const char* enter_seq = "\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h";
        (void)::write(STDOUT_FILENO, enter_seq, std::strlen(enter_seq));
    }

    ~ScopedTerminalMode() {
        if (!active_) return;
        const char* exit_seq = "\x1b[0m\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l";
        (void)::write(STDOUT_FILENO, exit_seq, std::strlen(exit_seq));
#ifndef _WIN32
        ::tcsetattr(STDIN_FILENO, TCSAFLUSH, &orig_);
        if (winch_saved_) {
            ::sigaction(SIGWINCH, &prev_winch_, nullptr);
        }
#endif
        active_ = false;
    }

    bool active() const noexcept { return active_; }

    ScopedTerminalMode(const ScopedTerminalMode&) = delete;
    ScopedTerminalMode& operator=(const ScopedTerminalMode&) = delete;

private:
#ifdef _WIN32
    WindowsConsole console_;
#else
    termios orig_{};
    struct sigaction prev_winch_{};
    bool winch_saved_ = false;
#endif
    bool active_ = false;
};

void query_terminal_size(int& cols, int& rows) {
#ifdef _WIN32
    console_size(cols, rows);
#else
    struct winsize ws{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0) {
        cols = static_cast<int>(ws.ws_col);
        rows = static_cast<int>(ws.ws_row);
    } else {
        cols = 100;
        rows = 30;
    }
#endif

}

bool terminal_resized(int& cols, int& rows) {
#ifndef _WIN32
    if (!g_tui_winch.exchange(false, std::memory_order_relaxed)) return false;
#endif
    int old_cols = cols, old_rows = rows;
    query_terminal_size(cols, rows);
    return old_cols != cols || old_rows != rows;
}

enum class KeyAction {
    None,
    Quit,
    Tab1,
    Tab2,
    Tab3,
    TabNext,
    TabPrev,
    ClearCache,
    CancelActive,
    TogglePause,
    Up,
    Down,
    PageUp,
    PageDown,
};

KeyAction parse_key_sequence(std::string& buf, int rows = 0) {
    if (buf.empty()) return KeyAction::None;
    unsigned char c = static_cast<unsigned char>(buf[0]);
    if (c == 3 || c == 'q' || c == 'Q') { // Ctrl+C or q
        buf.erase(0, 1);
        return KeyAction::Quit;
    }
    if (c == '1') { buf.erase(0, 1); return KeyAction::Tab1; }
    if (c == '2') { buf.erase(0, 1); return KeyAction::Tab2; }
    if (c == '3') { buf.erase(0, 1); return KeyAction::Tab3; }
    if (c == '\t') { buf.erase(0, 1); return KeyAction::TabNext; }
    if (c == 'h' || c == 'H') { buf.erase(0, 1); return KeyAction::TabPrev; }
    if (c == 'l' || c == 'L') { buf.erase(0, 1); return KeyAction::TabNext; }
    if (c == 'c' || c == 'C') { buf.erase(0, 1); return KeyAction::ClearCache; }
    if (c == 'x' || c == 'X') { buf.erase(0, 1); return KeyAction::CancelActive; }
    if (c == 'p' || c == 'P') { buf.erase(0, 1); return KeyAction::TogglePause; }
    if (c == 'k' || c == 'K') { buf.erase(0, 1); return KeyAction::Up; }
    if (c == 'j' || c == 'J') { buf.erase(0, 1); return KeyAction::Down; }

    if (c == '\x1b') {
        if (buf.size() == 1) return KeyAction::None; // wait briefly or single ESC
        if (buf[1] == 'O') {
            if (buf.size() < 3) return KeyAction::None;
            char code = buf[2];
            buf.erase(0, 3);
            if (code == 'A') return KeyAction::Up;
            if (code == 'B') return KeyAction::Down;
            if (code == 'C') return KeyAction::TabNext;
            if (code == 'D') return KeyAction::TabPrev;
            return KeyAction::None;
        }
        if (buf[1] == '[') {
            // SGR mouse: \x1b[<btn;x;yM
            if (buf.size() >= 3 && buf[2] == '<') {
                size_t end = buf.find_first_of("Mm", 3);
                if (end == std::string::npos) {
                    if (buf.size() > 32) buf.clear();
                    return KeyAction::None;
                }
                char term_ch = buf[end];
                std::string body = buf.substr(3, end - 3);
                buf.erase(0, end + 1);
                int btn = 0, mx = 0, my = 0;
                int parsed = std::sscanf(body.c_str(), "%d;%d;%d", &btn, &mx, &my);
                if (parsed >= 1) {
                    if (btn == 64) return KeyAction::Up;
                    if (btn == 65) return KeyAction::Down;
                    if (parsed == 3 && btn == 0 && term_ch == 'M' && rows > 0 && my == rows) {
                        if (mx >= 2 && mx <= 12) return KeyAction::Tab1;
                        if (mx >= 14 && mx <= 24) return KeyAction::Tab2;
                        if (mx >= 26 && mx <= 40) return KeyAction::Tab3;
                    }
                }
                return KeyAction::None;
            }
            if (buf.size() >= 3) {
                char code = buf[2];
                if (code == 'A') { buf.erase(0, 3); return KeyAction::Up; }
                if (code == 'B') { buf.erase(0, 3); return KeyAction::Down; }
                if (code == 'C') { buf.erase(0, 3); return KeyAction::TabNext; }
                if (code == 'D') { buf.erase(0, 3); return KeyAction::TabPrev; }
                if (code == 'Z') { buf.erase(0, 3); return KeyAction::TabPrev; }
                if (code == '5' && buf.size() >= 4 && buf[3] == '~') { buf.erase(0, 4); return KeyAction::PageUp; }
                if (code == '6' && buf.size() >= 4 && buf[3] == '~') { buf.erase(0, 4); return KeyAction::PageDown; }
                if (std::isdigit(static_cast<unsigned char>(code))) {
                    size_t end = 2;
                    while (end < buf.size() && (std::isdigit(static_cast<unsigned char>(buf[end])) || buf[end] == ';')) {
                        ++end;
                    }
                    if (end < buf.size()) {
                        buf.erase(0, end + 1);
                        return KeyAction::None;
                    }
                    return KeyAction::None;
                }
                buf.erase(0, 3);
                return KeyAction::None;
            }
            return KeyAction::None;
        }
        buf.erase(0, 1);
        return KeyAction::None;
    }

    buf.erase(0, 1);
    return KeyAction::None;
}

void apply_nav_action(KeyAction act, TuiState& state, const ServerTelemetrySnapshot& snap) {
    switch (act) {
        case KeyAction::Tab1: state.active_tab = TuiTab::Overview; break;
        case KeyAction::Tab2: state.active_tab = TuiTab::Requests; break;
        case KeyAction::Tab3: state.active_tab = TuiTab::ModelsCache; break;
        case KeyAction::TabNext:
            state.active_tab = static_cast<TuiTab>((static_cast<int>(state.active_tab) + 1) % 3);
            break;
        case KeyAction::TabPrev:
            state.active_tab = static_cast<TuiTab>((static_cast<int>(state.active_tab) + 2) % 3);
            break;
        case KeyAction::TogglePause:
            state.paused = !state.paused;
            state.toast_message = state.paused ? "Display paused" : "Display resumed";
            state.toast_expires_ms = steady_now_ms() + 2000;
            break;
        case KeyAction::Up:
            if (state.active_tab == TuiTab::Requests) {
                if (state.selected_request_idx > 0) --state.selected_request_idx;
            } else if (state.active_tab == TuiTab::Overview) {
                if (state.log_scroll_offset + 1 < snap.recent_logs.size()) ++state.log_scroll_offset;
            }
            break;
        case KeyAction::Down:
            if (state.active_tab == TuiTab::Requests) {
                if (state.selected_request_idx + 1 < snap.recent_requests.size()) ++state.selected_request_idx;
            } else if (state.active_tab == TuiTab::Overview) {
                if (state.log_scroll_offset > 0) --state.log_scroll_offset;
            }
            break;
        case KeyAction::PageUp:
            if (state.active_tab == TuiTab::Requests) {
                state.selected_request_idx = (state.selected_request_idx > 5) ? (state.selected_request_idx - 5) : 0;
            } else if (state.active_tab == TuiTab::Overview) {
                state.log_scroll_offset = std::min(snap.recent_logs.size(), state.log_scroll_offset + 5);
            }
            break;
        case KeyAction::PageDown:
            if (state.active_tab == TuiTab::Requests && !snap.recent_requests.empty()) {
                state.selected_request_idx = std::min(snap.recent_requests.size() - 1, state.selected_request_idx + 5);
            } else if (state.active_tab == TuiTab::Overview) {
                state.log_scroll_offset = (state.log_scroll_offset > 5) ? (state.log_scroll_offset - 5) : 0;
            }
            break;
        default: break;
    }
}

bool write_stdout_all(std::string_view s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::write(STDOUT_FILENO, s.data() + sent, s.size() - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool http_client_request(const RemoteTuiConfig& cfg,
                         std::string_view method,
                         std::string_view path,
                         int& status_out,
                         std::string& body_out,
                         std::string& err_out) {
    status_out = 0;
    body_out.clear();
    err_out.clear();

    init_sockets();
    Socket fd = -1;
    if (!cfg.socket_path.empty()) {
        fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            err_out = "socket(AF_UNIX) failed";
            return false;
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (cfg.socket_path.size() >= sizeof(addr.sun_path)) {
            close_socket(fd);
            err_out = "Unix socket path too long";
            return false;
        }
        std::strncpy(addr.sun_path, cfg.socket_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            err_out = std::string("connect failed: ") + std::strerror(errno);
            close_socket(fd);
            return false;
        }
    } else {
        struct addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        struct addrinfo* res = nullptr;
        std::string port_str = std::to_string(cfg.port);
        int gai = ::getaddrinfo(cfg.host.c_str(), port_str.c_str(), &hints, &res);
        if (gai != 0 || !res) {
            err_out = std::string("resolve failed: ") + gai_strerror(gai);
            return false;
        }
        for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (fd < 0) continue;
            set_timeout(fd, SO_RCVTIMEO, 1);
            set_timeout(fd, SO_SNDTIMEO, 1);
            if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
                break;
            }
            close_socket(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (fd < 0) {
            err_out = "cannot connect to " + cfg.host + ":" + port_str;
            return false;
        }
    }

    set_timeout(fd, SO_RCVTIMEO, 2);

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: " << (cfg.socket_path.empty() ? cfg.host : "localhost") << "\r\n"
        << "Connection: close\r\n";
    if (!cfg.api_key.empty()) {
        req << "Authorization: Bearer " << cfg.api_key << "\r\n";
    }
    if (method == "POST") {
        req << "Content-Length: 0\r\n";
    }
    req << "\r\n";
    std::string req_str = req.str();
    size_t sent = 0;
    while (sent < req_str.size()) {
        ssize_t n = socket_send(fd, req_str.data() + sent, req_str.size() - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            close_socket(fd);
            err_out = "send failed";
            return false;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[8192];
    while (true) {
        ssize_t n = socket_recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > 8ULL * 1024ULL * 1024ULL) break;
    }
    close_socket(fd);

    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        err_out = "invalid HTTP response";
        return false;
    }
    std::string hdr = raw.substr(0, hdr_end);
    body_out = raw.substr(hdr_end + 4);
    size_t sp1 = hdr.find(' ');
    if (sp1 != std::string::npos) {
        status_out = std::atoi(hdr.c_str() + sp1 + 1);
    }
    return status_out > 0;
}

} // namespace

int utf8_char_display_width(uint32_t cp) noexcept {
    if (cp == 0 || cp < 0x20 || (cp >= 0x7F && cp < 0xA0)) return 0;
    // Combining diacritical marks & variation selectors
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0xFE00 && cp <= 0xFE0F) ||
        (cp >= 0x200B && cp <= 0x200F) || (cp >= 0x202A && cp <= 0x202E)) {
        return 0;
    }
    // Box drawing & block elements used by TUI frames/sparklines are 1 cell wide
    if (cp >= 0x2500 && cp <= 0x259F) return 1;
    // East Asian Wide / Fullwidth / CJK / Hangul / Emoji
    if (cp >= 0x1100 &&
        (cp <= 0x115F ||
         cp == 0x2329 || cp == 0x232A ||
         (cp >= 0x2E80 && cp <= 0x303E) ||
         (cp >= 0x3040 && cp <= 0xA4CF) ||
         (cp >= 0xAC00 && cp <= 0xD7A3) ||
         (cp >= 0xF900 && cp <= 0xFAFF) ||
         (cp >= 0xFE10 && cp <= 0xFE6F) ||
         (cp >= 0xFF00 && cp <= 0xFF60) ||
         (cp >= 0xFFE0 && cp <= 0xFFE6) ||
         (cp >= 0x1F300 && cp <= 0x1FAFF) ||
         (cp >= 0x20000 && cp <= 0x3FFFD))) {
        return 2;
    }
    return 1;
}

size_t utf8_display_width(std::string_view text) noexcept {
    size_t idx = 0;
    size_t w = 0;
    while (idx < text.size()) {
        uint32_t cp = decode_utf8(text, idx);
        w += static_cast<size_t>(utf8_char_display_width(cp));
    }
    return w;
}

ScreenBuffer::ScreenBuffer(int cols, int rows) {
    resize(cols, rows);
}

void ScreenBuffer::resize(int cols, int rows) {
    cols_ = std::max(1, cols);
    rows_ = std::max(1, rows);
    cells_.assign(static_cast<size_t>(cols_) * static_cast<size_t>(rows_), Cell{});
}

void ScreenBuffer::clear(uint32_t fg, uint32_t bg) {
    Cell blank;
    blank.ch = " ";
    blank.fg = fg;
    blank.bg = bg;
    blank.attr = 0;
    blank.cont = false;
    std::fill(cells_.begin(), cells_.end(), blank);
}

const ScreenBuffer::Cell& ScreenBuffer::at(int x, int y) const {
    static const Cell kEmpty;
    if (x < 0 || x >= cols_ || y < 0 || y >= rows_) return kEmpty;
    return cells_[static_cast<size_t>(y) * static_cast<size_t>(cols_) + static_cast<size_t>(x)];
}

void ScreenBuffer::clear_wide_partner(int x, int y) {
    if (x < 0 || x >= cols_ || y < 0 || y >= rows_) return;
    size_t idx = static_cast<size_t>(y) * static_cast<size_t>(cols_) + static_cast<size_t>(x);
    if (cells_[idx].cont && x > 0) {
        cells_[idx - 1].ch = " ";
        cells_[idx - 1].cont = false;
    } else if (!cells_[idx].cont && utf8_display_width(cells_[idx].ch) == 2 && x + 1 < cols_) {
        cells_[idx + 1].ch = " ";
        cells_[idx + 1].cont = false;
    }
}

void ScreenBuffer::set_cell(int x, int y, std::string ch, uint32_t fg, uint32_t bg, uint8_t attr, bool cont) {
    if (x < 0 || x >= cols_ || y < 0 || y >= rows_) return;
    clear_wide_partner(x, y);
    size_t idx = static_cast<size_t>(y) * static_cast<size_t>(cols_) + static_cast<size_t>(x);
    cells_[idx].ch = std::move(ch);
    cells_[idx].fg = fg;
    cells_[idx].bg = bg;
    cells_[idx].attr = attr;
    cells_[idx].cont = cont;
}

void ScreenBuffer::fill_rect(int x, int y, int w, int h, const std::string& ch,
                             uint32_t fg, uint32_t bg, uint8_t attr) {
    if (w <= 0 || h <= 0) return;
    int x0 = std::max(0, x);
    int y0 = std::max(0, y);
    int x1 = std::min(cols_, x + w);
    int y1 = std::min(rows_, y + h);
    for (int ry = y0; ry < y1; ++ry) {
        for (int rx = x0; rx < x1; ++rx) {
            set_cell(rx, ry, ch, fg, bg, attr, false);
        }
    }
}

void ScreenBuffer::put_text(int x, int y, int max_w, std::string_view text,
                            uint32_t fg, uint32_t bg, uint8_t attr) {
    if (y < 0 || y >= rows_ || max_w <= 0 || x >= cols_) return;
    int limit_x = std::min(cols_, x + max_w);
    int cx = x;
    size_t idx = 0;
    while (idx < text.size() && cx < limit_x) {
        size_t start = idx;
        uint32_t cp = decode_utf8(text, idx);
        int cw = utf8_char_display_width(cp);
        if (cw == 0) continue;
        if (cw == 2 && cx + 1 >= limit_x) break;
        if (cx + cw <= 0) {
            cx += cw;
            continue;
        }
        std::string glyph(text.substr(start, idx - start));
        if (cw == 2) {
            if (cx >= 0 && cx + 1 < limit_x) {
                set_cell(cx, y, std::move(glyph), fg, bg, attr, false);
                set_cell(cx + 1, y, "", fg, bg, attr, true);
            }
        } else if (cx >= 0) {
            set_cell(cx, y, std::move(glyph), fg, bg, attr, false);
        }
        cx += cw;
    }
}

void ScreenBuffer::draw_box(int x, int y, int w, int h, std::string_view title,
                            uint32_t border_fg, uint32_t title_fg, uint32_t bg) {
    if (w < 2 || h < 2) return;
    fill_rect(x, y, w, h, " ", kColText, bg, 0);

    set_cell(x, y, "┌", border_fg, bg, 0, false);
    set_cell(x + w - 1, y, "┐", border_fg, bg, 0, false);
    set_cell(x, y + h - 1, "└", border_fg, bg, 0, false);
    set_cell(x + w - 1, y + h - 1, "┘", border_fg, bg, 0, false);
    for (int cx = x + 1; cx < x + w - 1; ++cx) {
        set_cell(cx, y, "─", border_fg, bg, 0, false);
        set_cell(cx, y + h - 1, "─", border_fg, bg, 0, false);
    }
    for (int cy = y + 1; cy < y + h - 1; ++cy) {
        set_cell(x, cy, "│", border_fg, bg, 0, false);
        set_cell(x + w - 1, cy, "│", border_fg, bg, 0, false);
    }

    if (!title.empty() && w > 6) {
        std::string hdr = " " + std::string(title) + " ";
        put_text(x + 2, y, w - 4, hdr, title_fg, bg, kTuiAttrBold);
    }
}

void ScreenBuffer::draw_progress_bar(int x, int y, int w, double ratio,
                                     uint32_t fill_fg, uint32_t empty_fg, uint32_t bg) {
    if (w <= 0 || y < 0 || y >= rows_) return;
    double r = std::clamp(ratio, 0.0, 1.0);
    int filled = static_cast<int>(r * static_cast<double>(w) + 0.5);
    for (int i = 0; i < w; ++i) {
        if (x + i < 0 || x + i >= cols_) continue;
        if (i < filled) {
            set_cell(x + i, y, "█", fill_fg, bg, 0, false);
        } else {
            set_cell(x + i, y, "░", empty_fg, bg, 0, false);
        }
    }
}

void ScreenBuffer::draw_sparkline(int x, int y, int w, const std::vector<double>& samples,
                                  uint32_t fg, uint32_t bg) {
    if (w <= 0 || y < 0 || y >= rows_) return;
    static constexpr const char* kBars[8] = {"▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    if (samples.empty()) {
        for (int i = 0; i < w; ++i) {
            set_cell(x + i, y, "▁", kColMuted, bg, kTuiAttrDim, false);
        }
        return;
    }

    size_t take = std::min<size_t>(static_cast<size_t>(w), samples.size());
    size_t start = samples.size() - take;
    double max_val = 1.0;
    for (size_t i = start; i < samples.size(); ++i) {
        if (samples[i] > max_val) max_val = samples[i];
    }
    int pad = w - static_cast<int>(take);
    for (int i = 0; i < pad; ++i) {
        set_cell(x + i, y, "▁", kColMuted, bg, kTuiAttrDim, false);
    }
    for (size_t i = 0; i < take; ++i) {
        double v = std::max(0.0, samples[start + i]);
        int lvl = static_cast<int>((v / max_val) * 7.0 + 0.5);
        lvl = std::clamp(lvl, 0, 7);
        set_cell(x + pad + static_cast<int>(i), y, kBars[lvl], fg, bg, 0, false);
    }
}

std::string ScreenBuffer::full_ansi() const {
    std::string out;
    out.reserve(static_cast<size_t>(cols_) * static_cast<size_t>(rows_) * 4);
    out += "\x1b[?2026h\x1b[2J\x1b[H";
    uint32_t cur_fg = 0xFFFFFFFFu;
    uint32_t cur_bg = 0xFFFFFFFFu;
    uint8_t cur_attr = 0xFFu;
    for (int y = 0; y < rows_; ++y) {
        char pos[32];
        std::snprintf(pos, sizeof(pos), "\x1b[%d;1H", y + 1);
        out += pos;
        for (int x = 0; x < cols_; ++x) {
            const Cell& c = at(x, y);
            if (c.cont) continue;
            if (c.fg != cur_fg || c.bg != cur_bg || c.attr != cur_attr) {
                append_sgr(out, c.fg, c.bg, c.attr);
                cur_fg = c.fg;
                cur_bg = c.bg;
                cur_attr = c.attr;
            }
            out += c.ch.empty() ? " " : c.ch;
        }
    }
    out += "\x1b[0m\x1b[?2026l";
    return out;
}

std::string ScreenBuffer::diff_ansi(const ScreenBuffer& prev) const {
    if (prev.cols() != cols_ || prev.rows() != rows_) {
        return full_ansi();
    }
    std::string out;
    out += "\x1b[?2026h";
    bool any = false;
    int cur_x = -1;
    int cur_y = -1;
    uint32_t cur_fg = 0xFFFFFFFFu;
    uint32_t cur_bg = 0xFFFFFFFFu;
    uint8_t cur_attr = 0xFFu;

    for (int y = 0; y < rows_; ++y) {
        for (int x = 0; x < cols_; ++x) {
            const Cell& c = at(x, y);
            if (c.cont) continue;
            const Cell& p = prev.at(x, y);
            if (c == p) continue;

            any = true;
            if (cur_y != y || cur_x != x) {
                char pos[32];
                std::snprintf(pos, sizeof(pos), "\x1b[%d;%dH", y + 1, x + 1);
                out += pos;
            }
            if (c.fg != cur_fg || c.bg != cur_bg || c.attr != cur_attr) {
                append_sgr(out, c.fg, c.bg, c.attr);
                cur_fg = c.fg;
                cur_bg = c.bg;
                cur_attr = c.attr;
            }
            const std::string& glyph = c.ch.empty() ? std::string(" ") : c.ch;
            out += glyph;
            int w = static_cast<int>(utf8_display_width(glyph));
            cur_x = x + std::max(1, w);
            cur_y = y;
        }
    }

    if (!any) return "";
    out += "\x1b[0m\x1b[?2026l";
    return out;
}

std::string ScreenBuffer::to_plain_text() const {
    std::string out;
    for (int y = 0; y < rows_; ++y) {
        std::string line;
        for (int x = 0; x < cols_; ++x) {
            const Cell& c = at(x, y);
            if (c.cont) continue;
            line += c.ch.empty() ? " " : c.ch;
        }
        while (!line.empty() && line.back() == ' ') line.pop_back();
        out += line;
        if (y + 1 < rows_) out.push_back('\n');
    }
    return out;
}

namespace {

void render_header_and_footer(ScreenBuffer& buf,
                              const ServerTelemetrySnapshot& snap,
                              const TuiState& state) {
    const int W = buf.cols();
    const int H = buf.rows();

    // Header row (y=0)
    buf.fill_rect(0, 0, W, 1, " ", kColText, kColHeaderBg, 0);
    std::string mname = snap.engine.model_name.empty() ? snap.default_model : snap.engine.model_name;
    if (mname.empty()) mname = "(no model)";
    std::string arch_q;
    if (!snap.engine.architecture.empty() || !snap.engine.quantization.empty()) {
        arch_q = " (" + snap.engine.architecture +
                 (snap.engine.quantization.empty() ? "" : "/" + snap.engine.quantization) + ")";
    }
    std::string left_hdr = " Phollama v" + (snap.version.empty() ? std::string("0.3.0") : snap.version) +
                           " │ " + mname + arch_q;
    std::string right_hdr;
    if (!state.connected) {
        right_hdr = (W >= 80) ? ("DISCONNECTED (" + state.connection_error + ") ") : "DISCONNECTED ";
    } else {
        std::string ep = snap.endpoint.empty() ? "local" : snap.endpoint;
        std::string bk = snap.engine.backend.empty() ? "ready" : snap.engine.backend;
        if (W >= 100) {
            right_hdr = ep + " │ UP " + fmt_duration_hms(snap.uptime_sec) + " │ " + bk + " ";
        } else if (W >= 72) {
            right_hdr = ep + " │ UP " + fmt_duration_hms(snap.uptime_sec) + " ";
        } else {
            right_hdr = "UP " + fmt_duration_hms(snap.uptime_sec) + " ";
        }
    }
    int right_w = static_cast<int>(utf8_display_width(right_hdr));
    int left_max = std::max(18, W - right_w - 2);
    buf.put_text(0, 0, left_max, left_hdr, kColCyan, kColHeaderBg, kTuiAttrBold);
    if (W - right_w >= 20) {
        buf.put_text(W - right_w, 0, right_w, right_hdr,
                     state.connected ? kColText : kColRed, kColHeaderBg,
                     state.connected ? 0 : kTuiAttrBold);
    }

    // Footer row (y = H - 1)
    int fy = H - 1;
    buf.fill_rect(0, fy, W, 1, " ", kColText, kColHeaderBg, 0);
    int cx = 1;
    auto put_tab = [&](TuiTab tab, std::string_view label) {
        bool active = (state.active_tab == tab);
        uint32_t fg = active ? kColCyan : kColMuted;
        uint32_t bg = active ? kColTabActiveBg : kColHeaderBg;
        uint8_t attr = active ? kTuiAttrBold : 0;
        int lw = static_cast<int>(utf8_display_width(label));
        if (cx + lw < W) {
            buf.put_text(cx, fy, W - cx, label, fg, bg, attr);
            cx += lw + 1;
        }
    };
    put_tab(TuiTab::Overview, "[1]Overview");
    put_tab(TuiTab::Requests, "[2]Requests");
    put_tab(TuiTab::ModelsCache, "[3]Models&Cache");

    std::string actions = "[←/→]Tab [c]ClearKV [x]Cancel [p]" + std::string(state.paused ? "Resume" : "Pause") + " [q]Quit";
    if (cx + 2 < W) {
        buf.put_text(cx, fy, W - cx, actions, kColMuted, kColHeaderBg, 0);
        cx += static_cast<int>(utf8_display_width(actions)) + 1;
    }

    if (!state.toast_message.empty()) {
        int tw = static_cast<int>(utf8_display_width(state.toast_message)) + 2;
        if (W - tw > cx) {
            buf.put_text(W - tw, fy, tw, " " + state.toast_message + " ", kColAmber, kColHeaderBg, kTuiAttrBold);
        }
    }
}

void render_inference_box(ScreenBuffer& buf, int x, int y, int w, int h,
                          const ServerTelemetrySnapshot& snap) {
    const auto& eng = snap.engine;
    std::ostringstream title;
    title << "Inference & Slots (" << eng.active_slots << "/" << std::max<uint32_t>(1, eng.n_slots) << " active";
    if (eng.pending_requests > 0) title << ", " << eng.pending_requests << " queued";
    title << ")";
    buf.draw_box(x, y, w, h, title.str(), kColBorder, kColCyan);

    int ix = x + 2;
    int iw = std::max(1, w - 4);
    int cy = y + 1;
    if (cy >= y + h - 1) return;

    // Pick primary active slot (if any) for prominent progress bar
    const SlotTelemetry* primary = nullptr;
    for (const auto& s : eng.slots) {
        if (s.phase != SlotPhase::Idle) {
            primary = &s;
            break;
        }
    }

    if (primary) {
        bool is_pf = (primary->phase == SlotPhase::Prefill);
        std::string badge = is_pf ? " PREFILL " : " DECODE  ";
        uint32_t badge_bg = is_pf ? kColAmber : kColGreen;
        buf.put_text(ix, cy, 10, badge, tui_rgb(16, 20, 28), badge_bg, kTuiAttrBold);

        std::ostringstream info;
        if (is_pf) {
            size_t total = std::max<size_t>(1, primary->prompt_tokens);
            double ratio = static_cast<double>(primary->prefill_done_tokens) / static_cast<double>(total);
            int pct = static_cast<int>(std::clamp(ratio, 0.0, 1.0) * 100.0 + 0.5);
            info << pct << "% (" << primary->prefill_done_tokens << "/" << primary->prompt_tokens << " tok"
                 << ", cache " << primary->cached_prompt_tokens
                 << (primary->disk_kv_hit ? " dsk" : (primary->radix_hit ? " rdx" : ""))
                 << ") " << fmt_ms_short(primary->prefill_ms);
            int bar_w = std::clamp(iw / 3, 8, 22);
            int bar_x = ix + 10;
            if (bar_x + bar_w + 4 < x + w - 1) {
                buf.draw_progress_bar(bar_x, cy, bar_w, ratio, kColAmber, kColBorder);
                buf.put_text(bar_x + bar_w + 1, cy, iw - 10 - bar_w - 1, info.str(), kColText);
            } else {
                buf.put_text(ix + 10, cy, iw - 10, info.str(), kColText);
            }
        } else {
            uint32_t max_t = std::max<uint32_t>(1, primary->max_tokens);
            double ratio = static_cast<double>(primary->generated_tokens) / static_cast<double>(max_t);
            info << primary->generated_tokens << "/" << primary->max_tokens << " tok"
                 << " (" << fmt_tps(primary->current_tok_per_sec) << " tok/s)";
            if (primary->thinking_tokens > 0) info << " think:" << primary->thinking_tokens;
            info << " " << fmt_ms_short(primary->decode_ms);
            int bar_w = std::clamp(iw / 3, 8, 22);
            int bar_x = ix + 10;
            if (bar_x + bar_w + 4 < x + w - 1) {
                buf.draw_progress_bar(bar_x, cy, bar_w, ratio, kColGreen, kColBorder);
                buf.put_text(bar_x + bar_w + 1, cy, iw - 10 - bar_w - 1, info.str(), kColText);
            } else {
                buf.put_text(ix + 10, cy, iw - 10, info.str(), kColText);
            }
        }
    } else {
        buf.put_text(ix, cy, 8, " IDLE  ", tui_rgb(20, 26, 34), kColMuted, kTuiAttrBold);
        std::ostringstream idle_msg;
        idle_msg << "Waiting for requests │ total=" << eng.total_requests
                 << " gen=" << eng.total_completion_tokens << " tok";
        buf.put_text(ix + 8, cy, iw - 8, idle_msg.str(), kColMuted);
    }
    ++cy;
    if (cy >= y + h - 1) return;

    // Speed line
    double live_dec = 0.0;
    for (const auto& s : eng.slots) {
        if (s.phase == SlotPhase::Decode && s.current_tok_per_sec > 0.0) live_dec += s.current_tok_per_sec;
    }
    if (live_dec <= 0.0) live_dec = eng.last_decode_tps;
    std::ostringstream sp;
    sp << "Prefill: " << fmt_prefill_ms(eng.last_prefill_ms) << "  │  Decode: "
       << fmt_tps(live_dec) << " tok/s  │  Conn: " << snap.active_http_connections;
    buf.put_text(ix, cy, iw, sp.str(), kColText);
    ++cy;
    if (cy >= y + h - 1) return;

    // Sparkline row
    std::string sp_lbl = "Decode tok/s ";
    buf.put_text(ix, cy, static_cast<int>(sp_lbl.size()), sp_lbl, kColMuted);
    int spark_w = std::max(4, iw - static_cast<int>(sp_lbl.size()));
    buf.draw_sparkline(ix + static_cast<int>(sp_lbl.size()), cy, spark_w, snap.decode_tps_history, kColCyan);
    ++cy;
    if (cy >= y + h - 1) return;

    // Slots header
    if (cy + 1 < y + h - 1) {
        buf.put_text(ix, cy, iw, "SLOT  STATE    PROMPT(CACHE)    GEN     CTX%     SPEED", kColMuted, 0, kTuiAttrBold);
        ++cy;
        for (const auto& s : eng.slots) {
            if (cy >= y + h - 1) break;
            std::string st_str = (s.phase == SlotPhase::Prefill) ? "PREFILL"
                                 : ((s.phase == SlotPhase::Decode) ? "DECODE " : "IDLE   ");
            uint32_t st_col = (s.phase == SlotPhase::Prefill) ? kColAmber
                              : ((s.phase == SlotPhase::Decode) ? kColGreen : kColMuted);
            std::ostringstream pc;
            if (s.phase == SlotPhase::Idle) {
                pc << "-";
            } else {
                pc << s.prompt_tokens << "(" << s.cached_prompt_tokens
                   << (s.disk_kv_hit ? "d" : (s.radix_hit ? "r" : "")) << ")";
            }
            std::string gen_str = (s.phase == SlotPhase::Idle) ? "-" : std::to_string(s.generated_tokens);
            int ctx_pct = (s.n_ctx_slot > 0 && s.phase != SlotPhase::Idle)
                              ? static_cast<int>((s.n_pos * 100ULL) / s.n_ctx_slot)
                              : 0;
            std::string ctx_str = (s.phase == SlotPhase::Idle) ? "-" : (std::to_string(ctx_pct) + "%");
            std::string spd_str = (s.current_tok_per_sec > 0.0)
                                      ? (fmt_tps(s.current_tok_per_sec) + " t/s")
                                      : "-";

            char line[256];
            std::snprintf(line, sizeof(line), " #%-3d %-8s %-16s %-7s %-8s %s",
                          s.seq_id, st_str.c_str(), pc.str().c_str(),
                          gen_str.c_str(), ctx_str.c_str(), spd_str.c_str());
            buf.put_text(ix, cy, iw, line, st_col);
            ++cy;
        }
    }
}

void render_memory_box(ScreenBuffer& buf, int x, int y, int w, int h,
                       const ServerTelemetrySnapshot& snap) {
    buf.draw_box(x, y, w, h, "Memory / KV / MoE / MTP", kColBorder, kColCyan);
    int ix = x + 2;
    int iw = std::max(1, w - 4);
    int cy = y + 1;
    const auto& sys = snap.system;
    const auto& eng = snap.engine;

    auto line_kv = [&](std::string_view label, std::string_view val, uint32_t val_col = kColText) {
        if (cy >= y + h - 1) return;
        std::string l = pad_right_cols(label, 14);
        buf.put_text(ix, cy, 14, l, kColMuted);
        buf.put_text(ix + 14, cy, std::max(1, iw - 14), val, val_col);
        ++cy;
    };

    // Unified Mem + Swapouts
    {
        std::ostringstream oss;
        if (sys.sys_mem_total_bytes > 0) {
            oss << format_bytes_human(sys.sys_mem_used_bytes) << " / "
                << format_bytes_human(sys.sys_mem_total_bytes);
        } else {
            oss << "n/a";
        }
        oss << " │ Swap +" << sys.vm_swapouts_delta;
        uint32_t col = (sys.vm_swapouts_delta > 1000) ? kColRed
                       : ((sys.vm_swapouts_delta > 0) ? kColAmber : kColGreen);
        line_kv("Unified Mem :", oss.str(), col);
    }

    // Process Footprint / RSS
    {
        std::ostringstream oss;
        oss << format_bytes_human(sys.phys_footprint_bytes)
            << " (RSS " << format_bytes_human(sys.rss_bytes) << ")";
        line_kv("Process Mem :", oss.str(), kColText);
    }

    // KV Cache & Context
    {
        size_t max_pos = 0;
        for (const auto& s : eng.slots) {
            if (s.phase != SlotPhase::Idle && s.n_pos > max_pos) max_pos = s.n_pos;
        }
        int ctx_pct = (eng.n_ctx_per_slot > 0) ? static_cast<int>((max_pos * 100ULL) / eng.n_ctx_per_slot) : 0;
        std::ostringstream oss;
        oss << "(" << eng.cache_type_k << "/" << eng.cache_type_v << ") "
            << format_bytes_human(eng.kv_bytes)
            << " │ Ctx " << max_pos << "/" << eng.n_ctx_per_slot << " (" << ctx_pct << "%)";
        if (eng.vkv_enabled) {
            oss << " │ VKV " << format_bytes_human(eng.vkv_nvme_bytes)
                << " (" << eng.vkv_cold_blocks << "b)";
        }
        line_kv("KV Cache    :", oss.str(), kColText);
    }

    // Radix Prefix Cache
    {
        std::ostringstream oss;
        oss << eng.radix_entries << "/" << eng.radix_capacity
            << " seqs │ Hits " << eng.total_radix_hits;
        line_kv("Radix Cache :", oss.str(), (eng.total_radix_hits > 0) ? kColGreen : kColText);
    }

    // Disk KV Cache
    {
        std::ostringstream oss;
        if (eng.disk_kv_enabled) {
            oss << eng.disk_kv_entries << " entries │ "
                << format_bytes_human(eng.disk_kv_bytes) << " / "
                << format_bytes_human(eng.disk_kv_max_bytes)
                << " │ Hits " << eng.total_disk_kv_hits;
        } else {
            oss << "disabled";
        }
        line_kv("Disk KV     :", oss.str(), (eng.total_disk_kv_hits > 0) ? kColCyan : kColText);
    }

    // MoE Cache + Direct I/O read rate
    {
        std::ostringstream oss;
        const bool has_moe_quant = !eng.moe_quant.empty() && eng.moe_quant != "none";
        if (eng.moe_offload_active || eng.moe_cache_bytes > 0) {
            oss << (eng.moe_offload_active ? "CPU+GPU " : "")
                << format_bytes_human(eng.moe_cache_bytes);
            if (has_moe_quant) oss << " (" << eng.moe_quant << ")";
            if (eng.moe_cache_bias > 0.0f) {
                char bb[24];
                std::snprintf(bb, sizeof(bb), " bias %.2g", (double) eng.moe_cache_bias);
                oss << bb;
            } else {
                oss << " exact";
            }
        } else if (has_moe_quant) {
            oss << "GPU-resident (" << eng.moe_quant << ")";
        } else {
            oss << "resident";
        }
        char io_buf[32];
        std::snprintf(io_buf, sizeof(io_buf), " │ SSD Read %.1f MB/s", sys.disk_read_mb_per_sec);
        oss << io_buf;
        line_kv("MoE / IO    :", oss.str(), kColText);
    }

    // Speculative / MTP
    {
        std::ostringstream oss;
        if (eng.mtp_enabled) oss << "MTP (nextn)";
        else if (eng.draft_model_enabled) oss << "Draft Model";
        else if (eng.spec_ngram) oss << "N-gram";
        else oss << "off";

        if (eng.total_drafted_tokens > 0) {
            double pct = static_cast<double>(eng.total_accepted_draft_tokens) * 100.0 /
                         static_cast<double>(eng.total_drafted_tokens);
            char mbuf[48];
            std::snprintf(mbuf, sizeof(mbuf), " │ %.1f%% (%llu/%llu)",
                          pct,
                          static_cast<unsigned long long>(eng.total_accepted_draft_tokens),
                          static_cast<unsigned long long>(eng.total_drafted_tokens));
            oss << mbuf;
        }
        line_kv("Spec / MTP  :", oss.str(), (eng.total_accepted_draft_tokens > 0) ? kColGreen : kColText);
    }
}

void render_requests_box(ScreenBuffer& buf, int x, int y, int w, int h,
                         const ServerTelemetrySnapshot& snap,
                         size_t selected_idx, bool highlight_selected) {
    std::string title = "Request Log (" + std::to_string(snap.recent_requests.size()) + ")";
    buf.draw_box(x, y, w, h, title, kColBorder, kColCyan);
    int ix = x + 2;
    int iw = std::max(1, w - 4);
    int cy = y + 1;
    if (cy >= y + h - 1) return;

    buf.put_text(ix, cy, iw,
                 "TIME     PATH                 PROMPT(CACHE)->GEN     PF      DC       MTP    FINISH",
                 kColMuted, 0, kTuiAttrBold);
    ++cy;

    int avail_rows = (y + h - 1) - cy;
    if (avail_rows <= 0) return;
    if (snap.recent_requests.empty()) {
        buf.put_text(ix, cy, iw, "(no completed inference requests yet)", kColMuted);
        return;
    }

    size_t start_idx = 0;
    if (highlight_selected && selected_idx >= static_cast<size_t>(avail_rows)) {
        start_idx = selected_idx - static_cast<size_t>(avail_rows) + 1;
    }

    for (size_t idx = start_idx; idx < snap.recent_requests.size() && cy < y + h - 1; ++idx) {
        const auto& r = snap.recent_requests[idx];
        bool sel = highlight_selected && (idx == selected_idx);
        uint32_t row_bg = sel ? kColSelBg : 0;
        if (sel) {
            buf.fill_rect(x + 1, cy, w - 2, 1, " ", kColText, row_bg, 0);
        }

        std::string ts = fmt_epoch_hms(r.timestamp_epoch_ms);
        std::string path_s = truncate_middle(r.path, 20);
        std::ostringstream tok_s;
        tok_s << r.prompt_tokens << "(" << r.cached_prompt_tokens
              << (r.disk_kv_hit ? "d" : (r.radix_hit ? "r" : "")) << ")->" << r.completion_tokens;
        std::string pf_s = fmt_ms_short(r.prefill_ms);
        std::string dc_s = (r.decode_tok_per_sec > 0.0) ? (fmt_tps(r.decode_tok_per_sec) + "t/s") : "-";
        std::string mtp_s = "-";
        if (r.drafted_tokens > 0) {
            int mpct = static_cast<int>((r.accepted_draft_tokens * 100ULL) / r.drafted_tokens);
            mtp_s = std::to_string(mpct) + "%";
        }
        std::string fin = r.finish_reason.empty() ? std::to_string(r.http_status) : r.finish_reason;

        uint32_t col = kColText;
        if (r.http_status >= 500 || fin == "error") col = kColRed;
        else if (r.http_status == 499 || fin == "cancelled") col = kColAmber;
        else if (r.disk_kv_hit) col = kColCyan;
        else if (r.http_status == 200) col = kColGreen;

        char line[512];
        std::snprintf(line, sizeof(line), "%-8s %-20s %-20s %-7s %-8s %-6s %s",
                      ts.c_str(), path_s.c_str(), tok_s.str().c_str(),
                      pf_s.c_str(), dc_s.c_str(), mtp_s.c_str(), fin.c_str());
        buf.put_text(ix, cy, iw, line, col, row_bg, sel ? kTuiAttrBold : 0);
        ++cy;
    }
}

void render_logs_box(ScreenBuffer& buf, int x, int y, int w, int h,
                     const ServerTelemetrySnapshot& snap, size_t scroll_offset) {
    std::string title = "Engine Log (stderr / llama.cpp captured)";
    buf.draw_box(x, y, w, h, title, kColBorder, kColCyan);
    int ix = x + 2;
    int iw = std::max(1, w - 4);
    int avail = h - 2;
    if (avail <= 0) return;

    if (snap.recent_logs.empty()) {
        buf.put_text(ix, y + 1, iw, "(no engine log output yet)", kColMuted);
        return;
    }

    size_t total = snap.recent_logs.size();
    size_t end = (scroll_offset < total) ? (total - scroll_offset) : 0;
    size_t start = (end > static_cast<size_t>(avail)) ? (end - static_cast<size_t>(avail)) : 0;
    int cy = y + 1;
    for (size_t i = start; i < end && cy < y + h - 1; ++i) {
        const std::string& line = snap.recent_logs[i];
        uint32_t col = kColMuted;
        if (line.find("error") != std::string::npos || line.find("ERROR") != std::string::npos ||
            line.find("fail") != std::string::npos) {
            col = kColRed;
        } else if (line.find("[phollama]") != std::string::npos || line.find("[tui]") != std::string::npos) {
            col = kColText;
        }
        buf.put_text(ix, cy, iw, line, col);
        ++cy;
    }
}

void render_requests_tab(ScreenBuffer& buf, int W, int body_y, int body_h,
                         const ServerTelemetrySnapshot& snap, const TuiState& state) {
    int detail_h = std::clamp(body_h / 3, 5, 8);
    int list_h = std::max(4, body_h - detail_h);
    render_requests_box(buf, 0, body_y, W, list_h, snap, state.selected_request_idx, true);

    int dy = body_y + list_h;
    int dh = body_h - list_h;
    if (dh < 4) return;
    buf.draw_box(0, dy, W, dh, "Selected Request Details", kColBorder, kColCyan);
    int ix = 2;
    int iw = std::max(1, W - 4);

    if (snap.recent_requests.empty()) {
        buf.put_text(ix, dy + 1, iw, "No requests recorded yet.", kColMuted);
        return;
    }
    size_t idx = std::min(state.selected_request_idx, snap.recent_requests.size() - 1);
    const auto& r = snap.recent_requests[idx];
    int cy = dy + 1;
    if (cy < dy + dh - 1) {
        std::ostringstream l1;
        l1 << "#" << r.id << " [" << r.http_status << "] " << r.method << " " << r.path
           << " │ model=" << r.model << " │ finish=" << r.finish_reason;
        buf.put_text(ix, cy++, iw, l1.str(), kColText, 0, kTuiAttrBold);
    }
    if (cy < dy + dh - 1) {
        std::ostringstream l2;
        l2 << "Prompt: " << r.prompt_tokens << " tok (cached=" << r.cached_prompt_tokens
           << (r.disk_kv_hit ? " disk" : (r.radix_hit ? " radix" : "")) << ")"
           << " │ Generated: " << r.completion_tokens << " tok"
           << " (thinking=" << r.thinking_tokens << ")";
        buf.put_text(ix, cy++, iw, l2.str(), kColCyan);
    }
    if (cy < dy + dh - 1) {
        std::ostringstream l3;
        l3 << "Timing: prefill=" << fmt_ms_short(r.prefill_ms)
           << " │ decode=" << fmt_ms_short(r.decode_ms)
           << " (" << fmt_tps(r.decode_tok_per_sec) << " tok/s)"
           << " │ total=" << fmt_ms_short(r.total_ms);
        if (r.drafted_tokens > 0) {
            double pct = static_cast<double>(r.accepted_draft_tokens) * 100.0 /
                         static_cast<double>(r.drafted_tokens);
            char mbuf[64];
            std::snprintf(mbuf, sizeof(mbuf), " │ Spec %llu/%llu (%.1f%%)",
                          static_cast<unsigned long long>(r.accepted_draft_tokens),
                          static_cast<unsigned long long>(r.drafted_tokens), pct);
            l3 << mbuf;
        }
        buf.put_text(ix, cy++, iw, l3.str(), kColGreen);
    }
    if (!r.error_summary.empty() && cy < dy + dh - 1) {
        buf.put_text(ix, cy++, iw, "Error: " + r.error_summary, kColRed);
    }
}

void render_models_cache_tab(ScreenBuffer& buf, int W, int body_y, int body_h,
                             const ServerTelemetrySnapshot& snap) {
    int models_h = std::max(5, body_h / 2);
    int cache_h = std::max(4, body_h - models_h);

    std::ostringstream mt;
    mt << "Registered Models (" << snap.models_registered << " total, " << snap.models_loaded << " loaded)";
    buf.draw_box(0, body_y, W, models_h, mt.str(), kColBorder, kColCyan);
    int ix = 2;
    int iw = std::max(1, W - 4);
    int cy = body_y + 1;
    if (cy < body_y + models_h - 1) {
        buf.put_text(ix, cy++, iw, "ID                        ARCH         FORMAT       QUANT     CTX      SIZE       STATE   PATH",
                     kColMuted, 0, kTuiAttrBold);
    }
    for (const auto& m : snap.models) {
        if (cy >= body_y + models_h - 1) break;
        std::string sz = format_bytes_human(m.weight_bytes);
        std::string st = m.loaded ? "LOADED" : "idle";
        std::string p = truncate_middle(m.path, static_cast<size_t>(std::max(16, iw - 88)));
        char line[512];
        std::snprintf(line, sizeof(line), "%-25s %-12s %-12s %-9s %-8u %-10s %-7s %s",
                      truncate_middle(m.id, 24).c_str(),
                      m.architecture.c_str(),
                      m.format.c_str(),
                      m.quantization.c_str(),
                      static_cast<unsigned int>(m.max_context_tokens),
                      sz.c_str(),
                      st.c_str(),
                      p.c_str());
        buf.put_text(ix, cy++, iw, line, m.loaded ? kColGreen : kColText);
    }
    if (snap.models.empty() && cy < body_y + models_h - 1) {
        buf.put_text(ix, cy, iw, "(no models registered)", kColMuted);
    }

    int c_y = body_y + models_h;
    const auto& eng = snap.engine;
    std::ostringstream ct;
    ct << "Persistent Disk KV Cache (" << eng.disk_kv_entries << " entries, "
       << format_bytes_human(eng.disk_kv_bytes) << " / " << format_bytes_human(eng.disk_kv_max_bytes) << ")";
    buf.draw_box(0, c_y, W, cache_h, ct.str(), kColBorder, kColCyan);
    cy = c_y + 1;
    if (cy < c_y + cache_h - 1) {
        buf.put_text(ix, cy++, iw, "Dir: " + (eng.disk_kv_dir.empty() ? std::string("(disabled)") : eng.disk_kv_dir),
                     kColMuted);
    }
    if (cy < c_y + cache_h - 1) {
        buf.put_text(ix, cy++, iw, "FILENAME                                     TOKENS      SIZE        CHECKPOINT",
                     kColMuted, 0, kTuiAttrBold);
    }
    for (const auto& d : eng.disk_kv_list) {
        if (cy >= c_y + cache_h - 1) break;
        std::string sz = format_bytes_human(d.file_bytes);
        char line[256];
        std::snprintf(line, sizeof(line), "%-44s %-11zu %-11s %s",
                      truncate_middle(d.filename, 43).c_str(),
                      d.token_count,
                      sz.c_str(),
                      d.is_hybrid_recurrent ? "hybrid-ckpt" : "prefix-kv");
        buf.put_text(ix, cy++, iw, line, kColText);
    }
    if (eng.disk_kv_list.empty() && cy < c_y + cache_h - 1) {
        buf.put_text(ix, cy, iw, "(no disk KV blobs cached yet)", kColMuted);
    }
}

} // namespace

void render_server_tui_frame(ScreenBuffer& buf,
                             const ServerTelemetrySnapshot& snap,
                             const TuiState& state) {
    buf.clear(kColText, 0);
    const int W = buf.cols();
    const int H = buf.rows();
    if (W < 10 || H < 4) return;

    render_header_and_footer(buf, snap, state);

    const int body_y = 1;
    const int body_h = H - 2;
    if (body_h < 4) return;

    if (state.active_tab == TuiTab::Requests) {
        render_requests_tab(buf, W, body_y, body_h, snap, state);
        return;
    }
    if (state.active_tab == TuiTab::ModelsCache) {
        render_models_cache_tab(buf, W, body_y, body_h, snap);
        return;
    }

    // Overview Tab
    if (W >= 100) {
        int slot_extra = static_cast<int>(std::min<size_t>(snap.engine.slots.size(), 8));
        int top_h = std::clamp(9 + slot_extra, 9, std::max(9, body_h / 2));
        if (top_h > body_h - 4) top_h = std::max(4, body_h / 2);
        int left_w = W / 2;
        int right_w = W - left_w;

        render_inference_box(buf, 0, body_y, left_w, top_h, snap);
        render_memory_box(buf, left_w, body_y, right_w, top_h, snap);

        int rem_y = body_y + top_h;
        int rem_h = body_h - top_h;
        if (rem_h >= 8) {
            int req_h = std::max(4, (rem_h * 55) / 100);
            int log_h = rem_h - req_h;
            render_requests_box(buf, 0, rem_y, W, req_h, snap, state.selected_request_idx, false);
            render_logs_box(buf, 0, rem_y + req_h, W, log_h, snap, state.log_scroll_offset);
        } else if (rem_h >= 3) {
            render_requests_box(buf, 0, rem_y, W, rem_h, snap, state.selected_request_idx, false);
        }
    } else {
        // Narrow terminal layout (e.g. 80x24 or 60x18): stack cleanly
        int inf_h = std::clamp(6 + static_cast<int>(std::min<size_t>(snap.engine.slots.size(), 2)), 6, body_h / 3 + 2);
        int mem_h = std::clamp(6, 4, std::max(4, (body_h - inf_h) / 2));
        if (inf_h + mem_h > body_h) {
            inf_h = std::max(3, body_h / 2);
            mem_h = body_h - inf_h;
        }
        render_inference_box(buf, 0, body_y, W, inf_h, snap);
        render_memory_box(buf, 0, body_y + inf_h, W, mem_h, snap);
        int rem_y = body_y + inf_h + mem_h;
        int rem_h = body_h - inf_h - mem_h;
        if (rem_h >= 6) {
            int req_h = rem_h / 2;
            render_requests_box(buf, 0, rem_y, W, req_h, snap, state.selected_request_idx, false);
            render_logs_box(buf, 0, rem_y + req_h, W, rem_h - req_h, snap, state.log_scroll_offset);
        } else if (rem_h >= 3) {
            render_requests_box(buf, 0, rem_y, W, rem_h, snap, state.selected_request_idx, false);
        }
    }
}

bool tui_apply_key_sequence_for_test(std::string& buf,
                                     TuiState& state,
                                     const ServerTelemetrySnapshot& snap,
                                     int rows) {
    KeyAction act = parse_key_sequence(buf, rows);
    if (act == KeyAction::None) return false;
    apply_nav_action(act, state, snap);
    return true;
}

int run_server_tui(HttpServer& server, int refresh_ms) {
    refresh_ms = std::clamp(refresh_ms, 50, 2000);
    struct ScopedDiskPromptSuspend {
        bool prev = false;
        ScopedDiskPromptSuspend() : prev(disk_cache_prompts_suspended()) {
            set_disk_cache_prompts_suspended(true);
        }
        ~ScopedDiskPromptSuspend() {
            set_disk_cache_prompts_suspended(prev);
        }
    } suspend_disk_prompts;
    ScopedStderrCapture stderr_capture;
    ScopedTerminalMode term;
    if (!term.active()) {
        std::fprintf(stderr, "TUI requires an interactive TTY.\n");
        return 1;
    }

    push_engine_log("[tui] Phollama Server TUI attached (" + server.endpoint_description() + ")");

    int cols = 100, rows = 30;
    query_terminal_size(cols, rows);
    ScreenBuffer prev(cols, rows);
    ScreenBuffer curr(cols, rows);

    TuiState state;
    ServerTelemetrySnapshot snap = server.telemetry_snapshot();
    render_server_tui_frame(curr, snap, state);
    write_stdout_all(curr.full_ansi());
    prev = curr;

    std::string input_buf;
    while (!server.is_stop_requested()) {
        if (terminal_resized(cols, rows)) {
            curr.resize(cols, rows);
        }

        int pr = wait_console(refresh_ms);
        bool redraw_now = false;
        if (pr > 0) {
            char rbuf[128];
            ssize_t n = read_console(rbuf, sizeof(rbuf));
            if (n > 0) {
                input_buf.append(rbuf, static_cast<size_t>(n));
                while (!input_buf.empty()) {
                    KeyAction act = parse_key_sequence(input_buf, rows);
                    if (act == KeyAction::None) break;
                    if (act == KeyAction::Quit) {
                        return 0;
                    }
                    if (act == KeyAction::ClearCache) {
                        server.clear_all_prefix_caches();
                        state.toast_message = "Cleared Prefix KV Cache";
                        state.toast_expires_ms = steady_now_ms() + 2500;
                    } else if (act == KeyAction::CancelActive) {
                        server.cancel_active_inference();
                        state.toast_message = "Cancelled Active Inference";
                        state.toast_expires_ms = steady_now_ms() + 2500;
                    } else {
                        apply_nav_action(act, state, snap);
                    }
                    redraw_now = true;
                }
            }
        }

        if (!state.toast_message.empty() && steady_now_ms() > state.toast_expires_ms) {
            state.toast_message.clear();
        }

        if (!state.paused || redraw_now) {
            if (!state.paused) {
                snap = server.telemetry_snapshot();
                if (!snap.recent_requests.empty() && state.selected_request_idx >= snap.recent_requests.size()) {
                    state.selected_request_idx = snap.recent_requests.size() - 1;
                }
            }
            curr.resize(cols, rows);
            render_server_tui_frame(curr, snap, state);
            std::string ansi = curr.diff_ansi(prev);
            if (!ansi.empty()) {
                write_stdout_all(ansi);
                prev = curr;
            }
        }
    }
    return 0;
}

int run_remote_tui(const RemoteTuiConfig& cfg) {
    int refresh_ms = std::clamp(cfg.refresh_ms, 50, 2000);
    ScopedTerminalMode term;
    if (!term.active()) {
        std::fprintf(stderr, "Phollama top requires an interactive TTY.\n");
        return 1;
    }

    int cols = 100, rows = 30;
    query_terminal_size(cols, rows);
    ScreenBuffer prev(cols, rows);
    ScreenBuffer curr(cols, rows);

    TuiState state;
    ServerTelemetrySnapshot snap;
    snap.endpoint = !cfg.socket_path.empty()
                        ? ("unix:" + cfg.socket_path)
                        : ("http://" + cfg.host + ":" + std::to_string(cfg.port));

    auto fetch_telemetry = [&]() {
        int status = 0;
        std::string body, err;
        if (http_client_request(cfg, "GET", "/v1/telemetry", status, body, err) && status == 200) {
            try {
                snap = telemetry_from_json(JsonValue::parse(body));
                state.connected = true;
                state.connection_error.clear();
            } catch (const std::exception& e) {
                state.connected = false;
                state.connection_error = e.what();
            }
        } else {
            state.connected = false;
            state.connection_error = !err.empty() ? err : ("HTTP " + std::to_string(status));
        }
    };

    fetch_telemetry();
    render_server_tui_frame(curr, snap, state);
    write_stdout_all(curr.full_ansi());
    prev = curr;

    std::string input_buf;
    int64_t last_poll_ms = steady_now_ms();
    while (true) {
        if (terminal_resized(cols, rows)) {
            curr.resize(cols, rows);
        }

        int pr = wait_console(50);
        bool redraw_now = false;
        if (pr > 0) {
            char rbuf[128];
            ssize_t n = read_console(rbuf, sizeof(rbuf));
            if (n > 0) {
                input_buf.append(rbuf, static_cast<size_t>(n));
                while (!input_buf.empty()) {
                    KeyAction act = parse_key_sequence(input_buf, rows);
                    if (act == KeyAction::None) break;
                    if (act == KeyAction::Quit) return 0;
                    if (act == KeyAction::ClearCache) {
                        int st = 0;
                        std::string bd, er;
                        bool ok = http_client_request(cfg, "POST", "/v1/cache/clear", st, bd, er) && st == 200;
                        state.toast_message = ok ? "Cleared Prefix KV Cache" : "Clear KV Failed";
                        state.toast_expires_ms = steady_now_ms() + 2500;
                    } else if (act == KeyAction::CancelActive) {
                        int st = 0;
                        std::string bd, er;
                        bool ok = http_client_request(cfg, "POST", "/v1/cancel", st, bd, er) && st == 200;
                        state.toast_message = ok ? "Cancelled Active Inference" : "Cancel Failed";
                        state.toast_expires_ms = steady_now_ms() + 2500;
                    } else {
                        apply_nav_action(act, state, snap);
                    }
                    redraw_now = true;
                }
            }
        }

        int64_t now_ms = steady_now_ms();
        if (!state.toast_message.empty() && now_ms > state.toast_expires_ms) {
            state.toast_message.clear();
        }

        bool due_fetch = !state.paused && (now_ms - last_poll_ms >= refresh_ms);
        if (due_fetch) {
            fetch_telemetry();
            last_poll_ms = now_ms;
            if (!snap.recent_requests.empty() && state.selected_request_idx >= snap.recent_requests.size()) {
                state.selected_request_idx = snap.recent_requests.size() - 1;
            }
        }

        if (due_fetch || redraw_now) {
            query_terminal_size(cols, rows);
            curr.resize(cols, rows);
            render_server_tui_frame(curr, snap, state);
            std::string ansi = curr.diff_ansi(prev);
            if (!ansi.empty()) {
                write_stdout_all(ansi);
                prev = curr;
            }
        }
    }
    return 0;
}

} // namespace phollama
