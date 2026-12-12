#pragma once

#include "phollama/telemetry.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace phollama {

class HttpServer;

enum class TuiTab {
    Overview = 0,
    Requests = 1,
    ModelsCache = 2,
};

struct TuiState {
    TuiTab active_tab = TuiTab::Overview;
    bool paused = false;
    size_t selected_request_idx = 0;
    size_t log_scroll_offset = 0;
    std::string toast_message;
    int64_t toast_expires_ms = 0;
    bool connected = true;
    std::string connection_error;
};

struct RemoteTuiConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 11435;
    std::string socket_path;
    std::string api_key;
    int refresh_ms = 250;
};

constexpr uint32_t tui_rgb(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return 0x01000000u | (static_cast<uint32_t>(r) << 16) |
           (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
}

constexpr uint8_t kTuiAttrBold = 1u << 0;
constexpr uint8_t kTuiAttrDim = 1u << 1;
constexpr uint8_t kTuiAttrReverse = 1u << 2;

int utf8_char_display_width(uint32_t cp) noexcept;
size_t utf8_display_width(std::string_view text) noexcept;

class ScreenBuffer {
public:
    struct Cell {
        std::string ch = " ";
        uint32_t fg = 0;
        uint32_t bg = 0;
        uint8_t attr = 0;
        bool cont = false;

        bool operator==(const Cell& o) const noexcept {
            return ch == o.ch && fg == o.fg && bg == o.bg && attr == o.attr && cont == o.cont;
        }
        bool operator!=(const Cell& o) const noexcept { return !(*this == o); }
    };

    ScreenBuffer(int cols, int rows);

    int cols() const noexcept { return cols_; }
    int rows() const noexcept { return rows_; }

    void resize(int cols, int rows);
    void clear(uint32_t fg = 0, uint32_t bg = 0);
    void fill_rect(int x, int y, int w, int h, const std::string& ch = " ",
                   uint32_t fg = 0, uint32_t bg = 0, uint8_t attr = 0);
    void put_text(int x, int y, int max_w, std::string_view text,
                  uint32_t fg = 0, uint32_t bg = 0, uint8_t attr = 0);
    void draw_box(int x, int y, int w, int h, std::string_view title,
                  uint32_t border_fg, uint32_t title_fg, uint32_t bg = 0);
    void draw_progress_bar(int x, int y, int w, double ratio,
                           uint32_t fill_fg, uint32_t empty_fg, uint32_t bg = 0);
    void draw_sparkline(int x, int y, int w, const std::vector<double>& samples,
                        uint32_t fg, uint32_t bg = 0);

    std::string diff_ansi(const ScreenBuffer& prev) const;
    std::string full_ansi() const;
    std::string to_plain_text() const;

    const Cell& at(int x, int y) const;

private:
    int cols_ = 0;
    int rows_ = 0;
    std::vector<Cell> cells_;

    void set_cell(int x, int y, std::string ch, uint32_t fg, uint32_t bg, uint8_t attr, bool cont);
    void clear_wide_partner(int x, int y);
};

void render_server_tui_frame(ScreenBuffer& buf,
                             const ServerTelemetrySnapshot& snap,
                             const TuiState& state);

bool tui_apply_key_sequence_for_test(std::string& buf,
                                     TuiState& state,
                                     const ServerTelemetrySnapshot& snap,
                                     int rows = 24);

int run_server_tui(HttpServer& server, int refresh_ms = 250);
int run_remote_tui(const RemoteTuiConfig& cfg);

} // namespace phollama
