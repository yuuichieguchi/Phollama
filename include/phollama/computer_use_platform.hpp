#pragma once

#include "phollama/computer_use.hpp"

#include <string>
#include <vector>

namespace phollama::computer_use::platform {

// Query OS capabilities, permissions, and active display geometry.
// If request_permissions is true on macOS, triggers Screen Recording / Accessibility prompts.
PlatformStatus query_status(bool request_permissions);

// Enumerate active displays in logical OS coordinates with pixel dimensions and scale factor.
std::vector<DisplayInfo> list_displays();

// Capture a single display into RGBA8 pixels (row-major).
// Returns true on success and populates out_img and out_display.
bool capture_display_rgba(int display_index,
                          bool request_permissions,
                          RgbaImage& out_img,
                          DisplayInfo& out_display,
                          std::string& err_out);

// Return the current hardware/OS pointer location in logical OS coordinates.
bool get_cursor_position(ScreenPoint& out_pt, std::string& err_out);

// Check whether the platform emergency-stop hotkey is currently held down:
// macOS: Cmd+Shift+Escape, Windows/Linux: Ctrl+Alt+Escape.
bool is_emergency_hotkey_pressed();

// Mouse and scroll injection in logical OS coordinates.
bool mouse_move(int x, int y, std::string& err_out);
bool mouse_button_down(int x, int y, int button, int click_count, std::string& err_out);
bool mouse_button_up(int x, int y, int button, int click_count, std::string& err_out);
bool mouse_click(int x, int y, int button, int click_count, std::string& err_out);
bool mouse_drag(int start_x,
                int start_y,
                int end_x,
                int end_y,
                int button,
                int duration_ms,
                std::string& err_out);
bool mouse_scroll(int x, int y, int delta_x, int delta_y, std::string& err_out);

// Keyboard injection: arbitrary UTF-8 text and key combos (e.g. "Return", "cmd+l", "ctrl+shift+p").
bool type_text(const std::string& utf8_text, std::string& err_out);
bool press_key_combo(const std::string& combo, std::string& err_out);

// Window inspection and focusing.
std::vector<WindowInfo> list_windows(bool include_minimized, int max_windows, std::string& err_out);
bool focus_window(uint64_t window_id,
                  int64_t pid,
                  const std::string& app_or_title_substr,
                  WindowInfo& out_window,
                  std::string& err_out);

// Accessibility / UI Automation tree inspection.
std::vector<AxNodeInfo> inspect_ax_tree(int64_t pid,
                                        uint64_t window_id,
                                        int max_depth,
                                        int max_nodes,
                                        std::string& err_out);

} // namespace phollama::computer_use::platform
