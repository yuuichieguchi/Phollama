#pragma once

#include "phollama/json.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace phollama::computer_use {

struct RgbaImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels; // width * height * 4 (RGBA8, row-major)
};

struct DisplayInfo {
    int index = 0;
    uint64_t os_id = 0;
    std::string name;
    bool is_primary = false;
    int logical_x = 0;
    int logical_y = 0;
    int logical_width = 0;
    int logical_height = 0;
    int pixel_width = 0;
    int pixel_height = 0;
    double scale_factor = 1.0;
};

struct ScreenPoint {
    int x = 0;
    int y = 0;
};

struct ScreenRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

struct WindowInfo {
    uint64_t window_id = 0;
    int64_t pid = 0;
    std::string app_name;
    std::string title;
    ScreenRect screen_bounds;
    bool is_active = false;
};

struct AxNodeInfo {
    std::string role;
    std::string title;
    std::string description;
    std::string value;
    std::string automation_id;
    ScreenRect screen_bounds;
    bool has_bounds = false;
    bool enabled = true;
    bool focused = false;
    int depth = 0;
};

struct PlatformStatus {
    std::string os_name;
    std::string backend;
    bool screen_recording_granted = false;
    bool accessibility_granted = false;
    bool screen_capture_available = false;
    bool input_injection_available = false;
    bool window_inspection_available = false;
    bool ax_tree_available = false;
    std::string permission_hint;
    std::vector<DisplayInfo> displays;
};

struct ScreenshotViewport {
    bool valid = false;
    int display_index = 0;
    int logical_x = 0;
    int logical_y = 0;
    int logical_width = 0;
    int logical_height = 0;
    int image_width = 0;
    int image_height = 0;
};

struct ComputerUseConfig {
    int max_image_dim = 1280;
    int default_settle_ms = 350;
    bool draw_cursor_overlay = true;
    bool human_interrupt_guard = true;
    int human_interrupt_threshold_px = 48;
    std::string halt_sentinel_path;
};

struct ComputerUseImage {
    std::string mime_type = "image/png";
    std::string data_base64;
    int width = 0;
    int height = 0;
};

struct ComputerUseResult {
    bool ok = false;
    std::string content;
    std::string error;
    double duration_ms = 0.0;
    std::vector<ComputerUseImage> images;
};

// Pure image, encoding, and coordinate projection helpers (unit-tested).
std::vector<uint8_t> encode_rgba_to_png(const RgbaImage& img);
bool decode_png_to_rgba(const uint8_t* data, size_t size, RgbaImage& out, std::string& err_out);
RgbaImage downscale_rgba_box(const RgbaImage& src, int max_dim);
void draw_cursor_crosshair(RgbaImage& img, int px, int py);
std::string base64_encode_bytes(const uint8_t* data, size_t len);

// Coordinate conversion preserving strict containment (INV-C1), monotonicity (INV-C2),
// and center round-trip bounds (INV-C3).
ScreenPoint map_to_os_point(double x,
                            double y,
                            std::string_view coordinate_space,
                            const ScreenshotViewport& vp);
ScreenRect project_screen_rect_to_image(const ScreenRect& r, const ScreenshotViewport& vp);
ScreenRect project_screen_rect_to_norm1000(const ScreenRect& r, const ScreenshotViewport& vp);

// Cross-platform AX/UIA/AT-SPI2 target resolution with container exclusion (INV-T1),
// localized control aliases, and single-char substring guard.
bool find_ax_target_node(const std::vector<AxNodeInfo>& nodes,
                         std::string_view target_query,
                         AxNodeInfo& out_node,
                         std::vector<std::string>* available_targets_out = nullptr);

// Select the display containing (sx, sy), or the display whose rectangle is closest
// to (sx, sy) by clamped squared distance (INV-D1).
int pick_display_for_screen_point(const std::vector<DisplayInfo>& displays, int sx, int sy);

// Default cross-process halt sentinel file path for emergency stop coordination.
std::string default_halt_sentinel_path();

class ComputerUseDriver {
public:
    explicit ComputerUseDriver(ComputerUseConfig cfg = {});
    ~ComputerUseDriver() = default;

    ComputerUseDriver(const ComputerUseDriver&) = delete;
    ComputerUseDriver& operator=(const ComputerUseDriver&) = delete;

    ComputerUseResult execute_tool(std::string_view tool_name, const JsonValue& args);

    // Lock-free emergency stop latch suitable for UI threads and global hotkey handlers.
    void trigger_emergency_stop(std::string_view reason = "Emergency stop triggered");
    void reset_emergency_stop();
    void reset_turn_cursor_baseline();
    bool is_emergency_halted() const noexcept;
    std::string halt_reason() const;

    ComputerUseConfig config() const;
    void set_config(const ComputerUseConfig& cfg);

private:
    enum class MouseButton { Left, Right, Middle };

    bool check_and_latch_halt_locked(std::string& reason_out);
    bool write_sentinel_file(const std::string& reason) const;
    void remove_sentinel_file() const;
    bool sentinel_file_exists() const;
    bool resolve_display(int display_index, DisplayInfo& out, std::string& err_out) const;
    ScreenshotViewport ensure_viewport_locked(int display_index, int max_dim, std::string& err_out);
    ComputerUseResult capture_screenshot_locked(int display_index, int max_dim, bool request_perm);
    ComputerUseResult make_status_result_locked(bool request_permissions);
    ComputerUseResult make_list_windows_result_locked(const JsonValue& args);
    ComputerUseResult make_ax_tree_result_locked(const JsonValue& args);
    ComputerUseResult make_cursor_position_result_locked(int display_index);
    bool check_human_interrupt_locked(std::string& err_out);
    bool parse_coord(const JsonValue& args,
                     const char* pair_key,
                     const char* x_key,
                     const char* y_key,
                     double& x_out,
                     double& y_out) const;
    void append_post_action_screenshot_locked(const JsonValue& args,
                                              int display_index,
                                              int max_dim,
                                              JsonObject& payload,
                                              ComputerUseResult& result);

    mutable std::mutex mu_;
    ComputerUseConfig cfg_;
    std::atomic<bool> emergency_halted_{false};
    std::string halt_reason_;
    bool human_interrupted_ = false;
    bool has_last_agent_cursor_ = false;
    ScreenPoint last_agent_cursor_{};
    ScreenshotViewport last_viewport_{};
    int64_t last_target_pid_ = 0;
    uint64_t last_target_window_id_ = 0;
    int last_target_display_ = -1;
};

// Shared process-wide driver reused by PhollamaDesktop bridge, MCP server, and ToolRuntime.
ComputerUseDriver& shared_computer_use_driver();

// Shared tool schema & MCP protocol helpers.
JsonObject computer_inspect_parameters_schema();
JsonObject computer_control_parameters_schema();
JsonArray build_computer_use_mcp_tools_list();
bool is_computer_use_tool_name(std::string_view name);
JsonValue execute_computer_use_mcp_call(ComputerUseDriver& drv,
                                        std::string_view tool_name,
                                        const JsonValue& args);

// Cross-platform stdio JSON-RPC 2.0 MCP server loop exposing only computer_inspect and computer.
// Used by `PhollamaDesktop --mcp-computer-use` (and delegates to shared_computer_use_driver()).
int run_computer_use_mcp_stdio(int argc, char** argv);

} // namespace phollama::computer_use
