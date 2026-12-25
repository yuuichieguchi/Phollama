#import <Cocoa/Cocoa.h>
#import <ApplicationServices/ApplicationServices.h>
#import <Carbon/Carbon.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>

#include "phollama/computer_use_platform.hpp"

#include <dlfcn.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace phollama::computer_use::platform {

namespace {

std::string cfstring_to_utf8(CFStringRef s) {
    if (!s) return {};
    CFIndex len = CFStringGetLength(s);
    CFIndex max_sz = CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    std::string out(static_cast<size_t>(max_sz), '\0');
    if (CFStringGetCString(s, out.data(), max_sz, kCFStringEncodingUTF8)) {
        out.resize(std::strlen(out.c_str()));
        return out;
    }
    return {};
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool cgimage_to_rgba(CGImageRef cg_img, RgbaImage& out_img) {
    if (!cg_img) return false;
    size_t w = CGImageGetWidth(cg_img);
    size_t h = CGImageGetHeight(cg_img);
    if (w == 0 || h == 0 || w > 16384 || h > 16384) return false;

    out_img.width = static_cast<int>(w);
    out_img.height = static_cast<int>(h);
    out_img.pixels.assign(w * h * 4u, 0);

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    if (!cs) return false;
    CGContextRef ctx = CGBitmapContextCreate(
        out_img.pixels.data(),
        w,
        h,
        8,
        w * 4u,
        cs,
        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) | static_cast<uint32_t>(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    if (!ctx) return false;

    CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)), cg_img);
    CGContextRelease(ctx);
    return true;
}

CGMouseButton to_cg_button(int button) {
    if (button == 1) return kCGMouseButtonRight;
    if (button == 2) return kCGMouseButtonCenter;
    return kCGMouseButtonLeft;
}

CGEventType to_cg_down_type(int button) {
    if (button == 1) return kCGEventRightMouseDown;
    if (button == 2) return kCGEventOtherMouseDown;
    return kCGEventLeftMouseDown;
}

CGEventType to_cg_up_type(int button) {
    if (button == 1) return kCGEventRightMouseUp;
    if (button == 2) return kCGEventOtherMouseUp;
    return kCGEventLeftMouseUp;
}

CGEventType to_cg_drag_type(int button) {
    if (button == 1) return kCGEventRightMouseDragged;
    if (button == 2) return kCGEventOtherMouseDragged;
    return kCGEventLeftMouseDragged;
}

bool lookup_keycode_macos(const std::string& token_in, CGKeyCode& out_code, bool& needs_shift) {
    std::string k = to_lower_ascii(token_in);
    needs_shift = false;

    // Special keys
    if (k == "return" || k == "enter") { out_code = kVK_Return; return true; }
    if (k == "tab") { out_code = kVK_Tab; return true; }
    if (k == "space" || k == " ") { out_code = kVK_Space; return true; }
    if (k == "backspace" || k == "delete" || k == "bksp") { out_code = kVK_Delete; return true; }
    if (k == "forwarddelete" || k == "del") { out_code = kVK_ForwardDelete; return true; }
    if (k == "escape" || k == "esc") { out_code = kVK_Escape; return true; }
    if (k == "left" || k == "arrowleft") { out_code = kVK_LeftArrow; return true; }
    if (k == "right" || k == "arrowright") { out_code = kVK_RightArrow; return true; }
    if (k == "up" || k == "arrowup") { out_code = kVK_UpArrow; return true; }
    if (k == "down" || k == "arrowdown") { out_code = kVK_DownArrow; return true; }
    if (k == "home") { out_code = kVK_Home; return true; }
    if (k == "end") { out_code = kVK_End; return true; }
    if (k == "pageup" || k == "pgup") { out_code = kVK_PageUp; return true; }
    if (k == "pagedown" || k == "pgdn") { out_code = kVK_PageDown; return true; }
    if (k == "f1") { out_code = kVK_F1; return true; }
    if (k == "f2") { out_code = kVK_F2; return true; }
    if (k == "f3") { out_code = kVK_F3; return true; }
    if (k == "f4") { out_code = kVK_F4; return true; }
    if (k == "f5") { out_code = kVK_F5; return true; }
    if (k == "f6") { out_code = kVK_F6; return true; }
    if (k == "f7") { out_code = kVK_F7; return true; }
    if (k == "f8") { out_code = kVK_F8; return true; }
    if (k == "f9") { out_code = kVK_F9; return true; }
    if (k == "f10") { out_code = kVK_F10; return true; }
    if (k == "f11") { out_code = kVK_F11; return true; }
    if (k == "f12") { out_code = kVK_F12; return true; }

    if (k.size() == 1) {
        char c = k[0];
        switch (c) {
            case 'a': out_code = kVK_ANSI_A; return true;
            case 'b': out_code = kVK_ANSI_B; return true;
            case 'c': out_code = kVK_ANSI_C; return true;
            case 'd': out_code = kVK_ANSI_D; return true;
            case 'e': out_code = kVK_ANSI_E; return true;
            case 'f': out_code = kVK_ANSI_F; return true;
            case 'g': out_code = kVK_ANSI_G; return true;
            case 'h': out_code = kVK_ANSI_H; return true;
            case 'i': out_code = kVK_ANSI_I; return true;
            case 'j': out_code = kVK_ANSI_J; return true;
            case 'k': out_code = kVK_ANSI_K; return true;
            case 'l': out_code = kVK_ANSI_L; return true;
            case 'm': out_code = kVK_ANSI_M; return true;
            case 'n': out_code = kVK_ANSI_N; return true;
            case 'o': out_code = kVK_ANSI_O; return true;
            case 'p': out_code = kVK_ANSI_P; return true;
            case 'q': out_code = kVK_ANSI_Q; return true;
            case 'r': out_code = kVK_ANSI_R; return true;
            case 's': out_code = kVK_ANSI_S; return true;
            case 't': out_code = kVK_ANSI_T; return true;
            case 'u': out_code = kVK_ANSI_U; return true;
            case 'v': out_code = kVK_ANSI_V; return true;
            case 'w': out_code = kVK_ANSI_W; return true;
            case 'x': out_code = kVK_ANSI_X; return true;
            case 'y': out_code = kVK_ANSI_Y; return true;
            case 'z': out_code = kVK_ANSI_Z; return true;
            case '0': out_code = kVK_ANSI_0; return true;
            case '1': out_code = kVK_ANSI_1; return true;
            case '2': out_code = kVK_ANSI_2; return true;
            case '3': out_code = kVK_ANSI_3; return true;
            case '4': out_code = kVK_ANSI_4; return true;
            case '5': out_code = kVK_ANSI_5; return true;
            case '6': out_code = kVK_ANSI_6; return true;
            case '7': out_code = kVK_ANSI_7; return true;
            case '8': out_code = kVK_ANSI_8; return true;
            case '9': out_code = kVK_ANSI_9; return true;
            case '-': out_code = kVK_ANSI_Minus; return true;
            case '=': out_code = kVK_ANSI_Equal; return true;
            case '[': out_code = kVK_ANSI_LeftBracket; return true;
            case ']': out_code = kVK_ANSI_RightBracket; return true;
            case '\\': out_code = kVK_ANSI_Backslash; return true;
            case ';': out_code = kVK_ANSI_Semicolon; return true;
            case '\'': out_code = kVK_ANSI_Quote; return true;
            case ',': out_code = kVK_ANSI_Comma; return true;
            case '.': out_code = kVK_ANSI_Period; return true;
            case '/': out_code = kVK_ANSI_Slash; return true;
            case '`': out_code = kVK_ANSI_Grave; return true;
            case '+': out_code = kVK_ANSI_Equal; needs_shift = true; return true;
            case '_': out_code = kVK_ANSI_Minus; needs_shift = true; return true;
            default: break;
        }
    }
    return false;
}

std::string ax_copy_string(AXUIElementRef el, CFStringRef attr) {
    CFTypeRef val = nullptr;
    if (AXUIElementCopyAttributeValue(el, attr, &val) != kAXErrorSuccess || !val) {
        return {};
    }
    std::string out;
    if (CFGetTypeID(val) == CFStringGetTypeID()) {
        out = cfstring_to_utf8(reinterpret_cast<CFStringRef>(val));
    }
    CFRelease(val);
    return out;
}

bool ax_copy_bounds(AXUIElementRef el, ScreenRect& out_rect) {
    CFTypeRef pos_ref = nullptr;
    CFTypeRef sz_ref = nullptr;
    if (AXUIElementCopyAttributeValue(el, kAXPositionAttribute, &pos_ref) != kAXErrorSuccess || !pos_ref) {
        return false;
    }
    if (AXUIElementCopyAttributeValue(el, kAXSizeAttribute, &sz_ref) != kAXErrorSuccess || !sz_ref) {
        CFRelease(pos_ref);
        return false;
    }
    CGPoint pt = CGPointZero;
    CGSize sz = CGSizeZero;
    bool ok = AXValueGetValue(reinterpret_cast<AXValueRef>(pos_ref), static_cast<AXValueType>(kAXValueCGPointType), &pt) &&
              AXValueGetValue(reinterpret_cast<AXValueRef>(sz_ref), static_cast<AXValueType>(kAXValueCGSizeType), &sz);
    CFRelease(pos_ref);
    CFRelease(sz_ref);
    if (!ok) return false;
    out_rect.x = static_cast<int>(std::lround(pt.x));
    out_rect.y = static_cast<int>(std::lround(pt.y));
    out_rect.width = static_cast<int>(std::lround(sz.width));
    out_rect.height = static_cast<int>(std::lround(sz.height));
    return true;
}

bool ax_copy_bool(AXUIElementRef el, CFStringRef attr, bool default_val) {
    CFTypeRef val = nullptr;
    if (AXUIElementCopyAttributeValue(el, attr, &val) != kAXErrorSuccess || !val) {
        return default_val;
    }
    bool out = default_val;
    if (CFGetTypeID(val) == CFBooleanGetTypeID()) {
        out = CFBooleanGetValue(reinterpret_cast<CFBooleanRef>(val));
    }
    CFRelease(val);
    return out;
}

void traverse_ax(AXUIElementRef el,
                 int depth,
                 int max_depth,
                 int max_nodes,
                 std::vector<AxNodeInfo>& out_nodes) {
    if (!el || depth > max_depth || static_cast<int>(out_nodes.size()) >= max_nodes) return;

    AxNodeInfo info;
    info.depth = depth;
    info.role = ax_copy_string(el, kAXRoleAttribute);
    info.title = ax_copy_string(el, kAXTitleAttribute);
    info.description = ax_copy_string(el, kAXDescriptionAttribute);
    info.value = ax_copy_string(el, kAXValueAttribute);
    if (info.value.size() > 160) info.value.resize(160);
    info.automation_id = ax_copy_string(el, kAXIdentifierAttribute);
    info.has_bounds = ax_copy_bounds(el, info.screen_bounds);
    info.enabled = ax_copy_bool(el, kAXEnabledAttribute, true);
    info.focused = ax_copy_bool(el, kAXFocusedAttribute, false);

    const bool is_menubar = (info.role == "AXMenuBar");
    if (is_menubar) return;
    const bool is_anon_container =
        (info.role == "AXGroup" || info.role == "AXSplitGroup" ||
         info.role == "AXLayoutArea" || info.role == "AXScrollArea") &&
        info.title.empty() && info.description.empty() && info.value.empty();
    if (!is_anon_container && (!info.role.empty() || !info.title.empty() || !info.value.empty())) {
        out_nodes.push_back(std::move(info));
    }
    if (depth >= max_depth || static_cast<int>(out_nodes.size()) >= max_nodes) return;

    CFTypeRef children_ref = nullptr;
    if (AXUIElementCopyAttributeValue(el, kAXChildrenAttribute, &children_ref) != kAXErrorSuccess || !children_ref) {
        return;
    }
    if (CFGetTypeID(children_ref) == CFArrayGetTypeID()) {
        CFArrayRef arr = reinterpret_cast<CFArrayRef>(children_ref);
        CFIndex n = CFArrayGetCount(arr);
        for (CFIndex i = 0; i < n && static_cast<int>(out_nodes.size()) < max_nodes; ++i) {
            AXUIElementRef child = reinterpret_cast<AXUIElementRef>(const_cast<void*>(CFArrayGetValueAtIndex(arr, i)));
            traverse_ax(child, depth + 1, max_depth, max_nodes, out_nodes);
        }
    }
    CFRelease(children_ref);
}

bool capture_via_sck(CGDirectDisplayID target_id, RgbaImage& out_img, std::string& err_out) {
    if (@available(macOS 14.0, *)) {
        __block bool done = false;
        __block bool ok = false;
        __block std::string local_err;
        __block CGImageRef captured = nullptr;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);

        [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                   onScreenWindowsOnly:YES
                                                     completionHandler:^(SCShareableContent* content, NSError* error) {
            if (error || !content || content.displays.count == 0) {
                const char* desc = error ? error.localizedDescription.UTF8String : nullptr;
                local_err = error ? std::string(desc ? desc : "SCShareableContent failed")
                                  : "No shareable displays returned by ScreenCaptureKit";
                done = true;
                dispatch_semaphore_signal(sem);
                return;
            }
            SCDisplay* chosen = nil;
            for (SCDisplay* d in content.displays) {
                if (d.displayID == target_id) {
                    chosen = d;
                    break;
                }
            }
            if (!chosen) chosen = content.displays.firstObject;

            SCContentFilter* filter = [[SCContentFilter alloc] initWithDisplay:chosen excludingWindows:@[]];
            SCStreamConfiguration* cfg = [[SCStreamConfiguration alloc] init];
            CGDisplayModeRef mode = CGDisplayCopyDisplayMode(chosen.displayID);
            if (mode) {
                cfg.width = CGDisplayModeGetPixelWidth(mode);
                cfg.height = CGDisplayModeGetPixelHeight(mode);
                CGDisplayModeRelease(mode);
            } else {
                cfg.width = chosen.width;
                cfg.height = chosen.height;
            }
            cfg.showsCursor = NO;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;

            [SCScreenshotManager captureImageWithFilter:filter
                                          configuration:cfg
                                      completionHandler:^(CGImageRef img, NSError* cap_err) {
                if (cap_err || !img) {
                    const char* desc = cap_err ? cap_err.localizedDescription.UTF8String : nullptr;
                    local_err = cap_err ? std::string(desc ? desc : "SCScreenshotManager failed")
                                        : "SCScreenshotManager returned null image";
                } else {
                    captured = CGImageRetain(img);
                    ok = true;
                }
                done = true;
                dispatch_semaphore_signal(sem);
            }];
        }];

        // Wait up to 8 seconds (never blocks AppKit main queue since bridge runs on GCD worker).
        dispatch_time_t timeout = dispatch_time(DISPATCH_TIME_NOW, 8LL * NSEC_PER_SEC);
        if (dispatch_semaphore_wait(sem, timeout) != 0 || !done) {
            err_out = "ScreenCaptureKit capture timed out (check Screen Recording permission)";
            return false;
        }
        if (!ok || !captured) {
            err_out = local_err.empty() ? "ScreenCaptureKit capture failed" : local_err;
            return false;
        }
        bool converted = cgimage_to_rgba(captured, out_img);
        CGImageRelease(captured);
        if (!converted) {
            err_out = "Failed to convert captured CGImage to RGBA";
            return false;
        }
        return true;
    }
    err_out = "ScreenCaptureKit SCScreenshotManager requires macOS 14+";
    return false;
}

bool capture_via_legacy_cgdisplay(CGDirectDisplayID target_id, RgbaImage& out_img, std::string& err_out) {
    using LegacyFn = CGImageRef (*)(CGDirectDisplayID);
    void* sym = dlsym(RTLD_DEFAULT, "CGDisplayCreateImage");
    if (!sym) {
        err_out = "Legacy CGDisplayCreateImage symbol unavailable on this macOS version";
        return false;
    }
    auto fn = reinterpret_cast<LegacyFn>(sym);
    CGImageRef img = fn(target_id);
    if (!img) {
        err_out = "CGDisplayCreateImage returned null (check Screen Recording permission)";
        return false;
    }
    bool ok = cgimage_to_rgba(img, out_img);
    CGImageRelease(img);
    if (!ok) {
        err_out = "Failed to convert legacy CGDisplay image to RGBA";
        return false;
    }
    return true;
}

} // namespace

std::vector<DisplayInfo> list_displays() {
    std::vector<DisplayInfo> out;
    uint32_t count = 0;
    if (CGGetActiveDisplayList(0, nullptr, &count) != kCGErrorSuccess || count == 0) {
        return out;
    }
    std::vector<CGDirectDisplayID> ids(count);
    if (CGGetActiveDisplayList(count, ids.data(), &count) != kCGErrorSuccess) {
        return out;
    }
    CGDirectDisplayID main_id = CGMainDisplayID();
    for (uint32_t i = 0; i < count; ++i) {
        CGDirectDisplayID did = ids[i];
        CGRect bounds = CGDisplayBounds(did);
        DisplayInfo di;
        di.index = static_cast<int>(i);
        di.os_id = static_cast<uint64_t>(did);
        di.is_primary = (did == main_id);
        di.name = di.is_primary ? "Primary Display" : ("Display " + std::to_string(i + 1));
        di.logical_x = static_cast<int>(std::lround(bounds.origin.x));
        di.logical_y = static_cast<int>(std::lround(bounds.origin.y));
        di.logical_width = std::max(1, static_cast<int>(std::lround(bounds.size.width)));
        di.logical_height = std::max(1, static_cast<int>(std::lround(bounds.size.height)));
        di.pixel_width = di.logical_width;
        di.pixel_height = di.logical_height;
        CGDisplayModeRef mode = CGDisplayCopyDisplayMode(did);
        if (mode) {
            di.pixel_width = std::max(1, static_cast<int>(CGDisplayModeGetPixelWidth(mode)));
            di.pixel_height = std::max(1, static_cast<int>(CGDisplayModeGetPixelHeight(mode)));
            CGDisplayModeRelease(mode);
        }
        di.scale_factor = static_cast<double>(di.pixel_width) / static_cast<double>(di.logical_width);
        out.push_back(std::move(di));
    }
    return out;
}

PlatformStatus query_status(bool request_permissions) {
    PlatformStatus st;
    st.os_name = "macOS";
    if (@available(macOS 14.0, *)) {
        st.backend = "ScreenCaptureKit+CGEvent+AXUIElement";
    } else {
        st.backend = "CGDisplay+CGEvent+AXUIElement";
    }

    bool sr = CGPreflightScreenCaptureAccess();
    if (!sr && request_permissions) {
        sr = CGRequestScreenCaptureAccess();
    }
    bool ax = AXIsProcessTrusted();
    if (!ax && request_permissions) {
        NSDictionary* opts = @{(__bridge NSString*)kAXTrustedCheckOptionPrompt: @YES};
        ax = AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
    }

    st.screen_recording_granted = sr;
    st.accessibility_granted = ax;
    st.screen_capture_available = sr;
    st.input_injection_available = ax;
    st.window_inspection_available = true;
    st.ax_tree_available = ax;
    st.displays = list_displays();

    if (!sr || !ax) {
        st.permission_hint =
            "Grant Screen Recording and Accessibility permissions to Phollama in "
            "System Settings -> Privacy & Security (restart the app after granting Screen Recording).";
    }
    return st;
}

bool capture_display_rgba(int display_index,
                          bool request_permissions,
                          RgbaImage& out_img,
                          DisplayInfo& out_display,
                          std::string& err_out) {
    if (!CGPreflightScreenCaptureAccess()) {
        if (request_permissions) {
            CGRequestScreenCaptureAccess();
        }
        if (!CGPreflightScreenCaptureAccess()) {
            err_out = "Screen Recording permission is not granted. Enable Phollama in System Settings -> Privacy & Security -> Screen Recording.";
            return false;
        }
    }
    auto displays = list_displays();
    if (displays.empty()) {
        err_out = "No active macOS displays found";
        return false;
    }
    if (display_index < 0 || display_index >= static_cast<int>(displays.size())) {
        err_out = "Display index out of range: " + std::to_string(display_index);
        return false;
    }
    out_display = displays[static_cast<size_t>(display_index)];
    CGDirectDisplayID did = static_cast<CGDirectDisplayID>(out_display.os_id);

    if (@available(macOS 14.0, *)) {
        if (capture_via_sck(did, out_img, err_out)) {
            return true;
        }
        // Fallback only if legacy symbol is present on macOS < 15.
        std::string legacy_err;
        if (capture_via_legacy_cgdisplay(did, out_img, legacy_err)) {
            err_out.clear();
            return true;
        }
        return false;
    }
    return capture_via_legacy_cgdisplay(did, out_img, err_out);
}

bool get_cursor_position(ScreenPoint& out_pt, std::string& err_out) {
    CGEventRef ev = CGEventCreate(nullptr);
    if (!ev) {
        err_out = "CGEventCreate failed";
        return false;
    }
    CGPoint pt = CGEventGetLocation(ev);
    CFRelease(ev);
    out_pt.x = static_cast<int>(std::lround(pt.x));
    out_pt.y = static_cast<int>(std::lround(pt.y));
    return true;
}

bool is_emergency_hotkey_pressed() {
    CGEventFlags flags = CGEventSourceFlagsState(kCGEventSourceStateHIDSystemState);
    bool cmd = (flags & kCGEventFlagMaskCommand) != 0;
    bool shift = (flags & kCGEventFlagMaskShift) != 0;
    bool esc = CGEventSourceKeyState(kCGEventSourceStateHIDSystemState, kVK_Escape);
    return cmd && shift && esc;
}

bool mouse_move(int x, int y, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for mouse control.";
        return false;
    }
    ScreenPoint cur{x, y};
    std::string gerr;
    if (get_cursor_position(cur, gerr)) {
        int dx = x - cur.x;
        int dy = y - cur.y;
        if (dx * dx + dy * dy > 24 * 24) {
            constexpr int kSteps = 6;
            for (int i = 1; i < kSteps; ++i) {
                double t = static_cast<double>(i) / static_cast<double>(kSteps);
                double ix = cur.x + dx * t;
                double iy = cur.y + dy * t;
                CGEventRef step = CGEventCreateMouseEvent(nullptr, kCGEventMouseMoved, CGPointMake(ix, iy), kCGMouseButtonLeft);
                if (step) {
                    CGEventPost(kCGHIDEventTap, step);
                    CFRelease(step);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(12));
            }
        }
    }
    CGEventRef ev = CGEventCreateMouseEvent(nullptr, kCGEventMouseMoved, CGPointMake(x, y), kCGMouseButtonLeft);
    if (!ev) {
        err_out = "Failed to create CGEventMouseMoved";
        return false;
    }
    CGEventPost(kCGHIDEventTap, ev);
    CFRelease(ev);
    return true;
}

bool mouse_button_down(int x, int y, int button, int click_count, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for mouse control.";
        return false;
    }
    CGEventRef ev = CGEventCreateMouseEvent(nullptr, to_cg_down_type(button), CGPointMake(x, y), to_cg_button(button));
    if (!ev) {
        err_out = "Failed to create mouse down event";
        return false;
    }
    CGEventSetIntegerValueField(ev, kCGMouseEventClickState, std::max(1, click_count));
    CGEventPost(kCGHIDEventTap, ev);
    CFRelease(ev);
    return true;
}

bool mouse_button_up(int x, int y, int button, int click_count, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for mouse control.";
        return false;
    }
    CGEventRef ev = CGEventCreateMouseEvent(nullptr, to_cg_up_type(button), CGPointMake(x, y), to_cg_button(button));
    if (!ev) {
        err_out = "Failed to create mouse up event";
        return false;
    }
    CGEventSetIntegerValueField(ev, kCGMouseEventClickState, std::max(1, click_count));
    CGEventPost(kCGHIDEventTap, ev);
    CFRelease(ev);
    return true;
}

void activate_pid_via_ax(pid_t pid) {
    if (pid <= 0) return;
    NSRunningApplication* app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
    if (app) {
        [app activateWithOptions:static_cast<NSApplicationActivationOptions>(0)];
    }
    if (AXIsProcessTrusted()) {
        AXUIElementRef ax_app = AXUIElementCreateApplication(pid);
        if (ax_app) {
            AXUIElementSetAttributeValue(ax_app, kAXFrontmostAttribute, kCFBooleanTrue);
            CFTypeRef wins_ref = nullptr;
            if (AXUIElementCopyAttributeValue(ax_app, kAXWindowsAttribute, &wins_ref) == kAXErrorSuccess && wins_ref) {
                if (CFGetTypeID(wins_ref) == CFArrayGetTypeID() && CFArrayGetCount(reinterpret_cast<CFArrayRef>(wins_ref)) > 0) {
                    AXUIElementRef w0 = reinterpret_cast<AXUIElementRef>(const_cast<void*>(CFArrayGetValueAtIndex(reinterpret_cast<CFArrayRef>(wins_ref), 0)));
                    if (w0) {
                        AXUIElementPerformAction(w0, kAXRaiseAction);
                        AXUIElementSetAttributeValue(w0, kAXMainAttribute, kCFBooleanTrue);
                    }
                }
                CFRelease(wins_ref);
            }
            CFRelease(ax_app);
        }
    }
}

pid_t query_live_frontmost_pid() {
    // 1. Synchronous Accessibility IPC to HIServices (no NSRunLoop dependency).
    if (AXIsProcessTrusted()) {
        AXUIElementRef sys = AXUIElementCreateSystemWide();
        if (sys) {
            CFTypeRef focused_app = nullptr;
            if (AXUIElementCopyAttributeValue(sys, kAXFocusedApplicationAttribute, &focused_app) == kAXErrorSuccess &&
                focused_app) {
                pid_t pid = 0;
                if (AXUIElementGetPid(reinterpret_cast<AXUIElementRef>(focused_app), &pid) == kAXErrorSuccess &&
                    pid > 0) {
                    CFRelease(focused_app);
                    CFRelease(sys);
                    return pid;
                }
                CFRelease(focused_app);
            }
            CFRelease(sys);
        }
    }
    // 2. Fallback: topmost on-screen layer-0 window in WindowServer z-order.
    CFArrayRef list = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID);
    if (list) {
        CFIndex n = CFArrayGetCount(list);
        for (CFIndex i = 0; i < n; ++i) {
            CFDictionaryRef dict = reinterpret_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, i));
            if (!dict) continue;
            int layer = 0;
            CFNumberRef layer_num = reinterpret_cast<CFNumberRef>(CFDictionaryGetValue(dict, kCGWindowLayer));
            if (layer_num) CFNumberGetValue(layer_num, kCFNumberIntType, &layer);
            if (layer != 0) continue;
            CFDictionaryRef bdict = reinterpret_cast<CFDictionaryRef>(CFDictionaryGetValue(dict, kCGWindowBounds));
            CGRect rect = CGRectZero;
            if (bdict) CGRectMakeWithDictionaryRepresentation(bdict, &rect);
            if (rect.size.width < 20 || rect.size.height < 20) continue;
            int64_t pid = 0;
            CFNumberRef pid_num = reinterpret_cast<CFNumberRef>(CFDictionaryGetValue(dict, kCGWindowOwnerPID));
            if (pid_num) CFNumberGetValue(pid_num, kCFNumberSInt64Type, &pid);
            if (pid > 0) {
                CFRelease(list);
                return static_cast<pid_t>(pid);
            }
        }
        CFRelease(list);
    }
    // 3. Final fallback: cached AppKit frontmostApplication.
    NSRunningApplication* front = NSWorkspace.sharedWorkspace.frontmostApplication;
    return front ? front.processIdentifier : -1;
}

bool mouse_click(int x, int y, int button, int click_count, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for mouse control.";
        return false;
    }
    std::string lerr;
    auto wins = list_windows(false, 60, lerr);
    pid_t front_pid = query_live_frontmost_pid();
    for (const auto& w : wins) {
        if (x >= w.screen_bounds.x && x < w.screen_bounds.x + w.screen_bounds.width &&
            y >= w.screen_bounds.y && y < w.screen_bounds.y + w.screen_bounds.height) {
            if (static_cast<pid_t>(w.pid) != front_pid) {
                activate_pid_via_ax(static_cast<pid_t>(w.pid));
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            break;
        }
    }
    mouse_move(x, y, err_out);
    int n = std::clamp(click_count, 1, 3);
    for (int i = 1; i <= n; ++i) {
        if (!mouse_button_down(x, y, button, i, err_out)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        if (!mouse_button_up(x, y, button, i, err_out)) return false;
        if (i < n) std::this_thread::sleep_for(std::chrono::milliseconds(35));
    }
    return true;
}

bool mouse_drag(int start_x,
                int start_y,
                int end_x,
                int end_y,
                int button,
                int duration_ms,
                std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for mouse drag.";
        return false;
    }
    if (!mouse_move(start_x, start_y, err_out)) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (!mouse_button_down(start_x, start_y, button, 1, err_out)) return false;
    int steps = std::clamp(duration_ms / 16, 4, 40);
    int step_ms = std::max(5, duration_ms / steps);
    for (int i = 1; i <= steps; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(steps);
        double cx = start_x + (end_x - start_x) * t;
        double cy = start_y + (end_y - start_y) * t;
        CGEventRef drag = CGEventCreateMouseEvent(nullptr, to_cg_drag_type(button), CGPointMake(cx, cy), to_cg_button(button));
        if (drag) {
            CGEventPost(kCGHIDEventTap, drag);
            CFRelease(drag);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    }
    return mouse_button_up(end_x, end_y, button, 1, err_out);
}

bool mouse_scroll(int x, int y, int delta_x, int delta_y, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for scrolling.";
        return false;
    }
    mouse_move(x, y, err_out);
    CGEventRef ev = CGEventCreateScrollWheelEvent(nullptr, kCGScrollEventUnitLine, 2, delta_y, delta_x);
    if (!ev) {
        err_out = "Failed to create scroll wheel event";
        return false;
    }
    CGEventPost(kCGHIDEventTap, ev);
    CFRelease(ev);
    return true;
}

bool type_text(const std::string& utf8_text, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for keyboard typing.";
        return false;
    }
    NSString* ns = [[NSString alloc] initWithBytes:utf8_text.data()
                                            length:utf8_text.size()
                                          encoding:NSUTF8StringEncoding];
    if (!ns) {
        err_out = "Invalid UTF-8 text";
        return false;
    }
    NSUInteger len = ns.length;
    constexpr NSUInteger kChunk = 20;
    for (NSUInteger i = 0; i < len; i += kChunk) {
        NSUInteger take = std::min<NSUInteger>(kChunk, len - i);
        UniChar buf[kChunk];
        [ns getCharacters:buf range:NSMakeRange(i, take)];
        CGEventRef down = CGEventCreateKeyboardEvent(nullptr, 0, true);
        CGEventRef up = CGEventCreateKeyboardEvent(nullptr, 0, false);
        if (down && up) {
            CGEventKeyboardSetUnicodeString(down, static_cast<UniCharCount>(take), buf);
            CGEventKeyboardSetUnicodeString(up, static_cast<UniCharCount>(take), buf);
            CGEventPost(kCGHIDEventTap, down);
            CGEventPost(kCGHIDEventTap, up);
        }
        if (down) CFRelease(down);
        if (up) CFRelease(up);
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    return true;
}

bool press_key_combo(const std::string& combo, std::string& err_out) {
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required for keyboard shortcuts.";
        return false;
    }
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= combo.size()) {
        size_t plus = combo.find('+', start);
        std::string tok = (plus == std::string::npos) ? combo.substr(start) : combo.substr(start, plus - start);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        if (!tok.empty()) parts.push_back(tok);
        if (plus == std::string::npos) break;
        start = plus + 1;
    }
    if (parts.empty()) {
        err_out = "Empty key combo";
        return false;
    }

    CGEventFlags flags = 0;
    std::string main_key;
    for (const auto& p : parts) {
        std::string lp = to_lower_ascii(p);
        if (lp == "cmd" || lp == "command" || lp == "super" || lp == "meta" || lp == "win") {
            flags |= kCGEventFlagMaskCommand;
        } else if (lp == "ctrl" || lp == "control") {
            flags |= kCGEventFlagMaskControl;
        } else if (lp == "alt" || lp == "opt" || lp == "option") {
            flags |= kCGEventFlagMaskAlternate;
        } else if (lp == "shift") {
            flags |= kCGEventFlagMaskShift;
        } else {
            main_key = p;
        }
    }
    if (main_key.empty()) {
        err_out = "Key combo must include a non-modifier key: " + combo;
        return false;
    }

    CGKeyCode kc = 0;
    bool needs_shift = false;
    if (!lookup_keycode_macos(main_key, kc, needs_shift)) {
        err_out = "Unsupported key name on macOS: " + main_key;
        return false;
    }
    if (needs_shift) flags |= kCGEventFlagMaskShift;

    CGEventRef down = CGEventCreateKeyboardEvent(nullptr, kc, true);
    CGEventRef up = CGEventCreateKeyboardEvent(nullptr, kc, false);
    if (!down || !up) {
        if (down) CFRelease(down);
        if (up) CFRelease(up);
        err_out = "Failed to create CGEvent keyboard event";
        return false;
    }
    CGEventSetFlags(down, flags);
    CGEventSetFlags(up, flags);
    CGEventPost(kCGHIDEventTap, down);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    CGEventPost(kCGHIDEventTap, up);
    CFRelease(down);
    CFRelease(up);
    return true;
}

std::vector<WindowInfo> list_windows(bool include_minimized, int max_windows, std::string& err_out) {
    (void)err_out;
    std::vector<WindowInfo> out;
    CGWindowListOption opts = kCGWindowListExcludeDesktopElements;
    if (!include_minimized) opts |= kCGWindowListOptionOnScreenOnly;

    CFArrayRef list = CGWindowListCopyWindowInfo(opts, kCGNullWindowID);
    if (!list) return out;

    pid_t front_pid = query_live_frontmost_pid();

    CFIndex n = CFArrayGetCount(list);
    for (CFIndex i = 0; i < n && static_cast<int>(out.size()) < max_windows; ++i) {
        CFDictionaryRef dict = reinterpret_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(list, i));
        if (!dict) continue;

        int layer = 0;
        CFNumberRef layer_num = reinterpret_cast<CFNumberRef>(CFDictionaryGetValue(dict, kCGWindowLayer));
        if (layer_num) CFNumberGetValue(layer_num, kCFNumberIntType, &layer);
        if (layer != 0) continue;

        CFDictionaryRef bdict = reinterpret_cast<CFDictionaryRef>(CFDictionaryGetValue(dict, kCGWindowBounds));
        CGRect rect = CGRectZero;
        if (bdict) CGRectMakeWithDictionaryRepresentation(bdict, &rect);
        if (rect.size.width < 20 || rect.size.height < 20) continue;

        WindowInfo wi;
        int64_t wid = 0;
        CFNumberRef wid_num = reinterpret_cast<CFNumberRef>(CFDictionaryGetValue(dict, kCGWindowNumber));
        if (wid_num) CFNumberGetValue(wid_num, kCFNumberSInt64Type, &wid);
        wi.window_id = static_cast<uint64_t>(std::max<int64_t>(0, wid));

        int64_t pid = 0;
        CFNumberRef pid_num = reinterpret_cast<CFNumberRef>(CFDictionaryGetValue(dict, kCGWindowOwnerPID));
        if (pid_num) CFNumberGetValue(pid_num, kCFNumberSInt64Type, &pid);
        wi.pid = pid;
        wi.is_active = (pid == static_cast<int64_t>(front_pid));

        CFStringRef owner = reinterpret_cast<CFStringRef>(CFDictionaryGetValue(dict, kCGWindowOwnerName));
        wi.app_name = cfstring_to_utf8(owner);
        CFStringRef title = reinterpret_cast<CFStringRef>(CFDictionaryGetValue(dict, kCGWindowName));
        wi.title = cfstring_to_utf8(title);

        bool is_onscreen = true;
        CFBooleanRef onscreen_ref = reinterpret_cast<CFBooleanRef>(CFDictionaryGetValue(dict, kCGWindowIsOnscreen));
        if (onscreen_ref && CFGetTypeID(onscreen_ref) == CFBooleanGetTypeID()) {
            is_onscreen = CFBooleanGetValue(onscreen_ref);
        } else if (include_minimized) {
            is_onscreen = false;
        }
        if (!is_onscreen) {
            NSRunningApplication* owner_app =
                [NSRunningApplication runningApplicationWithProcessIdentifier:static_cast<pid_t>(pid)];
            if (!owner_app || owner_app.activationPolicy != NSApplicationActivationPolicyRegular || wi.title.empty()) {
                continue;
            }
        }

        wi.screen_bounds = {
            static_cast<int>(std::lround(rect.origin.x)),
            static_cast<int>(std::lround(rect.origin.y)),
            static_cast<int>(std::lround(rect.size.width)),
            static_cast<int>(std::lround(rect.size.height)),
        };
        out.push_back(std::move(wi));
    }
    CFRelease(list);
    return out;
}

bool focus_window(uint64_t window_id,
                  int64_t pid,
                  const std::string& app_or_title_substr,
                  WindowInfo& out_window,
                  std::string& err_out) {
    std::string lerr;
    auto wins = list_windows(true, 200, lerr);
    std::string q = to_lower_ascii(app_or_title_substr);
    bool found = false;
    for (const auto& w : wins) {
        if (window_id != 0 && w.window_id == window_id) {
            out_window = w;
            found = true;
            break;
        }
        if (pid != 0 && w.pid == pid) {
            out_window = w;
            found = true;
            break;
        }
        if (!q.empty()) {
            if (to_lower_ascii(w.app_name).find(q) != std::string::npos ||
                to_lower_ascii(w.title).find(q) != std::string::npos) {
                out_window = w;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        err_out = "No matching window found";
        return false;
    }
    activate_pid_via_ax(static_cast<pid_t>(out_window.pid));
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    out_window.is_active = true;
    return true;
}

std::vector<AxNodeInfo> inspect_ax_tree(int64_t pid,
                                        uint64_t window_id,
                                        int max_depth,
                                        int max_nodes,
                                        std::string& err_out) {
    std::vector<AxNodeInfo> out;
    if (!AXIsProcessTrusted()) {
        err_out = "Accessibility permission is required to inspect the UI tree.";
        return out;
    }
    pid_t target_pid = static_cast<pid_t>(pid);
    if (target_pid <= 0 && window_id != 0) {
        std::string lerr;
        for (const auto& w : list_windows(true, 200, lerr)) {
            if (w.window_id == window_id && w.pid > 0) {
                target_pid = static_cast<pid_t>(w.pid);
                break;
            }
        }
    }
    if (target_pid <= 0) {
        target_pid = query_live_frontmost_pid();
    }
    if (target_pid <= 0) {
        err_out = "No frontmost application found";
        return out;
    }
    AXUIElementRef app_el = AXUIElementCreateApplication(target_pid);
    if (!app_el) {
        err_out = "AXUIElementCreateApplication failed for PID " + std::to_string(target_pid);
        return out;
    }
    traverse_ax(app_el, 0, max_depth, max_nodes, out);
    CFRelease(app_el);
    return out;
}

} // namespace phollama::computer_use::platform
