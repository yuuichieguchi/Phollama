#include "phollama/computer_use_platform.hpp"

#include <windows.h>
#include <objbase.h>
#include <psapi.h>
#include <uiautomation.h>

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

void ensure_dpi_awareness() {
    static bool done = false;
    if (done) return;
    done = true;
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    if (!user32) return;
    using SetDpiCtxFn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    auto fn = reinterpret_cast<SetDpiCtxFn>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"));
    if (fn) {
        fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string bstr_to_utf8(BSTR b) {
    if (!b) return {};
    std::wstring w(b, SysStringLen(b));
    return wide_to_utf8(w);
}

struct ScopedBstr {
    BSTR val = nullptr;
    ~ScopedBstr() {
        if (val) SysFreeString(val);
    }
};

struct MonitorEnumCtx {
    std::vector<DisplayInfo> displays;
};

BOOL CALLBACK monitor_enum_cb(HMONITOR hmon, HDC, LPRECT, LPARAM data) {
    auto* ctx = reinterpret_cast<MonitorEnumCtx*>(data);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (!GetMonitorInfoW(hmon, &mi)) return TRUE;

    DisplayInfo di;
    di.index = static_cast<int>(ctx->displays.size());
    di.os_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hmon));
    di.name = wide_to_utf8(mi.szDevice);
    di.is_primary = (mi.dwFlags & MONITORINFOF_PRIMARY) != 0;
    di.logical_x = mi.rcMonitor.left;
    di.logical_y = mi.rcMonitor.top;
    di.logical_width = std::max<int>(1, mi.rcMonitor.right - mi.rcMonitor.left);
    di.logical_height = std::max<int>(1, mi.rcMonitor.bottom - mi.rcMonitor.top);
    di.pixel_width = di.logical_width;
    di.pixel_height = di.logical_height;
    di.scale_factor = 1.0;

    HMODULE shcore = LoadLibraryW(L"shcore.dll");
    if (shcore) {
        using GetDpiFn = HRESULT(WINAPI*)(HMONITOR, int, UINT*, UINT*);
        auto fn = reinterpret_cast<GetDpiFn>(GetProcAddress(shcore, "GetDpiForMonitor"));
        if (fn) {
            UINT dpix = 96, dpiy = 96;
            if (SUCCEEDED(fn(hmon, 0, &dpix, &dpiy)) && dpix > 0) {
                di.scale_factor = static_cast<double>(dpix) / 96.0;
            }
        }
        FreeLibrary(shcore);
    }
    ctx->displays.push_back(std::move(di));
    return TRUE;
}

void to_virtual_desktop_abs(int x, int y, LONG& abs_x, LONG& abs_y) {
    int vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
    int vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
    int vw = std::max(1, GetSystemMetrics(SM_CXVIRTUALSCREEN));
    int vh = std::max(1, GetSystemMetrics(SM_CYVIRTUALSCREEN));
    double nx = static_cast<double>(x - vx) / static_cast<double>(std::max(1, vw - 1));
    double ny = static_cast<double>(y - vy) / static_cast<double>(std::max(1, vh - 1));
    nx = std::clamp(nx, 0.0, 1.0);
    ny = std::clamp(ny, 0.0, 1.0);
    abs_x = static_cast<LONG>(std::lround(nx * 65535.0));
    abs_y = static_cast<LONG>(std::lround(ny * 65535.0));
}

DWORD btn_down_flag(int button) {
    if (button == 1) return MOUSEEVENTF_RIGHTDOWN;
    if (button == 2) return MOUSEEVENTF_MIDDLEDOWN;
    return MOUSEEVENTF_LEFTDOWN;
}

DWORD btn_up_flag(int button) {
    if (button == 1) return MOUSEEVENTF_RIGHTUP;
    if (button == 2) return MOUSEEVENTF_MIDDLEUP;
    return MOUSEEVENTF_LEFTUP;
}

bool lookup_vk_windows(const std::string& token_in, WORD& vk_out, bool& extended_out, bool& shift_out) {
    std::string k = to_lower_ascii(token_in);
    extended_out = false;
    shift_out = false;

    if (k == "return" || k == "enter") { vk_out = VK_RETURN; return true; }
    if (k == "tab") { vk_out = VK_TAB; return true; }
    if (k == "space" || k == " ") { vk_out = VK_SPACE; return true; }
    if (k == "backspace" || k == "bksp") { vk_out = VK_BACK; return true; }
    if (k == "delete" || k == "del" || k == "forwarddelete") { vk_out = VK_DELETE; extended_out = true; return true; }
    if (k == "escape" || k == "esc") { vk_out = VK_ESCAPE; return true; }
    if (k == "left" || k == "arrowleft") { vk_out = VK_LEFT; extended_out = true; return true; }
    if (k == "right" || k == "arrowright") { vk_out = VK_RIGHT; extended_out = true; return true; }
    if (k == "up" || k == "arrowup") { vk_out = VK_UP; extended_out = true; return true; }
    if (k == "down" || k == "arrowdown") { vk_out = VK_DOWN; extended_out = true; return true; }
    if (k == "home") { vk_out = VK_HOME; extended_out = true; return true; }
    if (k == "end") { vk_out = VK_END; extended_out = true; return true; }
    if (k == "pageup" || k == "pgup") { vk_out = VK_PRIOR; extended_out = true; return true; }
    if (k == "pagedown" || k == "pgdn") { vk_out = VK_NEXT; extended_out = true; return true; }
    if (k == "insert" || k == "ins") { vk_out = VK_INSERT; extended_out = true; return true; }
    if (k.size() >= 2 && k[0] == 'f') {
        int fn = std::atoi(k.c_str() + 1);
        if (fn >= 1 && fn <= 24) {
            vk_out = static_cast<WORD>(VK_F1 + (fn - 1));
            return true;
        }
    }
    if (k.size() == 1) {
        unsigned char c = static_cast<unsigned char>(k[0]);
        if (c >= 'a' && c <= 'z') {
            vk_out = static_cast<WORD>('A' + (c - 'a'));
            return true;
        }
        if (c >= '0' && c <= '9') {
            vk_out = static_cast<WORD>(c);
            return true;
        }
        SHORT s = VkKeyScanW(static_cast<WCHAR>(c));
        if (s != -1) {
            vk_out = static_cast<WORD>(s & 0xFF);
            shift_out = ((s >> 8) & 1) != 0;
            return true;
        }
    }
    return false;
}

std::string process_image_name(DWORD pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return {};
    wchar_t buf[MAX_PATH] = {};
    DWORD sz = MAX_PATH;
    std::string out;
    if (QueryFullProcessImageNameW(h, 0, buf, &sz) && sz > 0) {
        std::wstring full(buf, sz);
        size_t slash = full.find_last_of(L"\\/");
        out = wide_to_utf8((slash == std::wstring::npos) ? full : full.substr(slash + 1));
    }
    CloseHandle(h);
    return out;
}

struct WindowEnumCtx {
    std::vector<WindowInfo> wins;
    bool include_minimized = false;
    int max_windows = 50;
    HWND fg = nullptr;
};

BOOL CALLBACK window_enum_cb(HWND hwnd, LPARAM data) {
    auto* ctx = reinterpret_cast<WindowEnumCtx*>(data);
    if (static_cast<int>(ctx->wins.size()) >= ctx->max_windows) return FALSE;
    if (!IsWindowVisible(hwnd)) return TRUE;
    if (!ctx->include_minimized && IsIconic(hwnd)) return TRUE;

    LONG_PTR ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
    if (ex & WS_EX_TOOLWINDOW) return TRUE;

    int tlen = GetWindowTextLengthW(hwnd);
    if (tlen <= 0) return TRUE;
    std::wstring wtitle(static_cast<size_t>(tlen + 1), L'\0');
    GetWindowTextW(hwnd, wtitle.data(), tlen + 1);
    wtitle.resize(std::wcslen(wtitle.c_str()));

    RECT r{};
    if (!GetWindowRect(hwnd, &r)) return TRUE;
    int rw = r.right - r.left;
    int rh = r.bottom - r.top;
    if (rw < 20 || rh < 20) return TRUE;

    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);

    WindowInfo wi;
    wi.window_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hwnd));
    wi.pid = static_cast<int64_t>(pid);
    wi.app_name = process_image_name(pid);
    wi.title = wide_to_utf8(wtitle);
    wi.screen_bounds = {r.left, r.top, rw, rh};
    wi.is_active = (hwnd == ctx->fg);
    ctx->wins.push_back(std::move(wi));
    return TRUE;
}

void traverse_uia(IUIAutomation* uia,
                  IUIAutomationTreeWalker* walker,
                  IUIAutomationElement* el,
                  int depth,
                  int max_depth,
                  int max_nodes,
                  std::vector<AxNodeInfo>& out) {
    if (!el || depth > max_depth || static_cast<int>(out.size()) >= max_nodes) return;

    AxNodeInfo info;
    info.depth = depth;
    {
        ScopedBstr s;
        if (SUCCEEDED(el->get_CurrentLocalizedControlType(&s.val))) info.role = bstr_to_utf8(s.val);
    }
    {
        ScopedBstr s;
        if (SUCCEEDED(el->get_CurrentName(&s.val))) info.title = bstr_to_utf8(s.val);
    }
    {
        ScopedBstr s;
        if (SUCCEEDED(el->get_CurrentAutomationId(&s.val))) info.automation_id = bstr_to_utf8(s.val);
    }
    {
        ScopedBstr s;
        if (SUCCEEDED(el->get_CurrentHelpText(&s.val))) info.description = bstr_to_utf8(s.val);
    }
    {
        BOOL en = TRUE;
        if (SUCCEEDED(el->get_CurrentIsEnabled(&en))) info.enabled = (en != FALSE);
        BOOL foc = FALSE;
        if (SUCCEEDED(el->get_CurrentHasKeyboardFocus(&foc))) info.focused = (foc != FALSE);
    }
    {
        RECT br{};
        if (SUCCEEDED(el->get_CurrentBoundingRectangle(&br)) && br.right > br.left && br.bottom > br.top) {
            info.has_bounds = true;
            info.screen_bounds = {br.left, br.top, br.right - br.left, br.bottom - br.top};
        }
    }
    if (!info.role.empty() || !info.title.empty() || !info.automation_id.empty()) {
        out.push_back(std::move(info));
    }
    if (depth >= max_depth || static_cast<int>(out.size()) >= max_nodes) return;

    IUIAutomationElement* child = nullptr;
    if (SUCCEEDED(walker->GetFirstChildElement(el, &child)) && child) {
        while (child && static_cast<int>(out.size()) < max_nodes) {
            traverse_uia(uia, walker, child, depth + 1, max_depth, max_nodes, out);
            IUIAutomationElement* next = nullptr;
            HRESULT hr = walker->GetNextSiblingElement(child, &next);
            child->Release();
            if (FAILED(hr)) break;
            child = next;
        }
        if (child) child->Release();
    }
}

} // namespace

std::vector<DisplayInfo> list_displays() {
    ensure_dpi_awareness();
    MonitorEnumCtx ctx;
    EnumDisplayMonitors(nullptr, nullptr, monitor_enum_cb, reinterpret_cast<LPARAM>(&ctx));
    // Put primary monitor first so index 0 is always primary.
    std::stable_sort(ctx.displays.begin(), ctx.displays.end(), [](const DisplayInfo& a, const DisplayInfo& b) {
        if (a.is_primary != b.is_primary) return a.is_primary;
        return a.index < b.index;
    });
    for (size_t i = 0; i < ctx.displays.size(); ++i) {
        ctx.displays[i].index = static_cast<int>(i);
    }
    return ctx.displays;
}

PlatformStatus query_status(bool) {
    ensure_dpi_awareness();
    PlatformStatus st;
    st.os_name = "Windows";
    st.backend = "GDI+SendInput+UIAutomation";
    st.screen_recording_granted = true;
    st.accessibility_granted = true;
    st.screen_capture_available = true;
    st.input_injection_available = true;
    st.window_inspection_available = true;
    st.ax_tree_available = true;
    st.displays = list_displays();
    return st;
}

bool capture_display_rgba(int display_index,
                          bool,
                          RgbaImage& out_img,
                          DisplayInfo& out_display,
                          std::string& err_out) {
    ensure_dpi_awareness();
    auto displays = list_displays();
    if (displays.empty()) {
        err_out = "No active Windows monitors found";
        return false;
    }
    if (display_index < 0 || display_index >= static_cast<int>(displays.size())) {
        err_out = "Display index out of range: " + std::to_string(display_index);
        return false;
    }
    out_display = displays[static_cast<size_t>(display_index)];
    int w = out_display.logical_width;
    int h = out_display.logical_height;

    HDC screen_dc = GetDC(nullptr);
    if (!screen_dc) {
        err_out = "GetDC(nullptr) failed";
        return false;
    }
    HDC mem_dc = CreateCompatibleDC(screen_dc);
    if (!mem_dc) {
        ReleaseDC(nullptr, screen_dc);
        err_out = "CreateCompatibleDC failed";
        return false;
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = w;
    bmi.bmiHeader.biHeight = -h; // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* bits = nullptr;
    HBITMAP bmp = CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!bmp || !bits) {
        if (bmp) DeleteObject(bmp);
        DeleteDC(mem_dc);
        ReleaseDC(nullptr, screen_dc);
        err_out = "CreateDIBSection failed";
        return false;
    }
    HGDIOBJ old_obj = SelectObject(mem_dc, bmp);
    BOOL blt_ok = BitBlt(mem_dc, 0, 0, w, h, screen_dc, out_display.logical_x, out_display.logical_y,
                         SRCCOPY | CAPTUREBLT);
    if (!blt_ok) {
        SelectObject(mem_dc, old_obj);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        ReleaseDC(nullptr, screen_dc);
        err_out = "BitBlt failed";
        return false;
    }

    CURSORINFO ci{};
    ci.cbSize = sizeof(ci);
    if (GetCursorInfo(&ci) && (ci.flags & CURSOR_SHOWING) && ci.hCursor) {
        ICONINFO ii{};
        int hx = 0, hy = 0;
        if (GetIconInfo(ci.hCursor, &ii)) {
            hx = static_cast<int>(ii.xHotspot);
            hy = static_cast<int>(ii.yHotspot);
            if (ii.hbmMask) DeleteObject(ii.hbmMask);
            if (ii.hbmColor) DeleteObject(ii.hbmColor);
        }
        DrawIconEx(mem_dc,
                   ci.ptScreenPos.x - out_display.logical_x - hx,
                   ci.ptScreenPos.y - out_display.logical_y - hy,
                   ci.hCursor, 0, 0, 0, nullptr, DI_NORMAL);
    }
    GdiFlush();

    out_img.width = w;
    out_img.height = h;
    out_img.pixels.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
    const uint8_t* src = static_cast<const uint8_t*>(bits);
    for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
        // BGRA -> RGBA
        out_img.pixels[i * 4u + 0] = src[i * 4u + 2];
        out_img.pixels[i * 4u + 1] = src[i * 4u + 1];
        out_img.pixels[i * 4u + 2] = src[i * 4u + 0];
        out_img.pixels[i * 4u + 3] = 255;
    }

    SelectObject(mem_dc, old_obj);
    DeleteObject(bmp);
    DeleteDC(mem_dc);
    ReleaseDC(nullptr, screen_dc);
    return true;
}

bool get_cursor_position(ScreenPoint& out_pt, std::string& err_out) {
    ensure_dpi_awareness();
    POINT pt{};
    if (!GetCursorPos(&pt)) {
        err_out = "GetCursorPos failed";
        return false;
    }
    out_pt = {pt.x, pt.y};
    return true;
}

bool is_emergency_hotkey_pressed() {
    // Ctrl+Alt+Escape (never Ctrl+Shift+Escape, which Windows reserves for Task Manager).
    bool ctrl = (GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0;
    bool alt = (GetAsyncKeyState(VK_MENU) & 0x8000) != 0;
    bool esc = (GetAsyncKeyState(VK_ESCAPE) & 0x8000) != 0;
    return ctrl && alt && esc;
}

bool mouse_move(int x, int y, std::string& err_out) {
    ensure_dpi_awareness();
    LONG ax = 0, ay = 0;
    to_virtual_desktop_abs(x, y, ax, ay);
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    inp.mi.dx = ax;
    inp.mi.dy = ay;
    inp.mi.dwFlags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
    if (SendInput(1, &inp, sizeof(INPUT)) != 1) {
        err_out = "SendInput(mouse_move) failed";
        return false;
    }
    return true;
}

bool mouse_button_down(int x, int y, int button, int, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = btn_down_flag(button);
    if (SendInput(1, &inp, sizeof(INPUT)) != 1) {
        err_out = "SendInput(mouse_button_down) failed";
        return false;
    }
    return true;
}

bool mouse_button_up(int x, int y, int button, int, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    INPUT inp{};
    inp.type = INPUT_MOUSE;
    inp.mi.dwFlags = btn_up_flag(button);
    if (SendInput(1, &inp, sizeof(INPUT)) != 1) {
        err_out = "SendInput(mouse_button_up) failed";
        return false;
    }
    return true;
}

bool mouse_click(int x, int y, int button, int click_count, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    int n = std::clamp(click_count, 1, 3);
    for (int i = 0; i < n; ++i) {
        INPUT inps[2]{};
        inps[0].type = INPUT_MOUSE;
        inps[0].mi.dwFlags = btn_down_flag(button);
        inps[1].type = INPUT_MOUSE;
        inps[1].mi.dwFlags = btn_up_flag(button);
        if (SendInput(2, inps, sizeof(INPUT)) != 2) {
            err_out = "SendInput(mouse_click) failed";
            return false;
        }
        if (i + 1 < n) std::this_thread::sleep_for(std::chrono::milliseconds(35));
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
    if (!mouse_button_down(start_x, start_y, button, 1, err_out)) return false;
    int steps = std::clamp(duration_ms / 16, 4, 40);
    int step_ms = std::max(5, duration_ms / steps);
    for (int i = 1; i <= steps; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(steps);
        int cx = static_cast<int>(std::lround(start_x + (end_x - start_x) * t));
        int cy = static_cast<int>(std::lround(start_y + (end_y - start_y) * t));
        mouse_move(cx, cy, err_out);
        std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    }
    return mouse_button_up(end_x, end_y, button, 1, err_out);
}

bool mouse_scroll(int x, int y, int delta_x, int delta_y, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    if (delta_y != 0) {
        INPUT inp{};
        inp.type = INPUT_MOUSE;
        inp.mi.dwFlags = MOUSEEVENTF_WHEEL;
        inp.mi.mouseData = static_cast<DWORD>(delta_y * WHEEL_DELTA);
        if (SendInput(1, &inp, sizeof(INPUT)) != 1) {
            err_out = "SendInput(MOUSEEVENTF_WHEEL) failed";
            return false;
        }
    }
    if (delta_x != 0) {
        INPUT inp{};
        inp.type = INPUT_MOUSE;
        inp.mi.dwFlags = MOUSEEVENTF_HWHEEL;
        inp.mi.mouseData = static_cast<DWORD>(-delta_x * WHEEL_DELTA);
        if (SendInput(1, &inp, sizeof(INPUT)) != 1) {
            err_out = "SendInput(MOUSEEVENTF_HWHEEL) failed";
            return false;
        }
    }
    return true;
}

bool type_text(const std::string& utf8_text, std::string& err_out) {
    std::wstring w = utf8_to_wide(utf8_text);
    if (w.empty() && !utf8_text.empty()) {
        err_out = "Invalid UTF-8 text";
        return false;
    }
    for (wchar_t ch : w) {
        INPUT inps[2]{};
        inps[0].type = INPUT_KEYBOARD;
        inps[0].ki.wScan = static_cast<WORD>(ch);
        inps[0].ki.dwFlags = KEYEVENTF_UNICODE;
        inps[1].type = INPUT_KEYBOARD;
        inps[1].ki.wScan = static_cast<WORD>(ch);
        inps[1].ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
        if (SendInput(2, inps, sizeof(INPUT)) != 2) {
            err_out = "SendInput(KEYEVENTF_UNICODE) failed";
            return false;
        }
    }
    return true;
}

bool press_key_combo(const std::string& combo, std::string& err_out) {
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
    std::vector<INPUT> downs;
    std::vector<INPUT> ups;
    auto push_vk = [&](WORD vk, bool ext) {
        INPUT d{};
        d.type = INPUT_KEYBOARD;
        d.ki.wVk = vk;
        d.ki.dwFlags = ext ? KEYEVENTF_EXTENDEDKEY : 0;
        downs.push_back(d);

        INPUT u = d;
        u.ki.dwFlags = KEYEVENTF_KEYUP | (ext ? KEYEVENTF_EXTENDEDKEY : 0);
        ups.push_back(u);
    };
    bool need_shift = false;
    std::string main_key;
    for (const auto& p : parts) {
        std::string lp = to_lower_ascii(p);
        if (lp == "ctrl" || lp == "control") push_vk(VK_CONTROL, false);
        else if (lp == "alt" || lp == "opt" || lp == "option") push_vk(VK_MENU, false);
        else if (lp == "shift") push_vk(VK_SHIFT, false);
        else if (lp == "win" || lp == "super" || lp == "meta" || lp == "cmd" || lp == "command") push_vk(VK_LWIN, true);
        else main_key = p;
    }
    if (main_key.empty()) {
        err_out = "Key combo must include a non-modifier key: " + combo;
        return false;
    }
    WORD vk = 0;
    bool ext = false;
    if (!lookup_vk_windows(main_key, vk, ext, need_shift)) {
        err_out = "Unsupported key name on Windows: " + main_key;
        return false;
    }
    if (need_shift) push_vk(VK_SHIFT, false);
    push_vk(vk, ext);

    std::vector<INPUT> seq = downs;
    for (auto it = ups.rbegin(); it != ups.rend(); ++it) seq.push_back(*it);
    if (SendInput(static_cast<UINT>(seq.size()), seq.data(), sizeof(INPUT)) != seq.size()) {
        err_out = "SendInput(key_combo) failed";
        return false;
    }
    return true;
}

std::vector<WindowInfo> list_windows(bool include_minimized, int max_windows, std::string&) {
    ensure_dpi_awareness();
    WindowEnumCtx ctx;
    ctx.include_minimized = include_minimized;
    ctx.max_windows = max_windows;
    ctx.fg = GetForegroundWindow();
    EnumWindows(window_enum_cb, reinterpret_cast<LPARAM>(&ctx));
    return ctx.wins;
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
        if (window_id != 0 && w.window_id == window_id) { out_window = w; found = true; break; }
        if (pid != 0 && w.pid == pid) { out_window = w; found = true; break; }
        if (!q.empty() && (to_lower_ascii(w.app_name).find(q) != std::string::npos ||
                           to_lower_ascii(w.title).find(q) != std::string::npos)) {
            out_window = w;
            found = true;
            break;
        }
    }
    if (!found) {
        err_out = "No matching window found";
        return false;
    }
    HWND hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(out_window.window_id));
    if (IsIconic(hwnd)) ShowWindow(hwnd, SW_RESTORE);
    if (!SetForegroundWindow(hwnd)) {
        err_out = "SetForegroundWindow failed for " + out_window.title;
        return false;
    }
    out_window.is_active = true;
    return true;
}

std::vector<AxNodeInfo> inspect_ax_tree(int64_t pid,
                                        uint64_t window_id,
                                        int max_depth,
                                        int max_nodes,
                                        std::string& err_out) {
    std::vector<AxNodeInfo> out;
    HRESULT co_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool need_uninit = (co_hr == S_OK || co_hr == S_FALSE);
    struct CoGuard {
        bool uninit;
        ~CoGuard() { if (uninit) CoUninitialize(); }
    } guard{need_uninit};

    HWND hwnd = nullptr;
    if (window_id != 0) {
        hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(window_id));
    } else if (pid != 0) {
        std::string lerr;
        for (const auto& w : list_windows(true, 200, lerr)) {
            if (w.pid == pid) {
                hwnd = reinterpret_cast<HWND>(static_cast<uintptr_t>(w.window_id));
                break;
            }
        }
    } else {
        hwnd = GetForegroundWindow();
    }
    if (!hwnd) {
        err_out = "No target window found for UI Automation inspection";
        return out;
    }

    static const CLSID kCLSID_CUIAutomation = {
        0xff48dba4, 0x60ef, 0x4201, {0xaa, 0x87, 0x54, 0x10, 0x3e, 0xef, 0x59, 0x4e}};
    static const IID kIID_IUIAutomation = {
        0x30cbe57d, 0xd9d0, 0x452a, {0xab, 0x13, 0x7a, 0xc5, 0xac, 0x48, 0x25, 0xee}};
    IUIAutomation* uia = nullptr;
    HRESULT hr = CoCreateInstance(kCLSID_CUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
                                  kIID_IUIAutomation, reinterpret_cast<void**>(&uia));
    if (FAILED(hr) || !uia) {
        err_out = "Failed to initialize Windows UI Automation (CLSID_CUIAutomation)";
        return out;
    }
    IUIAutomationElement* root = nullptr;
    IUIAutomationTreeWalker* walker = nullptr;
    if (SUCCEEDED(uia->ElementFromHandle(hwnd, &root)) && root &&
        SUCCEEDED(uia->get_ControlViewWalker(&walker)) && walker) {
        traverse_uia(uia, walker, root, 0, max_depth, max_nodes, out);
    } else {
        err_out = "UI Automation could not resolve window element";
    }
    if (walker) walker->Release();
    if (root) root->Release();
    uia->Release();
    return out;
}

} // namespace phollama::computer_use::platform
