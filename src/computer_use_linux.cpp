#include "phollama/computer_use_platform.hpp"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace phollama::computer_use::platform {

namespace {

// ---------------------------------------------------------------------------
// Minimal ABI-compatible X11 / XTest / XRandR declarations for zero-header dlopen.
// This ensures headless CUDA/HIP/SYCL builds compile without libx11-dev or DT_NEEDED.
// ---------------------------------------------------------------------------
using XDisplay = void;
using XID = unsigned long;
using XWindow = XID;
using XAtom = unsigned long;
using XKeySym = unsigned long;
using XKeyCode = unsigned char;
using XBool = int;
using XStatus = int;
using XTime = unsigned long;

struct XImageLite {
    int width, height;
    int xoffset;
    int format;
    char* data;
    int byte_order;
    int bitmap_unit;
    int bitmap_bit_order;
    int bitmap_pad;
    int depth;
    int bytes_per_line;
    int bits_per_pixel;
    unsigned long red_mask;
    unsigned long green_mask;
    unsigned long blue_mask;
};

struct XWindowAttributesLite {
    int x, y;
    int width, height;
    int border_width;
    int depth;
    void* visual;
    XWindow root;
    int c_class;
    int bit_gravity;
    int win_gravity;
    int backing_store;
    unsigned long backing_planes;
    unsigned long backing_pixel;
    XBool save_under;
    XID colormap;
    XBool map_installed;
    int map_state;
    long all_event_masks;
    long your_event_mask;
    long do_not_propagate_mask;
    XBool override_redirect;
    void* screen;
};

struct XClientMessageEventLite {
    int type;
    unsigned long serial;
    XBool send_event;
    XDisplay* display;
    XWindow window;
    XAtom message_type;
    int format;
    union {
        char b[20];
        short s[10];
        long l[5];
    } data;
};

struct XRRCrtcInfoLite {
    XTime timestamp;
    int x, y;
    unsigned int width, height;
    XID mode;
    unsigned short rotation;
    int noutput;
    XID* outputs;
    unsigned short rotations;
    int npossible;
    XID* possible;
};

struct XRRScreenResourcesLite {
    XTime timestamp;
    XTime configTimestamp;
    int ncrtc;
    XID* crtcs;
    int noutput;
    XID* outputs;
    int nmode;
    void* modes;
};

struct X11Api {
    void* lib_x11 = nullptr;
    void* lib_xtst = nullptr;
    void* lib_xrandr = nullptr;

    XDisplay* (*XOpenDisplay)(const char*) = nullptr;
    int (*XCloseDisplay)(XDisplay*) = nullptr;
    int (*XDefaultScreen)(XDisplay*) = nullptr;
    XWindow (*XRootWindow)(XDisplay*, int) = nullptr;
    int (*XDisplayWidth)(XDisplay*, int) = nullptr;
    int (*XDisplayHeight)(XDisplay*, int) = nullptr;
    XImageLite* (*XGetImage)(XDisplay*, XID, int, int, unsigned int, unsigned int, unsigned long, int) = nullptr;
    int (*XDestroyImage)(XImageLite*) = nullptr;
    XBool (*XQueryPointer)(XDisplay*, XWindow, XWindow*, XWindow*, int*, int*, int*, int*, unsigned int*) = nullptr;
    int (*XQueryKeymap)(XDisplay*, char[32]) = nullptr;
    XKeyCode (*XKeysymToKeycode)(XDisplay*, XKeySym) = nullptr;
    XKeySym (*XStringToKeysym)(const char*) = nullptr;
    int (*XDisplayKeycodes)(XDisplay*, int*, int*) = nullptr;
    XKeySym* (*XGetKeyboardMapping)(XDisplay*, XKeyCode, int, int*) = nullptr;
    int (*XChangeKeyboardMapping)(XDisplay*, int, int, XKeySym*, int) = nullptr;
    int (*XFree)(void*) = nullptr;
    int (*XFlush)(XDisplay*) = nullptr;
    int (*XSync)(XDisplay*, XBool) = nullptr;
    XAtom (*XInternAtom)(XDisplay*, const char*, XBool) = nullptr;
    int (*XGetWindowProperty)(XDisplay*, XWindow, XAtom, long, long, XBool, XAtom,
                              XAtom*, int*, unsigned long*, unsigned long*, unsigned char**) = nullptr;
    XStatus (*XGetWindowAttributes)(XDisplay*, XWindow, XWindowAttributesLite*) = nullptr;
    XBool (*XTranslateCoordinates)(XDisplay*, XWindow, XWindow, int, int, int*, int*, XWindow*) = nullptr;
    XStatus (*XSendEvent)(XDisplay*, XWindow, XBool, long, void*) = nullptr;

    int (*XTestFakeMotionEvent)(XDisplay*, int, int, int, unsigned long) = nullptr;
    int (*XTestFakeButtonEvent)(XDisplay*, unsigned int, XBool, unsigned long) = nullptr;
    int (*XTestFakeKeyEvent)(XDisplay*, unsigned int, XBool, unsigned long) = nullptr;

    XRRScreenResourcesLite* (*XRRGetScreenResourcesCurrent)(XDisplay*, XWindow) = nullptr;
    void (*XRRFreeScreenResources)(XRRScreenResourcesLite*) = nullptr;
    XRRCrtcInfoLite* (*XRRGetCrtcInfo)(XDisplay*, XRRScreenResourcesLite*, XID) = nullptr;
    void (*XRRFreeCrtcInfo)(XRRCrtcInfoLite*) = nullptr;

    bool x11_ok = false;
    bool xtst_ok = false;
    bool xrandr_ok = false;

    void load_once() {
        static std::once_flag once;
        std::call_once(once, [this]() {
            lib_x11 = dlopen("libX11.so.6", RTLD_LAZY | RTLD_LOCAL);
            if (!lib_x11) lib_x11 = dlopen("libX11.so", RTLD_LAZY | RTLD_LOCAL);
            if (!lib_x11) return;

            auto sym = [](void* h, const char* name) { return dlsym(h, name); };
            XOpenDisplay = reinterpret_cast<decltype(XOpenDisplay)>(sym(lib_x11, "XOpenDisplay"));
            XCloseDisplay = reinterpret_cast<decltype(XCloseDisplay)>(sym(lib_x11, "XCloseDisplay"));
            XDefaultScreen = reinterpret_cast<decltype(XDefaultScreen)>(sym(lib_x11, "XDefaultScreen"));
            XRootWindow = reinterpret_cast<decltype(XRootWindow)>(sym(lib_x11, "XRootWindow"));
            XDisplayWidth = reinterpret_cast<decltype(XDisplayWidth)>(sym(lib_x11, "XDisplayWidth"));
            XDisplayHeight = reinterpret_cast<decltype(XDisplayHeight)>(sym(lib_x11, "XDisplayHeight"));
            XGetImage = reinterpret_cast<decltype(XGetImage)>(sym(lib_x11, "XGetImage"));
            XDestroyImage = reinterpret_cast<decltype(XDestroyImage)>(sym(lib_x11, "XDestroyImage"));
            XQueryPointer = reinterpret_cast<decltype(XQueryPointer)>(sym(lib_x11, "XQueryPointer"));
            XQueryKeymap = reinterpret_cast<decltype(XQueryKeymap)>(sym(lib_x11, "XQueryKeymap"));
            XKeysymToKeycode = reinterpret_cast<decltype(XKeysymToKeycode)>(sym(lib_x11, "XKeysymToKeycode"));
            XStringToKeysym = reinterpret_cast<decltype(XStringToKeysym)>(sym(lib_x11, "XStringToKeysym"));
            XDisplayKeycodes = reinterpret_cast<decltype(XDisplayKeycodes)>(sym(lib_x11, "XDisplayKeycodes"));
            XGetKeyboardMapping = reinterpret_cast<decltype(XGetKeyboardMapping)>(sym(lib_x11, "XGetKeyboardMapping"));
            XChangeKeyboardMapping = reinterpret_cast<decltype(XChangeKeyboardMapping)>(sym(lib_x11, "XChangeKeyboardMapping"));
            XFree = reinterpret_cast<decltype(XFree)>(sym(lib_x11, "XFree"));
            XFlush = reinterpret_cast<decltype(XFlush)>(sym(lib_x11, "XFlush"));
            XSync = reinterpret_cast<decltype(XSync)>(sym(lib_x11, "XSync"));
            XInternAtom = reinterpret_cast<decltype(XInternAtom)>(sym(lib_x11, "XInternAtom"));
            XGetWindowProperty = reinterpret_cast<decltype(XGetWindowProperty)>(sym(lib_x11, "XGetWindowProperty"));
            XGetWindowAttributes = reinterpret_cast<decltype(XGetWindowAttributes)>(sym(lib_x11, "XGetWindowAttributes"));
            XTranslateCoordinates = reinterpret_cast<decltype(XTranslateCoordinates)>(sym(lib_x11, "XTranslateCoordinates"));
            XSendEvent = reinterpret_cast<decltype(XSendEvent)>(sym(lib_x11, "XSendEvent"));

            x11_ok = (XOpenDisplay && XCloseDisplay && XDefaultScreen && XRootWindow &&
                      XDisplayWidth && XDisplayHeight && XGetImage && XQueryPointer &&
                      XQueryKeymap && XKeysymToKeycode && XStringToKeysym && XFree && XFlush);

            lib_xtst = dlopen("libXtst.so.6", RTLD_LAZY | RTLD_LOCAL);
            if (!lib_xtst) lib_xtst = dlopen("libXtst.so", RTLD_LAZY | RTLD_LOCAL);
            if (lib_xtst) {
                XTestFakeMotionEvent = reinterpret_cast<decltype(XTestFakeMotionEvent)>(sym(lib_xtst, "XTestFakeMotionEvent"));
                XTestFakeButtonEvent = reinterpret_cast<decltype(XTestFakeButtonEvent)>(sym(lib_xtst, "XTestFakeButtonEvent"));
                XTestFakeKeyEvent = reinterpret_cast<decltype(XTestFakeKeyEvent)>(sym(lib_xtst, "XTestFakeKeyEvent"));
                xtst_ok = (XTestFakeMotionEvent && XTestFakeButtonEvent && XTestFakeKeyEvent);
            }

            lib_xrandr = dlopen("libXrandr.so.2", RTLD_LAZY | RTLD_LOCAL);
            if (!lib_xrandr) lib_xrandr = dlopen("libXrandr.so", RTLD_LAZY | RTLD_LOCAL);
            if (lib_xrandr) {
                XRRGetScreenResourcesCurrent = reinterpret_cast<decltype(XRRGetScreenResourcesCurrent)>(sym(lib_xrandr, "XRRGetScreenResourcesCurrent"));
                XRRFreeScreenResources = reinterpret_cast<decltype(XRRFreeScreenResources)>(sym(lib_xrandr, "XRRFreeScreenResources"));
                XRRGetCrtcInfo = reinterpret_cast<decltype(XRRGetCrtcInfo)>(sym(lib_xrandr, "XRRGetCrtcInfo"));
                XRRFreeCrtcInfo = reinterpret_cast<decltype(XRRFreeCrtcInfo)>(sym(lib_xrandr, "XRRFreeCrtcInfo"));
                xrandr_ok = (XRRGetScreenResourcesCurrent && XRRFreeScreenResources &&
                             XRRGetCrtcInfo && XRRFreeCrtcInfo);
            }
        });
    }
};

X11Api& x11() {
    static X11Api g;
    g.load_once();
    return g;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_wayland_session() {
    const char* wd = std::getenv("WAYLAND_DISPLAY");
    return wd && *wd != '\0';
}

bool has_x11_display() {
    const char* d = std::getenv("DISPLAY");
    return d && *d != '\0';
}

bool tool_in_path(const char* name) {
    const char* path = std::getenv("PATH");
    if (!path || !*path) return false;
    std::istringstream iss(path);
    std::string dir;
    while (std::getline(iss, dir, ':')) {
        if (dir.empty()) continue;
        std::string full = dir + "/" + name;
        if (::access(full.c_str(), X_OK) == 0) return true;
    }
    return false;
}

// Safe subprocess runner using fork/execvp with explicit argv (never system() / sh -c).
bool run_exec_capture(const std::vector<std::string>& args,
                      std::string& stdout_out,
                      int& exit_code_out,
                      int timeout_ms = 5000,
                      const std::string& stdin_data = {}) {
    stdout_out.clear();
    exit_code_out = -1;
    if (args.empty()) return false;

    int out_pipe[2] = {-1, -1};
    int in_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) return false;
    if (!stdin_data.empty() && ::pipe(in_pipe) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        return false;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
        return false;
    }
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) { ::dup2(devnull, STDERR_FILENO); ::close(devnull); }
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        if (!stdin_data.empty()) {
            ::dup2(in_pipe[0], STDIN_FILENO);
            ::close(in_pipe[0]);
            ::close(in_pipe[1]);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }

    ::close(out_pipe[1]);
    if (!stdin_data.empty()) {
        ::close(in_pipe[0]);
        size_t off = 0;
        while (off < stdin_data.size()) {
            ssize_t w = ::write(in_pipe[1], stdin_data.data() + off, stdin_data.size() - off);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
        ::close(in_pipe[1]);
    }

    int fl = ::fcntl(out_pipe[0], F_GETFL, 0);
    ::fcntl(out_pipe[0], F_SETFL, fl | O_NONBLOCK);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    char buf[4096];
    constexpr size_t kMaxCapture = 64u * 1024u * 1024u;
    bool eof = false;
    while (!eof) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            ::kill(pid, SIGKILL);
            break;
        }
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        struct pollfd pfd{out_pipe[0], POLLIN, 0};
        int pr = ::poll(&pfd, 1, std::min(rem_ms, 100));
        if (pr > 0) {
            while (true) {
                ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
                if (n > 0) {
                    if (stdout_out.size() + static_cast<size_t>(n) <= kMaxCapture) {
                        stdout_out.append(buf, static_cast<size_t>(n));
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
        }
    }
    ::close(out_pipe[0]);
    int st = 0;
    ::waitpid(pid, &st, 0);
    if (WIFEXITED(st)) exit_code_out = WEXITSTATUS(st);
    return exit_code_out == 0;
}

struct ScopedXDisplay {
    XDisplay* dpy = nullptr;
    ScopedXDisplay() {
        auto& api = x11();
        if (api.x11_ok && has_x11_display()) {
            dpy = api.XOpenDisplay(nullptr);
        }
    }
    ~ScopedXDisplay() {
        if (dpy) x11().XCloseDisplay(dpy);
    }
};

uint8_t extract_masked_byte(unsigned long px, unsigned long mask) {
    if (mask == 0) return 0;
    unsigned long m = mask;
    int shift = 0;
    while ((m & 1ul) == 0) { m >>= 1; ++shift; }
    unsigned long val = (px & mask) >> shift;
    if (m == 255ul) return static_cast<uint8_t>(val);
    return static_cast<uint8_t>((val * 255ul) / m);
}

unsigned long get_ximage_pixel(const XImageLite* img, int x, int y) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(img->data) +
                       static_cast<size_t>(y) * static_cast<size_t>(img->bytes_per_line) +
                       static_cast<size_t>(x) * static_cast<size_t>(img->bits_per_pixel / 8);
    unsigned long px = 0;
    int bytes = img->bits_per_pixel / 8;
    if (img->byte_order == 1 /* MSBFirst */) {
        for (int i = 0; i < bytes; ++i) px = (px << 8) | p[i];
    } else {
        for (int i = 0; i < bytes; ++i) px |= static_cast<unsigned long>(p[i]) << (8 * i);
    }
    return px;
}

const char* map_key_name_x11(const std::string& token_in) {
    std::string k = to_lower_ascii(token_in);
    if (k == "return" || k == "enter") return "Return";
    if (k == "tab") return "Tab";
    if (k == "space" || k == " ") return "space";
    if (k == "backspace" || k == "bksp") return "BackSpace";
    if (k == "delete" || k == "del" || k == "forwarddelete") return "Delete";
    if (k == "escape" || k == "esc") return "Escape";
    if (k == "left" || k == "arrowleft") return "Left";
    if (k == "right" || k == "arrowright") return "Right";
    if (k == "up" || k == "arrowup") return "Up";
    if (k == "down" || k == "arrowdown") return "Down";
    if (k == "home") return "Home";
    if (k == "end") return "End";
    if (k == "pageup" || k == "pgup") return "Prior";
    if (k == "pagedown" || k == "pgdn") return "Next";
    if (k == "insert" || k == "ins") return "Insert";
    if (k == "f1") return "F1";
    if (k == "f2") return "F2";
    if (k == "f3") return "F3";
    if (k == "f4") return "F4";
    if (k == "f5") return "F5";
    if (k == "f6") return "F6";
    if (k == "f7") return "F7";
    if (k == "f8") return "F8";
    if (k == "f9") return "F9";
    if (k == "f10") return "F10";
    if (k == "f11") return "F11";
    if (k == "f12") return "F12";
    if (k == "-") return "minus";
    if (k == "=") return "equal";
    if (k == "[") return "bracketleft";
    if (k == "]") return "bracketright";
    if (k == "\\") return "backslash";
    if (k == ";") return "semicolon";
    if (k == "'") return "apostrophe";
    if (k == ",") return "comma";
    if (k == ".") return "period";
    if (k == "/") return "slash";
    if (k == "`") return "grave";
    return token_in.c_str();
}

std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> cps;
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80) {
            cps.push_back(c);
            ++i;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cps.push_back(((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu));
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cps.push_back(((c & 0x0Fu) << 12) |
                          ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                          (static_cast<uint8_t>(s[i + 2]) & 0x3Fu));
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cps.push_back(((c & 0x07u) << 18) |
                          ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                          ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                          (static_cast<uint8_t>(s[i + 3]) & 0x3Fu));
            i += 4;
        } else {
            ++i;
        }
    }
    return cps;
}

bool x11_get_prop_string(XDisplay* dpy, XWindow win, const char* atom_name, std::string& out) {
    auto& api = x11();
    if (!api.XInternAtom || !api.XGetWindowProperty) return false;
    XAtom prop = api.XInternAtom(dpy, atom_name, 0);
    if (!prop) return false;
    XAtom actual_type = 0;
    int actual_fmt = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char* data = nullptr;
    if (api.XGetWindowProperty(dpy, win, prop, 0, 1024, 0, 0 /* AnyPropertyType */,
                               &actual_type, &actual_fmt, &nitems, &bytes_after, &data) == 0 && data) {
        if (actual_fmt == 8 && nitems > 0) {
            out.assign(reinterpret_cast<const char*>(data), nitems);
            while (!out.empty() && out.back() == '\0') out.pop_back();
        }
        api.XFree(data);
        return !out.empty();
    }
    return false;
}

int x11_get_prop_cardinal(XDisplay* dpy, XWindow win, const char* atom_name, int default_val) {
    auto& api = x11();
    if (!api.XInternAtom || !api.XGetWindowProperty) return default_val;
    XAtom prop = api.XInternAtom(dpy, atom_name, 0);
    if (!prop) return default_val;
    XAtom actual_type = 0;
    int actual_fmt = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char* data = nullptr;
    int val = default_val;
    if (api.XGetWindowProperty(dpy, win, prop, 0, 1, 0, 0,
                               &actual_type, &actual_fmt, &nitems, &bytes_after, &data) == 0 && data) {
        if (actual_fmt == 32 && nitems >= 1) {
            val = static_cast<int>(*reinterpret_cast<unsigned long*>(data));
        }
        api.XFree(data);
    }
    return val;
}

// Wayland fallback screenshot capture via grim / gnome-screenshot / spectacle / scrot + built-in PNG decoder.
bool capture_via_cli_png(int, RgbaImage& out_img, std::string& err_out) {
    std::string out_bytes;
    int ec = -1;
    if (is_wayland_session() && tool_in_path("grim")) {
        if (run_exec_capture({"grim", "-t", "png", "-"}, out_bytes, ec, 8000) && !out_bytes.empty()) {
            return decode_png_to_rgba(reinterpret_cast<const uint8_t*>(out_bytes.data()), out_bytes.size(), out_img, err_out);
        }
    }
    std::string tmp_path = "/tmp/phollama_cu_" + std::to_string(::getpid()) + ".png";
    auto cleanup = [&]() {
        std::error_code e;
        std::filesystem::remove(tmp_path, e);
    };
    bool ok = false;
    if (tool_in_path("grim")) {
        ok = run_exec_capture({"grim", "-t", "png", tmp_path}, out_bytes, ec, 8000);
    } else if (tool_in_path("gnome-screenshot")) {
        ok = run_exec_capture({"gnome-screenshot", "-f", tmp_path}, out_bytes, ec, 8000);
    } else if (tool_in_path("spectacle")) {
        ok = run_exec_capture({"spectacle", "-b", "-n", "-o", tmp_path}, out_bytes, ec, 8000);
    } else if (tool_in_path("scrot")) {
        ok = run_exec_capture({"scrot", "-o", tmp_path}, out_bytes, ec, 8000);
    } else {
        err_out = "No Linux screenshot backend available (install libX11, grim, gnome-screenshot, spectacle, or scrot)";
        return false;
    }
    if (!ok) {
        cleanup();
        err_out = "Screenshot CLI command failed";
        return false;
    }
    std::ifstream f(tmp_path, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    cleanup();
    if (bytes.empty()) {
        err_out = "Captured PNG file was empty";
        return false;
    }
    return decode_png_to_rgba(bytes.data(), bytes.size(), out_img, err_out);
}

std::string wayland_displays_json_fallback(std::vector<DisplayInfo>& out) {
    if (tool_in_path("swaymsg")) {
        std::string js;
        int ec = -1;
        if (run_exec_capture({"swaymsg", "-t", "get_outputs", "-r"}, js, ec, 3000)) {
            try {
                JsonValue v = JsonValue::parse(js);
                if (v.is_array()) {
                    for (const auto& o : v.as_array()) {
                        if (!o.at_or_null("active").as_bool(true)) continue;
                        const auto& rect = o.at_or_null("rect");
                        DisplayInfo di;
                        di.index = static_cast<int>(out.size());
                        di.name = o.at_or_null("name").as_string_or("Output " + std::to_string(di.index));
                        di.is_primary = o.at_or_null("primary").as_bool(di.index == 0);
                        di.logical_x = static_cast<int>(rect.at_or_null("x").as_int(0));
                        di.logical_y = static_cast<int>(rect.at_or_null("y").as_int(0));
                        di.logical_width = std::max<int>(1, static_cast<int>(rect.at_or_null("width").as_int(1920)));
                        di.logical_height = std::max<int>(1, static_cast<int>(rect.at_or_null("height").as_int(1080)));
                        di.scale_factor = o.at_or_null("scale").as_double(1.0);
                        di.pixel_width = std::max<int>(1, static_cast<int>(std::lround(di.logical_width * di.scale_factor)));
                        di.pixel_height = std::max<int>(1, static_cast<int>(std::lround(di.logical_height * di.scale_factor)));
                        out.push_back(std::move(di));
                    }
                    return "swaymsg";
                }
            } catch (...) {}
        }
    }
    if (tool_in_path("hyprctl")) {
        std::string js;
        int ec = -1;
        if (run_exec_capture({"hyprctl", "monitors", "-j"}, js, ec, 3000)) {
            try {
                JsonValue v = JsonValue::parse(js);
                if (v.is_array()) {
                    for (const auto& o : v.as_array()) {
                        DisplayInfo di;
                        di.index = static_cast<int>(out.size());
                        di.name = o.at_or_null("name").as_string_or("Monitor " + std::to_string(di.index));
                        di.is_primary = o.at_or_null("focused").as_bool(di.index == 0);
                        di.logical_x = static_cast<int>(o.at_or_null("x").as_int(0));
                        di.logical_y = static_cast<int>(o.at_or_null("y").as_int(0));
                        di.pixel_width = std::max<int>(1, static_cast<int>(o.at_or_null("width").as_int(1920)));
                        di.pixel_height = std::max<int>(1, static_cast<int>(o.at_or_null("height").as_int(1080)));
                        di.scale_factor = o.at_or_null("scale").as_double(1.0);
                        di.logical_width = std::max<int>(1, static_cast<int>(std::lround(di.pixel_width / std::max(0.25, di.scale_factor))));
                        di.logical_height = std::max<int>(1, static_cast<int>(std::lround(di.pixel_height / std::max(0.25, di.scale_factor))));
                        out.push_back(std::move(di));
                    }
                    return "hyprctl";
                }
            } catch (...) {}
        }
    }
    return {};
}

bool dotool_send(const std::string& cmds, std::string& err_out) {
    std::string out;
    int ec = -1;
    if (!run_exec_capture({"dotool"}, out, ec, 5000, cmds)) {
        err_out = "dotool command failed";
        return false;
    }
    return true;
}

} // namespace

std::vector<DisplayInfo> list_displays() {
    std::vector<DisplayInfo> out;
    if (is_wayland_session() && !wayland_displays_json_fallback(out).empty() && !out.empty()) {
        return out;
    }
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy) {
        int scr = api.XDefaultScreen(sd.dpy);
        XWindow root = api.XRootWindow(sd.dpy, scr);
        if (api.xrandr_ok) {
            XRRScreenResourcesLite* res = api.XRRGetScreenResourcesCurrent(sd.dpy, root);
            if (res) {
                for (int i = 0; i < res->ncrtc; ++i) {
                    XRRCrtcInfoLite* info = api.XRRGetCrtcInfo(sd.dpy, res, res->crtcs[i]);
                    if (info && info->mode != 0 && info->width > 0 && info->height > 0) {
                        DisplayInfo di;
                        di.index = static_cast<int>(out.size());
                        di.os_id = static_cast<uint64_t>(res->crtcs[i]);
                        di.name = "CRTC-" + std::to_string(i);
                        di.is_primary = (di.index == 0);
                        di.logical_x = info->x;
                        di.logical_y = info->y;
                        di.logical_width = static_cast<int>(info->width);
                        di.logical_height = static_cast<int>(info->height);
                        di.pixel_width = di.logical_width;
                        di.pixel_height = di.logical_height;
                        di.scale_factor = 1.0;
                        out.push_back(std::move(di));
                    }
                    if (info) api.XRRFreeCrtcInfo(info);
                }
                api.XRRFreeScreenResources(res);
            }
        }
        if (out.empty()) {
            DisplayInfo di;
            di.index = 0;
            di.name = "X11 Root";
            di.is_primary = true;
            di.logical_width = std::max(1, api.XDisplayWidth(sd.dpy, scr));
            di.logical_height = std::max(1, api.XDisplayHeight(sd.dpy, scr));
            di.pixel_width = di.logical_width;
            di.pixel_height = di.logical_height;
            out.push_back(std::move(di));
        }
    }
    return out;
}

PlatformStatus query_status(bool) {
    PlatformStatus st;
    st.os_name = "Linux";
    auto& api = x11();
    bool wl = is_wayland_session();
    bool has_x = false;
    {
        ScopedXDisplay sd;
        has_x = (sd.dpy != nullptr);
    }

    bool cli_cap = tool_in_path("grim") || tool_in_path("gnome-screenshot") ||
                   tool_in_path("spectacle") || tool_in_path("scrot");
    bool cli_inp = tool_in_path("ydotool") || tool_in_path("wtype") ||
                   tool_in_path("dotool") || tool_in_path("xdotool");

    st.screen_capture_available = (has_x && api.x11_ok) || cli_cap;
    st.input_injection_available = (has_x && api.xtst_ok) || cli_inp;
    st.window_inspection_available = has_x || tool_in_path("swaymsg") || tool_in_path("hyprctl");
    st.ax_tree_available = tool_in_path("python3");
    st.screen_recording_granted = st.screen_capture_available;
    st.accessibility_granted = st.input_injection_available;

    if (wl) {
        st.backend = has_x ? "Wayland+XWayland" : "Wayland-CLI";
    } else if (has_x) {
        st.backend = api.xtst_ok ? "X11+XTest" : "X11";
    } else {
        st.backend = "headless";
    }
    st.displays = list_displays();
    if (!st.screen_capture_available || !st.input_injection_available) {
        st.permission_hint =
            "On X11 ensure libX11.so.6 and libXtst.so.6 are installed and DISPLAY is set. "
            "On Wayland install grim (screenshots) and ydotool/wtype/dotool (input injection).";
    }
    return st;
}

bool capture_display_rgba(int display_index,
                          bool,
                          RgbaImage& out_img,
                          DisplayInfo& out_display,
                          std::string& err_out) {
    auto displays = list_displays();
    if (displays.empty()) {
        // Attempt CLI capture directly even if no compositor output query tool exists.
        if (capture_via_cli_png(display_index, out_img, err_out)) {
            out_display.index = 0;
            out_display.name = "Default Display";
            out_display.is_primary = true;
            out_display.logical_width = out_img.width;
            out_display.logical_height = out_img.height;
            out_display.pixel_width = out_img.width;
            out_display.pixel_height = out_img.height;
            return true;
        }
        return false;
    }
    if (display_index < 0 || display_index >= static_cast<int>(displays.size())) {
        err_out = "Display index out of range: " + std::to_string(display_index);
        return false;
    }
    out_display = displays[static_cast<size_t>(display_index)];

    if (is_wayland_session() && tool_in_path("grim")) {
        std::string geom = std::to_string(out_display.logical_x) + "," +
                           std::to_string(out_display.logical_y) + " " +
                           std::to_string(out_display.logical_width) + "x" +
                           std::to_string(out_display.logical_height);
        std::string out_bytes;
        int ec = -1;
        if (run_exec_capture({"grim", "-g", geom, "-t", "png", "-"}, out_bytes, ec, 8000) && !out_bytes.empty()) {
            if (decode_png_to_rgba(reinterpret_cast<const uint8_t*>(out_bytes.data()), out_bytes.size(), out_img, err_out)) {
                return true;
            }
        }
    }

    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.XGetImage) {
        int scr = api.XDefaultScreen(sd.dpy);
        XWindow root = api.XRootWindow(sd.dpy, scr);
        XImageLite* img = api.XGetImage(sd.dpy, root,
                                        out_display.logical_x, out_display.logical_y,
                                        static_cast<unsigned int>(out_display.logical_width),
                                        static_cast<unsigned int>(out_display.logical_height),
                                        0xFFFFFFFFul, 2 /* ZPixmap */);
        if (img && img->data && (img->bits_per_pixel == 24 || img->bits_per_pixel == 32)) {
            out_img.width = img->width;
            out_img.height = img->height;
            out_img.pixels.resize(static_cast<size_t>(img->width) * static_cast<size_t>(img->height) * 4u);
            unsigned long rm = img->red_mask ? img->red_mask : 0x00FF0000ul;
            unsigned long gm = img->green_mask ? img->green_mask : 0x0000FF00ul;
            unsigned long bm = img->blue_mask ? img->blue_mask : 0x000000FFul;
            for (int y = 0; y < img->height; ++y) {
                for (int x = 0; x < img->width; ++x) {
                    unsigned long px = get_ximage_pixel(img, x, y);
                    size_t off = (static_cast<size_t>(y) * static_cast<size_t>(img->width) + static_cast<size_t>(x)) * 4u;
                    out_img.pixels[off + 0] = extract_masked_byte(px, rm);
                    out_img.pixels[off + 1] = extract_masked_byte(px, gm);
                    out_img.pixels[off + 2] = extract_masked_byte(px, bm);
                    out_img.pixels[off + 3] = 255;
                }
            }
            if (api.XDestroyImage) api.XDestroyImage(img);
            else api.XFree(img);
            return true;
        }
        if (img) {
            if (api.XDestroyImage) api.XDestroyImage(img);
            else api.XFree(img);
        }
    }

    return capture_via_cli_png(display_index, out_img, err_out);
}

bool get_cursor_position(ScreenPoint& out_pt, std::string& err_out) {
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.XQueryPointer) {
        int scr = api.XDefaultScreen(sd.dpy);
        XWindow root = api.XRootWindow(sd.dpy, scr);
        XWindow ret_root = 0, ret_child = 0;
        int rx = 0, ry = 0, wx = 0, wy = 0;
        unsigned int mask = 0;
        if (api.XQueryPointer(sd.dpy, root, &ret_root, &ret_child, &rx, &ry, &wx, &wy, &mask)) {
            out_pt = {rx, ry};
            return true;
        }
    }
    if (tool_in_path("xdotool")) {
        std::string out;
        int ec = -1;
        if (run_exec_capture({"xdotool", "getmouselocation", "--shell"}, out, ec, 2000)) {
            std::istringstream iss(out);
            std::string line;
            bool gx = false, gy = false;
            while (std::getline(iss, line)) {
                if (line.rfind("X=", 0) == 0) { out_pt.x = std::atoi(line.c_str() + 2); gx = true; }
                if (line.rfind("Y=", 0) == 0) { out_pt.y = std::atoi(line.c_str() + 2); gy = true; }
            }
            if (gx && gy) return true;
        }
    }
    err_out = "Unable to query cursor position on current Linux display server";
    return false;
}

bool is_emergency_hotkey_pressed() {
    ScopedXDisplay sd;
    auto& api = x11();
    if (!sd.dpy || !api.XQueryKeymap || !api.XKeysymToKeycode || !api.XStringToKeysym) return false;
    char keys[32] = {};
    api.XQueryKeymap(sd.dpy, keys);
    auto is_down = [&](const char* ks_name) {
        XKeySym ks = api.XStringToKeysym(ks_name);
        if (!ks) return false;
        XKeyCode kc = api.XKeysymToKeycode(sd.dpy, ks);
        if (!kc) return false;
        return (keys[kc >> 3] & (1 << (kc & 7))) != 0;
    };
    bool ctrl = is_down("Control_L") || is_down("Control_R");
    bool alt = is_down("Alt_L") || is_down("Alt_R");
    bool esc = is_down("Escape");
    return ctrl && alt && esc;
}

bool mouse_move(int x, int y, std::string& err_out) {
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        api.XTestFakeMotionEvent(sd.dpy, -1, x, y, 0);
        api.XFlush(sd.dpy);
        return true;
    }
    std::string out;
    int ec = -1;
    if (tool_in_path("ydotool") &&
        run_exec_capture({"ydotool", "mousemove", "--absolute", "-x", std::to_string(x), "-y", std::to_string(y)}, out, ec, 3000)) {
        return true;
    }
    if (tool_in_path("dotool")) {
        return dotool_send("mouseto " + std::to_string(x) + " " + std::to_string(y) + "\n", err_out);
    }
    if (tool_in_path("xdotool") &&
        run_exec_capture({"xdotool", "mousemove", std::to_string(x), std::to_string(y)}, out, ec, 3000)) {
        return true;
    }
    err_out = "No Linux mouse backend available (XTest, ydotool, dotool, or xdotool)";
    return false;
}

bool mouse_button_down(int x, int y, int button, int, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    unsigned int xbtn = (button == 1) ? 3u : (button == 2 ? 2u : 1u);
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        api.XTestFakeButtonEvent(sd.dpy, xbtn, 1, 0);
        api.XFlush(sd.dpy);
        return true;
    }
    std::string out;
    int ec = -1;
    if (tool_in_path("xdotool") && run_exec_capture({"xdotool", "mousedown", std::to_string(xbtn)}, out, ec, 3000)) return true;
    if (tool_in_path("dotool")) {
        const char* bname = (button == 1) ? "right" : (button == 2 ? "middle" : "left");
        return dotool_send(std::string("buttondown ") + bname + "\n", err_out);
    }
    err_out = "No Linux mouse button backend available";
    return false;
}

bool mouse_button_up(int x, int y, int button, int, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    unsigned int xbtn = (button == 1) ? 3u : (button == 2 ? 2u : 1u);
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        api.XTestFakeButtonEvent(sd.dpy, xbtn, 0, 0);
        api.XFlush(sd.dpy);
        return true;
    }
    std::string out;
    int ec = -1;
    if (tool_in_path("xdotool") && run_exec_capture({"xdotool", "mouseup", std::to_string(xbtn)}, out, ec, 3000)) return true;
    if (tool_in_path("dotool")) {
        const char* bname = (button == 1) ? "right" : (button == 2 ? "middle" : "left");
        return dotool_send(std::string("buttonup ") + bname + "\n", err_out);
    }
    err_out = "No Linux mouse button backend available";
    return false;
}

bool mouse_click(int x, int y, int button, int click_count, std::string& err_out) {
    if (!mouse_move(x, y, err_out)) return false;
    unsigned int xbtn = (button == 1) ? 3u : (button == 2 ? 2u : 1u);
    int n = std::clamp(click_count, 1, 3);
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        for (int i = 0; i < n; ++i) {
            api.XTestFakeButtonEvent(sd.dpy, xbtn, 1, 0);
            api.XFlush(sd.dpy);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            api.XTestFakeButtonEvent(sd.dpy, xbtn, 0, 0);
            api.XFlush(sd.dpy);
            if (i + 1 < n) std::this_thread::sleep_for(std::chrono::milliseconds(35));
        }
        return true;
    }
    std::string out;
    int ec = -1;
    if (tool_in_path("ydotool")) {
        std::string code = (button == 1) ? "0xC1" : (button == 2 ? "0xC2" : "0xC0");
        return run_exec_capture({"ydotool", "click", "--repeat", std::to_string(n), code}, out, ec, 3000);
    }
    if (tool_in_path("dotool")) {
        const char* bname = (button == 1) ? "right" : (button == 2 ? "middle" : "left");
        std::string cmds;
        for (int i = 0; i < n; ++i) cmds += std::string("click ") + bname + "\n";
        return dotool_send(cmds, err_out);
    }
    if (tool_in_path("xdotool")) {
        return run_exec_capture({"xdotool", "click", "--repeat", std::to_string(n), std::to_string(xbtn)}, out, ec, 3000);
    }
    err_out = "No Linux click backend available";
    return false;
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
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        auto send_btn = [&](unsigned int b, int count) {
            for (int i = 0; i < count; ++i) {
                api.XTestFakeButtonEvent(sd.dpy, b, 1, 0);
                api.XTestFakeButtonEvent(sd.dpy, b, 0, 0);
            }
        };
        if (delta_y > 0) send_btn(4, delta_y);
        if (delta_y < 0) send_btn(5, -delta_y);
        if (delta_x > 0) send_btn(6, delta_x);
        if (delta_x < 0) send_btn(7, -delta_x);
        api.XFlush(sd.dpy);
        return true;
    }
    if (tool_in_path("dotool")) {
        std::string cmds;
        if (delta_y != 0) cmds += "wheel " + std::to_string(delta_y) + "\n";
        if (delta_x != 0) cmds += "hwheel " + std::to_string(-delta_x) + "\n";
        return dotool_send(cmds, err_out);
    }
    std::string out;
    int ec = -1;
    if (tool_in_path("xdotool")) {
        if (delta_y > 0) run_exec_capture({"xdotool", "click", "--repeat", std::to_string(delta_y), "4"}, out, ec, 3000);
        if (delta_y < 0) run_exec_capture({"xdotool", "click", "--repeat", std::to_string(-delta_y), "5"}, out, ec, 3000);
        if (delta_x > 0) run_exec_capture({"xdotool", "click", "--repeat", std::to_string(delta_x), "6"}, out, ec, 3000);
        if (delta_x < 0) run_exec_capture({"xdotool", "click", "--repeat", std::to_string(-delta_x), "7"}, out, ec, 3000);
        return true;
    }
    err_out = "No Linux scroll backend available";
    return false;
}

bool type_text(const std::string& utf8_text, std::string& err_out) {
    // Prefer wtype on Wayland for full Unicode fidelity via explicit argv.
    std::string out;
    int ec = -1;
    if (is_wayland_session() && tool_in_path("wtype")) {
        if (run_exec_capture({"wtype", "--", utf8_text}, out, ec, 8000)) return true;
    }
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        auto cps = utf8_to_codepoints(utf8_text);
        int min_kc = 8, max_kc = 255;
        if (api.XDisplayKeycodes) api.XDisplayKeycodes(sd.dpy, &min_kc, &max_kc);
        int scratch_kc = 0;
        if (api.XGetKeyboardMapping && api.XChangeKeyboardMapping) {
            int kspp = 0;
            XKeySym* map = api.XGetKeyboardMapping(sd.dpy, static_cast<XKeyCode>(min_kc), max_kc - min_kc + 1, &kspp);
            if (map && kspp > 0) {
                for (int kc = max_kc; kc >= min_kc; --kc) {
                    bool empty = true;
                    for (int j = 0; j < kspp; ++j) {
                        if (map[(kc - min_kc) * kspp + j] != 0) { empty = false; break; }
                    }
                    if (empty) { scratch_kc = kc; break; }
                }
                api.XFree(map);
            }
        }
        XKeyCode shift_kc = api.XKeysymToKeycode(sd.dpy, api.XStringToKeysym("Shift_L"));
        for (uint32_t cp : cps) {
            XKeySym ks = 0;
            bool need_shift = false;
            if (cp == '\n') ks = api.XStringToKeysym("Return");
            else if (cp == '\t') ks = api.XStringToKeysym("Tab");
            else if (cp >= 0x20 && cp <= 0x7E) {
                ks = static_cast<XKeySym>(cp);
                if (cp >= 'A' && cp <= 'Z') need_shift = true;
            } else {
                ks = static_cast<XKeySym>(0x01000000u | cp);
            }
            XKeyCode kc = api.XKeysymToKeycode(sd.dpy, ks);
            bool used_scratch = false;
            if (kc == 0 && scratch_kc > 0 && api.XChangeKeyboardMapping) {
                XKeySym syms[2] = {ks, ks};
                api.XChangeKeyboardMapping(sd.dpy, scratch_kc, 2, syms, 1);
                if (api.XSync) api.XSync(sd.dpy, 0);
                kc = static_cast<XKeyCode>(scratch_kc);
                used_scratch = true;
            }
            if (kc != 0) {
                if (need_shift && shift_kc) api.XTestFakeKeyEvent(sd.dpy, shift_kc, 1, 0);
                api.XTestFakeKeyEvent(sd.dpy, kc, 1, 0);
                api.XTestFakeKeyEvent(sd.dpy, kc, 0, 0);
                if (need_shift && shift_kc) api.XTestFakeKeyEvent(sd.dpy, shift_kc, 0, 0);
                api.XFlush(sd.dpy);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            if (used_scratch && api.XChangeKeyboardMapping) {
                XKeySym zeros[2] = {0, 0};
                api.XChangeKeyboardMapping(sd.dpy, scratch_kc, 2, zeros, 1);
            }
        }
        return true;
    }
    if (tool_in_path("ydotool") && run_exec_capture({"ydotool", "type", "--", utf8_text}, out, ec, 8000)) return true;
    if (tool_in_path("xdotool") && run_exec_capture({"xdotool", "type", "--clearmodifiers", "--", utf8_text}, out, ec, 8000)) return true;
    if (tool_in_path("dotool")) return dotool_send("type " + utf8_text + "\n", err_out);
    err_out = "No Linux typing backend available (XTest, wtype, ydotool, xdotool, or dotool)";
    return false;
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

    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.xtst_ok) {
        std::vector<XKeyCode> mods;
        std::string main_key;
        for (const auto& p : parts) {
            std::string lp = to_lower_ascii(p);
            if (lp == "ctrl" || lp == "control") mods.push_back(api.XKeysymToKeycode(sd.dpy, api.XStringToKeysym("Control_L")));
            else if (lp == "alt" || lp == "opt" || lp == "option") mods.push_back(api.XKeysymToKeycode(sd.dpy, api.XStringToKeysym("Alt_L")));
            else if (lp == "shift") mods.push_back(api.XKeysymToKeycode(sd.dpy, api.XStringToKeysym("Shift_L")));
            else if (lp == "super" || lp == "meta" || lp == "cmd" || lp == "command" || lp == "win") {
                mods.push_back(api.XKeysymToKeycode(sd.dpy, api.XStringToKeysym("Super_L")));
            } else {
                main_key = p;
            }
        }
        if (main_key.empty()) {
            err_out = "Key combo must include a non-modifier key";
            return false;
        }
        const char* ks_name = map_key_name_x11(main_key);
        XKeySym ks = api.XStringToKeysym(ks_name);
        XKeyCode kc = ks ? api.XKeysymToKeycode(sd.dpy, ks) : 0;
        if (!kc) {
            err_out = "Unsupported key name on X11: " + main_key;
            return false;
        }
        for (XKeyCode m : mods) if (m) api.XTestFakeKeyEvent(sd.dpy, m, 1, 0);
        api.XTestFakeKeyEvent(sd.dpy, kc, 1, 0);
        api.XFlush(sd.dpy);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        api.XTestFakeKeyEvent(sd.dpy, kc, 0, 0);
        for (auto it = mods.rbegin(); it != mods.rend(); ++it) if (*it) api.XTestFakeKeyEvent(sd.dpy, *it, 0, 0);
        api.XFlush(sd.dpy);
        return true;
    }

    std::string out;
    int ec = -1;
    if (tool_in_path("xdotool")) {
        std::string xdo;
        for (size_t i = 0; i < parts.size(); ++i) {
            if (i > 0) xdo += "+";
            xdo += map_key_name_x11(parts[i]);
        }
        return run_exec_capture({"xdotool", "key", "--", xdo}, out, ec, 3000);
    }
    if (tool_in_path("dotool")) {
        return dotool_send("key " + combo + "\n", err_out);
    }
    if (tool_in_path("wtype")) {
        std::vector<std::string> argv = {"wtype"};
        std::string main_key;
        for (const auto& p : parts) {
            std::string lp = to_lower_ascii(p);
            if (lp == "ctrl" || lp == "control") { argv.push_back("-M"); argv.push_back("ctrl"); }
            else if (lp == "alt" || lp == "opt" || lp == "option") { argv.push_back("-M"); argv.push_back("alt"); }
            else if (lp == "shift") { argv.push_back("-M"); argv.push_back("shift"); }
            else if (lp == "super" || lp == "meta" || lp == "cmd" || lp == "command" || lp == "win") {
                argv.push_back("-M");
                argv.push_back("logo");
            } else {
                main_key = map_key_name_x11(p);
            }
        }
        if (!main_key.empty()) {
            argv.push_back("-k");
            argv.push_back(main_key);
        }
        return run_exec_capture(argv, out, ec, 3000);
    }
    err_out = "No Linux key combo backend available";
    return false;
}

std::vector<WindowInfo> list_windows(bool, int max_windows, std::string& err_out) {
    std::vector<WindowInfo> out;
    if (is_wayland_session() && tool_in_path("hyprctl")) {
        std::string js;
        int ec = -1;
        if (run_exec_capture({"hyprctl", "clients", "-j"}, js, ec, 3000)) {
            try {
                JsonValue v = JsonValue::parse(js);
                if (v.is_array()) {
                    for (const auto& c : v.as_array()) {
                        if (static_cast<int>(out.size()) >= max_windows) break;
                        WindowInfo wi;
                        wi.pid = c.at_or_null("pid").as_int(0);
                        wi.app_name = c.at_or_null("class").as_string();
                        wi.title = c.at_or_null("title").as_string();
                        const auto& at = c.at_or_null("at");
                        const auto& sz = c.at_or_null("size");
                        if (at.is_array() && at.as_array().size() >= 2 && sz.is_array() && sz.as_array().size() >= 2) {
                            wi.screen_bounds = {
                                static_cast<int>(at.as_array()[0].as_int(0)),
                                static_cast<int>(at.as_array()[1].as_int(0)),
                                static_cast<int>(sz.as_array()[0].as_int(0)),
                                static_cast<int>(sz.as_array()[1].as_int(0)),
                            };
                        }
                        wi.is_active = c.at_or_null("focused").as_bool(false);
                        out.push_back(std::move(wi));
                    }
                    return out;
                }
            } catch (...) {}
        }
    }
    if (is_wayland_session() && tool_in_path("swaymsg")) {
        std::string js;
        int ec = -1;
        if (run_exec_capture({"swaymsg", "-t", "get_tree", "-r"}, js, ec, 3000)) {
            try {
                JsonValue root = JsonValue::parse(js);
                std::function<void(const JsonValue&)> walk = [&](const JsonValue& node) {
                    if (!node.is_object() || static_cast<int>(out.size()) >= max_windows) return;
                    if (node.at_or_null("pid").as_int(0) > 0 && node.at_or_null("type").as_string() == "con") {
                        WindowInfo wi;
                        wi.window_id = static_cast<uint64_t>(std::max<int64_t>(0, node.at_or_null("id").as_int(0)));
                        wi.pid = node.at_or_null("pid").as_int(0);
                        wi.app_name = node.at_or_null("app_id").as_string();
                        wi.title = node.at_or_null("name").as_string();
                        wi.is_active = node.at_or_null("focused").as_bool(false);
                        const auto& r = node.at_or_null("rect");
                        if (r.is_object()) {
                            wi.screen_bounds = {
                                static_cast<int>(r.at_or_null("x").as_int(0)),
                                static_cast<int>(r.at_or_null("y").as_int(0)),
                                static_cast<int>(r.at_or_null("width").as_int(0)),
                                static_cast<int>(r.at_or_null("height").as_int(0)),
                            };
                        }
                        out.push_back(std::move(wi));
                    }
                    for (const char* k : {"nodes", "floating_nodes"}) {
                        const auto& arr = node.at_or_null(k);
                        if (arr.is_array()) {
                            for (const auto& ch : arr.as_array()) walk(ch);
                        }
                    }
                };
                walk(root);
                return out;
            } catch (...) {}
        }
    }

    ScopedXDisplay sd;
    auto& api = x11();
    if (!sd.dpy || !api.XInternAtom || !api.XGetWindowProperty) {
        err_out = "No X11 or Wayland window-listing backend available";
        return out;
    }
    int scr = api.XDefaultScreen(sd.dpy);
    XWindow root = api.XRootWindow(sd.dpy, scr);
    XWindow active_win = 0;
    {
        XAtom act_atom = api.XInternAtom(sd.dpy, "_NET_ACTIVE_WINDOW", 0);
        XAtom atype = 0;
        int afmt = 0;
        unsigned long nitems = 0, bafter = 0;
        unsigned char* data = nullptr;
        if (act_atom && api.XGetWindowProperty(sd.dpy, root, act_atom, 0, 1, 0, 0,
                                               &atype, &afmt, &nitems, &bafter, &data) == 0 && data) {
            if (afmt == 32 && nitems >= 1) active_win = *reinterpret_cast<XWindow*>(data);
            api.XFree(data);
        }
    }
    XAtom cl_atom = api.XInternAtom(sd.dpy, "_NET_CLIENT_LIST", 0);
    XAtom atype = 0;
    int afmt = 0;
    unsigned long nitems = 0, bafter = 0;
    unsigned char* data = nullptr;
    if (cl_atom && api.XGetWindowProperty(sd.dpy, root, cl_atom, 0, 1024, 0, 0,
                                          &atype, &afmt, &nitems, &bafter, &data) == 0 && data) {
        auto* wins = reinterpret_cast<XWindow*>(data);
        for (unsigned long i = 0; i < nitems && static_cast<int>(out.size()) < max_windows; ++i) {
            XWindow w = wins[i];
            WindowInfo wi;
            wi.window_id = static_cast<uint64_t>(w);
            wi.is_active = (w == active_win);
            wi.pid = x11_get_prop_cardinal(sd.dpy, w, "_NET_WM_PID", 0);
            if (!x11_get_prop_string(sd.dpy, w, "_NET_WM_NAME", wi.title)) {
                x11_get_prop_string(sd.dpy, w, "WM_NAME", wi.title);
            }
            x11_get_prop_string(sd.dpy, w, "WM_CLASS", wi.app_name);
            if (api.XGetWindowAttributes) {
                XWindowAttributesLite wa{};
                if (api.XGetWindowAttributes(sd.dpy, w, &wa)) {
                    int rx = wa.x, ry = wa.y;
                    if (api.XTranslateCoordinates) {
                        XWindow child = 0;
                        api.XTranslateCoordinates(sd.dpy, w, root, 0, 0, &rx, &ry, &child);
                    }
                    wi.screen_bounds = {rx, ry, wa.width, wa.height};
                }
            }
            out.push_back(std::move(wi));
        }
        api.XFree(data);
    }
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

    if (is_wayland_session() && tool_in_path("swaymsg") && out_window.window_id != 0) {
        std::string out;
        int ec = -1;
        std::string crit = "[con_id=" + std::to_string(out_window.window_id) + "]";
        if (run_exec_capture({"swaymsg", crit, "focus"}, out, ec, 3000)) {
            out_window.is_active = true;
            return true;
        }
    }
    if (is_wayland_session() && tool_in_path("hyprctl") && out_window.pid > 0) {
        std::string out;
        int ec = -1;
        if (run_exec_capture({"hyprctl", "dispatch", "focuswindow", "pid:" + std::to_string(out_window.pid)}, out, ec, 3000)) {
            out_window.is_active = true;
            return true;
        }
    }
    ScopedXDisplay sd;
    auto& api = x11();
    if (sd.dpy && api.XInternAtom && api.XSendEvent && out_window.window_id != 0) {
        int scr = api.XDefaultScreen(sd.dpy);
        XWindow root = api.XRootWindow(sd.dpy, scr);
        XClientMessageEventLite ev{};
        ev.type = 33; // ClientMessage
        ev.window = static_cast<XWindow>(out_window.window_id);
        ev.message_type = api.XInternAtom(sd.dpy, "_NET_ACTIVE_WINDOW", 0);
        ev.format = 32;
        ev.data.l[0] = 1; // source indication: application
        ev.data.l[1] = 0;
        api.XSendEvent(sd.dpy, root, 0, (1L << 19) | (1L << 20) /* SubstructureNotify|Redirect */, &ev);
        api.XFlush(sd.dpy);
        out_window.is_active = true;
        return true;
    }
    err_out = "Unable to focus window on current Linux display server";
    return false;
}

std::vector<AxNodeInfo> inspect_ax_tree(int64_t pid,
                                        uint64_t window_id,
                                        int max_depth,
                                        int max_nodes,
                                        std::string& err_out) {
    std::vector<AxNodeInfo> out;
    if (!tool_in_path("python3")) {
        err_out = "python3 with gi/pyatspi (AT-SPI2) is required for Linux accessibility tree inspection";
        return out;
    }
    int64_t target_pid = pid;
    if (target_pid <= 0) {
        std::string lerr;
        auto wins = list_windows(window_id != 0, 200, lerr);
        if (window_id != 0) {
            for (const auto& w : wins) {
                if (w.window_id == window_id && w.pid > 0) {
                    target_pid = w.pid;
                    break;
                }
            }
        }
        if (target_pid <= 0) {
            for (const auto& w : wins) {
                if (w.is_active && w.pid > 0) {
                    target_pid = w.pid;
                    break;
                }
            }
        }
        if (target_pid <= 0) {
            for (const auto& w : wins) {
                if (w.pid > 0) {
                    target_pid = w.pid;
                    break;
                }
            }
        }
    }
    static const char* kAtspiScript = R"PY(
import json, sys
target_pid = int(sys.argv[1])
max_depth = int(sys.argv[2])
max_nodes = int(sys.argv[3])
nodes = []
try:
    import gi
    gi.require_version('Atspi', '2.0')
    from gi.repository import Atspi
except Exception as e:
    print(json.dumps({"error": "AT-SPI2 unavailable: " + str(e)}))
    sys.exit(0)

def walk(acc, depth):
    if acc is None or depth > max_depth or len(nodes) >= max_nodes:
        return
    try:
        role = acc.get_role_name() or ""
        name = acc.get_name() or ""
        desc = acc.get_description() or ""
        info = {"depth": depth, "role": role, "title": name, "description": desc, "enabled": True, "focused": False, "has_bounds": False}
        try:
            comp = acc.get_component_iface()
            if comp is not None:
                ext = comp.get_extents(Atspi.CoordType.SCREEN)
                if ext.width > 0 and ext.height > 0:
                    info["has_bounds"] = True
                    info["x"] = int(ext.x)
                    info["y"] = int(ext.y)
                    info["width"] = int(ext.width)
                    info["height"] = int(ext.height)
        except Exception:
            pass
        if role or name:
            nodes.append(info)
        cnt = acc.get_child_count()
        for i in range(cnt):
            if len(nodes) >= max_nodes:
                break
            walk(acc.get_child_at_index(i), depth + 1)
    except Exception:
        pass

desk = Atspi.get_desktop(0)
for i in range(desk.get_child_count()):
    app = desk.get_child_at_index(i)
    if target_pid > 0:
        try:
            if app.get_process_id() != target_pid:
                continue
        except Exception:
            continue
    walk(app, 0)
    if target_pid > 0 or len(nodes) >= max_nodes:
        break
print(json.dumps({"nodes": nodes}))
)PY";
    std::string stdout_s;
    int ec = -1;
    if (!run_exec_capture({"python3", "-c", kAtspiScript,
                           std::to_string(target_pid), std::to_string(max_depth), std::to_string(max_nodes)},
                          stdout_s, ec, 5000)) {
        err_out = "AT-SPI2 inspection script failed";
        return out;
    }
    try {
        JsonValue v = JsonValue::parse(stdout_s);
        if (v.at_or_null("error").is_string() && !v.at_or_null("error").as_string().empty()) {
            err_out = v.at_or_null("error").as_string();
            return out;
        }
        const auto& arr = v.at_or_null("nodes");
        if (arr.is_array()) {
            for (const auto& item : arr.as_array()) {
                AxNodeInfo n;
                n.depth = static_cast<int>(item.at_or_null("depth").as_int(0));
                n.role = item.at_or_null("role").as_string();
                n.title = item.at_or_null("title").as_string();
                n.description = item.at_or_null("description").as_string();
                n.enabled = item.at_or_null("enabled").as_bool(true);
                n.focused = item.at_or_null("focused").as_bool(false);
                n.has_bounds = item.at_or_null("has_bounds").as_bool(false);
                if (n.has_bounds) {
                    n.screen_bounds = {
                        static_cast<int>(item.at_or_null("x").as_int(0)),
                        static_cast<int>(item.at_or_null("y").as_int(0)),
                        static_cast<int>(item.at_or_null("width").as_int(0)),
                        static_cast<int>(item.at_or_null("height").as_int(0)),
                    };
                }
                out.push_back(std::move(n));
            }
        }
    } catch (const std::exception& e) {
        err_out = std::string("Failed to parse AT-SPI2 output: ") + e.what();
    }
    return out;
}

} // namespace phollama::computer_use::platform
