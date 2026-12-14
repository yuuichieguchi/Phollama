#pragma once

#include <algorithm>
#include <windows.h>

namespace phollama {
class WindowsConsole {
    HANDLE input_ = GetStdHandle(STD_INPUT_HANDLE);
    HANDLE output_ = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD input_mode_{}, output_mode_{};
    bool enabled_ = false;
public:
    bool enable() {
        if (!GetConsoleMode(input_, &input_mode_) || !GetConsoleMode(output_, &output_mode_)) return false;
        if (!SetConsoleMode(output_, output_mode_ | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) return false;
        if (!SetConsoleMode(input_, ENABLE_VIRTUAL_TERMINAL_INPUT | ENABLE_EXTENDED_FLAGS)) {
            SetConsoleMode(output_, output_mode_);
            return false;
        }
        return enabled_ = true;
    }
    ~WindowsConsole() {
        if (enabled_) {
            SetConsoleMode(input_, input_mode_);
            SetConsoleMode(output_, output_mode_);
        }
    }
};
inline void console_size(int& cols, int& rows) {
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info)) {
        cols = info.srWindow.Right - info.srWindow.Left + 1;
        rows = info.srWindow.Bottom - info.srWindow.Top + 1;
    }
}
inline int wait_console(int timeout_ms) {
    HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
    const auto end = GetTickCount64() + static_cast<DWORD>(timeout_ms);
    for (;;) {
        auto now = GetTickCount64();
        DWORD remaining = timeout_ms < 0 ? INFINITE : static_cast<DWORD>(end > now ? end - now : 0);
        auto result = WaitForSingleObject(input, remaining);
        if (result == WAIT_TIMEOUT) return 0;
        if (result != WAIT_OBJECT_0) return -1;
        INPUT_RECORD event{};
        DWORD count = 0;
        if (!PeekConsoleInputW(input, &event, 1, &count) || !count) return -1;
        if (event.EventType == KEY_EVENT && event.Event.KeyEvent.bKeyDown &&
            event.Event.KeyEvent.uChar.UnicodeChar) return 1;
        if (!ReadConsoleInputW(input, &event, 1, &count)) return -1;
    }
}
inline int read_console(char* buffer, int capacity) {
    wchar_t chars[64];
    DWORD n = 0;
    if (!ReadConsoleW(GetStdHandle(STD_INPUT_HANDLE), chars, std::min<int>(64, capacity / 4), &n, nullptr)) return -1;
    return WideCharToMultiByte(CP_UTF8, 0, chars, n, buffer, capacity, nullptr, nullptr);
}
} // namespace phollama
