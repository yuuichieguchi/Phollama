#pragma once

#ifdef _WIN32
#include "windows_console.hpp"
#else
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
namespace phollama {
inline int wait_console(int timeout_ms) {
    pollfd input{STDIN_FILENO, POLLIN, 0};
    return ::poll(&input, 1, timeout_ms);
}
inline ssize_t read_console(char* buf, size_t size) {
    return ::read(STDIN_FILENO, buf, size);
}
} // namespace phollama
#endif
