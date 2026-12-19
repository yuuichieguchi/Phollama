#pragma once

#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include "posix_compat.hpp"
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <afunix.h>
#include <io.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#endif

namespace phollama {
#ifdef _WIN32
// Winsock handles are pointer-sized. Keep -1 as the invalid handle.
using Socket = std::intptr_t;
inline void init_sockets() {
    struct Runtime {
        Runtime() {
            WSADATA data{};
            if (WSAStartup(MAKEWORD(2, 2), &data)) throw std::runtime_error("WSAStartup failed");
        }
        ~Runtime() { WSACleanup(); }
    };
    static Runtime runtime;
}
inline void close_socket(Socket fd) { closesocket(fd); }
// Existing transport loops retry EINTR. Winsock reports errors separately.
inline int socket_result(int result) {
    if (result == SOCKET_ERROR) {
        switch (WSAGetLastError()) {
            case WSAEINTR: errno = EINTR; break;
            case WSAEWOULDBLOCK: errno = EWOULDBLOCK; break;
            case WSAETIMEDOUT: errno = ETIMEDOUT; break;
            case WSAECONNRESET: errno = ECONNRESET; break;
            default: errno = EIO; break;
        }
    }
    return result;
}
inline int socket_recv(Socket fd, char* buf, size_t len, int flags) {
    return socket_result(recv(fd, buf, static_cast<int>(len), flags));
}
inline int socket_send(Socket fd, const char* buf, size_t len, int flags) {
    return socket_result(send(fd, buf, static_cast<int>(len), flags));
}
inline int poll_sockets(pollfd* fds, unsigned count, int timeout) {
    return socket_result(WSAPoll(fds, count, timeout));
}
inline ssize_t stream_read(Socket fd, char* buf, size_t len) {
    if (fd == STDIN_FILENO) return _read(static_cast<int>(fd), buf, static_cast<unsigned int>(len));
    return socket_recv(fd, buf, len, 0);
}
inline ssize_t stream_write(Socket fd, const char* buf, size_t len) {
    if (fd == STDOUT_FILENO) return _write(static_cast<int>(fd), buf, static_cast<unsigned int>(len));
    return socket_send(fd, buf, len, 0);
}
inline void set_timeout(Socket fd, int option, int seconds) {
    DWORD ms = seconds * 1000;
    setsockopt(fd, SOL_SOCKET, option, reinterpret_cast<const char*>(&ms), sizeof(ms));
}
inline constexpr int shutdown_both = SD_BOTH;
inline constexpr int peek_flags = MSG_PEEK;
#else
using Socket = int;
inline void init_sockets() {}
inline void close_socket(Socket fd) { ::close(fd); }
inline constexpr auto socket_recv = ::recv;
inline constexpr auto socket_send = ::send;
inline constexpr auto poll_sockets = ::poll;
inline constexpr auto stream_read = ::read;
inline constexpr auto stream_write = ::write;
inline void set_timeout(Socket fd, int option, int seconds) {
    timeval tv{seconds, 0};
    setsockopt(fd, SOL_SOCKET, option, &tv, sizeof(tv));
}
inline constexpr int shutdown_both = SHUT_RDWR;
inline constexpr int peek_flags = MSG_PEEK | MSG_DONTWAIT;
#endif
} // namespace phollama
