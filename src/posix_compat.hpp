#pragma once

#include <sys/stat.h>

#if defined(_MSC_VER)
#include <BaseTsd.h>
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#include <process.h>

using ssize_t = SSIZE_T;

#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef STDOUT_FILENO
#define STDOUT_FILENO 1
#endif
#ifndef STDERR_FILENO
#define STDERR_FILENO 2
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif

// Bind in global scope so `struct _stat64` always resolves to UCRT's global struct, not a nested type.
using PhollamaStatGlobal = struct _stat64;

namespace phollama {
using PhollamaStat = PhollamaStatGlobal;
inline int phollama_stat(const char* path, PhollamaStat* st) { return ::_stat64(path, st); }
inline int phollama_fstat(int fd, PhollamaStat* st) { return ::_fstat64(fd, st); }
inline int phollama_isatty(int fd) { return ::_isatty(fd); }
inline int phollama_getpid() { return ::_getpid(); }
inline int phollama_unlink(const char* path) { return ::_unlink(path); }
inline int phollama_fileno(std::FILE* fp) { return ::_fileno(fp); }
} // namespace phollama

#else
#include <cstdio>
#include <unistd.h>
#if defined(_WIN32)
#include <io.h>
#include <process.h>
using PhollamaStatGlobal = struct _stat64;
#endif

namespace phollama {
#if defined(_WIN32)
using PhollamaStat = PhollamaStatGlobal;
inline int phollama_stat(const char* path, PhollamaStat* st) { return ::_stat64(path, st); }
inline int phollama_fstat(int fd, PhollamaStat* st) { return ::_fstat64(fd, st); }
inline int phollama_isatty(int fd) { return ::_isatty(fd); }
inline int phollama_getpid() { return ::_getpid(); }
inline int phollama_unlink(const char* path) { return ::_unlink(path); }
inline int phollama_fileno(std::FILE* fp) { return ::_fileno(fp); }
#else
using PhollamaStat = struct stat;
inline int phollama_stat(const char* path, PhollamaStat* st) { return ::stat(path, st); }
inline int phollama_fstat(int fd, PhollamaStat* st) { return ::fstat(fd, st); }
inline int phollama_isatty(int fd) { return ::isatty(fd); }
inline int phollama_getpid() { return static_cast<int>(::getpid()); }
inline int phollama_unlink(const char* path) { return ::unlink(path); }
inline int phollama_fileno(std::FILE* fp) { return fileno(fp); }
#endif
} // namespace phollama
#endif
