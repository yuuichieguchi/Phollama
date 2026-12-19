#include "phollama/updater.hpp"
#include "phollama/json.hpp"
#include "phollama/version.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <fcntl.h>
#endif
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif
#include <stdexcept>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#if defined(PHOLLAMA_HAS_CURL)
#include <curl/curl.h>
#endif

namespace fs = std::filesystem;

namespace phollama {
namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t total_bits = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t off = 0;
        if (buf_len > 0) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                transform(buf);
                buf_len = 0;
            }
        }
        while (off + 64 <= len) {
            transform(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    std::string final_hex() noexcept {
        uint8_t pad = 0x80;
        uint64_t saved_bits = total_bits;
        buf[buf_len++] = pad;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            transform(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((saved_bits >> (i * 8)) & 0xFFu);
        }
        transform(buf);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + (7 - j))] = kHex[(state[i] >> (j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

std::string ascii_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool parse_u32_part(std::string_view sv, uint32_t& out) {
    if (sv.empty()) return false;
    uint64_t val = 0;
    for (char c : sv) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        val = val * 10ULL + static_cast<uint64_t>(c - '0');
        if (val > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(val);
    return true;
}

struct ScopedTempDir {
    std::string path;
    explicit ScopedTempDir(std::string p) : path(std::move(p)) {}
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    }
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

#if defined(PHOLLAMA_HAS_CURL)
std::once_flag g_updater_curl_init;

size_t write_string_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* s = static_cast<std::string*>(userdata);
    size_t n = size * nmemb;
    s->append(ptr, n);
    return n;
}

int curl_cancel_xferinfo_cb(void* clientp,
                            curl_off_t dltotal,
                            curl_off_t dlnow,
                            curl_off_t ultotal,
                            curl_off_t ulnow) {
    (void)dltotal;
    (void)dlnow;
    (void)ultotal;
    (void)ulnow;
    const auto* cancel_flag = static_cast<const std::atomic<bool>*>(clientp);
    return (cancel_flag && cancel_flag->load(std::memory_order_acquire)) ? 1 : 0;
}

std::string http_get_string(const std::string& url,
                            bool github_headers,
                            long connect_timeout_sec = 15L,
                            long total_timeout_sec = 60L,
                            const std::atomic<bool>* cancel_flag = nullptr) {
    std::call_once(g_updater_curl_init, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });
    CURL* curl = curl_easy_init();
    if (!curl) throw std::runtime_error("Failed to initialize libcurl");

    std::string body;
    struct curl_slist* hdrs = nullptr;
    if (github_headers) {
        hdrs = curl_slist_append(hdrs, "Accept: application/vnd.github+json");
    }

    std::string ua = "Phollama/" + std::string(version_string());
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, ua.c_str());
    if (hdrs) curl_easy_setopt(curl, CURLOPT_HTTPHEADER, hdrs);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, connect_timeout_sec);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, total_timeout_sec);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_string_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
    if (cancel_flag != nullptr) {
        curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, curl_cancel_xferinfo_cb);
        curl_easy_setopt(curl, CURLOPT_XFERINFODATA, const_cast<std::atomic<bool>*>(cancel_flag));
    }

    char errbuf[CURL_ERROR_SIZE]{};
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, errbuf);

    CURLcode rc = curl_easy_perform(curl);
    if (hdrs) curl_slist_free_all(hdrs);
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK) {
        std::string msg = errbuf[0] ? std::string(errbuf) : std::string(curl_easy_strerror(rc));
        throw std::runtime_error("Failed to fetch " + url + ": " + msg);
    }
    return body;
}
#endif

#if defined(PHOLLAMA_HAS_CURL) && !defined(_WIN32)
size_t write_file_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* fp = static_cast<std::FILE*>(userdata);
    return std::fwrite(ptr, size, nmemb, fp);
}

void http_download_file(const std::string& url, const std::string& dest_path) {
    std::call_once(g_updater_curl_init, []() { curl_global_init(CURL_GLOBAL_DEFAULT); });
    std::FILE* fp = std::fopen(dest_path.c_str(), "wb");
    if (!fp) {
        throw std::runtime_error("Failed to open temp file for writing: " + dest_path);
    }

    CURL* curl = curl_easy_init();
    if (!curl) {
        std::fclose(fp);
        throw std::runtime_error("Failed to initialize libcurl");
    }

    std::string ua = "Phollama/" + std::string(version_string());
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_USERAGENT, ua.c_str());
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 900L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_file_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);

    char errbuf[CURL_ERROR_SIZE]{};
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, errbuf);

    CURLcode rc = curl_easy_perform(curl);
    std::fclose(fp);
    curl_easy_cleanup(curl);

    if (rc != CURLE_OK) {
        std::string msg = errbuf[0] ? std::string(errbuf) : std::string(curl_easy_strerror(rc));
        throw std::runtime_error("Failed to download " + url + ": " + msg);
    }
}
#endif

#ifndef _WIN32
#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
void extract_tar_gz_all(const std::string& archive_path, const std::string& dest_dir) {
    // Reject absolute paths or parent-directory traversal entries before extracting.
    {
        std::string a = archive_path;
        std::string tar_bin = "tar";
        std::string list_flag = "-tzf";
        char* list_argv[] = {
            tar_bin.data(), list_flag.data(), a.data(), nullptr
        };
        int pfd[2]{};
        if (::pipe(pfd) != 0) {
            throw std::runtime_error("pipe() failed before tar listing");
        }
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_addclose(&fa, pfd[0]);
        posix_spawn_file_actions_adddup2(&fa, pfd[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&fa, pfd[1]);
        pid_t pid = 0;
        int sp_rc = ::posix_spawnp(&pid, "tar", &fa, nullptr, list_argv, environ);
        posix_spawn_file_actions_destroy(&fa);
        ::close(pfd[1]);
        if (sp_rc != 0) {
            ::close(pfd[0]);
            throw std::runtime_error(std::string("Failed to spawn tar -tzf: ") + std::strerror(sp_rc));
        }
        std::string listing;
        char buf[4096];
        while (true) {
            ssize_t n = ::read(pfd[0], buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            listing.append(buf, static_cast<size_t>(n));
        }
        ::close(pfd[0]);
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("waitpid(tar -tzf) failed");
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            throw std::runtime_error("tar listing failed for " + archive_path);
        }
        size_t pos = 0;
        while (pos < listing.size()) {
            size_t nl = listing.find('\n', pos);
            std::string_view line = (nl == std::string::npos)
                                        ? std::string_view(listing).substr(pos)
                                        : std::string_view(listing).substr(pos, nl - pos);
            pos = (nl == std::string::npos) ? listing.size() : nl + 1;
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (line.empty()) continue;
            if (line.front() == '/' || line.front() == '\\') {
                throw std::runtime_error("Refusing to extract archive with absolute path: " + std::string(line));
            }
            fs::path p(line);
            for (const auto& part : p) {
                if (part == "..") {
                    throw std::runtime_error("Refusing to extract archive with path traversal: " + std::string(line));
                }
            }
        }
    }

    std::string a = archive_path;
    std::string d = dest_dir;
    std::string tar_bin = "tar";
    std::string flags = "-xzf";
    std::string c_opt = "-C";
    char* argv[] = {
        tar_bin.data(), flags.data(), a.data(), c_opt.data(), d.data(), nullptr
    };

    pid_t pid = 0;
    int sp_rc = ::posix_spawnp(&pid, "tar", nullptr, nullptr, argv, environ);
    if (sp_rc != 0) {
        throw std::runtime_error(std::string("Failed to spawn tar: ") + std::strerror(sp_rc));
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("waitpid(tar) failed");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("tar extraction failed for " + archive_path);
    }
}
#else
void extract_tar_gz_member(const std::string& archive_path,
                           const std::string& dest_dir,
                           const std::string& member_name) {
    std::string a = archive_path;
    std::string d = dest_dir;
    std::string m = member_name;
    std::string tar_bin = "tar";
    std::string flags = "-xzf";
    std::string c_opt = "-C";
    char* argv[] = {
        tar_bin.data(), flags.data(), a.data(), c_opt.data(), d.data(), m.data(), nullptr
    };

    pid_t pid = 0;
    int sp_rc = ::posix_spawnp(&pid, "tar", nullptr, nullptr, argv, environ);
    if (sp_rc != 0) {
        throw std::runtime_error(std::string("Failed to spawn tar: ") + std::strerror(sp_rc));
    }

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error("waitpid(tar) failed");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("tar extraction failed for " + archive_path);
    }
}
#endif

void install_file_atomic(const std::string& src_path, const std::string& target_path, mode_t mode) {
    fs::path tgt(target_path);
    fs::path dir = tgt.parent_path();
    if (dir.empty()) dir = fs::current_path();

    std::string staged_path =
        (dir / ("." + tgt.filename().string() + ".update." + std::to_string(static_cast<long>(::getpid())))).string();

    int src_fd = ::open(src_path.c_str(), O_RDONLY);
    if (src_fd < 0) {
        throw std::runtime_error("Cannot open extracted file: " + src_path);
    }

    int dst_fd = ::open(staged_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, mode);
    if (dst_fd < 0) {
        int err = errno;
        ::close(src_fd);
        throw std::runtime_error("Cannot stage file at '" + staged_path + "': " + std::strerror(err));
    }

    char buf[65536];
    bool write_ok = true;
    while (true) {
        ssize_t n = ::read(src_fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            write_ok = false;
            break;
        }
        if (n == 0) break;
        ssize_t off = 0;
        while (off < n) {
            ssize_t w = ::write(dst_fd, buf + off, static_cast<size_t>(n - off));
            if (w < 0) {
                if (errno == EINTR) continue;
                write_ok = false;
                break;
            }
            off += w;
        }
        if (!write_ok) break;
    }

    if (write_ok) {
        (void)::fchmod(dst_fd, mode);
        (void)::fsync(dst_fd);
    }
    ::close(src_fd);
    if (::close(dst_fd) != 0) write_ok = false;

    if (!write_ok) {
        ::unlink(staged_path.c_str());
        throw std::runtime_error("Failed writing staged file at " + staged_path);
    }

    if (::rename(staged_path.c_str(), target_path.c_str()) != 0) {
        int err = errno;
        ::unlink(staged_path.c_str());
        throw std::runtime_error("Failed to replace '" + target_path + "': " + std::strerror(err));
    }
}

void install_binary_atomic(const std::string& src_path, const std::string& target_path) {
    install_file_atomic(src_path, target_path, 0755);
}

#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
fs::path resolve_linux_cuda_lib_dir(const fs::path& bin_dir) {
    if (bin_dir.filename() == "bin") {
        fs::path parent = bin_dir.parent_path();
        if (parent.empty()) parent = "/";
        return parent / "lib" / "phollama";
    }
    return bin_dir / "lib";
}
#endif

#endif
} // namespace

bool parse_semver(std::string_view s, SemVer& out) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    if (!s.empty() && (s.front() == 'v' || s.front() == 'V')) {
        s.remove_prefix(1);
    }
    size_t plus = s.find('+');
    if (plus != std::string_view::npos) s = s.substr(0, plus);

    std::string_view core = s;
    std::string pre;
    size_t dash = s.find('-');
    if (dash != std::string_view::npos) {
        core = s.substr(0, dash);
        pre = std::string(s.substr(dash + 1));
    }

    size_t d1 = core.find('.');
    if (d1 == std::string_view::npos) return false;
    size_t d2 = core.find('.', d1 + 1);
    if (d2 == std::string_view::npos) return false;
    if (core.find('.', d2 + 1) != std::string_view::npos) return false;

    SemVer parsed;
    if (!parse_u32_part(core.substr(0, d1), parsed.major) ||
        !parse_u32_part(core.substr(d1 + 1, d2 - d1 - 1), parsed.minor) ||
        !parse_u32_part(core.substr(d2 + 1), parsed.patch)) {
        return false;
    }
    parsed.prerelease = std::move(pre);
    out = std::move(parsed);
    return true;
}

int compare_semver(const SemVer& a, const SemVer& b) {
    if (a.major != b.major) return (a.major < b.major) ? -1 : 1;
    if (a.minor != b.minor) return (a.minor < b.minor) ? -1 : 1;
    if (a.patch != b.patch) return (a.patch < b.patch) ? -1 : 1;
    if (a.prerelease.empty() && b.prerelease.empty()) return 0;
    if (a.prerelease.empty()) return 1;
    if (b.prerelease.empty()) return -1;
    if (a.prerelease == b.prerelease) return 0;
    return (a.prerelease < b.prerelease) ? -1 : 1;
}

std::string sha256_file_hex(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open file for SHA-256 verification: " + path);
    }
    Sha256Ctx ctx;
    std::array<uint8_t, 65536> buf{};
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            ctx.update(buf.data(), static_cast<size_t>(got));
        }
    }
    return ctx.final_hex();
}

std::string parse_sha256sums_for_file(std::string_view sums_text, std::string_view filename) {
    size_t pos = 0;
    while (pos < sums_text.size()) {
        size_t nl = sums_text.find('\n', pos);
        std::string_view line = (nl == std::string_view::npos)
                                    ? sums_text.substr(pos)
                                    : sums_text.substr(pos, nl - pos);
        pos = (nl == std::string_view::npos) ? sums_text.size() : (nl + 1);

        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.remove_suffix(1);
        }
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            line.remove_prefix(1);
        }
        if (line.size() < 66) continue;

        std::string_view hex = line.substr(0, 64);
        bool hex_ok = true;
        for (char c : hex) {
            if (!std::isxdigit(static_cast<unsigned char>(c))) {
                hex_ok = false;
                break;
            }
        }
        if (!hex_ok) continue;

        std::string_view rest = line.substr(64);
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t' || rest.front() == '*')) {
            rest.remove_prefix(1);
        }
        // Strip optional `./` prefix
        if (rest.size() >= 2 && rest[0] == '.' && rest[1] == '/') {
            rest.remove_prefix(2);
        }
        if (rest == filename) {
            return ascii_lower(hex);
        }
    }
    return "";
}

std::string resolve_self_executable_path() {
#if defined(__APPLE__)
    uint32_t size = 0;
    (void)::_NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string buf(size, '\0');
        if (::_NSGetExecutablePath(buf.data(), &size) == 0) {
            char resolved[PATH_MAX]{};
            if (::realpath(buf.c_str(), resolved) != nullptr) {
                return std::string(resolved);
            }
            return std::string(buf.c_str());
        }
    }
#elif defined(__linux__)
    char buf[PATH_MAX]{};
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        char resolved[PATH_MAX]{};
        if (::realpath(buf, resolved) != nullptr) {
            return std::string(resolved);
        }
        return std::string(buf);
    }
#endif
    throw std::runtime_error("Cannot determine path to current Phollama executable");
}

UpdateResult check_for_update(
    const UpdateOptions& opts,
    const std::function<void(std::string_view)>& on_status) {
#if !defined(PHOLLAMA_HAS_CURL)
    (void)opts;
    (void)on_status;
    throw std::runtime_error(
        "Update check requires libcurl support (rebuild with -DPHOLLAMA_ENABLE_CURL=ON).");
#else
    auto notify = [&](std::string_view msg) {
        if (on_status) on_status(msg);
    };

    UpdateResult res;
    res.current_version = "v" + std::string(version_string());

    std::string tag;
    std::string html_url;
    if (!opts.requested_version.empty()) {
        tag = opts.requested_version;
        if (tag.front() != 'v' && tag.front() != 'V') {
            tag = "v" + tag;
        }
    } else {
        std::string api_url = opts.api_base_url.empty()
                                  ? ("https://api.github.com/repos/" + opts.repo + "/releases/latest")
                                  : opts.api_base_url;
        notify("Checking latest release from " + api_url + "...");
        const long total_to = (opts.timeout_sec > 0) ? static_cast<long>(opts.timeout_sec) : 60L;
        const long conn_to = (opts.timeout_sec > 0) ? static_cast<long>(std::min(5, opts.timeout_sec)) : 15L;
        std::string json_raw = http_get_string(api_url, opts.api_base_url.empty(), conn_to, total_to, opts.cancel_flag);
        JsonValue meta = JsonValue::parse(json_raw);
        tag = meta.at_or_null("tag_name").as_string_or("");
        if (tag.empty()) {
            throw std::runtime_error("GitHub release metadata missing 'tag_name'");
        }
        html_url = meta.at_or_null("html_url").as_string_or("");
    }
    res.latest_version = tag;
    res.release_url = !html_url.empty()
                          ? html_url
                          : ("https://github.com/" + opts.repo + "/releases/tag/" + tag);

    SemVer cur_sv{}, lat_sv{};
    bool can_cmp = parse_semver(res.current_version, cur_sv) && parse_semver(res.latest_version, lat_sv);
    if (can_cmp) {
        res.update_available = (compare_semver(lat_sv, cur_sv) > 0);
    } else {
        res.update_available = (res.latest_version != res.current_version);
    }
    return res;
#endif
}

UpdateResult run_self_update(
    const UpdateOptions& opts,
    const std::function<void(std::string_view)>& on_status) {
    if (opts.check_only) {
        UpdateResult res = check_for_update(opts, on_status);
        if (!opts.target_path.empty()) {
            res.target_path = opts.target_path;
        }
#if !defined(_WIN32)
        else {
            try {
                res.target_path = resolve_self_executable_path();
            } catch (...) {
            }
        }
#endif
        return res;
    }

#ifdef _WIN32
    (void)opts;
    (void)on_status;
    throw std::runtime_error("To update on Windows, close Phollama and run install.ps1 again.");
#elif !defined(PHOLLAMA_HAS_CURL)
    (void)opts;
    (void)on_status;
    throw std::runtime_error(
        "Self-update requires libcurl support (rebuild with -DPHOLLAMA_ENABLE_CURL=ON).");
#else
    auto notify = [&](std::string_view msg) {
        if (on_status) on_status(msg);
    };

#if !((defined(__APPLE__) && defined(__aarch64__)) || (defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)))
    if (opts.download_base_url.empty()) {
        throw std::runtime_error(
            "Prebuilt binaries are published for macOS Apple Silicon (arm64) and Linux x86_64 (CUDA). "
            "Please update via git pull && make -j.");
    }
#endif

    UpdateResult res = check_for_update(opts, on_status);
    res.target_path = opts.target_path.empty() ? resolve_self_executable_path() : opts.target_path;
    const std::string& tag = res.latest_version;

    if (!opts.force && opts.requested_version.empty() && !res.update_available) {
        return res;
    }

    // Verify target parent directory is writable before downloading
    fs::path tgt_dir = fs::path(res.target_path).parent_path();
    if (tgt_dir.empty()) tgt_dir = fs::current_path();
    if (::access(tgt_dir.c_str(), W_OK) != 0) {
        throw std::runtime_error(
            "Permission denied writing to '" + tgt_dir.string() +
            "'. Re-run with sudo (e.g., `sudo Phollama update`) or specify --target <writable_path>.");
    }

#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
    const fs::path lib_dir = resolve_linux_cuda_lib_dir(tgt_dir);
    {
        fs::path probe = lib_dir;
        std::error_code ec;
        while (!probe.empty() && !fs::exists(probe, ec)) {
            fs::path parent = probe.parent_path();
            if (parent == probe) break;
            probe = parent;
        }
        if (probe.empty()) probe = "/";
        if (::access(probe.c_str(), W_OK) != 0) {
            throw std::runtime_error(
                "Permission denied writing runtime libraries to '" + lib_dir.string() +
                "'. Re-run with sudo (e.g., `sudo Phollama update`) or specify --target <writable_path>.");
        }
    }
#endif

    char tmpl[] = "/tmp/phollama_update_XXXXXX";
    char* tmp_c = ::mkdtemp(tmpl);
    if (!tmp_c) {
        throw std::runtime_error("Failed to create temporary directory for update");
    }
    ScopedTempDir tmp_guard(tmp_c);

#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
    const std::string pkg_name = "Phollama-" + tag + "-linux-x86_64-cuda.tar.gz";
    const std::string sums_name = pkg_name + ".sha256";
#else
    const std::string pkg_name = "Phollama-" + tag + "-darwin-arm64.tar.gz";
    const std::string sums_name = "SHA256SUMS.txt";
#endif
    std::string base_dl = opts.download_base_url;
    while (!base_dl.empty() && base_dl.back() == '/') base_dl.pop_back();
    if (base_dl.empty()) {
        base_dl = "https://github.com/" + opts.repo + "/releases/download/" + tag;
    }

    const std::string archive_path = (fs::path(tmp_guard.path) / pkg_name).string();
    const std::string sums_url = base_dl + "/" + sums_name;
    const std::string pkg_url = base_dl + "/" + pkg_name;

    notify("Downloading " + pkg_name + "...");
    http_download_file(pkg_url, archive_path);

    notify("Verifying SHA-256 checksum...");
    std::string sums_text = http_get_string(sums_url, false);
    std::string expected_sha = parse_sha256sums_for_file(sums_text, pkg_name);
    if (expected_sha.empty()) {
        throw std::runtime_error(sums_name + " does not contain an entry for " + pkg_name);
    }
    std::string actual_sha = sha256_file_hex(archive_path);
    if (actual_sha != expected_sha) {
        throw std::runtime_error(
            "SHA-256 mismatch for " + pkg_name + " (expected " + expected_sha + ", got " + actual_sha + ")");
    }

    notify("Extracting and installing to " + res.target_path + "...");
#if defined(__linux__) && defined(__x86_64__) && defined(PHOLLAMA_HAS_CUDA)
    extract_tar_gz_all(archive_path, tmp_guard.path);
    std::string extracted_bin = (fs::path(tmp_guard.path) / "Phollama").string();
    if (!fs::exists(extracted_bin)) {
        throw std::runtime_error("Extracted archive did not contain 'Phollama' binary");
    }
    fs::path extracted_lib = fs::path(tmp_guard.path) / "lib";
    if (fs::exists(extracted_lib) && fs::is_directory(extracted_lib)) {
        std::error_code ec;
        fs::create_directories(lib_dir, ec);
        if (ec) {
            throw std::runtime_error("Failed to create runtime library directory '" + lib_dir.string() + "': " + ec.message());
        }
        for (const auto& entry : fs::directory_iterator(extracted_lib)) {
            if (!entry.is_regular_file()) continue;
            const std::string fname = entry.path().filename().string();
            if (fname.find(".so") == std::string::npos) continue;
            install_file_atomic(entry.path().string(), (lib_dir / fname).string(), 0644);
        }
    }
#else
    extract_tar_gz_member(archive_path, tmp_guard.path, "Phollama");
    std::string extracted_bin = (fs::path(tmp_guard.path) / "Phollama").string();
    if (!fs::exists(extracted_bin)) {
        throw std::runtime_error("Extracted archive did not contain 'Phollama' binary");
    }
#endif

    install_binary_atomic(extracted_bin, res.target_path);
    res.updated = true;
    return res;
#endif
}

} // namespace phollama
